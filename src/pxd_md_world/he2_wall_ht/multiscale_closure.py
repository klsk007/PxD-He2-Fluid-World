"""Wall-local closure with a two-scale similarity hypothesis.

Use SI throughout. Write x = |v_ns|/v_ref and l = L/L_ref. Match the bulk
Vinen fixed point l_eq = x² and use the decay time t_ref = 1/(κ L_ref).
Then d(l)/d(t/t_ref) = x l^(3/2) - l² + source, and the cubic GM force
unit is F_ref = (rho_s rho_n/rho) (B/3) v_ref/t_ref. The very same force
unit gives the instantaneous bulk Vinen force F_ref * l * x.

* In the quantum box v_ref = v_L, t_ref = xi_0/v_L and L_ref = 1/(κ t_ref).
  Thus l = (L xi_0²) κ/(xi_0 v_L). This compares a 2D count per area
  with an effective line length per volume, without copying atomistic SI
  rates into the channel.
* In the channel v_ref(T) = q_ref/(rho_s s T), L_ref = (α v_ref/κ)².
  The empirical force unit now equals rho_s rho_n A_GM v_ref³ exactly.
  Bound v_ref near lambda by flooring the heat admittance at its last
  He II anchor (2.15 K). Phase partition turns off nucleation in He I.

Mapping the Landau speed to the midpoint of the heater sweep (50 kW/m²)
and taking a wall extent of one nominal 64-cell width in a 10 mm channel
are explicit modeling assumptions. Both are configurable, fixed in SI
under grid refinement, and cannot be inferred from a periodic 2D slab.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .properties_cross_lambda import KAPPA, alpha_sf, properties
from .properties_he2 import ANCHORS

_T, _rho, _fn, _s, *_ = ANCHORS[-1]
_MIN_ADMITTANCE = _rho * (1 - _fn) * _s * _T


def _network(n, hidden):
    return nn.Sequential(nn.Linear(n, hidden), nn.Tanh(), nn.Linear(hidden, 1))


class MicroMacroClosure(nn.Module):
    """Return a dimensionless friction multiplier and a source in m⁻² s⁻¹.

    `reduced` is shared between fitting and inference. The rate network
    never sees L. The drag network receives L/L_eq compactified as
    L/(L+L_eq), continuous at zero slip for L>0. Thresholds are fitted
    from onset events, with the transition width set by the speed grid.
    """

    def __init__(self, hidden=16, delta_w=0.010 / 64, q_ref=5e4, onset_width=5 / 58):
        super().__init__()
        for value in (delta_w, q_ref, onset_width):
            if not 0 < value < math.inf:
                raise ValueError("Expected positive finite closure scales")
        self.delta_w, self.q_ref, self.onset_width = delta_w, q_ref, onset_width
        self.drag = _network(4, hidden)
        self.nucleation = _network(3, hidden)
        self.threshold = _network(2, hidden)
        # Start with an onset near x=1 and a small nucleation probability.
        nn.init.constant_(self.threshold[-1].bias, math.log(math.expm1(1.0)))
        nn.init.constant_(self.nucleation[-1].bias, -4.0)
        self.double()

    @staticmethod
    def _features(t, xi):
        # Do not extrapolate neural temperature trends outside the OT sweep.
        return (t.clamp(1.5, 2.0) - 1.75) / 0.25, 2 * xi - 1

    def critical_speed(self, t, xi):
        """Dimensionless 50% onset speed."""
        return F.softplus(self.threshold(torch.stack(self._features(t, xi), -1)).squeeze(-1))

    def reduced(self, x, t, ell, xi):
        """Wall values (Phi_mf, S*t_ref/L_ref, onset logit), no spatial decay."""
        x, t, ell, xi = torch.broadcast_tensors(x, t, ell, xi)
        dt, rough = self._features(t, xi)
        logit = (x - self.critical_speed(t, xi)) / self.onset_width
        x2 = x.square()
        imbalance = ell / (ell + x2).clamp_min(torch.finfo(x.dtype).eps)
        drag = self.drag(torch.stack((x, dt, imbalance, rough), -1)).squeeze(-1)
        gain = self.nucleation(torch.stack((x, dt, rough), -1)).squeeze(-1)
        # Exact switch-off in a decay experiment. A bounded energy gate
        # avoids a diverging source when the normal-fluid fraction rises.
        source = F.softplus(gain) * logit.sigmoid() * (x2 / (1 + x2))
        return F.softplus(drag) + torch.finfo(drag.dtype).eps, source, logit

    def forward(self, speed, T, L, y, xi_w, *, props=None):
        """SI fields with broadcastable coordinates. y is distance in metres."""
        t = torch.as_tensor(T, device=self.drag[0].weight.device)
        if not t.is_floating_point():
            t = t.double()
        speed, lines, distance, xi = (
            torch.as_tensor(a, device=t.device, dtype=t.dtype) for a in (speed, L, y, xi_w)
        )
        p = properties(t) if props is None else props
        vref = self.q_ref / (p.rho_s * p.s * t).clamp_min(_MIN_ADMITTANCE)
        lref = 3 * p.rho * p.a_gm * vref.square() / (KAPPA * p.b)
        dtype = self.drag[0].weight.dtype
        phi, source, _ = self.reduced(
            (speed.abs() / vref).to(dtype), t.to(dtype), (lines / lref).to(dtype), xi.to(dtype)
        )
        weight = torch.exp(-distance.clamp_min(0) / self.delta_w)
        factor = (1 - weight) + weight * phi.to(t.dtype)
        injection = weight * alpha_sf(t) * source.to(t.dtype) * KAPPA * lref.square()
        return factor, injection
