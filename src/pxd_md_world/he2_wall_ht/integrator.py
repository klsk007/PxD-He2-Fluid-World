"""He2-Wall-LWM. Symmetric O–S–O on a staggered, wall-resolved latent mesh."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn.functional import pad

from .autoencoder import Latent, WallAutoencoder, pack, unpack
from .baseline import WallConvNet
from .elliptic_scf import WallGrid
from .oracle_hvbk_wall import (
    Ledger,
    heat_divergence,
    kinetic,
    mass_flux,
    relax,
    state,
    transport_lines,
    velocities,
    wave_gradient,
)
from .properties_he2 import KAPPA, properties, thermal_energy, vinen_coefficients

if TYPE_CHECKING:
    from .multiscale_closure import MicroMacroClosure


def _skew(grid, v, a):
    """Centred skew form (v·∇ + ∇·v)/2, paired across each internal face.

    For any transported channels a the volume inner product (a, C_v a)
    vanishes, including on the two rows adjacent to rigid walls.
    """
    x, y = v[:, :1], v[:, 1:]
    fx = x * a.roll(-1, -2) - (x * a).roll(1, -2)
    fy = pad(y[..., :-1] * a[..., 1:], (0, 1)) - pad((y * a)[..., :-1], (1, 0))
    return 0.5 * (fx / grid.dx + fy / grid.dy)


def _wall_velocity(w, wall_slip, fraction):
    centre = torch.lerp(w[:, 1, :, 0], wall_slip, fraction)
    return torch.stack((w[:, 0], torch.cat((centre[..., None], w[:, 1, :, 1:]), -1)), 1)


def _o_step(solver, w, lines, temp, p, rates, xi_w, wall_slip=None):
    """Dissipative half-step shared by the LWM and resolved cross-lambda solver.

    The returned friction multiplier also enters the exponential wave kick.
    With no closure, use the original solvers without additional tensor ops.
    """
    dt = 0.5 * solver.dt
    if solver.closure is None:
        if rates is None:
            result = relax(w, lines, p, dt, solver.mode)
        else:
            result = solver._damp(w, lines, p, rates, wall_slip)
        return (*result, None)

    # Sample the unresolved wall layer at the centre of the first cell in
    # *both* solvers. Use the actual stored slip for the kinetic-energy loss.
    probe = w if wall_slip is None else _wall_velocity(w, wall_slip, 0.5)
    speed = torch.linalg.vector_norm(probe, dim=1)
    roughness = solver.xi_w if xi_w is None else xi_w
    if isinstance(roughness, Tensor) and roughness.ndim == 1:
        roughness = roughness[:, None, None]
    factor, source = solver.closure(speed, temp, lines, solver.grid.y, roughness, props=p)
    drag, growth, viscous = 1.0, 1.0, 0.0
    if rates is not None:
        drag, growth, viscous = solver._rates(w, lines, p, rates)
    if solver.mode != "vinen":
        # Algebraic GM has no independent vortex reaction equation.
        result = relax(w, lines, p, dt, solver.mode, drag * factor, growth, viscous)
        return (*result, factor)

    # Keep each solver's original Vinen velocity reconstruction. Add the
    # dimensional wall production [m^-2 s^-1] to the positive numerator of
    # the same semi-implicit reaction as HVBK relax, independent of growth.
    v = w
    if rates is not None and wall_slip is not None:
        v = _wall_velocity(w, wall_slip, solver.wall_fraction)
    alpha, beta = vinen_coefficients(p)
    tau = growth * dt
    gain = alpha * (v.square().sum(1) * lines + torch.finfo(w.dtype).tiny).sqrt()
    updated = (lines * (1 + tau * gain) + dt * source) / (1 + tau * beta * lines)
    rate = drag * factor * (KAPPA / 6) * p.b * (lines + updated)
    decay = dt * (rate + viscous)
    lost = -0.5 * p.fraction * p.rho_s * w.square().sum(1) * torch.expm1(-2 * decay)
    return w * torch.exp(-decay)[:, None], updated, lost, factor


class He2WallLWM(nn.Module):
    """Physics-constrained latent dynamics with six learned scalar fields.

    step takes coarse SI tensors. advance also handles the codec coordinates
    and prescribed fine boundary traces. The rate model is shared by both
    half-steps, with weights frozen for a macro-step. All rates have SI units.
    Optional xi_w is a scalar roughness or one value per batch member.
    """

    def __init__(
        self,
        grid: WallGrid,
        dt=8.0e-6,
        mode="vinen",
        *,
        insulated=False,
        width=16,
        cross_lambda=False,
        wall_fraction=0.5,
        closure: MicroMacroClosure | None = None,
        xi_w: float | Tensor = 0.0,
    ):
        super().__init__()
        self.cross_lambda, self.d_l = cross_lambda, KAPPA
        self.wall_fraction = wall_fraction
        self.closure, self.xi_w = closure, xi_w
        self.grid, self.dt = grid, dt
        self.mode, self.insulated = mode, insulated
        self.net = WallConvNet(width).to(device=grid.device, dtype=grid.dtype)
        nn.init.zeros_(self.net.delta.weight)

    def _rates(self, w, lines, p, rates):
        # Diagonal Cholesky factors in counterflow coordinates. Viscosity
        # represents unresolved normal-fluid modes at the cell length scale.
        drag, growth, viscosity = rates
        # The measured cubic coefficient is a fixed point of the closure.
        # Learn transients only: when L reaches the calibrated Vinen value,
        # or the algebraic GM closure is selected, recover A_GM unchanged.
        if self.mode == "vinen":
            rate = (KAPPA / 3) * p.b * lines
            gm = p.rho * p.a_gm * w.square().sum(1)
            imbalance = (rate - gm) / (rate + gm + 1.0e-12)
            drag = 1 + (drag - 1) * imbalance.square()
        else:
            drag = 1.0
        k2 = self.grid.dx**-2 + self.grid.dy**-2
        nu = (1 - p.fraction) * p.eta / p.rho_n
        viscous = nu * k2 * viscosity
        return drag, growth, viscous

    def _damp(self, w, lines, p, rates, wall_slip=None):
        drag, growth, viscous = self._rates(w, lines, p, rates)
        dt = 0.5 * self.dt
        if wall_slip is not None and self.mode == "vinen":
            # L is cell-centred, while w_y is sampled on the *upper* face.
            # Reconstruct the first unresolved face from the wall trace for
            # the Vinen source only. Continue damping the actual slip.
            source = _wall_velocity(w, wall_slip, self.wall_fraction)
            _, updated, _ = relax(source, lines, p, dt, self.mode, drag, growth, viscous)
            decay = dt * (drag * (KAPPA / 6) * p.b * (lines + updated) + viscous)
            lost = -0.5 * p.fraction * p.rho_s * w.square().sum(1) * torch.expm1(-2 * decay)
            return w * torch.exp(-decay)[:, None], updated, lost
        return relax(w, lines, p, dt, self.mode, drag, growth, viscous)

    def step(self, u: Tensor, q: Tensor, bath: Tensor, *, xi_w=None) -> tuple[Tensor, Ledger]:
        if self.cross_lambda:
            from .oracle_cross_lambda import _step

            return _step(self, u, q, bath, latent=True, xi_w=xi_w)
        grid, dt = self.grid, self.dt
        temp, lines = u[:, 4], u[:, 5]
        p = properties(temp)
        j, w = mass_flux(u, p), u[:, :2] - u[:, 2:4]
        old_energy = thermal_energy(temp) + kinetic(j, w, p)
        fields = self.net(u, q, bath)
        # The top face uses the prescribed physical reservoir impedance.
        # Fix its multiplier to unity in both kicks and in the heat flux.
        # A steady heat current has zero flux divergence. Only modify the
        # wave impedance where the local reversible temperature rate is
        # nonzero (scaled by a 0.1 mK change over a macro-step).
        current = (p.s * temp)[:, None] * (j + p.rho_s[:, None] * w)
        signal = dt * heat_divergence(grid, current, q) / (1.0e-4 * p.rho * p.cp)
        transient = torch.tanh(signal).square()[:, None]
        wave = 1 + 0.035 * transient * torch.stack(
            (fields[:, 0], pad(fields[:, 1, :, :-1], (0, 1))), 1
        )
        transport = 1 + 0.25 * fields[:, 2:3]
        rates = (1 + 0.5 * fields[:, 3:]).square().unbind(1)

        # O. At fixed j the loss of reduced-mass kinetic energy is local heat.
        w, lines, heat1, _ = _o_step(self, w, lines, temp, p, rates, xi_w)
        t_half = temp + heat1 / (p.rho * p.cp)
        vn, vs = velocities(j, w, p)

        # S. The same learned face weight multiplies G and its negative
        # volume adjoint D. Leapfrog advances this skew wave block without
        # a diffusive flux. Projection acts on j only, never on w.
        an = _skew(grid, transport * vn, vn)
        av = _skew(grid, transport * vs, vs)
        j, _ = grid.project(j - dt * (p.rho_n[:, None] * an + p.rho_s[:, None] * av))
        lines = transport_lines(grid, lines, vs, dt, KAPPA)
        g = wave_gradient(grid, t_half, bath, self.insulated)
        w = w + dt * (av - an) - 0.5 * dt * wave * (p.s / p.fraction)[:, None] * g
        if self.insulated:
            w = torch.stack((w[:, 0], pad(w[:, 1, :, :-1], (0, 1))), 1)
        flux = (p.s * t_half)[:, None] * (j + wave * p.rho_s[:, None] * w)
        reservoir = properties(bath)
        top = reservoir.rho_s * reservoir.s * bath * w[:, 1, :, -1:]
        flux[:, 1, :, -1:] = top
        # Conservative total-energy form. Removing the updated kinetic
        # term deposits both half-step losses exactly once. This is a local
        # FV balance, with no global energy rescaling or drift subtraction.
        target = old_energy - dt * heat_divergence(grid, flux, q)
        trial = (t_half + (target - kinetic(j, w, p) - thermal_energy(t_half)) / (p.rho * p.cp)).to(
            u.dtype
        )
        p1 = properties(trial)
        w = w - 0.5 * dt * wave * (p1.s / p1.fraction)[:, None] * wave_gradient(
            grid, trial, bath, self.insulated
        )

        # O. Invert the spline caloric equation at fixed updated j,w.
        w, lines, heat2, _ = _o_step(self, w, lines, trial, p1, rates, xi_w)
        t = trial
        for _ in range(2):
            balance = target - kinetic(j, w, p1) - thermal_energy(t)
            t = (t + balance / (p1.rho * p1.cp)).to(u.dtype)
            p1 = properties(t)
        net = dt * grid.dx * (q - top.squeeze(-1)).sum(-1)
        ledger = Ledger(net, heat1 / temp + heat2 / trial, heat1 + heat2, top.squeeze(-1))
        return state(j, w, t, lines, p1), ledger

    def forward(self, u, q, bath, *, xi_w=None):
        return self.step(u, q, bath, xi_w=xi_w)[0]

    def advance(
        self, latent: Latent, q: Tensor, bath: Tensor, codec: WallAutoencoder, *, xi_w=None
    ):
        """Advance compressed fields without access to future fine temperatures."""
        u = unpack(latent.z, bath)
        updated, ledger = self.step(u, codec.flux(q), bath, xi_w=xi_w)
        delta = codec.up.spectral((updated[:, 4, :, :1] - u[:, 4, :, :1]), wall=True)
        return Latent(pack(updated, bath), latent.wall + delta.squeeze(-1), q), ledger
