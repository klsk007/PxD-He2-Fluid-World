"""Reciprocal wall-to-liquid heat fluxes, with temperatures in K and q in W/m²."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn.functional import softplus

ROTON_GAP_K = 8.65
_T_REF = 2.0


def _secants(tw: Tensor, t_he: Tensor) -> tuple[Tensor, Tensor]:
    """Exact kernel averages, including the differential limit at equal T.

    In x = T/T_ref the primitives are x^p/p and
    x^p exp[d(1-1/x)] / (p+d), p = 1, 2, 4 and d = gap/T_ref.
    Every derivative is positive for x > 0, and is unity at T_ref.
    The latter derivative includes the Boltzmann factor exp(-gap/T).
    Factor the power differences and use expm1 near equilibrium.
    """
    x, y = tw / _T_REF, t_he / _T_REF
    d = ROTON_GAP_K / _T_REF
    lo, hi = torch.minimum(x, y), torch.maximum(x, y)
    delta = hi - lo
    # At zero temperature the activated primitive vanishes by continuity.
    product = (lo * hi).clamp_min(1e-12)
    drop = -torch.expm1(-d * delta / product)
    slope = torch.where(delta == 0, d / product, drop / delta.masked_fill(delta == 0, 1))
    activation = torch.exp(d - d / hi.clamp_min(1e-12))
    s2 = x + y
    s4 = s2 * (x.square() + y.square())
    acoustic = torch.stack((torch.ones_like(x), s2 / 2, s4 / 4), dim=-1)
    activated = torch.stack(
        (
            (1 + lo * slope) / (1 + d),
            (s2 + lo.square() * slope) / (2 + d),
            (s4 + lo.pow(4) * slope) / (4 + d),
        ),
        dim=-1,
    )
    return acoustic, activation[..., None] * activated


class _Interface(nn.Module):
    def __init__(self, scale: float):
        super().__init__()
        if not 0 < scale < math.inf:
            raise ValueError("Expected a finite positive conductance scale in W/m²/K")
        self.register_buffer("scale", torch.tensor(float(scale), dtype=torch.float64))

    def _inputs(self, *values):
        return torch.broadcast_tensors(
            *(torch.as_tensor(v, device=self.scale.device, dtype=self.scale.dtype) for v in values)
        )


class KapitzaInterfaceLWM(_Interface):
    """Positive differential conductance integrated from T_He to T_w.

    Temperatures and adsorption well depth (epsilon_ads/k_B) use kelvins,
    sigma_rough is the RMS height in Å. Parameters depend only on surface
    properties. Integration therefore guarantees strict monotonicity even
    for cooling, where multiplying a midpoint kernel by ΔT need not.
    The adsorption and roughness gates vanish on their respective controls.
    """

    def __init__(self, scale: float = 1e4):
        super().__init__(scale)
        self.phonon = nn.Parameter(torch.zeros(3, dtype=torch.float64))
        self.adsorption = nn.Sequential(nn.Linear(1, 2), nn.Tanh(), nn.Linear(2, 3)).double()
        self.roton = nn.Sequential(nn.Linear(2, 2), nn.Tanh(), nn.Linear(2, 3)).double()

    def channels(self, tw, t_he, epsilon_ads=0.0, sigma_rough=0.0) -> Tensor:
        """Secant conductances [..., phonon / layer / roton] in W/m²/K."""
        tw, t_he, eps, rough = self._inputs(tw, t_he, epsilon_ads, sigma_rough)
        e, s = eps.clamp_min(0) / 100, rough / 0.35
        acoustic, activated = _secants(tw, t_he)
        ph = softplus(self.phonon) + torch.finfo(tw.dtype).eps
        ads = softplus(self.adsorption(e[..., None]))
        rot = softplus(self.roton(torch.stack((e, s), dim=-1)))
        return self.scale * torch.stack(
            (
                (acoustic * ph).mean(-1),
                e * (acoustic * ads).mean(-1),
                s.square() * (activated * rot).mean(-1),
            ),
            dim=-1,
        )

    def fractions(self, tw, t_he, epsilon_ads=0.0, sigma_rough=0.0) -> Tensor:
        g = self.channels(tw, t_he, epsilon_ads, sigma_rough)
        return g / g.sum(-1, keepdim=True)

    def conductance(self, tw, t_he, epsilon_ads=0.0, sigma_rough=0.0) -> Tensor:
        return self.channels(tw, t_he, epsilon_ads, sigma_rough).sum(-1)

    def forward(self, tw, t_he, epsilon_ads=0.0, sigma_rough=0.0) -> Tensor:
        tw, t_he = self._inputs(tw, t_he)
        return (tw - t_he) * self.conductance(tw, t_he, epsilon_ads, sigma_rough)


class UnconstrainedKapitzaBaseline(_Interface):
    """Direct flux MLP. Both models have 31 trainable scalars."""

    def __init__(self, scale: float = 1e4):
        super().__init__(scale)
        self.net = nn.Sequential(nn.Linear(4, 5), nn.Tanh(), nn.Linear(5, 1)).double()

    def forward(self, tw, t_he, epsilon_ads=0.0, sigma_rough=0.0) -> Tensor:
        tw, t_he, eps, rough = self._inputs(tw, t_he, epsilon_ads, sigma_rough)
        x = torch.stack(((tw - 1.9) / 0.5, (t_he - 1.8) / 0.5, eps / 100, rough / 0.35), -1)
        return self.scale * self.net(x).squeeze(-1)
