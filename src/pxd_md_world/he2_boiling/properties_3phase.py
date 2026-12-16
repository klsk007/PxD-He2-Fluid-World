"""SI engineering closures for liquid, saturated vapor and diffuse mixtures.

The numerical vapor density is regularized independently of the saturation
curve and latent heat. In particular, it must not be used to infer h_fg from
the Clapeyron slope. Liquid coefficients freeze above the last 4.20 K knot.
"""

from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from ..he2_wall_ht import properties_cross_lambda as liquid_he
from ..he2_wall_ht.properties_cross_lambda import (
    T_LAMBDA as T_LAMBDA,
    HeliumProperties,
    WallPartition,
)

SIGMA_ST = 3.0e-4  # N/m
K_V = 0.0095  # W/(m K)
ETA_V = 1.15e-6  # Pa s
CP_V = 5193.0  # J/(kg K), constant monatomic vapor approximation
P_ATM = 101300.0
SATURATION_ANCHORS = ((2300.0, 1.90), (5040.0, 2.177), (24000.0, 3.0), (P_ATM, 4.222))

# Generalize constant-latent-heat Clausius–Clapeyron (linear in log P)
# to a monotone cubic in the same coordinates, passing through all anchors.
_P, _T = np.array(SATURATION_ANCHORS).T
_A, _B, _C, _D = np.linalg.solve(np.vander(np.log(_P / _P[0]), 4, increasing=True), 1 / _T).tolist()


class MixtureProperties(NamedTuple):
    rho: Tensor
    rho_l: Tensor
    rho_v: Tensor
    f_s: Tensor
    cp: Tensor
    eta: Tensor
    k: Tensor
    s: Tensor
    c2: Tensor
    b: Tensor
    tsat: Tensor
    h_fg: Tensor
    a_gm: Tensor

    @property
    def fraction(self):
        return 1.0 - self.f_s

    @property
    def rho_s(self):
        return self.rho * self.f_s

    @property
    def rho_n(self):
        return self.rho * self.fraction


def _float(x: float | Tensor) -> Tensor:
    if isinstance(x, Tensor) and x.is_floating_point():
        return x
    return torch.as_tensor(x, dtype=torch.float64)


def _broadcast(*args: float | Tensor) -> tuple[Tensor, ...]:
    # Move Python constants to the field device before expanding scalar inputs.
    ref = next((x for x in args if isinstance(x, Tensor) and x.is_floating_point()), None)
    if ref is None:
        return torch.broadcast_tensors(*map(_float, args))
    return torch.broadcast_tensors(
        *(torch.as_tensor(x, dtype=ref.dtype, device=ref.device) for x in args)
    )


def _smoothstep(x: Tensor) -> Tensor:
    z = x.clamp(0.0, 1.0)
    return z.square() * (3.0 - 2.0 * z)


def saturation_temperature(P: float | Tensor) -> Tensor:
    """Tsat [K] for P [Pa]. Restrict extrapolation to the monotone branch."""
    x = torch.log(_float(P).clamp(50.0, 230000.0) / 2300.0)
    return (_A + x * (_B + x * (_C + x * _D))).reciprocal()


def saturation_pressure(T: float | Tensor) -> Tensor:
    """Psat [Pa] from the same fit, using differentiable Newton inversion."""
    y = _float(T).clamp(1.25, 5.2).reciprocal() - _A
    x = y / _B
    for _ in range(5):
        f = x * (_B + x * (_C + x * _D)) - y
        x = x - f / (_B + x * (2 * _C + x * (3 * _D)))
    return 2300.0 * torch.exp(x)


def vapor_density(P: float | Tensor) -> Tensor:
    """C¹ regularization [kg/m³], giving 7.4 ≤ rho_l(T)/rho_v(P) ≤ 25.

    Use the low-pressure floor through the 3 K anchor, with a smooth
    transition to the specified atmospheric value over the final interval.
    """
    weight = _smoothstep((_float(P) - 24000.0) / (P_ATM - 24000.0))
    return 5.85 + (16.9 - 5.85) * weight


def latent_heat(Tsat: float | Tensor) -> Tensor:
    """Saturated h_fg [J/kg], independent of the density-ratio cap."""
    return 23600.0 - 2900.0 * _smoothstep((_float(Tsat) - 1.9) / (4.222 - 1.9))


def mix(
    liquid: HeliumProperties, phi: Tensor, rho_v: Tensor, tsat: Tensor, h_fg: Tensor
) -> MixtureProperties:
    """Blend using precomputed vapor fields, e.g. per hydrostatic column.

    The effective fraction weights the counterflow mode. Its specific
    entropy s and friction coefficients are the liquid values. The heat
    capacity is mass specific so that rho*cp is volume additive.
    """
    vapor = (1 - phi) * rho_v
    fluid = phi * liquid.rho
    rho = fluid + vapor
    return MixtureProperties(
        rho,
        liquid.rho,
        rho_v,
        phi * liquid.f_s,
        (fluid * liquid.cp + vapor * CP_V) / rho,
        phi * liquid.eta + (1 - phi) * ETA_V,
        phi * liquid.k + (1 - phi) * K_V,
        liquid.s,
        phi * liquid.c2,
        liquid.b,
        tsat,
        h_fg,
        liquid.a_gm,
    )


def properties(T: float | Tensor, phi: float | Tensor, P: float | Tensor) -> MixtureProperties:
    """Mixture at T [K], liquid volume fraction phi and pressure P [Pa]."""
    t, fraction, pressure = _broadcast(T, phi, P)
    sat = saturation_temperature(pressure)
    return mix(liquid_he.properties(t), fraction, vapor_density(pressure), sat, latent_heat(sat))


def alpha_sf(T: float | Tensor, phi: float | Tensor) -> Tensor:
    """Counterflow share of prescribed heat, with a C¹ cutoff at dryout."""
    return _smoothstep(_float(phi)) * liquid_he.alpha_sf(T)


def wall_partition(
    T: float | Tensor, phi: float | Tensor, q: float | Tensor, P: float | Tensor = P_ATM
) -> WallPartition:
    """Split heat [W/m²] with rho_n vn + rho_s vs = 0 at the wall."""
    t, fraction, flux, pressure = _broadcast(T, phi, q, P)
    p = properties(t, fraction, pressure)
    counterflow = alpha_sf(t, fraction) * flux
    vn = counterflow / (p.rho * p.s * t)
    # The squared cutoff factors in alpha_sf cancel the vanishing f_s.
    vs = -p.fraction * vn / torch.where(p.f_s > 0.0, p.f_s, 1.0)
    return WallPartition(counterflow, flux - counterflow, vn, vs)
