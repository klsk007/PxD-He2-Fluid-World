"""Differentiable SVP closure from 1.30 to 4.20 K in SI units.

Retain the Milestone 1 cubics through 2.15 K. The extension uses the
engineering anchors and finite lambda peak specified for Milestone 2.
It is a regularization for dynamics, not a fit to the critical singularity.
"""

from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from . import properties_he2 as he2
from .properties_he2 import (
    KAPPA as KAPPA,
    T_LAMBDA as T_LAMBDA,
    kapitza_flux as kapitza_flux,
    vinen_coefficients as vinen_coefficients,
    wall_temperature as wall_temperature,
)

DELTA_LAMBDA = 0.004

# T, rho, cp, eta, k. Continue k below lambda for use with the Fourier weight.
HE_I_ANCHORS = (
    (2.20, 146.1, 4300, 3.15e-6, 0.0155),
    (2.50, 144.8, 2280, 3.60e-6, 0.0165),
    (3.00, 141.2, 2490, 3.65e-6, 0.0180),
    (3.50, 136.0, 3050, 3.45e-6, 0.0190),
    (4.20, 125.1, 4480, 3.17e-6, 0.0196),
)


class HeliumProperties(NamedTuple):
    rho: Tensor
    fraction: Tensor  # normal fraction, as in properties_he2
    s: Tensor
    cp: Tensor
    eta: Tensor
    a_gm: Tensor
    b: Tensor
    rho_n: Tensor
    rho_s: Tensor
    c2: Tensor
    k: Tensor
    f_s: Tensor


class WallPartition(NamedTuple):
    counterflow: Tensor
    fourier: Tensor
    vn: Tensor
    vs: Tensor


def _splines():
    """Join the low-temperature natural spline to C¹ Hermite intervals."""
    # Columns rho, raw normal fraction, s, cp, eta, A_GM, B, k.
    # The *raw* fraction stays below 1. The 4 mK ramp acts on sqrt(f_s)
    # separately, so both f_s and c2 go to zero with zero slope.
    low = np.pad(he2._COEFF, ((0, 0), (0, 0), (0, 1)))
    low[:, 0, -1] = HE_I_ANCHORS[0][-1]
    t = np.array([he2.ANCHORS[-1][0], T_LAMBDA, *(r[0] for r in HE_I_ANCHORS)])
    v = np.array(
        [
            [*he2.ANCHORS[-1][1:], low[0, 0, -1]],
            [146.18, 0.982, 0, 11500, 2.65e-6, 5500, 3.0, 0.0155],
            *([rho, 0.982, 0, cp, eta, 5500, 3.0, k] for _, rho, cp, eta, k in HE_I_ANCHORS),
        ]
    )
    # Hold the positive mutual-friction coefficients fixed in the normal
    # phase. They multiply vanishing superfluid flux. Use shape-preserving
    # slopes at new interior nodes and match the low spline's end tangent.
    h = np.diff(t)[:, None]
    slopes = np.diff(v, axis=0) / h
    left, right = slopes[:-1], slopes[1:]
    tangent = np.zeros_like(v)
    np.divide(2 * left * right, left + right, out=tangent[1:-1], where=left * right > 0)
    _, b, c, d = low[-1]
    dt = he2.ANCHORS[-1][0] - he2.ANCHORS[-2][0]
    tangent[0] = b + dt * (2 * c + 3 * dt * d)

    def hermite():
        secant = np.diff(v, axis=0) / h
        c = (3 * secant - 2 * tangent[:-1] - tangent[1:]) / h
        d = (tangent[:-1] + tangent[1:] - 2 * secant) / h**2
        return np.stack((v[:-1], tangent[:-1], c, d), axis=1)

    # Anchor the entropy continuation by integrating cp/T with Gauss quadrature.
    x, w = np.polynomial.legendre.leggauss(8)
    z = h * (x + 1) / 2
    a, b, c, d = np.split(hermite()[:, :, 3], 4, axis=1)
    cp = a + z * (b + z * (c + z * d))
    v[1:, 2] = v[0, 2] + np.cumsum((h / 2 * cp / (t[:-1, None] + z)) @ w)
    tangent[1:-1, 2] = v[1:-1, 3] / t[1:-1]
    knots = np.r_[he2._KNOTS, t[1:]]
    coeff = np.concatenate((low, hermite()))

    # Exact primitive of the piecewise degree-six volumetric heat capacity.
    energy = np.zeros((len(knots) + 1, 8))
    energy[0, 1] = low[0, 0, 0] * low[0, 0, 3]
    energy[-1, 1] = v[-1, 0] * v[-1, 3]
    for i, (dx, poly) in enumerate(zip(np.diff(knots), coeff), start=1):
        energy[i, 1:] = np.convolve(poly[:, 0], poly[:, 3]) / np.arange(1, 8)
        energy[i + 1, 0] = np.polynomial.polynomial.polyval(dx, energy[i])
    return knots, coeff, energy


_KNOTS, _COEFF, _ENERGY = _splines()


@lru_cache(maxsize=16)
def _tables(device, dtype):
    with torch.inference_mode(False):
        return tuple(
            torch.tensor(x, device=device, dtype=dtype)
            for x in (_KNOTS, _COEFF, np.r_[_KNOTS[0], _KNOTS], _ENERGY)
        )


def _ramp(t: Tensor, width: float) -> Tensor:
    x = ((T_LAMBDA - t) / width).clamp(0, 1)
    return x.square() * (3 - 2 * x)


def properties(T: float | Tensor) -> HeliumProperties:
    """Evaluate the fields together, freezing coefficients outside the table."""
    t = he2._temperature(T).clamp(_KNOTS[0], _KNOTS[-1]).contiguous()
    knots, coeff, *_ = _tables(t.device, t.dtype)
    i = torch.bucketize(t, knots[1:-1], right=True)
    dt = (t - knots[i]).unsqueeze(-1)
    a, b, c, d = coeff[i].unbind(-2)
    fields = torch.addcmul(a, dt, torch.addcmul(b, dt, torch.addcmul(c, dt, d)))
    rho, raw, s, cp, eta, a_gm, mutual_b, k = fields.unbind(-1)
    gate = _ramp(t, DELTA_LAMBDA)
    f_s = (1 - raw) * gate.square()
    fraction = 1 - f_s
    # Factor out the gate before sqrt to avoid an infinite adjoint at lambda.
    c2 = gate * torch.sqrt((1 - raw) * s.square() * t / (fraction * cp))
    return HeliumProperties(
        rho, fraction, s, cp, eta, a_gm, mutual_b, rho * fraction, rho * f_s, c2, k, f_s
    )


def second_sound(T: float | Tensor) -> Tensor:
    return properties(T).c2


def thermal_energy(T: float | Tensor) -> Tensor:
    """J/m³ relative to 1.30 K, with linear continuation and dE/dT = rho cp."""
    t = he2._temperature(T).double().contiguous()
    knots, _, origin, energy = _tables(t.device, t.dtype)
    i = torch.bucketize(t, knots)
    dt = t - origin[i]
    cols = energy[i].unbind(-1)
    value = cols[-1]
    for col in reversed(cols[:-1]):
        value = torch.addcmul(col, dt, value)
    return value


def alpha_sf(T: float | Tensor) -> Tensor:
    """Fraction of prescribed wall flux carried by injected counterflow."""
    t = he2._temperature(T)
    return _ramp(t, 0.010) * _ramp(t, DELTA_LAMBDA).square()


def wall_partition(T: float | Tensor, q: float | Tensor) -> WallPartition:
    """Heat fluxes and wall-normal velocities, with zero net mass flux.

    The common squared gate cancels in alpha_sf / f_s. The remaining
    10 mK ramp gives a zero limit for vs, so no density floor is needed.
    """
    t = he2._temperature(T)
    p = properties(t)
    counterflow = alpha_sf(t) * q
    vn = counterflow / (p.rho * p.s * t)
    vs = -p.fraction * vn / torch.where(p.f_s > 0, p.f_s, 1.0)
    return WallPartition(counterflow, q - counterflow, vn, vs)
