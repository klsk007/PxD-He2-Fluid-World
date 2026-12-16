"""Saturated-vapor-pressure He II model in SI units.

The seven rows from 1.50 K up are the engineering anchors from
HE2_WALL_HEAT_TRANSFER_SPEC.md. They approximate Donnelly & Barenghi,
J. Phys. Chem. Ref. Data 27, 1217 (1998), doi:10.1063/1.556028.
For example B(1.90 K) is 1.11 in the specification and 0.980 in Table 11.3.
The 1.30 K endpoint uses their density, normal fraction, entropy, molar
heat capacity converted to J/(kg K), viscosity and B. A_GM there is a
log-linear continuation from 1.50 and 1.70 K.
"""

from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

T_LAMBDA = 2.1768  # K
KAPPA = 9.97e-8  # m^2/s

# T, rho, rho_n/rho, s, cp, eta_n, A_GM, B
ANCHORS = (
    (1.30, 145.1215, 0.045, 85.21, 2.057 / 0.004002602, 1.527e-6, 500**2 / 700, 1.526),
    (1.50, 145.2, 0.111, 198, 1120, 1.38e-6, 500, 1.13),
    (1.70, 145.3, 0.228, 395, 2120, 1.32e-6, 700, 1.07),
    (1.80, 145.4, 0.313, 535, 2810, 1.35e-6, 850, 1.07),
    (1.90, 145.5, 0.420, 720, 3790, 1.39e-6, 1150, 1.11),
    (2.00, 145.7, 0.553, 944, 5180, 1.54e-6, 1500, 1.24),
    (2.10, 145.9, 0.741, 1227, 7510, 1.82e-6, 2500, 1.65),
    (2.15, 146.1, 0.880, 1420, 9900, 2.10e-6, 4500, 2.50),
)
# Independent comparison series, Tables 4.3 and 2.4 at the temperatures above.
DB_SECOND_SOUND = (19.00, 20.03, 20.33, 19.90, 18.83, 16.78, 12.69, 8.492)
DB_NORMAL_FRACTION = (0.045, 0.111, 0.229, 0.313, 0.420, 0.553, 0.741, 0.872)


class He2Properties(NamedTuple):
    rho: Tensor
    fraction: Tensor
    s: Tensor
    cp: Tensor
    eta: Tensor
    a_gm: Tensor
    b: Tensor
    rho_n: Tensor
    rho_s: Tensor
    c2: Tensor


def _natural_splines():
    """Solve the shared C² interpolation system once for all seven columns."""
    table = np.asarray(ANCHORS)
    t, values = table[:, 0], table[:, 1:]
    h = np.diff(t)
    slopes = np.diff(values, axis=0) / h[:, None]
    system = np.diag(2 * (h[1:] + h[:-1]))
    system += np.diag(h[1:-1], 1) + np.diag(h[1:-1], -1)
    second = np.zeros_like(values)
    second[1:-1] = np.linalg.solve(system, 6 * np.diff(slopes, axis=0))
    linear = slopes - h[:, None] * (2 * second[:-1] + second[1:]) / 6
    cubic = np.diff(second, axis=0) / (6 * h[:, None])
    coeff = np.stack((values[:-1], linear, second[:-1] / 2, cubic), axis=1)
    return t, coeff


def _primitive(column: int):
    """Integrate the degree-six product rho * column exactly on each interval."""
    # Extra end intervals implement continuous linear extrapolation.
    result = np.zeros((len(ANCHORS) + 1, 8))
    result[0, 1] = ANCHORS[0][1] * ANCHORS[0][column + 1]
    result[-1, 1] = ANCHORS[-1][1] * ANCHORS[-1][column + 1]
    for i, (h, c) in enumerate(zip(np.diff(_KNOTS), _COEFF), start=1):
        result[i, 1:] = np.convolve(c[:, 0], c[:, column]) / np.arange(1, 8)
        result[i + 1, 0] = np.polynomial.polynomial.polyval(h, result[i])
    return result


_KNOTS, _COEFF = _natural_splines()
_ENERGY, _PRESSURE = _primitive(3), _primitive(2)


@lru_cache(maxsize=16)
def _tables(device: torch.device, dtype: torch.dtype):
    # Constants can be shared by no-grad evaluation and later training.
    with torch.inference_mode(False):
        return tuple(
            torch.tensor(x, device=device, dtype=dtype)
            for x in (_KNOTS, _COEFF, np.r_[_KNOTS[0], _KNOTS], _ENERGY, _PRESSURE)
        )


def _temperature(t: float | Tensor) -> Tensor:
    if isinstance(t, Tensor) and t.is_floating_point():
        return t
    return torch.as_tensor(t, dtype=torch.float64)


def properties(T: float | Tensor) -> He2Properties:
    """Evaluate all fields at once, preserving input shape, device and precision.

    Outside [1.30, 2.15] K freeze coefficients for onset diagnostics.
    This continuation does not describe helium I.
    """
    t = _temperature(T).clamp(ANCHORS[0][0], ANCHORS[-1][0]).contiguous()
    knots, coeff, *_ = _tables(t.device, t.dtype)
    index = torch.bucketize(t, knots[1:-1], right=True)
    dt = (t - knots[index]).unsqueeze(-1)
    a, b, c, d = coeff[index].unbind(-2)
    fields = torch.addcmul(a, dt, torch.addcmul(b, dt, torch.addcmul(c, dt, d)))
    rho, fraction, s, cp, eta, a_gm, mutual_b = fields.unbind(-1)
    rho_n = rho * fraction
    rho_s = rho - rho_n
    c2 = torch.sqrt(rho_s * s.square() * t / (rho_n * cp))
    return He2Properties(rho, fraction, s, cp, eta, a_gm, mutual_b, rho_n, rho_s, c2)


def second_sound(T: float | Tensor) -> Tensor:
    """Landau second-sound speed in m/s."""
    return properties(T).c2


def _integral(t: float | Tensor, *, pressure: bool) -> Tensor:
    x = _temperature(t).double().contiguous()
    knots, _, origin, e, p = _tables(x.device, x.dtype)
    i = torch.bucketize(x, knots)
    dt = x - origin[i]
    cols = (p if pressure else e)[i].unbind(-1)
    value = cols[-1]
    for col in reversed(cols[:-1]):
        value = torch.addcmul(col, dt, value)
    return value


def thermal_energy(T: float | Tensor) -> Tensor:
    """Volumetric enthalpy relative to 1.30 K in J/m³, dE/dT = rho cp."""
    return _integral(T, pressure=False)


def fountain_pressure(T: float | Tensor, T0: float | Tensor) -> Tensor:
    """London pressure difference p(T) - p(T0) in Pa along a superleak."""
    return _integral(T, pressure=True) - _integral(T0, pressure=True)


def vinen_coefficients(props: He2Properties, beta: float = KAPPA) -> tuple[Tensor, Tensor]:
    """Choose alpha/beta so Vinen equilibrium gives exactly the GM force.

    The GM data fix only the ratio. The default decay scale is one kappa.
    """
    beta_v = torch.full_like(props.rho, beta)
    alpha_v = beta_v * torch.sqrt(3 * props.rho * props.a_gm / (KAPPA * props.b))
    return alpha_v, beta_v


def wall_temperature(
    T: float | Tensor, q: float | Tensor, a_k: float = 600.0, n: float = 3.2
) -> Tensor:
    """Solid-side temperature in K for imposed heat flux q in W/m²."""
    t = _temperature(T)
    return t + t * torch.expm1(torch.log1p(q / (a_k * t.pow(n))) / n)


def kapitza_flux(
    Tw: float | Tensor, T: float | Tensor, a_k: float = 600.0, n: float = 3.2
) -> Tensor:
    """Kapitza heat flux in W/m², evaluated without subtracting near-equal powers."""
    t = _temperature(T)
    return a_k * t.pow(n) * torch.expm1(n * torch.log1p((Tw - t) / t))
