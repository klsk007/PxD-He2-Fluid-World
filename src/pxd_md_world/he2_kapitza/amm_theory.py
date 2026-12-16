"""Khalatnikov acoustic mismatch reference for a flat metal / He II interface.

The ideal 3D Debye continuum assumes small liquid/solid acoustic impedance
and sound-speed ratios and thermalized Rayleigh waves. It omits roughness,
rotons, anisotropy, and any superconductivity correction for Nb.

I. M. Khalatnikov, Zh. Eksp. Teor. Fiz. 22, 687 (1952). For the normalization
and separation of bulk and surface waves see N. S. Snyder, NBS TN 385,
Eq. (6), https://nvlpubs.nist.gov/nistpubs/Legacy/TN/nbstechnicalnote385.pdf
"""

from functools import lru_cache
from math import pi, sqrt

import numpy as np
from torch import Tensor

_KB = 1.380649e-23  # J/K
_H = 6.62607015e-34  # J s, Planck constant
_HE_IMPEDANCE = 145.0 * 238.0  # nominal low-T density [kg/m³] × first sound [m/s]

# Nominal bulk density [kg/m³] and room-temperature longitudinal and
# transverse speeds [m/s], held fixed for this isotropic reference.
# M. de Podesta, Understanding the Properties of Matter, Tables 7.2 and 7.9.
# https://www.ge.infn.it/apetrolini/FisGen/MDePodesta-AllTables.pdf
_METALS = {"Cu": (8933.0, 4759.0, 2325.0), "Nb": (8578.0, 5068.0, 2092.0)}


def _angular_factor(r: float) -> float:
    """Integrate the free-surface normal admittance, r = c_t / c_l.

    In s = (k_parallel c_t / omega)^2 the angular factor is the real
    admittance integrated over ds, i.e. half of xi_perp for a point load
    in Persson et al., https://doi.org/10.1103/PhysRevB.59.11777, Eq. (23).
    """
    # Split at the longitudinal threshold. The sin² substitution removes
    # square-root endpoints from both quadratures over propagating modes.
    nodes, weights = np.polynomial.legendre.leggauss(64)
    theta = (nodes + 1) * (pi / 4)
    bulk = 0.0
    for lo, hi in ((0.0, r**2), (r**2, 1.0)):
        s = lo + (hi - lo) * np.sin(theta) ** 2
        ds = (hi - lo) * np.sin(2 * theta) * (pi / 4)
        p = np.sqrt(r**2 - s + 0j)
        admittance = p / ((2 * s - 1) ** 2 + 4 * s * p * np.sqrt(1 - s))
        bulk += float(weights @ (ds * admittance.real))

    # Above s=1 only the Rayleigh pole contributes. Integrate its residue
    # analytically, avoiding a numerical broadening parameter.
    lo, hi = 1.0, 2.0
    for _ in range(54):
        root = (lo + hi) / 2
        a, b = sqrt(root - r**2), sqrt(root - 1)
        if (2 * root - 1) ** 2 > 4 * root * a * b:
            lo = root
        else:
            hi = root
    derivative = 4 * (2 * root - 1) - 4 * a * b - 2 * root * (a / b + b / a)
    rayleigh = pi * a / abs(derivative)
    return bulk + rayleigh


@lru_cache(maxsize=2)
def _coefficient(material: str) -> float:
    """Return h_K/T³ [W m⁻² K⁻⁴]."""
    if material not in _METALS:
        raise ValueError("material must be 'Cu' or 'Nb'")
    density, cl, ct = _METALS[material]
    prefactor = (16 * pi**5 / 15) * _KB**4 / _H**3
    return prefactor * _HE_IMPEDANCE * _angular_factor(ct / cl) / (density * ct**3)


def amm_conductance(T: float | Tensor, material: str = "Cu") -> float | Tensor:
    """Differential conductance [W m⁻² K⁻¹] at temperature T [K]."""
    return _coefficient(material) * T**3


def amm_flux(tw: float | Tensor, the: float | Tensor, material: str = "Cu") -> float | Tensor:
    """Wall-to-liquid heat flux [W m⁻²] integrated from the [K] to tw [K]."""
    # Factor the fourth-power difference to retain accuracy near equilibrium.
    return (_coefficient(material) / 4) * (tw - the) * (tw + the) * (tw**2 + the**2)
