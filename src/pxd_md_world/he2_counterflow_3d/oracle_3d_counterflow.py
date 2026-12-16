"""Periodic two-fluid solver. Fields are (..., x, y, z) and (..., 3, x, y, z).

Units: c = ħ = m₄ = ξ = bulk number density = 1, ξ = ħ/(m₄ c).
Use physical_units() to convert to the superfluid package convention. This
is a local GPE, without that package's nonlocal roton kernel. Density ratios
are tabulated data. The effective viscosity and damping scale are model
parameters, not fits to measured transition velocities.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn

from ..superfluid import ANGSTROM_PER_FS_TO_M_S, HBAR_EV_FS, KINETIC_EV_A2, RHO0, T_LAMBDA_K
from .diagnostics_t1t2 import current

XYZ = (-3, -2, -1)

# Donnelly & Barenghi, JPCRD 27 (1998), table 2.4, doi:10.1063/1.556028
# https://darkwing.uoregon.edu/~rjd/vapor3.htm
_NORMAL = (
    0.111,
    0.135,
    0.162,
    0.193,
    0.229,
    0.268,
    0.313,
    0.364,
    0.420,
    0.482,
    0.553,
    0.638,
    0.741,
)


def physical_units():
    """One dimensionless unit in Å, fs, eV, Å⁻³ and m/s, using c = 238 m/s."""
    speed = 238.0 / ANGSTROM_PER_FS_TO_M_S
    xi = 2 * KINETIC_EV_A2 / (HBAR_EV_FS * speed)
    return dict(
        xi_A=xi,
        time_fs=xi / speed,
        energy_eV=HBAR_EV_FS * speed / xi,
        density_A3=RHO0,
        speed_m_s=238.0,
    )


def normal_fraction(temperature: float) -> float:
    """Linear interpolation between SVP normal fractions at 0.05 K intervals."""
    if not 1.50 <= temperature <= 2.10:
        raise ValueError("Temperature outside the 1.50–2.10 K table")
    return float(np.interp(temperature, np.linspace(1.5, 2.1, len(_NORMAL)), _NORMAL))


def vortex_ring(n: int, L: float, radius=3.2, axis=0, center=None, *, device=None) -> Tensor:
    """A unit-winding ring with a smooth periodic continuation and mean density 1.

    The quadratic zero is circular near the core. Blend to a constant away
    from it to avoid a second sheet of vorticity at the periodic seam.
    """
    if not 0 < radius < 0.4 * L or axis not in (0, 1, 2):
        raise ValueError("Expected radius in (0, 0.4 L) and axis in {0, 1, 2}")
    if center is None:
        center = [L * (0.5 - 0.5 / n)] * 3
    a = torch.arange(n, device=device, dtype=torch.float64) * (L / n)
    xyz = torch.meshgrid(*[(a - c + L / 2) % L - L / 2 for c in center], indexing="ij")
    r2 = sum(x.square() for x in xyz)
    core = (r2 - radius**2) / (2 * radius) - 1j * xyz[axis]
    edge = ((r2.sqrt() - 0.4 * L) / (0.1 * L)).clamp(0, 1)
    blend = edge.square() * (3 - 2 * edge)
    psi = torch.tanh(core.abs()) * torch.exp(1j * core.angle() * (1 - blend))
    return psi * psi.abs().square().mean().rsqrt()


def _fft(x):
    return torch.fft.fftn(x, dim=XYZ)


def _ifft(x):
    return torch.fft.ifftn(x, dim=XYZ)


def _mean(x):
    return x.mean(XYZ, keepdim=True)


def _density(z):
    return z.real.square() + z.imag.square()


def _normalize(z, number):
    return z * (number / _mean(_density(z)).clamp_min(torch.finfo(z.real.dtype).tiny)).sqrt()


def _dot(a, b):
    return (a * b).sum(-4)


class Counterflow3DOracle(nn.Module):
    """O–S–O step, with no drive by default. Use .to(device) before stepping.

    A scalar drive or one value per batch member prescribes the *relative*
    speed along x. The mean superfluid velocity is the particle-weighted
    velocity ⟨j⟩/⟨ρ⟩. In the static control only the spatially uniform bath
    is prescribed, with no reaction or NS evolution.
    """

    def __init__(
        self, n=16, L=16.0, dt=0.02, temperature=1.85, two_way=True, *, nu=0.08, gamma0=0.45
    ):
        super().__init__()
        if n < 4 or not (
            0 < dt < math.inf and 0 < L < math.inf and 0 <= nu < math.inf and 0 <= gamma0 < math.inf
        ):
            raise ValueError("Invalid grid, step, viscosity or damping")
        self.n, self.L, self.dt, self.two_way = n, L, dt, two_way
        self.temperature, self.nu, self.gamma0 = temperature, nu, gamma0
        self.rho_n = normal_fraction(temperature)
        self.rho_s = 1 - self.rho_n
        self.gamma = gamma0 * (temperature / T_LAMBDA_K) ** 4
        m = torch.fft.fftfreq(n, d=1 / n, dtype=torch.float64)
        modes = torch.stack(torch.meshgrid(m, m, m, indexing="ij"))
        k = modes * (2 * math.pi / L)
        k2 = k.square().sum(0)
        # Strict 2/3 rule excludes self-aliasing triads exactly at n/3.
        keep = 3 * modes.abs().amax(0) < n
        for name, value in dict(
            k=k,
            k2=k2,
            ik=1j * k,
            keep=keep,
            k_over_k2=k / torch.where(k2 > 0, k2, 1.0),
            kinetic=torch.exp(-0.5j * dt * k2),
            visc=0.5 * dt * nu * k2,
            ex=k.new_tensor([1, 0, 0]),
        ).items():
            self.register_buffer(name, value, persistent=False)

    def _project_hat(self, h):
        return (h - self.k_over_k2 * _dot(self.k, h).unsqueeze(-4)) * self.keep

    def project(self, v: Tensor) -> Tensor:
        """Helmholtz–Hodge projection onto resolved solenoidal modes, retaining DC."""
        return _ifft(self._project_hat(_fft(v))).real

    def mean_superflow(self, psi):
        return current(psi, self.L).mean(XYZ) / _density(psi).mean(XYZ).unsqueeze(-1)

    def momentum(self, psi, v):
        """Volume integral of ρ_s j + ρ_n v in units of total bulk density."""
        return self.L**3 * (self.rho_s * current(psi, self.L).mean(XYZ) + self.rho_n * v.mean(XYZ))

    def _gradient(self, z):
        return _ifft(self.ik * _fft(z).unsqueeze(-4))

    def _mobility(self, rho, grad, j, v):
        return self.gamma

    def _friction(self, z, v):
        h = _fft(z)
        grad = _ifft(self.ik * h.unsqueeze(-4))
        j = (z.conj().unsqueeze(-4) * grad).imag
        rho = _density(z)
        mobility = self._mobility(rho, grad, j, v)
        b = _ifft(0.5 * self.k2 * h) + (rho - 1) * z + 1j * _dot(v, grad)
        # Lagrange multiplier in the mobility metric: Re<z, δz> = 0.
        mu = _mean(mobility * (z.conj() * b).real) / _mean(mobility * rho).clamp_min(1e-30)
        return b - mu * z, mobility, grad, j

    def dissipation(self, psi, v):
        """Positive semidefinite instantaneous projected Onsager quadratic form."""
        force, mobility, _, _ = self._friction(psi, v)
        return 2 * self.rho_s * (mobility * _density(force)).mean(XYZ)

    def _exchange(self, z, v, number):
        force, mobility, grad, j = self._friction(z, v)
        trial = _normalize(z - (0.5 * self.dt) * mobility * force, number)
        new_grad = self._gradient(trial)
        new_j = (trial.conj().unsqueeze(-4) * new_grad).imag
        if not self.two_way:
            return trial, v, j, new_j
        # Apply the *measured* impulse, including the number correction.
        normal = self.project(v - (self.rho_s / self.rho_n) * (new_j - j))
        # Finite-step safeguard: the continuum dissipation identity need
        # not hold exactly on a collocation grid. Reject uphill O proposals
        # sample by sample before any external work is applied.
        de_s = (_density(new_grad) - _density(grad)).sum(-4)
        de_s = de_s + (_density(trial) - 1).square() - (_density(z) - 1).square()
        de_n = _dot(normal - v, normal + v)
        accept = _mean(self.rho_s * de_s + self.rho_n * de_n) <= 0
        return (
            torch.where(accept, trial, z),
            torch.where(accept.unsqueeze(-4), normal, v),
            j,
            torch.where(accept.unsqueeze(-4), new_j, j),
        )

    def _advection(self, h):
        # Rotational (energy-skew) form: P[v × curl v]. Analytically its
        # mean vanishes. Explicitly discard numerical DC at both RK stages.
        omega = _ifft(torch.linalg.cross(self.ik.expand_as(h), h, dim=-4)).real
        rhs = torch.linalg.cross(_ifft(h).real, omega, dim=-4)
        return self._project_hat(_fft(rhs)) * (self.k2 > 0)

    def _ns(self, v):
        h = _fft(v)
        base = (1 - self.visc) * h
        a = self._advection(h)
        pred = (base + self.dt * a) / (1 + self.visc)
        b = self._advection(pred)
        return _ifft(self._project_hat((base + 0.5 * self.dt * (a + b)) / (1 + self.visc))).real

    def _strang(self, z):
        def potential(x):
            return x * torch.exp((-0.5j * self.dt) * (_density(x) - 1))

        return potential(_ifft(self.kinetic * _fft(potential(z))))

    def driven_mean(self, psi, drive):
        speed = torch.as_tensor(drive, dtype=psi.real.dtype, device=psi.device)
        return self.mean_superflow(psi) + speed[..., None] * self.ex

    def forward(self, psi, v, drive=None):
        if psi.shape[-3:] != (self.n,) * 3 or v.shape != (*psi.shape[:-3], 3, *psi.shape[-3:]):
            raise ValueError("Expected ψ (..., n,n,n) and v (...,3,n,n,n) on the solver grid")
        number = _mean(_density(psi))
        if drive is not None:
            target = self.driven_mean(psi, drive)[..., None, None, None]
            v = (v - _mean(v) + target) if self.two_way else target.expand_as(v)
        v0 = _mean(v)
        z, u, j0, _ = self._exchange(psi, v, number)
        z = self._strang(z)
        if self.two_way:
            u = self._ns(u)
        z, u, _, j1 = self._exchange(z, u, number)
        if drive is not None:
            speed = torch.as_tensor(drive, device=z.device, dtype=z.real.dtype)
            mean = (
                _mean(j1) / number.unsqueeze(-4)
                + (speed[..., None] * self.ex)[..., None, None, None]
            )
            if not self.two_way:
                return z, mean.expand_as(u)
        elif self.two_way:
            # Close the zero-mode balance including the small momentum
            # alias of the pointwise Strang phase. This changes no curl.
            mean = v0 + (self.rho_s / self.rho_n) * (_mean(j0) - _mean(j1))
        else:
            return z, u
        return z, (u - _mean(u)) + mean
