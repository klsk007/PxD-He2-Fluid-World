"""Reciprocal wall / nonlocal helium dynamics in Å, fs, eV and amu.

The grid is periodic in x. A distant stationary cap and an excluded region
behind the wall separate the two y ends of the FFT box. Each x column has
one normal wall displacement. The helium number density is integrated over
the slab thickness exactly once. Leading dimensions can index replicas.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor
from torch.fft import fft2, ifft2

from ..superfluid import (
    HBAR_EV_FS,
    RHO0,
    OTGPEOracle,
    SPGPEThermostat,
    bogoliubov_energy,
)
from ..units import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL
from ..units import KB_EV_PER_K as KB

# He on stepped Cu, 9-3 fit, https://doi.org/10.1016/0039-6028(82)90083-8
CU_DEPTH_K = 0.00635 / KB
# eV / (fs Å²) -> W/m²
FLUX_SI = 1.602176634e-19 / (1e-15 * 1e-20)


class InterfaceState(NamedTuple):
    psi: Tensor
    u: Tensor  # Å
    v: Tensor  # Å/fs


class KapitzaInterfaceOracle:
    """Classical surface chain coupled to an OTGPE slab.

    epsilon_ads is the adsorption strength in K and sigma_rough the rms
    corrugation in Å. A weak substrate tether gaps the acoustic branch at
    omega_D/30. The zone edge is fixed by a nominal 343 K Cu Debye scale.
    The pinning, thickness, atomic sampling and core regularization are
    model choices, not a fitted Cu force field.
    """

    def __init__(
        self,
        shape=(64, 128),
        dx=0.5,
        *,
        epsilon_ads=0.0,
        sigma_rough=0.0,
        slab_thickness=6.0,
        mass=63.55,
        debye_k=343.0,
        seed=37,
        device=None,
        dtype=torch.float64,
    ):
        if len(shape) != 2 or min(shape) < 8 or shape[1] * dx < 24:
            raise ValueError("Expected a slab at least 24 Å high")
        if min(mass, debye_k) <= 0 or min(epsilon_ads, sigma_rough) < 0:
            raise ValueError("Invalid wall parameters")
        self.fluid = f = OTGPEOracle(
            shape, dx, slab_thickness=slab_thickness, device=device, dtype=dtype
        )
        self.shape, self.dx = tuple(shape), dx
        self.epsilon_ads, self.sigma_rough = epsilon_ads, sigma_rough
        self.mass, self.area = mass, shape[0] * dx * slab_thickness
        self.rho0 = RHO0 * slab_thickness
        self.x = torch.arange(shape[0], device=device, dtype=dtype) * dx
        self.y = torch.arange(shape[1], device=device, dtype=dtype) * dx - 4.0
        self.height = shape[1] * dx - 4.0
        self.cap = 0.02 * torch.sigmoid((self.y - self.height + 1.5) / 1.5)
        self.k = f.k.norm(dim=-1)
        self.dispersion_k = bogoliubov_energy(self.k) / KB
        kx = f.k[:, 0, 0].abs()
        modes = (kx >= 1.5) & (kx <= 2.2)
        self.rough = torch.zeros_like(self.x)
        if sigma_rough:
            if not modes.any():
                raise ValueError("Grid cannot resolve roton-scale roughness")
            gen = torch.Generator().manual_seed(seed)
            noise = torch.randn(shape[0], generator=gen, dtype=dtype).to(self.x)
            z = torch.fft.ifft(torch.fft.fft(noise) * modes).real
            self.rough = sigma_rough * z / z.square().mean().sqrt()
        edge = mass / ACCEL * (KB * debye_k / HBAR_EV_FS) ** 2
        self.pin = edge / 900
        self.lateral = (edge - self.pin) / 4
        self.stiffness = self.pin + 4 * self.lateral * (0.5 * kx * dx).sin().square()

    def potential(self, u: Tensor) -> tuple[Tensor, Tensor]:
        """V and dV/d(y-y_w). Fixed repulsion plus a switchable -C3/z³.

        The underlying 9-3 minimum is at 3 Å for the reference adsorbate.
        A common phenomenological 35 K soft repulsive shoulder suppresses
        packing oscillations on the bare control. Thus CU_DEPTH_K sets
        the 9-3 scale, not the well depth of the composite potential.
        Continue distance below 2.4 Å to keep deep-core phases finite.
        """
        z = self.y - (self.rough + u).unsqueeze(-1)
        deep = (z - 2.4).clamp_max(0)
        t = torch.tanh(deep / 0.45)
        r = z - deep + 0.45 * t
        a = (3.0 / r) ** 3
        rep = (0.5 * KB * CU_DEPTH_K) * a**3
        attr = (1.5 * KB * self.epsilon_ads) * a
        s = torch.sigmoid((4 - z) / 1.3)
        shoulder = 35 * KB * s
        dv = (3 * attr - 9 * rep) * (1 - t.square()) / r - shoulder * (1 - s) / 1.3
        return rep + shoulder - attr + self.cap, dv

    def force(self, psi, u):
        """Force of the fluid on each site, in eV/Å, excluding springs."""
        return (psi.abs().square() * self.potential(u)[1]).sum(-1) * self.fluid.dv

    def flux(self, force, v):
        """Signed F·v / area into the wall in W/m². Into He is its negative."""
        return (force * v).sum(-1) * (FLUX_SI / self.area)

    def norm(self, psi):
        return psi.abs().square().sum((-2, -1)) * self.fluid.dv

    def profile(self, psi):
        return psi.abs().square().mean(-2) / self.rho0

    def _mu(self, rho, potential):
        delta = rho - self.rho0
        return (
            ifft2(self.fluid.kernel * fft2(delta)).real
            + (0.5 * self.fluid.g3) * delta.square()
            + potential
        )

    def energy(self, state):
        """Full discrete Hamiltonian, one value per replica in eV."""
        psi, u, v = state
        f = self.fluid
        rho = psi.abs().square()
        delta = rho - self.rho0
        e = (
            f.kinetic * fft2(psi, norm="ortho").abs().square()
            + 0.5 * f.kernel * fft2(delta, norm="ortho").abs().square()
            + (f.g3 / 6) * delta**3
            + rho * self.potential(u)[0]
        )
        chain = (
            self.mass / ACCEL * v.square()
            + self.pin * u.square()
            + self.lateral * (u - u.roll(1, -1)).square()
        )
        return f.dv * e.sum((-2, -1)) + 0.5 * chain.sum(-1)

    @torch.no_grad()
    def relax_ground_state(self, steps=600, dt_fs=12.0):
        """Imaginary-time flow at bulk chemical potential zero, fixed wall.

        A semi-implicit kinetic resolvent leaves stationary states of the
        discrete functional invariant. Initial filling has no layer peaks.
        """
        if steps < 0 or dt_fs <= 0:
            raise ValueError("Invalid relaxation parameters")
        psi = torch.ones_like(self.k) * math.sqrt(self.rho0)
        pot = self.potential(torch.zeros_like(self.x))[0]
        tau = dt_fs / HBAR_EV_FS
        # Positive scalar shift preconditions large repulsive core values.
        pre = 1 / (1 + tau * (self.fluid.kinetic + 0.08))
        for _ in range(steps):
            mu = self._mu(psi.square(), pot)
            psi = ifft2(pre * fft2((1 + tau * (0.08 - mu)) * psi)).real
        return torch.complex(psi, torch.zeros_like(psi))

    def sample_wall(self, temperature_k, *, generator=None):
        """Draw normal modes of the isolated chain, scalar or batched T."""
        std = (
            (torch.as_tensor(temperature_k, device=self.x.device, dtype=self.x.dtype) * KB)
            .sqrt()
            .unsqueeze(-1)
        )

        def noise():
            return torch.randn(
                (*std.shape[:-1], len(self.x)),
                device=self.x.device,
                dtype=self.x.dtype,
                generator=generator,
            )

        u = std * torch.fft.ifft(torch.fft.fft(noise()) / self.stiffness.sqrt()).real
        v = std * math.sqrt(ACCEL / self.mass) * noise()
        return u, v

    def kinetic_increment(self, dt_fs):
        return torch.expm1((-0.5j * dt_fs / HBAR_EV_FS) * self.fluid.kinetic)

    def step(self, state, dt_fs, *, increment=None):
        """Symmetric drift/kick/drift with an exact midpoint work meter.

        At the kick, density and displacements are constant. Use the same
        potential and its derivative for both partners, and average the two
        endpoint velocities to integrate power through the kick exactly.
        """
        psi, u, v = state
        if increment is None:
            increment = self.kinetic_increment(dt_fs)
        psi = psi + ifft2(increment * fft2(psi))
        u = u + 0.5 * dt_fs * v
        pot, deriv = self.potential(u)
        rho = psi.abs().square()
        force = self.fluid.dv * (rho * deriv).sum(-1)
        spring = self.lateral * (u.roll(1, -1) + u.roll(-1, -1) - 2 * u) - self.pin * u
        updated = v + (dt_fs * ACCEL / self.mass) * (force + spring)
        q_int = self.flux(force, 0.5 * (v + updated))
        psi = psi * torch.exp((-1j * dt_fs / HBAR_EV_FS) * self._mu(rho, pot))
        psi = psi + ifft2(increment * fft2(psi))
        return InterfaceState(psi, u + 0.5 * dt_fs * updated, updated), q_int

    @property
    def hamiltonian(self):
        return self.fluid

    def spectrum(self, excess_ratio, sample_fs, dk=0.10):
        """Liquid density response S(k,ω) from a time series [t,x,y].

        Use a tapered strip outside both the layering region and the bath.
        Remove static modulation, apply a temporal Hann window and sum
        power over shells. Frequencies are reported as ħ|ω|/k_B. Neither
        a spatial band nor proximity to the bulk dispersion is by itself
        evidence for a quasiparticle heat-current fraction.
        """
        n, nx, ny = excess_ratio.shape
        if (nx, ny) != self.shape or n < 4 or sample_fs <= 0 or dk <= 0:
            raise ValueError("Expected a resolved space-time record")
        y1, y2 = 7.0, 0.67 * self.height
        wy = (math.pi * ((self.y - y1) / (y2 - y1)).clamp(0, 1)).sin().square()
        wt = torch.hann_window(n, device=self.x.device, dtype=self.x.dtype)
        delta = excess_ratio - excess_ratio.mean(0)
        data = torch.fft.rfft(delta * wy * wt[:, None, None], dim=0, norm="ortho")
        power = fft2(data, norm="ortho").abs().square() / n
        power[1 : (n + 1) // 2] *= 2
        k = self.k.flatten()
        bins = (k / dk).floor().long()
        ne = power.shape[0]
        spec = power.new_zeros(ne, int(bins.max()) + 1)
        spec.scatter_add_(1, bins.expand(ne, -1), power.flatten(1))
        energy = torch.arange(ne, device=k.device, dtype=k.dtype) * (
            2 * math.pi * HBAR_EV_FS / KB / (n * sample_fs)
        )
        spatial = power.sum(0).flatten()
        total = spatial.sum().clamp_min(torch.finfo(k.dtype).tiny)
        band = (k >= 1.5) & (k <= 2.3)
        # Joint mask uses the unbinned calibrated dispersion to within one
        # Fourier frequency bin. Also return the full two-dimensional data.
        on_branch = (energy[:, None] - self.dispersion_k.flatten()).abs() <= energy[1]
        return {
            "k_inv_A": (torch.arange(spec.shape[1], device=k.device, dtype=k.dtype) + 0.5) * dk,
            "energy_k": energy,
            "s_kw": spec,
            "spectrum": spec.sum(0),
            "phonon_fraction": spatial[k < 1.3].sum() / total,
            "roton_fraction": spatial[band].sum() / total,
            "roton_on_branch_fraction": power.flatten(1)[on_branch & band].sum() / total,
        }


class InterfaceBath(SPGPEThermostat):
    """Spatially localized fine-grid SPGPE and exact wall OU flow.

    Use the parent thermostat's T^4 rate and physical projector. Its latent
    uniform Fourier midpoint step is inapplicable to a local buffer. Use
    explicit Langevin increments with mobility M P M, noise factor M P
    (P²=P), and the complete fine-grid Hamiltonian derivative instead.
    Call after a conservative step, or use oracle.step alone for NVE.
    """

    def __init__(self, oracle, temperature_k, *, gamma0=0.15, drag_per_fs=0.002, cutoff_inv_a=2.4):
        super().__init__(
            oracle,
            temperature_k,
            gamma0=gamma0,
            cutoff_inv_a=cutoff_inv_a,
            impurity_drag_per_fs=drag_per_fs,
        )
        self.mask = (
            (math.pi * ((oracle.y / oracle.height - 0.68) / 0.22).clamp(0, 1)).sin().square()
        )
        self.project = oracle.k <= self.cutoff_inv_a

    def step(
        self, state, dt_fs, *, wall_temperature_k, generator=None, wall_noise=None, field_noise=None
    ):
        """Noise inputs are optional independent unit-variance draws.

        Standard complex normal field noise has E|z|²=1. Broadcast noise
        allows simulations with common random numbers. The wall temperature
        can be a tensor indexed by replica.
        """
        if dt_fs <= 0:
            raise ValueError("Expected a positive bath step")
        psi, u, v = state
        o = self.integrator
        if self.impurity_drag_per_fs:
            decay = math.exp(-self.impurity_drag_per_fs * dt_fs)
            if wall_noise is None:
                wall_noise = torch.randn(
                    v.shape, device=v.device, dtype=v.dtype, generator=generator
                )
            t = torch.as_tensor(wall_temperature_k, device=v.device, dtype=v.dtype)
            std = ((1 - decay**2) * KB * ACCEL / o.mass * t).sqrt().unsqueeze(-1)
            v = decay * v + std * wall_noise
        if self.gamma:
            if field_noise is None:
                field_noise = torch.randn(
                    psi.shape, device=psi.device, dtype=psi.dtype, generator=generator
                )
            alpha = self.gamma * dt_fs / HBAR_EV_FS
            grad = (
                ifft2(o.fluid.kinetic * fft2(psi))
                + o._mu(psi.abs().square(), o.potential(u)[0]) * psi
            )
            sigma = math.sqrt(2 * alpha * KB * self.temperature_k / o.fluid.dv)
            rhs = sigma * field_noise - alpha * self.mask * grad
            psi = psi + self.mask * ifft2(self.project * fft2(rhs))
        return InterfaceState(psi, u, v)
