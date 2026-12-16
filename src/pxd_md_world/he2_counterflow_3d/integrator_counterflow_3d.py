"""Norm-preserving complex spectral codec and learned two-fluid integrator."""

import torch
from torch import nn
from torch.nn import functional as F

from .oracle_3d_counterflow import (
    XYZ,
    Counterflow3DOracle,
    _density,
    _dot,
    _mean,
    _normalize,
)


def _resize(x, n):
    """Resize Fourier series at fixed box length. Do not alias Nyquist planes."""
    m = x.shape[-1]
    if x.shape[-3:] != (m,) * 3 or min(m, n) < 4:
        raise ValueError("Expected cubic grids of at least four points per side")
    h = torch.fft.fftshift(torch.fft.fftn(x.contiguous(), dim=XYZ, norm="forward"), dim=XYZ)
    # Symmetric set |k_i| < min(m,n)/2 ensures Hermitian symmetry for velocities.
    r = (min(m, n) - 1) // 2
    s = slice(m // 2 - r, m // 2 + r + 1)
    padding = (n // 2 - r, (n - 1) // 2 - r) * 3
    h = F.pad(h[..., s, s, s], padding)
    y = torch.fft.ifftn(torch.fft.ifftshift(h, dim=XYZ), dim=XYZ, norm="forward")
    if not x.is_complex():
        return y.real
    number = _mean(_density(x))
    # An input completely outside the retained band has no low-mode phase.
    # Use its phase at the origin (or the first occupied voxel) as carrier.
    flat = x.flatten(-3)
    idx = (flat.abs() > 0).long().argmax(-1, keepdim=True)
    phase = flat.gather(-1, idx)[..., None, None]
    y = torch.where(_mean(_density(y)) > 1e-26 * number, y, phase)
    return _normalize(y, number)


class TwoWayCounterflow3DLWM(Counterflow3DOracle):
    """A scalar, positive local mobility learned on U(1)-invariant features.

    The same mobility network acts in both O half-steps. The projected force
    and reaction impulse are computed after weighting, not independently
    predicted. Input and latent norms use the cell-volume quadrature.
    """

    def __init__(self, n=16, L=16.0, dt=0.1, temperature=1.85, *, nu=0.08, gamma0=0.45):
        super().__init__(n, L, dt, temperature, True, nu=nu, gamma0=gamma0)
        self.closure = nn.Sequential(
            nn.Linear(6, 12), nn.SiLU(), nn.Linear(12, 50), nn.SiLU(), nn.Linear(50, 1)
        ).double()
        nn.init.normal_(self.closure[-1].weight, std=0.005)
        nn.init.zeros_(self.closure[-1].bias)

    def _mobility(self, rho, grad, j, v):
        features = torch.stack(
            (
                rho - 1,
                _density(grad).sum(-4),
                _dot(j, v),
                _dot(j, j),
                _dot(v, v),
                torch.full_like(rho, self.temperature - 1.85),
            ),
            dim=-1,
        )
        return self.gamma * torch.exp(0.8 * self.closure(features).squeeze(-1).tanh())

    def encode(self, psi, v):
        """Restrict complex amplitude and retain resolved transverse normal modes."""
        if psi.shape[-1] < self.n:
            raise ValueError("Cannot restrict a smaller input grid")
        return _resize(psi, self.n), self.project(_resize(v, self.n))

    def decode(self, z, u, n):
        """Band-limited reconstruction without synthesizing unobserved fine scales."""
        if n < self.n:
            raise ValueError("The reconstruction grid must be at least as large as the latent one")
        return _resize(z, n), _resize(self.project(u), n)
