"""Periodic Fourier compression in x and finite-volume remapping between solid walls."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from .elliptic_scf import WallGrid


L0 = 1.0e8  # m^-2


class Latent(NamedTuple):
    """Six compressed channels and two bypass traces on the full x grid."""

    z: Tensor
    wall: Tensor
    q: Tensor


def pack(u: Tensor, bath: Tensor | float) -> Tensor:
    """Convert (..., 6, nx, ny) SI states to velocities, ΔT and log(1 + L/L0)."""
    vnx, vny, vsx, vsy, temp, lines = u.unbind(-3)
    return torch.stack((vnx, vny, vsx, vsy, temp - bath, torch.log1p(lines / L0)), dim=-3)


def unpack(z: Tensor, bath: Tensor | float) -> Tensor:
    """Recover SI fields, limiting spectral undershoot in the vortex channel."""
    vnx, vny, vsx, vsy, delta, log_lines = z.unbind(-3)
    lines = L0 * torch.expm1(log_lines.clamp_min(0))
    return torch.stack((vnx, vny, vsx, vsy, delta + bath, lines), dim=-3)


def _linear(x: Tensor, at: Tensor) -> Tensor:
    """Linear interpolation matrix with constant continuation to the nearest wall."""
    if x.numel() == 1:
        return x.new_ones((1, at.numel()))
    right = torch.searchsorted(x, at).clamp(1, x.numel() - 1)
    left = right - 1
    frac = ((at - x[left]) / (x[right] - x[left])).clamp(0, 1)
    matrix = x.new_zeros((x.numel(), at.numel()))
    matrix.scatter_(0, left[None], (1 - frac)[None])
    return matrix.scatter_(0, right[None], frac[None])


class _GridMap(nn.Module):
    """Separable change of grid, accounting for staggered velocity locations."""

    def __init__(self, source: WallGrid, target: WallGrid):
        super().__init__()
        self.nx = target.nx
        # The two y velocities live at the upper faces. Other channels are
        # cell averages along y. Restrict by exact physical overlap, including
        # when the two tanh meshes have different stretch factors.
        a, b = source.faces[:, None], target.faces[None, :]
        overlap = torch.minimum(a[1:], b[:, 1:]) - torch.maximum(a[:-1], b[:, :-1])
        overlap = overlap.clamp_min(0)
        cells = overlap / target.dy
        if source.ny < target.ny:
            # Correct the interpolant's average in each source volume.
            # For nested meshes this makes restriction a left inverse.
            linear = _linear(source.y, target.y)
            average = overlap.T / source.dy
            cells = linear + (cells - (linear @ average) @ cells)
        faces = _linear(source.faces[1:], target.faces[1:])
        weights = torch.stack((cells, faces, cells, faces, cells, cells))
        self.register_buffer("weights", weights, persistent=False)

        # A right face is one full grid spacing from the origin, while
        # a cell centre is only half a spacing. Transfer phases accordingly.
        n, m = source.nx, target.nx
        k = torch.arange(min(n, m) // 2 + 1, device=a.device, dtype=a.dtype)
        offset = k.new_tensor([1, 0.5, 1, 0.5, 0.5, 0.5])
        angle = (2 * torch.pi * (1 / m - 1 / n)) * offset[:, None] * k
        scale = torch.ones_like(k)
        # Merge the two signs at an even target Nyquist bin and split them
        # when interpolating back to a finer grid.
        if n > m and m % 2 == 0:
            scale[-1] = 2
        elif n < m and n % 2 == 0:
            scale[-1] = 0.5
        phase = torch.polar(scale.expand_as(angle), angle)
        self.register_buffer("phase", torch.view_as_real(phase), persistent=False)

    def spectral(self, field: Tensor, *, wall: bool = False) -> Tensor:
        if self.nx == field.shape[-2]:
            return field
        phase = torch.view_as_complex(self.phase)
        if wall:
            phase = phase[4]
        modes = torch.fft.rfft(field.contiguous(), dim=-2, norm="forward")
        modes = modes[..., : phase.shape[-1], :] * phase[..., None]
        return torch.fft.irfft(modes, n=self.nx, dim=-2, norm="forward")

    def forward(self, z: Tensor) -> Tensor:
        # Reduce the larger dimension first. Avoid tiling the six projection
        # matrices across all frames in an offline batch of trajectories.
        if self.nx < z.shape[-2]:
            z = self.spectral(z)
        z = torch.einsum("...cxy,cyk->...cxk", z, self.weights)
        return self.spectral(z)


class WallAutoencoder(nn.Module):
    """Fixed hybrid autoencoder for physical states with a prescribed bottom flux.

    The bottom face is external to the staggered velocity arrays. Its helium
    temperature trace uses the adjacent finite volume. Keep this value and q
    at full resolution for Kapitza evaluation and wall boundary reconstruction.
    """

    def __init__(self, fine: WallGrid, coarse: WallGrid, *, resolve_wall_lines=False):
        super().__init__()
        if (fine.lx, fine.height) != (coarse.lx, coarse.height):
            raise ValueError("Both grids must cover the same channel")
        if coarse.nx > fine.nx or coarse.ny > fine.ny:
            raise ValueError("The latent grid exceeds the fine grid")
        self.down = _GridMap(fine, coarse)
        self.up = _GridMap(coarse, fine)
        # The lower wall itself is not stored in the staggered velocity
        # array. Interpolate from the first latent face back towards the
        # imposed wall slip to locate the first resolved vortex source.
        self.wall_fraction = float((1 - fine.dy[0] / coarse.dy[0]).clamp(0, 1))
        if resolve_wall_lines:
            # Train the wall source against the first fine line-density
            # sample, consistent with the reconstructed velocity above.
            self.down.weights[5, :, 0] = 0
            self.down.weights[5, 0, 0] = 1

    def encode(self, u: Tensor, q: Tensor, bath: Tensor | float) -> Latent:
        """Retain exact fine-grid T and heat flux alongside the compressed state."""
        return Latent(self.down(pack(u, bath)), u[..., 4, :, 0].clone(), q.clone())

    def decode(self, latent: Latent, bath: Tensor | float) -> Tensor:
        u = unpack(self.up(latent.z), bath)
        u[..., 4, :, 0] = latent.wall
        return u

    def restrict(self, u: Tensor, bath: Tensor | float) -> Tensor:
        """Fine to coarse SI state for stepping."""
        return unpack(self.down(pack(u, bath)), bath)

    def prolong(self, u: Tensor, bath: Tensor | float) -> Tensor:
        """Interpolate a coarse SI prediction without supplying target traces."""
        return unpack(self.up(pack(u, bath)), bath)

    def flux(self, q: Tensor) -> Tensor:
        """Low-pass nonnegative q(..., nx), conserving its integral over x."""
        band = self.down.spectral(q[..., None], wall=True).squeeze(-1).clamp_min(0)
        mean = band.mean(-1, keepdim=True)
        # Remove any change in DC caused by clipping Gibbs undershoot.
        return band * (q.mean(-1, keepdim=True) / mean.clamp_min(torch.finfo(q.dtype).tiny))

    def forward(self, u: Tensor, q: Tensor, bath: Tensor | float) -> tuple[Latent, Tensor]:
        latent = self.encode(u, q, bath)
        return latent, self.decode(latent, bath)
