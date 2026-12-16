"""A common neural face stencil and its free residual ablation in SI units."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .autoencoder import L0, _linear


def pack(u, bath):
    """(..., 8, x, y, z) with bath-referenced temperature and log line density."""
    return torch.cat(
        (
            u[..., :6, :, :, :],
            (u[..., 6, :, :, :] - bath).unsqueeze(-4),
            torch.log1p(u[..., 7:8, :, :, :] / L0),
        ),
        -4,
    )


def unpack(z, bath):
    return torch.cat(
        (
            z[..., :6, :, :, :],
            (z[..., 6, :, :, :] + bath).unsqueeze(-4),
            L0 * torch.expm1(z[..., 7:8, :, :, :].clamp_min(0)),
        ),
        -4,
    )


class ChannelNet3D(nn.Module):
    """Shared seven-point convolution with periodic x,z and two distinct walls.

    A sparse stencil followed by 1x1x1 channel mixing keeps the FP64 work
    proportional to the number of faces. Each output is bounded in [-1,1].
    """

    def __init__(self, width=8):
        super().__init__()
        self.hidden = nn.Linear(7 * 10, width)
        self.delta = nn.Linear(width, 8)
        nn.init.zeros_(self.hidden.bias)
        nn.init.zeros_(self.delta.bias)
        nn.init.zeros_(self.delta.weight)
        self.register_buffer("scales", torch.tensor([0.05] * 6 + [0.002, 1.0]).view(1, 8, 1, 1, 1))

    def forward(self, u, q, bath):
        z = pack(u, bath) / self.scales
        drive = F.pad(q.unsqueeze(-2) / 2.0e4, (0, 0, 0, z.size(-2) - 1))
        context = ((bath - 1.9) * 5).expand_as(drive)
        x = torch.cat((z, drive[:, None], context[:, None]), 1)
        stencil = (
            x,
            x.roll(1, -3),
            x.roll(-1, -3),
            F.pad(x[..., :-1, :], (0, 0, 1, 0)),
            F.pad(x[..., 1:, :], (0, 0, 0, 1)),
            x.roll(1, -1),
            x.roll(-1, -1),
        )
        features = torch.cat([v.movedim(1, -1) for v in stencil], -1)
        return self.delta(F.silu(self.hidden(features))).tanh().movedim(-1, 1)


class Unconstrained3DBaseline(nn.Module):
    """Bounded neural PDE residual. No projection, splitting or thermal ledger."""

    def __init__(self, grid, dt=12e-6, *, width=8):
        super().__init__()
        self.grid, self.dt = grid, dt
        self.net = ChannelNet3D(width).to(device=grid.device, dtype=grid.dtype)

    def forward(self, u, q, bath):
        dz = self.net(u, q, bath)
        return unpack(0.98 * pack(u, bath) + self.net.scales * dz, bath)


class Latent3D(NamedTuple):
    """Packed coarse state with two full-resolution lower wall traces."""

    z: torch.Tensor
    wall: torch.Tensor
    q: torch.Tensor


class _Transfer3D(nn.Module):
    """Separable 2D Fourier change of mesh and conservative y remap."""

    def __init__(self, source, target):
        super().__init__()
        self.nx, self.nz = target.nx, target.nz
        a, b = source.faces[:, None], target.faces[None, :]
        overlap = (torch.minimum(a[1:], b[:, 1:]) - torch.maximum(a[:-1], b[:, :-1])).clamp_min(0)
        cells = overlap / target.dy
        if source.ny < target.ny:
            linear = _linear(source.y, target.y)
            cells = linear + cells - (linear @ (overlap.T / source.dy)) @ cells
        faces = _linear(source.faces[1:], target.faces[1:])
        weights = torch.stack((cells, faces, cells, cells, faces, cells, cells, cells))
        self.register_buffer("weights", weights, persistent=False)
        for axis, n, m, face in (("x", source.nx, self.nx, 0), ("z", source.nz, self.nz, 2)):
            # Shift from old to new cell centres or positive velocity faces.
            offset = a.new_full((8, 1), 0.5)
            offset[[face, face + 3]] = 1.0
            modes = torch.arange(min(n, m) // 2 + 1, device=a.device, dtype=a.dtype)
            phase = 2 * torch.pi * (1 / m - 1 / n) * offset * modes
            gain = torch.ones_like(phase)
            if n > m and m % 2 == 0:
                gain[:, -1] = 2  # merge the +/- Nyquist coefficients
            elif m > n and n % 2 == 0:
                gain[:, -1] = 0.5
            self.register_buffer(
                axis, torch.view_as_real(torch.polar(gain, phase)), persistent=False
            )

    def spectral(self, field, *, wall=False):
        """Transform x and z separately so both even-axis Nyquist pairs are handled."""
        for axis, n, phase in ((-1, self.nz, self.z), (-2 if wall else -3, self.nx, self.x)):
            if field.size(axis) == n:
                continue
            shift = torch.view_as_complex(phase)
            shift = shift[6] if wall else shift[:, None, None, :]
            modes = torch.fft.rfft(field.movedim(axis, -1).contiguous(), norm="forward")
            modes = modes[..., : shift.size(-1)] * shift
            field = torch.fft.irfft(modes, n=n, norm="forward").movedim(-1, axis)
        return field

    def forward(self, z):
        if self.nx < z.size(-3) or self.nz < z.size(-1):
            z = self.spectral(z)
        return self.spectral(torch.einsum("...cxyz,cyk->...cxkz", z, self.weights))


class ChannelAutoencoder3D(nn.Module):
    """Fixed codec with exact fine-wall bypass. Prolong uses no target traces."""

    def __init__(self, fine, coarse):
        super().__init__()
        if (fine.lx, fine.height, fine.lz) != (coarse.lx, coarse.height, coarse.lz):
            raise ValueError("Mismatched channel dimensions")
        if coarse.nx > fine.nx or coarse.ny > fine.ny or coarse.nz > fine.nz:
            raise ValueError("The latent grid exceeds the input grid")
        self.down, self.up = _Transfer3D(fine, coarse), _Transfer3D(coarse, fine)

    def encode(self, u, q, bath):
        return Latent3D(self.down(pack(u, bath)), u[..., 6, :, 0, :].clone(), q.clone())

    def decode(self, latent, bath):
        u = unpack(self.up(latent.z), bath)
        u[..., 6, :, 0, :] = latent.wall
        return u

    def restrict(self, u, bath):
        return unpack(self.down(pack(u, bath)), bath)

    def prolong(self, u, bath):
        return unpack(self.up(pack(u, bath)), bath)

    def flux(self, q):
        """Correct the DC mode after removing any negative Gibbs undershoot."""
        band = self.down.spectral(q, wall=True).clamp_min(0)
        mean = band.mean((-2, -1), keepdim=True)
        return band * (q.mean((-2, -1), keepdim=True) / mean.clamp_min(torch.finfo(q.dtype).tiny))

    def forward(self, u, q, bath):
        latent = self.encode(u, q, bath)
        return latent, self.decode(latent, bath)
