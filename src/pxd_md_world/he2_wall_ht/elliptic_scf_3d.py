"""Staggered pressure projection on a channel periodic in x and z.

Cell centres carry pressure impulses in the volume-mean-zero gauge. Each
vector component lives on the positive face of the cell. The lower wall is
implicit and the upper y trace is stored, so divergence also accepts heat
currents through the bath. Pressure has zero normal gradient at both walls.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn.functional import pad


class EllipticProjection3D:
    """Finite-volume mesh with scalar shape (..., nx, ny, nz).

    Vectors have shape (..., 3, nx, ny, nz). Cell and face weights V and W
    omit the common dx dz. On impermeable currents D = -V^-1 G^T W, making
    -D alpha G self-adjoint in the volume metric, even on a stretched mesh.
    """

    def __init__(
        self,
        nx: int,
        ny: int,
        nz: int,
        lx: float = 0.02,
        height: float = 0.01,
        lz: float = 0.02,
        stretch: float = 1.15,
        *,
        device="cpu",
        dtype=torch.float64,
    ):
        if min(nx, ny, nz) < 1 or min(lx, height, lz) <= 0 or stretch < 0:
            raise ValueError("Grid dimensions and lengths must be positive and stretch nonnegative")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Pressure projection requires float32 or float64")
        self.nx, self.ny, self.nz = nx, ny, nz
        self.lx, self.height, self.lz, self.stretch = lx, height, lz, stretch
        self.device, self.dtype = torch.device(device), dtype
        self.dx, self.dz = lx / nx, lz / nz
        self.x = (torch.arange(nx, device=device, dtype=dtype) + 0.5) * self.dx
        self.z = (torch.arange(nz, device=device, dtype=dtype) + 0.5) * self.dz
        u = torch.linspace(-1, 1, ny + 1, device=device, dtype=torch.float64)
        if stretch:
            u = (u * stretch).tanh() / math.tanh(stretch)
        self.faces = ((u + 1) * (height / 2)).to(dtype)
        self.faces[0], self.faces[-1] = 0, height
        self.dy = self.faces.diff()
        if not (self.dy > 0).all():
            raise ValueError("Grid stretching collapsed one or more cells at this precision")
        self.y = (self.faces[:-1] + self.faces[1:]) * 0.5
        self.distance = (self.dy + pad(self.dy[1:], (0, 1))) * 0.5
        self._volume = self.dy[:, None]
        self._weights = torch.stack((self.dy, self.distance, self.dy))[:, None, :, None]
        self._gy = pad(self.distance[:-1].reciprocal(), (0, 1))[:, None]
        self._mask = pad(torch.ones_like(self.dy[:-1]), (0, 1))[:, None]
        self._inverse = self._greens_function()

    def _greens_function(self) -> Tensor:
        """Cache inverse y operators for all real-FFT horizontal modes."""
        vol = self.dy.double()
        off = -self._gy[:-1, 0].double()
        diag = -pad(off, (0, 1)) - pad(off, (1, 0))
        kx = torch.arange(self.nx, dtype=torch.float64, device=self.device)
        kz = torch.arange(self.nz // 2 + 1, dtype=torch.float64, device=self.device)
        sx = (2 * torch.sin(math.pi * kx / self.nx) / self.dx).square()
        sz = (2 * torch.sin(math.pi * kz / self.nz) / self.dz).square()
        shift = (sx[:, None] + sz).reshape(-1, 1)
        op = torch.diag_embed(diag + shift * vol)
        op += off.diag(1) + off.diag(-1)
        # Only the (0,0) horizontal mode has a constant null vector.
        # Pin its weighted mean and subtract the rank-one response.
        mean = vol / vol.sum()
        op[0] += torch.outer(mean, mean) / self.height
        inverse = torch.linalg.inv(op)
        inverse[0] -= self.height
        return (inverse * vol).to(self.dtype)

    def gradient(self, p: Tensor) -> Tensor:
        """Centre-to-face gradient with homogeneous Neumann wall data."""
        x = (p.roll(-1, -3) - p) / self.dx
        y = (p.roll(-1, -2) - p) * self._gy
        z = (p.roll(-1, -1) - p) / self.dz
        return torch.stack((x, y, z), -4)

    def divergence(self, j: Tensor) -> Tensor:
        """Outflow per cell volume, assuming zero lower-wall flux."""
        x, y, z = j.unbind(-4)
        dy = (y - pad(y[..., :-1, :], (0, 0, 1, 0))) / self._volume
        return (x - x.roll(1, -3)) / self.dx + dy + (z - z.roll(1, -1)) / self.dz

    def solve(self, rhs: Tensor) -> Tensor:
        """Solve -D G p = rhs in one pass, discarding the incompatible mean."""
        spectrum = torch.fft.rfft2(rhs.movedim(-2, -3))
        # One real matrix product over all modes, with batch and real and
        # imaginary parts packed into independent right-hand-side columns.
        modes = torch.view_as_real(spectrum).reshape(-1, self.ny, self._inverse.shape[0], 2)
        columns = modes.transpose(0, 2).flatten(2)
        solved = torch.bmm(self._inverse, columns)
        pairs = solved.view(-1, self.ny, modes.shape[0], 2).transpose(0, 2)
        result = torch.view_as_complex(pairs).reshape_as(spectrum)
        return torch.fft.irfft2(result, s=(self.nx, self.nz)).movedim(-3, -2)

    def _pcg(self, rhs: Tensor, coefficient: Tensor | None) -> Tensor:
        # No host synchronizations on the constant-coefficient rollout path.
        if coefficient is None:
            return self.solve(rhs)
        if coefficient.numel() == 1:
            return self.solve(rhs) / coefficient

        dims = (-3, -2, -1)

        def dot(a, b):
            return (a * b * self._volume).sum(dims, keepdim=True)

        mean = (rhs * self._volume).sum(dims, keepdim=True) / (self.nx * self.nz * self.height)
        residual = rhs - mean
        target = 4 * torch.finfo(rhs.dtype).eps * rhs.abs().amax(dims, keepdim=True)
        p = torch.zeros_like(rhs)
        direction = self.solve(residual)
        rz = dot(residual, direction)
        for _ in range(max(64, 2 * (self.nx + self.ny + self.nz))):
            active = residual.abs().amax(dims, keepdim=True) > target
            if not active.any():
                return p
            action = -self.divergence(coefficient * self.gradient(direction))
            length = torch.where(active, rz / dot(direction, action), 0.0)
            p = p + length * direction
            residual = residual - length * action
            z = self.solve(residual)
            next_rz = dot(residual, z)
            direction = z + torch.where(active, next_rz / rz, 0.0) * direction
            rz = next_rz
        raise RuntimeError("3D pressure projection PCG failed to converge")

    def _impermeable(self, j):
        x, y, z = j.unbind(-4)
        return torch.stack((x, y * self._mask, z), -4)

    def project(self, j: Tensor, alpha: Tensor | float | None = None) -> tuple[Tensor, Tensor]:
        """Return (j - alpha G p, p) after enforcing impermeability.

        The optional positive scalar or cell field alpha is interpolated
        linearly to the faces. Both outputs are differentiable with respect
        to the input current and the coefficient.
        """
        if j.shape[-4:] != (3, self.nx, self.ny, self.nz) or j.dtype != self.dtype:
            raise ValueError("Expected a flux matching the grid's shape and dtype")
        coefficient = None
        if alpha is not None:
            a = torch.as_tensor(alpha, dtype=j.dtype, device=j.device)
            if not (torch.isfinite(a) & (a > 0)).all():
                raise ValueError("Pressure coefficient must be finite and strictly positive")
            if a.numel() == 1:
                coefficient = a.reshape(())
            else:
                a = a.expand_as(j.select(-4, 0))
                x = (a + a.roll(-1, -3)) * 0.5
                y = a + (a.roll(-1, -2) - a) * (0.5 * self._volume * self._gy)
                z = (a + a.roll(-1, -1)) * 0.5
                coefficient = torch.stack((x, y, z), -4)
        return _Sternheimer3D.apply(self._impermeable(j), coefficient, self)


class _Sternheimer3D(torch.autograd.Function):
    """Implicit projection derivative storing no Krylov iterates."""

    @staticmethod
    def forward(ctx, flux: Tensor, coefficient: Tensor | None, grid: EllipticProjection3D):
        p = grid._pcg(-grid.divergence(flux), coefficient)
        grad = grid.gradient(p)
        projected = flux - (grad if coefficient is None else coefficient * grad)
        if grid.dtype == torch.float32 or grid.ny > 16:
            # Differencing p twice near the walls amplifies roundoff by
            # 1/dy². Accumulate the y-face correction from the residual of
            # the *same* FV balance, so the FFT solve still runs only once.
            # Removing each column mean keeps both wall corrections zero.
            r = grid.divergence(projected)
            mean = (r * grid._volume).sum(-2, keepdim=True) / grid.height
            correction = ((r - mean) * grid._volume).cumsum(-2)
            projected.select(-4, 1).sub_(correction * grid._mask)
        ctx.grid = grid
        ctx.save_for_backward(p, coefficient)
        return projected, p

    @staticmethod
    def backward(ctx, grad_j: Tensor, grad_p: Tensor):
        p, coefficient = ctx.saved_tensors
        grid = ctx.grid
        # Euclidean cotangents h, q give A u = V^-1(q - G^T alpha h).
        # The input current receives h + W G u. Its contraction with -G p
        # also accounts for the direct coefficient dependence of the flux.
        h = grad_j / grid._weights
        if coefficient is not None:
            h = h * coefficient
        rhs = grad_p / grid._volume + grid.divergence(grid._impermeable(h))
        adjoint = grid._pcg(rhs, coefficient)
        grad_flux = grad_j + grid._weights * grid.gradient(adjoint)
        grad_alpha = None
        if ctx.needs_input_grad[1]:
            grad_alpha = (-grad_flux * grid.gradient(p)).sum_to_size(coefficient.shape)
        return grad_flux, grad_alpha, None
