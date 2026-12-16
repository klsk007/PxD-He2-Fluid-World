"""Finite-volume mass-flux projection on a periodic channel with two solid walls.

Scalars occupy cell centres. Vector components are fluxes on the right and
upper faces of each cell, with the lower wall implicit. The top face exists
in storage so that the same divergence also works with nonzero bath heat flux.
The pressure gradient always has homogeneous Neumann wall data.

With cell and dual face volumes V and W (common dx omitted), D = -V^-1 G^T W
on impermeable fluxes. Thus -D alpha G is self-adjoint in the V inner product.
Pressure is a pressure *impulse* in the volume-mean-zero gauge. For alpha=1
the projected flux minimizes ||j - Gp||_W^2, with no artificial y periodicity.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn.functional import pad


class WallGrid:
    """Channel geometry, pressure solver and compatible finite differences.

    Shapes are (..., nx, ny) for scalars and (..., 2, nx, ny) for vectors.
    Both projection and direct Poisson inversion accept arbitrary batch axes.
    """

    def __init__(
        self,
        nx: int,
        ny: int,
        lx: float = 0.02,
        height: float = 0.01,
        stretch: float = 1.15,
        *,
        device="cpu",
        dtype=torch.float64,
    ):
        if min(nx, ny) < 1 or min(lx, height) <= 0 or stretch < 0:
            raise ValueError(
                "Expected positive grid dimensions and lengths and nonnegative stretch"
            )
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Pressure projection requires float32 or float64")
        self.nx, self.ny = nx, ny
        self.lx, self.height, self.stretch = lx, height, stretch
        self.device, self.dtype = torch.device(device), dtype
        self.dx = lx / nx
        self.x = (torch.arange(nx, dtype=dtype, device=device) + 0.5) * self.dx
        u = torch.linspace(-1, 1, ny + 1, dtype=torch.float64, device=device)
        if stretch:
            u = (u * stretch).tanh() / math.tanh(stretch)
        self.faces = ((u + 1) * (0.5 * height)).to(dtype)
        self.faces[0], self.faces[-1] = 0, height
        self.dy = self.faces.diff()
        if not (self.dy > 0).all():
            raise ValueError("Grid stretching collapsed one or more cells at this precision")
        self.y = (self.faces[:-1] + self.faces[1:]) * 0.5
        self.distance = (self.dy + pad(self.dy[1:], (0, 1))) * 0.5
        self._gy = pad(self.distance[:-1].reciprocal(), (0, 1))
        self._mask = pad(torch.ones_like(self.dy[:-1]), (0, 1))
        self._weights = torch.stack((self.dy, self.distance)).unsqueeze(1)
        self._inverse = self._greens_function()

    def _greens_function(self) -> Tensor:
        """Precompute the solution matrices of the Fourier tridiagonal systems.

        Each nonzero x mode contributes a diagonal shift. For k=0, pin the
        constant nullspace with a rank-one term and project out its contribution
        from the inverse. Folding the volume factors and gauge into this cache
        leaves one batched matrix product per solve, including the PCG preconditioner.
        """
        vol = self.dy.double()
        off = -self._gy[:-1].double()
        diag = -pad(off, (0, 1)) - pad(off, (1, 0))
        k = torch.arange(self.nx // 2 + 1, dtype=torch.float64, device=self.device)
        shift = (2 * torch.sin(math.pi * k / self.nx) / self.dx).square()
        op = torch.diag_embed(diag + shift[:, None] * vol)
        op += off.diag(1) + off.diag(-1)
        mean = vol / vol.sum()
        op[0] += torch.outer(mean, mean) / self.height
        inverse = torch.linalg.inv(op)
        inverse[0] -= self.height
        return (inverse * vol).to(self.dtype)

    def gradient(self, p: Tensor) -> Tensor:
        """Forward gradient on the two positive faces, zero normal at the walls."""
        gx = (p.roll(-1, -2) - p) / self.dx
        gy = (p.roll(-1, -1) - p) * self._gy
        return torch.stack((gx, gy), dim=-3)

    def divergence(self, j: Tensor) -> Tensor:
        """Net outward flux per volume with an implicit zero lower-face flux."""
        x, y = j.unbind(-3)
        return (x - x.roll(1, -2)) / self.dx + (y - pad(y[..., :-1], (1, 0))) / self.dy

    def solve(self, rhs: Tensor) -> Tensor:
        """Solve -D G p = rhs with the incompatible volume mean removed."""
        spectrum = torch.fft.rfft(rhs, dim=-2).movedim(-2, 0)
        # Pack the batch and real/imaginary parts as independent RHS columns.
        modes = torch.view_as_real(spectrum).reshape(spectrum.shape[0], -1, self.ny, 2)
        columns = modes.transpose(1, 2).flatten(2)
        solved = torch.bmm(self._inverse, columns).reshape(-1, self.ny, modes.size(1), 2)
        p = torch.view_as_complex(solved.transpose(1, 2)).reshape(spectrum.shape)
        return torch.fft.irfft(p.movedim(0, -2), n=self.nx, dim=-2)

    def _pcg(self, rhs: Tensor, coefficient: Tensor | None) -> Tensor:
        # For alpha = 1 the Fourier preconditioner is exact. The first PCG
        # step length is one, so no scalar reductions or host sync are needed.
        if coefficient is None:
            return self.solve(rhs)
        dims = (-2, -1)

        def dot(a: Tensor, b: Tensor) -> Tensor:
            return (a * b * self.dy).sum(dims, keepdim=True)

        residual = rhs - (rhs * self.dy).sum(dims, keepdim=True) / (self.nx * self.height)
        eps = torch.finfo(rhs.dtype).eps
        tolerance = 1e-12 if rhs.dtype == torch.float64 else 1e-7
        target = tolerance + 4 * eps * residual.abs().amax(dims, keepdim=True)
        p = torch.zeros_like(rhs)
        direction = self.solve(residual)
        rz = dot(residual, direction)
        for _ in range(max(64, 2 * (self.nx + self.ny))):
            active = residual.abs().amax(dims, keepdim=True) > target
            if not active.any():
                return p
            action = -self.divergence(coefficient * self.gradient(direction))
            length = torch.where(active, rz / dot(direction, action), 0.0)
            p = p + length * direction
            residual = residual - length * action
            z = self.solve(residual)
            new_rz = dot(residual, z)
            direction = z + torch.where(active, new_rz / rz, 0.0) * direction
            rz = new_rz
        raise RuntimeError("PCG pressure projection failed to converge")

    def project(self, j: Tensor, alpha: Tensor | float | None = None) -> tuple[Tensor, Tensor]:
        """Return (j - alpha G p, p) on the impermeable subspace.

        Optional strictly positive cell-centred alpha is interpolated onto
        faces. Autograd differentiates through both this interpolation and
        the fixed point, including the pressure output.

        Residual tolerances include a term relative to the incoming flux
        divergence, since the absolute precision after differentiation
        scales as machine epsilon times flux divided by cell width.
        """
        if j.shape[-3:] != (2, self.nx, self.ny) or j.dtype != self.dtype:
            raise ValueError("Expected a flux matching the grid's shape and dtype")
        x, y = j.unbind(-3)
        flux = torch.stack((x, y * self._mask), dim=-3)
        coefficient = None
        if alpha is not None:
            alpha = torch.as_tensor(alpha, dtype=j.dtype, device=j.device)
            if not (torch.isfinite(alpha) & (alpha > 0)).all():
                raise ValueError("Pressure coefficient must be finite and strictly positive")
            a = alpha.expand_as(x)
            ax = (a + a.roll(-1, -2)) * 0.5
            ay = a + (a.roll(-1, -1) - a) * (0.5 * self.dy * self._gy)
            coefficient = torch.stack((ax, ay), dim=-3)
        return _Sternheimer.apply(flux, coefficient, self)


class _Sternheimer(torch.autograd.Function):
    """Implicit derivative of A p = b requiring just one adjoint PCG solve."""

    @staticmethod
    def forward(ctx, flux: Tensor, coefficient: Tensor | None, grid: WallGrid):
        def correct(j):
            p = grid._pcg(-grid.divergence(j), coefficient)
            grad = grid.gradient(p)
            return j - (grad if coefficient is None else coefficient * grad), p

        projected, p = correct(flux)
        # One compensated refinement avoids amplification of rounding error
        # in face differences on fine grids. Apply the pressure increment to
        # the flux separately so it survives addition to a larger pressure.
        if grid.dtype == torch.float32 or max(grid.nx, grid.ny) > 16:
            projected, dp = correct(projected)
            p = p + dp
        ctx.grid = grid
        ctx.save_for_backward(p, coefficient)
        return projected, p

    @staticmethod
    def backward(ctx, grad_j: Tensor, grad_p: Tensor):
        p, coefficient = ctx.saved_tensors
        grid = ctx.grid
        # PyTorch uses the Euclidean pairing. For output cotangents (h, q)
        # solve A u = V^-1 (q - G^T alpha h), then add W G u to h.
        h = grad_j / grid._weights
        if coefficient is not None:
            h = h * coefficient
        x, y = h.unbind(-3)
        rhs = grad_p / grid.dy + grid.divergence(torch.stack((x, y * grid._mask), dim=-3))
        u = grid._pcg(rhs, coefficient)
        grad_flux = grad_j + grid._weights * grid.gradient(u)
        grad_coefficient = None
        if ctx.needs_input_grad[1]:
            grad_coefficient = -grad_flux * grid.gradient(p)
        return grad_flux, grad_coefficient, None
