"""Variable-density PxD-SCF in a closed, periodic-x channel.

The two impermeable walls imply integral(D u) = 0. A local volumetric
expansion s therefore requires a uniform compression -<s> in a rigid box.
The target here is s - <s>, with volume weighting on the stretched grid.
Pressure is the time integral of pressure, in Pa s, in a zero-mean gauge.
"""

import torch
from torch import Tensor

from ..he2_wall_ht.elliptic_scf import WallGrid


class VariableDensityGrid(WallGrid):
    """Cell scalars (..., nx, ny), right/top face speeds (..., 2, nx, ny)."""

    def compatible(self, source: Tensor) -> Tensor:
        """Remove only the constant Neumann mode of each sample."""
        mean = (source * self.dy).sum((-2, -1), keepdim=True) / (self.nx * self.height)
        return source - mean

    def face_mobility(self, rho: Tensor) -> Tensor:
        """Harmonic 1/rho across two half cells with unequal y lengths."""
        rx = 0.5 * (rho + rho.roll(-1, -2))
        m = rho * self.dy
        ry = torch.where(self._mask.bool(), 0.5 * self._gy * (m + m.roll(-1, -1)), rho)
        return torch.stack((rx, ry), -3).reciprocal()

    def _pressure(self, rhs: Tensor, mobility: Tensor) -> Tensor:
        """PCG for A = -D a G, preconditioned by the constant-density inverse.

        D = -V^-1 G^T W on impermeable fluxes. All reductions use the
        cell volume V, with the common dx suppressed. Freeze converged
        batch entries and amortize GPU convergence synchronizations.
        """
        dims = (-2, -1)

        def dot(a, b):
            return (a * b * self.dy).sum(dims, keepdim=True)

        residual = self.compatible(rhs)
        eps = torch.finfo(rhs.dtype).eps
        atol = 2e-12 if rhs.dtype == torch.float64 else 1e-6
        initial = residual.abs().amax(dims, keepdim=True)
        tol = atol + (6 * eps) * initial
        active = initial > tol
        pressure = torch.zeros_like(rhs)
        if not active.any():
            return pressure
        # Factor the two face metrics out of each application of -D a G.
        # gy[-1] = 0 makes the shifted y flux exactly zero at both walls.
        ax, ay = mobility.unbind(-3)
        ax, ay = ax / self.dx**2, ay * self._gy
        direction = self.solve(residual)
        rz = dot(residual, direction)
        interval = 4 if rhs.is_cuda else 1
        for i in range(max(128, 2 * (self.nx + self.ny))):
            fx = ax * (direction - direction.roll(-1, -2))
            fy = ay * (direction - direction.roll(-1, -1))
            action = fx - fx.roll(1, -2) + (fy - fy.roll(1, -1)) / self.dy
            step = torch.where(active, rz / dot(direction, action), 0.0)
            pressure = torch.addcmul(pressure, step, direction)
            residual = torch.addcmul(residual, -step, action)
            active = residual.abs().amax(dims, keepdim=True) > tol
            if (i + 1) % interval == 0 and not active.any():
                return self.compatible(pressure)
            z = self.solve(residual)
            next_rz = dot(residual, z)
            direction = torch.addcmul(z, torch.where(active, next_rz / rz, 0.0), direction)
            rz = next_rz
        raise RuntimeError("Variable-density PCG failed to converge")

    def project(
        self, u: Tensor, rho: Tensor | float, source: Tensor | float = 0.0
    ) -> tuple[Tensor, Tensor]:
        """Return velocity with D v = compatible(source), and pressure impulse.

        Both rho (kg/m³) and the dilatation source (1/s) broadcast to the
        cell grid. The pressure correction has homogeneous Neumann data.
        """
        if u.shape[-3:] != (2, self.nx, self.ny) or u.dtype != self.dtype:
            raise ValueError("Velocity must match the grid's shape and dtype")
        x, y = u.unbind(-3)
        flux = torch.stack((x, y * self._mask), -3)
        density = torch.as_tensor(rho, device=u.device, dtype=u.dtype).expand_as(x)
        expansion = torch.as_tensor(source, device=u.device, dtype=u.dtype).expand_as(x)
        if not (torch.isfinite(density) & (density > 0)).all():
            raise ValueError("Density must be finite and positive")
        return _Sternheimer.apply(flux, self.face_mobility(density), expansion, self)


class _Sternheimer(torch.autograd.Function):
    """Differentiate the converged pressure equation with one adjoint solve."""

    @staticmethod
    def forward(ctx, flux, mobility, expansion, grid):
        target = grid.compatible(expansion)
        pressure = grid._pressure(target - grid.divergence(flux), mobility)
        velocity = flux - mobility * grid.gradient(pressure)
        # Differencing the rounded pressure can magnify errors near a thin
        # wall cell. Apply a residual correction directly to the face speeds.
        defect = target - grid.divergence(velocity)
        if grid.dtype == torch.float32 or defect.abs().amax() > 2e-11:
            dp = grid._pressure(defect, mobility)
            velocity = velocity - mobility * grid.gradient(dp)
            pressure = pressure + dp
        ctx.grid = grid
        ctx.save_for_backward(pressure, mobility)
        return velocity, pressure

    @staticmethod
    def backward(ctx, grad_v, grad_p):
        pressure, mobility = ctx.saved_tensors
        grid = ctx.grid
        # Convert the Euclidean cotangent g_p - G^T a g_v to the V metric.
        hx, hy = (mobility * grad_v / grid._weights).unbind(-3)
        h = torch.stack((hx, hy * grid._mask), -3)
        adjoint = grid._pressure(grad_p / grid.dy + grid.divergence(h), mobility)
        grad_u = grad_v + grid._weights * grid.gradient(adjoint)
        grad_a = -grad_u * grid.gradient(pressure)
        return grad_u, grad_a, grid.dy * adjoint, None
