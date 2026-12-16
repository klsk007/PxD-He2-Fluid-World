"""Differentiable thermometry and joint identification of wall parameters.

Temperatures and heater parameters use SI units throughout. The forward map
calls the real stepper, including the implicit pressure adjoint at every step.
No future state, fine temperature field or wall measurement enters the remote
hot-spot fit.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .elliptic_scf import WallGrid
from .oracle_hvbk_wall import equilibrium
from .properties_he2 import wall_temperature


def gaussian_flux(grid: WallGrid, params: Tensor) -> Tensor:
    """One or several periodic Gaussian sources, shape (B,[K,]3) -> (B,nx).

    The last axis is peak heat flux (W/m²), centre (m), width (m).
    """
    if params.ndim not in (2, 3) or params.shape[-1] != 3:
        raise ValueError("Expected (batch,3) or (batch,sources,3) Gaussian parameters")
    peak, centre, width = params.reshape(len(params), -1, 3).unbind(-1)
    dx = (grid.x - centre[..., None] + grid.lx / 2) % grid.lx - grid.lx / 2
    return (peak[..., None] * torch.exp(-0.5 * (dx / width[..., None]).square())).sum(1)


def sensor_locations(grid: WallGrid) -> Tensor:
    """Two staggered rows at 50% and 85% channel height. Returns (8,2) in m."""
    x = (torch.arange(8, device=grid.device, dtype=grid.dtype) + 0.5) * (grid.lx / 8)
    y = x.new_tensor([0.50, 0.85]).repeat(4) * grid.height
    return torch.stack((x, y), -1)


def _interpolate(grid: WallGrid, points: Tensor):
    """Bilinear readout at identical physical coordinates on every grid."""
    x, y = points.unbind(-1)
    xi = x / grid.dx - 0.5
    i = xi.floor().long()
    wx = xi - i
    j = torch.searchsorted(grid.y, y.contiguous()).clamp(1, grid.ny - 1)
    wy = ((y - grid.y[j - 1]) / (grid.y[j] - grid.y[j - 1])).clamp(0, 1)
    left, right = i % grid.nx, (i + 1) % grid.nx

    def read(t):
        t0 = torch.lerp(t[:, left, j - 1], t[:, right, j - 1], wx)
        t1 = torch.lerp(t[:, left, j], t[:, right, j], wx)
        return torch.lerp(t0, t1, wy)

    return read


def sensor_traces(model, params: Tensor, bath: Tensor, pulse: Tensor, *, stride: int = 1) -> Tensor:
    """Return (B, time, 8) remote temperatures at the ends of sampling intervals.

    Bath is (B,1,1), pulse is a common 1-D dimensionless envelope sampled
    once per solver step. Use stride to align fine and coarse sample times.
    """
    grid = model.grid
    if grid.ny < 2:
        raise ValueError("Remote sensor interpolation needs at least two cells in y")
    if pulse.ndim != 1 or stride < 1 or len(pulse) < stride or len(pulse) % stride:
        raise ValueError("Expected a 1D pulse spanning whole sampling intervals")
    read = _interpolate(grid, sensor_locations(grid))
    profile = gaussian_flux(grid, params)
    bath = bath.reshape(-1, 1, 1).expand(len(params), 1, 1)
    state = equilibrium(grid, bath)
    samples = []
    for i, w in enumerate(pulse.unbind(), 1):
        state, _ = model.step(state, profile * w, bath)
        if i % stride == 0:
            samples.append(read(state[:, 4]))
    return torch.stack(samples, 1)


def _lbfgs(loss, initial: Tensor, iterations: int, finite_difference: bool) -> Tensor:
    """Independent small L-BFGS solves, vectorized over experiments.

    Each evaluation spends one rollout on the adjoint path or 1+2d rollouts
    (batched) on the central difference path. Bounded steps and independently
    backtracked rejected trials keep either method on the same evaluation
    budget. Loss receives (probes, cases, parameters) and returns (probes,cases).
    """

    def dot(a, b):
        return (a * b).sum(-1, keepdim=True)

    def evaluate(x):
        if finite_difference:
            h = torch.finfo(x.dtype).eps ** (1 / 3)
            offsets = torch.eye(x.size(-1), device=x.device, dtype=x.dtype)[:, None] * h
            with torch.no_grad():
                values = loss(torch.cat([x[None], x + offsets, x - offsets]))
            plus, minus = values[1:].chunk(2)
            return values[0, :, None], (plus - minus).T / (2 * h)
        with torch.enable_grad():
            v = x.detach().requires_grad_(True)
            values = loss(v[None])
            (grad,) = torch.autograd.grad(values.sum(), v)
        return values.detach().T, grad

    if iterations < 1:
        raise ValueError("Expected a positive L-BFGS evaluation budget")
    x = initial.detach()
    value, grad = evaluate(x)
    history = []
    accept = torch.ones_like(value, dtype=torch.bool)
    step = torch.zeros_like(x)
    for _ in range(iterations - 1):
        direction = -grad
        factors = []
        for s, y, rho in reversed(history):
            alpha = rho * dot(s, direction)
            direction = direction - alpha * y
            factors.append(alpha)
        for (s, y, rho), alpha in zip(history, reversed(factors)):
            direction = direction + s * (alpha - rho * dot(y, direction))
        direction = direction / (direction.abs().amax(-1, keepdim=True) / 0.4).clamp_min(1)
        # An uphill trial is bisected from the last accepted point.
        step = torch.where(accept, direction, 0.5 * step)
        trial = x + step
        new_value, new_grad = evaluate(trial)
        s, y = trial - x, new_grad - grad
        accept = new_value <= value
        x = torch.where(accept, trial, x)
        value = torch.where(accept, new_value, value)
        grad = torch.where(accept, new_grad, grad)
        sy = dot(s, y)
        rho = torch.where(accept & (sy > 1e-16), sy.reciprocal(), 0)
        history.append((s, y, rho))
        history = history[-6:]
    if not torch.isfinite(torch.cat((x, value, grad), -1)).all():
        raise ArithmeticError("Nonfinite inverse estimate")
    return x


def invert_hotspots(
    model,
    observed: Tensor,
    initial: Tensor,
    bath: Tensor,
    pulse: Tensor,
    *,
    iterations: int = 12,
    finite_difference: bool = False,
    stride: int = 1,
) -> Tensor:
    """Fit one or more Gaussian heaters per case, returning SI parameters.

    log amplitudes and log widths enforce positivity. Position is measured in
    units of the initial width and wrapped periodically. Normalize each loss by
    its own measured temperature signal energy for stable independent steps.
    """
    count = len(initial)
    if initial.ndim not in (2, 3) or initial.shape[-1] != 3:
        raise ValueError("Expected (batch,3) or (batch,sources,3) initial heaters")
    if stride < 1 or observed.shape != (count, len(pulse) // stride, 8):
        raise ValueError("Expected observed temperatures of shape (batch,samples,8)")
    seed = initial.detach().reshape(count, -1, 3)
    bath = bath.reshape(-1, 1, 1).expand(count, 1, 1)
    observed = observed.detach()
    energy = (observed - bath).square().sum((-1, -2)).clamp_min(1e-18)

    def decode(x):
        amplitude, centre, width = seed.unbind(-1)
        dq, dx, dw = x.reshape(-1, count, seed.size(1), 3).unbind(-1)
        return torch.stack(
            (amplitude * dq.exp(), (centre + width * dx) % model.grid.lx, width * dw.exp()), -1
        )

    def loss(x):
        params = decode(x).flatten(0, 1)
        t = sensor_traces(model, params, bath.repeat(len(x), 1, 1), pulse, stride=stride)
        residual = t.reshape(len(x), *observed.shape) - observed
        return 0.5 * residual.square().sum((-1, -2)) / energy

    solution = _lbfgs(loss, torch.zeros_like(seed.flatten(1)), iterations, finite_difference)
    return decode(solution).reshape_as(initial)


def invert_kapitza(
    fluid: Tensor,
    flux: Tensor,
    observed_jump: Tensor,
    *,
    initial=(600.0, 3.2),
    iterations: int = 20,
    finite_difference: bool = False,
) -> Tensor:
    """Fit a common (a_K, n) to collocated solid-minus-liquid temperature traces.

    Prescribed heat flux decouples fluid dynamics from the unknown wall law.
    Cache a single forward fluid solution and differentiate the solid response.
    Diagonalize the approximate parameter correlation around a reference wall
    temperature: a higher exponent requires a smaller prefactor.
    """
    fluid, flux, observed_jump = (v.detach().flatten() for v in (fluid, flux, observed_jump))
    a0, n0 = initial

    def decode(x):
        scale, delta = x.unbind(-1)
        return torch.stack((a0 * (scale - 1.2 * delta).exp(), n0 + delta), -1)

    def loss(x):
        a, n = decode(x).unbind(-1)
        predicted = wall_temperature(fluid, flux, a[..., None], n[..., None]) - fluid
        return 0.5 * (predicted - observed_jump).square().sum(-1) / observed_jump.square().sum()

    fit = _lbfgs(loss, fluid.new_zeros(1, 2), iterations, finite_difference)
    return decode(fit)[0]
