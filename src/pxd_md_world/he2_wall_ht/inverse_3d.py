"""Sparse 3-D thermometry and identification of a periodic wall heat flux.

The 25 heater amplitudes specify a continuous field, shared by fine and
coarse solvers. Only observations of the liquid temperature enter the fit.
"""

from __future__ import annotations

from time import perf_counter

import torch
from torch import Tensor

from .elliptic_scf_3d import EllipticProjection3D
from .oracle_3d_channel import equilibrium

_WIDTH_M = 0.002
_FD_STEP = 1.0e-5


def heat_flux_map(grid: EllipticProjection3D, amplitudes: Tensor) -> Tensor:
    """Nonnegative periodic RBF field in W/m², (batch,25) → (batch,nx,nz).

    Use a Gaussian of chordal distance to each of 5 × 5 evenly spaced
    centres. Partition of unity preserves a uniform heater at any resolution.
    """
    if amplitudes.ndim != 2 or amplitudes.shape[1] != 25:
        raise ValueError("Expected 25 wall amplitudes per sample")
    if not (torch.isfinite(amplitudes) & (amplitudes >= 0)).all():
        raise ValueError("Wall amplitudes must be finite and nonnegative")

    def basis(x, length):
        centres = (torch.arange(5, device=x.device, dtype=x.dtype) + 0.5) / 5
        chord = (length / torch.pi) * torch.sin(torch.pi * (x[:, None] / length - centres))
        return torch.softmax(-0.5 * (chord / _WIDTH_M).square(), dim=1)

    return basis(grid.x, grid.lx) @ amplitudes.reshape(-1, 5, 5) @ basis(grid.z, grid.lz).T


def sensor_locations_3d(grid: EllipticProjection3D) -> Tensor:
    """Sixteen staggered (x,y,z) sites [m] at half height.

    Offset the rows and columns of the 4 × 4 array to break the spatial
    aliasing of second harmonics on an exactly regular 4 × 4 lattice.
    """
    idx = torch.arange(4, device=grid.device, dtype=grid.dtype)
    i, j = torch.cartesian_prod(idx, idx).unbind(-1)
    x = (i + 0.5 + 0.25 * ((3 * j) % 4 - 1.5)) * (grid.lx / 4)
    z = (j + 0.5 - 0.25 * (i - 1.5)) * (grid.lz / 4)
    return torch.stack((x, torch.full_like(x, grid.height / 2), z), -1)


def _interpolate(grid, points):
    """Cache the eight interpolation weights on the stretched mesh."""
    x, y, z = points.unbind(-1)
    xi = x / grid.dx - 0.5
    zi = z / grid.dz - 0.5
    i, k = xi.floor().long(), zi.floor().long()
    j = torch.searchsorted(grid.y, y.contiguous()).clamp(1, grid.ny - 1) - 1
    wy = ((y - grid.y[j]) / (grid.y[j + 1] - grid.y[j])).clamp(0, 1)
    offsets = torch.arange(2, device=x.device)
    a, b, c = torch.cartesian_prod(offsets, offsets, offsets).unbind(-1)
    ix, iy, iz = (i[:, None] + a) % grid.nx, j[:, None] + b, (k[:, None] + c) % grid.nz

    def weight(offset, frac):
        return torch.where(offset.bool(), frac[:, None], 1 - frac[:, None])

    weights = weight(a, xi - i) * weight(b, wy) * weight(c, zi - k)

    def read(t):
        return (weights * t[:, ix, iy, iz]).sum(-1)

    return read


def sensor_traces_3d(
    model,
    amplitudes: Tensor,
    bath: Tensor,
    pulse: Tensor,
    *,
    stride: int = 1,
    points: Tensor | None = None,
) -> Tensor:
    """Differentiable temperatures [K] of shape (batch, samples, sensors).

    The common dimensionless pulse has one entry per solver step. Sample
    after each stride steps, using trilinear interpolation at fixed SI sites.
    """
    if pulse.ndim != 1 or stride < 1 or len(pulse) < stride or len(pulse) % stride:
        raise ValueError("Pulse must span an integer number of sampling intervals")
    grid = model.grid
    if grid.ny < 2:
        raise ValueError("Sensor interpolation requires at least two vertical cells")
    read = _interpolate(grid, sensor_locations_3d(grid) if points is None else points)
    profile = heat_flux_map(grid, amplitudes)
    bath = bath.reshape(-1, 1, 1, 1).expand(len(amplitudes), 1, 1, 1)
    state = equilibrium(grid, bath)
    samples = []
    for i, weight in enumerate(pulse.unbind(), 1):
        state, _ = model.step(state, profile * weight, bath)
        if i % stride == 0:
            samples.append(read(state[:, 6]))
    return torch.stack(samples, 1)


def invert_heat_flux_map(
    model,
    observed: Tensor,
    initial: Tensor,
    bath: Tensor,
    pulse: Tensor,
    *,
    iterations: int = 10,
    finite_difference: bool = False,
    stride: int = 1,
    points: Tensor | None = None,
) -> Tensor:
    """Fit one (1,25) map from sparse (1,samples,sensors) data with L-BFGS.

    Optimize dimensionless square-root amplitudes to enforce positivity.
    Each iteration uses exactly one fresh gradient evaluation. Without line
    search, guard against a last uphill step by keeping the evaluated point
    of minimum measured sensor misfit. No spatial regularizer or wall data.
    """
    if points is None:
        points = sensor_locations_3d(model.grid)
    if stride < 1 or observed.shape != (1, len(pulse) // stride, len(points)):
        raise ValueError("Expected one complete set of temperature traces")
    if iterations < 1 or initial.shape != (1, 25) or not (initial > 0).all():
        raise ValueError("Expected a positive iteration budget and 25 positive initial amplitudes")
    seed = initial.detach()
    target = observed.detach()
    offsets = torch.eye(25, device=seed.device, dtype=seed.dtype) * _FD_STEP
    x = torch.zeros_like(seed, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [x], max_iter=1, history_size=8, tolerance_grad=0, tolerance_change=0
    )
    values, trials = [], []

    def decode(v):
        return seed * (1 + 0.5 * v).square()

    def loss(v):
        t = sensor_traces_3d(model, decode(v), bath, pulse, stride=stride, points=points)
        return ((t - target) * 1000).square().mean((1, 2))

    def closure():
        if finite_difference:
            # One batch contains the centre and all 25 one-sided probes.
            with torch.no_grad():
                probes = loss(torch.cat((x, x + offsets)))
                value = probes[0]
                x.grad = ((probes[1:] - value) / _FD_STEP)[None]
        else:
            with torch.enable_grad():
                value = loss(x)[0]
                (x.grad,) = torch.autograd.grad(value, x)
        values.append(value.detach())
        trials.append(x.detach().clone())
        return value.detach()

    for _ in range(iterations):
        optimizer.step(closure)
    errors = torch.stack(values)
    if not torch.isfinite(errors).all():
        raise ArithmeticError("Nonfinite inverse objective")
    return decode(torch.stack(trials)[errors.argmin()])


@torch.no_grad()
def benchmark_inverse(oracle, model, ratio: int, fast: bool = False):
    """Pair a coarse implicit adjoint with 26 batched fine solves per gradient."""
    if ratio < 1 or abs(oracle.dt * ratio - model.dt) > 1e-14:
        raise ValueError("The fine and coarse sensor clocks must agree")
    grid = oracle.grid
    seed = 730481
    noise_k = 0.05e-3
    bath = grid.x.new_full((1, 1, 1, 1), 1.75)
    truth = (
        grid.x.new_tensor(
            [
                [8, 11, 14, 9, 6],
                [9, 25, 32, 15, 6],
                [8, 16, 15, 9, 8],
                [5, 8, 9, 19, 24],
                [6, 7, 8, 14, 15],
            ]
        ).reshape(1, 25)
        * 1000
    )
    initial = torch.full_like(truth, 12000)
    steps = round(0.00052 / model.dt)
    times = torch.arange(1, steps + 1, device=grid.device, dtype=grid.dtype) * model.dt
    pulse = torch.sin(torch.pi * ((times - 0.5 * model.dt) / 0.00030).clamp(max=1)).square()
    fine_pulse = pulse.repeat_interleave(ratio)
    points = sensor_locations_3d(grid)
    clean = sensor_traces_3d(oracle, truth, bath, fine_pulse, stride=ratio, points=points)
    rng = torch.Generator(device=grid.device).manual_seed(seed)
    observed = clean + noise_k * torch.randn(
        clean.shape, device=grid.device, dtype=grid.dtype, generator=rng
    )
    iterations = 4 if fast else 10
    report = dict(
        method="L-BFGS, uniform seed, square-root amplitudes. Each gradient uses one LWM "
        "forward and implicit adjoint or one batch of 26 Oracle forward solves. "
        "Synchronized fit times exclude warm-up, data generation and scoring.",
        basis="5x5 normalized periodic chordal Gaussian",
        parameter_count=25,
        sample_count=steps,
        width_m=_WIDTH_M,
        fd_step=_FD_STEP,
        fd_rollouts_per_gradient=26,
        iterations=iterations,
        seed=seed,
        noise_k=noise_k,
        bath_k=bath.item(),
        frequency_hz=1 / model.dt,
        oracle_stride=ratio,
        sensors_m=points.tolist(),
        pulse=pulse.tolist(),
        observed_k=observed[0].tolist(),
        initial_w_m2=initial[0].tolist(),
        true_w_m2=truth[0].tolist(),
    )
    q_true = heat_flux_map(grid, truth)
    report["initial_relative_l2"] = float(
        (heat_flux_map(grid, initial) - q_true).norm() / q_true.norm()
    )
    arrays = {"q_true": q_true[0].cpu().numpy()}

    def sync():
        if grid.device.type == "cuda":
            torch.cuda.synchronize(grid.device)

    for name, solver, weights, stride in (
        ("adjoint", model, pulse, 1),
        ("fd", oracle, fine_pulse, ratio),
    ):

        def fit(n, samples):
            return invert_heat_flux_map(
                solver,
                observed[:, :samples],
                initial,
                bath,
                weights[: stride * samples],
                iterations=n,
                finite_difference=name == "fd",
                stride=stride,
                points=points,
            )

        fit(1, 1)
        sync()
        start = perf_counter()
        result = fit(iterations, steps)
        sync()
        elapsed = perf_counter() - start
        q = heat_flux_map(grid, result)
        traces = sensor_traces_3d(solver, result, bath, weights, stride=stride, points=points)
        report[name + "_w_m2"] = result[0].tolist()
        report[name + "_s"] = elapsed
        report[name + "_relative_l2"] = float((q - q_true).norm() / q_true.norm())
        report[name + "_coefficient_relative_l2"] = float((result - truth).norm() / truth.norm())
        report[name + "_rmse_w_m2"] = float((q - q_true).square().mean().sqrt())
        report[name + "_sensor_rmse_mk"] = float((traces - observed).square().mean().sqrt() * 1000)
        arrays["q_" + name] = q[0].cpu().numpy()
        print(
            f"Inverse {name} took {elapsed:.3f} s, L2 {report[name + '_relative_l2']:.3%}",
            flush=True,
        )
    report["speedup"] = report["fd_s"] / report["adjoint_s"]
    return report, arrays
