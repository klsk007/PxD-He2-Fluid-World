"""Paired sparse inverse benchmarks. Same noisy data and optimization budgets."""

from __future__ import annotations

from time import perf_counter

import torch

from pxd_md_world.he2_wall_ht.inverse_sensors import (
    gaussian_flux,
    invert_hotspots,
    invert_kapitza,
    sensor_locations,
    sensor_traces,
)
from pxd_md_world.he2_wall_ht.oracle_hvbk_wall import equilibrium
from pxd_md_world.he2_wall_ht.properties_he2 import wall_temperature

NOISE_K = 0.05e-3
SEED = 230415


def _timed(fn, grid):
    def sync():
        if grid.device.type == "cuda":
            torch.cuda.synchronize(grid.device)

    sync()
    start = perf_counter()
    result = fn()
    sync()
    return result, perf_counter() - start


def _noise(t, generator):
    return NOISE_K * torch.randn(t.shape, device=t.device, dtype=t.dtype, generator=generator)


def _initialize(observed, bath, grid):
    # Circular centre of signal power at the eight sensors. No heater, wall
    # temperature, or other ground-truth information is used for the seed.
    angle = 2 * torch.pi * sensor_locations(grid)[:, 0] / grid.lx
    power = (observed - bath).square().sum(1)
    phi = torch.atan2(power @ angle.sin(), power @ angle.cos())
    x = (phi * grid.lx / (2 * torch.pi)) % grid.lx
    return torch.stack((torch.full_like(x, 16500), x, torch.full_like(x, 0.002)), -1)


def _compare(truth, seed, fitted, lx):
    def error(fit):
        dq, dx, ds = (fit - truth).abs().unbind(-1)
        return dict(
            q_relative=float(dq / truth[0]),
            centre_mm=float(torch.minimum(dx, lx - dx) * 1000),
            sigma_relative=float(ds / truth[2]),
        )

    row = dict(truth=truth.tolist(), initial=seed.tolist())
    for name, fit in fitted.items():
        row[name] = fit.tolist()
        row[name + "_error"] = error(fit)
    return row


def _hotspots(model, oracle, bath, truth, pulse, stride, generator, iterations):
    grid = oracle.grid
    fine_pulse = pulse.repeat_interleave(stride)
    fine = sensor_traces(oracle, truth, bath, fine_pulse, stride=stride)
    observed = fine + _noise(fine, generator)
    double = truth.ndim == 3
    if double:
        # One source per half-channel, initialized at the two midpoints.
        seed = grid.x.new_tensor([[[16000, 0.005, 0.002], [16000, 0.015, 0.002]]])
    else:
        seed = _initialize(observed, bath, grid)
    fits, signals, result = {}, {}, {"iterations": iterations}
    for name, solver, envelope, step in (
        ("adjoint", model, pulse, 1),
        ("fd", oracle, fine_pulse, stride),
    ):

        def solve():
            return invert_hotspots(
                solver,
                observed,
                seed,
                bath,
                envelope,
                stride=step,
                iterations=iterations,
                finite_difference=name == "fd",
            )

        fits[name], result[name + "_s"] = _timed(solve, grid)
        signals[name] = sensor_traces(solver, fits[name], bath, envelope, stride=step)
        result[name + "_rms_mk"] = float((signals[name] - observed).square().mean().sqrt() * 1000)
    result["speedup"] = result["fd_s"] / result["adjoint_s"]
    result["cases"] = [
        _compare(
            params,
            seed.reshape(-1, 3)[i],
            {key: value.reshape(-1, 3)[i] for key, value in fits.items()},
            grid.lx,
        )
        for i, params in enumerate(truth.reshape(-1, 3))
    ]
    result["bath_K"] = bath.flatten().tolist()
    result["measured_delta_mK"] = ((observed - bath) * 1000).tolist()
    for name in fits:
        errors = [row[name + "_error"] for row in result["cases"]]
        result[name + "_mae"] = {
            key: sum(item[key] for item in errors) / len(errors) for key in errors[0]
        }
    if double:
        return result

    # Preselect the first test case and its highest-power sensor.
    index = int((observed[0] - bath[0]).square().sum(0).argmax())
    time_ms = torch.arange(1, len(pulse) + 1, dtype=pulse.dtype) * (model.dt * 1000)

    def profile(params):
        return (gaussian_flux(grid, params)[0] * 0.001).tolist()

    def trajectory(trace):
        return ((trace[0, :, index] - bath[0, 0, 0]) * 1000).tolist()

    result["example"] = dict(
        x_mm=(grid.x * 1000).tolist(),
        true_kw_m2=profile(truth),
        adjoint_kw_m2=profile(fits["adjoint"]),
        fd_kw_m2=profile(fits["fd"]),
        time_ms=time_ms.tolist(),
        sensor_index=index,
        observed_mk=trajectory(observed),
        adjoint_mk=trajectory(signals["adjoint"]),
        fd_mk=trajectory(signals["fd"]),
    )
    return result


def _kapitza(model, oracle, stride, generator, fast):
    """Known uniform flux. Cache the liquid solution once per inverse method."""
    grid = oracle.grid
    truth = grid.x.new_tensor([740.0, 3.45])
    bath = grid.x.new_tensor([1.72, 1.85, 1.95, 2.02])[:, None, None]
    levels = grid.x.new_tensor([1000, 5000, 11000, 21000]).repeat_interleave(1 if fast else 6)
    flux = levels.expand(len(bath), -1)

    def measure(solver, ratio):
        state = equilibrium(solver.grid, bath)
        liquid = []
        for level in levels.unbind():
            q = level.expand(len(bath), solver.grid.nx)
            for _ in range(ratio):
                state, _ = solver.step(state, q, bath)
            liquid.append(state[:, 4, solver.grid.nx // 2, 0])
        return torch.stack(liquid, 1)

    liquid = measure(oracle, stride)
    wall = wall_temperature(liquid, flux, *truth.unbind())
    obs = (wall + _noise(wall, generator)) - (liquid + _noise(liquid, generator))
    report = dict(
        method="Known flux. One cached liquid solve per fit. Joint a_K,n fit to noisy solid "
        "minus noisy adjacent fluid temperature. Timing includes the liquid solve.",
        bath_K=bath.flatten().tolist(),
        q_W_m2=levels.tolist(),
        measured_jump_K=obs.tolist(),
        truth=truth.tolist(),
        initial=[600, 3.2],
        iterations=20,
    )
    for name, solver, step in (("adjoint", model, 1), ("fd", oracle, stride)):

        def identify():
            return invert_kapitza(measure(solver, step), flux, obs, finite_difference=name == "fd")

        fit, report[name + "_s"] = _timed(identify, grid)
        report[name] = fit.tolist()
        report[name + "_relative_error"] = ((fit / truth) - 1).abs().tolist()
    report["speedup"] = report["fd_s"] / report["adjoint_s"]
    return report


@torch.no_grad()
def run_inverse(model, oracle, *, fast=False):
    """Use independent noisy fine-grid observations for all inverse problems."""
    grid = oracle.grid
    generator = torch.Generator(device=grid.device).manual_seed(SEED)
    stride = round(model.dt / oracle.dt)
    if stride < 1 or abs(stride * oracle.dt - model.dt) > 1e-14:
        raise ValueError("The observation clock must be shared by both solvers")
    steps = round(0.00069 / model.dt)
    time = (torch.arange(steps, device=grid.device, dtype=grid.dtype) + 0.5) * model.dt
    pulse = (torch.pi * (time / 0.00030).clamp(max=1)).sin().square()
    cases = grid.x.new_tensor(
        [
            [1.90, 18000, 0.0081, 0.00215],
            [1.82, 13500, 0.0152, 0.00165],
            [1.95, 21000, 0.0038, 0.00255],
            [1.88, 15800, 0.0119, 0.00145],
            [1.78, 23000, 0.0176, 0.00185],
        ]
    )
    if fast:
        cases = cases[:1]
    result = _hotspots(
        model, oracle, cases[:, :1, None], cases[:, 1:], pulse, stride, generator, 7 if fast else 14
    )
    result.update(
        seed=SEED,
        noise_K=NOISE_K,
        sensors_m=sensor_locations(grid).tolist(),
        dt_s=model.dt,
        oracle_dt_s=oracle.dt,
        initial_vortex_density_m2=1.0e8,
        pulse=pulse.tolist(),
        parameter_units=["W/m²", "m", "m"],
        method="Independent batched L-BFGS, signal-power centroid seed. Timings cover fitting "
        "only. Per iteration one LWM forward and implicit adjoint vs 1+2d batched "
        "fine Oracle solves with central differences. Speedup = FD time / adjoint time.",
    )
    print("Hot spot inversion (s)", result["adjoint_s"], result["fd_s"], flush=True)
    if not fast:
        pair = grid.x.new_tensor([[[19000, 0.0042, 0.0017], [13500, 0.0141, 0.0021]]])
        result["double_hotspot"] = _hotspots(
            model, oracle, grid.x.new_tensor([[[1.90]]]), pair, pulse, stride, generator, 20
        )
    result["kapitza"] = _kapitza(model, oracle, stride, generator, fast)
    return result
