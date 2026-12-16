"""Milestone 2. Run full FP64 experiments via jsub or an isolated --fast-cpu check."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if socket.gethostname().lower().startswith("login"):
    raise SystemExit("Use jsub with benchmarks/hpc/he2_cross_lambda.sh")
sys.path[:0] = [
    str(ROOT / p)
    for p in ("benchmarks", "src", "upstream/PxD-World/src", "upstream/PxD-TransJEPA/src")
]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from he2_cross_inverse import run_inverse  # noqa: E402
from run_he2_wall_ht_bench import (  # noqa: E402
    L_INIT,
    MICRO,
    SEED,
    array,
    heat,
    propagate,
    sha,
    train,
    wave_metrics,
)
from pxd_md_world.he2_wall_ht import (  # noqa: E402
    CrossLambdaOracle,
    He2WallLWM,
    T_LAMBDA,
    UnconstrainedHe2Baseline,
    WallAutoencoder,
    WallGrid,
    equilibrium,
    integral,
    second_sound,
)
from pxd_md_world.he2_wall_ht.oracle_cross_lambda import energy, mass_flux  # noqa: E402

DT = 8e-6
NAMES = ("oracle", "m1_16", "lwm", "baseline")
LEGACY = ROOT / "checkpoints/he2_wall_ht.pt"


def pair(device, *, n=32, stretch=0.25, fine_stretch=None, dt=DT, ratio=2):
    fine = WallGrid(
        2 * n, 2 * n, stretch=stretch if fine_stretch is None else fine_stretch, device=device
    )
    grid = WallGrid(n, n, stretch=stretch, device=device)
    codec = WallAutoencoder(fine, grid, resolve_wall_lines=True)
    model = He2WallLWM(grid, dt, cross_lambda=True, wall_fraction=codec.wall_fraction)
    return CrossLambdaOracle(fine, dt / ratio), model, codec


def pulse(solvers, fast, archive):
    """Re-run the same two drives, observation window and speed fit as M1."""
    fine = solvers[0].grid
    bath, q = heat(fine, [(1.90, 6000, 0.01, 0), (1.90, 18000, 0.01, 0.00165)])
    steps = 64 if fast else 1024
    reports, temperatures, diagnostics, peaks = {}, [], [], []
    for name, solver in zip(NAMES, solvers):
        g = solver.grid
        codec = WallAutoencoder(fine, g)
        u = equilibrium(g, bath, L_INIT)
        old = energy(g, u)
        work = 0.0
        drive = codec.flux(q) if name != "oracle" else q
        samples, records, lines = [], [], []
        for i in range(steps):
            a = np.exp(-0.5 * (((i + 0.5) * DT - 0.000132) / 0.000052) ** 2)
            inp = torch.stack((a * drive[0], drive[1] * (i < 80)))
            if name == "baseline":
                u, net, ds, good = propagate(solver, u, inp, bath, True)
                work = work + net
            else:
                ds, good = 0.0, True
                for _ in range(round(DT / solver.dt)):
                    u, ledger = solver.step(u, inp, bath)
                    work = work + ledger.net_heat
                    ds = ds + integral(g, ledger.entropy)
                    good = good & (ledger.entropy.amin((-2, -1)) >= 0)
            div = g.divergence(mass_flux(u))
            rms = (integral(g, div.square()) / (g.height * g.lx)).sqrt()
            err = (energy(g, u) - old - work).abs()
            records.append(torch.stack((rms, err, ds, good.double(), div.abs().amax((-1, -2)))))
            if i < 64:
                decoded = u if name == "oracle" else codec.prolong(u, bath)
                samples.append(decoded[:, 4])
                lines.append(u[:, 5].amax((-1, -2)))
        data = array(torch.stack(records))
        if not np.isfinite(data).all():
            raise ArithmeticError(f"Nonfinite diagnostics in {name}")
        diagnostics.append(data)
        temperatures.append(torch.stack(samples))
        peaks.append(array(torch.stack(lines)))
        reports[name] = dict(
            max_div_rms=float(data[:, 0].max()),
            max_abs_div=float(data[:, 4].max()),
            max_energy_error_J_m=float(data[:, 1].max()),
            positivity_rate=float(data[:, 3].mean()),
            entropy_J_mK=data[:, 2].sum(0).tolist(),
            entropy_method="calorimetric residual" if name == "baseline" else "local dissipation",
        )
        print("Ledger", name, reports[name], flush=True)
    # Reuse the volume-weighted error and FWHM regression without renaming
    # any of the three methods in the frozen Milestone 1 benchmark.
    metrics = {}
    for i, name in enumerate(NAMES):
        metrics[name] = wave_metrics([temperatures[0], temperatures[i]], fine, DT)["lwm"]
        v = peaks[i].max(0)
        relative = abs(v / peaks[0].max(0) - 1)
        c, c0 = metrics[name]["speed_m_s"], metrics["oracle"]["speed_m_s"]
        metrics[name].update(
            speed_relative_error=abs(c / c0 - 1) if c is not None else None,
            peak_L_m2=v.tolist(),
            peak_L_relative_errors=relative.tolist(),
            peak_L_relative_mae=float(relative.mean()),
        )
    movie = array(torch.stack(temperatures))
    archive.update(
        fine_x=array(fine.x),
        fine_y=array(fine.y),
        fine_faces=array(fine.faces),
        pulse_T=movie,
        pulse_profiles=movie[:3, 51, 0].mean(-2),
        pulse_time_s=52 * DT,
        pulse_bath=1.90,
        pulse_lines=np.stack(peaks),
        diagnostics=np.stack(diagnostics),
    )
    return dict(
        steps=steps,
        pulse_steps=64,
        dt_s=DT,
        order=NAMES,
        landau_m_s=float(second_sound(1.90)),
        protocols="1.90 K, uniform 6 kW/m² Gaussian in time (132±52 µs), local 18 kW/m² square (640 µs, 1.65 mm sigma)",
        metrics="FWHM centroid slope 0.22-0.47 ms. Volume-weighted L2 on both fine movies to 0.512 ms. Mean absolute fractional error of the two native space-time vortex peaks.",
        models=metrics,
        conservation=reports,
        diagnostics=["div_rms", "energy_error_J_m", "entropy_J_mK", "nonnegative", "div_max"],
    )


def _simulate(solver, q, bath, lengths, movie_index=None, frame_stride=10):
    """First passage and peak up to the end of the pulse plus a common coast."""
    grid, dt = solver.grid, solver.dt
    u = equilibrium(grid, bath, L_INIT)
    duration = torch.as_tensor(lengths, device=q.device)
    steps = round((max(lengths) * dt + 0.00016) / dt)
    peak = bath.flatten()
    onset = torch.full_like(peak, float("inf"))
    peak_l = u[:, 5].amax((-2, -1))
    frames, times, inputs = [], [], []
    if movie_index is not None:
        frames.append(u[movie_index].clone())
        times.append(0.0)
        inputs.append(q[movie_index])
    for i in range(steps):
        drive = q * (i < duration[:, None])
        u, _ = solver.step(u, drive, bath)
        current = u[:, 4].amax((-1, -2))
        peak = torch.maximum(peak, current)
        peak_l = torch.maximum(peak_l, u[:, 5].amax((-1, -2)))
        onset = torch.where((current >= T_LAMBDA) & onset.isinf(), (i + 1) * dt, onset)
        if movie_index is not None and ((i + 1) % frame_stride == 0 or i + 1 == steps):
            frames.append(u[movie_index].clone())
            times.append((i + 1) * dt)
            inputs.append(drive[movie_index].clone())
    if not torch.isfinite(u).all() or not torch.isfinite(peak + peak_l).all():
        raise ArithmeticError("Nonfinite phase sweep")
    movie = {}
    if frames:
        movie = dict(
            movie_x=array(grid.x),
            movie_faces=array(grid.faces),
            movie_u=array(torch.stack(frames)),
            movie_time_s=np.array(times),
            movie_q=array(torch.stack(inputs)),
        )
    return array(torch.stack((peak, peak_l, onset))).T, movie


def _checks(hit, n):
    """Take adjacent safe/crossing pairs across the transition curve."""
    pairs = []
    for i, row in enumerate(hit):
        j = np.flatnonzero(row)
        if len(j) and j[0]:
            k = int(i * hit.shape[1] + j[0])
            pairs.append((k - 1, k))
    if not pairs:
        raise ArithmeticError("No duration bracket straddled lambda")
    indices = set()

    for k in np.linspace(0, len(pairs) - 1, min(len(pairs), n // 2), dtype=int):
        indices.update(pairs[k])

    for j, col in enumerate(hit.T):
        k = np.flatnonzero(col)
        if len(k) and k[0]:
            for i in [k[0] - 1, k[0]]:
                if len(indices) < n:
                    indices.add(int(i * hit.shape[1] + j))
    if len(indices) != n:
        raise ArithmeticError(f"Only {len(indices)} verification points")
    return sorted(indices)


def sweep(device, weights, fast, archive):
    # Resolve the steep corner with more q and duration samples. The 32² mesh
    # is stretched more strongly to match the fine first-cell heat capacity.
    oracle, model, codec = pair(device, stretch=1.22, fine_stretch=0.45, dt=4e-6, ratio=1)
    model.load_state_dict(weights)
    model.eval()
    peaks = (
        np.array([10, 55, 60] if fast else [10, 20, 30, 40, 50, 53, 54, 55, 56, 57.5, 59, 60])
        * 1000.0
    )
    ms = [0.4, 2.4, 3.2] if fast else [0.4, 0.8, 1.2, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2]
    lengths = np.rint(np.array(ms) * 1e-3 / model.dt).astype(int)
    durations = np.tile(lengths, len(peaks))
    bath, q = heat(oracle.grid, [(2.08, a, 0.01, 0.0031) for a in peaks for _ in lengths])
    rows, _ = _simulate(model, codec.flux(q), bath, durations)
    shape = len(peaks), len(ms)
    hit = np.isfinite(rows[:, 2]).reshape(shape)
    print("Sweep", hit.sum(), "/", hit.size, "peak K", rows[:, 0].max(), flush=True)
    checks = _checks(hit, 2 if fast else 12)
    # Also archive a complete high-load reference movie, independent of how
    # many neighboring points were chosen for quantitative validation.
    selection = [*checks, len(rows) - 1]
    validation, frames = _simulate(
        oracle,
        q[selection],
        bath[selection],
        durations[selection],
        movie_index=-1,
        frame_stride=40 if fast else 10,
    )
    reference = validation[:-1]
    oracle_hit = np.isfinite(reference[:, 2])
    if not oracle_hit.any() or oracle_hit.all() or not np.isfinite(validation[-1, 2]):
        raise ArithmeticError("Oracle checks did not bracket the transition")
    predicted = rows[checks]
    joint = np.isfinite(predicted[:, 2]) & oracle_hit

    def onset(times):
        return np.where(np.isfinite(times), times, np.nan)

    archive.update(
        **frames,
        peak_q=peaks,
        duration_s=lengths * model.dt,
        onset_s=onset(rows[:, 2].reshape(shape)),
        max_t=rows[:, 0].reshape(shape),
        max_l=rows[:, 1].reshape(shape),
        checked_indices=np.array(checks),
        oracle_q=np.repeat(peaks, len(ms))[checks],
        oracle_duration_s=durations[checks] * model.dt,
        oracle_onset_s=onset(reference[:, 2]),
        oracle_max_t=reference[:, 0],
        oracle_max_l=reference[:, 1],
    )

    def row(v):
        temp, lines, time = v
        return dict(
            helium_K=float(temp),
            L_m2=float(lines),
            onset_s=float(time) if np.isfinite(time) else None,
            post_quench_peak_K=float(temp) if np.isfinite(time) else None,
        )

    data = [
        dict(peak_W_m2=float(a), duration_s=float(d * model.dt), lwm=row(v))
        for a, d, v in zip(np.repeat(peaks, len(ms)), durations, rows)
    ]
    for ix, v in zip(checks, reference):
        data[ix]["oracle"] = row(v)
    return dict(
        bath_K=2.08,
        sigma_m=0.0031,
        centre_m=0.01,
        dt_s=model.dt,
        observation_s=frames["movie_time_s"][-1],
        stretch=[model.grid.stretch, oracle.grid.stretch],
        first_dy_m=[float(g.dy[0]) for g in (model.grid, oracle.grid)],
        sampling="Nonuniform grid refined near onset. All cases followed to 3.36 ms. First helium cell >= 2.1768 K. Null denotes no crossing.",
        cases=len(data),
        crossings=int(hit.sum()),
        fraction=float(hit.mean()),
        peak_K=float(rows[:, 0].max()),
        oracle_checks=len(checks),
        oracle_crossings=int(oracle_hit.sum()),
        matches=int((oracle_hit == np.isfinite(predicted[:, 2])).sum()),
        joint_crossings=int(joint.sum()),
        onset_mae_s=float(abs(reference[joint, 2] - predicted[joint, 2]).mean())
        if joint.any()
        else None,
        peak_mae_K=float(abs(reference[:, 0] - predicted[:, 0]).mean()),
        movie_oracle=row(validation[-1]),
        rows=data,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fast-cpu", action="store_true", help="Smoke test under .scratch/he2_cross_cpu"
    )
    fast = parser.parse_args().fast_cpu
    job = os.getenv("JH_JOBID") or os.getenv("LSB_JOBID")
    host = socket.gethostname()
    if not fast and not (job and host.startswith("node") and torch.cuda.is_available()):
        raise SystemExit("Use the GPU launcher via jsub or --fast-cpu")
    device = "cpu" if fast else "cuda"
    if fast:
        torch.set_num_threads(1)
    torch.manual_seed(SEED)
    start = perf_counter()
    dest = ROOT / ".scratch/he2_cross_cpu" if fast else ROOT
    checkpoint = dest / "checkpoints/he2_cross_lambda.pt"
    checkpoint.parent.mkdir(exist_ok=True, parents=True)
    report = dest / "benchmarks/he2_cross_lambda_benchmark.json"
    report.parent.mkdir(exist_ok=True, parents=True)
    archive = report.with_name("he2_cross_lambda_snapshots.npz")
    paths = [
        Path(__file__),
        ROOT / "benchmarks/run_he2_wall_ht_bench.py",
        ROOT / "benchmarks/he2_cross_inverse.py",
        ROOT / "benchmarks/hpc/he2_cross_lambda.sh",
        ROOT / "scripts/render_he2_cross_lambda_results.py",
        LEGACY,
        *sorted(ROOT.glob("src/pxd_md_world/he2_wall_ht/*.py")),
    ]
    oracle, model, codec = pair(device)
    legacy = He2WallLWM(WallGrid(16, 16, device=device), DT)
    legacy.load_state_dict(torch.load(LEGACY, weights_only=True, map_location=device)["lwm"])
    baseline = UnconstrainedHe2Baseline().to(device=device, dtype=torch.float64)
    baseline.grid, baseline.dt = model.grid, model.dt
    config = dict(
        fine=64,
        coarse=32,
        stretch=model.grid.stretch,
        dt_macro_s=DT,
        dt_micro_s=oracle.dt,
        train_dt_s=DT / MICRO,
        lines_initial_m2=L_INIT,
        seed=SEED,
        precision="float64",
        cross_lambda=True,
        wall_fraction=codec.wall_fraction,
    )
    result = dict(
        config=config,
        fast_cpu=fast,
        job_id=job,
        hostname=host,
        device=device,
        gpu=None if fast else torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        sources={p.relative_to(ROOT).as_posix(): sha(p) for p in paths},
    )
    print("Cross-lambda", config, result["gpu"], flush=True)
    # Reuse M1's disjoint protocols, shared batches and optimizer. Fine labels
    # use ten substeps. Evaluation uses two, within the milder mesh's CFL.
    labels = CrossLambdaOracle(oracle.grid, DT / MICRO)
    result["training"] = train((labels, model, baseline), codec, fast)
    torch.save(
        dict(config=config, lwm=model.state_dict(), baseline=baseline.state_dict()), checkpoint
    )
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["lwm"])
    baseline.load_state_dict(saved["baseline"])
    fields = {}
    with torch.no_grad():
        result["pulse"] = pulse((oracle, legacy, model, baseline), fast, fields)
        print("Pulse", result["pulse"]["models"], flush=True)
        result["sweep"] = sweep(device, saved["lwm"], fast, fields)
        print(
            "Phase validation",
            {k: v for k, v in result["sweep"].items() if k != "rows"},
            flush=True,
        )
        np.savez_compressed(archive, **fields)
    ref, inv, _ = pair(
        device, n=8 if fast else 32, stretch=0.45, dt=44e-6 if fast else 11e-6, ratio=2
    )
    inv.load_state_dict(saved["lwm"])
    inv.eval().requires_grad_(False)
    result["inverse"] = run_inverse(inv, ref, fast=fast)
    result["inverse"].update(
        fine=ref.grid.nx,
        coarse=inv.grid.nx,
        stretch=inv.grid.stretch,
        oracle_dt_s=ref.dt,
        lines_initial_m2=1e8,
    )
    result["elapsed_s"] = perf_counter() - start
    result["artifacts"] = {p.relative_to(dest).as_posix(): sha(p) for p in (checkpoint, archive)}
    report.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print("Completed", report, result["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
