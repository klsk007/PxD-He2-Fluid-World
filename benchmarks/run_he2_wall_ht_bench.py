"""Train and evaluate on a single scheduled GPU, or run a small isolated CPU smoke test."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if socket.gethostname().lower().startswith("login"):
    raise SystemExit("Use jsub with benchmarks/hpc/he2_wall_ht.sh")
sys.path[:0] = [
    str(ROOT / p) for p in ("src", "upstream/PxD-World/src", "upstream/PxD-TransJEPA/src")
]

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pxd_md_world.he2_wall_ht import (  # noqa: E402
    HVBKWallOracle,
    He2WallLWM,
    T_LAMBDA,
    UnconstrainedHe2Baseline,
    WallAutoencoder,
    WallGrid,
    energy,
    equilibrium,
    integral,
    mass_flux,
    pack,
    properties,
    second_sound,
    steady_channel,
    thermal_energy,
    wall_temperature,
)

SEED = 81205
NAMES = ("oracle", "lwm", "baseline")
MICRO = 10
L_INIT = 1.0e10  # m^-2, identical remanent tangle except in fully developed GM flow


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array(t):
    return t.detach().cpu().numpy()


def heat(grid, parameters):
    """Each protocol is (bath K, peak W/m², x centre m, Gaussian sigma m or zero)."""
    t, peak, x, sigma = grid.x.new_tensor(parameters).unbind(-1)
    r = (grid.x - x[:, None] + grid.lx / 2) % grid.lx - grid.lx / 2
    profile = torch.exp(-0.5 * (r / sigma[:, None].clamp_min(1.0e-12)).square())
    profile = torch.where(sigma[:, None] > 0, profile, 1.0)
    return t[:, None, None], peak[:, None] * profile


def models(fine, coarse, dt):
    return (
        HVBKWallOracle(fine, dt / MICRO),
        He2WallLWM(coarse, dt),
        UnconstrainedHe2Baseline().to(device=coarse.device, dtype=coarse.dtype),
    )


def training_set(oracle, codec, fast):
    """Store every tenth resolved state. No evaluation trajectory is used here."""
    rng = np.random.default_rng(SEED)
    n, length = (6, 12) if fast else (48, 144)
    temps = rng.permutation(np.linspace(1.75, 2.0, n))
    profiles = []
    durations = []
    for i, amplitude in enumerate(np.linspace(500, 25000, n)):
        sigma = rng.uniform(0.0008, 0.0036) if i % 2 else 0.0
        profiles.append([temps[i], amplitude, rng.uniform(0, 0.02), sigma])
        durations.append(int(rng.integers(length // 6, 3 * length // 4)) if i % 4 >= 2 else length)
    bath, q = heat(oracle.grid, profiles)
    duration = torch.tensor(durations, device=q.device)
    u = equilibrium(oracle.grid, bath, L_INIT)
    states, inputs = [codec.restrict(u, bath)], []
    for i in range(length):
        drive = q * (i < duration[:, None])
        inputs.append(codec.flux(drive))
        for _ in range(MICRO):
            u, _ = oracle.step(u, drive, bath)
        states.append(codec.restrict(u, bath))
    states = torch.stack(states)
    if not torch.isfinite(states).all():
        raise ArithmeticError("Nonfinite training labels")
    meta = dict(
        columns=["bath_K", "q_W_m2", "centre_m", "sigma_m", "duration_steps"],
        protocols=[[*p, d] for p, d in zip(profiles, durations)],
        steps=length,
        trajectories=n,
        peak_L_m2=states[:, :, 5].max().item(),
    )
    return states, torch.stack(inputs), bath, meta


def train(solvers, codec, fast):
    data, drives, baths, meta = training_set(solvers[0], codec, fast)
    print("Training labels ready", data.shape, flush=True)
    device = data.device
    horizon, updates, batch = (2, 5, 4) if fast else (4, 480, 24)
    # Minibatches are drawn once and shared exactly. No tuning on held-out fields.
    start = torch.randint(len(data) - horizon, (updates, batch), device=device)
    ids = torch.randint(len(baths), (updates, batch), device=device)
    scale = data.new_tensor([0.1, 0.1, 0.1, 0.1, 0.002, 1.0])[None, :, None, None]
    meta.update(rollout=horizon, updates=updates, batch=batch, scale=scale.flatten().tolist())
    for name, solver in zip(NAMES[1:], solvers[1:]):
        solver.train()
        opt = torch.optim.AdamW(solver.parameters(), lr=0.003)
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates, eta_min=0.00015)
        history = []
        for it in range(updates):
            t, idx = start[it], ids[it]
            u, bath = data[t, idx], baths[idx]
            opt.zero_grad(set_to_none=True)
            errors = []
            for k in range(horizon):
                u = solver(u, drives[t + k, idx], bath)
                target = data[t + k + 1, idx]
                errors.append(((pack(u, bath) - pack(target, bath)) / scale).square().mean())
            loss = torch.stack(errors).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(solver.parameters(), 1.0)
            opt.step()
            decay.step()
            history.append(loss.detach())
            if (it + 1) % 120 == 0 or it + 1 == updates:
                print(name, it + 1, float(loss.detach()), flush=True)
        solver.eval()
        history = torch.stack(history)
        if not torch.isfinite(history).all():
            raise ArithmeticError("Nonfinite training loss")
        meta[name] = dict(
            parameters=sum(p.numel() for p in solver.parameters()),
            mean_loss_first=float(history[:40].mean()),
            mean_loss_last=float(history[-40:].mean()),
            losses=history.tolist(),
        )
    assert meta["baseline"]["parameters"] == meta["lwm"]["parameters"]
    return meta


def propagate(solver, u, drive, bath, diagnostics=False):
    """One common time interval. Top heat is integrated at each solver's flux time."""
    if isinstance(solver, UnconstrainedHe2Baseline):
        v = solver(u, drive, bath)
        if not diagnostics:
            return v
        g = solver.grid
        p = properties(bath)
        extracted = (p.rho * p.s * bath * 0.5 * (v[:, 1, :, -1:] + u[:, 1, :, -1:])).squeeze(-1)
        work = solver.dt * g.dx * (drive - extracted).sum(-1)
        entropy_in = solver.dt * g.dx * (drive / u[:, 4, :, 0] - extracted / bath[..., 0]).sum(-1)
        dh = thermal_energy(v[:, 4]) - thermal_energy(u[:, 4])
        ds = integral(g, 2 * dh / (v[:, 4] + u[:, 4])) - entropy_in
        return v, work, ds, ds >= 0
    net, entropy, positive = 0.0, 0.0, True
    for _ in range(MICRO if isinstance(solver, HVBKWallOracle) else 1):
        u, ledger = solver.step(u, drive, bath)
        if diagnostics:
            net = net + ledger.net_heat
            entropy = entropy + integral(solver.grid, ledger.entropy)
            positive = positive & (ledger.entropy.amin((-2, -1)) >= 0)
    return (u, net, entropy, positive) if diagnostics else u


def timing(solvers, codec, profiles, fast, *, captured=False):
    """Median wall time of warm, equal-duration rollouts with fixed input.

    Includes pressure, the complete state update and native ledger. Excludes
    one-time grid transfer and postprocessing. Synchronize each timed block.
    """
    bath, q = heat(solvers[0].grid, profiles)
    n, repeats = (1, 1) if fast else (10, 5)

    def sync():
        if q.is_cuda:
            torch.cuda.synchronize()

    result = {}
    for name, solver in zip(NAMES, solvers):
        drive = q if name == "oracle" else codec.flux(q)
        u = equilibrium(solver.grid, bath, L_INIT)
        u = propagate(solver, u, drive, bath)
        if captured:
            # Replay actually feeds the output into the next macro-step.
            # Warm libraries on the capture stream and validate a replay
            # against eager propagation before recording any timings.
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    u = propagate(solver, u, drive, bath)
            sync()
            reference = propagate(solver, u, drive, bath)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                u.copy_(propagate(solver, u, drive, bath))
            graph.replay()
            torch.testing.assert_close(u, reference, rtol=1.0e-9, atol=1.0e-11)
        elapsed = []
        for _ in range(repeats):
            sync()
            then = perf_counter()
            for _ in range(n):
                if captured:
                    graph.replay()
                else:
                    u = propagate(solver, u, drive, bath)
            sync()
            elapsed.append(1.0e3 * (perf_counter() - then) / n)
        ms = float(np.median(elapsed))
        result[name] = dict(
            ms_per_macro=ms,
            repeats_ms=elapsed,
            ms_per_ms_phys=ms / (1.0e3 * solvers[1].dt),
            speedup=result["oracle"]["ms_per_macro"] / ms if result else 1.0,
        )
    return dict(batch=len(profiles), steps_per_repeat=n, models=result, cuda_graph=captured)


def wave_metrics(temp, grid, dt):
    """First pass across the channel, before reflection. Follow the FWHM centroid."""
    ref = temp[0]
    weights = grid.dy / grid.height
    times = (torch.arange(len(ref), device=ref.device, dtype=ref.dtype) + 1) * dt
    interval = (times >= 0.00022) & (times <= 0.00047)
    results = {}
    for name, field in zip(NAMES, temp):
        profile = field[:, 0].mean(-2) - 1.90
        threshold = 0.5 * profile.amax(-1, keepdim=True)
        amplitude = profile[interval].amax(-1)
        weight = torch.where(profile >= threshold, profile.clamp_min(0), 0.0) * weights
        centre = (weight * grid.y).sum(-1) / weight.sum(-1).clamp_min(1.0e-20)
        valid = interval & (weight.sum(-1) > 0)
        speed = None
        if int(valid.sum()) >= 3:
            x, y = times[valid], centre[valid]
            speed = float(((x - x.mean()) * (y - y.mean())).sum() / (x - x.mean()).square().sum())
        sq = ((field - ref).square() * weights).sum(-1)
        signal = ((ref - 1.90).square() * weights).sum(-1)
        results[name] = dict(
            temperature_rmse_K=float(sq.mean().sqrt()),
            relative_L2_deltaT=float((sq.sum() / signal.sum()).sqrt()),
            uniform_rmse_K=float(sq[:, 0].mean().sqrt()),
            localized_rmse_K=float(sq[:, 1].mean().sqrt()),
            speed_m_s=speed,
            mean_peak_K=float(amplitude.mean()),
            peak_ratio=float(amplitude.mean()) / results["oracle"]["mean_peak_K"]
            if results
            else 1.0,
        )
    return results


def evaluate(solvers, codec, fast, archive):
    grid = solvers[0].grid
    bath, q = heat(grid, [(1.9, 6000.0, 0.01, 0.0), (1.9, 18000.0, 0.01, 0.00165)])
    dt = solvers[1].dt
    steps, pulse_steps, stride = (40, 32, 3) if fast else (1024, 64, 2)
    pulse_time = 32 if fast else 52
    frames = 13 if fast else 81
    cutoff = 16 if fast else 80
    initial = equilibrium(grid, bath, L_INIT)
    movie, drives = [initial[1]], [q[1]]
    temperatures, traces, summary = [], [], {}
    for name, solver in zip(NAMES, solvers):
        g = solver.grid
        u = initial if name == "oracle" else codec.restrict(initial, bath)
        inp = q if name == "oracle" else codec.flux(q)
        old = energy(g, u)
        net, entropy = 0.0, 0.0
        samples, records = [], []
        for i in range(steps):
            # A smooth low-flux pulse for time of flight and a separate local square pulse.
            amp = np.exp(-0.5 * (((i + 0.5) * dt - 0.000132) / 0.000052) ** 2)
            drive = torch.stack((amp * inp[0], inp[1] * (i < cutoff)))
            u, work, ds, good = propagate(solver, u, drive, bath, True)
            net, entropy = net + work, entropy + ds
            j = mass_flux(u)
            div = g.divergence(j)
            rms = (integral(g, div.square()) / (g.height * g.lx)).sqrt()
            wall = div[..., [0, -1]].square().mean((-1, -2)).sqrt()
            error = (energy(g, u) - old - net).abs()
            records.append(
                torch.stack(
                    (rms, error, entropy, good.double(), wall, j[:, 1, :, -1].abs().amax(-1))
                )
            )
            if i < pulse_steps:
                decoded = u if name == "oracle" else codec.prolong(u, bath)
                samples.append(decoded[:, 4])
            if name == "oracle" and (i + 1) % stride == 0 and len(movie) < frames:
                movie.append(u[1])
                drives.append(drive[1])
            if (i + 1) % 256 == 0:
                print(name, i + 1, "macro-steps", flush=True)
        data = array(torch.stack(records, dim=-1))
        if not np.isfinite(data).all():
            raise ArithmeticError(f"Unstable long rollout {name}")
        traces.append(data[:, 1])  # localized case with nonzero tangential currents
        summary[name] = dict(
            max_div_rms=float(data[0].max()),
            max_energy_error_J_m=float(data[1].max()),
            final_entropy_J_mK=data[2, :, -1].tolist(),
            positivity_rate=float(data[3].mean()),
            wall_max_div_rms=float(data[4].max()),
            top_mass_flux_max=float(data[5].max()),
            entropy_method="calorimetric residual" if name == "baseline" else "local dissipation",
        )
        temperatures.append(torch.stack(samples))
    traces = np.stack(traces)
    archive.update(
        movie_u=array(torch.stack(movie)),
        movie_time_s=np.arange(frames) * stride * dt,
        movie_q=array(torch.stack(drives)),
        time_s=np.arange(1, steps + 1) * dt,
        divergence=traces[:, 0],
        energy_drift=traces[:, 1],
        entropy=traces[:, 2],
        pulse_profiles=array(torch.stack(temperatures)[:, pulse_time - 1, 0].mean(-2)),
        pulse_time_s=pulse_time * dt,
        pulse_T=array(torch.stack(temperatures)),
    )
    pulse = wave_metrics(temperatures, grid, dt)
    return dict(steps=steps, duration_s=steps * dt, models=summary), dict(
        steps=pulse_steps,
        models=pulse,
        bath_K=1.90,
        landau_m_s=float(second_sound(1.90)),
        uniform=dict(peak_W_m2=6000, centre_s=0.000132, sigma_s=0.000052),
        local=dict(peak_W_m2=18000, centre_m=0.01, sigma_m=0.00165, duration_s=cutoff * dt),
        speed_fit="FWHM centroid slope, 0.22-0.47 ms, uniform pulse",
        errors="volume-weighted over both movies and all recorded pulse times on the fine grid",
    )


def gm_benchmark(solvers, codec, fast, archive):
    """Test maintenance of fully developed flow, as distinct from its initial formation."""
    g = solvers[0].grid
    q = g.x.new_tensor([2000, 3500, 5000, 7500, 10000])
    bath = torch.full_like(q, 1.90)[:, None, None]
    drive = q[:, None].expand(-1, g.nx).contiguous()
    initial = steady_channel(g, q, bath)
    n, avg = (6, 3) if fast else (384, 128)
    results, curves, drops = {}, [], []
    for name, solver in zip(NAMES, solvers):
        if name != "baseline":
            solver.mode = "gorter_mellink"
        u = initial if name == "oracle" else codec.restrict(initial, bath)
        inp = drive if name == "oracle" else codec.flux(drive)
        records = []
        for i in range(n):
            u = propagate(solver, u, inp, bath)
            if i >= n - avg:
                # Interpolate both surrogates to the same physical sampling positions.
                fine = u if name == "oracle" else codec.prolong(u, bath)
                temp = fine[:, 4].mean(-2)
                mid = g.ny // 4
                records.append(
                    torch.stack((wall_temperature(temp[:, 0], q), temp[:, mid] - temp[:, -1 - mid]))
                )
        if name != "baseline":
            solver.mode = "vinen"
        wall, drop = array(torch.stack(records).mean(0))
        curves.append(wall)
        drops.append(drop)
        slope = (
            float(np.polyfit(np.log(array(q)), np.log(drop), 1)[0]) if np.all(drop > 0) else None
        )
        results[name] = dict(wall_K=wall.tolist(), delta_T_K=drop.tolist(), exponent=slope)
    archive.update(steady_q=array(q), steady_tw=np.stack(curves), steady_drop=np.stack(drops))
    return dict(
        q_W_m2=array(q).tolist(),
        models=results,
        steps=n,
        tail_mean_steps=avg,
        initialization="1D developed GM solution",
        sample_y_m=array(g.y[[mid, -1 - mid]]).tolist(),
    )


def hotspots(solvers, codec, fast, archive):
    """Count first helium crossings, independent of the solid's Kapitza jump."""
    fine = solvers[0].grid
    dt = solvers[1].dt
    widths = [0.0012, 0.0027] if fast else [0.00095, 0.00185, 0.0031]
    peaks = np.linspace(5e3, 4e4, 3 if fast else 8)
    lengths = [4, 10] if fast else [10, 20, 40, 80, 120, 160]
    shape = (len(widths), len(peaks), len(lengths))
    profiles = [(1.9, amp, 0.0093, sigma) for sigma in widths for amp in peaks for _ in lengths]
    duration = torch.tensor(lengths, device=fine.device).repeat(len(widths) * len(peaks))
    bath, q = heat(fine, profiles)
    steps = max(lengths) + (4 if fast else 48)

    def run(solver, drives, t0, active, coarse):
        u = equilibrium(solver.grid, t0, L_INIT)
        inp = codec.flux(drives) if coarse else drives
        peak_t = t0.flatten()
        peak_wall = peak_t
        lines = u[:, 5].amax((-2, -1))
        first = torch.full_like(peak_t, float("inf"))
        for i in range(steps):
            on = i < active[:, None]
            u = propagate(solver, u, inp * on, t0)
            trace = u[:, 4, :, :1]
            if coarse:
                trace = codec.up.spectral(trace, wall=True)
            peak_wall = torch.maximum(
                peak_wall, wall_temperature(trace.squeeze(-1), drives * on).amax(-1)
            )
            peak_t = torch.maximum(peak_t, u[:, 4].amax((-2, -1)))
            lines = torch.maximum(lines, u[:, 5].amax((-2, -1)))
            first = torch.where((peak_t >= T_LAMBDA) & first.isinf(), (i + 1) * dt, first)
        if not torch.isfinite(torch.stack((peak_t, peak_wall, lines))).all():
            raise ArithmeticError("Nonfinite sweep state")
        return array(torch.stack((peak_t, peak_wall, lines, first))).T

    simulated = run(solvers[1], q, bath, duration, True)
    # Include both extremal loads at each width plus nearest approaches to lambda.
    checks = set()
    for j in range(shape[0]):
        offset = j * shape[1] * shape[2]
        end = offset + shape[1] * shape[2]
        checks.update(
            (offset, end - 1, offset + int(abs(simulated[offset:end, 0] - T_LAMBDA).argmin()))
        )
        for m in range(shape[2]):
            order = np.arange(offset + m, end, shape[2])
            hit = np.flatnonzero(np.isfinite(simulated[order, 3]))
            if len(hit):
                checks.update(order[max(0, hit[0] - 1) : hit[0] + 1].tolist())
    checks = sorted(checks)
    reference = run(solvers[0], q[checks], bath[checks], duration[checks], False)
    max_t, max_wall, max_l, onset = simulated.T.reshape(4, *shape)
    archive.update(
        widths_m=np.array(widths),
        peak_q=peaks,
        duration_s=np.array(lengths) * dt,
        max_t=max_t,
        max_tw=max_wall,
        max_l=max_l,
        onset_s=np.where(np.isfinite(onset), onset, np.nan),
        checked_indices=np.array(checks),
        checked_oracle=reference,
    )

    def row(vals):
        t, tw, lines, first = vals
        return dict(
            helium_K=float(t),
            wall_K=float(tw),
            L_m2=float(lines),
            onset_s=float(first) if np.isfinite(first) else None,
        )

    rows = [
        dict(sigma_m=p[3], peak_W_m2=p[1], duration_s=d * dt, lwm=row(v))
        for p, d, v in zip(profiles, lengths * (len(widths) * len(peaks)), simulated)
    ]
    for idx, val in zip(checks, reference):
        rows[idx]["oracle"] = row(val)
    diff = np.abs(simulated[checks, :3] - reference[:, :3])
    return dict(
        bath_K=1.90,
        centre_m=0.0093,
        observation_s=steps * dt,
        cases=len(rows),
        oracle_checks=len(checks),
        onsets=int(np.isfinite(onset).sum()),
        oracle_onsets=int(np.isfinite(reference[:, 3]).sum()),
        above_table=int((max_t > 2.15).sum()),
        peak_helium_K=float(max_t.max()),
        peak_wall_K=float(max_wall.max()),
        peak_L_m2=float(max_l.max()),
        peak_helium_mae_K=float(diff[:, 0].mean()),
        peak_wall_mae_K=float(diff[:, 1].mean()),
        peak_L_relative_mae=float((diff[:, 2] / reference[:, 2]).mean()),
        rows=rows,
    ), profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fast-cpu", action="store_true", help="Reduced smoke run under .scratch/he2_cpu"
    )
    fast = parser.parse_args().fast_cpu
    job = os.getenv("JH_JOBID") or os.getenv("LSB_JOBID")
    if not fast and not (
        job and socket.gethostname().startswith("node") and torch.cuda.is_available()
    ):
        raise SystemExit(
            "Full evaluation requires an allocated GPU. Local verification uses --fast-cpu."
        )
    device = "cpu" if fast else "cuda"
    if fast:
        torch.set_num_threads(1)
    torch.manual_seed(SEED)
    start = perf_counter()
    dest = ROOT / ".scratch/he2_cpu" if fast else ROOT
    base = dest / "benchmarks"
    base.mkdir(parents=True, exist_ok=True)
    checkpoint = dest / "checkpoints/he2_wall_ht.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    nf, nc = (16, 8) if fast else (64, 16)
    fine, coarse = WallGrid(nf, nf, device=device), WallGrid(nc, nc, device=device)
    dt = 8.0e-6
    codec = WallAutoencoder(fine, coarse)
    oracle, model, baseline = solvers = models(fine, coarse, dt)
    baseline.grid, baseline.dt = coarse, dt
    paths = [
        Path(__file__),
        ROOT / "scripts/render_he2_wall_ht_results.py",
        ROOT / "benchmarks/hpc/he2_wall_ht.sh",
        *sorted(ROOT.glob("src/pxd_md_world/he2_wall_ht/*.py")),
    ]
    config = dict(
        fine=nf,
        coarse=nc,
        stretch=fine.stretch,
        dt_micro_s=dt / MICRO,
        dt_macro_s=dt,
        seed=SEED,
        lines_initial_m2=L_INIT,
        precision="float64",
    )
    result = dict(
        fast_cpu=fast,
        job_id=job,
        hostname=socket.gethostname(),
        device=device,
        gpu=None if fast else torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        config=config,
        sources={p.relative_to(ROOT).as_posix(): sha(p) for p in paths if p.is_file()},
    )
    print("He II wall transport", config, result["gpu"], flush=True)
    result["training"] = train(solvers, codec, fast)
    torch.save(
        dict(config=config, lwm=model.state_dict(), baseline=baseline.state_dict()), checkpoint
    )
    saved = torch.load(checkpoint, weights_only=True, map_location=device)
    model.load_state_dict(saved["lwm"])
    baseline.load_state_dict(saved["baseline"])
    snapshots = dict(fine_x=array(fine.x), fine_y=array(fine.y), fine_faces=array(fine.faces))
    with torch.no_grad():
        result["long"], result["pulse"] = evaluate(solvers, codec, fast, snapshots)
        print("Pulse and ledger", result["pulse"]["models"], result["long"], flush=True)
        result["steady"] = gm_benchmark(solvers, codec, fast, snapshots)
        print("GM", result["steady"], flush=True)
        result["sweep"], profiles = hotspots(solvers, codec, fast, snapshots)
        print("Hot spots", result["sweep"]["cases"], flush=True)
        result["timing"] = {
            label: timing(solvers, codec, subset, fast)
            for label, subset in (("single", profiles[-1:]), ("batch", profiles))
        }
        print("Synchronized timing", result["timing"], flush=True)
        if not fast:
            for label, subset in (("single_graph", profiles[-1:]), ("batch_graph", profiles)):
                try:
                    result["timing"][label] = timing(solvers, codec, subset, fast, captured=True)
                except (RuntimeError, AssertionError) as error:
                    # Eager timings above remain valid if a driver cannot capture FFTs.
                    result["timing"][label] = {"unavailable": str(error)}
                    print("Graph timing unavailable", error, flush=True)
                    break
                print(label, result["timing"][label], flush=True)
    path = base / "he2_wall_ht_snapshots.npz"
    np.savez_compressed(path, **snapshots)
    result["artifacts"] = {p.relative_to(dest).as_posix(): sha(p) for p in (checkpoint, path)}
    result["elapsed_s"] = perf_counter() - start
    report = base / "he2_wall_ht_benchmark.json"
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Completed", report, flush=True)


if __name__ == "__main__":
    main()
