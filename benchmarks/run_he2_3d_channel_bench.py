"""Milestone 4. FP64 GPU experiments via jsub, or an isolated --fast-cpu smoke test."""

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
HOST = socket.gethostname().split(".")[0]
if HOST.lower().startswith("login"):
    raise SystemExit("Submit through benchmarks/hpc/he2_3d_channel.sh")
sys.dont_write_bytecode = True
sys.path[:0] = [
    str(ROOT / p) for p in ("src", "upstream/PxD-World/src", "upstream/PxD-TransJEPA/src")
]

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pxd_md_world.he2_wall_ht import (  # noqa: E402
    ChannelAutoencoder3D,
    ChannelOracle3D,
    EllipticProjection3D,
    He2Channel3DLWM,
    MicroMacroClosure,
    T_LAMBDA,
    Unconstrained3DBaseline,
)
from pxd_md_world.he2_wall_ht.baseline_3d import pack  # noqa: E402
from pxd_md_world.he2_wall_ht.inverse_3d import benchmark_inverse  # noqa: E402
from pxd_md_world.he2_wall_ht.oracle_3d_channel import (  # noqa: E402
    energy,
    equilibrium,
    integral,
    mass_flux,
)
from pxd_md_world.he2_wall_ht.properties_cross_lambda import properties, thermal_energy  # noqa: E402

SEED = 314159
NAMES = ("oracle", "lwm", "baseline")
PARENT = ROOT / "checkpoints/he2_multiscale_closure.pt"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array(x):
    return x.detach().cpu().numpy()


def grids(device, fast, *, quench=False):
    n, m, ratio = (12, 6, 4) if fast else (48, 16, 10)
    dt = 24.0e-6 if fast else (8.0e-6 if quench else 12.0e-6)
    stretch = (1.15 if fast else 1.55) if quench else 0.45
    fine = EllipticProjection3D(n, n, n, stretch=0.45, device=device)
    coarse = EllipticProjection3D(m, m, m, stretch=stretch, device=device)
    return fine, coarse, ChannelAutoencoder3D(fine, coarse), dt, ratio


def spot(g, amplitudes, centres, widths):
    # Periodic distances, with all lengths specified in m.
    c = g.x.new_tensor(centres)
    dx = (g.x[None, :, None] - c[:, 0, None, None] + g.lx / 2) % g.lx - g.lx / 2
    dz = (g.z[None, None, :] - c[:, 1, None, None] + g.lz / 2) % g.lz - g.lz / 2
    r2 = (dx.square() + dz.square()) / g.x.new_tensor(widths)[:, None, None].square()
    return g.x.new_tensor(amplitudes)[:, None, None] * torch.exp(-0.5 * r2)


def advance(solver, u, q, bath, count):
    for _ in range(count):
        u = solver(u, q, bath)
    return u


@torch.no_grad()
def labels(oracle, codec, ratio, fast):
    """Independent, translated wall pulses. Store only restricted labels."""
    g = oracle.grid
    n, length, chunk = (3, 8, 3) if fast else (12, 52, 6)
    rng = np.random.default_rng(SEED)
    temps = rng.permutation(np.linspace(1.72, 2.02, n))
    amplitudes = np.linspace(3500, 24000, n)
    centres = rng.uniform(0, 0.02, (n, 2))
    widths = rng.uniform(0.0013, 0.0036, n)
    duration = rng.integers(length // 4, length + 1, n)
    bath = g.x.new_tensor(temps).view(-1, 1, 1, 1)
    q = spot(g, amplitudes, centres, widths)
    t = np.arange(length)[:, None] + 0.5
    envelope = np.where(
        np.arange(n) % 2,
        (t < duration),
        np.exp(-0.5 * ((t - 0.45 * duration) / (0.19 * duration)) ** 2),
    )
    data, drives = [], []
    for i in range(0, n, chunk):
        b = bath[i : i + chunk]
        u = equilibrium(g, b)
        states = [codec.restrict(u, b)]
        seq = g.x.new_tensor(envelope[:, i : i + chunk])[:, :, None, None] * q[i : i + chunk]
        for drive in seq.unbind():
            u = advance(oracle, u, drive, b, ratio)
            states.append(codec.restrict(u, b))
        data.append(torch.stack(states))
        drives.append(codec.flux(seq))
        print("Training labels", i + chunk, "/", n, flush=True)
    data = torch.cat(data, 1)
    if not torch.isfinite(data).all():
        raise ArithmeticError("Nonfinite fine trajectory")
    meta = dict(
        steps=length,
        trajectories=n,
        bath_K=temps.tolist(),
        centres_m=centres.tolist(),
        amplitudes_W_m2=amplitudes.tolist(),
        widths_m=widths.tolist(),
        durations=duration.tolist(),
        envelope="even Gaussian, odd rectangular",
    )
    return data, torch.cat(drives, 1), bath, meta


def train(solvers, codec, ratio, fast):
    data, drives, baths, meta = labels(solvers[0], codec, ratio, fast)
    horizon, updates, batch = (2, 4, 2) if fast else (3, 240, 8)
    starts = torch.randint(len(data) - horizon, (updates, batch), device=data.device)
    ids = torch.randint(len(baths), (updates, batch), device=data.device)
    scales = solvers[-1].net.scales
    meta.update(horizon=horizon, updates=updates, batch=batch, scales=scales.flatten().tolist())
    for name, solver in zip(NAMES[1:], solvers[1:]):
        solver.train()
        optimizer = torch.optim.AdamW(solver.parameters(), lr=0.003)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, eta_min=0.00015)
        losses = []
        for it, (t, idx) in enumerate(zip(starts, ids)):
            u, bath = data[t, idx], baths[idx]
            optimizer.zero_grad(set_to_none=True)
            errors = []
            for k in range(horizon):
                u = solver(u, drives[t + k, idx], bath)
                target = data[t + k + 1, idx]
                errors.append(((pack(u, bath) - pack(target, bath)) / scales).square().mean())
            loss = torch.stack(errors).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(solver.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            losses.append(loss.detach())
            if (it + 1) % 60 == 0 or it + 1 == updates:
                print("Training", name, it + 1, float(loss.detach()), flush=True)
        solver.eval().requires_grad_(False)
        history = torch.stack(losses)
        if not torch.isfinite(history).all():
            raise ArithmeticError("Nonfinite training loss")
        meta[name] = dict(
            parameters=sum(p.numel() for p in solver.parameters()), losses=history.tolist()
        )
    assert meta["lwm"]["parameters"] == meta["baseline"]["parameters"]
    return meta


def baseline_balance(g, dt, u, v, drive, bath):
    """Global calorimetric entropy residual for the baseline only."""
    p = properties(bath)
    top = (0.5 * p.rho * p.s * bath * (v[:, 1, :, -1:] + u[:, 1, :, -1:])).squeeze(-2)
    work = dt * g.dx * g.dz * (drive - top).sum((-2, -1))
    incoming = (
        dt
        * g.dx
        * g.dz
        * (2 * drive / (u[:, 6, :, 0] + v[:, 6, :, 0]) - top / bath.squeeze(-2)).sum((-2, -1))
    )
    change = thermal_energy(v[:, 6]) - thermal_energy(u[:, 6])
    ds = integral(g, 2 * change / (v[:, 6] + u[:, 6])) - incoming
    return work, ds


@torch.no_grad()
def pulse(solvers, codec, ratio, fast, fields):
    fine, dt = solvers[0].grid, solvers[1].dt
    steps, frames = (24, 20) if fast else (512, 40)
    bath = fine.x.new_full((1, 1, 1, 1), 1.90)
    q = spot(fine, [14000], [(0.01, 0.01)], [0.00195])
    diagnostics, movies, models = [], [], {}
    times = np.arange(1, frames + 1) * dt
    for name, solver in zip(NAMES, solvers):
        g = solver.grid
        u = equilibrium(g, bath)
        e0 = energy(g, u)
        work = 0.0
        drive = q if name == "oracle" else codec.flux(q)
        history, records = [], []
        for i in range(steps):
            inp = drive * np.exp(-0.5 * (((i + 0.5) * dt - 90e-6) / 41e-6) ** 2)
            if name == "baseline":
                v = solver(u, inp, bath)
                net, ds = baseline_balance(g, dt, u, v, inp, bath)
                work = work + net
                good = (ds >= 0).double()
                u = v
            else:
                ds, good = 0.0, 0.0
                count = ratio if name == "oracle" else 1
                for _ in range(count):
                    u, ledger = solver.step(u, inp, bath)
                    work = work + ledger.net_heat
                    ds = ds + integral(g, ledger.entropy)
                    good = good + (ledger.entropy >= 0).double().mean((-3, -2, -1))
                good = good / count
            div = g.divergence(mass_flux(u))
            rms = (integral(g, div.square()) / (g.lx * g.lz * g.height)).sqrt()
            err = (energy(g, u) - e0 - work).abs()
            records.append(torch.stack((rms, err, ds, good, div.abs().amax((-3, -2, -1)))))
            if i < frames:
                view = u if name == "oracle" else codec.prolong(u, bath)
                history.append(view[0, 6].clone())
        data = array(torch.stack(records).squeeze(-1))
        temp = torch.stack(history)
        if not np.isfinite(data).all() or not torch.isfinite(temp).all():
            raise ArithmeticError(f"Invalid pulse {name}")
        diagnostics.append(data)
        movies.append(temp)
        ref = movies[0]
        centre = fine.nx // 2

        # Follow the arriving crest on the wall normal before bath reflection.
        def amplitude(x):
            return (x[round(0.00025 / dt) - 1 :, centre, :, centre] - 1.90).amax(-1).mean()

        squared = integral(fine, (temp - ref).square()).mean()
        models[name] = dict(
            max_div_rms=float(data[:, 0].max()),
            max_energy_error_J=float(data[:, 1].max()),
            max_abs_div=float(data[:, 4].max()),
            positivity_rate=float(data[:, 3].mean()),
            entropy_J_K=float(data[:, 2].sum()),
            positivity_measure="global calorimetric residual per step"
            if name == "baseline"
            else "local production per cell and substep",
            temperature_rmse_K=float((squared / (fine.lx * fine.lz * fine.height)).sqrt()),
            relative_l2=float((squared / integral(fine, (ref - 1.90).square()).mean()).sqrt()),
            amplitude_retention=float(amplitude(temp) / amplitude(ref)),
        )
        print("Pulse", name, models[name], flush=True)
    all_t = torch.stack(movies)
    fields.update(
        pulse_xy=array(all_t[..., centre]),
        pulse_xz=array(all_t[..., 0, :]),
        pulse_faces=array(fine.faces),
        pulse_time_s=times,
        diagnostics=np.stack(diagnostics),
    )
    return dict(
        steps=steps,
        order=NAMES,
        models=models,
        dt_s=dt,
        frames=frames,
        bath_K=1.90,
        protocol="14 kW/m² Gaussian, centre (10,10) mm, sigma 1.95 mm, peak 90 us, sigma 41 us",
        accuracy="volume-weighted over first 0.48 ms, full fine grid after open-loop prolongation",
        amplitude="mean centreline peak delta T relative to oracle, nearest samples 0.25 to 0.48 ms",
        diagnostic_columns=[
            "div_rms",
            "energy_error_J",
            "entropy_J_K",
            "positivity_rate",
            "div_infinity",
        ],
    )


@torch.no_grad()
def timing(solvers, codec, ratio, fast, batch, captured):
    """Equal physical duration, warm median per macro-step with feedback.

    Inputs are static. The common one-time grid transfer, capture, offline
    diagnostics and visualization are outside the synchronized intervals.
    """
    g = solvers[0].grid
    bath = g.x.new_full((batch, 1, 1, 1), 1.90)
    q = spot(g, np.linspace(9000, 14000, batch), [(0.01, 0.01)] * batch, [0.00195] * batch)
    length, repeats = (2, 1) if fast else (8, 5)
    result = dict(batch_size=batch, steps_per_repeat=length, cuda_graph=captured)
    for name, solver in zip(NAMES, solvers):
        drive = q if name == "oracle" else codec.flux(q)
        u = equilibrium(solver.grid, bath)
        count = ratio if name == "oracle" else 1
        for _ in range(2):
            u = advance(solver, u, drive, bath, count)
        if captured:
            # Capture one native step and repeat on the same storage. Validate
            # a whole macro-step to catch a replay with stale inputs.
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    u = solver(u, drive, bath)
            torch.cuda.current_stream().wait_stream(stream)
            expected = advance(solver, u, drive, bath, count)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                u.copy_(solver(u, drive, bath))
            for _ in range(count):
                graph.replay()
            torch.testing.assert_close(u, expected, rtol=1e-9, atol=1e-11)
        runs = []
        for _ in range(repeats):
            if u.is_cuda:
                torch.cuda.synchronize()
            then = perf_counter()
            for _ in range(length * count):
                if captured:
                    graph.replay()
                else:
                    u = solver(u, drive, bath)
            if u.is_cuda:
                torch.cuda.synchronize()
            runs.append((perf_counter() - then) * 1000 / length)
        if not torch.isfinite(u).all():
            raise ArithmeticError(f"Invalid timing trajectory {name}")
        ms = float(np.median(runs))
        result[name] = dict(
            ms=ms, repeats_ms=runs, speedup=1.0 if name == "oracle" else result["oracle"]["ms"] / ms
        )
    return result


@torch.no_grad()
def dome(device, weights, width, fast, fields):
    fine, coarse, codec, dt, ratio = grids(device, fast, quench=True)
    ckpt = torch.load(PARENT, map_location=device, weights_only=True)
    closure = MicroMacroClosure(**ckpt["config"]).to(device)
    closure.load_state_dict(ckpt["closure"])
    closure.eval().requires_grad_(False)
    bath = fine.x.new_full((1, 1, 1, 1), 2.08)
    peak = 120000 if fast else 80000
    steps = 100 if fast else 240
    q = spot(fine, [peak], [(0.01, 0.01)], [0.0031])
    stride = 5 if fast else 6
    names = ("oracle", "oracle_micro", "lwm", "lwm_micro")
    movies, diagnostics, models = [], [], {}
    for name in names:
        reference = name.startswith("oracle")
        g = fine if reference else coarse
        if reference:
            solver = ChannelOracle3D(g, dt / ratio)
        else:
            solver = He2Channel3DLWM(g, dt, width=width)
            solver.load_state_dict(weights)
        solver.eval().requires_grad_(False)
        if name.endswith("_micro"):
            solver.closure, solver.xi_w = closure, 1.0
        u = equilibrium(g, bath, lines=1e10)
        drive = q if reference else codec.flux(q)
        records, movie = [], []
        for i in range(steps + 1):
            if i:
                u = advance(solver, u, drive, bath, ratio if reference else 1)
            t = u[:, 6]
            hot = t >= T_LAMBDA
            volume = integral(g, hot)[0]
            area = hot.any(-2).sum(dtype=t.dtype) * (g.dx * g.dz)
            radius = (area / torch.pi).sqrt()
            records.append(torch.stack((volume, radius, t.max(), u[:, 7].max(), t.min())))
            if i % stride == 0:
                view = u if reference else codec.prolong(u, bath)
                temp = view[0, 6]
                xyz = torch.stack((temp, view[0, 7], properties(temp).f_s))
                movie.append(torch.stack((xyz[..., fine.nz // 2], xyz[..., 0, :])))
        data = array(torch.stack(records))
        if not np.isfinite(data).all() or data[:, 4].min() < 1.30 or data[:, 2].max() > 4.20:
            raise ArithmeticError(f"Invalid dome trajectory {name}")
        movies.append(torch.stack(movie))
        diagnostics.append(data)
        hit = np.flatnonzero(data[:, 0] > 0)
        ref = diagnostics[1 if name.endswith("_micro") else 0]
        models[name] = dict(
            onset_s=float(hit[0] * dt) if hit.size else None,
            peak_temperature_K=float(data[:, 2].max()),
            peak_lines_m2=float(data[:, 3].max()),
            max_volume_m3=float(data[:, 0].max()),
            max_radius_m=float(data[:, 1].max()),
            volume_rmse_m3=float(np.sqrt(np.mean((data[:, 0] - ref[:, 0]) ** 2))),
            radius_rmse_m=float(np.sqrt(np.mean((data[:, 1] - ref[:, 1]) ** 2))),
            peak_rmse_K=float(np.sqrt(np.mean((data[:, 2] - ref[:, 2]) ** 2))),
        )
        print("Dome", name, models[name], flush=True)
    movie = array(torch.stack(movies))
    series = np.stack(diagnostics)
    fields.update(
        dome_xy=movie[:, :, 0],
        dome_xz=movie[:, :, 1],
        dome_faces=array(fine.faces),
        dome_time_s=np.arange(0, steps + 1, stride) * dt,
        dome_native=series,
        dome_volume_m3=series[:, ::stride, 0],
        dome_radius_m=series[:, ::stride, 1],
        dome_peak_K=series[:, ::stride, 2],
    )
    return dict(
        order=names,
        models=models,
        steps=steps,
        dt_s=dt,
        ratio=ratio,
        bath_K=2.08,
        fine_stretch=fine.stretch,
        coarse_stretch=coarse.stretch,
        flux_peak_W_m2=peak,
        sigma_m=0.0031,
        xi_w=1.0,
        initial_lines_m2=1e10,
        columns=["volume_m3", "radius_m", "max_T_K", "max_L_m2", "min_T_K"],
        definition="Native FV cells at or above lambda. Equal-area radius of xz footprint. "
        "First hit at macro sampling. RMSE relative to matching Oracle closure.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-cpu", action="store_true")
    fast = parser.parse_args().fast_cpu
    job = os.getenv("JH_JOBID") or os.getenv("LSB_JOBID")
    if not fast and not (job and HOST.startswith("node") and torch.cuda.is_available()):
        raise SystemExit("Use jsub on hpc-cluster or supply --fast-cpu locally")
    dest = ROOT / ".scratch/he2_3d_cpu" if fast else ROOT
    device = "cpu" if fast else "cuda"
    for folder in ("benchmarks", "outputs", "checkpoints"):
        (dest / folder).mkdir(parents=True, exist_ok=True)
    archive = dest / "benchmarks/he2_3d_channel_snapshots.npz"
    report = dest / "benchmarks/he2_3d_channel_benchmark.json"
    checkpoint = dest / "checkpoints/he2_3d_channel.pt"
    start = perf_counter()
    torch.set_num_threads(1 if fast else 4)
    torch.manual_seed(SEED)
    fine, coarse, codec, dt, ratio = grids(device, fast)
    width = 16
    oracle = ChannelOracle3D(fine, dt / ratio)
    model = He2Channel3DLWM(coarse, dt, width=width)
    baseline = Unconstrained3DBaseline(coarse, dt, width=width)
    solvers = (oracle, model, baseline)
    sources = [
        Path(__file__).resolve(),
        PARENT,
        ROOT / "benchmarks/hpc/he2_3d_channel.sh",
        *sorted((ROOT / "src/pxd_md_world/he2_wall_ht").glob("*.py")),
    ]
    result = dict(
        fast_cpu=fast,
        job_id=job,
        hostname=HOST,
        torch=str(torch.__version__),
        gpu=None if fast else torch.cuda.get_device_name(),
        precision="float64",
        seed=SEED,
        fine_n=fine.nx,
        coarse_n=coarse.nx,
        ratio=ratio,
        dt_s=dt,
        stretch=fine.stretch,
        width=width,
        initial_lines_m2=1.0e8,
        sources={p.relative_to(ROOT).as_posix(): sha(p) for p in sources},
    )
    print("Milestone 4", HOST, result["gpu"], job, flush=True)
    result["training"] = train(solvers, codec, ratio, fast)
    torch.save(
        dict(
            lwm=model.state_dict(),
            baseline=baseline.state_dict(),
            width=width,
            dt=dt,
            stretch=coarse.stretch,
            n=coarse.nx,
            seed=SEED,
            closure_sha256=sha(PARENT),
        ),
        checkpoint,
    )
    saved = torch.load(checkpoint, weights_only=True, map_location=device)
    for key, solver in zip(NAMES[1:], solvers[1:]):
        solver.load_state_dict(saved[key])
    fields = {}
    result["pulse"] = pulse(solvers, codec, ratio, fast, fields)
    result["timing"] = {}
    for captured in [False] if fast else [False, True]:
        for group, batch in (("single", 1), ("batch", 2 if fast else 8)):
            key = ("graph_" if captured else "eager_") + group
            stats = timing(solvers, codec, ratio, fast, batch, captured)
            result["timing"][key] = stats
            print(key, stats, flush=True)
    result["dome"] = dome(device, saved["lwm"], width, fast, fields)
    result["inverse"], maps = benchmark_inverse(oracle, model, ratio, fast)
    fields.update(maps)
    if not all(np.isfinite(a).all() for a in fields.values()):
        raise ArithmeticError("Invalid snapshots")
    np.savez_compressed(archive, **fields)
    result["artifacts"] = {p.relative_to(dest).as_posix(): sha(p) for p in (archive, checkpoint)}
    result["elapsed_s"] = perf_counter() - start
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print("Finished", report, result["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
