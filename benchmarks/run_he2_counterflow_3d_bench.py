"""Two-way GPE–NS benchmark on one allocated GPU. --fast-cpu is isolated.

No forced fluctuating modes. T1/T2 indicators describe the last quarter
of a finite observation window, without any steady-state assumption.
"""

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
    raise SystemExit("Use jsub from the login node")
sys.dont_write_bytecode = True
sys.path[:0] = [
    str(ROOT / p) for p in ("src", "upstream/PxD-World/src", "upstream/PxD-TransJEPA/src")
]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from pxd_md_world.he2_counterflow_3d import (  # noqa: E402
    Counterflow3DOracle,
    TwoWayCounterflow3DLWM,
    UnconstrainedCounterflow3DBaseline,
    curl,
    diagnostics,
    divergence,
    physical_units,
    pseudo_vorticity,
    spectra,
    normal_fraction,
    vortex_ring,
)

SEED = 83971
NAME = "he2_counterflow_3d"
TEMPS = (1.85, 1.60, 2.00)
DT, RATIO = 0.03, 6
TAU = DT * RATIO
L = 24.0
MODELS = ("oracle", "lwm", "static", "baseline")


def advance(solver, state, drive, steps):
    for _ in range(steps):
        state = solver(*state, drive)
    return state


def seed_field(n, device, seed):
    """Three orthogonal rings. Randomize radii and centers independently of speed."""
    rng = np.random.default_rng(seed)
    centers = np.array([[7.2, 10.8, 12.2], [16.7, 13.1, 10.9], [13.8, 5.9, 14.1]])
    radii = np.array([3.1, 2.6, 2.3])
    if seed != SEED:
        centers += rng.uniform(-1.7, 1.7, (3, 3))
        radii *= rng.uniform(0.82, 1.18, 3)
    psi = torch.ones((n,) * 3, device=device, dtype=torch.complex128)
    for i, (r, c) in enumerate(zip(radii, centers)):
        psi = psi * vortex_ring(n, L, r, i, c, device=device)
    return psi * psi.abs().square().mean().rsqrt()


def start(oracle, seeds, drive):
    z = torch.stack([seed_field(oracle.n, oracle.k.device, seed) for seed in seeds])
    u = torch.zeros_like(z.real[:, None]).expand(-1, 3, -1, -1, -1)
    if drive is not None:
        u = oracle.driven_mean(z, drive)[..., None, None, None].expand_as(u)
    return z, u.contiguous()


def models(n, m, temp, device, trained=None):
    oracle = Counterflow3DOracle(n, L, DT, temp).to(device)
    static = Counterflow3DOracle(n, L, DT, temp, two_way=False).to(device)
    lwm = TwoWayCounterflow3DLWM(m, L, TAU, temp).to(device)
    baseline = UnconstrainedCounterflow3DBaseline(TAU, temp).to(device)
    if trained is not None:
        lwm.load_state_dict(trained["lwm"])
        baseline.load_state_dict(trained["baseline"])
    return dict(oracle=oracle, lwm=lwm, baseline=baseline, static=static)


@torch.no_grad()
def labels(group, index, fast):
    """Supervise both models on identical, restricted pairs, keeping all times."""
    speed = [0.0, 1.15] if fast else [0.0, 0.32, 0.72, 1.03, 1.28, 1.46]
    seeds = [SEED + 100 * (index + 1) + i for i in range(len(speed))]
    oracle = group["oracle"]
    drive = oracle.k.new_tensor(speed)
    state = start(oracle, seeds, drive)
    pairs = []
    for i in range(1 + (3 if fast else 80)):
        if i:
            state = advance(oracle, state, drive, RATIO)
        pairs.append(group["lwm"].encode(*state))
    z, u = (torch.stack(x) for x in zip(*pairs))
    if not torch.isfinite(z).all() or not torch.isfinite(u).all():
        raise ArithmeticError("Nonfinite fine training trajectory")
    print("Training trajectories", oracle.temperature, "K", tuple(z.shape), flush=True)
    return (z, u, drive), dict(
        seeds=seeds, drive=speed, T=oracle.temperature, intervals=len(pairs) - 1
    )


def fit(groups, fast):
    """Joint temperature training with shared weights and the same minibatches."""
    pool, detail = zip(*(labels(group, i, fast) for i, group in enumerate(groups)))
    names = ("lwm", "baseline")
    params = {key: list(groups[0][key].parameters()) for key in names}
    counts = {key: sum(p.numel() for p in ps) for key, ps in params.items()}
    assert counts["lwm"] == counts["baseline"]
    for group in groups[1:]:
        group["lwm"].closure = groups[0]["lwm"].closure
        group["baseline"].hidden = groups[0]["baseline"].hidden
        group["baseline"].delta = groups[0]["baseline"].delta
    rng = np.random.default_rng(SEED)
    losses = {key: [] for key in names}
    optim = {key: torch.optim.AdamW(params[key], lr=0.003) for key in names}
    batch, updates = (2, 4) if fast else (8, 360)
    for step in range(updates):
        j = step % len(groups)
        z, u, speed = pool[j]
        t = torch.as_tensor(rng.integers(0, len(z) - 1, batch), device=z.device)
        b = torch.as_tensor(rng.integers(0, len(speed), batch), device=z.device)
        inputs = z[t, b], u[t, b], speed[b]
        ref_z, ref_v = z[t + 1, b], u[t + 1, b]
        for key in names:
            opt = optim[key]
            opt.zero_grad(set_to_none=True)
            psi, v = groups[j][key](*inputs)
            loss = ((psi - ref_z).abs().square().mean() + 4 * (v - ref_v).square().mean()) / TAU**2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params[key], 1.0)
            opt.step()
            losses[key].append(loss.detach())
    trained = {key: {k: v.cpu() for k, v in groups[0][key].state_dict().items()} for key in names}
    history = {key: torch.stack(series).tolist() for key, series in losses.items()}
    print(
        "Training complete", counts, {k: np.mean(v[-20:]) for k, v in history.items()}, flush=True
    )
    return trained, dict(
        trajectories=detail,
        updates=updates,
        batch=batch,
        parameters=counts,
        loss="(MSE(psi) + 4 MSE(v)) / macro_dt^2",
        history=history,
    )


def intervals(key):
    return RATIO if key in ("oracle", "static") else 1


def initial(group, state, key):
    return state if key in ("oracle", "static") else group["lwm"].encode(*state)


def measure(state):
    d = diagnostics(*state, L)
    k, es, en = spectra(*state, L)
    return dict(**d, Es=es, En_k=en), k


def series(records):
    a = {key: torch.stack([d[key] for d in records], dim=1) for key in records[0]}
    if not torch.stack([torch.isfinite(t).all() for t in a.values()]).all():
        raise ArithmeticError("Nonfinite observable")
    return a


def holdout(group, fast):
    """Free rollout including the uniform reference bath, with spectra at each sample."""
    drive = 0.91
    steps, stride = (6, 1) if fast else (120, 3)
    seed = SEED + 1
    control = group["oracle"].k.new_tensor([drive])
    fine = start(group["oracle"], [seed], control)
    records = {}
    for key in MODELS:
        state = initial(group, fine, key)
        samples = []
        for i in range(0, steps + 1, stride):
            if i:
                state = advance(group[key], state, control, stride * intervals(key))
            d, k = measure(state)
            samples.append(d)
        records[key] = dict(
            T=group["oracle"].temperature,
            v=drive,
            seed=seed,
            time=(TAU * np.arange(0, steps + 1, stride)).tolist(),
            k=k.tolist(),
            **{name: x[0].tolist() for name, x in series(samples).items()},
        )
    ref = records["oracle"]
    errors = {}
    for key in ("lwm", "baseline", "static"):
        row = records[key]
        err = {}
        for name in ("Ls", "En", "Omega", "lock"):
            err[name + "_rmse"] = float(np.sqrt(np.mean((np.array(row[name]) - ref[name]) ** 2)))
        for name in ("Es", "En_k"):
            # Low-k, complete common shells only. No extrapolation beyond the latent cutoff.
            cutoff = group["lwm"].n // 2 if name == "Es" else (group["lwm"].n - 1) // 3 + 1
            target = np.array(ref[name])[:, 1:cutoff]
            pred = np.array(row[name])[:, 1:cutoff]
            err[name + "_relative_l2"] = float(
                np.linalg.norm(pred - target) / np.linalg.norm(target)
            )
            err[name + "_max_shell"] = cutoff - 1
        errors[key] = err
    return records, errors


def decay(group, steps):
    """Peak defects at macro endpoints. Record early response before rings vanish."""
    fine = start(group["oracle"], [SEED + 2], None)
    result = {}
    for key in ("oracle", "lwm", "baseline", "static"):
        solver = group[key]
        op = group["lwm"] if key == "baseline" else solver
        state = initial(group, fine, key)
        p0 = op.momentum(*state)
        n0 = state[0].abs().square().mean()
        rows = []
        early = {}
        for step in range(1, steps + 1):
            state = advance(solver, state, None, intervals(key))
            z, v = state
            if step == 3:
                early = {k: x.item() for k, x in diagnostics(z, v, L).items()}
            rows.append(
                torch.stack(
                    (
                        (z.abs().square().mean() / n0 - 1).abs(),
                        divergence(v, L).abs().max(),
                        (op.momentum(*state) - p0).abs().max(),
                    )
                )
            )
        maxima = torch.stack(rows).amax(0).tolist()
        result[key] = dict(zip(("norm", "div", "momentum"), maxima))
        result[key]["early_time"] = 3 * TAU
        result[key]["early"] = early
        d = diagnostics(*state, L)
        result[key]["end"] = {k: x.item() for k, x in d.items()}
    return result


def timing(group, fast, batch):
    def sync():
        if not fast:
            torch.cuda.synchronize()

    repeat, count = (1, 1) if fast else (5, 12)
    out = {key: {} for key in MODELS}
    for tag, b in (("single", 1), ("batch", batch)):
        drive = group["oracle"].k.new_tensor(np.linspace(0.75, 1.15, b))
        fine = start(group["oracle"], range(SEED + 10, SEED + 10 + b), drive)
        for key in MODELS:
            state = initial(group, fine, key)
            solver = group[key]
            step = intervals(key)
            advance(solver, state, drive, step * (1 if fast else 4))
            samples = []
            for _ in range(repeat):
                sync()
                t = perf_counter()
                advance(solver, state, drive, count * step)
                sync()
                samples.append(1000 * (perf_counter() - t) / count)
            out[key][tag + "_ms_samples"] = samples
            out[key][tag + "_ms"] = float(np.median(samples))
            out[key][tag] = out["oracle"][tag + "_ms"] / out[key][tag + "_ms"]
    return out


def snapshot(state, d):
    z, v = state
    return dict(
        density=z[-1, :, :, z.shape[-1] // 2].abs().square(),
        pseudo=pseudo_vorticity(z[-1], L).norm(dim=0)[:, :, z.shape[-1] // 2],
        normal=curl(v[-1], L).norm(dim=0)[:, :, z.shape[-1] // 2],
        Omega=d["Omega"][-1],
        lock=d["lock"][-1],
    )


def sweep(group, speeds, fast, archive):
    """One identical initial perturbation at every temperature and speed."""
    oracle = group["oracle"]
    drive = oracle.k.new_tensor(speeds)
    fine = start(oracle, [SEED] * len(speeds), drive)
    steps, stride = (8, 1) if fast else (200, 4)
    times = np.arange(0, steps + 1, stride) * TAU
    rows = []
    # Include a second one-way control with literally frozen initial mean,
    # allowing its relative speed to drift as the superfluid responds.
    for key in ("oracle", "lwm", "static", "fixed_bath"):
        name = "static" if key == "fixed_bath" else key
        control = None if key == "fixed_bath" else drive
        state = initial(group, fine, name)
        observations, frames = [], []
        for i in range(0, steps + 1, stride):
            if i:
                state = advance(group[name], state, control, stride * intervals(name))
            d, k = measure(state)
            d["mean_vs"] = group[name].mean_superflow(state[0])
            d["actual_vns"] = (state[1].mean((-3, -2, -1)) - d["mean_vs"]).norm(dim=-1)
            observations.append(d)
            if key == "oracle" and oracle.temperature == 1.85:
                frames.append(snapshot(state, d))
        if frames:
            np.savez_compressed(
                archive,
                time=times,
                **{key: torch.stack([f[key] for f in frames]).cpu().numpy() for key in frames[0]},
            )
        values = series(observations)
        first = int(np.searchsorted(times, 0.75 * times[-1]))
        avg = {k: x[:, first:].mean(1).tolist() for k, x in values.items()}
        traces = {k: x.tolist() for k, x in values.items() if k not in ("Es", "En_k")}
        for j, speed in enumerate(speeds):
            trace = dict(time=times.tolist(), **{name: x[j] for name, x in traces.items()})
            rows.append(
                dict(
                    T=oracle.temperature,
                    v=speed,
                    model=key,
                    k=k.tolist(),
                    **{name: x[j] for name, x in avg.items()},
                    trace=trace,
                    late_start=times[first],
                    late_min_Ls=min(trace["Ls"][first:]),
                    max_mean_vs=max(np.linalg.norm(trace["mean_vs"], axis=-1)).item(),
                    nyquist_v=np.pi * group[name].n / L,
                )
            )
        print(
            "Sweep",
            oracle.temperature,
            key,
            "high-drive Ls, Omega, lock",
            *(avg[k][-1] for k in ("Ls", "Omega", "lock")),
            flush=True,
        )
    return rows


def onset(rows):
    """Proxies fixed before the production run. Allow absent/nonmonotone onsets."""

    def first_adjacent(mask):
        return next((r["v"] for r, a, b in zip(rows, mask, mask[1:]) if a and b), None)

    lines = [r["late_min_Ls"] > 0 for r in rows]
    strong = [
        a and r["Omega"] > 5 * rows[0]["Omega"] and r["En"] > 5 * rows[0]["En"]
        for r, a in zip(rows, lines)
    ]
    return dict(
        model=rows[0]["model"],
        T=rows[0]["T"],
        persistent_lines=first_adjacent(lines),
        strong_normal_response=first_adjacent(strong),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-cpu", action="store_true")
    fast = parser.parse_args().fast_cpu
    if fast:
        torch.set_num_threads(1)
    elif not torch.cuda.is_available():
        raise SystemExit("GPU required. Use --fast-cpu for the isolated CPU smoke test.")
    device = torch.device("cpu" if fast else "cuda")
    torch.manual_seed(SEED)
    base = ROOT / ".scratch/counterflow_cpu" if fast else ROOT
    out = base / "benchmarks"
    ckpt = base / "checkpoints" / f"{NAME}.pt"
    out.mkdir(exist_ok=True, parents=True)
    ckpt.parent.mkdir(exist_ok=True, parents=True)
    n, m, batch, steps = (16, 8, 2, 5) if fast else (48, 16, 8, 200)
    temps = TEMPS[:1] if fast else TEMPS
    speeds = (
        [0.0, 0.7, 1.4] if fast else [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4]
    )
    groups = [models(n, m, temp, device) for temp in temps]
    trained, meta = fit(groups, fast)
    settings = dict(
        fine_n=n,
        latent_n=m,
        L=L,
        dt=DT,
        macro_dt=TAU,
        ratio=RATIO,
        temperatures=list(temps),
        nu=groups[0]["oracle"].nu,
        gamma0=groups[0]["oracle"].gamma0,
        seed=SEED,
    )
    torch.save(dict(**settings, **trained), ckpt)
    # Evaluate reloaded weights only.
    saved = torch.load(ckpt, map_location="cpu", weights_only=True)
    groups = [models(n, m, t, device, saved) for t in temps]
    report = dict(
        **settings,
        fast_cpu=fast,
        host=HOST,
        job_id=os.getenv("JH_JOBID") or os.getenv("LSB_JOBID"),
        device="CPU" if fast else torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        precision="float64 / complex128",
        batch_size=batch,
        checkpoint_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        training=meta,
        conservation_steps=steps,
        units=physical_units(),
        properties=[
            dict(T=t, rho_n=normal_fraction(t), gamma=g["oracle"].gamma)
            for t, g in zip(temps, groups)
        ],
        definitions=dict(
            velocity="particle-weighted superflow. Static bath uniform, matched relative mean. Additional fixed_bath holds the initial velocity constant in time.",
            Ls="periodic dual-lattice link length / volume (axis projections)",
            spectra="shell sums of fluctuation energies. Es uses sqrt(density)-weighted velocity",
            sweep="last quarter mean. T1 proxy: lines in every late sample. T2 proxy: also Omega and En > 5x zero-drive late values. First of two adjacent passing speeds. No claim of steady phases.",
            timing="median synchronized ms per macro interval, excludes transfer, codec, diagnostics and training",
            decay="zero initial normal flow, no drive. Relative norm, max divergence and integrated momentum defects at macro endpoints. Static bath is an open system.",
        ),
    )
    with torch.no_grad():
        main_group = groups[0]
        report["speed"] = timing(main_group, fast, batch)
        print("Speed", report["speed"], flush=True)
        report["conservation"] = decay(main_group, steps)
        print("Decay", report["conservation"], flush=True)
        report["holdout"], report["errors"] = holdout(main_group, fast)
        print("Holdout", report["errors"], flush=True)
        report["sweep"], report["onsets"] = [], []
        for group in groups:
            rows = sweep(group, speeds, fast, out / f"{NAME}_snapshots.npz")
            report["sweep"].extend(rows)
            for key in ("oracle", "lwm", "static"):
                report["onsets"].append(onset([r for r in rows if r["model"] == key]))
    path = out / f"{NAME}_benchmark.json"
    path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
