"""FP64 pulse holdout, measured speed and constant-flux boiling map.

Run --fast-cpu for a reduced, isolated wiring check. Use jsub for the full run.
All physical fields are SI unless units are explicitly in a key.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import socket
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path[:0] = [
    str(ROOT / p) for p in ("src", "upstream/PxD-World/src", "upstream/PxD-TransJEPA/src")
]

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pxd_md_world.he2_boiling import (  # noqa: E402
    T_LAMBDA,
    He2ThreePhaseLWM,
    ThreePhaseOracle,
    ThreePhaseCodec,
    Unconstrained3PhaseBaseline,
    VariableDensityGrid,
    column,
    equilibrium,
    energy,
    mixture_velocity,
    phase_rate,
)
from pxd_md_world.he2_wall_ht.oracle_hvbk_wall import integral  # noqa: E402

SEED = 815398
BATH = 2.15
NAMES = ("oracle", "lwm", "baseline")


def array(x):
    return x.detach().cpu().numpy()


def spot(g, amps, centers=0.010, widths=0.002):
    a, c, w = (
        torch.as_tensor(x, device=g.device, dtype=g.dtype).reshape(-1, 1)
        for x in (amps, centers, widths)
    )
    x = (g.x - c + g.lx / 2) % g.lx - g.lx / 2
    return a * torch.exp(-0.5 * (x / w).square())


@torch.no_grad()
def training_pairs(oracle, codec, ratio, fast):
    """Translated heaters and independent pressures, never reused for scoring."""
    g = oracle.grid
    n, steps = (2, 44) if fast else (8, 100)
    rng = np.random.default_rng(SEED)
    dp = rng.uniform(2250, 22500, n)
    q = spot(
        g,
        rng.uniform(340e3, 755e3, n),
        rng.uniform(0.005, 0.015, n),
        rng.uniform(0.0014, 0.0026, n),
    )
    end = g.x.new_tensor(rng.uniform(0.65, 1.15, n))[:, None] * steps
    c = column(g, BATH, dp)
    u = equilibrium(g, c)
    labels, drives = [codec.restrict(u, c.bath)], []
    for k in range(steps):
        heat = q * (k < end)
        drives.append(codec.flux(heat))
        for _ in range(ratio):
            u = oracle(u, heat, c)
        labels.append(codec.restrict(u, c.bath))
    states = torch.stack(labels)
    assert torch.isfinite(states).all()
    return (
        states[:-1].flatten(0, 1),
        torch.cat(drives),
        states[1:].flatten(0, 1),
        g.x.new_tensor(dp).repeat(steps),
    )


def train(models, codec, ratio, fast):
    oracle, lwm, base = models
    x, q, y, dp = training_pairs(oracle, codec, ratio, fast)
    print("Oracle training pairs", len(x), flush=True)
    count = [sum(p.numel() for p in s.parameters()) for s in (lwm, base)]
    assert count[0] == count[1]
    steps, batch = (6, 4) if fast else (160, 16)
    history = {"lwm": [], "baseline": []}
    optim = [torch.optim.Adam(m.parameters(), lr=lr) for m, lr in ((lwm, 0.002), (base, 0.006))]
    scale = base.scale
    for _ in range(steps):
        i = torch.randint(len(x), (batch,), device=x.device)
        c = column(lwm.grid, BATH, dp[i])
        for name, solver, opt in zip(history, (lwm, base), optim):
            opt.zero_grad(set_to_none=True)
            pred = solver(x[i], q[i], c)
            error = (pred - y[i]) / scale
            # Emphasize wall cells equally in both fits. Robust to isolated
            # large vortex densities and the discrete rewetting event.
            loss = torch.log1p(error.square())
            loss = loss.mean() + loss[..., 0].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(solver.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            history[name].append(loss.detach())
    return dict(
        pairs=len(x),
        trajectories=2 if fast else 8,
        parameters=count[0],
        updates=steps,
        batch=batch,
        loss={k: array(torch.stack(v)).tolist() for k, v in history.items()},
    )


def observe(g, u, idx):
    """Peak wall T and equivalent vapor depth along the heater centreline."""
    wall = u[:, 4, :, 0].amax(-1)
    b = 1 - u[:, 6]
    center = b[torch.arange(len(b), device=b.device), idx]
    return torch.stack((wall, (center * g.dy).sum(-1) * 1e6, center[:, 0]), -1)


def event(time, mask):
    hits = np.flatnonzero(mask)
    return float(time[hits[0]]) if len(hits) else None


def diagnostics(g, u, col, ledger, balance, solver, q):
    """Measure the returned state, including reconstituted face velocities."""
    phi = u[:, 6]
    if ledger is None:
        # The residual net supplies only a state. Evaluate its instantaneous
        # kinetic source on physical fractions and audit input wall work alone.
        f = phi.clamp(0, 1)
        p = col.props(u[:, 4], f)
        rate = phase_rate(u[:, 4], f, p, 2400.0, 80000.0)
        source = rate * (1 / col.rho_v - 1 / p.rho_l)
        balance = balance + solver.dt * g.dx * q.sum(-1)
        entropy = u.new_zeros(())
    else:
        source = ledger.expansion
        balance = balance + ledger.net_heat + integral(g, ledger.dissipated)
        entropy = (ledger.entropy >= 0).double().mean()
    div = g.divergence(mixture_velocity(u, col))
    fields = (
        phi.min(),
        phi.max(),
        ((phi < 0) | (phi > 1)).double().mean(),
        entropy,
        (energy(g, u, col) - balance).abs().max(),
        (div - g.compatible(source)).abs().max(),
        (div - source).abs().max(),
        (source - g.compatible(source)).abs().max(),
        u[:, 4].min(),
        u[:, 4].max(),
    )
    return balance, torch.stack(fields)


@torch.no_grad()
def holdout(models, codec, ratio, fast):
    fine, coarse = models[0].grid, models[1].grid
    steps = 100 if fast else 288
    amps = [715e3, 480e3, 620e3]
    dp = [3250.0, 11400.0, 18600.0]
    centers = [0.010, 0.0075, 0.013]
    cols = [column(g, BATH, dp) for g in (fine, coarse)]
    heat = spot(fine, amps, centers, [0.0018, 0.0022, 0.00165])
    drives = (heat, codec.flux(heat))
    envelope = fine.x.new_tensor([0.64, 0.8, 0.55])[:, None]
    states = [equilibrium(m.grid, cols[int(i > 0)]) for i, m in enumerate(models)]
    budgets = [energy(m.grid, u, cols[int(i > 0)]) for i, (m, u) in enumerate(zip(models, states))]
    observations, stats, errors = [], [[], [], []], [[], [], []]
    timing_states = None
    for k in range(steps + 1):
        sample = []
        for j, solver in enumerate(models):
            level = int(j > 0)
            g, c, q = solver.grid, cols[level], drives[level]
            u = states[j]
            if k:
                flux = q * ((k - 1) < steps * envelope)
                for _ in range(1 if j else ratio):
                    if j == 2:
                        u, ledger = solver(u, flux, c), None
                    else:
                        u, ledger = solver.step(u, flux, c)
                    budgets[j], row = diagnostics(g, u, c, ledger, budgets[j], solver, flux)
                    stats[j].append(row)
                states[j] = u
                if j:
                    # Never use the reference wall bypass to score a rollout.
                    # Cell T and phi transfer linearly. The baseline receives no
                    # limiter, including when its line densities become negative.
                    z = codec.prolong(u, c.bath) if j == 1 else codec.fluid.up(u)
                    sq = (z[:, [4, 6]] - states[0][:, [4, 6]]).square()
                    errors[j].append(integral(fine, sq) / (fine.lx * fine.height))
            sample.append(observe(g, u, q.argmax(-1)))
        observations.append(torch.stack(sample))
        if k == steps // 2:
            timing_states = [u[:1].clone() for u in states]
        if k and k % 64 == 0:
            print("Pulse holdout", k, steps, flush=True)
    times = np.arange(steps + 1) * models[1].dt
    traces = array(torch.stack(observations))
    trace = dict(time_s=times.tolist(), tsat_K=float(cols[0].tsat[0, 0, 0]))
    metrics = {}
    for j, name in enumerate(NAMES):
        wall, beta = traces[:, j, 0, 0], traces[:, j, 0, 2]
        onset = [event(times, x >= 0.5) for x in traces[:, j, :, 2].T]
        trace[name] = dict(
            wall_K=wall.tolist(),
            film_um=traces[:, j, 0, 1].tolist(),
            onset_s=onset[0],
            lambda_s=event(times, wall >= T_LAMBDA),
            vapor_wall=beta.tolist(),
        )
        rows = array(torch.stack(stats[j]))
        if not np.isfinite(rows).all():
            raise RuntimeError(f"Nonfinite diagnostics: {name}")
        rmse = array(torch.stack(errors[j]).mean((0, 1)).sqrt()) if j else [0.0, 0.0]
        ref = metrics["oracle"]["onsets_s"] if j else onset
        delta = [
            abs(a - b) if a is not None and b is not None else None for a, b in zip(onset, ref)
        ]
        result = dict(
            T_rmse_K=float(rmse[0]),
            phi_rmse=float(rmse[1]),
            onsets_s=onset,
            onset_abs_error_s=delta,
            phi_min=rows[:, 0].min(),
            phi_max=rows[:, 1].max(),
            violation_pct=100 * rows[:, 2].mean(),
            entropy_positive_pct=None if j == 2 else 100 * rows[:, 3].mean(),
            energy_max_J_m=rows[:, 4].max(),
            div_max=rows[:, 5].max(),
            raw_div_max=rows[:, 6].max(),
            mean_expansion_max=rows[:, 7].max(),
            T_min_K=rows[:, 8].min(),
            T_max_K=rows[:, 9].max(),
        )
        metrics[name] = result
        print(name, result, flush=True)
        if j != 2:
            assert result["T_min_K"] > 0 and result["violation_pct"] == 0
            assert result["entropy_positive_pct"] == 100 and result["energy_max_J_m"] < 1e-10
            assert result["div_max"] < 1e-10
    cfg = dict(
        peak_W_m2=amps,
        dp_Pa=dp,
        centers_m=centers,
        steps=steps,
        pulse_fraction=array(envelope[:, 0]).tolist(),
    )
    return trace, metrics, cfg, timing_states


@torch.no_grad()
def timings(models, codec, states, ratio, fast):
    """Synchronized wall clock for one identical physical interval."""
    device = models[0].grid.device

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    data = {}
    for batch in (1, 2 if fast else 8):
        ms = {}
        for name, m, u in zip(NAMES, models, states):
            c = column(m.grid, BATH, [3250.0] * batch)
            initial = u.repeat(batch, 1, 1, 1)
            heat = spot(models[0].grid, [715e3] * batch, widths=0.0018)
            if name != "oracle":
                heat = codec.flux(heat)
            samples = []
            for _ in range(4 if fast else 10):
                x = initial
                sync()
                start = perf_counter()
                for _ in range(ratio if name == "oracle" else 1):
                    x = m(x, heat, c)
                sync()
                samples.append(1e3 * (perf_counter() - start))
            ms[name] = float(np.median(samples[1:]))
        data[str(batch)] = dict(ms=ms, speedup=ms["oracle"] / ms["lwm"])
    return data


def classify(time, film, coverage, first):
    """Require a resolved oscillation, not just monotone growth or a single flash."""
    onset = event(time, coverage >= 0.5)
    y = film[first:]
    x = time[first:]
    residual = y - np.polyval(np.polyfit(x, y, 1), x)
    window = np.hanning(len(x))
    spec = 2 * np.abs(np.fft.rfft(window * residual)) / window.sum()
    k = int(np.argmax(spec[1:])) + 1
    peak = float(spec[k])
    share = float(spec[k] ** 2 / max(1e-20, np.sum(spec[1:] ** 2)))
    # Count full high/low excursions in the raw record using a Schmitt trigger.
    start = float(np.mean(y))
    high = False
    cycles = 0
    for value in y:
        if value >= start + 4:
            high = True
        if high and value <= start - 4:
            cycles += 1
            high = False
    noisy = k >= 3 and peak >= 4 and share >= 0.16 and cycles >= 3
    label = "none" if onset is None else ("noisy" if noisy else "silent")
    hz = float(np.fft.rfftfreq(len(x), x[1] - x[0])[k])
    return dict(
        regime=label,
        onset_s=onset,
        film_um=film.tolist(),
        amplitude_um=peak,
        frequency_Hz=hz if label == "noisy" else None,
        peak_Hz=hz if peak > 1e-8 else None,
        spectral_fraction=share,
        cycles=cycles,
        peak_to_peak_um=float(np.ptp(y)),
    )


@torch.no_grad()
def sweep(models, codec, ratio, fast, out):
    oracle, lwm, _ = models
    fg, cg = oracle.grid, lwm.grid
    steps = 116 if fast else 544
    qs = [20, 420, 700] if fast else [20, 100, 200, 300, 400, 500, 600, 700]
    dps = [3, 22] if fast else [2, 6, 10, 14, 18, 22]
    params = np.asarray([(q * 1000, p * 1000) for p in dps for q in qs])
    time = np.arange(steps + 1) * lwm.dt
    first = steps // 3

    def run(model, points, substeps, save):
        g = model.grid
        c = column(g, BATH, points[:, 1])
        q = spot(fg, points[:, 0])
        if save:
            q = codec.flux(q)
        center = torch.full((len(q),), g.nx // 2, device=g.device, dtype=torch.long)
        u = equilibrium(g, c)
        series, shots, saved = [], [], []
        minimum = u.new_tensor(BATH)
        finite = torch.ones((), device=g.device, dtype=torch.bool)
        for k in range(steps + 1):
            if k:
                for _ in range(substeps):
                    u = model(u, q, c)
                finite = finite & torch.isfinite(u).all()
                minimum = torch.minimum(minimum, u[:, 4].min())
            series.append(observe(g, u, center))
            if save and (k % (6 if fast else 5) == 0 or k == steps):
                saved.append(time[k])
                shots.append(
                    torch.stack((u[:, 4], c.props(u[:, 4], u[:, 6]).f_s, 1 - u[:, 6]), 1).float()
                )
            if k and k % 100 == 0:
                print(type(model).__name__, k, steps, "Tmin", float(minimum), flush=True)
        assert finite and minimum > 0
        values = array(torch.stack(series))
        info = [classify(time, row[:, 1], row[:, 2], first) for row in values.transpose(1, 0, 2)]
        return info, shots, saved

    data, shots, saved = run(lwm, params, 1, True)
    for p, (q, dp) in zip(data, params.tolist()):
        p.update(q_W_m2=q, dp_Pa=dp, oracle=None)
    print("Regime counts", Counter(p["regime"] for p in data), flush=True)
    # Two illustrative histories chosen by measured late spectral amplitude.
    silent = [i for i, p in enumerate(data) if p["regime"] == "silent"]
    noisy = [i for i, p in enumerate(data) if p["regime"] == "noisy"]
    i = min(silent or range(len(data)), key=lambda j: data[j]["peak_to_peak_um"])
    j = max(
        [k for k in (noisy or range(len(data))) if k != i] or [int(i == 0)],
        key=lambda k: data[k]["amplitude_um"],
    )
    examples = [i, j]
    np.savez_compressed(
        out / "benchmarks/he2_boiling_snapshots.npz",
        time_s=saved,
        x_m=array(cg.x),
        faces_m=array(cg.faces),
        fields=array(torch.stack([x[examples] for x in shots], 1)),
    )
    # A fixed validation lattice plus both illustrated histories.
    indices = [0, 5] if fast else [0, 3, 7, 13, 18, 23, 28, 33, 38, 42, 47]
    indices = list(dict.fromkeys(examples + indices))[: (3 if fast else 12)]
    validation, _, _ = run(oracle, params[indices], ratio, False)
    for idx, ref in zip(indices, validation):
        data[idx]["oracle"] = ref
    hits = sum(p["regime"] == p["oracle"]["regime"] for p in data if p["oracle"])
    return dict(
        time_s=time.tolist(),
        points=data,
        examples=examples,
        start_index=first,
        checked=len(indices),
        agreement=hits,
        classification="Centerline vapor integral, onset at wall beta >= 0.5. "
        "Noisy requires >=3 excursions across mean +/-4 um, >=3 FFT cycles, "
        "Hann peak >=4 um and >=16% non-DC power after linear detrending. "
        "Silent denotes other onset cases within this finite window.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-cpu", action="store_true")
    fast = parser.parse_args().fast_cpu
    host = socket.gethostname().split(".")[0]
    if host.lower().startswith("login"):
        raise SystemExit("Submit benchmarks/hpc/he2_boiling.sh on a compute node")
    if not fast and not torch.cuda.is_available():
        raise SystemExit("Full benchmark requires CUDA. Use --fast-cpu for a smoke test.")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    device = "cpu" if fast else "cuda"
    out = ROOT / ".scratch/he2_boiling" if fast else ROOT
    for folder in ("benchmarks", "checkpoints", "outputs"):
        (out / folder).mkdir(exist_ok=True, parents=True)
    n, m, sf, sc, ratio, dt = (16, 8, 1.9, 2.55, 2, 5e-6) if fast else (64, 32, 1.05, 1.65, 8, 4e-6)
    fine = VariableDensityGrid(n, n, stretch=sf, device=device)
    coarse = VariableDensityGrid(m, m, stretch=sc, device=device)
    codec = ThreePhaseCodec(fine, coarse)
    oracle = ThreePhaseOracle(fine, dt / ratio)
    lwm = He2ThreePhaseLWM(coarse, dt)
    base = Unconstrained3PhaseBaseline(coarse, dt)
    models = oracle, lwm, base
    info = dict(
        fine=n,
        coarse=m,
        stretch=[sf, sc],
        ratio=ratio,
        macro_dt_s=dt,
        bath_K=BATH,
        seed=SEED,
        fast_cpu=fast,
        host=host,
        torch=str(torch.__version__),
        device="cpu" if fast else torch.cuda.get_device_name(0),
        job_id=os.getenv("JH_JOBID") or os.getenv("LSB_JOBID"),
        physics=dict(
            evap_s=oracle.evap,
            cond_s=oracle.cond,
            mobility_m_s=oracle.mobility,
            contact_W_m2K=oracle.contact_h,
            wet_on=0.78,
            wet_off=0.18,
        ),
        notes=[
            "Rigid walls use uniform compression. raw_div_max includes the mean source.",
            "Caloric secant from bath to Tsat, constant vapor cp. Hysteretic subgrid "
            "rewetting exchanges heat with the bath. Engineering closures only.",
            "Baseline has no irreversible ledger. Its audit uses wall input only and "
            "instantaneous Lee rates on clipped diagnostic fractions.",
            "Holdout RMSE is fine-volume weighted after decoding. Timings are eager "
            "synchronized medians excluding diagnostics, grid maps and one warmup.",
        ],
    )
    print("Configuration", info, flush=True)
    training = train(models, codec, ratio, fast)
    print("Training", training["parameters"], "parameters", flush=True)
    torch.save(
        dict(config=info, lwm=lwm.state_dict(), baseline=base.state_dict(), training=training),
        out / "checkpoints/he2_boiling.pt",
    )
    trace, metrics, pulses, states = holdout(models, codec, ratio, fast)
    speeds = timings(models, codec, states, ratio, fast)
    print("Timings", speeds, flush=True)
    diagram = sweep(models, codec, ratio, fast, out)
    report = dict(
        **info,
        training=training,
        trace=trace,
        metrics=metrics,
        pulses=pulses,
        timings=speeds,
        sweep=diagram,
    )
    (out / "benchmarks/he2_boiling_benchmark.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print("Oracle agreement", diagram["agreement"], "/", diagram["checked"], flush=True)


if __name__ == "__main__":
    main()
