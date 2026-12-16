"""Train the two-scale He II closure and measure pulse-time first passages.

Run via benchmarks/hpc/he2_multiscale.sh. --fast-cpu writes only to .scratch.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import socket
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if socket.gethostname().lower().startswith("login"):
    raise SystemExit("Submit through jsub, not on the login host.")
sys.path[:0] = [str(ROOT / p) for p in ("benchmarks", "src")]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from run_he2_wall_ht_bench import L_INIT, SEED, array, heat, sha  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from pxd_md_world.he2_wall_ht import (  # noqa: E402
    KAPPA,
    T_LAMBDA,
    CrossLambdaOracle,
    He2WallLWM,
    MicroMacroClosure,
    WallAutoencoder,
    WallGrid,
    cross_lambda_energy as energy,
    cross_lambda_mass_flux as mass_flux,
    cross_lambda_properties as properties,
    equilibrium,
    integral,
    vinen_coefficients,
)
from pxd_md_world.he2_wall_ht.micro_closure_data import (  # noqa: E402
    MICRO_SETTINGS,
    TAU0_S,
    V_L,
    XI0_M,
    simulate_counterflow,
)

M2 = ROOT / "checkpoints/he2_cross_lambda.pt"
DT = 4e-6
BATH = 2.08
ROUGH = (0.0, 0.5, 1.0)


def archive_movie(frames, archive):
    density = np.asarray([f["density"] for f in frames], dtype=np.float32)
    winding = np.zeros_like(density, dtype=np.int8)
    for image, frame in zip(winding, frames):
        for sign, name in [(1, "plus"), (-1, "minus")]:
            for i, j in frame[name]:
                image[int(i), int(j)] = sign
    archive.update(
        micro_density=density,
        micro_winding=winding,
        micro_pins=np.asarray(frames[0]["pins"]).reshape(-1, 2),
        micro_time_ps=np.asarray([f["t_ps"] for f in frames]),
        micro_v=np.asarray([f["v"] for f in frames]),
        micro_T=frames[0]["T"],
        micro_xi=frames[0]["xi"],
    )


def dataset(device, fast, archive):
    temps = [1.90] if fast else [1.50, 1.75, 1.90, 2.00]
    rough = list(ROUGH) if fast else [0.0, 0.25, 0.5, 0.75, 1.0]
    speeds = [20, 55, 80, 100] if fast else list(range(5, 111, 5))
    test = [80] if fast else [20, 45, 70, 95]
    config = dict(
        n=64 if fast else 128,
        dt_fs=40.0,
        window_steps=20,
        drive_windows=6 if fast else 25,
        decay_windows=3 if fast else 25,
    )
    seeds = 1 if fast else 3
    rows = []
    for i, temp in enumerate(temps):
        for replica in range(seeds):
            for heldout in (False, True):
                # Common noise within a sweep for paired pinning comparisons.
                # Unseen speeds have distinct random streams and no split windows.
                seed = SEED + (i * seeds + replica) * 2 + int(heldout)
                velocities = [v for v in speeds if (v in test) == heldout]
                capture = temp == 1.9 and replica == 0 and not heldout
                data, frames = simulate_counterflow(
                    temp, velocities, rough, seed=seed, device=device, capture=capture, **config
                )
                for row in data:
                    row["heldout"] = heldout
                rows.extend(data)
                if capture:
                    archive_movie(frames, archive)
        print("OTGPE + SPGPE", temp, "K", len(rows), "windows so far", flush=True)
    return dict(
        config=dict(
            **config,
            settings=MICRO_SETTINGS,
            temperatures_K=temps,
            roughness=rough,
            pins=[
                round(config["n"] * MICRO_SETTINGS["dx_A"] / MICRO_SETTINGS["pin_spacing_A"] * x)
                for x in rough
            ],
            speeds_m_s=speeds,
            held_out_m_s=test,
            seeds_per_condition=seeds,
            xi0_m=XI0_M,
            vL_m_s=V_L,
            tau0_s=TAU0_S,
        ),
        rows=rows,
        raw_negative_drive_windows=sum(r["phase"] == "drive" and r["drag_raw"] < 0 for r in rows),
        minimum_dissipation_W_m3=min(r["power"] for r in rows),
        relative_impulse_residual=sum(abs(r["momentum_residual"]) for r in rows)
        / sum(abs(r["drag_raw"]) for r in rows),
    )


def nucleation_events(rows):
    """Require a pair at two consecutive samples to reject isolated noise spikes."""
    groups = defaultdict(list)
    for row in rows:
        if row["phase"] == "drive":
            groups[row["T"], row["xi"], row["drive_v"], row["seed"]].append(row)
    events = defaultdict(list)
    for (temp, xi, v, _), trajectory in groups.items():
        seen = [r["count"] >= 2 for r in trajectory]
        event = any(a and b for a, b in zip(seen, seen[1:]))
        events[temp, xi, v].append(event)
        for r in trajectory:
            r["event"] = event
    return events


def fit(micro, device, fast, checkpoint):
    rows = micro["rows"]
    events = nucleation_events(rows)
    config = dict(hidden=16, q_ref=50_000.0, delta_w=0.010 / 64, onset_width=5 / V_L)
    model = MicroMacroClosure(**config).to(device)
    t, xi, v, lines, drag, rate = torch.tensor(
        [[r[k] for k in ("T", "xi", "v", "L0", "drag", "dL")] for r in rows],
        dtype=torch.float64,
        device=device,
    ).T.contiguous()
    test = torch.tensor([r["heldout"] for r in rows], device=device)
    event = t.new_tensor([float(r.get("event", False)) for r in rows])
    p = properties(t)
    x, ell = v / V_L, lines * KAPPA * TAU0_S
    force_unit = p.fraction * p.rho_s * p.b / 3 * V_L / TAU0_S
    rate_unit = 1 / (KAPPA * TAU0_S**2)
    emp = force_unit * x**3
    vinen = (x * ell**1.5 - ell.square()) * rate_unit
    # Only the excess production above Vinen is attributable to the
    # nonnegative wall source. Preserve the signed rates for evaluation.
    target = (rate - vinen).clamp_min(0) / rate_unit
    train = ((v > 0) & ~test).nonzero().flatten()
    inputs = [z[train] for z in (x, t, ell, xi)]
    ratios = drag[train] / emp[train]
    labels, gain = event[train], target[train]
    scale = gain.square().mean().sqrt().clamp_min(torch.finfo(t.dtype).eps)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    epochs = 100 if fast else 1200
    for _ in range(epochs):
        phi, injection, logits = model.reduced(*inputs)
        # A log ratio loss handles the cubic reference at low speeds.
        # Do not let the source loss move the supervised onset by itself.
        friction = F.smooth_l1_loss(phi.log1p(), ratios.log1p(), beta=0.1)
        production = ((injection - gain) / scale).square().mean()
        onset = F.binary_cross_entropy_with_logits(logits, labels)
        loss = friction + production + onset
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if not torch.isfinite(loss):
        raise ArithmeticError("Invalid fit")
    torch.save(
        dict(
            closure=model.state_dict(), config=config, v_L=V_L, tau0_s=TAU0_S, parent_sha256=sha(M2)
        ),
        checkpoint,
    )
    saved = torch.load(checkpoint, weights_only=True, map_location=device)
    model = MicroMacroClosure(**saved["config"]).to(device)
    model.load_state_dict(saved["closure"])
    model.eval().requires_grad_(False)
    phi, injection, _ = model.reduced(x, t, ell, xi)
    factors = dict(
        drag_emp=emp, drag_pred=emp * phi, dL_emp=vinen, dL_pred=vinen + injection * rate_unit
    )
    # Also archive the *unscaled* engineering extrapolation in SI.
    alpha, beta = vinen_coefficients(p)
    factors["drag_native_GM"] = p.rho_s * p.rho_n * p.a_gm * v**3
    factors["dL_native_Vinen"] = alpha * v * lines**1.5 - beta * lines.square()
    # The coupled solver damps instantaneous L (including initially empty
    # tangles), whereas the drag-ratio fit uses the developed GM comparator.
    factors["drag_transient_emp"] = force_unit * x * ell
    factors["drag_transient_pred"] = factors["drag_transient_emp"] * phi
    for key, values in factors.items():
        for r, value in zip(rows, values.tolist()):
            r[key] = value

    def score(mask):
        if not mask.any():
            return dict(windows=0, mae=None)
        errors = {}
        for name, values in factors.items():
            y = drag if name.startswith("drag") else rate
            errors[name] = (values[mask] - y[mask]).abs().mean().item()
        return dict(windows=int(mask.sum()), mae=errors)

    observed = []
    detached = defaultdict(list)
    for row in rows:
        if row["phase"] == "drive" and row["outside_count"] > 0:
            detached[row["T"], row["xi"]].append(row["v"])
    for temp, rough in sorted({(a, b) for a, b, _ in events}):
        velocities = {
            c: float(np.mean(flags))
            for (a, b, c), flags in events.items()
            if (a, b) == (temp, rough)
        }
        hits = [v for v, prob in velocities.items() if prob >= 0.5]
        fitted = V_L * model.critical_speed(t.new_tensor(temp), t.new_tensor(rough)).item()
        observed.append(
            dict(
                T=temp,
                xi=rough,
                vc=min(hits, default=None),
                vc_fit=fitted,
                first_outside_m_s=min(detached[temp, rough], default=None),
                event_frequency=velocities,
            )
        )
    micro.update(
        onset=observed,
        onset_definition="Lowest sampled v with a winding pair in two successive drive windows in >=50% of seeds. Null if censored. Fit is logistic midpoint.",
        scales="x=v/vL, ell=kappa*tau0*L0. Drag reference (rho_s*rho_n/rho)*(B/3)*vL/tau0*x^3. Vinen (x*ell^1.5-ell^2)/(kappa*tau0^2). Also report native SI extrapolation.",
        fit=dict(
            config=config,
            parameters=sum(a.numel() for a in model.parameters()),
            train_drive_windows=len(train),
            epochs=epochs,
            lr=0.01,
            objective="log1p drag ratio Huber + normalized positive excess rate MSE + onset BCE",
            last_loss=loss.item(),
        ),
        heldout=dict(
            drive=score(test & (v > 0)),
            decay=score(test & (v == 0)),
            all=score(test),
            positive_growth=score(test & (v > 0) & (rate > 0)),
            from_empty=score(test & (v > 0) & (lines == 0)),
        ),
    )
    print("Held out", micro["heldout"], flush=True)
    return model


def solvers(device, weights, closure, *, pulse=False):
    # Same meshes, time steps, codec and legacy weights as Milestone 2.
    coarse = WallGrid(32, 32, stretch=0.25 if pulse else 1.22, device=device)
    fine = WallGrid(64, 64, stretch=0.25 if pulse else 0.45, device=device)
    codec = WallAutoencoder(fine, coarse, resolve_wall_lines=True)
    model = He2WallLWM(
        coarse, 2 * DT if pulse else DT, cross_lambda=True, wall_fraction=codec.wall_fraction
    )
    model.load_state_dict(weights)
    model.closure = closure
    return model.eval(), CrossLambdaOracle(fine, DT, closure=closure), codec


def conservation(device, weights, closure, fast):
    model, oracle, codec = solvers(device, weights, closure, pulse=True)
    grid = model.grid
    bath, q = heat(oracle.grid, [(1.90, 6000, 0.01, 0), (1.90, 18000, 0.01, 0.00165)])
    coarse = codec.flux(q)
    u, ref = (equilibrium(g, bath, L_INIT) for g in (grid, oracle.grid))
    old, work = energy(grid, u), 0.0
    diagnostics, discrepancies = [], []
    steps = 32 if fast else 1024
    for i in range(steps):
        amplitude = np.exp(-0.5 * (((i + 0.5) * model.dt - 0.000132) / 0.000052) ** 2)
        drive = q.new_tensor([amplitude, float(i < 80)])[:, None]
        u, ledger = model.step(u, coarse * drive, bath, xi_w=1.0)
        work = work + ledger.net_heat
        div = grid.divergence(mass_flux(u))
        rms = (integral(grid, div.square()) / (grid.height * grid.lx)).sqrt()
        err = (energy(grid, u) - old - work).abs()
        diagnostics.append(torch.stack((rms, err, ledger.entropy.amin((-1, -2)))))
        for _ in range(2):
            ref, _ = oracle.step(ref, q * drive, bath, xi_w=1.0)
        delta = codec.prolong(u, bath)[:, 4] - ref[:, 4]
        discrepancies.append(integral(oracle.grid, delta.square()) / (grid.height * grid.lx))
    div, balance, ds = torch.stack(diagnostics, 1)
    result = dict(
        steps=steps,
        dt_s=model.dt,
        grid=32,
        xi=1.0,
        bath_K=1.90,
        drives="6 kW/m² uniform Gaussian (132 ± 52 µs) and 18 kW/m² Gaussian spot (sigma 1.65 mm, 640 µs)",
        max_div_rms=div.max().item(),
        max_energy_error_J_m=balance.max().item(),
        minimum_local_entropy_J_m3K=ds.min().item(),
        fraction_steps_all_nonnegative=(ds >= 0).double().mean().item(),
        oracle_grid=64,
        oracle_dt_s=oracle.dt,
        checked_coarse_steps=len(discrepancies),
        temperature_rmse_K=torch.stack(discrepancies).mean(0).sqrt().tolist(),
    )
    print("Conservation", result, flush=True)
    if not (
        result["max_div_rms"] < 1e-11
        and result["max_energy_error_J_m"] < 1e-11
        and result["minimum_local_entropy_J_m3K"] >= 0
    ):
        raise ArithmeticError("Multiscale ledger failed")
    return result


def drive_pulses(solver, fine, codec, loads, *, archive=None, stride=10):
    """All shorter square pulses share this prefix, up to and including switch-off."""
    grid = solver.grid
    bath, q = heat(fine, [(BATH, a * 1000, 0.01, 0.0031) for a, _ in loads])
    if codec is not None:
        q = codec.flux(q)
    xi = q.new_tensor([rough or 0.0 for _, rough in loads])
    state = equilibrium(grid, bath, L_INIT)
    steps = round(0.0032 / DT)
    traces, frames = [], []
    for i in range(steps + 1):
        if i:
            state, _ = solver.step(state, q, bath, xi_w=xi)
        wall = state[:, 4:6, :, 0].amax(-1)
        traces.append(torch.cat((wall, state[:, 4].amax((-2, -1))[:, None]), -1))
        if archive is not None and i % stride == 0:
            frames.append(state[-1].clone())
    if archive is not None:
        archive.update(
            movie_u=array(torch.stack(frames)),
            movie_x=array(grid.x),
            movie_faces=array(grid.faces),
            movie_time_s=np.arange(len(frames)) * stride * DT,
            movie_q=loads[-1][0] * 1000.0,
            movie_xi=loads[-1][1],
        )
    values = array(torch.stack(traces, 1))
    if not np.isfinite(values).all() or not torch.isfinite(state).all():
        raise ArithmeticError("Nonfinite pulse response")
    return values


def first_passage(trace):
    hits = np.flatnonzero(trace[:, 2] >= T_LAMBDA)
    return round(int(hits[0]) * DT * 1000, 9) if len(hits) else None


def boundary(peaks, times, durations):
    rows = []
    for ms in durations:
        hit = [v is not None and v <= ms for v in times]
        first = hit.index(True) if any(hit) else len(hit)
        rows.append(
            dict(
                ms=ms,
                below=peaks[first - 1] if first else None,
                crossing=peaks[first] if first < len(peaks) else None,
                nonmonotonic=any(not x for x in hit[first:]),
            )
        )
    return rows


def difference(a, b):
    return a - b if a is not None and b is not None else None


def series_report(values, peaks, durations, xi):
    times = [first_passage(v) for v in values]
    i = np.arange(len(values[-1]))
    wall, lines, _ = values[-1].T
    trace = dict(
        q=peaks[-1],
        time_ms=(i * DT * 1000).tolist(),
        wall_K=wall.tolist(),
        wall_L=lines.tolist(),
        resistance_m2K_W=((wall - BATH) / (1000 * peaks[-1])).tolist(),
    )
    return dict(
        xi=xi,
        q=peaks,
        ms=durations,
        onset_ms=times,
        trace=trace,
        wall_L_peak_m2=values[:, :, 1].max(1).tolist(),
        max_helium_K=values[:, :, 2].max(1).tolist(),
        qcrit=boundary(peaks, times, durations),
        oracle=[],
    )


def compare(series, oracle, fast):
    # Bracket the estimated phase line at three durations. Also include
    # the common high-load trace, even when a boundary is out of range.
    checks = []
    for s in series:
        for row in s["qcrit"]:
            if row["ms"] not in ([3.2] if fast else [2.0, 2.6, 3.2]):
                continue
            for q in (row["below"], row["crossing"]):
                if q is not None:
                    checks.append((q, s["xi"], row["ms"]))
        checks.append((65.0, s["xi"], 3.2))
    checks = list(dict.fromkeys(checks))
    loads = list(dict.fromkeys((q, xi) for q, xi, _ in checks))
    ref = drive_pulses(oracle, oracle.grid, None, loads)
    for q, xi, ms in checks:
        s = next(r for r in series if r["xi"] == xi)
        pred = s["onset_ms"][s["q"].index(q)]
        if pred is not None and pred > ms:
            pred = None
        truth = ref[loads.index((q, xi)), : round(ms / 1000 / DT) + 1]
        onset = first_passage(truth)
        s["oracle"].append(
            dict(
                q=q,
                ms=ms,
                onset_ms=onset,
                lwm_ms=pred,
                match=(onset is None) == (pred is None),
                peak_K=float(truth[:, 2].max()),
                wall_L_peak_m2=float(truth[:, 1].max()),
            )
        )


def sweep(device, weights, closure, fast, archive):
    peaks = [35.0, 55.0, 60.0, 65.0] if fast else np.linspace(35.0, 65.0, 121).tolist()
    ms = [0.8, 2.0, 3.2] if fast else [i / 10 for i in range(8, 33)]
    series = []
    # Empirical = identical frozen LWM and Vinen parameters without the
    # learned wall term. Never use a xi=0 closure as the empirical control.
    for coupled in (False, True):
        model, oracle, codec = solvers(device, weights, closure if coupled else None)
        roughness = ROUGH if coupled else (None,)
        loads = [(q, xi) for xi in roughness for q in peaks]
        traces = drive_pulses(
            model,
            oracle.grid,
            codec,
            loads,
            archive=archive if coupled else None,
            stride=40 if fast else 10,
        )
        group = []
        for xi, values in zip(roughness, np.split(traces, len(roughness))):
            item = series_report(values, peaks, ms, xi)
            print("Sweep", xi, item["qcrit"][-1], "onset at 65", item["onset_ms"][-1], flush=True)
            group.append(item)
        compare(group, oracle, fast)
        series.extend(group)
    for s in series:
        for ref, key in zip(series[:2], ("empirical", "smooth")):
            for row, base in zip(s["qcrit"], ref["qcrit"]):
                bounded = row["below"] is not None and base["below"] is not None
                shift = difference(row["crossing"], base["crossing"]) if bounded else None
                row["shift_vs_" + key] = shift
            s["onset_shift_ms_vs_" + key] = [
                difference(a, b) for a, b in zip(s["onset_ms"], ref["onset_ms"])
            ]
    checks = [row for s in series for row in s["oracle"]]
    errors = [
        abs(r["lwm_ms"] - r["onset_ms"])
        for r in checks
        if r["lwm_ms"] is not None and r["onset_ms"] is not None
    ]
    return dict(
        bath_K=BATH,
        sigma_m=0.0031,
        centre_m=0.01,
        dt_s=DT,
        initial_L_m2=L_INIT,
        stretch=[model.grid.stretch, oracle.grid.stretch],
        first_cell_m=[float(g.dy[0]) for g in (model.grid, oracle.grid)],
        protocol="First helium cell >=2.1768 K during the rectangular pulse. Truncate the shared trace at each duration. No post-pulse coast. Null onset is censored. qcrit in kW/m² bracketed by last miss and first hit. Shifts use first-hit samples. Wall maxima are over the first row. Apparent resistance is (max wall helium T - bath)/nominal peak q.",
        cases=len(series) * len(peaks) * len(ms),
        series=series,
        oracle_checks=len(checks),
        oracle_matches=sum(r["match"] for r in checks),
        joint_crossings=len(errors),
        onset_mae_ms=float(np.mean(errors)) if errors else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-cpu", action="store_true")
    fast = parser.parse_args().fast_cpu
    job = os.getenv("JH_JOBID") or os.getenv("LSB_JOBID")
    host = socket.gethostname()
    if not fast and not (job and host.startswith("node") and torch.cuda.is_available()):
        raise SystemExit("Use jsub or --fast-cpu")
    device = "cpu" if fast else "cuda"
    if fast:
        torch.set_num_threads(1)
    torch.manual_seed(SEED)
    start = perf_counter()
    dest = ROOT / ".scratch/he2_multiscale_cpu" if fast else ROOT
    checkpoint = dest / "checkpoints/he2_multiscale_closure.pt"
    report = dest / "benchmarks/he2_multiscale_benchmark.json"
    archive = report.with_name("he2_multiscale_snapshots.npz")
    for path in (report, checkpoint):
        path.parent.mkdir(parents=True, exist_ok=True)
    sources = [
        Path(__file__),
        ROOT / "benchmarks/run_he2_wall_ht_bench.py",
        M2,
        ROOT / "benchmarks/hpc/he2_multiscale.sh",
        ROOT / "scripts/render_he2_multiscale_results.py",
        *sorted(ROOT.glob("src/pxd_md_world/he2_wall_ht/*.py")),
        *sorted(ROOT.glob("src/pxd_md_world/superfluid/*.py")),
    ]
    result = dict(
        fast_cpu=fast,
        device=device,
        gpu=None if fast else torch.cuda.get_device_name(),
        hostname=host,
        job_id=job,
        precision="float64",
        seed=SEED,
        torch=str(torch.__version__),
        sources={p.relative_to(ROOT).as_posix(): sha(p) for p in sources},
    )
    print("Milestone 3", result["gpu"], host, job, flush=True)
    fields = {}
    result["micro"] = dataset(device, fast, fields)
    closure = fit(result["micro"], device, fast, checkpoint)
    weights = torch.load(M2, weights_only=True, map_location=device)["lwm"]
    with torch.no_grad():
        result["conservation"] = conservation(device, weights, closure, fast)
        result["sweep"] = sweep(device, weights, closure, fast, fields)
    np.savez_compressed(archive, **fields)
    result["elapsed_s"] = perf_counter() - start
    result["artifacts"] = {p.relative_to(dest).as_posix(): sha(p) for p in (archive, checkpoint)}
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Completed", report, result["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
