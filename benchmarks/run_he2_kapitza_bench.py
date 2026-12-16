"""Measure paired microscopic wall work, train flux models and run the macro bridge.

Full runs require CUDA. --fast-cpu is an isolated wiring check with a short
record that cannot resolve the roton gap. All heat currents are in W/m².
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
sys.dont_write_bytecode = True
sys.path[:0] = [
    str(ROOT / p) for p in ("src", "upstream/PxD-World/src", "upstream/PxD-TransJEPA/src")
]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from pxd_md_world.superfluid import RHO0  # noqa: E402

from pxd_md_world.he2_kapitza import (  # noqa: E402
    CU_DEPTH_K,
    InterfaceState,
    KapitzaInterfaceOracle,
    KapitzaInterfaceLWM,
    UnconstrainedKapitzaBaseline,
    amm_flux,
    simulate_pulse,
)
from pxd_md_world.he2_kapitza.oracle_kapitza_interface import InterfaceBath  # noqa: E402

SEED = 82073
SURFACES = ((0.0, 0.0), (CU_DEPTH_K, 0.0), (CU_DEPTH_K, 0.35))
NAMES = ("bare", "adsorbed", "rough")
DT = 4.0
BATH_STRIDE = 4


def array(x):
    return x.detach().cpu().numpy()


@torch.no_grad()
def trajectories(oracle, ground, temperature, jumps, replicas, warmup, steps, stride, seed):
    """Common-noise antithetic estimator for a small difference of large powers.

    Wall noises are sqrt(T_He) Z ± sqrt(ΔT) Z', and sqrt(T_He) Z for
    the reference, with independent standard normals Z, Z'. Each hot
    marginal thus has the correct variance T_w. Common He noise cancels
    bath background. Pair before estimating errors. Keep the unsubtracted
    currents too, as the initial liquid is a relaxed finite slab.
    """
    o = oracle
    bath = InterfaceBath(o, temperature)
    rng = torch.Generator(device=o.x.device).manual_seed(seed)
    jump = o.x.new_tensor(jumps).unsqueeze(1).expand(-1, replicas)
    t0 = jump.new_full(jump.shape, temperature)
    scale = jump.sqrt().unsqueeze(-1)

    def triplet(base, extra):
        return torch.stack((base + extra, base - extra, base))

    u, v = o.sample_wall(t0, generator=rng)
    du, dv = o.sample_wall(jump, generator=rng)
    u, v = triplet(u, du), triplet(v, dv)
    state = InterfaceState(ground.expand(*v.shape, o.shape[-1]).contiguous(), u, v)
    increment = o.kinetic_increment(DT)
    power, samples, wall, fields = [], [], [], []
    for i in range(warmup + steps):
        state, q = o.step(state, DT, increment=increment)
        if (i + 1) % BATH_STRIDE == 0:
            z = torch.randn((2, *v.shape[1:]), device=v.device, dtype=v.dtype, generator=rng)
            zn = torch.randn(
                state.psi.shape[1:], device=v.device, dtype=ground.dtype, generator=rng
            )
            noise = triplet(temperature**0.5 * z[0], scale * z[1])
            # The square root temperature factor is already included in noise.
            state = bath.step(
                state, DT * BATH_STRIDE, wall_temperature_k=1.0, wall_noise=noise, field_noise=zn
            )
        if i < warmup:
            continue
        power.append(q)
        if (i - warmup + 1) % stride == 0:
            # Retain all replicas at the largest jump for independent spectra.
            density = state.psi[:2, -1].abs().square() / o.rho0
            samples.append(0.5 * (density[0] - density[1]))
            wall.append(state.u[0, -1, 0].clone())
            fields.append(density[0, 0])
    q_int = torch.stack(power)
    # Hann-weighted work suppresses reversible endpoint storage. A power
    # meter reads heat into the solid, hence the minus sign for the liquid.
    w = torch.hann_window(steps, device=v.device, dtype=v.dtype)
    mean = (q_int * w[:, None, None, None]).sum(0) / w.sum()
    hot = -0.5 * (mean[0] + mean[1])
    control = -mean[2]
    frames = dict(
        excess_ratio=torch.stack(samples),
        displacement_A=torch.stack(wall),
        density_ratio=torch.stack(fields),
    )
    return hot, control, q_int, frames


@torch.no_grad()
def sweep(fast, device, out):
    temps = [1.6, 1.8] if fast else [1.4, 1.6, 1.8, 1.95, 2.05]
    jumps = [0.05, 0.3, 0.5] if fast else [0.05, 0.15, 0.30, 0.50]
    shape = (16, 64) if fast else (96, 192)
    replicas, warm, steps, stride = (2, 64, 256, 16) if fast else (4, 1024, 6144, 32)
    relax_steps = 500 if fast else 2400
    samples, profiles, spectra, currents, results = [], [], [], [], []
    archive = {}
    start = perf_counter()
    for name, (eps, sigma) in zip(NAMES, SURFACES):
        o = KapitzaInterfaceOracle(shape, epsilon_ads=eps, sigma_rough=sigma, device=device)
        ground = o.relax_ground_state(steps=relax_steps)
        profiles.append(array(o.profile(ground)))
        print(f"{name}  density peak {profiles[-1].max():.5f}", flush=True)
        for j, t in enumerate(temps):
            hot, control, q, frames = trajectories(
                o, ground, t, jumps, replicas, warm, steps, stride, SEED + j
            )
            paired = hot - control
            if not torch.isfinite(q).all():
                raise ArithmeticError(f"Non-finite microscopic current on {name} at {t} K")
            currents.append(array(q))
            h = array(paired) / np.asarray(jumps)[:, None]
            # SEM of the equally weighted average over the chosen jumps,
            # from independent wall/bath replicas within each jump stratum.
            sem = np.sqrt((h.var(axis=1, ddof=1) / replicas).sum()) / len(jumps)
            results.append([h.mean(), sem])
            print(
                f"{name}  T={t} K  h={h.mean():.6g} ± {sem:.3g}  {perf_counter() - start:.1f} s",
                flush=True,
            )
            for i, d in enumerate(jumps):
                samples.append(
                    dict(
                        surface=name,
                        tw_k=t + d,
                        t_he_k=t,
                        epsilon_ads_k=eps,
                        sigma_rough_A=sigma,
                        delta_k=d,
                        held_out=(t == 1.8 or d == 0.3),
                        q_hot=array(hot[i]).tolist(),
                        q_control=array(control[i]).tolist(),
                        q_paired=array(paired[i]).tolist(),
                        q_mean=float(paired[i].mean()),
                        q_amm=amm_flux(t + d, t),
                        h=float(h[i].mean()),
                        h_hot=float(hot[i].mean() / d),
                    )
                )
            # At the largest jump calculate S(k,ω) for each independent pair.
            curves = [o.spectrum(trace, DT * stride) for trace in frames["excess_ratio"].unbind(1)]
            mean = {key: torch.stack([c[key] for c in curves]).mean(0) for key in curves[0]}
            spectra.append({key: array(val) for key, val in mean.items()})
            if name == "rough" and t == 1.8:
                archive.update(
                    x_A=array(o.x),
                    y_A=array(o.y),
                    t_he_k=t,
                    tw_k=t + jumps[-1],
                    time_fs=DT * (warm + np.arange(stride, steps + 1, stride)),
                    wall_A=array(frames["displacement_A"] + o.rough),
                    displacement_A=array(frames["displacement_A"]),
                    density_ratio=array(frames["density_ratio"]),
                    excess_ratio=array(frames["excess_ratio"][:, 0]),
                )
    h, sem = np.asarray(results).reshape(3, len(temps), 2).transpose(2, 0, 1)

    def across(key):
        return np.stack([s[key] for s in spectra]).reshape(3, len(temps), *spectra[0][key].shape)

    sel = temps.index(1.8)
    freq = spectra[0]["energy_k"]
    k = spectra[0]["k_inv_A"]
    # Archive the full unweighted meter readings. Order is
    # [surface,T,step,(hot+,hot-,equal),jump,replica], into the wall.
    np.savez_compressed(
        out / "he2_kapitza_snapshots.npz",
        q_int_w_m2=np.stack(currents).reshape(3, len(temps), steps, 3, len(jumps), replicas),
        s_kw=across("s_kw"),
        energy_k=freq,
        k_inv_A=k,
        **archive,
    )
    amm = np.array([np.mean([amm_flux(t + d, t) / d for d in jumps]) for t in temps])
    return {
        "t_he_k": temps,
        "jumps_k": jumps,
        "surfaces": NAMES,
        "shape": shape,
        "dx_A": o.dx,
        "slab_thickness_A": o.fluid.rho0 / RHO0,
        "relaxation_steps": relax_steps,
        "replicas": replicas,
        "warmup_steps": warm,
        "measurement_steps": steps,
        "dt_fs": DT,
        "bath_stride": BATH_STRIDE,
        "sample_stride": stride,
        "spectrum_t_he_k": temps[sel],
        "spectrum_jump_k": jumps[-1],
        "resolution_k": float(freq[1]),
        "y_A": array(o.y).tolist(),
        "density_ratio": np.stack(profiles).tolist(),
        "peak_ratio": np.max(profiles, axis=1).tolist(),
        "k_inv_A": k.tolist(),
        "spectrum": across("spectrum")[:, sel].tolist(),
        "roton_fraction": across("roton_fraction")[:, sel].tolist(),
        "band_vs_temperature": {
            key: across(key).tolist()
            for key in ("phonon_fraction", "roton_fraction", "roton_on_branch_fraction")
        },
        "h": h.tolist(),
        "h_sem": sem.tolist(),
        "amm": amm.tolist(),
        "enhancement_vs_bare": (h / h[0]).tolist(),
        "enhancement_vs_amm": (h / amm).tolist(),
        "samples": samples,
        "estimator": (
            "Hann mean of hot wall-to-liquid work minus common-noise isothermal "
            "reference divided by jump. SEM uses within-jump replica variance. "
            "Finite-time response from a fixed-wall relaxed slab. "
            "q_hot and h_hot are unsubtracted. Spectra use the hot-pair half difference."
        ),
    }


def train(model, x, y, divisor, fast):
    """Identical objective and optimizer budget for both 31-parameter maps."""
    opt = torch.optim.LBFGS(
        model.parameters(),
        max_iter=120 if fast else 450,
        tolerance_grad=1e-11,
        tolerance_change=1e-14,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        loss = ((model(*x.T) - y) / divisor).square().mean()
        loss.backward()
        return loss

    opt.step(closure)
    return model.eval()


def fit_models(micro, fast, path):
    # Fit the two small regressors on the host to avoid GPU line-search syncs.
    rows = micro["samples"]
    states = torch.tensor(
        [[r[k] for k in ("tw_k", "t_he_k", "epsilon_ads_k", "sigma_rough_A")] for r in rows],
        dtype=torch.float64,
    )
    target = torch.tensor([r["q_mean"] for r in rows], dtype=torch.float64)
    test = torch.tensor([r["held_out"] for r in rows])
    x, y = states[~test], target[~test]
    # Same training-only surface weights for both regressors. A single
    # unweighted loss can effectively ignore the entire bare class.
    h2 = (y / (x[:, 0] - x[:, 1])).square()
    scale = float(h2.mean().sqrt())
    _, group = torch.unique(x[:, 2:], dim=0, return_inverse=True)
    rms = torch.stack([h2[group == i].mean().sqrt() for i in range(len(SURFACES))])
    divisor = (scale * rms[group]).sqrt()
    torch.manual_seed(SEED)
    lwm = KapitzaInterfaceLWM(scale)
    with torch.no_grad():
        lwm.phonon.fill_(torch.expm1(rms[0] / scale).log())
    train(lwm, x, y, divisor, fast)
    mlp = train(UnconstrainedKapitzaBaseline(scale), x, y, divisor, fast)
    torch.save(
        dict(
            lwm=lwm.state_dict(),
            mlp=mlp.state_dict(),
            scale=scale,
            seed=SEED,
            surfaces=SURFACES,
            fast_cpu=fast,
        ),
        path,
    )
    t = states.new_tensor(micro["t_he_k"])
    e, s = states.new_tensor(SURFACES).T[:, :, None]
    stats = dict(
        rmse={},
        train_rmse={},
        clausius_violation_rate={},
        heldout_violation_rate={},
        equilibrium_max_abs_w_m2={},
    )
    with torch.no_grad():
        tw, th, eps, sigma = states[test].T
        delta = tw - th
        for name, model in (("lwm", lwm), ("mlp", mlp), ("amm", lambda a, b, c, d: amm_flux(a, b))):
            pred = model(*states.T)
            error = (pred - target).square()
            stats["rmse"][name] = float(error[test].mean().sqrt())
            stats["train_rmse"][name] = float(error[~test].mean().sqrt())
            fwd = pred[test] * delta < 0
            reverse = model(th, tw, eps, sigma) * (-delta) < 0
            stats["clausius_violation_rate"][name] = float(
                torch.cat((fwd, reverse)).double().mean()
            )
            stats["heldout_violation_rate"][name] = float(fwd.double().mean())
            stats["equilibrium_max_abs_w_m2"][name] = float(model(th, th, eps, sigma).abs().max())
            for row, q in zip(rows, pred.tolist()):
                row["q_" + name] = q
        stats.update(
            temperature_k=t.tolist(),
            fractions=lwm.fractions(t, t, e, s).tolist(),
            conductance_channels=lwm.channels(t, t, e, s).tolist(),
            parameters={
                name: sum(p.numel() for p in model.parameters())
                for name, model in (("lwm", lwm), ("mlp", mlp))
            },
            train_count=len(x),
            test_count=int(test.sum()),
            training_surface_rms_h=rms.tolist(),
            loss="Squared flux error weighted by inverse training RMS conductance per surface",
            split="Hold out all T_He = 1.8 K or delta = 0.30 K including every replica",
            target="Mean paired heat flux in W/m². Clausius audit includes reversed holdouts.",
        )
    return lwm, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-cpu", action="store_true")
    fast = parser.parse_args().fast_cpu
    if socket.gethostname().lower().startswith("login"):
        raise SystemExit("Use jsub with benchmarks/hpc/he2_kapitza.sh")
    device = "cpu" if fast else "cuda"
    if fast:
        torch.set_num_threads(1)
    else:
        print("CUDA", torch.cuda.get_device_name(0), torch.__version__)
    root = ROOT / ".scratch/he2_kapitza" if fast else ROOT
    out = root / "benchmarks"
    path = root / "checkpoints/he2_kapitza.pt"
    out.mkdir(parents=True, exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    micro = sweep(fast, device, out)
    model, fit = fit_models(micro, fast, path)
    print("Held-out RMSE", fit["rmse"])
    checkpoint = ROOT / "checkpoints/he2_wall_ht.pt"
    eps, sigma = zip(*SURFACES)
    pulse = simulate_pulse(model, eps, sigma, checkpoint=checkpoint, steps=16 if fast else 128)
    macro = {k: v.tolist() for k, v in pulse.items()}
    macro["wall_checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    macro["peak_k"] = pulse["t_wall_k"].amax(1).tolist()
    print("Peak temperatures", macro["peak_k"])
    report = dict(
        fast_cpu=fast,
        job_id=os.getenv("JH_JOBID") or os.getenv("LSB_JOBID"),
        host=socket.gethostname(),
        device="cpu" if fast else torch.cuda.get_device_name(0),
        torch=torch.__version__,
        seed=SEED,
        elapsed_s=perf_counter() - start,
        micro=micro,
        fit=fit,
        macro=macro,
    )
    (out / "he2_kapitza_benchmark.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
