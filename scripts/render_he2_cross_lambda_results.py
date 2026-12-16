"""Plot the saved benchmark and animate its fine-grid quench, without rerunning a solver."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch
from PIL import Image

mpl.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# The renderer can run in the cluster's stand-alone PyTorch environment.
sys.path.insert(0, str(ROOT / "src" / "pxd_md_world"))
from he2_wall_ht.properties_cross_lambda import (  # noqa: E402
    T_LAMBDA,
    alpha_sf,
    properties,
    wall_partition,
)

INK, MUTED, TEAL, RUST = "#112a46", "#425971", "#007c78", "#be461d"
SAFE = "#e0e7ef"
STYLE = {
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    **dict.fromkeys(
        (
            "font.size",
            "axes.labelsize",
            "axes.titlesize",
            "xtick.labelsize",
            "ytick.labelsize",
            "legend.fontsize",
        ),
        10,
    ),
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#bdcad6",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#dce5ed",
    "grid.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.frameon": False,
    "legend.columnspacing": 0.9,
    "legend.handlelength": 1.65,
    "legend.handletextpad": 0.4,
}


def row(fig, y, title, detail):
    fig.text(0.017, y, title, weight="bold")
    fig.text(0.985, y, detail, color=MUTED, ha="right")


def pair(fig, y, height=0.139):
    left, right = [fig.add_axes([x, y, 0.37, height]) for x in (0.108, 0.609)]
    for ax in left, right:
        ax.margins(x=0.02, y=0.09)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    return left, right


def key(ax, ncol=3):
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=ncol, borderaxespad=0)


def properties_and_wave(fig, s):
    elapsed = float(s["pulse_time_s"]) * 1e6
    row(fig, 0.974, "(a)   Liquid ⁴He at saturation", f"Second sound at {elapsed:.0f} µs")
    t = torch.linspace(1.30, 4.20, 3001, dtype=torch.float64)
    t = torch.cat((t, t.new_tensor([T_LAMBDA]))).sort().values
    p = properties(t)
    # No He I conductivity curve on the He II side of the diagram.
    k = np.where(t.numpy() >= T_LAMBDA, p.k.numpy() * 1000, np.nan)
    for i, (name, curve, color, ticks, limits) in enumerate(
        (
            (r"$f_s$", p.f_s, TEAL, [0, 1], (-0.09, 1.1)),
            ("$c_p$\nkJ/(kg K)", p.cp / 1000, RUST, [0, 10], (0, 12.5)),
            ("$k$ (He I)\nmW/(m K)", k, INK, [16, 20], (14.7, 20.6)),
        )
    ):
        ax = fig.add_axes([0.174, 0.79 + (2 - i) * 0.057, 0.304, 0.042])
        ax.axvline(T_LAMBDA, ls=":", color=MUTED, lw=1.1)
        ax.plot(t, curve, color=color, lw=1.4)
        ax.set(
            xlim=(1.30, 4.20),
            ylim=limits,
            yticks=ticks,
            xticks=[1.3, T_LAMBDA, 3, 4.2],
            xticklabels=["1.3", "2.18", "3", "4.2"],
        )
        ax.tick_params(axis="x", labelbottom=i == 2, bottom=i == 2)
        ax.text(-0.33, 0.5, name, transform=ax.transAxes, ha="center", va="center", color=color)
    ax.set_xlabel("Temperature (K)")
    wave = fig.add_axes([0.609, 0.79, 0.37, 0.139])
    delta = (s["pulse_profiles"] - s["pulse_bath"]) * 1000
    for curve, label, style, color in zip(
        delta, ("Oracle", "16²", "32²"), ("-", ":", "--"), (INK, RUST, TEAL)
    ):
        wave.plot(1000 * s["fine_y"], curve, style, color=color, label=label, lw=1.6)
    wave.margins(x=0.02, y=0.09)
    wave.set(xlabel="Distance from wall (mm)", ylabel=r"$T - T_0$ (mK)")
    key(wave)


def quench(fig, s):
    q = s["movie_q"]
    row(
        fig,
        0.714,
        "(b)   Helium at the heater centre",
        f"{q.shape[1]}² oracle    •    {q.max() / 1000:.1f} kW/m² peak",
    )
    t = s["movie_time_s"] * 1000
    centre = q.max(0).argmax()
    temp = torch.from_numpy(s["movie_u"][:, 4, centre, 0])
    a, b = pair(fig, 0.531)
    a.plot(t, temp, color=RUST, lw=1.6, label="Helium")
    a.axhline(T_LAMBDA, ls=":", color=INK, label=rf"$T_\lambda$ = {T_LAMBDA} K")
    a.set(xlabel="Time (ms)", ylabel="Temperature (K)")
    b.plot(t, properties(temp).f_s, color=TEAL, lw=1.6, label=r"Superfluid $f_s$")
    b.plot(t, alpha_sf(temp), color=INK, lw=1.5, ls="--", label=r"Wall weight $\alpha_{\rm sf}$")
    b.set(xlabel="Time (ms)", ylabel="Fraction", yticks=(0, 0.5, 1))
    key(a, 2)
    key(b, 2)


def phase_map(fig, s):
    onset = s["onset_s"] * 1000
    crossed = np.isfinite(onset)
    row(
        fig,
        0.455,
        r"(c)   First $\lambda$ crossing at $T_0$ = 2.08 K",
        f"32² LWM    •    {crossed.sum()} of {onset.size} crossed",
    )
    ax = fig.add_axes([0.108, 0.274, 0.56, 0.155])
    ax.grid(False)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(SAFE)
    duration, peak = s["duration_s"] * 1000, s["peak_q"] / 1000
    low = np.floor(onset[crossed].min() * 2) / 2 if crossed.any() else 0
    mesh = ax.pcolormesh(duration, peak, onset, shading="nearest", cmap=cmap, vmin=low)
    ax.set(xlabel="Pulse duration (ms)", ylabel="Peak flux (kW/m²)")
    ax.set_xticks(duration if len(duration) < 8 else np.linspace(0.4, 3.2, 8))
    ax.set_yticks(peak if len(peak) < 6 else np.arange(10, 61, 10))
    # Large smoke-test spacings can imply negative durations at cell edges.
    ax.set_xlim(
        max(ax.get_xlim()[0], duration.min() - 0.18), min(ax.get_xlim()[1], duration.max() + 0.18)
    )
    ax.set_ylim(max(ax.get_ylim()[0], peak.min() - 3), min(ax.get_ylim()[1], peak.max() + 3))
    check = np.isfinite(s["oracle_onset_s"])
    zoom = None
    if check.size >= 10 and np.min(s["oracle_q"]) > 42000:
        # The brackets occupy a small corner of the full physical range.
        zoom = ax.inset_axes([0.14, 0.145, 0.78, 0.49])
        zoom.grid(False)
        zoom.pcolormesh(duration, peak, onset, shading="nearest", cmap=cmap, norm=mesh.norm)
        zoom.set(
            xlim=(1.45, 3.31),
            ylim=(51.5, 60.65),
            xticks=[1.6, 2, 2.4, 2.8, 3.2],
            yticks=[53, 56, 59],
        )
        zoom.set_title("Boundary detail", pad=2, color=MUTED)
        for spine in zoom.spines.values():
            spine.set_visible(True)
    handles = [Patch(fc=SAFE, label="LWM safe")]
    for mask, label, mark, face, edge in (
        (~check, "Oracle safe", "o", "white", INK),
        (check, "Oracle crossed", "^", INK, "white"),
    ):
        markers = ax.scatter(
            s["oracle_duration_s"][mask] * 1000,
            s["oracle_q"][mask] / 1000,
            label=label,
            s=12 if zoom else 33,
            marker=mark,
            fc=face,
            ec=edge,
            lw=0.9,
        )
        if zoom:
            markers = zoom.scatter(
                s["oracle_duration_s"][mask] * 1000,
                s["oracle_q"][mask] / 1000,
                label=label,
                s=34,
                marker=mark,
                fc=face,
                ec=edge,
                lw=0.9,
            )
        handles.append(markers)
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.71, 0.255),
        bbox_transform=fig.transFigure,
    )
    if crossed.any():
        bar = fig.colorbar(
            mesh, cax=fig.add_axes([0.741, 0.393, 0.207, 0.012]), orientation="horizontal"
        )
        bar.ax.set_title(r"$t_\lambda$ (ms)", pad=4)
        bar.set_ticks(np.linspace(low, onset[crossed].max(), 3))
        bar.ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))


def inversion(fig, inv):
    row(
        fig,
        0.198,
        "(d)   Hidden heat flux and sensor fit",
        f"FD / adjoint time    {inv['speedup']:.2f}×",
    )
    ex = inv["example"]
    a, b = pair(fig, 0.059, 0.098)
    a.plot(ex["x_mm"], ex["true_kw_m2"], color=INK, lw=2.3, label="True")
    b.scatter(ex["time_ms"], ex["observed_mk"], color=INK, s=7, label="Noisy")
    for name, label, style, color in (("adjoint", "Adjoint", "--", TEAL), ("fd", "FD", ":", RUST)):
        a.plot(ex["x_mm"], ex[name + "_kw_m2"], style, color=color, lw=1.7, label=label)
        b.plot(ex["time_ms"], ex[name + "_mk"], style, color=color, lw=1.7, label=label)
    a.set(xlabel="Position along wall (mm)", ylabel="Flux (kW/m²)")
    b.set(xlabel="Time (ms)", ylabel=r"Sensor $\Delta T$ (mK)")
    key(a)
    key(b)


@mpl.rc_context(STYLE)
def summary(report, s, out):
    fig = plt.figure(figsize=(17.78 / 2.54, 9.75))
    properties_and_wave(fig, s)
    quench(fig, s)
    phase_map(fig, s)
    inversion(fig, report["inverse"])
    if report["fast_cpu"]:
        fig.text(0.5, 0.973, "CPU smoke", ha="center", color=RUST)
    caption = (
        "Wall heating across the lambda transition in liquid helium. "
        "(a) Saturated liquid properties and second-sound profiles relative to the bath. "
        "The dotted vertical line marks the lambda point. "
        "(b) Temperature and superfluid fraction in the first cell above the heater peak. "
        "The dashed curve gives the fraction of wall heating carried by counterflow. "
        "(c) First crossing times on the latent grid. Gray cells stayed below the transition. "
        "Circles and triangles mark safe and quenched fine-grid oracle runs, respectively. "
        "(d) One hidden heater and its strongest remote sensor trace. Teal dashes denote "
        "adjoint fits and orange dots denote finite-difference oracle fits. "
        "The time ratio covers the batch of single-heater inversions."
    )
    fig.savefig(out, dpi=600, metadata={"Description": caption})
    plt.close(fig)


def movie_fields(u, q):
    """Collocate face velocities, including the prescribed lower-wall trace.

    A bare velocity difference is not a counterflow flux in the normal
    phase. Plot rho_s s T |v_n - v_s| in kW/m², zero where f_s vanishes.
    """
    temp = torch.from_numpy(u[:, 4])
    p = properties(temp)
    trace = wall_partition(temp[..., 0], torch.from_numpy(q))
    wx, wy = u[:, 0] - u[:, 2], u[:, 1] - u[:, 3]
    lower = (trace.vn - trace.vs).numpy()[..., None]
    wx = (wx + np.roll(wx, 1, axis=1)) / 2
    wy = (wy + np.concatenate((lower, wy[..., :-1]), axis=-1)) / 2
    flux = (p.rho_s * p.s * temp).numpy() * np.hypot(wx, wy) / 1000
    return temp.numpy(), p.f_s.numpy(), flux


@mpl.rc_context(
    {
        **STYLE,
        "figure.facecolor": "#0f2036",
        "axes.facecolor": "#0f2036",
        "text.color": "#f0f7ff",
        "axes.labelcolor": "#cbdbea",
        "axes.edgecolor": "#657791",
        "xtick.color": "#cbdbea",
        "ytick.color": "#cbdbea",
        "grid.color": "#354963",
    }
)
def movie(s, out):
    """Fixed scales and physical mesh faces throughout the near-wall zoom."""
    x, faces = s["movie_x"] * 1000, s["movie_faces"] * 1000
    edges = np.linspace(0, x[-1] + x[0], len(x) + 1)
    times, q = s["movie_time_s"] * 1000, s["movie_q"]
    fields = movie_fields(s["movie_u"], q)
    temp, fraction, flux = fields
    centre = q.max(0).argmax()
    fig = plt.figure(figsize=(14, 7.45), dpi=100)
    event = "quench" if temp.max() >= T_LAMBDA else "heating"
    fig.text(0.044, 0.915, f"Local {event} in liquid ⁴He", weight="bold", fontsize=21)
    fig.text(
        0.044,
        0.863,
        f"{len(x)}² oracle    /    2.08 K bath    /    Heated wall at y = 0    /    "
        f"Traces at x = {x[centre]:.2f} mm in the first cell above the wall",
        fontsize=12,
        color="#cbdbea",
    )
    clock = fig.text(0.958, 0.915, "", ha="right", fontsize=16, weight="bold")
    drive = fig.text(0.958, 0.863, "", ha="right", fontsize=12, color="#cbdbea")
    labels = ("Helium temperature (K)", "Superfluid fraction", "Counterflow heat flux (kW/m²)")
    accents = ("#ffa375", "#62ebc0", "#ffd66c")
    cmaps = ("inferno", "viridis", "cividis")
    # The split linear temperature scale resolves pre-quench waves as well
    # as the rapid rise in normal liquid. Mark the transition on the bar.
    bounds = (min(T_LAMBDA - 0.01, temp.min()), max(T_LAMBDA + 0.01, temp.max()))
    norms = (
        mpl.colors.TwoSlopeNorm(T_LAMBDA, *bounds),
        mpl.colors.Normalize(0, max(fraction.max(), 1e-5)),
        mpl.colors.Normalize(0, max(flux.max(), 1e-5)),
    )
    meshes, markers, dots = [], [], []
    for i, field in enumerate(fields):
        left = 0.055 + 0.323 * i
        ax = fig.add_axes([left, 0.524, 0.268, 0.255])
        ax.grid(False)
        ax.set_ylim(0, faces[-1] / 5)
        ax.set_xlabel("x (mm)", labelpad=2)
        ax.set_ylabel("y (mm)" if not i else "")
        mesh = ax.pcolormesh(edges, faces, field[0].T, cmap=cmaps[i], norm=norms[i])
        meshes.append(mesh)
        ax.set_title(labels[i], loc="left", fontsize=13, weight="bold", pad=10)
        bar = fig.colorbar(
            mesh, cax=fig.add_axes([left, 0.409, 0.268, 0.017]), orientation="horizontal"
        )
        if not i:
            bar.set_ticks([bounds[0], T_LAMBDA, bounds[1]])
            bar.set_ticklabels([f"{bounds[0]:.3f}", r"$T_\lambda$ = 2.1768", f"{bounds[1]:.3f}"])
        else:
            bar.set_ticks(np.linspace(0, norms[i].vmax, 5))
            bar.ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.3g"))
        trend = fig.add_axes([left, 0.084, 0.268, 0.197])
        history = field[:, centre, 0]
        trend.plot(times, history, color=accents[i], lw=2)
        trend.set(xlim=(times[0], times[-1]), xlabel="Time (ms)")
        trend.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        trend.set_title(labels[i], loc="left", color=accents[i], fontsize=11, pad=9)
        if not i:
            trend.axhline(T_LAMBDA, ls=":", lw=1.3, color="#e9f1fb")
        markers.append(trend.axvline(times[0], color="white", lw=1))
        dots.append(trend.plot([], [], "o", color=accents[i], mec="white", ms=6)[0])

    # One palette keeps axes, labels and colour bars stationary between frames.
    ramps = [plt.get_cmap(name)(np.linspace(0, 1, 68))[:, :3] for name in cmaps]
    ramps.append(np.linspace(mpl.colors.to_rgb("#0f2036"), np.ones(3), 46))
    ramps.append([mpl.colors.to_rgb(c) for c in (*accents, "#354963", "#cbdbea", "#657791")])
    palette = Image.new("P", (1, 1))
    palette.putpalette(np.rint(np.vstack(ramps) * 255).astype("uint8").tobytes())
    frames = []
    for j, t in enumerate(times):
        for mesh, field, marker, dot in zip(meshes, fields, markers, dots):
            mesh.set_array(field[j].T.ravel())
            marker.set_xdata([t, t])
            dot.set_data([t], [field[j, centre, 0]])
        clock.set_text(f"{t:.3f} ms")
        drive.set_text(f"Peak wall flux   {q[j].max() / 1000:.1f} kW/m²")
        fig.canvas.draw()
        frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        frames.append(frame.quantize(palette=palette, dither=0))
    intervals = np.maximum(30, np.rint(6500 * np.diff(times) / np.ptp(times))).astype(int)
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=[*intervals.tolist(), 900],
        loop=0,
        optimize=False,
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-cpu", action="store_true", help="Render the CPU smoke-test run")
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = ROOT / ".scratch" / "he2_cross_cpu" if args.fast_cpu else ROOT
    src, dst = root / "benchmarks", root / "outputs"
    report = json.loads((src / "he2_cross_lambda_benchmark.json").read_text(encoding="utf-8"))
    if bool(report["fast_cpu"]) != args.fast_cpu:
        raise ValueError("Benchmark and rendering mode disagree")
    dst.mkdir(parents=True, exist_ok=True)
    with np.load(src / "he2_cross_lambda_snapshots.npz", allow_pickle=False) as s:
        summary(report, s, dst / "he2_cross_lambda_summary.png")
        movie(s, dst / "he2_cross_lambda_quench.gif")


if __name__ == "__main__":
    main()
