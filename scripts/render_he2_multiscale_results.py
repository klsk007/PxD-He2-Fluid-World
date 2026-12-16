"""Render the Milestone 3 figure and animation from saved benchmark data.

Run python scripts/render_he2_multiscale_results.py [--fast-cpu]. The GIF
aligns the progress of two separate simulations, each on its own clock.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from PIL import Image

mpl.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORT = "he2_multiscale_benchmark.json"
SNAPS = "he2_multiscale_snapshots.npz"
T_LAMBDA = 2.1768
INK, MUTED, SAFE = "#112a46", "#415a72", "#dfe7ef"
BLUE, TEAL, RUST = "#3855ab", "#007d75", "#bc441b"
LABELS = ("Vinen / GM", r"$\xi_w=0$", r"$\xi_w=0.5$", r"$\xi_w=1$")
COLORS = (INK, BLUE, TEAL, RUST)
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
    "axes.edgecolor": "#b8c8d5",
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
    "legend.columnspacing": 1.2,
    "legend.handlelength": 1.65,
    "legend.handletextpad": 0.45,
}


def heading(fig, y, title, note):
    fig.text(0.017, y, title, weight="bold", va="center")
    fig.text(0.983, y, note, color=MUTED, ha="right", va="center")


def key(fig, y, handles):
    fig.legend(
        handles=handles,
        ncol=len(handles),
        loc="center",
        bbox_to_anchor=(0.54, y),
        borderaxespad=0,
    )


def pair(fig, y):
    axes = [fig.add_axes([x, y, 0.363, 0.128]) for x in (0.109, 0.613)]
    for ax in axes:
        ax.margins(x=0.035, y=0.09)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
    return axes


def scaled(values, units):
    """Keep the multiplier in the axis label instead of a floating offset."""
    peak = np.nanmax(np.abs(values))
    exponent = int(np.floor(np.log10(peak))) if peak > 0 else 0
    if -1 <= exponent <= 1:
        return values, units
    return values / 10.0**exponent, rf"$10^{{{exponent}}}$ {units}"


def microscopic(fig, data):
    heading(fig, 0.976, "(a)   OTGPE + SPGPE", "Driven trajectories    •    nucleation onset")
    left, right = pair(fig, 0.795)
    windows = [r for r in data["rows"] if r["phase"] == "drive"]
    # Time weights also account for a shorter final measurement window.
    speed = np.unique([r["v"] for r in windows])
    drag = []
    for xi in (0.0, 0.5, 1.0):
        row = []
        for v in speed:
            subset = [r for r in windows if r["v"] == v and r["xi"] == xi]
            row.append(
                np.average([r["drag"] for r in subset], weights=[r["dt_ps"] for r in subset])
                if subset
                else np.nan
            )
        drag.append(row)
    drag, units = scaled(np.array(drag), "N/m³")
    for i, line in enumerate(drag, start=1):
        left.plot(
            speed, line, color=COLORS[i], lw=1.5, marker="o", ms=3, mfc="white", label=LABELS[i]
        )
    left.set(xlabel="Drift speed (m/s)", ylabel=f"Drag ({units})")
    records = data["onset"]
    xi = np.unique([r["xi"] for r in records])
    fitted = [np.mean([r["vc_fit"] for r in records if r["xi"] == x]) for x in xi]
    right.plot(xi, fitted, color=INK, lw=1.5, label="Mean fit")
    for censored, marker, label in ((False, "o", "Onset"), (True, "^", "No onset")):
        points = [r for r in records if (r["vc"] is None) == censored]
        if points:
            right.scatter(
                [r["xi"] for r in points],
                [speed.max() if censored else r["vc"] for r in points],
                marker=marker,
                s=26,
                edgecolors=INK,
                facecolors=INK if censored else "white",
                label=label,
                zorder=3,
            )
    right.set(xlabel=r"Roughness $\xi_w$", ylabel=r"$v_c$ (m/s)", xticks=xi)
    right.set_xlim(-0.06, 1.06)
    key(fig, 0.947, [*left.lines, *right.lines, *right.collections])


def heldout(fig, data):
    rows = [r for r in data["rows"] if r["heldout"]]
    heading(fig, 0.735, "(b)   Held-out trajectories", f"{len(rows):,} windows")
    axes = pair(fig, 0.554)
    for ax, field, label, units in zip(
        axes, ("drag", "dL"), ("drag", r"$\dot{L}$"), ("N/m³", "m⁻² s⁻¹")
    ):
        a = np.array([[r[field + suffix] for r in rows] for suffix in ("", "_emp", "_pred")])
        (truth, emp, pred), units = scaled(a, units)
        ax.plot([truth.min(), truth.max()], [truth.min(), truth.max()], "--", lw=1.2, color=INK)
        for y, color, marker in ((emp, RUST, "x"), (pred, TEAL, "o")):
            ax.scatter(truth, y, s=12, alpha=0.55, color=color, marker=marker, linewidth=0.8)
        ax.set(xlabel=f"Quantum {label} ({units})", ylabel=f"Model {label} ({units})")
    key(
        fig,
        0.706,
        [
            Line2D([], [], color=INK, lw=1.2, ls="--", label="Equality"),
            Line2D([], [], color=RUST, ls="none", marker="x", label="Vinen / GM"),
            Line2D([], [], color=TEAL, ls="none", marker="o", ms=5, label="MicroMacroClosure"),
        ],
    )


def traces(fig, series):
    traces = [s["trace"] for s in series]
    heading(
        fig, 0.494, "(c)   First wall layer", f"{traces[0]['q']:g} kW/m² peak    •    2.08 K bath"
    )
    left, right = pair(fig, 0.313)
    lines, units = scaled(np.array([s["wall_L"] for s in traces]), "m⁻²")
    for i, (trace, line, ls) in enumerate(zip(traces, lines, ("-", "-", "--", ":"))):
        kwargs = dict(color=COLORS[i], lw=2.2 if not i else 1.6, ls=ls, label=LABELS[i])
        left.plot(trace["time_ms"], line, **kwargs)
        right.plot(trace["time_ms"], trace["wall_K"], **kwargs)
    level = right.axhline(T_LAMBDA, ls="-.", color=MUTED, lw=1.1, label=r"$T_\lambda$")
    left.set(xlabel="Time (ms)", ylabel=f"Line density ({units})")
    right.set(xlabel="Time (ms)", ylabel="Temperature (K)")
    key(fig, 0.465, [*left.lines, level])


def phase(fig, series):
    heading(fig, 0.253, r"(d)   First $\lambda$ crossing", "32² LWM    •    64² oracle checks")
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(SAFE)
    onsets = []
    for s in series:
        # A rectangular pulse follows the same trajectory until switch-off.
        # Only show an onset if that duration was long enough to reach it.
        t = np.asarray(s["onset_ms"], float)[:, None]
        onsets.append(np.where(t <= np.asarray(s["ms"]), t, np.nan))
    hits = np.concatenate([a[np.isfinite(a)] for a in onsets])
    if hits.size:
        low = np.floor(hits.min() * 10) / 10
        high = max(low + 0.1, np.ceil(hits.max() * 10) / 10)
    else:
        low, high = 0, max(series[0]["ms"])
    for i, (s, onset) in enumerate(zip(series, onsets)):
        ax = fig.add_axes([0.108 + i * 0.224, 0.099, 0.193, 0.1])
        ax.grid(False)
        mesh = ax.pcolormesh(
            s["ms"], s["q"], onset, shading="nearest", cmap=cmap, vmin=low, vmax=high
        )
        # Adjacent checks can be only 0.25 kW/m² apart. Anchor each
        # triangle's tip at the exact test point and extend the two bodies
        # away from the bracket. Only the fill encodes the oracle outcome.
        for ms in sorted({r["ms"] for r in s["oracle"]}):
            checks = sorted((r for r in s["oracle"] if r["ms"] == ms), key=lambda r: r["q"])
            for j, r in enumerate(checks):
                hit = r["onset_ms"] is not None
                d = 1 if j and r["q"] - checks[j - 1]["q"] < 4 else -1
                ax.scatter(
                    ms,
                    r["q"],
                    s=100,
                    marker=np.array([[0, 0], [-0.6, d], [0.6, d], [0, 0]]),
                    ec="white" if hit else INK,
                    fc=INK if hit else "white",
                    lw=0.7,
                    clip_on=False,
                )
        ax.set_title(LABELS[i], color=COLORS[i], pad=5)
        ax.set(xticks=[0.8, 2, 3.2], yticks=[35, 45, 55, 65])
        ax.get_xticklabels()[0].set_ha("left")
        ax.get_xticklabels()[-1].set_ha("right")
        ax.set_xlim(max(0.65, ax.get_xlim()[0]), min(3.35, ax.get_xlim()[1]))
        ax.set_ylim(max(34, ax.get_ylim()[0]), min(66, ax.get_ylim()[1]))
        if not i:
            ax.set_ylabel("Peak flux (kW/m²)")
        else:
            ax.tick_params(left=False, labelleft=False)
    fig.text(0.54, 0.052, "Pulse duration (ms)", ha="center", va="center")
    fig.text(0.02, 0.025, r"$t_\lambda$ (ms)", va="center")
    cb = fig.colorbar(mesh, cax=fig.add_axes([0.13, 0.028, 0.255, 0.012]), orientation="horizontal")
    cb.set_ticks(np.linspace(low, high, 3))
    cb.ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))
    fig.legend(
        handles=[
            Patch(fc=SAFE, label="No crossing"),
            Line2D([], [], ls="", marker="^", mfc="white", mec=INK, label="Oracle below"),
            Line2D([], [], ls="", marker="^", color=INK, label="Oracle hit"),
        ],
        loc="center right",
        bbox_to_anchor=(1.0, 0.024),
        ncol=3,
        handlelength=1,
        columnspacing=0.65,
    )


@mpl.rc_context(STYLE)
def summary(report, out):
    fig = plt.figure(figsize=(17.78 / 2.54, 10.25))
    by_xi = {s["xi"]: s for s in report["sweep"]["series"]}
    series = [by_xi[xi] for xi in (None, 0.0, 0.5, 1.0)]
    microscopic(fig, report["micro"])
    heldout(fig, report["micro"])
    traces(fig, series)
    phase(fig, series)
    if report["fast_cpu"]:
        fig.text(0.455, 0.735, "CPU smoke", color=RUST, va="center")
    caption = (
        "Wall roughness, quantum dissipation and the lambda transition in liquid helium. "
        "(a) Time-weighted dissipative drag across driven windows at all sampled "
        "temperatures. Signed negative exchanges are clipped to zero. "
        "Circles at right mark observed critical speeds, triangles mark no detected "
        "onset up to the maximum sampled speed. The line averages fitted thresholds "
        "over temperature. (b) Each held-out time window compares measured drag and "
        "vortex production or decay with the similarity-scaled Vinen / GM reference "
        "(orange crosses) and learned closure (teal dots). Dashed lines show equality. "
        "(c) Maximum vortex density and helium temperature along the first wall "
        "layer. The horizontal line marks "
        "2.1768 K. (d) Simulated time to first crossing during the applied pulse. "
        "Gray denotes no crossing. Triangle tips mark the fine-grid checks. "
        "Open triangles remained below the transition and filled triangles reached it."
    )
    fig.savefig(out, dpi=600, metadata={"Description": caption, "Source": REPORT + ", " + SNAPS})
    plt.close(fig)


NAVY, WHITE, LIGHT, AQUA, GOLD = "#0c2035", "#f0f7ff", "#c2d7ed", "#60e4cc", "#ffc474"
DENSITY = mpl.colors.LinearSegmentedColormap.from_list(
    "density", ["#ffe895", "#d4634d", "#1b3653", "#089d9c", "#b3ffe9"]
)


def palette():
    """Reserve the same colors for all frames, including axes and text."""
    ramps = [
        cmap(np.linspace(0, 1, 65))[:, :3] for cmap in (DENSITY, plt.cm.viridis, plt.cm.inferno)
    ]
    ramps.append(np.linspace(mpl.colors.to_rgb(NAVY), np.ones(3), 50))
    ramps.append([mpl.colors.to_rgb(c) for c in (WHITE, LIGHT, AQUA, GOLD, "#354963")])
    pal = Image.new("P", (1, 1))
    pal.putpalette(np.rint(np.vstack(ramps) * 255).astype("uint8").tobytes())
    return pal


def micro_view(fig, s):
    density = s["micro_density"]
    winding = s["micro_winding"]
    times, drift = s["micro_time_ps"], s["micro_v"]
    dx = 0.5
    size = density.shape[-1] * dx
    fig.text(0.04, 0.846, "Quantum fluid", fontsize=15, weight="bold")
    clock = fig.text(0.365, 0.846, "", fontsize=15, ha="right", color=AQUA, weight="bold")
    drive = fig.text(0.04, 0.804, "", color=LIGHT, fontsize=12)
    ax = fig.add_axes([0.065, 0.269, 0.29, 0.505])
    ax.grid(False)
    upper = max(density.max(), 1.1)
    field = ax.imshow(
        density[0].T,
        origin="lower",
        extent=(-dx / 2, size - dx / 2, -dx / 2, size - dx / 2),
        norm=mpl.colors.TwoSlopeNorm(1, 0, upper),
        cmap=DENSITY,
        interpolation="bilinear",
    )
    ax.set(xlabel="x (Å)", ylabel="y (Å)")
    pins = s["micro_pins"] if "micro_pins" in s else np.empty((0, 2))
    if pins.size:
        for color, width in ((NAVY, 2.4), (WHITE, 1)):
            ax.scatter(*(pins.T * dx), facecolors="none", edgecolors=color, s=70, lw=width)
    marks = []
    for sign in ("+", "_"):
        # Outline each signed winding for contrast against a depleted core.
        marks.append(
            [
                ax.scatter([], [], marker=sign, s=size_pt, lw=lw, c=c)
                for size_pt, lw, c in ((55, 3.6, NAVY), (45, 1.6, WHITE))
            ]
        )
    bar = fig.colorbar(
        field, cax=fig.add_axes([0.065, 0.142, 0.29, 0.016]), orientation="horizontal"
    )
    bar.set_ticks([0, 1, upper])
    bar.ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.3g"))
    bar.set_label("Condensate density relative to bulk", fontsize=12)
    legend = "○  Pinning site     + / −  Phase winding" if pins.size else "+ / −  Phase winding"
    fig.text(0.209, 0.027, legend, ha="center", color=LIGHT, fontsize=11)

    def update(i):
        field.set_data(density[i].T)
        for pair, sign in zip(marks, (1, -1)):
            xy = (np.argwhere(winding[i] * sign > 0) + 0.5) * dx
            for layer in pair:
                layer.set_offsets(xy)
        clock.set_text(f"{times[i]:.2f} ps")
        drive.set_text(
            f"{s['micro_T']:.2f} K    /    {drift[i]:g} m/s drift    /    "
            f"{abs(winding[i]).sum():.0f} vortices"
        )

    return update


def wall_view(fig, s):
    times = s["movie_time_s"] * 1000
    x, y = s["movie_x"] * 1000, s["movie_faces"] * 1000
    edges = np.linspace(0, x[0] + x[-1], len(x) + 1)
    fields = s["movie_u"][:, [5, 4]]
    lines, units = scaled(fields[:, 0], "m⁻²")
    temp = fields[:, 1]
    fig.text(0.423, 0.846, "Heated wall", fontsize=15, weight="bold")
    clock = fig.text(0.971, 0.846, "", fontsize=15, ha="right", color=GOLD, weight="bold")
    fig.text(
        0.423,
        0.804,
        f"{len(x)}² LWM    /    2.08 K bath    /    {s['movie_q'] / 1000:g} kW/m² peak    /    "
        r"$T_\lambda$ = 2.1768 K",
        color=LIGHT,
        fontsize=12,
    )
    bounds = (min(T_LAMBDA - 0.01, temp.min()), max(T_LAMBDA + 0.01, temp.max()))
    artists = []
    for i, data in enumerate((lines, temp)):
        left = 0.432 + i * 0.298
        accent = GOLD if i else AQUA
        ax = fig.add_axes([left, 0.56, 0.24, 0.214])
        ax.grid(False)
        norm = (
            mpl.colors.TwoSlopeNorm(T_LAMBDA, *bounds)
            if i
            else mpl.colors.Normalize(0, lines.max())
        )
        mesh = ax.pcolormesh(edges, y, data[0].T, cmap="inferno" if i else "viridis", norm=norm)
        ax.set(ylim=(0, y[-1] / 5), xlabel="x (mm)", ylabel="y (mm)")
        bar = fig.colorbar(
            mesh, cax=fig.add_axes([left, 0.46, 0.24, 0.016]), orientation="horizontal"
        )
        if i:
            bar.set_ticks([bounds[0], T_LAMBDA, bounds[1]])
            bar.set_ticklabels([f"{bounds[0]:.3f}", r"$T_\lambda$", f"{bounds[1]:.3f}"])
        else:
            bar.set_ticks(np.linspace(0, norm.vmax, 4))
            bar.ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2g"))
        label = "Temperature (K)" if i else f"Vortex density ({units})"
        bar.set_label(label, fontsize=12, color=accent, weight="bold")
        trend = fig.add_axes([left, 0.12, 0.24, 0.201])
        history = data[:, :, 0].max(axis=1)
        if i:
            trend.axhline(T_LAMBDA, ls="--", color=LIGHT, lw=1)
        trend.plot(times, history, color=accent, lw=2.1)
        trend.set(xlim=(times[0], times[-1]), xlabel="Time (ms)")
        trend.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        cursor = trend.axvline(times[0], color=WHITE, lw=1)
        point = trend.plot([], [], "o", ms=7, mec=WHITE, mfc=accent, clip_on=False)[0]
        artists.append((data, mesh, history, cursor, point))
    fig.text(
        0.70,
        0.027,
        "Traces show maxima along the first cell layer at the wall",
        ha="center",
        color=LIGHT,
        fontsize=11,
    )

    def update(i):
        clock.set_text(f"{times[i]:.3f} ms")
        for data, mesh, history, cursor, point in artists:
            mesh.set_array(data[i].T.ravel())
            cursor.set_xdata([times[i], times[i]])
            point.set_data([times[i]], [history[i]])

    return update


@mpl.rc_context(
    {
        **STYLE,
        "figure.facecolor": NAVY,
        "axes.facecolor": NAVY,
        "text.color": WHITE,
        "axes.labelcolor": LIGHT,
        "axes.edgecolor": "#657791",
        "xtick.color": LIGHT,
        "ytick.color": LIGHT,
        "grid.color": "#354963",
    }
)
def movie(s, out, fast):
    if s["micro_xi"] != s["movie_xi"]:
        raise ValueError("The micro and macro movies have different wall roughness")
    fig = plt.figure(figsize=(14, 7.9), dpi=100)
    fig.text(
        0.04, 0.932, "From quantum vortices to wall heating in ⁴He", fontsize=21, weight="bold"
    )
    fig.text(
        0.972,
        0.933,
        "CPU smoke test" if fast else "MicroMacroClosure",
        ha="right",
        fontsize=15,
        color=AQUA,
        weight="bold",
    )
    fig.text(
        0.04,
        0.894,
        "OTGPE + SPGPE    →    learned drag and nucleation    →    He2-Wall-LWM"
        rf"          /          Roughness $\xi_w={s['micro_xi']:g}$"
        "          /          Independent clocks",
        fontsize=12,
        color=LIGHT,
    )
    micro = micro_view(fig, s)
    macro = wall_view(fig, s)
    times = (s["micro_time_ps"], s["movie_time_s"])
    # Pick actual frames nearest to each fraction of elapsed time.
    n = max(map(len, times))
    indices = [np.abs(t[:, None] - np.linspace(t[0], t[-1], n)).argmin(axis=0) for t in times]
    pal = palette()

    def frames():
        for i, j in zip(*indices):
            micro(i)
            macro(j)
            fig.canvas.draw()
            frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
            yield frame.quantize(palette=pal, dither=0)

    images = frames()
    next(images).save(
        out,
        save_all=True,
        append_images=images,
        duration=[max(30, round(7000 / n))] * (n - 1) + [900],
        loop=0,
        optimize=False,
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fast-cpu", action="store_true", help="Render the isolated CPU smoke test"
    )
    fast = parser.parse_args().fast_cpu
    root = ROOT / ".scratch/he2_multiscale_cpu" if fast else ROOT
    src, dst = root / "benchmarks", root / "outputs"
    report = json.loads((src / REPORT).read_text(encoding="utf-8"))
    if bool(report["fast_cpu"]) != fast:
        raise ValueError("Benchmark and rendering mode disagree")
    if (
        hashlib.sha256((src / SNAPS).read_bytes()).hexdigest()
        != report["artifacts"][f"benchmarks/{SNAPS}"]
    ):
        raise ValueError("Snapshot checksum differs from the benchmark record")
    dst.mkdir(parents=True, exist_ok=True)
    summary(report, dst / "he2_multiscale_summary.png")
    with np.load(src / SNAPS, allow_pickle=False) as s:
        movie(s, dst / "he2_multiscale_bridge.gif", fast)


if __name__ == "__main__":
    main()
