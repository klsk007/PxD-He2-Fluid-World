"""Plot the archived counterflow sweep, conservation tests and Oracle slices.

Use --fast-cpu with the isolated smoke-test outputs. The movie uses only the
recorded time points and one fixed scale per field across the entire run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from PIL import Image

mpl.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAME = "he2_counterflow_3d"
INK, SUB, RULE = "#132d45", "#465d70", "#d3dfe6"
TEAL = "#007e76"
MODELS = {
    "oracle": ("Two-way Oracle", "#254d93", "-", "o"),
    "lwm": ("Two-way LWM", TEAL, "--", "^"),
    "static": ("One-way static", "#c66310", ":", "s"),
    "baseline": ("Unconstrained", "#995282", "-.", None),
}
STYLE = {
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 11,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": RULE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": True,
    "grid.color": "#e0e8ed",
    "grid.linewidth": 0.7,
    "xtick.color": SUB,
    "ytick.color": SUB,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.frameon": False,
}


def text(fig, x, y, s, size=11, color=INK, bold=False, ha="left"):
    return fig.text(
        x, y, s, fontsize=size, color=color, weight="bold" if bold else "normal", ha=ha, va="center"
    )


def rule(fig, a, b, y):
    fig.add_artist(Line2D((a, b), (y, y), color=RULE, lw=1))


def heading(fig, x, y, letter, title, note):
    text(fig, x, y, letter, 15, TEAL, True)
    text(fig, x + 0.028, y, title, 14, bold=True)
    text(fig, x + 0.447, y, note, 10.5, SUB, ha="right")


def style(model):
    label, color, ls, marker = MODELS[model]
    return dict(label=label, color=color, ls=ls, lw=2, ms=5, marker=marker, mfc="white", mew=1.3)


def sweep(report):
    rows = [r for r in report["sweep"] if np.isclose(r["T"], 1.85)]
    return {
        name: sorted((r for r in rows if r["model"] == name), key=lambda r: r["v"])
        for name in ("oracle", "lwm", "static")
    }


def transition(fig, curves):
    heading(
        fig, 0.03, 0.867, "(a)", "Laminar, T1 and T2 diagnostics", "1.85 K    /    Late-time means"
    )
    for i, (key, title) in enumerate(
        (("Ls", r"Vortex line density $L_s$"), ("Omega", r"Normal enstrophy $\Omega_n$"))
    ):
        ax = fig.add_axes([0.061 + 0.233 * i, 0.565, 0.183, 0.234])
        peak = max(r[key] for rows in curves.values() for r in rows)
        exponent = int(np.floor(np.log10(peak))) if peak > 0 else 0
        if exponent:
            title += rf"  ($10^{{{exponent}}}$)"
        ax.set_title(title, loc="left", fontsize=11.5, pad=9)
        for model, rows in curves.items():
            ax.plot([r["v"] for r in rows], [r[key] / 10**exponent for r in rows], **style(model))
        ax.set_xlabel(r"Mean counterflow $v_{ns}/c_s$")
        ax.set_ylim(bottom=-0.04 * ax.get_ylim()[1])
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5))


def power_law(ax, wavenumber, energy):
    """Place a slope guide above the curves in data coordinates, without fitting."""
    k = np.geomspace(min(wavenumber), max(wavenumber), 10)
    intercept = max(np.asarray(energy) * np.asarray(wavenumber) ** (5 / 3))
    ref = 3.0 * intercept * k[2:7] ** (-5 / 3)
    ax.plot(k[2:7], ref, lw=1.4, color=SUB, ls=(0, (5, 3)))
    ax.annotate(
        r"$k^{-5/3}$ guide",
        (k[6], ref[-1]),
        (4, 1),
        textcoords="offset points",
        color=SUB,
        fontsize=10,
    )


def spectra(fig, curves):
    velocity = curves["oracle"][-1]["v"]
    heading(
        fig,
        0.524,
        0.867,
        "(b)",
        "3D kinetic energy spectra",
        rf"1.85 K    /    $v_{{ns}}/c_s = {velocity:g}$",
    )
    for i, (key, title) in enumerate(
        (("Es", r"Superfluid $E_s(k)$"), ("En_k", r"Normal fluid $E_n(k)$"))
    ):
        ax = fig.add_axes([0.559 + i * 0.229, 0.565, 0.183, 0.234])
        ax.set_title(title, loc="left", fontsize=11.5, pad=9)
        ax.set_xlabel(r"Wavenumber $k\,\xi$")
        wave, energy = [], []
        for model, rows in curves.items():
            k, e = np.asarray(rows[-1]["k"]), np.asarray(rows[-1][key])
            # Exclude k=0 and roundoff-only shells on de-aliased grids.
            valid = (k > 0) & (e > np.max(e) * 1e-14)
            if not valid.any():
                continue
            wave.extend(k[valid])
            energy.extend(e[valid])
            ax.loglog(k[valid], e[valid], **{**style(model), "ms": 3.6, "lw": 1.6})
        if wave:
            power_law(ax, wave, energy)
        ax.xaxis.set_major_locator(mpl.ticker.LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
        ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.yaxis.set_major_locator(mpl.ticker.LogLocator(numticks=6))
        if i and not np.any(curves["static"][-1][key]):
            ax.set_title("Static = 0", loc="right", fontsize=10, pad=9, color=MODELS["static"][1])


def locking(fig, report):
    holdout = report["holdout"]
    state = holdout["oracle"]
    note = rf"{state['T']:.2f} K    /    $v_{{ns}}/c_s = {state['v']:g}$"
    heading(fig, 0.03, 0.462, "(c)", "Vortex locking on held-out data", note)
    ax = fig.add_axes([0.074, 0.307, 0.403, 0.118])
    for model, row in holdout.items():
        ax.plot(row["time"], row["lock"], markevery=max(1, len(row["time"]) // 10), **style(model))
    ax.set(xlabel=r"Time $t\,c_s/\xi$", ylabel=r"$\mathcal{C}_{\rm lock}$")
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    ax.margins(x=0.013, y=0.12)
    steps = report["conservation_steps"]
    text(fig, 0.03, 0.232, f"Undriven decay over {steps} macro-steps", 11, bold=True)
    hardware = "CPU" if report["fast_cpu"] else "GPU"
    text(fig, 0.477, 0.232, f"{hardware} speedup vs Oracle", 10, SUB, ha="right")
    x = [0.21, 0.288, 0.357, 0.413, 0.477]
    headers = [
        r"$|\Delta N|/N_0$",
        r"$\|\nabla \cdot v_n\|_\infty$",
        r"$\|\Delta P\|_\infty$",
        "Single",
        f"Batch {report['batch_size']}",
    ]
    text(fig, 0.03, 0.197, "Model", 10, SUB)
    for pos, label in zip(x, headers):
        text(fig, pos, 0.197, label, 10.5, SUB, ha="right")
    rule(fig, 0.03, 0.477, 0.18)
    for i, name in enumerate(("oracle", "lwm", "baseline")):
        row = report["conservation"][name]
        y = 0.158 - 0.038 * i
        text(fig, 0.03, y, MODELS[name][0], 10.5, MODELS[name][1], True)
        values = [f"{row[k]:.2e}" for k in ("norm", "div", "momentum")]
        values += [f"{report['speed'][name][k]:.2f}×" for k in ("single", "batch")]
        for pos, value in zip(x, values):
            text(fig, pos, y, value, 10.5, ha="right")
    text(
        fig, 0.03, 0.04, "Errors are maxima over time. Speedups cover equal physical time.", 10, SUB
    )


MAPS = (
    ("density", r"Density  $|\psi|^2$", "viridis"),
    ("pseudo", r"Pseudo-vorticity  $|\omega_s|$", "magma"),
    ("normal", r"Normal vorticity  $|\omega_n|$", "inferno"),
)


def planes(fig, data, frame, *, movie=False):
    images = []
    light = "#eff7fa" if movie else INK
    for i, (field, title, ramp) in enumerate(MAPS):
        values = data[field]
        maximum = max(values.max(), 1e-15)
        # Use all values, without percentile clipping. Tick labels refer to raw units.
        norm = mpl.colors.PowerNorm(1 if i == 0 else 0.5, vmin=0, vmax=maximum)
        left, bottom, side = (
            (0.035 + 0.321 * i, 0.326, 0.288) if movie else (0.524 + 0.154 * i, 0.155, 0.139)
        )
        height = side * fig.get_figwidth() / fig.get_figheight()
        ax = fig.add_axes([left, bottom, side, height])
        ax.set_axis_off()
        ax.set_title(title, color=light, fontsize=13 if movie else 11, pad=10)
        image = ax.imshow(
            values[frame].T, origin="lower", interpolation="nearest", norm=norm, cmap=ramp
        )
        gap = 0.036 if movie else 0.027
        cax = fig.add_axes([left + 0.009, bottom - gap, side - 0.018, 0.011])
        ticks = norm.inverse(np.linspace(0, 1, 4))
        bar = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=ticks)
        bar.ax.minorticks_off()
        bar.ax.tick_params(labelsize=11 if movie else 9.5)
        bar.ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2g"))
        images.append(image)
    return images


def snapshot(fig, report, data, curves):
    frame = np.argmax(data["Omega"])
    velocity = curves["oracle"][-1]["v"]
    note = rf"1.85 K    /    $v_{{ns}}/c_s = {velocity:g}$"
    heading(fig, 0.524, 0.462, "(d)", "Two-way Oracle at high drive", note)
    detail = rf"Peak sampled $\Omega_n$ at $t = {data['time'][frame]:.3g}$"
    text(fig, 0.524, 0.419, detail, 10.5, SUB)
    text(
        fig,
        0.971,
        0.419,
        rf"3D $\mathcal{{C}}_{{\rm lock}} = {data['lock'][frame]:.3f}$",
        ha="right",
    )
    planes(fig, data, frame)
    caption = (
        rf"$xy$ mid-plane, side {report['L']:g} ξ    /    Square-root scales for both vorticities"
    )
    text(fig, 0.524, 0.04, caption, 10, SUB)


@mpl.rc_context(STYLE)
def summary(report, data, path):
    curves = sweep(report)
    fig = plt.figure(figsize=(16, 11))
    text(fig, 0.03, 0.959, "3D thermal counterflow in He II", 21, bold=True)
    device = "CPU smoke test" if report["fast_cpu"] else report["device"]
    cells = f"{report['fine_n']}³ → {report['latent_n']}³"
    text(fig, 0.03, 0.923, f"Periodic GPE–Navier–Stokes    /    {cells}    /    {device}", 11, SUB)
    handles = [Line2D([], [], **style(m)) for m in MODELS]
    fig.legend(
        handles=handles,
        ncol=4,
        loc="center right",
        bbox_to_anchor=(0.98, 0.94),
        handlelength=3,
        columnspacing=1.7,
    )
    for y in (0.9, 0.503):
        rule(fig, 0.03, 0.971, y)
    transition(fig, curves)
    spectra(fig, curves)
    locking(fig, report)
    snapshot(fig, report, data, curves)
    fig.savefig(path, dpi=300)
    plt.close(fig)


NIGHT, FAINT, LIGHT = "#091b2a", "#b9cedb", "#eff7fa"
GOLD, CYAN = "#ffc374", "#6bdece"


def palette():
    """Use the same palette on all frames to avoid quantization flicker."""
    ramps = [plt.get_cmap(c)(np.linspace(0, 1, 71))[:, :3] for _, _, c in MAPS]
    for c, n in ((LIGHT, 25), (GOLD, 9), (CYAN, 9)):
        ramps.append(np.linspace(mpl.colors.to_rgb(NIGHT), mpl.colors.to_rgb(c), n))
    table = Image.new("P", (1, 1))
    table.putpalette(np.rint(255 * np.vstack(ramps)).astype("uint8").tobytes())
    return table


@mpl.rc_context(
    {
        **STYLE,
        "figure.facecolor": NIGHT,
        "axes.facecolor": NIGHT,
        "axes.edgecolor": "#647d8d",
        "grid.color": "#294354",
        "xtick.color": FAINT,
        "ytick.color": FAINT,
    }
)
def movie(report, data, path):
    fig = plt.figure(figsize=(14, 8.6), dpi=100)
    velocity = sweep(report)["oracle"][-1]["v"]
    title = "3D thermal counterflow    /    Two-way Oracle"
    if report["fast_cpu"]:
        title += "    /    CPU smoke test"
    text(fig, 0.035, 0.948, title, 20, LIGHT, True)
    clock = text(fig, 0.965, 0.948, "", 17, LIGHT, True, "right")
    info = rf"1.85 K     /     $v_{{ns}}/c_s = {velocity:g}$     /     {report['fine_n']}³"
    info += rf"     /     $xy$ mid-plane, side {report['L']:g} ξ"
    text(fig, 0.035, 0.894, info, 12.5, FAINT)
    text(
        fig, 0.965, 0.894, "Fixed scales    /    Square root for vorticities", 12, FAINT, ha="right"
    )
    images = planes(fig, data, 0, movie=True)
    times = data["time"]
    traces = []
    for i, (key, title, color) in enumerate(
        (
            ("Omega", r"3D enstrophy  $\Omega_n$", GOLD),
            ("lock", r"3D locking  $\mathcal{C}_{\rm lock}$", CYAN),
        )
    ):
        left = 0.084 + 0.484 * i
        ax = fig.add_axes([left, 0.058, 0.395, 0.114])
        values = data[key]
        ax.plot(times, values, lw=1.6, color="#576f80")
        ax.set_xlim(times[0], times[-1])
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2g"))
        text(fig, left, 0.204, title, 12, color, True)
        text(fig, left + 0.395, 0.204, r"Time $t\,c_s/\xi$", 11, FAINT, ha="right")
        value = text(fig, left + 0.243, 0.204, "", 12, LIGHT, True, "right")
        (line,) = ax.plot([], [], color=color, lw=2.2)
        (point,) = ax.plot([], [], "o", color=color, ms=7, mec=LIGHT, clip_on=False)
        traces.append((line, point, value, values))

    frames, table = [], palette()
    for i, t in enumerate(times):
        clock.set_text(rf"$t = {t:.3f}\,\xi/c_s$")
        for image, (key, _, _) in zip(images, MAPS):
            image.set_data(data[key][i].T)
        for line, point, value, values in traces:
            line.set_data(times[: i + 1], values[: i + 1])
            point.set_data([t], [values[i]])
            value.set_text(f"{values[i]:.3g}")
        fig.canvas.draw()
        frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        frames.append(frame.quantize(palette=table, dither=0))
    intervals = np.maximum(30, np.rint(7500 * np.diff(times) / np.ptp(times))).astype(int)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=[*intervals.tolist(), 900],
        loop=0,
        optimize=False,
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-cpu", action="store_true")
    args = parser.parse_args()
    base = ROOT / ".scratch/counterflow_cpu" if args.fast_cpu else ROOT
    src, dst = base / "benchmarks", base / "outputs"
    report = json.loads((src / f"{NAME}_benchmark.json").read_text(encoding="utf-8"))
    if report["fast_cpu"] != args.fast_cpu:
        raise ValueError("Benchmark and rendering modes disagree")
    with np.load(src / f"{NAME}_snapshots.npz", allow_pickle=False) as snapshots:
        data = dict(snapshots)
    dst.mkdir(parents=True, exist_ok=True)
    summary(report, data, dst / f"{NAME}_summary.png")
    movie(report, data, dst / f"{NAME}_t2.gif")


if __name__ == "__main__":
    main()
