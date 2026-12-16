"""Render saved He II fields and diagnostics with Matplotlib and Pillow."""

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

ROOT = Path(__file__).resolve().parents[1]
# The isolated renderer needs the property tables but no upstream models.
sys.path.insert(0, str(ROOT / "src" / "pxd_md_world" / "he2_wall_ht"))
from properties_he2 import (  # noqa: E402
    ANCHORS,
    DB_NORMAL_FRACTION,
    DB_SECOND_SOUND,
    T_LAMBDA,
    properties,
    wall_temperature,
)

INK, TEAL, ORANGE, GRAY = "#162b42", "#007d7b", "#be4816", "#51667e"
LABELS = ("HVBK oracle", "He2-Wall-LWM", "Baseline")
COLORS = (INK, TEAL, ORANGE)
STYLES = ("-", "--", ":")
BATH = 1.90


def comparison(ax, x, rows, **kwargs):
    for label, color, style, y in zip(LABELS, COLORS, STYLES, rows):
        ax.plot(x, y, style, label=label, color=color, lw=2, **kwargs)
    ax.margins(x=0.025, y=0.12)


def properties_panel(fig, s):
    left = fig.add_axes([0.067, 0.593, 0.169, 0.225])
    right = left.twinx()
    temp = torch.linspace(1.30, 2.15, 351, dtype=torch.float64)
    props = properties(temp)
    for ax, curve, values, label, color in (
        (left, props.c2, DB_SECOND_SOUND, r"$c_2$  (m/s)", TEAL),
        (right, props.fraction, DB_NORMAL_FRACTION, r"$\rho_n/\rho$", ORANGE),
    ):
        ax.plot(temp, curve, lw=2, color=color)
        ax.scatter(np.asarray(ANCHORS)[:, 0], values, ec=color, fc="white", lw=1.4, zorder=3)
        ax.set_ylabel(label, color=color)
        ax.tick_params(axis="y", colors=color)
    left.set(xlabel="Helium temperature (K)", xticks=[1.3, 1.5, 1.7, 1.9, 2.1])
    left.set_title("Donnelly & Barenghi (○) and model", fontsize=10.5)
    right.grid(False)
    right.set_ylim(0, 1)
    wall = fig.add_axes([0.330, 0.593, 0.139, 0.225])
    q = s["steady_q"]
    drive = torch.linspace(0, float(q.max()), 121, dtype=torch.float64)
    wall.plot(drive / 1000, wall_temperature(BATH, drive), color="#acb8c2", lw=4.5)
    comparison(wall, q / 1000, s["steady_tw"], marker="o", markersize=3)
    wall.set(xlabel="Heat flux (kW/m²)", ylabel="Solid wall (K)")
    wall.set_title("Kapitza law at 1.90 K in gray", fontsize=10.5)


def pulse_panel(fig, s):
    pulse = fig.add_axes([0.565, 0.593, 0.402, 0.225])
    delta = (s["pulse_profiles"] - BATH) * 1000
    limit = max(1e-4, 1.2 * np.max(np.abs(delta[0])))
    note = ""
    if np.max(np.abs(delta)) > 3 * limit:
        limit = 10.0 ** np.ceil(np.log10(limit))
        pulse.set_yscale("symlog", linthresh=limit, linscale=2)
        note = f"     Linear within ±{limit:g} mK, logarithmic beyond"
    comparison(pulse, 1000 * s["fine_y"], delta)
    pulse.set(xlabel="Distance from heated wall (mm)", ylabel=r"$T - T_0$  (mK)")
    pulse.set_title(
        f"Bath at {BATH:.2f} K     Pulse profile at {float(s['pulse_time_s']) * 1e6:.0f} µs" + note,
        loc="left",
        fontsize=10.5,
    )
    return pulse


def conservation_panel(fig, s):
    t = 1000 * s["time_s"]
    for i, (key, label) in enumerate(
        (
            ("divergence", r"RMS $\nabla\!\cdot\!j$" + "\n(kg m⁻³ s⁻¹)"),
            ("energy_drift", "Energy error\n(J/m)"),
            ("entropy", r"$\sum\,\Delta S_{\mathrm{irr}}$" + "\n(J m⁻¹ K⁻¹)"),
        )
    ):
        ax = fig.add_axes([0.098, 0.33 - i * 0.12, 0.371, 0.098])
        rows = s[key]
        if i < 2:
            # Omit exact zeros from a log plot. Never plot a numerical floor.
            if (rows > 0).any():
                ax.set_yscale("log")
                rows = np.where(rows > 0, rows, np.nan)
                ax.yaxis.set_major_locator(mpl.ticker.LogLocator(numticks=4))
                ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        else:
            extent = max(float(np.max(np.abs(rows[:2]))), 1e-14)
            peak = np.max(np.abs(rows))
            if peak > 5 * extent:
                ax.set_yscale("symlog", linthresh=extent, linscale=np.log10(peak / extent))
                ticks = [0.0, extent]
                if np.min(rows) < -extent:
                    ticks.append(np.min(rows))
                if np.max(rows) > 5 * extent:
                    ticks.append(np.max(rows))
                ax.set_yticks(ticks)
                ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1g"))
                ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
            else:
                ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
                ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1g"))
        comparison(ax, t, rows)
        ax.set(ylabel=label, xlim=(0, t[-1]))
        ax.tick_params(labelbottom=i == 2, axis="x")
    ax.set_xlabel("Elapsed time (ms)")
    fig.text(
        0.067,
        0.448,
        "Baseline entropy inferred from heat balance. Positive log axes omit zeros.",
        fontsize=10,
        color=GRAY,
    )


def margin_panel(fig, s):
    widths = s["widths_m"]
    indices = np.unique([widths.argmin(), widths.argmax()])
    onset = s["onset_s"][indices] * 1e3
    crossed = np.isfinite(onset)
    if crossed.any():
        field, label = onset, r"First $T_\lambda$ crossing (ms)"
        note = (
            f"{int(crossed.sum())} of {onset.size} shown runs crossed. Gray indicates no crossing."
        )
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("#d2dbe5")
        vmin = 0
    else:
        field = (s["max_t"][indices] - BATH) * 1e3
        label = r"Peak helium $T - T_0$  (mK)"
        note = "No crossing in the runs shown. Color gives peak helium temperature rise."
        cmap, vmin = "magma", 0
    fig.text(0.565, 0.448, note, fontsize=10, color=GRAY)
    q, durations = s["peak_q"] / 1e3, s["duration_s"] * 1e3
    span = 0.399 / len(indices)
    for i, k in enumerate(indices):
        ax = fig.add_axes([0.565 + i * span, 0.196, span - 0.016, 0.198])
        ax.grid(False)
        mesh = ax.pcolormesh(
            durations, q, field[i], shading="nearest", cmap=cmap, vmin=vmin, vmax=np.nanmax(field)
        )
        ax.set_title(rf"Heater $\sigma$ = {widths[k] * 1e3:.3g} mm", fontsize=10.5)
        ax.set_xlabel("Pulse duration (ms)")
        xticks = np.linspace(0, len(durations) - 1, min(4, len(durations))).round().astype(int)
        ax.set_xticks(durations[xticks])
        ax.set_yticks(q[:: max(1, len(q) // 6)])
        if i:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Peak heat flux (kW/m²)")
    bar = fig.colorbar(
        mesh, cax=fig.add_axes([0.565, 0.083, 0.383, 0.016]), orientation="horizontal"
    )
    bar.set_label(label)


def summary(report, s, out):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.labelsize": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#bac7d4",
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#e0e7ee",
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
        }
    )
    fig = plt.figure(figsize=(15.8, 10.3))
    fig.text(0.035, 0.946, "Wall heat transfer in superfluid ⁴He", fontsize=23, weight="bold")
    run = "CPU smoke test" if report["fast_cpu"] else f"GPU job {report['job_id']}"
    fig.text(
        0.035,
        0.912,
        f"{run}    /    {report.get('gpu') or report['device']}    /    2D HVBK + Vinen",
        fontsize=11,
        color=GRAY,
    )
    for x, y, title in (
        (0.035, 0.87, "a    Thermophysical properties and wall heating"),
        (0.53, 0.87, "b    Second-sound wavefront"),
        (0.035, 0.478, "c    Mass, energy and entropy over the rollout"),
        (0.53, 0.478, rf"d    Hot-spot margin to $T_\lambda$ = {T_LAMBDA} K"),
    ):
        fig.text(x, y, title, fontsize=14, weight="bold")
    properties_panel(fig, s)
    pulse = pulse_panel(fig, s)
    conservation_panel(fig, s)
    margin_panel(fig, s)
    pulse.legend(
        loc="center right",
        bbox_to_anchor=(0.975, 0.938),
        bbox_transform=fig.transFigure,
        frameon=False,
        ncol=3,
        handlelength=3.0,
        columnspacing=2,
        fontsize=12,
    )
    fig.savefig(out, dpi=190, metadata={"Title": "He II wall heat transfer"})
    plt.close(fig)


def movie_fields(u, q):
    """Center staggered velocities, using the prescribed bottom counterflow."""
    wx, wy = u[:, 0] - u[:, 2], u[:, 1] - u[:, 3]
    wx = (wx + np.roll(wx, 1, axis=1)) / 2
    t = torch.tensor(u[:, 4, :, 0])
    p = properties(t)
    bottom = q / (p.rho_s * p.s * t).numpy()
    wy = (wy + np.concatenate((bottom[..., None], wy[..., :-1]), axis=-1)) / 2
    return (u[:, 4] - BATH) * 1000, wx * 100, wy * 100, u[:, 5]


def movie(s, out):
    """Write an animation of the saved oracle frames on fixed physical scales."""
    x, y, faces = (s[key] * 1e3 for key in ("fine_x", "fine_y", "fine_faces"))
    edges = np.linspace(0, x[-1] + x[0], len(x) + 1)
    times, q = s["movie_time_s"] * 1e3, s["movie_q"]
    dt, wx, wy, lines = movie_fields(s["movie_u"], q)
    speed = np.hypot(wx, wy)
    peak = max(np.abs(dt).max(), 1e-6)
    scale = max(speed.max(), 1e-6)
    exponent = int(np.floor(np.log10(max(lines.max(), 1))))
    density = lines / 10.0**exponent
    fields = (dt, speed, density)
    dark, light = "#101e2f", "#e9f1fa"
    accents = ("#ffae83", "#67e2c8", "#fea5d1")
    plt.rcParams.update(
        {
            "figure.facecolor": dark,
            "axes.facecolor": dark,
            "axes.grid": False,
            "text.color": light,
            "axes.labelcolor": light,
            "axes.edgecolor": "#64758a",
            "xtick.color": "#c3cfdf",
            "ytick.color": "#c3cfdf",
        }
    )
    fig = plt.figure(figsize=(15, 7.5), dpi=100)
    fig.text(0.038, 0.914, "Counterflow under pulsed wall heating", weight="bold", fontsize=22)
    fig.text(
        0.038,
        0.863,
        f"HVBK oracle    /    {BATH:.2f} K bath    /    Heated wall at y = 0 mm",
        fontsize=12,
    )
    clock = fig.text(0.97, 0.91, "", ha="right", fontsize=18, weight="bold", color=accents[1])
    titles = ("Helium temperature rise", "Counterflow speed and direction", "Vortex-line density")
    labels = (r"$T - T_0$  (mK)", r"$|v_n-v_s|$  (cm/s)", rf"$L$  ($10^{{{exponent}}}$ m$^{{-2}}$)")
    ranges = ((-peak, peak), (0, scale), (density.min(), density.max()))
    meshes, markers = [], []
    histories = (q.max(1) / 1000, dt.max((1, 2)), density.max((1, 2)))
    trends = ("Peak wall flux  (kW/m²)", "Peak helium rise  (mK)", "Peak " + labels[2])
    for i, cmap in enumerate(("RdBu_r", "viridis", "magma")):
        left = 0.053 + 0.32 * i
        ax = fig.add_axes([left, 0.507, 0.276, 0.276])
        m = ax.pcolormesh(
            edges,
            faces,
            fields[i][0].T,
            cmap=cmap,
            shading="flat",
            vmin=ranges[i][0],
            vmax=ranges[i][1],
        )
        meshes.append(m)
        ax.set_title(titles[i], loc="left", weight="bold", fontsize=12, pad=10)
        ax.set_xlabel("x (mm)", labelpad=1)
        if i == 0:
            ax.set_ylabel("y (mm)")
        if i == 1:
            ix = np.arange(1, len(x), max(1, len(x) // 16))
            iy = np.unique(np.abs(y[:, None] - np.linspace(0.6, 9.4, 8)).argmin(0))
            idx = np.ix_(ix, iy)
            arrows = ax.quiver(
                x[ix, None] + 0 * y[iy],
                y[iy] + 0 * x[ix, None],
                wx[0][idx],
                wy[0][idx],
                angles="xy",
                scale_units="xy",
                scale=scale / 1.5,
                width=0.005,
                pivot="mid",
                color="white",
                edgecolor=INK,
                linewidth=0.3,
                minlength=0,
            )
        bar = fig.colorbar(
            m, cax=fig.add_axes([left, 0.40, 0.276, 0.016]), orientation="horizontal"
        )
        bar.set_label(labels[i], labelpad=1)
        bar.ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
        trend = fig.add_axes([left, 0.088, 0.276, 0.154])
        trend.plot(times, histories[i], color=accents[i], lw=2)
        trend.set(xlim=(0, times[-1]), xlabel="Time (ms)")
        trend.set_title(trends[i], loc="left", fontsize=11, color=accents[i])
        trend.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        trend.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.4g"))
        trend.grid(color="#324358")
        markers.append(trend.axvline(0, color=light, lw=1.5))

    frames = []
    for j, t in enumerate(times):
        for mesh, field, marker in zip(meshes, fields, markers):
            mesh.set_array(field[j].T.ravel())
            marker.set_xdata([t, t])
        arrows.set_UVC(wx[j][idx], wy[j][idx])
        clock.set_text(f"{t:.3f} ms")
        fig.canvas.draw()
        frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        frames.append(frame.quantize(colors=256, dither=0))
    frames[0].save(
        out, save_all=True, append_images=frames[1:], duration=80, loop=0, optimize=False
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-cpu", action="store_true", help="Use the CPU smoke-test archive")
    args = parser.parse_args()
    root = ROOT / ".scratch" / "he2_cpu" if args.fast_cpu else ROOT
    src, dst = root / "benchmarks", root / "outputs"
    dst.mkdir(parents=True, exist_ok=True)
    report = json.loads((src / "he2_wall_ht_benchmark.json").read_text(encoding="utf-8"))
    if bool(report["fast_cpu"]) != args.fast_cpu:
        raise ValueError("Archive and rendering mode disagree")
    with np.load(src / "he2_wall_ht_snapshots.npz", allow_pickle=False) as s:
        summary(report, s, dst / "he2_wall_ht_summary.png")
        movie(s, dst / "he2_wall_ht_counterflow.gif")


if __name__ == "__main__":
    main()
