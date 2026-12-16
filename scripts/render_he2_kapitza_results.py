"""Plot the Kapitza benchmark and animate its saved microscopic trajectories.

Run after benchmarks/run_he2_kapitza_bench.py with the same --fast-cpu flag.
The matching he2_kapitza_snapshots.npz must be alongside the JSON report.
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
INK, MUTED, GRID = "#102d42", "#475e72", "#dbe6ec"
SURFACES = ("Bare", "Adsorbed", "Adsorbed + rough")
COLORS = ("#425791", "#008477", "#c25014")
LINES = ("-", "--", "-.")
ROTON = (1.5, 2.3)
WIDTH, HEIGHT = 504, 692  # printer's points, double column
STYLE = {
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    **dict.fromkeys(
        ("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize"),
        10,
    ),
    "axes.labelcolor": INK,
    "axes.edgecolor": "#b4c6d3",
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "grid.color": GRID,
    "grid.linewidth": 0.55,
    "text.color": INK,
}


def label(fig, x, y, text, color=INK, *, right=False, bold=False):
    fig.text(
        x / WIDTH,
        1 - y / HEIGHT,
        text,
        ha="right" if right else "left",
        va="center",
        color=color,
        weight="bold" if bold else "normal",
    )


def axis(fig, x, y, width, height):
    ax = fig.add_axes([x / WIDTH, 1 - (y + height) / HEIGHT, width / WIDTH, height / HEIGHT])
    ax.margins(x=0.03, y=0.08)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
    return ax


def header(fig, y, text, detail):
    fig.add_artist(Line2D([0.02, 0.98], [1 - (y - 15) / HEIGHT] * 2, color=GRID, lw=0.7))
    label(fig, 10, y, text, bold=True)
    label(fig, 494, y, detail, MUTED, right=True)


def microscopic(fig, micro):
    header(
        fig,
        43,
        "(a)   Helium layering and transmitted power",
        f"Liquid spectrum at {micro['spectrum_t_he_k']:.2f} K",
    )
    density = axis(fig, 50, 62, 187, 91)
    spectral = axis(fig, 300, 62, 190, 91)
    y = np.asarray(micro["y_A"])
    k = np.asarray(micro["k_inv_A"])
    power = np.asarray(micro["spectrum"])
    # Percentages use all bins, including those beyond the plotted k window.
    total = power.sum(axis=1, keepdims=True)
    share = np.divide(100 * power, total, out=np.zeros_like(power, dtype=float), where=total > 0)
    near = (y >= -1.5) & (y <= 15)
    visible = k <= 3.5
    density.axhline(1, color="#94a5b5", lw=0.9)
    spectral.axvspan(*ROTON, color="#fce4cb", lw=0)
    spectral.axvline(1.93, color="#985329", ls=":", lw=1.1)
    for i, color in enumerate(COLORS):
        profile = np.asarray(micro["density_ratio"][i])
        density.plot(y[near], profile[near], LINES[i], color=color, lw=1.6)
        spectral.plot(k[visible], share[i, visible], LINES[i], color=color, lw=1.6)
    density.set(xlabel="Height above wall (Å)", ylabel=r"$\bar{\rho}/\rho_0$", ylim=(0, None))
    spectral.set(
        xlabel=r"Wavenumber (Å$^{-1}$)",
        ylabel="Power per bin (%)",
        ylim=(0, None),
        xticks=[0, 1, 1.93, 3],
        xticklabels=["0", "1", "1.93", "3"],
    )


def conductance(fig, micro):
    t, h, sem, amm = (np.asarray(micro[k]) for k in ("t_he_k", "h", "h_sem", "amm"))
    ax = axis(fig, 65, 227, 422, 92)
    detail = "Mean ± 1 SEM"
    # Resolve the AMM curve even if estimates span decades or change sign.
    span = np.max(abs(h) + sem)
    threshold = 10.0 ** np.floor(np.log10(amm.min()))
    if span > 100 * threshold:
        ax.set_yscale("symlog", linthresh=threshold, linscale=0.6)
        decades = np.log10(span / threshold)
        step = int(np.ceil(decades / 3))
        ticks = threshold * 10.0 ** np.arange(max(1, step // 2), decades + 0.1, step)
        ax.set_yticks(np.r_[-ticks[::-1], 0, ticks])
        ax.yaxis.set_major_formatter(mpl.ticker.LogFormatterMathtext(linthresh=threshold))
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        detail += f"    ·    Linear to ±{threshold:g}, then log"
    header(fig, 209, "(b)   Kapitza conductance", detail)
    if (h - sem).min() < 0:
        ax.axhline(0, color="#9baebb", lw=1)
    for i, color in enumerate(COLORS):
        ax.errorbar(
            t,
            h[i],
            yerr=sem[i],
            color=color,
            ls=LINES[i],
            lw=1.45,
            capsize=2.4,
            elinewidth=0.9,
            marker=("o", "s", "^")[i],
            ms=4.6,
            mec="white",
            mew=0.55,
        )
    ax.plot(t, amm, ":", color=INK, lw=1.9)
    ax.set(
        xlabel="Helium bath temperature (K)",
        ylabel=r"$h_K$ (W m$^{-2}$ K$^{-1}$)",
        xticks=t,
        xticklabels=[f"{v:.2f}" for v in t],
    )


def learning(fig, fit):
    header(fig, 375, "(c)   Rough-wall conductance channels", "Held-out flux RMSE (W/m²)")
    ax = axis(fig, 50, 397, 225, 93)
    t = np.asarray(fit["temperature_k"])
    bottom = np.zeros(len(t))
    # Plot each sampled temperature separately. Do not smooth the learned fractions.
    for i, name in enumerate(("Phonon", "Layer", "Roton")):
        frac = np.asarray(fit["fractions"])[2, :, i] * 100
        ax.bar(np.arange(len(t)), frac, bottom=bottom, color=COLORS[i], width=0.72)
        bottom += frac
        label(fig, (58, 145, 222)[i], 387, name, COLORS[i], bold=True)
    ax.set(
        xlabel="Temperature (K)",
        ylabel="Share (%)",
        ylim=(0, 100),
        yticks=[0, 25, 50, 75, 100],
        xticks=np.arange(len(t)),
        xticklabels=[f"{v:.2f}" for v in t],
    )
    keys = ("lwm", "mlp", "amm")
    values = [fit["rmse"][key] for key in keys]
    errors = axis(fig, 310, 400, 182, 113)
    for i, name in enumerate(("Interface LWM", "Unconstrained MLP", "AMM")):
        color = INK if i == 0 else MUTED
        errors.barh(-i, values[i], height=0.22, color=color)
        errors.text(0, -i + 0.23, name, color=color, weight="bold" if i == 0 else "normal")
        errors.text(
            1,
            -i + 0.23,
            f"{values[i]:.4g}",
            ha="right",
            color=color,
            transform=errors.get_yaxis_transform(),
        )
    errors.set(xlim=(0, max(values) or 1), ylim=(-2.3, 0.68))
    errors.set_axis_off()


def pulse(fig, macro):
    t = np.asarray(macro["time_s"]) * 1e3
    q = np.asarray(macro["q_w_m2"]) / 1e3
    wall = np.asarray(macro["t_wall_k"])
    header(fig, 546, "(d)   He2-Wall-LWM wall temperature", f"{q.max():g} kW/m² pulse at 1.90 K")
    ax = axis(fig, 65, 566, 262, 86)
    ax.fill_between(
        t, 0, q / q.max(), transform=ax.get_xaxis_transform(), color="#e7eff5", lw=0, zorder=0
    )
    label(fig, 348, 569, "Peak wall temperature", bold=True)
    for i, name in enumerate((*SURFACES, "AMM (extrap.)")):
        if i < 3:
            ax.plot(t, wall[i], LINES[i], color=COLORS[i], lw=1.65)
            peak = wall[i].max()
        else:
            peak = max(macro["t_amm_k"])
        label(fig, 348, 591 + 19 * i, name, (*COLORS, INK)[i])
        label(fig, 494, 591 + 19 * i, f"{peak:.5g} K", right=True)
    ax.set(xlabel="Time (ms)", ylabel=r"$T_w$ (K)", xlim=(t[0], t[-1]))
    ax.ticklabel_format(axis="y", useOffset=False)


@mpl.rc_context(STYLE)
def summary(report, out):
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    for x, name, color, line in zip(
        (10, 86, 189, 340), (*SURFACES, "Cu AMM"), (*COLORS, INK), (*LINES, ":")
    ):
        fig.add_artist(
            Line2D(
                [x / WIDTH, (x + 24) / WIDTH], [1 - 14 / HEIGHT] * 2, color=color, ls=line, lw=1.7
            )
        )
        label(fig, x + 29, 14, name, color, bold=True)
    if report["fast_cpu"]:
        label(fig, 494, 14, "CPU smoke", MUTED, right=True)
    microscopic(fig, report["micro"])
    conductance(fig, report["micro"])
    learning(fig, report["fit"])
    pulse(fig, report["macro"])
    caption = (
        "Heat transfer at the Cu–helium interface. Blue solid, green dashed and orange "
        "dash-dotted lines denote bare, adsorbed and rough adsorbed surfaces. "
        "(a) Lateral mean density and normalized bin power. Shading marks 1.5–2.3 Å⁻¹, "
        "with the dotted reference at 1.93 Å⁻¹. (b) Paired estimates with standard errors "
        "and dotted acoustic mismatch reference. (c) Learned channel shares and held-out "
        "heat-flux errors. (d) Solid wall predictions. Shading follows the applied pulse."
    )
    fig.savefig(out, dpi=600, metadata={"Description": caption})
    plt.close(fig)


def roton_band(excess, dx, dy):
    """Spatial filter of the paired density response, without temporal smoothing.

    The raised-cosine edges reduce ringing. This selects wave numbers only,
    without assigning a dispersion branch or a direction of energy transport.
    """
    nx, ny = excess.shape[1:]
    kx, ky = np.fft.fftfreq(nx, dx), np.fft.rfftfreq(ny, dy)
    k = 2 * np.pi * np.hypot(kx[:, None], ky)
    edge = np.minimum(k - ROTON[0], ROTON[1] - k)
    window = 0.5 - 0.5 * np.cos(np.pi * np.clip(edge / 0.15, 0, 1))
    modes = np.fft.rfft2(excess)
    return np.fft.irfft2(modes * window, s=(nx, ny), axes=(-2, -1))


def fixed_palette(mint, gold):
    """Use the same colors on every frame, even when the field is initially quiet."""
    colors = [
        plt.get_cmap(name)(np.linspace(0, 1, n))[:, :3]
        for name, n in (("viridis", 64), ("RdBu_r", 80), ("magma", 64))
    ]
    for end, n in (("#e8f4ff", 32), (mint, 8), (gold, 8)):
        colors.append(np.linspace(mpl.colors.to_rgb("#101e30"), mpl.colors.to_rgb(end), n))
    palette = Image.new("P", (1, 1))
    palette.putpalette(np.rint(np.vstack(colors) * 255).astype(np.uint8).tobytes())
    return palette


@mpl.rc_context(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": "#e8f4ff",
        "figure.facecolor": "#101e30",
        "axes.facecolor": "#101e30",
        "axes.edgecolor": "#5b738b",
        "axes.labelcolor": "#dcebf8",
        "xtick.color": "#c6d8eb",
        "ytick.color": "#c6d8eb",
    }
)
def movie(s, out, smoke):
    t = s["time_fs"] * 1e-3
    x, y = s["x_A"], s["y_A"]
    dx, dy = x[1] - x[0], y[1] - y[0]
    wall = s["wall_A"]
    vibration = s["displacement_A"] * 1000
    density = s["density_ratio"]
    response = roton_band(s["excess_ratio"], dx, dy)
    # One fixed scale across frames. Set contrast from liquid away from the wall.
    bulk = (y >= 5) & (y <= 0.75 * y.max())
    peak = max(np.percentile(abs(response[:, :, bulk]), 99.9), 1e-15)
    power = np.sqrt(np.mean(response**2, axis=1))
    mint, gold = "#7edfcc", "#ffb67e"
    fig = plt.figure(figsize=(12.8, 7.4), dpi=100)
    fig.text(0.04, 0.924, "Helium at a rough adsorbing wall", fontsize=21, weight="bold")
    mode = "CPU smoke test" if smoke else "Coupled wall and liquid"
    fig.text(
        0.04,
        0.876,
        f"{mode}     /     Helium bath  {float(s['t_he_k']):.2f} K"
        f"     /     Wall bath  {float(s['tw_k']):.2f} K",
        color="#c6d8eb",
        fontsize=12,
    )
    clock = fig.text(0.96, 0.918, "", ha="right", color=mint, fontsize=20, weight="bold")
    extent = [x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2]
    layers = []
    for i, (title, field, cmap, low, high, unit) in enumerate(
        (
            ("Helium density", density, "viridis", 0, density.max(), "ρ / ρ₀"),
            ("Roton-band response", response, "RdBu_r", -peak, peak, "δρ / ρ₀"),
        )
    ):
        left = 0.065 + 0.295 * i
        ax = fig.add_axes([left, 0.235, 0.246, 0.55])
        ax.set_title(title, loc="left", weight="bold", pad=11, size=13)
        mesh = ax.imshow(
            field[0].T,
            extent=extent,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            vmin=low,
            vmax=high,
        )
        (line,) = ax.plot(x, wall[0], color=gold, marker="o", ms=2.9, mec=INK, mew=0.5, lw=1.1)
        ax.set(xlabel="x (Å)", ylim=(min(-1.5, wall.min() - 0.5), extent[3]))
        if i:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Height above wall (Å)")
        layers.append((mesh, field, line))
        cb = fig.colorbar(
            mesh,
            cax=fig.add_axes([left, 0.126, 0.246, 0.016]),
            orientation="horizontal",
            ticks=np.linspace(low, high, 3),
            extend="both" if i else "neither",
            format="%.2g",
        )
        cb.set_label(unit)

    atoms = fig.add_axes([0.684, 0.596, 0.275, 0.189])
    atoms.set_title("Surface atom displacement", loc="left", weight="bold", pad=11, size=13)
    atoms.set(xlabel="x (Å)", ylabel="Displacement (mÅ)", xlim=extent[:2])
    span = max(abs(vibration).max() * 1.06, 1e-9)
    atoms.set_ylim(-span, span)
    atoms.axhline(0, color="#778ca3", lw=1)
    atoms.grid(color="#263b51")
    (trace,) = atoms.plot(x, vibration[0], color=gold, marker="o", ms=2.3, lw=1.2)

    history = fig.add_axes([0.684, 0.235, 0.275, 0.194])
    history.set_title("Band amplitude across x", loc="left", weight="bold", pad=11, size=13)
    history.set(xlabel="Time (ps)", ylabel="Height (Å)")
    history.set_ylim(5, 0.75 * y.max())
    heat = history.pcolormesh(t, y[bulk], power[:, bulk].T, shading="nearest", cmap="magma")
    cb = fig.colorbar(
        heat,
        cax=fig.add_axes([0.684, 0.126, 0.275, 0.016]),
        orientation="horizontal",
        format="%.2g",
    )
    cb.ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    cb.set_label("RMS of δρ / ρ₀")
    cursor = history.axvline(t[0], color=mint, lw=2)
    fig.text(
        0.04,
        0.016,
        "Orange dots track wall atoms.  δρ is the paired density response "
        "filtered to 1.5–2.3 Å⁻¹ in space.",
        color="#c6d8eb",
        size=10,
    )
    frames = []
    palette = fixed_palette(mint, gold)
    for j, now in enumerate(t):
        for mesh, field, line in layers:
            mesh.set_data(field[j].T)
            line.set_ydata(wall[j])
        trace.set_ydata(vibration[j])
        cursor.set_xdata([now, now])
        clock.set_text(f"{now:.3f} ps")
        fig.canvas.draw()
        rgb = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        frames.append(rgb.quantize(palette=palette, dither=0))
    frames[0].save(
        out, save_all=True, append_images=frames[1:], duration=90, loop=0, optimize=False
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-cpu", action="store_true", help="Use the smoke-test archive")
    parser.add_argument("--input", type=Path, help="Path to he2_kapitza_benchmark.json")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = ROOT / ".scratch/he2_kapitza" if args.fast_cpu else ROOT
    src = args.input or root / "benchmarks/he2_kapitza_benchmark.json"
    out = args.output_dir or root / "outputs"
    report = json.loads(src.read_text(encoding="utf-8"))
    if report["fast_cpu"] != args.fast_cpu:
        raise ValueError("Benchmark and renderer must use the same --fast-cpu setting")
    out.mkdir(parents=True, exist_ok=True)
    summary(report, out / "he2_kapitza_summary.png")
    with np.load(src.with_name("he2_kapitza_snapshots.npz"), allow_pickle=False) as snapshots:
        movie(snapshots, out / "he2_kapitza_interface.gif", args.fast_cpu)


if __name__ == "__main__":
    main()
