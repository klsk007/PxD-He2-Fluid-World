"""Plot the saved three-phase benchmark and animate its native LWM wall layers.

Run after benchmarks/run_he2_boiling_bench.py, using --fast-cpu on both
commands for the isolated smoke-test tree. No replay or interpolation in time.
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
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LAMBDA = 2.1768
INK, MUTED, RULE = "#12283b", "#455e73", "#c3d4dd"
METHODS = {
    "oracle": ("Oracle", INK, "-"),
    "lwm": ("LWM", "#14746d", "--"),
    "baseline": ("Baseline", "#a84f29", ":"),
}
REGIMES = {
    "none": ("No boiling", "#dfe6ec"),
    "silent": ("Silent", "#43b7b1"),
    "noisy": ("Noisy", "#fa9955"),
}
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
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": RULE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e2eaf0",
    "grid.linewidth": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
}

# Lay out the four sections in printer's points, measured from the top left.
WIDTH, HEIGHT = 504, 685


def label(fig, x, y, text, color=INK, *, bold=False, ha="left"):
    fig.text(
        x / WIDTH,
        1 - y / HEIGHT,
        text,
        color=color,
        ha=ha,
        va="center",
        weight="bold" if bold else "normal",
    )


def rule(fig, y, x=10, end=494, **kwargs):
    fig.add_artist(Line2D([x / WIDTH, end / WIDTH], [1 - y / HEIGHT] * 2, **kwargs))


def compact(value, pos=None):
    """Short ticks even for superheated cells or very small FFT amplitudes."""
    number = f"{value:.3g}"
    if len(number) <= 5:
        return number
    if 1 <= abs(value) < 1e4:
        return f"{value:.0f}"
    mantissa, power = f"{value:.1e}".split("e")
    return f"{float(mantissa):g}e{int(power)}"


def pair(fig, y):
    axes = []
    for x in (61, 310):
        ax = fig.add_axes([x / WIDTH, 1 - (y + 86) / HEIGHT, 179 / WIDTH, 86 / HEIGHT])
        ax.margins(x=0.02, y=0.09)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(compact))
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        axes.append(ax)
    return axes


def temperature_scale(scale):
    """Resolve the lambda threshold even when the hot vapor dominates the range."""
    return (lambda t: np.arcsinh((t - LAMBDA) / scale), lambda z: LAMBDA + scale * np.sinh(z))


def heating(fig, trace, smoke):
    title = "(a)   Heater pulse" + ("   ·   CPU smoke test" if smoke else "")
    label(fig, 10, 14, title, bold=True)
    for x, (name, color, style) in zip((274, 351, 420), METHODS.values()):
        rule(fig, 14, x, x + 20, color=color, ls=style, lw=1.65)
        label(fig, x + 25, 14, name, color)
    sat = trace["tsat_K"]
    fig.add_artist(
        Rectangle(
            (10 / WIDTH, 1 - 38 / HEIGHT),
            15 / WIDTH,
            10 / HEIGHT,
            fc="#fae8ce",
            transform=fig.transFigure,
        )
    )
    label(fig, 31, 33, f"He I band    {LAMBDA}–{sat:.4g} K", MUTED)
    if any(trace[k].get("lambda_s") is not None for k in METHODS):
        label(fig, 220, 33, "▲   λ crossing", MUTED)
    any_onset = any(trace[k]["onset_s"] is not None for k in METHODS)
    label(fig, 310, 33, "●   Film onset" if any_onset else "No film onset", MUTED)
    temp, film = pair(fig, 49)
    times = np.asarray(trace["time_s"]) * 1e3
    for key, (_, color, style) in METHODS.items():
        curve = trace[key]
        for ax, field in ((temp, "wall_K"), (film, "film_um")):
            ax.plot(times, curve[field], color=color, ls=style, lw=1.55)
        for ax, field, event, marker in (
            (temp, "wall_K", "lambda_s", "^"),
            (film, "film_um", "onset_s", "o"),
        ):
            if curve.get(event) is not None:
                t = curve[event] * 1e3
                ax.plot(
                    t,
                    np.interp(t, times, curve[field]),
                    marker,
                    color=color,
                    mec="white",
                    mew=0.7,
                    ms=6,
                )
    temp.axhspan(LAMBDA, sat, color="#fae8ce", lw=0, zorder=0)
    low, high = (
        np.min([trace[k]["wall_K"] for k in METHODS]),
        max(sat, np.max([trace[k]["wall_K"] for k in METHODS])),
    )
    transform = temperature_scale(max(0.02, min(0.2, abs(sat - LAMBDA))))
    if high - low > 1.2:
        temp.set_yscale("function", functions=transform)
        # Choose ticks in kelvin and enforce a physical spacing after the transform.
        z = transform[0]
        gap = (z(high) - z(low)) * 0.19
        ticks = []
        for t in (LAMBDA, sat, low, high, 10, 100, 5, 50, 500, 3, 20, 200):
            if low <= t <= high and all(abs(z(t) - z(u)) > gap for u in ticks):
                ticks.append(t)
        temp.set_yticks(sorted(ticks))
        temp.set_yticklabels([compact(v) for v in sorted(ticks)])
        label(fig, 494, 33, "T on asinh scale", MUTED, ha="right")
    temp.set(xlabel="Time (ms)", ylabel="Peak wall T (K)")
    # Keep the two physical histories visible even if an unconstrained
    # prediction leaves the vessel by orders of magnitude.
    films = np.array([trace[k]["film_um"] for k in METHODS])
    depth = max(1.0, np.max(np.abs(films[:2])))
    if np.max(np.abs(films)) > 5 * depth:
        film.set_yscale("symlog", linthresh=depth, linscale=1.4)
        film.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(compact))
        film.set_yticks(
            [
                v
                for v in (-100000, -10000, -1000, 0, 100, 1000, 10000, 100000)
                if films.min() <= v <= films.max() and (v != 100 or depth > 90)
            ]
        )
        film.set_ylabel("Film (µm, symlog)")
    else:
        film.set_ylabel("Film (µm)")
    film.set_xlabel("Time (ms)")


def conservation(fig, metrics):
    label(fig, 10, 191, "(b)   Conservation and bounds", bold=True)
    rule(fig, 204, color=RULE, lw=0.65)
    for i, title in enumerate(
        (
            r"Max. $|\nabla\cdot u-S|$ (s⁻¹)",
            "Max. sensible + latent error (J/m)",
            r"Liquid fraction $\phi$  [min, max]",
            r"$\phi$ outside [0, 1] (%)",
            r"$\Delta S_\mathrm{irr} \geq 0$ (%)",
        )
    ):
        label(fig, 14, 216 + 19 * i, title)
    for x, (key, (name, color, _)) in zip((230, 335, 440), METHODS.items()):
        label(fig, x, 191, name, color, bold=True, ha="center")
        m = metrics[key]
        values = (
            f"{m['div_max']:.2e}",
            f"{m['energy_max_J_m']:.2e}",
            f"[{m['phi_min']:.3g}, {m['phi_max']:.3g}]",
            f"{m['violation_pct']:.3g}",
            "—" if m["entropy_positive_pct"] is None else f"{m['entropy_positive_pct']:.4g}",
        )
        for i, value in enumerate(values):
            label(fig, x, 216 + 19 * i, value, ha="center")


def examples(sweep):
    return [sweep["points"][k] for k in sweep["examples"]]


def spectrum(values, time):
    """Match the benchmark's one-sided, linearly detrended Hann spectrum."""
    slope, offset = np.polyfit(time, values, 1)
    window = np.hanning(len(values))
    signal = window * (values - (slope * time + offset))
    freq = np.fft.rfftfreq(len(values), time[1] - time[0])
    return freq[1:], 2 * abs(np.fft.rfft(signal))[1:] / window.sum()


def dynamics(fig, sweep):
    label(fig, 10, 327, "(c)   Film dynamics", bold=True)
    times = np.asarray(sweep["time_s"])
    first = sweep["start_index"]
    detail = f"FFT from {1e3 * times[first]:.3g} ms"
    peaks = [p["frequency_Hz"] for p in examples(sweep) if p["regime"] == "noisy"]
    if len(peaks) == 1 and peaks[0]:
        detail += rf"     $f_{{osc}}$ = {peaks[0] / 1e3:.3g} kHz"
    label(fig, 494, 327, detail, MUTED, ha="right")
    trace, fft = pair(fig, 365)
    trace.axvspan(1e3 * times[first], 1e3 * times[-1], color="#f1f5f9", lw=0, zorder=0)
    for x, p, color, ls in zip((12, 259), examples(sweep), ("#206c98", "#b0415d"), ("-", "--")):
        name = REGIMES[p["regime"]][0]
        desc = f"{name}    {p['q_W_m2'] / 1000:g} kW/m²,  {p['dp_Pa'] / 1000:g} kPa"
        rule(fig, 347, x, x + 18, color=color, ls=ls, lw=1.6)
        label(fig, x + 24, 347, desc, color)
        film = np.asarray(p["film_um"])
        trace.plot(1e3 * times, film, color=color, lw=1.4, ls=ls)
        hz, amplitude = spectrum(film[first:], times[first:])
        fft.plot(hz / 1000, amplitude, color=color, lw=1.4, ls=ls)
        if p["frequency_Hz"]:
            k = abs(hz - p["frequency_Hz"]).argmin()
            fft.plot(hz[k] / 1000, amplitude[k], "o", color=color, ms=4)
    if len(hz) > 30:
        fft.set_xscale("log")
        fft.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.3g"))
    trace.set(xlabel="Time (ms)", ylabel="Film (µm)")
    fft.set(xlabel="Frequency (kHz)", ylabel="Amplitude (µm)")


def phase_map(fig, report):
    points = report["sweep"]["points"]
    label(fig, 10, 511, "(d)   Film-boiling regimes", bold=True)
    checked = [p for p in points if p["oracle"]]
    hits = sum(p["regime"] == p["oracle"]["regime"] for p in checked)
    label(fig, 494, 511, f"Oracle agreement   {hits}/{len(checked)}", MUTED, ha="right")
    ax = fig.add_axes([54 / WIDTH, 46 / HEIGHT, 298 / WIDTH, 110 / HEIGHT])
    ax.grid(False)
    # Categorical tiles show the sampled settings only. No interpolated boundary.
    q = sorted({p["q_W_m2"] for p in points})
    dp = sorted({p["dp_Pa"] for p in points})
    for point in points:
        i, j = q.index(point["q_W_m2"]), dp.index(point["dp_Pa"])
        tile = REGIMES[point["regime"]][1]
        ax.add_patch(Rectangle((i - 0.5, j - 0.5), 1, 1, fc=tile, ec="white", lw=0.8))
        if point["oracle"]:
            fill = REGIMES[point["oracle"]["regime"]][1]
            ax.plot(i, j, "o", mfc=fill, mec=INK, ms=8, mew=1.35)
    ax.set_xticks(range(len(q)), [f"{v / 1000:.4g}" for v in q])
    ax.set_yticks(range(len(dp)), [f"{v / 1000:.4g}" for v in dp])
    ax.set(
        xlim=(-0.5, len(q) - 0.5),
        ylim=(-0.5, len(dp) - 0.5),
        xlabel=r"Peak heat flux $q_w$ (kW/m²)",
        ylabel=r"$\Delta P_\mathrm{sub}$ (kPa)",
    )
    label(fig, 371, 539, f"Tiles     {report['coarse']}² LWM", bold=True)
    label(fig, 371, 558, f"Rings   {report['fine']}² Oracle", bold=True)
    for k, (regime, (name, color)) in enumerate(REGIMES.items()):
        y = 583 + 20 * k
        fig.add_artist(
            Rectangle(
                (371 / WIDTH, 1 - (y + 5) / HEIGHT),
                16 / WIDTH,
                10 / HEIGHT,
                fc=color,
                transform=fig.transFigure,
            )
        )
        label(fig, 395, y, name)
        label(fig, 490, y, str(sum(p["regime"] == regime for p in points)), ha="right")


@mpl.rc_context(STYLE)
def summary(report, path, smoke=False):
    fig = plt.figure(figsize=(17.78 / 2.54, HEIGHT / 72))
    for y in (174, 310, 494):
        rule(fig, y, color=RULE, lw=0.8)
    heating(fig, report["trace"], smoke)
    conservation(fig, report["metrics"])
    dynamics(fig, report["sweep"])
    phase_map(fig, report)
    caption = (
        "Three-phase helium boiling in a heated channel. (a) Peak helium temperature "
        "next to the wall and vapor film thickness for the Oracle (navy), LWM (teal) "
        "and baseline (orange). The band spans the lambda and saturation thresholds. "
        "Triangles mark lambda crossing and dots mark film onset. Large temperature "
        "ranges use an asinh scale centered "
        "on 2.1768 K. (b) Divergence relative to the compatible expansion source S, "
        "sensible plus latent energy balance, liquid bounds and entropy diagnostics. "
        "The baseline has no local entropy ledger (dash). "
        "(c) Two LWM film histories and one-sided FFT amplitudes from the shaded "
        "interval after linear detrending and Hann windowing. Dots mark reported peaks. "
        "(d) Each tile represents one setting. The ring interior gives the Oracle "
        "classification at checked points. Gray, teal and orange denote no boiling, "
        "silent and noisy boiling, respectively. Counts refer to LWM classifications. "
        "Data from benchmarks/he2_boiling_benchmark.json."
    )
    fig.savefig(path, dpi=600, metadata={"Description": caption})
    plt.close(fig)


NIGHT, LIGHT, PALE = "#0b1e32", "#f7faff", "#c2d5e6"
ACCENTS = ("#61dfdd", "#ffae73")


def palette(cmaps):
    """Use a single GIF palette so static colors stay fixed throughout playback."""
    ramps = [c(np.linspace(0, 1, 66))[:, :3] for c in cmaps]
    ramps.append(np.linspace(mpl.colors.to_rgb(NIGHT), np.ones(3), 51))
    ramps.append([mpl.colors.to_rgb(c) for c in (*ACCENTS, LIGHT, PALE, "#354b61", "#64798c")])
    table = Image.new("P", (1, 1))
    table.putpalette(np.rint(np.vstack(ramps) * 255).astype(np.uint8).tobytes())
    return table


@mpl.rc_context(
    {
        **STYLE,
        "figure.facecolor": NIGHT,
        "axes.facecolor": NIGHT,
        "axes.labelcolor": PALE,
        "axes.edgecolor": "#64798c",
        "text.color": LIGHT,
        "xtick.color": PALE,
        "ytick.color": PALE,
        "grid.color": "#354b61",
    }
)
def movie(report, snapshots, path, smoke=False):
    fields = snapshots["fields"]
    times = snapshots["time_s"] * 1e3
    centers = snapshots["x_m"] * 1e3
    faces = snapshots["faces_m"] * 1e3
    edges = np.linspace(0, centers[0] + centers[-1], len(centers) + 1)
    if fields.shape != (2, len(times), 3, len(centers), len(faces) - 1):
        raise ValueError("Expected two aligned native-grid (T, fs, 1−φ) movies")
    if not np.isfinite(fields).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Movie requires finite fields and strictly increasing frame times")
    temp, sf, vapor = (fields[:, :, i] for i in range(3))
    # Use the native nonuniform faces. Keep the film in view at all times.
    layers = np.flatnonzero(vapor.max(axis=(0, 1, 2)) > 0.05)
    last = layers[-1] + 3 if layers.size else 0
    top = faces[min(len(faces) - 1, max(5, last))]
    t_min, t_max = min(temp.min(), LAMBDA - 0.01), max(temp.max(), LAMBDA + 0.01)
    norms = (
        mpl.colors.FuncNorm(temperature_scale(0.12), vmin=t_min, vmax=t_max),
        mpl.colors.Normalize(0, max(0.01, sf.max())),
        mpl.colors.Normalize(0, 1),
    )
    cmaps = (
        plt.get_cmap("inferno"),
        plt.get_cmap("viridis"),
        mpl.colors.LinearSegmentedColormap.from_list(
            "film", ["#132e4a", "#0f6790", "#45cecf", "#f9f4bf"]
        ),
    )
    fig = plt.figure(figsize=(13.6, 8.3), dpi=100)
    fig.text(0.032, 0.936, "Three-phase boiling in helium", weight="bold", fontsize=20)
    device = "    /    CPU smoke test" if smoke else ""
    fig.text(
        0.032,
        0.894,
        f"He2-3Phase-LWM    /    {report['coarse']}² native grid    /    "
        f"Heated wall at y = 0    /    Tλ = {LAMBDA} K{device}",
        color=PALE,
        fontsize=12,
    )
    clock = fig.text(0.96, 0.932, "", ha="right", fontsize=18, weight="bold")
    meshes = []
    for i, title in enumerate(
        ("Temperature (K)    ·    asinh", "Superfluid fraction", "Vapor fraction")
    ):
        x = 0.207 + 0.261 * i
        fig.text(x, 0.828, title, weight="bold", fontsize=13)
        for row, y in enumerate((0.634, 0.427)):
            ax = fig.add_axes([x, y, 0.231, 0.172])
            ax.grid(False)
            ax.set(ylim=(0, top), xticks=np.linspace(0, edges[-1], 5), yticks=[0, top / 2, top])
            ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.3g"))
            ax.tick_params(labelbottom=bool(row), bottom=bool(row), left=not i, labelleft=not i)
            if not i:
                ax.set_ylabel("y (mm)")
            if row:
                ax.set_xlabel("x (mm)", labelpad=2)
            data = fields[row, :, i]
            mesh = ax.pcolormesh(edges, faces, data[0].T, cmap=cmaps[i], norm=norms[i])
            meshes.append((mesh, data))
        bar_ax = fig.add_axes([x, 0.343, 0.231, 0.014])
        bar = fig.colorbar(mesh, cax=bar_ax, orientation="horizontal")
        bar.ax.minorticks_off()
        ticks = norms[i].inverse(np.linspace(0, 1, 5))
        bar.set_ticks(ticks)
        bar.set_ticklabels([f"{t:.3g}" for t in ticks])
    history = np.asarray(report["sweep"]["time_s"]) * 1e3
    cursors = []
    selected = examples(report["sweep"])
    for row, p in enumerate(selected):
        name = REGIMES[p["regime"]][0]
        if selected[0]["regime"] == selected[1]["regime"]:
            name += "   " + "AB"[row]
        color = ACCENTS[row]
        y = (0.763, 0.556)[row]
        fig.text(0.031, y, name, weight="bold", fontsize=15, color=color)
        fig.text(0.031, y - 0.046, f"{p['q_W_m2'] / 1000:g} kW/m²", fontsize=12)
        fig.text(0.031, y - 0.083, f"ΔP = {p['dp_Pa'] / 1000:g} kPa", fontsize=12, color=PALE)
        ax = fig.add_axes([0.072 + 0.479 * row, 0.077, 0.405, 0.154])
        film = np.asarray(p["film_um"])
        ax.plot(history, film, color=color, lw=1.7)
        ax.set_title(
            f"{name}    /    Film thickness (µm)",
            color=color,
            fontsize=12,
            loc="left",
            pad=8,
            weight="bold",
        )
        ax.set(xlim=(history[0], history[-1]), xlabel="Time (ms)")
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.3g"))
        cursor = ax.axvline(times[0], color=LIGHT, lw=1.1)
        (dot,) = ax.plot([], [], "o", color=color, ms=6.5, mec=LIGHT, clip_on=False)
        cursors.append((cursor, dot, film))

    frames, table = [], palette(cmaps)
    for k, t in enumerate(times):
        clock.set_text(f"{t:.3f} ms")
        for mesh, data in meshes:
            mesh.set_array(data[k].T.ravel())
        for cursor, dot, film in cursors:
            cursor.set_xdata([t, t])
            dot.set_data([t], [film[abs(history - t).argmin()]])
        fig.canvas.draw()
        image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        frames.append(image.quantize(palette=table, dither=0))
    intervals = np.maximum(30, np.rint(6800 * np.diff(times) / np.ptp(times))).astype(int)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=[*intervals.tolist(), 850],
        loop=0,
        optimize=False,
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-cpu", action="store_true")
    args = parser.parse_args()
    root = ROOT / ".scratch/he2_boiling" if args.fast_cpu else ROOT
    src, dst = root / "benchmarks", root / "outputs"
    report = json.loads((src / "he2_boiling_benchmark.json").read_text(encoding="utf-8"))
    if report.get("fast_cpu", args.fast_cpu) != args.fast_cpu:
        raise ValueError("Benchmark and rendering modes disagree")
    dst.mkdir(parents=True, exist_ok=True)
    summary(report, dst / "he2_boiling_summary.png", args.fast_cpu)
    with np.load(src / "he2_boiling_snapshots.npz", allow_pickle=False) as snapshots:
        movie(report, snapshots, dst / "he2_boiling_film.gif", args.fast_cpu)


if __name__ == "__main__":
    main()
