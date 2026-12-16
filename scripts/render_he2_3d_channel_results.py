"""Render the Stage 3 channel figure and GIF from archived physical slices.

Use --fast-cpu to read and write only the CPU smoke-test tree.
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
INK, MUTED, RULE = "#132c46", "#465f76", "#d4e1eb"
BLUE, TEAL, ORANGE = "#344e98", "#00776f", "#c24c17"
METHODS = ("oracle", "lwm", "baseline")
LABELS = ("Oracle", "LWM", "Baseline")
COLORS = (BLUE, TEAL, ORANGE)
STYLE = {
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 10.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": RULE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e1e9f0",
    "grid.linewidth": 0.7,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.frameon": False,
}


def label(fig, x, y, text, *, size=10.5, color=INK, bold=False, ha="left"):
    return fig.text(
        x,
        y,
        text,
        ha=ha,
        va="center",
        color=color,
        fontsize=size,
        weight="bold" if bold else "normal",
    )


def heading(fig, left, y, panel, title, detail):
    label(fig, left, y, panel, size=14, color=TEAL, bold=True)
    label(fig, left + 0.028, y, title, size=13.5, bold=True)
    label(fig, left + 0.443, y, detail, size=10, color=MUTED, ha="right")


def plane(ax, field, edges, cmap, norm):
    """Draw actual x/y or x/z cell footprints, including stretched wall layers."""
    ax.grid(False)
    x = np.linspace(0, 20, field.shape[0] + 1)
    ax.set(xticks=[0, 10, 20], yticks=[0, edges[-1] / 2, edges[-1]])
    return ax.pcolormesh(x, edges, field.T, cmap=cmap, norm=norm, shading="flat")


def scale(fig, mesh, left, y, unit, ticks):
    label(fig, left, y, unit, size=10)
    ax = fig.add_axes([left + 0.087, y - 0.005, 0.23, 0.01])
    bar = fig.colorbar(mesh, cax=ax, orientation="horizontal", ticks=ticks)
    bar.ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.3g"))
    label(fig, left + 0.412, y, "x (mm)", color=MUTED, ha="right", size=10)


def pulse(fig, report, s):
    times = s["pulse_time_s"] * 1e3
    frame = np.argmin(abs(times - 0.34))
    title = f"{times[frame]:.3f} ms    /    mid-plane"
    heading(fig, 0.031, 0.901, "a", "Second sound at 1.90 K", title)
    fields = (s["pulse_xy"][:, frame] - 1.90) * 1e3
    edges = s["pulse_faces"] * 1e3
    peak = max(abs(fields).max(), 1e-9)
    norm = mpl.colors.AsinhNorm(linear_width=0.25 * peak, vmin=-peak, vmax=peak)
    for i, field in enumerate(fields):
        ax = fig.add_axes([0.068 + 0.143 * i, 0.754, 0.117, 0.08])
        mesh = plane(ax, field, edges, "RdBu_r", norm)
        ax.set_title(LABELS[i], size=11, color=COLORS[i], weight="bold")
        if not i:
            ax.set_ylabel("y (mm)")
        else:
            ax.tick_params(left=False, labelleft=False)
    scale(fig, mesh, 0.057, 0.704, "ΔT (mK)", norm.inverse(np.linspace(0, 1, 5)))

    ax = fig.add_axes([0.069, 0.54, 0.197, 0.105])
    ax.set(xlabel="Height y (mm)", xlim=(0, 10), ylabel="Centerline ΔT (mK)")
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    y = (edges[1:] + edges[:-1]) / 2
    label(fig, 0.394, 0.644, "RMSE (mK)", size=9.5, ha="right", color=MUTED)
    label(fig, 0.474, 0.644, "Amplitude", size=9.5, ha="right", color=MUTED)
    for i, (field, key, ls) in enumerate(zip(fields, METHODS, ("-", "--", ":"))):
        ax.plot(y, field[len(field) // 2], color=COLORS[i], ls=ls, lw=2)
        r = report["pulse"]["models"][key]
        row = 0.613 - 0.033 * i
        label(fig, 0.284, row, LABELS[i], color=COLORS[i], bold=True, size=10)
        label(fig, 0.394, row, f"{1e3 * r['temperature_rmse_K']:.3g}", ha="right")
        label(fig, 0.474, row, f"{r['amplitude_retention']:.1%}", ha="right")


def conservation(fig, report):
    n = report["pulse"]["steps"]
    heading(fig, 0.526, 0.901, "b", f"Conservation over {n} steps", "Maximum errors")
    for x, key in zip(
        (0.721, 0.852, 0.969), ("RMS ∇·j (kg/m³/s)", "|ΔE| (J)", r"$\Delta S_\mathrm{irr} \geq 0$")
    ):
        label(fig, x, 0.851, key, color=MUTED, ha="right")
    for i, key in enumerate(METHODS):
        r = report["pulse"]["models"][key]
        y = 0.815 - 0.036 * i
        label(fig, 0.529, y, LABELS[i], color=COLORS[i], bold=True)
        label(fig, 0.721, y, f"{r['max_div_rms']:.2e}", ha="right")
        label(fig, 0.852, y, f"{r['max_energy_error_J']:.2e}", ha="right")
        value = f"{r['positivity_rate']:.2%}" + ("*" if i == 2 else "")
        label(fig, 0.969, y, value, ha="right")
    label(fig, 0.529, 0.706, "* Baseline uses the global calorimetric estimate only.", color=MUTED)
    label(fig, 0.529, 0.656, "Single-trajectory speedup", bold=True, size=11.5)
    label(fig, 0.746, 0.656, "LWM", color=TEAL, bold=True)
    label(fig, 0.799, 0.656, "Baseline", color=ORANGE, bold=True)
    label(fig, 0.969, 0.656, "Oracle = 1×", ha="right", color=MUTED)
    ax = fig.add_axes([0.608, 0.529, 0.357, 0.11])
    timing = report["timing"]
    modes = [k for k in ("eager_single", "graph_single") if k in timing]
    y = -np.arange(len(modes))
    for i, key in enumerate(METHODS[1:], start=1):
        speed = [timing[k][key]["speedup"] for k in modes]
        bars = ax.barh(y + (1.5 - i) * 0.32, speed, height=0.26, color=COLORS[i])
        ax.bar_label(bars, labels=[f"{v:.2f}×" for v in speed], padding=4, size=10)
    ax.set_yticks(y, labels=["Eager", "CUDA Graph"][: len(modes)])
    ax.set_xlim(0, ax.get_xlim()[1] * 1.19)
    ax.grid(False, axis="y")
    ax.tick_params(axis="y", length=0)


def quench(fig, s):
    times = s["dome_time_s"] * 1e3
    volume = s["dome_volume_m3"] * 1e9
    # Cross-sections at the largest observed micro-closure oracle volume.
    frame = int(volume[1].argmax()) if volume[1].max() > 0 else len(times) - 1
    heading(fig, 0.031, 0.451, "c", "He I quench at 2.08 K", f"Mid-plane at {times[frame]:.3f} ms")
    fields = s["dome_xy"][:, frame, 2]
    edges = s["dome_faces"] * 1e3
    peak = max(fields.max(), 1e-9)
    titles = ("Oracle", "Oracle + μ", "LWM", "LWM + μ")
    colors = (BLUE, BLUE, TEAL, TEAL)
    # Limit the vertical view to the near-wall layer, with a common scale.
    hot = np.nonzero(s["dome_xy"][:, frame, 0] >= 2.1768)[-1]
    height = min(10, max(2, np.ceil(1.3 * edges[hot.max() + 1]))) if hot.size else 2
    for i, field in enumerate(fields):
        ax = fig.add_axes([0.068 + 0.105 * i, 0.326, 0.09, 0.072])
        mesh = plane(ax, field, edges, "viridis", mpl.colors.Normalize(0, peak))
        ax.set(ylim=(0, height), yticks=[0, height / 2, height])
        ax.set_title(titles[i], size=10.5, color=colors[i], weight="bold")
        if i:
            ax.tick_params(left=False, labelleft=False)
        else:
            ax.set_ylabel("y (mm)")
    scale(fig, mesh, 0.057, 0.276, "Superfluid $f_s$", np.linspace(0, peak, 5))

    ax = fig.add_axes([0.069, 0.069, 0.284, 0.138])
    ax.set(xlabel="Time (ms)", ylabel="He I volume (mm³)", xlim=(times.min(), times.max()))
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    ax.axvline(times[frame], color=MUTED, ls=":", lw=1.3)
    native = s["dome_native"][:, :, 0] * 1e9
    t = np.linspace(times[0], times[-1], native.shape[1])
    for i, series in enumerate(native):
        ax.step(
            t,
            series,
            where="post",
            label=titles[i],
            color=colors[i],
            ls="--" if i % 2 else "-",
            lw=2,
        )
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1.1), fontsize=10)
    label(fig, 0.363, 0.093, "Solid lines   Vinen", color=MUTED, size=9.5)
    label(fig, 0.363, 0.066, "μ  MicroMacroClosure", color=MUTED, size=9.5)


def inversion(fig, report, s):
    heading(fig, 0.526, 0.451, "d", "25-parameter wall inversion", "16 sensors    /    σ = 0.05 mK")
    maps = np.array([s["q_true"], s["q_adjoint"], s["q_fd"]]) / 1000
    peak = max(maps.max(), 1e-9)
    for i, title in enumerate(("True wall flux", "Adjoint LWM", "FD Oracle")):
        ax = fig.add_axes([0.563 + 0.143 * i, 0.225, 0.117, 0.159])
        edges = np.linspace(0, 20, maps.shape[-1] + 1)
        mesh = plane(ax, maps[i], edges, "inferno", mpl.colors.Normalize(0, peak))
        ax.set_title(title, size=11, weight="bold")
        if not i:
            ax.set_ylabel("z (mm)")
        else:
            ax.tick_params(left=False, labelleft=False)
    scale(fig, mesh, 0.552, 0.177, "$q_w$ (kW/m²)", np.linspace(0, peak, 5))
    inv = report["inverse"]
    label(fig, 0.537, 0.094, f"{inv['speedup']:.2f}×", bold=True, size=21, color=TEAL)
    label(fig, 0.537, 0.055, "FD / adjoint time", color=MUTED, size=10)
    label(fig, 0.866, 0.116, "Relative L₂ error", ha="right", color=MUTED)
    label(fig, 0.969, 0.116, "Wall time", ha="right", color=MUTED)
    for method, title, y in (("adjoint", "Adjoint LWM", 0.082), ("fd", "FD Oracle", 0.049)):
        label(fig, 0.667, y, title, bold=True)
        label(fig, 0.866, y, f"{inv[method + '_relative_l2']:.2%}", ha="right")
        label(fig, 0.969, y, f"{inv[method + '_s']:.3g} s", ha="right")


@mpl.rc_context(STYLE)
def summary(report, s, out):
    fig = plt.figure(figsize=(14.6, 10.8))
    label(fig, 0.031, 0.964, "3D heat transport in liquid ⁴He", bold=True, size=19)
    device = "CPU smoke test" if report["fast_cpu"] else report["gpu"]
    label(
        fig,
        0.969,
        0.964,
        f"He2-3D-Channel-LWM     /     {report['fine_n']}³ → {report['coarse_n']}³     /     {device}",
        color=MUTED,
        ha="right",
        size=12,
    )
    for y in (0.931, 0.483):
        fig.add_artist(Line2D([0.031, 0.969], [y, y], color=RULE))
    pulse(fig, report, s)
    conservation(fig, report)
    quench(fig, s)
    inversion(fig, report, s)
    fig.savefig(out, dpi=300)
    plt.close(fig)


NIGHT, LIGHT, FAINT = "#0b1c32", "#f6f9ff", "#c7d6e4"


def palette(cmaps):
    """Quantize against fixed color ramps so unchanged pixels stay stable."""
    ramps = [cmap(np.linspace(0, 1, 68))[:, :3] for cmap in cmaps]
    ramps.append(np.linspace(mpl.colors.to_rgb(NIGHT), np.ones(3), 48))
    ramps.append([mpl.colors.to_rgb(color) for color in (LIGHT, FAINT, NIGHT, "#647b91")])
    table = Image.new("P", (1, 1))
    table.putpalette(np.rint(np.vstack(ramps) * 255).astype("uint8").tobytes())
    return table


@mpl.rc_context(
    {
        **STYLE,
        "figure.facecolor": NIGHT,
        "axes.facecolor": NIGHT,
        "axes.labelcolor": FAINT,
        "axes.edgecolor": "#647b91",
        "xtick.color": FAINT,
        "ytick.color": FAINT,
    }
)
def movie(report, s, out):
    """Compare two independent oracle experiments on separate physical clocks."""
    wave_time = s["pulse_time_s"] * 1e3
    dome_time = s["dome_time_s"] * 1e3
    wave = [(s["pulse_" + plane_id][0] - 1.90) * 1e3 for plane_id in ("xy", "xz")]
    dome = [s["dome_" + plane_id][1] for plane_id in ("xy", "xz")]
    vortex = [field[:, 1] for field in dome]
    fraction = [field[:, 2] for field in dome]
    wave_max = max(1e-9, *(abs(f).max() for f in wave))
    line_max = max(1.0, *(f.max() for f in vortex))
    fs_max = max(1e-9, *(f.max() for f in fraction))
    # Fixed nonlinear scales keep weak propagating features visible as
    # the source changes by orders of magnitude. Tick labels stay physical.
    norms = (
        mpl.colors.AsinhNorm(linear_width=0.05 * wave_max, vmin=-wave_max, vmax=wave_max),
        mpl.colors.PowerNorm(gamma=0.25, vmin=0, vmax=line_max),
        mpl.colors.Normalize(0, fs_max),
    )
    cmaps = (
        mpl.colors.LinearSegmentedColormap.from_list(
            "wave", ["#dcf8ff", "#20a7d9", "#112944", "#f76e36", "#ffefab"]
        ),
        plt.get_cmap("magma"),
        plt.get_cmap("viridis"),
    )
    fig = plt.figure(figsize=(14.4, 9.6), dpi=100)
    label(
        fig,
        0.04,
        0.951,
        "Second sound and quenching in liquid ⁴He",
        color=LIGHT,
        bold=True,
        size=21,
    )
    source = f"{report['fine_n']}³ Oracle"
    if report["fast_cpu"]:
        source += "    /    CPU smoke test"
    label(fig, 0.96, 0.951, source, color=FAINT, ha="right", size=13)
    label(fig, 0.04, 0.9, "1.90 K    /    Thermal pulse", color=FAINT, size=12)
    label(
        fig, 0.357, 0.9, "2.08 K    /    Local heating with MicroMacroClosure", color=FAINT, size=12
    )
    pulse_clock = label(fig, 0.319, 0.9, "", color=LIGHT, bold=True, ha="right", size=12)
    dome_clock = label(fig, 0.96, 0.9, "", color=LIGHT, bold=True, ha="right", size=12)
    titles = (
        "Second sound   ΔT (mK)",
        "Vortex line density   L (m⁻²)",
        "Superfluid fraction   $f_s$",
    )
    meshes = []
    for i, fields in enumerate((wave, vortex, fraction)):
        x = 0.066 + 0.319 * i
        label(fig, x, 0.837, titles[i], color=LIGHT, bold=True, size=13)
        edges = (s["pulse_faces"] if not i else s["dome_faces"]) * 1e3
        for row, values in enumerate(fields):
            y, h = (0.602, 0.202) if not row else (0.17, 0.38)
            ax = fig.add_axes([x, y, 0.253, h])
            faces = np.linspace(0, 20, len(edges)) if row else edges
            mesh = plane(ax, values[0], faces, cmaps[i], norms[i])
            if row:
                ax.set(xlabel="x (mm)", ylabel="z (mm)")
            else:
                ax.set_ylabel("y (mm)")
                if i:
                    ax.set(ylim=(0, 3), yticks=[0, 1, 2, 3])
            meshes.append((mesh, values, i))
        ax = fig.add_axes([x, 0.097, 0.253, 0.012])
        ticks = norms[i].inverse(np.linspace(0, 1, 5))
        bar = fig.colorbar(mesh, cax=ax, orientation="horizontal", ticks=ticks)
        bar.ax.minorticks_off()
        bar.ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2g"))
    label(
        fig,
        0.04,
        0.031,
        "Top   x–y through heater     /     Bottom   x–z in first liquid layer",
        size=11,
        color=FAINT,
    )
    monitor = label(fig, 0.96, 0.031, "", color=LIGHT, size=11.5, ha="right")
    table = palette(cmaps)
    frames = []
    count = max(len(wave_time), len(dome_time))
    for position in np.linspace(0, 1, count):
        a = round(position * (len(wave_time) - 1))
        b = round(position * (len(dome_time) - 1))
        for mesh, values, i in meshes:
            mesh.set_array(values[b if i else a].T.ravel())
        pulse_clock.set_text(f"{wave_time[a]:.3f} ms")
        dome_clock.set_text(f"{dome_time[b]:.3f} ms")
        volume, peak = s["dome_volume_m3"][1, b] * 1e9, s["dome_peak_K"][1, b]
        monitor.set_text(f"He I volume   {volume:.3g} mm³      /      Peak   {peak:.4f} K")
        fig.canvas.draw()
        frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        frames.append(frame.quantize(palette=table, dither=0))
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=[max(30, round(6700 / count))] * (count - 1) + [900],
        loop=0,
        optimize=False,
    )
    plt.close(fig)


@mpl.rc_context(STYLE)
def native_check(root, report, s, out):
    """Replay the coarse quench on CPU to diagnose ringing in the fine-grid slices.

    The GPU archive stores native statistics, but its coarse images have already
    passed through the spectral decoder. Check the replay against those statistics
    before plotting native cells. Keep the original two GPU figures intact.
    """
    import socket
    import sys

    if socket.gethostname().lower().startswith("login"):
        raise SystemExit("Run the checkpoint replay locally or on a scheduled compute node")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "benchmarks"))
    from run_he2_3d_channel_bench import (
        PARENT,
        He2Channel3DLWM,
        MicroMacroClosure,
        T_LAMBDA,
        equilibrium,
        grids,
        integral,
        properties,
        sha,
        spot,
        torch,
    )

    torch.set_num_threads(1)
    params = torch.load(
        root / "checkpoints/he2_3d_channel.pt", weights_only=True, map_location="cpu"
    )
    if sha(PARENT) != params["closure_sha256"]:
        raise ValueError("Stage 2 closure differs from the GPU run")
    fine, g, codec, dt, _ = grids("cpu", report["fast_cpu"], quench=True)
    cfg = report["dome"]
    model = He2Channel3DLWM(g, dt, width=params["width"])
    model.load_state_dict(params["lwm"])
    model.eval().requires_grad_(False)
    ckpt = torch.load(PARENT, weights_only=True, map_location="cpu")
    closure = MicroMacroClosure(**ckpt["config"])
    closure.load_state_dict(ckpt["closure"])
    closure.eval().requires_grad_(False)
    q = codec.flux(spot(fine, [cfg["flux_peak_W_m2"]], [(0.01, 0.01)], [cfg["sigma_m"]]))
    bath = g.x.new_full((1, 1, 1, 1), cfg["bath_K"])
    frame = int(s["dome_volume_m3"][1].argmax())
    time = s["dome_time_s"][frame]
    step = round(time / dt)
    rows = []
    for i, option in enumerate((None, closure)):
        model.closure = option
        u = equilibrium(g, bath, lines=cfg["initial_lines_m2"])
        records = []
        for k in range(step + 1):
            if k:
                u, _ = model.step(u, q, bath, xi_w=cfg["xi_w"])
            t = u[:, 6]
            records.append([integral(g, t >= T_LAMBDA).item(), t.max().item(), t.min().item()])
        native = s["dome_native"][i + 2, : step + 1]
        replay = np.asarray(records)
        np.testing.assert_allclose(replay[:, 0], native[:, 0], atol=1e-20, rtol=0)
        np.testing.assert_allclose(replay[:, 1:], native[:, [2, 4]], atol=1e-8, rtol=0)
        fs = properties(t[0, :, :, g.nz // 2]).f_s.numpy()
        rows.append((s["dome_xy"][i, frame, 2], fs, s["dome_xy"][i + 2, frame, 2]))

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.2))
    fig.subplots_adjust(left=0.084, right=0.975, bottom=0.225, top=0.787, hspace=0.38, wspace=0.16)
    label(fig, 0.046, 0.937, "Superfluid fraction near the heater", size=18, bold=True)
    label(
        fig,
        0.973,
        0.937,
        f"2.08 K     /     {1e3 * time:.3f} ms     /     nearest mid-plane",
        ha="right",
        color=MUTED,
    )
    titles = (
        f"Oracle   ·   {fine.nx}³",
        f"LWM   ·   {g.nx}³ native",
        f"LWM   ·   decoded to {fine.nx}³",
    )
    norm = mpl.colors.Normalize(0, max(x.max() for row in rows for x in row))
    for i, row in enumerate(rows):
        for j, field in enumerate(row):
            ax = axes[i, j]
            if not i:
                ax.set_title(titles[j], color=BLUE if not j else TEAL, weight="bold", pad=10)
            edges = g.faces.numpy() * 1e3 if j == 1 else s["dome_faces"] * 1e3
            mesh = plane(ax, field, edges, "viridis", norm)
            ax.set(
                xlim=(5, 15), ylim=(0, 1.5), xticks=[5, 7.5, 10, 12.5, 15], yticks=[0, 0.5, 1, 1.5]
            )
            if j:
                ax.tick_params(left=False, labelleft=False)
            else:
                ax.set_ylabel(("MicroMacroClosure" if i else "Vinen") + "\ny (mm)")
            if i:
                ax.set_xlabel("x (mm)")
    cax = fig.add_axes([0.102, 0.067, 0.235, 0.023])
    fig.colorbar(mesh, cax=cax, orientation="horizontal")
    label(fig, 0.057, 0.078, "$f_s$", bold=True)
    label(
        fig,
        0.395,
        0.092,
        "The bright band appears after interpolation. The center column shows native cells.",
        size=10.5,
    )
    label(
        fig,
        0.395,
        0.049,
        "CPU replay checked against GPU volumes and temperature extrema. All panels share one scale.",
        size=10,
        color=MUTED,
    )
    fig.savefig(out, dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-cpu", action="store_true")
    parser.add_argument(
        "--native-check",
        action="store_true",
        help="Render only a separate native vs decoded slice check using the checkpoint",
    )
    args = parser.parse_args()
    root = ROOT / ".scratch/he2_3d_cpu" if args.fast_cpu else ROOT
    src, dst = root / "benchmarks", root / "outputs"
    report = json.loads((src / "he2_3d_channel_benchmark.json").read_text(encoding="utf-8"))
    if report["fast_cpu"] != args.fast_cpu:
        raise ValueError("Benchmark and rendering modes disagree")
    dst.mkdir(parents=True, exist_ok=True)
    with np.load(src / "he2_3d_channel_snapshots.npz", allow_pickle=False) as snapshots:
        data = dict(snapshots)
    if args.native_check:
        native_check(root, report, data, dst / "he2_3d_channel_native.png")
        return
    summary(report, data, dst / "he2_3d_channel_summary.png")
    movie(report, data, dst / "he2_3d_channel_quench.gif")


if __name__ == "__main__":
    main()
