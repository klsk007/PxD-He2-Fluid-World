# PxD-He2-Fluid-World

[![arXiv](https://img.shields.io/badge/arXiv-2612.24987-b31b1b.svg)](https://arxiv.org/abs/2612.24987)

> **Paper**: Xin Chen, *Don't Open the Box: Evolving Matter in Latent Space with Self-Consistent Electro-Atomic World Models*, [arXiv:2612.24987](https://arxiv.org/abs/2612.24987) (2026).

**Thermodynamically Consistent Multiscale World Models for Liquid & Superfluid $^4\mathrm{He}$ Hydrodynamics, Wall Heat Transfer, Boiling, Kapitza Conductance, and 3D Quantum–Classical Turbulence.**

---

## Animated Cryogenic Simulation Gallery

### 1. Three-Phase He II ↔ He I ↔ Vapor Film Boiling (`235×` Lower Temperature Error)
![Three-Phase He II Film Boiling Animation](outputs/he2_boiling_film.gif)

### 2. Microscopic Adsorbed Solidified-He Layering & Kapitza Conductance Anomaly (`209×` Jump)
![Microscopic Kapitza Conductance Interface Animation](docs/assets/he2_kapitza_interface_autoplay.gif)

### 3. 3D Two-Way Coupled Quantum–Classical Thermal Counterflow Turbulence (`T1 → T2`, `47.97×` Speedup)
![3D Two-Way Counterflow Turbulence Animation](outputs/he2_counterflow_3d_t2.gif)

### 4. 3D Cross-$\lambda$ Cooling Channel Quench & 25-Parameter Wall Heat-Flux Inversion (`78.96×` Adjoint Speedup)
![3D Cross-Lambda Channel Quench Animation](outputs/he2_3d_channel_quench.gif)

---

Built on three structure-preserving pillars:
1. **Inference-time `PxD-SCF` Variational Elliptic Projection + Zero-Unroll Sternheimer Implicit Adjoint** (enforcing $\nabla\cdot\mathbf{j} = 0$ and variable-density phase-change dilatation to machine precision on non-periodic stretched wall grids);
2. **Symmetric Reversible–Irreversible O–S–O Splitting with Exact Energy/Entropy Ledgers** ($\Delta S_{\mathrm{irr}} \ge 0$ guaranteed locally at every step, zero artificial numerical diffusion on second-sound thermal waves);
3. **Bottom-Up Quantum-to-Continuum Scale Bridging** directly connecting nonlocal Orsay–Trento roton-calibrated quantum $^4\mathrm{He}$ (`OTGPE + SPGPE`) to macroscopic cryogenic wall heat transfer.

All GPU benchmarks below were executed in FP64 on **NVIDIA L40** GPUs with SHA-256-verified archives and apples-to-apples matched-parameter unconstrained baselines.

---

## Overview of All 7 Milestones

| Track | Package | Spec | Key GPU-Measured Results (NVIDIA L40, FP64) | Summary Figure |
|---|---|---|---|---|
| **Milestone 1 · 2D He II Wall Heat Transfer** | `pxd_md_world.he2_wall_ht` | [SPEC](HE2_WALL_HEAT_TRANSFER_SPEC.md) | Temperature RMSE **0.0635 mK** (5.1× lower than baseline), GM exponent **2.99954** (exact 3.0), 1,024-step div **$7.53\times 10^{-13}$**, energy **$1.37\times 10^{-13}\ \mathrm{J/m}$**, 100% $\Delta S_{\mathrm{irr}}\ge 0$, **15.33×** batch speedup | [Summary PNG](outputs/he2_wall_ht_summary.png) · [GIF](outputs/he2_wall_ht_counterflow.gif) |
| **Milestone 2 · Cross-$\lambda$ He II $\leftrightarrow$ He I (`32²`) & Sensor Inversion** | `pxd_md_world.he2_wall_ht` | [SPEC](HE2_CROSS_LAMBDA_INVERSE_SPEC.md) | Second-sound speed error **4.43% → 0.67%**, relative $L_2(\Delta T)$ **8.59%**, vortex peak MAE **1.34%**; 29/144 true $T_\lambda$ quench crossings (11/12 Oracle match, 42 µs onset MAE); 9 µm noisy hot-spot inversion | [Summary PNG](outputs/he2_cross_lambda_summary.png) · [GIF](outputs/he2_cross_lambda_quench.gif) |
| **Milestone 3 · Micro-to-Macro Closure (`OTGPE+SPGPE` → HVBK)** | `pxd_md_world.he2_wall_ht` | [SPEC](HE2_MULTISCALE_CLOSURE_SPEC.md) | 1,320 `128²` microscopic trajectories (66,000 windows); wall roughness drops $v_c$ from **95 → 55–60 m/s**; 243-param `MicroMacroClosure` cuts held-out GM drag MAE **16.2×**; shifts macroscopic quench flux by $+4\text{–}5\ \mathrm{kW/m^2}$ | [Summary PNG](outputs/he2_multiscale_summary.png) · [GIF](outputs/he2_multiscale_bridge.gif) |
| **Milestone 4 · 3D Cross-$\lambda$ Channel (`48³ → 16³`) & 25-D Adjoint Inversion** | `pxd_md_world.he2_wall_ht` | [SPEC](HE2_3D_CHANNEL_SPEC.md) | 3D RMSE **6.01 µK** (9.4× lower than baseline), 512-step div **$3.53\times 10^{-14}$**, energy **$7.24\times 10^{-16}\ \mathrm{J}$**, **78.16×** batch-8 speedup; **78.96× faster** 25-parameter 2D wall heat-flux map inversion (14.41 s vs 1,137.95 s FD Oracle) | [Summary PNG](outputs/he2_3d_channel_summary.png) · [GIF](outputs/he2_3d_channel_quench.gif) |
| **Flagship #1 · Three-Phase He II $\leftrightarrow$ He I $\leftrightarrow$ Vapor Film Boiling** | `pxd_md_world.he2_boiling` | [SPEC](HE2_THREE_PHASE_BOILING_SPEC.md) | Temp RMSE **0.0201 K vs 4.720 K** (235× better), $\phi$ RMSE **0.0080 vs 0.564**, **0%** bound violations, **$5.15\times 10^{-13}\ \mathrm{J/m}$** sensible+latent ledger, 0 µs onset error, 48-point Silent/Noisy regime map (11/12 Oracle match) | [Summary PNG](outputs/he2_boiling_summary.png) · [GIF](outputs/he2_boiling_film.gif) |
| **Flagship #2 · Microscopic Kapitza Thermal Conductance Anomaly** | `pxd_md_world.he2_kapitza` | [SPEC](HE2_KAPITZA_ANOMALY_SPEC.md) | Spontaneous 3-layer adsorbed solidified-He layering ($\bar{\rho}/\rho_0 = 3.411$) yields **209×** conductance jump over bare flat wall; roughness raises roton spectral share (1.47% → 2.59%) while reducing layering (−19.5% net $h_K$); **0%** Second-Law violations vs 5/24 for MLP | [Summary PNG](outputs/he2_kapitza_summary.png) · [GIF](outputs/he2_kapitza_interface.gif) |
| **Flagship #3 · 3D Two-Way Coupled Quantum–Classical Counterflow (T1 → T2)** | `pxd_md_world.he2_counterflow_3d` | [SPEC](HE2_3D_COUNTERFLOW_T1T2_SPEC.md) | `48³ → 16³` two-way GPE–NS: 200-step norm **$4.44\times 10^{-15}$**, div **$2.49\times 10^{-16}$**, total momentum **$2.06\times 10^{-13}$**, **47.97×** batch-8 speedup; reproduces normal-fluid enstrophy surge & undriven (+0.678) vs high-drive (−0.367) vorticity correlation | [Summary PNG](outputs/he2_counterflow_3d_summary.png) · [GIF](outputs/he2_counterflow_3d_t2.gif) |

---

## Visual Highlights

### 1. 3D Cross-$\lambda$ Cooling Channel & 25-Parameter Wall Inversion (78.96× Adjoint Speedup)
![3D Channel Summary](outputs/he2_3d_channel_summary.png)

### 2. Three-Phase He II ↔ He I ↔ Vapor Film Boiling & Silent/Noisy Regimes
![Three-Phase Boiling Summary](outputs/he2_boiling_summary.png)

### 3. Microscopic Adsorbed Solidified-He Layering & Kapitza Conductance Anomaly
![Kapitza Anomaly Summary](outputs/he2_kapitza_summary.png)

### 4. 3D Two-Way Coupled Quantum–Classical Thermal Counterflow Turbulence
![3D Counterflow Turbulence Summary](outputs/he2_counterflow_3d_summary.png)

---

## Quick Start & Verification

```bash
pip install -e .
pytest -q
```

All 7 test suites (`tests/test_he2_*.py`) run deterministically on CPU and verify:
- Donnelly–Barenghi & cross-$\lambda$ $^4\mathrm{He}$ thermophysical properties, second-sound speed $c_2(T)$, London fountain pressure, and Gorter–Mellink $q \propto (\nabla T)^{1/3}$ scaling;
- Non-periodic & variable-density `PxD-SCF` elliptic projection ($\|\nabla\cdot\mathbf{j}\| < 10^{-10}$) and zero-unroll Sternheimer implicit adjoint (`torch.autograd.gradcheck`);
- Strict local nonnegative entropy production ($\Delta S_{\mathrm{irr}} \ge 0$), sensible+latent energy ledger, phase boundedness $\phi \in [0, 1]$, and exact 3D two-way momentum conservation;
- Microscopic NVE wall–fluid conservation, spontaneous solidified-He layering, and Clausius monotonicity of `KapitzaInterfaceLWM`.

Each GPU benchmark script in `benchmarks/run_he2_*.py` also supports `--fast-cpu` for fast local smoke runs.
