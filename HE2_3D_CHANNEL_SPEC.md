# HE2_3D_CHANNEL_SPEC.md · Stage 3 Upgrade: 3D Cross-$\lambda$ Superfluid $^4\mathrm{He}$ Cooling Channel World Model (`He2-3D-Channel-LWM`) & High-Dimensional Adjoint Inversion

## 1. Mission & Scientific Objective

Build **Stage 3 (Milestone 4)** of `pxd_md_world.he2_wall_ht` in `G:\antigravity\MD World Model`: a **full 3D cross-$\lambda$ superfluid/liquid $^4\mathrm{He}$ cooling channel world model (`He2-3D-Channel-LWM`)** integrating every validated pillar from Milestones 1–3 (`properties_cross_lambda`, 3D `PxD-SCF` non-periodic elliptic projection + Sternheimer implicit adjoint, 3D O–S–O reversible–irreversible entropy ledger, and optional Stage 2 `MicroMacroClosure`).

Stage 3 unlocks two decisive breakthroughs that 2D could not achieve:
1. **True Single-Trajectory 3D GPU Speedup ($> 20\times$) via $27\times$ Spatial Compression (`48³ → 16³`)**:
   - In 3D cooling channel geometry $(x, y, z) \in [0, L_x) \times [0, H] \times [0, L_z)$ (periodic in $x, z$, wall-clustered stretched finite-volume grid in $y$), a fine `48³` HVBK–Vinen cross-$\lambda$ Oracle ($110,592$ voxels $\times 8$ fields) saturates an NVIDIA L40 GPU even at `batch=1`.
   - Compressing to a `16³` (or `24³`) coarse latent channel ($27\times$ fewer voxels) with macro-step $\Delta\tau = 8\text{–}10\times \Delta t_{\mathrm{oracle}}$ achieves **$> 20\times$ synchronized single-trajectory speedup** while preserving machine-precision 3D mass-flux divergence ($\|\nabla\cdot\mathbf{j}\|_{\mathrm{rms}} < 10^{-11}$), global energy ledger ($< 10^{-11}\ \mathrm{J}$), 100% nonnegative local entropy production ($\Delta S_{\mathrm{irr}} \ge 0$), and faithful 3D hemispherical second-sound wavefronts + 3D cross-$\lambda$ He I quench domes!
2. **High-Dimensional 2D Wall Heat-Flux Map Inversion ($P = 25$ Parameters) Where Sternheimer Adjoint Crushes Finite Differences**:
   - In Stage 1, 3-parameter inversion favored batched finite differences ($4$ forward passes).
   - In 3D, recovering an **arbitrary 2D spatial wall heat-flux map** $q_w(x, z)$ expanded in a $P = 25$-parameter 2D Fourier/RBF basis from sparse 3D remote temperature sensors requires $P + 1 = 26$ forward 3D solves per gradient for finite differences, whereas **3D `He2-3D-Channel-LWM` + Sternheimer implicit adjoint** computes the exact $25$-dimensional gradient in **1 forward + 1 adjoint pass** — demonstrating both high spatial reconstruction accuracy AND a decisive wall-clock speedup over finite-difference Oracle inversion!

### Strict Non-Modification & Compatibility Boundaries
- **DO NOT** modify any file inside `upstream/`.
- **Keep ALL 200 existing tests 100% intact and passing!** Add Stage 3 cleanly in additive modules (`elliptic_scf_3d.py`, `oracle_3d_channel.py`, `integrator_3d.py`, `baseline_3d.py`, `inverse_3d.py`) and additive tests (`tests/test_he2_3d_channel.py`).

---

## 2. 3D Channel Discretization & `PxD-SCF` Elliptic Projection (`elliptic_scf_3d.py`)

Domain: 3D cryogenic cooling channel $(x, y, z) \in [0, L_x) \times [0, H] \times [0, L_z)$ (default $L_x = L_z = 0.02\ \mathrm{m}$, $H = 0.01\ \mathrm{m}$; periodic in $x, z$, solid heated bottom wall at $y = 0$, cooled isothermal bath wall at $y = H$).
- **Exact 3D Non-Periodic Elliptic Projection (`EllipticProjection3D`)**:
  - Solve $\nabla\cdot(\alpha\,\nabla p) = \nabla\cdot\mathbf{j}^*$ with homogeneous Neumann wall BCs $\left.\partial_y p\right|_{y=0,H} = 0$ on the stretched-$y$ / periodic-$(x,z)$ staggered finite-volume grid.
  - Preconditioner: exact 2D FFT in $(x, z)$ + batched exact/tridiagonal inverse in $y$ (exact in 1 pass for constant $\alpha$, and rapid PCG convergence for variable $\alpha(\mathbf{r})$!).
  - **Zero-Unroll 3D Sternheimer Implicit Adjoint**: custom `torch.autograd.Function` verified by `torch.autograd.gradcheck` on small 3D grids!

---

## 3. 3D Cross-$\lambda$ Oracle, `He2-3D-Channel-LWM` & 3D Baseline

### 3.1 3D Cross-$\lambda$ HVBK–Vinen Oracle (`oracle_3d_channel.py`)
- State: $\mathbf{v}_n = (v_{n,x}, v_{n,y}, v_{n,z})$, $\mathbf{v}_s = (v_{s,x}, v_{s,y}, v_{s,z})$, temperature $T(x,y,z,t)$, vortex-line density $L(x,y,z,t) \ge 0$ (8 scalar fields per voxel).
- Reuses `properties_cross_lambda.py` ($1.30\text{–}4.20\ \mathrm{K}$ smooth He II $\leftrightarrow$ He I transition) and optional Stage 2 `MicroMacroClosure` (`closure=None` default).
- Exact 3D wall boundary conditions at $y = 0$ for arbitrary 2D heat-flux map $q_w(x, z, t) \ge 0$:
  - Zero net mass flux $j_y(x, 0, z) \equiv 0$, no-slip $(v_{n,x}, v_{n,z})|_{y=0} = (0, 0)$, smooth cross-$\lambda$ partition between counterflow injection $\alpha_{\mathrm{sf}} q_w$ and He I Fourier conduction $(1 - \alpha_{\mathrm{sf}}) q_w$, and Kapitza wall temperature $T_w(x, z, t)$.

### 3.2 3D Thermodynamically Consistent World Model (`integrator_3d.py`) & Baseline (`baseline_3d.py`)
- **`He2Channel3DLWM`**: 3D wall-preserving hybrid 2D-FFT-$(x,z)$ + stretched-$y$ autoencoder/restriction (`48³ → 16³` or `24³`) + 3D O–S–O reversible–irreversible entropy-ledger integrator + 3D `PxD-SCF` pressure projection + optional Stage 2 `MicroMacroClosure`.
- **`Unconstrained3DBaseline`**: Matched-parameter 3D neural PDE residual baseline on the exact same coarse 3D grid and macro-step $\Delta\tau$ (without O–S–O entropy ledger or 3D `PxD-SCF` projection) for fair ablation.

### 3.3 High-Dimensional 3D Sensor Inversion (`inverse_3d.py`)
- Parameterize an unknown 2D wall heat-flux map $q_w(x, z) \ge 0$ on the bottom wall via a **$P = 25$-parameter** smooth 2D basis (e.g., $5 \times 5$ nonnegative RBF/cosine basis representing arbitrary multi-hotspot / asymmetric wall heating!).
- Place sparse 3D remote temperature sensors (e.g., $4 \times 4 = 16$ sensors at $y = 0.5 H$ with $0.05\ \mathrm{mK}$ Gaussian noise).
- Recover all $P = 25$ parameters via L-BFGS / Adam using **3D `He2-3D-Channel-LWM` + Sternheimer implicit adjoint**, and benchmark both reconstruction RMSE and wall-clock time directly against **finite-difference 3D Oracle inversion** ($26$ forward solves per step)!

---

## 4. Verification Suite (`tests/test_he2_3d_channel.py`)

Fast, deterministic CPU unit tests (`pytest -q` runs in $< 20\ \mathrm{s}$) verifying:
1. **3D `PxD-SCF` Elliptic Projection & Sternheimer `gradcheck`**:
   - Projected 3D mass flux satisfies $\|\nabla\cdot\mathbf{j}\|_{\infty} < 10^{-10}$ (`float64`) and $\left.\partial_y p\right|_{y=0,H} = 0$.
   - `torch.autograd.gradcheck` confirms 3D Sternheimer implicit adjoint matches finite differences to $< 10^{-6}$.
2. **3D Hemispherical Second-Sound Propagation & Zero-Net-Mass-Flux Wall**:
   - Launch a localized 3D wall heat pulse on a small CPU 3D channel ($12^3$ or $16^3$): verify isotropic $(x, z)$ symmetry, second-sound wave propagation consistent with $c_2(T_0)$, and $|j_y(x, 0, z)| < 10^{-11}$.
3. **3D Cross-$\lambda$ Quench Dome & `MicroMacroClosure` Compatibility**:
   - Verify stable 3D $T > T_\lambda$ crossing ($f_s \to 0$ at the hot-spot center while surrounding fluid remains He II), both with `closure=None` and with Stage 2 `MicroMacroClosure`.
4. **3D Conservation & High-Dimensional Adjoint Gradient Check**:
   - Over 100 steps on CPU, `He2Channel3DLWM` maintains $\|\nabla\cdot\mathbf{j}\|_{\mathrm{rms}} < 10^{-11}$, global energy ledger error $< 10^{-11}\ \mathrm{J}$, and 100% nonnegative local entropy production.
   - Verify exact multi-step gradient w.r.t. the 25-parameter wall heat-flux map matches central finite differences to $< 10^{-4}$ relative error!

---

## 5. GPU Training, 3D Speedup, Quench Dome & High-D Inversion Benchmark (`benchmarks/run_he2_3d_channel_bench.py`)

Execute on **`hpc-cluster` GPU cluster** (`jsub -q gpu -gpgpu 1`, dedicated subfolder `/path/to/hpc_home/running/PxD_MD_World_v010_he2_3d_channel/`, strictly following `HPC_HYD81_300K_SPEC.md`, plus `--fast-cpu` local flag):
1. **Benchmark A (3D Accuracy, Conservation & Single-Trajectory GPU Speedup)**:
   - Train `16³` `He2-3D-Channel-LWM` and matched-parameter `16³` `Unconstrained3DBaseline` on `48³` 3D Oracle trajectories (macro-step $\Delta\tau = 8\text{–}10\times \Delta t_{\mathrm{oracle}}$).
   - Report held-out 3D hemispherical pulse temperature RMSE, wavefront amplitude retention, 512-step mass-flux divergence, global energy-ledger error, entropy positivity rate, and **synchronized single-trajectory + batched wall-clock speedup on NVIDIA L40** (both eager and CUDA Graph!).
2. **Benchmark B (3D Cross-$\lambda$ Quench Dome with Stage 2 `MicroMacroClosure`)**:
   - At $T_0 = 2.08\ \mathrm{K}$, simulate a strong 3D localized hot spot crossing $T_\lambda = 2.1768\ \mathrm{K}$: track 3D He I quench-dome volume $V_{\mathrm{HeI}}(t)$, lateral radius $R_{\mathrm{quench}}(t)$, peak temperature, and compare empirical Vinen/GM vs. Stage 2 `MicroMacroClosure` against `48³` 3D Oracle!
3. **Benchmark C (25-Parameter 2D Wall Heat-Flux Map Inversion: Adjoint vs. Finite-Difference Oracle)**:
   - Recover unseen multi-hotspot / asymmetric 2D wall heat-flux maps $q_w(x, z)$ ($P = 25$ parameters) from 16 noisy 3D remote sensors ($\sigma_{\mathrm{noise}} = 0.05\ \mathrm{mK}$), reporting both 2D map relative $L_2$ error and **wall-clock speedup of 3D Sternheimer Adjoint over Finite-Difference 3D Oracle**!

---

## 6. Deliverables

1. Additive modules in `src/pxd_md_world/he2_wall_ht/`:
   - `elliptic_scf_3d.py`
   - `oracle_3d_channel.py`
   - `integrator_3d.py`
   - `baseline_3d.py`
   - `inverse_3d.py`
   - (clean exports added to `__init__.py` without modifying existing Milestone 1–3 behavior).
2. `tests/test_he2_3d_channel.py` (all new + all 200 existing tests passing via `pytest -q`, zero `ruff` errors).
3. `benchmarks/run_he2_3d_channel_bench.py` + `benchmarks/he2_3d_channel_benchmark.json` + `checkpoints/he2_3d_channel.pt` + `benchmarks/hpc/he2_3d_channel.sh`.
4. `scripts/render_he2_3d_channel_results.py` producing:
   - `outputs/he2_3d_channel_summary.png` (4-panel publication figure: (a) 3D hemispherical second-sound mid-plane slice & centerline profile: `48³` Oracle vs `16³` `He2-3D-Channel-LWM` vs 3D Baseline, (b) 512-step 3D mass divergence, energy ledger, entropy positivity & single-trajectory GPU speedup bar chart, (c) 3D cross-$\lambda$ He I quench-dome evolution $V_{\mathrm{HeI}}(t)$ & cross-section $f_s(x,y,z_0)$ with empirical vs `MicroMacroClosure` comparison, (d) 25-parameter 2D wall heat-flux map inversion: true vs Sternheimer-adjoint reconstructed $q_w(x,z)$ + wall-clock speedup vs FD Oracle).
   - `outputs/he2_3d_channel_quench.gif` (animated 3D orthogonal slices $(x,y)$ and $(x,z)$ showing hemispherical second-sound wave, 3D vortex dome $L$, and He II $\to$ He I quench dome $f_s \to 0$).
5. Append a concise, honest Milestone 4 (3D Channel & High-D Inversion) section to `README.md`.
6. Do **NOT** commit or push to git.
