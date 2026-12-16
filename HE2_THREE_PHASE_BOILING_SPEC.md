# HE2_THREE_PHASE_BOILING_SPEC.md · Flagship Problem #1: Unified Three-Phase He II $\leftrightarrow$ He I $\leftrightarrow$ Vapor Film-Boiling World Model (`He2-3Phase-LWM`)

## 1. Mission & Scientific Objective

Build a self-contained subpackage **`pxd_md_world.he2_boiling`** in `G:\antigravity\MD World Model` tackling the #1 engineering safety bottleneck in cryogenic superconducting magnets and SRF cavities: **transient pulsed three-phase heat transfer in liquid $^4\mathrm{He}$ (He II superfluid $\leftrightarrow$ He I normal liquid $\leftrightarrow$ He vapor film boiling)** and the classic **Silent vs. Noisy Film-Boiling bistable transition**.

This extends our validated cross-$\lambda$ He II $\leftrightarrow$ He I solver (`pxd_md_world.he2_wall_ht`) into a **thermodynamically consistent three-phase diffuse-interface world model (`He2-3Phase-LWM`)** that proves three things quantitatively:
1. **Unified Three-Stage Quench-to-Boiling Physics**:
   - Under a strong localized wall heat pulse $q_w(x,t)$, capture in one continuous simulation:
     1. **Stage I (He II Counterflow)**: Ultra-efficient superfluid heat removal ($T < T_\lambda = 2.1768\ \mathrm{K}$);
     2. **Stage II (He I Post-$\lambda$ Layer)**: Local collapse of superfluid fraction $f_s \to 0$ and onset of Fourier conduction ($T_\lambda \le T < T_{\mathrm{sat}}(P)$);
     3. **Stage III (Vapor Film Boiling)**: Local flash vaporization once $T > T_{\mathrm{sat}}(P)$, forming an insulating helium vapor layer ($\phi \to 0$) with a sharp jump in wall thermal resistance and wall temperature runaway!
2. **Variable-Density `PxD-SCF` Elliptic Projection + Phase-Change Expansion**:
   - Because liquid-to-vapor density varies strongly across the moving phase interface ($\rho(\phi) = \phi \rho_l + (1 - \phi)\rho_v$, density ratio $\rho_l / \rho_v \approx 7.4$ at $4.2\ \mathrm{K}$ and up to $20\text{–}30$ at sub-atmospheric pressures), the pressure Poisson equation $\nabla\cdot\left(\frac{1}{\rho(\phi)}\nabla p\right) = \frac{1}{\Delta t}\left(\nabla\cdot\mathbf{u}^* - \dot{m}\left(\frac{1}{\rho_v} - \frac{1}{\rho_l}\right)\right)$ has **spatially varying coefficients** and cannot be diagonalized by FFT!
   - Our variable-coefficient `PxD-SCF` PCG projection + Sternheimer implicit adjoint enforces exact mass conservation with phase-change dilatation to $< 10^{-10}$, while our O–S–O ledger strictly tracks **sensible + latent heat** and **nonnegative entropy production** ($\Delta S_{\mathrm{irr}} \ge 0$).
3. **Silent vs. Noisy Film-Boiling Regime Discovery**:
   - Sweep wall heat flux $q_w$ and hydrostatic subcooling / bath pressure $\Delta P = P - P_{\mathrm{sat}}(T_0)$ (bath immersion depth $h_{\mathrm{bath}}$) using accelerated `He2-3Phase-LWM` rollouts to map the **Silent (quasi-steady smooth vapor film) vs. Noisy (self-sustained periodic film collapse/regrowth oscillation) film-boiling phase diagram**, quantifying boiling onset time $t_{\mathrm{boil}}(q_w, \Delta P)$, vapor-film oscillation amplitude, and dominant frequency $f_{\mathrm{osc}}$ cross-validated against the fine-grid three-phase Oracle!

### Strict Non-Modification & Compatibility Boundaries
- **DO NOT** modify any file inside `upstream/`.
- **Keep ALL 217 existing tests 100% intact and passing!** Put all new code cleanly in `src/pxd_md_world/he2_boiling/` (importing read-only helpers from `pxd_md_world.he2_wall_ht` as needed) and `tests/test_he2_boiling.py`.

---

## 2. Three-Phase $^4\mathrm{He}$ Properties & Diffuse-Interface Oracle

### 2.1 Three-Phase Saturated Properties (`properties_3phase.py`)
- Reuse `properties_cross_lambda.py` for liquid $^4\mathrm{He}$ ($1.30\ \mathrm{K} \le T \le 4.22\ \mathrm{K}$, smoothly spanning He II and He I).
- Add smooth, `torch`-differentiable saturated vapor properties & Clausius–Clapeyron saturation curve $T_{\mathrm{sat}}(P)$:
  - Anchors: $T_{\mathrm{sat}}(2.30\ \mathrm{kPa}) = 1.90\ \mathrm{K}$, $T_{\mathrm{sat}}(5.04\ \mathrm{kPa}) = 2.177\ \mathrm{K}$, $T_{\mathrm{sat}}(24.0\ \mathrm{kPa}) = 3.00\ \mathrm{K}$, $T_{\mathrm{sat}}(101.3\ \mathrm{kPa}) = 4.222\ \mathrm{K}$.
  - Vapor density $\rho_v(P)$ (e.g. $16.9\ \mathrm{kg/m^3}$ at $4.22\ \mathrm{K}$, smoothly capped at a numerically stable density ratio $\rho_l/\rho_v \in [7.4, 25]$ across sub-atmospheric regimes while keeping exact latent heat $h_{fg}(T) \approx 20.7\text{–}23.6\ \mathrm{kJ/kg}$, vapor conductivity $k_v \approx 0.0095\ \mathrm{W/(m\cdot K)}$, vapor viscosity $\eta_v \approx 1.15\times 10^{-6}\ \mathrm{Pa\cdot s}$, surface tension $\sigma_{\mathrm{st}} = 3.0\times 10^{-4}\ \mathrm{N/m}$).
  - Mixture properties via smooth phase-field $\phi \in [0, 1]$ ($\phi = 1$ liquid, $\phi = 0$ vapor): $\rho(\phi, T) = \phi \rho_l(T) + (1-\phi)\rho_v(P)$, $k(\phi, T) = \phi k_{\mathrm{HeI}}(T) + (1-\phi) k_v$, $\eta(\phi, T) = \phi \eta_l(T) + (1-\phi)\eta_v$, and effective superfluid fraction $f_{s,\mathrm{eff}}(\phi, T) = \phi\,f_s(T)$ (strictly zero in vapor AND above $T_\lambda$!).

### 2.2 Three-Phase Diffuse-Interface Oracle (`oracle_3phase_boiling.py`)
Domain: 2D wall-clustered stretched-$y$ / periodic-$x$ cryogenic channel ($L_x = 0.02\ \mathrm{m}$, $H = 0.01\ \mathrm{m}$, fine grid `64 × 64`).
State: liquid volume fraction $\phi \in [0, 1]$, mixture/normal velocity $\mathbf{v}_n$, superfluid velocity $\mathbf{v}_s$, temperature $T$, vortex-line density $L$.
1. **Bounded Phase-Field Evolution (Conservative Allen–Cahn / Cahn–Hilliard with Phase-Change Source)**:
   $$\frac{\partial \phi}{\partial t} + \nabla\cdot(\phi \mathbf{v}_n) = M_\phi \nabla\cdot\!\left(\epsilon_\phi \nabla\phi - \phi(1-\phi)\hat{\mathbf{n}}\right) - \frac{\dot{m}}{\rho_l}$$
   preserving $\phi \in [0, 1]$ cleanly with sharp interface width $\epsilon_\phi \sim 1.5\,\Delta y$.
2. **Phase-Change Kinetics $\dot{m}(\phi, T, P)$ (Evaporation & Subcooled Condensation)**:
   $$\dot{m} = r_{\mathrm{evap}}\,\phi\,\rho_l\,\frac{\max(T - T_{\mathrm{sat}}(P), 0)}{T_{\mathrm{sat}}(P)} - r_{\mathrm{cond}}\,(1 - \phi)\,\rho_v\,\frac{\max(T_{\mathrm{sat}}(P) - T, 0)}{T_{\mathrm{sat}}(P)}$$
   with hydrostatic pressure $P(y) = P_{\mathrm{bath}} + \rho_l g (H - y)$ (plus configurable subcooling $\Delta P_{\mathrm{sub}} = P_{\mathrm{bath}} - P_{\mathrm{sat}}(T_0)$), buoyancy force $(\rho(\phi) - \rho_0)\mathbf{g}$, and capillary force $\sigma_{\mathrm{st}} \kappa_\phi \nabla\phi$.
3. **Variable-Density `PxD-SCF` Elliptic Pressure Projection (`elliptic_var_rho.py`)**:
   $$\nabla\cdot\!\left(\frac{1}{\rho(\phi, T)}\nabla p\right) = \frac{1}{\Delta t}\left[\nabla\cdot\mathbf{u}^* - \dot{m}\left(\frac{1}{\rho_v} - \frac{1}{\rho_l}\right)\right], \qquad \left.\frac{\partial p}{\partial y}\right|_{y=0,H} = 0$$
   solved via preconditioned PCG (`float64` residual $< 10^{-10}$) with **zero-unroll Sternheimer implicit adjoint**!
4. **Total Sensible + Latent Energy Conservation & Wall Partition**:
   - Enthalpy/temperature update includes exact latent heat sink $-\dot{m} h_{fg}$ and positive dissipation $\mathbf{F}_{ns}\cdot\mathbf{w} + \Phi_{\mathrm{visc}} \ge 0$.
   - Heated bottom wall ($y = 0$): smooth 3-way partition — superfluid counterflow carries $\alpha_{\mathrm{sf}}(\phi, T) q_w$ (vanishing smoothly when $\phi \to 0$ OR $T \to T_\lambda$!), while Fourier conduction through He I / vapor film carries $(1 - \alpha_{\mathrm{sf}}) q_w$, guaranteeing exact total wall heat flux $q_w(x,t)$ and zero net wall mass flux across all three phases!

---

## 3. `He2-3Phase-LWM` World Model (`integrator_3phase.py`) & Baseline (`baseline_3phase.py`)

- **`He2ThreePhaseLWM`** (coarse latent grid `32 × 32` or `24 × 24`, macro-step $\Delta\tau = 8\text{–}10\times \Delta t_{\mathrm{oracle}}$):
  - Wall-preserving hybrid Fourier-$x$ / stretched-$y$ restriction & decoding;
  - Symmetric **O–S–O** splitting:
    - O-step: positivity-preserving mutual friction + viscosity + phase-change evaporation/condensation + bounded $\phi \in [0, 1]$ update with exact sensible+latent energy ledger and nonnegative entropy production ($\Delta S_{\mathrm{irr}} \ge 0$);
    - S-step: reversible two-fluid/mixture convection + second-sound wave + exact variable-density `PxD-SCF` pressure projection!
- **`Unconstrained3PhaseBaseline`**: matched-parameter unconstrained residual baseline on the exact same coarse grid and macro-step (without variable-density `PxD-SCF`, phase bounds, or latent-heat ledger) for apples-to-apples ablation.

---

## 4. Verification Suite (`tests/test_he2_boiling.py`)

Fast, deterministic CPU unit tests (`pytest -q` runs in $< 20\ \mathrm{s}$) verifying:
1. **Three-Phase Properties & Saturation Curve**: smooth $T_{\mathrm{sat}}(P)$, $\rho(\phi, T) > 0$, $f_{s,\mathrm{eff}} = 0$ in vapor and above $T_\lambda$, zero NaN/Inf.
2. **Variable-Density `PxD-SCF` Projection & Sternheimer `gradcheck`**:
   - On a sharp variable-density interface ($\rho_l/\rho_v = 15$), verify divergence residual $< 10^{-10}$ (`float64`) and `torch.autograd.gradcheck` confirms Sternheimer implicit adjoint matches finite differences to $< 10^{-6}$!
3. **Three-Stage Quench-to-Boiling Transition & Boundedness**:
   - Under strong localized wall heating, verify the Oracle transitions cleanly through He II $\to$ He I $\to$ vapor film ($\min \phi$ drops below $0.2$, $0 \le \phi \le 1$ strictly preserved, zero NaN/Inf).
4. **Conservation of `He2ThreePhaseLWM`**:
   - Verify bounded $\phi \in [0, 1]$, variable-density divergence residual $< 10^{-10}$, global sensible+latent energy balance error $< 10^{-10}\ \mathrm{J/m}$, and 100% nonnegative local entropy production!

---

## 5. GPU Benchmark & Silent/Noisy Boiling Discovery (`benchmarks/run_he2_boiling_bench.py`)

Execute on **`hpc-cluster` GPU cluster** (`jsub -q gpu -gpgpu 1`, dedicated subfolder `/path/to/hpc_home/running/PxD_MD_World_v010_he2_boiling/`, plus `--fast-cpu` local flag):
1. **Benchmark A (Three-Stage Boiling Accuracy, Conservation & Speedup)**:
   - Compare `64²` Three-Phase Oracle, `He2ThreePhaseLWM`, and `Unconstrained3PhaseBaseline` on unseen pulsed wall-heating trajectories crossing He II $\to$ He I $\to$ Vapor film:
     - Temperature RMSE, vapor-volume fraction $\phi$ RMSE, boiling onset time $t_{\mathrm{boil}}$ error;
     - Long-horizon variable-density divergence, global sensible+latent energy ledger error, phase-bound violations ($\phi \notin [0,1]$), entropy positivity rate, and GPU speedup (single & batched).
2. **Benchmark B (Silent vs. Noisy Film-Boiling Phase Diagram)**:
   - Sweep $(q_w, \Delta P_{\mathrm{sub}})$ (e.g., 48–64 operating points spanning low-subcooling Silent Film Boiling to high-subcooling Noisy Oscillatory Film Boiling) with `He2ThreePhaseLWM`, classifying **No-Boiling / Silent Film Boiling / Noisy Oscillatory Film Boiling** via vapor-film thickness oscillation amplitude & spectral peak $f_{\mathrm{osc}}$, and cross-validating 8–12 regime points against the fine-grid `64²` Oracle!

---

## 6. Deliverables

1. `src/pxd_md_world/he2_boiling/`:
   - `__init__.py`, `properties_3phase.py`, `elliptic_var_rho.py`, `oracle_3phase_boiling.py`, `integrator_3phase.py`, `baseline_3phase.py`.
2. `tests/test_he2_boiling.py` (all new + all 217 existing tests passing via `pytest -q`, zero `ruff` errors).
3. `benchmarks/run_he2_boiling_bench.py` + `benchmarks/he2_boiling_benchmark.json` + `checkpoints/he2_boiling.pt` + `benchmarks/hpc/he2_boiling.sh`.
4. `scripts/render_he2_boiling_results.py` producing:
   - `outputs/he2_boiling_summary.png` (4-panel publication figure: (a) 3-stage wall temperature & vapor-film onset trace He II $\to$ He I $\to$ Vapor: Oracle vs `He2-3Phase-LWM` vs Baseline, (b) Conservation & boundedness: variable-density divergence, sensible+latent energy ledger, $\phi \in [0,1]$ & entropy positivity, (c) Silent vs. Noisy vapor-film thickness time series & FFT oscillation spectrum, (d) 2D $(q_w, \Delta P_{\mathrm{sub}})$ Silent/Noisy boiling phase diagram with `64²` Oracle validation markers).
   - `outputs/he2_boiling_film.gif` (animated 3-phase wall boiling showing $T$, superfluid $f_{s,\mathrm{eff}}$, and vapor film $1-\phi$ oscillating in the noisy regime vs smooth in the silent regime!).
5. Append a concise, honest Flagship #1 (Three-Phase He II–He I–Vapor Boiling) section to `README.md`.
6. Do **NOT** commit or push to git.
