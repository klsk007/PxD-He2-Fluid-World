# HE2_MULTISCALE_CLOSURE_SPEC.md · Stage 2 Upgrade: Micro-to-Macro Multiscale Closure (`CS-LWM` / `OTGPE` $\to$ `He2-Wall-LWM`)

## 1. Mission & Scientific Objective

Build **Stage 2 (Milestone 3)** of `pxd_md_world.he2_wall_ht` in `G:\antigravity\MD World Model`: a **true bottom-up micro-to-macro multiscale closure** connecting the microscopic quantum superfluid $^4\mathrm{He}$ solver (`pxd_md_world.superfluid`: `OTGPEOracle` + `SPGPEThermostat`) directly to the macroscopic cross-$\lambda$ wall heat-transfer world model (`pxd_md_world.he2_wall_ht`: `He2-Wall-LWM` & `CrossLambdaOracle`).

This delivers physics that **traditional empirical macroscopic two-fluid (HVBK–Vinen) CFD cannot express in closed form**:
1. **Microscopic Non-Equilibrium Quantum Vortex & Wall-Roughness Physics**:
   - Standard macroscopic HVBK–Vinen assumes a homogeneous, isotropic bulk vortex tangle governed by a single empirical Gorter–Mellink constant $A_{\mathrm{GM}}(T)$ with zero critical velocity threshold and zero dependence on microscopic wall roughness/pinning sites.
   - Using `OTGPEOracle` + `SPGPEThermostat` with **microscopic wall-roughness pinning sites** (parametrized by dimensionless roughness/pinning strength $\xi_w \in [0, 1]$) under finite-temperature normal-fluid counterflow drift $v_{ns}$, we directly extract **microscopic quantum mutual friction**, **sharp critical nucleation threshold $v_c(T, \xi_w)$**, and **non-equilibrium vortex nucleation/decay rates $\dot{L}_{\mathrm{micro}}$** from first-principles roton-calibrated quantum fluid dynamics.
2. **Thermodynamically Consistent Neural Micro-to-Macro Closure (`MicroMacroClosure`)**:
   - Train a compact, strictly Second-Law-compliant closure $\mathcal{C}_\phi(v_{ns}, T, L, y/\delta_w, \xi_w)$ on the microscopic quantum dataset:
     - Strictly positive mutual-friction conductance $\gamma_\phi \ge 0 \implies \mathbf{F}_{ns}^{\mathrm{micro}}\cdot\mathbf{w} \ge 0$ (exact nonnegative entropy production $\Delta S_{\mathrm{irr}} \ge 0$);
     - Explicit wall-roughness vortex nucleation source $S_{\mathrm{nuc},\phi}(|v_{ns}|, T, \xi_w, y/\delta_w) \ge 0$ capturing subcritical-to-supercritical onset $v_c(T, \xi_w)$ near the heated wall;
     - Exact **bulk asymptotic consistency**: far from the wall ($y \gg \delta_w$) and in developed steady counterflow, the closure smoothly matches Donnelly–Barenghi bulk Gorter–Mellink scaling while retaining microscopic non-equilibrium & wall-roughness corrections in the wall boundary layer!
3. **Macroscopic Quench-Boundary Shift Discovery**:
   - Embed `MicroMacroClosure` into the `32²` cross-$\lambda$ `He2-Wall-LWM` O-step (preserving machine-precision `PxD-SCF` mass-flux divergence $< 10^{-11}$, energy ledger $< 10^{-11}$, and 100% nonnegative entropy production).
   - Quantify how **microscopic wall roughness / pinning density $\xi_w$** (invisible to traditional smooth-wall empirical HVBK!) shifts macroscopic **wall-layer vortex buildup $L(y,t)$**, **transient thermal resistance**, and the **$T_0 = 2.08\ \mathrm{K}$ cross-$\lambda$ quench phase boundary $t_\lambda(q_{\mathrm{peak}}, \tau_{\mathrm{pulse}}; \xi_w)$**!

### Strict Non-Modification & Compatibility Boundaries
- **DO NOT** modify any file inside `upstream/`.
- **DO NOT** break any existing `pxd_md_world.superfluid` or `pxd_md_world.he2_wall_ht` Milestone 1 / Milestone 2 APIs or checkpoints.
- **Keep ALL 159 existing tests 100% intact and passing!** Add Stage 2 functionality in additive modules (`micro_closure_data.py`, `multiscale_closure.py`) and additive tests (`tests/test_he2_multiscale_closure.py`).

---

## 2. Microscopic Quantum Counterflow & Rough-Wall Data Generator (`micro_closure_data.py`)

Build a clean, GPU-accelerated microscopic data generator directly importing `OTGPEOracle`, `SPGPEThermostat`, `plaquette_winding`, and `mass_current` from `pxd_md_world.superfluid`:
- **Physical Setup**:
  - 2D nonlocal roton-calibrated $^4\mathrm{He}$ condensate on a periodic box ($N = 64^2$ for fast CPU tests, $N = 96^2$ or $128^2$ on GPU; $\Delta x = 0.5\ \mathrm{\AA}$) coupled to `SPGPEThermostat` at finite temperatures $T \in \{1.50, 1.75, 1.90, 2.00\}\ \mathrm{K}$ with imposed normal-fluid drift velocity $v_{ns} \in [5, 110]\ \mathrm{m/s}$ (spanning subcritical frictionless flow, critical nucleation onset $v_c$, and supercritical vortex-tangle / roton-shedding counterflow!).
  - **Microscopic Wall Roughness / Pinning Sites ($\xi_w \in [0, 1]$)**: Represent a rough solid-wall boundary layer via an array of static repulsive pinning defects (e.g., 0 defects for smooth bulk $\xi_w = 0$, up to $M_{\mathrm{pin}}$ atomic-scale pinning bumps of calibrated height/density for rough walls $\xi_w \in \{0.25, 0.5, 0.75, 1.0\}$). Verify that increasing $\xi_w$ lowers the critical vortex-nucleation velocity $v_c(\xi_w)$ and increases supercritical vortex nucleation rate!
- **Exact Microscopic Coarse-Grained Observables Extracted per Window**:
  1. Vortex areal density $L_{\mathrm{micro}}(t) = N_{\mathrm{vortex}}(t) / A_{\mathrm{box}}$ from exact `plaquette_winding` (converting $\mathrm{\AA}^{-2} \to \mathrm{m}^{-2}$ with exact unit factor $10^{20}\ \mathrm{m}^{-2}/\mathrm{\AA}^{-2}$, and normalizing dimensionless reduced variables cleanly for scale-bridging!).
  2. Superfluid momentum transfer / mutual-friction drag force density $f_{ns,\mathrm{micro}}(t)$ and exact dissipation power density $\dot{e}_{\mathrm{micro}}(t) = f_{ns,\mathrm{micro}} \cdot v_{ns} \ge 0$ (extracted from pinning-site force + SPGPE normal-fluid momentum exchange).
  3. Transient vortex growth/decay rate $\dot{L}_{\mathrm{micro}} = \frac{\Delta L_{\mathrm{micro}}}{\Delta t}$ for both **nucleation ramps** (starting from low $L$) and **decay runs** (turning off $v_{ns} \to 0$ to measure pure vortex decay!).
- **Dimensionless Scale-Bridging Map (Exact & Transparent)**:
  Document explicitly the physical nondimensionalization connecting microscopic quantum scales ($\xi_0 \approx 1\ \mathrm{\AA}$, $v_L \approx 58\ \mathrm{m/s}$, $\tau_0 = \xi_0 / v_L$) to macroscopic wall boundary-layer variables ($\tilde{v} = |v_{ns}| / v_{\mathrm{ref}}(T)$, wall-roughness $\xi_w$, local dimensionless vortex density $\tilde{L} = L / L_{\mathrm{eq}}(v_{ns}, T)$, wall-distance decay $e^{-y/\delta_w}$), so there are zero arbitrary "magic numbers" or hidden unit mismatches!

---

## 3. Thermodynamically Consistent `MicroMacroClosure` (`multiscale_closure.py`)

Implement `MicroMacroClosure(nn.Module)` that augments the macroscopic O-step in `He2WallLWM` and `CrossLambdaOracle` (via an optional `closure: MicroMacroClosure | None = None` argument so default Milestone 1/2 behavior is 100% unchanged!):
1. **Non-Equilibrium Mutual Friction Factor**:
   $$\mathbf{F}_{ns}^{\mathrm{ms}} = \mathbf{F}_{ns}^{\mathrm{bulk}}(T, L, \mathbf{w}) \cdot \left[\left(1 - e^{-y/\delta_w}\right) + e^{-y/\delta_w}\,\Phi_{\mathrm{mf},\phi}\!\left(\tilde{v}, T, \tilde{L}, \xi_w\right)\right]$$
   where $\Phi_{\mathrm{mf},\phi}(\cdot) = \mathrm{softplus}(\cdot) + \epsilon_{\min} > 0$ is strictly positive, trained directly on the microscopic quantum drag ratio $f_{ns,\mathrm{micro}} / f_{ns,\mathrm{emp}}$ across $(v_{ns}, T, L, \xi_w)$!
   - **Exact Second Law**: Because $\Phi_{\mathrm{mf},\phi} > 0$ everywhere, $\mathbf{F}_{ns}^{\mathrm{ms}} \cdot \mathbf{w} \ge 0$ holds **identically** at every grid cell and every time step!
   - **Exact Bulk Limit**: As $y \gg \delta_w$, $e^{-y/\delta_w} \to 0$ and the closure recovers the exact Donnelly–Barenghi bulk HVBK–Vinen law identically!
2. **Wall-Roughness Quantum Vortex Nucleation Source & Non-Equilibrium $\dot{L}$**:
   $$\left.\frac{\partial L}{\partial t}\right|_{\mathrm{ms}} = \alpha_V |\mathbf{w}| L^{3/2} - \beta_V L^2 + e^{-y/\delta_w}\,S_{\mathrm{nuc},\phi}\!\left(\tilde{v}, T, \xi_w\right) + \text{bulk diffusion}$$
   where $S_{\mathrm{nuc},\phi} \ge 0$ (strictly nonnegative via `softplus` gated by a learned smooth threshold around $v_c(T, \xi_w)$) is trained directly on the microscopic quantum vortex-nucleation rate $\dot{L}_{\mathrm{micro}}$!
   - At $\xi_w = 0$ and subcritical velocity $|\mathbf{w}| < v_c$, $S_{\mathrm{nuc},\phi} \approx 0$ (reproducing superfluid threshold behavior); on rough walls ($\xi_w > 0$) under strong wall counterflow, wall-nucleated vortices rapidly seed the boundary-layer tangle!
3. **Effective Wall Thermal-Boundary Roughness Correction** (optional/calibrated from microscopic roton/vortex wall dissipation):
   Track how wall-layer vortex accumulation increases local mutual-friction heating $\mathbf{F}_{ns}^{\mathrm{ms}}\cdot\mathbf{w}$ right at $y \to 0^+$, directly accelerating or shifting the local approach to $T_\lambda = 2.1768\ \mathrm{K}$!

---

## 4. Verification Suite (`tests/test_he2_multiscale_closure.py`)

Fast, deterministic CPU unit tests (`pytest -q` runs in $< 20\ \mathrm{s}$) verifying:
1. **Microscopic Quantum Rough-Wall Nucleation Physics**:
   - Using `OTGPEOracle` + `SPGPEThermostat`, verify on a small CPU box that rough-wall pinning ($\xi_w > 0$) produces strictly higher vortex count / drag force at intermediate velocity than smooth bulk ($\xi_w = 0$), and dissipation power $f_{ns,\mathrm{micro}}\cdot v_{ns} \ge 0$.
2. **Exact Thermodynamic & Asymptotic Guarantees of `MicroMacroClosure`**:
   - Strictly positive mutual-friction factor $\Phi_{\mathrm{mf},\phi} > 0$ and nonnegative nucleation source $S_{\mathrm{nuc},\phi} \ge 0$ across 100 random inputs.
   - Exact bulk recovery: at $y \gg \delta_w$, `MicroMacroClosure` matches standard bulk HVBK–Vinen to $< 10^{-10}$.
3. **Conservation in Coupled Multiscale `He2-Wall-LWM`**:
   - Running `He2WallLWM(..., cross_lambda=True, closure=closure)` over 200 steps preserves $\|\nabla\cdot\mathbf{j}\|_{\mathrm{rms}} < 10^{-11}$, global energy ledger error $< 10^{-11}$, and 100% nonnegative local irreversible entropy production $\Delta S_{\mathrm{irr}} \ge 0$.
4. **End-to-End Differentiability w.r.t. Roughness $\xi_w$ & Wall Heat Flux $q_w$**:
   - Verify finite, non-zero autograd gradients $\frac{\partial T_{\max}}{\partial \xi_w}$ and $\frac{\partial \mathcal{L}}{\partial q_w}$ through the coupled multiscale `He2-Wall-LWM`!

---

## 5. GPU Multiscale Dataset, Training & Quench-Shift Benchmark (`benchmarks/run_he2_multiscale_bench.py`)

Execute on **`hpc-cluster` GPU cluster** (`jsub -q gpu -gpgpu 1`, dedicated subfolder `/path/to/hpc_home/running/PxD_MD_World_v010_he2_multiscale/`, strictly following `HPC_HYD81_300K_SPEC.md`, plus `--fast-cpu` local flag):
1. **Benchmark A (Microscopic Quantum Counterflow Dataset & Closure Fit)**:
   - Run a diverse GPU sweep of microscopic `OTGPEOracle` + `SPGPEThermostat` simulations across $T \in \{1.50, 1.75, 1.90, 2.00\}\ \mathrm{K}$, $v_{ns} \in [10, 100]\ \mathrm{m/s}$, and wall roughness $\xi_w \in \{0.0, 0.25, 0.50, 0.75, 1.0\}$.
   - Train `MicroMacroClosure` on train split and evaluate on unseen held-out $(v_{ns}, T, \xi_w)$ trajectories against **Empirical Vinen / Gorter–Mellink** on both mutual-friction drag MAE and vortex-nucleation rate $\dot{L}$ MAE!
2. **Benchmark B (Macroscopic Conservation & Cross-$\lambda$ Validation)**:
   - Verify coupled `32²` Multiscale `He2-Wall-LWM` over 1,024 steps maintains $\|\nabla\cdot\mathbf{j}\|_{\mathrm{rms}} < 10^{-11}$, energy error $< 10^{-11}$, and 100% nonnegative entropy production, and cross-validate against coupled `64²` `CrossLambdaOracle(..., closure=closure)`!
3. **Benchmark C (Scientific Discovery: Microscopic Wall-Roughness Shift of Macroscopic Quench Boundary)**:
   - Compare smooth empirical HVBK ($\xi_w = 0$) vs. rough-wall multiscale `He2-Wall-LWM` ($\xi_w \in \{0.0, 0.5, 1.0\}$) across the $T_0 = 2.08\ \mathrm{K}$ localized hot-spot sweep ($q_{\mathrm{peak}} \in [35, 65]\ \mathrm{kW/m^2}$, $\tau_{\mathrm{pulse}} \in [0.8, 3.2]\ \mathrm{ms}$):
     - Quantify the exact shift in **critical quench heat flux $\Delta q_{\mathrm{crit}}(\xi_w)$**, **quench onset time $\Delta t_\lambda(\xi_w)$**, and **wall-layer peak vortex density $L_{\mathrm{wall}}(\xi_w)$**!
     - Cross-validate key shifted boundary points against the fine-grid `64²` coupled `CrossLambdaOracle`!

---

## 6. Deliverables

1. Additive modules in `src/pxd_md_world/he2_wall_ht/`:
   - `micro_closure_data.py`
   - `multiscale_closure.py`
   - (plus clean optional `closure=` hook in `oracle_cross_lambda.py`, `integrator.py`, `__init__.py` with 100% backward compatibility).
2. `tests/test_he2_multiscale_closure.py` (all new + all 159 existing tests passing via `pytest -q`, zero `ruff` errors).
3. `benchmarks/run_he2_multiscale_bench.py` + `benchmarks/he2_multiscale_benchmark.json` + `checkpoints/he2_multiscale_closure.pt` + `benchmarks/hpc/he2_multiscale.sh`.
4. `scripts/render_he2_multiscale_results.py` producing:
   - `outputs/he2_multiscale_summary.png` (4-panel publication figure: (a) Microscopic `OTGPE+SPGPE` quantum drag & critical nucleation velocity $v_c(\xi_w)$ vs smooth bulk, (b) Held-out closure accuracy: Microscopic truth vs `MicroMacroClosure` vs Empirical Vinen/GM, (c) Macroscopic wall-layer vortex buildup & temperature trace at smooth vs rough wall $\xi_w \in \{0, 0.5, 1.0\}$, (d) Shifted 2D cross-$\lambda$ quench phase boundary $t_\lambda(q_{\mathrm{peak}}, \tau_{\mathrm{pulse}}; \xi_w)$ with `64²` Oracle validation markers).
   - `outputs/he2_multiscale_bridge.gif` (side-by-side animated micro-to-macro visualization: microscopic quantum vortex nucleation on a rough wall feeding macroscopic boundary-layer vortex buildup and cross-$\lambda$ quench!).
5. Append a concise, honest Milestone 3 (Micro-to-Macro Multiscale Closure) section to `README.md`.
6. Do **NOT** commit or push to git.
