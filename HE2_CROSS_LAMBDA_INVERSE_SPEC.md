# HE2_CROSS_LAMBDA_INVERSE_SPEC.md · Stage 1 Upgrade: Cross-$\lambda$ He II $\leftrightarrow$ He I Wall Heat Transfer, `32²` Dispersion-Free LWM & Differentiable Sensor Inversion

## 1. Mission & Scientific Objective

Build **Stage 1 (Milestone 2)** of `pxd_md_world.he2_wall_ht` in `G:\antigravity\MD World Model`, upgrading the validated He II single-phase wall heat-transfer model ([HE2_WALL_HEAT_TRANSFER_SPEC.md](HE2_WALL_HEAT_TRANSFER_SPEC.md)) in three decisive ways that directly address every limitation of Milestone 1 and unlock capabilities traditional two-fluid CFD cannot provide natively:

1. **Unified Cross-$\lambda$ He II $\leftrightarrow$ He I Wall Heat Transfer ($1.30\ \mathrm{K} \to 4.20\ \mathrm{K}$)**:
   - Smoothly extend the thermophysical model across the superfluid transition $T_\lambda = 2.1768\ \mathrm{K}$ into normal liquid helium (He I, up to $4.20\ \mathrm{K}$).
   - As local temperature approaches $T_\lambda^-$, superfluid fraction $f_s(T) = \rho_s/\rho$ smoothly vanishes ($C^1$-regularized with $\delta T_\lambda \approx 3\text{–}5\ \mathrm{mK}$, zero division-by-zero), and the governing equations automatically transition from **He II HVBK–Vinen counterflow** to **classical variable-property He I Navier–Stokes + Fourier conduction** ($\mathbf{q}_{\mathrm{HeI}} = -k_{\mathrm{HeI}}\nabla T$), capturing the abrupt collapse of thermal transport and local **post-quench thermal runaway** once a hot spot crosses $T_\lambda$!
2. **`32²` Latent Resolution Upgrade & True Cross-$\lambda$ Quench Phase Boundary**:
   - Upgrade the latent spatial grid from `16²` to **`32²`** (keeping `64²` fine Oracle, reducing spatial compression to $2\times$ per axis so $\Delta x_{\mathrm{lat}} = 0.625\ \mathrm{mm} < \sigma_{\min} = 0.95\ \mathrm{mm}$).
   - Eliminate the Milestone 1 `4.0%` second-sound phase lag (target wave-speed error $< 1.5\%$, relative $L_2(\Delta T) < 10\%$, peak vortex-density MAE $< 5\%$) while preserving machine-precision mass-flux divergence ($\|\nabla\cdot\mathbf{j}\| < 10^{-11}$), energy ledger ($< 10^{-11}$), and 100% nonnegative entropy production.
   - Perform a **true cross-$\lambda$ localized hot-spot sweep** (at $T_0 = 2.08\ \mathrm{K}$, $q_{\mathrm{peak}} \in [10, 60]\ \mathrm{kW/m^2}$, $\tau_{\mathrm{pulse}} \in [0.4, 3.2]\ \mathrm{ms}$) that genuinely straddles $T_\lambda = 2.1768\ \mathrm{K}$, extracting a crisp **quench phase boundary $t_\lambda(q_{\mathrm{peak}}, \tau_{\mathrm{pulse}})$** verified against fine-grid cross-$\lambda$ Oracle checkpoints!
3. **End-to-End Differentiable Cryogenic Sensor Inversion (via Sternheimer Implicit Adjoint)**:
   - Demonstrate a capability traditional two-fluid CFD lacks natively: using **only sparse, noisy remote temperature sensors** (e.g., 8 sensors placed at $y = H/2$ and $y = H$, Gaussian noise $\sigma_{\mathrm{noise}} = 0.05\ \mathrm{mK}$), backpropagate end-to-end through `He2-Wall-LWM` + `PxD-SCF` Sternheimer implicit adjoint to:
     - **(A) Hidden Hot-Spot Reconstruction**: Recover an unseen bottom-wall localized heat flux profile $(q_{\mathrm{peak}}, x_0, \sigma)$ from remote fluid temperature traces alone;
     - **(B) Unknown Kapitza Conductance Identification**: Jointly identify unknown solid-wall Kapitza parameters $(a_K, n)$ from noisy solid+fluid sensor measurements;
     - Compare wall-clock inversion time and accuracy against finite-difference Oracle optimization.

### Strict Non-Modification & Compatibility Boundaries
- **DO NOT** modify any file inside `upstream/`.
- **Keep ALL 150 existing tests (including all 12 Milestone 1 tests in `tests/test_he2_wall_ht.py`) 100% intact and passing!** Add new Milestone 2 functionality in additive modules (`properties_cross_lambda.py`, `oracle_cross_lambda.py`, `inverse_sensors.py`) and additive tests (`tests/test_he2_cross_lambda_inverse.py`) without breaking existing Milestone 1 APIs or checkpoints.

---

## 2. Unified Cross-$\lambda$ Thermophysical Model (`properties_cross_lambda.py`)

Implement smooth, `torch`-differentiable ($C^1$/$C^2$) saturated-vapor-pressure $^4\mathrm{He}$ properties from $T = 1.30\ \mathrm{K}$ through $T_\lambda = 2.1768\ \mathrm{K}$ up to $T = 4.20\ \mathrm{K}$:
- **He II side ($1.30\ \mathrm{K} \le T < T_\lambda$)**: Matches `properties_he2.py` accurately for $T \le 2.15\ \mathrm{K}$.
- **Smooth $\lambda$-Transition Regularization**:
  - Superfluid fraction $f_s(T) = 1 - f_n(T)$ transitions smoothly to $0$ at $T_\lambda$ via a $C^1$ smooth ramp/clamped power law with numerical floor $\epsilon_s = 10^{-5}$ only where needed for safe velocity reconstruction, while **fluxes** $\rho_s \mathbf{v}_s = \rho f_s \mathbf{v}_s \to \mathbf{0}$ smoothly as $f_s \to 0$ (avoiding any $1/\rho_s$ singularity!).
  - Regularized $\lambda$-peak in $c_p(T)$: peaks cleanly around $T_\lambda$ ($c_p(T_\lambda) \approx 11,500\ \mathrm{J/(kg\cdot K)}$, finite & smooth for numerical stability) and drops smoothly into He I.
- **He I side ($T_\lambda < T \le 4.20\ \mathrm{K}$, NIST / Donnelly–Barenghi SVP anchors)**:
  - $T = 2.20\ \mathrm{K}$: $\rho \approx 146.1\ \mathrm{kg/m^3}$, $c_p \approx 4300\ \mathrm{J/(kg\cdot K)}$, $\eta \approx 3.15\times 10^{-6}\ \mathrm{Pa\cdot s}$, $k_{\mathrm{HeI}} \approx 0.0155\ \mathrm{W/(m\cdot K)}$.
  - $T = 2.50\ \mathrm{K}$: $\rho \approx 144.8\ \mathrm{kg/m^3}$, $c_p \approx 2280\ \mathrm{J/(kg\cdot K)}$, $\eta \approx 3.60\times 10^{-6}\ \mathrm{Pa\cdot s}$, $k_{\mathrm{HeI}} \approx 0.0165\ \mathrm{W/(m\cdot K)}$.
  - $T = 3.00\ \mathrm{K}$: $\rho \approx 141.2\ \mathrm{kg/m^3}$, $c_p \approx 2490\ \mathrm{J/(kg\cdot K)}$, $\eta \approx 3.65\times 10^{-6}\ \mathrm{Pa\cdot s}$, $k_{\mathrm{HeI}} \approx 0.0180\ \mathrm{W/(m\cdot K)}$.
  - $T = 3.50\ \mathrm{K}$: $\rho \approx 136.0\ \mathrm{kg/m^3}$, $c_p \approx 3050\ \mathrm{J/(kg\cdot K)}$, $\eta \approx 3.45\times 10^{-6}\ \mathrm{Pa\cdot s}$, $k_{\mathrm{HeI}} \approx 0.0190\ \mathrm{W/(m\cdot K)}$.
  - $T = 4.20\ \mathrm{K}$: $\rho \approx 125.1\ \mathrm{kg/m^3}$, $c_p \approx 4480\ \mathrm{J/(kg\cdot K)}$, $\eta \approx 3.17\times 10^{-6}\ \mathrm{Pa\cdot s}$, $k_{\mathrm{HeI}} \approx 0.0196\ \mathrm{W/(m\cdot K)}$.
- **Smooth Wall Heat-Flux Partitioning** at $y = 0$:
  Let $\alpha_{\mathrm{sf}}(T) \in [0, 1]$ be a smooth superfluid transport weight ($\alpha_{\mathrm{sf}} = 1$ for $T \le T_\lambda - 0.01\ \mathrm{K}$, smoothly decreasing to $0$ for $T \ge T_\lambda$).
  - Counterflow injection carries $\alpha_{\mathrm{sf}} q_w$: $v_{n,y}(x,0) = \frac{\alpha_{\mathrm{sf}} q_w}{\rho s T}$, $v_{s,y}(x,0) = -\frac{\rho_n}{\rho_s} v_{n,y}(x,0)$ (strictly bounded because $\alpha_{\mathrm{sf}}/\rho_s$ stays finite as $T \to T_\lambda^-$!).
  - Classical Fourier conduction carries $(1 - \alpha_{\mathrm{sf}}) q_w$: $-k_{\mathrm{HeI}} \left.\frac{\partial T}{\partial y}\right|_{y=0} = (1 - \alpha_{\mathrm{sf}}) q_w$.
  - Total wall heat flux is **identically** $q_w(x,t)$ across the entire transition, and net wall mass flux $j_y(x,0) \equiv 0$ holds identically in both He II and He I!

---

## 3. Cross-$\lambda$ Oracle, `32²` LWM & Differentiable Sensor Inversion

### 3.1 Cross-$\lambda$ Oracle (`oracle_cross_lambda.py`)
- Reuse the exact stretched-$y$ / Fourier-$x$ discretization and `PxD-SCF` elliptic projection from Milestone 1, upgrading momentum/entropy evolution to use `properties_cross_lambda.py` and the smooth He II $\leftrightarrow$ He I wall heat-flux partition.
- Verify numerically that:
  1. Below $2.10\ \mathrm{K}$, it matches Milestone 1 HVBK–Vinen Oracle (second sound $c_2$, Gorter–Mellink $q^3$ scaling);
  2. Above $T_\lambda$, superfluid counterflow vanishes ($\mathbf{j}_s = \rho_s\mathbf{v}_s \to \mathbf{0}$) and the fluid behaves as classical variable-property He I with sharp wall thermal boundary-layer heating (thermal runaway compared to He II!).

### 3.2 `32²` Cross-$\lambda$ `He2-Wall-LWM`
- Upgrade latent resolution to **`32²`** (with `64²` fine Oracle), preserving O–S–O reversible–irreversible entropy-ledger conservation ($\Delta S_{\mathrm{irr}} \ge 0$), `PxD-SCF` pressure projection ($\nabla\cdot\mathbf{j} = 0$), and smooth cross-$\lambda$ wall flux balance.
- Include a matched-parameter **`32²` Unconstrained Baseline** for fair comparison.

### 3.3 Differentiable Cryogenic Sensor Inversion (`inverse_sensors.py`)
- Given noisy observations $T_{\mathrm{obs}}(x_m, y_m, t_k) = T_{\mathrm{Oracle}}(x_m, y_m, t_k) + \epsilon$ at $M = 8$ sparse remote sensors (located away from the heated wall, e.g., $y = H/2$ and $y = 0.85 H$, $\sigma_{\mathrm{noise}} = 0.05\ \mathrm{mK}$):
  1. **Hot-Spot Inversion**: Parameterize unknown bottom-wall heater $q_w(x,t) = q_{\mathrm{peak}} \exp\!\left(-\frac{(x - x_0)^2}{2\sigma^2}\right) w(t)$ (and also test a 2-hotspot or smooth Fourier-basis wall flux profile!) and optimize $(q_{\mathrm{peak}}, x_0, \sigma)$ directly via Adam/L-BFGS using **exact end-to-end gradients through `He2-Wall-LWM` + Sternheimer implicit adjoint**.
  2. **Kapitza Identification**: Jointly infer unknown $(a_K, n)$ from noisy solid-wall + fluid sensor measurements.
  3. **Benchmark vs. Traditional Finite-Difference Oracle Inversion**: Measure both accuracy (error in $x_0$, $q_{\mathrm{peak}}$, $\sigma$, $a_K$) and wall-clock runtime speedup!

---

## 4. Verification Suite (`tests/test_he2_cross_lambda_inverse.py`)

Fast, deterministic CPU unit tests (`pytest -q` runs in $< 20\ \mathrm{s}$) verifying:
1. **Cross-$\lambda$ Property Continuity & Smoothness**:
   - $T \in [1.30, 4.20]\ \mathrm{K}$ has zero NaN/Inf, finite autograd $\mathrm{d}/\mathrm{d}T$ everywhere including $T = T_\lambda$, $f_s(T \ge T_\lambda) = 0$, and matches He II ($1.90\ \mathrm{K}$) & He I ($4.20\ \mathrm{K}$) physical benchmarks.
2. **Smooth He II $\to$ He I Quench Transition in Oracle**:
   - Under high localized wall heating starting at $T_0 = 2.08\ \mathrm{K}$, local helium temperature crosses $T_\lambda = 2.1768\ \mathrm{K}$ stably without blow-up, wall mass flux $|j_y(x,0)| < 10^{-11}$, and post-quench heating rate increases sharply once He I forms.
3. **End-to-End Gradient Check through `He2-Wall-LWM` w.r.t. Wall Heat Flux $q_w(x,t)$**:
   - Verify exact gradient $\frac{\partial \mathcal{L}_{\mathrm{sensor}}}{\partial (q_{\mathrm{peak}}, x_0, \sigma)}$ through multi-step `He2-Wall-LWM` rollout (including `PxD-SCF` Sternheimer adjoint) matches central finite differences to $< 10^{-4}$ relative error!
4. **CPU Smoke Test of Sensor Inversion**:
   - Recover a synthetic hidden hot-spot $(q_{\mathrm{peak}}, x_0, \sigma)$ on CPU to $< 5\%$ amplitude error and $< 1\ \mathrm{mm}$ position error!

---

## 5. GPU Training, Cross-$\lambda$ Quench Sweep & Inverse Benchmark (`benchmarks/run_he2_cross_lambda_bench.py`)

Execute on **`hpc-cluster` GPU cluster** (`jsub -q gpu -gpgpu 1`, dedicated subfolder `/path/to/hpc_home/running/PxD_MD_World_v010_he2_cross_lambda/`, strictly following `HPC_HYD81_300K_SPEC.md`, plus `--fast-cpu` local flag):
1. **Benchmark A (`32²` Second-Sound & Conservation Upgrade)**: Compare `32²` `He2-Wall-LWM` vs Milestone 1 `16²` vs `32²` Baseline on second-sound wave speed, relative $L_2(\Delta T)$, mass divergence, energy ledger, and entropy non-negativity.
2. **Benchmark B (True Cross-$\lambda$ Quench Phase Diagram)**: Sweep 96–144 localized hot-spot cases at $T_0 = 2.08\ \mathrm{K}$ across $q_{\mathrm{peak}} \in [10, 60]\ \mathrm{kW/m^2}$ and $\tau_{\mathrm{pulse}} \in [0.4, 3.2]\ \mathrm{ms}$, recording actual **$T_\lambda$ crossing fraction, onset time $t_\lambda(q_{\mathrm{peak}}, \tau_{\mathrm{pulse}})$, post-quench peak He I temperature**, and cross-validating 12 boundary points (both safe and quenched) against the fine-grid cross-$\lambda$ Oracle!
3. **Benchmark C (Differentiable Sensor Inversion)**: Run 5 unseen hidden hot-spot test cases (with $0.05\ \mathrm{mK}$ sensor noise) + Kapitza $(a_K, n)$ identification, comparing `He2-Wall-LWM` adjoint inversion against finite-difference Oracle inversion on both accuracy and wall-clock time!

---

## 6. Deliverables

1. Additive modules in `src/pxd_md_world/he2_wall_ht/`:
   - `properties_cross_lambda.py`
   - `oracle_cross_lambda.py`
   - `inverse_sensors.py`
   - (and clean `32²` / cross-$\lambda$ support in `integrator.py` / `autoencoder.py` / `__init__.py` while keeping all Milestone 1 APIs 100% backward-compatible).
2. `tests/test_he2_cross_lambda_inverse.py` (all new + all 150 existing tests passing via `pytest -q`, zero `ruff` errors).
3. `benchmarks/run_he2_cross_lambda_bench.py` + `benchmarks/he2_cross_lambda_benchmark.json` + `checkpoints/he2_cross_lambda.pt` + `benchmarks/hpc/he2_cross_lambda.sh`.
4. `scripts/render_he2_cross_lambda_results.py` producing:
   - `outputs/he2_cross_lambda_summary.png` (4-panel publication figure: (a) Cross-$\lambda$ $1.3\text{–}4.2\ \mathrm{K}$ properties $f_s(T), c_p(T), k_{\mathrm{HeI}}(T)$ + `32²` vs `16²` second-sound wavefront improvement, (b) Post-quench He II $\to$ He I hot-spot temperature & superfluid-fraction collapse profile, (c) True 2D cross-$\lambda$ quench phase boundary $t_\lambda(q_{\mathrm{peak}}, \tau_{\mathrm{pulse}})$ with Oracle validation markers, (d) Differentiable sensor inversion: true vs reconstructed hidden wall heat flux $q_w(x)$ & sensor trajectory fit + speedup vs FD Oracle).
   - `outputs/he2_cross_lambda_quench.gif` (animated He II $\to$ He I local quench showing $T(\mathbf{r},t)$, superfluid fraction $f_s(\mathbf{r},t)$ collapsing to 0 at the hot spot, and counterflow collapse).
5. Append a concise, honest Milestone 2 (Cross-$\lambda$ & Differentiable Inversion) section to `README.md`.
6. Do **NOT** commit or push to git.
