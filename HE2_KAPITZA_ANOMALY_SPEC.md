# HE2_KAPITZA_ANOMALY_SPEC.md · Flagship Problem #2: First-Principles Microscopic Kapitza Thermal Conductance Anomaly (`pxd_md_world.he2_kapitza`)

## 1. Mission & Scientific Objective

Build a self-contained subpackage **`pxd_md_world.he2_kapitza`** in `G:\antigravity\MD World Model` tackling one of the most famous 70-year unsolved mysteries in low-temperature physics: **the Kapitza Thermal Boundary Resistance Anomaly** (why experimental metal–He II interfacial thermal conductance $h_K(T)$ is $10\times\text{–}100\times$ higher than classical Khalatnikov Acoustic Mismatch Model [AMM] predictions).

By coupling a **vibrating atomic solid wall** (thermal phonon bath at $T_w$) directly to our **nonlocal roton-calibrated quantum $^4\mathrm{He}$ fluid** (`pxd_md_world.superfluid`: `OTGPEOracle` + `SPGPEThermostat` at $T_{\mathrm{He}}$) through a realistic **van der Waals adsorption + nanoscale roughness potential**, and bridging the learned interface conductance directly into our **macroscopic `He2-Wall-LWM`**, this package proves three things quantitatively:
1. **Direct Microscopic Mechanism of the Kapitza Anomaly (3-Way Controlled Ablation)**:
   - **(i) Bare Flat Repulsive Wall** ($\epsilon_{\mathrm{ads}} = 0, \sigma_{\mathrm{rough}} = 0$): High impedance mismatch + lateral momentum conservation ($k_\parallel$) restricts heat transfer to low-$k$ phonons $\to$ reproduces the low AMM-like conductance baseline $h_K^{\mathrm{AMM}}(T)$.
   - **(ii) Adsorbed Solidified-He Layer Wall** ($\epsilon_{\mathrm{ads}} > 0, \sigma_{\mathrm{rough}} = 0$): Strong van der Waals attraction + nonlocal Orsay–Trento kernel spontaneously forms **1–2 dense adsorbed "solidified" helium layers** ($\rho_{\mathrm{peak}} > 2\rho_0$) at the wall, acting as an acoustic impedance-matching interlayer that boosts $h_K(T)$.
   - **(iii) Adsorbed + Nanoscale-Rough Wall** ($\epsilon_{\mathrm{ads}} > 0, \sigma_{\mathrm{rough}} > 0$): Nanoscale surface roughness breaks lateral $k_\parallel$ conservation and directly excites the **$^4\mathrm{He}$ roton channel ($k \approx k_{\mathrm{roton}} = 1.93\ \mathrm{\AA}^{-1}$, $\Delta_{\mathrm{roton}}/k_B = 8.65\ \mathrm{K}$)** — verified directly in the transmitted liquid spectral density $S(k, \omega)$ — amplifying interfacial conductance $h_K(T)$ by **an order of magnitude ($>10\times$)** over the bare flat wall!
2. **Thermodynamically Consistent Microscopic-to-Macroscopic `KapitzaInterfaceLWM`**:
   - Parameterizes $q_w = \mathcal{Q}_\theta(T_w, T_{\mathrm{He}}, \epsilon_{\mathrm{ads}}, \sigma_{\mathrm{rough}})$ with **exact zero-flux equilibrium** $\mathcal{Q}_\theta(T, T) \equiv 0$, **strict Second-Law Clausius sign** $(T_w - T_{\mathrm{He}})\mathcal{Q}_\theta \ge 0$, and **explicit phonon + impedance-layer + roton-Boltzmann ($\propto e^{-\Delta_{\mathrm{roton}}/(k_B T)}$) channel decomposition**.
   - Outperforms both classical AMM and an unconstrained MLP baseline on held-out $(T_w, T_{\mathrm{He}}, \epsilon_{\mathrm{ads}}, \sigma_{\mathrm{rough}})$ microscopic heat-flux trajectories.
3. **Full Three-Scale Macroscopic Bridge (`Atomic Wall + OTGPE/Roton → KapitzaInterfaceLWM → He2-Wall-LWM`)**:
   - Plugs `KapitzaInterfaceLWM` directly into macroscopic `He2-Wall-LWM` (replacing the empirical $a_K(T_w^n - T_{\mathrm{He}}^n)$ boundary condition) to predict macroscopic solid-wall temperature trajectories $T_w(t)$ under pulsed cryogenic heating for bare vs. adsorbed vs. rough walls!

### Strict Non-Modification & Compatibility Boundaries
- **DO NOT** modify any file inside `upstream/`.
- **Keep ALL 223 existing tests 100% intact and passing!** Put all new code cleanly in `src/pxd_md_world/he2_kapitza/` and `tests/test_he2_kapitza.py`.

---

## 2. Coupled Atomic-Wall + Roton-Calibrated Quantum $^4\mathrm{He}$ Oracle (`oracle_kapitza_interface.py`)

Build a clean, GPU-accelerated 2D coupled solid-wall / quantum-$^4\mathrm{He}$ interface simulator in atomic units ($\mathrm{\AA}, \mathrm{fs}, \mathrm{eV}, \mathrm{amu}$, importing `OTGPEOracle`, `SPGPEThermostat`, `bogoliubov_energy`, `RHO0`, `HBAR_EV_FS` from `pxd_md_world.superfluid`):
- **Geometry**: 2D periodic-in-$x$ slab ($L_x \times L_y$, e.g. $64 \times 128$ on CPU, $96 \times 192$ on GPU, $\Delta x = \Delta y = 0.5\ \mathrm{\AA}$) with a vibrating atomic solid wall at $y = y_{\mathrm{wall}}$ (represented by $N_x$ coupled harmonic/anharmonic surface atoms of mass $M_{\mathrm{wall}}$ [Cu: $63.55\ \mathrm{amu}$] with Debye-calibrated stiffness, lateral coupling, and Langevin thermostat at wall temperature $T_w$) coupled to the nonlocal roton-calibrated $^4\mathrm{He}$ condensate $\psi(x,y,t)$ thermostatted at bath temperature $T_{\mathrm{He}}$ in the far-field buffer region ($y \to L_y/2$).
- **Wall–$^4\mathrm{He}$ Potential with Adsorption & Nanoscale Roughness**:
  $$V_{\mathrm{wall}}(x, y; u_y(x,t), \epsilon_{\mathrm{ads}}, \sigma_{\mathrm{rough}}) = V_{\mathrm{rep}}\!\left(y - y_w(x,t)\right) - \epsilon_{\mathrm{ads}}\,V_{\mathrm{vdW}}\!\left(y - y_w(x,t)\right)$$
  where $y_w(x,t) = y_0 + u_y(x,t) + \sigma_{\mathrm{rough}}\,h_{\mathrm{rough}}(x)$ combines dynamic thermal wall displacement $u_y(x,t)$ and quenched atomic-scale surface roughness $h_{\mathrm{rough}}(x)$ (bandlimited to include roton wavevectors $k_x \sim 1.5\text{–}2.2\ \mathrm{\AA}^{-1}$!).
- **Exact Symplectic Wall–Fluid Energy Exchange & Heat-Flux Measurement**:
  - At every split-step kick, compute exact conservative wall force $F_{w,i} = -\frac{\partial}{\partial u_{y,i}} \int |\psi(x,y)|^2 V_{\mathrm{wall}}\,\mathrm{d}x\,\mathrm{d}y$ (exact Newton third-law energy conservation when thermostats are off!).
  - Measure exact **instantaneous interfacial heat flux** $q_{\mathrm{int}}(t) = \frac{1}{L_x} \sum_i F_{w,i} \dot{u}_{y,i}$ (converted from $\mathrm{eV/(\AA\cdot fs)}$ to SI $\mathrm{W/m^2}$ using exact physical constants and documented slab thickness!) and **interfacial Kapitza conductance** $h_K(T) = \langle q_{\mathrm{int}} \rangle / (T_w - T_{\mathrm{He}})$.
  - Measure **adsorbed layer density profile** $\bar{\rho}(y) = \langle |\psi(x,y)|^2 \rangle_x$ (quantifying peak layering ratio $\rho_{\mathrm{peak}}/\rho_0$) and **transmitted wavenumber power spectrum** $S_{\mathrm{trans}}(k)$ (explicitly separating low-$k$ phonon power $k < 1.3\ \mathrm{\AA}^{-1}$ from roton-band power $1.5 \le k \le 2.3\ \mathrm{\AA}^{-1}$!).
- **Analytical Classical AMM Reference (`amm_theory.py`)**:
  Implement the exact Khalatnikov (1952) Acoustic Mismatch Model conductance $h_K^{\mathrm{AMM}}(T)$ for Cu/Nb–$^4\mathrm{He}$ so every microscopic measurement and learned model is benchmarked directly against classical AMM!

---

## 3. Thermodynamically Consistent `KapitzaInterfaceLWM` (`model_kapitza.py`) & Macroscopic Bridge (`macro_bridge.py`)

- **`KapitzaInterfaceLWM(nn.Module)`**:
  Predicts heat flux $q_w = \mathcal{Q}_\theta(T_w, T_{\mathrm{He}}, \epsilon_{\mathrm{ads}}, \sigma_{\mathrm{rough}})$ via a strictly nonnegative, physically structured conductance kernel:
  $$\mathcal{Q}_\theta(T_w, T_{\mathrm{He}}, \epsilon_{\mathrm{ads}}, \sigma_{\mathrm{rough}}) = (T_w - T_{\mathrm{He}})\,\left[G_{\mathrm{ph},\theta}(\bar{T}) + G_{\mathrm{ads},\theta}(\bar{T}, \epsilon_{\mathrm{ads}}) + G_{\mathrm{rot},\theta}(\bar{T}, \epsilon_{\mathrm{ads}}, \sigma_{\mathrm{rough}})\,e^{-\Delta_{\mathrm{roton}}/(k_B \bar{T})}\right]$$
  where $G_{\mathrm{ph}}, G_{\mathrm{ads}}, G_{\mathrm{rot}} \ge 0$ (strictly nonnegative via `softplus`), $\bar{T} = \frac{1}{2}(T_w + T_{\mathrm{He}})$ (or integrated over $[T_{\mathrm{He}}, T_w]$ for exact nonlinear $T_w^n - T_{\mathrm{He}}^n$ behavior!).
  - Guarantees $\mathcal{Q}_\theta(T, T) \equiv 0$, $(T_w - T_{\mathrm{He}})\mathcal{Q}_\theta \ge 0$ (Second Law!), and exact interpretable decomposition into **phonon vs. adsorbed-layer vs. roton** conductance fractions!
- **`UnconstrainedKapitzaBaseline`**: matched-parameter unconstrained MLP predicting $q_w(T_w, T_{\mathrm{He}}, \epsilon_{\mathrm{ads}}, \sigma_{\mathrm{rough}})$ without equilibrium or Second-Law constraints.
- **`macro_bridge.py`**: Clean wrapper inverting $q_w = \mathcal{Q}_\theta(T_w, T_{\mathrm{He}}, \epsilon_{\mathrm{ads}}, \sigma_{\mathrm{rough}})$ for $T_w(q_w, T_{\mathrm{He}})$ via monotone Newton/bisection and plugging directly into `He2-Wall-LWM` (from `pxd_md_world.he2_wall_ht`) to simulate macroscopic pulsed wall temperature evolution $T_w(t)$ for bare vs. adsorbed vs. rough walls!

---

## 4. Verification Suite (`tests/test_he2_kapitza.py`)

Fast, deterministic CPU unit tests (`pytest -q` runs in $< 20\ \mathrm{s}$) verifying:
1. **Exact Wall–Fluid Energy Conservation (NVE Microcanonical Limit)**:
   - With thermostats disabled ($\gamma = 0$), coupled vibrating atomic wall + `OTGPEOracle` $^4\mathrm{He}$ conserves total wall+fluid energy to $< 10^{-4}$ relative oscillation and preserves condensate norm to $< 10^{-12}$ (`float64`).
2. **Spontaneous Adsorbed Solidified-He Layering**:
   - With $\epsilon_{\mathrm{ads}} > 0$, imaginary-time ground state spontaneously forms a sharp dense adsorbed peak ($\rho_{\mathrm{peak}} / \rho_0 > 1.5$) adjacent to the wall, whereas bare repulsive wall ($\epsilon_{\mathrm{ads}} = 0$) has $\rho_{\mathrm{peak}} / \rho_0 \le 1.15$.
3. **Thermodynamic Invariants of `KapitzaInterfaceLWM`**:
   - Exact zero flux at $T_w = T_{\mathrm{He}}$ ($|\mathcal{Q}_\theta(T, T)| < 10^{-14}$), strict Clausius positivity $(T_w - T_{\mathrm{He}})\mathcal{Q}_\theta \ge 0$ across 200 random states, and exact monotonicity $\partial \mathcal{Q}_\theta / \partial T_w > 0$ so Newton inversion $T_w(q_w, T_{\mathrm{He}})$ is unique and converges to $< 10^{-12}\ \mathrm{K}$!
4. **Macroscopic Bridge Compatibility**:
   - `macro_bridge.py` cleanly drives `He2WallLWM` without modifying any existing Milestone 1–4 APIs.

---

## 5. GPU Microscopic Sweep, Anomaly Proof & Macroscopic Bridge Benchmark (`benchmarks/run_he2_kapitza_bench.py`)

Execute on **`hpc-cluster` GPU cluster** (`jsub -q gpu -gpgpu 1`, dedicated subfolder `/path/to/hpc_home/running/PxD_MD_World_v010_he2_kapitza/`, plus `--fast-cpu` local flag):
1. **Benchmark A (Microscopic 3-Way Kapitza Anomaly Proof)**:
   - Run coupled GPU trajectories across $T_{\mathrm{He}} \in \{1.4, 1.6, 1.8, 1.95, 2.05\}\ \mathrm{K}$, varied $\Delta T = T_w - T_{\mathrm{He}} \in [0.05, 0.50]\ \mathrm{K}$, and the 3 surface classes: **Bare Flat (AMM)**, **Adsorbed Layered**, and **Adsorbed + Rough (Roton-Active)**.
   - Quantify enhancement factor $h_K / h_K^{\mathrm{bare}}$, adsorbed density peak $\rho_{\mathrm{peak}}/\rho_0$, and transmitted roton-band spectral fraction $P_{\mathrm{roton}} / P_{\mathrm{total}}$!
2. **Benchmark B (`KapitzaInterfaceLWM` vs. AMM vs. Unconstrained MLP)**:
   - Compare held-out interfacial heat-flux RMSE, Second-Law violation rate, equilibrium zero-flux drift, and phonon/adsorbed/roton conductance channel breakdown across $T$.
3. **Benchmark C (Three-Scale Macroscopic Wall-Temperature Prediction)**:
   - Feed the learned `KapitzaInterfaceLWM` into `He2-Wall-LWM` under a $10\ \mathrm{kW/m^2}$ macroscopic heat pulse at $1.90\ \mathrm{K}$, quantifying how atomic-scale adsorption and roton-active roughness dramatically lower macroscopic peak solid-wall temperature $T_w^{\max}$ compared to a bare AMM wall!

---

## 6. Deliverables

1. `src/pxd_md_world/he2_kapitza/`:
   - `__init__.py`, `amm_theory.py`, `oracle_kapitza_interface.py`, `model_kapitza.py`, `macro_bridge.py`.
2. `tests/test_he2_kapitza.py` (all new + all 223 existing tests passing via `pytest -q`, zero `ruff` errors).
3. `benchmarks/run_he2_kapitza_bench.py` + `benchmarks/he2_kapitza_benchmark.json` + `checkpoints/he2_kapitza.pt` + `benchmarks/hpc/he2_kapitza.sh`.
4. `scripts/render_he2_kapitza_results.py` producing:
   - `outputs/he2_kapitza_summary.png` (4-panel publication figure: (a) Adsorbed solidified-He density profile $\bar{\rho}(y)/\rho_0$ & transmitted liquid spectrum $S(k)$ showing roton-peak activation at $k_{\mathrm{roton}} = 1.93\ \mathrm{\AA}^{-1}$, (b) Kapitza conductance $h_K(T)$ comparison: Bare Flat vs Adsorbed vs Adsorbed+Rough vs classical AMM, (c) `KapitzaInterfaceLWM` channel decomposition [phonon / adsorbed-layer / roton] & held-out accuracy vs Unconstrained MLP, (d) Macroscopic `He2-Wall-LWM` pulsed solid-wall temperature $T_w(t)$ predicted from first-principles surface structure!).
   - `outputs/he2_kapitza_interface.gif` (animated microscopic atomic-wall vibration + adsorbed He layering + roton wavepacket radiation into bulk $^4\mathrm{He}$!).
5. Append a concise, honest Flagship #2 (Microscopic Kapitza Anomaly) section to `README.md`.
6. Do **NOT** commit or push to git.
