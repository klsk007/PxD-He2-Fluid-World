# HE2_3D_COUNTERFLOW_T1T2_SPEC.md · Flagship Problem #3: 3D Two-Way Coupled Quantum–Classical Counterflow Turbulence (`pxd_md_world.he2_counterflow_3d`)

## 1. Mission & Scientific Objective

Build a self-contained subpackage **`pxd_md_world.he2_counterflow_3d`** in `G:\antigravity\MD World Model` tackling one of the premier unsolved frontiers in quantum turbulence: **3D two-way coupled thermal counterflow between a quantum superfluid (3D GPE/`CS-LWM`) and a dynamic 3D viscous incompressible Navier–Stokes normal fluid**, targeting the **Laminar $\to$ T1 $\to$ T2 turbulence transition**, **normal-fluid excitation by quantized vortices**, **non-classical 3D energy spectra**, and **vortex locking**.

This directly upgrades our Chapter VII static-bath `SPGPEThermostat` into a **full 3D two-way coupled quantum–classical world model (`TwoWayCounterflow3DLWM`)** and proves three things quantitatively:
1. **Two-Way vs. One-Way Coupling (Why Static Normal Fluid Fails)**:
   - Under imposed mean counterflow velocity $v_{ns} = |\langle \mathbf{v}_n \rangle - \langle \mathbf{v}_s \rangle|$ in a 3D periodic box, a **one-way** solver (static uniform $\mathbf{v}_n$) produces zero normal-fluid enstrophy ($\Omega_n \equiv 0$) and zero vortex locking.
   - In our **two-way** momentum-conserving 3D GPE–NS Oracle (`48³`), quantized superfluid vortices exert exact reciprocal mutual-friction back-reaction $\mathbf{F}_{ns}(\psi, \mathbf{v}_n)$ on the normal fluid, triggering:
     - **Laminar regime** (low $v_{ns}$): initial vortex perturbations decay, both fluids stay laminar;
     - **T1 regime** (intermediate $v_{ns}$): sustained superfluid vortex tangle ($L_s > 0$) while normal-fluid turbulent enstrophy $\Omega_n$ remains weak;
     - **T2 regime** (high $v_{ns}$): strong back-reaction drives a sharp surge in normal-fluid turbulent kinetic energy $E_n^{\mathrm{turb}}$ and enstrophy $\Omega_n$, with measurable **superfluid–normal vortex locking** ($\mathcal{C}_{\mathrm{lock}} > 0$) and coupled 3D energy spectra $E_s(k), E_n(k)$!
2. **Structure-Preserving 3D `TwoWayCounterflow3DLWM` (`48³ → 16³`, 27× Spatial Compression)**:
   - Combines a **$U(1)$-equivariant 3D complex superfluid latent field** (strict norm preservation $\|\mathbf{z}\|_2^2$) with an **exact divergence-free 3D latent normal-fluid field** ($\nabla\cdot\mathbf{v}_n = 0$ via 3D spectral Helmholtz–Hodge projection) and a **reciprocal, momentum-conserving O–S–O two-way mutual-friction operator** (guaranteeing exact total momentum balance $\Delta \mathbf{P}_{\mathrm{tot}} = \mathbf{0}$ in undriven decay and nonnegative mutual-friction dissipation $\mathcal{D}_{ns} \ge 0$!).
   - Beats a matched-parameter **3D Unconstrained Neural Baseline** by orders of magnitude on norm conservation, normal-fluid incompressibility, momentum balance, and spectral fidelity, while delivering strong 3D GPU acceleration over the `48³` Oracle!
3. **Accelerated 3D T1 $\to$ T2 Phase-Diagram Sweep**:
   - Sweep counterflow velocity $v_{ns}$ and temperature $T \in \{1.60, 1.85, 2.00\}\ \mathrm{K}$ using `TwoWayCounterflow3DLWM` to map $L_s(v_{ns}, T)$, normal-fluid enstrophy $\Omega_n(v_{ns}, T)$, vortex-locking alignment $\mathcal{C}_{\mathrm{lock}}(v_{ns}, T)$, and 3D energy spectra $E_s(k), E_n(k)$, cross-validating key points directly against the `48³` two-way Oracle!

### Strict Non-Modification & Compatibility Boundaries
- **DO NOT** modify any file inside `upstream/`.
- **Keep ALL 241 existing tests 100% intact and passing!** Put all new code cleanly in `src/pxd_md_world/he2_counterflow_3d/` and `tests/test_he2_counterflow_3d.py`.

---

## 2. 3D Two-Way Coupled GPE–NS Oracle (`oracle_3d_counterflow.py`) & Diagnostics (`diagnostics_t1t2.py`)

Domain: 3D periodic cubic box $[0, L)^3$ (CPU tests `16³`, GPU Oracle `48³`), dimensionless quantum-hydrodynamic units (healing length $\xi = 1$, sound speed $c_s = 1$, $\hbar = 1$, $m = 1$, $\rho_0 = 1$, with explicit documented mapping to $^4\mathrm{He}$ physical units via `pxd_md_world.superfluid` and Donnelly–Barenghi $\rho_n(T)/\rho_s(T)$!).
1. **3D Superfluid Evolution (Split-Step GPE + Local Doppler-Shifted Mutual Friction)**:
   - Unitary Strang split-step for the conservative GPE core $i\partial_t \psi = \left(-\frac{1}{2}\nabla^2 + g(|\psi|^2 - \rho_0)\right)\psi$ (exact norm preservation);
   - Coupled O-step mutual friction with the **local dynamic normal-fluid velocity $\mathbf{v}_n(\mathbf{r}, t)$**:
     $$\delta\psi_{\mathrm{mf}} = -\gamma(T)\,\Delta t\,\left[\mathcal{H}_{\mathrm{sf}}\psi - \mu\psi + i\,\mathbf{v}_n(\mathbf{r},t)\cdot\nabla\psi\right]$$
     followed by exact condensate particle-number renormalization $\|\psi\|_2^2 = N_s$ and **exact momentum-change extraction** $\Delta \mathbf{p}_s(\mathbf{r}) = \mathbf{j}_s^{\mathrm{after}}(\mathbf{r}) - \mathbf{j}_s^{\mathrm{before}}(\mathbf{r})$!
2. **Exact Reciprocal 3D Incompressible Navier–Stokes Normal Fluid**:
   - Receive exact equal-and-opposite mutual-friction impulse: $\mathbf{f}_{ns}(\mathbf{r}) = -\frac{\rho_s}{\rho_n} \frac{\Delta \mathbf{p}_s(\mathbf{r})}{\Delta t}$ (filtered cleanly at the de-aliasing cutoff so **global momentum $\int (\rho_s \mathbf{j}_s + \rho_n \mathbf{v}_n)\,\mathrm{d}^3\mathbf{r}$ is conserved to machine precision** in undriven decay!).
   - Advance $\mathbf{v}_n(\mathbf{r},t)$ via pseudo-spectral RK2/Crank–Nicolson viscous step with **exact 3D spectral Helmholtz–Hodge projection** ($\tilde{\mathbf{v}}_n(\mathbf{k}) \leftarrow \tilde{\mathbf{v}}_n(\mathbf{k}) - \frac{\mathbf{k}\cdot\tilde{\mathbf{v}}_n(\mathbf{k})}{|\mathbf{k}|^2}\mathbf{k}$, enforcing $\|\nabla\cdot\mathbf{v}_n\|_\infty < 10^{-12}$!).
   - Counterflow drive: maintain target mean counterflow velocity $\langle \mathbf{v}_n \rangle - \langle \mathbf{v}_s \rangle = v_{ns}\hat{\mathbf{x}}$ via a uniform zero-mode ($\mathbf{k}=\mathbf{0}$) counterflow forcing (leaving all $\mathbf{k}\ne\mathbf{0}$ turbulent modes 100% unforced by external driving, so ALL normal-fluid turbulence arises strictly from two-way vortex back-reaction!).
3. **3D Quantum-Turbulence Diagnostics (`diagnostics_t1t2.py`)**:
   - Exact 3D quantized vortex-line length density $L_s(t)$ via 3D plaquette phase winding on all $xy, yz, zx$ faces;
   - Normal-fluid turbulent kinetic energy $E_n^{\mathrm{turb}}(t)$, enstrophy $\Omega_n(t) = \frac{1}{2}\langle |\nabla\times\mathbf{v}_n|^2 \rangle$, and Taylor-scale / turbulence intensity ratio;
   - **Vortex-locking alignment** $\mathcal{C}_{\mathrm{lock}}(t) = \frac{\langle \boldsymbol{\omega}_s^{\mathrm{pseudo}} \cdot \boldsymbol{\omega}_n \rangle}{\|\boldsymbol{\omega}_s^{\mathrm{pseudo}}\|_2 \|\boldsymbol{\omega}_n\|_2}$ (with smooth pseudo-vorticity $\boldsymbol{\omega}_s^{\mathrm{pseudo}} = \nabla\mathrm{Re}\,\psi \times \nabla\mathrm{Im}\,\psi$);
   - Shell-averaged 3D kinetic energy spectra $E_s(k)$ and $E_n(k)$!

---

## 3. `TwoWayCounterflow3DLWM` (`integrator_counterflow_3d.py`) & Baseline (`baseline_counterflow_3d.py`)

- **`TwoWayCounterflow3DLWM`** (`48³ → 16³`, 27× spatial compression, macro-step $\Delta\tau = 5\text{–}8\times \Delta t_{\mathrm{oracle}}$):
  - $U(1)$-equivariant 3D spectral complex restriction/autoencoder for $\psi \to \mathbf{z} \in \mathbb{C}^{16^3}$ (exact phase equivariance $\mathcal{E}(e^{i\alpha}\psi) = e^{i\alpha}\mathcal{E}(\psi)$ and norm preservation);
  - Exact divergence-free 3D spectral restriction for $\mathbf{v}_n \to \mathbf{v}_{n,\mathrm{lat}} \in \mathbb{R}^{3\times 16^3}$;
  - Symmetric **O–S–O** integrator:
    - S-step: unitary 3D Strang split-step for superfluid $\mathbf{z}$ + skew-symmetric/de-aliased convective step + exact 3D spectral Helmholtz–Hodge projection for $\mathbf{v}_{n,\mathrm{lat}}$;
    - O-step: learned reciprocal two-way mutual-friction operator exchanging equal-and-opposite momentum between $\mathbf{z}$ and $\mathbf{v}_{n,\mathrm{lat}}$ (exact global momentum conservation in undriven decay + viscous damping in $\mathbf{v}_{n,\mathrm{lat}}$ + strict condensate norm preservation!).
- **`UnconstrainedCounterflow3DBaseline`**: matched-parameter 3D residual CNN/FNO baseline on the exact same `16³` grid without $U(1)$ norm conservation, spectral $\nabla\cdot\mathbf{v}_n = 0$ projection, or reciprocal momentum conservation.

---

## 4. Verification Suite (`tests/test_he2_counterflow_3d.py`)

Fast, deterministic CPU unit tests (`pytest -q` runs in $< 20\ \mathrm{s}$) verifying:
1. **Exact Conservation in 3D Two-Way Oracle (Undriven Decay)**:
   - Condensate norm drift $< 10^{-12}$, normal-fluid divergence $\|\nabla\cdot\mathbf{v}_n\|_\infty < 10^{-12}$, and **exact total momentum conservation** $\|\mathbf{P}_s(t) + \mathbf{P}_n(t) - \mathbf{P}_{\mathrm{tot}}(0)\|_\infty < 10^{-11}$ (`float64`)!
2. **Two-Way Back-Reaction vs. One-Way Static Bath**:
   - Starting from a 3D quantized vortex ring/tangle in quiescent normal fluid ($\mathbf{v}_n(0) = \mathbf{0}$), two-way coupling spontaneously excites nonzero normal-fluid enstrophy $\Omega_n(t) > 0$ and positive vortex-locking correlation $\mathcal{C}_{\mathrm{lock}} > 0$, whereas one-way coupling keeps $\Omega_n \equiv 0$.
3. **3D `TwoWayCounterflow3DLWM` Invariants**:
   - Exact $U(1)$ equivariance ($< 10^{-12}$), exact norm conservation ($< 10^{-12}$), exact normal-fluid incompressibility ($\|\nabla\cdot\mathbf{v}_n\|_\infty < 10^{-12}$), and exact undriven total momentum conservation ($< 10^{-11}$) over 100 macro-steps!
4. **3D Diagnostics Check**:
   - Exact 3D plaquette winding recovers known vortex-ring length on an analytic 3D vortex ring state, and 3D isotropic spectrum $E(k)$ satisfies Parseval's theorem $\sum_k E(k) = E_{\mathrm{kin}}$ to $< 10^{-12}$!

---

## 5. GPU Benchmark & T1 $\to$ T2 Transition Discovery (`benchmarks/run_he2_counterflow_3d_bench.py`)

Execute on **`hpc-cluster` GPU cluster** (`jsub -q gpu -gpgpu 1`, dedicated subfolder `/path/to/hpc_home/running/PxD_MD_World_v010_he2_counterflow_3d/`, plus `--fast-cpu` local flag):
1. **Benchmark A (3D Two-Way Fidelity, Conservation & Speedup)**:
   - Train `16³` `TwoWayCounterflow3DLWM` and matched-parameter `UnconstrainedCounterflow3DBaseline` on `48³` two-way GPE–NS counterflow trajectories.
   - Compare held-out vortex-line density $L_s(t)$, normal-fluid enstrophy $\Omega_n(t)$, vortex-locking $\mathcal{C}_{\mathrm{lock}}(t)$, 3D energy spectra $E_s(k), E_n(k)$, 200-step norm/divergence/momentum conservation, and synchronized GPU speedup (single & batched)!
2. **Benchmark B (Laminar $\to$ T1 $\to$ T2 Counterflow Sweep & Vortex Locking)**:
   - Sweep counterflow velocity $v_{ns}$ across 10–12 values (from subcritical laminar through T1 into strong T2) at $T = 1.85\ \mathrm{K}$ (plus temperature comparison at $1.60\ \mathrm{K}$ and $2.00\ \mathrm{K}$) comparing **Two-Way `48³` Oracle**, **Two-Way `16³` LWM**, and **One-Way Static-$\mathbf{v}_n$ Control**, quantitatively mapping the onset of superfluid tangle ($L_s$), normal-fluid enstrophy surge ($\Omega_n$), vortex-locking alignment ($\mathcal{C}_{\mathrm{lock}}$), and 3D coupled energy spectra!

---

## 6. Deliverables

1. `src/pxd_md_world/he2_counterflow_3d/`:
   - `__init__.py`, `diagnostics_t1t2.py`, `oracle_3d_counterflow.py`, `integrator_counterflow_3d.py`, `baseline_counterflow_3d.py`.
2. `tests/test_he2_counterflow_3d.py` (all new + all 241 existing tests passing via `pytest -q`, zero `ruff` errors).
3. `benchmarks/run_he2_counterflow_3d_bench.py` + `benchmarks/he2_counterflow_3d_benchmark.json` + `checkpoints/he2_counterflow_3d.pt` + `benchmarks/hpc/he2_counterflow_3d.sh`.
4. `scripts/render_he2_counterflow_3d_results.py` producing:
   - `outputs/he2_counterflow_3d_summary.png` (4-panel publication figure: (a) Laminar $\to$ T1 $\to$ T2 transition curves: $L_s(v_{ns})$ and normal-fluid enstrophy $\Omega_n(v_{ns})$ comparing Two-Way Oracle, Two-Way LWM, and One-Way control, (b) 3D coupled kinetic energy spectra $E_s(k)$ & $E_n(k)$ with $k^{-5/3}$ reference slope, (c) Vortex-locking alignment $\mathcal{C}_{\mathrm{lock}}(t)$ & 3D conservation table [norm, $\nabla\cdot\mathbf{v}_n$, total momentum, GPU speedup] vs Unconstrained Baseline, (d) 3D mid-plane slices showing superfluid vortex tangle $|\psi|^2$ + $|\boldsymbol{\omega}_s^{\mathrm{pseudo}}|$ locked with normal-fluid vorticity $|\boldsymbol{\omega}_n|$ in the T2 regime!).
   - `outputs/he2_counterflow_3d_t2.gif` (animated 3D slices of two-way coupled superfluid vortex tangle and normal-fluid vorticity waking up and locking in the T2 counterflow regime!).
5. Append a concise, honest Flagship #3 (3D Two-Way Counterflow Turbulence) section to `README.md`.
6. Do **NOT** commit or push to git.
