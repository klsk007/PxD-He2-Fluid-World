# HE2_WALL_HEAT_TRANSFER_SPEC.md · Thermodynamically Consistent Latent World Model (`He2-Wall-LWM`) for Superfluid $^4\mathrm{He}$ (He II) Wall Heat Transfer

## 1. Mission & Scientific Objective

Extend `pxd_md_world` (`G:\antigravity\MD World Model`) with a clean, self-contained subpackage **`pxd_md_world.he2_wall_ht`** implementing a **Thermodynamically Consistent Latent World Model (`He2-Wall-LWM`)** for **macroscopic superfluid $^4\mathrm{He}$ (He II, $1.4\ \mathrm{K} \le T < T_\lambda = 2.1768\ \mathrm{K}$) wall heat transfer** governed by the **2D incompressible-total-mass HVBK (Hall–Vinen–Bekarevich–Khalatnikov) two-fluid equations + Vinen quantum-vortex-line density + Kapitza solid-wall thermal boundary resistance**.

This bridges the microscopic quantum fluid `CS-LWM` (Chapter VII) to **engineering cryogenic wall heat transfer** (superconducting magnet cooling, SRF cavity pulsed heating, cryogenic channels) and proves three things quantitatively:
1. **Exact Second-Sound Wave Propagation vs. Artificial Numerical Diffusion**:
   - In He II, heat pulses at a solid wall propagate as **second sound** (entropy/temperature waves at $c_2(T) \approx 18\text{–}20\ \mathrm{m/s}$ near $1.8\text{–}1.95\ \mathrm{K}$), not ordinary Fourier diffusion.
   - Standard unconstrained neural PDE surrogates smear out second-sound wavefronts via artificial dissipation and violate wall mass-flux conservation ($\nabla \cdot \mathbf{j} \ne 0$).
   - By combining a **wall-resolved hybrid Fourier–stretched-grid autoencoder**, a **reversible–irreversible O–S–O thermodynamic splitting integrator** (exact entropy-production ledger $\dot{S}_{\mathrm{irr}} \ge 0$), and an **inference-time `PxD-SCF` variational pressure projection** ($\nabla \cdot \mathbf{j} = 0$ with exact non-periodic wall Neumann BCs and implicit Sternheimer adjoint), `He2-Wall-LWM` preserves sharp second-sound thermal waves, exact Gorter–Mellink $q \propto (\nabla T)^{1/3}$ steady-state heat transport, and strict global energy/mass-flux balance over thousands of macro-steps.
2. **Exact Wall Kapitza Thermal Jump & Counterflow Physics**:
   - Directly resolves both the **solid-wall Kapitza temperature jump** $q_w = a_K (T_w^n - T_{\mathrm{He}}^n)$ and the **zero-net-mass-flux counterflow boundary layer** ($v_{n,y} = q_w / (\rho s T)$, $v_{s,y} = -(\rho_n/\rho_s) v_{n,y}$, $j_y \equiv 0$).
3. **Engineering Discovery Showcase (Pulsed High-Heat-Flux Margin to $T_\lambda$ Quench)**:
   - Using accelerated `He2-Wall-LWM` rollouts on unseen spatially inhomogeneous & pulsed wall heating profiles $q_w(x,t)$ (mimicking localized superconducting magnet hot spots), rapidly predict peak wall temperature $T_w^{\max}(t)$, transient Vinen vortex-tangle growth $L(\mathbf{r},t)$, and **time-to-$\lambda$-transition ($T_{\mathrm{He}} \to T_\lambda$ quench onset)** across parameter sweeps at $>10\times$ speedup over the fine-grid HVBK Oracle.

### Strict Non-Modification & Compatibility Boundaries
- **DO NOT** modify any file inside `upstream/` (`upstream/PxD-World` and `upstream/PxD-TransJEPA` are strictly read-only).
- Keep all existing `pxd_md_world` modules (including `pxd_md_world.superfluid`), public exports, CLI entry points, and existing `tests/` 100% intact and passing.

---

## 2. Physical Units, Experimental He II Properties & Fine-Grid HVBK Oracle

### 2.1 Units & Experimental $^4\mathrm{He}$ (He II) Thermodynamic Properties (`properties_he2.py`)
Use **SI units** ($\mathrm{m}, \mathrm{s}, \mathrm{kg}, \mathrm{K}, \mathrm{J}, \mathrm{W}, \mathrm{Pa}$) throughout.

Implement smooth, `torch`-differentiable ($C^2$ cubic-spline / monotone Hermite) thermodynamic property functions over $T \in [1.30, 2.15]\ \mathrm{K}$ anchored directly to the gold-standard **Donnelly & Barenghi (1998, *J. Phys. Chem. Ref. Data* 27, 1217)** experimental $^4\mathrm{He}$ saturated-vapor-pressure tables:
- Lambda temperature: $T_\lambda = 2.1768\ \mathrm{K}$; circulation quantum $\kappa = h / m_4 = 9.97 \times 10^{-8}\ \mathrm{m^2/s}$.
- Anchor table (verify interpolation accuracy in unit tests):
  - $T = 1.50\ \mathrm{K}$: $\rho = 145.2\ \mathrm{kg/m^3}$, $\rho_n/\rho = 0.111$, $s = 198\ \mathrm{J/(kg\cdot K)}$, $c_p = 1120\ \mathrm{J/(kg\cdot K)}$, $\eta_n = 1.38\times 10^{-6}\ \mathrm{Pa\cdot s}$, $A_{\mathrm{GM}} = 500\ \mathrm{m\cdot s/kg}$, $B = 1.13$.
  - $T = 1.70\ \mathrm{K}$: $\rho = 145.3\ \mathrm{kg/m^3}$, $\rho_n/\rho = 0.228$, $s = 395\ \mathrm{J/(kg\cdot K)}$, $c_p = 2120\ \mathrm{J/(kg\cdot K)}$, $\eta_n = 1.32\times 10^{-6}\ \mathrm{Pa\cdot s}$, $A_{\mathrm{GM}} = 700\ \mathrm{m\cdot s/kg}$, $B = 1.07$.
  - $T = 1.80\ \mathrm{K}$: $\rho = 145.4\ \mathrm{kg/m^3}$, $\rho_n/\rho = 0.313$, $s = 535\ \mathrm{J/(kg\cdot K)}$, $c_p = 2810\ \mathrm{J/(kg\cdot K)}$, $\eta_n = 1.35\times 10^{-6}\ \mathrm{Pa\cdot s}$, $A_{\mathrm{GM}} = 850\ \mathrm{m\cdot s/kg}$, $B = 1.07$.
  - $T = 1.90\ \mathrm{K}$: $\rho = 145.5\ \mathrm{kg/m^3}$, $\rho_n/\rho = 0.420$, $s = 720\ \mathrm{J/(kg\cdot K)}$, $c_p = 3790\ \mathrm{J/(kg\cdot K)}$, $\eta_n = 1.39\times 10^{-6}\ \mathrm{Pa\cdot s}$, $A_{\mathrm{GM}} = 1150\ \mathrm{m\cdot s/kg}$, $B = 1.11$.
  - $T = 2.00\ \mathrm{K}$: $\rho = 145.7\ \mathrm{kg/m^3}$, $\rho_n/\rho = 0.553$, $s = 944\ \mathrm{J/(kg\cdot K)}$, $c_p = 5180\ \mathrm{J/(kg\cdot K)}$, $\eta_n = 1.54\times 10^{-6}\ \mathrm{Pa\cdot s}$, $A_{\mathrm{GM}} = 1500\ \mathrm{m\cdot s/kg}$, $B = 1.24$.
  - $T = 2.10\ \mathrm{K}$: $\rho = 145.9\ \mathrm{kg/m^3}$, $\rho_n/\rho = 0.741$, $s = 1227\ \mathrm{J/(kg\cdot K)}$, $c_p = 7510\ \mathrm{J/(kg\cdot K)}$, $\eta_n = 1.82\times 10^{-6}\ \mathrm{Pa\cdot s}$, $A_{\mathrm{GM}} = 2500\ \mathrm{m\cdot s/kg}$, $B = 1.65$.
  - $T = 2.15\ \mathrm{K}$: $\rho = 146.1\ \mathrm{kg/m^3}$, $\rho_n/\rho = 0.880$, $s = 1420\ \mathrm{J/(kg\cdot K)}$, $c_p = 9900\ \mathrm{J/(kg\cdot K)}$, $\eta_n = 2.10\times 10^{-6}\ \mathrm{Pa\cdot s}$, $A_{\mathrm{GM}} = 4500\ \mathrm{m\cdot s/kg}$, $B = 2.50$.
- **Exact Landau Second-Sound Speed Check**:
  $$c_2(T) = \sqrt{\frac{\rho_s(T) s(T)^2 T}{\rho_n(T) c_p(T)}}$$
  At $T = 1.90\ \mathrm{K}$, assert $c_2(1.90\ \mathrm{K}) \in [18.2, 19.6]\ \mathrm{m/s}$ (experiment: $18.9\ \mathrm{m/s}$).
- **Kapitza Wall Conductance Law** (typical Cu/Nb–He II interface):
  $$q_w = a_K \left(T_w^n - T_{\mathrm{He}}^n\right), \qquad a_K = 600\ \mathrm{W/(m^2\cdot K^n)},\quad n = 3.2$$
  (configurable per wall material; yields linearized $h_K(1.90\ \mathrm{K}) = n a_K T^{n-1} \approx 7.9\ \mathrm{kW/(m^2\cdot K)}$).

### 2.2 Governing 2D HVBK + Vinen + Kapitza Wall Heat Transfer Equations (`oracle_hvbk_wall.py`)
Domain: 2D cryogenic cooling channel $(x, y) \in [0, L_x) \times [0, H]$ (default $L_x = 0.02\ \mathrm{m}$, $H = 0.01\ \mathrm{m}$; periodic in $x$, solid walls at $y = 0$ heated wall and $y = H$ cooled bath wall).
Discretization: Uniform Fourier-compatible grid in $x$ ($N_x = 64$ or $128$) and **wall-clustered stretched finite-volume / Chebyshev grid in $y$** ($N_y = 64$ or $96$, clustered near $y = 0$ and $y = H$ to resolve thermal/viscous boundary layers cleanly without Gibbs ringing).

State variables: normal-fluid velocity $\mathbf{v}_n = (v_{n,x}, v_{n,y})$, superfluid velocity $\mathbf{v}_s = (v_{s,x}, v_{s,y})$, temperature $T(\mathbf{r},t)$ (or entropy density $S = \rho s(T)$), and dynamic quantum vortex-line density $L(\mathbf{r},t) \ge 0$.
Define total mass flux $\mathbf{j} = \rho_n \mathbf{v}_n + \rho_s \mathbf{v}_s$ and counterflow velocity $\mathbf{w} = \mathbf{v}_n - \mathbf{v}_s$.

1. **Normal-Fluid Momentum**:
   $$\rho_n \left(\frac{\partial \mathbf{v}_n}{\partial t} + (\mathbf{v}_n \cdot \nabla)\mathbf{v}_n\right) = -\frac{\rho_n}{\rho}\nabla p - \rho_s s \nabla T + \eta_n \nabla^2 \mathbf{v}_n - \mathbf{F}_{ns}$$
2. **Superfluid Momentum**:
   $$\rho_s \left(\frac{\partial \mathbf{v}_s}{\partial t} + (\mathbf{v}_s \cdot \nabla)\mathbf{v}_s\right) = -\frac{\rho_s}{\rho}\nabla p + \rho_s s \nabla T + \mathbf{F}_{ns}$$
   *(Note: summing (1) and (2) cancels $\pm \rho_s s \nabla T$ and $\pm \mathbf{F}_{ns}$ identically, ensuring exact bulk momentum conservation!)*
3. **Total-Mass Incompressibility Projection (Filters $230\ \mathrm{m/s}$ First Sound, Preserves Exact $19\ \mathrm{m/s}$ Second Sound)**:
   $$\nabla \cdot \mathbf{j} = \nabla \cdot (\rho_n \mathbf{v}_n + \rho_s \mathbf{v}_s) = 0$$
   Enforced at every step via exact elliptic pressure projection solving $\nabla \cdot (\nabla p) = \frac{1}{\Delta t}\nabla \cdot \mathbf{j}^*$ with homogeneous Neumann wall BCs $\left.\frac{\partial p}{\partial y}\right|_{y=0,H} = 0$ (using FFT in $x$ + tridiagonal/PCG solve in $y$ so the Oracle is exact and fast on GPU!).
4. **Thermodynamically Consistent Entropy / Temperature Evolution**:
   $$\frac{\partial (\rho s)}{\partial t} + \nabla \cdot (\rho s \mathbf{v}_n) = \frac{1}{T}\left(\mathbf{F}_{ns}\cdot \mathbf{w} + \Phi_{\mathrm{visc}} + \nabla\cdot(k_{\mathrm{eff}}\nabla T)\right)$$
   where $\Phi_{\mathrm{visc}} = \frac{\eta_n}{2}\|\nabla\mathbf{v}_n + (\nabla\mathbf{v}_n)^\top\|_F^2 \ge 0$ and $\mathbf{F}_{ns}\cdot\mathbf{w} \ge 0$, strictly guaranteeing non-negative internal entropy production $\dot{\sigma}_{\mathrm{irr}} \ge 0$.
5. **Mutual Friction & Vinen Vortex-Line Density Closure** (support both `mode="gorter_mellink"` and `mode="vinen"`):
   - **Gorter–Mellink quasi-steady mode**: $\mathbf{F}_{ns} = A_{\mathrm{GM}}(T)\,\rho_s \rho_n |\mathbf{w}|^2 \mathbf{w}$.
   - **Transient Vinen mode** (default for pulsed heating):
     $$\mathbf{F}_{ns} = \frac{\kappa B(T)}{3}\frac{\rho_s\rho_n}{\rho} L\,\mathbf{w}, \qquad \frac{\partial L}{\partial t} + \nabla\cdot(L \mathbf{v}_L) = \alpha_V(T) |\mathbf{w}| L^{3/2} - \beta_V(T) L^2 + D_L \nabla^2 L$$
     with $\alpha_V(T), \beta_V(T)$ calibrated so steady-state $L_{\mathrm{eq}} = (\alpha_V / \beta_V)^2 |\mathbf{w}|^2$ reproduces the exact experimental Gorter–Mellink constant $A_{\mathrm{GM}}(T) = \frac{\kappa B(T)}{3\rho}(\alpha_V/\beta_V)^2$!
6. **Exact Wall Heat-Transfer Boundary Conditions**:
   - **Bottom heated wall ($y = 0$)** with prescribed heat flux profile $q_w(x, t) \ge 0$:
     - $v_{n,x}(x, 0) = 0$ (no-slip), $v_{n,y}(x, 0) = \frac{q_w(x, t)}{\rho s T}$,
     - $v_{s,y}(x, 0) = -\frac{\rho_n}{\rho_s} v_{n,y}(x, 0)$ (exact zero net mass flux $j_y(x,0) \equiv 0$), $\left.\frac{\partial v_{s,x}}{\partial y}\right|_{y=0} = 0$ (free-slip),
     - Solid wall temperature output via exact Kapitza jump: $T_w(x, t) = \left(T(x, 0, t)^n + \frac{q_w(x, t)}{a_K}\right)^{1/n}$.
   - **Top cooled bath wall ($y = H$)** at bath temperature $T_0$ (isothermal heat sink):
     - $T(x, H, t) = T_0$, $v_{n,x}(x, H) = 0$, $j_y(x, H) = 0$, with bath heat extraction flux $q_{\mathrm{top}}(x, t) = \rho s T_0 v_{n,y}(x, H)$ self-consistently closing the energy ledger!

---

## 3. `He2-Wall-LWM` World Model Architecture (`src/pxd_md_world/he2_wall_ht/`)

### 3.1 Wall-Resolved Hybrid Spectral–Stretched Autoencoder (`autoencoder.py`)
Compress the fine channel state $\mathbf{u} = (\mathbf{v}_n, \mathbf{v}_s, \delta T, \log(1 + L/L_0)) \in \mathbb{R}^{6 \times N_x \times N_y}$ onto a coarse wall-preserving latent grid $\mathbf{z} \in \mathbb{R}^{C \times G_x \times G_y}$ (e.g., $64 \times 64 \to 16 \times 16 \times C$, preserving wall-clustered spacing in $y$ and periodic $x$-equivariance via 1D FFT in $x$ + non-periodic wall-aware 1D convolutions/projections in $y$).
- **Wall-Flux & Boundary-Value Preservation**: Explicitly retain boundary trace features $(T|_{y=0}, q_w(x,t))$ so Kapitza wall temperature $T_w(x,t)$ and total heat input $Q_{\mathrm{in}}(t) = \int_0^{L_x} q_w(x,t)\,\mathrm{d}x$ suffer zero compression blur.

### 3.2 `PxD-SCF` Variational Elliptic Pressure Projection (`elliptic_scf.py`)
Implement the **inference-time strictly convex variational projection layer** for $\nabla\cdot\mathbf{j} = 0$ on the non-periodic stretched wall grid:
$$\min_{p} \mathcal{J}(p; \mathbf{j}^*) = \frac{1}{2}\int_{\Omega} \left\|\mathbf{j}^* - \nabla p\right\|_2^2\,\mathrm{d}V \quad \text{s.t. } \left.\frac{\partial p}{\partial y}\right|_{y=0,H} = 0$$
- Solved via **Preconditioned Conjugate Gradient (PCG)** (with diagonal/FFT-$x$ preconditioner) to residual $< 10^{-10}$ (`float64`) / $< 10^{-6}$ (`float32`).
- **Zero-Unroll Sternheimer Implicit Adjoint**: Implement a custom `torch.autograd.Function` that backpropagates gradients through the PCG fixed point via one linear adjoint PCG solve instead of unrolling iterations (mirroring `PxD-SCF`!).
- Supports **variable-coefficient elliptic operators** $\nabla\cdot(\alpha(\mathbf{r})\nabla p)$ so the same module immediately generalizes to spatially varying temperature/density fields.

### 3.3 O–S–O Reversible–Irreversible Latent Integrator with Entropy Ledger (`integrator.py`)
At macro-timestep $\Delta\tau \gg \Delta t_{\mathrm{oracle}}$ (e.g., $\Delta\tau = 10 \times \Delta t_{\mathrm{oracle}}$), evolve the latent state $(\mathbf{z}, \mathbf{j}_{\mathrm{lat}}, S_{\mathrm{lat}}, L_{\mathrm{lat}})$ via symmetric **O–S–O** splitting:
1. **Half Irreversible Dissipation & Vortex Relaxation Step (O, $\Delta\tau / 2$)**:
   - Exact positivity-preserving semi-implicit / exponential update for viscous damping + Gorter–Mellink / Vinen mutual friction + Vinen $L$-evolution.
   - Parameterized via a **strictly positive-semidefinite dissipation metric** $\mathbf{M}_\theta(\mathbf{z}) = \mathbf{L}_\theta(\mathbf{z})\mathbf{L}_\theta(\mathbf{z})^\top \succeq 0$ so counterflow kinetic energy dissipation $\Delta E_{\mathrm{diss}} \ge 0$ is **guaranteed non-negative** and transferred identically into the latent entropy/temperature ledger $\Delta S_{\mathrm{irr}} = \Delta E_{\mathrm{diss}} / T \ge 0$!
2. **Full Reversible Wave/Advection + Elliptic Projection Step (S, $\Delta\tau$)**:
   - Learned skew-symmetric / energy-conserving reversible convective + second-sound wave operator (preserving sharp second-sound wavefronts without artificial numerical viscosity),
   - Followed by exact **`PxD-SCF` variational pressure projection** enforcing $\nabla\cdot\mathbf{j} = 0$ and hard wall boundary fluxes ($j_y|_{y=0,H} = 0$, $v_{n,y}|_{y=0} = q_w/(\rho s T)$).
3. **Half Irreversible Dissipation Step (O, $\Delta\tau / 2$)**.

### 3.4 Fair Unconstrained Baseline (`baseline.py`)
Implement `UnconstrainedHe2Baseline` (matched parameter count, same coarse latent grid and macro-step $\Delta\tau$, standard residual FNO/ConvNet trained with multi-step rollout MSE **without** O–S–O entropy ledger or `PxD-SCF` divergence projection) for apples-to-apples ablation.

---

## 4. Verification Suite (`tests/test_he2_wall_ht.py`)

Fast, deterministic CPU unit tests (`pytest -q` runs in $< 15\ \mathrm{s}$) verifying:
1. **Experimental Donnelly–Barenghi He II Properties & Second-Sound Speed**:
   - At $T = 1.90\ \mathrm{K}$: $\rho_n/\rho = 0.420 \pm 0.01$, $s = 720 \pm 15\ \mathrm{J/(kg\cdot K)}$, $c_2(1.90\ \mathrm{K}) \in [18.2, 19.6]\ \mathrm{m/s}$, and Kapitza jump recovers $T_w > T_{\mathrm{He}}$ with exact inverse $a_K(T_w^n - T_{\mathrm{He}}^n) = q_w$ to $< 10^{-12}$.
2. **Exact Second-Sound Wave Propagation & Fountain Pressure in the Oracle**:
   - Launch a small-amplitude 1D thermal pulse ($\delta T = 10^{-3}\ \mathrm{K}$, $L = 0$) in the Oracle and verify the measured pulse propagation speed matches theoretical Landau $c_2(T_0)$ within $< 3\%$.
   - Verify steady thermomechanical equilibrium satisfies the London fountain relation $\nabla p = \rho s \nabla T$ when $\mathbf{v}_n = \mathbf{v}_s = 0$.
3. **Exact Gorter–Mellink $q \propto (\nabla T)^{1/3}$ Scaling & Wall Zero-Net-Mass-Flux**:
   - Under steady 1D wall heating at 3 distinct heat fluxes $q_w \in \{2, 5, 10\}\ \mathrm{kW/m^2}$, verify steady-state bulk $|\nabla T| \propto q_w^{3.0 \pm 0.15}$ (Gorter–Mellink cubic law) AND wall mass flux $|j_y(x, 0)| < 10^{-12}\ \mathrm{kg/(m^2\cdot s)}$.
4. **`PxD-SCF` Non-Periodic Elliptic Projection & Sternheimer Implicit Adjoint**:
   - Projected mass flux satisfies $\|\nabla\cdot\mathbf{j}\|_{\infty} < 10^{-10}$ (`float64`) and $\left.\partial_y p\right|_{y=0,H} = 0$.
   - `torch.autograd.gradcheck` confirms the zero-unroll Sternheimer implicit adjoint matches finite-difference gradients to $< 10^{-6}$!
5. **Exact Thermodynamic Invariants of `He2-Wall-LWM`**:
   - Strict non-negative irreversible entropy production $\Delta S_{\mathrm{irr}} \ge 0$ at every step across 100 random states.
   - Zero-flux adiabatic box ($q_w = 0$): exact total mass-flux conservation and bounded/monotone total energy ledger without blow-up over 500 macro-steps.

---

## 5. GPU Training, Benchmarks & Discovery Showcase (`benchmarks/run_he2_wall_ht_bench.py`)

Execute production dataset generation, training, and benchmarking on **`hpc-cluster` GPU cluster** (`jsub -q gpu -gpgpu 1`, following strict cluster rules in `HPC_HYD81_300K_SPEC.md`: **never** run heavy compute on login nodes; sync code to `/path/to/hpc_home/running/PxD_MD_World_v010_he2_wall_ht/`, submit 1 GPU job, and sync JSON + `.pt`/`.npz` + rendered figures back to local `G:\antigravity\MD World Model`). Also support `--fast-cpu` for local verification.

### 5.1 Training Protocol (Zero Data Leakage)
- Generate diverse 2D He II wall-heating trajectories ($N_x = 64, N_y = 64$, $T_0 \in [1.75, 2.00]\ \mathrm{K}$) spanning:
  - Uniform & localized Gaussian hot-spot wall heating $q_w(x,t)$,
  - Step-function and short pulsed heating (launching sharp second-sound waves + Vinen vortex-tangle fronts),
  - Low-flux linear Landau regime through high-flux Gorter–Mellink turbulent counterflow ($q_w \in [0.5, 25]\ \mathrm{kW/m^2}$).
- Train **`He2-Wall-LWM`** and **`UnconstrainedHe2Baseline`** on identical splits at macro-step $\Delta\tau = 10 \times \Delta t_{\mathrm{oracle}}$.

### 5.2 Benchmark 1: Second-Sound Pulse Fidelity, Gorter–Mellink Scaling & Long-Horizon Stability
On unseen held-out heating protocols, compare **Fine-Grid HVBK Oracle**, **`He2-Wall-LWM`**, and **`UnconstrainedHe2Baseline`**:
1. **Pulsed Second-Sound Wavefront Accuracy**: $L_2$ error on $T(\mathbf{r},t)$ and peak wavefront speed/amplitude preservation (proving zero artificial diffusion).
2. **Steady-State Wall Heat Transfer Curve**: Wall temperature $T_w(q_w)$ (including Kapitza jump) and bulk $\Delta T(q_w)$ vs $q_w$ confirming $q \propto (\Delta T)^{1/3}$.
3. **Long-Horizon Conservation (1,000+ macro-steps)**: Wall/bulk divergence $\|\nabla\cdot\mathbf{j}\|_2$, global energy-ledger drift $|E(t) - E(0) - \int (Q_{\mathrm{in}} - Q_{\mathrm{out}})\,\mathrm{d}t|$, entropy-production positivity rate, and wall-clock speedup (`ms / ms_phys`).

### 5.3 Benchmark 2 (Engineering Discovery Showcase): Localized Superconducting Hot-Spot Quench-Margin Map
Sweep unseen localized heater widths and pulse amplitudes $q_{\mathrm{peak}} \in [5, 40]\ \mathrm{kW/m^2}$ at $T_0 = 1.90\ \mathrm{K}$ using accelerated `He2-Wall-LWM` rollouts to construct the **2D quench-margin phase diagram** (time-to-$T_\lambda$ onset $t_\lambda(q_{\mathrm{peak}}, \tau_{\mathrm{pulse}})$, peak Kapitza wall temperature $T_w^{\max}$, and peak vortex-line density $L_{\max}$), cross-validating key boundary points against the fine-grid HVBK Oracle!

---

## 6. Deliverables

1. `src/pxd_md_world/he2_wall_ht/`:
   - `__init__.py`
   - `properties_he2.py` (Donnelly–Barenghi experimental He II spline tables + Kapitza law)
   - `oracle_hvbk_wall.py` (GPU-accelerated 2D stretched-grid HVBK + Vinen + Kapitza Oracle)
   - `elliptic_scf.py` (`PxD-SCF` non-periodic PCG pressure projection + Sternheimer implicit adjoint)
   - `autoencoder.py` (wall-resolved hybrid Fourier–stretched-grid autoencoder)
   - `integrator.py` (O–S–O reversible–irreversible HVBK latent integrator + exact entropy ledger)
   - `baseline.py` (`UnconstrainedHe2Baseline`)
2. `tests/test_he2_wall_ht.py` (100% passing alongside all existing tests via `pytest -q`, zero `ruff` errors).
3. `benchmarks/run_he2_wall_ht_bench.py` + `benchmarks/he2_wall_ht_benchmark.json` (real GPU-measured metrics).
4. `scripts/render_he2_wall_ht_results.py` producing:
   - `outputs/he2_wall_ht_summary.png` (4-panel publication figure: (a) Donnelly–Barenghi $c_2(T)$ & $\rho_n/\rho$ validation + Kapitza $T_w(q_w)$ curve, (b) Pulsed second-sound wavefront comparison Oracle vs `He2-Wall-LWM` vs Baseline, (c) Long-horizon divergence $\|\nabla\cdot\mathbf{j}\|$ & global energy/entropy ledger conservation, (d) Localized hot-spot quench-margin phase diagram $t_\lambda(q_{\mathrm{peak}}, \tau_{\mathrm{pulse}})$).
   - `outputs/he2_wall_ht_counterflow.gif` (animated 2D temperature $T$, counterflow velocity $\mathbf{v}_n - \mathbf{v}_s$, and Vinen vortex-line density $L$ under pulsed localized wall heating).
5. Append a concise, honest section to `README.md` documenting `pxd_md_world.he2_wall_ht` and the real measured metrics from `benchmarks/he2_wall_ht_benchmark.json`.
6. Do **NOT** commit or push to git.
