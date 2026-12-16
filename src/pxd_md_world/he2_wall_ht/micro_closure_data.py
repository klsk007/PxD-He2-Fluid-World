"""Windowed counterflow observations on an OT helium slab.

Use a no-slip normal bath at the pinning wall. Its velocity in the initial
condensate frame is v along x. In coordinates translated with the wall the
S Hamiltonian is H - v P_x, so the pins are static and a periodic field
needs no quantized phase twist. The O generator is already H - v P_x - mu N
in SPGPEThermostat. Switch off *both* frame advection and bath drift to
measure free decay from the actual driven state.

The slab is invariant along a vortex line. A count per square angstrom is
1e20 m^-2, and L xi0², dL xi0² tau0 and f xi0/(rho v_L²) are dimensionless.
The finite-slab onset is an operational winding diagnostic, not a bulk
Landau speed measurement. There is no imposed critical velocity or vortex
imprint. We also report how many cores leave the pinning strip.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from itertools import product

import torch

from ..superfluid import (
    ANGSTROM_PER_FS_TO_M_S,
    HBAR_EV_FS,
    OTGPEOracle,
    SPGPEThermostat,
    mass_current,
    plaquette_winding,
)
from ..units import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL

XI0_M = 1e-10
V_L = 58.0
TAU0_S = XI0_M / V_L
_EV_A4_TO_N_M3 = 1.602176634e-19 / 1e-10**4

# Model parameters. The line length sets thermal averaging and the cutoff
# includes the 1.93 / Å roton minimum. The bumps exceed the bulk interaction
# scale (~2.35 meV) but have finite, resolved density after relaxation.
MICRO_SETTINGS = {
    "dx_A": 0.5,
    "slab_A": 512.0,
    "pin_height_eV": 0.0035,
    "pin_width_A": 1.2,
    "pin_spacing_A": 8.0,
    "gamma0": 2.0,
    "cutoff_inv_A": 2.5,
    "relax_steps": 60,
    "relax_dt_fs": 10.0,
}


class _FineField:
    """One-band adapter for SPGPE's Hamiltonian and unitary-step protocols."""

    def __init__(self, oracle, potential, spectrum, drift, kx):
        self.shape, self.dv = oracle.shape, oracle.dv
        self.kx = kx
        self.k = oracle.k.unsqueeze(-2)
        self.free = oracle.kinetic.to(spectrum)
        self.potential = potential
        # Local buffer bindings only. The unshifted lab dispersion goes to O.
        # A single collective wall coordinate at zero with the summed pin
        # spectrum gives exactly the net force, since pin-pair forces cancel.
        wall = copy.copy(oracle)
        wall._buffers = oracle._buffers.copy()
        wall.core = spectrum
        wall.kinetic = oracle.kinetic - HBAR_EV_FS * (oracle.k @ drift)
        self.wall = wall

    @property
    def hamiltonian(self):
        return self

    def dispersion(self):
        return self.free[..., None, None]

    def mu_and_force(self, rho, positions):
        delta = rho[..., 0] - self.wall.rho0
        mu = self.wall._chemical_potential(delta, torch.fft.fftn(delta), self.potential)
        return mu[..., None], None

    def step(self, field, *args, **kwargs):
        psi, r, p = self.wall.step(field[..., 0], *args, **kwargs)

        # Isolate the deterministic substep's momentum change so the two
        # stochastic kicks can be measured independently of the pin force.
        # Parseval form of integrated mass_current, same Nyquist convention.
        def momentum(z):
            spectrum = torch.fft.fftn(z, norm="ortho")
            return self.dv * HBAR_EV_FS * (self.kx * spectrum.abs().square()).sum()

        self.unitary_jump = momentum(psi) - momentum(field[..., 0])
        return psi[..., None], r, p


def _prepare(oracle, roughnesses):
    cfg = MICRO_SETTINGS
    length = oracle.shape[0] * oracle.dx
    capacity = max(1, round(length / cfg["pin_spacing_A"]))
    fields, spectra, pins = [], [], []
    for xi in roughnesses:
        count = round(capacity * xi)
        j = torch.arange(count, device=oracle.k.device, dtype=oracle.k.dtype)
        x = (j + 0.5) * (length / max(count, 1))
        r = torch.stack((x, torch.full_like(x, length / 2)), dim=-1)
        fields.append(
            oracle.relax_ground_state(r, steps=cfg["relax_steps"], dt_fs=cfg["relax_dt_fs"])
        )
        spectra.append(oracle._spectrum(r).sum(-1))
        pins.append(r / oracle.dx)
    return torch.stack(fields), torch.stack(spectra), pins


@torch.no_grad()
def simulate_counterflow(
    temperature_k: float,
    velocities: Sequence[float],
    roughnesses: Sequence[float],
    *,
    n: int = 64,
    device="cpu",
    seed: int = 0,
    dt_fs: float = 40.0,
    window_steps: int = 20,
    drive_windows: int = 20,
    decay_windows: int = 10,
    capture: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Run the Cartesian product at one temperature with paired thermal noise.

    Each row records the two endpoint densities L0,L (m^-2), signed dL
    (m^-2 s^-1), forces on the condensate (N/m³), and dissipative power
    (W/m³). P = hbar integral Im(psi* grad psi) dA. The S kick gives the
    wall reaction directly. Subtracting the sum of S momentum changes
    from the window change gives the exchange at the two O kicks. Report
    spatial aliasing (the remaining balance error) separately. Noisy signed
    exchange can reverse over a short window. Keep drag_raw and project
    onto the dissipative half-line only for drag and power. Zero drift
    supplies no work. Frames follow the final (velocity, roughness) pair
    with density in x,y order and pin and core coordinates in grid units.
    """
    pairs = list(product(map(float, velocities), map(float, roughnesses)))
    if not pairs or any(not (0 <= x <= 1 and 0 <= v < math.inf) for v, x in pairs):
        raise ValueError("Provide nonnegative speeds and roughness values in [0, 1]")
    if not (window_steps > 0 and drive_windows > 0 and decay_windows >= 0 and 0 < dt_fs < math.inf):
        raise ValueError("Invalid simulation duration or time step")
    cfg = MICRO_SETTINGS
    dx = cfg["dx_A"]
    oracle = OTGPEOracle(
        (n, n),
        dx,
        device=device,
        slab_thickness=cfg["slab_A"],
        impurity_strength=cfg["pin_height_eV"],
        impurity_width=cfg["pin_width_A"],
    )
    initial, spectra, pins = _prepare(oracle, roughnesses)
    field = initial.repeat(len(velocities), 1, 1)
    spectra = spectra.repeat(len(velocities), 1, 1)
    potentials = torch.fft.ifft2(spectra).real
    speeds = oracle.k.new_tensor([[v / ANGSTROM_PER_FS_TO_M_S, 0.0] for v, _ in pairs])
    r = oracle.k.new_zeros((1, 2))
    mass = r.new_ones(1)
    gen = torch.Generator(device=device).manual_seed(seed)
    kx = oracle.k[..., 0].clone()
    if n % 2 == 0:
        kx[n // 2].zero_()
    template = _FineField(oracle, potentials[0], spectra[0], speeds[0], kx)
    thermostat = SPGPEThermostat(
        template, temperature_k, gamma0=cfg["gamma0"], cutoff_inv_a=cfg["cutoff_inv_A"]
    )

    def advance(psi, velocity, potential, spectrum):
        bath = copy.copy(thermostat)
        bath.integrator = _FineField(oracle, potential, spectrum, velocity, kx)
        bath.normal_velocity = velocity
        # Reset the coordinate and momentum every step. The kick is read
        # out before discarding the unphysical final free drift.
        z, _, dp = bath.step(psi[..., None], r, r, mass, dt_fs, generator=gen)
        return z[..., 0], -dp[0, 0] / ACCEL, bath.integrator.unitary_jump

    step = torch.vmap(advance, randomness="same")
    momentum = torch.vmap(lambda z: mass_current(z, dx)[..., 0].sum() * oracle.dv * HBAR_EV_FS)
    previous = momentum(field)
    winding = plaquette_winding(field, (1, 2))
    counts = winding.abs().sum((1, 2))
    distance = (torch.arange(n, device=device) + 0.5 - n / 2).abs() * dx
    outside = distance > 2 * cfg["pin_width_A"]
    area = (n * dx) ** 2
    duration = window_steps * dt_fs
    force_scale = _EV_A4_TO_N_M3 / (area * cfg["slab_A"] * duration)
    observations, frames = [], []
    for i in range(drive_windows + decay_windows):
        drive = i < drive_windows
        drift = speeds if drive else torch.zeros_like(speeds)
        impulse = unitary = 0.0
        for _ in range(window_steps):
            field, kick, jump = step(field, drift, potentials, spectra)
            impulse = impulse + kick
            unitary = unitary + jump
        winding = plaquette_winding(field, (1, 2))
        total = winding.abs().sum((1, 2))
        detached = (winding.abs() * outside).sum((1, 2))
        current = momentum(field)
        pin = impulse * force_scale
        bath = (current - previous - unitary) * force_scale
        alias = (unitary - impulse) * force_scale
        observations.append(torch.stack((counts, total, detached, pin, bath, alias), 1))
        counts, previous = total, current
        if capture:
            w = winding[-1]
            frames.append(
                {
                    "t_ps": (i + 1) * duration * 1e-3,
                    "phase": "drive" if drive else "decay",
                    "T": temperature_k,
                    "v": pairs[-1][0] if drive else 0.0,
                    "xi": pairs[-1][1],
                    "dx": dx,
                    "pins": pins[-1].tolist(),
                    "density": (field[-1].abs().square() / oracle.rho0).tolist(),
                    "plus": (torch.nonzero(w > 0) + 0.5).tolist(),
                    "minus": (torch.nonzero(w < 0) + 0.5).tolist(),
                }
            )
    data = torch.stack(observations).cpu()
    if not torch.isfinite(data).all():
        raise FloatingPointError("Nonfinite OTGPE/SPGPE window")
    rows = []
    for i, batch in enumerate(data.tolist()):
        for (speed, xi), (start, count, detached, pin, bath, alias) in zip(pairs, batch):
            v = speed if i < drive_windows else 0.0
            raw = pin + bath
            drag = max(raw, 0.0) if v else 0.0
            l0, lines = start * 1e20 / area, count * 1e20 / area
            rows.append(
                {
                    "T": temperature_k,
                    "seed": seed,
                    "v": v,
                    "xi": xi,
                    "drive_v": speed,
                    "phase": "drive" if i < drive_windows else "decay",
                    "t_ps": (i + 1) * duration * 1e-3,
                    "dt_ps": duration * 1e-3,
                    "count": int(count),
                    "outside_count": int(detached),
                    "L0": l0,
                    "L": lines,
                    "dL": (lines - l0) / (duration * 1e-15),
                    "pin_force": pin,
                    "bath_force": bath,
                    "momentum_residual": alias,
                    "drag_raw": raw,
                    "drag": drag,
                    "power": drag * v,
                }
            )
    return rows, frames
