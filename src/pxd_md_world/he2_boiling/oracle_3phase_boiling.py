"""Finite-volume reference and shared O–S–O operators for boiling helium.

SI state (batch, 8, nx, ny): vn(x,y), vs(x,y), T, vortex length per
volume, liquid volume fraction, and bottom contact history. The first
four channels are right/upper face velocities. Only the first y cell of
the contact history is active. Pressure is a Lagrange multiplier.

The closed box uses a spatially uniform compensating compression. With
beta=1-phi we advance beta_t + D(beta u) = mdot/rho_v + regularization.
For D u = mdot (1/rho_v - 1/rho_l) - mean this is the liquid equation
with the compensating mean assigned to the liquid. The first O flow
predicts the S-step source. The final pressure correction uses the mass
actually transferred by both O flows.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn.functional import pad

from ..he2_wall_ht import properties_cross_lambda as liquid
from ..he2_wall_ht.integrator import _skew
from ..he2_wall_ht.oracle_hvbk_wall import (
    heat_divergence,
    integral,
    relax,
    transport_lines,
    velocities,
)
from . import properties_3phase as he
from .elliptic_var_rho import VariableDensityGrid


class Column(NamedTuple):
    bath: Tensor
    pressure: Tensor
    rho0: Tensor
    tsat: Tensor
    rho_v: Tensor
    h_fg: Tensor
    c_l: Tensor

    def props(self, t, phi):
        return he.mix(liquid.properties(t), phi, self.rho_v, self.tsat, self.h_fg)

    def capacity(self, phi):
        return phi * self.c_l + (1 - phi) * (self.rho_v * he.CP_V)

    def latent(self, phi):
        return (1 - phi) * (self.rho_v * self.h_fg)

    def enthalpy(self, t, phi):
        return self.capacity(phi) * (t - self.tsat) + self.latent(phi)


class Ledger(NamedTuple):
    net_heat: Tensor  # boundary work, J/m
    entropy: Tensor  # local irreversible production, J/m^3/K
    dissipated: Tensor  # viscous + friction heating, J/m^3
    latent: Tensor  # conversion only, J/m^3
    mdot: Tensor  # step average, kg/m^3/s
    expansion: Tensor  # unmodified source, 1/s
    velocity: Tensor  # projected face speeds, m/s
    reservoir: Tensor  # heat rejected to bath, J/m


def column(grid, bath=2.15, dp=8000.0) -> Column:
    """Fixed hydrostatic reference, dp in Pa. Cache once per rollout.

    Use the secant of the tabulated volumetric energy between bath and
    saturation as a caloric approximation. This preserves the integrated
    liquid heat to saturation, including the lambda anomaly, and allows an
    exact local linear inversion even on a step crossing both transitions.
    """
    t, d = torch.broadcast_tensors(
        *(
            torch.as_tensor(x, device=grid.device, dtype=grid.dtype).reshape(-1, 1, 1)
            for x in (bath, dp)
        )
    )
    p0 = liquid.properties(t)
    pressure = he.saturation_pressure(t) + d + p0.rho * 9.81 * (grid.height - grid.y)
    sat = he.saturation_temperature(pressure)
    delta = sat - t
    near = delta.abs() < 1e-7
    secant = (liquid.thermal_energy(sat) - liquid.thermal_energy(t)) / delta.masked_fill(near, 1)
    c_l = torch.where(near, p0.rho * p0.cp, secant).to(t.dtype)
    return Column(t, pressure, p0.rho, sat, he.vapor_density(pressure), he.latent_heat(sat), c_l)


def equilibrium(grid, col: Column, lines=1e8):
    t = col.bath.expand(-1, grid.nx, grid.ny)
    z = torch.zeros_like(t)
    return torch.stack((z, z, z, z, t, z + lines, z + 1, z), 1)


def energy(grid, u, col: Column):
    """Independent sensible plus latent inventory per unit span (J/m)."""
    return integral(grid, col.enthalpy(u[:, 4], u[:, 6]))


def mixture_velocity(u, col):
    fs = col.props(u[:, 4], u[:, 6]).f_s[:, None]
    return u[:, :2] + fs * (u[:, 2:4] - u[:, :2])


def phase_rate(t, phi, p, evap, cond):
    """Unrestricted Lee evaporation and condensation rates in kg/(m³ s)."""
    x = (t - p.tsat) / p.tsat
    return evap * phi * p.rho_l * x.relu() - cond * (1 - phi) * p.rho_v * (-x).relu()


def _neighbors(a):
    return torch.stack((a.roll(-1, -2), a.roll(-1, -1)), 1)


def _donor(a, v):
    return torch.where(v >= 0, a[:, None], _neighbors(a))


def _incoming(g, x, y):
    return x.roll(1, -2) / g.dx + pad(y[..., :-1], (1, 0)) / g.dy


def _limit(g, b, flux, dt):
    """Pairwise conservative flux correction for available and free volume."""
    x, y = flux.unbind(1)
    xp, yp, xn, yn = x.relu(), y.relu(), (-x).relu(), (-y).relu()
    out = xp / g.dx + yp / g.dy + _incoming(g, xn, yn)
    inc = xn / g.dx + yn / g.dy + _incoming(g, xp, yp)
    give = (b / (dt * out).clamp_min(1e-25)).clamp_max(1)
    take = ((1 - b) / (dt * inc).clamp_min(1e-25)).clamp_max(1)
    return flux * torch.minimum(_donor(give, flux), _donor(take, -flux))


def _phase_flux(g, b, v, mobility, dt):
    grad = g.gradient(b)
    # Approximate transverse slopes at each face by the local dual gradient.
    normal = grad / (grad.square().sum(1, keepdim=True) + 1e-14).sqrt()
    face = 0.5 * (b[:, None] + _neighbors(b))
    ac = mobility * (face * (1 - face) * normal - 1.5 * g.dy * grad)
    return _limit(g, b, _donor(b, v) * v + ac, dt)


def _state(v, w, t, lines, phi, contact, p):
    w = torch.where((p.f_s > 0)[:, None], w, 0.0)
    vn, vs = velocities(p.rho[:, None] * v, w, p)
    return torch.cat((vn, vs, t[:, None], lines[:, None], phi[:, None], contact[:, None]), 1)


class ThreePhaseOracle(nn.Module):
    """Thermal two-fluid solver with a diffuse vapor interface.

    A phenomenological rewetting model represents unresolved exchange
    with the cold bath. A vapor-covered patch intermittently entrains
    liquid. Contact persists down to a lower vapor coverage (hysteresis).
    The exchange is a heat flux to the bath with no net mass transport.
    It is driven only by local state, with no imposed period or regime
    labels. Set contact_h=0 to disable this modeling assumption.
    """

    def __init__(
        self,
        grid: VariableDensityGrid,
        dt=5e-7,
        *,
        evap=2400.0,
        cond=80000.0,
        mobility=0.012,
        contact_h=1.6e6,
    ):
        super().__init__()
        self.grid, self.dt = grid, dt
        self.evap, self.cond, self.mobility = evap, cond, mobility
        self.contact_h = contact_h

    def _relax(self, v, w, t, lines, phi, contact, p, col, rates):
        g, h = self.grid, 0.5 * self.dt
        drag, viscosity, evap, cond, exchange = rates
        w, lines, heat = relax(w, lines, p, h, "vinen", drag=drag)
        # Positive shear heating and explicit conservative viscous diffusion.
        grad = g.gradient(v)
        mu = p.eta * viscosity
        heat = heat + h * mu * grad.square().sum((1, 2))
        v = v + h * g.divergence(mu[:, None, None] * grad) / p.rho[:, None]
        cap = col.capacity(phi)
        t = t + heat / cap

        # Unresolved convection between the bottom cell and reservoir.
        dry = 1 - phi[..., 0]
        old = contact[..., 0]
        wet = torch.where(dry > 0.78, 1.0, torch.where(dry < 0.18, 0.0, old))
        contact = pad(wet[..., None], (0, g.ny - 1))
        conductance = self.contact_h * contact * exchange
        diff = t - col.bath
        rejected = cap * diff * (-torch.expm1(-h * conductance / (g.dy * cap)))
        tc = t - rejected / cap
        entropy = heat / t + rejected * (diff / (t * col.bath))

        # The reaction cannot cross saturation or exhaust more than the
        # available phase. One transferred mass drives both heat and volume.
        rate = phase_rate(tc, phi, p, self.evap * evap, self.cond * cond)
        available = cap * (tc - col.tsat).abs() / col.h_fg
        mass = torch.sign(rate) * torch.minimum(h * rate.abs(), available)
        mass = torch.maximum(torch.minimum(mass, phi * col.rho_v), (phi - 1) * col.rho_v)
        latent = mass * col.h_fg
        entropy = entropy + latent * ((tc - col.tsat) / (tc * col.tsat))
        phi = (phi - mass / col.rho_v).clamp(0, 1)
        t = col.tsat + (cap * (tc - col.tsat) - latent) / col.capacity(phi)
        return (v, w, t, lines, phi, contact), (heat, entropy, latent, rejected, mass / h)

    def _step(self, u, q, col, rates, wave=1.0, transport=1.0):
        g, dt = self.grid, self.dt
        t, lines, phi, contact = u[:, 4:].unbind(1)
        p = col.props(t, phi)
        w = u[:, :2] - u[:, 2:4]
        v = u[:, :2] - p.f_s[:, None] * w
        mid, a = self._relax(v, w, t, lines, phi, contact, p, col, rates)
        v, w, t, lines, phi, contact = mid
        p = col.props(t, phi)
        expansion = a[-1] * (1 / col.rho_v - 1 / p.rho_l)
        grad_phi = g.gradient(phi)
        n = grad_phi / (grad_phi.square().sum(1, keepdim=True) + 1e-14).sqrt()
        curvature = -g.divergence(n)
        capillary = he.SIGMA_ST * curvature[:, None] * grad_phi
        lift = -9.81 * (p.rho - col.rho0)
        force = capillary + torch.stack((torch.zeros_like(lift), lift), 1)
        vn, vs = velocities(v * p.rho[:, None], w, p)
        an, a_s = _skew(g, vn * transport, vn), _skew(g, vs * transport, vs)
        trial = v + dt * (force / p.rho[:, None] - an - p.f_s[:, None] * (a_s - an))
        v, _ = g.project(trial, p.rho, expansion)
        lines = transport_lines(g, lines, vs, dt, liquid.KAPPA)

        # Symmetric wave kick/drift/kick. Both cells must support counterflow.
        gate = he.alpha_sf(
            torch.maximum(t[:, None], _neighbors(t)), torch.minimum(phi[:, None], _neighbors(phi))
        )
        grad = g.gradient(t)
        # Match the table's liquid second-sound speed with a secant
        # caloric capacity. Pair identical factors in both wave operators.
        wave = wave * (col.capacity(phi) / (p.rho * p.cp)).sqrt()[:, None]
        kick = 0.5 * dt * wave
        w = gate * (w + dt * (a_s - an) - kick * (p.s / p.fraction)[:, None] * grad)
        w = torch.stack((w[:, 0], w[:, 1] * g._mask), 1)
        current = wave * (p.s * t * p.rho_s)[:, None] * w
        conduction = -p.k[:, None] * grad
        wall = he.wall_partition(t[..., 0], phi[..., 0], q, col.pressure[..., 0])
        beta = 1 - phi
        phase_flux = _phase_flux(g, beta, v, self.mobility, dt)
        phi = (phi + dt * g.divergence(phase_flux)).clamp(0, 1)
        sensible = col.capacity(1 - beta) * (t - col.tsat)
        advect = _donor(sensible, v) * v + phase_flux * (col.rho_v * col.h_fg)[:, None]
        div_heat = heat_divergence(g, current, wall.counterflow) + heat_divergence(
            g, conduction + advect, wall.fourier
        )
        target = sensible + col.latent(1 - beta) - dt * div_heat
        entropy = dt * (p.k[:, None] * grad.square() / (t[:, None] * _neighbors(t))).sum(1)
        t = col.tsat + (target - col.latent(phi)) / col.capacity(phi)
        p = col.props(t, phi)
        w = w - kick * gate * (p.s / p.fraction)[:, None] * g.gradient(t)
        end, b = self._relax(v, w, t, lines, phi, contact, p, col, rates)
        v2, w, t, lines, phi, contact = end
        # Restore the constraint after the second viscous half-step.
        p = col.props(t, phi)
        mdot = 0.5 * (a[-1] + b[-1])
        expansion = mdot * (1 / col.rho_v - 1 / p.rho_l)
        v2, _ = g.project(v2, p.rho, expansion)
        result = _state(v2, w, t, lines, phi, contact, p)
        reservoir = integral(g, a[3] + b[3])
        net = dt * g.dx * q.sum(-1) - reservoir
        ledger = Ledger(
            net, a[1] + b[1] + entropy, a[0] + b[0], a[2] + b[2], mdot, expansion, v2, reservoir
        )
        return result, ledger

    def step(self, u: Tensor, q: Tensor, col: Column):
        return self._step(u, q, col, (1.0,) * 5)

    def forward(self, u, q, col):
        return self.step(u, q, col)[0]
