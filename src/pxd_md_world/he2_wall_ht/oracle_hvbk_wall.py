"""Staggered finite-volume HVBK reference solver in SI units.

Arrays have shape (batch, 6, nx, ny), with channels vn.x, vn.y, vs.x,
vs.y, T, L. Velocities live on right and upper faces. The lower boundary
is an *additional* face, never identified with the first interior sample.
Temperature and L are cell averages. Wall traces use one-sided reconstruction.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn.functional import pad

from .elliptic_scf import WallGrid
from .properties_he2 import KAPPA, properties, thermal_energy, vinen_coefficients, wall_temperature


class Ledger(NamedTuple):
    """Per-step wall work (J/m), local irreversible entropy (J/m³/K) and heat (J/m³)."""

    net_heat: Tensor
    entropy: Tensor
    dissipated: Tensor
    top_flux: Tensor


class Boundary(NamedTuple):
    vn: Tensor
    vs: Tensor
    helium: Tensor
    solid: Tensor
    q: Tensor


def walls(u, q, bath, *, insulated=False, a_k=600.0, n=3.2):
    """Physical traces. An insulated lid replaces the isothermal reservoir."""
    t = u[:, 4, :, 0]
    p = properties(t)
    normal = q / (p.rho * p.s * t)
    zero = torch.zeros_like(t)
    bottom = Boundary(
        torch.stack((zero, normal), 1),
        torch.stack((u[:, 2, :, 0], -p.rho_n * normal / p.rho_s), 1),
        t,
        wall_temperature(t, q, a_k, n),
        q,
    )
    t = u[:, 4, :, -1] if insulated else (bath + zero[..., None]).squeeze(-1)
    p = properties(t)
    normal = zero if insulated else (1 - p.fraction) * (u[:, 1, :, -1] - u[:, 3, :, -1])
    top = Boundary(
        torch.stack((zero, normal), 1),
        torch.stack((u[:, 2, :, -1], -p.rho_n * normal / p.rho_s), 1),
        t,
        t,
        p.rho * p.s * t * normal,
    )
    return bottom, top


def mass_flux(u, p=None):
    """One density convention for the projection and its diagnostics."""
    if p is None:
        p = properties(u[:, 4])
    return p.rho_n[:, None] * u[:, :2] + p.rho_s[:, None] * u[:, 2:4]


def velocities(j, w, p):
    v = j / p.rho[:, None]
    slip = p.fraction[:, None] * w
    return v + (w - slip), v - slip


def state(j, w, temp, lines, p):
    vn, vs = velocities(j, w, p)
    return torch.cat((vn, vs, temp[:, None], lines[:, None]), dim=1)


def integral(grid, field):
    return (field * grid.dy).sum((-2, -1)) * grid.dx


def kinetic(j, w, p):
    return 0.5 * (j.square().sum(1) / p.rho + p.rho_s * p.fraction * w.square().sum(1))


def energy(grid, u):
    """State-based energy per unit depth, independent of the boundary ledger."""
    p = properties(u[:, 4])
    k = kinetic(mass_flux(u, p), u[:, :2] - u[:, 2:4], p)
    return integral(grid, thermal_energy(u[:, 4]) + k)


def equilibrium(grid, bath, lines=1e8):
    temp = torch.as_tensor(bath, device=grid.device, dtype=grid.dtype).reshape(-1, 1, 1)
    temp = temp.expand(-1, grid.nx, grid.ny)
    z = torch.zeros_like(temp)
    return torch.stack((z, z, z, z, temp, z + lines), 1)


def steady_channel(grid, q, bath):
    """Fully developed one-dimensional GM balance, integrated from the bath.

    Solve both momentum balances at j=0, neglecting inertia and end effects.
    Picard iteration accounts for the variation of the closure with T.
    q, bath are batches of scalars. Returned velocities are on upper faces.
    """
    t = equilibrium(grid, bath)[:, 4]
    bath = t[..., -1:]
    q = torch.as_tensor(q, device=t.device, dtype=t.dtype).reshape(-1, 1, 1)
    for _ in range(6):
        p = properties(t)
        w = q / (p.rho_s * p.s * t)
        grad = p.a_gm * p.rho_n * w.pow(3) / p.s
        drop = grid.dy * grad
        t = bath + drop.flip(-1).cumsum(-1).flip(-1) - 0.5 * drop
    p = properties(t)
    face_t = t - drop * 0.5
    face = properties(face_t)
    w = q / (face.rho_s * face.s * face_t)
    alpha, beta = vinen_coefficients(p)
    slip = torch.stack((torch.zeros_like(w), w), 1)
    return state(torch.zeros_like(slip), slip, t, (w * alpha / beta).square(), p)


def wave_gradient(grid, temp, bath, insulated):
    g = grid.gradient(temp)
    if not insulated:
        g[:, 1, :, -1:] = (bath - temp[..., -1:]) / grid.distance[-1]
    return g


def heat_divergence(grid, flux, bottom):
    return grid.divergence(flux) - pad(bottom[..., None], (0, grid.ny - 1)) / grid.dy


def transport_lines(grid, lines, velocity, dt, diffusivity):
    """Upwind transport with reflecting walls. Use the superfluid as line drift."""
    x, y = velocity.unbind(1)
    fx = x * torch.where(x >= 0, lines, lines.roll(-1, -2))
    fy = y * torch.where(y >= 0, lines, lines.roll(-1, -1))
    fy = pad(fy[..., :-1], (0, 1))
    flux = torch.stack((fx, fy), 1) - diffusivity * grid.gradient(lines)
    return (lines - dt * grid.divergence(flux)).clamp_min(0)


def relax(w, lines, p, dt, mode, drag=1.0, growth=1.0, viscous=0.0):
    """Frozen-coefficient positive reaction and exact decay of relative motion.

    The rational Vinen source step fixes L=0 and L=(alpha |w|/beta)^2.
    beta=kappa sets the time scale, not the equilibrium. Heat is evaluated
    with expm1 for weak friction. The barycentric momentum stays unchanged.
    """
    speed2 = w.square().sum(1)
    if mode == "vinen":
        alpha, beta = vinen_coefficients(p)
        tau = growth * dt
        gain = alpha * (speed2 * lines + torch.finfo(speed2.dtype).tiny).sqrt()
        updated = lines * (1 + tau * gain) / (1 + tau * beta * lines)
        rate = KAPPA / 6 * p.b * (lines + updated)
        log_decay = dt * (drag * rate + viscous)
        lines = updated
    elif mode == "gorter_mellink":
        log_decay = 0.5 * torch.log1p(2 * dt * drag * p.a_gm * p.rho * speed2) + dt * viscous
    else:
        raise ValueError("Expected vinen or gorter_mellink")
    heat = -0.5 * p.fraction * p.rho_s * speed2 * torch.expm1(-2 * log_decay)
    return w * torch.exp(-log_decay)[:, None], lines, heat


class HVBKWallOracle:
    """Resolved wave kick–drift–kick with explicit transport and local relaxation.

    Choose dt such that c2 dt sqrt(dx^-2 + min(dy)^-2) < 1. The temperature
    equation uses d(rho*s)/dT ≈ rho*cp/T (incompressible approximation).
    """

    def __init__(
        self, grid: WallGrid, dt=8.0e-7, mode="vinen", *, insulated=False, k_eff=0.0, d_l=KAPPA
    ):
        self.grid, self.dt, self.mode = grid, dt, mode
        self.insulated, self.k_eff, self.d_l = insulated, k_eff, d_l

    def _momentum(self, v, normal_bottom=None):
        """Central material derivative. Normal tangential velocities use
        odd wall ghosts (no slip), superfluid ones even ghosts (free slip).
        """
        grid = self.grid
        gx, gy = grid.gradient(v).unbind(2)
        dx = 0.5 * (gx + gx.roll(1, -2))
        lower = pad(gy[..., :-1], (1, 0))
        if normal_bottom is not None:
            lower[:, 0, :, 0] = 2 * v[:, 0, :, 0] / grid.dy[0]
            lower[:, 1, :, 0] = (v[:, 1, :, 0] - normal_bottom) / grid.dy[0]
            gy = gy.clone()
            gy[:, 0, :, -1] = -2 * v[:, 0, :, -1] / grid.dy[-1]
        dy = 0.5 * (gy + lower)
        adv = v[:, :1] * dx + v[:, 1:] * dy
        if normal_bottom is None:
            return adv
        lap = (gx - gx.roll(1, -2)) / grid.dx + (gy - lower) / grid.dy
        strain2 = 2 * (dx[:, 0].square() + dy[:, 1].square()) + (dy[:, 0] + dx[:, 1]).square()
        return adv, lap, strain2

    def step(self, u: Tensor, q: Tensor, bath: Tensor) -> tuple[Tensor, Ledger]:
        grid, dt = self.grid, self.dt
        vn, vs, t, lines = u[:, :2], u[:, 2:4], u[:, 4], u[:, 5]
        p = properties(t)
        j, w = mass_flux(u, p), vn - vs
        bottom = q / (p.rho[..., 0] * p.s[..., 0] * t[..., 0])
        an, lap, strain2 = self._momentum(vn, bottom)
        av = self._momentum(vs)
        visc = p.eta[:, None] * lap
        # Internal wave forces and mutual friction cancel in the j equation.
        trial = j + dt * (visc - p.rho_n[:, None] * an - p.rho_s[:, None] * av)
        j, _ = grid.project(trial)
        lines = transport_lines(grid, lines, vs, dt, self.d_l)
        grad = wave_gradient(grid, t, bath, self.insulated)
        wave = -(p.s / p.fraction)[:, None] * grad
        w = w + dt * (av - an + visc / p.rho_n[:, None] + 0.5 * wave)
        w, lines, drag_heat = relax(w, lines, p, dt, self.mode)
        if self.insulated:
            w[:, 1, :, -1] = 0
        heat = drag_heat + dt * p.eta * strain2
        entropy_flux = p.s[:, None] * (j + p.rho_s[:, None] * w)
        if not self.insulated:
            reservoir = properties(bath)
            entropy_flux[:, 1, :, -1:] = reservoir.rho_s * reservoir.s * w[:, 1, :, -1:]
        top = entropy_flux[:, 1, :, -1:] * bath
        div = heat_divergence(grid, entropy_flux, q / t[..., 0])
        conduction = self.k_eff * grid.divergence(grad)
        temp = t + (heat + dt * (conduction - t * div)) / (p.rho * p.cp)
        p1 = properties(temp)
        w = w - 0.5 * dt * (p1.s / p1.fraction)[:, None] * wave_gradient(
            grid, temp, bath, self.insulated
        )
        produced = heat / t + dt * self.k_eff * grad.square().sum(1) / t.square()
        out = top.squeeze(-1) - self.k_eff * grad[:, 1, :, -1]
        net = dt * grid.dx * (q - out).sum(-1)
        return state(j, w, temp, lines, p1), Ledger(net, produced, heat, out)
