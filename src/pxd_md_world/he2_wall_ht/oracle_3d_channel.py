"""Staggered 3D cross-lambda HVBK–Vinen channel in SI units.

States are (batch, 8, nx, ny, nz), with positive-face velocities for the
normal and superfluid components (x, y, z each), then cell averages T and L.
The bottom y face is external. The top y face carries a counterflow into a
bath but never any net mass. q is (batch, nx, nz), bath is (batch, 1, 1, 1).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn.functional import pad

from .oracle_hvbk_wall import Boundary, Ledger, kinetic, relax, velocities
from .properties_cross_lambda import (
    KAPPA,
    alpha_sf,
    properties,
    thermal_energy,
    vinen_coefficients,
    wall_partition,
    wall_temperature,
)

if TYPE_CHECKING:
    from .elliptic_scf_3d import EllipticProjection3D
    from .multiscale_closure import MicroMacroClosure


def equilibrium(grid, bath, lines=1e8):
    t = torch.as_tensor(bath, device=grid.device, dtype=grid.dtype).reshape(-1, 1, 1, 1)
    t = t.expand(-1, grid.nx, grid.ny, grid.nz)
    z = torch.zeros_like(t)
    return torch.stack((z, z, z, z, z, z, t, alpha_sf(t) * lines), 1)


def mass_flux(u, p=None):
    p = properties(u[:, 6]) if p is None else p
    return p.rho_n[:, None] * u[:, :3] + p.rho_s[:, None] * u[:, 3:6]


def integral(grid, field):
    return (field * grid.dy[:, None]).sum((-3, -2, -1)) * (grid.dx * grid.dz)


def energy(grid, u):
    """J per channel, measured independently from the step ledger."""
    p = properties(u[:, 6])
    k = kinetic(mass_flux(u, p), u[:, :3] - u[:, 3:6], p)
    return integral(grid, thermal_energy(u[:, 6]) + k)


def _state(j, w, t, lines, p):
    vn, vs = velocities(j, w, p)
    # Retain the small projected current when the constituent currents nearly
    # cancel. The normal density stays strictly positive through lambda.
    residual = j - (p.rho_n[:, None] * vn + p.rho_s[:, None] * vs)
    vn = vn + residual / p.rho_n[:, None]
    vs = torch.where(p.f_s[:, None] > 0, vs, vn)
    return torch.cat((vn, vs, t[:, None], lines[:, None]), 1)


def walls(u, q, bath, *, grid=None, insulated=False, a_k=600.0, n=3.2):
    """Wall traces, including Kapitza jump. Supply grid for a conductive lid."""
    t = u[:, 6, :, 0]
    part = wall_partition(t, q)
    z = torch.zeros_like(t)
    bottom = Boundary(
        torch.stack((z, part.vn, z), 1),
        torch.stack((u[:, 3, :, 0], part.vs, u[:, 5, :, 0]), 1),
        t,
        wall_temperature(t, q, a_k, n),
        q,
    )
    adjacent = u[:, 6, :, -1]
    t = adjacent if insulated else bath.reshape(-1, 1, 1).expand_as(t)
    p = properties(t)
    w = z if insulated else u[:, 1, :, -1] - u[:, 4, :, -1]
    vn = p.f_s * w
    out = p.rho * p.s * t * vn
    if grid is not None and not insulated:
        k = (1 - alpha_sf(torch.maximum(t, adjacent))) * properties(adjacent).k
        out = out + k * (adjacent - t) / grid.distance[-1]
    top = Boundary(
        torch.stack((z, vn, z), 1),
        torch.stack((u[:, 3, :, -1], -p.fraction * w, u[:, 5, :, -1]), 1),
        t,
        t,
        out,
    )
    return bottom, top


def _replace_y(field, y):
    return torch.stack((field[:, 0], y, field[:, 2]), 1)


def _top(field, top):
    return _replace_y(field, torch.cat((field[:, 1, :, :-1], top), -2))


def _face_gate(t, bath, insulated):
    # The hot side determines whether a face can carry second sound.
    lid = t[:, :, -1:] if insulated else bath.expand_as(t[:, :, -1:])
    above = torch.cat((t[:, :, 1:], lid), -2)
    other = torch.stack((t.roll(-1, -3), above, t.roll(-1, -1)), 1)
    return alpha_sf(torch.maximum(t[:, None], other))


def _wave_gradient(grid, t, bath, insulated):
    g = grid.gradient(t)
    return g if insulated else _top(g, (bath - t[:, :, -1:]) / grid.distance[-1])


def _div(grid, flux, bottom):
    injected = pad(bottom.unsqueeze(-2), (0, 0, 0, grid.ny - 1))
    return grid.divergence(flux) - injected / grid.dy[0]


def _transport(grid, lines, v, dt, diffusivity):
    """Upwind line transport and diffusion with reflecting end plates."""
    x, y, z = v.unbind(1)
    fx = x * torch.where(x >= 0, lines, lines.roll(-1, -3))
    fy = y * torch.where(y >= 0, lines, lines.roll(-1, -2))
    fz = z * torch.where(z >= 0, lines, lines.roll(-1, -1))
    flux = torch.stack((fx, pad(fy[:, :, :-1], (0, 0, 0, 1)), fz), 1)
    flux = flux - diffusivity * grid.gradient(lines)
    return (lines - dt * grid.divergence(flux)).clamp_min(0)


def _momentum(grid, v, bottom=None, *, advect=True):
    """Central material derivative. Odd tangential ghosts enforce no slip
    of the normal fluid. Superfluid tangential ghosts are even.
    """
    gx, gy, gz = grid.gradient(v).unbind(2)
    left, back = gx.roll(1, -3), gz.roll(1, -1)
    dx, dz = 0.5 * (gx + left), 0.5 * (gz + back)
    if bottom is None:
        lower = pad(gy[..., :-1, :], (0, 0, 1, 0))
    else:
        x, y, z = v[..., 0, :].unbind(1)
        low = torch.stack((2 * x, y - bottom, 2 * z), 1) / grid.dy[0]
        lower = torch.cat((low.unsqueeze(-2), gy[..., :-1, :]), -2)
        x, y, z = v[..., -1, :].unbind(1)
        high = torch.stack((-2 * x, torch.zeros_like(y), -2 * z), 1) / grid.dy[-1]
        gy = torch.cat((gy[..., :-1, :], high.unsqueeze(-2)), -2)
    dy = 0.5 * (gy + lower)
    adv = v[:, :1] * dx + v[:, 1:2] * dy + v[:, 2:] * dz if advect else None
    if bottom is None:
        return adv
    lap = (gx - left) / grid.dx + (gy - lower) / grid.dy[:, None] + (gz - back) / grid.dz
    # 2 D:D for the symmetric rate-of-strain tensor.
    strain = (
        2 * (dx[:, 0].square() + dy[:, 1].square() + dz[:, 2].square())
        + (dy[:, 0] + dx[:, 1]).square()
        + (dz[:, 0] + dx[:, 2]).square()
        + (dz[:, 1] + dy[:, 2]).square()
    )
    return adv, lap, strain


def _damp(solver, w, lines, t, p, wall_slip, rates, xi_w):
    """Half-step at fixed mass flux. Probe wall slip at the first cell centre
    for the Vinen source and closure, but damp the stored face slip.
    """
    dt = 0.5 * solver.dt
    slip2 = w.square().sum(1)
    drag, growth, viscous = (
        (1.0, 1.0, 0.0) if rates is None else solver._rates(slip2, lines, p, rates)
    )
    first = torch.lerp(w[:, 1, :, 0], wall_slip, solver.wall_fraction)
    wy = torch.cat((first.unsqueeze(-2), w[:, 1, :, 1:]), -2)
    speed2 = w[:, 0].square() + wy.square() + w[:, 2].square()
    factor, source = 1.0, 0.0
    if solver.closure is not None:
        roughness = solver.xi_w if xi_w is None else xi_w
        if not isinstance(roughness, Tensor):
            roughness = t.new_full((), roughness)
        if roughness.ndim == 1:
            roughness = roughness[:, None, None, None]
        speed = torch.linalg.vector_norm(_replace_y(w, wy), dim=1)
        factor, source = solver.closure(speed, t, lines, solver.grid.y[:, None], roughness, props=p)
    if solver.mode == "gorter_mellink":
        result = relax(w, lines, p, dt, solver.mode, drag * factor, growth, viscous)
        return (*result, 1.0)
    alpha, beta = vinen_coefficients(p)
    tau = growth * dt
    gain = alpha * (speed2 * lines + torch.finfo(w.dtype).tiny).sqrt()
    updated = (lines * (1 + tau * gain) + dt * source) / (1 + tau * beta * lines)
    friction = drag * factor * (KAPPA / 6) * p.b
    decay = dt * (friction * (lines + updated) + viscous)
    lost = -0.5 * p.fraction * p.rho_s * slip2 * torch.expm1(-2 * decay)
    return w * torch.exp(-decay)[:, None], updated, lost, friction


def _step(solver, u, q, bath, *, latent, xi_w):
    grid, dt = solver.grid, solver.dt
    t, lines = u[:, 6], u[:, 7]
    p = properties(t)
    j, w = mass_flux(u, p), u[:, :3] - u[:, 3:6]
    gate = _face_gate(t, bath, solver.insulated)
    part = wall_partition(t[:, :, 0], q)
    slip = part.vn - part.vs
    if latent:
        thermal = thermal_energy(t)
        old = thermal + kinetic(j, w, p)
        wave, transport, rates = solver._coefficients(u, q, bath)
    else:
        wave, rates = 1.0, None

    w, lines, heat1, friction = _damp(solver, w, lines, t, p, slip, rates, xi_w)
    vn, vs = velocities(j, w, p)
    an, lap, strain = _momentum(grid, vn, part.vn, advect=not latent)
    visc = p.eta[:, None] * lap
    if latent:
        an, av = solver._advection(vn, vs, transport)
    else:
        av = _momentum(grid, vs)
    # Mutual friction and internal wave forces cancel in the mass equation.
    trial = j + dt * (visc - p.rho_n[:, None] * an - p.rho_s[:, None] * av)
    j, _ = grid.project(trial)
    lines = _transport(grid, lines, vs, dt, solver.d_l)
    grad = _wave_gradient(grid, t, bath, solver.insulated)
    if latent:
        coeff = solver._dispersion(p, gate)
        wave_grad = solver._correct(grad, coeff, 0.0)
    else:
        wave_grad = grad
    kick = 0.5 * dt * wave
    if solver.mode == "vinen":
        # Exponentially fitted centred kick for stiff mutual friction.
        h = dt * friction * lines
        kick = kick * torch.where(h > 1e-12, h.tanh() / h.clamp_min(1e-12), 1.0)[:, None]
    w = gate * (
        w
        + dt * (av - an + visc / p.rho_n[:, None])
        - kick * (p.s / p.fraction)[:, None] * wave_grad
    )
    if solver.insulated:
        w = _top(w, torch.zeros_like(w[:, 1, :, -1:]))

    k = (1 - gate) * p.k[:, None]
    conduction = -k * grad
    current = wave * p.rho_s[:, None] * w
    if latent:
        bottom = part.counterflow / (p.s[:, :, 0] * t[:, :, 0])
        current = gate * solver._correct(current, coeff, bottom.unsqueeze(-2))
    entropy_flux = p.s[:, None] * (j + current)
    reservoir = properties(bath)
    upper = reservoir.rho_s * reservoir.s * w[:, 1, :, -1:]
    out = (upper * bath).squeeze(-2) + conduction[:, 1, :, -1]
    visc_heat = dt * p.eta * strain
    if latent:
        # Local FV total energy includes both dissipative losses exactly once.
        flux = _top(t[:, None] * entropy_flux + conduction, out.unsqueeze(-2))
        target = old - dt * _div(grid, flux, part.counterflow + part.fourier)
        delta = target - thermal - kinetic(j, w, p)
    else:
        entropy_flux = _top(entropy_flux, upper)
        div = _div(grid, entropy_flux, part.counterflow / t[:, :, 0])
        delta = heat1 + visc_heat - dt * (t * div + _div(grid, conduction, part.fourier))
    temp = (t + delta / (p.rho * p.cp)).to(t.dtype)
    p1 = properties(temp)
    grad1 = _wave_gradient(grid, temp, bath, solver.insulated)
    if latent:
        grad1 = solver._correct(grad1, coeff, 0.0)
    gate1 = _face_gate(temp, bath, solver.insulated)
    w = gate1 * (w - kick * (p1.s / p1.fraction)[:, None] * grad1)
    w, lines, heat2, _ = _damp(solver, w, lines, temp, p1, slip, rates, xi_w)
    if latent:
        temp, p1 = solver._invert(target, j, w, temp, p1)
    else:
        temp = temp + heat2 / (p1.rho * p1.cp)
        p1 = properties(temp)
    lines = lines * alpha_sf(temp)
    heat = heat1 + heat2 + visc_heat
    production = heat / t + dt * (k * grad.square()).sum(1) / t.square()
    net = (dt * grid.dx * grid.dz) * (q - out).sum((-2, -1))
    return _state(j, w, temp, lines, p1), Ledger(net, production, heat, out)


class ChannelOracle3D(nn.Module):
    """Resolved entropy equation with staggered counterflow and projection.

    Choose the explicit wave step below the three-dimensional CFL limit
    c2 dt sqrt(dx^-2 + min(dy)^-2 + dz^-2) < 1.
    """

    def __init__(
        self,
        grid: EllipticProjection3D,
        dt=1.2e-6,
        mode="vinen",
        *,
        insulated=False,
        d_l=KAPPA,
        closure: MicroMacroClosure | None = None,
        xi_w: float | Tensor = 0.0,
        wall_fraction=0.5,
    ):
        super().__init__()
        if mode not in ("vinen", "gorter_mellink"):
            raise ValueError("Expected vinen or gorter_mellink")
        if dt <= 0 or d_l < 0 or not 0 <= wall_fraction <= 1:
            raise ValueError("Expected dt > 0, d_l >= 0 and wall_fraction in [0, 1]")
        self.grid, self.dt, self.mode = grid, dt, mode
        self.insulated, self.d_l, self.wall_fraction = insulated, d_l, wall_fraction
        self.closure, self.xi_w = closure, xi_w

    def step(self, u: Tensor, q: Tensor, bath: Tensor, *, xi_w=None) -> tuple[Tensor, Ledger]:
        """Advance one step. Ledger.net_heat is the net wall input in joules."""
        return _step(self, u, q, bath, latent=False, xi_w=xi_w)

    def forward(self, u, q, bath, *, xi_w=None):
        return self.step(u, q, bath, xi_w=xi_w)[0]
