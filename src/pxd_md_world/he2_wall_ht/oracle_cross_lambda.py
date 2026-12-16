"""Staggered HVBK–Vinen / normal-fluid solver with a common heat-flux boundary.

The oracle advances entropy and the latent model advances total energy. Their
momentum stencils and constitutive closures differ, but they share the phase
partition, staggered geometry, pressure projection and wall impedances.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.nn.functional import pad

from . import oracle_hvbk_wall as hvbk
from .integrator import _o_step, _skew
from .properties_cross_lambda import (
    KAPPA,
    alpha_sf,
    properties,
    thermal_energy,
    wall_partition,
    wall_temperature,
)

if TYPE_CHECKING:
    from .multiscale_closure import MicroMacroClosure


def mass_flux(u, p=None):
    return hvbk.mass_flux(u, properties(u[:, 4]) if p is None else p)


def energy(grid, u):
    p = properties(u[:, 4])
    k = hvbk.kinetic(mass_flux(u, p), u[:, :2] - u[:, 2:4], p)
    return hvbk.integral(grid, thermal_energy(u[:, 4]) + k)


def _state(j, w, t, lines, p):
    # Opposing constituent currents can be orders of magnitude larger
    # than j. Return the rounding residual to the normal velocity before
    # the next face difference amplifies it by 1/dy. rho_n is positive
    # throughout the table, including at lambda.
    vn, vs = hvbk.velocities(j, w, p)
    normal, superfluid = p.rho_n[:, None], p.rho_s[:, None]
    residual = j - (normal * vn + superfluid * vs)
    vn = vn + residual / normal
    vs = torch.where(superfluid > 0, vs, vn)
    return torch.cat((vn, vs, t[:, None], lines[:, None]), 1)


def walls(u, q, bath, *, grid=None, insulated=False, a_k=600.0, n=3.2):
    """Return traces. Supply grid for conductive flux at a normal-fluid lid."""
    t = u[:, 4, :, 0]
    part = wall_partition(t, q)
    z = torch.zeros_like(t)
    bottom = hvbk.Boundary(
        torch.stack((z, part.vn), 1),
        torch.stack((u[:, 2, :, 0], part.vs), 1),
        t,
        wall_temperature(t, q, a_k, n),
        q,
    )
    t = u[:, 4, :, -1] if insulated else bath.reshape(-1, 1).expand_as(t)
    p = properties(t)
    w = z if insulated else u[:, 1, :, -1] - u[:, 3, :, -1]
    vn = p.f_s * w
    out = p.rho * p.s * t * vn
    if grid is not None and not insulated:
        adjacent = u[:, 4, :, -1]
        k = (1 - alpha_sf(torch.maximum(t, adjacent))) * properties(adjacent).k
        out = out + k * (adjacent - t) / grid.distance[-1]
    top = hvbk.Boundary(
        torch.stack((z, vn), 1),
        torch.stack((u[:, 2, :, -1], -p.fraction * w), 1),
        t,
        t,
        out,
    )
    return bottom, top


def _faces(t, bath, insulated):
    """Hot-side value on either face prevents waves crossing a normal layer."""
    above = torch.cat((t[..., 1:], t[..., -1:] if insulated else bath.expand_as(t[..., :1])), -1)
    return torch.stack((torch.maximum(t, t.roll(-1, -2)), torch.maximum(t, above)), 1)


def _kick_factor(p, lines, dt, mode, factor=None):
    # Exponential fitting of the centered force: for linear friction rate r
    # the steady midstep slip of an O-S-O step is h*coth(h) times F/r.
    # Remove that bias in stiff cells, with a unit small-step limit.
    if mode != "vinen":
        return 1.0
    h = (dt * KAPPA / 6) * p.b * lines
    if factor is not None:
        h = h * factor
    return (h.tanh() / h.clamp_min(1e-12)).where(h > 1e-12, 1.0)[:, None]


def _disperse(grid, field, coefficient, bottom):
    """Fourth-order staggered correction on the internal y faces.

    A centered difference loses (k dy)^2/24 in phase speed. Leapfrog
    restores the Courant-number-squared part. Couple nearest interior faces
    with a symmetric operator in the face-volume metric, leaving the bath
    impedance and the two physical wall currents unchanged.
    """
    x, y = field.unbind(1)
    x = x + (2 * x - x.roll(1, -2) - x.roll(-1, -2)) / 32
    internal = y[..., :-1]
    edge = (internal[..., 1:] - internal[..., :-1]) * coefficient[..., :-1]
    lower = (internal[..., :1] - bottom) * coefficient[..., :1]
    delta = torch.cat((lower, edge), -1) - pad(edge, (0, 1))
    return torch.stack((x, y + pad(delta / grid.distance[:-1], (0, 1))), 1)


def _step(solver, u, q, bath, *, latent, xi_w=None):
    grid, dt, mode = solver.grid, solver.dt, solver.mode
    t, lines = u[:, 4], u[:, 5]
    p = properties(t)
    j, w = mass_flux(u, p), u[:, :2] - u[:, 2:4]
    gate = alpha_sf(_faces(t, bath, solver.insulated))
    part = wall_partition(t[..., 0], q)
    if latent:
        fields = solver.net(u, q, bath)
        wave = 1 + 0.004 * torch.stack((fields[:, 0], pad(fields[:, 1, :, :-1], (0, 1))), 1)
        transport = 1 + 0.1 * fields[:, 2:3]
        rates = (1 + 0.025 * fields[:, 3:]).square().unbind(1)
        old = thermal_energy(t) + hvbk.kinetic(j, w, p)
    else:
        wave = 1.0
        rates = None
    wall_slip = part.vn - part.vs if latent or solver.closure is not None else None
    w, lines, heat1, factor = _o_step(solver, w, lines, t, p, rates, xi_w, wall_slip)
    # Between dissipative half-steps the projected momentum carries no
    # wall-normal mass. Internal counterflow forces cancel in this equation.
    vn, vs = hvbk.velocities(j, w, p)
    an, lap, strain = hvbk.HVBKWallOracle._momentum(solver, vn, part.vn)
    visc = p.eta[:, None] * lap
    if latent:
        an = _skew(grid, transport * vn, vn)
        av = _skew(grid, transport * vs, vs)
    else:
        av = solver._momentum(vs)
    trial = j + dt * (visc - p.rho_n[:, None] * an - p.rho_s[:, None] * av)
    j, _ = grid.project(trial)
    lines = hvbk.transport_lines(grid, lines, vs, dt, solver.d_l)
    grad = hvbk.wave_gradient(grid, t, bath, solver.insulated)
    correct = latent and grid.ny >= 32
    if correct:
        scale = grid.distance[:-1]
        coeff = (1 - (dt * p.c2[..., :-1] / scale).square()).clamp_min(0) * scale / 24
        coeff = coeff * gate[:, 1, :, :-1] * gate[:, 1, :, 1:]
        wave_grad = _disperse(grid, grad, coeff, 0.0)
    else:
        wave_grad = grad
    kick = 0.5 * dt * wave * _kick_factor(p, lines, dt, mode, factor)
    w = gate * (
        w
        + dt * (av - an + visc / p.rho_n[:, None])
        - kick * (p.s / p.fraction)[:, None] * wave_grad
    )
    if solver.insulated:
        w = torch.stack((w[:, 0], pad(w[:, 1, :, :-1], (0, 1))), 1)

    k = (1 - gate) * p.k[:, None]
    conduction = -k * grad
    current = wave * p.rho_s[:, None] * w
    if correct:
        current = gate * _disperse(
            grid, current, coeff, (part.counterflow / (p.s[..., 0] * t[..., 0]))[..., None]
        )
    entropy_flux = p.s[:, None] * (j + current)
    reservoir = properties(bath)
    upper = reservoir.rho_s * reservoir.s * w[:, 1, :, -1:]
    entropy_flux = torch.stack(
        (entropy_flux[:, 0], torch.cat((entropy_flux[:, 1, :, :-1], upper), -1)), 1
    )
    out = (upper * bath).squeeze(-1) + conduction[:, 1, :, -1]
    visc_heat = dt * p.eta * strain
    if latent:
        heat_flux = t[:, None] * entropy_flux + conduction
        heat_flux = torch.stack(
            (heat_flux[:, 0], torch.cat((heat_flux[:, 1, :, :-1], out[..., None]), -1)), 1
        )
        target = old - dt * hvbk.heat_divergence(grid, heat_flux, part.counterflow + part.fourier)
        delta = target - thermal_energy(t) - hvbk.kinetic(j, w, p)
    else:
        # Bottom entropy and Fourier fluxes enter exactly once. In He I the
        # slip vanishes, leaving advection, viscous heating and Fourier heat.
        div = hvbk.heat_divergence(grid, entropy_flux, part.counterflow / t[..., 0])
        delta = (
            heat1
            + visc_heat
            - dt * (t * div + hvbk.heat_divergence(grid, conduction, part.fourier))
        )
    temp = (t + delta / (p.rho * p.cp)).to(t.dtype)
    p1 = properties(temp)
    grad1 = hvbk.wave_gradient(grid, temp, bath, solver.insulated)
    if correct:
        grad1 = _disperse(grid, grad1, coeff, 0.0)
    gate1 = alpha_sf(_faces(temp, bath, solver.insulated))
    w = gate1 * (w - kick * (p1.s / p1.fraction)[:, None] * grad1)
    w, lines, heat2, _ = _o_step(solver, w, lines, temp, p1, rates, xi_w, wall_slip)
    if latent:
        # Local caloric inversion at fixed updated j,w. No global correction.
        for _ in range(3):
            residual = target - hvbk.kinetic(j, w, p1) - thermal_energy(temp)
            temp = (temp + residual / (p1.rho * p1.cp)).to(t.dtype)
            p1 = properties(temp)
    else:
        temp = temp + heat2 / (p1.rho * p1.cp)
        p1 = properties(temp)
    lines = lines * alpha_sf(temp)
    heat = heat1 + heat2 + visc_heat
    production = heat / t + dt * (k * grad.square()).sum(1) / t.square()
    net = dt * grid.dx * (q - out).sum(-1)
    return _state(j, w, temp, lines, p1), hvbk.Ledger(net, production, heat, out)


class CrossLambdaOracle(hvbk.HVBKWallOracle):
    """Resolved cross-lambda reference, with the same SI state as HVBKWallOracle."""

    def __init__(
        self,
        grid,
        dt=8e-7,
        mode="vinen",
        *,
        insulated=False,
        d_l=KAPPA,
        closure: MicroMacroClosure | None = None,
        xi_w: float | torch.Tensor = 0.0,
    ):
        super().__init__(grid, dt, mode, insulated=insulated, d_l=d_l)
        self.closure, self.xi_w = closure, xi_w

    def step(self, u, q, bath, *, xi_w=None):
        return _step(self, u, q, bath, latent=False, xi_w=xi_w)
