"""Kapitza boundary inversion for the prescribed-flux He2-Wall-LWM."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from ..he2_wall_ht import He2WallLWM, WallGrid, equilibrium
from .amm_theory import amm_conductance
from .model_kapitza import KapitzaInterfaceLWM


def invert_wall_temperature(
    model: KapitzaInterfaceLWM, q, t_he, epsilon_ads=0.0, sigma_rough=0.0
) -> Tensor:
    """Recover T_w ≥ 0 (K) from signed q (W/m²) and the liquid-side trace.

    Bracket each inverse independently. A final Newton step uses the exact
    differential conductance at the upper integration endpoint and supplies
    the implicit gradient without retaining the bisection graph.
    """
    q, t_he, eps, rough = model._inputs(q, t_he, epsilon_ads, sigma_rough)
    with torch.no_grad():
        if not torch.isfinite(torch.stack((q, t_he, eps, rough))).all() or (t_he < 0).any():
            raise ValueError("Expected finite inputs and nonnegative helium temperature")
        zero = torch.zeros_like(q)
        if (q < model(zero, t_he, eps, rough)).any():
            raise ValueError("Cooling flux would require a negative wall temperature")
        lo = torch.where(q < 0, zero, t_he)
        hi = torch.where(q > 0, t_he + 1, t_he)
        while (expand := model(hi, t_he, eps, rough) < q).any():
            hi = torch.where(expand, 2 * hi, hi)
            if not torch.isfinite(hi).all():
                raise ArithmeticError("Failed to bracket the wall temperature")
        for _ in range(56):
            mid = (lo + hi) / 2
            below = model(mid, t_he, eps, rough) < q
            lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
        tw = (lo + hi) / 2
        slope = model.conductance(tw, tw, eps, rough)
    return (tw + (q - model(tw, t_he, eps, rough)) / slope).clamp_min(0)


@torch.no_grad()
def simulate_pulse(
    model: KapitzaInterfaceLWM,
    epsilon_ads,
    sigma_rough,
    *,
    solver: He2WallLWM | None = None,
    checkpoint: str | Path | None = None,
    bath: float = 1.90,
    peak_flux: float = 1e4,
    steps: int = 128,
) -> dict[str, Tensor]:
    """Uniform sin² heat pulse during the first half of a channel rollout.

    Supply a trained solver or a Milestone 1 checkpoint. The default uses
    the untrained solver's zero residuals. With a prescribed flux and zero
    interfacial heat capacity the liquid has one common trajectory. Replace
    the empirical solid trace by the learned inverse at each recorded time.
    The two learned temperature arrays are indexed by surface and time.
    """
    if steps < 4 or peak_flux < 0:
        raise ValueError("Expected at least four steps and a nonnegative peak flux")
    if solver is not None and checkpoint is not None:
        raise ValueError("Supply a solver or a checkpoint, not both")
    lines = 1e8
    if solver is None:
        saved = None
        if checkpoint is not None:
            saved = torch.load(checkpoint, map_location=model.scale.device, weights_only=True)
        config = {} if saved is None else saved["config"]
        n = config.get("coarse", 16)
        grid = WallGrid(n, n, stretch=config.get("stretch", 1.15), device=model.scale.device)
        solver = He2WallLWM(grid, dt=config.get("dt_macro_s", 8e-6)).eval()
        if saved is not None:
            solver.load_state_dict(saved["lwm"])
            lines = config["lines_initial_m2"]

    grid = solver.grid
    reservoir = grid.x.new_full((1, 1, 1), bath)
    state = equilibrium(grid, reservoir, lines=lines)
    index = torch.arange(steps + 1, device=grid.device, dtype=grid.dtype)
    stop = 2 * (steps // 4)
    q = peak_flux * (torch.pi * index / stop).sin().square()
    q = torch.where(index < stop, q, 0.0)
    trace = [state[0, 4, :, 0].mean()]
    for drive in q[1:]:
        state, _ = solver.step(state, drive.expand(1, grid.nx), reservoir)
        trace.append(state[0, 4, :, 0].mean())

    eps, rough = model._inputs(epsilon_ads, sigma_rough)
    t_he = torch.stack(trace).to(model.scale).expand(eps.numel(), -1)
    q = q.to(model.scale)
    tw = invert_wall_temperature(model, q, t_he, eps.reshape(-1, 1), rough.reshape(-1, 1))
    return {
        "time_s": (index * solver.dt).to(model.scale),
        "q_w_m2": q,
        "t_he_k": t_he,
        "t_wall_k": tw,
        "t_amm_k": (t_he[0] ** 4 + 4 * q / amm_conductance(1.0)) ** 0.25,
    }
