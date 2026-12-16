"""CPU checks for closed-channel He II / He I / vapor dynamics in SI units."""

import torch

from pxd_md_world.he2_boiling import (
    T_LAMBDA,
    He2ThreePhaseLWM,
    ThreePhaseCodec,
    ThreePhaseOracle,
    Unconstrained3PhaseBaseline,
    VariableDensityGrid,
    column,
    energy,
    equilibrium,
    mixture_velocity,
    properties,
    saturation_pressure,
    saturation_temperature,
    wall_partition,
)

F64 = torch.float64


def test_saturation_mixture_and_wall_partition():
    pressure = torch.tensor([2300, 5040, 24000, 101300], dtype=F64)
    tsat = torch.tensor([1.90, 2.177, 3.00, 4.222], dtype=F64)
    torch.testing.assert_close(saturation_temperature(pressure), tsat, atol=1e-12, rtol=0)
    torch.testing.assert_close(saturation_pressure(tsat), pressure, atol=1e-8, rtol=0)
    p = torch.linspace(2300, 101300, 101, dtype=F64, requires_grad=True)
    t = saturation_temperature(p)
    (slope,) = torch.autograd.grad(t.sum(), p)
    assert (slope > 0).all() and slope.isfinite().all()
    phi = torch.linspace(0, 1, len(t), dtype=F64)
    mix = properties(t, phi, p)
    assert torch.stack(mix).isfinite().all() and (mix.rho > 0).all()
    torch.testing.assert_close(mix.rho, phi * mix.rho_l + (1 - phi) * mix.rho_v)
    ratio = mix.rho_l / mix.rho_v
    assert 7.4 <= ratio.min() and ratio.max() <= 25 and mix.rho_v[-1] == 16.9
    assert 20700 <= mix.h_fg.min() and mix.h_fg.max() <= 23600

    t = torch.tensor([1.9, 1.9, 1.9, T_LAMBDA, 3.0], dtype=F64)
    phi = torch.tensor([1, 0.5, 0, 1, 1], dtype=F64)
    mix = properties(t, phi, 24000)
    assert mix.f_s[0] == 2 * mix.f_s[1] > 0 and mix.f_s[2:].count_nonzero() == 0
    q = torch.full_like(t, 5e4)
    part = wall_partition(t, phi, q, 24000)
    torch.testing.assert_close(part.counterflow + part.fourier, q, rtol=0, atol=1e-11)
    assert part.counterflow[0] > part.counterflow[1] > 0
    assert part.counterflow[2:].count_nonzero() == 0
    assert (mix.rho_n * part.vn + mix.rho_s * part.vs).abs().max() < 1e-12


def test_closed_projection_with_phase_change_and_sternheimer_gradient():
    rng = torch.Generator().manual_seed(9754)
    grid = VariableDensityGrid(16, 19)
    u = torch.randn(2, 2, 16, 19, generator=rng, dtype=F64)
    rho = torch.where(grid.y < 0.004, 10.0, 150.0).double().expand_as(u[:, 0])
    source = 2000 * torch.randn(rho.shape, generator=rng, dtype=F64) + 500
    source[1].zero_()
    v, p = grid.project(u, rho, source)
    mean = (source * grid.dy).sum((-2, -1), keepdim=True) / (grid.nx * grid.height)
    assert (grid.divergence(v) - (source - mean)).abs().max() < 1e-10
    assert v[:, 1, :, -1].count_nonzero() == 0
    assert (p * grid.dy).sum((-2, -1)).abs().max() < 1e-14

    # Full Jacobians for both velocity and pressure, including the source mean.
    small = VariableDensityGrid(3, 4)
    u = torch.randn(2, 3, 4, generator=rng, dtype=F64, requires_grad=True)
    rho = torch.tensor([[10, 10, 150, 150]], dtype=F64).repeat(3, 1).requires_grad_()
    source = torch.randn(3, 4, generator=rng, dtype=F64, requires_grad=True)
    assert torch.autograd.gradcheck(small.project, (u, rho, source), atol=1e-6, rtol=0)


@torch.no_grad()
def test_oracle_resolves_three_successive_wall_stages():
    grid = VariableDensityGrid(12, 12, stretch=2.3)
    solver = ThreePhaseOracle(grid, dt=4e-6)
    col = column(grid, 2.15, 3000)
    q = 780e3 * torch.exp(-0.5 * ((grid.x - 0.01) / 0.002).square())[None]
    u = equilibrium(grid, col)
    assert (col.props(u[:, 4], u[:, 6]).f_s > 0).all()
    normal = False
    film = False
    for _ in range(60):
        u, _ = solver.step(u, q, col)
        assert u.isfinite().all() and (u[:, 4] > 0).all()
        assert u[:, 6].min() >= 0 and u[:, 6].max() <= 1
        t, phi = u[0, [4, 6], grid.nx // 2, 0]
        if T_LAMBDA <= t < col.tsat[0, 0, 0] and phi == 1:
            normal = True
        if phi < 0.2:
            assert normal and t > col.tsat[0, 0, 0]
            film = True
    assert film


@torch.no_grad()
def test_lwm_evaporation_condensation_and_cumulative_heat_ledger():
    grid = VariableDensityGrid(12, 12, stretch=2.3)
    with torch.random.fork_rng(devices=[]):
        solver = He2ThreePhaseLWM(grid, dt=4e-6)
        baseline = Unconstrained3PhaseBaseline(grid, dt=solver.dt)
    # Exercise nonzero closure corrections and an unconstrained phase residual.
    solver.net.output.bias.fill_(0.03)
    baseline.net.output.bias[6] = 0.2
    assert sum(p.numel() for p in solver.parameters()) == sum(
        p.numel() for p in baseline.parameters()
    )
    col = column(grid, 2.15, [3000, 4000])
    u = equilibrium(grid, col)
    u[1, 6, 4:8, 0] = 0.75  # cold, partially vapor-filled patch
    q = grid.x.new_tensor([780e3, 0])[:, None] * torch.exp(-0.5 * ((grid.x - 0.01) / 0.002) ** 2)
    residual = baseline(u, q, col)
    assert residual.isfinite().all() and residual[:, 6].max() > 1
    expected = energy(grid, u, col)
    latent = torch.zeros_like(expected)
    for _ in range(56):
        u, ledger = solver.step(u, q, col)
        assert u.isfinite().all() and u[:, 6].min() >= 0 and u[:, 6].max() <= 1
        assert (ledger.entropy >= 0).all() and (ledger.dissipated >= 0).all()
        torch.testing.assert_close(ledger.latent, solver.dt * col.h_fg * ledger.mdot)
        p = col.props(u[:, 4], u[:, 6])
        torch.testing.assert_close(ledger.expansion, ledger.mdot * (1 / p.rho_v - 1 / p.rho_l))
        v = mixture_velocity(u, col)
        assert (grid.divergence(v) - grid.compatible(ledger.expansion)).abs().max() < 1e-10
        wall = solver.dt * grid.dx * q.sum(-1) - ledger.reservoir
        torch.testing.assert_close(ledger.net_heat, wall, rtol=0, atol=1e-14)
        expected += wall + grid.dx * (ledger.dissipated * grid.dy).sum((-2, -1))
        assert (energy(grid, u, col) - expected).abs().max() < 1e-10
        latent += grid.dx * (ledger.latent * grid.dy).sum((-2, -1))
    assert latent[0] > 0 > latent[1]
    assert u[0, 6].min() < 0.3 and u[1, 6].min() > 0.9


def test_staggered_codec_keeps_wall_traces_and_heater_integral():
    fine = VariableDensityGrid(24, 24, stretch=1.15)
    coarse = VariableDensityGrid(12, 12, stretch=1.8)
    codec = ThreePhaseCodec(fine, coarse)
    col = column(fine, [2.14, 2.15], [3000.0, 9000.0])
    u = equilibrium(fine, col)
    u[:, 4, 9:14, 0] = 3.1
    u[:, 6, 9:14, 0] = 0.1
    q = (1 - u[:, 6, :, 0]) * 5e5
    latent = codec.encode(u, q, col.bath)
    assert latent.state.shape == (2, 8, 12, 12)
    v = codec.decode(latent, col.bath)
    assert (v[:, 6] >= 0).all() and (v[:, 6] <= 1).all()
    torch.testing.assert_close(v[:, 4:, :, 0], u[:, 4:, :, 0], atol=0, rtol=0)
    heat = codec.flux(latent.flux)
    assert (heat >= 0).all()
    torch.testing.assert_close(heat.sum(-1) * coarse.dx, q.sum(-1) * fine.dx)


def test_spectrum_distinguishes_drift_from_repeated_film_collapse(monkeypatch):
    from pathlib import Path
    import runpy
    import sys

    import numpy as np

    path = Path(__file__).resolve().parents[1] / "benchmarks/run_he2_boiling_bench.py"
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    classify = runpy.run_path(str(path))["classify"]
    time = np.arange(240) * 5e-6
    drift = 32.0 + 2e4 * time
    assert classify(time, drift, drift * 0, 40)["regime"] == "none"
    assert classify(time, drift, drift / 50, 40)["regime"] == "silent"
    film = drift + 25 * np.sin(2 * np.pi * 5000 * time)
    r = classify(time, film, film / 80, 40)
    assert r["regime"] == "noisy" and abs(r["frequency_Hz"] - 5000) < 1e-8
    assert abs(r["amplitude_um"] - 25) < 0.5
