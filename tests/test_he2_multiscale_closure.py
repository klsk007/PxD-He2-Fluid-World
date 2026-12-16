"""Bottom-up wall closure, from plaquette counts to the full SI state."""

import math

import torch

from pxd_md_world.he2_wall_ht import (
    KAPPA,
    T_LAMBDA,
    CrossLambdaOracle,
    He2WallLWM,
    MicroMacroClosure,
    WallGrid,
    cross_lambda_energy,
    cross_lambda_mass_flux,
    cross_lambda_properties,
    equilibrium,
    gaussian_flux,
    integral,
    simulate_counterflow,
    vinen_coefficients,
)


def _closure():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(130)
        return MicroMacroClosure().double()


def test_quantum_rough_wall_emits_vortex_pairs_and_dissipates():
    rows, frames = simulate_counterflow(
        1.90, [80.0], [0.0, 1.0], n=64, seed=0, drive_windows=5, decay_windows=2, capture=True
    )
    smooth = [r for r in rows if r["xi"] == 0 and r["phase"] == "drive"]
    rough = [r for r in rows if r["xi"] == 1 and r["phase"] == "drive"]
    assert max(r["count"] for r in rough) > max(r["count"] for r in smooth)
    assert sum(r["drag"] for r in rough) > sum(r["drag"] for r in smooth)
    assert max(abs(r["pin_force"]) for r in smooth) == 0
    assert sum(r["pin_force"] for r in rough) > 0
    # Bound lattice aliasing by 0.1% of the peak driven exchange.
    residual = max(abs(r["momentum_residual"]) for r in rows)
    assert residual < 1e-3 * max(r["drag"] for r in rough)
    for r in rows:
        assert r["power"] == r["drag"] * r["v"] >= 0
        assert math.isclose(r["drag_raw"], r["pin_force"] + r["bath_force"], rel_tol=1e-12)
        assert r["L"] == r["count"] * 1e20 / (64 * 0.5) ** 2
        assert math.isclose(r["dL"], (r["L"] - r["L0"]) / (r["dt_ps"] * 1e-12))
    for r, frame in zip((r for r in rows if r["xi"] == 1), frames, strict=True):
        # Net winding on the periodic torus must vanish.
        assert len(frame["plus"]) == len(frame["minus"]) == r["count"] / 2
    assert any(r["v"] == 0 and r["dL"] < 0 for r in rows)


def test_positive_wall_conductance_and_bulk_vinen_gm_limits():
    model = _closure()
    speed, t, density, xi, y = torch.rand(
        5, 100, dtype=torch.float64, generator=torch.Generator().manual_seed(731)
    )
    t = 1.5 + 0.66 * t
    p = cross_lambda_properties(t)
    alpha, beta = vinen_coefficients(p)
    lines = density * 1e12
    for distance in (torch.zeros_like(y), 0.001 * y):
        factor, source = model(speed, t, lines, distance, xi)
        assert torch.isfinite(factor).all() and (factor > 0).all()
        assert torch.isfinite(source).all() and (source >= 0).all()
        dissipation = p.rho_s * p.fraction * (KAPPA / 3) * p.b * lines * factor * speed.square()
        assert (dissipation >= 0).all()

    # Test the two independent bulk laws. Even off equilibrium, the wall
    # source vanishes. At equilibrium the friction recovers cubic GM drag.
    far = torch.full_like(y, 1.0)
    factor, source = model(speed, t, lines, far, xi)
    assert (factor - 1).abs().max() < 1e-10
    assert source.abs().max() < 1e-10
    steady = (speed * alpha / beta).square()
    factor, _ = model(speed, t, steady, far, xi)
    drag = p.rho_s * p.fraction * (KAPPA / 3) * p.b * steady * speed * factor
    gm = p.rho_n * p.rho_s * p.a_gm * speed.pow(3)
    torch.testing.assert_close(drag, gm, rtol=1e-10, atol=0)


@torch.no_grad()
def test_bulk_step_matches_uncoupled_wall_solvers():
    grid = WallGrid(12, 12)
    bath = grid.x.new_full((1, 1, 1), 1.90)
    u = equilibrium(grid, bath, lines=1e10)
    u[:, 0] += 0.1
    u[:, 3] -= 0.1
    q = torch.full_like(grid.x[None], 30000)
    # Make even the first cell many decay lengths from the wall.
    closure = _closure()
    closure.delta_w = float(grid.y[0]) / 1000
    for mode in ("gorter_mellink", "vinen"):
        for solver in (
            CrossLambdaOracle(grid, mode=mode),
            He2WallLWM(grid, mode=mode, cross_lambda=True, width=2),
            He2WallLWM(grid, mode=mode, width=2),
        ):
            legacy = solver.step(u, q, bath)
            solver.closure = closure
            coupled = solver.step(u, q, bath, xi_w=1.0)
            torch.testing.assert_close(coupled, legacy, rtol=0, atol=1e-10)


@torch.no_grad()
def test_wall_nucleates_from_zero_lines_in_both_solvers():
    grid = WallGrid(8, 8)
    bath = grid.x.new_full((1, 1, 1), 2.08)
    q = torch.full_like(grid.x[None], 65000)
    state = equilibrium(grid, bath, lines=0)
    for solver in (CrossLambdaOracle(grid), He2WallLWM(grid, cross_lambda=True, width=2)):
        legacy, _ = solver.step(state, q, bath)
        assert not legacy[:, 5].count_nonzero()
        solver.closure = _closure()
        coupled, _ = solver.step(state, q, bath, xi_w=1.0)
        assert (coupled[:, 5, :, 0] > 0).all()
        assert not coupled[:, 5, :, -1].count_nonzero()


@torch.no_grad()
def test_coupled_wall_200_step_conservation():
    grid = WallGrid(32, 32)
    xi = grid.x.new_tensor([0.0, 1.0, 0.5])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(212)
        solver = He2WallLWM(grid, 4e-6, width=4, cross_lambda=True, closure=_closure(), xi_w=xi)
        solver.net.delta.weight.normal_(0, 0.02)
    # Two identically heated surfaces plus a warmer case crossing lambda.
    bath = grid.x.new_tensor([2.08, 2.08, 2.15])[:, None, None]
    params = grid.x.new_tensor([[55000, 0.01, 0.0031]] * 2 + [[30000, 0.01, 0.0031]])
    q = gaussian_flux(grid, params)
    u = equilibrium(grid, bath, lines=1e10)
    e0 = cross_lambda_energy(grid, u)
    work = 0.0
    for _ in range(200):
        u, step = solver.step(u, q, bath)
        work = work + step.net_heat
        div = grid.divergence(cross_lambda_mass_flux(u))
        rms = (integral(grid, div.square()) / (grid.lx * grid.height)).sqrt()
        assert rms.max() < 1e-11
        assert (cross_lambda_energy(grid, u) - e0 - work).abs().max() < 1e-11
        assert (step.entropy >= 0).all()
    assert not torch.equal(u[0, 5, :, 0], u[1, 5, :, 0])
    assert u[2, 4, :, 0].max() > T_LAMBDA


def test_roughness_and_wall_heat_flux_gradients_match_central_differences():
    grid = WallGrid(12, 16)
    solver = He2WallLWM(grid, 8e-6, width=2, cross_lambda=True, closure=_closure())
    solver.requires_grad_(False)
    profile = gaussian_flux(grid, grid.x.new_tensor([[1, grid.x[6], 0.0031]]))

    def peak(params):
        xi, q = params.unbind(1)
        bath = grid.x.new_full((len(q), 1, 1), 2.08)
        u = equilibrium(grid, bath, lines=1e10)
        for _ in range(12):
            u = solver(u, q[:, None] * profile, bath, xi_w=xi)
        return u[:, 4].amax((-2, -1))

    params = grid.x.new_tensor([[0.45, 55000.0]]).requires_grad_()
    grad = torch.autograd.grad(peak(params).sum(), params)[0][0]
    assert torch.isfinite(grad).all() and grad.abs().min() > 0
    with torch.no_grad():
        h = params[0] * 1e-5
        plus, minus = peak(torch.cat([params + h.diag(), params - h.diag()])).chunk(2)
        fd = (plus - minus) / (2 * h)
    torch.testing.assert_close(grad, fd, rtol=1e-4, atol=0)
