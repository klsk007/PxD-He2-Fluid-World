"""Deterministic CPU verification of the cross-lambda model and its inverse."""

import torch

from pxd_md_world.he2_wall_ht import (
    HVBKWallOracle,
    He2WallLWM,
    UnconstrainedHe2Baseline,
    WallAutoencoder,
    WallGrid,
    equilibrium,
    properties_he2,
    steady_channel,
    unpack,
)
from pxd_md_world.he2_wall_ht.inverse_sensors import (
    gaussian_flux,
    invert_hotspots,
    invert_kapitza,
    sensor_traces,
)
from pxd_md_world.he2_wall_ht.oracle_cross_lambda import (
    CrossLambdaOracle,
    energy,
    mass_flux,
    walls,
)
from pxd_md_world.he2_wall_ht.properties_cross_lambda import (
    T_LAMBDA,
    alpha_sf,
    properties,
    thermal_energy,
    wall_partition,
    wall_temperature,
)

F64 = torch.float64


def test_cross_lambda_anchors_smoothness_and_caloric_primitive():
    cold = torch.linspace(1.30, 2.15, 81, dtype=F64)
    torch.testing.assert_close(
        torch.stack(properties(cold)[:10]), torch.stack(properties_he2.properties(cold))
    )
    assert 18.2 < properties(1.9).c2 < 19.6
    table = torch.tensor(
        [
            (2.20, 146.1, 4300, 3.15e-6, 0.0155),
            (2.50, 144.8, 2280, 3.60e-6, 0.0165),
            (3.00, 141.2, 2490, 3.65e-6, 0.0180),
            (3.50, 136.0, 3050, 3.45e-6, 0.0190),
            (4.20, 125.1, 4480, 3.17e-6, 0.0196),
        ],
        dtype=F64,
    )
    p = properties(table[:, 0])
    torch.testing.assert_close(torch.stack([p.rho, p.cp, p.eta, p.k], -1), table[:, 1:])
    # Resolve the transition from both sides, including exactly T_lambda.
    t = torch.cat(
        (
            torch.linspace(1.30, 4.20, 301, dtype=F64),
            T_LAMBDA + 1e-4 * torch.arange(-120, 121, dtype=F64),
        )
    ).requires_grad_()
    p = properties(t)
    assert torch.isfinite(torch.stack(p)).all()
    assert (p.f_s[t < T_LAMBDA] > 0).all()
    assert p.f_s[t >= T_LAMBDA].count_nonzero() == p.c2[t >= T_LAMBDA].count_nonzero() == 0
    assert p.cp.max() == properties(T_LAMBDA).cp == 11500.0
    for field in p:
        (slope,) = torch.autograd.grad(field.sum(), t, retain_graph=True)
        assert torch.isfinite(slope).all()
    (d_energy,) = torch.autograd.grad(thermal_energy(t).sum(), t)
    torch.testing.assert_close(d_energy, p.rho * p.cp, atol=0, rtol=2e-14)
    # The raw sqrt law would fail on the normal side or have a cusp at lambda.
    join = torch.tensor([-1e-12, 0, 1e-12], dtype=F64) + T_LAMBDA
    z = properties(join.requires_grad_())
    for field in (z.f_s, z.c2, z.cp, alpha_sf(join)):
        (slope,) = torch.autograd.grad(field.sum(), join, retain_graph=True)
        assert slope.abs().max() < 1e-4


def test_wall_partition_and_zero_normal_mass_flux():
    t = T_LAMBDA + torch.linspace(-0.015, 0.015, 601, dtype=F64)
    q = torch.full_like(t, 60000)
    p = properties(t.requires_grad_())
    wall = wall_partition(t, q)
    torch.testing.assert_close(wall.counterflow + wall.fourier, q, rtol=2e-16, atol=0)
    torch.testing.assert_close(p.rho * p.s * t * wall.vn, wall.counterflow)
    assert (p.rho_n * wall.vn + p.rho_s * wall.vs).abs().max() < 1e-11
    assert wall.fourier[t < T_LAMBDA - 0.01].count_nonzero() == 0
    assert wall.counterflow[t >= T_LAMBDA].count_nonzero() == 0
    assert wall.vs.abs().max() < 5
    assert torch.isfinite(torch.autograd.grad(wall.vs.sum(), t)[0]).all()


def test_cold_oracle_wave_and_cubic_gorter_mellink_limit():
    grid = WallGrid(4, 32)
    bath = grid.x.new_full((1, 1, 1), 1.90)
    pulse = equilibrium(grid, bath, lines=0)
    pulse[:, 4] += 1e-3 * torch.exp(-0.5 * ((grid.y - 0.003) / 0.00064).square())
    q = torch.zeros_like(grid.x)[None]
    profiles = []
    for solver in (HVBKWallOracle(grid, 4e-6), CrossLambdaOracle(grid, 4e-6)):
        u = pulse.clone()
        for _ in range(36):
            u, _ = solver.step(u, q, bath)
        profiles.append(u[:, 4] - bath)
    torch.testing.assert_close(profiles[0], profiles[1], rtol=1e-3, atol=1e-7)
    flux = grid.x.new_tensor([2000, 5000, 10000])
    bath = bath.expand(len(flux), -1, -1)
    u = steady_channel(grid, flux, bath)
    solver = CrossLambdaOracle(grid, 2e-6, mode="gorter_mellink")
    for _ in range(12):
        u, _ = solver.step(u, flux[:, None].expand(-1, grid.nx), bath)
    drop = u[:, 4, 0, 8] - u[:, 4, 0, -9]
    assert ((drop.log().diff() / flux.log().diff() - 3).abs() < 0.15).all()


def test_normal_helium_conducts_without_superfluid():
    grid = WallGrid(6, 10)
    bath = grid.x.new_full((1, 1, 1), 2.50)
    u = equilibrium(grid, bath, lines=0)
    q = torch.full_like(grid.x[None], 1e4)
    oracle = CrossLambdaOracle(grid, dt=8e-6)
    u, _ = oracle.step(u, q, bath)
    assert (u[:, 4, :, 0] > 2.50).all()
    assert torch.equal(u[:, 4, :, 1:], torch.full_like(u[:, 4, :, 1:], 2.50))
    v, ledger = oracle.step(u, q, bath)
    assert (v[:, 4, :, 1] > 2.50).all()
    assert v[:, :4].abs().max() == 0
    assert (ledger.entropy >= 0).all() and ledger.entropy.max() > 0


def test_wall_quench_and_post_transition_heating():
    grid = WallGrid(12, 16)
    bath = grid.x.new_full((1, 1, 1), 2.08)
    u = equilibrium(grid, bath, lines=1e10)
    q = gaussian_flux(grid, grid.x.new_tensor([[60000, grid.x[6], 0.0035]]))
    oracle = CrossLambdaOracle(grid, dt=8e-6)
    trace = []
    for _ in range(400):
        u, _ = oracle.step(u, q, bath)
        trace.append(u[0, 4, 6, 0])
    t = torch.stack(trace)
    assert torch.isfinite(u).all() and t[0] < T_LAMBDA < t[-1] < 4.20
    hot = t >= T_LAMBDA
    assert t.diff()[hot[:-1]].mean() > 2 * t.diff()[~hot[1:]].mean()
    assert properties(t[-1]).f_s == 0
    for wall in walls(u, q, bath):
        p = properties(wall.helium)
        assert (p.rho_n * wall.vn[:, 1] + p.rho_s * wall.vs[:, 1]).abs().max() < 1e-11


@torch.no_grad()
def test_32_square_conservation_and_matched_baseline():
    fine, grid = WallGrid(64, 64), WallGrid(32, 32)
    codec = WallAutoencoder(fine, grid)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(442)
        model = He2WallLWM(grid, dt=4e-6, cross_lambda=True)
        model.net.delta.weight.normal_(0, 0.02)
        base = UnconstrainedHe2Baseline()
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in base.parameters())
    bath = grid.x.new_tensor([1.9, 2.176, 2.50])[:, None, None]
    q = gaussian_flux(fine, fine.x.new_tensor([[12000, 0.01, 0.0012]]).expand(3, -1))
    z = codec.encode(equilibrium(fine, bath, lines=1e10), q, bath)
    u = equilibrium(grid, bath, lines=1e10)
    e0 = energy(grid, u)
    work = 0
    for _ in range(10):
        z, ledger = model.advance(z, q, bath, codec)
        # Test the actual staggered FV state. A decoded temperature image
        # on a different mesh does not share this divergence operator.
        u = unpack(z.z, bath)
        work = work + ledger.net_heat
        assert (ledger.entropy >= 0).all()
        assert grid.divergence(mass_flux(u)).abs().max() < 1e-11
        torch.testing.assert_close(energy(grid, u) - e0, work, atol=1e-11, rtol=0)


def _inverse_setup(size):
    grid = WallGrid(size, size, stretch=0.45)
    refinement = size // 8
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(942)
        model = He2WallLWM(grid, dt=4.4e-5 / refinement, width=2, cross_lambda=True)
        model.requires_grad_(False)
    bath = grid.x.new_full((1, 1, 1), 1.9)
    pulse = grid.x.new_tensor([0.1, 0.55, 1, 0.9, 0.65, 0.25] + [0] * 9)
    truth = grid.x.new_tensor([[14000, 0.0085, 0.0023]])
    initial = grid.x.new_tensor([[12000, 0.0094, 0.002]])
    return model, bath, pulse.repeat_interleave(refinement), truth, initial


def test_multistep_sternheimer_heater_gradient():
    model, bath, pulse, truth, initial = _inverse_setup(32)
    # Exercise the learned constitutive terms, as well as the 32² wave stencil.
    model.net.delta.weight.normal_(0, 0.02, generator=torch.Generator().manual_seed(51))
    pulse = pulse[:40]
    oracle = CrossLambdaOracle(model.grid, dt=model.dt)
    obs = sensor_traces(oracle, truth, bath, pulse)

    def loss(params):
        sensors = sensor_traces(model, params, bath, pulse)
        return ((sensors - obs) * 1000).square().mean((1, 2))

    grad = torch.autograd.grad(loss(initial.requires_grad_()).sum(), initial)[0][0]
    # Batch six independent central-difference probes in a single forward pass.
    with torch.no_grad():
        step = initial[0] * 1e-5
        d = torch.diag(step)
        plus, minus = loss(torch.cat([initial + d, initial - d])).chunk(2)
        fd = (plus - minus) / (2 * step)
    assert fd.abs().min() > 0
    torch.testing.assert_close(grad, fd, rtol=1e-4, atol=0)


def test_remote_hotspot_inversion_on_cpu():
    model, bath, pulse, truth, initial = _inverse_setup(8)
    oracle = CrossLambdaOracle(model.grid, dt=model.dt)
    obs = sensor_traces(oracle, truth, bath, pulse)
    noise = torch.randn(obs.shape, dtype=F64, generator=torch.Generator().manual_seed(44))
    fit = invert_hotspots(model, obs + 5e-5 * noise, initial, bath, pulse, iterations=6)
    assert (fit[0, 0] / truth[0, 0] - 1).abs() < 0.05
    assert (fit[0, 1] - truth[0, 1]).abs() < 0.001
    assert (fit[0, 2] / truth[0, 2] - 1).abs() < 0.1


def test_joint_kapitza_identification_and_fd():
    fluid = torch.linspace(1.8, 2.24, 121, dtype=F64)
    q = torch.linspace(1000, 35000, len(fluid), dtype=F64)
    exact = fluid.new_tensor([534, 3.38])
    jump = wall_temperature(fluid, q, *exact) - fluid
    for fd in (False, True):
        fit = invert_kapitza(fluid, q, jump, finite_difference=fd)
        torch.testing.assert_close(fit, exact, rtol=1e-6, atol=0)
