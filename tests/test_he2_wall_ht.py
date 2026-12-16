"""CPU verification for the He II channel, in SI units."""

import torch

from pxd_md_world.he2_wall_ht.autoencoder import WallAutoencoder
from pxd_md_world.he2_wall_ht.elliptic_scf import WallGrid
from pxd_md_world.he2_wall_ht.oracle_hvbk_wall import (
    HVBKWallOracle,
    equilibrium,
    mass_flux,
    relax,
    steady_channel,
    walls,
)
from pxd_md_world.he2_wall_ht.properties_he2 import (
    KAPPA,
    T_LAMBDA,
    fountain_pressure,
    kapitza_flux,
    properties,
    second_sound,
    thermal_energy,
    vinen_coefficients,
    wall_temperature,
)

F64 = torch.float64


def test_donnelly_barenghi_anchors_and_landau_speed():
    assert (T_LAMBDA, KAPPA) == (2.1768, 9.97e-8)
    table = torch.tensor(
        [
            (1.50, 145.2, 0.111, 198, 1120, 1.38e-6, 500, 1.13),
            (1.70, 145.3, 0.228, 395, 2120, 1.32e-6, 700, 1.07),
            (1.80, 145.4, 0.313, 535, 2810, 1.35e-6, 850, 1.07),
            (1.90, 145.5, 0.420, 720, 3790, 1.39e-6, 1150, 1.11),
            (2.00, 145.7, 0.553, 944, 5180, 1.54e-6, 1500, 1.24),
            (2.10, 145.9, 0.741, 1227, 7510, 1.82e-6, 2500, 1.65),
            (2.15, 146.1, 0.880, 1420, 9900, 2.10e-6, 4500, 2.50),
        ],
        dtype=F64,
    )
    t = table[:, 0]
    p = properties(t)
    torch.testing.assert_close(torch.stack(p[:7], -1), table[:, 1:], rtol=1e-13, atol=0)
    torch.testing.assert_close(p.rho_s + p.rho_n, p.rho)
    torch.testing.assert_close(second_sound(t).square(), p.rho_s * p.s**2 * t / (p.rho_n * p.cp))
    assert 18.2 <= second_sound(1.90) <= 19.6

    temps = torch.linspace(1.30, 2.15, 257, dtype=F64, requires_grad=True)
    props = properties(temps)
    assert (torch.stack(props) > 0).all()
    (d_energy,) = torch.autograd.grad(thermal_energy(temps).sum(), temps)
    torch.testing.assert_close(d_energy, props.rho * props.cp, rtol=2e-14, atol=0)
    sample = torch.tensor([1.46, 1.70, 1.88, 1.90, 2.12], dtype=F64, requires_grad=True)
    assert torch.autograd.gradcheck(properties, (sample,))


def test_kapitza_jump_and_conductance():
    t = torch.tensor(1.90, dtype=F64, requires_grad=True)
    q = 500.0
    tw = wall_temperature(t, q)
    assert tw > t
    assert abs(600 * (tw**3.2 - t**3.2) - q) < 1e-12
    assert abs(kapitza_flux(tw, t) - q) < 1e-12
    (h,) = torch.autograd.grad(kapitza_flux(t, t.detach()), t)
    assert 7800 < h < 8000
    flux = torch.tensor([0, 100, 1e4, 4e4], dtype=F64)
    solid = wall_temperature(t, flux, a_k=400, n=3.7)
    recovered = kapitza_flux(solid, t, a_k=400, n=3.7)
    torch.testing.assert_close(recovered, flux, atol=1e-12, rtol=1e-14)


def test_vinen_equilibrium_and_frictional_heating():
    p = properties(torch.tensor([1.50, 1.80, 1.90, 2.10], dtype=F64))
    alpha, beta = vinen_coefficients(p)
    speed = torch.linspace(0.01, 0.15, 4, dtype=F64)
    w = torch.stack((speed, torch.zeros_like(speed)), dim=1)
    lines = (speed * alpha / beta).square()
    torch.testing.assert_close(KAPPA * p.b * lines / 3, p.a_gm * p.rho * speed.square())
    w1, l1, heat = relax(w, lines, p, 1e-5, "vinen")
    torch.testing.assert_close(l1, lines)
    assert (heat > 0).all()
    loss = 0.5 * p.fraction * p.rho_s * (w.square() - w1.square()).sum(1)
    torch.testing.assert_close(heat, loss, rtol=1e-11, atol=1e-16)
    for factor in (0.1, 2.0):
        start = factor * lines
        _, end, _ = relax(w, start, p, 1e-5, "vinen")
        assert ((end - lines).abs() < (start - lines).abs()).all()


def test_oracle_second_sound_pulse_speed():
    grid = WallGrid(4, 96)
    oracle = HVBKWallOracle(grid, dt=1e-6)
    bath = torch.full((1, 1, 1), 1.90, dtype=F64)
    q = torch.zeros((1, grid.nx), dtype=F64)
    u = equilibrium(grid, bath, lines=0)
    y0, width = 0.003, 0.00032
    u[:, 4] += 1e-3 * torch.exp(-0.5 * ((grid.y - y0) / width).square())
    steps = 160
    for _ in range(steps):
        u, _ = oracle.step(u, q, bath)
    # An initially stationary Gaussian splits into two counterpropagating lobes.
    right = (u[:, 4] - bath).clamp_min(0) * (grid.y > y0) * grid.dy
    speed = (right * (grid.y - y0)).sum() / (right.sum() * steps * oracle.dt)
    assert abs(speed / second_sound(1.90) - 1) < 0.03
    assert u[:, 5].count_nonzero() == 0


def test_london_fountain_pressure_balances_superfluid_momentum():
    # In a superleak the support clamps the normal fluid. A common pressure
    # alone cannot balance both components at rest in an open channel.
    grid = WallGrid(4, 48)
    u = equilibrium(grid, 1.90, lines=0)
    u[:, 4] += 0.01 * grid.y / grid.height
    assert u[:, :4].count_nonzero() == 0
    temp = u[:, 4]
    pressure = fountain_pressure(temp, 1.90)
    assert (pressure[..., -1] > pressure[..., 0]).all()
    p = properties(0.5 * (temp[..., 1:] + temp[..., :-1]))
    dp = grid.gradient(pressure)[:, 1, :, :-1]
    dt = grid.gradient(temp)[:, 1, :, :-1]
    torch.testing.assert_close(dp / p.rho, p.s * dt, atol=0, rtol=2e-7)


def test_steady_gorter_mellink_cubic_law_and_zero_mass_flux():
    grid = WallGrid(4, 96)
    oracle = HVBKWallOracle(grid, dt=1e-6, mode="gorter_mellink")
    flux = torch.tensor([2000, 5000, 10000], dtype=F64)
    bath = torch.full((len(flux), 1, 1), 1.90, dtype=F64)
    q = flux[:, None].expand(-1, grid.nx)
    u = steady_channel(grid, flux, bath)
    for _ in range(50):
        u, ledger = oracle.step(u, q, bath)
        assert (ledger.entropy >= 0).all()
    drop = u[:, 4, 0, 24] - u[:, 4, 0, -24]
    gradient = drop / (grid.y[-24] - grid.y[24])
    slopes = gradient.log().diff() / flux.log().diff()
    assert ((slopes - 3).abs() < 0.15).all()
    bottom, top = walls(u, q, bath)
    for wall in (bottom, top):
        p = properties(wall.helium)
        jy = p.rho_n * wall.vn[:, 1] + p.rho_s * wall.vs[:, 1]
        assert jy.abs().max() < 1e-12
        assert wall.vn[:, 0].count_nonzero() == 0
        torch.testing.assert_close(wall.q, p.rho * p.s * wall.helium * wall.vn[:, 1])
    torch.testing.assert_close(top.helium, bath[..., 0].expand_as(q))
    torch.testing.assert_close(top.q, q, rtol=1e-3, atol=0)
    torch.testing.assert_close(kapitza_flux(bottom.solid, bottom.helium), q)
    assert grid.divergence(mass_flux(u)).abs().max() < 1e-10


def test_nonperiodic_neumann_projection():
    grid = WallGrid(12, 22)
    rng = torch.Generator().manual_seed(902)
    trial = torch.randn((2, 2, grid.nx, grid.ny), dtype=F64, generator=rng)
    variable = 0.6 + torch.rand(trial[:, 0].shape, dtype=F64, generator=rng)
    # The implicit lower wall has zero flux even for nonzero top trial data.
    x0 = trial[:, 0, :, 0]
    expected = (x0 - x0.roll(1, -1)) / grid.dx + trial[:, 1, :, 0] / grid.dy[0]
    torch.testing.assert_close(grid.divergence(trial)[..., 0], expected)
    for alpha in (None, variable):
        j, pressure = grid.project(trial, alpha)
        assert grid.divergence(j).abs().max() < 1e-10
        assert j[:, 1, :, -1].count_nonzero() == 0
        assert (pressure * grid.dy).sum((-1, -2)).abs().max() < 1e-14
        g = grid.gradient(pressure)
        assert g[:, 1, :, -1].count_nonzero() == 0
        torch.testing.assert_close(grid.project(j, alpha)[0], j, atol=1e-12, rtol=0)
    # A wall-normal ramp must not wrap around to its value at y=0.
    ramp = grid.y.expand(grid.nx, -1)
    grad = grid.gradient(ramp)
    torch.testing.assert_close(grad[1, :, :-1], torch.ones_like(ramp[:, :-1]))
    assert grad[1, :, -1].count_nonzero() == 0
    removed, _ = grid.project(grad)
    assert removed.abs().max() < 1e-12


def test_sternheimer_flux_pressure_and_coefficient_gradcheck():
    grid = WallGrid(3, 4)
    rng = torch.Generator().manual_seed(356)
    trial = torch.randn((2, 3, 4), dtype=F64, generator=rng, requires_grad=True)
    alpha = (0.8 + torch.rand((3, 4), dtype=F64, generator=rng)).requires_grad_()
    # Full Jacobians of both outputs on a nonuniform grid.
    assert torch.autograd.gradcheck(grid.project, (trial, alpha), atol=1e-6, rtol=0)


def test_hybrid_codec_preserves_wall_traces_heat_and_x_translations():
    fine, coarse = WallGrid(32, 24), WallGrid(8, 6)
    codec = WallAutoencoder(fine, coarse)
    bath = torch.tensor([1.75, 1.95], dtype=F64).reshape(2, 1, 1)
    u = equilibrium(fine, bath)
    rng = torch.Generator().manual_seed(818)
    u[:, :5] += 0.01 * torch.randn(u[:, :5].shape, dtype=F64, generator=rng)
    u[:, 5] *= torch.rand(u[:, 5].shape, dtype=F64, generator=rng)
    q = torch.zeros((2, fine.nx), dtype=F64)
    q[1, 5] = 2e4  # sub-grid hot spot and zero-flux control
    latent, decoded = codec(u, q, bath)
    assert latent.z.shape == (2, 6, coarse.nx, coarse.ny)
    assert torch.equal(decoded[:, 4, :, 0], u[:, 4, :, 0])
    assert torch.equal(latent.q, q)
    assert torch.equal(walls(decoded, latent.q, bath)[0].solid, walls(u, q, bath)[0].solid)
    assert (decoded[:, 5] >= 0).all()
    restricted = codec.flux(q)
    assert (restricted >= 0).all()
    torch.testing.assert_close(restricted.sum(-1) * coarse.dx, q.sum(-1) * fine.dx)
    shifted, rec = codec(u.roll(4, -2), q.roll(4, -1), bath)
    torch.testing.assert_close(shifted.z, latent.z.roll(1, -2), atol=1e-13, rtol=0)
    torch.testing.assert_close(rec, decoded.roll(4, -2), atol=1e-11, rtol=1e-12)
    torch.testing.assert_close(codec.flux(shifted.q), restricted.roll(1, -1))


@torch.no_grad()
def test_oso_100_random_states_and_psd_entropy():
    from pxd_md_world.he2_wall_ht import He2WallLWM, energy, integral
    from pxd_md_world.he2_wall_ht.integrator import _skew

    g = WallGrid(8, 10)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(411)
        solver = He2WallLWM(g)
        solver.net.delta.weight.normal_(0, 0.05)
        bath = torch.linspace(1.75, 2.0, 100, dtype=F64)[:, None, None]
        u = equilibrium(g, bath)
        u[:, :4].normal_(0, 0.025)
        u[:, 4] += 0.0005 * torch.randn_like(u[:, 4])
        u[:, 5].uniform_(1e7, 1e10)
        q = torch.rand((100, 8), dtype=F64) * 2.5e4
    work = u[:, 2:4] * _skew(g, u[:, :2], u[:, 2:4])
    assert integral(g, work).abs().max() < 1.0e-15
    for mode in ("gorter_mellink", "vinen"):
        solver.mode = mode
        v = u
        for _ in range(3):
            v1, ledger = solver.step(v, q, bath)
            assert (ledger.entropy >= 0).all() and (ledger.dissipated > 0).all()
            assert (v1[:, 5] >= 0).all()
            assert g.divergence(mass_flux(v1)).abs().max() < 1e-10
            torch.testing.assert_close(
                energy(g, v1) - energy(g, v), ledger.net_heat, atol=1e-11, rtol=0
            )
            v = v1


@torch.no_grad()
def test_oso_500_step_adiabatic_box():
    from pxd_md_world.he2_wall_ht import He2WallLWM, energy, integral

    g = WallGrid(6, 8)
    model = He2WallLWM(g, insulated=True)
    bath = torch.full((1, 1, 1), 1.9, dtype=F64)
    u = equilibrium(g, bath)
    u[:, 4] += 1.0e-3 * torch.cos(g.y * torch.pi / g.height)
    q = torch.zeros((1, 6), dtype=F64)
    e0 = energy(g, u)
    accumulated = 0.0
    for _ in range(500):
        u, ledger = model.step(u, q, bath)
        assert (ledger.entropy >= 0).all()
        accumulated += integral(g, ledger.entropy)
        assert ledger.net_heat.abs().max() == 0
        assert g.divergence(mass_flux(u)).abs().max() < 1e-10
        assert mass_flux(u)[:, 1, :, -1].abs().max() < 1e-12
        assert (energy(g, u) - e0).abs().max() < 1e-10
    assert accumulated > 0
    assert (u[:, 4] - bath).abs().max() < 0.002


def test_matched_networks_rollout_gradients_and_trace():
    from pxd_md_world.he2_wall_ht import He2WallLWM, UnconstrainedHe2Baseline

    g, fine = WallGrid(6, 8), WallGrid(18, 24)
    codec = WallAutoencoder(fine, g)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(712)
        model = He2WallLWM(g)
        base = UnconstrainedHe2Baseline().double()
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in base.parameters())
    bath = torch.full((1, 1, 1), 1.9, dtype=F64)
    q = (1 + torch.sin(2 * torch.pi * fine.x / fine.lx))[None] * 5e3
    z = codec.encode(equilibrium(fine, bath), q, bath)
    v = equilibrium(g, bath)
    for _ in range(3):
        z, _ = model.advance(z, q, bath, codec)
        v = base(v, codec.flux(q), bath)
    assert torch.equal(z.q, q) and z.wall.max() > bath.item()
    (z.z.square().mean() + v[:, :5].square().mean()).backward()
    for net in (model, base):
        assert all(torch.isfinite(p.grad).all() for p in net.parameters())
        assert sum(p.grad.norm() for p in net.parameters()) > 0
