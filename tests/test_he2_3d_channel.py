"""Deterministic FP64 channel checks. No benchmark outputs are needed."""

import torch

from pxd_md_world.he2_wall_ht import (
    ChannelAutoencoder3D,
    ChannelOracle3D,
    EllipticProjection3D,
    He2Channel3DLWM,
    MicroMacroClosure,
    T_LAMBDA,
    Unconstrained3DBaseline,
    cross_lambda_properties as properties,
    energy_3d as energy,
    equilibrium_3d as equilibrium,
    heat_flux_map,
    integral_3d as integral,
    mass_flux_3d as mass_flux,
    sensor_traces_3d,
    walls_3d as walls,
)


def _spot(g, width, q):
    r2 = (g.x[:, None] - g.lx / 2).square() + (g.z - g.lz / 2).square()
    return q * torch.exp(-0.5 * r2 / width**2)[None]


def test_3d_projection_and_sternheimer():
    rng = torch.Generator().manual_seed(15)
    g = EllipticProjection3D(7, 17, 6, stretch=1.2)
    j = torch.randn(2, 3, 7, 17, 6, generator=rng, dtype=g.dtype)
    a = 0.6 + torch.rand(2, 7, 17, 6, generator=rng, dtype=g.dtype)
    for alpha in (None, 1.3, a):
        flux, p = g.project(j, alpha)
        assert g.divergence(flux).abs().max() < 1e-10
        assert flux[:, 1, :, -1].count_nonzero() == 0
        assert g.gradient(p)[:, 1, :, -1].count_nonzero() == 0
        assert integral(g, p).abs().max() < 1e-20
        # Zero lower face is implicit. The sum over the y column must equal
        # the upper trace for a purely vertical gradient, also at kx=kz=0.
        vertical = g.gradient(p)
        vertical[:, [0, 2]] = 0
        assert (g.divergence(vertical) * g.dy[:, None]).sum(-2).abs().max() < 1e-13
    small = EllipticProjection3D(3, 3, 2)
    j = j[:1, :, :3, :3, :2].contiguous().requires_grad_()
    a = a[:1, :3, :3, :2].contiguous().requires_grad_()
    # Check both outputs against the complete numerical Jacobian, including
    # the variable face coefficients and the pressure gauge.
    assert torch.autograd.gradcheck(small.project, (j, a), atol=1e-7, rtol=1e-6)


@torch.no_grad()
def test_hemispherical_wave_and_wall_mass_flux():
    g = EllipticProjection3D(16, 16, 16, stretch=0.45)
    solver = ChannelOracle3D(g, dt=16e-6)
    bath = g.x.new_full((1, 1, 1, 1), 1.90)
    q = _spot(g, 0.00145, 4000)
    u = equilibrium(g, bath)
    times, centres = [], []
    for step in range(1, 26):
        drive = q * torch.exp(g.x.new_tensor(-0.5 * ((step - 0.5 - 4) / 2) ** 2))
        u, ledger = solver.step(u, drive, bath)
        bottom, top = walls(u, drive, bath, grid=g)
        for side in (bottom, top):
            p = properties(side.helium)
            assert (p.rho_n * side.vn[:, 1] + p.rho_s * side.vs[:, 1]).abs().max() < 1e-11
            assert side.vn[:, [0, 2]].count_nonzero() == 0
        assert (bottom.solid >= bottom.helium - 1e-14).all()
        assert (ledger.entropy >= 0).all()
        t = u[0, 6] - 1.90
        torch.testing.assert_close(t, t.transpose(0, 2), atol=1e-13, rtol=0)
        if step >= 13:
            axis = t[8, :, 8]
            w = (axis >= axis.max() / 2) * axis * g.dy
            centres.append((w * g.y).sum() / w.sum())
            times.append(step * solver.dt)
    t0 = g.x.new_tensor(times)
    dt = t0 - t0.mean()
    speed = (dt * torch.stack(centres)).sum() / dt.square().sum()
    assert abs(speed / properties(1.90).c2 - 1) < 0.12
    # The lateral crest expands to a similar radius along the heated wall.
    lateral = g.x[8:][t[8:, 0, 8].argmax()] - g.lx / 2
    assert lateral > 0.005 and abs(lateral - centres[-1]) < 2 * g.dx
    assert t[8:, 0, 8].max() > 1e-6


@torch.no_grad()
def test_he_i_dome_with_and_without_wall_closure():
    g = EllipticProjection3D(6, 6, 6, stretch=1.15)
    bath = g.x.new_full((1, 1, 1, 1), 2.08)
    q = _spot(g, 0.0031, 125000)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(76)
        model = He2Channel3DLWM(g, 24e-6)
        micro = MicroMacroClosure()
    peaks = []
    for closure in (None, micro):
        model.closure = closure
        u = equilibrium(g, bath, lines=1e10)
        for _ in range(100):
            u, log = model.step(u, q, bath, xi_w=1.0)
            assert (log.entropy >= 0).all()
            assert (u[:, 7] >= 0).all()
        t = u[0, 6]
        p = properties(t)
        assert torch.isfinite(u).all() and t.max() < 4.20
        assert t[3, 0, 3] > T_LAMBDA and p.f_s[3, 0, 3] == 0
        assert p.f_s[0, 0, 0] > 0 and (p.f_s[:, -1] > 0).all()
        assert u[0, 7, 3, 0, 3] == 0
        peaks.append(t.max())
    assert abs(peaks[1] - peaks[0]) > 1e-8


@torch.no_grad()
def test_codec_staggering_wall_bypass_and_parameter_match():
    f, g = EllipticProjection3D(12, 12, 12), EllipticProjection3D(6, 6, 6)
    codec = ChannelAutoencoder3D(f, g)
    bath = g.x.new_full((1, 1, 1, 1), 1.9)
    u = equilibrium(f, bath)
    q = _spot(f, 0.0013, 12000)
    u[:, 6, :, 0] += q * 1e-6
    u[:, 0] = (2 * torch.pi * (f.x + f.dx / 2) / f.lx).sin()[:, None, None]
    u[:, 5] = (2 * torch.pi * (f.z + f.dz / 2) / f.lz).cos()
    latent, decoded = codec(u, q, bath)
    assert torch.equal(decoded[:, 6, :, 0], u[:, 6, :, 0]) and torch.equal(latent.q, q)
    torch.testing.assert_close(decoded[:, [0, 5]], u[:, [0, 5]])
    torch.testing.assert_close(codec.down(codec.up(latent.z)), latent.z)
    assert codec.flux(q).min() >= 0
    torch.testing.assert_close(codec.flux(q).mean(), q.mean())
    model = He2Channel3DLWM(g)
    baseline = Unconstrained3DBaseline(g)
    assert sum(p.numel() for p in model.parameters()) == sum(
        p.numel() for p in baseline.parameters()
    )
    updated, _ = model.advance(codec.encode(equilibrium(f, bath), q, bath), q, bath, codec)
    assert updated.wall.max() > bath.max()


@torch.no_grad()
def test_100_steps_energy_entropy_mass():
    g = EllipticProjection3D(8, 8, 8, stretch=0.6)
    bath = g.x.new_full((1, 1, 1, 1), 1.9)
    model = He2Channel3DLWM(g, dt=18e-6)
    u = equilibrium(g, bath)
    q = _spot(g, 0.002, 18000)
    e0 = energy(g, u)
    work = 0.0
    for i in range(100):
        u, ledger = model.step(u, q * (i < 28), bath)
        work = work + ledger.net_heat
        assert (ledger.entropy >= 0).all()
        div = g.divergence(mass_flux(u))
        assert (integral(g, div.square()) / (g.lx * g.height * g.lz)).sqrt().max() < 1e-11
        assert (energy(g, u) - e0 - work).abs().max() < 1e-11


def test_multistep_25d_adjoint_vs_central_differences():
    g = EllipticProjection3D(6, 6, 6, stretch=0.45)
    bath = g.x.new_full((1, 1, 1, 1), 1.75)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(140)
        model = He2Channel3DLWM(g, dt=24e-6).requires_grad_(False)
        model.net.delta.weight.normal_(std=0.01)
    pulse = g.x.new_tensor([0.4, 0.8, 1, 1, 0.6, 0.2, 0, 0, 0, 0])
    seed = torch.linspace(10000, 14000, 25, dtype=g.dtype)[None]
    target = sensor_traces_3d(model, 1.4 * seed, bath, pulse)
    assert target.shape == (1, len(pulse), 16)
    assert heat_flux_map(g, seed).min() > 0

    def loss(x):
        pred = sensor_traces_3d(model, x, bath, pulse)
        return ((pred - target) * 1000).square().mean((1, 2))

    x = seed.clone().requires_grad_()
    (grad,) = torch.autograd.grad(loss(x).sum(), x)
    h = 0.2
    probes = h * torch.eye(25, dtype=g.dtype)
    plus, minus = loss(torch.cat((seed + probes, seed - probes))).chunk(2)
    fd = (plus - minus) / (2 * h)
    assert fd.abs().min() > 1e-12
    assert ((grad[0] - fd) / fd).abs().max() < 1e-4
