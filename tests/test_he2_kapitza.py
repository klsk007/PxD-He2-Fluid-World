"""Deterministic CPU checks for the atomic wall, thermal law and He II bridge."""

import pytest
import torch

from pxd_md_world.he2_kapitza import (
    CU_DEPTH_K,
    FLUX_SI,
    InterfaceState,
    KapitzaInterfaceLWM,
    KapitzaInterfaceOracle,
    UnconstrainedKapitzaBaseline,
    amm_conductance,
    amm_flux,
    invert_wall_temperature,
    simulate_pulse,
)
from pxd_md_world.he2_kapitza.oracle_kapitza_interface import InterfaceBath
from pxd_md_world.he2_wall_ht import He2WallLWM, WallGrid, equilibrium
from pxd_md_world.superfluid import HBAR_EV_FS
from pxd_md_world.units import EV_PER_AMU_A2_TO_A_PER_FS2, KB_EV_PER_K

F64 = torch.float64


@pytest.fixture
def interface():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(73)
        yield KapitzaInterfaceLWM().double()


@pytest.fixture(scope="module")
def rough_slab():
    sim = KapitzaInterfaceOracle((24, 64), epsilon_ads=CU_DEPTH_K, sigma_rough=0.35)
    psi = sim.relax_ground_state(steps=600)
    u, v = sim.sample_wall(1.9, generator=torch.Generator().manual_seed(312))
    return sim, InterfaceState(psi, u, v)


def test_amm_acoustic_reference_and_finite_temperature_jump():
    tw = torch.tensor([1.4, 1.9, 2.05], dtype=F64, requires_grad=True)
    for material, coefficient in (("Cu", 20.23953414), ("Nb", 26.72228886)):
        assert amm_conductance(1.0, material) == pytest.approx(coefficient)
        q = amm_flux(tw, 1.9, material)
        assert q[0] < 0 and q[1] == 0 and q[2] > 0
        torch.testing.assert_close(q, -amm_flux(1.9, tw, material))
        (slope,) = torch.autograd.grad(q.sum(), tw)
        torch.testing.assert_close(slope, amm_conductance(tw, material), rtol=1e-13, atol=0)


def test_roughness_force_gradient_and_signed_kick_work(rough_slab):
    sim, (psi, u, v) = rough_slab
    kx = 2 * torch.pi * torch.fft.fftfreq(len(u), d=sim.dx).abs()
    assert sim.rough.square().mean().sqrt().item() == pytest.approx(0.35)
    outside = (kx < 1.5) | (kx > 2.2)
    assert torch.fft.fft(sim.rough)[outside].abs().max() < 1e-12

    pos = u.clone().requires_grad_()
    potential, _ = sim.potential(pos)
    coupling = (potential * psi.abs().square()).sum() * sim.dx**2
    (gradient,) = torch.autograd.grad(coupling, pos)
    torch.testing.assert_close(sim.force(psi, u), -gradient, rtol=1e-11, atol=1e-15)

    # Set the mid-kick displacement to zero. The springs then do no work
    # and the entire change in wall kinetic energy is the signed fluid work.
    dt = 0.5
    end, q_into_wall = sim.step(InterfaceState(psi, -0.5 * dt * v, v), dt)
    work = 0.5 * sim.mass / EV_PER_AMU_A2_TO_A_PER_FS2 * (end.v.square() - v.square()).sum()
    assert FLUX_SI == pytest.approx(1.602176634e16, rel=1e-15)
    assert sim.area == pytest.approx(len(u) * sim.dx * 6.0)
    assert work.abs() > 0
    torch.testing.assert_close(q_into_wall, work * FLUX_SI / (dt * sim.area), rtol=1e-9, atol=0)


def test_coupled_nve_energy_and_condensate_norm(rough_slab):
    sim, state = rough_slab
    assert state.psi.dtype == torch.complex128
    energies, norms, powers = [sim.energy(state)], [sim.norm(state.psi)], []
    for _ in range(256):
        state, q = sim.step(state, dt_fs=0.5)
        energies.append(sim.energy(state))
        norms.append(sim.norm(state.psi))
        powers.append(q)
    power = torch.stack(powers)
    assert power.min() < 0 < power.max()
    for series, tolerance in ((energies, 1e-4), (norms, 1e-12)):
        values = torch.stack(series)
        assert (values.max() - values.min()) / values[0].abs() < tolerance


def test_langevin_and_local_spgpe_switches(rough_slab):
    sim, state = rough_slab
    off = InterfaceBath(sim, 1.8, gamma0=0, drag_per_fs=0)
    unchanged = off.step(state, 0.5, wall_temperature_k=2.0)
    torch.testing.assert_close(unchanged, state, atol=0, rtol=0)
    bath = InterfaceBath(sim, 1.8)
    updated = bath.step(
        state, 0.5, wall_temperature_k=2.0, generator=torch.Generator().manual_seed(9)
    )
    near = sim.y < sim.height / 2
    assert torch.equal(updated.psi[:, near], state.psi[:, near])
    assert not torch.equal(updated.psi[:, ~near], state.psi[:, ~near])
    assert not torch.equal(updated.v, state.v)
    assert torch.equal(updated.u, state.u)


def test_spectrum_separates_frequency_from_wave_number():
    sim = KapitzaInterfaceOracle((52, 96))
    # Four cycles at the roton gap in the time window, eight wavelengths in x.
    n = 32
    sample_fs = 4 * 2 * torch.pi * HBAR_EV_FS / (n * 8.65 * KB_EV_PER_K)
    phase = 2 * torch.pi * torch.arange(n, dtype=F64)[:, None, None] / n
    x = 2 * torch.pi * sim.x[None, :, None] / (len(sim.x) * sim.dx)

    def analyze(mode, cycles):
        signal = (mode * x - cycles * phase).cos().expand(-1, -1, len(sim.y))
        return sim.spectrum(signal, sample_fs)

    gap = analyze(8, 4)
    assert abs(gap["k_inv_A"][gap["spectrum"].argmax()] - 1.93) < 0.1
    assert abs(gap["energy_k"][gap["s_kw"].sum(1).argmax()] - 8.65) < 1e-12
    assert gap["roton_fraction"] > 0.95
    assert gap["roton_on_branch_fraction"] > 0.5
    detuned = analyze(8, 12)
    assert detuned["roton_fraction"] > 0.95
    assert detuned["roton_on_branch_fraction"] < 0.05
    assert analyze(2, 4)["phonon_fraction"] > 0.95


def test_imaginary_time_layer_forms_only_with_adsorption():
    bare = KapitzaInterfaceOracle((24, 96))
    ads = KapitzaInterfaceOracle((24, 96), epsilon_ads=CU_DEPTH_K)
    initial = ads.profile(ads.relax_ground_state(steps=0))
    torch.testing.assert_close(initial, torch.ones_like(initial))
    flat = bare.profile(bare.relax_ground_state(steps=600))
    layered = ads.profile(ads.relax_ground_state(steps=600))
    assert flat.max() <= 1.15
    assert layered.max() > 1.5
    assert 2 < ads.y[layered.argmax()] < 5
    for profile in (flat, layered):
        assert 0.95 < profile[len(profile) // 2] < 1.05


def test_equilibrium_clausius_monotonicity_and_inverse(interface):
    x = torch.rand(4, 200, dtype=F64)
    tw = (0.8 + 2.5 * x[0]).requires_grad_()
    bath, eps, rough = 1.4 + 0.65 * x[1], CU_DEPTH_K * x[2], 0.5 * x[3]
    assert interface(bath, bath, eps, rough).abs().max() < 1e-14
    q = interface(tw, bath, eps, rough)
    assert q.min() < 0 < q.max()
    assert ((tw - bath) * q >= 0).all()
    torch.testing.assert_close(q, -interface(bath, tw, eps, rough), rtol=1e-14, atol=0)
    (slope,) = torch.autograd.grad(q.sum(), tw)
    assert (slope > 0).all()
    torch.testing.assert_close(slope, interface.conductance(tw, tw, eps, rough), rtol=1e-12, atol=0)
    requested = q.detach().requires_grad_()
    recovered = invert_wall_temperature(interface, requested, bath, eps, rough)
    assert (tw - recovered).abs().max() < 1e-12
    (inverse_slope,) = torch.autograd.grad(recovered.sum(), requested)
    torch.testing.assert_close(inverse_slope, slope.reciprocal(), rtol=1e-12, atol=0)
    with pytest.raises(ValueError):
        invert_wall_temperature(interface, interface(0.0, 1.9) - 1.0, 1.9)


def test_channel_decomposition_and_matched_baseline(interface):
    baseline = UnconstrainedKapitzaBaseline()
    assert sum(p.numel() for p in interface.parameters()) == sum(
        p.numel() for p in baseline.parameters()
    )
    eps = torch.tensor([0.0, CU_DEPTH_K, CU_DEPTH_K], dtype=F64)
    rough = torch.tensor([0.0, 0.0, 0.35], dtype=F64)
    args = (2.0, 1.8, eps, rough)
    channels = interface.channels(*args)
    assert torch.equal(channels > 0, torch.ones(3, 3, dtype=torch.bool).tril())
    torch.testing.assert_close(channels[:, 0], channels[0, 0].expand(3))
    torch.testing.assert_close(channels[1, 1], channels[2, 1])
    torch.testing.assert_close(interface(*args), 0.2 * channels.sum(-1))
    torch.testing.assert_close(interface.fractions(*args).sum(-1), torch.ones_like(eps))
    assert baseline(*args).shape == eps.shape


@torch.no_grad()
def test_macro_pulse_uses_he2_wall_and_recovers_imposed_flux(interface):
    grid = WallGrid(8, 8)
    solver = He2WallLWM(grid, dt=8e-6).eval()
    eps = torch.tensor([0.0, CU_DEPTH_K, CU_DEPTH_K], dtype=F64)
    rough = torch.tensor([0.0, 0.0, 0.35], dtype=F64)
    data = simulate_pulse(interface, eps, rough, solver=solver, steps=8)
    tw, the, q = data["t_wall_k"], data["t_he_k"], data["q_w_m2"]
    assert tw.shape == the.shape == (3, 9)
    assert q.max().item() == pytest.approx(1e4)
    assert data["time_s"][-1].item() == pytest.approx(8 * solver.dt)
    bath = grid.x.new_full((1, 1, 1), 1.90)
    start = equilibrium(grid, bath, lines=1e8)
    first, _ = solver.step(start, q[1].expand(1, grid.nx), bath)
    torch.testing.assert_close(the[:, 1], first[0, 4, :, 0].mean().expand(3))
    assert (the[:, 1] > 1.90).all()
    assert torch.equal(tw[:, q == 0], the[:, q == 0])
    recovered = interface(tw, the, eps[:, None], rough[:, None])
    torch.testing.assert_close(recovered, q.expand_as(tw), atol=1e-10, rtol=1e-13)
    torch.testing.assert_close(amm_flux(data["t_amm_k"], the[0]), q, atol=1e-10, rtol=1e-13)
