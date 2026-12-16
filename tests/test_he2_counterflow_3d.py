"""FP64 counterflow checks independent of any trained weights or cluster outputs."""

import math

import pytest
import torch

from pxd_md_world.he2_counterflow_3d import (
    Counterflow3DOracle,
    TwoWayCounterflow3DLWM,
    UnconstrainedCounterflow3DBaseline,
    curl,
    divergence,
    enstrophy,
    locking,
    pseudo_vorticity,
    spectrum,
    vortex_line_density,
    vortex_ring,
)
from pxd_md_world.he2_counterflow_3d.diagnostics_t1t2 import diagnostics, spectra

N, BOX = 16, 16.0
XYZ = (-3, -2, -1)


@pytest.fixture(autouse=True)
def seeded_cpu():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(3201)
        yield


def _check_decay(step, psi, v, steps):
    particles = psi.abs().square().mean(XYZ)
    momentum = step.momentum(psi, v)
    assert momentum.abs().max() > 1e-6
    assert (step.dissipation(psi, v) > 0).all()
    for _ in range(steps):
        psi, v = step(psi, v)
        assert psi.dtype == torch.complex128 and v.dtype == torch.float64
        assert (psi.abs().square().mean(XYZ) / particles - 1).abs().max() < 1e-12
        assert divergence(v, BOX).abs().max() < 1e-12
        assert (step.momentum(psi, v) - momentum).abs().max() < 1e-11
        assert (step.dissipation(psi, v) >= 0).all()
    return psi, v


@torch.no_grad()
def test_oracle_undriven_exchange_and_static_control():
    two = Counterflow3DOracle(n=N, L=BOX, dt=0.02)
    one = Counterflow3DOracle(n=N, L=BOX, dt=0.02, two_way=False)
    psi = vortex_ring(N, BOX, radius=3.2)
    v = torch.zeros(3, N, N, N, dtype=torch.float64)
    assert vortex_line_density(psi, BOX) > 0
    assert enstrophy(v, BOX) == locking(psi, v, BOX) == 0
    coupled, normal = _check_decay(two, psi, v, 16)
    assert enstrophy(normal, BOX) > 0
    assert 0 < locking(coupled, normal, BOX) <= 1
    assert normal.mean(XYZ).abs().max() > 1e-10
    static, bath = psi, v
    for _ in range(16):
        static, bath = one(static, bath)
        assert torch.equal(bath, v)
    assert enstrophy(bath, BOX) == locking(static, bath, BOX) == 0
    assert (static - coupled).abs().max() > 1e-10


@torch.no_grad()
def test_equivariant_codec_and_100_undriven_macro_steps():
    model = TwoWayCounterflow3DLWM(n=N, L=BOX, dt=0.1)
    # Exercise the learned branch even if its output layer starts at zero.
    for p in model.parameters():
        p.add_(0.002 * torch.randn_like(p))
    psi = vortex_ring(48, BOX, radius=3.2, axis=1)
    v = 0.05 * torch.randn(3, 48, 48, 48, dtype=torch.float64)
    phase = complex(math.cos(1.23), math.sin(1.23))
    z, u = model.encode(torch.stack((psi, phase * psi)), torch.stack((v, v)))
    assert z.shape == (2, N, N, N) and u.shape == (2, 3, N, N, N)
    assert (z[1] - phase * z[0]).abs().max() < 1e-12
    assert (z.abs().square().mean(XYZ) - psi.abs().square().mean()).abs().max() < 1e-12
    assert divergence(u, BOX).abs().max() < 1e-12
    assert u.std() > 0
    decoded, normal = model.decode(z, u, 48)
    assert decoded.shape[1:] == psi.shape and normal.shape[1:] == v.shape
    assert (decoded[1] - phase * decoded[0]).abs().max() < 1e-12
    assert divergence(normal, BOX).abs().max() < 1e-12
    evolved, velocity = _check_decay(model, z, u, 100)
    assert (evolved[1] - phase * evolved[0]).abs().max() < 1e-12
    assert (velocity[1] - velocity[0]).abs().max() < 1e-12


@torch.no_grad()
def test_projection_and_uniform_counterflow_forcing():
    oracle = Counterflow3DOracle(n=N, L=BOX)
    v = 0.02 * torch.randn(2, 3, N, N, N, dtype=torch.float64)
    u = oracle.project(v)
    assert divergence(u, BOX).abs().max() < 1e-12
    assert (u.mean(XYZ) - v.mean(XYZ)).abs().max() < 1e-12
    assert (oracle.project(u) - u).abs().max() < 1e-12
    psi = torch.stack([vortex_ring(N, BOX, axis=i) for i in (1, 2)])
    for _ in range(3):
        psi, u = oracle(psi, u, drive=0.65)
        difference = u.mean(XYZ) - oracle.mean_superflow(psi)
        assert (difference - v.new_tensor([0.65, 0, 0])).abs().max() < 1e-12
        assert divergence(u, BOX).abs().max() < 1e-12
    # A uniform condensate and bath must remain free of nonzero Fourier modes.
    _, u = oracle(torch.ones_like(psi), torch.zeros_like(v), drive=0.65)
    assert (u - u.mean(XYZ, keepdim=True)).abs().max() < 1e-12


def test_matched_parameter_count_and_batched_autograd():
    model = TwoWayCounterflow3DLWM(n=N, L=BOX, dt=0.1)
    baseline = UnconstrainedCounterflow3DBaseline(dt=0.1)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == sum(
        p.numel() for p in baseline.parameters() if p.requires_grad
    )
    psi = torch.stack([vortex_ring(N, BOX, axis=i) for i in (0, 2)])
    v = model.project(0.02 * torch.randn(2, 3, N, N, N, dtype=torch.float64))
    for step in (model, baseline):
        z, u = step(psi, v, drive=0.65)
        assert z.shape == psi.shape and u.shape == v.shape
        loss = (z - psi).abs().square().mean() + (u - v).square().mean()
        loss.backward()
        gradients = [p.grad for p in step.parameters() if p.requires_grad]
        assert all(g is not None and torch.isfinite(g).all() for g in gradients)
        assert sum(g.abs().sum() for g in gradients) > 0


def test_analytic_ring_plaquettes_all_orientations():
    dx = 1.5
    r = 3 * dx
    axis = dx * (torch.arange(N, dtype=torch.float64) - (N - 1) / 2)
    x, y, z = torch.meshgrid(axis, axis, axis, indexing="ij")
    # Single zero circle z=0, x²+y²=r², clear of all nodes and periodic seams.
    psi = x.square() + y.square() + z.square() - r**2 + 2j * r * z
    rings = torch.stack([psi.movedim(2, i).roll(6, (i + 1) % 3) for i in range(3)])
    length = vortex_line_density(rings, N * dx) * (N * dx) ** 3
    # Six grid rows x two crossings x two transverse directions. The face
    # count measures ∮(|dx|+|dy|) = 8r, with π/4 conversion for this circle.
    assert (length - 24 * dx).abs().max() < 1e-12
    assert (length * (math.pi / 4) - 2 * math.pi * r).abs().max() < 1e-12


def test_angular_wavenumber_parseval_and_vorticity_orientation():
    v = torch.randn(2, 3, N, N, N, dtype=torch.float64) + 0.4
    k, energy = spectrum(v, BOX)
    assert (energy.sum(-1) - 0.5 * v.square().sum(1).mean(XYZ)).abs().max() < 1e-12
    assert (energy[:, 0] - 0.5 * v.mean(XYZ).square().sum(1)).abs().max() < 1e-12
    q = 2 * math.pi * 2 / BOX
    axis = q * torch.arange(N, dtype=torch.float64) * BOX / N
    x, y, _ = torch.meshgrid(axis, axis, axis, indexing="ij")
    shear = torch.zeros_like(v[0])
    shear[1] = x.sin()
    k, energy = spectrum(shear, BOX)
    assert abs(k[2] - q) < 1e-12 and abs(energy[2] - 0.25) < 1e-12
    assert abs(enstrophy(shear, BOX) - 0.25 * q**2) < 1e-12
    assert (curl(shear, BOX)[2] - q * x.cos()).abs().max() < 1e-12
    psi = 2 + x.sin() + 1j * y.sin()
    expected = q**2 * x.cos() * y.cos()
    assert (pseudo_vorticity(psi, BOX)[2] - expected).abs().max() < 1e-12

    # A solenoidal cell with curl parallel to pseudo-vorticity, plus bulk flow.
    shear[0] = 1 - q * x.cos() * y.sin()
    shear[1] = q * x.sin() * y.cos()
    d = diagnostics(psi, shear, BOX)
    assert abs(d["lock"] - 1) < 1e-12 and abs(locking(psi, -shear, BOX) + 1) < 1e-12
    assert abs(d["taylor"] - math.sqrt(5 / 2) / q) < 1e-12
    assert abs(d["intensity"] - q / math.sqrt(6)) < 1e-12
    _, es, en = spectra(psi, shear, BOX)
    current_sq = q**2 * ((psi.imag * x.cos()).square() + (psi.real * y.cos()).square())
    assert abs(es.sum() - 0.5 * (current_sq / psi.abs().square()).mean()) < 1e-12
    assert abs(en.sum() - q**2 / 4) < 1e-12


@torch.no_grad()
def test_local_reaction_measured_current_and_energy():
    # Check an individual O step, before any global S-step alias correction.
    from pxd_md_world.he2_counterflow_3d import current, normal_fraction

    assert [normal_fraction(t) for t in (1.6, 1.85, 2.0)] == pytest.approx([0.162, 0.364, 0.553])
    psi = vortex_ring(N, BOX)
    for op in (Counterflow3DOracle(), TwoWayCounterflow3DLWM()):
        v = op.project(0.04 * torch.randn((3, N, N, N), dtype=torch.float64))
        z, u, _, _ = op._exchange(psi, v, psi.abs().square().mean())
        delta = current(z, BOX) - current(psi, BOX)
        assert delta.abs().max() > 1e-6
        assert (u - v + (op.rho_s / op.rho_n) * op.project(delta)).abs().max() < 1e-12

        def energy(field, normal):
            k2 = op.k2 * torch.fft.fftn(field, norm="ortho").abs().square()
            return (
                op.rho_s * (k2 + (field.abs().square() - 1).square()).mean()
                + op.rho_n * normal.square().sum(0).mean()
            )

        assert energy(z, u) < energy(psi, v)


def test_real_nyquist_pseudo_vorticity_and_viscous_shear():
    axis = torch.arange(N, dtype=torch.float64)
    x, y, _ = torch.meshgrid(axis, axis, axis, indexing="ij")
    q = 2 * math.pi / BOX
    real_field = 2 + (q * x).sin() + (math.pi * y).cos()
    assert pseudo_vorticity(real_field.to(torch.complex128), BOX).abs().max() < 1e-12
    oracle = Counterflow3DOracle(gamma0=0.0)
    v = torch.zeros((3, N, N, N), dtype=torch.float64)
    v[1] = (q * x).sin()
    _, u = oracle(torch.ones_like(real_field, dtype=torch.complex128), v)
    half = oracle.nu * q**2 * oracle.dt / 2
    assert (u - v * ((1 - half) / (1 + half))).abs().max() < 1e-12
