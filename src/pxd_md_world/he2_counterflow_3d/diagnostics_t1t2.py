"""Periodic counterflow diagnostics in healing-length and sound-speed units.

The final three dimensions are x, y, z. Vector fields have the component
axis immediately before these dimensions. Leading dimensions are independent
samples. L is the physical side length of the cube, not the grid spacing.
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch
from torch import Tensor

_XYZ = (-3, -2, -1)


def _size(field: Tensor, L: float) -> int:
    n = field.shape[-1]
    if field.shape[-3:] != (n, n, n) or n < 2 or not 0 < L < math.inf:
        raise ValueError("Expected a periodic cubic field and a finite positive box length")
    return n


@lru_cache(maxsize=16)
@torch.inference_mode(False)  # Cached constants may later be used in a training loss.
def _modes(n, dtype, device, real):
    m = torch.fft.fftfreq(n, d=1 / n, dtype=dtype, device=device)
    if real and n % 2 == 0:
        # The Nyquist cosine of a real field has zero derivative at the nodes.
        m[n // 2] = 0
    return torch.stack(torch.meshgrid(m, m, m, indexing="ij"))


def _gradient(psi: Tensor, L: float, *, real_channels=False) -> Tensor:
    modes = _modes(_size(psi, L), psi.real.dtype, psi.device, real_channels)
    phat = torch.fft.fftn(psi.contiguous(), dim=_XYZ)
    return torch.fft.ifftn(phat.unsqueeze(-4) * (2j * math.pi / L) * modes, dim=_XYZ)


def current(psi: Tensor, L: float) -> Tensor:
    """Superfluid particle current Im(ψ* ∇ψ) using the complex Fourier grid."""
    return (psi.conj().unsqueeze(-4) * _gradient(psi, L)).imag


def pseudo_vorticity(psi: Tensor, L: float) -> Tensor:
    """Smooth, gauge-invariant ∇Re(ψ) × ∇Im(ψ), including at vortex cores."""
    # Differentiate both real channels on their Hermitian grids. A pure
    # Nyquist cosine must not create an imaginary derivative of a real field.
    grad = _gradient(psi, L, real_channels=True)
    return torch.linalg.cross(grad.real, grad.imag, dim=-4)


def _velocity_modes(v: Tensor, L: float) -> tuple[Tensor, Tensor]:
    modes = _modes(_size(v, L), v.dtype, v.device, True)
    # Subtract a constant before the transform to give uniform baths exactly
    # zero curl even on grids with FFT roundoff outside the zero mode.
    vhat = torch.fft.fftn(v - v[..., :1, :1, :1], dim=_XYZ)
    return modes, vhat * (2j * math.pi / L)


def curl(v: Tensor, L: float) -> Tensor:
    """Normal-fluid vorticity from the real spectral derivative."""
    k, iv = _velocity_modes(v, L)
    rot = torch.linalg.cross(k.to(iv.dtype).expand_as(iv), iv, dim=-4)
    return torch.fft.ifftn(rot, dim=_XYZ).real


def divergence(v: Tensor, L: float) -> Tensor:
    """Scalar field ∇·v on the periodic grid."""
    k, iv = _velocity_modes(v, L)
    return torch.fft.ifftn((k * iv).sum(-4), dim=_XYZ).real


def vortex_line_density(psi: Tensor, L: float) -> Tensor:
    """Unsigned line length per volume on the dual cubic lattice.

    Every periodic xy, yz and zx face contributes dx per winding quantum.
    This exactly counts lattice links. It estimates the sum of projected
    lengths, which for an oblique or curved line exceeds its Euclidean length.
    The phase is ambiguous for a zero exactly on a grid point.
    """
    n = _size(psi, L)
    edges = {a: torch.angle(psi.conj() * psi.roll(-1, a)) for a in _XYZ}
    count = 0
    for a, b in ((-3, -2), (-2, -1), (-1, -3)):
        loop = edges[a] + edges[b].roll(-1, a) - edges[a].roll(-1, b) - edges[b]
        count = count + (loop / (2 * math.pi)).round().abs().sum(_XYZ)
    return count * ((L / n) / L**3)


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum(-4).mean(_XYZ)


def _ratio(num: Tensor, den: Tensor) -> Tensor:
    # Undefined ratios (e.g. locking with a static bath) are reported as 0.
    return torch.where(den > 0, num / den.clamp_min(torch.finfo(den.dtype).tiny), 0.0)


def enstrophy(v: Tensor, L: float) -> Tensor:
    """One half the volume mean of |curl v|²."""
    w = curl(v, L)
    return 0.5 * _dot(w, w)


def _alignment(ws: Tensor, wn: Tensor) -> Tensor:
    return _ratio(_dot(ws, wn), (_dot(ws, ws) * _dot(wn, wn)).sqrt())


def locking(psi: Tensor, v: Tensor, L: float) -> Tensor:
    """Signed, normalized spatial correlation of the two vorticities."""
    return _alignment(pseudo_vorticity(psi, L), curl(v, L))


def _fluctuation(v: Tensor) -> Tensor:
    centered = v - v[..., :1, :1, :1]
    return centered - centered.mean(_XYZ, keepdim=True)


@lru_cache(maxsize=16)
@torch.inference_mode(False)
def _shells(n, dtype, device):
    modes = _modes(n, dtype, device, False)
    bins = modes.square().sum(0).sqrt().round().long().flatten()
    radii = torch.arange(round(math.sqrt(3) * (n // 2)) + 1, dtype=dtype, device=device)
    return bins, radii


def spectrum(v: Tensor, L: float) -> tuple[Tensor, Tensor]:
    """Angular wavenumbers and energy summed in shells of width 2π/L.

    Includes the zero mode, Nyquist planes and corner shells. The sum over
    all shells equals ½⟨|v|²⟩, including any spatially uniform component.
    """
    bins, radii = _shells(_size(v, L), v.real.dtype, v.device)
    coeff = torch.fft.fftn(v.contiguous(), dim=_XYZ, norm="forward")
    power = 0.5 * coeff.abs().square().sum(-4).flatten(-3)
    energy = power.new_zeros((*power.shape[:-1], radii.numel()))
    energy.scatter_add_(-1, bins.expand_as(power), power)
    return radii * (2 * math.pi / L), energy


def spectra(psi: Tensor, v: Tensor, L: float) -> tuple[Tensor, Tensor, Tensor]:
    """Fluctuation spectra of √ρ(v_s − ⟨j⟩/⟨ρ⟩) and v_n − ⟨v_n⟩.

    The mass-weighted superfluid mean removes the bulk drift before
    density weighting. Exactly empty sites carry no kinetic energy.
    """
    j = current(psi, L)
    amp = psi.abs().unsqueeze(-4)
    bulk = _ratio(j.mean(_XYZ, keepdim=True), amp.square().mean(_XYZ, keepdim=True))
    k, es = spectrum(_ratio(j, amp) - amp * bulk, L)
    _, en = spectrum(_fluctuation(v), L)
    return k, es, en


def diagnostics(psi: Tensor, v: Tensor, L: float) -> dict[str, Tensor]:
    """Scalar observables per sample, with no reductions over the batch.

    The isotropic Taylor scale is √(5 E_n / Ω_n). Intensity is the RMS
    fluctuation per component divided by the speed of the mean flow.
    A zero denominator returns zero by convention for both quantities.
    Mean speeds below roundoff relative to the fluctuations count as zero.
    """
    u = _fluctuation(v)
    en = 0.5 * _dot(u, u)
    wn = curl(v, L)
    omega = 0.5 * _dot(wn, wn)
    rms = (2 * en / 3).sqrt()
    speed = v.mean(_XYZ).norm(dim=-1)
    speed = torch.where(speed > torch.finfo(v.dtype).eps * rms, speed, 0.0)
    return {
        "Ls": vortex_line_density(psi, L),
        "En": en,
        "Omega": omega,
        "lock": _alignment(pseudo_vorticity(psi, L), wn),
        "taylor": _ratio(5 * en, omega).sqrt(),
        "intensity": _ratio(rms, speed),
    }
