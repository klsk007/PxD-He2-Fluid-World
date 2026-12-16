"""Wall-resolved latent grid transfer and constrained three-phase dynamics."""

from typing import NamedTuple

import torch
from torch import Tensor, nn

from ..he2_wall_ht.autoencoder import WallAutoencoder, pack, unpack
from .baseline_3phase import LocalClosure
from .oracle_3phase_boiling import ThreePhaseOracle


class Latent(NamedTuple):
    state: Tensor
    wall: Tensor
    flux: Tensor


class ThreePhaseCodec(nn.Module):
    """Staggered Fourier-x / overlap-y codec with a fine-grid wall bypass."""

    def __init__(self, fine, coarse):
        super().__init__()
        self.fluid = WallAutoencoder(fine, coarse)
        # Map the extra two cell-centred fields with the temperature stencil.
        # They are dimensionless and need no log transform.
        for mapping in (self.fluid.down, self.fluid.up):
            for name in ("weights", "phase"):
                matrix = getattr(mapping, name)
                setattr(mapping, name, torch.cat((matrix, matrix[4:5], matrix[4:5])))

    @staticmethod
    def _map(mapping, u, bath):
        z = mapping(torch.cat((pack(u[..., :6, :, :], bath), u[..., 6:, :, :]), -3))
        return torch.cat((unpack(z[..., :6, :, :], bath), z[..., 6:, :, :].clamp(0, 1)), -3)

    def restrict(self, u, bath):
        return self._map(self.fluid.down, u, bath)

    def prolong(self, u, bath):
        return self._map(self.fluid.up, u, bath)

    def flux(self, q):
        return self.fluid.flux(q)

    def encode(self, u, q, bath):
        return Latent(self.restrict(u, bath), u[..., 4:, :, 0].clone(), q.clone())

    def decode(self, latent, bath):
        u = self.prolong(latent.state, bath)
        u[..., 4:, :, 0] = latent.wall
        return u


class He2ThreePhaseLWM(ThreePhaseOracle):
    """One macro-step with positive learned rates held fixed for both O flows."""

    def __init__(self, grid, dt=4e-6, *, width=24, **kwargs):
        super().__init__(grid, dt, **kwargs)
        self.net = LocalClosure(width).to(device=grid.device, dtype=grid.dtype)

    def step(self, u, q, col):
        fields = self.net(u, q, col)
        rates = (1 + 0.28 * fields[:, :5]).square().unbind(1)
        wave = 1 + 0.035 * fields[:, 5:7]
        transport = 1 + 0.08 * fields[:, 7:8]
        return self._step(u, q, col, rates, wave, transport)
