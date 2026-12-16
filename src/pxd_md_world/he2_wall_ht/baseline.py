"""Residual convolutional ablation on the same staggered latent grid."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .autoencoder import pack, unpack


def _periodic_x(x: Tensor) -> Tensor:
    return torch.cat((x[..., -1:, :], x, x[..., :1, :]), dim=-2)


class WallConvNet(nn.Module):
    """Common convolutional backbone for both competing models.

    Input and output are SI fields (B,6,Gx,Gy). The network sees normalized
    velocities, ΔT, log-line density, the imposed heating on the bottom row,
    and bath temperature. The output is bounded in [-1, 1].
    """

    def __init__(self, width: int = 16):
        super().__init__()
        self.hidden = nn.Conv2d(8, width, 3, padding=(0, 1))
        self.delta = nn.Conv2d(width, 6, 3, padding=(0, 1))
        nn.init.zeros_(self.hidden.bias)
        nn.init.zeros_(self.delta.bias)
        scales = torch.tensor([0.1, 0.1, 0.1, 0.1, 0.002, 1.0])
        self.register_buffer("scales", scales.view(1, 6, 1, 1))

    def forward(self, u: Tensor, q: Tensor, bath: Tensor | float) -> Tensor:
        """Compute normalized outputs with q(B,Gx) in W/m² and bath(B,1,1) in K."""
        z = pack(u, bath) / self.scales
        drive = F.pad(q[..., None] / 2.0e4, (0, z.shape[-1] - 1))
        temp = torch.as_tensor(bath, dtype=u.dtype, device=u.device)
        context = ((temp - 1.9) / 0.1).expand_as(drive)
        x = torch.cat((z, drive[:, None], context[:, None]), dim=1)
        h = F.silu(self.hidden(_periodic_x(x)))
        return torch.tanh(self.delta(_periodic_x(h)))


class UnconstrainedHe2Baseline(WallConvNet):
    """Residual macro-step without projection, O–S–O splitting or entropy ledger."""

    def forward(self, u: Tensor, q: Tensor, bath: Tensor | float) -> Tensor:
        z = pack(u, bath) / self.scales
        dz = super().forward(u, q, bath)
        return unpack((0.98 * z + dz) * self.scales, bath)
