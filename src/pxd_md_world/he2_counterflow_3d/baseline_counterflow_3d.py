"""Matched-size residual CNN for the periodic counterflow ablation."""

from __future__ import annotations

import torch
from torch import nn


class UnconstrainedCounterflow3DBaseline(nn.Module):
    """Predict all five field increments directly, with 785 trainable parameters.

    Temperature (K) and imposed relative velocity are spatially uniform input
    features. No constraint is applied to the predicted fields or their means.
    """

    def __init__(self, dt=0.1, temperature=1.85):
        super().__init__()
        self.dt = dt
        self.temperature = temperature
        self.hidden = nn.Conv3d(7, 4, 3, padding=1, padding_mode="circular", dtype=torch.float64)
        self.delta = nn.Conv3d(4, 5, 1, dtype=torch.float64)
        nn.init.normal_(self.delta.weight, std=0.01)
        nn.init.zeros_(self.delta.bias)

    def forward(self, psi, v, drive=None, temperature=None):
        """Step one cube or a batch, with scalar or per-sample controls."""
        spatial = psi.shape[-3:]
        z = psi.reshape(-1, *spatial)

        def channel(value, center=0.0):
            if isinstance(value, torch.Tensor):
                return (value.to(v) - center).reshape(-1, 1, 1, 1).expand_as(z)
            return v.new_full(z.shape, value - center)

        temp = self.temperature if temperature is None else temperature
        speed = 0.0 if drive is None else drive
        controls = torch.stack((channel(temp, 1.85), channel(speed)), dim=1)
        x = torch.cat((z.real[:, None], z.imag[:, None], v.reshape(-1, 3, *spatial), controls), 1)
        update = self.dt * self.delta(self.hidden(x).tanh())
        dz = torch.complex(update[:, 0], update[:, 1]).reshape_as(psi)
        return psi + dz, v + update[:, 2:].reshape_as(v)
