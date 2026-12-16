"""Same local receptive field and parameter budget for both learned models."""

import torch
from torch import nn
from torch.nn.functional import pad


class LocalClosure(nn.Module):
    """Shared pointwise MLP with nearest-neighbour thermal and phase inputs."""

    def __init__(self, width):
        super().__init__()
        self.hidden = nn.Linear(14, width)
        self.output = nn.Linear(width, 8)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, u, q, col):
        t, lines, phi, contact = u[:, 4:].unbind(1)
        drive = pad(q[..., None] / 5e5, (0, t.size(-1) - 1))
        delta = t - col.bath

        def lap(a):
            return (
                a.roll(-1, -2)
                + a.roll(1, -2)
                - 2 * a
                + pad(a.diff(dim=-1), (0, 1))
                - pad(a.diff(dim=-1), (1, 0))
            )

        features = torch.stack(
            (
                *u[:, :4].unbind(1),
                delta,
                torch.asinh(lines / 1e9),
                1 - phi,
                contact,
                drive,
                t - col.tsat,
                lap(delta),
                lap(phi),
                pad(drive[..., :-1], (1, 0)),
                (col.tsat - col.bath).expand_as(t),
            ),
            -1,
        )
        return self.output(self.hidden(features).tanh()).tanh().movedim(-1, 1)


class Unconstrained3PhaseBaseline(nn.Module):
    """Direct residual prediction in SI coordinates without physical constraints."""

    def __init__(self, grid, dt=4e-6, *, width=24):
        super().__init__()
        self.grid, self.dt = grid, dt
        self.net = LocalClosure(width).to(device=grid.device, dtype=grid.dtype)
        self.register_buffer(
            "scale", grid.x.new_tensor([1.0, 1.0, 1.0, 1.0, 0.35, 1e9, 0.12, 1.0]).view(1, 8, 1, 1)
        )

    def forward(self, u, q, col):
        # Use the same damped residual skip as the wall-heat baseline.
        # No projection or limiter is applied, even at pure phase endpoints.
        zero = torch.zeros_like(col.bath)
        rest = torch.stack((zero, zero, zero, zero, col.bath, zero + 1e8, zero + 1, zero), 1)
        return u + 0.02 * (rest - u) + self.scale * self.net(u, q, col)
