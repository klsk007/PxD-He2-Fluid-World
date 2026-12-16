"""He2-3D-Channel-LWM. Constrained O–S–O dynamics on the compressed grid."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn.functional import pad

from .baseline_3d import ChannelAutoencoder3D, ChannelNet3D, Latent3D, pack, unpack
from .oracle_3d_channel import ChannelOracle3D, _step, _top
from .oracle_hvbk_wall import Ledger
from .properties_cross_lambda import KAPPA, properties, thermal_energy

if TYPE_CHECKING:
    from .elliptic_scf_3d import EllipticProjection3D
    from .multiscale_closure import MicroMacroClosure


def _skew(grid, v, a):
    """Face-paired advection, skew in the cell-volume metric."""
    x, y, z = v.split(1, 1)
    fx = x * a.roll(-1, -3) - (x * a).roll(1, -3)
    fz = z * a.roll(-1, -1) - (z * a).roll(1, -1)
    up = pad(y[..., :-1, :] * a[..., 1:, :], (0, 0, 0, 1))
    down = pad((y * a)[..., :-1, :], (0, 0, 1, 0))
    return 0.5 * (fx / grid.dx + (up - down) / grid.dy[:, None] + fz / grid.dz)


class He2Channel3DLWM(ChannelOracle3D):
    """Advance SI fields on the latent mesh or use advance with a fine heater.

    The learned stencil supplies three paired wave multipliers, two transport
    coefficients and three positive relaxation rates. The reversible block
    projects mass flux. The dissipative half-steps exchange kinetic and thermal
    energy at fixed mass flux. The ledger includes heat through both walls.
    """

    def __init__(
        self,
        grid: EllipticProjection3D,
        dt=12e-6,
        mode="vinen",
        *,
        width=8,
        insulated=False,
        d_l=KAPPA,
        closure: MicroMacroClosure | None = None,
        xi_w: float | Tensor = 0.0,
        wall_fraction=0.5,
    ):
        super().__init__(
            grid,
            dt,
            mode,
            insulated=insulated,
            d_l=d_l,
            closure=closure,
            xi_w=xi_w,
            wall_fraction=wall_fraction,
        )
        self.net = ChannelNet3D(width).to(device=grid.device, dtype=grid.dtype)

    def _coefficients(self, u, q, bath):
        fields = self.net(u, q, bath)
        # Preserve the bath impedance and freeze all weights for both kicks.
        wave = 1 + 0.02 * _top(fields[:, :3], torch.zeros_like(fields[:, 1, :, -1:]))
        transport = 1 + 0.1 * fields[:, 3:5]
        rates = (1 + 0.2 * fields[:, 5:]).square().unbind(1)
        return wave, transport, rates

    def _rates(self, slip2, lines, p, rates):
        drag, growth, viscosity = rates
        if self.mode == "vinen":
            # Retain the calibrated Vinen/GM equilibrium.
            rate = (KAPPA / 3) * p.b * lines
            gm = p.rho * p.a_gm * slip2
            imbalance = (rate - gm) / (rate + gm + 1e-12)
            drag = 1 + (drag - 1) * imbalance.square()
        else:
            drag = 1.0
        grid = self.grid
        k2 = grid.dx**-2 + grid.dy[:, None] ** -2 + grid.dz**-2
        viscous = p.f_s * p.eta / p.rho_n * k2 * viscosity
        return drag, growth, viscous

    def _advection(self, vn, vs, transport):
        an = _skew(self.grid, transport[:, :1] * vn, vn)
        av = _skew(self.grid, transport[:, 1:] * vs, vs)
        return an, av

    def _dispersion(self, p, gate):
        # Correct the leading (k dx)^2/24 staggered dispersion, excluding
        # the Courant-number-squared part already restored by leapfrog.
        distance = self.grid.distance[:-1, None]
        cdt = self.dt * p.c2[:, :, :-1]
        coeff = (1 - (cdt / distance).square()).clamp_min(0) * distance / 24
        return coeff * gate[:, 1, :, :-1] * gate[:, 1, :, 1:]

    def _correct(self, field, coeff, bottom):
        """Paired face correction. Couple y faces symmetrically in their
        dual volumes while keeping the prescribed wall currents unchanged.
        """
        x, y, z = field.unbind(1)
        x = x + (2 * x - x.roll(1, -3) - x.roll(-1, -3)) / 24
        z = z + (2 * z - z.roll(1, -1) - z.roll(-1, -1)) / 24
        internal = y[:, :, :-1]
        jump = internal[:, :, 1:] - internal[:, :, :-1]
        edge = jump * coeff[:, :, :-1]
        lower = (internal[:, :, :1] - bottom) * coeff[:, :, :1]
        delta = torch.cat((lower, edge), -2) - pad(edge, (0, 0, 0, 1))
        y = y + pad(delta / self.grid.distance[:-1, None], (0, 0, 0, 1))
        return torch.stack((x, y, z), 1)

    @staticmethod
    def _invert(target, j, w, t, p):
        # Invert the caloric primitive locally at fixed updated j and w.
        # rho cp is its exact derivative. Retain the T dependence of kinetic
        # energy on the right hand side of each Newton correction.
        j2, w2 = j.square().sum(1), w.square().sum(1)
        for _ in range(3):
            kinetic = 0.5 * (j2 / p.rho + p.rho_s * p.fraction * w2)
            residual = target - kinetic - thermal_energy(t)
            t = (t + residual / (p.rho * p.cp)).to(t.dtype)
            p = properties(t)
        return t, p

    def step(self, u: Tensor, q: Tensor, bath: Tensor, *, xi_w=None) -> tuple[Tensor, Ledger]:
        return _step(self, u, q, bath, latent=True, xi_w=xi_w)

    def advance(self, latent: Latent3D, q, bath, codec: ChannelAutoencoder3D, *, xi_w=None):
        """Propagate the full-resolution wall trace without future fine data."""
        u = unpack(latent.z, bath)
        updated, ledger = self.step(u, codec.flux(q), bath, xi_w=xi_w)
        change = updated[:, 6, :, 0] - u[:, 6, :, 0]
        wall = latent.wall + codec.up.spectral(change, wall=True)
        return Latent3D(pack(updated, bath), wall, q), ledger
