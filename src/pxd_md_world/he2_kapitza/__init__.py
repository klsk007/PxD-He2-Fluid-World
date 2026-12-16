"""Microscopic Cu/He II wall dynamics, learned flux and channel bridge."""

from .amm_theory import amm_conductance, amm_flux
from .macro_bridge import invert_wall_temperature, simulate_pulse
from .model_kapitza import KapitzaInterfaceLWM, UnconstrainedKapitzaBaseline
from .oracle_kapitza_interface import (
    CU_DEPTH_K,
    FLUX_SI,
    InterfaceBath,
    InterfaceState,
    KapitzaInterfaceOracle,
)

__all__ = [
    "CU_DEPTH_K",
    "FLUX_SI",
    "InterfaceBath",
    "InterfaceState",
    "KapitzaInterfaceLWM",
    "KapitzaInterfaceOracle",
    "UnconstrainedKapitzaBaseline",
    "amm_conductance",
    "amm_flux",
    "invert_wall_temperature",
    "simulate_pulse",
]
