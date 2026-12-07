"""Self-contained foundation: units, data contracts, provenance, numerics.

Kept inside this package so the project has no external simulator dependency.
"""

from .contracts import Meta, PlasmaState, PulseRecord, SpectralSource
from .engine import SolveEngine, TimeEngine
from .numerics import check, observed_order, rel_l2
from .provenance import Run, config_hash, load_h5, save_h5
from .units import EUV_WAVELENGTH, EV_K, KB, SIGMA_SB, photon_energy, to_si

__all__ = [
    "Meta",
    "PlasmaState",
    "PulseRecord",
    "SpectralSource",
    "SolveEngine",
    "TimeEngine",
    "check",
    "observed_order",
    "rel_l2",
    "Run",
    "config_hash",
    "load_h5",
    "save_h5",
    "EUV_WAVELENGTH",
    "EV_K",
    "KB",
    "SIGMA_SB",
    "photon_energy",
    "to_si",
]
