"""Self-contained foundation: units, frames, data contracts, provenance, numerics.

Kept inside this package so the project has no external simulator dependency.
"""

__version__ = "0.1.0"

from .contracts import Meta, PupilSamples, SpectralSource
from .engine import SolveEngine, TimeEngine
from .frames import Transform, rotation
from .numerics import check, observed_order, rel_l2
from .provenance import Run, config_hash, load_h5, save_h5
from .units import EUV_WAVELENGTH, photon_energy, to_si

__all__ = [
    "Meta",
    "PupilSamples",
    "SpectralSource",
    "SolveEngine",
    "TimeEngine",
    "Transform",
    "rotation",
    "check",
    "observed_order",
    "rel_l2",
    "Run",
    "config_hash",
    "load_h5",
    "save_h5",
    "EUV_WAVELENGTH",
    "photon_energy",
    "to_si",
]
