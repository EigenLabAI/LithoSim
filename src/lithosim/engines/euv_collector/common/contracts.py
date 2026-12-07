"""Typed data contracts between engines.

Every payload carries its time stamp, coordinate frame, units (SI, declared per
field), fidelity level and validity flags, as the specification requires. The
contracts are plain dataclasses with a ``validate()`` that checks shapes,
signs and normalisation, and an ``to_arrays()``/``attrs()`` pair used by the
HDF5 writer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FIDELITY = ("analytic", "reduced", "medium", "high")


@dataclass
class Meta:
    frame: str
    time: float = 0.0  # [s]
    fidelity: str = "reduced"
    valid: bool = True
    flags: list[str] = field(default_factory=list)
    producer: str = ""

    def validate(self) -> None:
        if self.fidelity not in FIDELITY:
            raise ValueError(f"fidelity must be one of {FIDELITY}")


@dataclass
class SpectralSource:
    """Source → collector: spectral power and angular emission.

    ``wavelength`` [m] (n,), ``power`` spectral power [W/m] (n,), emitted into
    the full sphere; ``angular`` is a callable weight ``w(theta)`` over the polar
    angle from the source axis, normalised so that its integral over the sphere
    is 1 (isotropic: ``1 / (4 pi)``).
    """

    wavelength: np.ndarray
    power: np.ndarray
    angular: object
    meta: Meta
    units = {"wavelength": "m", "power": "W/m"}

    def validate(self) -> None:
        self.meta.validate()
        w, p = np.asarray(self.wavelength), np.asarray(self.power)
        if w.ndim != 1 or w.shape != p.shape:
            raise ValueError("wavelength and power must be 1-D arrays of equal length")
        if np.any(np.diff(w) <= 0) or np.any(w <= 0):
            raise ValueError("wavelength must be positive and increasing")
        if np.any(p < 0):
            raise ValueError("spectral power must be non-negative")

    def band_power(self, lo: float | None = None, hi: float | None = None) -> float:
        """∫ P_λ dλ over ``[lo, hi]`` (trapezoid) [W]."""
        w, p = np.asarray(self.wavelength), np.asarray(self.power)
        m = np.ones_like(w, bool)
        if lo is not None:
            m &= w >= lo
        if hi is not None:
            m &= w <= hi
        return float(np.trapezoid(p[m], w[m])) if m.sum() > 1 else 0.0


@dataclass
class PupilSamples:
    """Collector → mask/illuminator: rays arriving at the intermediate focus.

    Positions [m] and unit directions in the ``if`` frame, spectral weights
    [W] per ray per wavelength bin, polarisation-averaged; ``phase`` [rad] is
    the accumulated surface-figure phase error.
    """

    position: np.ndarray  # (n, 3)
    direction: np.ndarray  # (n, 3)
    power: np.ndarray  # (n, nw) [W]
    wavelength: np.ndarray  # (nw,) [m]
    phase: np.ndarray  # (n, nw) [rad]
    meta: Meta
    units = {"position": "m", "direction": "1", "power": "W", "wavelength": "m", "phase": "rad"}

    def validate(self) -> None:
        self.meta.validate()
        n = len(self.position)
        if self.position.shape != (n, 3) or self.direction.shape != (n, 3):
            raise ValueError("position and direction must be (n, 3)")
        if not np.allclose(np.linalg.norm(self.direction, axis=1), 1, atol=1e-9):
            raise ValueError("directions must be unit vectors")
        if self.power.shape != (n, len(self.wavelength)) or np.any(self.power < 0):
            raise ValueError("power must be (n, n_wavelength) and non-negative")

    @property
    def total_power(self) -> float:
        return float(self.power.sum())
