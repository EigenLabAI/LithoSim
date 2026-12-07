"""Typed data contracts at this engine's boundaries.

Every payload carries its time stamp, coordinate frame, units (SI, declared per
field), fidelity level and validity flags. The source engine produces

* :class:`SpectralSource`: time-averaged spectral power and the normalised angular
  emission, the input of a collector engine. Its fields match the collector's own
  contract field for field (``wavelength``, ``power``, ``angular``, ``meta``), so
  the collector can take it unchanged;
* :class:`PulseRecord`: one row per laser pulse (time stamp, energies, energy
  residual), the time series that a dose or integration engine consumes;
* :class:`PlasmaState`: the state that drives a 3-D view (position, radius,
  temperature, expansion velocity) at one instant.

Frame ``source``: origin at the nominal plasma position, z along the laser
propagation direction. The laser travels towards +z, so the collector, which the
laser passes through, sits on the -z side.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FIDELITY = ("analytic", "reduced", "medium", "high")


@dataclass
class Meta:
    frame: str = "source"
    time: float = 0.0  # [s]
    fidelity: str = "reduced"
    valid: bool = True
    flags: list[str] = field(default_factory=list)
    producer: str = "euv_source"

    def validate(self) -> None:
        if self.fidelity not in FIDELITY:
            raise ValueError(f"fidelity must be one of {FIDELITY}")


@dataclass
class SpectralSource:
    """Source -> collector: spectral power and angular emission.

    ``wavelength`` [m] (n,), ``power`` spectral power [W/m] (n,), emitted into the
    full sphere; ``angular`` is a callable weight ``w(theta)`` over the polar angle
    from the source +z axis, normalised so that its integral over the sphere is 1
    (isotropic: ``1 / (4 pi)``).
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
        """``∫ P_λ dλ`` over ``[lo, hi]`` (trapezoid) [W]."""
        w, p = np.asarray(self.wavelength), np.asarray(self.power)
        m = np.ones_like(w, bool)
        if lo is not None:
            m &= w >= lo
        if hi is not None:
            m &= w <= hi
        return float(np.trapezoid(p[m], w[m])) if m.sum() > 1 else 0.0


@dataclass
class PulseRecord:
    """One laser pulse: time stamp [s] and energies [J].

    ``residual`` is the relative energy-closure error of that pulse's solve,
    ``|E_abs - (U + K + E_rad + E_other)| / E_abs``.
    """

    time: float
    laser_energy: float
    absorbed: float
    radiated: float
    inband: float
    kinetic: float
    other: float
    residual: float
    offset: float = 0.0  # droplet offset from the beam axis [m]
    units = {
        "time": "s",
        "laser_energy": "J",
        "absorbed": "J",
        "radiated": "J",
        "inband": "J",
        "kinetic": "J",
        "other": "J",
        "offset": "m",
    }


@dataclass
class PlasmaState:
    """Plasma state at one instant, for visualisation and coupling."""

    time: float  # [s]
    position: np.ndarray  # (3,) [m], source frame
    radius: float  # [m]
    temperature: float  # [K]
    velocity: float  # expansion velocity of the edge [m/s]
    internal_energy: float  # [J]
    meta: Meta = field(default_factory=Meta)
    units = {
        "time": "s",
        "position": "m",
        "radius": "m",
        "temperature": "K",
        "velocity": "m/s",
        "internal_energy": "J",
    }
