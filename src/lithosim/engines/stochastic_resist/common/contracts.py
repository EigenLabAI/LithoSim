"""Typed data contracts at this engine's boundaries.

Every payload carries its time stamp, coordinate frame, units (SI, declared per
field), fidelity level and validity flags, as the LithoSim specification asks,
so the engine can be dropped into the integrated scanner simulator unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FIDELITY = ("analytic", "reduced", "medium", "high")


@dataclass
class Meta:
    frame: str = "wafer"
    time: float = 0.0  # [s]
    fidelity: str = "reduced"
    valid: bool = True
    flags: list[str] = field(default_factory=list)
    producer: str = ""

    def validate(self) -> None:
        if self.fidelity not in FIDELITY:
            raise ValueError(f"fidelity must be one of {FIDELITY}")


@dataclass
class AerialImage:
    """Projection optics -> resist: image at the top of the resist.

    ``intensity`` (ny, nx) is either *normalised* (clear field = 1, then a dose
    must be supplied) or *absolute* irradiance integrated over the exposure,
    i.e. a dose map [J/m^2]. ``pixel`` [m] is the square sampling pitch in the
    ``wafer`` frame (x along columns, y along rows, origin at the array centre).
    """

    intensity: np.ndarray
    pixel: float
    normalised: bool = True
    meta: Meta = field(default_factory=Meta)
    units = {"intensity": "1 (normalised) or J/m^2", "pixel": "m"}

    def validate(self) -> None:
        self.meta.validate()
        a = np.asarray(self.intensity)
        if a.ndim != 2:
            raise ValueError("intensity must be a 2-D array (ny, nx)")
        if np.any(a < 0) or not np.all(np.isfinite(a)):
            raise ValueError("intensity must be finite and non-negative")
        if self.pixel <= 0:
            raise ValueError("pixel must be positive")

    def dose_map(self, dose: float | None = None) -> np.ndarray:
        """Exposure dose D(x, y) [J/m^2]."""
        if self.normalised:
            if dose is None:
                raise ValueError("a normalised image needs an explicit dose [J/m^2]")
            return float(dose) * np.asarray(self.intensity, float)
        if dose is not None:
            raise ValueError("an absolute image already carries its dose")
        return np.asarray(self.intensity, float)
