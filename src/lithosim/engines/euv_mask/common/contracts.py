"""Typed data contracts at this engine's boundaries.

Every payload carries its coordinate frame, units (SI, declared per field), fidelity
level and validity flags. The mask engine produces

* :class:`MaskField`: the complex reflection map ``m(x, y) = a e^{i phi}`` of one
  periodic tile just above the mask, sampled on a pixel grid, with the pixel size,
  the scale (mask or wafer dimensions) and the illumination it was computed for;
* :class:`DiffractionOrders`: complex amplitudes of the reflected plane-wave orders
  of a periodic mask with their direction cosines, the input of a projection engine.

Frame ``mask``: origin at a corner of the tile on the top surface of the absorber,
x across the lines (the chief ray is tilted in the x-z plane), z into the mask.
Pixel (i, j) of an array covers ``[j dx, (j+1) dx] x [i dy, (i+1) dy]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FIDELITY = ("analytic", "reduced", "medium", "high")


@dataclass
class Meta:
    frame: str = "mask"
    time: float = 0.0  # [s]
    fidelity: str = "reduced"
    valid: bool = True
    flags: list[str] = field(default_factory=list)
    producer: str = "euv_mask"

    def validate(self) -> None:
        if self.fidelity not in FIDELITY:
            raise ValueError(f"fidelity must be one of {FIDELITY}")


@dataclass
class MaskField:
    """Complex reflection map of one periodic tile.

    ``field`` (ny, nx) complex, reflected / incident amplitude; ``dx``, ``dy`` pixel
    size [m] at ``scale`` (1 = wafer dimensions, 4 = mask dimensions); ``wavelength``
    [m]; ``theta`` chief-ray angle of incidence [rad]; ``pol`` 'TE', 'TM' or 'avg'.
    """

    field: np.ndarray
    dx: float
    dy: float
    scale: float = 1.0
    wavelength: float = 13.5e-9
    theta: float = 0.0
    pol: str = "TE"
    meta: Meta = field(default_factory=Meta)
    units = {"field": "1", "dx": "m", "dy": "m", "wavelength": "m", "theta": "rad"}

    def validate(self) -> None:
        self.meta.validate()
        f = np.asarray(self.field)
        if f.ndim != 2 or not np.iscomplexobj(f):
            raise ValueError("field must be a complex 2-D array")
        if not (self.dx > 0 and self.dy > 0 and self.scale > 0 and self.wavelength > 0):
            raise ValueError("dx, dy, scale and wavelength must be positive")
        if not np.all(np.isfinite(f)):
            raise ValueError("field has non-finite values")
        if np.abs(f).max() > 1 + 1e-9:
            raise ValueError("a passive mask cannot reflect an amplitude above 1")

    @property
    def shape(self) -> tuple[int, int]:
        return self.field.shape

    @property
    def size(self) -> tuple[float, float]:
        """Tile size (width, height) [m]."""
        ny, nx = self.field.shape
        return nx * self.dx, ny * self.dy

    @property
    def amplitude(self) -> np.ndarray:
        return np.abs(self.field)

    @property
    def phase(self) -> np.ndarray:
        return np.angle(self.field)


@dataclass
class DiffractionOrders:
    """Reflected plane-wave orders of a mask periodic along x.

    ``m`` order indices; ``amplitude`` complex (E_y for TE, H_y for TM, unit incident
    wave, phase referred to the absorber top); ``alpha`` direction cosines
    ``sin(theta) + m lambda / period`` along x.
    """

    m: np.ndarray
    amplitude: np.ndarray
    alpha: np.ndarray
    period: float
    wavelength: float
    theta: float
    pol: str
    meta: Meta = field(default_factory=Meta)
    units = {"period": "m", "wavelength": "m", "theta": "rad", "amplitude": "1"}

    def validate(self) -> None:
        self.meta.validate()
        if not (len(self.m) == len(self.amplitude) == len(self.alpha)):
            raise ValueError("m, amplitude and alpha must have equal length")
        if self.pol not in ("TE", "TM"):
            raise ValueError("pol must be 'TE' or 'TM'")
        prop = np.abs(self.alpha) < 1
        cz = np.sqrt(1 - np.asarray(self.alpha)[prop] ** 2)
        if float(np.sum(np.abs(np.asarray(self.amplitude)[prop]) ** 2 * cz)) > np.cos(
            self.theta
        ) * (1 + 1e-6):
            raise ValueError("reflected power exceeds the incident power")
