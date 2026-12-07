"""Typed data contracts at this engine's boundaries.

Every payload carries its coordinate frame, units (SI, declared per field), fidelity
level and validity flags.

Inputs

* :class:`MaskField`: complex reflection (or transmission) map of one periodic tile,
  with its pixel size and the scale it is drawn at (1 = wafer dimensions, 4 = mask
  dimensions). Field for field the payload a mask engine exports; the projector
  divides the pixel size by its own magnification.
* a wavefront as ``{Noll index: coefficient [m]}`` of orthonormal Zernike polynomials,
  the form in which a thermal engine reports mirror deformation.

Outputs

* :class:`AerialImage`: intensity on the wafer grid, normalised to the clear field,
  with the pixel size and, when a dose is supplied, the calibration to absolute
  exposure [J/m^2]. Its first fields (``intensity``, ``pixel``, ``normalised``,
  ``meta``) are those a resist engine reads.
* :class:`PupilFunction`: the sampled complex pupil.

Frame ``wafer``: x, y in the image plane, z along the optical axis; positive defocus
moves the wafer away from the lens. Pixel (i, j) covers
``[j dx, (j+1) dx] x [i dy, (i+1) dy]``.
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
    producer: str = "euv_projection"

    def validate(self) -> None:
        if self.fidelity not in FIDELITY:
            raise ValueError(f"fidelity must be one of {FIDELITY}")


@dataclass
class MaskField:
    """Mask -> projection: complex amplitude map of one periodic tile.

    ``field`` (ny, nx) complex; ``dx``, ``dy`` pixel size [m] at ``scale``; ``scale``
    is 1 for wafer dimensions or the magnification the mask was drawn at, either one
    number or ``(scale_x, scale_y)`` for an anamorphic system.
    """

    field: np.ndarray
    dx: float
    dy: float
    scale: float | tuple[float, float] = 1.0
    wavelength: float = 13.5e-9
    theta: float = 0.0
    pol: str = "TE"
    meta: Meta = field(default_factory=lambda: Meta(frame="mask", producer="mask"))
    units = {"field": "1", "dx": "m", "dy": "m", "wavelength": "m", "theta": "rad"}

    def validate(self) -> None:
        self.meta.validate()
        f = np.asarray(self.field)
        if f.ndim != 2:
            raise ValueError("field must be a 2-D array")
        if not (self.dx > 0 and self.dy > 0 and self.wavelength > 0):
            raise ValueError("dx, dy and wavelength must be positive")
        if not np.all(np.isfinite(f)):
            raise ValueError("field has non-finite values")
        sx, sy = self.scales
        if not (sx > 0 and sy > 0):
            raise ValueError("scale must be positive")

    @property
    def scales(self) -> tuple[float, float]:
        s = self.scale
        return (float(s[0]), float(s[1])) if isinstance(s, tuple | list) else (float(s), float(s))

    @property
    def wafer_pixel(self) -> tuple[float, float]:
        """Pixel size referred to the wafer [m]."""
        sx, sy = self.scales
        return self.dx / sx, self.dy / sy


@dataclass
class AerialImage:
    """Projection -> resist: image intensity on the wafer grid.

    ``intensity`` (ny, nx) or (n_focus, ny, nx), clear field = 1 when ``normalised``;
    ``pixel`` [m] along x (``pixel_y`` along y); ``focus`` [m] the defocus of each
    plane; ``dose`` [J/m^2] the clear-field exposure dose, so that
    ``exposure = dose * intensity`` when it is given.
    """

    intensity: np.ndarray
    pixel: float
    normalised: bool = True
    meta: Meta = field(default_factory=Meta)
    pixel_y: float | None = None
    focus: np.ndarray | None = None
    dose: float | None = None
    wavelength: float = 13.5e-9
    units = {"intensity": "1", "pixel": "m", "focus": "m", "dose": "J/m^2"}

    def validate(self) -> None:
        self.meta.validate()
        I = np.asarray(self.intensity)
        if I.ndim not in (2, 3):
            raise ValueError("intensity must be 2-D or a stack of 2-D images")
        if np.any(I < -1e-12) or not np.all(np.isfinite(I)):
            raise ValueError("intensity must be finite and non-negative")
        if self.pixel <= 0:
            raise ValueError("pixel must be positive")
        if self.dose is not None and self.dose < 0:
            raise ValueError("dose must be non-negative")

    @property
    def exposure(self) -> np.ndarray:
        """Absolute exposure [J/m^2] (needs ``dose``)."""
        if self.dose is None:
            raise ValueError("no dose calibration attached")
        return self.dose * np.asarray(self.intensity)


@dataclass
class PupilFunction:
    """Sampled complex pupil ``P = A exp(2 pi i W / lambda)`` on pupil coordinates
    ``u``, ``v`` (units of NA / lambda; the pupil edge is at radius 1)."""

    u: np.ndarray
    v: np.ndarray
    value: np.ndarray
    na: float
    wavelength: float
    meta: Meta = field(default_factory=lambda: Meta(frame="pupil"))
    units = {"u": "NA/lambda", "v": "NA/lambda", "value": "1"}

    def validate(self) -> None:
        self.meta.validate()
        if self.value.shape != (len(self.v), len(self.u)):
            raise ValueError("value must have shape (len(v), len(u))")
        if np.abs(self.value).max() > 1 + 1e-9:
            raise ValueError("a passive pupil cannot have an amplitude above 1")
