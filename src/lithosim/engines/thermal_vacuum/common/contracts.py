"""Typed data contracts at this engine's boundaries.

Every payload carries its time stamp, coordinate frame, units (SI, declared per
field), fidelity level and validity flags, so the engine can be dropped into an
integrated scanner simulator unchanged. The two directions of the coupling are

* optics -> thermal: :class:`HeatLoad`, absorbed power on a mirror surface [W/m^2];
* thermal/vacuum -> optics: :class:`SurfaceDeformation` (displacement and optical
  path error [m], Zernike coefficients) and :class:`GasState` (species partial
  pressures [Pa] and optical transmission).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FIDELITY = ("analytic", "reduced", "medium", "high")


@dataclass
class Meta:
    frame: str = "mirror"
    time: float = 0.0  # [s]
    fidelity: str = "medium"
    valid: bool = True
    flags: list[str] = field(default_factory=list)
    producer: str = ""

    def validate(self) -> None:
        if self.fidelity not in FIDELITY:
            raise ValueError(f"fidelity must be one of {FIDELITY}")


@dataclass
class HeatLoad:
    """Optics -> thermal: absorbed irradiance on the optical surface of a mirror.

    ``flux`` (n_theta, n_r) [W/m^2] is sampled on the polar grid ``r`` [m] (cell
    centres, increasing, inside the mirror radius) and ``theta`` [rad] (uniform,
    starting at 0). The frame is the mirror's local frame: the optical axis is z
    and theta = 0 is the local x axis.
    """

    flux: np.ndarray
    r: np.ndarray
    theta: np.ndarray
    meta: Meta = field(default_factory=Meta)
    units = {"flux": "W/m^2", "r": "m", "theta": "rad"}

    def validate(self) -> None:
        self.meta.validate()
        q = np.asarray(self.flux)
        if q.shape != (len(self.theta), len(self.r)):
            raise ValueError("flux must have shape (len(theta), len(r))")
        if np.any(q < 0) or not np.all(np.isfinite(q)):
            raise ValueError("flux must be finite and non-negative")
        if np.any(np.diff(self.r) <= 0) or self.r[0] < 0:
            raise ValueError("r must be non-negative and increasing")

    def total_power(self) -> float:
        """Absorbed power [W] (midpoint rule on the polar grid)."""
        r = np.asarray(self.r)
        dr = np.gradient(r) if len(r) > 1 else np.array([r[0] * 2])
        dth = 2 * np.pi / len(self.theta)
        return float(np.sum(np.asarray(self.flux) * r[None, :] * dr[None, :]) * dth)


@dataclass
class SurfaceDeformation:
    """Thermal -> optics: deformation of an optical surface.

    ``sag`` (n_theta, n_r) is the surface displacement along the optical axis [m],
    ``opd`` the reflected-wavefront optical path error [m] (2 sag cos(AOI)), and
    ``zernike`` maps Noll index -> coefficient [m] of the OPD over the clear
    aperture (orthonormal Zernike polynomials, so the RMS is the root sum of
    squares of the coefficients with j >= 2).
    """

    sag: np.ndarray
    opd: np.ndarray
    r: np.ndarray
    theta: np.ndarray
    zernike: dict[int, float]
    aperture_radius: float
    meta: Meta = field(default_factory=Meta)
    units = {"sag": "m", "opd": "m", "r": "m", "theta": "rad", "zernike": "m"}

    def rms(self, remove: tuple[int, ...] = (1, 2, 3)) -> float:
        """RMS of the Zernike-represented OPD with the listed terms removed [m]."""
        return float(np.sqrt(sum(c * c for j, c in self.zernike.items() if j not in remove)))


@dataclass
class GasState:
    """Vacuum -> optics: residual gas along an optical path.

    ``partial_pressure`` maps species -> pressure [Pa]; ``transmission`` is the
    Beer-Lambert transmission over ``path_length`` [m] at ``wavelength`` [m].
    """

    partial_pressure: dict[str, float]
    temperature: float
    path_length: float
    wavelength: float
    transmission: float
    meta: Meta = field(default_factory=Meta)
    units = {"partial_pressure": "Pa", "temperature": "K", "path_length": "m", "wavelength": "m"}
