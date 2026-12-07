"""The projection pupil: aperture, obscuration, apodisation, aberrations, defocus.

Pupil coordinates ``(u, v)`` are spatial frequencies in units of ``NA / lambda``, so
the aperture edge is the unit circle and a plane wave at ``(u, v)`` reaches the wafer
with direction cosines ``(NA u, NA v, gamma)``, ``gamma = sqrt(1 - NA^2 rho^2)``.

``P(u, v; z) = A(rho) exp[2 pi i W(rho, theta) / lambda] exp[i k z (gamma - 1)]``

* ``A``: 1 inside the aperture, 0 inside the central obscuration (radius
  ``obscuration``), times an optional intensity apodisation ``1 - apodization rho^2``;
* ``W = sum_j a_j Z_j``: Noll-ordered orthonormal Zernike polynomials with
  coefficients in metres of optical path, so the rms wavefront error over the full
  disc is ``sqrt(sum_{j>=2} a_j^2)``;
* defocus ``z`` [m]: the angular-spectrum phase with its on-axis value removed.
  ``paraxial=True`` uses ``-k z NA^2 rho^2 / 2`` instead.

Magnification is explicit and may differ in x and y (anamorphic): a mask pixel of
size ``(dx, dy)`` is ``(dx / mag_x, dy / mag_y)`` at the wafer.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .common.contracts import PupilFunction
from .zernike import zernike

LAMBDA0 = 13.5e-9


@dataclass(frozen=True)
class Pupil:
    na: float = 0.33
    wavelength: float = LAMBDA0
    zernike: dict = field(default_factory=dict)  # Noll index -> coefficient [m]
    obscuration: float = 0.0  # radius of the central obscuration / pupil radius
    apodization: float = 0.0  # intensity transmission 1 - apodization * rho^2
    mag_x: float = 4.0
    mag_y: float = 4.0
    paraxial: bool = False

    def __post_init__(self) -> None:
        if not (0 < self.na < 1):
            raise ValueError("NA must be between 0 and 1 (imaging in vacuum)")
        if not (0 <= self.obscuration < 1):
            raise ValueError("obscuration must be in [0, 1)")
        if not (0 <= self.apodization <= 1):
            raise ValueError("apodization must be in [0, 1]")
        if any(int(j) < 1 for j in self.zernike):
            raise ValueError("Noll indices start at 1")

    def with_(self, **kw) -> Pupil:
        return replace(self, **kw)

    # ------------------------------------------------------------- derived
    @property
    def k(self) -> float:
        return 2 * np.pi / self.wavelength

    @property
    def rayleigh_resolution(self) -> float:
        """``lambda / NA`` [m]; a half-pitch is ``k1`` times this."""
        return self.wavelength / self.na

    @property
    def rayleigh_dof(self) -> float:
        """``lambda / NA^2`` [m]."""
        return self.wavelength / self.na**2

    @property
    def rms(self) -> float:
        """RMS wavefront error over the unobscured disc, piston removed [m]."""
        return float(np.sqrt(sum(c * c for j, c in self.zernike.items() if int(j) >= 2)))

    # ------------------------------------------------------------- pieces
    def wavefront(self, u, v) -> np.ndarray:
        """``W(u, v)`` [m] (evaluated everywhere; meaningful for rho <= 1)."""
        u, v = np.asarray(u, float), np.asarray(v, float)
        W = np.zeros(np.broadcast(u, v).shape)
        if self.zernike:
            rho, th = np.hypot(u, v), np.arctan2(v, u)
            for j, c in self.zernike.items():
                if c:
                    W = W + c * zernike(int(j), rho, th)
        return W

    def amplitude(self, u, v) -> np.ndarray:
        r2 = np.asarray(u, float) ** 2 + np.asarray(v, float) ** 2
        A = ((r2 <= 1.0 + 1e-12) & (r2 >= self.obscuration**2 - 1e-12)).astype(float)
        if self.obscuration == 0:
            A = (r2 <= 1.0 + 1e-12).astype(float)
        if self.apodization:
            A = A * np.sqrt(np.clip(1 - self.apodization * r2, 0, None))
        return A

    def defocus_phase(self, u, v, z: float) -> np.ndarray:
        r2 = np.clip(np.asarray(u, float) ** 2 + np.asarray(v, float) ** 2, 0, 1)
        if self.paraxial:
            return -self.k * z * self.na**2 * r2 / 2
        return self.k * z * (np.sqrt(1 - self.na**2 * r2) - 1)

    def value(self, u, v, z: float = 0.0) -> np.ndarray:
        """Complex pupil at ``(u, v)`` and defocus ``z``."""
        A = self.amplitude(u, v)
        ph = 2 * np.pi * self.wavefront(u, v) / self.wavelength
        if z:
            ph = ph + self.defocus_phase(u, v, z)
        return A * np.exp(1j * ph)

    def sampled(self, n: int = 257, z: float = 0.0) -> PupilFunction:
        g = np.linspace(-1, 1, n)
        U, V = np.meshgrid(g, g)
        return PupilFunction(g, g, self.value(U, V, z), self.na, self.wavelength)

    # ------------------------------------------------------------ quality
    def _quadrature(self, n_r: int = 96, n_t: int = 192):
        x, w = np.polynomial.legendre.leggauss(n_r)
        lo = self.obscuration
        rho = lo + (1 - lo) * 0.5 * (x + 1)
        wr = (1 - lo) * 0.5 * w * rho
        th = (np.arange(n_t) + 0.5) * 2 * np.pi / n_t
        R, T = np.meshgrid(rho, th, indexing="ij")
        return R * np.cos(T), R * np.sin(T), wr[:, None] * np.ones(n_t)[None, :] * (2 * np.pi / n_t)

    def strehl(self, z: float = 0.0) -> float:
        """On-axis intensity relative to the same aperture without aberration."""
        U, V, w = self._quadrature()
        A = self.amplitude(U, V)
        P = self.value(U, V, z)
        return float(abs(np.sum(w * P)) ** 2 / np.sum(w * A) ** 2)

    def strehl_marechal(self) -> float:
        """``exp[-(2 pi sigma / lambda)^2]`` with the rms over the full disc."""
        return float(np.exp(-((2 * np.pi * self.rms / self.wavelength) ** 2)))

    @property
    def transmission(self) -> float:
        """Mean intensity transmission of the aperture relative to a clear disc."""
        U, V, w = self._quadrature()
        return float(np.sum(w * self.amplitude(U, V) ** 2) / np.pi)


def defocus_from_z4(a4: float, na: float) -> float:
    """Paraxial defocus [m] equivalent to a Noll Z4 coefficient ``a4`` [m]:
    ``W = -z NA^2 rho^2 / 2`` and ``Z4 = sqrt(3) (2 rho^2 - 1)`` give
    ``z = -4 sqrt(3) a4 / NA^2``."""
    return -4 * np.sqrt(3) * a4 / na**2
