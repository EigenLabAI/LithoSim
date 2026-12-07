"""Exposure: dose -> absorbed photons -> acids, deterministic or stochastic.

The resist film is divided into ``nz`` layers of thickness ``dz``. A dose map
``D(x, y)`` [J/m^2] at the top surface is attenuated by Beer-Lambert absorption,
and the expected number of photons absorbed in voxel (k, j, i) of area ``A`` is

    mu = D A exp(-alpha z_k) (1 - exp(-alpha dz)) / E_gamma,   E_gamma = h c / lambda,

with ``z_k = k dz`` the depth of the layer's top. Photon absorption is an
independent (Poisson) process, ``N ~ Poisson(mu)``. Each absorbed photon releases
secondary electrons that create acids at some distance: modelled as an effective
acid yield ``eta`` (acids per absorbed photon, Poisson) and a Gaussian
displacement of each acid with rms ``sigma_se`` per axis (the secondary-electron
blur). This is a calibrated *effective* model, not a claim that each photon
creates one acid at its absorption site.

The deterministic counterpart replaces every random draw with its expectation:
``eta mu`` convolved with the same discretised Gaussian kernel, so the mean of
the stochastic acid field equals the deterministic one voxel by voxel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.special import erf

from .common.units import photon_energy
from .imaging import EUV_WAVELENGTH


@dataclass(frozen=True)
class Film:
    thickness: float = 35e-9  # [m]
    alpha: float = 5.0e6  # absorption coefficient [1/m] (5 per micrometre)
    nz: int = 7
    wavelength: float = EUV_WAVELENGTH

    @property
    def dz(self) -> float:
        return self.thickness / self.nz

    def layer_tops(self) -> np.ndarray:
        return np.arange(self.nz) * self.dz

    def layer_fraction(self) -> np.ndarray:
        """Fraction of the incident photons absorbed in each layer."""
        return np.exp(-self.alpha * self.layer_tops()) * (1 - np.exp(-self.alpha * self.dz))

    def absorbed_fraction(self) -> float:
        return float(1 - np.exp(-self.alpha * self.thickness))


@dataclass(frozen=True)
class Acid:
    eta: float = 2.0  # effective acids per absorbed photon
    sigma_se: float = 2.0e-9  # secondary-electron blur, rms per axis [m]


def expected_photons(dose: np.ndarray, pixel: float, film: Film) -> np.ndarray:
    """Expected absorbed photons per voxel, shape (nz, ny, nx)."""
    dose = np.asarray(dose, float)
    if np.any(dose < 0):
        raise ValueError("dose must be non-negative")
    n_inc = dose * pixel**2 / photon_energy(film.wavelength)
    return film.layer_fraction()[:, None, None] * n_inc[None]


def blur_kernel(sigma: float, h: float, truncate: float = 4.0) -> np.ndarray:
    """``P(round(X / h) = j)`` for ``X ~ N(0, sigma^2)``: the exact discrete law of a
    Gaussian displacement rounded to the nearest voxel."""
    if sigma <= 0:
        return np.ones(1)
    s = sigma / h
    r = int(np.ceil(truncate * s + 0.5))
    j = np.arange(-r, r + 1)
    c = 0.5 * (erf((j + 0.5) / (np.sqrt(2) * s)) - erf((j - 0.5) / (np.sqrt(2) * s)))
    return c / c.sum()


def _reflect(idx: np.ndarray, n: int) -> np.ndarray:
    """Mirror out-of-range voxel indices back into [0, n) (no-flux boundary)."""
    period = 2 * n
    m = np.mod(idx, period)
    return np.where(m < n, m, period - 1 - m)


def deterministic_acids(mu: np.ndarray, acid: Acid, pixel: float, film: Film) -> np.ndarray:
    """Expected acids per voxel: ``eta mu`` blurred with the discrete Gaussian kernel,
    reflected at the film surfaces and at the lateral domain edges."""
    a = acid.eta * mu
    for axis, h in ((0, film.dz), (1, pixel), (2, pixel)):
        k = blur_kernel(acid.sigma_se, h)
        if len(k) > 1:
            a = ndimage.correlate1d(a, k, axis=axis, mode="reflect")
    return a


def stochastic_acids(
    mu: np.ndarray, acid: Acid, pixel: float, film: Film, rng: np.random.Generator
) -> tuple[np.ndarray, int]:
    """One realisation: Poisson photons, Poisson acid yield, Gaussian displacement.

    Returns ``(acids per voxel, number of absorbed photons)``.
    """
    photons = rng.poisson(mu)
    n_acid = rng.poisson(acid.eta * photons)
    total = int(n_acid.sum())
    shape = mu.shape
    if total == 0:
        return np.zeros(shape), int(photons.sum())
    flat = np.repeat(np.arange(n_acid.size), n_acid.ravel())
    k, j, i = np.unravel_index(flat, shape)
    if acid.sigma_se > 0:
        k = k + np.rint(rng.normal(0, acid.sigma_se / film.dz, total)).astype(int)
        j = j + np.rint(rng.normal(0, acid.sigma_se / pixel, total)).astype(int)
        i = i + np.rint(rng.normal(0, acid.sigma_se / pixel, total)).astype(int)
        k, j, i = _reflect(k, shape[0]), _reflect(j, shape[1]), _reflect(i, shape[2])
    out = np.bincount(np.ravel_multi_index((k, j, i), shape), minlength=mu.size)
    return out.reshape(shape).astype(float), int(photons.sum())


__all__ = [
    "Film",
    "Acid",
    "expected_photons",
    "blur_kernel",
    "deterministic_acids",
    "stochastic_acids",
]
