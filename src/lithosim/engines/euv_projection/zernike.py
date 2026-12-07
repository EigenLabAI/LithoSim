"""Orthonormal Zernike polynomials (Noll ordering) and projections.

Z_j(rho, theta) = sqrt(n+1) R_n^0(rho)                     (m = 0)
                = sqrt(2(n+1)) R_n^|m|(rho) cos(m theta)    (m > 0, even j)
                = sqrt(2(n+1)) R_n^|m|(rho) sin(|m| theta)  (m < 0, odd j)

normalised so that (1/pi) int_disk Z_j Z_k rho d rho d theta = delta_jk. A wavefront
W = sum c_j Z_j then has RMS^2 = sum c_j^2 over the unit disk.
"""

from __future__ import annotations

from collections.abc import Callable
from math import factorial

import numpy as np


def noll_to_nm(j: int) -> tuple[int, int]:
    """Noll index j >= 1 -> (n, m); m > 0 is the cosine term, m < 0 the sine term."""
    if j < 1:
        raise ValueError("Noll index starts at 1")
    n = int((-1.0 + np.sqrt(8 * (j - 1) + 1)) / 2.0)
    p = j - n * (n + 1) // 2
    k = n % 2
    m = int((p + k) // 2) * 2 - k
    if m != 0:
        m *= 1 if j % 2 == 0 else -1
    return n, m


def radial(n: int, m: int, rho) -> np.ndarray:
    m = abs(m)
    rho = np.asarray(rho, float)
    out = np.zeros_like(rho)
    for s in range((n - m) // 2 + 1):
        c = (-1) ** s * factorial(n - s)
        c /= factorial(s) * factorial((n + m) // 2 - s) * factorial((n - m) // 2 - s)
        out = out + c * rho ** (n - 2 * s)
    return out


def zernike(j: int, rho, theta) -> np.ndarray:
    n, m = noll_to_nm(j)
    R = radial(n, m, rho)
    if m == 0:
        return np.sqrt(n + 1) * R
    ang = np.cos(m * theta) if m > 0 else np.sin(-m * theta)
    return np.sqrt(2 * (n + 1)) * R * ang


NAMES = {
    1: "piston",
    2: "tilt x",
    3: "tilt y",
    4: "defocus",
    5: "astig. 45°",
    6: "astig. 0°",
    7: "coma y",
    8: "coma x",
    9: "trefoil y",
    10: "trefoil x",
    11: "spherical",
}


def project_harmonics(
    harmonics: dict[tuple[int, str], Callable[[np.ndarray], np.ndarray]],
    aperture: float,
    j_max: int = 36,
    n_quad: int = 64,
) -> tuple[dict[int, float], float]:
    """Zernike coefficients of W(r, theta) = sum_m [w_m^c(r) cos m theta + w_m^s(r) sin m theta]
    over a disk of radius ``aperture``, by exact projection (Gauss-Legendre in rho).

    ``harmonics`` maps (m, "c"|"s") -> callable w(r). Returns the coefficients and the
    RMS of W over the disk (piston included), so the fit residual is
    sqrt(rms^2 - sum c_j^2).
    """
    x, w = np.polynomial.legendre.leggauss(n_quad)
    rho = 0.5 * (x + 1)
    wq = 0.5 * w
    vals = {key: np.asarray(f(rho * aperture), float) for key, f in harmonics.items()}
    coeffs: dict[int, float] = {}
    for j in range(1, j_max + 1):
        n, m = noll_to_nm(j)
        key = (abs(m), "c" if m >= 0 else "s")
        if key not in vals:
            coeffs[j] = 0.0
            continue
        R = radial(n, m, rho)
        integral = np.sum(wq * vals[key] * R * rho)
        coeffs[j] = (2 * np.sqrt(n + 1) if m == 0 else np.sqrt(2 * (n + 1))) * integral
    ms = 0.0
    for (m, _), v in vals.items():
        ms += (2.0 if m == 0 else 1.0) * np.sum(wq * v**2 * rho)
    return coeffs, float(np.sqrt(ms))


def fit_samples(
    W: np.ndarray, rho: np.ndarray, theta: np.ndarray, j_max: int = 36
) -> dict[int, float]:
    """Least-squares Zernike fit of sampled values (any points with rho <= 1)."""
    A = np.stack([zernike(j, rho, theta) for j in range(1, j_max + 1)], axis=1)
    c, *_ = np.linalg.lstsq(A, W, rcond=None)
    return {j + 1: float(v) for j, v in enumerate(c)}
