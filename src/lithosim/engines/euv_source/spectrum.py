"""Prescribed emission spectrum of the tin plasma.

A laser-produced tin plasma radiates its 13.5 nm light in an unresolved transition
array (UTA) of 4p-4d and 4d-4f transitions in Sn8+ to Sn14+, ions that dominate
near electron temperatures of roughly 30-40 eV; away from that temperature more of
the radiation goes into other bands. Computing this needs non-LTE atomic kinetics,
which this model does not attempt. Instead the normalised spectral shape is
*prescribed*:

``S(λ, T) = f_UTA(T) G(λ) + (1 - f_UTA(T)) B(λ, T)``,

* ``G``: a Gaussian UTA line of given centre and FWHM;
* ``B``: a Planck-shaped continuum at the plasma temperature (used only as a
  *shape*; the radiated power comes from the energy balance, not from
  sigma T^4 unless the gray-surface loss is chosen);
* ``f_UTA(T) = f_max exp(-ln(T / T_opt)^2 / (2 s^2))``: the share of the
  radiation in the UTA, peaking at ``T_opt``.

Both shapes are normalised to 1 over the declared wavelength window with the same
discrete trapezoid rule that integrates the band, so every band integral and every
energy sum is exact on the grid. The window always contains the in-band interval
(2 % bandwidth around 13.5 nm by default) as grid nodes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .common.units import C0, EV_K, KB, H

LAMBDA0 = 13.5e-9
INBAND = (LAMBDA0 * 0.99, LAMBDA0 * 1.01)  # 2 % bandwidth, the collector's convention


def planck(wavelength, temperature) -> np.ndarray:
    """Spectral radiance ``B_λ`` [W / (m^2 sr m)]."""
    lam = np.asarray(wavelength, float)
    x = H * C0 / (lam * KB * np.asarray(temperature, float))
    with np.errstate(over="ignore"):
        return 2 * H * C0**2 / lam**5 / np.expm1(x)


def trapezoid_weights(x: np.ndarray) -> np.ndarray:
    """Weights ``w`` with ``sum(w f) == np.trapezoid(f, x)``."""
    dx = np.diff(x)
    w = np.zeros_like(x)
    w[:-1] += dx / 2
    w[1:] += dx / 2
    return w


@dataclass(frozen=True)
class SpectralModel:
    lam_min: float = 5e-9  # [m]
    lam_max: float = 40e-9
    n: int = 2001
    uta_center: float = LAMBDA0
    uta_fwhm: float = 1.0e-9
    f_max: float = 0.6  # peak UTA share of the radiation
    t_opt_ev: float = 35.0  # temperature [eV] at which the UTA share peaks
    log_width: float = 0.35  # width s of f_UTA in ln(T)
    band: tuple[float, float] = INBAND
    n_band: int = 101  # extra nodes inside the band

    def __post_init__(self) -> None:
        if not (0 < self.lam_min < self.band[0] < self.band[1] < self.lam_max):
            raise ValueError("the wavelength window must contain the in-band interval")
        if not (0 <= self.f_max <= 1):
            raise ValueError("f_max must lie in [0, 1]")

    # ---------------------------------------------------------------- grid
    @cached_property
    def wavelength(self) -> np.ndarray:
        base = np.linspace(self.lam_min, self.lam_max, self.n)
        inband = np.linspace(*self.band, self.n_band)
        return np.unique(np.concatenate([base, inband]))

    @cached_property
    def weights(self) -> np.ndarray:
        return trapezoid_weights(self.wavelength)

    @cached_property
    def band_mask(self) -> np.ndarray:
        lam = self.wavelength
        return (lam >= self.band[0] - 1e-18) & (lam <= self.band[1] + 1e-18)

    @cached_property
    def band_weights(self) -> np.ndarray:
        """Trapezoid weights of the band sub-grid, scattered onto the full grid."""
        w = np.zeros_like(self.wavelength)
        w[self.band_mask] = trapezoid_weights(self.wavelength[self.band_mask])
        return w

    def integrate(self, values, band: bool = False) -> np.ndarray:
        """Trapezoid integral over the window (or the band) along the last axis."""
        return np.asarray(values) @ (self.band_weights if band else self.weights)

    # ---------------------------------------------------------------- shapes
    @cached_property
    def uta(self) -> np.ndarray:
        s = self.uta_fwhm / (2 * np.sqrt(2 * np.log(2)))
        g = np.exp(-0.5 * ((self.wavelength - self.uta_center) / s) ** 2)
        return g / (g @ self.weights)

    @cached_property
    def uta_band_fraction(self) -> float:
        return float(self.uta @ self.band_weights)

    def continuum(self, temperature) -> np.ndarray:
        """Planck shape normalised over the window; rows for an array of ``T`` [K]."""
        T = np.maximum(np.atleast_1d(np.asarray(temperature, float)), 1.0)
        lam = self.wavelength
        x = H * C0 / (lam[None, :] * KB * T[:, None])
        # log B up to a T-dependent constant; stable for any T > 0
        logb = -5 * np.log(lam)[None, :] - x - np.log1p(-np.exp(-x))
        b = np.exp(logb - logb.max(axis=1, keepdims=True))
        b /= (b @ self.weights)[:, None]
        return b if np.ndim(temperature) else b[0]

    def f_uta(self, temperature) -> np.ndarray:
        t_ev = np.maximum(np.asarray(temperature, float), 1.0) / EV_K
        return self.f_max * np.exp(-(np.log(t_ev / self.t_opt_ev) ** 2) / (2 * self.log_width**2))

    def shape(self, temperature) -> np.ndarray:
        """Normalised ``S(λ, T)`` [1/m]; rows for an array of ``T``."""
        f = np.atleast_1d(self.f_uta(temperature))[:, None]
        s = f * self.uta[None, :] + (1 - f) * self.continuum(np.atleast_1d(temperature))
        return s if np.ndim(temperature) else s[0]

    @cached_property
    def _continuum_band_table(self) -> tuple[np.ndarray, np.ndarray]:
        """ln of the continuum's in-band share on a fine ln(T) grid (0.05 eV to 5 keV);
        log-log interpolation follows the Wien tail closely."""
        lnT = np.linspace(np.log(0.05 * EV_K), np.log(5000 * EV_K), 20001)
        vals = np.concatenate(
            [self.continuum(np.exp(c)) @ self.band_weights for c in np.array_split(lnT, 40)]
        )
        return lnT, np.log(np.maximum(vals, 1e-300))

    def band_fraction_fast(self, temperature) -> np.ndarray:
        """Fast :meth:`band_fraction` for the energy balance: the continuum part is
        interpolated from a fine ln(T) table (agreement checked by the validation
        suite)."""
        T = np.maximum(np.asarray(temperature, float), 1.0)
        f = self.f_uta(T)
        lnT, vals = self._continuum_band_table
        cont = np.exp(np.interp(np.log(T), lnT, vals))
        return f * self.uta_band_fraction + (1 - f) * cont

    def band_fraction_scalar(self, temperature: float) -> float:
        T = max(float(temperature), 1.0)
        f = self.f_max * math.exp(
            -(math.log(T / EV_K / self.t_opt_ev) ** 2) / (2 * self.log_width**2)
        )
        lnT, vals = self._continuum_band_table
        cont = math.exp(float(np.interp(math.log(T), lnT, vals)))
        return f * self.uta_band_fraction + (1 - f) * cont

    def band_fraction(self, temperature) -> np.ndarray:
        """In-band share ``∫_band S dλ`` of the radiated power at ``T``."""
        T = np.atleast_1d(np.asarray(temperature, float))
        f = self.f_uta(T)
        cont = self.continuum(T) @ self.band_weights
        out = f * self.uta_band_fraction + (1 - f) * cont
        return out if np.ndim(temperature) else float(out[0])
