"""Normalised temporal laser-pulse profiles.

A profile ``f(t)`` [1/s] integrates to exactly 1 over the real line, so the laser
power is ``P_laser(t) = E_pulse f(t)``. Each profile also reports a finite
support window that holds all but a negligible fraction of its energy (the
fraction outside is returned by :meth:`Pulse.tail_fraction` and accounted for in
the energy budget, never silently dropped).

* ``gaussian``: ``exp(-4 ln2 (t - t_p)^2 / FWHM^2)``;
* ``flat_top``: a plateau with sin^2 rise and fall of duration ``rise``; the FWHM
  is ``plateau + rise``;
* ``sech2``: ``sech^2((t - t_p) / tau)``, FWHM = ``2 arccosh(sqrt 2) tau``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import erf

KINDS = ("gaussian", "flat_top", "sech2")
_SECH_FWHM = 2 * np.arccosh(np.sqrt(2.0))  # 1.7627...


@dataclass(frozen=True)
class Pulse:
    kind: str = "gaussian"
    fwhm: float = 20e-9  # [s]
    t_peak: float = 40e-9  # [s] centre of the pulse
    rise: float = 3e-9  # [s] flat_top edge duration

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"pulse kind must be one of {KINDS}")
        if self.fwhm <= 0:
            raise ValueError("fwhm must be positive")
        if self.kind == "flat_top" and not (0 < self.rise <= self.fwhm):
            raise ValueError("flat_top needs 0 < rise <= fwhm")

    # ------------------------------------------------------------------ profile
    def __call__(self, t) -> np.ndarray:
        t = np.asarray(t, float)
        if self.kind == "gaussian":
            a = 4 * np.log(2) / self.fwhm**2
            return np.sqrt(a / np.pi) * np.exp(-a * (t - self.t_peak) ** 2)
        if self.kind == "sech2":
            tau = self.fwhm / _SECH_FWHM
            return 1 / (2 * tau * np.cosh((t - self.t_peak) / tau) ** 2)
        # flat_top: area = plateau + rise = fwhm, amplitude 1 / fwhm
        plateau = self.fwhm - self.rise
        t0 = self.t_peak - self.fwhm / 2 - self.rise / 2  # start of the rise
        x = t - t0
        y = np.zeros_like(t)
        up = (x >= 0) & (x < self.rise)
        y[up] = np.sin(np.pi * x[up] / (2 * self.rise)) ** 2
        flat = (x >= self.rise) & (x <= self.rise + plateau)
        y[flat] = 1.0
        dn = (x > self.rise + plateau) & (x <= 2 * self.rise + plateau)
        y[dn] = np.cos(np.pi * (x[dn] - self.rise - plateau) / (2 * self.rise)) ** 2
        return y / self.fwhm

    def scalar(self, t: float) -> float:
        """Fast scalar evaluation for the ODE right-hand side."""
        if self.kind == "gaussian":
            a = 4 * math.log(2) / self.fwhm**2
            return math.sqrt(a / math.pi) * math.exp(-a * (t - self.t_peak) ** 2)
        if self.kind == "sech2":
            tau = self.fwhm / _SECH_FWHM
            x = (t - self.t_peak) / tau
            return 0.0 if abs(x) > 350 else 1 / (2 * tau * math.cosh(x) ** 2)
        return float(self(np.array([t]))[0])

    # ------------------------------------------------------------------ support
    def window(self) -> tuple[float, float]:
        """Interval holding the pulse energy (outside it the profile is < 1e-12 of its
        energy for gaussian, < 1e-8 for sech2 and exactly 0 for flat_top)."""
        if self.kind == "gaussian":
            h = 3.0 * self.fwhm  # erfc(3 * 2 sqrt(ln 2)) ~ 2e-14
        elif self.kind == "sech2":
            h = 10.0 * self.fwhm / _SECH_FWHM
        else:
            h = self.fwhm / 2 + self.rise / 2
        return self.t_peak - h, self.t_peak + h

    def cumulative(self, t) -> np.ndarray:
        """``∫_{-inf}^t f`` (closed form)."""
        t = np.asarray(t, float)
        if self.kind == "gaussian":
            a = 4 * np.log(2) / self.fwhm**2
            return 0.5 * (1 + erf(np.sqrt(a) * (t - self.t_peak)))
        if self.kind == "sech2":
            tau = self.fwhm / _SECH_FWHM
            return 0.5 * (1 + np.tanh((t - self.t_peak) / tau))
        plateau = self.fwhm - self.rise
        t0 = self.t_peak - self.fwhm / 2 - self.rise / 2
        x = np.clip(t - t0, 0, 2 * self.rise + plateau)
        r = self.rise
        up = np.clip(x, 0, r)
        area = up / 2 - r / (2 * np.pi) * np.sin(np.pi * up / r)
        area = area + np.clip(x - r, 0, plateau)
        dn = np.clip(x - r - plateau, 0, r)
        area = area + dn / 2 + r / (2 * np.pi) * np.sin(np.pi * dn / r)
        return area / self.fwhm

    def tail_fraction(self, t_start: float, t_end: float) -> float:
        """Energy fraction of the pulse outside ``[t_start, t_end]``."""
        c = self.cumulative(np.array([t_start, t_end]))
        return float(1 - (c[1] - c[0]))

    def breakpoints(self) -> list[float]:
        """Times where the solver should not step across (profile kinks / peak)."""
        if self.kind == "flat_top":
            t0 = self.t_peak - self.fwhm / 2 - self.rise / 2
            p = self.fwhm - self.rise
            return [t0, t0 + self.rise, t0 + self.rise + p, t0 + 2 * self.rise + p]
        lo, hi = self.window()
        return [lo, self.t_peak, hi]
