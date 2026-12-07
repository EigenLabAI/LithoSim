"""Tin droplet target and laser-target overlap.

The droplet is a sphere of liquid tin, ``m = 4 pi rho r^3 / 3``. A pre-pulse (not
simulated here) flattens and expands it; the main pulse then sees a target of
radius ``R`` that the model treats as a sphere whose projected disc intercepts the
laser.

The main laser has a Gaussian transverse profile ``I(rho) ∝ exp(-2 rho^2 / w^2)``
(``w`` is the 1/e^2 intensity radius). The power fraction falling on a disc of
radius ``R`` whose centre is offset by ``d`` from the beam axis is a Marcum Q
function, written here as the CDF of a non-central chi-squared variable with two
degrees of freedom:

``F(R, d) = P[chi'^2_2(lambda = (d / s)^2) <= (R / s)^2]``,  ``s = w / 2``,

which reduces to ``1 - exp(-2 R^2 / w^2)`` for a centred target.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import chndtr

from .common.units import N_A

SN_MOLAR_MASS = 118.710e-3  # kg/mol (IUPAC standard atomic weight)
SN_LIQUID_DENSITY = 6990.0  # kg/m^3, liquid tin near its melting point (CRC Handbook)
SN_ATOM_MASS = SN_MOLAR_MASS / N_A


@dataclass(frozen=True)
class Droplet:
    radius: float = 13.5e-6  # [m]
    density: float = SN_LIQUID_DENSITY  # [kg/m^3]
    position: tuple[float, float, float] = field(default=(0.0, 0.0, 0.0))  # [m]

    def __post_init__(self) -> None:
        if self.radius <= 0 or self.density <= 0:
            raise ValueError("droplet radius and density must be positive")

    @property
    def mass(self) -> float:
        return 4 * np.pi * self.density * self.radius**3 / 3

    @property
    def n_atoms(self) -> float:
        return self.mass / SN_ATOM_MASS


def beam_fraction(radius, offset, waist) -> np.ndarray:
    """Fraction of a Gaussian beam's power (1/e^2 radius ``waist``) on a disc of
    ``radius`` centred ``offset`` from the beam axis."""
    s = waist / 2
    x = (np.asarray(radius, float) / s) ** 2
    nc = (np.asarray(offset, float) / s) ** 2
    out = np.where(nc <= 0, -np.expm1(-x / 2), chndtr(x, 2.0, nc))
    return out if np.ndim(out) else float(out)


def beam_fraction_quadrature(radius: float, offset: float, waist: float, n: int = 801) -> float:
    """Independent check of :func:`beam_fraction`: direct 2-D quadrature of the
    Gaussian over the disc (polar grid centred on the disc)."""
    r = (np.arange(n) + 0.5) / n * radius
    th = (np.arange(2 * n) + 0.5) / (2 * n) * 2 * np.pi
    R, TH = np.meshgrid(r, th)
    x = R * np.cos(TH) + offset
    y = R * np.sin(TH)
    inten = 2 / (np.pi * waist**2) * np.exp(-2 * (x * x + y * y) / waist**2)
    return float(np.sum(inten * R) * (radius / n) * (2 * np.pi / (2 * n)))
