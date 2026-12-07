"""Units: SI floats inside every engine, Pint only at the boundaries.

Configuration values may be plain numbers (already SI) or strings with units
(``"13.5 nm"``, ``"2 kW"``, ``"30 deg"``). :func:`to_si` converts them once,
when a config is read, and checks the dimension, so a wavelength given in
joules fails loudly instead of propagating.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import constants as C

H = C.h
HBAR = C.hbar
C0 = C.c
KB = C.k
E_CHARGE = C.e
EPS0 = C.epsilon_0
MU0 = C.mu_0
SIGMA_SB = C.Stefan_Boltzmann

EUV_WAVELENGTH = 13.5e-9


@lru_cache(maxsize=1)
def ureg():
    import pint

    return pint.UnitRegistry()


DIMENSIONS = {
    "length": "[length]",
    "time": "[time]",
    "power": "[power]",
    "energy": "[energy]",
    "angle": "",
    "dimensionless": "",
    "temperature": "[temperature]",
    "pressure": "[pressure]",
    "density": "[mass] / [length] ** 3",
    "dose": "[mass] / [time] ** 2",
    "diffusivity": "[length] ** 2 / [time]",
    "rate": "1 / [time]",
    "concentration": "1 / [length] ** 3",
    "rate_constant": "[length] ** 3 / [time]",
    "inverse_length": "1 / [length]",
    "velocity": "[length] / [time]",
}
SI_UNITS = {
    "length": "m",
    "time": "s",
    "power": "W",
    "energy": "J",
    "angle": "rad",
    "dimensionless": "",
    "temperature": "K",
    "pressure": "Pa",
    "density": "kg/m^3",
    "dose": "J/m^2",
    "diffusivity": "m^2/s",
    "rate": "1/s",
    "concentration": "1/m^3",
    "rate_constant": "m^3/s",
    "inverse_length": "1/m",
    "velocity": "m/s",
}


def to_si(value, kind: str) -> float | np.ndarray:
    """Number (assumed SI) or unit string/Quantity → SI float, with a dimension check."""
    if kind not in SI_UNITS:
        raise ValueError(f"unknown quantity kind {kind!r}")
    if isinstance(value, int | float | np.number):
        return float(value)
    if isinstance(value, list | tuple | np.ndarray):
        return np.array([to_si(v, kind) for v in value])
    u = ureg()
    q = u.Quantity(value) if isinstance(value, str) else value
    if kind == "angle":
        return float(q.to("rad").magnitude)
    if kind == "dimensionless":
        return float(q.to("").magnitude)
    if not q.check(DIMENSIONS[kind]):
        raise ValueError(f"{value!r} is not a {kind} (dimension {q.dimensionality})")
    return float(q.to(SI_UNITS[kind]).magnitude)


def photon_energy(wavelength: float) -> float:
    """E = h c / λ [J]."""
    return H * C0 / wavelength


def ev(energy_j: float) -> float:
    return energy_j / E_CHARGE
