"""EUV optical constants from the Henke / CXRO atomic scattering factors.

``periodictable.xsf`` tabulates the Henke f1, f2 factors (10 eV - 30 keV) and
returns ``n = 1 - delta - i beta``. This package uses the passive convention
``n~ = n + i kappa`` with time dependence ``exp(-i omega t)``, so ``kappa > 0``
attenuates: ``I(z) = I0 exp(-4 pi kappa z / lambda)``. The conversion is a
complex conjugate.

Densities are bulk values (g/cm^3). Thin-film densities can differ by a few
percent; they are an explicit input, never inferred. Tables are not
extrapolated: a wavelength outside the Henke range raises.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

HENKE_RANGE_M = (1239.84198e-9 / 30000.0, 1239.84198e-9 / 10.0)  # 30 keV .. 10 eV

# formula -> bulk density [g/cm^3]
DENSITIES = {
    "Mo": 10.22,
    "Si": 2.33,
    "Ru": 12.37,
    "MoSi2": 6.31,
    "B4C": 2.52,
    "SiO2": 2.20,
    "Sn": 7.31,
    "C": 2.20,
    "Nb": 8.57,
    "Ta": 16.65,
    "TaN": 14.3,
    "Ni": 8.90,
    "Cr": 7.19,
}


@dataclass(frozen=True)
class Material:
    """A homogeneous material: chemical formula and density, or a constant index."""

    name: str
    formula: str | None = None
    density: float | None = None  # g/cm^3
    constant: complex | None = None  # fixed n + i kappa (for tests and ideal media)

    def index(self, wavelength) -> np.ndarray:
        """Complex refractive index ``n + i kappa`` at ``wavelength`` [m]."""
        wl = np.asarray(wavelength, float)
        if self.constant is not None:
            return np.full(wl.shape, complex(self.constant))
        if np.any(wl < HENKE_RANGE_M[0]) or np.any(wl > HENKE_RANGE_M[1]):
            raise ValueError(
                f"{self.name}: wavelength outside the Henke table range (no extrapolation)"
            )
        return _henke(self.formula, float(self.density), tuple(np.atleast_1d(wl).ravel())).reshape(
            wl.shape
        )


@lru_cache(maxsize=512)
def _henke(formula: str, density: float, wl: tuple) -> np.ndarray:
    import periodictable.xsf as xsf

    n = xsf.index_of_refraction(formula, density=density, wavelength=np.array(wl) * 1e10)
    return np.conj(np.atleast_1d(n)).astype(complex)


VACUUM = Material("vacuum", constant=1.0 + 0j)


def material(name: str, density: float | None = None) -> Material:
    """Library material by formula (``"Mo"``, ``"Si"``, ``"MoSi2"``...) or ``"vacuum"``."""
    if name.lower() == "vacuum":
        return VACUUM
    if density is None:
        if name not in DENSITIES:
            raise ValueError(f"no default density for {name!r}; pass density= (g/cm^3)")
        density = DENSITIES[name]
    return Material(name, name, float(density))


def constant(name: str, n: complex) -> Material:
    return Material(name, constant=complex(n))


def delta_beta(m: Material, wavelength: float) -> tuple[float, float]:
    """``(delta, beta)`` with ``n~ = 1 - delta + i beta``."""
    n = complex(np.atleast_1d(m.index(wavelength))[0])
    return 1 - n.real, n.imag


def attenuation_length(m: Material, wavelength: float) -> float:
    """1/e intensity attenuation length ``lambda / (4 pi kappa)`` [m]."""
    return wavelength / (4 * np.pi * delta_beta(m, wavelength)[1])
