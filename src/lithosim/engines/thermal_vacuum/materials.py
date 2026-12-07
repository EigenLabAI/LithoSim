"""Solid and gas property data.

Solids
------
Nominal room-temperature handbook / datasheet values. They are inputs, not
claims about a particular blank: replace them with measured data for real work.
The thermal strain of near-zero-expansion glasses is modelled with a linear
coefficient of thermal expansion (CTE) that crosses zero at ``t_zc``,

    alpha(T) = alpha0 + slope (T - t_zc),

so the free thermal strain relative to the reference temperature is the integral

    eps_th(T) = alpha0 (T - T_ref) + slope/2 [(T - t_zc)^2 - (T_ref - t_zc)^2].

For ordinary materials ``slope = 0`` and the strain is alpha0 (T - T_ref).

Gases
-----
Molar mass, the hard-sphere molecular diameter derived from viscosity (used for the
mean free path) and the dynamic viscosity at 293 K (used for viscous flow). EUV
photoabsorption cross sections come from the Henke/CXRO atomic scattering factors
(``periodictable``) as the sum over the atoms of a molecule, sigma = 2 r_e lambda f2
(the independent-atom approximation; molecular binding is ignored, which is accurate
far above absorption edges, as at 92 eV).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy import constants as C

R_E = C.physical_constants["classical electron radius"][0]
AMU = C.atomic_mass


@dataclass(frozen=True)
class Solid:
    """Isotropic linear-elastic solid with temperature-independent k, rho, c_p."""

    name: str
    k: float  # thermal conductivity [W/(m K)]
    rho: float  # density [kg/m^3]
    cp: float  # specific heat [J/(kg K)]
    E: float  # Young's modulus [Pa]
    nu: float  # Poisson's ratio
    alpha0: float  # CTE at t_zc (or the constant CTE) [1/K]
    slope: float = 0.0  # d alpha / dT [1/K^2]
    t_zc: float = 295.15  # zero-crossing (or expansion reference) temperature [K]
    note: str = ""

    @property
    def diffusivity(self) -> float:
        """Thermal diffusivity k / (rho c_p) [m^2/s]."""
        return self.k / (self.rho * self.cp)

    def alpha(self, T) -> np.ndarray:
        """Instantaneous CTE alpha(T) [1/K]."""
        return self.alpha0 + self.slope * (np.asarray(T, float) - self.t_zc)

    def thermal_strain(self, T, t_ref: float) -> np.ndarray:
        """Free thermal strain eps_th(T) relative to ``t_ref`` (exact integral of alpha)."""
        T = np.asarray(T, float)
        return self.alpha0 * (T - t_ref) + 0.5 * self.slope * (
            (T - self.t_zc) ** 2 - (t_ref - self.t_zc) ** 2
        )

    def lame(self) -> tuple[float, float]:
        """Lame constants (lambda, mu) [Pa]."""
        lam = self.E * self.nu / ((1 + self.nu) * (1 - 2 * self.nu))
        return lam, self.E / (2 * (1 + self.nu))

    def with_(self, **kw) -> Solid:
        return replace(self, **kw)


SOLIDS: dict[str, Solid] = {
    "ULE": Solid(
        "ULE",
        k=1.31,
        rho=2210.0,
        cp=767.0,
        E=67.6e9,
        nu=0.17,
        alpha0=0.0,
        slope=1.75e-9,
        t_zc=295.15,
        note="Corning ULE 7972 datasheet values; CTE slope typical, zero crossing set by the blank",
    ),
    "Zerodur": Solid(
        "Zerodur",
        k=1.46,
        rho=2530.0,
        cp=800.0,
        E=90.3e9,
        nu=0.243,
        alpha0=0.0,
        slope=2.5e-9,
        t_zc=295.15,
        note="SCHOTT Zerodur datasheet values; CTE slope illustrative",
    ),
    "fused silica": Solid(
        "fused silica",
        k=1.38,
        rho=2201.0,
        cp=740.0,
        E=72.7e9,
        nu=0.16,
        alpha0=0.55e-6,
        note="handbook values",
    ),
    "Si": Solid(
        "Si",
        k=148.0,
        rho=2329.0,
        cp=705.0,
        E=150e9,
        nu=0.22,
        alpha0=2.6e-6,
        note="handbook values; isotropic average of the anisotropic elastic constants",
    ),
    "Cu": Solid(
        "Cu", k=400.0, rho=8960.0, cp=385.0, E=120e9, nu=0.34, alpha0=16.5e-6, note="handbook"
    ),
    "Al6061": Solid(
        "Al6061",
        k=167.0,
        rho=2700.0,
        cp=896.0,
        E=68.9e9,
        nu=0.33,
        alpha0=23.6e-6,
        note="handbook",
    ),
}


def solid(name: str, **overrides) -> Solid:
    """Library solid by name, with optional field overrides (``t_zc=300.0``...)."""
    if name not in SOLIDS:
        raise ValueError(f"unknown solid {name!r}; choose from {sorted(SOLIDS)}")
    return SOLIDS[name].with_(**overrides) if overrides else SOLIDS[name]


@dataclass(frozen=True)
class Gas:
    name: str
    formula: str
    molar_mass: float  # [kg/mol]
    diameter: float  # hard-sphere diameter from viscosity [m]
    viscosity: float  # dynamic viscosity at 293 K [Pa s]

    @property
    def mass(self) -> float:
        """Molecular mass [kg]."""
        return self.molar_mass / C.Avogadro


# Diameters: kinetic-theory values from viscosity (as tabulated in vacuum texts such as
# O'Hanlon, A User's Guide to Vacuum Technology). Viscosities at 20 C, handbook values.
GASES: dict[str, Gas] = {
    "H2": Gas("H2", "H2", 2.016e-3, 2.75e-10, 8.8e-6),
    "He": Gas("He", "He", 4.003e-3, 2.18e-10, 19.6e-6),
    "H2O": Gas("H2O", "H2O", 18.015e-3, 4.60e-10, 9.7e-6),
    "N2": Gas("N2", "N2", 28.014e-3, 3.75e-10, 17.6e-6),
    "O2": Gas("O2", "O2", 31.998e-3, 3.61e-10, 20.4e-6),
    "Ar": Gas("Ar", "Ar", 39.948e-3, 3.64e-10, 22.3e-6),
    "CO": Gas("CO", "CO", 28.010e-3, 3.76e-10, 17.5e-6),
    "CO2": Gas("CO2", "CO2", 44.009e-3, 4.59e-10, 14.7e-6),
    "air": Gas("air", "N78O21Ar1", 28.97e-3, 3.72e-10, 18.2e-6),
}


def gas(name: str) -> Gas:
    if name not in GASES:
        raise ValueError(f"unknown gas {name!r}; choose from {sorted(GASES)}")
    return GASES[name]


def _atoms(formula: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", formula):
        out[el] = out.get(el, 0.0) + (float(n) if n else 1.0)
    return out


@lru_cache(maxsize=256)
def absorption_cross_section(formula: str, wavelength: float) -> float:
    """Photoabsorption cross section per molecule of ``formula`` [m^2] (Henke f2,
    independent atoms). Mixtures such as air go through :func:`gas_cross_section`."""
    import periodictable as pt

    wl_A = wavelength * 1e10
    f2 = 0.0
    for el, n in _atoms(formula).items():
        f2 += n * float(getattr(pt.elements, el).xray.scattering_factors(wavelength=wl_A)[1])
    return 2.0 * R_E * wavelength * f2


def gas_cross_section(name: str, wavelength: float) -> float:
    """Photoabsorption cross section per molecule of a library gas [m^2]."""
    if name == "air":
        return (
            0.78 * absorption_cross_section("N2", wavelength)
            + 0.21 * absorption_cross_section("O2", wavelength)
            + 0.01 * absorption_cross_section("Ar", wavelength)
        )
    return absorption_cross_section(gas(name).formula, wavelength)
