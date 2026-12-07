"""Planar thin-film stacks: complex reflection amplitude at any in-plane wavenumber.

Conventions: time dependence ``exp(-i omega t)``, fields ``∝ exp(i (k_x x + k_z z))``
with z pointing into the mask, complex index ``n + i kappa`` (``kappa > 0`` absorbs).
In layer j

``k_{z,j} = sqrt(n_j^2 k_0^2 - k_x^2)``  (branch with Im k_z >= 0, the decaying one),

and the Fresnel coefficient of the interface j -> j+1 is

``F = (Y_j - Y_{j+1}) / (Y_j + Y_{j+1})``, ``Y = k_z`` (TE, E along y) or
``Y = k_z / n^2`` (TM, H along y; the coefficient is that of the magnetic field).

The reflection amplitude is built from the substrate upwards (Parratt recursion),

``r_j = (F_j + r_{j+1} e^{2 i k_{z,j+1} d_{j+1}}) / (1 + F_j r_{j+1} e^{2 i k_{z,j+1} d_{j+1}})``,

which only ever multiplies by decaying exponentials, so it is stable for evanescent
orders and thick absorbing stacks. The phase is referred to the top surface.
``k_x`` may be an array (and larger than ``k_0``: the rigorous grating solver asks
for the response of evanescent diffraction orders too).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import minimize_scalar

from .materials import Material, material

LAMBDA0 = 13.5e-9
CRA = np.radians(6.0)  # chief-ray angle at the mask


@dataclass(frozen=True)
class Layer:
    material: Material
    thickness: float  # [m]


@dataclass(frozen=True)
class Stack:
    """Layers from the top (vacuum side) down, on a semi-infinite substrate."""

    layers: tuple[Layer, ...]
    substrate: Material = field(default_factory=lambda: material("SiO2"))

    @property
    def thickness(self) -> float:
        return float(sum(layer.thickness for layer in self.layers))

    def on_top(self, *layers: Layer) -> Stack:
        """A new stack with ``layers`` (top first) added above this one."""
        return replace(self, layers=tuple(layers) + self.layers)


def kz(n, kx, k0: float) -> np.ndarray:
    """``sqrt(n^2 k0^2 - kx^2)`` on the decaying branch (Im >= 0; Re >= 0 if real)."""
    q = np.sqrt(np.asarray(n, complex) ** 2 * k0**2 - np.asarray(kx, complex) ** 2)
    flip = (q.imag < 0) | ((q.imag == 0) & (q.real < 0))
    return np.where(flip, -q, q)


def reflection(stack: Stack, kx, wavelength: float = LAMBDA0, pol: str = "TE") -> np.ndarray:
    """Complex reflection amplitude of ``stack`` for incidence from vacuum at in-plane
    wavenumber(s) ``kx`` [1/m]. TE: of the electric field; TM: of the magnetic field."""
    if pol not in ("TE", "TM"):
        raise ValueError("pol must be 'TE' or 'TM'")
    k0 = 2 * np.pi / wavelength
    kx = np.asarray(kx, complex)
    ns = [1.0 + 0j] + [complex(layer.material.index(wavelength)) for layer in stack.layers]
    ns.append(complex(stack.substrate.index(wavelength)))
    ds = [layer.thickness for layer in stack.layers]
    kzs = [kz(n, kx, k0) for n in ns]
    Y = kzs if pol == "TE" else [q / n**2 for q, n in zip(kzs, ns, strict=True)]
    L = len(ds)
    fresnel = lambda j: (Y[j] - Y[j + 1]) / (Y[j] + Y[j + 1])  # noqa: E731
    r = fresnel(L)  # last interface: layer L -> substrate
    for j in range(L - 1, -1, -1):
        ph = np.exp(2j * kzs[j + 1] * ds[j])  # round trip through layer j+1
        F = fresnel(j)
        r = (F + r * ph) / (1 + F * r * ph)
    return r


def reflectance(
    stack: Stack, theta=0.0, wavelength: float = LAMBDA0, pol: str = "TE"
) -> np.ndarray:
    """Power reflectance at incidence angle ``theta`` [rad] (``pol``: TE, TM or 'avg')."""
    k0 = 2 * np.pi / wavelength
    kx = k0 * np.sin(np.asarray(theta, float))
    if pol == "avg":
        return 0.5 * (
            np.abs(reflection(stack, kx, wavelength, "TE")) ** 2
            + np.abs(reflection(stack, kx, wavelength, "TM")) ** 2
        )
    return np.abs(reflection(stack, kx, wavelength, pol)) ** 2


@dataclass(frozen=True)
class MaskBlank:
    """Mo/Si multilayer mirror with a capping layer (top layer of each bilayer: Si)."""

    period: float = 6.96e-9  # [m]
    gamma: float = 0.40  # Mo thickness / period
    bilayers: int = 40
    cap: str = "Ru"
    cap_thickness: float = 2.5e-9
    substrate: str = "SiO2"

    def stack(self) -> Stack:
        mo, si = material("Mo"), material("Si")
        d_mo, d_si = self.gamma * self.period, (1 - self.gamma) * self.period
        layers: list[Layer] = []
        if self.cap_thickness > 0:
            layers.append(Layer(material(self.cap), self.cap_thickness))
        for _ in range(self.bilayers):
            layers += [Layer(si, d_si), Layer(mo, d_mo)]
        return Stack(tuple(layers), material(self.substrate))

    def with_(self, **kw) -> MaskBlank:
        return replace(self, **kw)


def optimize_period(
    blank: MaskBlank, theta: float = CRA, wavelength: float = LAMBDA0
) -> tuple[float, float]:
    """Period that maximises the unpolarised reflectance at ``theta``; returns
    ``(period, reflectance)``."""
    guess = wavelength / (2 * np.cos(theta))

    def neg(d):
        return -float(reflectance(blank.with_(period=d).stack(), theta, wavelength, "avg"))

    res = minimize_scalar(
        neg, bounds=(0.97 * guess, 1.08 * guess), method="bounded", options={"xatol": 1e-14}
    )
    return float(res.x), float(-res.fun)


@dataclass(frozen=True)
class Absorber:
    """Absorber film stack on the cap (top first), e.g. a Ta-based layer."""

    materials: tuple[str, ...] = ("TaN",)
    thicknesses: tuple[float, ...] = (60e-9,)

    def layers(self) -> tuple[Layer, ...]:
        return tuple(
            Layer(material(m), t) for m, t in zip(self.materials, self.thicknesses, strict=True)
        )

    @property
    def thickness(self) -> float:
        return float(sum(self.thicknesses))
