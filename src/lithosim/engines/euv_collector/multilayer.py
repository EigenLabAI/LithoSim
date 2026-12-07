"""Thin-film multilayer optics for EUV mirrors.

Conventions
-----------
Time dependence ``exp(-i omega t)``; complex index ``n~ = n + i kappa`` with
``kappa >= 0`` (passive). In layer ``j`` the normal wavenumber is

    k_z,j = k0 sqrt(n~_j^2 - (n~_0 sin theta_0)^2),

taking the branch with ``Im k_z >= 0`` (decaying downwards; ``Re >= 0`` when
lossless), so evanescent and absorbing fields never grow.

Tangential-field admittances (in units of the vacuum admittance):

* s polarisation: ``Y = n~ cos theta = k_z / k0``
* p polarisation: ``Y = n~ / cos theta = n~^2 k0 / k_z``

Two independent solvers are provided:

1. **Characteristic matrices** (Macleod)::

       M_j = [[cos d_j, -i sin d_j / Y_j], [-i Y_j sin d_j, cos d_j]],  d_j = k_z,j t_j
       [B, C]^T = (prod_j M_j) [1, Y_s]^T,   Y_in = C / B
       r = (Y_0 - Y_in) / (Y_0 + Y_in),  R = |r|^2
       T = 4 Re(Y_0) Re(Y_s) / |Y_0 B + C|^2,  A = 1 - R - T

   (The signs differ from Macleod's ``exp(+i omega t)`` textbook form because
   of the time convention; both give the same ``R`` and ``T``.)

2. **Parratt recursion** from the substrate up, with Fresnel coefficients
   ``r_j = (Y_j - Y_j+1) / (Y_j + Y_j+1)`` multiplied by the Névot–Croce
   roughness factor ``exp(-2 k_z,j k_z,j+1 sigma_j^2)``::

       R_j = (r_j + R_j+1 e^{2 i d_j+1}) / (1 + r_j R_j+1 e^{2 i d_j+1})

A third, energy-based check integrates the absorbed power density
``k0^2 Im(n~^2) |E|^2 / Re(k_z,0)`` through every layer (s polarisation) and
compares ``R + T + sum A_j`` with 1.

All functions broadcast over wavelength and angle arrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .materials import VACUUM, Material, material

POLARISATIONS = ("s", "p", "unpolarized")


@dataclass(frozen=True)
class Layer:
    material: Material
    thickness: float  # [m]
    roughness: float = 0.0  # rms roughness of the interface on TOP of this layer [m]


@dataclass(frozen=True)
class Stack:
    """Layers listed from the top (ambient side) to the bottom (substrate side)."""

    layers: tuple[Layer, ...]
    substrate: Material = field(default_factory=lambda: material("Si"))
    ambient: Material = VACUUM
    substrate_roughness: float = 0.0

    @property
    def thickness(self) -> float:
        return float(sum(L.thickness for L in self.layers))

    def indices(self, wavelength) -> list[np.ndarray]:
        """Complex indices of ambient, every layer and the substrate."""
        mats = [self.ambient, *(L.material for L in self.layers), self.substrate]
        cache: dict[str, np.ndarray] = {}
        out = []
        for m in mats:
            key = m.name
            if key not in cache:
                cache[key] = m.index(wavelength)
            out.append(cache[key])
        return out

    def roughness(self) -> list[float]:
        """sigma of interfaces 0..N (ambient/first layer ... last layer/substrate)."""
        return [L.roughness for L in self.layers] + [self.substrate_roughness]

    def with_roughness(self, sigma: float) -> Stack:
        return replace(
            self,
            layers=tuple(replace(L, roughness=sigma) for L in self.layers),
            substrate_roughness=sigma,
        )


# ---------------------------------------------------------------- helpers
def kz(n: np.ndarray, n0_sin: np.ndarray, k0: np.ndarray) -> np.ndarray:
    """Normal wavenumber with the decaying (passive) branch."""
    q = np.sqrt((n.astype(complex) ** 2 - n0_sin**2).astype(complex))
    flip = (q.imag < 0) | ((np.abs(q.imag) < 1e-15) & (q.real < 0))
    q = np.where(flip, -q, q)
    return k0 * q


def admittance(n: np.ndarray, k_z: np.ndarray, k0: np.ndarray, pol: str) -> np.ndarray:
    if pol == "s":
        return k_z / k0
    if pol == "p":
        return n**2 * k0 / k_z
    raise ValueError("pol must be 's' or 'p'")


def _setup(stack: Stack, wavelength, theta):
    wl, th = np.broadcast_arrays(np.asarray(wavelength, float), np.asarray(theta, float))
    k0 = 2 * np.pi / wl
    ns = [np.broadcast_to(n, wl.shape) for n in stack.indices(wl)]
    n0_sin = ns[0] * np.sin(th)
    kzs = [kz(n, n0_sin, k0) for n in ns]
    return wl, k0, ns, kzs


# ---------------------------------------------------------------- solvers
def matrix_solve(stack: Stack, wavelength, theta=0.0, pol: str = "s") -> dict:
    """Characteristic-matrix solution (ideal, smooth interfaces).

    Returns complex ``r`` and ``R``, ``T``, ``A`` (arrays broadcast over
    ``wavelength`` and ``theta``).
    """
    if pol == "unpolarized":
        s, p = (
            matrix_solve(stack, wavelength, theta, "s"),
            matrix_solve(stack, wavelength, theta, "p"),
        )
        return {k: (s[k] + p[k]) / 2 for k in ("R", "T", "A")}
    wl, k0, ns, kzs = _setup(stack, wavelength, theta)
    Y = [admittance(n, q, k0, pol) for n, q in zip(ns, kzs, strict=True)]
    B = np.ones(wl.shape, complex)
    Cc = Y[-1].astype(complex)
    for j in range(len(stack.layers) - 1, -1, -1):
        d = kzs[j + 1] * stack.layers[j].thickness
        c, s = np.cos(d), np.sin(d)
        Yj = Y[j + 1]
        B, Cc = c * B - 1j * s / Yj * Cc, -1j * Yj * s * B + c * Cc
    Y0 = Y[0]
    r = (Y0 * B - Cc) / (Y0 * B + Cc)
    R = np.abs(r) ** 2
    T = 4 * Y0.real * Y[-1].real / np.abs(Y0 * B + Cc) ** 2
    return {"r": r, "R": R, "T": T, "A": 1 - R - T}


def parratt(stack: Stack, wavelength, theta=0.0, pol: str = "s") -> np.ndarray:
    """Complex amplitude reflectance by Parratt's recursion with Névot–Croce roughness."""
    if pol == "unpolarized":
        raise ValueError("use reflectance(...) for unpolarised light")
    wl, k0, ns, kzs = _setup(stack, wavelength, theta)
    Y = [admittance(n, q, k0, pol) for n, q in zip(ns, kzs, strict=True)]
    sig = stack.roughness()
    N = len(stack.layers)

    def fresnel(j):  # interface between medium j and j+1 (0 = ambient)
        r = (Y[j] - Y[j + 1]) / (Y[j] + Y[j + 1])
        if sig[j]:
            r = r * np.exp(-2 * kzs[j] * kzs[j + 1] * sig[j] ** 2)
        return r

    Rr = fresnel(N)
    for j in range(N - 1, -1, -1):
        ph = np.exp(2j * kzs[j + 1] * stack.layers[j].thickness)
        rj = fresnel(j)
        Rr = (rj + Rr * ph) / (1 + rj * Rr * ph)
    return Rr


def reflectance(stack: Stack, wavelength, theta=0.0, pol: str = "unpolarized") -> np.ndarray:
    """Specular intensity reflectance ``R`` (Parratt, includes interface roughness)."""
    if pol == "unpolarized":
        return (
            np.abs(parratt(stack, wavelength, theta, "s")) ** 2
            + np.abs(parratt(stack, wavelength, theta, "p")) ** 2
        ) / 2
    return np.abs(parratt(stack, wavelength, theta, pol)) ** 2


def absorption_profile(
    stack: Stack, wavelength: float, theta: float = 0.0, samples: int = 64
) -> dict:
    """Absorbed fraction per layer from the field integral (s polarisation, smooth stack).

    The tangential fields at the top of each layer follow from the
    characteristic matrices; inside the layer ``E(z) = a e^{ikz z} + b e^{-ikz z}``
    is integrated with Simpson's rule. Normalised to a unit incident field.
    """
    from scipy.integrate import simpson

    wl, k0, ns, kzs = _setup(stack, wavelength, theta)
    k0, ns, kzs = float(k0), [complex(n) for n in ns], [complex(q) for q in kzs]
    Y = [q / k0 for q in kzs]
    # fields at the top of the stack for unit transmitted amplitude (E=1, H=Y_s at substrate top)
    E, H = 1.0 + 0j, Y[-1]
    tops = []
    for j in range(len(stack.layers) - 1, -1, -1):
        d = kzs[j + 1] * stack.layers[j].thickness
        c, s = np.cos(d), np.sin(d)
        E, H = c * E - 1j * s / Y[j + 1] * H, -1j * Y[j + 1] * s * E + c * H
        tops.append((E, H))
    tops = tops[::-1]  # tops[j] = (E, H) at the top of layer j
    a_inc = (E + H / Y[0]) / 2  # incident amplitude in the ambient
    absorbed = []
    for j, L in enumerate(stack.layers):
        Et, Ht = tops[j][0] / a_inc, tops[j][1] / a_inc
        q, Yj = kzs[j + 1], Y[j + 1]
        a, b = (Et + Ht / Yj) / 2, (Et - Ht / Yj) / 2
        z = np.linspace(0, L.thickness, 2 * samples + 1)
        Ez = a * np.exp(1j * q * z) + b * np.exp(-1j * q * z)
        dens = k0**2 * (ns[j + 1] ** 2).imag * np.abs(Ez) ** 2 / kzs[0].real
        absorbed.append(float(simpson(dens, x=z)))
    sol = matrix_solve(stack, wavelength, theta, "s")
    return {
        "layers": np.array(absorbed),
        "R": float(sol["R"]),
        "T": float(sol["T"]),
        "closure": float(sol["R"] + sol["T"] + np.sum(absorbed) - 1),
    }


# ---------------------------------------------------------------- designs
@dataclass(frozen=True)
class MultilayerDesign:
    """A periodic EUV multilayer, e.g. Mo/Si.

    ``period`` [m], ``gamma`` = absorber (``bottom``) fraction of the period,
    ``n_periods``; optional interlayers (Mo-on-Si and Si-on-Mo) that replace
    half of their thickness from each neighbour so the period is unchanged; a
    capping layer; one rms roughness for every interface.
    """

    period: float = 6.9e-9
    gamma: float = 0.4
    n_periods: int = 40
    top: str = "Si"  # spacer
    bottom: str = "Mo"  # absorber
    interlayer: str | None = None  # e.g. "MoSi2"
    il_bottom_on_top: float = 0.0  # Mo deposited on Si [m]
    il_top_on_bottom: float = 0.0  # Si deposited on Mo [m]
    cap: str | None = None
    cap_thickness: float = 0.0
    roughness: float = 0.0
    substrate: str = "Si"

    def stack(self) -> Stack:
        tb = self.gamma * self.period
        tt = self.period - tb
        il1, il2 = self.il_top_on_bottom, self.il_bottom_on_top
        if self.interlayer is None:
            il1 = il2 = 0.0
        t_top = tt - (il1 + il2) / 2
        t_bot = tb - (il1 + il2) / 2
        if t_top <= 0 or t_bot <= 0:
            raise ValueError("interlayers thicker than the layers they replace")
        T, Bm = material(self.top), material(self.bottom)
        I = material(self.interlayer) if self.interlayer else None
        sig = self.roughness
        layers: list[Layer] = []
        if self.cap:
            layers.append(Layer(material(self.cap), self.cap_thickness, sig))
        for _ in range(self.n_periods):
            layers.append(Layer(T, t_top, sig))
            if I is not None and il1 > 0:
                layers.append(Layer(I, il1, sig))
            layers.append(Layer(Bm, t_bot, sig))
            if I is not None and il2 > 0:
                layers.append(Layer(I, il2, sig))
        return Stack(tuple(layers), material(self.substrate), VACUUM, sig)

    def with_(self, **kw) -> MultilayerDesign:
        return replace(self, **kw)


def ideal_mosi(**kw) -> MultilayerDesign:
    """Sharp-interface Mo/Si, 40 periods, Γ = 0.4."""
    return MultilayerDesign(**kw)


def realistic_mosi(**kw) -> MultilayerDesign:
    """Mo/Si with MoSi2 interlayers (Mo-on-Si 1.0 nm, Si-on-Mo 0.5 nm), 0.3 nm roughness and
    a 2 nm Ru cap: illustrative literature-scale values, not a vendor recipe."""
    base = dict(
        interlayer="MoSi2",
        il_bottom_on_top=1.0e-9,
        il_top_on_bottom=0.5e-9,
        cap="Ru",
        cap_thickness=2.0e-9,
        roughness=0.3e-9,
    )
    base.update(kw)
    return MultilayerDesign(**base)


def bragg_period(
    wavelength: float, theta: float, design: MultilayerDesign, order: int = 1
) -> float:
    """Period from the refraction-corrected Bragg law.

    ``m lambda = 2 d cos(theta) sqrt(1 - 2 delta_bar / cos^2 theta)``, with
    ``delta_bar`` the thickness-weighted mean decrement of the period.
    """
    from .materials import delta_beta

    dt = delta_beta(material(design.top), wavelength)[0]
    db = delta_beta(material(design.bottom), wavelength)[0]
    dbar = design.gamma * db + (1 - design.gamma) * dt
    c = np.cos(theta)
    return order * wavelength / (2 * c * np.sqrt(1 - 2 * dbar / c**2))


def optimize_period(
    design: MultilayerDesign,
    wavelength: float,
    theta: float = 0.0,
    pol: str = "unpolarized",
    span: float = 0.05,
) -> tuple[float, float]:
    """Period maximising ``R(wavelength, theta)``; returns ``(period, R_max)``."""
    from scipy.optimize import minimize_scalar

    d0 = bragg_period(wavelength, theta, design)
    f = lambda d: -float(reflectance(design.with_(period=d).stack(), wavelength, theta, pol))
    res = minimize_scalar(
        f, bounds=(d0 * (1 - span), d0 * (1 + span)), method="bounded", options={"xatol": 1e-14}
    )
    return float(res.x), -float(res.fun)


def optimize_gamma(
    design: MultilayerDesign, wavelength: float, theta: float = 0.0, pol: str = "unpolarized"
) -> tuple[float, float, float]:
    """Joint optimum of ``gamma`` (outer, bounded) and period (inner); ``(gamma, period, R)``."""
    from scipy.optimize import minimize_scalar

    def f(g):
        return -optimize_period(design.with_(gamma=g), wavelength, theta, pol)[1]

    res = minimize_scalar(f, bounds=(0.2, 0.6), method="bounded", options={"xatol": 1e-4})
    d, R = optimize_period(design.with_(gamma=res.x), wavelength, theta, pol)
    return float(res.x), d, R


def bandwidth(stack: Stack, wavelength: np.ndarray, theta: float = 0.0) -> dict:
    """Peak reflectance, peak wavelength and FWHM of ``R(lambda)`` on a dense grid."""
    R = reflectance(stack, wavelength, theta)
    i = int(np.argmax(R))
    half = R[i] / 2
    above = np.flatnonzero(R >= half)
    lo, hi = above[0], above[-1]

    # linear interpolation of the half-maximum crossings
    def cross(a, b):
        return wavelength[a] + (half - R[a]) * (wavelength[b] - wavelength[a]) / (R[b] - R[a])

    wl_lo = cross(lo - 1, lo) if lo > 0 else wavelength[0]
    wl_hi = cross(hi, hi + 1) if hi < len(R) - 1 else wavelength[-1]
    return {"R_peak": float(R[i]), "wl_peak": float(wavelength[i]), "fwhm": float(wl_hi - wl_lo)}
