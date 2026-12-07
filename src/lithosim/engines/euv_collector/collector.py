"""EUV collector model: emission sampling, coated ellipsoidal mirror, power budget, IF output.

Pipeline (all powers in W, wavelengths in m)::

    source spectrum P_lambda  x  angular weight w(theta)  x  cell solid angle
      -> rays from F1 over the collector's acceptance band [beta_in, beta_out]
      -> exact hit, normal (optionally perturbed by a surface-figure map)
      -> multilayer reflectance R(lambda, theta_i), unpolarised (Parratt)
      -> reflected rays -> intermediate focus (IF) -> PupilSamples

The coating is either *uniform* (one period, optimised at normal incidence) or
*laterally graded*: the period follows the local incidence angle so that every
ring of the mirror peaks at the design wavelength. Gradings are computed per
ring by the same optimiser and tabulated as ``d(beta)``.

Power-budget closure is exact by construction and is checked: every emitted
watt ends up in one of ``escaped_forward``, ``central_hole``, ``beyond_rim``,
``coating_loss`` (absorbed or transmitted, 1 - R) or ``delivered_to_if``.

Surface-figure error: a normal displacement map ``dz(x, y)`` [m] on the mirror
tilts the normal by its tangential gradient (small-slope approximation) and
adds the optical path ``W = 2 dz cos(theta_i)``, i.e. a phase ``2 pi W / lambda``.
A normal tilt ``epsilon`` deflects the reflected ray by ``2 epsilon``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lithosim.engines.euv_collector.common.contracts import Meta, PupilSamples, SpectralSource

from .geometry import (
    Ellipsoid,
    incidence_angle,
    line_distance,
    monte_carlo,
    plane_hit,
    reflect,
    ring_quadrature,
)
from .multilayer import MultilayerDesign, optimize_period, realistic_mosi, reflectance

LAMBDA0 = 13.5e-9
INBAND = (LAMBDA0 * 0.99, LAMBDA0 * 1.01)  # 2 % bandwidth


# ----------------------------------------------------------------- source
def gaussian_source(
    total_w: float = 100.0,
    center: float = LAMBDA0,
    fwhm: float = 0.6e-9,
    lo: float = 12.5e-9,
    hi: float = 14.5e-9,
    n: int = 81,
    angular: str = "isotropic",
) -> SpectralSource:
    """Illustrative prescribed spectrum (not a tin-plasma model): Gaussian of ``fwhm``
    normalised so that ``∫ P dλ`` over the grid equals ``total_w`` (emitted into 4 pi)."""
    wl = np.linspace(lo, hi, n)
    g = np.exp(-4 * np.log(2) * (wl - center) ** 2 / fwhm**2)
    p = g / np.trapezoid(g, wl) * total_w
    ang = angular_weight(angular)
    s = SpectralSource(wl, p, ang, Meta("source", fidelity="analytic", producer="prescribed"))
    s.validate()
    return s


def angular_weight(kind: str = "isotropic", p: float = 0.0):
    """``w(theta)`` normalised over the sphere; ``theta`` from the source axis (+z).

    ``isotropic``: 1 / (4 pi). ``cosine``: emission brighter towards the
    collector, ``w ∝ 1 + p cos(theta')`` with theta' measured from -z (p in [0, 1)).
    """
    if kind == "isotropic":
        return lambda th: np.full(np.shape(th), 1 / (4 * np.pi))
    if kind == "cosine":
        return lambda th: (1 - p * np.cos(th)) / (4 * np.pi)
    raise ValueError(f"unknown angular distribution {kind!r}")


# ------------------------------------------------------------------ coating
@dataclass
class Coating:
    """Multilayer on the collector: uniform or graded with the local incidence angle."""

    design: MultilayerDesign = field(default_factory=realistic_mosi)
    graded: bool = True
    wavelength: float = LAMBDA0
    n_table: int = 24  # incidence-angle nodes of the grading table

    def __post_init__(self) -> None:
        self._d0 = optimize_period(self.design, self.wavelength, 0.0)[0]
        self._table: tuple[np.ndarray, np.ndarray] | None = None

    def table(self, theta_max: float) -> tuple[np.ndarray, np.ndarray]:
        """Optimal period versus incidence angle on ``[0, theta_max]``."""
        if self._table is None or self._table[0][-1] < theta_max - 1e-12:
            th = np.linspace(0, theta_max, self.n_table)
            d = np.array([optimize_period(self.design, self.wavelength, t)[0] for t in th])
            self._table = (th, d)
        return self._table

    def period(self, theta_i: np.ndarray) -> np.ndarray:
        if not self.graded:
            return np.full(np.shape(theta_i), self._d0)
        th, d = self.table(float(np.max(theta_i)) + 1e-9)
        return np.interp(theta_i, th, d)

    def reflectance(
        self, wavelength: np.ndarray, theta_i: np.ndarray, period=None, bins: int = 48
    ) -> np.ndarray:
        """``R`` of shape (n_rays, n_wavelength). Rays are grouped into ``bins`` of
        incidence angle (and period) to keep the multilayer solves few."""
        theta_i = np.asarray(theta_i)
        period = self.period(theta_i) if period is None else period
        edges = np.linspace(theta_i.min(), theta_i.max() + 1e-12, bins + 1)
        idx = np.clip(np.digitize(theta_i, edges) - 1, 0, bins - 1)
        out = np.empty((len(theta_i), len(wavelength)))
        for k in np.unique(idx):
            m = idx == k
            th_c = float(np.mean(theta_i[m]))
            d_c = float(np.mean(period[m]))
            st = self.design.with_(period=d_c).stack()
            out[m] = reflectance(st, wavelength, th_c)[None, :]
        return out


# --------------------------------------------------------------- figure error
@dataclass(frozen=True)
class FigureError:
    """Normal displacement ``dz(x, y)`` [m]: low-order terms over the aperture radius
    ``rho_max`` plus an optional uniform tilt (for validation)."""

    rho_max: float = 0.3
    astig: float = 0.0  # rms-like amplitude [m] of rho^2 cos(2 phi)
    coma: float = 0.0  # of (3 rho^3 - 2 rho) cos(phi)
    spherical: float = 0.0  # of 6 rho^4 - 6 rho^2 + 1
    tilt_x: float = 0.0  # slope [rad] of a linear dz = tilt_x * x

    def dz(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        r = np.hypot(x, y) / self.rho_max
        ph = np.arctan2(y, x)
        return (
            self.astig * r**2 * np.cos(2 * ph)
            + self.coma * (3 * r**3 - 2 * r) * np.cos(ph)
            + self.spherical * (6 * r**4 - 6 * r**2 + 1)
            + self.tilt_x * x
        )

    def grad(self, x: np.ndarray, y: np.ndarray, h: float = 1e-6) -> np.ndarray:
        gx = (self.dz(x + h, y) - self.dz(x - h, y)) / (2 * h)
        gy = (self.dz(x, y + h) - self.dz(x, y - h)) / (2 * h)
        return np.c_[gx, gy, np.zeros_like(gx)]

    @property
    def zero(self) -> bool:
        return not any((self.astig, self.coma, self.spherical, self.tilt_x))


# ----------------------------------------------------------------- collector
def trapezoid_weights(x: np.ndarray) -> np.ndarray:
    """Weights ``w`` with ``sum(f * w) == trapezoid(f, x)``."""
    if len(x) == 1:
        return np.ones(1)
    w = np.zeros(len(x))
    dx = np.diff(x)
    w[:-1] += dx / 2
    w[1:] += dx / 2
    return w


def band_weights(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Weights ``w`` with ``sum(f * w)`` equal to the integral over ``[lo, hi]`` of the
    piecewise-linear interpolant of ``f`` on the nodes ``x``.

    Summing the full trapezoid weights of the nodes inside the band is not that
    integral: an edge node also carries the half interval outside the band, which on a
    grid that is coarse next to the band overstates the band by several per cent. Here
    every interval contributes only the part of it that lies in the band, so the result
    does not depend on where the nodes fall. A single node (a line source) counts in
    full when it lies in the band."""
    x = np.asarray(x, float)
    if x.size == 1:
        return np.array([1.0 if lo <= x[0] <= hi else 0.0])
    w = np.zeros(x.size)
    a, b = x[:-1], x[1:]
    left, right = np.maximum(a, lo), np.minimum(b, hi)
    ok = right > left
    h = (b - a)[ok]
    l, r, a = left[ok], right[ok], a[ok]
    # integrals of the two hat functions of each interval over [l, r]
    up = ((r - a) ** 2 - (l - a) ** 2) / (2 * h)
    idx = np.flatnonzero(ok)
    np.add.at(w, idx + 1, up)
    np.add.at(w, idx, (r - l) - up)
    return w


@dataclass
class CollectorDesign:
    ellipsoid: Ellipsoid = field(default_factory=lambda: Ellipsoid(1.0, 0.2))
    beta_in: float = np.radians(8.0)  # central hole half-angle
    beta_out: float = np.radians(75.0)  # rim
    coating: Coating = field(default_factory=Coating)
    figure: FigureError = field(default_factory=FigureError)

    @property
    def solid_angle(self) -> float:
        return float(2 * np.pi * (np.cos(self.beta_in) - np.cos(self.beta_out)))

    def describe(self) -> dict:
        from .geometry import directions

        E = self.ellipsoid
        u = directions(np.array([self.beta_in, self.beta_out]), np.zeros(2))
        p = E.hit(u)
        d = reflect(u, E.normal(p))
        th = incidence_angle(u, E.normal(p))
        if_half = np.degrees(np.arccos(d[:, 2]))
        return {
            "L_m": E.L,
            "vertex_distance_m": E.v,
            "semi_axes_m": [E.a, E.b],
            "inner_diameter_m": float(2 * np.hypot(*p[0, :2])),
            "outer_diameter_m": float(2 * np.hypot(*p[1, :2])),
            "solid_angle_sr": self.solid_angle,
            "fraction_of_2pi": self.solid_angle / (2 * np.pi),
            "incidence_deg": [float(np.degrees(t)) for t in th],
            "if_cone_half_angle_deg": [float(a) for a in if_half],
            "if_na": float(np.sin(np.radians(if_half.max()))),
        }


@dataclass
class CollectorResult:
    budget: dict  # W per category (spectrally integrated) and in-band versions
    efficiency: dict
    pupil: PupilSamples
    rays: dict  # per-ray geometry for plots
    design: dict


def trace(
    design: CollectorDesign,
    source: SpectralSource,
    n_beta: int = 60,
    n_phi: int = 72,
    sampling: str = "quadrature",
    seed: int = 0,
) -> CollectorResult:
    """Trace the source through the collector and close the power budget."""
    E = design.ellipsoid
    wl = np.asarray(source.wavelength)
    wts = trapezoid_weights(wl)  # sum(P * wts) == ∫ P dλ exactly
    P_nodes = source.power * wts  # W per node, emitted into 4 pi
    # share of each node's power that lies in the 2 % band (exact for the interpolant)
    inband = band_weights(wl, *INBAND) / np.where(wts > 0, wts, 1.0)

    if sampling == "quadrature":
        u, dO, beta, phi = ring_quadrature(design.beta_in, design.beta_out, n_beta, n_phi)
    else:
        u, dO, beta, phi = monte_carlo(
            design.beta_in, design.beta_out, n_beta * n_phi, np.random.default_rng(seed)
        )
    theta_src = np.pi - beta  # polar angle from +z
    w = source.angular(theta_src) * dO  # fraction of the emitted power per ray
    P_in = w[:, None] * P_nodes[None, :]  # (n_rays, n_wl) W incident on the mirror

    p = E.hit(u)
    n = E.normal(p)
    if not design.figure.zero:
        g = design.figure.grad(p[:, 0], p[:, 1])
        gt = g - np.sum(g * n, axis=1, keepdims=True) * n
        n = n - gt
        n /= np.linalg.norm(n, axis=1, keepdims=True)
    th_i = incidence_angle(u, n)
    d = reflect(u, n)
    period = design.coating.period(th_i)
    R = design.coating.reflectance(wl, th_i, period)
    P_out = P_in * R
    dz = design.figure.dz(p[:, 0], p[:, 1]) if not design.figure.zero else np.zeros(len(p))
    W = 2 * dz * np.cos(th_i)
    phase = 2 * np.pi * W[:, None] / wl[None, :]

    # budget over the full sphere: the collector band is traced; the rest is analytic
    total = float(P_nodes.sum())
    ang = source.angular

    def band_fraction(b0, b1):  # ∫ w dΩ for beta in [b0, b1] (beta from -z)
        from scipy.integrate import quad

        if b1 <= b0:
            return 0.0
        f = lambda b: float(np.asarray(ang(np.pi - b))) * 2 * np.pi * np.sin(b)
        return float(quad(f, b0, b1, epsabs=1e-14, epsrel=1e-13)[0])

    f_hole = band_fraction(0.0, design.beta_in)
    f_rim = band_fraction(design.beta_out, np.pi / 2)
    f_fwd = band_fraction(np.pi / 2, np.pi)
    incident = float(P_in.sum())
    delivered = float(P_out.sum())
    budget = {
        "emitted": total,
        "escaped_forward": f_fwd * total,
        "central_hole": f_hole * total,
        "beyond_rim": f_rim * total,
        "incident_on_mirror": incident,
        "coating_loss": incident - delivered,
        "delivered_to_if": delivered,
    }
    budget["closure_residual"] = (
        budget["emitted"]
        - budget["escaped_forward"]
        - budget["central_hole"]
        - budget["beyond_rim"]
        - budget["incident_on_mirror"]
    )
    inb_total = float((P_nodes * inband).sum())
    inb_del = float((P_out * inband).sum())
    inb_inc = float((P_in * inband).sum())
    efficiency = {
        "geometric_4pi": incident / total,
        "geometric_2pi": incident / total * 2,
        "mean_reflectance": delivered / incident,
        "inband_mean_reflectance": inb_del / inb_inc if inb_inc else np.nan,
        "inband_delivered_W": inb_del,
        "inband_emitted_W": inb_total,
        "inband_ce_2pi": inb_del / (inb_total / 2) if inb_total else np.nan,
    }
    # rays at the IF plane (z = L)
    q = plane_hit(p, d, E.L)
    miss = line_distance(p, d, E.f2)
    pupil = PupilSamples(
        position=q - E.f2[None, :],
        direction=d,
        power=P_out,
        wavelength=wl,
        phase=phase,
        meta=Meta("if", fidelity="reduced", producer="collector"),
    )
    pupil.validate()
    rays = {
        "hit": p,
        "normal": n,
        "beta": beta,
        "phi": phi,
        "theta_i": th_i,
        "period": period,
        "R_inband": ((P_out * inband).sum(1) / np.maximum((P_in * inband).sum(1), 1e-300)),
        "if_angle": np.arccos(np.clip(d[:, 2], -1, 1)),
        "miss": miss,
        "weight": w,
        "W": W,
    }
    return CollectorResult(budget, efficiency, pupil, rays, design.describe())


def if_spot(res: CollectorResult) -> dict:
    """Power-weighted centroid and RMS radius of the rays in the IF plane."""
    q = res.pupil.position[:, :2]
    wgt = res.pupil.power.sum(1)
    c = (q * wgt[:, None]).sum(0) / wgt.sum()
    r2 = (((q - c) ** 2).sum(1) * wgt).sum() / wgt.sum()
    return {
        "centroid_m": c,
        "rms_radius_m": float(np.sqrt(r2)),
        "max_miss_m": float(res.rays["miss"].max()),
    }


def if_angular_profile(res: CollectorResult, bins: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """In-band power per unit solid angle versus cone angle at the IF [W/sr]."""
    wl = np.asarray(res.pupil.wavelength)
    wts = trapezoid_weights(wl)
    inb = band_weights(wl, *INBAND) / np.where(wts > 0, wts, 1.0)
    a = res.rays["if_angle"]
    pw = (res.pupil.power * inb).sum(1)
    edges = np.linspace(0, a.max() * 1.05, bins + 1)
    h, _ = np.histogram(a, edges, weights=pw)
    dOm = 2 * np.pi * (np.cos(edges[:-1]) - np.cos(edges[1:]))
    return (edges[:-1] + edges[1:]) / 2, h / dOm
