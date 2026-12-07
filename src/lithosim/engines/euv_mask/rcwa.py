"""Rigorous coupled-wave analysis of a one-dimensional absorber grating on a mirror.

The mask is periodic along x with period ``p`` and invariant along y. A plane wave
arrives from vacuum in the x-z plane at angle ``theta`` (classical mount). Inside
every layer the field is a sum of the diffraction orders

``k_{x,m} = k_0 sin(theta) + 2 pi m / p``,  ``m = -N .. N``,

and Maxwell's equations become, with ``z' = k_0 z``, ``K = diag(k_{x,m} / k_0)`` and
the Toeplitz matrices ``E = [[eps]]``, ``E_inv = [[1 / eps]]`` of the permittivity's
Fourier coefficients:

* TE (E along y):  ``d^2 S / dz'^2 = (K^2 - E) S``;
* TM (H along y):  ``d^2 U / dz'^2 = E_inv^{-1} (K E^{-1} K - 1) U``
  (Li's Fourier factorisation rules, which make TM converge for absorbing lines).

With the eigen-decomposition ``W Q^2 W^{-1}`` of the right-hand matrix, the field
``F`` (E_y or H_y) and its tangential partner ``G`` (∝ H_x or E_x) in a layer are

``F = W (e^{-Q z'} a + e^{Q (z' - d')} b)``,  ``G = V (e^{-Q z'} a - e^{Q (z' - d')} b)``,
``V = W (iQ)`` (TE) or ``E_inv W (iQ)`` (TM),

with ``Re Q >= 0`` so that only decaying exponentials ever appear (the enhanced
transmittance-matrix recursion of Moharam et al. 1995). The multilayer mirror under
the grating is homogeneous in x, so each order reflects from it on its own with the
planar coefficient ``r_ML(k_{x,m})``; that diagonal matrix starts the recursion, which
then climbs through the grating layers to the vacuum above.

Reference plane for phases: the top surface of the topmost grating layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import eig, solve

from .multilayer import LAMBDA0, Absorber, MaskBlank, Stack, kz, reflection


@dataclass(frozen=True)
class GratingLayer:
    """One slab: lines of index ``n_line`` on ``segments`` (start, end as fractions of
    the period, 0 <= start < end <= 1), ``n_space`` elsewhere."""

    thickness: float
    n_line: complex
    segments: tuple[tuple[float, float], ...]
    n_space: complex = 1.0 + 0j

    def __post_init__(self) -> None:
        last = 0.0
        for a, b in self.segments:
            if not (0 <= a < b <= 1) or a < last - 1e-15:
                raise ValueError("segments must be ordered, disjoint fractions of the period")
            last = b

    @property
    def fill(self) -> float:
        return float(sum(b - a for a, b in self.segments))


def indicator_coefficients(segments, h: np.ndarray) -> np.ndarray:
    """Fourier coefficients ``(1/p) ∫ 1_seg(x) e^{-2 pi i h x / p} dx`` at integer ``h``."""
    h = np.asarray(h)
    out = np.zeros(h.shape, complex)
    nz = h != 0
    for a, b in segments:
        out[~nz] += b - a
        hh = h[nz]
        out[nz] += (np.exp(-2j * np.pi * hh * a) - np.exp(-2j * np.pi * hh * b)) / (2j * np.pi * hh)
    return out


def toeplitz(layer: GratingLayer, N: int, inverse: bool = False) -> np.ndarray:
    """``[[eps]]`` (or ``[[1/eps]]``) for orders -N..N."""
    e_l, e_s = layer.n_line**2, layer.n_space**2
    if inverse:
        e_l, e_s = 1 / e_l, 1 / e_s
    h = np.arange(-2 * N, 2 * N + 1)
    c = (e_l - e_s) * indicator_coefficients(layer.segments, h)
    c[2 * N] += e_s
    idx = np.arange(2 * N + 1)
    return c[(idx[:, None] - idx[None, :]) + 2 * N]


@dataclass
class Orders:
    """Reflected diffraction orders of one solve."""

    m: np.ndarray  # order indices
    amplitude: np.ndarray  # complex amplitudes (E_y for TE, H_y for TM), unit incident
    efficiency: np.ndarray  # power fractions (0 for evanescent orders)
    alpha: np.ndarray  # direction cosines sin(theta_m) = sin(theta) + m lambda / p
    pol: str
    period: float
    wavelength: float
    theta: float

    def order(self, m: int) -> complex:
        return complex(self.amplitude[int(np.flatnonzero(self.m == m)[0])])

    @property
    def total(self) -> float:
        return float(self.efficiency.sum())


def solve_grating(
    period: float,
    layers: list[GratingLayer],
    below,
    theta: float = 0.0,
    wavelength: float = LAMBDA0,
    pol: str = "TE",
    harmonics: int = 20,
) -> Orders:
    """Reflected orders of ``layers`` (top first) above a mirror.

    ``below(kx) -> r``: complex reflection amplitude of whatever lies under the
    grating for each in-plane wavenumber (for example a multilayer via
    :func:`euv_mask.multilayer.reflection`, or a constant for an ideal mirror).
    """
    if pol not in ("TE", "TM"):
        raise ValueError("pol must be 'TE' or 'TM'")
    N = int(harmonics)
    k0 = 2 * np.pi / wavelength
    m = np.arange(-N, N + 1)
    kx = k0 * np.sin(theta) + 2 * np.pi * m / period
    Kn = kx / k0
    K = np.diag(Kn)
    V0 = kz(1.0, kx, k0) / k0  # vacuum: G = V0 F for a down-going wave (both polarisations)
    I = np.eye(2 * N + 1)

    r_b = np.asarray(below(kx), complex)
    P = np.diag(1 + r_b)
    Qm = np.diag(V0 * (1 - r_b))

    for layer in reversed(layers):
        E = toeplitz(layer, N)
        if pol == "TE":
            lam, W = eig(K @ K - E)
            pre = None
        else:
            Einv = toeplitz(layer, N, inverse=True)
            lam, W = eig(solve(Einv, K @ solve(E, K) - I))
            pre = Einv
        q = np.sqrt(lam.astype(complex))
        flip = (q.real < 0) | ((np.abs(q.real) < 1e-14) & (q.imag > 0))
        q = np.where(flip, -q, q)
        V = W * (1j * q)[None, :]
        if pre is not None:
            V = pre @ V
        X = np.exp(-q * k0 * layer.thickness)
        a_ = solve(W, P)
        b_ = solve(V, Qm)
        r = solve((0.5 * (a_ + b_)).T, (0.5 * (a_ - b_)).T).T  # B A^{-1}
        XrX = X[:, None] * r * X[None, :]
        P = W @ (I + XrX)
        Qm = V @ (I - XrX)

    g = Qm / V0[:, None]
    R = solve((0.5 * (P + g)).T, (0.5 * (P - g)).T).T
    amp = R[:, N]
    eff = np.abs(amp) ** 2 * np.real(V0) / np.real(V0[N])
    return Orders(
        m, amp, eff, np.sin(theta) + m * wavelength / period, pol, period, wavelength, theta
    )


# ----------------------------------------------------------------- mask helpers
@dataclass(frozen=True)
class LineSpaceMask:
    """Absorber lines on a multilayer blank, periodic along x (mask-scale dimensions).

    ``line_cd`` is the absorber line width at mid-height. ``sidewall_deg`` < 90 gives
    a trapezoid (wider at the bottom), sliced into ``slices`` slabs. ``center`` is the
    line centre as a fraction of the period.
    """

    pitch: float
    line_cd: float
    blank: MaskBlank = field(default_factory=MaskBlank)
    absorber: Absorber = field(default_factory=Absorber)
    sidewall_deg: float = 90.0
    slices: int = 8
    center: float = 0.5

    def __post_init__(self) -> None:
        if not (0 < self.line_cd < self.pitch):
            raise ValueError("need 0 < line_cd < pitch")

    def grating_layers(self, wavelength: float = LAMBDA0) -> list[GratingLayer]:
        out: list[GratingLayer] = []
        h_tot = self.absorber.thickness
        tan = np.tan(np.radians(self.sidewall_deg)) if self.sidewall_deg < 90 else np.inf
        z_top = 0.0
        for lay in self.absorber.layers():
            n = complex(lay.material.index(wavelength))
            ns = self.slices if np.isfinite(tan) else 1
            for i in range(ns):
                dz = lay.thickness / ns
                zc = z_top + (i + 0.5) * dz  # depth of the slice centre
                w = self.line_cd + (0.0 if not np.isfinite(tan) else 2 * (zc - h_tot / 2) / tan)
                w = float(np.clip(w, 1e-12, self.pitch * (1 - 1e-9)))
                a = self.center - w / (2 * self.pitch)
                seg = _wrap(a, a + w / self.pitch)
                out.append(GratingLayer(dz, n, seg))
            z_top += lay.thickness
        return out

    def below(self, wavelength: float = LAMBDA0, pol: str = "TE"):
        st = self.blank.stack()
        return lambda kx: reflection(st, kx, wavelength, pol)

    def absorber_stack(self) -> Stack:
        return self.blank.stack().on_top(*self.absorber.layers())

    def segments(self) -> tuple[tuple[float, float], ...]:
        a = self.center - self.line_cd / (2 * self.pitch)
        return _wrap(a, a + self.line_cd / self.pitch)

    # ------------------------------------------------------------------ solvers
    def rigorous(
        self, theta: float, pol: str = "TE", harmonics: int = 20, wavelength: float = LAMBDA0
    ) -> Orders:
        return solve_grating(
            self.pitch,
            self.grating_layers(wavelength),
            self.below(wavelength, pol),
            theta,
            wavelength,
            pol,
            harmonics,
        )

    def kirchhoff(
        self, theta: float, pol: str = "TE", harmonics: int = 20, wavelength: float = LAMBDA0
    ) -> Orders:
        """Thin-mask orders: the planar reflection of the blank in the spaces and of
        absorber-on-blank on the lines, both taken at the incidence angle and referred
        to the absorber top (the blank's by a vacuum round trip of the absorber height)."""
        k0 = 2 * np.pi / wavelength
        kx0 = k0 * np.sin(theta)
        h = self.absorber.thickness
        r_clear = complex(reflection(self.blank.stack(), kx0, wavelength, pol)) * np.exp(
            2j * k0 * np.cos(theta) * h
        )
        r_abs = complex(reflection(self.absorber_stack(), kx0, wavelength, pol))
        m = np.arange(-harmonics, harmonics + 1)
        amp = (r_abs - r_clear) * indicator_coefficients(self.segments(), m)
        amp[harmonics] += r_clear
        alpha = np.sin(theta) + m * wavelength / self.pitch
        prop = np.abs(alpha) < 1
        cz = np.sqrt(np.clip(1 - alpha**2, 0, None))
        eff = np.where(prop, np.abs(amp) ** 2 * cz / np.cos(theta), 0.0)
        return Orders(m, amp, eff, alpha, pol, self.pitch, wavelength, theta)


def _wrap(a: float, b: float) -> tuple[tuple[float, float], ...]:
    """Interval [a, b] (period fractions, 0 < b - a < 1) wrapped into [0, 1]."""
    width = b - a
    a = a % 1.0
    end = a + width
    if end <= 1.0:
        return ((a, end),)
    return ((0.0, end - 1.0), (a, 1.0))
