"""A compact projection model, enough to judge a mask by the image it makes.

This is not the projection engine of the stack: it is an ideal, aberration-free,
circular pupil used to turn mask diffraction into the quantities mask makers care
about (CD, pattern shift through focus, best-focus shift, image log-slope).

Geometry. The mask is illuminated at the chief-ray angle ``theta_c`` in the x-z
plane; the pupil is centred on the specularly reflected chief ray. A source point
``(s_x, s_y)`` (pupil units, ``|s| <= sigma``) is a plane wave arriving at

``sin(theta_inc) = sin(theta_c) + s_x NA / M``

(``M`` the demagnification), and order ``m`` of a mask of wafer-scale pitch ``p``
crosses the pupil at ``u_m = s_x + m lambda / (p NA)``, ``v = s_y``. It is collected
when ``u_m^2 + v^2 <= 1`` and arrives at the wafer with direction cosines
``a = u NA``, ``b = v NA``, ``g = sqrt(1 - a^2 - b^2)``. At defocus ``z`` the image is

``I(x; z) = sum_s w_s | sum_m A_m(s) e^{2 pi i m x / p} e^{i k z g_m} |^2``

(Abbe's method: source points add in intensity). Three mask models supply ``A_m``:

* ``rigorous``: RCWA solved at every source point's own angle of incidence;
* ``hopkins``: RCWA solved once at the chief ray and reused for all source points;
* ``kirchhoff``: the thin-mask orders at the chief ray.

For TM the solver returns the magnetic amplitude; the electric field at the wafer
then has an in-plane part ``∝ g'`` and a longitudinal part ``∝ a``, added in
intensity. Wafer coordinates are mask coordinates divided by ``M`` (the image
inversion is dropped).

Two dimensions (:class:`Abbe2D`): a thin-mask map on a periodic pixel grid,
``E_s = F^{-1}[ H_s F[m] ]`` with the shifted pupil
``H_s(f) = P(lambda f / NA + s) e^{i k z g}``, used by OPC and ILT.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .multilayer import CRA, LAMBDA0, reflection
from .rcwa import LineSpaceMask


@dataclass(frozen=True)
class Projection:
    na: float = 0.33
    demag: float = 4.0
    wavelength: float = LAMBDA0
    cra: float = CRA

    @property
    def rayleigh(self) -> float:
        """Resolution unit ``lambda / NA`` [m]."""
        return self.wavelength / self.na

    @property
    def depth_of_focus(self) -> float:
        """Rayleigh unit ``lambda / NA^2`` [m]."""
        return self.wavelength / self.na**2


@dataclass(frozen=True)
class Source:
    """Illumination pupil fill. ``shape``: point, disc, annular, dipole_x, dipole_y.

    ``sigma`` outer radius, ``sigma_in`` inner radius (annular), dipoles: two discs of
    radius ``sigma_in`` centred at ``±sigma`` on the axis. ``n`` sets the sampling
    (points across the diameter)."""

    shape: str = "disc"
    sigma: float = 0.5
    sigma_in: float = 0.0
    n: int = 9

    def points(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(s_x, s_y, w)`` with ``sum w = 1``."""
        if self.shape == "point" or self.sigma == 0:
            return np.array([0.0]), np.array([0.0]), np.array([1.0])
        if self.shape in ("dipole_x", "dipole_y"):
            r = self.sigma_in or 0.2
            g = np.linspace(-r, r, max(3, self.n // 2 | 1))
            X, Y = np.meshgrid(g, g)
            keep = X**2 + Y**2 <= r**2 * (1 + 1e-9)
            x, y = X[keep], Y[keep]
            x = np.concatenate([x - self.sigma, x + self.sigma])
            y = np.concatenate([y, y])
            if self.shape == "dipole_y":
                x, y = y, x
        elif self.shape in ("disc", "annular"):
            g = np.linspace(-self.sigma, self.sigma, self.n)
            X, Y = np.meshgrid(g, g)
            r2 = X**2 + Y**2
            keep = r2 <= self.sigma**2 * (1 + 1e-9)
            if self.shape == "annular":
                keep &= r2 >= self.sigma_in**2 * (1 - 1e-9)
            x, y = X[keep], Y[keep]
        else:
            raise ValueError(f"unknown source shape {self.shape!r}")
        if np.max(np.hypot(x, y)) > 1 + 1e-9:
            raise ValueError("source extends beyond the pupil (sigma > 1)")
        return x, y, np.full(x.size, 1.0 / x.size)


# ------------------------------------------------------------------ 1-D imaging
@dataclass
class AerialImage:
    x: np.ndarray  # wafer coordinate over one pitch [m]
    focus: np.ndarray  # wafer defocus [m]
    intensity: np.ndarray  # (n_focus, n_x), clear field = 1
    pitch: float  # wafer pitch [m]
    model: str
    pol: str

    def at(self, focus: float) -> np.ndarray:
        return self.intensity[int(np.argmin(np.abs(self.focus - focus)))]


def _orders_for(mask: LineSpaceMask, theta: float, pol: str, model: str, harmonics: int, wl: float):
    if model == "kirchhoff":
        return mask.kirchhoff(theta, pol, harmonics, wl)
    return mask.rigorous(theta, pol, harmonics, wl)


def image_1d(
    mask: LineSpaceMask,
    proj: Projection | None = None,
    source: Source | None = None,
    focus=0.0,
    model: str = "rigorous",
    pol: str = "unpolarised",
    nx: int = 256,
    harmonics: int = 20,
) -> AerialImage:
    """Aerial image of a line/space mask through focus (see the module docstring)."""
    if model not in ("rigorous", "hopkins", "kirchhoff"):
        raise ValueError("model must be 'rigorous', 'hopkins' or 'kirchhoff'")
    proj, source = proj or Projection(), source or Source()
    wl, na, M = proj.wavelength, proj.na, proj.demag
    k = 2 * np.pi / wl
    p_w = mask.pitch / M
    z = np.atleast_1d(np.asarray(focus, float))
    x = np.arange(nx) * p_w / nx
    sx, sy, w = source.points()
    pols = ("TE", "TM") if pol == "unpolarised" else (pol,)
    blank = mask.blank.stack()
    I = np.zeros((z.size, nx))
    clear = 0.0
    cache: dict = {}
    for pl in pols:
        for sxi, syi, wi in zip(sx, sy, w, strict=True):
            per_point = model == "rigorous"
            th = float(np.arcsin(np.sin(proj.cra) + sxi * na / M)) if per_point else proj.cra
            key = (pl, round(th, 12))
            if key not in cache:
                o = _orders_for(mask, th, pl, model, harmonics, wl)
                r0 = complex(reflection(blank, k * np.sin(th), wl, pl))
                cache[key] = (o.m, o.amplitude, abs(r0) ** 2)
            m, A, R0 = cache[key]
            u = sxi + m * wl / (p_w * na)
            inside = u**2 + syi**2 <= 1.0
            a = u[inside] * na
            b = syi * na
            g = np.sqrt(1 - a**2 - b**2)
            ph = np.exp(2j * np.pi * np.outer(m[inside], x) / p_w)  # (orders, nx)
            dz = np.exp(1j * k * np.outer(z, g))  # (nf, orders)
            amp = A[inside][None, :] * dz
            if pl == "TE":
                I += wi * np.abs(amp @ ph) ** 2
            else:
                gp = np.sqrt(1 - a**2)
                I += wi * (np.abs((amp * gp) @ ph) ** 2 + np.abs((amp * a) @ ph) ** 2)
            clear += wi * R0
    return AerialImage(x, z, I / clear, p_w, model, pol)


# --------------------------------------------------------------------- metrics
def _crossings(x: np.ndarray, I: np.ndarray, thr: float, period: float, center: float):
    """Left and right threshold crossings of the dark region that contains ``center``
    in a periodic profile; ``(x_left, x_right, slope_left, slope_right)``, or None
    when the profile is not dark there (the line does not print as one feature)."""
    n = x.size
    i0 = int(round(center / period * n)) % n
    if I[i0] >= thr or I.max() <= thr:
        return None
    roll = n // 2 - i0
    J = np.roll(I, roll)
    dx = period / n
    c = n // 2
    r = c
    while r < n - 1 and J[r + 1] < thr:
        r += 1
    left = c
    while left > 0 and J[left - 1] < thr:
        left -= 1
    if r >= n - 1 or left <= 0:
        return None
    xr = r + (thr - J[r]) / (J[r + 1] - J[r])
    xl = left - (thr - J[left]) / (J[left - 1] - J[left])
    sr = (J[r + 1] - J[r]) / dx
    sl = (J[left] - J[left - 1]) / dx
    off = -roll * dx
    return xl * dx + off, xr * dx + off, sl, sr


def line_metrics(img: AerialImage, threshold: float, nominal_center: float, cd_target: float):
    """Per focus: printed CD of the dark line, its centre shift from
    ``nominal_center``, NILS and contrast. Returns a dict of arrays (NaN where the
    line does not print)."""
    nf = img.focus.size
    cd, shift, nils, contrast = (np.full(nf, np.nan) for _ in range(4))
    for i in range(nf):
        I = img.intensity[i]
        contrast[i] = (I.max() - I.min()) / (I.max() + I.min())
        c = _crossings(img.x, I, threshold, img.pitch, nominal_center)
        if c is None:
            continue
        xl, xr, sl, sr = c
        cd[i] = xr - xl
        centre = 0.5 * (xl + xr)
        shift[i] = (centre - nominal_center + img.pitch / 2) % img.pitch - img.pitch / 2
        nils[i] = cd_target * 0.5 * (abs(sl) + abs(sr)) / threshold
    return {"focus": img.focus, "cd": cd, "shift": shift, "nils": nils, "contrast": contrast}


def threshold_to_size(
    img: AerialImage, cd_target: float, nominal_center: float, focus: float = 0.0
) -> float:
    """Intensity threshold at which the dark line prints at ``cd_target`` (bisection)."""
    I = img.at(focus)
    i0 = int(round(nominal_center / img.pitch * I.size)) % I.size
    lo, hi = float(I[i0]) * 1.0001 + 1e-12, float(I.max()) * 0.9999

    def cd(t):
        c = _crossings(img.x, I, t, img.pitch, nominal_center)
        return np.nan if c is None else c[1] - c[0]

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        v = cd(mid)
        if not np.isfinite(v) or v > cd_target:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def focus_summary(metrics: dict) -> dict:
    """Best focus (vertex of a parabola through NILS), the pattern-shift slope with
    focus (telecentricity error, dimensionless: m of shift per m of defocus), the
    shift at best focus, and the CD range."""
    z, nils, shift, cd = (metrics[k] for k in ("focus", "nils", "shift", "cd"))
    ok = np.isfinite(nils) & np.isfinite(shift)
    out = {
        "best_focus": np.nan,
        "telecentricity": np.nan,
        "shift_at_best_focus": np.nan,
        "nils_max": np.nan,
        "cd_range": np.nan,
    }
    if ok.sum() < 3:
        return out
    c2, c1, c0 = np.polyfit(z[ok], nils[ok], 2)
    bf = -c1 / (2 * c2) if c2 < 0 else z[ok][np.argmax(nils[ok])]
    bf = float(np.clip(bf, z[ok].min(), z[ok].max()))
    s1, s0 = np.polyfit(z[ok], shift[ok], 1)
    out.update(
        best_focus=bf,
        telecentricity=float(s1),
        shift_at_best_focus=float(s0 + s1 * bf),
        nils_max=float(c0 + c1 * bf + c2 * bf * bf),
        cd_range=float(np.nanmax(cd[ok]) - np.nanmin(cd[ok])),
    )
    return out


# ------------------------------------------------------------------ 2-D imaging
class Abbe2D:
    """Partially coherent imaging of a thin-mask map on a periodic pixel grid.

    ``dx``, ``dy`` are wafer-scale pixel sizes. ``image(m)`` returns the intensity
    for a complex map ``m`` (clear field 1 gives intensity 1); ``adjoint(m, g)``
    returns ``dL/dm`` contracted for a real perturbation: for ``m = m0 + D c`` with
    real ``c``, ``dL/dc = 2 Re(conj(D) adjoint(m, dL/dI))``.
    """

    def __init__(
        self,
        nx: int,
        ny: int,
        dx: float,
        dy: float,
        proj: Projection | None = None,
        source: Source | None = None,
        defocus: float = 0.0,
    ):
        self.proj, self.source = proj or Projection(), source or Source()
        self.shape, self.dx, self.dy, self.defocus = (ny, nx), dx, dy, defocus
        wl, na = self.proj.wavelength, self.proj.na
        fx = np.fft.fftfreq(nx, dx)[None, :] * wl / na  # pupil units
        fy = np.fft.fftfreq(ny, dy)[:, None] * wl / na
        sx, sy, w = self.source.points()
        H = np.empty((sx.size, ny, nx), complex)
        k = 2 * np.pi / wl
        for i, (a, b) in enumerate(zip(sx, sy, strict=True)):
            u, v = fx + a, fy + b
            r2 = u**2 + v**2
            g = np.sqrt(np.clip(1 - na**2 * r2, 0, None))
            H[i] = (r2 <= 1.0) * np.exp(1j * k * defocus * g)
        self.H, self.w = H, w

    def fields(self, m: np.ndarray) -> np.ndarray:
        return np.fft.ifft2(self.H * np.fft.fft2(m)[None], axes=(-2, -1))

    def image(self, m: np.ndarray) -> np.ndarray:
        E = self.fields(m)
        return np.tensordot(self.w, np.abs(E) ** 2, axes=1)

    def adjoint(self, m: np.ndarray, g: np.ndarray) -> np.ndarray:
        E = self.fields(m)
        back = np.fft.ifft2(
            np.conj(self.H) * np.fft.fft2(g[None] * E, axes=(-2, -1)), axes=(-2, -1)
        )
        return np.tensordot(self.w, back, axes=1)
