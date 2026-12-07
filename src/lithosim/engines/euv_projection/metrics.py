"""Image metrics: CD, contrast, NILS, placement, focus-exposure analysis.

Resist model for the metrics: a constant threshold. With relative dose ``E`` (1 =
nominal) the resist is exposed where ``E I(x) > t``, i.e. where ``I > t / E``. A
*dark* feature (line) is the unexposed interval around its nominal centre, a
*bright* feature (space, contact) the exposed one.

All profiles are one period of a periodic image sampled at pixel centres
``x_j = (j + 1/2) dx``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _edges(I: np.ndarray, dx: float, thr: float, centre: float, dark: bool):
    """Left and right threshold crossings of the feature containing ``centre``."""
    n = I.size
    L = n * dx
    s = (I < thr) if dark else (I > thr)
    j0 = int(np.floor(centre / dx)) % n
    if not s[j0]:
        # nearest pixel of the right tone within a quarter period
        for d in range(1, n // 4 + 1):
            if s[(j0 + d) % n]:
                j0 = (j0 + d) % n
                break
            if s[(j0 - d) % n]:
                j0 = (j0 - d) % n
                break
        else:
            return None
    if s.all():
        return None
    xs = (np.arange(n) + 0.5) * dx

    def cross(step: int) -> float:
        j = j0
        while s[(j + step) % n]:
            j += step
        a, b = I[j % n], I[(j + step) % n]
        return xs[j % n] + (j - j % n) * dx + step * dx * (thr - a) / (b - a)

    left, right = cross(-1), cross(+1)
    # unwrap around the nominal centre
    mid = 0.5 * (left + right)
    shift = np.round((centre - mid) / L) * L
    return left + shift, right + shift


def cd(I, dx: float, thr: float, centre: float, dark: bool = True) -> float:
    """Feature width at the threshold [m]; ``nan`` when the feature does not print."""
    e = _edges(np.asarray(I, float), dx, thr, centre, dark)
    return float("nan") if e is None else float(e[1] - e[0])


def placement(I, dx: float, thr: float, centre: float, dark: bool = True) -> float:
    """Feature centre minus nominal centre [m]."""
    e = _edges(np.asarray(I, float), dx, thr, centre, dark)
    return float("nan") if e is None else float(0.5 * (e[0] + e[1]) - centre)


def contrast(I) -> float:
    """Michelson contrast ``(Imax - Imin) / (Imax + Imin)``."""
    I = np.asarray(I, float)
    return float((I.max() - I.min()) / (I.max() + I.min()))


def log_slope(I, dx: float) -> np.ndarray:
    """``d ln I / dx`` by spectral differentiation of the periodic profile."""
    I = np.asarray(I, float)
    k = 2j * np.pi * np.fft.fftfreq(I.size, dx)
    if I.size % 2 == 0:
        k[I.size // 2] = 0
    return np.real(np.fft.ifft(k * np.fft.fft(I))) / np.clip(I, 1e-12, None)


def nils(I, dx: float, edge: float, width: float) -> float:
    """Normalised image log-slope ``width |d ln I / dx|`` at ``edge`` [m]."""
    I = np.asarray(I, float)
    s = log_slope(I, dx)
    xs = (np.arange(I.size) + 0.5) * dx
    L = I.size * dx
    return float(width * abs(np.interp(edge % L, xs, s, period=L)))


def threshold_for(I, dx: float, target: float, centre: float, dark: bool = True) -> float:
    """Threshold at which the feature prints at ``target`` width (bisection)."""
    I = np.asarray(I, float)
    lo, hi = I.min() + 1e-9, I.max() - 1e-9
    f = lambda t: cd(I, dx, t, centre, dark) - target  # noqa: E731
    flo, fhi = f(lo), f(hi)
    if np.isnan(flo) or np.isnan(fhi) or flo * fhi > 0:
        # scan for a bracketing pair
        ts = np.linspace(lo, hi, 201)
        v = np.array([f(t) for t in ts])
        ok = np.flatnonzero(np.isfinite(v[:-1]) & np.isfinite(v[1:]) & (v[:-1] * v[1:] <= 0))
        if ok.size == 0:
            return float("nan")
        lo, hi, flo = ts[ok[0]], ts[ok[0] + 1], v[ok[0]]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if np.isnan(fm):
            return float("nan")
        if fm * flo <= 0:
            hi = mid
        else:
            lo, flo = mid, fm
    return float(0.5 * (lo + hi))


def line_metrics(I, dx: float, thr: float, centre: float, target: float, dark: bool = True) -> dict:
    w = cd(I, dx, thr, centre, dark)
    return {
        "cd": w,
        "placement": placement(I, dx, thr, centre, dark),
        "contrast": contrast(I),
        "nils": 0.5
        * (nils(I, dx, centre - target / 2, target) + nils(I, dx, centre + target / 2, target)),
        "i_min": float(np.min(I)),
        "i_max": float(np.max(I)),
    }


# ------------------------------------------------------- focus and exposure
@dataclass
class FocusExposure:
    """CD over a focus x dose grid, and the process window derived from it."""

    focus: np.ndarray  # [m]
    dose: np.ndarray  # relative, 1 = nominal
    cd: np.ndarray  # (n_focus, n_dose) [m]
    target: float
    tolerance: float = 0.10

    @property
    def in_spec(self) -> np.ndarray:
        return np.abs(self.cd - self.target) <= self.tolerance * self.target

    def dose_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Per focus: the dose interval (containing the dose closest to target) for
        which the CD is within tolerance, edges interpolated linearly in dose."""
        lo, hi = np.full(self.focus.size, np.nan), np.full(self.focus.size, np.nan)
        for i in range(self.focus.size):
            err = (self.cd[i] - self.target) / (self.tolerance * self.target)
            ok = np.abs(err) <= 1
            if not ok.any():
                continue
            j = int(np.nanargmin(np.where(ok, np.abs(err), np.inf)))
            a = b = j
            while a > 0 and ok[a - 1]:
                a -= 1
            while b < ok.size - 1 and ok[b + 1]:
                b += 1

            def edge(j_in: int, j_out: int, err=err) -> float:
                if j_out < 0 or j_out >= err.size or not np.isfinite(err[j_out]):
                    return float(self.dose[j_in])
                e0, e1 = err[j_in], err[j_out]
                lim = np.sign(e1) if abs(e1) > 1 else np.sign(e0)
                t = (lim - e0) / (e1 - e0) if e1 != e0 else 0.0
                return float(
                    self.dose[j_in] + np.clip(t, 0, 1) * (self.dose[j_out] - self.dose[j_in])
                )

            lo[i], hi[i] = edge(a, a - 1), edge(b, b + 1)
        return lo, hi

    def window(self) -> dict:
        """Exposure latitude against depth of focus.

        For every contiguous focus range the common dose interval is
        ``[max lo, min hi]``; the exposure latitude is its width over its centre.
        Returns the best latitude for each depth of focus."""
        lo, hi = self.dose_limits()
        nf = self.focus.size
        dof, el, centre_f, centre_e = [], [], [], []
        for span in range(nf):
            best = (-1.0, np.nan, np.nan)
            for a in range(nf - span):
                b = a + span
                if np.isnan(lo[a : b + 1]).any():
                    continue
                l, h = lo[a : b + 1].max(), hi[a : b + 1].min()
                if h <= l:
                    continue
                lat = (h - l) / (0.5 * (h + l))
                if lat > best[0]:
                    best = (lat, 0.5 * (self.focus[a] + self.focus[b]), 0.5 * (h + l))
            if best[0] < 0:
                break
            dof.append(self.focus[span] - self.focus[0])
            el.append(best[0])
            centre_f.append(best[1])
            centre_e.append(best[2])
        return {
            "dof": np.array(dof),
            "latitude": np.array(el),
            "focus_centre": np.array(centre_f),
            "dose_centre": np.array(centre_e),
        }

    def dof_at(self, latitude: float = 0.05) -> float:
        """Depth of focus [m] at which the exposure latitude falls to ``latitude``."""
        w = self.window()
        d, e = w["dof"], w["latitude"]
        if d.size == 0 or e[0] < latitude:
            return 0.0
        below = np.flatnonzero(e < latitude)
        if below.size == 0:
            return float(d[-1])
        j = below[0]
        return float(d[j - 1] + (e[j - 1] - latitude) / (e[j - 1] - e[j]) * (d[j] - d[j - 1]))

    def max_latitude(self) -> float:
        w = self.window()
        return float(w["latitude"][0]) if w["latitude"].size else 0.0


def focus_exposure(
    profiles: np.ndarray,
    dx: float,
    focus,
    dose,
    threshold: float,
    centre: float,
    target: float,
    dark: bool = True,
    tolerance: float = 0.10,
) -> FocusExposure:
    """Build the focus-exposure matrix from image profiles ``(n_focus, nx)``."""
    focus, dose = np.asarray(focus, float), np.asarray(dose, float)
    out = np.empty((focus.size, dose.size))
    for i, I in enumerate(profiles):
        for j, e in enumerate(dose):
            out[i, j] = cd(I, dx, threshold / e, centre, dark)
    return FocusExposure(focus, dose, out, target, tolerance)


def best_focus(focus, values, kind: str = "max") -> tuple[float, float]:
    """Vertex of the parabola through the extremum and its neighbours:
    ``(focus, value)``."""
    focus, values = np.asarray(focus, float), np.asarray(values, float)
    ok = np.isfinite(values)
    f, v = focus[ok], values[ok]
    j = int(np.argmax(v) if kind == "max" else np.argmin(v))
    if j in (0, v.size - 1):
        return float(f[j]), float(v[j])
    a, b, c = np.polyfit(f[j - 1 : j + 2], v[j - 1 : j + 2], 2)
    x = -b / (2 * a)
    return float(x), float(a * x * x + b * x + c)
