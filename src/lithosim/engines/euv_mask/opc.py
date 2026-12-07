"""Edge-based optical proximity correction on rectangle layouts.

Every outer edge of the target is cut into fragments of about ``fragment`` length.
A fragment carries one number, its bias ``b`` (outward displacement of that piece of
mask edge), and one control point at its midpoint on the *target* edge. One
iteration images the current mask, measures the edge-placement error at every
control point,

``EPE = (position of the printed contour along the outward normal) - 0``,

positive when the printed feature is too large, and moves the fragment against it:

``b <- clip(b - gain EPE, b_min, b_max)``.

The clip carries the mask rules: ``|b| <= max_bias``, the feature may not become
narrower than ``min_width`` and the gap to the next feature (measured on the target
along the normal) may not become smaller than ``min_space``. Biases are finally
snapped to the mask writing ``grid``.

The corrected mask is the target plus (``b > 0``) or minus (``b < 0``) one thin
rectangle per fragment; no corner serifs are added, which is the stated limit of
this corrector (corner rounding stays).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import map_coordinates

from .imaging import Abbe2D
from .layout import Layout, rasterize, rect_coverage_periodic


@dataclass(frozen=True)
class Rules:
    fragment: float = 20e-9  # target fragment length [m]
    max_bias: float = 6e-9
    min_width: float = 8e-9
    min_space: float = 8e-9
    grid: float = 0.25e-9  # mask writing grid at wafer scale [m]
    gain: float = 0.6
    iterations: int = 12
    search: float = 14e-9  # contour search range along the normal [m]


@dataclass
class Fragment:
    a: tuple[float, float]  # start point [m]
    b: tuple[float, float]  # end point
    normal: tuple[float, float]  # outward unit normal
    lo: float  # bias bounds [m]
    hi: float

    @property
    def control(self) -> tuple[float, float]:
        return 0.5 * (self.a[0] + self.b[0]), 0.5 * (self.a[1] + self.b[1])


def inside(layout: Layout, x: float, y: float) -> bool:
    """Is the point inside any rectangle of the periodic tile?"""
    x, y = x % layout.width, y % layout.height
    for p in layout.polygons:
        x0, x1, y0, y1 = p.bounds
        for ox in (-layout.width, 0.0, layout.width):
            for oy in (-layout.height, 0.0, layout.height):
                if x0 <= x + ox <= x1 and y0 <= y + oy <= y1:
                    return True
    return False


def fragments(layout: Layout, rules: Rules) -> list[Fragment]:
    """Fragments of the outer edges with their rule-derived bias bounds."""
    if not all(p.is_rect for p in layout.polygons):
        raise ValueError("OPC needs a layout made of axis-aligned rectangles")
    eps = 0.25e-9
    out: list[Fragment] = []
    for p in layout.polygons:
        x0, x1, y0, y1 = p.bounds
        edges = [
            ((x0, y0), (x0, y1), (-1.0, 0.0), x1 - x0),
            ((x1, y0), (x1, y1), (1.0, 0.0), x1 - x0),
            ((x0, y0), (x1, y0), (0.0, -1.0), y1 - y0),
            ((x0, y1), (x1, y1), (0.0, 1.0), y1 - y0),
        ]
        for a, b, n, width in edges:
            length = np.hypot(b[0] - a[0], b[1] - a[1])
            k = max(1, int(round(length / rules.fragment)))
            for i in range(k):
                fa = (a[0] + (b[0] - a[0]) * i / k, a[1] + (b[1] - a[1]) * i / k)
                fb = (a[0] + (b[0] - a[0]) * (i + 1) / k, a[1] + (b[1] - a[1]) * (i + 1) / k)
                cx, cy = 0.5 * (fa[0] + fb[0]), 0.5 * (fa[1] + fb[1])
                if inside(layout, cx + eps * n[0], cy + eps * n[1]):
                    continue  # an interior edge (abutting rectangle or periodic image)
                # free space along the normal on the target
                space, step = np.inf, 0.5e-9
                for s in np.arange(step, max(layout.width, layout.height), step):
                    if inside(layout, cx + s * n[0], cy + s * n[1]):
                        space = s
                        break
                lo = max(-rules.max_bias, -(width - rules.min_width) / 2)
                hi = min(rules.max_bias, (space - rules.min_space) / 2)
                out.append(Fragment(fa, fb, n, min(lo, 0.0), max(hi, 0.0)))
    return out


def coverage(
    layout: Layout, frags: list[Fragment], bias: np.ndarray, nx: int, ny: int
) -> np.ndarray:
    """Coverage of the target with every fragment displaced by its bias."""
    dx, dy = layout.width / nx, layout.height / ny
    cov = rasterize(layout, nx, ny)
    add = np.zeros_like(cov)
    sub = np.zeros_like(cov)
    for f, b in zip(frags, bias, strict=True):
        if b == 0:
            continue
        (ax, ay), (bx, by), (n_x, n_y) = f.a, f.b, f.normal
        xs = sorted([ax, bx, ax + b * n_x, bx + b * n_x])
        ys = sorted([ay, by, ay + b * n_y, by + b * n_y])
        strip = rect_coverage_periodic(xs[0], xs[-1], ys[0], ys[-1], nx, ny, dx, dy)
        if b > 0:
            add = np.maximum(add, strip)
        else:
            sub = np.maximum(sub, strip)
    return np.clip(np.clip(cov + add, 0, 1) - sub, 0, 1)


def edge_errors(
    I: np.ndarray, frags: list[Fragment], threshold: float, dx: float, dy: float, search: float
) -> np.ndarray:
    """Signed EPE at every control point: where the image crosses ``threshold`` along
    the outward normal (dark inside the feature). ``±search`` when no crossing is found."""
    s = np.linspace(-search, search, 2 * int(round(search / (0.25 * dx))) + 1)
    out = np.empty(len(frags))
    for i, f in enumerate(frags):
        cx, cy = f.control
        xs = (cx + s * f.normal[0]) / dx - 0.5
        ys = (cy + s * f.normal[1]) / dy - 0.5
        prof = map_coordinates(I, [ys, xs], order=3, mode="grid-wrap")
        dark = prof < threshold
        cross = np.flatnonzero(dark[:-1] & ~dark[1:])  # dark -> bright going outward
        if cross.size == 0:
            out[i] = search if dark.all() else -search
            continue
        j = cross[np.argmin(np.abs(s[cross]))]
        t = (threshold - prof[j]) / (prof[j + 1] - prof[j])
        out[i] = s[j] + t * (s[j + 1] - s[j])
    return out


@dataclass
class OPCResult:
    layout: Layout
    fragments: list[Fragment]
    bias: np.ndarray
    coverage: np.ndarray
    image: np.ndarray
    epe: np.ndarray  # final EPE per fragment [m]
    epe0: np.ndarray  # EPE of the uncorrected mask
    history: list[dict] = field(default_factory=list)

    @property
    def rms(self) -> float:
        return float(np.sqrt(np.mean(self.epe**2)))

    @property
    def rms0(self) -> float:
        return float(np.sqrt(np.mean(self.epe0**2)))


def correct(
    layout: Layout, imager: Abbe2D, rho: complex, threshold: float, rules: Rules | None = None
) -> OPCResult:
    """Iterate the edge biases. ``rho = r_abs / r_clear`` is the absorber of the
    normalised thin mask ``m = 1 + (rho - 1) c``."""
    rules = rules or Rules()
    ny, nx = imager.shape
    frags = fragments(layout, rules)
    lo = np.array([f.lo for f in frags])
    hi = np.array([f.hi for f in frags])
    bias = np.zeros(len(frags))

    def evaluate(b):
        cov = coverage(layout, frags, b, nx, ny)
        I = imager.image(1 + (rho - 1) * cov)
        return cov, I, edge_errors(I, frags, threshold, imager.dx, imager.dy, rules.search)

    cov, I, epe = evaluate(bias)
    epe0 = epe.copy()
    best = (np.sqrt(np.mean(epe**2)), bias.copy())
    hist = [{"iteration": 0, "rms": best[0], "max": float(np.abs(epe).max())}]
    for it in range(1, rules.iterations + 1):
        bias = np.clip(bias - rules.gain * epe, lo, hi)
        cov, I, epe = evaluate(bias)
        rms = float(np.sqrt(np.mean(epe**2)))
        hist.append({"iteration": it, "rms": rms, "max": float(np.abs(epe).max())})
        if rms < best[0]:
            best = (rms, bias.copy())
    bias = np.clip(np.round(best[1] / rules.grid) * rules.grid, lo, hi)
    cov, I, epe = evaluate(bias)
    hist.append(
        {
            "iteration": rules.iterations + 1,
            "rms": float(np.sqrt(np.mean(epe**2))),
            "max": float(np.abs(epe).max()),
        }
    )
    return OPCResult(layout, frags, bias, cov, I, epe, epe0, hist)


def rule_violations(res: OPCResult, rules: Rules) -> int:
    """Number of fragments whose bias breaks a bound (0 for a legal mask)."""
    lo = np.array([f.lo for f in res.fragments])
    hi = np.array([f.hi for f in res.fragments])
    tol = 1e-15
    return int(np.sum((res.bias < lo - tol) | (res.bias > hi + tol)))


def pattern_error(I: np.ndarray, target_cov: np.ndarray, threshold: float) -> float:
    """Area of the mismatch between the printed pattern (``I < threshold``) and the
    target, as a fraction of the target area."""
    printed = I < threshold
    target = target_cov >= 0.5
    return float(np.sum(printed ^ target) / max(target.sum(), 1))
