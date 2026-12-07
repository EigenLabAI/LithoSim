"""Pattern metrics: edges, CD, line-edge and line-width roughness, defects.

Edges come from the continuous development map ``phi`` (``phi > 0`` cleared) by
linear interpolation of its zero crossing along x, row by row (rows are
``pixel`` apart along the line). Contours for display use marching squares
(``contourpy``, shipped with matplotlib).

**LER / LWR** (per the specification): for each edge, the positions x_e(y) over
the rows where the line is intact are detrended by a least-squares straight
line; LER is 3 sigma of the residuals (sample sigma, ``ddof=1``). LWR is 3 sigma of
the detrended width w(y) = x_right - x_left. Sampling: one point per row
(spacing = pixel), over the full simulated edge length.

**Defects** (line/space): a line is *broken* if, in any row, no resist remains
anywhere between its two neighbouring space centres (the line is cut through); a
space is *bridged* if, in any row, nothing clears between its two neighbouring
line centres (resist spans the space). Failure probabilities over features x trials carry exact
Clopper-Pearson (and Wilson) binomial confidence intervals.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from .imaging import Contacts, Grid, LineSpace


def _column_values(phi: np.ndarray, x: np.ndarray, grid: Grid) -> np.ndarray:
    """phi interpolated (linearly, periodic) at absolute positions ``x`` in every row."""
    f = np.asarray(x) / grid.pixel + grid.nx // 2
    i0 = np.floor(f).astype(int)
    t = f - i0
    return phi[:, i0 % grid.nx] * (1 - t) + phi[:, (i0 + 1) % grid.nx] * t


def _window(phi: np.ndarray, c: float, half: float, grid: Grid) -> np.ndarray:
    """Columns strictly within ``half`` of ``c`` (periodic), shape (ny, k)."""
    hw = int(np.ceil(half / grid.pixel)) - 1
    ic = int(np.round(c / grid.pixel)) + grid.nx // 2
    return phi[:, (ic + np.arange(-hw, hw + 1)) % grid.nx]


def _edges_around(phi: np.ndarray, c: float, half: float, grid: Grid):
    """Left and right zero crossings nearest to centre ``c`` in every row (NaN if the
    nearest cleared pixel is more than ``half`` away)."""
    h = grid.pixel
    hw = int(np.floor(half / h))
    ic = int(np.round(c / h)) + grid.nx // 2
    cols = (ic + np.arange(-hw, hw + 1)) % grid.nx
    A = phi[:, cols]
    xs = (np.arange(-hw, hw + 1) + ic - grid.nx // 2) * h
    ny = phi.shape[0]
    rows = np.arange(ny)
    left = A[:, : hw + 1] > 0
    has_l = left.any(axis=1)
    jl = hw - np.argmax(left[:, ::-1], axis=1)  # last cleared index at or left of centre
    jl = np.clip(jl, 0, 2 * hw - 1)
    v0, v1 = A[rows, jl], A[rows, jl + 1]
    xl = xs[jl] + h * v0 / np.where(v0 != v1, v0 - v1, 1.0)
    right = A[:, hw:] > 0
    has_r = right.any(axis=1)
    jr = hw + np.argmax(right, axis=1)  # first cleared index at or right of centre
    jr = np.clip(jr, 1, 2 * hw)
    v0, v1 = A[rows, jr - 1], A[rows, jr]
    xr = xs[jr - 1] + h * v0 / np.where(v0 != v1, v0 - v1, 1.0)
    return np.where(has_l, xl, np.nan), np.where(has_r, xr, np.nan)


def line_edges(phi: np.ndarray, grid: Grid, pattern: LineSpace) -> dict:
    """Left/right edges of every line in every row, and defect flags.

    Returns arrays ``left``, ``right`` (n_lines, ny) [m, absolute x] with NaN where
    the line is broken in that row (or no edge lies within half a pitch),
    ``broken`` (n_lines, ny) and ``bridged`` (n_spaces, ny) booleans.
    """
    lc = pattern.line_centres(grid)
    sc = lc + pattern.pitch / 2
    sc = (sc + grid.width / 2) % grid.width - grid.width / 2
    broken = np.zeros((len(lc), grid.ny), bool)
    bridged = np.zeros((len(sc), grid.ny), bool)
    for i, c in enumerate(lc):
        # line i is cut in a row if no resist remains anywhere between its neighbouring
        # space centres; space i is bridged if no pixel clears between its two lines
        broken[i] = ~(_window(phi, c, pattern.pitch / 2, grid) <= 0).any(axis=1)
    for j, c in enumerate(sc):
        bridged[j] = ~(_window(phi, c, pattern.pitch / 2, grid) > 0).any(axis=1)
    L = np.full((len(lc), grid.ny), np.nan)
    R = np.full((len(lc), grid.ny), np.nan)
    for i, c in enumerate(lc):
        L[i], R[i] = _edges_around(phi, c, pattern.pitch / 2, grid)
    # edges are measured only where the line's centre still holds resist; a row where the
    # centre has cleared (a pinch, or a cut) has no well-defined pair of edges
    centre_clear = (_column_values(phi, lc, grid) > 0).T
    bad = broken | centre_clear | ~(R - L > 0)
    L[bad] = np.nan
    R[bad] = np.nan
    return {
        "left": L,
        "right": R,
        "broken": broken,
        "bridged": bridged,
        "centres": lc,
        "pinched": centre_clear & ~broken,
    }


def detrended_sigma(y: np.ndarray, v: np.ndarray) -> float:
    """Sample sigma of ``v`` after removing a least-squares straight line in ``y``."""
    ok = np.isfinite(v)
    if ok.sum() < 3:
        return np.nan
    p = np.polyfit(y[ok], v[ok], 1)
    return float(np.std(v[ok] - np.polyval(p, y[ok]), ddof=1))


def line_metrics(phi: np.ndarray, grid: Grid, pattern: LineSpace, min_valid: float = 0.5) -> dict:
    """CD, LER, LWR and defect counts. An edge contributes to LER/LWR only if at least
    ``min_valid`` of its rows have a measurable edge (otherwise NaN)."""
    e = line_edges(phi, grid, pattern)
    y = grid.y()
    L, R = e["left"], e["right"]
    W = R - L
    good = np.isfinite(W).mean(axis=1) >= min_valid

    def sig(v, ok):
        return 3 * detrended_sigma(y, v) if ok else np.nan

    ler = [sig(L[i], good[i]) for i in range(len(L))] + [sig(R[i], good[i]) for i in range(len(R))]
    lwr = [sig(W[i], good[i]) for i in range(len(W))]
    intact = np.isfinite(W)
    return {
        "cd": float(np.nanmean(W)) if intact.any() else np.nan,
        "ler": float(np.nanmean(ler)) if np.isfinite(ler).any() else np.nan,
        "lwr": float(np.nanmean(lwr)) if np.isfinite(lwr).any() else np.nan,
        "n_lines": len(L),
        "n_spaces": e["bridged"].shape[0],
        "lines_broken": int(e["broken"].any(axis=1).sum()),
        "spaces_bridged": int(e["bridged"].any(axis=1).sum()),
        "rows_broken": int(e["broken"].sum()),
        "rows_bridged": int(e["bridged"].sum()),
        "rows_valid": float(intact.mean()),
        "edges": e,
    }


def contact_metrics(phi: np.ndarray, grid: Grid, pattern: Contacts) -> dict:
    """Open area of each contact (connected cleared region containing its centre)."""
    from scipy import ndimage

    cleared = phi > 0
    lab, n = ndimage.label(cleared)
    centres = pattern.centres(grid)
    areas, missing = [], 0
    ids = []
    for cx, cy in centres:
        i = int(round(cx / grid.pixel)) + grid.nx // 2
        j = int(round(cy / grid.pixel)) + grid.ny // 2
        k = lab[j % grid.ny, i % grid.nx]
        if k == 0:
            missing += 1
            areas.append(0.0)
        else:
            ids.append(k)
            areas.append(float((lab == k).sum()) * grid.pixel**2)
    areas = np.array(areas)
    merged = len(ids) - len(set(ids))
    open_ = areas > 0
    d = np.sqrt(4 * areas[open_] / np.pi)
    return {
        "cd": float(d.mean()) if len(d) else np.nan,
        "cd_sigma": float(d.std(ddof=1)) if len(d) > 1 else np.nan,
        "n_contacts": len(centres),
        "contacts_missing": missing,
        "contacts_merged": int(merged),
        "areas": areas,
    }


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact binomial confidence interval for k successes in n trials."""
    a = 1 - level
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    z = stats.norm.ppf(0.5 + level / 2)
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def contour_lines(phi: np.ndarray, grid: Grid) -> list[np.ndarray]:
    """Marching-squares zero contours of ``phi`` in metres (list of (n, 2) arrays)."""
    import contourpy

    gen = contourpy.contour_generator(grid.x(), grid.y(), phi)
    return [np.asarray(c) for c in gen.lines(0.0)]


__all__ = [
    "line_edges",
    "detrended_sigma",
    "line_metrics",
    "contact_metrics",
    "clopper_pearson",
    "wilson",
    "contour_lines",
]
