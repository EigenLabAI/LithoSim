"""Test objects: thin masks on a periodic tile, at wafer scale.

A mask is ``m = 1 + (rho - 1) c`` with ``c`` in [0, 1] the absorber coverage of each
pixel (exact area fractions for rectangles) and ``rho`` the complex amplitude of the
absorber relative to the clear mask: 0 for an ideal binary mask, about
``0.144 exp(i 169 deg)`` for 60 nm of TaN on an EUV blank. Pixel (i, j) covers
``[j dx, (j+1) dx] x [i dy, (i+1) dy]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .common.contracts import MaskField, Meta

RHO_TAN60 = 0.144 * np.exp(1j * np.radians(169.0))  # illustrative EUV absorber


def rect_coverage(x0, x1, y0, y1, nx, ny, dx, dy) -> np.ndarray:
    """Area fraction of a rectangle in every pixel of a periodic tile."""
    W, H = nx * dx, ny * dy
    ex, ey = np.arange(nx + 1) * dx, np.arange(ny + 1) * dy
    out = np.zeros((ny, nx))
    for kx in range(int(np.floor(x0 / W)), int(np.floor((x1 - 1e-18) / W)) + 1):
        for ky in range(int(np.floor(y0 / H)), int(np.floor((y1 - 1e-18) / H)) + 1):
            a0, a1, b0, b1 = x0 - kx * W, x1 - kx * W, y0 - ky * H, y1 - ky * H
            cx = np.clip(np.minimum(ex[1:], a1) - np.maximum(ex[:-1], a0), 0, None) / dx
            cy = np.clip(np.minimum(ey[1:], b1) - np.maximum(ey[:-1], b0), 0, None) / dy
            out += cy[:, None] * cx[None, :]
    return np.clip(out, 0, 1)


@dataclass(frozen=True)
class Pattern:
    """Absorber rectangles ``(x0, x1, y0, y1)`` [m] on a tile ``width x height``."""

    width: float
    height: float
    rects: tuple[tuple[float, float, float, float], ...]
    name: str = "pattern"
    tone: str = "dark"  # 'dark': rectangles are absorber; 'bright': rectangles are openings

    def coverage(self, nx: int, ny: int) -> np.ndarray:
        dx, dy = self.width / nx, self.height / ny
        c = np.zeros((ny, nx))
        for r in self.rects:
            c = (
                np.maximum(c, rect_coverage(*r, nx, ny, dx, dy))
                if len(self.rects) > 1
                else rect_coverage(*r, nx, ny, dx, dy)
            )
        return c if self.tone == "dark" else 1 - c

    def mask(self, nx: int, ny: int, rho: complex = 0.0) -> np.ndarray:
        """Complex mask ``1 + (rho - 1) c`` (clear = 1)."""
        return (1 + (rho - 1) * self.coverage(nx, ny)).astype(complex)

    def field(self, nx: int, ny: int, rho: complex = 0.0, scale=1.0) -> MaskField:
        sx, sy = (scale, scale) if np.isscalar(scale) else scale
        return MaskField(
            self.mask(nx, ny, rho),
            self.width / nx * sx,
            self.height / ny * sy,
            scale,
            meta=Meta(frame="mask", producer="euv_projection.objects", flags=["thin_mask"]),
        )


def lines(
    pitch: float, cd: float, periods: int = 1, height: float | None = None, horizontal: bool = False
) -> Pattern:
    """Dark lines of width ``cd`` on ``pitch`` (along y; along x when ``horizontal``)."""
    L = pitch * periods
    H = height or pitch
    r = tuple(
        ((k + 0.5) * pitch - cd / 2, (k + 0.5) * pitch + cd / 2, 0.0, H) for k in range(periods)
    )
    if horizontal:
        return Pattern(
            H, L, tuple((y0, y1, x0, x1) for x0, x1, y0, y1 in r), f"hlines_p{pitch * 1e9:.0f}"
        )
    return Pattern(L, H, r, f"lines_p{pitch * 1e9:.0f}")


def isolated_line(cd: float, tile: float) -> Pattern:
    return Pattern(
        tile, tile, ((tile / 2 - cd / 2, tile / 2 + cd / 2, 0.0, tile),), "isolated_line"
    )


def isolated_space(cd: float, tile: float) -> Pattern:
    return Pattern(
        tile,
        tile,
        ((tile / 2 - cd / 2, tile / 2 + cd / 2, 0.0, tile),),
        "isolated_space",
        tone="bright",
    )


def contacts(pitch: float, cd: float) -> Pattern:
    """Square openings of side ``cd`` in a dark field, on a square ``pitch``."""
    c = pitch / 2
    return Pattern(
        pitch, pitch, ((c - cd / 2, c + cd / 2, c - cd / 2, c + cd / 2),), "contacts", tone="bright"
    )


def elbow(cd: float, arm: float, tile: float) -> Pattern:
    a = (tile - arm) / 2
    return Pattern(tile, tile, ((a, a + cd, a, a + arm), (a + cd, a + arm, a, a + cd)), "elbow")


def line_end(cd: float, gap: float, tile: float) -> Pattern:
    xc = tile / 2
    return Pattern(
        tile,
        tile,
        (
            (xc - cd / 2, xc + cd / 2, 0.0, tile / 2 - gap / 2),
            (xc - cd / 2, xc + cd / 2, tile / 2 + gap / 2, tile),
        ),
        "line_end",
    )


PATTERNS = ("lines", "hlines", "isolated_line", "isolated_space", "contacts", "elbow", "line_end")


def pad(m: np.ndarray, factor: int, value: complex = 1.0) -> np.ndarray:
    """Embed ``m`` in the centre of a tile ``factor`` times larger filled with ``value``,
    so that the periodic images of an isolated object move ``factor`` times further away."""
    ny, nx = m.shape
    out = np.full((ny * factor, nx * factor), value, complex)
    i0, j0 = (ny * factor - ny) // 2, (nx * factor - nx) // 2
    out[i0 : i0 + ny, j0 : j0 + nx] = m
    return out
