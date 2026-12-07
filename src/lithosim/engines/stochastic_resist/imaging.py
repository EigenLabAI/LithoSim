"""Scalar partially coherent imaging of thin binary masks (Abbe's method).

This is the engine's own, deliberately small image model, so the project runs on
its own: a periodic thin (Kirchhoff) mask, a circular pupil with exact defocus,
and a source sampled in pupil coordinates. Any other imaging code can feed the
resist instead through :class:`~stochastic_resist.common.AerialImage`.

Conventions: SI units; the grid is periodic with ``nx`` columns (x) and ``ny``
rows (y) of square ``pixel`` pitch and its origin at the array centre. Images
are normalised so that a clear mask gives intensity 1 for any source inside
the pupil.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EUV_WAVELENGTH = 13.5e-9


@dataclass(frozen=True)
class Grid:
    nx: int
    ny: int
    pixel: float  # [m]

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)

    @property
    def width(self) -> float:
        return self.nx * self.pixel

    @property
    def height(self) -> float:
        return self.ny * self.pixel

    def x(self) -> np.ndarray:
        return (np.arange(self.nx) - self.nx // 2) * self.pixel

    def y(self) -> np.ndarray:
        return (np.arange(self.ny) - self.ny // 2) * self.pixel

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(self.x(), self.y())

    def freqs(self) -> tuple[np.ndarray, np.ndarray]:
        """Spatial frequencies [1/m] in FFT order, as (FX, FY) meshes."""
        fx = np.fft.fftfreq(self.nx, self.pixel)
        fy = np.fft.fftfreq(self.ny, self.pixel)
        return np.meshgrid(fx, fy)


# ------------------------------------------------------------------ patterns
@dataclass(frozen=True)
class LineSpace:
    """Vertical lines (resist that should remain) of width ``cd`` at ``pitch``.

    The mask is dark (transmission 0) on the lines and clear on the spaces, so a
    positive-tone resist clears the spaces. Line centres sit at
    ``x = (i + 1/2) pitch - width/2``; the grid width must be a whole number of
    pitches so the periodic image is exact.
    """

    pitch: float
    cd: float

    def grid(self, n_pitches: int, length: float, pixel: float) -> Grid:
        nx = int(round(n_pitches * self.pitch / pixel))
        if abs(nx * pixel - n_pitches * self.pitch) > 1e-6 * pixel:
            raise ValueError("pitch must be a whole number of pixels")
        return Grid(nx, int(round(length / pixel)), pixel)

    def line_centres(self, grid: Grid) -> np.ndarray:
        n = int(round(grid.width / self.pitch))
        return (np.arange(n) + 0.5) * self.pitch - grid.width / 2

    def space_centres(self, grid: Grid) -> np.ndarray:
        return (
            self.line_centres(grid)
            + self.pitch / 2
            - grid.width * (self.line_centres(grid) + self.pitch / 2 >= grid.width / 2)
        )

    def mask(self, grid: Grid) -> np.ndarray:
        X, _ = grid.mesh()
        d = np.full(grid.shape, np.inf)
        for c in self.line_centres(grid):
            d = np.minimum(d, np.abs(X - c))
        # area-weighted edge pixels: exact fraction of the pixel covered by the line
        cover = np.clip(self.cd / 2 - d + grid.pixel / 2, 0, grid.pixel) / grid.pixel
        return 1.0 - cover

    def fourier_coefficient(self, n: int) -> float:
        """Coefficient c_n of the 1-D transmission about a line centre."""
        f = self.cd / self.pitch
        return (1.0 if n == 0 else 0.0) - f * float(np.sinc(n * f))


@dataclass(frozen=True)
class Contacts:
    """Square contact holes (clear) of side ``size`` on a square ``pitch`` lattice."""

    pitch: float
    size: float

    def grid(self, n_pitches: int, pixel: float) -> Grid:
        n = int(round(n_pitches * self.pitch / pixel))
        if abs(n * pixel - n_pitches * self.pitch) > 1e-6 * pixel:
            raise ValueError("pitch must be a whole number of pixels")
        return Grid(n, n, pixel)

    def centres(self, grid: Grid) -> np.ndarray:
        n = int(round(grid.width / self.pitch))
        c = (np.arange(n) + 0.5) * self.pitch - grid.width / 2
        cx, cy = np.meshgrid(c, c)
        return np.column_stack([cx.ravel(), cy.ravel()])

    def mask(self, grid: Grid) -> np.ndarray:
        X, Y = grid.mesh()
        t = np.zeros(grid.shape)
        h = grid.pixel / 2
        for cx, cy in self.centres(grid):
            fx = np.clip(self.size / 2 - np.abs(X - cx) + h, 0, grid.pixel) / grid.pixel
            fy = np.clip(self.size / 2 - np.abs(Y - cy) + h, 0, grid.pixel) / grid.pixel
            t = np.maximum(t, fx * fy)
        return t


# ------------------------------------------------------------------ sources
def source_points(kind: str = "dipole", step: float = 0.1, **p) -> tuple[np.ndarray, np.ndarray]:
    """Sample an illumination shape in pupil coordinates (sigma units).

    ``kind``: ``coherent``; ``conventional`` (``sigma``); ``annular`` (``inner``,
    ``outer``); ``dipole`` (``inner``, ``outer``, ``opening_deg``, poles on x).
    Returns ``(points (n, 2), weights (n,))`` with weights summing to 1 (uniform
    intensity over the shape, sampled on a square grid of pitch ``step``).
    """
    if kind == "coherent":
        return np.zeros((1, 2)), np.ones(1)
    g = np.arange(-1.0, 1.0 + 1e-12, step)
    sx, sy = np.meshgrid(g, g)
    sx, sy = sx.ravel(), sy.ravel()
    r = np.hypot(sx, sy)
    if kind == "conventional":
        keep = r <= p.get("sigma", 0.5) + 1e-12
    elif kind == "annular":
        keep = (r >= p.get("inner", 0.5) - 1e-12) & (r <= p.get("outer", 0.8) + 1e-12)
    elif kind == "dipole":
        half = np.radians(p.get("opening_deg", 90.0)) / 2
        ang = np.abs(np.arctan2(sy, np.abs(sx)))
        keep = (
            (r >= p.get("inner", 0.5) - 1e-12) & (r <= p.get("outer", 0.9) + 1e-12) & (ang <= half)
        )
    else:
        raise ValueError(f"unknown source kind {kind!r}")
    if not keep.any():
        raise ValueError("source shape contains no sample points; reduce step")
    pts = np.column_stack([sx[keep], sy[keep]])
    return pts, np.full(len(pts), 1.0 / len(pts))


# ------------------------------------------------------------------ imaging
def pupil(grid: Grid, na: float, wavelength: float, defocus: float = 0.0, shift=(0.0, 0.0)):
    """Circular pupil evaluated at ``f + shift`` with the exact defocus phase."""
    FX, FY = grid.freqs()
    fx, fy = FX + shift[0], FY + shift[1]
    f2 = fx**2 + fy**2
    inside = f2 <= (na / wavelength) ** 2 * (1 + 1e-12)
    P = inside.astype(complex)
    if defocus:
        kz = np.sqrt(np.maximum(1.0 - wavelength**2 * f2, 0.0))
        P *= np.exp(2j * np.pi * defocus / wavelength * (kz - 1.0))
    return P


def aerial_image(
    mask: np.ndarray,
    grid: Grid,
    na: float = 0.33,
    wavelength: float = EUV_WAVELENGTH,
    source=("dipole", {}),
    defocus: float = 0.0,
    source_step: float = 0.1,
) -> np.ndarray:
    """Abbe sum over source points: ``I = sum_s w_s |IFFT(M P(f + f_s))|^2``.

    Tilting the illumination by ``f_s = sigma NA / lambda`` is equivalent to
    shifting the pupil, which keeps the mask spectrum on the FFT grid.
    """
    kind, params = source
    pts, w = source_points(kind, source_step, **params)
    M = np.fft.fft2(np.asarray(mask, complex))
    I = np.zeros(grid.shape)
    for (sx, sy), wi in zip(pts, w, strict=True):
        f0 = (sx * na / wavelength, sy * na / wavelength)
        E = np.fft.ifft2(M * pupil(grid, na, wavelength, defocus, f0))
        I += wi * np.abs(E) ** 2
    return I


def coherent_line_space(x: np.ndarray, pattern: LineSpace, na: float, wavelength: float):
    """Closed-form on-axis coherent image of an infinite line/space grating.

    ``I(x) = |sum_{|n| <= p NA / lambda} c_n exp(2 pi i n (x - x_c) / p)|^2`` with
    ``c_n`` the transmission's Fourier coefficients about a line centre ``x_c``.
    """
    nmax = int(np.floor(pattern.pitch * na / wavelength + 1e-12))
    E = np.zeros_like(x, dtype=complex)
    for n in range(-nmax, nmax + 1):
        E += pattern.fourier_coefficient(n) * np.exp(2j * np.pi * n * x / pattern.pitch)
    return np.abs(E) ** 2


def interference_image(pattern: LineSpace, grid: Grid, contrast: float = 1.0) -> np.ndarray:
    """Two-beam interference fringes, as in EUV interference lithography (EUV-IL).

    ``I(x) = 1 - V cos(2 pi (x - x_c) / p)`` with fringe period ``p`` equal to the
    pattern pitch, minima (dark) on the line centres ``x_c`` and mean 1, so the
    dose map is the mean dose times ``I``. ``V`` is the fringe visibility; V = 1 for
    two equal, fully coherent beams. The image does not depend on focus.
    """
    if not 0.0 <= contrast <= 1.0:
        raise ValueError("contrast must be in [0, 1]")
    X, _ = grid.mesh()
    xc = pattern.line_centres(grid)[0]
    return 1.0 - contrast * np.cos(2 * np.pi * (X - xc) / pattern.pitch)


__all__ = [
    "EUV_WAVELENGTH",
    "Grid",
    "LineSpace",
    "Contacts",
    "source_points",
    "pupil",
    "aerial_image",
    "coherent_line_space",
    "interference_image",
]
