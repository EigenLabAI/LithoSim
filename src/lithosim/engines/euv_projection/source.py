"""Illumination: the set of source points and their weights.

A source point ``(s_x, s_y)`` is given in pupil units, so ``|s| = sigma`` is the
partial-coherence factor; weights sum to 1. Shapes:

* ``point``: one on-axis point (coherent illumination);
* ``disc``: radius ``sigma``;
* ``annular``: between ``sigma_in`` and ``sigma``;
* ``dipole_x`` / ``dipole_y``: two discs of radius ``radius`` centred at ``±sigma``;
* ``quasar``: four discs of radius ``radius`` at ``sigma`` on the diagonals
  (``quadrupole``: on the axes).

Sampling is a Cartesian grid with ``n`` points across the diameter of the bounding
circle; every grid point inside the shape gets the same weight, so the quadrature
converges as the grid is refined. :func:`Source.from_points` wraps any other set.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SHAPES = ("point", "disc", "annular", "dipole_x", "dipole_y", "quasar", "quadrupole")


@dataclass(frozen=True)
class Source:
    shape: str = "disc"
    sigma: float = 0.5
    sigma_in: float = 0.0
    radius: float = 0.2
    n: int = 15
    custom: tuple | None = None  # ((sx...), (sy...), (w...))

    @classmethod
    def from_points(cls, sx, sy, w=None) -> Source:
        sx, sy = np.asarray(sx, float), np.asarray(sy, float)
        w = np.full(sx.size, 1.0 / sx.size) if w is None else np.asarray(w, float) / np.sum(w)
        return cls("custom", float(np.hypot(sx, sy).max()), custom=(tuple(sx), tuple(sy), tuple(w)))

    @property
    def sigma_max(self) -> float:
        """Largest ``|s|`` of the shape."""
        if self.shape == "point":
            return 0.0
        if self.shape in ("dipole_x", "dipole_y", "quasar", "quadrupole"):
            return self.sigma + self.radius
        return self.sigma

    def points(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(s_x, s_y, w)`` with ``sum w = 1``."""
        if self.shape == "custom":
            sx, sy, w = (np.array(a) for a in self.custom)
            return sx, sy, w
        if self.shape == "point" or self.sigma_max == 0:
            return np.array([0.0]), np.array([0.0]), np.array([1.0])
        if self.shape not in SHAPES:
            raise ValueError(f"unknown source shape {self.shape!r}")
        R = self.sigma_max
        if R > 1 + 1e-9:
            raise ValueError("source extends beyond the pupil (sigma > 1)")
        g = (np.arange(self.n) + 0.5) / self.n * 2 * R - R
        X, Y = np.meshgrid(g, g)
        r2 = X**2 + Y**2
        if self.shape == "disc":
            keep = r2 <= self.sigma**2
        elif self.shape == "annular":
            if not self.sigma_in < self.sigma:
                raise ValueError("annular source needs sigma_in < sigma")
            keep = (r2 <= self.sigma**2) & (r2 >= self.sigma_in**2)
        else:
            c = self.sigma
            d = c / np.sqrt(2)
            centres = {
                "dipole_x": [(c, 0), (-c, 0)],
                "dipole_y": [(0, c), (0, -c)],
                "quadrupole": [(c, 0), (-c, 0), (0, c), (0, -c)],
                "quasar": [(d, d), (-d, d), (d, -d), (-d, -d)],
            }[self.shape]
            keep = np.zeros_like(X, bool)
            for cx, cy in centres:
                keep |= (X - cx) ** 2 + (Y - cy) ** 2 <= self.radius**2
        if not keep.any():
            raise ValueError("source sampling too coarse: no point falls inside the shape")
        x, y = X[keep], Y[keep]
        return x, y, np.full(x.size, 1.0 / x.size)

    def map(self, n: int = 101) -> np.ndarray:
        """Boolean picture of the shape on ``[-1, 1]^2`` (for plots)."""
        fine = Source(self.shape, self.sigma, self.sigma_in, self.radius, n=4 * self.n)
        sx, sy, _ = (self if self.shape == "custom" else fine).points()
        img = np.zeros((n, n))
        i = np.clip(np.round((sy + 1) / 2 * (n - 1)).astype(int), 0, n - 1)
        j = np.clip(np.round((sx + 1) / 2 * (n - 1)).astype(int), 0, n - 1)
        img[i, j] = 1
        return img
