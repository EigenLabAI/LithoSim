"""Ellipsoidal normal-incidence collector: geometry and exact ray operations.

The mirror is part of a prolate ellipsoid of revolution about the z axis with
its first focus F1 at the plasma (origin, ``source`` frame) and its second
focus F2 at the intermediate focus (IF), ``z = L``. With ``c = L / 2`` and the
mirror vertex a distance ``v`` behind the source (``z = -v``)::

    a = c + v,   b^2 = a^2 - c^2,   (x^2 + y^2) / b^2 + (z - c)^2 / a^2 = 1.

A ray leaving F1 along the unit vector ``u`` meets the surface at ``s u`` where
``s`` is the positive root of

    A s^2 - 2 (u_z c / a^2) s + (c^2 / a^2 - 1) = 0,  A = (1 - u_z^2) / b^2 + u_z^2 / a^2.

(F1 is inside the ellipsoid, so the constant term is negative and exactly one
root is positive.) The inward unit normal is ``-grad / |grad|`` with
``grad = (x / b^2, y / b^2, (z - c) / a^2)``, and the mirror reflection is
``d = u - 2 (u . n) n``. Every reflected ray from F1 passes through F2: the
validation suite checks this to round-off.

The collector accepts emission directions whose angle ``beta`` from the
backward axis (``-z``) lies in ``[beta_in, beta_out]``: ``beta_in`` is the
central hole (drive-laser and debris path), ``beta_out`` the rim.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Ellipsoid:
    L: float = 1.2  # F1 -> F2 distance [m]
    v: float = 0.15  # source -> mirror vertex distance [m]

    @property
    def c(self) -> float:
        return self.L / 2

    @property
    def a(self) -> float:
        return self.c + self.v

    @property
    def b(self) -> float:
        return float(np.sqrt(self.a**2 - self.c**2))

    def hit(self, u: np.ndarray) -> np.ndarray:
        """Intersection points of rays from F1 along unit vectors ``u`` (n, 3)."""
        u = np.asarray(u, float)
        a2, b2, c = self.a**2, self.b**2, self.c
        uz = u[:, 2]
        A = (1 - uz**2) / b2 + uz**2 / a2
        Bh = uz * c / a2
        C0 = c**2 / a2 - 1
        s = (Bh + np.sqrt(Bh**2 - A * C0)) / A
        return s[:, None] * u

    def normal(self, p: np.ndarray) -> np.ndarray:
        """Inward (towards the foci) unit normals at surface points ``p``."""
        g = np.c_[p[:, 0] / self.b**2, p[:, 1] / self.b**2, (p[:, 2] - self.c) / self.a**2]
        return -g / np.linalg.norm(g, axis=1, keepdims=True)

    def residual(self, p: np.ndarray) -> np.ndarray:
        """Implicit-surface residual (0 on the mirror)."""
        return (p[:, 0] ** 2 + p[:, 1] ** 2) / self.b**2 + (p[:, 2] - self.c) ** 2 / self.a**2 - 1

    @property
    def f2(self) -> np.ndarray:
        return np.array([0.0, 0.0, self.L])


def reflect(u: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Specular reflection ``u - 2 (u . n) n``."""
    return u - 2 * np.sum(u * n, axis=1, keepdims=True) * n


def incidence_angle(u: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Angle between the incoming ray and the surface normal [rad]."""
    return np.arccos(np.clip(np.abs(np.sum(u * n, axis=1)), 0, 1))


def line_distance(p: np.ndarray, d: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Distance from point ``q`` to the lines ``p + t d`` (``d`` unit)."""
    w = q[None, :] - p
    return np.linalg.norm(w - np.sum(w * d, axis=1, keepdims=True) * d, axis=1)


def plane_hit(p: np.ndarray, d: np.ndarray, z: float) -> np.ndarray:
    """Intersection of rays ``p + t d`` with the plane ``z = const``."""
    t = (z - p[:, 2]) / d[:, 2]
    return p + t[:, None] * d


def directions(beta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Unit vectors at angle ``beta`` from the backward axis (-z) and azimuth ``phi``."""
    sb = np.sin(beta)
    return np.c_[sb * np.cos(phi), sb * np.sin(phi), -np.cos(beta)]


def ring_quadrature(beta_in: float, beta_out: float, n_beta: int, n_phi: int):
    """Directions and exact solid angles of a (beta, phi) cell grid.

    Cells are equal in ``cos beta`` (equal solid angle per ring), with the
    ray at the cell's ``cos beta`` midpoint. ``sum(dOmega)`` equals the
    analytic ``2 pi (cos beta_in - cos beta_out)`` exactly.
    """
    cb = np.linspace(np.cos(beta_in), np.cos(beta_out), n_beta + 1)
    cmid = (cb[:-1] + cb[1:]) / 2
    beta = np.arccos(cmid)
    dphi = 2 * np.pi / n_phi
    phi = (np.arange(n_phi) + 0.5) * dphi
    B, P = np.meshgrid(beta, phi, indexing="ij")
    dO = np.repeat((cb[:-1] - cb[1:])[:, None] * dphi, n_phi, axis=1)
    return directions(B.ravel(), P.ravel()), dO.ravel(), B.ravel(), P.ravel()


def monte_carlo(beta_in: float, beta_out: float, n: int, rng: np.random.Generator):
    """Uniform random directions over the same solid-angle band (equal weights)."""
    c = rng.uniform(np.cos(beta_out), np.cos(beta_in), n)
    phi = rng.uniform(0, 2 * np.pi, n)
    omega = 2 * np.pi * (np.cos(beta_in) - np.cos(beta_out))
    beta = np.arccos(c)
    return directions(beta, phi), np.full(n, omega / n), beta, phi
