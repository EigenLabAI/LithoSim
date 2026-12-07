"""Absorbed-irradiance footprints on a mirror surface.

On a mirror near a pupil plane the illuminated footprint has the shape of the
illumination pupil: a disc (conventional), a ring (annular), two poles (dipole) or
four (quadrupole). Away from the pupil the footprint is a single disc, possibly off
centre. Edges are softened with a tanh profile of width ``edge`` (a fraction of the
footprint radius) so the load is smooth, as real footprints are, and the azimuthal
series converges. Every footprint is scaled to the requested absorbed power [W].
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

KINDS = ("disc", "gaussian", "annular", "dipole", "quadrupole", "offset")


def _soft(d: np.ndarray, width: float) -> np.ndarray:
    """1 inside (d < 0), 0 outside, tanh transition of ``width``."""
    return 0.5 * (1.0 - np.tanh(d / max(width, 1e-12)))


def shape(
    kind: str,
    radius: float,
    inner: float = 0.5,
    outer: float = 0.9,
    pole_offset: float = 0.6,
    pole_radius: float = 0.3,
    angle: float = 0.0,
    edge: float = 0.03,
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Unnormalised footprint f(r, theta) with peak about 1.

    ``radius`` [m] is the footprint radius (the full pupil). ``inner``/``outer`` are
    the annulus radii and ``pole_offset``/``pole_radius`` the pole centre and radius,
    all as fractions of ``radius``. ``angle`` [rad] rotates the pattern.
    """
    if kind not in KINDS:
        raise ValueError(f"footprint kind must be one of {KINDS}")
    w = edge * radius

    def disc_at(r, th, cx, cy, rp):
        x, y = r * np.cos(th), r * np.sin(th)
        return _soft(np.hypot(x - cx, y - cy) - rp, w)

    def f(r, th):
        r = np.asarray(r, float)
        th = np.asarray(th, float) - angle
        if kind == "disc":
            return _soft(r - radius, w)
        if kind == "gaussian":
            return np.exp(-2 * (r / radius) ** 2)
        if kind == "annular":
            return _soft(r - outer * radius, w) * _soft(inner * radius - r, w)
        c, rp = pole_offset * radius, pole_radius * radius
        if kind == "dipole":
            return disc_at(r, th, c, 0, rp) + disc_at(r, th, -c, 0, rp)
        if kind == "quadrupole":
            s = c / np.sqrt(2)
            return sum(disc_at(r, th, sx * s, sy * s, rp) for sx in (1, -1) for sy in (1, -1))
        # offset: one disc of radius pole_radius at pole_offset along x
        return disc_at(r, th, c, 0, rp)

    return f


def footprint(kind: str, power: float, radius: float, mirror_radius: float, **kw):
    """Footprint q(r, theta) [W/m^2] scaled to ``power`` [W] absorbed on the mirror."""
    f = shape(kind, radius, **kw)
    nr, nt = 600, 720
    rr = (np.arange(nr) + 0.5) * mirror_radius / nr
    tt = np.arange(nt) * 2 * np.pi / nt
    vals = np.broadcast_to(f(rr[None, :], tt[:, None]), (nt, nr))
    integral = np.sum(vals * rr[None, :]) * (mirror_radius / nr) * (2 * np.pi / nt)
    scale = power / integral

    def q(r, th):
        return scale * f(r, th) * (np.asarray(r) <= mirror_radius)

    q.kind, q.power = kind, power  # type: ignore[attr-defined]
    return q


def from_grid(flux: np.ndarray, r: np.ndarray, theta: np.ndarray):
    """Wrap a gridded :class:`~thermal_vacuum.common.HeatLoad` flux as q(r, theta)
    (linear in r, periodic linear in theta, zero outside the sampled radii)."""
    flux = np.asarray(flux, float)
    r = np.asarray(r, float)
    theta = np.asarray(theta, float)
    dth = theta[1] - theta[0]
    nt = len(theta)

    def q(rq, tq):
        rq, tq = np.broadcast_arrays(np.asarray(rq, float), np.asarray(tq, float))
        u = (np.mod(tq - theta[0], 2 * np.pi)) / dth
        i0 = np.floor(u).astype(int) % nt
        i1 = (i0 + 1) % nt
        a = (u - np.floor(u)).ravel()
        rf = rq.ravel()
        rows = np.stack([np.interp(rf, r, flux[i], right=0.0) for i in range(nt)])
        k = np.arange(rf.size)
        out = (1 - a) * rows[i0.ravel(), k] + a * rows[i1.ravel(), k]
        return out.reshape(rq.shape)

    return q
