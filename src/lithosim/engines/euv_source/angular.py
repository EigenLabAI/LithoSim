"""Angular distribution of the emission and photon-direction sampling.

``w(mu)``, ``mu = cos(theta)`` with theta from the source +z axis (the laser
direction), is normalised over the sphere: ``2 pi ∫_{-1}^{1} w dmu = 1``.

* ``quadratic``: ``w ∝ 1 + a mu + b mu^2`` (isotropic for a = b = 0). With
  ``a < 0`` the plasma is brighter towards -z, back towards the laser and the
  collector, as laser-produced plasmas are; the model is a prescribed shape, not a
  computed one.
* ``table``: any non-negative weights tabulated on polar angles, interpolated
  linearly in ``mu`` and normalised numerically.

Directions are sampled by inverting the cumulative distribution of ``mu`` on a
fine table (azimuth uniform). The sampler receives an explicit
``numpy.random.Generator``, so the deterministic physics never touches a global
random state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

KINDS = ("quadratic", "table")


@dataclass(frozen=True)
class Angular:
    kind: str = "quadratic"
    a: float = 0.0
    b: float = 0.0
    theta_deg: tuple[float, ...] = field(default=())  # table kind
    weight: tuple[float, ...] = field(default=())
    n_table: int = 20001

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"angular kind must be one of {KINDS}")
        if self.kind == "quadratic":
            mu = np.linspace(-1, 1, 2001)
            if np.any(1 + self.a * mu + self.b * mu**2 < -1e-12):
                raise ValueError("1 + a mu + b mu^2 must be non-negative on [-1, 1]")
        else:
            if len(self.theta_deg) < 2 or len(self.theta_deg) != len(self.weight):
                raise ValueError("table needs matching theta_deg and weight of length >= 2")
            if np.any(np.asarray(self.weight) < 0):
                raise ValueError("weights must be non-negative")

    # ----------------------------------------------------------------- density
    def _raw(self, mu) -> np.ndarray:
        mu = np.asarray(mu, float)
        if self.kind == "quadratic":
            return 1 + self.a * mu + self.b * mu**2
        th = np.radians(np.asarray(self.theta_deg, float))
        m = np.cos(th)
        order = np.argsort(m)
        return np.interp(mu, m[order], np.asarray(self.weight, float)[order])

    @cached_property
    def _norm(self) -> float:
        """``2 pi ∫ raw dmu``: exact for the quadratic, dense trapezoid for tables."""
        if self.kind == "quadratic":
            return 4 * np.pi * (1 + self.b / 3)
        mu = np.linspace(-1, 1, self.n_table)
        return float(2 * np.pi * np.trapezoid(self._raw(mu), mu))

    def density(self, mu) -> np.ndarray:
        """``w(mu)`` [1/sr]."""
        return self._raw(mu) / self._norm

    def __call__(self, theta) -> np.ndarray:
        """``w(theta)`` [1/sr], the callable the collector contract expects."""
        return self.density(np.cos(theta))

    # ------------------------------------------------------------- integrals
    def fraction(self, mu_lo: float = -1.0, mu_hi: float = 1.0) -> float:
        """Share of the emission with ``mu_lo <= mu <= mu_hi``."""
        if self.kind == "quadratic":
            F = lambda m: m + self.a * m**2 / 2 + self.b * m**3 / 3  # noqa: E731
            return float(2 * np.pi * (F(mu_hi) - F(mu_lo)) / self._norm)
        mu = np.linspace(mu_lo, mu_hi, self.n_table)
        return float(2 * np.pi * np.trapezoid(self.density(mu), mu))

    def mean_mu(self) -> float:
        """``<mu>`` over the sphere (analytic for the quadratic)."""
        if self.kind == "quadratic":
            return float(self.a / 3 / (1 + self.b / 3))
        mu = np.linspace(-1, 1, self.n_table)
        return float(2 * np.pi * np.trapezoid(mu * self.density(mu), mu))

    def collector_fraction(self) -> float:
        """Share emitted into the -z hemisphere (towards the collector)."""
        return self.fraction(-1.0, 0.0)

    # --------------------------------------------------------------- sampling
    @cached_property
    def _cdf(self) -> tuple[np.ndarray, np.ndarray]:
        mu = np.linspace(-1, 1, self.n_table)
        w = self._raw(mu)
        c = np.concatenate([[0], np.cumsum((w[1:] + w[:-1]) / 2 * np.diff(mu))])
        return mu, c / c[-1]

    def sample_mu(self, n: int, rng: np.random.Generator) -> np.ndarray:
        mu, c = self._cdf
        return np.interp(rng.random(n), c, mu)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """``n`` unit direction vectors (n, 3) in the source frame."""
        mu = self.sample_mu(n, rng)
        phi = rng.random(n) * 2 * np.pi
        s = np.sqrt(np.clip(1 - mu * mu, 0, None))
        return np.column_stack([s * np.cos(phi), s * np.sin(phi), mu])
