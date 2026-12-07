"""Post-exposure bake: acid diffusion, acid-quencher neutralisation, deprotection.

    da/dt = D_a lap(a) - k_q a q - k_loss a
    dq/dt =           - k_q a q
    dm/dt =           - k_r a m

``a`` acid and ``q`` quencher number densities [1/m^3], ``m`` protected fraction
(1 = fully protected). No-flux boundaries on every face (film top and bottom and
the lateral edges of the simulated cell).

Numerics: Strang splitting ``R(dt/2) L(dt) R(dt/2)``.

* ``L`` is the linear part (diffusion and first-order loss). The cell-centred
  Neumann Laplacian is diagonalised by the type-II DCT, with eigenvalues
  ``(2 - 2 cos(pi k / n)) / h^2`` per axis, so each step is one forward and one
  inverse 3-D DCT. ``scheme="implicit"`` applies backward Euler,
  ``1 / (1 + dt (D lambda + k_loss))`` (unconditionally stable, positivity
  preserving, first order); ``scheme="exponential"`` applies the exact
  propagator ``exp(-dt (D lambda + k_loss))`` of the semi-discrete system.
* ``R`` is the local reaction, solved exactly. With ``d = a - q`` conserved by
  neutralisation, ``a(t) = d a0 / (d - q0 expm1(-k_q d t))``, ``q = a - d``, and the
  acid exposure ``int a dt`` follows from ``d ln a/dt = -k_q q``; deprotection is
  then ``m <- m exp(-k_r int a dt)``. Every update keeps a, q >= 0 and 0 <= m <= 1.

With exact sub-steps the splitting is second order in ``dt``; with backward Euler it
is first order. Both are checked by the validation suite.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import dctn, idctn


@dataclass(frozen=True)
class Bake:
    q0: float = 3.0e25  # initial quencher [1/m^3] (0.03 per nm^3)
    diffusivity: float = 1.5e-19  # acid diffusivity [m^2/s] (0.15 nm^2/s)
    k_q: float = 1.0e-26  # neutralisation rate constant [m^3/s] (10 nm^3/s)
    k_r: float = 4.0e-28  # deprotection rate constant [m^3/s] (0.4 nm^3/s)
    k_loss: float = 0.0  # first-order acid loss [1/s]
    time: float = 60.0  # bake time [s]
    steps: int = 30
    scheme: str = "exponential"  # or "implicit"

    @property
    def diffusion_length(self) -> float:
        """sqrt(2 D t) [m], the rms acid displacement along one axis."""
        return float(np.sqrt(2 * self.diffusivity * self.time))


def laplacian_eigenvalues(shape: tuple[int, ...], spacing: tuple[float, ...]) -> np.ndarray:
    """Eigenvalues (positive) of minus the cell-centred Neumann Laplacian."""
    lam = np.zeros(shape)
    for ax, (n, h) in enumerate(zip(shape, spacing, strict=True)):
        k = np.arange(n)
        e = (2 - 2 * np.cos(np.pi * k / n)) / h**2
        sh = [1] * len(shape)
        sh[ax] = n
        lam = lam + e.reshape(sh)
    return lam


def linear_factor(lam: np.ndarray, bake: Bake, dt: float) -> np.ndarray:
    rate = bake.diffusivity * lam + bake.k_loss
    if bake.scheme == "implicit":
        return 1.0 / (1.0 + dt * rate)
    if bake.scheme == "exponential":
        return np.exp(-dt * rate)
    raise ValueError("scheme must be 'implicit' or 'exponential'")


def react(a: np.ndarray, q: np.ndarray, m: np.ndarray, bake: Bake, t: float):
    """Exact solution of the local reaction over a time ``t``; returns (a, q, m)."""
    k = bake.k_q
    if k == 0 or not np.any(q > 0):
        expo = a * t
        return a, q, m * np.exp(-bake.k_r * expo)
    d = a - q
    scale = np.maximum(a + q, 1e-300)
    small = np.abs(d) * k * t < 1e-9 * np.maximum(scale * k * t, 1e-300)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        den = d - q * np.expm1(-k * d * t)
        a_new = np.where(small, a / (1 + k * a * t), d * a / den)
    a_new = np.where(np.isfinite(a_new), a_new, 0.0)
    a_new = np.clip(a_new, 0.0, a)
    q_new = np.clip(a_new - d, 0.0, q)
    # int a dt: use the larger of a, q in the logarithm for accuracy
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        via_a = np.log(np.where(a_new > 0, a / np.maximum(a_new, 1e-300), 1.0)) / k + d * t
        via_q = np.log(np.where(q_new > 0, q / np.maximum(q_new, 1e-300), 1.0)) / k
    expo = np.where(small, np.log1p(k * a * t) / k, np.where(a_new >= q_new, via_a, via_q))
    expo = np.clip(np.where(np.isfinite(expo), expo, a * t), 0.0, a * t)
    return a_new, q_new, m * np.exp(-bake.k_r * expo)


def bake_film(acid: np.ndarray, spacing: tuple[float, float, float], bake: Bake):
    """Run the bake on an acid field (nz, ny, nx) [1/m^3]; returns (a, q, m)."""
    a = np.asarray(acid, float).copy()
    q = np.full_like(a, bake.q0)
    m = np.ones_like(a)
    dt = bake.time / bake.steps
    lam = laplacian_eigenvalues(a.shape, spacing)
    fac = linear_factor(lam, bake, dt)
    for _ in range(bake.steps):
        a, q, m = react(a, q, m, bake, dt / 2)
        if bake.diffusivity > 0 or bake.k_loss > 0:
            a = idctn(dctn(a, type=2, norm="ortho") * fac, type=2, norm="ortho")
            a = np.maximum(a, 0.0)  # removes round-off negatives only
        a, q, m = react(a, q, m, bake, dt / 2)
    return a, q, m


__all__ = ["Bake", "laplacian_eigenvalues", "linear_factor", "react", "bake_film"]
