"""One-dimensional transient heat conduction through a layered slab.

    rho c_p dT/dt = d/dx (k dT/dx) + Q_v(x, t),   0 < x < L,

with linear finite elements on a (possibly non-uniform, layered) mesh and the
theta time scheme (theta = 1 backward Euler, 1/2 Crank-Nicolson). Each end carries
a boundary condition built from any combination of

* a prescribed temperature,
* an imposed heat flux into the slab q [W/m^2],
* convection h (T_inf - T),
* radiation eps sigma (T_sur^4 - T^4),

solved with Newton's method at every step. The consistent-mass scheme conserves the
discrete energy exactly, so :func:`solve` reports the energy-balance residual.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .common.units import SIGMA_SB


@dataclass(frozen=True)
class End:
    """Boundary condition at one end of the slab (all heat flows positive *into* it)."""

    temperature: float | None = None  # Dirichlet [K]
    flux: float | Callable[[float], float] = 0.0  # imposed flux into the slab [W/m^2]
    h: float = 0.0  # convection coefficient [W/(m^2 K)]
    t_inf: float = 293.15  # convection reference [K]
    eps: float = 0.0  # emissivity
    t_sur: float = 293.15  # radiation surroundings [K]

    def q(self, T: float, t: float) -> tuple[float, float]:
        """Heat flux into the slab and its derivative with respect to T."""
        qf = self.flux(t) if callable(self.flux) else self.flux
        q = qf + self.h * (self.t_inf - T) + self.eps * SIGMA_SB * (self.t_sur**4 - T**4)
        return q, -self.h - 4 * self.eps * SIGMA_SB * T**3


@dataclass(frozen=True)
class Layer:
    thickness: float
    k: float
    rho_cp: float  # volumetric heat capacity [J/(m^3 K)]
    cells: int = 20


def mesh(layers: list[Layer]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Node positions and per-element k and rho c_p."""
    x = [0.0]
    k, c = [], []
    for ly in layers:
        x.extend(x[-1] + ly.thickness * np.arange(1, ly.cells + 1) / ly.cells)
        k += [ly.k] * ly.cells
        c += [ly.rho_cp] * ly.cells
    return np.array(x), np.array(k), np.array(c)


def _matrices(x, k, c):
    n = len(x)
    h = np.diff(x)
    K = np.zeros((n, n))
    M = np.zeros((n, n))
    for e in range(n - 1):
        i = slice(e, e + 2)
        K[i, i] += k[e] / h[e] * np.array([[1, -1], [-1, 1]])
        M[i, i] += c[e] * h[e] / 6 * np.array([[2, 1], [1, 2]])
    return K, M


def _load(x, Q, t):
    """Consistent load vector of a volumetric source Q(x, t) (2-point Gauss per element)."""
    n = len(x)
    F = np.zeros(n)
    if Q is None:
        return F
    g = np.array([-1, 1]) / np.sqrt(3)
    for e in range(n - 1):
        a, b = x[e], x[e + 1]
        xs = 0.5 * (a + b) + 0.5 * (b - a) * g
        q = np.array([Q(xx, t) for xx in xs])
        N0, N1 = (1 - g) / 2, (1 + g) / 2
        F[e] += 0.5 * (b - a) * np.sum(q * N0)
        F[e + 1] += 0.5 * (b - a) * np.sum(q * N1)
    return F


def solve(
    layers: list[Layer],
    left: End,
    right: End,
    T0: float | Callable[[np.ndarray], np.ndarray],
    t_end: float,
    steps: int,
    theta: float = 1.0,
    source: Callable[[float, float], float] | None = None,
    save_every: int = 1,
) -> dict:
    """Transient solution. Returns node positions, saved times and temperatures, the
    boundary heat flows and the discrete energy-balance residual."""
    x, k, c = mesh(layers)
    K, M = _matrices(x, k, c)
    n = len(x)
    T = np.full(n, float(T0)) if np.isscalar(T0) else np.asarray(T0(x), float)
    dt = t_end / steps
    ends = ((0, left), (n - 1, right))
    for i, bc in ends:
        if bc.temperature is not None:
            T[i] = bc.temperature

    def bflux(Tv, t):
        q, dq = np.zeros(n), np.zeros(n)
        for i, bc in ends:
            if bc.temperature is None:
                q[i], dq[i] = bc.q(Tv[i], t)
        return q, dq

    U0 = M.sum(axis=0) @ T
    e_in = 0.0
    times, temps = [0.0], [T.copy()]
    t = 0.0
    q_old, _ = bflux(T, t)
    F_old = _load(x, source, t)
    for s in range(1, steps + 1):
        t_new = t + dt
        F_new = _load(x, source, t_new)
        Tn = T.copy()
        rhs_old = M @ T - (1 - theta) * dt * (K @ T - q_old - F_old)
        for _ in range(50):
            q_new, dq_new = bflux(Tn, t_new)
            R = M @ Tn + theta * dt * (K @ Tn - q_new - F_new) - rhs_old
            J = M + theta * dt * (K - np.diag(dq_new))
            for i, bc in ends:
                if bc.temperature is not None:
                    R[i] = Tn[i] - bc.temperature
                    J[i, :] = 0.0
                    J[i, i] = 1.0
            d = np.linalg.solve(J, -R)
            Tn += d
            if np.max(np.abs(d)) < 1e-12 * max(1.0, np.max(np.abs(Tn))):
                break
        q_new, _ = bflux(Tn, t_new)
        # reaction heat flow at Dirichlet ends (energy that entered there this step)
        react = (
            M @ (Tn - T)
            + dt * (theta * (K @ Tn) + (1 - theta) * (K @ T))
            - dt * (theta * (q_new + F_new) + (1 - theta) * (q_old + F_old))
        )
        flow_in = dt * (
            theta * (q_new.sum() + F_new.sum()) + (1 - theta) * (q_old.sum() + F_old.sum())
        )
        for i, bc in ends:
            if bc.temperature is not None:
                flow_in += react[i]
        e_in += flow_in
        T, t, q_old, F_old = Tn, t_new, q_new, F_new
        if s % save_every == 0 or s == steps:
            times.append(t)
            temps.append(T.copy())
    U = M.sum(axis=0) @ T
    scale = max(abs(e_in), abs(U - U0), 1e-300)
    return {
        "x": x,
        "t": np.array(times),
        "T": np.array(temps),
        "energy_in": e_in,
        "stored": U - U0,
        "energy_residual": abs((U - U0) - e_in) / scale,
    }


def steady(layers: list[Layer], left: End, right: End, source=None, guess: float = 300.0):
    """Steady state: K T = q(T) + F by Newton."""
    x, k, c = mesh(layers)
    K, _ = _matrices(x, k, c)
    n = len(x)
    T = np.full(n, guess)
    F = _load(x, source, np.inf)
    for _ in range(100):
        R = K @ T - F
        J = K.copy()
        for i, bc in ((0, left), (n - 1, right)):
            if bc.temperature is not None:
                R[i] = T[i] - bc.temperature
                J[i, :] = 0.0
                J[i, i] = 1.0
            else:
                q, dq = bc.q(T[i], np.inf)
                R[i] -= q
                J[i, i] -= dq
        d = np.linalg.solve(J, -R)
        T += np.clip(d, -0.5 * T, 0.5 * T)
        if np.max(np.abs(d)) < 1e-11 * np.max(np.abs(T)):
            return x, T
    raise RuntimeError("steady state did not converge")


# -- analytic references ---------------------------------------------------------------
def robin_eigenvalues(biot: float, n: int) -> np.ndarray:
    """First n roots of lambda tan(lambda) = Bi."""
    out = []
    for j in range(n):
        a, b = j * np.pi + 1e-12, j * np.pi + np.pi / 2 - 1e-12
        out.append(brentq(lambda z: z * np.tan(z) - biot, a, b))
    return np.array(out)


def slab_cooling(x, t, L, alpha, biot, t_init, t_inf, terms: int = 200) -> np.ndarray:
    """Plane wall, insulated at x=0, convection at x=L (Bi = hL/k), uniform start:
    theta/theta_i = sum C_n exp(-lambda_n^2 Fo) cos(lambda_n x/L),
    C_n = 4 sin(lambda_n) / (2 lambda_n + sin(2 lambda_n))."""
    lam = robin_eigenvalues(biot, terms)
    Cn = 4 * np.sin(lam) / (2 * lam + np.sin(2 * lam))
    fo = alpha * t / L**2
    th = np.sum(
        Cn[:, None] * np.exp(-(lam[:, None] ** 2) * fo) * np.cos(np.outer(lam, x / L)), axis=0
    )
    return t_inf + (t_init - t_inf) * th
