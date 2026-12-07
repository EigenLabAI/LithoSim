"""Lumped thermal RC network: capacities, conductive and radiative links, sources.

Each free node i has a heat capacity C_i [J/K] and obeys

    C_i dT_i/dt = P_i(t) + sum_j G_ij (T_j - T_i) + sum_j R_ij (T_j^4 - T_i^4),

where G_ij [W/K] are conductances and R_ij = sigma * F_ij [W/K^4] radiative exchange
coefficients (see :func:`radiative_coefficient`). Boundary nodes have a prescribed
temperature (a heat sink, the surroundings). The steady state is found by Newton's
method; transients use the stiff Radau IIA integrator with the exact Jacobian, and
carry two energy accumulators (energy put in by sources, energy that left through
boundary nodes) so every run reports its own energy-balance residual.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from .common.units import SIGMA_SB


def radiative_coefficient(
    area1: float, eps1: float, area2: float | None = None, eps2: float = 1.0, view: float = 1.0
) -> float:
    """sigma / (total radiative resistance) for two diffuse grey surfaces [W/K^4].

    q_12 = sigma (T1^4 - T2^4) / [(1-eps1)/(eps1 A1) + 1/(A1 F12) + (1-eps2)/(eps2 A2)].
    With ``area2=None`` the second surface is a large enclosure (black-body
    surroundings), giving sigma eps1 A1 F12.
    """
    res = (1 - eps1) / (eps1 * area1) + 1.0 / (area1 * view)
    if area2 is not None:
        res += (1 - eps2) / (eps2 * area2)
    return SIGMA_SB / res


@dataclass
class ThermalNetwork:
    names: list[str] = field(default_factory=list)
    capacity: list[float] = field(default_factory=list)
    fixed: list[float | None] = field(default_factory=list)
    links: list[tuple[int, int, float]] = field(default_factory=list)  # conductive
    rad: list[tuple[int, int, float]] = field(default_factory=list)  # radiative
    sources: dict[int, float | Callable[[float], float]] = field(default_factory=dict)

    # -- construction -------------------------------------------------------------
    def add_node(self, name: str, capacity: float = 0.0, fixed: float | None = None) -> int:
        """A free node (capacity > 0) or a boundary node at temperature ``fixed`` [K]."""
        if name in self.names:
            raise ValueError(f"duplicate node {name!r}")
        if fixed is None and capacity <= 0:
            raise ValueError("a free node needs a positive heat capacity")
        self.names.append(name)
        self.capacity.append(float(capacity))
        self.fixed.append(None if fixed is None else float(fixed))
        return len(self.names) - 1

    def _id(self, n: str | int) -> int:
        return n if isinstance(n, int) else self.names.index(n)

    def connect(self, a: str | int, b: str | int, conductance: float) -> None:
        """Conductive (or linear convective) link G [W/K]."""
        if conductance < 0:
            raise ValueError("conductance must be non-negative")
        self.links.append((self._id(a), self._id(b), float(conductance)))

    def radiate(self, a: str | int, b: str | int, coefficient: float) -> None:
        """Radiative link R = sigma F [W/K^4]."""
        if coefficient < 0:
            raise ValueError("radiative coefficient must be non-negative")
        self.rad.append((self._id(a), self._id(b), float(coefficient)))

    def heat(self, node: str | int, power: float | Callable[[float], float]) -> None:
        """Heat input P(t) [W] (a number or a function of time)."""
        i = self._id(node)
        if self.fixed[i] is not None:
            raise ValueError("cannot heat a boundary node")
        self.sources[i] = power

    # -- algebra ------------------------------------------------------------------
    @property
    def free(self) -> np.ndarray:
        return np.array([f is None for f in self.fixed])

    def _power(self, t: float) -> np.ndarray:
        P = np.zeros(len(self.names))
        for i, p in self.sources.items():
            P[i] = p(t) if callable(p) else p
        return P

    def flows(self, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Net heat flow into every node from the links [W], and its Jacobian dQ/dT."""
        n = len(self.names)
        Q = np.zeros(n)
        J = np.zeros((n, n))
        for a, b, g in self.links:
            q = g * (T[b] - T[a])
            Q[a] += q
            Q[b] -= q
            J[a, a] -= g
            J[a, b] += g
            J[b, b] -= g
            J[b, a] += g
        for a, b, r in self.rad:
            q = r * (T[b] ** 4 - T[a] ** 4)
            Q[a] += q
            Q[b] -= q
            da, db = 4 * r * T[a] ** 3, 4 * r * T[b] ** 3
            J[a, a] -= da
            J[a, b] += db
            J[b, b] -= db
            J[b, a] += da
        return Q, J

    def _full(self, Tf: np.ndarray) -> np.ndarray:
        T = np.array([0.0 if f is None else f for f in self.fixed])
        T[self.free] = Tf
        return T

    def steady(self, guess: float = 300.0, tol: float = 1e-10, maxit: int = 100) -> np.ndarray:
        """Steady temperatures of all nodes [K] (Newton with step limiting)."""
        fr = self.free
        T = self._full(np.full(fr.sum(), guess))
        P = self._power(np.inf)
        for _ in range(maxit):
            Q, J = self.flows(T)
            res = (P + Q)[fr]
            dT = np.linalg.solve(J[np.ix_(fr, fr)], -res)
            step = np.clip(dT, -0.5 * T[fr], 0.5 * T[fr])
            T[fr] += step
            if np.max(np.abs(step)) < tol * max(1.0, np.max(np.abs(T))):
                return T
        raise RuntimeError("steady state did not converge")

    def transient(
        self,
        t_end: float,
        T0: float | np.ndarray,
        t_eval: np.ndarray | None = None,
        rtol: float = 1e-9,
        atol: float = 1e-9,
    ) -> dict:
        """Integrate to ``t_end`` [s] from ``T0`` (free nodes). Returns times, all
        temperatures, energies and the energy-balance residual."""
        fr = self.free
        nf = int(fr.sum())
        Cf = np.asarray(self.capacity)[fr]
        T0f = np.full(nf, float(T0)) if np.isscalar(T0) else np.asarray(T0, float)
        fixed_idx = np.where(~fr)[0]

        def rhs(t, y):
            T = self._full(y[:nf])
            Q, _ = self.flows(T)
            P = self._power(t)
            dT = (P + Q)[fr] / Cf
            return np.concatenate([dT, [P.sum(), Q[fixed_idx].sum()]])

        def jac(t, y):
            T = self._full(y[:nf])
            _, J = self.flows(T)
            out = np.zeros((nf + 2, nf + 2))
            out[:nf, :nf] = J[np.ix_(fr, fr)] / Cf[:, None]
            out[nf + 1, :nf] = J[np.ix_(fixed_idx, np.where(fr)[0])].sum(axis=0)
            return out

        sol = solve_ivp(
            rhs,
            (0.0, t_end),
            np.concatenate([T0f, [0.0, 0.0]]),
            method="Radau",
            jac=jac,
            t_eval=t_eval,
            rtol=rtol,
            atol=atol,
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        Tf = sol.y[:nf]
        stored = Cf @ (Tf - T0f[:, None])
        e_in, e_out = sol.y[nf], sol.y[nf + 1]
        resid = stored - (e_in - e_out)
        scale = max(np.max(np.abs(e_in)), np.max(np.abs(stored)), 1e-300)
        T_all = np.array([self._full(Tf[:, k]) for k in range(Tf.shape[1])]).T
        return {
            "t": sol.t,
            "T": T_all,
            "stored": stored,
            "energy_in": e_in,
            "energy_out": e_out,
            "energy_residual": float(np.max(np.abs(resid)) / scale),
        }
