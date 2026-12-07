"""Vacuum: kinetic gas theory, conductances, pumped chamber networks, EUV attenuation.

Kinetic theory (ideal gas, Maxwell-Boltzmann)

    n = p / (k_B T),   v_bar = sqrt(8 k_B T / (pi m)),
    l_mfp = k_B T / (sqrt(2) pi d^2 p),   Kn = l_mfp / D.

Flow regimes by Knudsen number on a characteristic size D: viscous Kn < 0.01,
transition 0.01 <= Kn <= 1, molecular Kn > 1.

Conductances [m^3/s]

* aperture (molecular):         C = v_bar A / 4
* tube (molecular, any length):  C = a v_bar A / 4, transmission probability a from
  Santeler's approximation a = 1 / (1 + (3L/8R)(1 + 1/(3 (1 + L/(7R))))), which tends
  to the long-tube limit C = pi v_bar D^3 / (12 L) (checked against a test-particle
  Monte Carlo in the validation suite);
* tube (viscous, Poiseuille):    C = pi D^4 p_mean / (128 eta L);
* tube (transition, Knudsen):    C = C_visc + C_mol (1 + 2.507 R/l) / (1 + 3.095 R/l).

Chamber network, one equation per species s and chamber i (constant V and T)

    V_i dp_is/dt = Q_is(t) - S_is p_is - sum_j C_ijs (p_is - p_js),

with gas loads Q (Pa m^3/s), outgassing q(t) A with q(t) = q_1 (t_1 / t)^n, pump
speeds S and conductances C. For a single chamber with Q = 0 the solution is
p(t) = p_0 exp(-S_eff t / V), with 1/S_eff = 1/S_pump + 1/C_line.

Optical transmission over a path through the chambers (Beer-Lambert)

    tau = exp(-sum_segments sum_s n_s sigma_s L_seg),  n_s = p_s / (k_B T).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from .common.units import KB
from .materials import Gas, gas, gas_cross_section


# -- kinetic theory -------------------------------------------------------------------
def mean_speed(g: Gas, T: float) -> float:
    return float(np.sqrt(8 * KB * T / (np.pi * g.mass)))


def number_density(p: float, T: float) -> float:
    return p / (KB * T)


def mean_free_path(g: Gas, p: float, T: float) -> float:
    return KB * T / (np.sqrt(2) * np.pi * g.diameter**2 * p)


def knudsen(g: Gas, p: float, T: float, size: float) -> float:
    return mean_free_path(g, p, T) / size


def regime(kn: float) -> str:
    if kn > 1.0:
        return "molecular"
    if kn >= 0.01:
        return "transition"
    return "viscous"


# -- conductances ---------------------------------------------------------------------
def santeler(length: float, radius: float) -> float:
    """Transmission probability of a round tube (Santeler's approximation)."""
    x = length / radius
    return 1.0 / (1.0 + 0.375 * x * (1.0 + 1.0 / (3.0 * (1.0 + x / 7.0))))


@dataclass(frozen=True)
class Aperture:
    area: float

    def conductance(self, g: Gas, T: float, p_mean: float = 0.0) -> float:
        return mean_speed(g, T) * self.area / 4

    @property
    def size(self) -> float:
        return float(np.sqrt(4 * self.area / np.pi))


@dataclass(frozen=True)
class Tube:
    diameter: float
    length: float
    model: str = "molecular"  # or "knudsen"

    @property
    def size(self) -> float:
        return self.diameter

    def molecular(self, g: Gas, T: float) -> float:
        R = self.diameter / 2
        return santeler(self.length, R) * mean_speed(g, T) * np.pi * R**2 / 4

    def viscous(self, g: Gas, p_mean: float) -> float:
        return np.pi * self.diameter**4 * p_mean / (128 * g.viscosity * self.length)

    def conductance(self, g: Gas, T: float, p_mean: float = 0.0) -> float:
        cm = self.molecular(g, T)
        if self.model == "molecular" or p_mean <= 0:
            return cm
        lam = mean_free_path(g, p_mean, T)
        R = self.diameter / 2
        z = (1 + 2.507 * R / lam) / (1 + 3.095 * R / lam)
        return self.viscous(g, p_mean) + cm * z


@dataclass(frozen=True)
class Fixed:
    value: float
    size: float = 0.0

    def conductance(self, g: Gas, T: float, p_mean: float = 0.0) -> float:
        return self.value


def series(*c: float) -> float:
    """Series combination 1/C = sum 1/C_i."""
    return 1.0 / sum(1.0 / x for x in c)


# -- network --------------------------------------------------------------------------
Load = float | Callable[[float], float]


@dataclass
class Chamber:
    name: str
    volume: float  # [m^3]
    temperature: float = 295.15
    loads: dict[str, Load] = field(default_factory=dict)  # species -> Q [Pa m^3/s]
    outgassing_area: float = 0.0  # [m^2]
    outgassing: dict[str, tuple[float, float]] = field(
        default_factory=dict
    )  # species -> (q1 [Pa m/s] at 1 h, n)


@dataclass
class Network:
    species: list[str]
    chambers: list[Chamber] = field(default_factory=list)
    pumps: dict[str, dict[str, float]] = field(default_factory=dict)  # chamber -> species -> S
    links: list[tuple[str, str, object]] = field(default_factory=list)

    def add(self, ch: Chamber) -> Chamber:
        self.chambers.append(ch)
        return ch

    def pump(self, chamber: str, speed: float | dict[str, float]) -> None:
        sp = speed if isinstance(speed, dict) else {s: float(speed) for s in self.species}
        self.pumps[chamber] = {s: float(sp.get(s, 0.0)) for s in self.species}

    def link(self, a: str, b: str, element) -> None:
        self.links.append((a, b, element))

    def _idx(self, name: str) -> int:
        return [c.name for c in self.chambers].index(name)

    def _Q(self, t: float) -> np.ndarray:
        """Gas loads (n_species, n_chambers) [Pa m^3/s] at time t (t from start of pumping)."""
        Q = np.zeros((len(self.species), len(self.chambers)))
        for i, c in enumerate(self.chambers):
            for k, s in enumerate(self.species):
                v = c.loads.get(s, 0.0)
                Q[k, i] += v(t) if callable(v) else v
                if s in c.outgassing and c.outgassing_area:
                    q1, n = c.outgassing[s]
                    tt = max(t, 60.0)
                    Q[k, i] += c.outgassing_area * q1 * (3600.0 / tt) ** n
        return Q

    def _A(self, p: np.ndarray) -> list[np.ndarray]:
        """Per species the matrix A with dp/dt = V^-1 (Q - A p)."""
        nc = len(self.chambers)
        mats = []
        for s in self.species:
            g = gas(s)
            A = np.zeros((nc, nc))
            for name, sp_ in self.pumps.items():
                i = self._idx(name)
                A[i, i] += sp_[s]
            for a, b, el in self.links:
                i, j = self._idx(a), self._idx(b)
                T = 0.5 * (self.chambers[i].temperature + self.chambers[j].temperature)
                pm = 0.5 * (p[:, i].sum() + p[:, j].sum())  # total mean pressure
                C = el.conductance(g, T, pm)
                A[i, i] += C
                A[j, j] += C
                A[i, j] -= C
                A[j, i] -= C
            mats.append(A)
        return mats

    @property
    def volumes(self) -> np.ndarray:
        return np.array([c.volume for c in self.chambers])

    def steady(self, t: float = np.inf, iters: int = 200) -> np.ndarray:
        """Steady partial pressures (n_species, n_chambers) [Pa] for the loads at time t."""
        Q = self._Q(t if np.isfinite(t) else 1e12)
        p = np.zeros_like(Q)
        for _ in range(iters):
            new = np.array([np.linalg.solve(A, Q[k]) for k, A in enumerate(self._A(p))])
            if np.allclose(new, p, rtol=1e-12, atol=0):
                return new
            p = new
        return p

    def transient(self, t_end: float, p0: np.ndarray, t_eval=None, rtol=1e-10, atol=1e-30) -> dict:
        """Integrate from p0 (n_species, n_chambers) over [0, t_end] (BDF)."""
        ns, nc = len(self.species), len(self.chambers)
        V = self.volumes

        def rhs(t, y):
            p = y.reshape(ns, nc)
            Q = self._Q(t)
            A = self._A(p)
            return np.concatenate([(Q[k] - A[k] @ p[k]) / V for k in range(ns)])

        sol = solve_ivp(
            rhs,
            (0, t_end),
            np.asarray(p0, float).ravel(),
            method="BDF",
            t_eval=t_eval,
            rtol=rtol,
            atol=atol,
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        return {"t": sol.t, "p": sol.y.reshape(ns, nc, -1)}

    def regimes(self, p: np.ndarray) -> list[dict]:
        """Knudsen number and flow regime of every link for partial pressures p."""
        out = []
        for a, b, el in self.links:
            i, j = self._idx(a), self._idx(b)
            pm = 0.5 * (p[:, i].sum() + p[:, j].sum())
            T = 0.5 * (self.chambers[i].temperature + self.chambers[j].temperature)
            dom = self.species[int(np.argmax(p[:, i] + p[:, j]))]
            size = getattr(el, "size", 0.0) or 1.0
            kn = knudsen(gas(dom), pm, T, size) if pm > 0 else np.inf
            out.append(
                {"link": f"{a}-{b}", "species": dom, "p_mean": pm, "Kn": kn, "regime": regime(kn)}
            )
        return out


def transmission(segments: list[tuple[dict[str, float], float, float]], wavelength: float) -> float:
    """Beer-Lambert transmission. ``segments``: (partial pressures [Pa], T [K], length [m])."""
    od = 0.0
    for pp, T, L in segments:
        for s, p in pp.items():
            od += number_density(p, T) * gas_cross_section(s, wavelength) * L
    return float(np.exp(-od))


# -- test-particle Monte Carlo (validation of tube transmission) ------------------------
def _cosine_dirs(normal: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Cosine-law (Lambertian) directions about unit normals (n, 3)."""
    n = len(normal)
    u1, u2 = rng.random(n), rng.random(n)
    sin_t = np.sqrt(u1)
    cos_t = np.sqrt(1 - u1)
    phi = 2 * np.pi * u2
    a = np.where(np.abs(normal[:, 0:1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    t1 = np.cross(normal, a)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(normal, t1)
    return (
        (sin_t * np.cos(phi))[:, None] * t1
        + (sin_t * np.sin(phi))[:, None] * t2
        + cos_t[:, None] * normal
    )


def tube_transmission_mc(
    length: float, radius: float, n: int = 200_000, seed: int = 0
) -> tuple[float, float]:
    """Transmission probability of a round tube by test-particle Monte Carlo with diffuse
    wall re-emission. Returns (estimate, standard error)."""
    rng = np.random.default_rng(seed)
    rr = radius * np.sqrt(rng.random(n))
    ph = 2 * np.pi * rng.random(n)
    pos = np.stack([rr * np.cos(ph), rr * np.sin(ph), np.zeros(n)], axis=1)
    d = _cosine_dirs(np.tile([0.0, 0.0, 1.0], (n, 1)), rng)
    alive = np.ones(n, bool)
    through = np.zeros(n, bool)
    for _ in range(100_000):
        idx = np.where(alive)[0]
        if idx.size == 0:
            break
        p, v = pos[idx], d[idx]
        a = v[:, 0] ** 2 + v[:, 1] ** 2
        b = 2 * (p[:, 0] * v[:, 0] + p[:, 1] * v[:, 1])
        c = p[:, 0] ** 2 + p[:, 1] ** 2 - radius**2
        disc = np.maximum(b * b - 4 * a * c, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_wall = np.where(a > 1e-300, (-b + np.sqrt(disc)) / (2 * a), np.inf)
            t_end = np.where(
                v[:, 2] > 0,
                (length - p[:, 2]) / v[:, 2],
                np.where(v[:, 2] < 0, -p[:, 2] / v[:, 2], np.inf),
            )
        hit_wall = t_wall < t_end
        out_far = ~hit_wall & (v[:, 2] > 0)
        through[idx[out_far]] = True
        alive[idx[~hit_wall]] = False
        w = idx[hit_wall]
        if w.size:
            q = p[hit_wall] + t_wall[hit_wall, None] * v[hit_wall]
            normal = -np.stack([q[:, 0], q[:, 1], np.zeros(len(q))], axis=1) / radius
            pos[w] = q + 1e-12 * radius * normal
            d[w] = _cosine_dirs(normal, rng)
    pe = through.mean()
    return float(pe), float(np.sqrt(pe * (1 - pe) / n))
