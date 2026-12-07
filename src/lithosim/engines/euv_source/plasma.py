"""Lumped energy balance of one laser-produced plasma pulse.

State: internal energy ``U`` [J], plasma radius ``R`` [m] and edge velocity ``v``
[m/s], plus running integrals of every energy flow. The balance (specification
§01) is

``dU/dt = P_abs - P_rad - P_exp - P_other``

* ``P_abs = A F(R, d) E_L f(t)``: laser power ``E_L f(t)`` times the absorptivity
  ``A`` and the beam fraction ``F`` that the plasma disc of radius ``R``
  intercepts (droplet offset ``d`` from the beam axis);
* ``T = U / C_eff`` with ``C_eff = c_eff N k_B`` (``N`` heated tin atoms; ``c_eff``
  lumps thermal and ionisation energy per atom per k_B T). This is a toy equation
  of state, not an ionisation-resolved one;
* ``P_rad``: ``gray`` surface emission ``eps sigma T^4 4 pi R^2``, a ``linear`` loss
  ``U / tau_rad``, or ``none``;
* ``P_exp = p dV/dt``, ``p = (gamma - 1) U / V``: work of the expanding sphere,
  which becomes ion kinetic energy. For a uniform sphere with a linear velocity
  profile ``K = 3 M v^2 / 10``, and ``dK/dt = P_exp`` gives
  ``dv/dt = 5 (gamma - 1) U / (M R)``;
* ``P_other = U / tau_other``: any further sink (conduction into the cold target,
  for example); off by default;
* in-band power ``P_band = P_rad Phi_band(T)`` from the prescribed spectrum.

Energy closes exactly: ``E_abs = Delta U + K + E_rad + E_other``. The solver
(``scipy.integrate.solve_ivp``, Radau) integrates all flows alongside the state, and
the closure is then re-checked against an independent quadrature of the powers.
Negative internal energy is rejected rather than clipped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.integrate import solve_ivp

from .common.contracts import Meta, PlasmaState, PulseRecord
from .common.units import EV_K, KB, SIGMA_SB
from .pulse import Pulse
from .spectrum import SpectralModel
from .target import SN_ATOM_MASS, beam_fraction

RADIATION = ("gray", "linear", "none")


class NegativeEnergyError(RuntimeError):
    """The integration drove the internal energy below zero."""


@dataclass(frozen=True)
class Laser:
    energy: float = 0.1  # [J] per pulse (illustrative, not a machine recipe)
    pulse: Pulse = field(default_factory=Pulse)
    waist: float = 100e-6  # [m] 1/e^2 intensity radius at the target
    absorptivity: float = 0.8  # fraction of the intercepted light absorbed
    offset: float = 0.0  # [m] droplet offset from the beam axis
    wavelength: float = 10.6e-6  # [m] metadata only (CO2 laser)

    def __post_init__(self) -> None:
        if self.energy < 0 or self.waist <= 0 or self.offset < 0:
            raise ValueError("laser energy and offset must be >= 0 and the waist > 0")
        if not (0 <= self.absorptivity <= 1):
            raise ValueError("absorptivity must lie in [0, 1]")


@dataclass(frozen=True)
class Plasma:
    target_radius: float = 150e-6  # [m] target radius when the main pulse arrives
    heated_mass: float = 2.2e-11  # [kg] mass that takes part (~30 % of a 27 um droplet)
    c_eff: float = 30.0  # internal energy per atom per k_B T (toy EOS)
    gamma: float = 1.2  # effective adiabatic index of the ionising plasma
    radiation: str = "gray"
    emissivity: float = 0.003  # effective gray emissivity of the plasma surface
    tau_rad: float = 20e-9  # [s] for the linear radiation model
    tau_other: float = math.inf  # [s] other loss channel, off by default
    expansion: bool = True
    initial_temperature: float = 0.0  # [K]
    initial_velocity: float = 0.0  # [m/s]

    def __post_init__(self) -> None:
        if self.radiation not in RADIATION:
            raise ValueError(f"radiation must be one of {RADIATION}")
        if self.target_radius <= 0 or self.heated_mass <= 0 or self.c_eff <= 0:
            raise ValueError("target radius, heated mass and c_eff must be positive")
        if self.gamma <= 1:
            raise ValueError("gamma must exceed 1")
        if self.emissivity < 0 or self.tau_rad <= 0 or self.tau_other <= 0:
            raise ValueError("emissivity must be >= 0 and time constants > 0")
        if self.initial_temperature < 0:
            raise ValueError("initial temperature must be >= 0")

    @property
    def n_atoms(self) -> float:
        return self.heated_mass / SN_ATOM_MASS

    @property
    def heat_capacity(self) -> float:
        """``C_eff`` [J/K]."""
        return self.c_eff * self.n_atoms * KB


@dataclass
class PulseResult:
    t: np.ndarray
    U: np.ndarray
    R: np.ndarray
    v: np.ndarray
    T: np.ndarray
    power: dict[str, np.ndarray]  # laser, abs, rad, band, exp, other [W]
    energy: dict[str, float]  # final energies [J]
    spectrum: np.ndarray  # radiated spectral energy E_λ [J/m] over the window
    wavelength: np.ndarray
    residual: float  # closure of the integrated flows
    residual_quadrature: float  # closure from an independent quadrature of the powers
    work_vs_kinetic: float  # |∫P_exp dt - K| / max(K, tiny)
    laser: Laser
    plasma: Plasma
    nfev: int = 0

    @property
    def ce(self) -> float:
        """In-band conversion efficiency into 4 pi sr: ``E_band / E_laser``."""
        el = self.energy["laser_nominal"]
        return self.energy["inband"] / el if el > 0 else 0.0

    @property
    def spectral_efficiency(self) -> float:
        """In-band share of all radiated energy."""
        er = self.energy["radiated"]
        return self.energy["inband"] / er if er > 0 else 0.0

    @property
    def peak_temperature_ev(self) -> float:
        return float(self.T.max() / EV_K)

    def state(self, i: int, position=(0.0, 0.0, 0.0)) -> PlasmaState:
        return PlasmaState(
            time=float(self.t[i]),
            position=np.asarray(position, float),
            radius=float(self.R[i]),
            temperature=float(self.T[i]),
            velocity=float(self.v[i]),
            internal_energy=float(self.U[i]),
            meta=Meta(time=float(self.t[i])),
        )

    def record(self, time: float = 0.0, laser_energy: float | None = None) -> PulseRecord:
        e = self.energy
        return PulseRecord(
            time=time,
            laser_energy=e["laser_nominal"] if laser_energy is None else laser_energy,
            absorbed=e["absorbed"],
            radiated=e["radiated"],
            inband=e["inband"],
            kinetic=e["kinetic"],
            other=e["other"],
            residual=self.residual,
            offset=self.laser.offset,
        )


def _beam_fraction_fast(R: float, d: float, w: float) -> float:
    if d == 0.0:
        return -math.expm1(-2.0 * R * R / (w * w))
    return float(beam_fraction(R, d, w))


def powers(t, U, R, v, laser: Laser, plasma: Plasma, spectral: SpectralModel) -> dict:
    """All power terms [W] at the given (array) state."""
    t, U, R, v = (np.asarray(a, float) for a in (t, U, R, v))
    C = plasma.heat_capacity
    T = np.maximum(U, 0.0) / C
    p_las = laser.energy * laser.pulse(t)
    frac = beam_fraction(R, laser.offset, laser.waist)
    p_abs = laser.absorptivity * frac * p_las
    if plasma.radiation == "gray":
        p_rad = plasma.emissivity * SIGMA_SB * T**4 * 4 * np.pi * R**2
    elif plasma.radiation == "linear":
        p_rad = U / plasma.tau_rad
    else:
        p_rad = np.zeros_like(U)
    p_band = p_rad * spectral.band_fraction_fast(T)
    p_exp = 3 * (plasma.gamma - 1) * U * v / R if plasma.expansion else np.zeros_like(U)
    p_oth = U / plasma.tau_other
    return {
        "laser": p_las,
        "abs": p_abs,
        "rad": p_rad,
        "band": p_band,
        "exp": p_exp,
        "other": p_oth,
        "T": T,
    }


def _rhs(laser: Laser, plasma: Plasma, spectral: SpectralModel):
    C = plasma.heat_capacity
    M = plasma.heated_mass
    g1 = plasma.gamma - 1
    E, A, w, d = laser.energy, laser.absorptivity, laser.waist, laser.offset
    pulse = laser.pulse
    rad, eps, tau_r, tau_o = plasma.radiation, plasma.emissivity, plasma.tau_rad, plasma.tau_other
    expand = plasma.expansion
    four_pi_sigma = 4 * np.pi * SIGMA_SB

    def f(t, y):
        U, R, v = y[0], y[1], y[2]
        T = max(U, 0.0) / C
        p_las = E * pulse.scalar(t)
        p_abs = A * _beam_fraction_fast(R, d, w) * p_las
        if rad == "gray":
            p_rad = eps * four_pi_sigma * T**4 * R * R
        elif rad == "linear":
            p_rad = U / tau_r
        else:
            p_rad = 0.0
        p_band = p_rad * spectral.band_fraction_scalar(T) if p_rad != 0.0 else 0.0
        if expand:
            p_exp = 3 * g1 * U * v / R
            dv = 5 * g1 * U / (M * R)
        else:
            p_exp = dv = 0.0
        p_oth = U / tau_o
        return [
            p_abs - p_rad - p_exp - p_oth,
            v if expand else 0.0,
            dv,
            p_las,
            p_abs,
            p_rad,
            p_band,
            p_exp,
            p_oth,
        ]

    return f


def solve_pulse(
    laser: Laser,
    plasma: Plasma,
    spectral: SpectralModel | None = None,
    t_start: float = 0.0,
    t_end: float | None = None,
    rtol: float = 1e-8,
    max_step: float | None = None,
    n_out: int = 1201,
    method: str = "Radau",
) -> PulseResult:
    """Integrate one pulse from ``t_start`` to ``t_end`` (default: the pulse peak plus
    six FWHM) and return the time series, the energy budget and the spectrum."""
    spectral = spectral or SpectralModel()
    pulse = laser.pulse
    if t_end is None:
        t_end = pulse.t_peak + 6 * pulse.fwhm
    if t_end <= t_start:
        raise ValueError("t_end must exceed t_start")
    max_step = max_step or pulse.fwhm / 20
    U0 = plasma.heat_capacity * plasma.initial_temperature
    y0 = [U0, plasma.target_radius, plasma.initial_velocity, 0, 0, 0, 0, 0, 0]
    escale = max(laser.energy, U0, 1e-30)
    atol = np.array(
        [1e-13 * escale, 1e-15, 1e-9, *([1e-13 * escale] * 6)], float
    )  # energies, radius [m], velocity [m/s]

    def below_zero(t, y):
        return y[0] + 1e-9 * escale

    below_zero.terminal = True
    below_zero.direction = -1
    sol = solve_ivp(
        _rhs(laser, plasma, spectral),
        (t_start, t_end),
        y0,
        method=method,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
        dense_output=True,
        events=below_zero,
    )
    if sol.status == 1:
        raise NegativeEnergyError(
            f"internal energy crossed below zero at t = {sol.t_events[0][0] * 1e9:.2f} ns; "
            "check the loss terms"
        )
    if not sol.success:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")

    t = np.linspace(t_start, t_end, n_out)
    Y = sol.sol(t)
    U, R, v = Y[0], Y[1], Y[2]
    if U.min() < -1e-9 * escale or sol.y[0].min() < -1e-9 * escale:
        raise NegativeEnergyError(
            f"internal energy fell to {min(U.min(), sol.y[0].min()):.3e} J; check the loss terms"
        )
    U = np.maximum(U, 0.0)
    pw = powers(t, U, R, v, laser, plasma, spectral)
    T = pw.pop("T")

    yf = sol.y[:, -1]
    K0 = 0.3 * plasma.heated_mass * plasma.initial_velocity**2
    K = 0.3 * plasma.heated_mass * yf[2] ** 2 if plasma.expansion else K0
    e_las, e_abs, e_rad, e_band, e_work, e_oth = yf[3:9]
    dU = yf[0] - U0
    tail = pulse.tail_fraction(t_start, t_end)
    energy = {
        "laser_nominal": laser.energy,
        "laser": float(e_las),
        "laser_outside_window": laser.energy * tail,
        "absorbed": float(e_abs),
        "unabsorbed": float(e_las - e_abs),
        "radiated": float(e_rad),
        "inband": float(e_band),
        "kinetic": float(K - K0),
        "work": float(e_work),
        "other": float(e_oth),
        "internal_final": float(yf[0]),
        "internal_initial": float(U0),
    }
    denom = max(e_abs + U0 + K0, 1e-300)
    residual = abs(e_abs - (dU + (K - K0) + e_rad + e_oth)) / denom

    # independent closure: quadrature of the powers on a fine grid from the dense output
    tq = np.unique(np.concatenate([np.linspace(t_start, t_end, 20001), pulse.breakpoints()]))
    tq = tq[(tq >= t_start) & (tq <= t_end)]
    Yq = sol.sol(tq)
    pq = powers(tq, np.maximum(Yq[0], 0), Yq[1], Yq[2], laser, plasma, spectral)
    q = {k: float(np.trapezoid(pq[k], tq)) for k in ("abs", "rad", "exp", "other")}
    resid_q = abs(q["abs"] - (dU + (K - K0) + q["rad"] + q["other"])) / denom
    work_vs_k = abs(e_work - (K - K0)) / max(abs(K - K0), 1e-30 * escale, 1e-300)

    # radiated spectrum: ∫ P_rad(t) S(λ, T(t)) dt on the output grid
    S = spectral.shape(T)
    spec = np.trapezoid(pw["rad"][:, None] * S, t, axis=0)

    return PulseResult(
        t=t,
        U=U,
        R=R,
        v=v,
        T=T,
        power=pw,
        energy=energy,
        spectrum=spec,
        wavelength=spectral.wavelength,
        residual=float(residual),
        residual_quadrature=float(resid_q),
        work_vs_kinetic=float(work_vs_k) if plasma.expansion else 0.0,
        laser=laser,
        plasma=plasma,
        nfev=int(sol.nfev),
    )


def with_(obj, **kw):
    """``dataclasses.replace`` shorthand used by the studies."""
    return replace(obj, **kw)
