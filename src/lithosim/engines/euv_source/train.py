"""Pulse trains: targeting and energy jitter, a response table, dose control.

A source fires tens of thousands of pulses per second, and a point on the wafer
integrates the in-band energy of the N pulses that pass while it crosses the
exposure slit. Pulse-to-pulse variation of the in-band energy therefore becomes
dose error.

Each pulse here differs from the nominal one by

* the droplet's transverse placement error (Gaussian per axis), which changes the
  intercepted beam fraction;
* the laser pulse energy (relative Gaussian error on the commanded energy);
* the firing time (Gaussian timing error; it moves the time stamp only).

Solving the energy balance for every pulse would cost about a second each, so
:class:`ResponseTable` solves it on a grid of (energy scale, offset) and
interpolates (bicubic splines for scalars, linear for spectra). Its interpolation error is
measured against direct solves by :meth:`ResponseTable.check`.

Dose control: like the energy controllers of real sources, a simple integral
controller trims the next pulse's commanded energy from the running dose error,
``s_{k+1} = clip(1 + g (k E_ref - sum E_i) / E_ref)``.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.interpolate import RectBivariateSpline, RegularGridInterpolator

from .common.contracts import PulseRecord
from .plasma import Laser, Plasma, solve_pulse
from .spectrum import SpectralModel

SCALARS = ("inband", "absorbed", "radiated", "kinetic", "other", "internal_final")


@dataclass(frozen=True)
class Jitter:
    position: float = 5e-6  # [m] rms droplet placement error per transverse axis
    energy: float = 0.02  # relative rms laser pulse energy
    timing: float = 2e-9  # [s] rms firing-time error


@dataclass(frozen=True)
class DoseControl:
    gain: float = 0.0  # 0 = open loop
    limits: tuple[float, float] = (0.7, 1.3)  # commanded energy scale


def _solve_node(args):
    laser, plasma, spectral, s, d, rtol = args
    r = solve_pulse(replace(laser, energy=laser.energy * s, offset=d), plasma, spectral, rtol=rtol)
    return {k: r.energy[k] for k in SCALARS}, r.spectrum, r.residual


@dataclass
class ResponseTable:
    laser: Laser
    plasma: Plasma
    spectral: SpectralModel = field(default_factory=SpectralModel)
    scales: np.ndarray = field(default_factory=lambda: np.linspace(0.7, 1.3, 7))
    offsets: np.ndarray = field(default_factory=lambda: np.linspace(0, 30e-6, 7))
    rtol: float = 1e-7
    workers: int = 1

    def __post_init__(self) -> None:
        self.scales = np.asarray(self.scales, float)
        self.offsets = np.asarray(self.offsets, float)
        jobs = [
            (self.laser, self.plasma, self.spectral, s, d, self.rtol)
            for s in self.scales
            for d in self.offsets
        ]
        if self.workers > 1:
            with ProcessPoolExecutor(self.workers) as ex:
                out = list(ex.map(_solve_node, jobs))
        else:
            out = [_solve_node(j) for j in jobs]
        shape = (len(self.scales), len(self.offsets))
        self.values = {k: np.array([o[0][k] for o in out]).reshape(shape) for k in SCALARS}
        self.spectra = np.array([o[1] for o in out]).reshape(*shape, -1)
        self.max_residual = float(max(o[2] for o in out))
        grid = (self.scales, self.offsets)
        k = 3 if min(shape) >= 4 else 1
        self._interp = {
            name: RectBivariateSpline(self.scales, self.offsets, v, kx=k, ky=k)
            for name, v in self.values.items()
        }
        self._spec = RegularGridInterpolator(grid, self.spectra, method="linear")

    def _clip(self, scale, offset):
        s = np.clip(np.asarray(scale, float), self.scales[0], self.scales[-1])
        d = np.clip(np.asarray(offset, float), self.offsets[0], self.offsets[-1])
        return np.stack(np.broadcast_arrays(s, d), axis=-1)

    def outside(self, scale, offset) -> np.ndarray:
        """True where a query lies outside the table (it would be clamped)."""
        s, d = np.asarray(scale), np.asarray(offset)
        return (s < self.scales[0]) | (s > self.scales[-1]) | (d > self.offsets[-1])

    def __call__(self, key: str, scale, offset) -> np.ndarray:
        q = self._clip(scale, offset)
        v = self._interp[key].ev(q[..., 0], q[..., 1])
        return v if np.ndim(v) else float(v)

    def spectrum(self, scale, offset) -> np.ndarray:
        q = self._clip(scale, offset)
        return self._spec(q.reshape(-1, 2)).reshape(*q.shape[:-1], -1)

    @property
    def nominal_inband(self) -> float:
        return float(self("inband", 1.0, 0.0))

    def check(self, n: int = 6, seed: int = 0) -> float:
        """Max relative error of the interpolated in-band energy against direct solves
        at ``n`` random interior points."""
        rng = np.random.default_rng(seed)
        s = rng.uniform(self.scales[0], self.scales[-1], n)
        d = rng.uniform(self.offsets[0], self.offsets[-1], n)
        err = 0.0
        for si, di in zip(s, d, strict=True):
            ref = _solve_node((self.laser, self.plasma, self.spectral, si, di, self.rtol))[0]
            err = max(err, abs(float(self("inband", si, di)) - ref["inband"]) / ref["inband"])
        return err


@dataclass
class TrainResult:
    time: np.ndarray  # [s] firing times
    command: np.ndarray  # commanded energy scale
    scale: np.ndarray  # delivered energy scale (command x energy error)
    offset: np.ndarray  # [m] droplet offset from the beam axis
    inband: np.ndarray  # [J] in-band energy per pulse (4 pi)
    laser_energy: np.ndarray  # [J]
    clamped: int  # pulses that fell outside the response table
    table: ResponseTable

    def records(self) -> list[PulseRecord]:
        tab = self.table
        out = []
        for i in range(len(self.time)):
            s, d = self.scale[i], self.offset[i]
            out.append(
                PulseRecord(
                    time=float(self.time[i]),
                    laser_energy=float(self.laser_energy[i]),
                    absorbed=float(tab("absorbed", s, d)),
                    radiated=float(tab("radiated", s, d)),
                    inband=float(self.inband[i]),
                    kinetic=float(tab("kinetic", s, d)),
                    other=float(tab("other", s, d)),
                    residual=tab.max_residual,
                    offset=float(d),
                )
            )
        return out

    def dose_error(self, windows) -> np.ndarray:
        """Relative rms of the dose summed over ``N`` consecutive pulses, for each N
        (overlapping windows; the dose target is ``N * E_ref``)."""
        e = self.inband
        c = np.concatenate([[0], np.cumsum(e)])
        out = []
        for n in np.atleast_1d(windows):
            n = int(n)
            if n > len(e):
                out.append(np.nan)
                continue
            dose = c[n:] - c[:-n]
            out.append(np.std(dose) / np.mean(dose))
        return np.array(out)

    def dose_bias(self, n: int, reference: float) -> float:
        """Mean dose over N-pulse windows relative to ``N * reference`` minus 1."""
        e = self.inband
        c = np.concatenate([[0], np.cumsum(e)])
        dose = c[n:] - c[:-n]
        return float(np.mean(dose) / (n * reference) - 1)


def simulate_train(
    table: ResponseTable,
    n_pulses: int,
    rep_rate: float = 50e3,
    jitter: Jitter | None = None,
    control: DoseControl | None = None,
    rng: np.random.Generator | None = None,
    reference: float | None = None,
) -> TrainResult:
    """Fire ``n_pulses`` with random placement, energy and timing errors.

    ``reference`` is the in-band energy per pulse the dose controller aims for
    (default: the nominal pulse's)."""
    jitter = jitter or Jitter()
    control = control or DoseControl()
    rng = rng or np.random.default_rng(0)
    ref = table.nominal_inband if reference is None else reference
    dxy = rng.normal(0.0, jitter.position, (n_pulses, 2))
    offset = np.hypot(dxy[:, 0], dxy[:, 1])
    e_err = 1 + jitter.energy * rng.standard_normal(n_pulses)
    t = np.arange(n_pulses) / rep_rate + jitter.timing * rng.standard_normal(n_pulses)

    command = np.ones(n_pulses)
    scale = np.empty(n_pulses)
    inband = np.empty(n_pulses)
    if control.gain == 0.0:
        scale[:] = e_err
        inband[:] = table("inband", scale, offset)
    else:
        lo, hi = control.limits
        cum = 0.0
        for k in range(n_pulses):
            if k:
                command[k] = np.clip(1 + control.gain * (k * ref - cum) / ref, lo, hi)
            scale[k] = command[k] * e_err[k]
            inband[k] = float(table("inband", scale[k], offset[k]))
            cum += inband[k]
    clamped = int(np.sum(table.outside(scale, offset)))
    return TrainResult(
        time=t,
        command=command,
        scale=scale,
        offset=offset,
        inband=inband,
        laser_energy=table.laser.energy * scale,
        clamped=clamped,
        table=table,
    )
