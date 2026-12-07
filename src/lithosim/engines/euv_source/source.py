"""The source engine behind the common contract, and the export to a collector.

``SourceEngine`` follows ``initialize / advance / observe / checkpoint``:
``advance(state, inputs, dt)`` fires every pulse whose time stamp falls in
``[t, t + dt)`` (the dose controller and the random errors run pulse by pulse),
and ``observe`` returns the time-averaged :class:`SpectralSource` together with the
pulse records fired so far. Random numbers come from a generator seeded in
``initialize`` and carried in the state, so a run is reproducible from its seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .angular import Angular
from .common.contracts import Meta, PulseRecord, SpectralSource
from .train import DoseControl, Jitter, ResponseTable


def spectral_source(
    wavelength: np.ndarray,
    pulse_spectrum: np.ndarray,
    rep_rate: float,
    angular: Angular,
    time: float = 0.0,
    flags: list[str] | None = None,
) -> SpectralSource:
    """Time-averaged spectral power ``P_λ = f_rep E_λ`` [W/m] for the collector."""
    s = SpectralSource(
        wavelength=np.asarray(wavelength, float),
        power=rep_rate * np.asarray(pulse_spectrum, float),
        angular=angular,
        meta=Meta(time=time, fidelity="reduced", flags=list(flags or [])),
    )
    s.validate()
    return s


@dataclass
class SourceState:
    time: float
    pulse_index: int
    rng: np.random.Generator
    cumulative_inband: float = 0.0
    command: float = 1.0
    records: list[PulseRecord] = field(default_factory=list)
    spectrum_sum: np.ndarray | None = None


class SourceEngine:
    name = "source"

    def __init__(
        self,
        table: ResponseTable,
        angular: Angular,
        rep_rate: float = 50e3,
        jitter: Jitter | None = None,
        control: DoseControl | None = None,
    ):
        self.table, self.angular, self.rep_rate = table, angular, rep_rate
        self.jitter = jitter or Jitter()
        self.control = control or DoseControl()
        self.reference = table.nominal_inband

    def initialize(self, config: dict | None = None) -> SourceState:
        seed = (config or {}).get("seed", 0)
        n = len(self.table.spectral.wavelength)
        return SourceState(0.0, 0, np.random.default_rng(seed), spectrum_sum=np.zeros(n))

    def advance(self, state: SourceState, inputs=None, dt: float = 1e-3) -> SourceState:
        t_stop = state.time + dt
        j, tab, ref = self.jitter, self.table, self.reference
        lo, hi = self.control.limits
        while state.pulse_index / self.rep_rate < t_stop:
            k = state.pulse_index
            t_k = k / self.rep_rate + j.timing * state.rng.standard_normal()
            dx, dy = state.rng.normal(0.0, j.position, 2)
            d = float(np.hypot(dx, dy))
            scale = state.command * (1 + j.energy * state.rng.standard_normal())
            e_b = float(tab("inband", scale, d))
            state.cumulative_inband += e_b
            state.spectrum_sum += tab.spectrum(scale, d)
            state.records.append(
                PulseRecord(
                    time=t_k,
                    laser_energy=tab.laser.energy * scale,
                    absorbed=float(tab("absorbed", scale, d)),
                    radiated=float(tab("radiated", scale, d)),
                    inband=e_b,
                    kinetic=float(tab("kinetic", scale, d)),
                    other=float(tab("other", scale, d)),
                    residual=tab.max_residual,
                    offset=d,
                )
            )
            state.pulse_index += 1
            if self.control.gain:
                err = (state.pulse_index * ref - state.cumulative_inband) / ref
                state.command = float(np.clip(1 + self.control.gain * err, lo, hi))
        state.time = t_stop
        return state

    def observe(self, state: SourceState) -> tuple[SpectralSource, list[PulseRecord]]:
        n = max(state.pulse_index, 1)
        mean_spec = state.spectrum_sum / n
        flags = ["prescribed spectrum", "toy equation of state"]
        src = spectral_source(
            self.table.spectral.wavelength,
            mean_spec,
            self.rep_rate,
            self.angular,
            time=state.time,
            flags=flags,
        )
        return src, state.records

    def checkpoint(self, state: SourceState) -> dict:
        return {
            "time": state.time,
            "pulse_index": state.pulse_index,
            "cumulative_inband": state.cumulative_inband,
            "command": state.command,
            "rng_state": state.rng.bit_generator.state,
        }
