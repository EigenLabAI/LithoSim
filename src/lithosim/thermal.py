"""Heating of one projection mirror over a lot, and the wavefront it causes.

The thermal engine supplies the mirror model (axisymmetric finite elements with
Fourier harmonics, radiation, thermoelastic deformation) and its modal reduction. Here
the absorbed power of the chosen mirror, taken from the energy ledger, drives that
reduced model along the lot: light on while fields are exposed, off during the wafer
exchange. The deformation is projected on Zernike polynomials and handed to the
projection engine as a wavefront error.

Three things are assumed and flagged, not computed:

* the mirror sits at a pupil plane, so the absorbed footprint has the shape of the
  illumination pupil (zero diffraction order only);
* its clear aperture maps one to one on the pupil of the projection optics;
* only this one mirror is heated; the others stay at their reference shape.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field

import numpy as np

from . import config as cf
from .chain import cached
from .engines.thermal_vacuum import run as tv_run
from .engines.thermal_vacuum.footprints import footprint
from .engines.thermal_vacuum.mirror import Mirror, ThermalState
from .engines.thermal_vacuum.rom import ModalModel

ASSUMPTIONS = [
    "heated mirror at a pupil plane (footprint = illumination pupil, zero order)",
    "mirror aperture mapped one to one on the projection pupil",
    "one heated mirror",
]


def footprint_for(il: dict, mirror: Mirror):
    """Unit-power (1 W) footprint with the shape of the illumination pupil."""
    R = mirror.aperture
    s, kind = float(il["sigma"]), il["shape"]
    if kind in ("dipole_x", "dipole_y"):
        return footprint(
            "dipole",
            1.0,
            R,
            mirror.radius,
            pole_offset=s,
            pole_radius=float(il.get("radius", 0.2)),
            angle=0.0 if kind == "dipole_x" else np.pi / 2,
        )
    if kind in ("quasar", "quadrupole"):
        return footprint(
            "quadrupole",
            1.0,
            R,
            mirror.radius,
            pole_offset=s,
            pole_radius=float(il.get("radius", 0.2)),
        )
    if kind == "annular":
        return footprint(
            "annular", 1.0, R, mirror.radius, inner=float(il.get("sigma_in", 0.0)), outer=s
        )
    return footprint("disc", 1.0, max(s, 0.05) * R, mirror.radius)


@dataclass
class LensHeating:
    mirror: Mirror
    rom: ModalModel
    load: object  # q(r, theta) for 1 W absorbed
    corrected: tuple[int, ...] = (1, 2, 3)
    j_max: int = 36
    times: list[float] = field(default_factory=lambda: [0.0])
    powers: list[float] = field(default_factory=lambda: [0.0])

    @classmethod
    def build(cls, th: dict, il: dict) -> LensHeating:
        def make():
            cfg = tv_run._merge(tv_run.DEFAULT_MIRROR, {"mirror": th.get("mirror") or {}})
            mir = tv_run.build_mirror(cfg)
            q = footprint_for(il, mir)
            return mir, ModalModel.build(mir, q, k=int(th.get("modes", 30))), q

        mir, rom, q = cached(("thermal", cf.sub_hash(th.get("mirror"), th.get("modes"), il)), make)
        return cls(
            mir, rom, q, tuple(int(j) for j in th.get("corrected", (1, 2, 3))), int(th["j_max"])
        )

    # ------------------------------------------------------------- schedule
    def set_power(self, t: float, power: float) -> None:
        """Absorbed power [W] from time ``t`` on (until the next entry)."""
        if t < self.times[-1] - 1e-12:
            raise ValueError("the schedule must be extended forwards in time")
        if abs(t - self.times[-1]) < 1e-12:
            self.powers[-1] = float(power)
        else:
            self.times.append(float(t))
            self.powers.append(float(power))

    def truncate(self, t: float) -> None:
        """Drop schedule entries after ``t`` (to repeat a macro step)."""
        while len(self.times) > 1 and self.times[-1] > t + 1e-12:
            self.times.pop()
            self.powers.pop()

    def power_at(self, t: float) -> float:
        return self.powers[max(bisect.bisect_right(self.times, t) - 1, 0)]

    def states(self, at) -> list[ThermalState]:
        """Temperature fields at the times ``at`` (increasing), from a uniform start."""
        at = [float(t) for t in np.atleast_1d(at)]
        grid = sorted(set(self.times) | set(at))
        out = self.rom.simulate(np.array(grid), schedule=self.power_at)
        return [out[grid.index(t)] for t in at]

    # ------------------------------------------------------------ wavefront
    def wavefront(self, state: ThermalState) -> dict:
        """Zernike coefficients of the optical path error [m]: ``all`` terms, and
        ``applied`` with the terms the machine corrects removed."""
        sd = self.mirror.deform(state).surface(j_max=self.j_max)
        z = {int(j): float(a) for j, a in sd.zernike.items()}
        applied = {j: a for j, a in z.items() if j not in self.corrected}
        return {
            "all": z,
            "applied": applied,
            "rms_applied": float(np.sqrt(sum(a * a for a in applied.values()))),
            "peak_rise": state.peak_rise(61),
            "surface": sd,
        }

    def steady(self, power: float) -> ThermalState:
        """Full (not reduced) steady state at constant ``power`` [W], for checks."""
        q1 = self.load
        return self.mirror.steady(lambda r, th: power * q1(r, th))

    def time_constants(self, k: int = 3) -> np.ndarray:
        return self.rom.time_constants(0, k)
