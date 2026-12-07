"""The optical chain from the drive laser to the wafer, and its energy ledger.

Four engines meet here. The source engine fires a pulse train and hands a
:class:`SpectralSource` to the collector engine, which traces it to the intermediate
focus. The vacuum part of the thermal engine gives the gas transmission along the
beam path. The projection engine's power budget carries the in-band power through the
illuminator, the mask and the projection optics to the slit.

:func:`ledger` lists where every watt of the laser goes. It is built element by
element from the engines' own outputs, and its closure (laser power in = everything
lost + power on the wafer) is a check on the couplings, not an input.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import config as cf
from .engines.euv_collector import run as collector_run
from .engines.euv_collector.collector import CollectorResult, trace
from .engines.euv_projection.throughput import Throughput
from .engines.euv_source import run as source_run
from .engines.euv_source.source import SourceEngine
from .engines.euv_source.train import ResponseTable, simulate_train
from .engines.thermal_vacuum import run as tv_run
from .engines.thermal_vacuum.common.contracts import GasState, Meta
from .engines.thermal_vacuum.vacuum import transmission

_CACHE: dict = {}


def cached(key, make):
    if key not in _CACHE:
        _CACHE[key] = make()
    return _CACHE[key]


# ---------------------------------------------------------------------- source
@dataclass
class SourceModel:
    """The source engine with its response table, and the mean pulse it fires."""

    engine: SourceEngine
    table: ResponseTable
    spectral: object  # SpectralSource, time-averaged over the reference train
    rep_rate: float
    pulse: dict  # mean energies per pulse [J]
    energy_sigma: float  # relative rms of the in-band pulse energy
    n_reference: int
    flags: list[str] = field(default_factory=list)

    @property
    def power(self) -> dict:
        """Mean powers [W]."""
        return {k: v * self.rep_rate for k, v in self.pulse.items()}

    def pulses(self, n: int, seed: int):
        """A train of ``n`` pulses: time stamps [s] and in-band energies relative to the
        mean of the reference train (so a dose error of the source shows up)."""
        e = self.engine
        tr = simulate_train(
            self.table, n, e.rep_rate, e.jitter, e.control, np.random.default_rng(seed)
        )
        return tr.time, tr.inband / self.pulse["inband"]


def build_source(cfg: dict, seed: int = 1, n_reference: int = 2000) -> SourceModel:
    def make():
        m = source_run.build(cfg)
        j = m["jitter"]
        dmax = max(5 * j.position * 1.25, 1e-6)
        smax = max(0.3, 5 * j.energy + 0.05)
        table = ResponseTable(
            m["laser"],
            m["plasma"],
            m["spectral"],
            scales=np.linspace(1 - smax, 1 + smax, 5),
            offsets=np.linspace(0, dmax, 4),
            rtol=min(m["rtol"] * 10, 1e-6),
        )
        eng = SourceEngine(table, m["angular"], m["rep_rate"], j, m["control"])
        st = eng.initialize({"seed": seed})
        eng.advance(st, None, n_reference / m["rep_rate"])
        spectral, rec = eng.observe(st)
        keys = ("laser_energy", "absorbed", "radiated", "inband", "kinetic", "other")
        pulse = {k: float(np.mean([getattr(r, k) for r in rec])) for k in keys}
        inb = np.array([r.inband for r in rec])
        return SourceModel(
            eng,
            table,
            spectral,
            m["rep_rate"],
            pulse,
            float(inb.std() / inb.mean()),
            len(rec),
            list(spectral.meta.flags),
        )

    return cached(("source", cf.sub_hash(cfg, seed, n_reference)), make)


# ------------------------------------------------------------------- collector
def run_collector(cfg: dict, spectral) -> CollectorResult:
    c, _, design = collector_run.build(cfg)
    sm = c["sampling"]
    return trace(design, spectral, int(sm["n_beta"]), int(sm["n_phi"]))


def collector_design(cfg: dict):
    return collector_run.build(cfg)[2]


# ---------------------------------------------------------------------- vacuum
@dataclass
class Vacuum:
    species: list[str]
    chambers: list[str]
    pressure: np.ndarray  # (species, chamber) [Pa]
    gas: GasState
    regimes: list[dict]
    flags: list[str]


def run_vacuum(vc: dict, wavelength: float) -> Vacuum:
    """Pressures after ``outgassing_time`` of pumping (water outgassing decays with
    time, so there is no steady state to wait for) and the transmission of the path."""
    from .engines.thermal_vacuum.common.units import to_si

    net = tv_run.build_network(vc)
    p = net.steady(to_si(vc.get("outgassing_time", "24 h"), "time"))
    segs, pp, length, temp = [], {}, 0.0, 295.15
    for seg in vc.get("path") or []:
        i = net._idx(seg["chamber"])
        L = to_si(seg["length"], "length")
        part = {s: float(p[j, i]) for j, s in enumerate(net.species)}
        segs.append((part, net.chambers[i].temperature, L))
        for s, v in part.items():
            pp[s] = pp.get(s, 0.0) + v * L
        length += L
        temp = net.chambers[i].temperature
    tau = transmission(segs, wavelength) if segs else 1.0
    reg = net.regimes(p)
    flags = [
        f"link {r.get('link', k)}: not molecular flow"
        for k, r in enumerate(reg)
        if str(r.get("regime", "molecular")) != "molecular"
    ]
    gas = GasState(
        {s: v / length for s, v in pp.items()} if length else {},
        temp,
        length,
        wavelength,
        tau,
        Meta(frame="machine", fidelity="reduced", flags=flags, producer="thermal_vacuum"),
    )
    return Vacuum(list(net.species), [c.name for c in net.chambers], p, gas, reg, flags)


# ------------------------------------------------------------------ throughput
def throughput(
    o: dict, lot: dict, power_if: float, mask_reflectance: float, gas: float, dose: float
) -> Throughput:
    """The projection engine's power budget, fed by the other engines: in-band power at
    the intermediate focus (collector), clear-mask reflectance (mask), gas transmission
    (vacuum) and the dose the resist needs."""
    from .engines.euv_stage.common.units import to_si

    losses = float(np.prod([float(v) for v in o["losses"].values()]))
    return Throughput(
        power_if=power_if,
        mirror_reflectance=float(o["mirror_reflectance"]),
        mirrors_illuminator=int(o["mirrors_illuminator"]),
        mirrors_projection=int(o["mirrors_projection"]),
        mask_reflectance=mask_reflectance,
        pupil_transmission=1.0,
        other=losses * gas,
        slit_width=to_si(o["slit_width"], "length"),
        slit_height=to_si(o["slit_height"], "length"),
        dose=dose,
        field_height=to_si(o["field_height"], "length"),
        fields=int(lot["fields_per_wafer"]),
        overhead=to_si(lot["overhead"], "time"),
    )


# ---------------------------------------------------------------------- ledger
def ledger(
    source: SourceModel,
    coll: CollectorResult,
    o: dict,
    mask_reflectance: float,
    gas: float,
    pattern_reflected: float = 1.0,
    pupil_passed: float = 1.0,
) -> list[dict]:
    """Where the laser power goes, element by element [W].

    Each row has the power arriving (``in``), leaving along the beam (``out``) and
    removed there (``lost``), with the engine that produced the number. Up to the
    intermediate focus the power is the whole spectrum; the spectral filter removes
    everything outside the 2 % band, and from there on the rows are in-band.

    ``pattern_reflected`` is the mean reflectance of the patterned mask relative to a
    clear mask and ``pupil_passed`` the fraction of that light the pupil accepts; with
    both at 1 the ledger describes the clear field the dose is defined for.
    """
    P = source.power
    b = coll.budget
    rows = []

    def add(element, p_in, p_out, engine, where, band="all"):
        rows.append(
            {
                "element": element,
                "in_W": float(p_in),
                "out_W": float(p_out),
                "lost_W": float(p_in - p_out),
                "lost_to": where,
                "band": band,
                "engine": engine,
            }
        )
        return float(p_out)

    p = add("drive laser on droplet", P["laser_energy"], P["absorbed"], "source", "not absorbed")
    left = P["absorbed"] - P["radiated"] - P["kinetic"] - P["other"]
    p = add(
        "plasma",
        p,
        P["radiated"],
        "source",
        f"ion kinetic energy {P['kinetic']:.0f} W, other channels {P['other']:.0f} W, "
        f"left in the plasma {left:.0f} W",
    )
    # the collector engine re-integrates the spectrum it was handed
    p = add("hand-over source -> collector", p, b["emitted"], "contract", "quadrature difference")
    missed = b["escaped_forward"] + b["central_hole"] + b["beyond_rim"]
    p = add("emission outside the collector", p, p - missed, "collector", "vessel walls")
    p = add("collector coating", p, b["delivered_to_if"], "collector", "collector mirror")
    inb = coll.efficiency["inband_delivered_W"]
    los = {k: float(v) for k, v in o["losses"].items()}
    p = add("out-of-band light", p, inb, "collector", "spectral filter", "all")
    p = add("spectral filter", p, p * los["spectral_filter"], "illustrative", "filter", "in-band")
    R = float(o["mirror_reflectance"])
    for k in range(int(o["mirrors_illuminator"])):
        p = add(f"illuminator mirror {k + 1}", p, p * R, "projection", "mirror", "in-band")
    p = add(
        "field and slit apertures",
        p,
        p * los["field_and_slit"],
        "illustrative",
        "blades",
        "in-band",
    )
    half = np.sqrt(los["pellicle"])
    p = add("pellicle (in)", p, p * half, "illustrative", "pellicle", "in-band")
    p = add(
        "mask",
        p,
        p * mask_reflectance * pattern_reflected,
        "mask",
        "mask blank and absorber",
        "in-band",
    )
    p = add("pellicle (out)", p, p * half, "illustrative", "pellicle", "in-band")
    for k in range(int(o["mirrors_projection"])):
        if k == 1 and pupil_passed < 1:
            p = add("pupil stop", p, p * pupil_passed, "projection", "stop", "in-band")
        p = add(f"projection mirror {k + 1}", p, p * R, "projection", "mirror", "in-band")
    p = add("residual gas", p, p * gas, "thermal and vacuum", "gas", "in-band")
    add("wafer", p, 0.0, "resist", "resist and wafer", "in-band")
    return rows


def closure(rows: list[dict]) -> float:
    """``|P_laser - sum(lost)| / P_laser``."""
    total = rows[0]["in_W"]
    return abs(total - sum(r["lost_W"] for r in rows)) / total


def wafer_power(rows: list[dict]) -> float:
    return rows[-1]["in_W"]


def absorbed_in(rows: list[dict], element: str) -> float:
    return next(r["lost_W"] for r in rows if r["element"] == element)
