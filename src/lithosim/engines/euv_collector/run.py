"""Config-driven collector runs: ``python -m euv_collector run --config ... --out ...``.

Config schema (numbers are SI; strings may carry units)::

    source:   {total_power: "100 W", center: "13.5 nm", fwhm: "0.6 nm",
               range: ["12.5 nm", "14.5 nm"], n: 81, angular: isotropic}
    geometry: {L: "1.0 m", vertex: "0.2 m", beta_in: "8 deg", beta_out: "75 deg"}
    coating:  {preset: realistic | ideal, graded: true, n_periods: 40, gamma: 0.4,
               roughness: "0.3 nm", cap_thickness: "2 nm"}
    figure:   {astig: "0 nm", coma: "0 nm", spherical: "0 nm"}
    sampling: {method: quadrature | mc, n_beta: 60, n_phi: 72, seed: 0}

Outputs: ``manifest.json`` (config, hash, versions, metrics), ``collector.h5``
(the IF pupil samples with units and axes), ``budget.csv`` and figures.
"""

from __future__ import annotations

from pathlib import Path

from lithosim.engines.euv_collector.common.provenance import Run, save_h5
from lithosim.engines.euv_collector.common.units import to_si

from .collector import (
    Coating,
    CollectorDesign,
    FigureError,
    gaussian_source,
    if_spot,
    trace,
)
from .geometry import Ellipsoid
from .multilayer import ideal_mosi, realistic_mosi

DEFAULT = {
    "source": {
        "total_power": "100 W",
        "center": "13.5 nm",
        "fwhm": "0.6 nm",
        "range": ["12.5 nm", "14.5 nm"],
        "n": 81,
        "angular": "isotropic",
    },
    "geometry": {"L": "1.0 m", "vertex": "0.2 m", "beta_in": "8 deg", "beta_out": "75 deg"},
    "coating": {"preset": "realistic", "graded": True},
    "figure": {},
    "sampling": {"method": "quadrature", "n_beta": 60, "n_phi": 72, "seed": 0},
}


def merged(cfg: dict | None) -> dict:
    out = {k: dict(v) for k, v in DEFAULT.items()}
    for k, v in (cfg or {}).items():
        if isinstance(v, dict) and k in out:
            out[k].update(v)
        else:
            out[k] = v
    return out


def build(cfg: dict):
    c = merged(cfg)
    s = c["source"]
    lo, hi = (to_si(x, "length") for x in s["range"])
    src = gaussian_source(
        total_w=to_si(s["total_power"], "power"),
        center=to_si(s["center"], "length"),
        fwhm=to_si(s["fwhm"], "length"),
        lo=lo,
        hi=hi,
        n=int(s["n"]),
        angular=s.get("angular", "isotropic"),
    )
    g = c["geometry"]
    co = dict(c["coating"])
    preset = co.pop("preset", "realistic")
    graded = bool(co.pop("graded", True))
    kinds = {
        "period": "length",
        "roughness": "length",
        "cap_thickness": "length",
        "il_bottom_on_top": "length",
        "il_top_on_bottom": "length",
    }
    kw = {k: (to_si(v, kinds[k]) if k in kinds else v) for k, v in co.items()}
    ml = (realistic_mosi if preset == "realistic" else ideal_mosi)(**kw)
    f = {k: to_si(v, "length") for k, v in c["figure"].items()}
    design = CollectorDesign(
        Ellipsoid(to_si(g["L"], "length"), to_si(g["vertex"], "length")),
        to_si(g["beta_in"], "angle"),
        to_si(g["beta_out"], "angle"),
        Coating(ml, graded=graded, wavelength=to_si(s["center"], "length")),
        FigureError(**f) if f else FigureError(),
    )
    return c, src, design


def run(cfg: dict | None = None, out: str | Path | None = None, plots: bool = True) -> dict:
    c, src, design = build(cfg)
    sm = c["sampling"]
    with Run(out, "collector", c, seed=int(sm.get("seed", 0)), source=__file__) as R:
        res = trace(
            design,
            src,
            int(sm["n_beta"]),
            int(sm["n_phi"]),
            sm.get("method", "quadrature"),
            int(sm.get("seed", 0)),
        )
        spot = if_spot(res)
        R.metrics = {
            **res.efficiency,
            **{f"budget_{k}_W": v for k, v in res.budget.items()},
            "if_rms_spot_m": spot["rms_radius_m"],
            "design": res.design,
        }
        if out:
            o = Path(out)
            pu = res.pupil
            save_h5(
                o / "collector.h5",
                {
                    "if/position": (pu.position, "m", "ray,xyz"),
                    "if/direction": (pu.direction, "1", "ray,xyz"),
                    "if/power": (pu.power, "W", "ray,wavelength"),
                    "if/phase": (pu.phase, "rad", "ray,wavelength"),
                    "wavelength": (pu.wavelength, "m", "wavelength"),
                    "mirror/hit": (res.rays["hit"], "m", "ray,xyz"),
                    "mirror/theta_i": (res.rays["theta_i"], "rad", "ray"),
                    "mirror/period": (res.rays["period"], "m", "ray"),
                },
                {
                    "frame_if": "if",
                    "frame_mirror": "source",
                    "fidelity": "reduced",
                    "producer": "euv_collector",
                },
            )
            import pandas as pd

            pd.DataFrame([res.budget]).to_csv(o / "budget.csv", index=False)
            R.files = ["collector.h5", "budget.csv"]
            if plots:
                from . import plotting as pl

                R.files += pl.run_figures(res, design, o)
    return {"result": res, "metrics": R.metrics, "elapsed_s": R.elapsed}


def pupil_from_h5(path: str | Path):
    """Read the IF pupil written by :func:`run` back into a :class:`PupilSamples`."""
    import h5py

    from lithosim.engines.euv_collector.common.contracts import Meta, PupilSamples

    with h5py.File(path, "r") as f:
        d = {k: f["if"][k][()] for k in f["if"]}
        wl = f["wavelength"][()]
    return PupilSamples(
        d["position"],
        d["direction"],
        d["power"],
        wl,
        d["phase"],
        Meta("if", fidelity="reduced", producer="euv_collector"),
    )


__all__ = ["run", "build", "merged", "pupil_from_h5"]
