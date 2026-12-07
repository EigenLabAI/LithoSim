"""Config-driven runs: ``stochastic-resist run --config ... --out ...``.

Config schema (numbers are SI; strings may carry units)::

    pattern:  {type: line_space, pitch: "32 nm", cd: "16 nm", length: "256 nm", n_pitches: 4}
              # or {type: contacts, pitch: "48 nm", size: "24 nm", n_pitches: 4}
    optics:   {na: 0.33, wavelength: "13.5 nm", pixel: "1 nm", defocus: "0 nm",
               source: {kind: dipole, inner: 0.5, outer: 0.9, opening_deg: 90}}
    film:     {thickness: "35 nm", alpha: "5 /um", nz: 7}
    acid:     {eta: 2.0, sigma_se: "2 nm"}
    bake:     {q0: "0.03 /nm^3", diffusivity: "0.15 nm^2/s", k_q: "10 nm^3/s",
               k_r: "0.4 nm^3/s", k_loss: "0 /s", time: "60 s", steps: 30, scheme: exponential}
    developer: {model: mack, m_th: 0.5, r_max: "100 nm/s", r_min: "0.05 nm/s", n: 10,
                time: "30 s"}
    exposure: {dose: dose_to_size, factors: [0.7, 0.85, 1.0, 1.2, 1.5]}
              # dose: "30 mJ/cm^2" for an absolute dose; factors multiply it
    monte_carlo: {trials: 20, seed: 0}

Outputs: ``manifest.json`` (config, hash, versions, metrics), ``resist.h5`` (aerial
image, deterministic and one stochastic development map and protected fraction,
with units and axes), ``trials.csv``, ``summary.csv`` and figures.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .chemistry import Bake
from .common.provenance import Run, save_h5
from .common.units import to_si
from .development import Developer
from .exposure import Acid, Film
from .simulate import (
    Resist,
    default_contacts,
    default_line_space,
    dose_to_size,
    measure,
    monte_carlo,
    simulate,
)
from .stats import summarise

DEFAULT = {
    "pattern": {
        "type": "line_space",
        "pitch": "32 nm",
        "cd": "16 nm",
        "length": "256 nm",
        "n_pitches": 4,
    },
    "optics": {
        "na": 0.33,
        "wavelength": "13.5 nm",
        "pixel": "1 nm",
        "defocus": "0 nm",
        "source": {"kind": "dipole", "inner": 0.5, "outer": 0.9, "opening_deg": 90.0},
    },
    "film": {"thickness": "35 nm", "alpha": "5 /um", "nz": 7},
    "acid": {"eta": 2.0, "sigma_se": "2 nm"},
    "bake": {
        "q0": "0.03 /nm^3",
        "diffusivity": "0.15 nm^2/s",
        "k_q": "10 nm^3/s",
        "k_r": "0.4 nm^3/s",
        "k_loss": "0 /s",
        "time": "60 s",
        "steps": 30,
        "scheme": "exponential",
    },
    "developer": {
        "model": "mack",
        "m_th": 0.5,
        "r_max": "100 nm/s",
        "r_min": "0.05 nm/s",
        "n": 10,
        "time": "30 s",
    },
    "exposure": {"dose": "dose_to_size", "factors": [0.7, 0.85, 1.0, 1.2, 1.5]},
    "monte_carlo": {"trials": 20, "seed": 0},
}


def merged(cfg: dict | None) -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT.items()}
    for k, v in (cfg or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


def build_resist(c: dict) -> Resist:
    f, a, b, d = c["film"], c["acid"], c["bake"], c["developer"]
    return Resist(
        Film(
            to_si(f["thickness"], "length"),
            to_si(f["alpha"], "inverse_length"),
            int(f["nz"]),
            to_si(c["optics"]["wavelength"], "length"),
        ),
        Acid(float(a["eta"]), to_si(a["sigma_se"], "length")),
        Bake(
            to_si(b["q0"], "concentration"),
            to_si(b["diffusivity"], "diffusivity"),
            to_si(b["k_q"], "rate_constant"),
            to_si(b["k_r"], "rate_constant"),
            to_si(b["k_loss"], "rate"),
            to_si(b["time"], "time"),
            int(b["steps"]),
            b.get("scheme", "exponential"),
        ),
        Developer(
            d.get("model", "mack"),
            float(d["m_th"]),
            to_si(d["r_max"], "velocity"),
            to_si(d["r_min"], "velocity"),
            float(d["n"]),
            to_si(d["time"], "time"),
        ),
    )


def build_pattern(c: dict):
    p, o = c["pattern"], c["optics"]
    src = dict(o["source"])
    kind = src.pop("kind")
    common = dict(
        pixel=to_si(o["pixel"], "length"),
        na=float(o["na"]),
        defocus=to_si(o.get("defocus", 0), "length"),
        source=(kind, src),
    )
    if to_si(o["wavelength"], "length") != 13.5e-9:
        raise ValueError("the built-in imaging model is set up for 13.5 nm")
    if p["type"] == "line_space":
        return default_line_space(
            to_si(p["pitch"], "length"),
            to_si(p["cd"], "length"),
            to_si(p["length"], "length"),
            n_pitches=int(p["n_pitches"]),
            **common,
        )
    if p["type"] == "contacts":
        return default_contacts(
            to_si(p["pitch"], "length"),
            to_si(p["size"], "length"),
            n_pitches=int(p["n_pitches"]),
            **common,
        )
    raise ValueError("pattern.type must be line_space or contacts")


def run(cfg: dict | None = None, out: str | Path | None = None, plots: bool = True) -> dict:
    c = merged(cfg)
    resist = build_resist(c)
    pat, grid, img = build_pattern(c)
    mc = c["monte_carlo"]
    with Run(out, "resist", c, seed=int(mc["seed"]), source=__file__) as R:
        e = c["exposure"]
        if e["dose"] == "dose_to_size":
            d0 = dose_to_size(img, grid, pat, resist)
        else:
            d0 = to_si(e["dose"], "dose")
        doses = [d0 * float(f) for f in e.get("factors", [1.0])]
        det = [
            {"dose": d, **measure(simulate(img, d, resist, stochastic=False).phi, grid, pat)}
            for d in doses
        ]
        rows = monte_carlo(img, grid, pat, resist, doses, int(mc["trials"]), int(mc["seed"]))
        trials = pd.DataFrame(rows)
        summary = summarise(trials, pat)
        summary["cd_deterministic"] = [r["cd"] for r in det]
        ex_det = simulate(img, d0, resist, stochastic=False)
        ex_sto = simulate(img, d0, resist, seed=int(mc["seed"]), stochastic=True)
        R.metrics = {
            "dose_to_size_J_m2": d0,
            "dose_to_size_mJ_cm2": d0 / 10,
            "photons_absorbed_at_d0": ex_sto.photons,
            "nominal": summary.iloc[int(np.argmin(np.abs(np.array(doses) - d0)))].to_dict(),
            "grid": {"nx": grid.nx, "ny": grid.ny, "pixel_m": grid.pixel},
        }
        if out:
            o = Path(out)
            save_h5(
                o / "resist.h5",
                {
                    "aerial_image": (img.intensity, "1", "y,x"),
                    "deterministic/phi": (ex_det.phi, "1", "y,x"),
                    "deterministic/protected_fraction": (ex_det.m, "1", "z,y,x"),
                    "stochastic/phi": (ex_sto.phi, "1", "y,x"),
                    "stochastic/protected_fraction": (ex_sto.m, "1", "z,y,x"),
                    "stochastic/acid_initial": (ex_sto.acid0, "1/m^3", "z,y,x"),
                    "x": (grid.x(), "m", "x"),
                    "y": (grid.y(), "m", "y"),
                },
                {
                    "frame": "wafer",
                    "fidelity": "reduced",
                    "producer": "stochastic_resist",
                    "dose_J_m2": d0,
                    "seed": int(mc["seed"]),
                },
            )
            trials.to_csv(o / "trials.csv", index=False)
            summary.to_csv(o / "summary.csv", index=False)
            R.files = ["resist.h5", "trials.csv", "summary.csv"]
            if plots:
                from . import plotting as pl

                R.files += pl.run_figures(img, grid, pat, ex_det, ex_sto, summary, o)
    return {
        "metrics": R.metrics,
        "summary": summary,
        "trials": trials,
        "elapsed_s": R.elapsed,
        "pattern": pat,
        "grid": grid,
        "image": img,
        "resist": resist,
    }


__all__ = ["DEFAULT", "merged", "build_resist", "build_pattern", "run"]
