"""Configuration -> one projection run.

Configuration (YAML; numbers are SI, strings carry units; pattern sizes are
**wafer-scale**)::

    optics:      {na: 0.33, wavelength: 13.5 nm, mag_x: 4, mag_y: 4, obscuration: 0,
                  apodization: 0}
    source:      {shape: annular, sigma: 0.8, sigma_in: 0.4, radius: 0.2, n: 15}
    aberrations: {zernike: {5: 0.0 nm}}         # Noll index: coefficient (optical path)
    pattern:     {kind: lines, pitch: 44 nm, cd: 22 nm, tile: 256 nm, arm: 140 nm,
                  gap: 30 nm, pixel: 1 nm, absorber: attenuated, rho: 0.144,
                  phase: 169 deg}
    imaging:     {vector: false, polarisation: unpolarised, focus_range: 200 nm,
                  focus_steps: 41, dose_range: 0.3, dose_steps: 61, tolerance: 0.10}
    throughput:  {power_if: 250, mirror_reflectance: 0.67, mirrors_illuminator: 4,
                  mirrors_projection: 6, mask_reflectance: 0.66, other: 0.4,
                  dose: 30 mJ/cm^2}

Outputs in ``out``: ``manifest.json``, ``aerial.h5`` (through-focus stack with pixel
size, focus values and dose calibration), ``pupil.h5``, ``focus.csv``, ``fem.csv``,
``window.csv``, ``throughput.csv``, ``summary.csv`` and figures.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as mt
from . import objects as ob
from .common.contracts import MaskField
from .common.provenance import Run, save_h5
from .common.units import to_si
from .projector import ProjectionEngine
from .pupil import Pupil
from .source import Source
from .throughput import MJ_CM2, Throughput

DEFAULT = {
    "optics": {
        "na": 0.33,
        "wavelength": "13.5 nm",
        "mag_x": 4,
        "mag_y": 4,
        "obscuration": 0.0,
        "apodization": 0.0,
    },
    "source": {"shape": "annular", "sigma": 0.8, "sigma_in": 0.4, "radius": 0.2, "n": 15},
    "aberrations": {"zernike": {}},
    "pattern": {
        "kind": "lines",
        "pitch": "44 nm",
        "cd": "22 nm",
        "tile": "256 nm",
        "arm": "140 nm",
        "gap": "30 nm",
        "pixel": "1 nm",
        "absorber": "attenuated",
        "rho": 0.144,
        "phase": "169 deg",
    },
    "imaging": {
        "vector": False,
        "polarisation": "unpolarised",
        "focus_range": "200 nm",
        "focus_steps": 41,
        "dose_range": 0.3,
        "dose_steps": 61,
        "tolerance": 0.10,
    },
    "throughput": {
        "power_if": 250.0,
        "mirror_reflectance": 0.67,
        "mirrors_illuminator": 4,
        "mirrors_projection": 6,
        "mask_reflectance": 0.66,
        "other": 0.40,
        "dose": "30 mJ/cm^2",
    },
}


def merged(cfg: dict | None) -> dict:
    out = copy.deepcopy(DEFAULT)
    for k, v in (cfg or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


def _len(v) -> float:
    return float(to_si(v, "length"))


def _dose(v) -> float:
    """Dose in J/m^2 from a number [J/m^2] or a string such as ``30 mJ/cm^2``."""
    if isinstance(v, str):
        num, unit = v.split()
        return float(num) * {"mJ/cm^2": MJ_CM2, "J/m^2": 1.0, "mJ/cm2": MJ_CM2}[unit]
    return float(v)


def absorber_amplitude(c: dict) -> complex:
    if c.get("absorber", "attenuated") == "binary":
        return 0.0
    return complex(c["rho"] * np.exp(1j * float(to_si(c["phase"], "angle"))))


def make_pattern(c: dict) -> tuple[ob.Pattern, dict]:
    """Pattern and the cut used for its metrics: row, centre x, target width, tone."""
    kind, cdw = c["kind"], _len(c["cd"])
    pitch, tile = _len(c["pitch"]), _len(c["tile"])
    if kind == "lines":
        p, cut = ob.lines(pitch, cdw), {"centre": pitch / 2, "y": 0.5, "dark": True}
    elif kind == "isolated_line":
        p, cut = ob.isolated_line(cdw, tile), {"centre": tile / 2, "y": 0.5, "dark": True}
    elif kind == "isolated_space":
        p, cut = ob.isolated_space(cdw, tile), {"centre": tile / 2, "y": 0.5, "dark": False}
    elif kind == "contacts":
        p, cut = ob.contacts(pitch, cdw), {"centre": pitch / 2, "y": 0.5, "dark": False}
    elif kind == "elbow":
        arm = _len(c["arm"])
        a = (tile - arm) / 2
        p = ob.elbow(cdw, arm, tile)
        cut = {"centre": a + cdw / 2, "y": (a + 0.7 * arm) / tile, "dark": True}
    elif kind == "line_end":
        p = ob.line_end(cdw, _len(c["gap"]), tile)
        cut = {"centre": tile / 2, "y": 0.125, "dark": True}
    else:
        raise ValueError(f"unknown pattern kind {kind!r} (one of {ob.PATTERNS})")
    cut["target"] = cdw
    cut["one_d"] = kind in ("lines", "isolated_line", "isolated_space")
    return p, cut


def build(cfg: dict | None = None) -> dict:
    c = merged(cfg)
    o, s, im = c["optics"], c["source"], c["imaging"]
    zern = {int(j): _len(a) for j, a in (c["aberrations"].get("zernike") or {}).items()}
    pupil = Pupil(
        float(o["na"]),
        _len(o["wavelength"]),
        zern,
        float(o["obscuration"]),
        float(o["apodization"]),
        float(o["mag_x"]),
        float(o["mag_y"]),
    )
    source = Source(
        s["shape"],
        float(s["sigma"]),
        float(s.get("sigma_in", 0.0)),
        float(s.get("radius", 0.2)),
        int(s["n"]),
    )
    t = dict(c["throughput"])
    t["dose"] = _dose(t["dose"])
    thr = Throughput(**{**t, "pupil_transmission": pupil.transmission})
    pattern, cut = make_pattern(c["pattern"])
    px = _len(c["pattern"]["pixel"])
    nx = int(round(pattern.width / px))
    ny = 1 if cut["one_d"] else int(round(pattern.height / px))
    rho = absorber_amplitude(c["pattern"])
    # the mask field is exported at mask scale, as a mask engine would deliver it
    mask = pattern.field(nx, ny, rho, scale=(pupil.mag_x, pupil.mag_y))
    engine = ProjectionEngine(pupil, source, bool(im["vector"]), im["polarisation"], thr)
    zr = _len(im["focus_range"])
    focus = np.linspace(-zr, zr, int(im["focus_steps"]))
    dose = np.linspace(
        1 - float(im["dose_range"]), 1 + float(im["dose_range"]), int(im["dose_steps"])
    )
    return {
        "cfg": c,
        "pupil": pupil,
        "source": source,
        "engine": engine,
        "pattern": pattern,
        "cut": cut,
        "mask": mask,
        "rho": rho,
        "nx": nx,
        "ny": ny,
        "focus": focus,
        "dose": dose,
        "throughput": thr,
    }


def through_focus(B: dict, mask: MaskField | None = None, zernike: dict | None = None) -> dict:
    """Image stack, per-focus metrics, focus-exposure matrix and process window."""
    mask = mask or B["mask"]
    cut, focus = B["cut"], B["focus"]
    aerial = B["engine"].solve({"mask": mask, "focus": focus, "zernike": zernike})
    stack = aerial.intensity
    row = min(int(cut["y"] * stack.shape[1]), stack.shape[1] - 1)
    prof = stack[:, row, :]
    dx = aerial.pixel
    i0 = int(np.argmin(np.abs(focus)))
    thr = mt.threshold_for(prof[i0], dx, cut["target"], cut["centre"], cut["dark"])
    rows = [
        {"focus": z, **mt.line_metrics(p, dx, thr, cut["centre"], cut["target"], cut["dark"])}
        for z, p in zip(focus, prof, strict=True)
    ]
    table = pd.DataFrame(rows)
    fem = mt.focus_exposure(
        prof,
        dx,
        focus,
        B["dose"],
        thr,
        cut["centre"],
        cut["target"],
        cut["dark"],
        float(B["cfg"]["imaging"]["tolerance"]),
    )
    bf, nils_max = mt.best_focus(focus, table["nils"].to_numpy())
    summary = {
        "threshold": thr,
        "best_focus": bf,
        "nils_best": nils_max,
        "nils_nominal": float(table["nils"][i0]),
        "contrast_nominal": float(table["contrast"][i0]),
        "placement_nominal": float(table["placement"][i0]),
        "max_exposure_latitude": fem.max_latitude(),
        "dof_at_5pct": fem.dof_at(0.05),
        "dof_at_10pct": fem.dof_at(0.10),
        "cd_focus_curvature": _curvature(focus, table["cd"].to_numpy()),
    }
    return {
        "aerial": aerial,
        "profiles": prof,
        "row": row,
        "table": table,
        "fem": fem,
        "threshold": thr,
        "summary": summary,
    }


def _curvature(focus, cd) -> float:
    """``d^2 CD / dz^2`` at focus from a parabola fit [1/m]: the focus sensitivity."""
    ok = np.isfinite(cd)
    if ok.sum() < 3:
        return float("nan")
    return float(2 * np.polyfit(focus[ok], cd[ok], 2)[0])


def run(cfg: dict | None = None, out: Path | str | None = None, plots: bool = True) -> dict:
    B = build(cfg)
    pupil, thr = B["pupil"], B["throughput"]
    outp = Path(out) if out else None
    with Run(outp, "euv_projection", B["cfg"], source=__file__) as rn:
        tf = through_focus(B)
        s = tf["summary"]
        aerial = tf["aerial"]
        rn.metrics = {
            "na": pupil.na,
            "lambda_over_na_nm": pupil.rayleigh_resolution * 1e9,
            "k1": B["cut"]["target"] / pupil.rayleigh_resolution,
            "rayleigh_dof_nm": pupil.rayleigh_dof * 1e9,
            "wavefront_rms_nm": pupil.rms * 1e9,
            "strehl": pupil.strehl(),
            "pupil_transmission": pupil.transmission,
            "source_points": int(B["source"].points()[2].size),
            "threshold": s["threshold"],
            "contrast": s["contrast_nominal"],
            "nils": s["nils_nominal"],
            "placement_nm": s["placement_nominal"] * 1e9,
            "best_focus_nm": s["best_focus"] * 1e9,
            "exposure_latitude_pct": s["max_exposure_latitude"] * 100,
            "dof_at_5pct_nm": s["dof_at_5pct"] * 1e9,
            "dof_at_10pct_nm": s["dof_at_10pct"] * 1e9,
            "intensity_min": float(np.min(aerial.intensity)),
            "optics_transmission": thr.transmission,
            "irradiance_W_m2": thr.irradiance,
            "wafers_per_hour": thr.wafers_per_hour,
        }
        if outp:
            t = tf["table"].copy()
            for k in ("focus", "cd", "placement"):
                t[k] *= 1e9
            t.rename(
                columns={"focus": "focus_nm", "cd": "cd_nm", "placement": "placement_nm"}
            ).to_csv(outp / "focus.csv", index=False)
            fem = tf["fem"]
            pd.DataFrame(
                fem.cd * 1e9,
                index=pd.Index(fem.focus * 1e9, name="focus_nm"),
                columns=[f"{d:.3f}" for d in fem.dose],
            ).to_csv(outp / "fem.csv")
            w = fem.window()
            pd.DataFrame(
                {
                    "dof_nm": w["dof"] * 1e9,
                    "exposure_latitude_pct": w["latitude"] * 100,
                    "focus_centre_nm": w["focus_centre"] * 1e9,
                    "dose_centre": w["dose_centre"],
                }
            ).to_csv(outp / "window.csv", index=False)
            pd.DataFrame(thr.budget()).to_csv(outp / "throughput.csv", index=False)
            pd.DataFrame([rn.metrics]).to_csv(outp / "summary.csv", index=False)
            save_h5(
                outp / "aerial.h5",
                {
                    "intensity": (aerial.intensity, "1 (clear field = 1)", "focus,y,x"),
                    "focus": (aerial.focus, "m", "focus"),
                },
                {
                    "frame": "wafer",
                    "pixel_m": aerial.pixel,
                    "pixel_y_m": aerial.pixel_y,
                    "normalised": True,
                    "dose_J_m2": aerial.dose,
                    "irradiance_W_m2": thr.irradiance,
                    "wavelength_m": aerial.wavelength,
                    "fidelity": aerial.meta.fidelity,
                    "flags": ",".join(aerial.meta.flags),
                },
            )
            pf = pupil.sampled(257)
            save_h5(
                outp / "pupil.h5",
                {
                    "real": (pf.value.real, "1", "v,u"),
                    "imag": (pf.value.imag, "1", "v,u"),
                    "u": (pf.u, "NA/lambda", "u"),
                },
                {
                    "na": pupil.na,
                    "wavelength_m": pupil.wavelength,
                    "obscuration": pupil.obscuration,
                    "mag_x": pupil.mag_x,
                    "mag_y": pupil.mag_y,
                },
            )
            rn.files += [
                "focus.csv",
                "fem.csv",
                "window.csv",
                "throughput.csv",
                "summary.csv",
                "aerial.h5",
                "pupil.h5",
            ]
            if plots:
                from . import plotting as P

                figs = {
                    "pupil.png": P.pupil_plot(pupil, B["source"]),
                    "image.png": P.image_plot(B, tf),
                    "focus.png": P.focus_plot(B, tf),
                    "window.png": P.window_plot(tf["fem"]),
                    "throughput.png": P.throughput_plot(thr),
                }
                for name, fig in figs.items():
                    P.save(fig, outp / name)
                    rn.files.append(name)
    return {"metrics": rn.metrics, "elapsed_s": rn.elapsed, "build": B, "focus": tf}
