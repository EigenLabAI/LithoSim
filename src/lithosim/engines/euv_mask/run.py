"""Configuration -> one mask run.

Configuration (YAML; numbers are SI, strings carry units; pattern sizes are
**wafer-scale**, the mask is ``demag`` times larger)::

    blank:    {period: 6.96 nm, gamma: 0.4, bilayers: 40, cap: Ru, cap_thickness: 2.5 nm}
    absorber: {materials: [TaN], thicknesses: [60 nm], sidewall_deg: 90}
    pattern:  {pitch: 44 nm, cd: 22 nm}                      # line/space, rigorous
    layout:   {kind: elbow, cd: 20 nm, arm: 140 nm, tile: 256 nm, gap: 30 nm,
               pitch: 64 nm, pixel: 2 nm}                    # 2-D, thin mask
    optics:   {na: 0.33, demag: 4, cra: 6 deg, wavelength: 13.5 nm}
    source:   {shape: disc, sigma: 0.5, sigma_in: 0.0, n: 9}
    solver:   {harmonics: 20, nx: 256, focus_range: 60 nm, focus_steps: 13}
    opc:      {enabled: true, fragment: 20 nm, max_bias: 6 nm, min_width: 8 nm,
               min_space: 8 nm, grid: 0.25 nm, gain: 0.6, iterations: 12}
    ilt:      {enabled: false, iterations: 120, mu_tv: 0.02, mu_bin: 0.02}

Outputs in ``out``: ``manifest.json``, ``orders.csv``, ``focus.csv``,
``summary.csv``, ``mask_field.h5`` (complex maps with frame and scale metadata),
``layout.gds`` / ``layout_opc.gds`` (mask scale) and figures.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from . import ilt as ilt_mod
from . import opc as opc_mod
from .common.provenance import Run, save_h5
from .common.units import to_si
from .imaging import (
    Abbe2D,
    Projection,
    Source,
    focus_summary,
    image_1d,
    line_metrics,
    threshold_to_size,
)
from .layout import (
    Layout,
    contact_array,
    coverage_to_rects,
    elbow,
    isolated_line,
    line_end,
    line_space,
    rasterize,
    tee,
    write_gds,
)
from .mask import MaskEngine
from .multilayer import Absorber, MaskBlank, reflectance
from .thinmask import diffraction, mask_field

DEFAULT = {
    "blank": {
        "period": "6.96 nm",
        "gamma": 0.40,
        "bilayers": 40,
        "cap": "Ru",
        "cap_thickness": "2.5 nm",
    },
    "absorber": {"materials": ["TaN"], "thicknesses": ["60 nm"], "sidewall_deg": 90.0},
    "pattern": {"pitch": "44 nm", "cd": "22 nm"},
    "layout": {
        "kind": "elbow",
        "cd": "20 nm",
        "arm": "140 nm",
        "tile": "256 nm",
        "gap": "30 nm",
        "pitch": "64 nm",
        "pixel": "2 nm",
    },
    "optics": {"na": 0.33, "demag": 4.0, "cra": "6 deg", "wavelength": "13.5 nm"},
    "source": {"shape": "disc", "sigma": 0.5, "sigma_in": 0.0, "n": 9},
    "solver": {"harmonics": 20, "nx": 256, "focus_range": "60 nm", "focus_steps": 13},
    "opc": {
        "enabled": True,
        "fragment": "20 nm",
        "max_bias": "6 nm",
        "min_width": "8 nm",
        "min_space": "8 nm",
        "grid": "0.25 nm",
        "gain": 0.6,
        "iterations": 12,
    },
    "ilt": {"enabled": False, "iterations": 120, "mu_tv": 0.02, "mu_bin": 0.02},
}
MODELS = ("rigorous", "hopkins", "kirchhoff")


def merged(cfg: dict | None) -> dict:
    out = copy.deepcopy(DEFAULT)
    for k, v in (cfg or {}).items():
        if isinstance(v, dict) and k in out:
            out[k].update(v)
        else:
            out[k] = v
    return out


def make_layout(c: dict) -> Layout:
    """2-D test pattern from the ``layout`` block (wafer scale)."""
    L = lambda k: float(to_si(c[k], "length"))  # noqa: E731
    kind = c["kind"]
    if kind == "elbow":
        return elbow(L("cd"), L("arm"), L("tile"))
    if kind == "line_end":
        return line_end(L("cd"), L("gap"), L("tile"))
    if kind == "tee":
        return tee(L("cd"), L("arm"), L("tile"))
    if kind == "isolated_line":
        return isolated_line(L("cd"), L("tile"))
    if kind == "contact_array":
        return contact_array(L("pitch"), L("cd"))
    if kind == "line_space":
        n = max(1, int(round(L("tile") / L("pitch"))))
        return line_space(L("pitch"), L("cd"), periods=n, height=n * L("pitch"))
    raise ValueError(f"unknown layout kind {kind!r}")


def build(cfg: dict | None = None) -> dict:
    """Objects of one configuration."""
    c = merged(cfg)
    b, a, o, s = c["blank"], c["absorber"], c["optics"], c["source"]
    blank = MaskBlank(
        float(to_si(b["period"], "length")),
        float(b["gamma"]),
        int(b["bilayers"]),
        b["cap"],
        float(to_si(b["cap_thickness"], "length")),
    )
    absorber = Absorber(
        tuple(a["materials"]), tuple(float(to_si(t, "length")) for t in a["thicknesses"])
    )
    proj = Projection(
        float(o["na"]),
        float(o["demag"]),
        float(to_si(o["wavelength"], "length")),
        float(to_si(o["cra"], "angle")),
    )
    source = Source(s["shape"], float(s["sigma"]), float(s.get("sigma_in", 0.0)), int(s["n"]))
    pitch = float(to_si(c["pattern"]["pitch"], "length"))
    cd = float(to_si(c["pattern"]["cd"], "length"))
    engine = MaskEngine(
        blank,
        absorber,
        pitch * proj.demag,
        cd * proj.demag,
        float(a.get("sidewall_deg", 90.0)),
        proj.wavelength,
        int(c["solver"]["harmonics"]),
    )
    r = c["opc"]
    R = lambda k: float(to_si(r[k], "length"))  # noqa: E731
    rules = opc_mod.Rules(
        R("fragment"),
        R("max_bias"),
        R("min_width"),
        R("min_space"),
        R("grid"),
        float(r["gain"]),
        int(r["iterations"]),
    )
    return {
        "cfg": c,
        "blank": blank,
        "absorber": absorber,
        "proj": proj,
        "source": source,
        "engine": engine,
        "pitch": pitch,
        "cd": cd,
        "layout": make_layout(c["layout"]),
        "rules": rules,
    }


def dense_threshold(
    rho: complex, cd: float, proj: Projection, source: Source, pixel: float = 1e-9
) -> float:
    """Dose-to-size threshold of the thin-mask model: the image level at the edge of
    a dense line/space pattern of half-pitch ``cd``."""
    n = int(round(2 * cd / pixel))
    cov = rasterize(line_space(2 * cd, cd), n, 4)
    I = Abbe2D(n, 4, 2 * cd / n, 2 * cd / 4, proj, source).image(1 + (rho - 1) * cov)[0]
    xc = (np.arange(n) + 0.5) * 2 * cd / n
    return float(np.interp(cd / 2, xc, I))


def line_space_study(B: dict, models=MODELS) -> dict:
    """Through-focus imaging of the line/space pattern with every mask model."""
    c, proj, source, eng = B["cfg"], B["proj"], B["source"], B["engine"]
    zr = float(to_si(c["solver"]["focus_range"], "length"))
    z = np.linspace(-zr, zr, int(c["solver"]["focus_steps"]))
    ls = eng.line_space
    centre = B["pitch"] / 2
    images, metrics, summaries, thresholds = {}, {}, {}, {}
    for model in models:
        img = image_1d(
            ls, proj, source, z, model, nx=int(c["solver"]["nx"]), harmonics=eng.harmonics
        )
        thr = threshold_to_size(img, B["cd"], centre, 0.0)
        mt = line_metrics(img, thr, centre, B["cd"])
        images[model], metrics[model], thresholds[model] = img, mt, thr
        summaries[model] = focus_summary(mt)
    return {
        "images": images,
        "metrics": metrics,
        "summaries": summaries,
        "thresholds": thresholds,
        "focus": z,
    }


def correction_study(B: dict, do_ilt: bool | None = None) -> dict:
    """Thin-mask image of the 2-D layout: uncorrected, edge OPC and (optionally) ILT."""
    c, proj, source, eng, lay = B["cfg"], B["proj"], B["source"], B["engine"], B["layout"]
    px = float(to_si(c["layout"]["pixel"], "length"))
    nx, ny = int(round(lay.width / px)), int(round(lay.height / px))
    optics = eng.optics(proj.cra, "TE")
    rho = optics.relative_absorber
    cd = float(to_si(c["layout"]["cd"], "length"))
    thr = dense_threshold(rho, cd, proj, source)
    im = Abbe2D(nx, ny, lay.width / nx, lay.height / ny, proj, source)
    target = rasterize(lay, nx, ny)
    stages = {"none": (target, im.image(1 + (rho - 1) * target))}
    frags = opc_mod.fragments(lay, B["rules"])
    out = {
        "imager": im,
        "target": target,
        "threshold": thr,
        "rho": rho,
        "optics": optics,
        "fragments": frags,
        "nx": nx,
        "ny": ny,
    }
    if c["opc"]["enabled"]:
        res = opc_mod.correct(lay, im, rho, thr, B["rules"])
        stages["opc"] = (res.coverage, res.image)
        out["opc"] = res
    if c["ilt"]["enabled"] if do_ilt is None else do_ilt:
        i = c["ilt"]
        opt = ilt_mod.ILTOptions(
            iterations=int(i["iterations"]), mu_tv=float(i["mu_tv"]), mu_bin=float(i["mu_bin"])
        )
        res = ilt_mod.optimize(target, [im], rho, thr, options=opt)
        stages["ilt"] = (res.binary, res.image)
        out["ilt"] = res
    rows = []
    for name, (_cov, img) in stages.items():
        e = opc_mod.edge_errors(img, frags, thr, im.dx, im.dy, B["rules"].search)
        rows.append(
            {
                "mask": name,
                "epe_rms_nm": float(np.sqrt(np.mean(e**2))) * 1e9,
                "epe_max_nm": float(np.abs(e).max()) * 1e9,
                "pattern_error": opc_mod.pattern_error(img, target, thr),
            }
        )
    out["stages"], out["table"] = stages, pd.DataFrame(rows)
    return out


def run(cfg: dict | None = None, out: Path | str | None = None, plots: bool = True) -> dict:
    B = build(cfg)
    c, proj, eng = B["cfg"], B["proj"], B["engine"]
    outp = Path(out) if out else None
    with Run(outp, "euv_mask", c, source=__file__) as rn:
        st = B["blank"].stack()
        R_cra = float(reflectance(st, proj.cra, proj.wavelength, "avg"))
        optics = eng.optics(proj.cra, "TE")
        rig = {
            p: eng.line_space.rigorous(proj.cra, p, eng.harmonics, proj.wavelength)
            for p in ("TE", "TM")
        }
        kir = eng.line_space.kirchhoff(proj.cra, "TE", eng.harmonics, proj.wavelength)
        ls = line_space_study(B)
        cor = correction_study(B)
        mf = mask_field(
            cor["target"],
            cor["optics"],
            cor["imager"].dx * proj.demag,
            cor["imager"].dy * proj.demag,
            proj.demag,
        )
        mf.validate()
        s = ls["summaries"]
        rn.metrics = {
            "blank_reflectance": R_cra,
            "absorber_reflectance": optics.reflectance_abs,
            "absorber_phase_deg": float(np.degrees(optics.phase_shift)),
            "order_imbalance_TE": float(
                (
                    rig["TE"].efficiency[rig["TE"].m == -1][0]
                    - rig["TE"].efficiency[rig["TE"].m == 1][0]
                )
                / (
                    rig["TE"].efficiency[rig["TE"].m == -1][0]
                    + rig["TE"].efficiency[rig["TE"].m == 1][0]
                )
            ),
            **{f"best_focus_nm_{m}": s[m]["best_focus"] * 1e9 for m in s},
            **{f"telecentricity_mrad_{m}": s[m]["telecentricity"] * 1e3 for m in s},
            **{f"shift_nm_{m}": s[m]["shift_at_best_focus"] * 1e9 for m in s},
            **{f"nils_{m}": s[m]["nils_max"] for m in s},
            **{f"epe_rms_nm_{r['mask']}": r["epe_rms_nm"] for _, r in cor["table"].iterrows()},
        }
        if outp:
            ms = np.arange(-3, 4)
            rows = [
                {
                    "order": int(m),
                    "rigorous_TE": rig["TE"].efficiency[rig["TE"].m == m][0],
                    "rigorous_TM": rig["TM"].efficiency[rig["TM"].m == m][0],
                    "kirchhoff": kir.efficiency[kir.m == m][0],
                }
                for m in ms
            ]
            pd.DataFrame(rows).to_csv(outp / "orders.csv", index=False)
            fr = []
            for m, mt in ls["metrics"].items():
                fr.append(
                    pd.DataFrame(
                        {
                            "model": m,
                            "focus_nm": mt["focus"] * 1e9,
                            "cd_nm": mt["cd"] * 1e9,
                            "shift_nm": mt["shift"] * 1e9,
                            "nils": mt["nils"],
                            "contrast": mt["contrast"],
                        }
                    )
                )
            pd.concat(fr).to_csv(outp / "focus.csv", index=False)
            pd.DataFrame([{"model": m, **v} for m, v in s.items()]).to_csv(
                outp / "summary.csv", index=False
            )
            cor["table"].to_csv(outp / "correction.csv", index=False)
            data = {
                "target_real": (mf.field.real, "1", "y,x"),
                "target_imag": (mf.field.imag, "1", "y,x"),
            }
            if "opc" in cor:
                f2 = mask_field(cor["opc"].coverage, cor["optics"], mf.dx, mf.dy, proj.demag).field
                data["opc_real"] = (f2.real, "1", "y,x")
                data["opc_imag"] = (f2.imag, "1", "y,x")
            save_h5(
                outp / "mask_field.h5",
                data,
                {
                    "frame": "mask",
                    "scale": proj.demag,
                    "dx_m": mf.dx,
                    "dy_m": mf.dy,
                    "wavelength_m": mf.wavelength,
                    "theta_rad": mf.theta,
                    "pol": mf.pol,
                    "fidelity": "reduced",
                    "model": "thin mask (Kirchhoff)",
                },
            )
            write_gds(B["layout"].scaled(proj.demag), outp / "layout.gds")
            rn.files += [
                "orders.csv",
                "focus.csv",
                "summary.csv",
                "correction.csv",
                "mask_field.h5",
                "layout.gds",
            ]
            if "opc" in cor:
                write_gds(opc_layout(B, cor["opc"]), outp / "layout_opc.gds")
                rn.files.append("layout_opc.gds")
            if plots:
                from . import plotting as P

                P.save(P.cross_section(eng.line_space), outp / "cross_section.png")
                P.save(P.orders_plot(rig, kir), outp / "orders.png")
                P.save(P.focus_plot(ls["images"], ls["metrics"], s, B["cd"]), outp / "focus.png")
                P.save(P.field_plot(mf), outp / "mask_field.png")
                P.save(P.diffraction_plot(*diffraction(mf)), outp / "diffraction.png")
                P.save(
                    P.correction_plot(
                        cor["target"], cor["stages"], cor["threshold"], B["layout"].width * 1e9
                    ),
                    outp / "correction.png",
                )
                rn.files += [
                    "cross_section.png",
                    "orders.png",
                    "focus.png",
                    "mask_field.png",
                    "diffraction.png",
                    "correction.png",
                ]
    return {
        "metrics": rn.metrics,
        "elapsed_s": rn.elapsed,
        "build": B,
        "line_space": ls,
        "correction": cor,
        "field": mf,
        "orders": {"rigorous": rig, "kirchhoff": kir},
    }


def opc_layout(B: dict, res) -> Layout:
    """The corrected mask as rectangles on the writing grid, at mask scale."""
    lay, grid = B["layout"], B["rules"].grid
    nx, ny = int(round(lay.width / grid)), int(round(lay.height / grid))
    cov = opc_mod.coverage(lay, res.fragments, res.bias, nx, ny)
    rects = coverage_to_rects(cov, lay.width / nx, lay.height / ny)
    out = Layout(lay.width, lay.height, tuple(rects), name=lay.name + "_opc")
    return out.scaled(B["proj"].demag)
