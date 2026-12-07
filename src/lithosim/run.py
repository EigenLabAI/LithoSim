"""Config-driven runs: ``lithosim run --config ... --out ...``.

Outputs in the run folder:

``manifest.json``   configuration, its hash, versions, the vendored components with
                    their hashes, summary metrics and flags
``wafers.csv``      one row per wafer (dose, speed, heat, wavefront, motion, CD, EPE)
``ledger.csv``      where the laser power goes (clear field and patterned field)
``scanner.h5``      images, exposure, resist map, wavefront, stage record of the last
                    wafer, with units and axes
``checkpoint.json`` state from which ``lithosim run --resume`` continues bit for bit
``scene.json``      the 3-D scene; ``viewer.html`` the same in a self-contained page
figures             ``*.png``
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import SCHEMA, engines, scene, viewer_export
from . import config as cf
from .engines.euv_stage.common.provenance import Run, _json, save_h5
from .scanner import Scanner, State


def wafer_table(state: State) -> pd.DataFrame:
    return pd.DataFrame(state.records)


def ledger_table(state: State) -> pd.DataFrame:
    S = state.setup
    a = pd.DataFrame(S.ledger_clear).assign(field="clear")
    b = pd.DataFrame(S.ledger_pattern).assign(field="patterned")
    return pd.concat([a, b], ignore_index=True)


def components_report() -> dict:
    ok = engines.intact()
    return {k: {**v, "intact": ok[k]} for k, v in engines.components().items()}


def datasets(state: State) -> dict:
    S, last, pat = state.setup, state.last, state.setup.patterning
    g = pat.grid
    d = {
        "wafer/x": (g.x(), "m", "x"),
        "wafer/y": (g.y(), "m", "y"),
        "image/cold": (S.baseline_image, "1", "y,x"),
        "image/focus": (pat.focus, "m", "focus"),
        "resist/cold_phi": (S.baseline_phi, "1", "y,x"),
        "source/wavelength": (S.source.spectral.wavelength, "m", "wavelength"),
        "source/spectral_power": (S.source.spectral.power, "W/m", "wavelength"),
        "mask/field_real": (np.real(pat.mask.field), "1", "y,x"),
        "mask/field_imag": (np.imag(pat.mask.field), "1", "y,x"),
    }
    if last:
        w = last["window"]
        d.update(
            {
                "image/stack": (last["stack"], "1", "focus,y,x"),
                "exposure/relative": (last["exposure"], "1", "y,x"),
                "resist/phi": (last["phi"], "1", "y,x"),
                "window/time": (w.time, "s", "sample"),
                "window/weight": (w.weight, "1", "sample"),
                "window/dx": (w.ex, "m", "sample"),
                "window/dy": (w.ey, "m", "sample"),
                "window/dz": (w.ez, "m", "sample"),
                "window/pulse_energy": (w.energy, "1", "sample"),
                "wavefront/noll": (np.array(sorted(last["zernike_all"])), "1", "term"),
                "wavefront/coefficient": (
                    np.array([last["zernike_all"][j] for j in sorted(last["zernike_all"])]),
                    "m",
                    "term",
                ),
            }
        )
        if last.get("pose") is not None:
            p = last["pose"]
            d.update(
                {
                    "stage/time": (p.time, "s", "t"),
                    "stage/wafer_ref": (p.wafer_ref, "m,rad", "t,dof"),
                    "stage/wafer_error": (p.wafer_error, "m,rad", "t,dof"),
                    "stage/mask_error": (p.mask_error, "m,rad", "t,dof"),
                    "stage/gate": (p.gate.astype(np.uint8), "1", "t"),
                }
            )
    return d


def write(out: Path, state: State, plots: bool = True) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    files = [
        "wafers.csv",
        "ledger.csv",
        "scanner.h5",
        "checkpoint.json",
        "scene.json",
        "viewer.html",
    ]
    wafer_table(state).to_csv(out / "wafers.csv", index=False)
    ledger_table(state).to_csv(out / "ledger.csv", index=False)
    save_h5(
        out / "scanner.h5",
        datasets(state),
        {
            "schema": SCHEMA,
            "config_hash": state.setup.hash,
            "frame": "wafer",
            "producer": "lithosim",
        },
    )
    (out / "checkpoint.json").write_text(json.dumps(Scanner().checkpoint(state), default=_json))
    sc = scene.build(state)
    (out / "scene.json").write_text(json.dumps(sc))
    viewer_export.write(out / "viewer.html", sc)
    if plots:
        from . import plotting as pl

        files += pl.run_figures(state, out)
    return files


def load_checkpoint(path: Path | str) -> dict:
    cp = json.loads(Path(path).read_text())
    cp["held_zernike"] = {int(k): float(v) for k, v in cp["held_zernike"].items()}
    return cp


def run(
    cfg: dict | None = None,
    out: Path | str | None = None,
    plots: bool = True,
    on_event=None,
    cancel=None,
    resume: Path | str | None = None,
) -> dict:
    sc = Scanner()
    out = Path(out) if out else None
    c = cf.merged(cfg)
    with Run(out, "lithosim", c, seed=int(c["seed"]), source=__file__) as rec:
        if resume:
            state = sc.restore(load_checkpoint(resume))
            # the lot may be longer than when the checkpoint was written
            state.setup.config["lot"]["wafers"] = int(c["lot"]["wafers"])
        else:
            state = sc.initialize(c, on_event, cancel)
        sc.advance(state, None, None, on_event=on_event, cancel=cancel)
        rec.metrics = {**sc.observe(state), "components": components_report(), "schema": SCHEMA}
        if out:
            rec.files = write(out, state, plots)
    return {"state": state, "metrics": rec.metrics, "elapsed_s": rec.elapsed}
