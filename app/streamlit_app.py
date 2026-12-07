"""LithoSim: a coupled EUV scanner model with a 3-D viewer.

    streamlit run app/streamlit_app.py

The sidebar sets the machine and the lot; the page shows where the light goes, what
each wafer prints and why, and the machine in three dimensions with the simulated
state on it.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from lithosim import __version__, scene, validation, viewer_export
from lithosim import config as cf
from lithosim import plotting as pl
from lithosim.run import components_report, ledger_table, wafer_table
from lithosim.scanner import Scanner

ROOT = Path(__file__).resolve().parents[1]
RESULTS, IMAGES = ROOT / "results", ROOT / "docs" / "images"
NM, PM = 1e-9, 1e-12

st.set_page_config(page_title="LithoSim", layout="wide")

PATTERNS = {
    "16 nm lines, 32 nm pitch": {"kind": "line_space", "pitch": "32 nm", "cd": "16 nm"},
    "20 nm lines, 40 nm pitch": {"kind": "line_space", "pitch": "40 nm", "cd": "20 nm"},
    "24 nm contacts, 48 nm pitch": {
        "kind": "contacts",
        "pitch": "48 nm",
        "cd": "24 nm",
        "n_pitches": 2,
    },
}
MIRRORS = {
    "ULE at its zero crossing": {},
    "ULE, zero crossing 30 K low": {"material_overrides": {"t_zc": "265.15 K"}},
    "fused silica": {"material": "fused silica"},
}


def fig_show(fig) -> None:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    pl.plt.close(fig)
    st.image(buf.getvalue())


def summary() -> dict:
    p = RESULTS / "summary.json"
    return json.loads(p.read_text()) if p.exists() else {}


# ---------------------------------------------------------------- model inputs
def sidebar() -> tuple[dict, float]:
    sb = st.sidebar
    sb.title("LithoSim")
    sb.caption(f"version {__version__} · seven engines, one machine")
    pattern = sb.selectbox("Pattern", list(PATTERNS), key="pattern")
    contacts = PATTERNS[pattern]["kind"] == "contacts"
    shapes = ["annular", "quadrupole", "disc"] if contacts else ["dipole_x", "annular", "disc"]
    shape = sb.selectbox("Illumination", shapes, key="shape")
    na = sb.slider("Numerical aperture", 0.25, 0.55, 0.33, 0.01, key="na")
    sb.subheader("Lot")
    wafers = sb.slider("Wafers", 1, 8, 3, 1, key="wafers")
    mirror = sb.selectbox("Projection mirror 1 substrate", list(MIRRORS), key="mirror")
    control = sb.selectbox(
        "Dose control",
        ["fixed", "hold_cd"],
        key="control",
        format_func={"fixed": "fixed dose", "hold_cd": "hold the CD (fixed-point iteration)"}.get,
    )
    sb.subheader("Couplings")
    stage = sb.checkbox("Stage motion blurs the image", True, key="c_stage")
    thermal = sb.checkbox("Absorbed light heats the mirror", True, key="c_thermal")
    noise = sb.checkbox("Pulse energy noise reaches the dose", True, key="c_noise")
    focus = sb.slider("Focus offset [nm]", -60, 60, 0, 5, key="focus")
    sb.subheader("Statistics")
    trials = sb.slider("Stochastic resist trials per wafer", 0, 16, 0, 2, key="trials")
    seed = sb.number_input("Seed", 0, 10_000, 1, 1, key="seed")
    il = {"shape": shape, "sigma": 0.7 if shape in ("dipole_x", "quadrupole") else 0.8}
    if shape == "annular":
        il["sigma_in"] = 0.4
    cfg = {
        "seed": int(seed),
        "pattern": PATTERNS[pattern],
        "illumination": il,
        "optics": {"na": float(na)},
        "lot": {"wafers": int(wafers)},
        "thermal": {"mirror": MIRRORS[mirror]},
        "dose": {"control": control},
        "resist": {"stochastic": int(trials)},
        "couplings": {"stage": stage, "thermal": thermal, "dose_noise": noise},
    }
    return cfg, focus * NM


@st.cache_resource(show_spinner="Running the machine…", max_entries=6)
def solve(cfg_json: str, focus: float):
    sc = Scanner()
    state = sc.initialize(cf.merged(json.loads(cfg_json)))
    sc.advance(state, {"focus_offset": focus})
    return state, sc.observe(state), scene.build(state)


cfg, focus = sidebar()
try:
    state, obs, sc_dict = solve(json.dumps(cfg, sort_keys=True), focus)
except ValueError as e:
    st.error(f"This machine is outside what the model covers: {e}")
    st.stop()
S, rec = state.setup, state.records
wt = wafer_table(state)

st.title("LithoSim")
st.markdown(
    "**Pipeline.** laser pulse → tin plasma → collector → illuminator → reticle → "
    "projection optics → moving wafer → resist. Seven independently built engines, "
    "advanced together wafer by wafer."
)
for w in S.warnings:
    st.warning(w)
for f in sorted(set(state.flags)):
    st.warning(f"Flag raised during the run: `{f}`")

tabs = st.tabs(
    [
        "Overview",
        "Energy",
        "Lot",
        "Exposure",
        "Stage window",
        "Mirror heating",
        "3-D view",
        "Validation",
        "Studies",
        "Theory",
    ]
)

with tabs[0]:
    st.subheader("This run")
    c = st.columns(4)
    c[0].metric("Printed CD, last wafer", f"{rec[-1]['cd_m'] / NM:.3f} nm")
    c[1].metric("Worst CD error in the lot", f"{obs['cd_worst_error_m'] / NM:.3f} nm")
    c[2].metric("Worst placement error", f"{obs['placement_worst_m'] / NM:.3f} nm")
    c[3].metric("Defects", f"{obs['defects']}")
    c = st.columns(4)
    c[0].metric("Dose to size", f"{obs['dose_to_size_J_m2'] / 10:.1f} mJ/cm²")
    c[1].metric("Scan speed", f"{rec[-1]['scan_speed_m_s'] * 1e3:.1f} mm/s")
    c[2].metric("Exposure time of a point", f"{rec[-1]['exposure_time_s'] * 1e3:.1f} ms")
    c[3].metric("Throughput", f"{3600 / (rec[-1]['t_end_s'] - rec[-1]['t_start_s']):.1f} wafers/h")
    c = st.columns(4)
    c[0].metric("In-band power at the wafer", f"{obs['power_wafer_pattern_W'] * 1e3:.0f} mW")
    c[1].metric("Mirror temperature rise", f"{obs['mirror_rise_last_K']:.2f} K")
    c[2].metric("Wavefront error, last wafer", f"{obs['wavefront_rms_last_m'] / PM:.1f} pm rms")
    c[3].metric("Optics recomputed", f"{obs['optics_refreshes']} times")
    st.caption(
        f"Configuration hash `{obs['config_hash']}` · seed {cfg['seed']} · the same "
        "configuration and seed reproduce these numbers exactly, with or without the viewer."
    )
    st.subheader("Engines")
    eng = pd.DataFrame(components_report()).T.reset_index(drop=True)
    st.dataframe(eng, hide_index=True, key="engines_table")
    st.caption(
        "Each engine is a copy of an independent project; the hash shows the copy is unchanged."
    )

with tabs[1]:
    st.subheader("Where the light goes")
    c = st.columns(4)
    c[0].metric("Laser power", f"{obs['laser_power_W']:.0f} W")
    c[1].metric("In-band EUV emitted", f"{obs['inband_emitted_W']:.0f} W")
    c[2].metric("In-band at intermediate focus", f"{obs['power_if_W']:.1f} W")
    c[3].metric("Laser to wafer (clear field)", f"{obs['wall_plug_to_wafer'] * 1e6:.0f} ppm")
    fig_show(pl.ledger_plot(S.ledger_pattern, "Power arriving at each element (patterned mask)"))
    st.dataframe(ledger_table(state), hide_index=True, key="ledger_table")
    st.caption(
        "Every watt is listed as lost somewhere or delivered "
        f"(closure {obs['ledger_closure']:.1e}). "
        "Mirror counts and the spectral-filter, pellicle and field losses are assumed values, "
        "marked illustrative."
    )

with tabs[2]:
    st.subheader("Wafer by wafer")
    fig_show(pl.lot_plot(rec, S.baseline["cd"]))
    show = wt.copy()
    st.dataframe(show, hide_index=True, key="wafer_table")
    st.download_button("Download wafers.csv", wt.to_csv(index=False), "wafers.csv", key="dl_wafers")
    if cfg["dose"]["control"] == "hold_cd":
        st.caption(
            "With the CD held, each wafer is a fixed point: dose → scan speed → time the "
            "light is on → heat → aberration → CD → dose. `iterations` and `residual` show "
            "how it converged."
        )

with tabs[3]:
    st.subheader("What the last wafer printed")
    fig_show(pl.exposure_plot(state))
    st.caption(
        "Left: the aerial image of the cold, still machine. Middle: the exposure the resist "
        "received, integrated over the scan with the image motion, focus error and pulse "
        "energy of every stage sample. Right: the developed resist."
    )
    if "mc_cd_sd_m" in rec[-1] and rec[-1].get("mc_trials"):
        c = st.columns(4)
        c[0].metric("Stochastic CD, mean", f"{rec[-1]['mc_cd_mean_m'] / NM:.2f} nm")
        c[1].metric("Stochastic CD, σ between trials", f"{rec[-1]['mc_cd_sd_m'] / NM:.2f} nm")
        if np.isfinite(rec[-1].get("mc_ler_mean_m", np.nan)):
            c[2].metric("Line-edge roughness (3σ)", f"{rec[-1]['mc_ler_mean_m'] / NM:.2f} nm")
        c[3].metric("Trials with a defect", f"{rec[-1]['mc_defect_trials']}/{rec[-1]['mc_trials']}")

with tabs[4]:
    st.subheader("The exposure window of one point on the wafer")
    if cfg["couplings"]["stage"]:
        c = st.columns(4)
        c[0].metric("Moving average, scan direction x", f"{rec[-1]['ma_x_m'] / NM:.3f} nm")
        c[1].metric("Moving standard deviation x", f"{rec[-1]['msd_x_m'] / NM:.3f} nm")
        c[2].metric("Focus moving std. dev.", f"{rec[-1]['focus_msd_m'] / NM:.2f} nm")
        c[3].metric("Dose error", f"{rec[-1]['dose_error'] * 100:+.3f} %")
        fig_show(pl.window_plot(state))
        st.caption(
            "The moving average displaces the pattern (overlay); the moving standard "
            "deviation blurs it (contrast, hence CD)."
        )
    else:
        st.info("The stage coupling is off: the image stands still during the exposure.")

with tabs[5]:
    st.subheader("Heating of projection mirror 1")
    if cfg["couplings"]["thermal"] and state.last.get("zernike"):
        c = st.columns(4)
        c[0].metric("Absorbed power while exposing", f"{rec[-1]['absorbed_W']:.3f} W")
        c[1].metric("Light on (duty)", f"{rec[-1]['duty'] * 100:.0f} %")
        c[2].metric("Peak temperature rise", f"{rec[-1]['mirror_peak_rise_K']:.2f} K")
        tau = S.heating.time_constants(1)[0]
        c[3].metric("Slowest time constant", f"{tau / 60:.0f} min")
        fig_show(pl.wavefront_plot(state))
        st.caption("Assumptions: " + "; ".join(obs["assumptions"]) + ".")
    else:
        st.info("The thermal coupling is off: the optics stay at their reference shape.")

with tabs[6]:
    st.subheader("The machine")
    st.caption(
        "Drag to orbit, scroll to zoom, click a part for what was simulated there. "
        "The frame, vessels, cabinets and handler are decorative; tick Colour by fidelity to see "
        "what is simulated, interpolated, schematic or decorative."
    )
    components.html(viewer_export.standalone(sc_dict), height=760, scrolling=False)
    st.download_button(
        "Download this view as one HTML file",
        viewer_export.standalone(sc_dict),
        "lithosim_viewer.html",
        "text/html",
        key="dl_viewer",
    )

with tabs[7]:
    st.subheader("Validation")
    path = RESULTS / "validation.csv"
    if st.button("Run the frame and exposure checks now", key="run_val"):
        st.session_state["val"] = pd.DataFrame(validation.run(["components", "frames", "exposure"]))
    df = st.session_state.get("val")
    if df is None and path.exists():
        df = pd.read_csv(path)
    if df is not None:
        ok = int(df["pass"].sum())
        c = st.columns(4)
        c[0].metric("Checks passed", f"{ok}/{len(df)}")
        c[1].metric("Failed", f"{len(df) - ok}")
        st.dataframe(
            df[["check", "value", "kind", "limit", "pass"]], hide_index=True, key="val_table"
        )
    else:
        st.info("Run `make studies` or press the button.")
    st.caption(
        "Verified: the hand-overs between engines, conservation, exact limits and "
        "reproducibility. Not validated: there is no measured scanner behind these numbers."
    )

with tabs[8]:
    st.subheader("Studies (from `make studies`)")
    figs = [
        ("ledger.png", "Energy ledger from the laser to the wafer"),
        (
            "factorial.png",
            "Are the error sources additive? Coupled run against the sum of single effects",
        ),
        (
            "lot.png",
            "One heated mirror over a lot of 25 wafers, three substrates, and dose feedback",
        ),
        ("exposure.png", "Aerial image, integrated exposure and printed resist"),
        ("window.png", "Image motion and pulse energy over one exposure window"),
        ("wavefront.png", "Mirror temperature and the wavefront error it causes (fused silica)"),
        ("machine.png", "Schematic beam path used by the 3-D viewer"),
    ]
    for f_, cap in figs:
        if (IMAGES / f_).exists():
            st.image(str(IMAGES / f_), caption=cap)
    csvs = sorted(RESULTS.glob("*.csv"))
    if csvs:
        pick = st.selectbox("Result table", [c.name for c in csvs], key="csv_pick")
        tbl = pd.read_csv(RESULTS / pick)
        st.dataframe(tbl, hide_index=True, key="csv_table")
        st.download_button(f"Download {pick}", tbl.to_csv(index=False), pick, key="dl_csv")

with tabs[9]:
    st.markdown((ROOT / "app" / "theory.md").read_text())
