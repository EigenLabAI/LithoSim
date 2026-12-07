"""Every table and figure of the README.

    python experiments/lithosim_studies.py                  # all studies
    python experiments/lithosim_studies.py --only lot refresh

Tables go to ``results/`` (CSV) with the headline numbers in ``results/summary.json``;
figures go to ``docs/images/``. Every random sequence comes from a seed written in
the table next to its result.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lithosim import chain as ch
from lithosim import config as cf
from lithosim import plotting as P
from lithosim import validation
from lithosim.scanner import Scanner

ROOT = Path(__file__).resolve().parents[1]
RES, IMG = ROOT / "results", ROOT / "docs" / "images"
NM, PM = 1e-9, 1e-12
S = P.SERIES
SUMMARY: dict = {}

QUIET = {"couplings": {"stage": False, "dose_noise": False}}
SILICA = {"thermal": {"mirror": {"material": "fused silica"}}}
MACHINES = {
    "ULE at its zero crossing": {},
    "ULE, zero crossing 30 K low": {
        "thermal": {"mirror": {"material_overrides": {"t_zc": "265.15 K"}}}
    },
    "fused silica": SILICA,
}


def lot(cfg: dict, inputs: dict | None = None):
    sc = Scanner()
    st = sc.initialize(cf.merged(cfg))
    sc.advance(st, inputs or {})
    return st


def table(name: str, rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df.to_csv(RES / f"{name}.csv", index=False)
    return df


# ---------------------------------------------------------------------- ledger
def study_ledger():
    st = lot({"lot": {"wafers": 1}})
    Su = st.setup
    rows = [{"mask": "clear", **r} for r in Su.ledger_clear] + [
        {"mask": "patterned", **r} for r in Su.ledger_pattern
    ]
    table("ledger", rows)
    P.save(
        P.ledger_plot(Su.ledger_pattern, "Power arriving at each element (patterned mask)"),
        IMG / "ledger.png",
    )
    led = Su.ledger_clear
    T, src = Su.throughput, Su.source
    r0 = st.records[0]
    SUMMARY["ledger"] = {
        "laser_W": led[0]["in_W"],
        "inband_W": src.power["inband"],
        "wafer_clear_W": ch.wafer_power(led),
        "wafer_patterned_W": ch.wafer_power(Su.ledger_pattern),
        "wall_plug_to_wafer": ch.wafer_power(led) / led[0]["in_W"],
        "closure": ch.closure(led),
        "dose_J_m2": Su.dose_nominal,
        "scan_speed_m_s": r0["scan_speed_m_s"],
        "exposure_time_s": r0["exposure_time_s"],
        "pulses_per_site": r0["exposure_time_s"] * src.rep_rate,
        "wafers_per_hour": 3600 / (r0["t_end_s"] - r0["t_start_s"]),
        "irradiance_W_m2": T.irradiance,
    }
    # the source -> collector hand-over (5 % apart before the collector engine's 0.1.1)
    got = Su.collector.efficiency["inband_emitted_W"]
    table(
        "handover",
        [
            {"quantity": "in-band power sent by the source engine", "W": src.power["inband"]},
            {"quantity": "in-band power read by the collector engine", "W": got},
        ],
    )
    SUMMARY["handover"] = {
        "sent_W": src.power["inband"],
        "received_W": got,
        "difference": got / src.power["inband"] - 1,
    }


# ------------------------------------------------------------------- factorial
FACTORS = ["stage", "thermal", "dose_noise", "focus"]
FOCUS_OFFSET = 30 * NM


def study_factorial(seeds=(1, 2, 3)):
    """Are the error sources additive? Full 2^4 factorial on two machines."""
    rows = []
    for mname, mcfg in (("ULE at its zero crossing", {}), ("fused silica", SILICA)):
        for combo in itertools.product([0, 1], repeat=4):
            on = dict(zip(FACTORS, combo, strict=True))
            for seed in seeds:
                cfg = cf.merged(
                    {
                        "seed": seed,
                        "lot": {"wafers": 3},
                        "couplings": {k: bool(on[k]) for k in FACTORS[:3]},
                    },
                    mcfg,
                )
                st = lot(cfg, {"focus_offset": FOCUS_OFFSET * on["focus"]})
                r, b = st.records[-1], st.setup.baseline
                rows.append(
                    {
                        "machine": mname,
                        **on,
                        "seed": seed,
                        "cd_error_nm": (r["cd_m"] - b["cd"]) / NM,
                        "placement_nm": (r["placement_m"] - b["placement"]) / NM,
                        "epe_max_nm": r["epe_max_m"] / NM,
                    }
                )
    df = table("factorial_runs", rows)
    g = df.groupby(["machine", *FACTORS], as_index=False)[
        ["cd_error_nm", "placement_nm", "epe_max_nm"]
    ].mean()
    out = []
    for mname, d in g.groupby("machine"):
        d = d.set_index(FACTORS)
        single = {f: d.loc[tuple(int(f == k) for k in FACTORS), "cd_error_nm"] for f in FACTORS}
        for combo, r in d.iterrows():
            names = [f for f, v in zip(FACTORS, combo, strict=True) if v]
            add = sum(single[f] for f in names)
            out.append(
                {
                    "machine": mname,
                    "on": " + ".join(names) or "none",
                    "n_on": len(names),
                    "cd_error_nm": r["cd_error_nm"],
                    "sum_of_single_effects_nm": add,
                    "interaction_nm": r["cd_error_nm"] - add,
                    "placement_nm": r["placement_nm"],
                }
            )
    eff = table("factorial", out)
    plot_factorial(eff)
    SUMMARY["factorial"] = {}
    for mname, d in eff.groupby("machine"):
        full = d[d.n_on == 4].iloc[0]
        worst = d.loc[d.interaction_nm.abs().idxmax()]
        SUMMARY["factorial"][mname] = {
            "all_on_cd_error_nm": full.cd_error_nm,
            "sum_of_singles_nm": full.sum_of_single_effects_nm,
            "interaction_nm": full.interaction_nm,
            "largest_interaction_nm": worst.interaction_nm,
            "largest_interaction_at": worst.on,
            "all_on_placement_nm": full.placement_nm,
        }
    # seed scatter of the stage alone, for scale
    sd = (
        df[(df.stage == 1) & (df.thermal == 0) & (df.dose_noise == 0) & (df.focus == 0)]
        .groupby("machine")
        .cd_error_nm.std()
    )
    SUMMARY["factorial"]["seed_sd_stage_only_nm"] = float(sd.iloc[0])


def plot_factorial(eff: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=False)
    for ax, (mname, d) in zip(axes, eff.groupby("machine", sort=False), strict=True):
        d = d[d.n_on >= 1].sort_values(["n_on", "on"])
        y = np.arange(len(d))
        ax.barh(y - 0.2, d.cd_error_nm, 0.38, color=S[0], label="coupled run")
        ax.barh(
            y + 0.2, d.sum_of_single_effects_nm, 0.38, color=S[1], label="sum of single effects"
        )
        ax.set_yticks(y, d.on, fontsize=7)
        ax.invert_yaxis()
        ax.axvline(0, color="#999", lw=0.8)
        ax.set_xlabel("CD error [nm]")
        ax.set_title(mname, fontsize=10)
        ax.grid(axis="y", visible=False)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8, ncol=2, loc="lower center")
    fig.suptitle(
        "Error sources switched on one by one and together (third wafer, mean of 3 seeds)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    P.save(fig, IMG / "factorial.png")


# ------------------------------------------------------------------------- lot
def study_lot(wafers: int = 25):
    rows, runs = [], {}
    cases = {
        **{k: (v, "fixed") for k, v in MACHINES.items()},
        "fused silica, dose holds CD": (SILICA, "hold_cd"),
    }
    for name, (mcfg, control) in cases.items():
        st = lot(
            cf.merged(
                {"lot": {"wafers": wafers}, "dose": {"control": control}}, cf.merged(mcfg, QUIET)
            )
        )
        runs[name] = st
        for r in st.records:
            rows.append(
                {
                    "case": name,
                    "wafer": r["wafer"] + 1,
                    "t_end_s": r["t_end_s"],
                    "peak_rise_K": r["mirror_peak_rise_K"],
                    "wavefront_pm": r["wavefront_rms_m"] / PM,
                    "cd_error_nm": r["cd_error_m"] / NM,
                    "placement_nm": r["placement_m"] / NM,
                    "dose_correction": r["dose_correction"],
                    "iterations": r["iterations"],
                    "residual": r["residual"],
                    "flags": r["flags"],
                    "refreshed": r["optics_refreshed"],
                }
            )
    df = table("lot", rows)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for i, (name, d) in enumerate(df.groupby("case", sort=False)):
        kw = dict(color=S[i], lw=2, marker="o", ms=3, label=name)
        axes[0].semilogy(d.wafer, d.wavefront_pm, **kw)
        axes[1].plot(d.wafer, d.cd_error_nm, **kw)
        axes[2].plot(d.wafer, d.dose_correction, **kw)
    axes[0].set_ylabel("wavefront error after correction [pm rms]")
    axes[1].set_ylabel("CD error [nm]")
    axes[2].set_ylabel("dose correction")
    for ax in axes:
        ax.set_xlabel("wafer")
    axes[1].legend(frameon=False, fontsize=7)
    fig.suptitle("One heated mirror over a lot (stage and dose noise off)", fontsize=10)
    fig.tight_layout()
    P.save(fig, IMG / "lot.png")
    SUMMARY["lot"] = {}
    for name, d in df.groupby("case", sort=False):
        SUMMARY["lot"][name] = {
            "wavefront_last_pm": d.wavefront_pm.iloc[-1],
            "cd_error_last_nm": d.cd_error_nm.iloc[-1],
            "cd_error_worst_nm": d.cd_error_nm.abs().max(),
            "wafers_printed": int(d.cd_error_nm.notna().sum()),
            "cd_error_wafer_5_nm": d.cd_error_nm.iloc[4],
            "wavefront_wafer_5_pm": d.wavefront_pm.iloc[4],
            "peak_rise_last_K": d.peak_rise_K.iloc[-1],
            "dose_correction_last": d.dose_correction.iloc[-1],
            "mean_iterations": d.iterations.mean(),
            "max_iterations": int(d.iterations.max()),
            "not_converged": int(d["flags"].astype(str).str.contains("fixed_point").sum()),
            "refreshes": int(d.refreshed.sum()),
        }
    H = runs["ULE at its zero crossing"].setup.heating
    SUMMARY["lot"]["time_constants_s"] = [float(x) for x in H.time_constants(3)]


# --------------------------------------------------------------------- refresh
def study_refresh(wafers: int = 25):
    """Default machine (ULE at its zero crossing): the wavefront moves by picometres
    per wafer, which is where holding the optics between refreshes pays."""
    base = cf.merged({"lot": {"wafers": wafers}}, QUIET)
    rows, ref = [], None
    for tol in (0, 1, 2, 5, 10, 20, 50):
        t0 = time.perf_counter()
        st = lot(cf.merged({"thermal": {"refresh_tolerance": f"{tol} pm"}}, base))
        wall = time.perf_counter() - t0
        cd = np.array([r["cd_m"] for r in st.records])
        ref = cd if ref is None else ref
        rows.append(
            {
                "tolerance_pm": tol,
                "optics_refreshes": sum(r["optics_refreshed"] for r in st.records),
                "wafers": wafers,
                "max_cd_difference_nm": np.abs(cd - ref).max() / NM,
                "wall_s": wall,
            }
        )
    df = table("refresh", rows)
    SUMMARY["refresh"] = df.to_dict("records")


# ---------------------------------------------------------------- reproducible
def study_reproducibility(seeds: int = 8):
    a, b = lot({}), lot({})
    same = validation._records_differ(a.records, b.records)
    rows = []
    for seed in range(1, seeds + 1):
        st = lot({"seed": seed, "lot": {"wafers": 2}})
        for r in st.records:
            rows.append(
                {
                    "seed": seed,
                    "wafer": r["wafer"] + 1,
                    "cd_error_nm": r["cd_error_m"] / NM,
                    "placement_nm": r["placement_m"] / NM,
                    "ma_x_nm": r["ma_x_m"] / NM,
                    "msd_x_nm": r["msd_x_m"] / NM,
                    "focus_msd_nm": r["focus_msd_m"] / NM,
                    "dose_error": r["dose_error"],
                }
            )
    df = table("seeds", rows)
    n_p = a.records[0]["exposure_time_s"] * a.setup.source.rep_rate
    # the source's pulse-to-pulse dose controller against an open-loop source
    N = int(n_p)
    ctl = []
    for label, gain in (
        ("source dose control on (default)", 0.5),
        ("source dose control off", 0.0),
    ):
        src = ch.build_source(cf.merged({"source": {"train": {"gain": gain}}})["source"], 1)
        err, rho = [], []
        for k in range(40):
            _, e = src.pulses(N + 8, 1000 + k)
            err.append(e[:N].mean() - 1)
            rho.append(np.corrcoef(e[:-1], e[1:])[0, 1])
        ctl.append(
            {
                "source": label,
                "pulse_energy_sigma": src.energy_sigma,
                "pulses_in_window": N,
                "windows": 40,
                "dose_error_sd": np.std(err),
                "white_noise_estimate": src.energy_sigma / np.sqrt(N),
                "lag_1_correlation": np.mean(rho),
            }
        )
    table("dose_noise", ctl)
    SUMMARY["dose_noise"] = ctl
    SUMMARY["reproducibility"] = {
        "same_seed_max_difference": same,
        "sites": len(df),
        "cd_error_mean_nm": df.cd_error_nm.mean(),
        "cd_error_sd_nm": df.cd_error_nm.std(),
        "placement_sd_nm": df.placement_nm.std(),
        "placement_minus_ma_max_nm": (df.placement_nm - df.ma_x_nm).abs().max(),
        "msd_x_mean_nm": df.msd_x_nm.mean(),
        "dose_error_sd": df.dose_error.std(),
        "dose_error_expected_sd": a.setup.source.energy_sigma / np.sqrt(n_p),
        "pulses": n_p,
    }


# --------------------------------------------------------------------- runtime
def study_runtime():
    ch._CACHE.clear()  # time a cold start
    t0 = time.perf_counter()
    st = lot({"seed": 11})
    total = time.perf_counter() - t0
    rows = [{"phase": k, "seconds": v} for k, v in st.setup.timings.items()]
    rows += [{"phase": f"wafer {r['wafer'] + 1}", "seconds": r["wall_s"]} for r in st.records]
    rows.append({"phase": "total", "seconds": total})
    table("runtime", rows)
    SUMMARY["runtime"] = {
        "total_s": total,
        "setup_s": sum(st.setup.timings.values()),
        "per_wafer_s": float(np.mean([r["wall_s"] for r in st.records])),
    }


# ------------------------------------------------------------------ stochastic
def study_stochastic(trials: int = 24):
    rows = []
    for name, coup in (
        ("machine still and cold", {"stage": False, "thermal": False, "dose_noise": False}),
        ("all couplings on", {}),
    ):
        st = lot({"lot": {"wafers": 2}, "resist": {"stochastic": trials}, "couplings": coup})
        for r in st.records:
            rows.append(
                {
                    "case": name,
                    "wafer": r["wafer"] + 1,
                    "trials": trials,
                    "cd_deterministic_nm": r["cd_m"] / NM,
                    "cd_mean_nm": r["mc_cd_mean_m"] / NM,
                    "cd_sd_nm": r["mc_cd_sd_m"] / NM,
                    "ler_nm": r["mc_ler_mean_m"] / NM,
                    "lwr_nm": r["mc_lwr_mean_m"] / NM,
                    "placement_sd_nm": r["mc_placement_sd_m"] / NM,
                    "defect_trials": r["mc_defect_trials"],
                }
            )
    df = table("stochastic", rows)
    SUMMARY["stochastic"] = (
        df.groupby("case", sort=False)[
            ["cd_mean_nm", "cd_sd_nm", "ler_nm", "lwr_nm", "placement_sd_nm"]
        ]
        .mean()
        .to_dict("index")
    )


# --------------------------------------------------------------------- figures
def study_figures():
    """Figures of the default run and the validation table."""
    st = lot({})
    P.save(P.exposure_plot(st), IMG / "exposure.png")
    P.save(P.window_plot(st), IMG / "window.png")
    P.save(P.machine_plot(), IMG / "machine.png")
    hot = lot(cf.merged({"lot": {"wafers": 6}}, cf.merged(SILICA, QUIET)))
    P.save(P.wavefront_plot(hot), IMG / "wavefront.png")
    rows = validation.run()
    table("validation", rows)
    SUMMARY["validation"] = {"passed": sum(bool(r["pass"]) for r in rows), "total": len(rows)}


STUDIES = {
    "ledger": study_ledger,
    "lot": study_lot,
    "refresh": study_refresh,
    "reproducibility": study_reproducibility,
    "stochastic": study_stochastic,
    "runtime": study_runtime,
    "factorial": study_factorial,
    "figures": study_figures,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(STUDIES))
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)
    path = RES / "summary.json"
    if path.exists():
        SUMMARY.update(json.loads(path.read_text()))
    for name in args.only or STUDIES:
        t0 = time.perf_counter()
        STUDIES[name]()
        print(f"{name}: {time.perf_counter() - t0:.1f} s", flush=True)
        path.write_text(json.dumps(SUMMARY, indent=1, default=float))


if __name__ == "__main__":
    main()
