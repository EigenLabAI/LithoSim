"""Configuration -> one source run (single pulse, pulse train, collector export).

Configuration (YAML; numbers are SI, strings carry units)::

    target:   {droplet_radius: 13.5 um, heated_fraction: 0.3, radius: 150 um}
    laser:    {energy: 100 mJ, kind: gaussian, fwhm: 20 ns, t_peak: 40 ns,
               waist: 100 um, absorptivity: 0.8, offset: 0 um}
    plasma:   {c_eff: 30, gamma: 1.2, radiation: gray, emissivity: 0.003,
               tau_rad: 20 ns, tau_other: null, expansion: true}
    spectrum: {lam_min: 5 nm, lam_max: 40 nm, uta_fwhm: 1 nm, f_max: 0.6,
               t_opt_ev: 35, log_width: 0.35}
    angular:  {a: -0.3, b: 0}
    solver:   {rtol: 1e-8, t_end: 160 ns}
    train:    {rep_rate: 50 kHz, n_pulses: 4000, position_sigma: 5 um,
               energy_sigma: 0.02, timing_sigma: 2 ns, gain: 0.5, seed: 1}
    export:   {n_rays: 20000}

Outputs in ``out``: ``manifest.json``, ``pulse.h5`` (time series and spectrum),
``budget.csv``, ``train.csv``, ``dose.csv``, ``collector_input.h5`` and figures.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .angular import Angular
from .common.provenance import Run, save_h5
from .common.units import EUV_WAVELENGTH, EV_K, photon_energy, to_si
from .plasma import Laser, Plasma, solve_pulse
from .pulse import Pulse
from .spectrum import SpectralModel
from .target import Droplet
from .train import DoseControl, Jitter, ResponseTable, simulate_train

DEFAULT = {
    "target": {"droplet_radius": "13.5 um", "heated_fraction": 0.3, "radius": "150 um"},
    "laser": {
        "energy": "100 mJ",
        "kind": "gaussian",
        "fwhm": "20 ns",
        "t_peak": "40 ns",
        "rise": "3 ns",
        "waist": "100 um",
        "absorptivity": 0.8,
        "offset": "0 um",
    },
    "plasma": {
        "c_eff": 30.0,
        "gamma": 1.2,
        "radiation": "gray",
        "emissivity": 0.003,
        "tau_rad": "20 ns",
        "tau_other": None,
        "expansion": True,
    },
    "spectrum": {
        "lam_min": "5 nm",
        "lam_max": "40 nm",
        "uta_fwhm": "1 nm",
        "f_max": 0.6,
        "t_opt_ev": 35.0,
        "log_width": 0.35,
    },
    "angular": {"a": -0.3, "b": 0.0},
    "solver": {"rtol": 1e-8, "t_end": "160 ns"},
    "train": {
        "rep_rate": "50 kHz",
        "n_pulses": 4000,
        "position_sigma": "5 um",
        "energy_sigma": 0.02,
        "timing_sigma": "2 ns",
        "gain": 0.5,
        "seed": 1,
        "windows": [1, 3, 10, 30, 100, 300, 1000],
    },
    "export": {"n_rays": 20000},
}


def merged(cfg: dict | None) -> dict:
    out = {k: dict(v) for k, v in DEFAULT.items()}
    for k, v in (cfg or {}).items():
        if isinstance(v, dict):
            out.setdefault(k, {}).update(v)
        else:
            out[k] = v
    return out


def build(cfg: dict | None = None) -> dict:
    """Parse a (partial) config into model objects."""
    c = merged(cfg)
    tg, la, pl, sp, an, so = (
        c[k] for k in ("target", "laser", "plasma", "spectrum", "angular", "solver")
    )
    droplet = Droplet(radius=to_si(tg["droplet_radius"], "length"))
    pulse = Pulse(
        kind=la["kind"],
        fwhm=to_si(la["fwhm"], "time"),
        t_peak=to_si(la["t_peak"], "time"),
        rise=to_si(la.get("rise", "3 ns"), "time"),
    )
    laser = Laser(
        energy=to_si(la["energy"], "energy"),
        pulse=pulse,
        waist=to_si(la["waist"], "length"),
        absorptivity=float(la["absorptivity"]),
        offset=to_si(la["offset"], "length"),
    )
    tau_o = pl.get("tau_other")
    plasma = Plasma(
        target_radius=to_si(tg["radius"], "length"),
        heated_mass=float(tg["heated_fraction"]) * droplet.mass,
        c_eff=float(pl["c_eff"]),
        gamma=float(pl["gamma"]),
        radiation=pl["radiation"],
        emissivity=float(pl["emissivity"]),
        tau_rad=to_si(pl["tau_rad"], "time"),
        tau_other=math.inf if tau_o in (None, "inf") else to_si(tau_o, "time"),
        expansion=bool(pl["expansion"]),
    )
    spectral = SpectralModel(
        lam_min=to_si(sp["lam_min"], "length"),
        lam_max=to_si(sp["lam_max"], "length"),
        uta_fwhm=to_si(sp["uta_fwhm"], "length"),
        f_max=float(sp["f_max"]),
        t_opt_ev=float(sp["t_opt_ev"]),
        log_width=float(sp["log_width"]),
    )
    if "theta_deg" in an:
        angular = Angular("table", theta_deg=tuple(an["theta_deg"]), weight=tuple(an["weight"]))
    else:
        angular = Angular(a=float(an.get("a", 0)), b=float(an.get("b", 0)))
    tr = c["train"]
    return {
        "config": c,
        "droplet": droplet,
        "laser": laser,
        "plasma": plasma,
        "spectral": spectral,
        "angular": angular,
        "rtol": float(so["rtol"]),
        "t_end": to_si(so["t_end"], "time"),
        "rep_rate": to_si(tr["rep_rate"], "frequency"),
        "n_pulses": int(tr["n_pulses"]),
        "jitter": Jitter(
            position=to_si(tr["position_sigma"], "length"),
            energy=float(tr["energy_sigma"]),
            timing=to_si(tr["timing_sigma"], "time"),
        ),
        "control": DoseControl(gain=float(tr["gain"])),
        "seed": int(tr["seed"]),
        "windows": [int(w) for w in tr["windows"]],
        "n_rays": int(c["export"]["n_rays"]),
    }


def pulse_metrics(res, angular: Angular) -> dict:
    e = res.energy
    f2pi = angular.collector_fraction()
    return {
        "laser_energy_J": e["laser_nominal"],
        "absorbed_J": e["absorbed"],
        "absorption": e["absorbed"] / e["laser_nominal"] if e["laser_nominal"] else 0.0,
        "radiated_J": e["radiated"],
        "inband_J": e["inband"],
        "kinetic_J": e["kinetic"],
        "internal_final_J": e["internal_final"],
        "ce_4pi": res.ce,
        "ce_2pi_collector": res.ce * f2pi,
        "collector_hemisphere_fraction": f2pi,
        "spectral_efficiency": res.spectral_efficiency,
        "peak_temperature_eV": res.peak_temperature_ev,
        "final_radius_m": float(res.R[-1]),
        "final_velocity_m_s": float(res.v[-1]),
        "photons_inband": e["inband"] / photon_energy(EUV_WAVELENGTH),
        "energy_residual": res.residual,
        "energy_residual_quadrature": res.residual_quadrature,
        "work_vs_kinetic": res.work_vs_kinetic,
    }


def run(cfg: dict | None, out: Path | str | None, plots: bool = True, train: bool = True) -> dict:
    m = build(cfg)
    laser, plasma, spectral, angular = m["laser"], m["plasma"], m["spectral"], m["angular"]
    out = Path(out) if out else None
    with Run(out, "source", m["config"], seed=m["seed"], source=__file__) as rec:
        res = solve_pulse(laser, plasma, spectral, t_end=m["t_end"], rtol=m["rtol"])
        rec.metrics.update(pulse_metrics(res, angular))
        result = {"pulse": res, "metrics": rec.metrics}

        rng = np.random.default_rng(m["seed"])
        rays = angular.sample(m["n_rays"], rng)
        result["rays"] = rays

        if train and m["n_pulses"] > 0:
            j = m["jitter"]
            dmax = max(5 * j.position * 1.25, 1e-6)
            smax = max(0.3, 5 * j.energy + 0.05)
            table = ResponseTable(
                laser,
                plasma,
                spectral,
                scales=np.linspace(1 - smax, 1 + smax, 7),
                offsets=np.linspace(0, dmax, 6),
                rtol=min(m["rtol"] * 10, 1e-6),
            )
            open_loop = simulate_train(
                table,
                m["n_pulses"],
                m["rep_rate"],
                j,
                DoseControl(0.0),
                np.random.default_rng(m["seed"]),
            )
            trains = {"open loop": open_loop}
            if m["control"].gain:
                trains[f"dose control (g = {m['control'].gain:g})"] = simulate_train(
                    table,
                    m["n_pulses"],
                    m["rep_rate"],
                    j,
                    m["control"],
                    np.random.default_rng(m["seed"]),
                )
            result.update(table=table, trains=trains)
            rec.metrics.update(
                {
                    "rep_rate_Hz": m["rep_rate"],
                    "inband_power_W_4pi": float(np.mean(open_loop.inband) * m["rep_rate"]),
                    "inband_power_W_collector_hemisphere": float(
                        np.mean(open_loop.inband) * m["rep_rate"] * angular.collector_fraction()
                    ),
                    "pulse_energy_sigma_rel": float(
                        np.std(open_loop.inband) / np.mean(open_loop.inband)
                    ),
                    "table_max_residual": table.max_residual,
                    "table_clamped_pulses": int(sum(t.clamped for t in trains.values())),
                }
            )
            for name, tr in trains.items():
                key = "open" if name == "open loop" else "controlled"
                for w, e in zip(m["windows"], tr.dose_error(m["windows"]), strict=True):
                    rec.metrics[f"dose_error_{key}_N{w}"] = float(e)

        if out:
            _write(out, m, result, rec, plots)
    result["elapsed_s"] = rec.elapsed
    result["metrics"] = rec.metrics
    return result


def _write(out: Path, m: dict, result: dict, rec: Run, plots: bool) -> None:
    from . import plotting as pl

    res = result["pulse"]
    spectral, angular = m["spectral"], m["angular"]
    save_h5(
        out / "pulse.h5",
        {
            "t": (res.t, "s", "time"),
            "internal_energy": (res.U, "J", "time"),
            "radius": (res.R, "m", "time"),
            "velocity": (res.v, "m/s", "time"),
            "temperature": (res.T, "K", "time"),
            **{f"power_{k}": (v, "W", "time") for k, v in res.power.items()},
            "wavelength": (res.wavelength, "m", "wavelength"),
            "spectral_energy": (res.spectrum, "J/m", "wavelength"),
        },
        attrs={"frame": "source", "fidelity": "reduced", "energy": res.energy},
    )
    rec.files.append("pulse.h5")
    pd.DataFrame(
        [
            {"channel": k, "energy_J": v, "share": v / res.energy["laser_nominal"]}
            for k, v in pl.budget_parts(res).items()
        ]
    ).to_csv(out / "budget.csv", index=False)
    rec.files.append("budget.csv")

    if "trains" in result:
        frames = []
        for name, tr in result["trains"].items():
            frames.append(
                pd.DataFrame(
                    {
                        "mode": name,
                        "time_s": tr.time,
                        "command": tr.command,
                        "laser_energy_J": tr.laser_energy,
                        "offset_m": tr.offset,
                        "inband_J": tr.inband,
                    }
                )
            )
        pd.concat(frames).to_csv(out / "train.csv", index=False)
        dose = pd.DataFrame({"N": m["windows"]})
        for name, tr in result["trains"].items():
            dose[name] = tr.dose_error(m["windows"])
        dose.to_csv(out / "dose.csv", index=False)
        rec.files += ["train.csv", "dose.csv"]

    # collector export: time-averaged spectral power, angular table, sampled rays
    rep = m["rep_rate"]
    if "trains" in result:
        tr = result["trains"]["open loop"]
        spec = result["table"].spectrum(tr.scale, tr.offset).mean(axis=0)
    else:
        spec = res.spectrum
    th = np.linspace(0, np.pi, 181)
    rays = result["rays"]
    p_band = spectral.integrate(spec, band=True) * rep
    save_h5(
        out / "collector_input.h5",
        {
            "wavelength": (spectral.wavelength, "m", "wavelength"),
            "power": (rep * spec, "W/m", "wavelength"),
            "theta": (th, "rad", "polar angle from source +z"),
            "angular_weight": (angular(th), "1/sr", "theta"),
            "ray_direction": (rays, "1", "ray, xyz (source frame)"),
            "ray_power_inband": (np.full(len(rays), p_band / len(rays)), "W", "ray"),
        },
        attrs={
            "frame": "source",
            "contract": "SpectralSource",
            "emitted_into": "4 pi sr",
            "band_m": list(spectral.band),
            "rep_rate_Hz": rep,
        },
    )
    rec.files.append("collector_input.h5")

    if plots:
        pl.save(pl.pulse_timeseries(res), out / "pulse.png")
        pl.save(pl.budget_bar(res), out / "budget.png")
        pl.save(pl.spectrum_plot(res, spectral), out / "spectrum.png")
        pl.save(pl.angular_plot(angular, rays), out / "angular.png")
        i = int(np.argmax(res.T))
        pl.save(pl.scene3d(res, i, rays, m["droplet"].radius), out / "scene3d.png")
        files = ["pulse.png", "budget.png", "spectrum.png", "angular.png", "scene3d.png"]
        if "trains" in result:
            pl.save(
                pl.train_plot(result["trains"], m["windows"], result["table"].nominal_inband),
                out / "train.png",
            )
            files.append("train.png")
        rec.files += files


__all__ = ["DEFAULT", "build", "run", "pulse_metrics", "EV_K"]
