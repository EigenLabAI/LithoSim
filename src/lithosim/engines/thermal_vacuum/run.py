"""Config-driven runs: ``thermal-vacuum run --config ... --out ...``.

A config holds a ``mirror`` block (mirror heating), a ``vacuum`` block (chamber
network) or both. Numbers are SI; strings may carry units.

Mirror::

    mirror:
      radius: 100 mm
      thickness: 40 mm
      material: ULE                     # ULE, Zerodur, fused silica, Si, Cu, Al6061
      material_overrides: {t_zc: 22 degC}
      aperture: 90 mm                   # clear-aperture radius for the Zernike fit
      aoi: 0 deg
      surfaces: {top: {eps: 0.2}, bottom: {eps: 0.9}, side: {eps: 0.9, h: 0, t_inf: 22 degC}}
      t_sur: 22 degC
      t_ref: 22 degC
      harmonics: 12
      mesh: {ner: 24, nez: 6}
    load: {kind: dipole, power: 2 W, radius: 70 mm, pole_offset: 0.6, pole_radius: 0.3,
           angle: 0 deg}
    transient: {duration: 8 h, steps: 96, theta: 1.0, save_every: 4}

Vacuum::

    vacuum:
      species: [H2, H2O, N2]
      wavelength: 13.5 nm
      chambers:
        - {name: optics, volume: 2 m^3, temperature: 22 degC,
           loads: {H2: 0.05 Pa*m^3/s}, outgassing_area: 10 m^2,
           outgassing: {H2O: [1e-6 Pa*m/s, 1.0]}}
      pumps: {optics: {H2: 2 m^3/s, H2O: 3 m^3/s, N2: 2.5 m^3/s}}
      links: [{a: source, b: optics, kind: aperture, area: 20 cm^2}]
      path: [{chamber: optics, length: 3 m}]
      duration: 24 h
      initial: {H2: 1e-3 Pa}

Outputs: ``manifest.json``, ``thermal.h5`` / ``vacuum.h5`` with units and axes, CSV
tables and figures.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from .common.provenance import Run, save_h5
from .common.units import to_si
from .footprints import footprint
from .materials import solid
from .mirror import Mirror, Surface
from .vacuum import Aperture, Chamber, Fixed, Network, Tube, transmission
from .zernike import NAMES

DEFAULT_MIRROR = {
    "mirror": {
        "radius": "100 mm",
        "thickness": "40 mm",
        "material": "ULE",
        "aperture": "90 mm",
        "aoi": "0 deg",
        "surfaces": {"top": {"eps": 0.2}, "bottom": {"eps": 0.9}, "side": {"eps": 0.9}},
        "t_sur": "22 degC",
        "t_ref": "22 degC",
        "harmonics": 12,
        "mesh": {"ner": 24, "nez": 6},
    },
    "load": {
        "kind": "dipole",
        "power": "2 W",
        "radius": "70 mm",
        "pole_offset": 0.6,
        "pole_radius": 0.3,
        "angle": "0 deg",
    },
    "transient": {"duration": "8 h", "steps": 96, "theta": 1.0, "save_every": 4},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def build_mirror(cfg: dict) -> Mirror:
    c = cfg["mirror"]
    over = {
        k: to_si(v, "temperature") if k == "t_zc" else float(v)
        for k, v in (c.get("material_overrides") or {}).items()
    }
    surf = {}
    for name in ("top", "bottom", "side"):
        s = (c.get("surfaces") or {}).get(name, {})
        surf[name] = Surface(
            eps=float(s.get("eps", 0.0)),
            h=to_si(s.get("h", 0.0), "heat_transfer_coefficient"),
            t_inf=to_si(s.get("t_inf", c.get("t_ref", "22 degC")), "temperature"),
        )
    mesh = c.get("mesh", {})
    return Mirror(
        radius=to_si(c["radius"], "length"),
        thickness=to_si(c["thickness"], "length"),
        material=solid(c.get("material", "ULE"), **over),
        aperture=to_si(c["aperture"], "length"),
        aoi_deg=float(np.rad2deg(to_si(c.get("aoi", 0.0), "angle"))),
        top=surf["top"],
        bottom=surf["bottom"],
        side=surf["side"],
        t_sur=to_si(c.get("t_sur", "22 degC"), "temperature"),
        t_ref=to_si(c.get("t_ref", "22 degC"), "temperature"),
        harmonics=int(c.get("harmonics", 12)),
        ner=int(mesh.get("ner", 24)),
        nez=int(mesh.get("nez", 6)),
        r_bias=float(mesh.get("r_bias", 1.0)),
    )


def build_load(cfg: dict, mirror: Mirror):
    ld = cfg["load"]
    kw = {
        k: float(ld[k]) for k in ("inner", "outer", "pole_offset", "pole_radius", "edge") if k in ld
    }
    if "angle" in ld:
        kw["angle"] = to_si(ld["angle"], "angle")
    return footprint(
        ld.get("kind", "disc"),
        to_si(ld["power"], "power"),
        to_si(ld["radius"], "length"),
        mirror.radius,
        **kw,
    )


def build_network(vc: dict) -> Network:
    net = Network(list(vc["species"]))
    for ch in vc["chambers"]:
        out = {
            s: (to_si(v[0], "outgassing_rate"), float(v[1]))
            for s, v in (ch.get("outgassing") or {}).items()
        }
        net.add(
            Chamber(
                ch["name"],
                to_si(ch["volume"], "volume"),
                to_si(ch.get("temperature", "22 degC"), "temperature"),
                loads={s: to_si(v, "throughput") for s, v in (ch.get("loads") or {}).items()},
                outgassing_area=to_si(ch.get("outgassing_area", 0.0), "area"),
                outgassing=out,
            )
        )
    for name, sp_ in (vc.get("pumps") or {}).items():
        net.pump(
            name,
            {s: to_si(v, "pumping_speed") for s, v in sp_.items()}
            if isinstance(sp_, dict)
            else to_si(sp_, "pumping_speed"),
        )
    for lk in vc.get("links") or []:
        kind = lk.get("kind", "aperture")
        if kind == "aperture":
            el = Aperture(to_si(lk["area"], "area"))
        elif kind == "tube":
            el = Tube(
                to_si(lk["diameter"], "length"),
                to_si(lk["length"], "length"),
                lk.get("model", "molecular"),
            )
        else:
            el = Fixed(to_si(lk["conductance"], "pumping_speed"))
        net.link(lk["a"], lk["b"], el)
    return net


def run_mirror(cfg: dict, out: Path | None, run: Run, plots: bool) -> dict:
    mir = build_mirror(cfg)
    q = build_load(cfg, mir)
    tr = cfg.get("transient") or {}
    states = mir.transient(
        q,
        to_si(tr.get("duration", "8 h"), "time"),
        int(tr.get("steps", 96)),
        theta=float(tr.get("theta", 1.0)),
        save_every=int(tr.get("save_every", 4)),
    )
    steady = mir.steady(q)
    rows = []
    for st in states + [steady]:
        sd = mir.deform(st).surface()
        rows.append(
            {
                "time_h": st.time / 3600,
                "mean_rise_K": st.mean - mir.t_ref,
                "peak_rise_K": st.peak_rise(),
                "opd_rms_nm": sd.rms() * 1e9,
                "defocus_nm": sd.zernike[4] * 1e9,
                "astig0_nm": sd.zernike[6] * 1e9,
                "astig45_nm": sd.zernike[5] * 1e9,
                "spherical_nm": sd.zernike[11] * 1e9,
            }
        )
    hist = pd.DataFrame(rows)
    sd = mir.deform(steady).surface()
    zt = pd.DataFrame(
        [
            {"noll": j, "name": NAMES.get(j, ""), "coefficient_nm": c * 1e9}
            for j, c in sd.zernike.items()
        ]
    )
    metrics = {
        "absorbed_W": steady.balance["absorbed_W"],
        "steady_mean_rise_K": steady.mean - mir.t_ref,
        "steady_peak_rise_K": steady.peak_rise(),
        "steady_opd_rms_nm": sd.rms() * 1e9,
        "energy_residual_transient": abs(
            states[-1].balance["absorbed_J"]
            - states[-1].balance["lost_J"]
            - states[-1].balance["stored_J"]
        )
        / max(states[-1].balance["absorbed_J"], 1e-300),
        "steady_heat_balance": abs(steady.balance["absorbed_W"] - steady.balance["lost_W"])
        / steady.balance["absorbed_W"],
    }
    if out:
        hist.to_csv(out / "mirror_history.csv", index=False)
        zt.to_csv(out / "zernike_steady.csv", index=False)
        r = np.linspace(0, mir.radius, 101)
        th = np.linspace(0, 2 * np.pi, 180, endpoint=False)
        save_h5(
            out / "thermal.h5",
            {
                "surface_temperature": (steady.on_top(r, th), "K", "theta,r"),
                "section_temperature": (steady.section(0.0), "K", "z,r"),
                "opd": (sd.opd, "m", "theta,r"),
                "r": (r, "m", "r"),
                "theta": (th, "rad", "theta"),
                "r_section": (mir.mesh.r, "m", "r"),
                "z_section": (mir.mesh.z, "m", "z"),
                "opd_r": (sd.r, "m", "r"),
                "opd_theta": (sd.theta, "rad", "theta"),
            },
            attrs={"config": cfg},
        )
        run.files += ["mirror_history.csv", "zernike_steady.csv", "thermal.h5"]
        if plots:
            from .plotting import mirror_figure, mirror_history_figure

            mirror_figure(mir, steady, sd, out / "mirror.png")
            mirror_history_figure(hist, out / "mirror_history.png")
            run.files += ["mirror.png", "mirror_history.png"]
    return metrics


def run_vacuum(vc: dict, out: Path | None, run: Run, plots: bool) -> dict:
    net = build_network(vc)
    dur = to_si(vc.get("duration", "24 h"), "time")
    ns, nc = len(net.species), len(net.chambers)
    p0 = np.zeros((ns, nc))
    for s, v in (vc.get("initial") or {}).items():
        p0[net.species.index(s), :] = to_si(v, "pressure")
    t = np.unique(np.concatenate([[0.0], np.geomspace(1.0, dur, 120)]))
    res = net.transient(dur, p0, t_eval=t)
    wl = to_si(vc.get("wavelength", "13.5 nm"), "length")
    path = vc.get("path") or []
    taus = []
    for k in range(len(t)):
        segs = []
        for seg in path:
            i = net._idx(seg["chamber"])
            segs.append(
                (
                    {s: res["p"][j, i, k] for j, s in enumerate(net.species)},
                    net.chambers[i].temperature,
                    to_si(seg["length"], "length"),
                )
            )
        taus.append(transmission(segs, wl) if segs else 1.0)
    rows = []
    for k, tt in enumerate(t):
        row = {"time_s": tt, "transmission": taus[k]}
        for i, ch in enumerate(net.chambers):
            for j, s in enumerate(net.species):
                row[f"{ch.name}:{s}_Pa"] = res["p"][j, i, k]
        rows.append(row)
    df = pd.DataFrame(rows)
    reg = pd.DataFrame(net.regimes(res["p"][:, :, -1]))
    metrics = {
        "final_transmission": taus[-1],
        "final_total_pressure_Pa": {
            ch.name: float(res["p"][:, i, -1].sum()) for i, ch in enumerate(net.chambers)
        },
    }
    if out:
        df.to_csv(out / "pressures.csv", index=False)
        reg.to_csv(out / "regimes.csv", index=False)
        save_h5(
            out / "vacuum.h5",
            {
                "t": (t, "s", "t"),
                "p": (res["p"], "Pa", "species,chamber,t"),
                "transmission": (np.array(taus), "1", "t"),
            },
            attrs={"config": vc},
        )
        run.files += ["pressures.csv", "regimes.csv", "vacuum.h5"]
        if plots:
            from .plotting import vacuum_figure

            vacuum_figure(net, t, res["p"], np.array(taus), out / "vacuum.png")
            run.files.append("vacuum.png")
    return metrics


def run(cfg: dict | None, out: str | Path | None = "runs/demo", plots: bool = True) -> dict:
    cfg = cfg or {}
    if "mirror" not in cfg and "vacuum" not in cfg:
        cfg = DEFAULT_MIRROR
    elif "mirror" in cfg:
        cfg = _merge(DEFAULT_MIRROR, cfg)
    out = Path(out) if out else None
    with Run(out, "thermal_vacuum", cfg, source=__file__) as r:
        if "mirror" in cfg:
            r.metrics["mirror"] = run_mirror(cfg, out, r, plots)
        if "vacuum" in cfg:
            r.metrics["vacuum"] = run_vacuum(cfg["vacuum"], out, r, plots)
    return {"metrics": r.metrics, "elapsed_s": r.elapsed}
