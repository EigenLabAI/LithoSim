"""The 3-D scene of a run: what the viewer draws, as plain data.

The viewer is replaceable: it only reads this dictionary (``schema``
``lithosim-scene/1``). Positions are in the ``machine`` frame in metres; the scene
carries the machine -> viewer matrix, so no renderer has to know the conventions.

Every object states its ``fidelity``:

``simulated``     geometry or state computed by an engine (collector surface and rays,
                  stage motion, mirror temperature, images);
``interpolated``  simulated values resampled for display (stage poses between the
                  stored samples, maps on a display grid);
``schematic``     placed to be optically consistent (law of reflection along the chief
                  ray) but not an optical design (fold mirrors, beam path);
``decorative``    there to make the machine readable (housings, frames).

Nanometre features are never drawn at machine scale. They are in ``maps``: small
arrays with their own extent and unit, shown as linked local views with scale bars.
"""

from __future__ import annotations

import base64

import numpy as np

from . import SCHEMA
from . import chain as ch
from .frames import Layout, basis

FIDELITY = {
    "simulated": "computed by an engine",
    "interpolated": "simulated values resampled for display",
    "schematic": "optically consistent placement, not an optical design",
    "decorative": "shown for orientation only",
}
COLORS = {
    "simulated": "#2f6fde",
    "interpolated": "#27a39b",
    "schematic": "#c98a1b",
    "decorative": "#8a8f98",
}


def _v(a) -> list:
    return [round(float(x), 6) for x in np.asarray(a, float).ravel()]


def _map(a, extent, unit, title, fidelity, cmap="viridis", symmetric=False, note="") -> dict:
    a = np.asarray(a, np.float32)
    finite = a[np.isfinite(a)]
    lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    if symmetric:
        m = max(abs(lo), abs(hi)) or 1.0
        lo, hi = -m, m
    return {
        "title": title,
        "shape": [int(a.shape[0]), int(a.shape[1])],
        "data": base64.b64encode(np.nan_to_num(a, nan=lo).tobytes()).decode(),
        "range": [lo, hi],
        "extent": [float(e) for e in extent],  # x0, x1, y0, y1 in `unit`
        "unit": unit,
        "cmap": cmap,
        "fidelity": fidelity,
        "note": note,
    }


def _disc_grid(n: int = 65):
    g = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(g, g)
    return X, Y, np.hypot(X, Y), np.arctan2(Y, X)


def _fmt(x, unit="", digits=3) -> str:
    x = float(x)
    if abs(x) >= 10**digits and abs(x) < 1e7:
        return f"{x:,.0f} {unit}".strip()
    return f"{x:.{digits}g} {unit}".strip()


def build(state, max_rays: int = 160, max_samples: int = 600) -> dict:
    """Scene of a :class:`~lithosim.scanner.State` (after at least one wafer)."""
    S, last = state.setup, state.last
    c = S.config
    design = ch.collector_design(c["collector"])
    E = design.ellipsoid
    lay = Layout(collector_L=E.L)
    F = lay.frames()
    led = {r["element"]: r for r in S.ledger_pattern}
    eff = S.collector.efficiency
    objects, rays = [], []

    def obj(id_, name, group, kind, fidelity, description, facts=None, **geom):
        objects.append(
            {
                "id": id_,
                "name": name,
                "group": group,
                "kind": kind,
                "fidelity": fidelity,
                "description": description,
                "facts": facts or {},
                **geom,
            }
        )

    # ------------------------------------------------------------ source module
    src, P = F["source"], S.source.power
    plasma = src.point([0, 0, 0])
    obj(
        "plasma",
        "Tin plasma",
        "source",
        "sphere",
        "simulated",
        "Laser-produced tin plasma at the first focus of the collector. Its size here "
        "is exaggerated; the energy balance of each pulse is the source engine's.",
        {
            "Drive laser": _fmt(P["laser_energy"], "W"),
            "Absorbed": _fmt(P["absorbed"], "W"),
            "Radiated (4π)": _fmt(P["radiated"], "W"),
            "In band (2 %, 4π)": _fmt(P["inband"], "W"),
            "Conversion efficiency": _fmt(100 * P["inband"] / P["laser_energy"], "%"),
            "Pulse rate": _fmt(S.source.rep_rate / 1e3, "kHz"),
            "Pulse energy scatter": _fmt(100 * S.source.energy_sigma, "% rms"),
        },
        position=_v(plasma),
        radius=0.025,
        color="#ffd166",
        emissive=True,
    )
    beta = np.linspace(design.beta_in, design.beta_out, 28)
    u = np.c_[np.sin(beta), np.zeros_like(beta), -np.cos(beta)]
    prof = E.hit(u)  # profile in the source frame: x = radius, z along the axis
    obj(
        "collector",
        "Collector mirror",
        "source",
        "lathe",
        "simulated",
        "Ellipsoidal multilayer mirror with the plasma at one focus and the "
        "intermediate focus at the other. Shape, coating and losses are the collector "
        "engine's.",
        {
            "Outer diameter": _fmt(S.collector.design["outer_diameter_m"], "m"),
            "Solid angle": _fmt(S.collector.design["solid_angle_sr"], "sr"),
            "In-band reflectance (mean)": _fmt(100 * eff["inband_mean_reflectance"], "%"),
            "Absorbed in the coating": _fmt(S.collector.budget["coating_loss"], "W"),
            "Delivered to the focus, in band": _fmt(eff["inband_delivered_W"], "W"),
        },
        position=_v(plasma),
        rotation=_v(src.R),
        profile=[_v([p[0], p[2]]) for p in prof],
        color="#b9c4d6",
    )
    obj(
        "laser",
        "Drive laser beam",
        "source",
        "beam",
        "schematic",
        "The drive laser reaches the droplet through the central hole of the collector.",
        {"Mean power": _fmt(P["laser_energy"], "W")},
        points=[_v(src.point([0, 0, -0.75])), _v(plasma)],
        radius=0.012,
        color="#e05a47",
    )
    obj(
        "vessel",
        "Source vessel",
        "source",
        "cylinder",
        "decorative",
        "Vacuum vessel of the source module.",
        {"Hydrogen pressure": _fmt(float(S.vacuum.pressure[0, 0]), "Pa")},
        position=_v(src.point([0, 0, 0.18])),
        axis=_v(src.R[:, 2]),
        radius=0.42,
        height=1.15,
        color="#6c7480",
        opacity=0.12,
    )
    # simulated collector rays: plasma -> mirror -> intermediate focus
    hit, w = S.collector.rays["hit"], S.collector.rays["weight"]
    idx = np.linspace(0, len(hit) - 1, min(max_rays, len(hit))).astype(int)
    f2 = F["if"].t
    for i in idx:
        rays.append(
            {
                "points": [_v(plasma), _v(src.point(hit[i])), _v(f2)],
                "weight": float(w[i] / w.max()),
                "fidelity": "simulated",
                "group": "source",
            }
        )
    obj(
        "if",
        "Intermediate focus",
        "source",
        "ring",
        "simulated",
        "Second focus of the collector and the aperture between the source vessel and "
        "the illuminator. Everything downstream is fed from here.",
        {
            "In-band power": _fmt(eff["inband_delivered_W"], "W"),
            "Total power": _fmt(S.collector.budget["delivered_to_if"], "W"),
            "Beam numerical aperture": _fmt(S.collector.design["if_na"]),
        },
        position=_v(f2),
        axis=_v(src.R[:, 2]),
        radius=0.03,
        color="#2f6fde",
    )

    # ------------------------------------------------- illuminator and projection
    pts = lay.points()
    obj(
        "chief_ray",
        "Chief ray",
        "optics",
        "polyline",
        "schematic",
        "Path of the chief ray from the intermediate focus to the wafer. It obeys the "
        "law of reflection at every mirror, meets the mask at the chief-ray angle and "
        "reaches the wafer along the normal.",
        {"Chief-ray angle at the mask": _fmt(np.degrees(lay.chief_ray_angle), "°")},
        points=[_v(p) for _, p in pts],
        color="#7b5cd6",
    )
    heated = c["thermal"]["element"]
    for m in lay.mirrors():
        name = m["name"]
        if name == "mask":
            continue
        row = led.get(name, {})
        is_hot = name == heated
        facts = {
            "Incident (in band)": _fmt(row.get("in_W", 0.0), "W"),
            "Absorbed": _fmt(row.get("lost_W", 0.0), "W"),
            "Angle of incidence (schematic)": _fmt(np.degrees(m["incidence"]), "°"),
        }
        if is_hot and state.records:
            r = state.records[-1]
            facts.update(
                {
                    "Peak temperature rise": _fmt(r["mirror_peak_rise_K"], "K"),
                    "Wavefront error it causes": _fmt(r["wavefront_rms_m"] * 1e9, "nm rms"),
                }
            )
        obj(
            name.replace(" ", "_"),
            name.capitalize(),
            "illuminator" if name.startswith("illum") else "projection",
            "mirror",
            "simulated" if is_hot else "schematic",
            (
                "Its temperature and deformation are computed by the thermal engine from "
                "the power the ledger says it absorbs; its position is schematic."
                if is_hot
                else "Fold mirror placed on the chief ray. Its reflectance enters the power "
                "budget; its shape and position are schematic."
            ),
            facts,
            position=_v(m["position"]),
            normal=_v(m["normal"]),
            radius=0.10 if name.startswith("proj") else 0.085,
            color="#d9534f" if is_hot else "#c9d2df",
            heat=float(row.get("lost_W", 0.0)),
        )
    obj(
        "optics_housing",
        "Projection optics housing",
        "projection",
        "box",
        "decorative",
        "Housing of the projection optics (cut away to show the mirrors).",
        {"Hydrogen pressure": _fmt(float(S.vacuum.pressure[0, 1]), "Pa")},
        position=[0, 0, 0.74],
        size=[0.62, 0.78, 1.32],
        color="#6c7480",
        opacity=0.10,
        cutaway=True,
    )
    obj(
        "illuminator_housing",
        "Illuminator housing",
        "illuminator",
        "box",
        "decorative",
        "Housing of the illuminator.",
        {},
        position=[-0.86, -0.06, 0.95],
        size=[1.25, 0.6, 1.3],
        color="#6c7480",
        opacity=0.08,
        cutaway=True,
    )

    # ------------------------------------------------------------------ stages
    pat, T = S.patterning, S.throughput
    mrow = led.get("mask", {})
    obj(
        "mask",
        "Reticle (mask)",
        "reticle stage",
        "plate",
        "simulated",
        "Reflective mask, patterned side down. Its reflection is the mask engine's; it "
        "moves with the reticle stage, four times faster than the wafer and in the "
        "opposite direction.",
        {
            "Clear reflectance": _fmt(100 * pat.mask_reflectance, "%"),
            "Reflected by this pattern": _fmt(100 * pat.pattern_reflected, "% of clear"),
            "Absorbed": _fmt(mrow.get("lost_W", 0.0), "W"),
            "Pattern": (
                f"{c['pattern']['kind'].replace('_', '/')}, "
                f"{c['pattern']['pitch']} pitch at the wafer"
            ),
        },
        position=_v(lay.mask_point),
        size=[0.152, 0.152, 0.00635],
        offset=[0, 0, 0.0032],
        color="#3d4654",
        moves="mask",
    )
    obj(
        "reticle_stage",
        "Reticle stage",
        "reticle stage",
        "box",
        "simulated",
        "Carrier of the mask. Its motion is the stage engine's; its body is decorative.",
        {},
        position=_v(lay.mask_point + [0, 0, 0.05]),
        size=[0.30, 0.34, 0.08],
        color="#56708f",
        moves="mask",
    )
    obj(
        "wafer",
        "Wafer",
        "wafer stage",
        "disc",
        "simulated",
        "300 mm wafer with the resist. Printed features are far too small to draw here: "
        "see the local views.",
        {
            "Dose": _fmt(S.dose_nominal / 10, "mJ/cm²"),
            "Power in the slit (clear field)": _fmt(ch.wafer_power(S.ledger_clear), "W"),
            "Scan speed": _fmt(T.scan_speed * 1e3, "mm/s"),
            "Exposure time of a point": _fmt(T.exposure_time * 1e3, "ms"),
        },
        position=[0, 0, -0.0004],
        normal=[0, 0, 1],
        radius=0.15,
        thickness=0.000775,
        color="#34495e",
        moves="wafer",
    )
    obj(
        "wafer_stage",
        "Wafer stage",
        "wafer stage",
        "box",
        "simulated",
        "Carrier of the wafer. Its motion is the stage engine's; its body is decorative.",
        {},
        position=[0, 0, -0.045],
        size=[0.40, 0.40, 0.08],
        color="#56708f",
        moves="wafer",
    )
    obj(
        "slit",
        "Exposure slit",
        "wafer stage",
        "rect",
        "simulated",
        "Illuminated slit on the wafer. A point is exposed while it crosses the short side.",
        {"Size": f"{T.slit_width * 1e3:.0f} × {T.slit_height * 1e3:.1f} mm"},
        position=[0, 0, 0.0006],
        size=[T.slit_width, T.slit_height],
        color="#f4c20d",
    )
    obj(
        "base",
        "Base frame",
        "frame",
        "box",
        "decorative",
        "Base frame carrying the wafer stage.",
        {},
        position=[0, 0, -0.16],
        size=[1.1, 1.3, 0.14],
        color="#4b525c",
    )
    obj(
        "wafer_chamber",
        "Wafer compartment",
        "frame",
        "box",
        "decorative",
        "Vacuum compartment of the wafer stage.",
        {"Water vapour": _fmt(float(S.vacuum.pressure[1, 2]), "Pa")},
        position=[0, 0, -0.02],
        size=[1.0, 1.2, 0.2],
        color="#6c7480",
        opacity=0.06,
        cutaway=True,
    )

    # ---------------------------------------------------------------- timeline
    timeline = {"stage": None, "lot": None}
    pose = last.get("pose")
    if pose is not None:
        n = pose.time.size
        k = np.unique(np.linspace(0, n - 1, min(max_samples, n)).astype(int))
        timeline["stage"] = {
            "fidelity": "interpolated",
            "t": _v(pose.time[k]),
            "wafer": [_v(p[:3]) for p in pose.wafer_ref[k]],
            "mask": [_v(p[:3]) for p in pose.mask_ref[k]],
            "gate": [int(g) for g in pose.gate[k]],
            "error_nm": [_v(e[:3] * 1e9) for e in pose.wafer_error[k]],
            "window": [float(last["window"].time[0]), float(last["window"].time[-1])],
            "note": "poses of the stage engine, resampled; the viewer interpolates linearly",
        }
    if state.records:
        timeline["lot"] = {
            "fidelity": "simulated",
            "t": [r["t_mid_s"] for r in state.records],
            "wafer": [r["wafer"] for r in state.records],
            "mirror_rise_K": [r["mirror_peak_rise_K"] for r in state.records],
            "wavefront_nm": [r["wavefront_rms_m"] * 1e9 for r in state.records],
            "cd_nm": [r["cd_m"] * 1e9 for r in state.records],
            "placement_nm": [r["placement_m"] * 1e9 for r in state.records],
        }

    # -------------------------------------------------------------- local views
    g = pat.grid
    hx, hy = g.width / 2 * 1e9, g.height / 2 * 1e9
    ext = [-hx, hx, -hy, hy]
    maps = {
        "aerial": _map(
            S.baseline_image,
            ext,
            "nm",
            "Aerial image, cold and still",
            "simulated",
            "magma",
            note="projection engine; clear field = 1",
        )
    }
    if "exposure" in last:
        maps["exposure"] = _map(
            last["exposure"],
            ext,
            "nm",
            f"Exposure, wafer {last['wafer'] + 1}",
            "simulated",
            "magma",
            note="image integrated over the scan with stage motion, focus and pulse energy",
        )
        maps["resist"] = _map(
            (last["phi"] > 0).astype(float),
            ext,
            "nm",
            "Resist after development",
            "simulated",
            "gray",
            note="resist engine, deterministic; white = cleared",
        )
        if last.get("stochastic_phi") is not None:
            maps["resist_stochastic"] = _map(
                (last["stochastic_phi"] > 0).astype(float),
                ext,
                "nm",
                "Resist, one stochastic trial",
                "simulated",
                "gray",
                note="photon and acid shot noise",
            )
    X, Y, R, TH = _disc_grid()
    from .engines.euv_projection.zernike import zernike as zern

    zs = {**pat.projector.pupil.zernike}
    for j, a in (last.get("zernike") or {}).items():
        zs[j] = zs.get(j, 0.0) + a
    W = sum((a * zern(int(j), np.minimum(R, 1), TH) for j, a in zs.items()), np.zeros_like(R))
    maps["wavefront"] = _map(
        np.where(R <= 1, W * 1e9, np.nan),
        [-1, 1, -1, 1],
        "pupil radius",
        "Wavefront error [nm]",
        "interpolated",
        "coolwarm",
        symmetric=True,
        note="thermal engine -> Zernike terms -> pupil",
    )
    sx, sy, sw = pat.projector.source.points()
    ill = np.zeros_like(R)
    for a, b, wi in zip(sx, sy, sw, strict=True):
        i, j = (
            int(round((b + 1) / 2 * (R.shape[0] - 1))),
            int(round((a + 1) / 2 * (R.shape[1] - 1))),
        )
        ill[max(i - 1, 0) : i + 2, max(j - 1, 0) : j + 2] += wi
    maps["illumination"] = _map(
        np.where(R <= 1, ill, np.nan),
        [-1, 1, -1, 1],
        "sigma",
        "Illumination pupil",
        "simulated",
        "viridis",
    )
    if last.get("surface") is not None:
        sd = last["surface"]
        mir = S.heating.mirror
        st = S.heating.states([state.records[-1]["t_mid_s"]])[0]
        rr = np.linspace(0, mir.radius, 40)
        tt = np.linspace(0, 2 * np.pi, 90, endpoint=False)
        Tpol = st.on_top(rr, tt) - mir.t_ref
        ri = np.clip(R * mir.radius / (rr[1] - rr[0]), 0, len(rr) - 1.001)
        ti = np.mod(TH, 2 * np.pi) / (tt[1] - tt[0])
        i0, j0 = np.floor(ti).astype(int) % len(tt), np.floor(ri).astype(int)
        Tc = Tpol[i0, j0]
        maps["mirror_temperature"] = _map(
            np.where(R <= 1, Tc, np.nan),
            [-mir.radius * 1e3, mir.radius * 1e3, -mir.radius * 1e3, mir.radius * 1e3],
            "mm",
            f"Temperature rise of {heated} [K]",
            "interpolated",
            "inferno",
            note="thermal engine, optical surface",
        )
        del sd

    viewer = F["viewer"].matrix
    return {
        "schema": "lithosim-scene/1",
        "producer": SCHEMA,
        "config_hash": S.hash,
        "units": {"length": "m", "time": "s", "power": "W"},
        "frames": {
            "machine_to_viewer": [_v(r) for r in viewer],
            "source_to_machine": [_v(r) for r in F["source"].matrix],
            "if_to_machine": [_v(r) for r in F["if"].matrix],
            "mask_to_machine": [_v(r) for r in F["mask"].matrix],
            "image_map": {"mag": [4.0, 4.0], "sign": [-1, -1]},
        },
        "legend": [{"fidelity": k, "meaning": v, "color": COLORS[k]} for k, v in FIDELITY.items()],
        "objects": objects,
        "rays": rays,
        "timeline": timeline,
        "maps": maps,
        "ledger": [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
            for r in S.ledger_pattern
        ],
        "summary": {
            "Laser power": _fmt(S.ledger_clear[0]["in_W"], "W"),
            "In band at the intermediate focus": _fmt(eff["inband_delivered_W"], "W"),
            "On the wafer (clear field)": _fmt(ch.wafer_power(S.ledger_clear), "W"),
            "Dose to size": _fmt(S.dose_nominal / 10, "mJ/cm²"),
            "Scan speed": _fmt(T.scan_speed * 1e3, "mm/s"),
            "Wafers per hour": _fmt(T.wafers_per_hour),
            "Machine time simulated": _fmt(state.time, "s"),
            "Wafers simulated": str(state.wafer),
            "Printed CD (last wafer)": _fmt(state.records[-1]["cd_m"] * 1e9, "nm", 5)
            if state.records
            else "",
            "Placement error (last wafer)": _fmt(state.records[-1]["placement_m"] * 1e9, "nm")
            if state.records
            else "",
        },
        "flags": list(state.flags),
    }


__all__ = ["build", "FIDELITY", "COLORS", "basis"]
