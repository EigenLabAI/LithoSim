"""Validation of the integration: ``lithosim validate``.

The engines are validated in their own projects (``lithosim validate --engines``
re-runs all seven suites on the vendored copies). The checks here are about what only
exists once they are joined: that the copies are intact, that every hand-over agrees
on quantity, unit, sign and frame, that energy is accounted for from the laser to the
wafer, that the scan integration is exact, and that a coupled run is reproducible,
restartable and reduces to the uncoupled machine when the couplings are switched off.

Each check is ``{check, value, limit, kind, pass}``; ``value`` is an error that must
stay under ``limit`` (kind ``<=``) or a quantity that must reach it (kind ``>=``).
"""

from __future__ import annotations

import copy
import json

import numpy as np

from . import chain as ch
from . import config as cf
from . import engines, scene, viewer_export
from . import exposure as ex
from .engines.euv_stage.common.numerics import check
from .frames import ImageMap, Layout, Transform, pose_transform
from .patterning import Patterning
from .scanner import Cancelled, Scanner
from .thermal import LensHeating

NM = 1e-9
FAST = {"lot": {"wafers": 2}}


def _run(cfg=None, **kw):
    sc = Scanner()
    return sc, sc.run(cf.merged(cfg, cf.merged(FAST)), **kw)


def _records_differ(a: list[dict], b: list[dict]) -> float:
    """Largest absolute difference between the numbers of two record lists."""
    worst = 0.0
    for ra, rb in zip(a, b, strict=True):
        for k, v in ra.items():
            if k == "wall_s" or isinstance(v, str | bool):
                continue
            if np.isnan(v) and np.isnan(rb[k]):
                continue
            worst = max(worst, abs(float(v) - float(rb[k])))
    return worst


# ------------------------------------------------------------------ components
def component_checks() -> list[dict]:
    rows = []
    ok = engines.intact()
    rows.append(
        check(
            "components: all seven engine copies match their manifest hash",
            sum(not v for v in ok.values()),
            0,
        )
    )
    rows.append(check("components: seven engines are present", len(ok), 7, ">="))
    from .engines.euv_collector.collector import LAMBDA0 as l_coll
    from .engines.euv_mask.multilayer import LAMBDA0 as l_mask
    from .engines.euv_projection.pupil import LAMBDA0 as l_proj
    from .engines.euv_source.spectrum import LAMBDA0 as l_src

    rows.append(
        check(
            "components: the four optical engines use the same wavelength [m]",
            np.ptp([l_coll, l_mask, l_proj, l_src]),
            0,
        )
    )
    return rows


def engine_checks() -> list[dict]:
    """Every engine's own validation suite, run on the vendored copy."""
    from .engines.euv_collector import validation as v_coll
    from .engines.euv_mask import validation as v_mask
    from .engines.euv_projection import validation as v_proj
    from .engines.euv_source import validation as v_src
    from .engines.euv_stage import validation as v_stage
    from .engines.stochastic_resist import validation as v_res
    from .engines.thermal_vacuum import validation as v_tv

    suites = {
        "source": v_src.run,
        "collector": v_coll.run_validation,
        "mask": v_mask.run,
        "projection": v_proj.run,
        "stage": v_stage.run,
        "resist": v_res.run_validation,
        "thermal and vacuum": v_tv.run,
    }
    rows = []
    for name, fn in suites.items():
        res = fn()
        bad = sum(not r["pass"] for r in res)
        rows.append(
            check(
                f"engines: {name} engine, failed checks of its own suite ({len(res)} checks)",
                bad,
                0,
            )
        )
    return rows


# ------------------------------------------------------------------- contracts
def contract_checks() -> list[dict]:
    rows = []
    c = cf.merged(None)
    src = ch.build_source(c["source"], int(c["seed"]))
    from .engines.euv_collector import run as crun
    from .engines.euv_collector.collector import trace

    _, _, design = crun.build(c["collector"])
    coll = ch.run_collector(c["collector"], src.spectral)
    # the same spectrum with a node put at each edge of the 2 % band: the collector's
    # band integral must not notice (it did, by 5 %, before its version 0.1.1)
    from .engines.euv_collector.collector import INBAND
    from .engines.euv_collector.common.contracts import Meta as CMeta
    from .engines.euv_collector.common.contracts import SpectralSource as CSource

    w0, p0 = np.asarray(src.spectral.wavelength, float), np.asarray(src.spectral.power, float)
    w1 = np.unique(np.concatenate([w0, INBAND]))
    edged = CSource(w1, np.interp(w1, w0, p0), src.spectral.angular, CMeta("source"))
    raw = trace(design, src.spectral, 12, 12)
    ref = trace(design, edged, 12, 12)
    p_src = src.power["inband"]
    rows.append(
        check(
            "source -> collector: in-band power received vs sent (relative)",
            abs(coll.efficiency["inband_emitted_W"] / p_src - 1),
            2e-3,
        )
    )
    rows.append(
        check(
            "source -> collector: the band integral does not depend on where the source's grid has its nodes",
            abs(raw.efficiency["inband_emitted_W"] / ref.efficiency["inband_emitted_W"] - 1),
            1e-12,
        )
    )
    rows.append(
        check(
            "source -> collector: total radiated power received vs sent (relative)",
            abs(coll.budget["emitted"] / src.power["radiated"] - 1),
            1e-3,
        )
    )
    from scipy.integrate import quad

    ang = src.spectral.angular
    tot = quad(lambda t: float(np.asarray(ang(t))) * 2 * np.pi * np.sin(t), 0, np.pi)[0]
    rows.append(
        check(
            "source -> collector: angular weight integrates to 1 over the sphere",
            abs(tot - 1),
            1e-9,
        )
    )
    rows.append(
        check("collector: power budget closes [W]", abs(coll.budget["closure_residual"]), 1e-9)
    )

    # mask -> projection: frame and magnification
    pat = Patterning.build(c)
    g = pat.grid
    x0 = 9 * NM  # one line, off centre: the image must not be mirrored
    pat._make_mask([(x0 - 8 * NM, x0 + 8 * NM, -g.height / 2, g.height / 2)], dark=True)
    I = pat.image_at(0.0)[0][0]
    x = g.x()
    k = np.argmin(I)
    a, b, cc = np.polyfit(x[k - 2 : k + 3], I[k - 2 : k + 3], 2)
    rows.append(
        check(
            "mask -> projection: an off-centre line is imaged where it was drawn [m]",
            abs(-b / (2 * a) - x0),
            0.02 * NM,
        )
    )
    f = np.asarray(pat.mask.field)
    cov = np.abs(f - pat.r_clear) > 0.5 * abs(pat.r_clear)
    xm = (np.arange(g.nx) - g.nx / 2 + 1) * pat.mask.dx
    rows.append(
        check(
            "mask -> projection: on the reticle the same line sits at -4 x (inverted, magnified) [m]",
            abs(xm[cov[0]].mean() + 4 * x0),
            0.5 * NM,
        )
    )
    pm = pat.projector_mask()
    pm.scale = (5.0, 5.0)
    try:
        pat.projector.solve({"mask": pm})
        refused = 0.0
    except ValueError:
        refused = 1.0
    rows.append(
        check(
            "mask -> projection: a mask drawn at the wrong magnification is refused",
            refused,
            1,
            ">=",
        )
    )
    pat._make_mask([], dark=True)
    rows.append(
        check(
            "mask -> projection: a clear mask images to 1 (normalisation)",
            abs(pat.image_at(0.0)[0] - 1).max(),
            1e-12,
        )
    )
    pat._make_mask()

    # thermal -> projection: the same Zernike polynomials
    from .engines.euv_projection.zernike import zernike as z_proj
    from .engines.thermal_vacuum.zernike import zernike as z_tv

    rng = np.random.default_rng(0)
    rho, th = np.sqrt(rng.uniform(0, 1, 400)), rng.uniform(0, 2 * np.pi, 400)
    d = max(np.abs(z_proj(j, rho, th) - z_tv(j, rho, th)).max() for j in range(1, 37))
    rows.append(
        check(
            "thermal -> projection: Zernike polynomials of the two engines agree, Noll 1-36",
            d,
            1e-12,
        )
    )
    nrm = max(abs(np.mean(z_proj(j, rho, th) ** 2) - 1) for j in range(1, 16))
    rows.append(
        check(
            "thermal -> projection: the polynomials are orthonormal (Monte Carlo mean square - 1)",
            nrm,
            0.25,
        )
    )

    # stage -> exposure: the same image map
    from .engines.euv_stage.common.contracts import ImageTransform

    T, M = ImageTransform(), ImageMap()
    rows.append(
        check(
            "stage -> exposure: magnification and inversion equal the frames' image map",
            abs(T.mag_x - M.mag_x)
            + abs(T.mag_y - M.mag_y)
            + abs(T.sign_x - M.sign_x)
            + abs(T.sign_y - M.sign_y),
            0,
        )
    )
    # projection -> resist: sampling
    stack, _ = pat.aerial({})
    rows.append(
        check(
            "projection -> resist: image and resist tile have the same shape",
            abs(stack.shape[1] - g.ny) + abs(stack.shape[2] - g.nx),
            0,
        )
    )
    pr = pat.projector.solve({"mask": pat.projector_mask()})
    rows.append(
        check("projection -> resist: pixel size handed over [m]", abs(pr.pixel - g.pixel), 1e-18)
    )
    r = pat.develop(stack[len(pat.focus) // 2], pat.dose_to_size())
    m = pat.measure(r.phi)
    rows.append(
        check(
            "projection -> resist: the still machine prints the drawn CD at dose to size [m]",
            abs(m["cd"] - pat.pattern.cd),
            0.01 * NM,
        )
    )
    rows.append(
        check(
            "projection -> resist: and places it where it was drawn [m]",
            abs(m["placement"]),
            0.01 * NM,
        )
    )
    # vacuum -> optics
    vac = ch.run_vacuum(c["vacuum"], 13.5e-9)
    rows.append(
        check("vacuum -> optics: gas transmission lies in (0, 1]", vac.gas.transmission, 1.0)
    )
    rows.append(
        check(
            "vacuum -> optics: every link is in molecular flow (model validity)", len(vac.flags), 0
        )
    )
    return rows


# ---------------------------------------------------------------------- frames
def frame_checks() -> list[dict]:
    rows = []
    c = cf.merged(None)
    design = ch.collector_design(c["collector"])
    lay = Layout(collector_L=design.ellipsoid.L)
    F = lay.frames()
    worst = max(
        abs(np.linalg.det(t.R) - 1) + np.abs(t.R.T @ t.R - np.eye(3)).max() for t in F.values()
    )
    rows.append(check("frames: every transform is a proper rotation", worst, 1e-12))
    p = np.array([0.3, -0.2, 0.7])
    rt = max(np.abs(t.inverse().point(t.point(p)) - p).max() for t in F.values())
    rows.append(check("frames: transform then inverse returns the point [m]", rt, 1e-12))
    try:
        _ = F["source"] @ F["mask"]
        refused = 0.0
    except ValueError:
        refused = 1.0
    rows.append(
        check("frames: composing transforms whose frames do not chain is refused", refused, 1, ">=")
    )
    v = (F["viewer"] @ F["source"]).point([0, 0, design.ellipsoid.L])
    rows.append(
        check(
            "frames: source -> machine -> viewer puts the second focus on the intermediate focus [m]",
            np.abs(v - F["viewer"].point(lay.if_point)).max(),
            1e-12,
        )
    )
    src = ch.build_source(c["source"], int(c["seed"]))
    coll = ch.run_collector(c["collector"], src.spectral)
    hit = F["source"].point(coll.rays["hit"])
    plasma, f2 = F["source"].t, F["if"].t
    path = np.linalg.norm(hit - plasma, axis=1) + np.linalg.norm(f2 - hit, axis=1)
    rows.append(
        check(
            "frames: collector rays in the machine frame have equal path plasma -> mirror -> focus (ellipse) [m]",
            np.ptp(path),
            1e-9,
        )
    )
    rows.append(
        check(
            "frames: plasma to intermediate focus equals the collector's focal distance [m]",
            abs(np.linalg.norm(f2 - plasma) - design.ellipsoid.L),
            1e-12,
        )
    )
    mir = lay.mirrors()
    refl = max(
        np.abs(
            m["outgoing"] - (m["incoming"] - 2 * (m["incoming"] @ m["normal"]) * m["normal"])
        ).max()
        for m in mir
    )
    rows.append(
        check("frames: law of reflection at the mask and every schematic mirror", refl, 1e-12)
    )
    mask = next(m for m in mir if m["name"] == "mask")
    rows.append(
        check(
            "frames: chief ray meets the mask at 6 degrees [rad]",
            abs(mask["incidence"] - np.deg2rad(6)),
            1e-12,
        )
    )
    rows.append(
        check(
            "frames: mask normal points down the mask frame's z axis",
            np.abs(mask["normal"] - F["mask"].R[:, 2]).max(),
            1e-12,
        )
    )
    last = lay.points()
    d = last[-1][1] - last[-2][1]
    rows.append(
        check(
            "frames: chief ray reaches the wafer along the normal (telecentric)",
            np.abs(d / np.linalg.norm(d) - [0, 0, -1]).max(),
            1e-12,
        )
    )
    rows.append(
        check(
            "frames: largest incidence angle on a schematic mirror [deg]",
            max(np.degrees(m["incidence"]) for m in mir),
            40,
        )
    )
    M = ImageMap()
    q = np.array([3e-3, -5e-3])
    rows.append(
        check(
            "frames: wafer -> mask -> wafer image map round trip [m]",
            np.abs(M.to_wafer(M.to_mask(q)) - q).max(),
            1e-18,
        )
    )
    rows.append(
        check(
            "frames: longitudinal magnification is 1 / (Mx My)", abs(M.longitudinal - 1 / 16), 1e-15
        )
    )
    T = pose_transform([1e-3, 2e-3, 0, 0, 0, 1e-6])
    rows.append(
        check(
            "frames: stage pose transform, small rotation about z moves a point by r theta [m]",
            abs(T.vector([0.1, 0, 0])[1] - 1e-7),
            1e-12,
        )
    )
    rows.append(
        check(
            "frames: a Transform refuses a reflection",
            _refuses(lambda: Transform("mask", "machine", np.diag([1.0, 1.0, -1.0]), np.zeros(3))),
            1,
            ">=",
        )
    )
    return rows


def _refuses(f) -> float:
    try:
        f()
    except ValueError:
        return 1.0
    return 0.0


# ---------------------------------------------------------------------- energy
def energy_checks() -> list[dict]:
    rows = []
    sc = Scanner()
    st = sc.initialize(cf.merged(FAST))
    S = st.setup
    led, T = S.ledger_clear, S.throughput
    rows.append(
        check(
            "energy: ledger power on the wafer vs the projection engine's product formula (relative)",
            abs(ch.wafer_power(led) / T.power_wafer - 1),
            1e-12,
        )
    )
    rows.append(
        check(
            "energy: every watt of the laser is listed as lost somewhere or delivered (relative)",
            ch.closure(led),
            1e-12,
        )
    )
    hand = next(r for r in led if r["engine"] == "contract")
    rows.append(
        check(
            "energy: power that appears or vanishes at the source -> collector hand-over (relative)",
            abs(hand["lost_W"]) / led[0]["in_W"],
            1e-4,
        )
    )
    rows.append(
        check(
            "energy: no element of the ledger gains power",
            max(-r["lost_W"] for r in led if r["engine"] != "contract"),
            0,
        )
    )
    rows.append(
        check(
            "energy: pulse energy closure of the source engine's response table",
            S.source.table.max_residual,
            1e-5,
        )
    )
    P = S.source.power
    rows.append(
        check(
            "energy: plasma channels do not exceed the absorbed laser power (relative excess)",
            max((P["radiated"] + P["kinetic"] + P["other"]) / P["absorbed"] - 1, 0),
            1e-6,
        )
    )
    rows.append(
        check("energy: the pupil passes no more than the mask reflects", S.pupil_passed, 1.0)
    )
    rows.append(
        check(
            "energy: the patterned mask reflects no more than a clear one",
            S.patterning.pattern_reflected,
            1.0,
        )
    )
    ratio = ch.wafer_power(S.ledger_pattern) / ch.wafer_power(led)
    rows.append(
        check(
            "energy: patterned / clear power on the wafer equals the mean of the aerial image",
            abs(ratio - S.baseline_image.mean()),
            1e-12,
        )
    )
    rows.append(
        check(
            "energy: irradiance x exposure time equals the dose [relative]",
            abs(T.irradiance * T.exposure_time / S.dose_nominal - 1),
            1e-12,
        )
    )
    rows.append(
        check(
            "energy: mask reflectance in the ledger is the mask engine's clear reflectance",
            abs(
                S.patterning.mask_reflectance - abs(S.patterning.mask_engine.optics().r_clear) ** 2
            ),
            1e-15,
        )
    )
    rows.append(
        check(
            "energy: wall-plug laser power to wafer, clear field (must be far below 1)",
            ch.wafer_power(led) / led[0]["in_W"],
            1e-3,
        )
    )
    return rows


# -------------------------------------------------------------------- exposure
def exposure_checks() -> list[dict]:
    rows = []
    pat = Patterning.build(cf.merged(None))
    stack, _ = pat.aerial({})
    mid, px = len(pat.focus) // 2, pat.grid.pixel
    E, _ = ex.integrate(stack, pat.focus, px, ex.still())
    rows.append(
        check(
            "exposure: a still machine reproduces the focal-plane image",
            np.abs(E - stack[mid]).max(),
            1e-12,
        )
    )

    def win(exs, eys=None, ezs=None, en=None):
        n = len(exs)
        z = np.zeros(n)
        return ex.Window(
            np.arange(n),
            np.full(n, 1 / n),
            np.asarray(exs, float),
            z if eys is None else eys,
            z if ezs is None else ezs,
            np.ones(n) if en is None else en,
            z,
        )

    E, _ = ex.integrate(stack, pat.focus, px, win(np.full(51, 3 * px)))
    rows.append(
        check(
            "exposure: a constant offset of 3 pixels is an exact shift",
            np.abs(E - np.roll(stack[mid], 3, axis=1)).max(),
            1e-12,
        )
    )
    rng = np.random.default_rng(3)
    e = rng.normal(0, 1.5 * NM, 400)
    E, _ = ex.integrate(stack, pat.focus, px, win(e))
    k = round(pat.grid.width / pat.pattern.pitch)
    fund = lambda a: abs(np.fft.fft(a[0])[k])
    from .engines.euv_stage.exposure import blur_profile

    ref = blur_profile(stack[mid][0], px, e, np.full(e.size, 1 / e.size))
    rows.append(
        check(
            "exposure: blurred image vs the stage engine's own blur of the same profile",
            np.abs(E[0] - ref).max(),
            1e-12,
        )
    )
    exact = abs(np.mean(np.exp(2j * np.pi * e / pat.pattern.pitch)))
    rows.append(
        check(
            "exposure: loss of the fundamental equals |<exp(2 pi i e / p)>|",
            abs(fund(E) / fund(stack[mid]) - exact),
            1e-12,
        )
    )
    z = 23 * NM
    E, out = ex.integrate(stack, pat.focus, px, win(np.zeros(5), ezs=np.full(5, z)))
    direct = pat.image_at(pat.focus[mid] + z)[0]
    rows.append(
        check(
            "exposure: focus interpolated in the stack vs an image computed at that focus",
            np.abs(E - direct).max(),
            5e-3,
        )
    )
    rows.append(check("exposure: no sample outside the stack for a focus inside it", out, 0))
    _, out = ex.integrate(stack, pat.focus, px, win(np.zeros(5), ezs=np.full(5, 1e-6)))
    rows.append(check("exposure: samples beyond the stack are counted (flag)", out, 5, ">="))
    E, _ = ex.integrate(stack, pat.focus, px, win(np.zeros(9), en=np.full(9, 1.02)))
    rows.append(
        check(
            "exposure: 2 % more pulse energy gives 2 % more exposure",
            np.abs(E / stack[mid] - 1.02).max(),
            1e-12,
        )
    )
    E, _ = ex.integrate(stack, pat.focus, px, win(np.zeros(7), eys=np.linspace(-5, 5, 7) * NM))
    rows.append(
        check(
            "exposure: motion along the lines leaves a line pattern unchanged",
            np.abs(E - stack[mid]).max(),
            1e-12,
        )
    )
    t = (np.arange(1000) + 0.5) / 50e3
    a = ex.bin_pulses(t, np.ones(1000), 0.0, 1e-4, 200)
    rows.append(
        check(
            "exposure: pulses binned on stage samples, uniform train gives 1 everywhere",
            np.abs(a - 1).max(),
            1e-12,
        )
    )
    en = 1 + 0.05 * rng.standard_normal(1000)
    a = ex.bin_pulses(t, en, 0.0, 1e-4, 200)
    rows.append(
        check("exposure: binning conserves the pulse energy", abs(a.sum() * 5 - en.sum()), 1e-9)
    )
    rows.append(
        check(
            "exposure: window statistics, moving average of a constant offset [m]",
            abs(win(np.full(11, 2 * NM)).ma[0] - 2 * NM),
            1e-20,
        )
    )
    w = win(np.array([-1.0, 1.0] * 20) * NM)
    rows.append(
        check(
            "exposure: window statistics, moving standard deviation of +-1 nm [m]",
            abs(w.msd[0] - 1 * NM),
            1e-18,
        )
    )

    # the rigid part of the motion is taken out before the resist and added back
    d0 = pat.dose_to_size()
    shift = 2.3 * NM
    sc = Scanner()
    st = sc.initialize(cf.merged(FAST))
    w = win(np.full(21, shift))
    E, sh, _ = sc._expose(st.setup, w, stack, {})
    m = pat.measure(pat.develop(E, d0).phi, sh)
    rows.append(
        check(
            "exposure: a rigid 2.3 nm image shift prints as a 2.3 nm placement error [m]",
            abs(m["placement"] - shift),
            0.01 * NM,
        )
    )
    Eraw, _ = ex.integrate(stack, pat.focus, px, w)
    m2 = pat.measure(pat.develop(Eraw, d0).phi)
    rows.append(
        check(
            "exposure: without that step the resist tile's walls bias the placement [m]",
            abs(m2["placement"] - shift),
            0.005 * NM,
            ">=",
        )
    )
    return rows


# --------------------------------------------------------------------- thermal
def thermal_checks() -> list[dict]:
    rows = []
    c = cf.merged(None)
    H = LensHeating.build(c["thermal"], c["illumination"])
    H = copy.copy(H)
    H.times, H.powers = [0.0], [0.0]
    H.set_power(0.0, 0.6)
    rom = H.wavefront(H.states([1e7])[0])
    full = H.wavefront(H.steady(0.6))
    rows.append(
        check(
            "thermal: reduced model vs full steady state, peak temperature rise (relative)",
            abs(rom["peak_rise"] / full["peak_rise"] - 1),
            0.02,
        )
    )
    rows.append(
        check(
            "thermal: reduced model vs full steady state, wavefront rms (relative)",
            abs(rom["rms_applied"] / full["rms_applied"] - 1),
            0.03,
        )
    )
    H.times, H.powers = [0.0], [0.0]
    z0 = H.wavefront(H.states([100.0])[0])
    rows.append(
        check("thermal: no absorbed power, no wavefront error [m]", z0["rms_applied"], 1e-15)
    )
    H.set_power(0.0, 0.6)
    H.set_power(50.0, 0.0)
    a = H.states([30.0, 80.0])
    rows.append(
        check(
            "thermal: the mirror cools after the light goes off [K]",
            a[0].peak_rise(41) - a[1].peak_rise(41),
            0.0,
            ">=",
        )
    )
    b = H.states([80.0])[0]
    rows.append(
        check(
            "thermal: a state does not depend on which other times are asked for [K]",
            abs(a[1].peak_rise(41) - b.peak_rise(41)),
            1e-9,
        )
    )
    H.set_power(100.0, 0.3)
    H.truncate(60.0)
    rows.append(
        check("thermal: truncating the schedule removes later entries", len(H.times) - 2, 0)
    )
    foot = H.load
    r = (np.arange(400) + 0.5) * H.mirror.radius / 400
    th = np.arange(360) * 2 * np.pi / 360
    tot = (
        np.sum(foot(r[None, :], th[:, None]) * r[None, :])
        * (H.mirror.radius / 400)
        * (2 * np.pi / 360)
    )
    rows.append(check("thermal: the unit footprint integrates to 1 W", abs(tot - 1), 2e-3))
    q = foot(np.array([0.63 * H.mirror.aperture]), np.array([0.0, np.pi / 2]))
    rows.append(
        check(
            "thermal: dipole-x illumination heats the mirror on the x axis, not on the y axis",
            float(q[0] / max(q[1], 1e-30)),
            100,
            ">=",
        )
    )
    rows.append(
        check(
            "thermal: slowest time constant is longer than a wafer (so the lot drifts) [s]",
            float(H.time_constants(1)[0]),
            60,
            ">=",
        )
    )

    # the projection engine reads a Zernike defocus as the focus shift theory expects
    pat = Patterning.build(c)
    na, a4 = float(c["optics"]["na"]), 20e-12
    zs = np.linspace(-30, 30, 13) * NM

    def best(z):
        st = pat.image_at(zs, z)[:, 0, :]
        con = (st.max(axis=1) - st.min(axis=1)) / (st.max(axis=1) + st.min(axis=1))
        p = np.polyfit(zs, con, 2)
        return -p[1] / (2 * p[0])

    shift = best({4: a4}) - best({})
    expect = 4 * np.sqrt(3) * a4 / na**2
    rows.append(
        check(
            "thermal -> projection: 20 pm of Zernike defocus moves best focus by 4 sqrt(3) a / NA^2 (relative, sign free)",
            abs(abs(shift) / expect - 1),
            0.1,
        )
    )
    return rows


# --------------------------------------------------------------------- scanner
def scanner_checks() -> list[dict]:
    rows = []
    sc, a = _run()
    _, b = _run()
    rows.append(
        check(
            "scanner: the same configuration and seed give identical records",
            _records_differ(a.records, b.records),
            0,
        )
    )
    _, c2 = _run({"seed": 2})
    rows.append(
        check(
            "scanner: another seed gives another stage record [m]",
            abs(c2.records[0]["ma_x_m"] - a.records[0]["ma_x_m"]),
            1e-12,
            ">=",
        )
    )

    # checkpoint after one wafer, through JSON, restore, continue
    from .engines.euv_stage.common.provenance import _json
    from .run import load_checkpoint

    s1 = sc.initialize(cf.merged(FAST))
    sc.step(s1)
    blob = json.dumps(sc.checkpoint(s1), default=_json)
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "cp.json"
        p.write_text(blob)
        s2 = sc.restore(load_checkpoint(p))
    sc.advance(s2)
    rows.append(
        check(
            "scanner: restart from a checkpoint written to disk continues bit for bit",
            _records_differ(a.records, s2.records),
            0,
        )
    )
    rows.append(
        check(
            "scanner: machine time after the restart equals the uninterrupted run [s]",
            abs(s2.time - a.time),
            0,
        )
    )

    off = {"couplings": {"stage": False, "thermal": False, "dose_noise": False}}
    _, n = _run(off)
    base = n.setup.baseline
    rows.append(
        check(
            "scanner: all couplings off prints the cold, still machine's CD [m]",
            max(abs(r["cd_m"] - base["cd"]) for r in n.records),
            1e-15,
        )
    )
    rows.append(
        check(
            "scanner: all couplings off leaves the placement of the still machine [m]",
            max(abs(r["placement_m"] - base["placement"]) for r in n.records),
            1e-15,
        )
    )
    T = a.setup.throughput
    r0 = a.records[0]
    rows.append(
        check(
            "scanner: scan speed x dose = irradiance x slit height (relative)",
            abs(r0["scan_speed_m_s"] * r0["dose_J_m2"] / (T.irradiance * T.slit_height) - 1),
            1e-12,
        )
    )
    rows.append(
        check(
            "scanner: placement error follows the moving average of the image motion [m]",
            max(abs(r["placement_m"] - r["ma_x_m"]) for r in a.records),
            0.05 * NM,
        )
    )
    rows.append(
        check(
            "scanner: machine time advances by one wafer per step [s]",
            abs(a.records[1]["t_start_s"] - a.records[0]["t_end_s"]),
            0,
        )
    )
    n_p = T.exposure_time * a.setup.source.rep_rate
    sig = a.setup.source.energy_sigma / np.sqrt(n_p)
    rows.append(
        check(
            "scanner: dose error of a wafer is within 6 sigma of pulse statistics",
            max(abs(r["dose_error"]) for r in a.records) / sig,
            6,
        )
    )

    # fixed point: a fused-silica mirror (no zero crossing) heats into a CD error that
    # hold_cd removes; the dose it asks for changes the heat load, hence the iteration
    quiet = {"couplings": {"stage": False, "dose_noise": False}}
    silica = cf.merged({"thermal": {"mirror": {"material": "fused silica"}}}, quiet)
    hot = cf.merged(
        {"thermal": {"mirror": {"material_overrides": {"t_zc": "285.15 K"}}}, "lot": {"wafers": 3}},
        quiet,
    )
    _, free = _run(silica)
    _, held = _run(cf.merged({"dose": {"control": "hold_cd"}}, silica))
    tol = float(cf.DEFAULT["dose"]["tolerance"])
    rows.append(
        check(
            "scanner: a fused-silica mirror moves the CD (the feedback has something to do) [m]",
            abs(free.records[-1]["cd_error_m"]),
            0.5 * NM,
            ">=",
        )
    )
    rows.append(
        check(
            "scanner: hold_cd fixed point ends within the residual tolerance",
            max(abs(r["residual"]) for r in held.records),
            tol,
        )
    )
    rows.append(
        check(
            "scanner: and needs more than one iteration to get there",
            max(r["iterations"] for r in held.records),
            2,
            ">=",
        )
    )
    rows.append(
        check(
            "scanner: the fixed point converged on every wafer (no flag)",
            sum("fixed_point" in r["flags"] for r in held.records),
            0,
        )
    )

    # refresh tolerance: holding the optics is an approximation of known size
    _, exact = _run(cf.merged({"thermal": {"refresh_tolerance": "0 pm"}}, hot))
    _, lazy = _run(cf.merged({"thermal": {"refresh_tolerance": "5 pm"}}, hot))
    rows.append(
        check(
            "scanner: a 5 pm refresh tolerance recomputes the optics less often",
            exact.setup.patterning.refreshes - lazy.setup.patterning.refreshes,
            0,
            ">=",
        )
    )
    rows.append(
        check(
            "scanner: and changes the printed CD by less than [m]",
            max(
                abs(x["cd_m"] - y["cd_m"]) for x, y in zip(exact.records, lazy.records, strict=True)
            ),
            0.02 * NM,
        )
    )

    hits = {"n": 0}

    def stop():
        hits["n"] += 1
        return hits["n"] > 3

    try:
        Scanner().run(cf.merged(FAST), cancel=stop)
        cancelled = 0.0
    except Cancelled:
        cancelled = 1.0
    rows.append(check("scanner: a cancel request stops the run between phases", cancelled, 1, ">="))
    events = []
    _run(on_event=events.append)
    kinds = {e["kind"] for e in events}
    rows.append(
        check(
            "scanner: progress events cover setup, phases and wafers",
            len(kinds & {"setup", "phase", "wafer"}),
            3,
            ">=",
        )
    )
    ts = [e["t_sim"] for e in events]
    rows.append(
        check(
            "scanner: event machine time never runs backwards [s]",
            max(0.0, max(np.diff(ts) * -1)),
            0,
        )
    )
    rows.append(
        check(
            "scanner: a numerical aperture outside the model bounds is refused",
            _refuses(lambda: cf.validate(cf.merged({"optics": {"na": 0.9}}))),
            1,
            ">=",
        )
    )
    rows.append(
        check(
            "scanner: a pattern below the diffraction limit is refused",
            _refuses(lambda: cf.validate(cf.merged({"pattern": {"pitch": "16 nm", "cd": "8 nm"}}))),
            1,
            ">=",
        )
    )
    rows.append(
        check(
            "scanner: an unknown configuration section is refused",
            _refuses(lambda: cf.validate({**cf.merged(None), "optcs": {}})),
            1,
            ">=",
        )
    )
    return rows


# ----------------------------------------------------------------------- scene
def scene_checks() -> list[dict]:
    rows = []
    _, st = _run()
    s = scene.build(st)
    legend = {entry["fidelity"] for entry in s["legend"]}
    rows.append(
        check(
            "scene: every object declares a fidelity that is in the legend",
            sum(o["fidelity"] not in legend for o in s["objects"]),
            0,
        )
    )
    rows.append(
        check(
            "scene: every object has a description",
            sum(not o["description"] for o in s["objects"]),
            0,
        )
    )
    nums = [
        v
        for o in s["objects"]
        for k in ("position", "normal", "axis", "size")
        if k in o
        for v in o[k]
    ]
    rows.append(
        check("scene: all object coordinates are finite", sum(not np.isfinite(v) for v in nums), 0)
    )
    import base64

    bad = 0
    for m in s["maps"].values():
        n = len(base64.b64decode(m["data"])) // 4
        bad += n != m["shape"][0] * m["shape"][1]
    rows.append(check("scene: every local view decodes to its declared shape", bad, 0))
    rows.append(
        check(
            "scene: every local view carries a unit and an extent",
            sum(not m["unit"] or len(m["extent"]) != 4 for m in s["maps"].values()),
            0,
        )
    )
    ext = s["maps"]["aerial"]["extent"]
    rows.append(
        check(
            "scene: no local view is drawn at machine scale (aerial image extent in nm)",
            ext[1] - ext[0],
            1000,
        )
    )
    tl = s["timeline"]["stage"]
    rows.append(
        check(
            "scene: stage timeline is increasing in time", float(np.min(np.diff(tl["t"]))), 0, ">="
        )
    )
    wy = np.array(tl["wafer"])[:, 1]
    my = np.array(tl["mask"])[:, 1]
    k = np.argmax(np.abs(wy))
    rows.append(
        check(
            "scene: the reticle moves -4 times the wafer along the scan",
            abs(my[k] / wy[k] + 4),
            1e-3,
        )
    )
    sim = [o["id"] for o in s["objects"] if o["fidelity"] == "simulated"]
    rows.append(
        check(
            "scene: simulated objects include collector, mask, wafer and the heated mirror",
            len({"collector", "mask", "wafer", "projection_mirror_1"} & set(sim)),
            4,
            ">=",
        )
    )
    html = viewer_export.standalone(s)
    import re

    ext_refs = re.findall(r"""(?:src|href)\s*=\s*["']https?://""", html)
    rows.append(
        check("viewer: the standalone page loads nothing from the network", len(ext_refs), 0)
    )
    rows.append(
        check(
            "viewer: the scene survives embedding (JSON round trip)",
            abs(len(json.loads(json.dumps(s))["objects"]) - len(s["objects"])),
            0,
        )
    )
    return rows


GROUPS = {
    "components": component_checks,
    "contracts": contract_checks,
    "frames": frame_checks,
    "energy": energy_checks,
    "exposure": exposure_checks,
    "thermal": thermal_checks,
    "scanner": scanner_checks,
    "scene": scene_checks,
}


def run(groups: list[str] | None = None, engines: bool = False) -> list[dict]:
    rows = []
    for name in groups or GROUPS:
        if name == "engines":
            rows += engine_checks()
            continue
        if name not in GROUPS:
            raise ValueError(f"unknown group {name!r} (one of {[*GROUPS, 'engines']})")
        rows += GROUPS[name]()
    if engines and "engines" not in (groups or []):
        rows += engine_checks()
    return rows
