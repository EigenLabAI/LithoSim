"""Validation suite: closed forms, independent methods, limits and conservation laws.

``euv-mask validate`` runs every check; each returns a record
``{check, value, limit, kind, pass}``. Groups follow the specification's list (§03):
rasterised area (< 1 %), FFT diffraction against the closed form (< 2 %), the
rigorous solver against the planar stack, a finite-difference check of the ILT
gradient, plus checks of every other building block.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from . import ilt, opc
from .common.contracts import MaskField
from .common.engine import SolveEngine
from .common.numerics import check
from .imaging import Abbe2D, Projection, Source, image_1d, line_metrics, threshold_to_size
from .layout import (
    Layout,
    Polygon,
    _from_real8,
    _real8,
    coverage_to_rects,
    elbow,
    line_end,
    line_space,
    rasterize,
    read_gds,
    tee,
    write_gds,
)
from .mask import MaskEngine
from .materials import Material
from .multilayer import CRA, LAMBDA0, Absorber, Layer, MaskBlank, Stack, kz, reflection
from .rcwa import GratingLayer, LineSpaceMask, solve_grating
from .run import dense_threshold
from .thinmask import (
    Defect,
    apply_defects,
    diffraction,
    from_layout,
    line_space_orders,
    thin_optics,
)

K0 = 2 * np.pi / LAMBDA0


# -------------------------------------------------------------------- multilayer
def characteristic_matrix(stack: Stack, kx: float, wl: float, pol: str) -> complex:
    """Independent planar solver: Abeles characteristic matrices (not the recursion)."""
    k0 = 2 * np.pi / wl
    adm = lambda n: kz(n, kx, k0) / (1 if pol == "TE" else n**2)  # noqa: E731
    M = np.eye(2, dtype=complex)
    for layer in stack.layers:
        n = complex(layer.material.index(wl))
        d = complex(kz(n, kx, k0)) * layer.thickness
        Y = complex(adm(n))
        M = M @ np.array([[np.cos(d), -1j * np.sin(d) / Y], [-1j * Y * np.sin(d), np.cos(d)]])
    Ys = complex(adm(complex(stack.substrate.index(wl))))
    B, C = M @ np.array([1.0, Ys])
    Y0 = complex(adm(1.0))
    return (Y0 * B - C) / (Y0 * B + C)


def multilayer_checks() -> list[dict]:
    out = []
    st = MaskBlank().stack()
    err = 0.0
    for pol in ("TE", "TM"):
        for deg in (0.0, 6.0, 12.0, 20.0):
            kx = K0 * np.sin(np.radians(deg))
            a = complex(reflection(st, kx, LAMBDA0, pol))
            b = characteristic_matrix(st, kx, LAMBDA0, pol)
            err = max(err, abs(a - b))
    out.append(
        check("Multilayer: recursion vs characteristic matrices (TE, TM, 4 angles)", err, 1e-9)
    )

    n1 = 0.92 + 0.03j
    film = Stack((), Material("s", constant=n1))
    out.append(
        check(
            "Single interface vs Fresnel (1 - n)/(1 + n)",
            abs(complex(reflection(film, 0.0)) - (1 - n1) / (1 + n1)),
            1e-14,
        )
    )
    n2, d = 0.95 + 0.01j, 37e-9
    one = Stack((Layer(Material("f", constant=n2), d),), Material("s", constant=n1))
    r01, r12 = (1 - n2) / (1 + n2), (n2 - n1) / (n2 + n1)
    ph = np.exp(2j * K0 * n2 * d)
    out.append(
        check(
            "Single film vs Airy formula",
            abs(complex(reflection(one, 0.0)) - (r01 + r12 * ph) / (1 + r01 * r12 * ph)),
            1e-14,
        )
    )

    nh, nl, ns, N = 1.05, 0.95, 0.98, 12
    wl = LAMBDA0
    layers = []
    for _ in range(N):
        layers += [
            Layer(Material("h", constant=nh), wl / 4 / nh),
            Layer(Material("l", constant=nl), wl / 4 / nl),
        ]
    qw = Stack(tuple(layers), Material("s", constant=ns))
    R = abs(complex(reflection(qw, 0.0, wl))) ** 2
    q = ns * (nh / nl) ** (2 * N)
    out.append(
        check(
            "Lossless quarter-wave stack vs closed form", abs(R - ((1 - q) / (1 + q)) ** 2), 1e-12
        )
    )

    R6 = abs(complex(reflection(st, K0 * np.sin(CRA)))) ** 2
    out.append(
        check(
            "Mo/Si blank reflectance at 6° is in the published 60-75 % range (lower bound)",
            R6,
            0.60,
            ">=",
        )
    )
    out.append(check("Mo/Si blank reflectance at 6° (upper bound)", R6, 0.76))
    kx = K0 * np.linspace(0, 3, 400)
    out.append(
        check(
            "Passivity: |r| <= 1 for propagating orders (TE, TM)",
            max(np.abs(reflection(st, kx[kx < K0], LAMBDA0, p)).max() for p in ("TE", "TM")),
            1.0,
        )
    )
    return out


# -------------------------------------------------------------------------- rcwa
def rcwa_checks() -> list[dict]:
    out = []
    mk = LineSpaceMask(128e-9, 64e-9)
    blank, full = mk.blank.stack(), mk.absorber_stack()
    n_abs = complex(mk.absorber.layers()[0].material.index(LAMBDA0))
    h = mk.absorber.thickness
    e_full = e_empty = 0.0
    for pol in ("TE", "TM"):
        below = mk.below(LAMBDA0, pol)
        kx0 = K0 * np.sin(CRA)
        o = solve_grating(
            128e-9, [GratingLayer(h, n_abs, ((0.0, 1.0),))], below, CRA, LAMBDA0, pol, 8
        )
        e_full = max(
            e_full,
            abs(o.order(0) - complex(reflection(full, kx0, LAMBDA0, pol))),
            np.abs(np.delete(o.amplitude, 8)).max(),
        )
        o = solve_grating(
            128e-9, [GratingLayer(h, 1.0 + 0j, ((0.2, 0.7),))], below, CRA, LAMBDA0, pol, 8
        )
        ref = complex(reflection(blank, kx0, LAMBDA0, pol)) * np.exp(2j * K0 * np.cos(CRA) * h)
        e_empty = max(e_empty, abs(o.order(0) - ref))
    out.append(check("RCWA: uniform absorber layer vs planar stack (TE, TM)", e_full, 1e-10))
    out.append(check("RCWA: empty grating layer vs blank with a vacuum round trip", e_empty, 1e-10))

    e = 0.0
    for pol in ("TE", "TM"):
        o = solve_grating(
            60e-9,
            [GratingLayer(25e-9, 1.4 + 0j, ((0.3, 0.7),))],
            lambda kx: -np.ones_like(kx),
            np.radians(10),
            LAMBDA0,
            pol,
            25,
        )
        e = max(e, abs(o.total - 1))
    out.append(
        check("RCWA: lossless grating on a perfect mirror conserves energy (TE, TM)", e, 1e-9)
    )

    e = 0.0
    for pol in ("TE", "TM"):
        o = mk.rigorous(CRA, pol, 30)
        for m in (-1, 1, 2):
            back = mk.rigorous(float(np.arcsin(-o.alpha[o.m == m][0])), pol, 30)
            a, b = o.efficiency[o.m == m][0], back.efficiency[back.m == m][0]
            e = max(e, abs(a - b) / a)
    out.append(check("RCWA: reciprocity of order efficiencies (TE, TM; orders -1, 1, 2)", e, 1e-3))

    e = 0.0
    for pol in ("TE", "TM"):
        ref = mk.rigorous(CRA, pol, 60)
        o = mk.rigorous(CRA, pol, 20)
        for m in (-1, 0, 1):
            e = max(e, abs(o.order(m) - ref.order(m)) / abs(ref.order(0)))
    out.append(check("RCWA: 20 harmonics vs 60 (orders -1, 0, 1; TE, TM)", e, 2e-3))

    errs = []
    for t in (1e-9, 5e-9):
        thin = LineSpaceMask(400e-9, 200e-9, absorber=Absorber(("TaN",), (t,)))
        r, k = thin.rigorous(0.0, "TE", 40), thin.kirchhoff(0.0, "TE", 40)
        sel = np.abs(r.m) <= 2
        errs.append(np.abs(r.amplitude[sel] - k.amplitude[sel]).max() / abs(k.order(0)))
    out.append(check("RCWA -> thin mask as the absorber thins (1 nm, wide pitch)", errs[0], 1e-3))
    out.append(
        check("RCWA -> thin mask: error falls with thickness (1 nm / 5 nm)", errs[0] / errs[1], 0.5)
    )

    a = mk.rigorous(CRA, "TE", 20)
    sliced = LineSpaceMask(128e-9, 64e-9, sidewall_deg=89.999999, slices=6).rigorous(CRA, "TE", 20)
    out.append(
        check(
            "RCWA: six stacked slabs equal one slab (vertical wall)",
            np.abs(a.amplitude[18:23] - sliced.amplitude[18:23]).max(),
            1e-6,
        )
    )
    s = 0.13
    moved = LineSpaceMask(128e-9, 64e-9, center=0.5 + s).rigorous(CRA, "TM", 20)
    b = mk.rigorous(CRA, "TM", 20)
    sel = np.abs(b.m) <= 3
    out.append(
        check(
            "RCWA: shifting the line multiplies order m by exp(-2 pi i m s)",
            np.abs(
                moved.amplitude[sel] - b.amplitude[sel] * np.exp(-2j * np.pi * b.m[sel] * s)
            ).max(),
            1e-9,
        )
    )
    return out


# ------------------------------------------------------------------------ layout
def layout_checks() -> list[dict]:
    out = []
    lay = elbow(20e-9, 140e-9, 256e-9)
    cov = rasterize(lay, 96, 96)
    px = (256e-9 / 96) ** 2
    out.append(
        check(
            "Raster: rectangle area is exact on an incommensurate grid",
            abs(cov.sum() * px / lay.absorber_area - 1),
            1e-12,
        )
    )
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(6):
        ang = (np.arange(5) + rng.uniform(0.1, 0.9, 5)) * 2 * np.pi / 5  # star-shaped: simple
        rad = rng.uniform(15e-9, 40e-9, 5)
        poly = Polygon(
            tuple(
                (50e-9 + r * np.cos(a), 50e-9 + r * np.sin(a))
                for r, a in zip(rad, ang, strict=True)
            )
        )
        L = Layout(100e-9, 100e-9, (poly,))
        worst = max(worst, abs(rasterize(L, 50, 50, 8).sum() * 4e-18 / poly.area - 1))
    out.append(
        check(
            "Raster: polygon area error, 8x8 supersampling (6 random polygons) < 1 %", worst, 1e-2
        )
    )
    out.append(
        check(
            "GDSII 8-byte real round trip",
            max(abs(_from_real8(_real8(v)) - v) / v for v in (1e-9, 1e-3, 0.5, 4.0, 1e-10)),
            1e-14,
        )
    )
    with tempfile.TemporaryDirectory() as d:
        t = tee(20e-9, 140e-9, 256e-9).scaled(4)
        n = write_gds(t, Path(d) / "t.gds")
        back = read_gds(Path(d) / "t.gds")
    err = max(np.abs(a.xy - b.xy).max() for a, b in zip(back.polygons, t.polygons, strict=True))
    out.append(check("GDSII write/read: polygon count", abs(len(back.polygons) - n), 0))
    out.append(check("GDSII write/read: vertex error [m] (database unit 0.1 nm)", err, 0.5e-10))
    rects = coverage_to_rects(rasterize(lay, 128, 128), 2e-9, 2e-9)
    out.append(
        check(
            "Raster -> rectangles keeps the area",
            abs(sum(r.area for r in rects) / lay.absorber_area - 1),
            1e-12,
        )
    )
    return out


# ---------------------------------------------------------------------- thinmask
def thinmask_checks() -> list[dict]:
    out = []
    o = thin_optics()
    L = line_space(128e-9, 48e-9)
    mf = from_layout(L, o, 64, 4)
    p, _, c = diffraction(mf)
    ref = line_space_orders(o, 48 / 128, p)
    sel = np.abs(p) <= 5
    out.append(
        check(
            "FFT orders vs closed form (r_abs - r_clear) f sinc(p f), |p| <= 5, < 2 %",
            np.abs(c[0][sel] - ref[sel]).max() / abs(ref[p == 0][0]),
            2e-2,
        )
    )
    out.append(
        check(
            "FFT order intensities vs sinc^2 (first order)",
            abs(abs(c[0][1]) ** 2 / abs(ref[1]) ** 2 - 1),
            2e-2,
        )
    )
    _, _, raw = diffraction(mf, deconvolve_pixel=False)
    out.append(
        check(
            "Parseval: sum |c|^2 = mean |m|^2",
            abs(np.sum(np.abs(raw) ** 2) / np.mean(np.abs(mf.field) ** 2) - 1),
            1e-12,
        )
    )
    clear = from_layout(Layout(128e-9, 128e-9), o, 64, 64)
    d = Defect("phase", 64e-9, 64e-9, 30e-9, height=2e-9)
    out.append(
        check(
            "Phase defect conserves reflected power",
            abs(np.mean(np.abs(apply_defects(clear, [d]).field) ** 2) / abs(o.r_clear) ** 2 - 1),
            1e-12,
        )
    )
    d = Defect("amplitude", 64e-9, 64e-9, 20e-9, loss=0.6)
    _, _, c = diffraction(apply_defects(clear, [d]), deconvolve_pixel=False)
    exact = o.r_clear * (1 - 0.6 * np.pi * (20e-9) ** 2 / (4 * np.log(2)) / (128e-9) ** 2)
    out.append(
        check(
            "Amplitude defect: zero order vs Gaussian closed form",
            abs(c[0, 0] - exact) / abs(exact),
            1e-6,
        )
    )
    return out


# ----------------------------------------------------------------------- imaging
def imaging_checks() -> list[dict]:
    out = []
    proj, src = Projection(), Source("disc", 0.5, n=9)
    mk = LineSpaceMask(176e-9, 88e-9)
    bare = LineSpaceMask(176e-9, 88e-9, absorber=Absorber(("TaN",), (1e-16,)))
    img = image_1d(bare, proj, src, [0.0, 50e-9], "rigorous")
    out.append(
        check(
            "Imaging: a mask without absorber gives the clear field 1",
            np.abs(img.intensity - 1).max(),
            1e-6,
        )
    )
    z = np.linspace(-60e-9, 60e-9, 7)
    k = image_1d(mk, proj, src, z, "kirchhoff")
    thr = threshold_to_size(k, 22e-9, 22e-9)
    mt = line_metrics(k, thr, 22e-9, 22e-9)
    out.append(
        check(
            "Imaging: thin mask with a symmetric source has no pattern shift [m]",
            np.nanmax(np.abs(mt["shift"])),
            1e-12,
        )
    )
    out.append(
        check(
            "Imaging: defocus does not change the mean intensity",
            np.ptp(k.intensity.mean(axis=1)) / k.intensity.mean(),
            1e-12,
        )
    )
    o = thin_optics(pol="TE")
    rho = o.relative_absorber
    cov = rasterize(line_space(44e-9, 22e-9), 64, 4)
    xc = (np.arange(64) + 0.5) * 44e-9 / 64
    e = 0.0
    for zz in (0.0, 40e-9):
        a = image_1d(mk, proj, src, zz, "kirchhoff", "TE", nx=64)
        b = Abbe2D(64, 4, 44e-9 / 64, 11e-9, proj, src, defocus=zz).image(1 + (rho - 1) * cov)[0]
        a_c = np.interp(xc, np.r_[a.x, 44e-9], np.r_[a.intensity[0], a.intensity[0][0]])
        e = max(e, np.abs(a_c - b).max())
    out.append(
        check("Imaging: order-sum (1-D) vs FFT (2-D) thin-mask image, in and out of focus", e, 5e-3)
    )
    # two-beam closed form: a pole that passes only orders 0 and -1
    ls = LineSpaceMask(128e-9, 64e-9)
    pole = Source("dipole_x", 0.6, 1e-6, n=3)
    sx = pole.points()[0]
    a = image_1d(ls, proj, Source("point"), 0.0, "kirchhoff", "TE", nx=64)
    kk = ls.kirchhoff(CRA, "TE", 20)
    u = kk.m * LAMBDA0 / (32e-9 * 0.33)
    A = np.where(np.abs(u) <= 1, kk.amplitude, 0)
    ref = (
        np.abs(np.exp(2j * np.pi * np.outer(a.x, kk.m) / 32e-9) @ A) ** 2
        / abs(thin_optics().r_clear) ** 2
    )
    out.append(
        check(
            "Imaging: coherent image vs direct sum of the passed orders",
            np.abs(a.intensity[0] - ref).max(),
            1e-10,
        )
    )
    out.append(check("Source: dipole poles are symmetric", abs(sx.sum()), 1e-12))
    return out


# --------------------------------------------------------------------- opc / ilt
def correction_checks() -> list[dict]:
    out = []
    proj, src = Projection(), Source("annular", 0.9, 0.5, n=9)
    rho = thin_optics().relative_absorber
    thr = dense_threshold(rho, 20e-9, proj, src)
    N = 96
    im = Abbe2D(N, N, 256e-9 / N, 256e-9 / N, proj, src)
    rules = opc.Rules(iterations=8)
    lay = line_end(20e-9, 30e-9, 256e-9)  # not used to choose the recipe
    res = opc.correct(lay, im, rho, thr, rules)
    out.append(
        check(
            "OPC: every bias inside its rule bounds (violations)",
            opc.rule_violations(res, rules),
            0,
        )
    )
    out.append(
        check(
            "OPC: biases on the writing grid [m]",
            np.abs(res.bias / rules.grid - np.round(res.bias / rules.grid)).max() * rules.grid,
            1e-15,
        )
    )
    out.append(
        check(
            "OPC: rms EPE reduced at least 5x on a held-out pattern",
            res.rms0 / max(res.rms, 1e-15),
            5.0,
            ">=",
        )
    )
    tight = opc.Rules(iterations=6, max_bias=1e-9)
    r2 = opc.correct(lay, im, rho, thr, tight)
    out.append(
        check(
            "OPC: |bias| <= max_bias when the bound is active [m]",
            np.abs(r2.bias).max(),
            1e-9 + 1e-15,
        )
    )

    rng = np.random.default_rng(0)
    n = 32
    ims = [Abbe2D(n, n, 8e-9, 8e-9, proj, src, defocus=zz) for zz in (0.0, 40e-9)]
    tc = rasterize(elbow(24e-9, 140e-9, 256e-9), n, n)
    obj = ilt.Objective(tc, ims, rho, thr)
    th = rng.normal(0, 1, (n, n))
    _, g = obj.value_and_grad(th)
    worst = 0.0
    for _ in range(3):
        d = rng.normal(0, 1, (n, n))
        h = 1e-5
        fd = (obj.value_and_grad(th + h * d)[0] - obj.value_and_grad(th - h * d)[0]) / (2 * h)
        worst = max(worst, abs(fd - float((g * d).sum())) / abs(fd))
    out.append(
        check("ILT: adjoint gradient vs central finite differences (3 directions)", worst, 1e-6)
    )
    x = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    y = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    A = lambda v: np.fft.ifft2(ims[1].H[0] * np.fft.fft2(v))  # noqa: E731
    AH = lambda v: np.fft.ifft2(np.conj(ims[1].H[0]) * np.fft.fft2(v))  # noqa: E731
    out.append(
        check(
            "ILT: <A x, y> = <x, A^H y> for the imaging operator",
            abs(np.vdot(y, A(x)) - np.vdot(AH(y), x)) / abs(np.vdot(y, A(x))),
            1e-12,
        )
    )
    N = 96
    im = Abbe2D(N, N, 256e-9 / N, 256e-9 / N, proj, src)
    tc = rasterize(lay, N, N)
    r = ilt.optimize(tc, [im], rho, thr, options=ilt.ILTOptions(iterations=60))
    f0 = ilt.Objective(tc, [im], rho, thr).value_and_grad(2.0 * (2 * tc - 1))[0]
    out.append(check("ILT: optimiser lowers the objective (final / initial)", r.loss / f0, 0.5))
    base = opc.pattern_error(im.image(1 + (rho - 1) * tc), tc, thr)
    out.append(
        check(
            "ILT: printed-pattern error below the uncorrected mask (ratio)",
            opc.pattern_error(r.image, tc, thr) / base,
            0.5,
        )
    )
    return out


# ---------------------------------------------------------------------- contract
def contract_checks() -> list[dict]:
    out = []
    eng = MaskEngine()
    out.append(
        check(
            "Engine satisfies the SolveEngine contract",
            float(isinstance(eng, SolveEngine)),
            1.0,
            ">=",
        )
    )
    o = eng.solve({"theta": CRA, "pol": "TM"})
    out.append(
        check(
            "Engine orders: reflected power below incident (rigorous, TM)",
            float(np.sum(np.abs(o.amplitude[np.abs(o.alpha) < 1]) ** 2)),
            1.0,
        )
    )
    mf = eng.field(elbow(20e-9, 140e-9, 256e-9).scaled(4), 64, 64)
    out.append(
        check(
            "MaskField: scale and tile size carried through [m]", abs(mf.size[0] - 1024e-9), 1e-18
        )
    )
    bad = MaskField(np.full((4, 4), 1.2 + 0j), 1e-9, 1e-9)
    try:
        bad.validate()
        caught = 0.0
    except ValueError:
        caught = 1.0
    out.append(check("MaskField rejects a reflection amplitude above 1", caught, 1.0, ">="))
    return out


GROUPS = {
    "multilayer": multilayer_checks,
    "rcwa": rcwa_checks,
    "layout": layout_checks,
    "thinmask": thinmask_checks,
    "imaging": imaging_checks,
    "correction": correction_checks,
    "contract": contract_checks,
}


def run(groups: list[str] | None = None) -> list[dict]:
    rows: list[dict] = []
    for name in groups or GROUPS:
        for r in GROUPS[name]():
            rows.append({"group": name, **r})
    return rows
