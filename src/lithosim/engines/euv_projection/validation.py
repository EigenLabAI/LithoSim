"""Validation suite: closed forms, independent methods, limits and conservation laws.

``euv-projection validate`` runs every check; each returns a record
``{check, value, limit, kind, pass}``. Groups follow the specification (§04): the Airy
pattern of the ideal pupil (first zero within 2 %), documented energy normalisation,
non-negative intensity, convergence of CD and contrast under grid and source
refinement, and a comparison of every imaging path against independent code (direct
order sums and direct quadrature instead of the FFT).
"""

from __future__ import annotations

import time

import numpy as np
from scipy.special import j0, j1

from . import metrics as mt
from . import objects as ob
from .common.contracts import AerialImage, MaskField
from .common.engine import SolveEngine
from .common.numerics import check
from .imaging import (
    AIRY_FIRST_ZERO,
    Imager,
    airy,
    grating_orders,
    image_orders,
    imager_for,
    modulation_transfer,
    mtf_disc,
    otf,
    psf,
    psf_radial,
)
from .projector import ProjectionEngine
from .pupil import Pupil, defocus_from_z4
from .source import Source
from .throughput import Throughput
from .zernike import zernike

NM = 1e-9
ANNULAR = Source("annular", 0.8, 0.4, n=15)


def _lines(pitch, cd, nx, rho=ob.RHO_TAN60):
    return ob.lines(pitch, cd).mask(nx, 1, rho), pitch / nx


def _first_min(r, h):
    """First zero of the amplitude: the samples either side of the first intensity
    minimum, joined by a straight line in amplitude (which changes sign there)."""
    i = int(np.argmax(np.diff(h) > 0))
    a, b = np.sqrt(h[i - 1]), np.sqrt(h[i + 1])
    return float(r[i - 1] + (r[i + 1] - r[i - 1]) * a / (a + b))


def _pixel_orders(pitch, cd, nx, rho, n_max):
    """Fourier coefficients of the *rasterised* line (pixel-aligned edges), by direct
    summation over the pixels: what the FFT path sees, aliasing included."""
    j = np.arange(nx)
    x = (j + 0.5) / nx
    m = np.where(np.abs(x - 0.5) < cd / pitch / 2, rho, 1.0)
    n = np.arange(-n_max, n_max + 1)
    return n, (m[None, :] * np.exp(-2j * np.pi * np.outer(n, x))).sum(axis=1) / nx


def psf_checks() -> list[dict]:
    p = Pupil()
    u = p.wavelength / p.na
    out = []
    r = np.linspace(0, 3, 6001) * u
    hr = psf_radial(p, r)
    out.append(
        check(
            "Airy first zero by quadrature / (0.6098 lambda/NA) - 1 (spec: 2 %)",
            abs(_first_min(r, hr) / u / AIRY_FIRST_ZERO - 1),
            0.02,
        )
    )
    x, h = psf(p, 1024, u / 32)
    out.append(
        check(
            "Airy first zero by FFT / (0.6098 lambda/NA) - 1 (spec: 2 %)",
            abs(_first_min(x[512:], h[512, 512:]) / u / AIRY_FIRST_ZERO - 1),
            0.02,
        )
    )
    out.append(
        check("radial PSF vs [2 J1(v)/v]^2, max abs", np.max(np.abs(hr - airy(p, r))), 1e-10)
    )
    out.append(
        check(
            "FFT PSF vs quadrature PSF along x, max abs (grid 1/32 lambda/NA)",
            np.max(np.abs(h[512, 512:700] - psf_radial(p, x[512:700]))),
            5e-3,
        )
    )
    v = np.linspace(1e-9, 2 * np.pi * AIRY_FIRST_ZERO, 4001)
    ee = np.trapezoid(psf_radial(p, v * u / (2 * np.pi)) * v, v) / 2
    v0 = v[-1]
    out.append(
        check(
            "encircled energy inside the first zero vs 1 - J0^2 - J1^2 (0.838)",
            abs(ee - (1 - j0(v0) ** 2 - j1(v0) ** 2)),
            1e-6,
        )
    )
    po = p.with_(obscuration=0.3)
    out.append(
        check(
            "obscured pupil: radial PSF vs annular closed form, max abs",
            np.max(np.abs(psf_radial(po, r) - airy(po, r))),
            1e-10,
        )
    )
    out.append(
        check("obscured pupil: transmission vs 1 - eps^2", abs(po.transmission - 0.91), 1e-10)
    )
    zo = _first_min(r, psf_radial(po, r)) / u
    out.append(
        check(
            "obscuration narrows the central lobe (first zero < clear pupil)",
            zo,
            AIRY_FIRST_ZERO,
            "<=",
        )
    )
    pp = p.with_(paraxial=True)
    z = 60 * NM
    b = pp.k * z * pp.na**2 / 4
    out.append(
        check(
            "Strehl of paraxial defocus vs (sin b / b)^2, b = k z NA^2 / 4",
            abs(pp.strehl(z) - (np.sin(b) / b) ** 2),
            1e-8,
        )
    )
    out.append(
        check(
            "on-axis PSF at defocus (quadrature) vs the same closed form",
            abs(psf_radial(pp, [0.0], z)[0] - (np.sin(b) / b) ** 2),
            1e-8,
        )
    )
    pa = p.with_(zernike={5: 0.2 * NM, 8: 0.15 * NM, 11: 0.1 * NM})
    out.append(
        check(
            "Strehl vs Marechal exp[-(2 pi sigma/lambda)^2] at 0.27 nm rms",
            abs(pa.strehl() - pa.strehl_marechal()),
            2e-4,
        )
    )
    return out


def transfer_checks() -> list[dict]:
    p = Pupil()
    out = []
    nu = np.linspace(0, 2, 21)
    out.append(
        check(
            "incoherent OTF by quadrature vs closed-form disc MTF, max abs",
            np.max(np.abs(otf(p, nu, n=1201).real - mtf_disc(nu))),
            3e-4,
        )
    )
    c = modulation_transfer(p, Source("point"), [0.3, 0.999, 1.001, 1.5])
    out.append(
        check(
            "coherent transfer: 1 below NA/lambda, 0 above (max deviation)",
            np.max(np.abs(c - [1, 1, 0, 0])),
            1e-12,
        )
    )
    s = Source("disc", 0.5, n=41)
    c = modulation_transfer(p, s, [1.45, 1.51, 1.7])
    out.append(
        check(
            "partial coherence sigma = 0.5: transfer vanishes beyond (1 + sigma) NA/lambda",
            float(np.max(c[1:])),
            1e-12,
        )
    )
    out.append(check("... and is non-zero just inside", float(c[0]), 1e-6, ">="))
    # weak grating imaged by the Abbe code against the transfer function
    pitch, nx, d = 50 * NM, 100, 0.02
    x = (np.arange(nx) + 0.5) * pitch / nx
    m = (1 + d * np.cos(2 * np.pi * x / pitch))[None, :].astype(complex)
    I = Imager(p, s, (1, nx), pitch / nx).image(m)[0]
    mod = np.abs(np.fft.fft(I)[1]) * 2 / nx  # the clear field is 1
    v = p.wavelength / p.na / pitch
    out.append(
        check(
            "Abbe image of a weak grating vs the transfer function, relative",
            abs(mod / (2 * d) / modulation_transfer(p, s, [v])[0] - 1),
            1e-10,
        )
    )
    big = Source("disc", 1.0, n=81)
    out.append(
        check(
            "sigma = 1 transfer vs incoherent MTF at 0.5, 1, 1.5 NA/lambda, max abs",
            np.max(
                np.abs(modulation_transfer(p, big, [0.5, 1.0, 1.5]) - mtf_disc([0.5, 1.0, 1.5]))
            ),
            3e-3,
        )
    )
    return out


def imaging_checks() -> list[dict]:
    p = Pupil()
    u = p.wavelength / p.na
    out = []
    I = Imager(p, ANNULAR, (16, 16), 2 * NM, focus=50 * NM).image(np.ones((16, 16)))
    out.append(
        check(
            "open frame images to 1 (energy normalisation), max abs", np.max(np.abs(I - 1)), 1e-12
        )
    )
    m2 = ob.elbow(20 * NM, 140 * NM, 256 * NM).mask(128, 128, ob.RHO_TAN60)
    im2 = Imager(
        p.with_(zernike={7: 0.5 * NM, 9: 0.3 * NM}), ANNULAR, (128, 128), 2 * NM, focus=80 * NM
    )
    I2 = im2.image(m2)
    out.append(
        check("intensity is non-negative (aberrated, defocused 2-D image): -min", -I2.min(), 0.0)
    )
    # three-beam coherent image, closed form
    pitch, cdw, nx = 60 * NM, 30 * NM, 240
    n, c = grating_orders(pitch, cdw, ob.RHO_TAN60, 3)
    x = (np.arange(nx) + 0.5) * pitch / nx
    c0, c1 = c[n == 0][0], c[n == 1][0]
    exact = np.abs(c0 + 2 * c1 * np.cos(2 * np.pi * x / pitch)) ** 2
    Io = image_orders(p, Source("point"), pitch, n, c, x)
    out.append(
        check(
            "three-beam coherent image vs |c0 + 2 c1 cos|^2, max abs",
            np.max(np.abs(Io - exact)),
            1e-12,
        )
    )
    m, dx = _lines(pitch, cdw, nx)
    If = Imager(p, Source("point"), (1, nx), dx).image(m)[0]
    out.append(
        check(
            "... FFT image of the rasterised mask vs the same closed form (pixel 0.25 nm)",
            np.max(np.abs(If - exact)),
            2e-4,
        )
    )
    # resolution limits
    m, dx = _lines(0.98 * u, 0.49 * u, 128)
    I = Imager(p, Source("point"), (1, 128), dx).image(m)[0]
    out.append(
        check("coherent light, pitch < lambda/NA: no modulation (contrast)", mt.contrast(I), 1e-12)
    )
    s = Source.from_points([-0.98], [0.0])
    m, dx = _lines(0.52 * u, 0.26 * u, 128)
    I = Imager(p, s, (1, 128), dx).image(m)[0]
    out.append(
        check(
            "extreme off-axis light resolves pitch 0.52 lambda/NA (contrast)",
            mt.contrast(I),
            0.3,
            ">=",
        )
    )
    m, dx = _lines(0.49 * u, 0.245 * u, 128)
    I = Imager(p, Source("disc", 1.0, n=41), (1, 128), dx).image(m)[0]
    out.append(
        check(
            "pitch < 0.5 lambda/NA: no modulation for any source (contrast)", mt.contrast(I), 1e-12
        )
    )
    # two-beam focus invariance (exact, non-paraxial)
    pitch = 44 * NM
    u0 = u / pitch
    dip = Source.from_points([-u0 / 2, u0 / 2], [0, 0])
    m, dx = _lines(pitch, 22 * NM, 128)
    Ia = Imager(p, dip, (1, 128), dx).image(m)[0]
    Ib = Imager(p, dip, (1, 128), dx, focus=300 * NM).image(m)[0]
    out.append(
        check(
            "symmetric two-beam image is independent of focus (300 nm), max abs",
            np.max(np.abs(Ia - Ib)),
            1e-12,
        )
    )
    # Talbot self-imaging of the coherent three-beam image
    pitch = 60 * NM
    zt = p.wavelength / (1 - np.sqrt(1 - (p.wavelength / pitch) ** 2))
    m, dx = _lines(pitch, 30 * NM, 120)
    Ia = Imager(p, Source("point"), (1, 120), dx).image(m)[0]
    Ib = Imager(p, Source("point"), (1, 120), dx, focus=zt).image(m)[0]
    Ih = Imager(p, Source("point"), (1, 120), dx, focus=zt / 2).image(m)[0]
    out.append(
        check(
            "three-beam image repeats at the Talbot distance lambda/(1 - cos theta), max abs",
            np.max(np.abs(Ia - Ib)),
            1e-10,
        )
    )
    out.append(
        check(
            "... and is shifted by half a period at half that distance, max abs",
            np.max(np.abs(Ia - np.roll(Ih, 60))),
            1e-10,
        )
    )
    # Bossung symmetry of a real mask
    m, dx = _lines(44 * NM, 22 * NM, 128, 0.0)
    Ia = Imager(p, ANNULAR, (1, 128), dx, focus=70 * NM).image(m)[0]
    Ib = Imager(p, ANNULAR, (1, 128), dx, focus=-70 * NM).image(m)[0]
    out.append(
        check(
            "real (binary) mask, no aberration: image at +z equals image at -z, max abs",
            np.max(np.abs(Ia - Ib)),
            1e-12,
        )
    )
    return out


def method_checks() -> list[dict]:
    p = Pupil(zernike={5: 0.3 * NM, 8: 0.2 * NM})
    out = []
    pitch, cdw, nx = 44 * NM, 22 * NM, 128
    m, dx = _lines(pitch, cdw, nx)
    im = Imager(p, ANNULAR, (1, nx), dx, focus=40 * NM)
    I = im.image(m)[0]
    x = (np.arange(nx) + 0.5) * dx
    n, c = grating_orders(pitch, cdw, ob.RHO_TAN60, 60)
    npx, cpx = _pixel_orders(pitch, cdw, nx, ob.RHO_TAN60, 8)
    Io = image_orders(p, ANNULAR, pitch, npx, cpx, x, 40 * NM)
    out.append(
        check(
            "FFT (Abbe) vs direct order sum of the same raster, max abs",
            np.max(np.abs(I - Io)),
            1e-12,
        )
    )
    Ie = image_orders(p, ANNULAR, pitch, n, c, x, 40 * NM)
    out.append(
        check(
            "rasterisation error of the image at 0.34 nm pixels, max abs",
            np.max(np.abs(I - Ie)),
            1e-4,
        )
    )
    sx, sy, w = ANNULAR.points()
    un = npx * p.wavelength / (pitch * p.na)
    mean = sum(
        wi * np.sum(np.abs(p.value(un + a, np.full(un.shape, b), 40 * NM) * cpx) ** 2)
        for a, b, wi in zip(sx, sy, w, strict=True)
    )
    out.append(
        check(
            "mean image intensity vs sum of transmitted order powers (Parseval), relative",
            abs(I.mean() / mean - 1),
            1e-12,
        )
    )
    # SOCS
    m2 = ob.elbow(20 * NM, 140 * NM, 256 * NM).mask(128, 128, ob.RHO_TAN60)
    im2 = Imager(p, ANNULAR, (128, 128), 2 * NM, focus=40 * NM)
    I2 = im2.image(m2)
    full = im2.socs()
    out.append(
        check(
            "Abbe vs SOCS with all kernels (2-D), max abs",
            np.max(np.abs(full.image(m2) - I2)),
            1e-12,
        )
    )
    e = [np.max(np.abs(im2.socs(k).image(m2) - I2)) for k in (4, 12, 40)]
    out.append(check("SOCS error falls with the number of kernels: e(40) / e(4)", e[2] / e[0], 0.2))
    out.append(check("SOCS with 40 kernels vs Abbe, max abs", e[2], 5e-3))
    out.append(
        check(
            "SOCS eigenvalues sum to the clear-field intensity",
            abs(full.spectrum.sum() / 1 - _trace(im2)),
            1e-10,
        )
    )
    # geometry
    mx = np.repeat(m, 8, axis=0)
    Ix = Imager(p, ANNULAR, (8, nx), dx, 5 * NM, focus=40 * NM).image(mx)
    out.append(
        check(
            "2-D image of a 1-D pattern vs the 1-D calculation, max abs",
            np.max(np.abs(Ix - I[None, :])),
            1e-12,
        )
    )
    q = Pupil()
    Iv = Imager(q, ANNULAR, (1, nx), dx).image(m)[0]
    Ih = Imager(q, ANNULAR, (nx, 1), 5 * NM, dx).image(m.T)[:, 0]
    out.append(
        check(
            "horizontal vs vertical lines (rotationally symmetric system), max abs",
            np.max(np.abs(Iv - Ih)),
            1e-12,
        )
    )
    out.append(
        check(
            "translation: image of the shifted mask is the shifted image, max abs",
            np.max(np.abs(im2.image(np.roll(m2, (5, 9), (0, 1))) - np.roll(I2, (5, 9), (0, 1)))),
            1e-12,
        )
    )
    # adjoint
    rng = np.random.default_rng(1)
    g = rng.normal(size=(24, 24))
    cov = rng.uniform(size=(24, 24))
    ima = Imager(p, Source("disc", 0.6, n=5), (24, 24), 6 * NM, focus=30 * NM)
    rho = ob.RHO_TAN60
    f = lambda cc: float(np.sum(g * ima.image(1 + (rho - 1) * cc)))  # noqa: E731
    grad = 2 * np.real(np.conj(rho - 1) * ima.adjoint(1 + (rho - 1) * cov, g))
    worst = 0.0
    for i, j in ((0, 0), (3, 17), (11, 5), (23, 23)):
        d = np.zeros_like(cov)
        d[i, j] = 1e-5
        fd = (f(cov + d) - f(cov - d)) / 2e-5
        worst = max(worst, abs(fd - grad[i, j]) / abs(fd))
    out.append(
        check("adjoint gradient of the image vs central finite differences, relative", worst, 1e-7)
    )
    return out


def _trace(im: Imager) -> float:
    """TCC trace over the retained frequencies: sum_s w_s sum_f |P(f + s)|^2."""
    return float(sum(w * np.sum(np.abs(im.transfer(i)) ** 2) for i, w in enumerate(im.w)))


def aberration_checks() -> list[dict]:
    p = Pupil()
    u = p.wavelength / p.na
    out = []
    # orthonormality by quadrature
    U, V, w = p._quadrature(64, 128)
    rho, th = np.hypot(U, V), np.arctan2(V, U)
    Z = np.array([zernike(j, rho, th) for j in range(1, 16)])
    G = np.einsum("irt,jrt,rt->ij", Z, Z, w) / np.pi
    out.append(
        check(
            "Zernike polynomials 1-15 orthonormal on the disc, max |G - 1|",
            np.max(np.abs(G - np.eye(15))),
            1e-10,
        )
    )
    pa = p.with_(zernike={4: 0.3 * NM, 7: -0.4 * NM, 11: 0.2 * NM})
    W = pa.wavefront(U, V)
    rms = np.sqrt(np.sum(w * W**2) / np.pi - (np.sum(w * W) / np.pi) ** 2)
    out.append(
        check(
            "rms wavefront by quadrature vs root-sum-square of the coefficients, relative",
            abs(rms / pa.rms - 1),
            1e-10,
        )
    )
    # tilt
    pitch, cdw, nx = 44 * NM, 22 * NM, 256
    m, dx = _lines(pitch, cdw, nx)
    a = 0.5 * NM
    I0 = Imager(p, ANNULAR, (1, nx), dx).image(m)[0]
    thr = mt.threshold_for(I0, dx, cdw, pitch / 2)
    It = Imager(p.with_(zernike={2: a}), ANNULAR, (1, nx), dx).image(m)[0]
    sh = mt.placement(It, dx, thr, pitch / 2) - mt.placement(I0, dx, thr, pitch / 2)
    out.append(
        check(
            "tilt Z2 = a moves the image by -2 a / NA, relative",
            abs(sh / (-2 * a / p.na) - 1),
            1e-6,
        )
    )
    # Z4 and paraxial defocus
    a = 0.6 * NM
    z = defocus_from_z4(a, p.na)
    I1 = Imager(p.with_(zernike={4: a}), ANNULAR, (1, nx), dx).image(m)[0]
    I2 = Imager(p.with_(paraxial=True), ANNULAR, (1, nx), dx, focus=z).image(m)[0]
    out.append(
        check(
            "Z4 = a equals paraxial defocus z = -4 sqrt(3) a / NA^2, max abs",
            np.max(np.abs(I1 - I2)),
            1e-12,
        )
    )
    I3 = Imager(p, ANNULAR, (1, nx), dx, focus=z).image(m)[0]
    I4 = Imager(p.with_(paraxial=True), ANNULAR, (1, nx), dx, focus=z).image(m)[0]
    out.append(
        check(
            "paraxial vs exact defocus at NA 0.33, z = -38 nm, max abs",
            np.max(np.abs(I3 - I4)),
            5e-3,
        )
    )
    # astigmatism
    line = Source.from_points([-0.6, -0.3, 0.0, 0.3, 0.6], [0, 0, 0, 0, 0])
    a = 0.4 * NM
    za = -2 * np.sqrt(6) * a / p.na**2
    I1 = Imager(p.with_(zernike={6: a}), line, (1, nx), dx).image(m)[0]
    I2 = Imager(p.with_(paraxial=True), line, (1, nx), dx, focus=za).image(m)[0]
    out.append(
        check(
            "astigmatism Z6 = a: vertical lines see defocus -2 sqrt(6) a / NA^2, max abs",
            np.max(np.abs(I1 - I2)),
            1e-12,
        )
    )
    I3 = Imager(
        p.with_(zernike={6: a}), Source.from_points([0, 0, 0], [-0.5, 0, 0.5]), (nx, 1), 5 * NM, dx
    ).image(m.T)[:, 0]
    I4 = Imager(
        p.with_(paraxial=True),
        Source.from_points([0, 0, 0], [-0.5, 0, 0.5]),
        (nx, 1),
        5 * NM,
        dx,
        focus=-za,
    ).image(m.T)[:, 0]
    out.append(
        check(
            "... and horizontal lines the opposite defocus, max abs", np.max(np.abs(I3 - I4)), 1e-12
        )
    )
    # coma
    pitch = 60 * NM
    m, dx = _lines(pitch, 30 * NM, 240)
    u0 = u / pitch
    a = 0.3 * NM
    I0 = Imager(p, Source("point"), (1, 240), dx).image(m)[0]
    thr = mt.threshold_for(I0, dx, 30 * NM, pitch / 2)
    Ic = Imager(p.with_(zernike={8: a}), Source("point"), (1, 240), dx).image(m)[0]
    sh = mt.placement(Ic, dx, thr, pitch / 2) - mt.placement(I0, dx, thr, pitch / 2)
    pred = -pitch * a * np.sqrt(8) * (3 * u0**3 - 2 * u0) / p.wavelength
    out.append(
        check(
            "coma Z8 = a, three-beam image: shift vs -p a sqrt(8)(3 u^3 - 2 u)/lambda, relative",
            abs(sh / pred - 1),
            1e-6,
        )
    )
    Iy = Imager(p.with_(zernike={7: a}), Source("point"), (1, 240), dx).image(m)[0]
    out.append(
        check(
            "y-coma Z7 leaves vertical lines unchanged (coherent), max abs",
            np.max(np.abs(Iy - I0)),
            1e-12,
        )
    )
    # spherical aberration shifts best focus
    m, dx = _lines(44 * NM, 22 * NM, 128, 0.0)
    fz = np.linspace(-80, 80, 33) * NM
    bf = []
    for zz in ({}, {11: 0.5 * NM}):
        c = [
            mt.contrast(
                Imager(p.with_(zernike=zz), Source("disc", 0.3, n=9), (1, 128), dx, focus=f).image(
                    m
                )[0]
            )
            for f in fz
        ]
        bf.append(mt.best_focus(fz, c)[0])
    out.append(check("binary mask without aberration: best focus at 0 [m]", abs(bf[0]), 1e-11))
    out.append(
        check("spherical aberration Z11 = 0.5 nm moves best focus [m]", abs(bf[1]), 5e-9, ">=")
    )
    return out


def vector_checks() -> list[dict]:
    out = []
    p = Pupil(na=0.55)
    u = p.wavelength / p.na
    pitch, nx = 26 * NM, 104
    u0 = u / pitch
    m, dx = _lines(pitch, 13 * NM, nx)
    s = Source.from_points([-u0 / 2], [0.0])
    Is = Imager(p, s, (1, nx), dx).image(m)[0]
    Iy = Imager(p, s, (1, nx), dx, vector=True, polarisation="y").image(m)[0]
    Ix = Imager(p, s, (1, nx), dx, vector=True, polarisation="x").image(m)[0]
    Iu = Imager(p, s, (1, nx), dx, vector=True).image(m)[0]
    out.append(
        check(
            "two-beam, field along the lines (TE): vector = scalar, max abs",
            np.max(np.abs(Iy - Is)),
            1e-12,
        )
    )
    c2 = 1 - 2 * (p.na * u0 / 2) ** 2
    out.append(
        check(
            "two-beam, field across the lines (TM): contrast / TE contrast vs cos 2 theta",
            abs(mt.contrast(Ix) / mt.contrast(Iy) - c2),
            1e-10,
        )
    )
    out.append(
        check(
            "unpolarised = mean of the two polarisations, max abs",
            np.max(np.abs(Iu - 0.5 * (Ix + Iy))),
            1e-12,
        )
    )
    I1 = Imager(p, ANNULAR, (12, 12), 2 * NM, vector=True, focus=20 * NM).image(np.ones((12, 12)))
    out.append(
        check("vector model: open frame images to 1, max abs", np.max(np.abs(I1 - 1)), 1e-12)
    )
    m, dx = _lines(22 * NM, 11 * NM, 88)
    x = (np.arange(88) + 0.5) * dx
    n, c = _pixel_orders(22 * NM, 11 * NM, 88, ob.RHO_TAN60, 8)
    for pol in ("x", "unpolarised"):
        Iv = Imager(p, ANNULAR, (1, 88), dx, focus=15 * NM, vector=True, polarisation=pol).image(m)[
            0
        ]
        Io = image_orders(p, ANNULAR, 22 * NM, n, c, x, 15 * NM, True, pol)
        out.append(
            check(
                f"vector FFT image vs vector order sum ({pol}), max abs",
                np.max(np.abs(Iv - Io)),
                1e-12,
            )
        )
    lo = Pupil(na=0.05)
    pl = 22 * NM * 0.55 / 0.05
    m, dx = _lines(pl, pl / 2, 88)
    Is = Imager(lo, ANNULAR, (1, 88), dx).image(m)[0]
    Iv = Imager(lo, ANNULAR, (1, 88), dx, vector=True).image(m)[0]
    out.append(
        check("vector -> scalar at NA 0.05 (same k1), max abs", np.max(np.abs(Is - Iv)), 2e-3)
    )
    m, dx = _lines(22 * NM, 11 * NM, 88)
    Is = Imager(p, ANNULAR, (1, 88), dx).image(m)[0]
    Iv = Imager(p, ANNULAR, (1, 88), dx, vector=True).image(m)[0]
    out.append(
        check(
            "... while at NA 0.55 the vector correction is visible, max abs",
            np.max(np.abs(Is - Iv)),
            5e-3,
            ">=",
        )
    )
    return out


def convergence_checks() -> list[dict]:
    p = Pupil()
    out = []
    pitch, cdw = 44 * NM, 22 * NM

    def measure(nx, src, focus=60 * NM):
        m, dx = _lines(pitch, cdw, nx)
        I = Imager(p, src, (1, nx), dx, focus=focus).image(m)[0]
        return mt.cd(I, dx, 0.25, pitch / 2), mt.contrast(I)

    g = [measure(nx, ANNULAR) for nx in (22, 44, 88, 176, 704)]
    e = [abs(a[0] - g[-1][0]) for a in g[:-1]]
    out.append(check("grid refinement: CD error at 0.5 nm pixels vs 0.0625 nm [m]", e[2], 1e-11))
    out.append(
        check("... CD error falls from 2 nm to 0.25 nm pixels: e(0.25) / e(2)", e[3] / e[0], 0.1)
    )
    out.append(check("... contrast at 0.5 nm pixels vs 0.0625 nm", abs(g[2][1] - g[-1][1]), 1e-3))
    s = [measure(176, Source("annular", 0.8, 0.4, n=k)) for k in (9, 15, 25, 41, 121)]
    e = [abs(a[0] - s[-1][0]) for a in s[:-1]]
    out.append(check("source refinement: CD error with 15 points across vs 121 [m]", e[1], 0.1e-9))
    out.append(check("... CD error with 41 points across vs 121 [m]", e[3], 0.03e-9))
    out.append(check("... contrast with 15 points across vs 121", abs(s[1][1] - s[-1][1]), 1e-2))
    # tile size for an isolated line (circular convolution)
    cds = []
    for tile in (128, 256, 512, 2048):
        m = ob.isolated_line(22 * NM, tile * NM).mask(tile, 1, ob.RHO_TAN60)
        I = Imager(p, ANNULAR, (1, tile), NM).image(m)[0]
        cds.append(mt.cd(I, NM, 0.25, tile * NM / 2))
    e = [abs(c - cds[-1]) for c in cds[:-1]]
    out.append(
        check("isolated line: CD error from the periodic tile, 512 nm vs 2048 nm [m]", e[2], 0.1e-9)
    )
    out.append(check("... falls with tile size: e(512) / e(128)", e[2] / max(e[0], 1e-30), 0.5))
    m = ob.isolated_line(22 * NM, 128 * NM).mask(128, 1, ob.RHO_TAN60)
    Ip = Imager(p, ANNULAR, (1, 512), NM).image(ob.pad(m, 4)[1:2])[0]
    Ib = Imager(p, ANNULAR, (1, 512), NM).image(
        ob.isolated_line(22 * NM, 512 * NM).mask(512, 1, ob.RHO_TAN60)
    )[0]
    out.append(
        check(
            "padding a tile with clear field equals drawing the larger tile, max abs",
            np.max(np.abs(Ip - Ib)),
            1e-12,
        )
    )
    t = time.perf_counter()
    m2 = ob.elbow(20 * NM, 140 * NM, 256 * NM).mask(128, 128, ob.RHO_TAN60)
    Imager(p, ANNULAR, (128, 128), 2 * NM).image(m2)
    out.append(
        check(
            "runtime of a 128 x 128 image with 132 source points [s]", time.perf_counter() - t, 5.0
        )
    )
    return out


def contract_checks() -> list[dict]:
    out = []
    p = Pupil(na=0.55, mag_x=4, mag_y=8, obscuration=0.2)
    pat = ob.contacts(40 * NM, 18 * NM)
    wafer = pat.field(80, 80, 0.0)
    maskf = pat.field(80, 80, 0.0, scale=(4, 8))
    src = Source("quasar", 0.6, radius=0.2, n=15)
    Iw = imager_for(wafer, p, src).image(wafer.field)
    Im = imager_for(maskf, p, src).image(maskf.field)
    out.append(
        check(
            "anamorphic 4x/8x mask field gives the wafer-scale image, max abs",
            np.max(np.abs(Iw - Im)),
            1e-12,
        )
    )
    out.append(
        check(
            "mask pixel is 4x (x) and 8x (y) the wafer pixel, relative",
            abs(maskf.dx / wafer.dx - 4) + abs(maskf.dy / wafer.dy - 8),
            1e-12,
        )
    )
    bad = 0
    try:
        imager_for(pat.field(80, 80, 0.0, scale=4), p, src)
    except ValueError:
        bad += 1
    try:
        f = pat.field(80, 80, 0.0)
        f.wavelength = 193e-9
        imager_for(f, p, src)
    except ValueError:
        bad += 1
    try:
        MaskField(np.ones(4), NM, NM).validate()
    except ValueError:
        bad += 1
    try:
        AerialImage(-np.ones((2, 2)), NM).validate()
    except ValueError:
        bad += 1
    try:
        Pupil(na=1.2)
    except ValueError:
        bad += 1
    try:
        Source("disc", 1.3).points()
    except ValueError:
        bad += 1
    out.append(
        check(
            "wrong scale, wavelength, shape, negative intensity, NA > 1, sigma > 1 rejected (of 6)",
            bad,
            6,
            ">=",
        )
    )
    thr = Throughput()
    eng = ProjectionEngine(Pupil(), ANNULAR, throughput=thr)
    out.append(
        check(
            "engine satisfies the SolveEngine protocol",
            float(isinstance(eng, SolveEngine)),
            1,
            ">=",
        )
    )
    f = ob.lines(44 * NM, 22 * NM).field(88, 1, ob.RHO_TAN60, scale=4)
    a = eng.solve({"mask": f, "focus": [-40 * NM, 0.0, 40 * NM]})
    out.append(
        check(
            "solve returns a focus stack on the wafer grid: pixel [m] vs 0.5 nm",
            abs(a.pixel - 0.5 * NM) + abs(a.intensity.shape[0] - 3),
            1e-15,
        )
    )
    out.append(
        check(
            "dose calibration: exposure = dose x intensity, relative",
            float(np.max(np.abs(a.exposure / (thr.dose * a.intensity) - 1))),
            1e-14,
        )
    )
    a2 = eng.solve({"mask": f, "zernike": {2: 0.5 * NM}})
    a0 = eng.solve({"mask": f})
    out.append(
        check(
            "a wavefront passed to solve changes the image, max abs",
            np.max(np.abs(a2.intensity - a0.intensity)),
            1e-3,
            ">=",
        )
    )
    prod = np.prod([r["factor"] for r in thr.budget()])
    out.append(
        check(
            "throughput budget multiplies to the total transmission, relative",
            abs(prod / thr.transmission - 1),
            1e-12,
        )
    )
    out.append(
        check(
            "dose = irradiance x slit height / scan speed, relative",
            abs(thr.irradiance * thr.slit_height / thr.scan_speed / thr.dose - 1),
            1e-12,
        )
    )
    coarse = Imager(Pupil(), ANNULAR, (1, 8), 20 * NM)
    out.append(check("undersampled grid is flagged", float(not coarse.nyquist_ok), 1, ">="))
    return out


GROUPS = {
    "psf": psf_checks,
    "transfer": transfer_checks,
    "imaging": imaging_checks,
    "methods": method_checks,
    "aberrations": aberration_checks,
    "vector": vector_checks,
    "convergence": convergence_checks,
    "contract": contract_checks,
}


def run(groups: list[str] | None = None) -> list[dict]:
    rows: list[dict] = []
    for name in groups or GROUPS:
        for r in GROUPS[name]():
            rows.append({"group": name, **r})
    return rows
