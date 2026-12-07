"""Image formation: coherent, partially coherent (Abbe), SOCS, vector, order sum.

Everything is at wafer scale on a periodic tile of ``ny x nx`` pixels of size
``dy x dx``. With ``M(f)`` the Fourier coefficients of the mask tile, a source point
``s`` (pupil units) tilts the illumination so that mask order ``f`` crosses the pupil
at ``f lambda / NA + s``:

``I(x) = sum_s w_s | sum_f P(f lambda / NA + s; z) M(f) exp(2 pi i f . x) |^2``

(the common tilt ``exp(2 pi i s . x NA / lambda)`` drops out of the modulus, so source
points need not lie on the frequency grid). With ``sum_s w_s = 1`` an open frame
images to ``sum_s w_s |P(s)|^2``, which is 1 for a clear pupil: intensities are in
units of the clear-field intensity.

Four evaluations of the same sum:

* :class:`Imager`: Abbe, one FFT per source point (``vector=True``: three field
  components per input polarisation);
* :meth:`Imager.socs`: eigen-decomposition of the source-pupil matrix (the
  transmission cross-coefficients) into coherent kernels, truncated;
* :func:`image_orders`: direct sum over the diffraction orders of a 1-D grating, no
  FFT and no raster;
* :func:`psf_radial`: direct quadrature of the point-spread function.

A grid with ``ny = 1`` is a 1-D calculation (lines along y).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import j0, j1

from .common.contracts import AerialImage, MaskField, Meta
from .pupil import Pupil
from .source import Source

POLARISATIONS = ("x", "y", "unpolarised")


def pupil_grid(pupil: Pupil, nx: int, ny: int, dx: float, dy: float):
    """Pupil coordinates ``(U, V)`` of the FFT frequencies of the wafer grid."""
    s = pupil.wavelength / pupil.na
    return np.meshgrid(np.fft.fftfreq(nx, dx) * s, np.fft.fftfreq(ny, dy) * s)


def _vector_factors(pupil: Pupil, U, V, radiometric: bool):
    """Image-side field components for x- and y-polarised input.

    A ray with direction cosines ``(a, b, g)`` keeps its s-component and turns its
    p-component with the ray: ``E = [[1 - a^2/(1+g), -ab/(1+g)], [-ab/(1+g),
    1 - b^2/(1+g)], [-a, -b]] (Ex, Ey)``. ``radiometric`` multiplies by ``g^(-1/2)``,
    the aplanatic factor of a reduction system with a paraxial object side.
    """
    a, b = pupil.na * U, pupil.na * V
    g = np.sqrt(np.clip(1 - a**2 - b**2, 1e-12, None))
    r = g**-0.5 if radiometric else 1.0
    fx = (r * (1 - a**2 / (1 + g)), r * (-a * b / (1 + g)), r * (-a))
    fy = (r * (-a * b / (1 + g)), r * (1 - b**2 / (1 + g)), r * (-b))
    return fx, fy


@dataclass
class Imager:
    """Partially coherent imaging of a periodic tile (Abbe source integration)."""

    pupil: Pupil
    source: Source
    shape: tuple[int, int]  # (ny, nx)
    dx: float
    dy: float | None = None
    focus: float = 0.0
    vector: bool = False
    polarisation: str = "unpolarised"
    radiometric: bool = True

    def __post_init__(self) -> None:
        self.dy = self.dx if self.dy is None else self.dy
        if self.polarisation not in POLARISATIONS:
            raise ValueError(f"polarisation must be one of {POLARISATIONS}")
        ny, nx = self.shape
        self.U, self.V = pupil_grid(self.pupil, nx, ny, self.dx, self.dy)
        self.sx, self.sy, self.w = self.source.points()
        self._cache: dict = {}

    # ------------------------------------------------------------ sampling
    @property
    def nyquist_ok(self) -> bool:
        """True when the grid carries every frequency the pupil can pass."""
        lim = (1 + self.source.sigma_max) * self.pupil.na / self.pupil.wavelength
        ny, nx = self.shape
        return bool(0.5 / self.dx >= lim and (ny == 1 or 0.5 / self.dy >= lim))

    def transfer(self, i: int) -> np.ndarray:
        """Scalar pupil seen by the mask spectrum for source point ``i``."""
        return self.pupil.value(self.U + self.sx[i], self.V + self.sy[i], self.focus)

    def _components(self, i: int) -> list[np.ndarray]:
        """Transfer functions whose images add in intensity (weights included)."""
        P = self.transfer(i)
        if not self.vector:
            return [P]
        fx, fy = _vector_factors(
            self.pupil, self.U + self.sx[i], self.V + self.sy[i], self.radiometric
        )
        if self.polarisation == "x":
            return [P * c for c in fx]
        if self.polarisation == "y":
            return [P * c for c in fy]
        return [P * c / np.sqrt(2) for c in (*fx, *fy)]

    @property
    def clear_field(self) -> float:
        """Image of an open frame (the normalisation of vector images)."""
        key = "clear"
        if key not in self._cache:
            tot = 0.0
            for i, w in enumerate(self.w):
                tot += w * sum(abs(c[0, 0]) ** 2 for c in self._components(i))
            self._cache[key] = float(tot)
        return self._cache[key]

    # -------------------------------------------------------------- images
    def image(self, mask: np.ndarray) -> np.ndarray:
        """Intensity (ny, nx); clear field = 1 for a clear pupil."""
        mask = np.asarray(mask)
        if mask.shape != tuple(self.shape):
            raise ValueError(f"mask shape {mask.shape} != imager shape {self.shape}")
        Mh = np.fft.fft2(mask)
        I = np.zeros(self.shape)
        for i, w in enumerate(self.w):
            for T in self._components(i):
                I += w * np.abs(np.fft.ifft2(T * Mh)) ** 2
        return I / self.clear_field if self.vector else I

    def coherent_field(self, mask: np.ndarray, i: int = 0) -> np.ndarray:
        """Complex scalar image field for source point ``i`` (tilt removed)."""
        return np.fft.ifft2(self.transfer(i) * np.fft.fft2(mask))

    def adjoint(self, mask: np.ndarray, g: np.ndarray) -> np.ndarray:
        """``sum_s w_s F^-1[conj(P_s) F[g E_s]]``: ``dL/d conj(m)`` for ``g = dL/dI``
        (scalar model), so that ``dL/dc = 2 Re(conj(rho - 1) adjoint)``."""
        Mh = np.fft.fft2(mask)
        out = np.zeros(self.shape, complex)
        for i, w in enumerate(self.w):
            P = self.transfer(i)
            out += w * np.fft.ifft2(np.conj(P) * np.fft.fft2(g * np.fft.ifft2(P * Mh)))
        return out

    def aerial(self, mask: np.ndarray, dose: float | None = None) -> AerialImage:
        flags = ["vector" if self.vector else "scalar", f"source_points:{self.w.size}"]
        if not self.nyquist_ok:
            flags.append("undersampled")
        out = AerialImage(
            self.image(mask),
            self.dx,
            True,
            Meta(fidelity="medium", valid=self.nyquist_ok, flags=flags),
            pixel_y=self.dy,
            focus=np.array([self.focus]),
            dose=dose,
            wavelength=self.pupil.wavelength,
        )
        out.validate()
        return out

    # ---------------------------------------------------------------- SOCS
    def socs(self, kernels: int | None = None, tol: float = 0.0) -> SOCS:
        """Coherent-kernel decomposition (scalar model).

        Rows of ``A[s, f] = sqrt(w_s) P(f + s)`` restricted to the frequencies any
        source point can pass; ``A = U S V^H`` gives ``I = sum_k S_k^2 |F^-1[V_k M]|^2``.
        """
        if self.vector:
            raise ValueError("SOCS is implemented for the scalar model")
        r2 = self.U**2 + self.V**2
        sup = np.flatnonzero(r2.ravel() <= (1 + self.source.sigma_max + 1e-9) ** 2)
        A = np.empty((self.w.size, sup.size), complex)
        for i, w in enumerate(self.w):
            A[i] = np.sqrt(w) * self.transfer(i).ravel()[sup]
        _, S, Vh = np.linalg.svd(A, full_matrices=False)
        lam = S**2
        keep = lam.size if kernels is None else min(kernels, lam.size)
        if tol:
            keep = min(keep, int(np.searchsorted(-lam / lam[0], -tol)) or 1)
        return SOCS(self.shape, sup, Vh[:keep], lam[:keep], lam)


@dataclass
class SOCS:
    """Sum of coherent systems: ``I = sum_k lam_k |F^-1[phi_k M]|^2``."""

    shape: tuple[int, int]
    support: np.ndarray  # flat indices of the retained frequencies
    kernels: np.ndarray  # (K, n_support)
    weights: np.ndarray  # (K,)
    spectrum: np.ndarray  # all eigenvalues

    @property
    def captured(self) -> float:
        """Fraction of the TCC trace carried by the retained kernels."""
        return float(self.weights.sum() / self.spectrum.sum())

    def image(self, mask: np.ndarray) -> np.ndarray:
        Mh = np.fft.fft2(mask).ravel()[self.support]
        I = np.zeros(self.shape)
        buf = np.zeros(self.shape[0] * self.shape[1], complex)
        for lam, phi in zip(self.weights, self.kernels, strict=True):
            buf[:] = 0
            buf[self.support] = phi * Mh
            I += lam * np.abs(np.fft.ifft2(buf.reshape(self.shape))) ** 2
        return I

    def kernel_image(self, k: int) -> np.ndarray:
        """Kernel ``k`` in real space (centred)."""
        buf = np.zeros(self.shape[0] * self.shape[1], complex)
        buf[self.support] = self.kernels[k]
        return np.fft.fftshift(np.fft.ifft2(buf.reshape(self.shape)))


# --------------------------------------------------------------- order sum
def grating_orders(pitch: float, cd: float, rho: complex = 0.0, n_max: int = 40):
    """Fourier coefficients ``c_n`` of a line of width ``cd`` (amplitude ``rho``)
    centred at ``x = pitch / 2`` in a clear period."""
    n = np.arange(-n_max, n_max + 1)
    d = cd / pitch
    c = (rho - 1) * d * np.sinc(n * d) * np.exp(-1j * np.pi * n)
    c[n == 0] += 1
    return n, c


def image_orders(
    pupil: Pupil,
    source: Source,
    pitch: float,
    n,
    c,
    x,
    focus: float = 0.0,
    vector: bool = False,
    polarisation: str = "unpolarised",
    radiometric: bool = True,
) -> np.ndarray:
    """Image of a 1-D grating (lines along y) by direct summation of its orders."""
    n, c, x = np.asarray(n), np.asarray(c), np.asarray(x, float)
    u = n * pupil.wavelength / (pitch * pupil.na)
    ph = np.exp(2j * np.pi * np.outer(n, x) / pitch)
    sx, sy, w = source.points()
    I = np.zeros(x.size)
    clear = 0.0
    for a, b, wi in zip(sx, sy, w, strict=True):
        P = pupil.value(u + a, np.full(u.shape, b), focus) * c
        if not vector:
            I += wi * np.abs(P @ ph) ** 2
            continue
        fx, fy = _vector_factors(pupil, u + a, np.full(u.shape, b), radiometric)
        comps = {"x": [(f, 1.0) for f in fx], "y": [(f, 1.0) for f in fy]}.get(
            polarisation, [(f, 0.5) for f in (*fx, *fy)]
        )
        P0 = pupil.value(np.array([a]), np.array([b]), focus)
        f0x, f0y = _vector_factors(pupil, np.array([a]), np.array([b]), radiometric)
        c0 = {"x": [(f, 1.0) for f in f0x], "y": [(f, 1.0) for f in f0y]}.get(
            polarisation, [(f, 0.5) for f in (*f0x, *f0y)]
        )
        for f, k in comps:
            I += wi * k * np.abs((P * f) @ ph) ** 2
        clear += wi * sum(k * abs(P0[0] * np.atleast_1d(f)[0]) ** 2 for f, k in c0)
    return I / clear if vector else I


# --------------------------------------------------------------------- PSF
def psf(pupil: Pupil, n: int = 512, dx: float | None = None, focus: float = 0.0):
    """Point-spread function by FFT: ``(x [m], |h|^2)`` normalised to the peak of the
    unaberrated, unobscured pupil of the same aperture (so the peak is the Strehl
    ratio times the squared transmitted fraction)."""
    dx = dx or pupil.wavelength / pupil.na / 16
    U, V = pupil_grid(pupil, n, n, dx, dx)
    h = np.fft.fftshift(np.fft.ifft2(pupil.value(U, V, focus)))
    ref = np.count_nonzero(U**2 + V**2 <= 1) / n**2
    x = (np.arange(n) - n // 2) * dx
    return x, np.abs(h) ** 2 / ref**2


def psf_radial(pupil: Pupil, r, focus: float = 0.0, n_rho: int = 400) -> np.ndarray:
    """Radial PSF of a rotationally symmetric pupil by Gauss-Legendre quadrature of
    ``2 int P(rho) J0(2 pi NA r rho / lambda) rho d rho`` (peak 1 for a clear pupil)."""
    x, w = np.polynomial.legendre.leggauss(n_rho)
    lo = pupil.obscuration
    rho = lo + (1 - lo) * 0.5 * (x + 1)
    wr = (1 - lo) * 0.5 * w
    P = pupil.value(rho, np.zeros_like(rho), focus)
    arg = 2 * np.pi * pupil.na / pupil.wavelength * np.outer(np.atleast_1d(r), rho)
    return np.abs(2 * (j0(arg) * (P * rho * wr)).sum(axis=1)) ** 2


def airy(pupil: Pupil, r, obscuration: float | None = None) -> np.ndarray:
    """Closed-form in-focus PSF of a clear (or annular) circular pupil."""
    e = pupil.obscuration if obscuration is None else obscuration
    v = 2 * np.pi * pupil.na / pupil.wavelength * np.atleast_1d(np.asarray(r, float))
    v = np.where(v == 0, 1e-12, v)
    return (2 * j1(v) / v - e**2 * 2 * j1(e * v) / (e * v if e else 1.0)) ** 2


AIRY_FIRST_ZERO = 3.8317059702075125 / (2 * np.pi)  # 0.6098 lambda / NA


# --------------------------------------------------------------------- MTF
def mtf_disc(nu) -> np.ndarray:
    """Incoherent MTF of a clear circular pupil; ``nu`` in units of ``NA / lambda``
    (cut-off at 2)."""
    s = np.clip(np.abs(np.asarray(nu, float)) / 2, 0, 1)
    return 2 / np.pi * (np.arccos(s) - s * np.sqrt(1 - s**2))


def otf(pupil: Pupil, nu, focus: float = 0.0, n: int = 801, axis: str = "x") -> np.ndarray:
    """Incoherent OTF ``int P(q + nu/2) conj(P(q - nu/2)) dq`` / (clear-disc area),
    by direct quadrature on an ``n x n`` grid."""
    g = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(g, g)
    da = (g[1] - g[0]) ** 2
    out = np.empty(np.size(nu), complex)
    for i, v in enumerate(np.atleast_1d(nu)):
        hx, hy = (v / 2, 0.0) if axis == "x" else (0.0, v / 2)
        out[i] = (
            np.sum(pupil.value(X + hx, Y + hy, focus) * np.conj(pupil.value(X - hx, Y - hy, focus)))
            * da
        )
    return out / np.pi


def modulation_transfer(
    pupil: Pupil, source: Source, nu, focus: float = 0.0, depth: float = 0.02
) -> np.ndarray:
    """Image modulation / object modulation of a weak sinusoidal amplitude grating
    ``1 + depth cos(2 pi nu x NA / lambda)`` under partially coherent light: the
    system's linear transfer function for intensity modulation."""
    sx, sy, w = source.points()
    out = np.empty(np.size(nu))
    for i, v in enumerate(np.atleast_1d(nu)):
        P0 = pupil.value(sx, sy, focus)
        Pp = pupil.value(sx + v, sy, focus)
        Pm = pupil.value(sx - v, sy, focus)
        dc = np.sum(w * np.abs(P0) ** 2)
        # first harmonic of |P0 + (d/2)(Pp e^{i} + Pm e^{-i})|^2
        h1 = np.sum(w * (np.conj(P0) * Pp + P0 * np.conj(Pm))) * depth / 2
        # no zero order reaches the image (dark field): the ratio is undefined
        out[i] = 2 * abs(h1) / dc / (2 * depth) if dc > 0 else np.nan
    return out


# -------------------------------------------------------------- interfaces
def imager_for(field: MaskField, pupil: Pupil, source: Source, **kw) -> Imager:
    """Imager on the wafer grid of a mask field.

    A field drawn at ``scale = 1`` is already in wafer dimensions; any other scale
    must equal the projector's magnification, which is what converts it."""
    field.validate()
    sx, sy = field.scales
    if (sx, sy) == (1.0, 1.0):
        dx, dy = field.dx, field.dy
    else:
        if not (np.isclose(sx, pupil.mag_x) and np.isclose(sy, pupil.mag_y)):
            raise ValueError(
                f"mask drawn at scale ({sx}, {sy}) but the projector reduces by "
                f"({pupil.mag_x}, {pupil.mag_y})"
            )
        dx, dy = field.dx / pupil.mag_x, field.dy / pupil.mag_y
    if not np.isclose(field.wavelength, pupil.wavelength, rtol=1e-6):
        raise ValueError("mask field and pupil use different wavelengths")
    return Imager(pupil, source, np.asarray(field.field).shape, dx, dy, **kw)
