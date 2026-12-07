"""Thin-mask (Kirchhoff) model: complex reflection map, defects and FFT diffraction.

The mask is described by one complex number per point,

``m(x, y) = r_clear + (r_abs - r_clear) c(x, y)``,

where ``c`` in [0, 1] is the absorber coverage of the pixel, ``r_clear`` the planar
reflection amplitude of the multilayer blank and ``r_abs`` that of absorber on blank,
both at the chief-ray angle and referred to the absorber top (the blank's through a
vacuum round trip of the absorber height). Topography effects (shadowing, the
angle dependence of the multilayer inside the grating) are absent by construction;
:mod:`euv_mask.rcwa` supplies them for line/space masks.

Diffraction of a periodic tile: with pixel-averaged samples ``m_{ij}`` the Fourier
coefficients are

``c_{pq} = (1 / N) sum_{ij} m_{ij} e^{-2 pi i (p (j + 1/2) / n_x + q (i + 1/2) / n_y)}``,

divided by ``sinc(p / n_x) sinc(q / n_y)`` to undo the pixel average. For a
line/space mask this reproduces the closed form ``(r_abs - r_clear) f sinc(p f)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .common.contracts import MaskField, Meta
from .layout import Layout, rasterize
from .multilayer import CRA, LAMBDA0, Absorber, MaskBlank, reflection


@dataclass(frozen=True)
class ThinMaskOptics:
    """The two complex numbers of a binary thin mask, and where they came from."""

    r_clear: complex
    r_abs: complex
    wavelength: float = LAMBDA0
    theta: float = CRA
    pol: str = "TE"

    @property
    def reflectance_clear(self) -> float:
        return abs(self.r_clear) ** 2

    @property
    def reflectance_abs(self) -> float:
        return abs(self.r_abs) ** 2

    @property
    def phase_shift(self) -> float:
        """Phase of the absorber relative to the clear mask [rad], in (-pi, pi]."""
        return float(np.angle(self.r_abs / self.r_clear))

    @property
    def relative_absorber(self) -> complex:
        """``r_abs / r_clear``: the mask normalised to a clear field of 1."""
        return self.r_abs / self.r_clear


def thin_optics(
    blank: MaskBlank | None = None,
    absorber: Absorber | None = None,
    theta: float = CRA,
    wavelength: float = LAMBDA0,
    pol: str = "TE",
) -> ThinMaskOptics:
    """Planar reflection amplitudes of blank and absorber-on-blank at ``theta``."""
    blank, absorber = blank or MaskBlank(), absorber or Absorber()
    k0 = 2 * np.pi / wavelength
    kx = k0 * np.sin(theta)
    st = blank.stack()
    r_c = complex(reflection(st, kx, wavelength, pol)) * np.exp(
        2j * k0 * np.cos(theta) * absorber.thickness
    )
    r_a = complex(reflection(st.on_top(*absorber.layers()), kx, wavelength, pol))
    return ThinMaskOptics(r_c, r_a, wavelength, theta, pol)


def mask_field(
    coverage: np.ndarray, optics: ThinMaskOptics, dx: float, dy: float, scale: float = 1.0
) -> MaskField:
    """``m = r_clear + (r_abs - r_clear) c`` as a :class:`MaskField`."""
    m = optics.r_clear + (optics.r_abs - optics.r_clear) * np.asarray(coverage, float)
    return MaskField(
        m.astype(complex),
        dx,
        dy,
        scale,
        optics.wavelength,
        optics.theta,
        optics.pol,
        Meta(fidelity="reduced", flags=["thin_mask"]),
    )


def from_layout(
    layout: Layout, optics: ThinMaskOptics, nx: int, ny: int, supersample: int = 8
) -> MaskField:
    cov = rasterize(layout, nx, ny, supersample)
    return mask_field(cov, optics, layout.width / nx, layout.height / ny, layout.scale)


# -------------------------------------------------------------------- defects
@dataclass(frozen=True)
class Defect:
    """A local Gaussian defect at ``(x, y)`` [m] with full width at half maximum ``fwhm``.

    * ``kind='phase'``: a bump (``height`` > 0) or pit (< 0) of the multilayer surface;
      the reflected wave gains the phase ``-2 k cos(theta) h(x, y)`` (a bump shortens
      the path) and, optionally, loses the amplitude fraction ``loss`` at the centre.
    * ``kind='amplitude'``: an absorbing particle; the amplitude is multiplied by
      ``1 - loss g(x, y)``.
    """

    kind: str
    x: float
    y: float
    fwhm: float
    height: float = 0.0  # [m], phase defects
    loss: float = 0.0  # amplitude fraction removed at the centre

    def profile(self, X: np.ndarray, Y: np.ndarray, width: float, height: float) -> np.ndarray:
        """Unit-peak Gaussian on the periodic tile."""
        dx = (X - self.x + width / 2) % width - width / 2
        dy = (Y - self.y + height / 2) % height - height / 2
        return np.exp(-4 * np.log(2) * (dx**2 + dy**2) / self.fwhm**2)


def apply_defects(mf: MaskField, defects: list[Defect]) -> MaskField:
    """A new :class:`MaskField` with the defects multiplied in."""
    ny, nx = mf.shape
    W, H = mf.size
    X, Y = np.meshgrid((np.arange(nx) + 0.5) * mf.dx, (np.arange(ny) + 0.5) * mf.dy)
    k0 = 2 * np.pi / mf.wavelength
    f = mf.field.copy()
    for d in defects:
        g = d.profile(X, Y, W, H)
        if d.kind == "phase":
            f = f * np.exp(-2j * k0 * np.cos(mf.theta) * d.height * g) * (1 - d.loss * g)
        elif d.kind == "amplitude":
            f = f * (1 - d.loss * g)
        else:
            raise ValueError("defect kind must be 'phase' or 'amplitude'")
    meta = Meta(fidelity=mf.meta.fidelity, flags=[*mf.meta.flags, f"defects:{len(defects)}"])
    return MaskField(f, mf.dx, mf.dy, mf.scale, mf.wavelength, mf.theta, mf.pol, meta)


# ---------------------------------------------------------------- diffraction
def diffraction(mf: MaskField, deconvolve_pixel: bool = True):
    """Fourier coefficients of the tile.

    Returns ``(p, q, c)`` with integer order indices ``p`` (x, length nx) and ``q``
    (y, length ny) in FFT order and ``c`` of shape (ny, nx). The order (p, q) leaves
    with direction cosines ``sin(theta) + p lambda / W`` and ``q lambda / H``.
    """
    f = np.asarray(mf.field)
    ny, nx = f.shape
    p = np.fft.fftfreq(nx, 1 / nx).round().astype(int)
    q = np.fft.fftfreq(ny, 1 / ny).round().astype(int)
    c = np.fft.fft2(f) / (nx * ny)
    c = c * np.exp(-1j * np.pi * p / nx)[None, :] * np.exp(-1j * np.pi * q / ny)[:, None]
    if deconvolve_pixel:
        c = c / (np.sinc(p / nx)[None, :] * np.sinc(q / ny)[:, None])
    return p, q, c


def line_space_orders(
    optics: ThinMaskOptics, fill: float, orders: np.ndarray, center: float = 0.5
) -> np.ndarray:
    """Closed-form coefficients of a line/space mask: absorber fraction ``fill`` of
    the period, line centred at ``center`` (fraction of the period)."""
    p = np.asarray(orders)
    c = (
        (optics.r_abs - optics.r_clear)
        * fill
        * np.sinc(p * fill)
        * np.exp(-2j * np.pi * p * center)
    )
    return c + np.where(p == 0, optics.r_clear, 0)


def efficiencies(c: np.ndarray, alpha: np.ndarray, beta: np.ndarray, theta: float) -> np.ndarray:
    """Power fraction of each order (0 for evanescent ones)."""
    g2 = 1 - alpha[None, :] ** 2 - beta[:, None] ** 2
    return np.where(g2 > 0, np.abs(c) ** 2 * np.sqrt(np.clip(g2, 0, None)) / np.cos(theta), 0.0)
