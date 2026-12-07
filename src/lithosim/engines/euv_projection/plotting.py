"""Figures for the projection engine.

Colour use: a fixed colour per series within a figure, a one-hue ramp for intensity,
a two-hue map with a neutral middle for signed quantities (wavefront, CD error), text
in neutral inks.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from . import imaging as im  # noqa: E402
from .zernike import NAMES  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
RAMP = LinearSegmentedColormap.from_list(
    "blue_ramp", ["#f4f8fe", "#c9defa", "#8dbaf2", "#4f95e6", "#257de0", "#16549c", "#0c335f"]
)
DIVERGING = LinearSegmentedColormap.from_list(
    "diverging", ["#16549c", "#8dbaf2", "#ededed", "#f9a36c", "#8f3a10"]
)
TEXT2 = "#666666"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bdbdbd",
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8,
        "font.size": 10,
        "legend.frameon": False,
    }
)


def save(fig, path: Path | str, dpi: int = 130) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _circle(ax, r=1.0, **kw):
    t = np.linspace(0, 2 * np.pi, 241)
    ax.plot(r * np.cos(t), r * np.sin(t), **{"color": "#555555", "lw": 1, **kw})


def zernike_label(j: int) -> str:
    return f"Z{j} {NAMES.get(j, '')}".strip()


def pupil_plot(pupil, source, n: int = 201, fig=None):
    """Pupil transmission with the source points, and the wavefront error."""
    fig = fig or plt.figure(figsize=(10.5, 4.3))
    a, b = fig.subplots(1, 2)
    g = np.linspace(-1, 1, n)
    U, V = np.meshgrid(g, g)
    A = pupil.amplitude(U, V) ** 2
    a.imshow(
        np.where(U**2 + V**2 <= 1, A, np.nan),
        extent=[-1, 1, -1, 1],
        origin="lower",
        cmap="Greys_r",
        vmin=-0.6,
        vmax=1.6,
    )
    _circle(a)
    if pupil.obscuration:
        _circle(a, pupil.obscuration)
    sx, sy, _ = source.points()
    a.scatter(sx, sy, s=7, color=SERIES[1], lw=0, label=f"source points ({sx.size})")
    a.set_title(f"Pupil (NA {pupil.na:g}) and source", loc="left")
    a.legend(loc="upper right", fontsize=8)
    W = np.where(A > 0, pupil.wavefront(U, V), np.nan) * 1e9
    lim = max(float(np.nanmax(np.abs(W))), 1e-3)
    m = b.imshow(
        W, extent=[-1, 1, -1, 1], origin="lower", cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim)
    )
    _circle(b)
    fig.colorbar(m, ax=b, label="wavefront error [nm]", shrink=0.85)
    b.set_title(f"Wavefront: {pupil.rms * 1e9:.2f} nm rms, Strehl {pupil.strehl():.3f}", loc="left")
    for ax in (a, b):
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xlabel(r"$u = f_x \lambda$ / NA")
        ax.set_ylabel(r"$v$")
    fig.tight_layout()
    return fig


def psf_plot(pupils: dict, r_max: float = 2.5, fig=None):
    """Radial point-spread functions (``pupils``: label -> Pupil), linear and log."""
    fig = fig or plt.figure(figsize=(10.5, 3.6))
    a, b = fig.subplots(1, 2)
    for k, (label, p) in enumerate(pupils.items()):
        r = np.linspace(0, r_max, 600) * p.wavelength / p.na
        h = im.psf_radial(p, r)
        for ax in (a, b):
            ax.plot(r * p.na / p.wavelength, h, color=SERIES[k % len(SERIES)], lw=2, label=label)
    for ax in (a, b):
        ax.axvline(im.AIRY_FIRST_ZERO, color="#bdbdbd", lw=1)
        ax.set_xlabel(r"radius [$\lambda$/NA]")
    a.text(im.AIRY_FIRST_ZERO + 0.04, 0.9, r"0.61 $\lambda$/NA", color=TEXT2, fontsize=8)
    a.set_ylabel("intensity (clear pupil peak = 1)")
    a.set_title("Point-spread function", loc="left")
    a.legend(fontsize=8)
    b.set_yscale("log")
    b.set_ylim(1e-6, 1.5)
    b.set_title("Same, logarithmic", loc="left")
    fig.tight_layout()
    return fig


def mtf_plot(curves: dict, fig=None):
    """Modulation transfer against spatial frequency (``curves``: label -> (nu, mtf))."""
    fig = fig or plt.figure(figsize=(6.4, 3.8))
    ax = fig.subplots()
    for k, (label, (nu, m)) in enumerate(curves.items()):
        ax.plot(nu, m, color=SERIES[k % len(SERIES)], lw=2, label=label)
    ax.set_xlabel(r"spatial frequency [NA/$\lambda$]  (pitch = $\lambda$/NA divided by this)")
    ax.set_ylabel("modulation transfer")
    ax.set_title("Transfer of a weak grating", loc="left")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def image_plot(B: dict, tf: dict, fig=None):
    """Mask and image at nominal focus (2-D), or mask and image profiles (1-D)."""
    aerial, cut, thr = tf["aerial"], B["cut"], tf["threshold"]
    i0 = int(np.argmin(np.abs(aerial.focus)))
    I = aerial.intensity[i0]
    ny, nx = I.shape
    Wx, Wy = nx * aerial.pixel * 1e9, ny * aerial.pixel_y * 1e9
    x = (np.arange(nx) + 0.5) * aerial.pixel * 1e9
    if ny == 1:
        fig = fig or plt.figure(figsize=(8.6, 3.8))
        ax = fig.subplots()
        ax.fill_between(
            x,
            0,
            np.abs(B["mask"].field[0]) ** 2,
            color="#e3e3e3",
            lw=0,
            label="mask reflectance (relative)",
        )
        ks = np.unique(np.linspace(i0, aerial.focus.size - 1, 4).astype(int))
        for k, j in enumerate(ks):
            ax.plot(
                x,
                aerial.intensity[j][0],
                color=RAMP(0.95 - 0.22 * k),
                lw=2,
                label=f"image, focus {aerial.focus[j] * 1e9:+.0f} nm",
            )
        ax.axhline(thr, color=SERIES[1], lw=1, ls="--", label=f"threshold {thr:.3f}")
        ax.set_xlabel("x [nm, wafer]")
        ax.set_ylabel("intensity (clear field = 1)")
        ax.set_title(f"Aerial image of {B['pattern'].name}", loc="left")
        ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
        fig.tight_layout()
        return fig
    fig = fig or plt.figure(figsize=(11, 4.4))
    a, b = fig.subplots(1, 2)
    a.imshow(
        np.abs(B["mask"].field) ** 2,
        extent=[0, Wx, 0, Wy],
        origin="lower",
        cmap="Greys_r",
        vmin=0,
        vmax=1,
    )
    a.set_title("Mask reflectance (wafer scale)", loc="left")
    m = b.imshow(I, extent=[0, Wx, 0, Wy], origin="lower", cmap=RAMP, vmin=0)
    b.contour(
        x,
        (np.arange(ny) + 0.5) * aerial.pixel_y * 1e9,
        I,
        [thr],
        colors=[SERIES[1]],
        linewidths=1.4,
    )
    b.axhline(cut["y"] * Wy, color="#555555", lw=0.8, ls=":")
    fig.colorbar(m, ax=b, label="intensity (clear field = 1)", shrink=0.85)
    b.set_title("Aerial image, printed contour (orange)", loc="left")
    for ax in (a, b):
        ax.grid(False)
        ax.set_xlabel("x [nm, wafer]")
        ax.set_ylabel("y [nm, wafer]")
    fig.tight_layout()
    return fig


def focus_plot(B: dict, tf: dict, fig=None):
    """Through-focus image cut, CD and NILS against focus."""
    fig = fig or plt.figure(figsize=(12, 3.7))
    a, b, c = fig.subplots(1, 3)
    aerial, t = tf["aerial"], tf["table"]
    f = aerial.focus * 1e9
    L = tf["profiles"].shape[1] * aerial.pixel * 1e9
    m = a.imshow(
        tf["profiles"], extent=[0, L, f[0], f[-1]], origin="lower", aspect="auto", cmap=RAMP, vmin=0
    )
    a.contour(
        (np.arange(tf["profiles"].shape[1]) + 0.5) * aerial.pixel * 1e9,
        f,
        tf["profiles"],
        [tf["threshold"]],
        colors=[SERIES[1]],
        linewidths=1.2,
    )
    fig.colorbar(m, ax=a, label="intensity")
    a.grid(False)
    a.set_xlabel("x [nm]")
    a.set_ylabel("focus [nm]")
    a.set_title("Image through focus", loc="left")
    tgt = B["cut"]["target"] * 1e9
    tol = float(B["cfg"]["imaging"]["tolerance"])
    b.axhspan(tgt * (1 - tol), tgt * (1 + tol), color="#ededed", lw=0, label=f"±{tol:.0%}")
    b.plot(f, t["cd"] * 1e9, color=SERIES[0], lw=2, label="CD at nominal dose")
    b.set_xlabel("focus [nm]")
    b.set_ylabel("CD [nm]")
    b.set_title("CD through focus", loc="left")
    b.legend(fontsize=8)
    c.plot(f, t["nils"], color=SERIES[0], lw=2, label="NILS")
    c.plot(f, t["contrast"], color=SERIES[1], lw=2, label="contrast")
    c.set_xlabel("focus [nm]")
    c.set_title("NILS and contrast", loc="left")
    c.set_ylim(0, None)
    c.legend(fontsize=8)
    fig.tight_layout()
    return fig


def window_plot(fem, fig=None):
    """Bossung curves, the in-spec region and exposure latitude against DOF."""
    fig = fig or plt.figure(figsize=(12, 3.7))
    a, b, c = fig.subplots(1, 3)
    f = fem.focus * 1e9
    idx = np.unique(np.linspace(0, fem.dose.size - 1, 7).astype(int))
    for k, j in enumerate(idx):
        a.plot(
            f,
            fem.cd[:, j] * 1e9,
            color=RAMP(0.3 + 0.7 * k / max(len(idx) - 1, 1)),
            lw=1.8,
            label=f"{fem.dose[j]:.2f}",
        )
    t = fem.target * 1e9
    a.axhspan(t * (1 - fem.tolerance), t * (1 + fem.tolerance), color="#ededed", lw=0)
    a.set_xlabel("focus [nm]")
    a.set_ylabel("CD [nm]")
    a.set_title("Bossung curves (relative dose)", loc="left")
    a.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    err = (fem.cd - fem.target) / fem.target * 100
    lim = 3 * fem.tolerance * 100
    m = b.pcolormesh(
        f,
        fem.dose,
        np.clip(err, -lim, lim).T,
        cmap=DIVERGING,
        norm=TwoSlopeNorm(0, -lim, lim),
        shading="auto",
    )
    lo, hi = fem.dose_limits()
    b.plot(f, lo, color="#333333", lw=1.2)
    b.plot(f, hi, color="#333333", lw=1.2)
    fig.colorbar(m, ax=b, label="CD error [%]")
    b.grid(False)
    b.set_xlabel("focus [nm]")
    b.set_ylabel("relative dose")
    b.set_title(f"Process window (±{fem.tolerance:.0%} CD)", loc="left")
    w = fem.window()
    c.plot(w["dof"] * 1e9, w["latitude"] * 100, color=SERIES[0], lw=2)
    c.set_xlabel("depth of focus [nm]")
    c.set_ylabel("exposure latitude [%]")
    c.set_title("Latitude against depth of focus", loc="left")
    c.set_ylim(0, None)
    fig.tight_layout()
    return fig


def throughput_plot(thr, fig=None):
    """Power remaining after each element of the optical chain."""
    fig = fig or plt.figure(figsize=(7.2, 3.4))
    ax = fig.subplots()
    rows = thr.budget()
    names = [r["element"] for r in rows][::-1]
    p = [r["power_W"] for r in rows][::-1]
    ax.barh(names, p, color=SERIES[0], height=0.6)
    for y, v in enumerate(p):
        ax.text(v * 1.12, y, f"{v:.3g} W", va="center", fontsize=8, color="#333333")
    ax.set_xscale("log")
    ax.set_xlim(min(p) / 2, max(p) * 6)
    ax.set_xlabel("in-band power [W]")
    ax.set_title(f"Throughput: {thr.transmission * 100:.2f} % reaches the wafer", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def kernels_plot(socs, dx: float, n: int = 4, half_nm: float = 80.0, fig=None):
    """The first SOCS kernels in real space and the eigenvalue spectrum."""
    fig = fig or plt.figure(figsize=(12, 2.9))
    axs = fig.subplots(1, n + 1)
    ny, nx = socs.shape
    for k in range(n):
        ax = axs[k]
        if k >= socs.weights.size:
            ax.axis("off")
            continue
        K = np.abs(socs.kernel_image(k))
        h = int(half_nm * 1e-9 / dx)
        cy, cx = ny // 2, nx // 2
        ax.imshow(
            K[max(cy - h, 0) : cy + h, max(cx - h, 0) : cx + h],
            cmap=RAMP,
            extent=[-half_nm, half_nm, -half_nm, half_nm],
        )
        ax.set_title(
            f"kernel {k + 1}: {socs.weights[k] / socs.spectrum.sum():.1%}", loc="left", fontsize=9
        )
        ax.grid(False)
        ax.set_xlabel("x [nm]")
    ax = axs[-1]
    ax.semilogy(
        np.arange(1, socs.spectrum.size + 1),
        socs.spectrum / socs.spectrum.sum(),
        color=SERIES[0],
        lw=2,
    )
    ax.set_ylim(1e-6, 1)
    ax.set_xlabel("kernel")
    ax.set_title("eigenvalue / trace", loc="left", fontsize=9)
    fig.tight_layout()
    return fig


def scene3d(pupil, aerial, threshold: float | None = None, fig=None):
    """3-D view of the image side: the wavefront error over the exit pupil (top), the
    cone of rays converging at the numerical aperture, and the aerial image on the
    wafer plane. The cone angle is to scale; wavefront and image heights are not."""
    fig = fig or plt.figure(figsize=(6.8, 6.2))
    ax = fig.add_subplot(projection="3d")
    I = (
        aerial.intensity
        if aerial.intensity.ndim == 2
        else aerial.intensity[int(np.argmin(np.abs(aerial.focus)))]
    )
    ny, nx = I.shape
    if ny == 1:
        I = np.repeat(I, max(nx // 2, 2), axis=0)
        ny = I.shape[0]
    half = 1.0
    X, Y = np.meshgrid(np.linspace(-half, half, nx), np.linspace(-half, half, ny))
    st = max(1, nx // 80), max(1, ny // 80)
    ax.plot_surface(
        X,
        Y,
        0.35 * I / max(I.max(), 1e-9),
        cmap=RAMP,
        rstride=st[1],
        cstride=st[0],
        linewidth=0,
        antialiased=False,
    )
    Hc = half / np.tan(np.arcsin(pupil.na))  # cone height for the true half-angle
    Hc = min(Hc, 3.2)
    R = Hc * np.tan(np.arcsin(pupil.na))
    g = np.linspace(-1, 1, 61)
    U, V = np.meshgrid(g, g)
    A = pupil.amplitude(U, V)
    Wf = pupil.wavefront(U, V)
    lim = max(float(np.max(np.abs(Wf[A > 0]))) if (A > 0).any() else 0.0, 1e-12)
    Z = np.where(A > 0, Hc + 0.25 * Wf / lim * (pupil.rms > 0), np.nan)
    col = DIVERGING(0.5 + 0.5 * np.nan_to_num(Wf / lim))
    col[..., 3] = np.where(A > 0, 0.9, 0.0)
    ax.plot_surface(
        R * U,
        R * V,
        Z,
        facecolors=col,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=False,
        shade=False,
    )
    for t in np.linspace(0, 2 * np.pi, 13)[:-1]:
        ax.plot(
            [R * np.cos(t), 0], [R * np.sin(t), 0], [Hc, 0.36], color=SERIES[1], lw=0.8, alpha=0.7
        )
        if pupil.obscuration:
            e = pupil.obscuration
            ax.plot(
                [e * R * np.cos(t), 0],
                [e * R * np.sin(t), 0],
                [Hc, 0.36],
                color="#999999",
                lw=0.6,
                alpha=0.7,
            )
    ax.set_xlim(-max(R, half), max(R, half))
    ax.set_ylim(-max(R, half), max(R, half))
    ax.set_zlim(0, Hc + 0.3)
    ax.set_box_aspect((1, 1, (Hc + 0.3) / (2 * max(R, half))))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(
        f"Exit pupil (wavefront {pupil.rms * 1e9:.2f} nm rms), NA {pupil.na:g} cone "
        f"({np.degrees(np.arcsin(pupil.na)):.0f}° half-angle), aerial image",
        loc="left",
        fontsize=9,
    )
    ax.view_init(elev=22, azim=-58)
    return fig


def focus_stack3d(aerial, row: int = 0, fig=None):
    """The image cut as a surface over (x, focus)."""
    fig = fig or plt.figure(figsize=(6.8, 5.2))
    ax = fig.add_subplot(projection="3d")
    S = aerial.intensity[:, row, :]
    x = (np.arange(S.shape[1]) + 0.5) * aerial.pixel * 1e9
    X, F = np.meshgrid(x, aerial.focus * 1e9)
    ax.plot_surface(
        X,
        F,
        S,
        cmap=RAMP,
        linewidth=0,
        antialiased=True,
        rstride=1,
        cstride=max(1, S.shape[1] // 100),
    )
    ax.set_xlabel("x [nm]")
    ax.set_ylabel("focus [nm]")
    ax.set_zlabel("intensity")
    ax.set_title("Aerial image through focus", loc="left", fontsize=10)
    ax.view_init(elev=30, azim=-60)
    return fig
