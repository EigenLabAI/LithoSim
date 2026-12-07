"""Figures for the mask engine.

Colour use: one fixed colour per mask model and per polarisation in every figure,
a one-hue ramp for magnitudes, a two-hue map with a neutral middle for phase, text
in neutral inks.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
MODEL = {"rigorous": SERIES[0], "hopkins": SERIES[1], "kirchhoff": SERIES[2]}
MODEL_LABEL = {
    "rigorous": "rigorous (RCWA per source point)",
    "hopkins": "RCWA at the chief ray only",
    "kirchhoff": "thin mask (Kirchhoff)",
}
POL = {"TE": SERIES[6], "TM": SERIES[3], "avg": "#555555"}
STAGE = {"target": "#555555", "none": SERIES[4], "opc": SERIES[0], "ilt": SERIES[1]}
MATERIAL = {
    "Si": "#dbe9fb",
    "Mo": "#7fa8dc",
    "Ru": "#f2a600",
    "absorber": "#444444",
    "substrate": "#e9e9e9",
}
RAMP = LinearSegmentedColormap.from_list(
    "blue_ramp", ["#f4f8fe", "#c9defa", "#8dbaf2", "#4f95e6", "#257de0", "#16549c", "#0c335f"]
)
PHASE = LinearSegmentedColormap.from_list(
    "phase", ["#16549c", "#8dbaf2", "#ededed", "#f9a36c", "#8f3a10"]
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


def blank_plot(theta_deg, R, wavelength_nm, R_wl, cra_deg: float = 6.0, fig=None):
    """Reflectance of the blank against angle (TE, TM) and wavelength."""
    fig = fig or plt.figure(figsize=(11, 3.6))
    a, b = fig.subplots(1, 2)
    for pol in ("TE", "TM"):
        a.plot(theta_deg, R[pol] * 100, color=POL[pol], lw=2, label=pol)
    a.axvline(cra_deg, color="#bdbdbd", lw=1)
    a.text(cra_deg + 0.3, 3, "chief ray", color=TEXT2, fontsize=8)
    a.set_xlabel("angle of incidence [deg]")
    a.set_ylabel("reflectance [%]")
    a.set_title("Blank reflectance against angle", loc="left")
    a.legend()
    b.plot(wavelength_nm, R_wl * 100, color=POL["avg"], lw=2)
    b.axvspan(13.5 * 0.99, 13.5 * 1.01, color=SERIES[6], alpha=0.2, lw=0, label="2 % band")
    b.set_xlabel("wavelength [nm]")
    b.set_ylabel("reflectance, unpolarised [%]")
    b.set_title(f"Blank reflectance at {cra_deg:.0f}°", loc="left")
    b.legend()
    fig.tight_layout()
    return fig


def cross_section(ls, n_bilayers: int = 6, fig=None):
    """Cross-section of the line/space mask (two periods; only the top bilayers of
    the multilayer are drawn), with the chief ray. Lengths in nm, to scale."""
    fig = fig or plt.figure(figsize=(7.5, 3.6))
    ax = fig.subplots()
    nm = 1e9
    p, h = ls.pitch * nm, ls.absorber.thickness * nm
    bl = ls.blank
    y = 0.0
    if bl.cap_thickness > 0:
        t = bl.cap_thickness * nm
        ax.add_patch(Rectangle((0, y - t), 2 * p, t, color=MATERIAL["Ru"], lw=0))
        y -= t
    for _ in range(n_bilayers):
        for mat, t in (("Si", (1 - bl.gamma) * bl.period * nm), ("Mo", bl.gamma * bl.period * nm)):
            ax.add_patch(Rectangle((0, y - t), 2 * p, t, color=MATERIAL[mat], lw=0))
            y -= t
    for k in range(2):
        z = 0.0
        layers = ls.grating_layers()
        for lay in reversed(layers):
            for a, b in lay.segments:
                ax.add_patch(
                    Rectangle(
                        ((k + a) * p, z),
                        (b - a) * p,
                        lay.thickness * nm,
                        color=MATERIAL["absorber"],
                        lw=0,
                    )
                )
            z += lay.thickness * nm
    th = np.radians(6.0)
    x0 = 0.5 * p + 0.5 * (p - ls.line_cd * nm) + 0.5 * ls.line_cd * nm
    L = 1.5 * h
    ax.annotate(
        "",
        xy=(x0, 0),
        xytext=(x0 - L * np.tan(th), L),
        arrowprops={"arrowstyle": "->", "color": SERIES[1], "lw": 1.5},
    )
    ax.annotate(
        "",
        xy=(x0 + L * np.tan(th), L),
        xytext=(x0, 0),
        arrowprops={"arrowstyle": "->", "color": SERIES[1], "lw": 1.5},
    )
    ax.set_xlim(0, 2 * p)
    ax.set_ylim(y, 1.7 * h)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlabel("x [nm, mask scale]")
    ax.set_ylabel("height [nm]")
    ax.set_title("Mask cross-section (absorber on Ru-capped Mo/Si)", loc="left")
    fig.tight_layout()
    return fig


def orders_plot(rig: dict, kir, max_order: int = 3, fig=None):
    """Order efficiencies: rigorous TE and TM against the thin mask."""
    fig = fig or plt.figure(figsize=(7.5, 3.6))
    ax = fig.subplots()
    ms = np.arange(-max_order, max_order + 1)
    w = 0.26
    series = [
        ("rigorous TE", rig["TE"], POL["TE"]),
        ("rigorous TM", rig["TM"], POL["TM"]),
        ("thin mask", kir, MODEL["kirchhoff"]),
    ]
    for i, (name, o, c) in enumerate(series):
        e = [o.efficiency[o.m == m][0] * 100 for m in ms]
        ax.bar(ms + (i - 1) * w, e, w * 0.92, color=c, label=name)
    ax.set_xticks(ms)
    ax.set_xlabel("diffraction order")
    ax.set_ylabel("efficiency [% of incident power]")
    ax.set_title("Reflected orders at the chief-ray angle", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend()
    fig.tight_layout()
    return fig


def focus_plot(images: dict, metrics: dict, summaries: dict, cd_target: float, fig=None):
    """Aerial image at best focus, pattern shift and NILS through focus, per model."""
    fig = fig or plt.figure(figsize=(12, 3.6))
    a, b, c = fig.subplots(1, 3)
    for name, img in images.items():
        col = MODEL[name]
        bf = summaries[name]["best_focus"]
        a.plot(
            img.x * 1e9,
            img.at(bf if np.isfinite(bf) else 0.0),
            color=col,
            lw=2,
            label=MODEL_LABEL[name],
        )
        mt = metrics[name]
        b.plot(mt["focus"] * 1e9, mt["shift"] * 1e9, "o-", ms=4, color=col, lw=2)
        c.plot(mt["focus"] * 1e9, mt["nils"], "o-", ms=4, color=col, lw=2)
    a.set_xlabel("wafer position x [nm]")
    a.set_ylabel("intensity (clear field = 1)")
    a.set_title("Aerial image at best focus", loc="left")
    a.legend(fontsize=7, loc="upper center")
    b.set_xlabel("wafer defocus [nm]")
    b.set_ylabel("pattern shift [nm]")
    b.set_title("Image placement through focus", loc="left")
    c.set_xlabel("wafer defocus [nm]")
    c.set_ylabel("NILS")
    c.set_title("Image log-slope through focus", loc="left")
    fig.tight_layout()
    return fig


def field_plot(mf, fig=None):
    """Amplitude and phase of a complex reflection map."""
    fig = fig or plt.figure(figsize=(9, 3.8))
    a, b = fig.subplots(1, 2)
    W, H = (s * 1e9 for s in mf.size)
    im = a.imshow(mf.amplitude, origin="lower", extent=(0, W, 0, H), cmap=RAMP, vmin=0)
    fig.colorbar(im, ax=a, shrink=0.85, label="|m|")
    a.set_title("Amplitude", loc="left")
    ph = np.degrees(np.angle(mf.field / mf.field.flat[np.argmax(np.abs(mf.field))]))
    im = b.imshow(ph, origin="lower", extent=(0, W, 0, H), cmap=PHASE, vmin=-180, vmax=180)
    fig.colorbar(im, ax=b, shrink=0.85, label="phase relative to the clear mask [deg]")
    b.set_title("Phase", loc="left")
    for ax in (a, b):
        ax.grid(False)
        ax.set_xlabel("x [nm]")
        ax.set_ylabel("y [nm]")
    fig.tight_layout()
    return fig


def diffraction_plot(p, q, c, max_order: int = 8, fig=None):
    """|c_pq|^2 of a 2-D tile (log colour)."""
    fig = fig or plt.figure(figsize=(4.8, 4))
    ax = fig.subplots()
    ps, qs = np.fft.fftshift(p), np.fft.fftshift(q)
    C = np.fft.fftshift(np.abs(c) ** 2)
    sx = np.abs(ps) <= max_order
    sy = np.abs(qs) <= max_order
    Z = np.log10(np.maximum(C[np.ix_(sy, sx)], 1e-8))
    e = max_order + 0.5
    im = ax.imshow(Z, origin="lower", extent=(-e, e, -e, e), cmap=RAMP, vmin=-6, vmax=0)
    fig.colorbar(im, ax=ax, shrink=0.85, label="log10 |c|²")
    ax.grid(False)
    ax.set_xlabel("order p (x)")
    ax.set_ylabel("order q (y)")
    ax.set_title("Thin-mask diffraction orders", loc="left")
    fig.tight_layout()
    return fig


def correction_plot(target_cov, stages: dict, threshold: float, size_nm: float, fig=None):
    """Masks (top) and printed contours over the target (bottom).

    ``stages``: name -> (coverage, image) for 'none', 'opc', 'ilt'."""
    n = len(stages)
    fig = fig or plt.figure(figsize=(3.7 * n + 0.6, 7), layout="constrained")
    axs = np.asarray(fig.subplots(2, n)).reshape(2, n)
    ext = (0, size_nm, 0, size_nm)
    titles = {"none": "target as mask", "opc": "edge OPC", "ilt": "pixel ILT"}
    for j, (name, (cov, img)) in enumerate(stages.items()):
        a, b = axs[0, j], axs[1, j]
        a.imshow(cov, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1)
        a.set_title(f"Mask: {titles.get(name, name)}", loc="left", fontsize=10)
        im = b.imshow(img, origin="lower", extent=ext, cmap=RAMP, vmin=0)
        b.contour(
            target_cov,
            [0.5],
            origin="lower",
            extent=ext,
            colors=STAGE["target"],
            linewidths=1.2,
            linestyles="--",
        )
        b.contour(img, [threshold], origin="lower", extent=ext, colors=SERIES[1], linewidths=1.6)
        b.set_title("Printed contour, target dashed", loc="left", fontsize=10)
        for ax in (a, b):
            ax.grid(False)
            ax.set_xlabel("x [nm]")
        a.set_ylabel("y [nm]")
        b.set_ylabel("y [nm]")
    fig.colorbar(im, ax=axs[1, :].tolist(), shrink=0.8, label="intensity (clear = 1)")
    return fig


def save(fig, path: Path | str, dpi: int = 130) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def scene3d(
    rects_nm,
    tile_nm: tuple[float, float],
    height_nm: float,
    cra_deg: float = 6.0,
    slab_nm: float = 40.0,
    fig=None,
):
    """3-D view of the mask topography: absorber blocks (``rects_nm``: x0, x1, y0, y1
    in nm at mask scale) on the capped multilayer, with the incident and reflected
    chief ray. Heights are to scale with the lateral dimensions; only the top
    ``slab_nm`` of the multilayer is drawn."""
    fig = fig or plt.figure(figsize=(6.6, 5.6))
    ax = fig.add_subplot(projection="3d")
    W, H = tile_nm
    ax.bar3d(0, 0, -slab_nm, W, H, slab_nm, color=MATERIAL["Mo"], alpha=0.35, shade=True)
    xs, ys = np.meshgrid([0, W], [0, H])
    ax.plot_surface(xs, ys, np.zeros_like(xs), color=MATERIAL["Ru"], alpha=0.55, linewidth=0)
    for x0, x1, y0, y1 in rects_nm:
        ax.bar3d(
            x0,
            y0,
            0,
            x1 - x0,
            y1 - y0,
            height_nm,
            color="#5a5a5a",
            shade=True,
            edgecolor="#333333",
            linewidth=0.3,
        )
    th = np.radians(cra_deg)
    L = max(3.0 * height_nm, 0.25 * W)
    xc, yc = 0.5 * W, 0.12 * H
    ax.plot([xc - L * np.tan(th), xc], [yc, yc], [L, 0], color=SERIES[1], lw=2)
    ax.plot([xc, xc + L * np.tan(th)], [yc, yc], [0, L], color=SERIES[1], lw=2, ls="--")
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_zlim(-slab_nm, max(L, height_nm))
    ax.set_box_aspect((W, H, max(L, height_nm) + slab_nm))
    ax.set_xlabel("x [nm, mask]")
    ax.set_ylabel("y [nm, mask]")
    ax.set_zlabel("height [nm]")
    ax.set_title(
        f"Absorber {height_nm:.0f} nm on the multilayer; chief ray at {cra_deg:.0f}°",
        loc="left",
        fontsize=10,
    )
    ax.view_init(elev=28, azim=-58)
    return fig


def defect_plot(I, threshold: float, size_nm: tuple[float, float], fig=None):
    """Aerial image of a defective mask with the printed contour."""
    fig = fig or plt.figure(figsize=(5.2, 4.2), layout="constrained")
    ax = fig.subplots()
    ext = (0, size_nm[0], 0, size_nm[1])
    im = ax.imshow(I, origin="lower", extent=ext, cmap=RAMP, vmin=0)
    ax.contour(I, [threshold], origin="lower", extent=ext, colors=SERIES[1], linewidths=1.5)
    fig.colorbar(im, ax=ax, shrink=0.85, label="intensity (clear = 1)")
    ax.grid(False)
    ax.set_xlabel("x [nm]")
    ax.set_ylabel("y [nm]")
    ax.set_title("Aerial image and printed contour", loc="left")
    return fig
