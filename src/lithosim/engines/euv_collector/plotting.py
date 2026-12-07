"""Figures for the collector engine.

Colour use: fixed categorical slots for series (never re-ordered), one-hue
blue ramp for magnitudes (reflectance, period), text in neutral inks.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
BLUES = LinearSegmentedColormap.from_list(
    "blue_ramp", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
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


def save(fig, path) -> str:
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return Path(path).name


# ----------------------------------------------------------- multilayers
def spectra(curves: dict, wl: np.ndarray, title: str = ""):
    """``curves``: label -> R(wl)."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, (lab, R) in enumerate(curves.items()):
        ax.plot(wl * 1e9, R * 100, color=SERIES[i % len(SERIES)], lw=2, label=lab)
    ax.axvspan(13.5 * 0.99, 13.5 * 1.01, color="#efefef", zorder=0, label="2 % band")
    ax.set_xlabel("wavelength [nm]")
    ax.set_ylabel("reflectance [%]")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return fig


def angle_map(R: np.ndarray, wl: np.ndarray, th: np.ndarray, ridge=None, title: str = ""):
    """R(theta, lambda) heat map with an optional ridge line (graded optimum)."""
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    im = ax.pcolormesh(wl * 1e9, np.degrees(th), R * 100, cmap=BLUES, shading="auto", vmin=0)
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("reflectance [%]")
    ax.axvline(13.5, color=SERIES[1], lw=1.4, ls="--", label="13.5 nm")
    if ridge is not None:
        ax.plot(
            ridge[1] * 1e9, np.degrees(ridge[0]), color="#191919", lw=1.4, label="peak wavelength"
        )
    ax.set_xlabel("wavelength [nm]")
    ax.set_ylabel("incidence angle [°]")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(False)
    return fig


# --------------------------------------------------------------- collector
def cross_section(res, design, n_rays: int = 28):
    """Meridional section: mirror, foci and rays coloured by incidence angle."""
    E = design.ellipsoid
    fig, ax = plt.subplots(figsize=(9, 4.4))
    t = np.linspace(-np.pi, np.pi, 721)
    z = E.c + E.a * np.cos(t)
    x = E.b * np.sin(t)
    ax.plot(z, x, color="#d0d0d0", lw=1, ls=":")
    beta = np.linspace(design.beta_in, design.beta_out, 200)
    from .geometry import directions, incidence_angle, reflect

    for sgn in (1, -1):
        u = directions(beta, np.zeros_like(beta) if sgn > 0 else np.full_like(beta, np.pi))
        p = E.hit(u)
        ax.plot(p[:, 2], p[:, 0], color="#191919", lw=3, solid_capstyle="round")
    bs = np.linspace(design.beta_in, design.beta_out, n_rays)
    u = directions(bs, np.where(np.arange(n_rays) % 2, 0.0, np.pi))
    p = E.hit(u)
    n = E.normal(p)
    d = reflect(u, n)
    th = np.degrees(incidence_angle(u, n))
    cmap = BLUES
    lo, hi = th.min(), th.max()
    for k in range(n_rays):
        col = cmap(0.25 + 0.75 * (th[k] - lo) / max(hi - lo, 1e-9))
        ax.plot([0, p[k, 2]], [0, p[k, 0]], color=col, lw=0.9)
        s = (E.L - p[k, 2]) / d[k, 2]
        ax.plot(
            [p[k, 2], p[k, 2] + s * d[k, 2]], [p[k, 0], p[k, 0] + s * d[k, 0]], color=col, lw=0.9
        )
    ax.plot(0, 0, "o", color=SERIES[1], ms=9, label="plasma (F1)")
    ax.plot(E.L, 0, "D", color=SERIES[2], ms=8, label="intermediate focus (F2)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi))
    cb = fig.colorbar(sm, ax=ax, pad=0.01)
    cb.set_label("incidence angle on mirror [°]")
    ax.set_aspect("equal")
    ax.set_xlabel("z [m]")
    ax.set_ylabel("x [m]")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Ellipsoidal normal-incidence collector (meridional section)")
    return fig


def mirror_3d(res, design):
    """3D view of the mirror coloured by the local multilayer period, with a fan of rays."""
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    E = design.ellipsoid
    from .geometry import directions

    b = np.linspace(design.beta_in, design.beta_out, 50)
    ph = np.linspace(0, 1.5 * np.pi, 80)  # cut-away: three quarters of the mirror
    B, P = np.meshgrid(b, ph, indexing="ij")
    pts = E.hit(directions(B.ravel(), P.ravel())).reshape(*B.shape, 3)
    rb, per = res.rays["beta"], res.rays["period"] * 1e9
    order = np.argsort(rb)
    D = np.interp(B, rb[order], per[order])
    lo, hi = float(D.min()), float(D.max()) + 1e-9
    ax.plot_surface(
        pts[..., 2],
        pts[..., 0],
        pts[..., 1],
        facecolors=BLUES(0.15 + 0.85 * (D - lo) / (hi - lo)),
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=True,
        shade=False,
    )
    for bb in np.linspace(design.beta_in, design.beta_out, 7):
        for pp in (0.25 * np.pi, 1.25 * np.pi):
            u = directions(np.array([bb]), np.array([pp]))
            p = E.hit(u)[0]
            ax.plot([0, p[2], E.L], [0, p[0], 0], [0, p[1], 0], color=SERIES[1], lw=0.8, alpha=0.85)
    ax.scatter([0], [0], [0], color=SERIES[1], s=50)
    ax.scatter([E.L], [0], [0], color=SERIES[2], s=40, marker="D")
    ax.set_xlabel("z [m]")
    ax.set_ylabel("x [m]")
    ax.set_zlabel("y [m]")
    ax.view_init(elev=18, azim=-58)
    ax.set_box_aspect((E.L + E.v, 2 * E.b * 0.75, 2 * E.b * 0.75))
    from matplotlib.colors import LinearSegmentedColormap as _L

    sub = _L.from_list("sub", BLUES(np.linspace(0.15, 1, 64)))
    sm = plt.cm.ScalarMappable(cmap=sub, norm=plt.Normalize(lo, hi))
    cb = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.12)
    cb.set_label("multilayer period [nm]")
    ax.set_title("Collector mirror (cut-away), rays plasma → IF")
    return fig


def budget(results: dict):
    """Horizontal stacked bars: where the emitted power goes, per design."""
    cats = [
        ("delivered_to_if", "delivered to IF", SERIES[0]),
        ("coating_loss", "absorbed / transmitted by coating", SERIES[1]),
        ("beyond_rim", "beyond rim", SERIES[3]),
        ("central_hole", "central hole", SERIES[4]),
        ("escaped_forward", "forward hemisphere", "#bdbdbd"),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 0.9 + 0.7 * len(results)))
    names = list(results)
    for i, nm in enumerate(names):
        b = results[nm].budget
        left = 0.0
        for k, lab, col in cats:
            v = b[k] / b["emitted"] * 100
            ax.barh(
                i,
                v,
                left=left,
                color=col,
                edgecolor="white",
                linewidth=2,
                label=lab if i == 0 else None,
                height=0.6,
            )
            if v > 4:
                ax.text(
                    left + v / 2,
                    i,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#191919",
                )
            left += v
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("share of emitted power (all wavelengths, 4π sr) [%]")
    ax.set_xlim(0, 100)
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.35))
    ax.grid(axis="y", visible=False)
    return fig


def if_profile(profiles: dict):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for i, (lab, (a, I)) in enumerate(profiles.items()):
        ax.plot(np.degrees(a), I, color=SERIES[i % len(SERIES)], lw=2, label=lab)
    ax.set_xlabel("cone angle at the intermediate focus [°]")
    ax.set_ylabel("in-band radiance [W/sr]")
    ax.legend(fontsize=8)
    ax.set_title("Angular distribution at the IF (hollow cone: central hole)")
    return fig


def grading(res):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    r = np.hypot(res.rays["hit"][:, 0], res.rays["hit"][:, 1]) * 1e3
    o = np.argsort(r)
    ax[0].plot(r[o], res.rays["period"][o] * 1e9, color=SERIES[0], lw=2)
    ax[0].set_xlabel("radial position on mirror [mm]")
    ax[0].set_ylabel("multilayer period [nm]")
    ax[0].set_title("Lateral grading d(r)")
    ax[1].plot(r[o], np.degrees(res.rays["theta_i"][o]), color=SERIES[1], lw=2)
    ax[1].set_xlabel("radial position on mirror [mm]")
    ax[1].set_ylabel("incidence angle [°]")
    ax[1].set_title("Local incidence angle")
    return fig


def run_figures(res, design, out: Path) -> list[str]:
    from .collector import if_angular_profile

    out = Path(out)
    return [
        save(cross_section(res, design), out / "cross_section.png"),
        save(mirror_3d(res, design), out / "mirror_3d.png"),
        save(budget({"this design": res}), out / "budget.png"),
        save(if_profile({"this design": if_angular_profile(res)}), out / "if_profile.png"),
        save(grading(res), out / "grading.png"),
    ]
