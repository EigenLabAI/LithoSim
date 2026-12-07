"""Figures for the thermal and vacuum engine.

Colour use: fixed categorical slots for series (never re-ordered), a one-hue ramp for
magnitudes (temperature rise), a two-hue diverging map with a neutral midpoint for
signed quantities (wavefront error), text in neutral inks.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from .zernike import NAMES  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
HEAT = LinearSegmentedColormap.from_list(
    "orange_ramp", ["#fff6ef", "#fdd3b5", "#f9a36c", "#f47230", "#cc5a1f", "#8f3a10"]
)
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_orange", ["#0e3d7e", "#338ced", "#cce3fd", "#f2f2f2", "#fdd3b5", "#f47230", "#8f3a10"]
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


def _polar_mesh(r, th):
    R, TH = np.meshgrid(r, np.append(th, th[0] + 2 * np.pi))
    return R * np.cos(TH), R * np.sin(TH)


def _close(a):
    return np.vstack([a, a[:1]])


def surface_map(ax, r, th, values, cmap, norm=None, label="", fig=None):
    X, Y = _polar_mesh(r, th)
    pc = ax.pcolormesh(X * 1e3, Y * 1e3, _close(values), cmap=cmap, norm=norm, shading="gouraud")
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    if fig is not None:
        cb = fig.colorbar(pc, ax=ax, shrink=0.85)
        cb.set_label(label)
    return pc


def mirror_figure(mir, state, sd, path: Path | str | None = None):
    """Surface temperature, cross-section, wavefront error map and Zernike spectrum."""
    fig, axs = plt.subplots(
        1, 4, figsize=(17, 4.2), gridspec_kw={"width_ratios": [1, 1.25, 1, 1.15]}
    )
    r = np.linspace(0, mir.radius, 121)
    th = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    Ts = state.on_top(r, th) - mir.t_ref
    surface_map(axs[0], r, th, Ts, HEAT, label="T − T_ref [K]", fig=fig)
    axs[0].add_patch(
        plt.Circle((0, 0), mir.aperture * 1e3, fill=False, ls="--", lw=0.8, color=TEXT2)
    )
    axs[0].set_title("Surface temperature rise", fontsize=10)
    sec = state.section(0.0) - mir.t_ref
    sec_pi = state.section(np.pi) - mir.t_ref
    full = np.hstack([sec_pi[:, ::-1][:, :-1], sec])
    x = np.concatenate([-mir.mesh.r[::-1][:-1], mir.mesh.r]) * 1e3
    pc = axs[1].pcolormesh(x, mir.mesh.z * 1e3, full, cmap=HEAT, shading="gouraud")
    axs[1].set_aspect("equal")
    axs[1].grid(False)
    axs[1].set_xlabel("x [mm] (section at y = 0)")
    axs[1].set_ylabel("z [mm]")
    fig.colorbar(pc, ax=axs[1], shrink=0.6).set_label("T − T_ref [K]")
    axs[1].set_title("Cross-section", fontsize=10)
    opd = sd.opd * 1e9
    lim = max(np.max(np.abs(opd)), 1e-6)
    surface_map(
        axs[2],
        sd.r,
        sd.theta,
        opd,
        DIVERGING,
        norm=TwoSlopeNorm(0, -lim, lim),
        label="OPD [nm]",
        fig=fig,
    )
    axs[2].set_title("Wavefront error (clear aperture)", fontsize=10)
    js = [
        j
        for j in sorted(sd.zernike)
        if j >= 4 and abs(sd.zernike[j]) > 1e-3 * max(abs(c) for c in sd.zernike.values())
    ][:14]
    vals = [sd.zernike[j] * 1e9 for j in js]
    axs[3].set_axisbelow(True)
    axs[3].barh(range(len(js)), vals, color=SERIES[0], height=0.6)
    axs[3].set_yticks(range(len(js)), [f"Z{j} {NAMES.get(j, '')}" for j in js], fontsize=8)
    axs[3].invert_yaxis()
    axs[3].axvline(0, color="#bdbdbd", lw=0.8)
    axs[3].set_xlabel("coefficient [nm]")
    axs[3].set_title(f"Zernike terms (RMS without Z1–Z3: {sd.rms() * 1e9:.2f} nm)", fontsize=10)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def mirror_history_figure(hist, path: Path | str | None = None):
    finite = hist[np.isfinite(hist["time_h"])]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    axs[0].plot(finite.time_h, finite.mean_rise_K, color=SERIES[0], lw=2, label="volume mean")
    axs[0].plot(finite.time_h, finite.peak_rise_K, color=SERIES[1], lw=2, label="surface peak")
    axs[0].set_xlabel("time [h]")
    axs[0].set_ylabel("temperature rise [K]")
    axs[0].legend()
    axs[1].plot(
        finite.time_h, finite.opd_rms_nm, color=SERIES[0], lw=2, label="RMS (no piston/tilt)"
    )
    axs[1].plot(finite.time_h, finite.defocus_nm, color=SERIES[1], lw=2, label="Z4 defocus")
    axs[1].plot(finite.time_h, finite.astig0_nm, color=SERIES[2], lw=2, label="Z6 astig. 0°")
    axs[1].plot(finite.time_h, finite.spherical_nm, color=SERIES[3], lw=2, label="Z11 spherical")
    axs[1].axhline(0, color="#bdbdbd", lw=0.8)
    axs[1].set_xlabel("time [h]")
    axs[1].set_ylabel("wavefront [nm]")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def vacuum_figure(net, t, p, tau, path: Path | str | None = None):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    keep = t > 0
    t, p, tau = t[keep], p[:, :, keep], tau[keep]
    for i, ch in enumerate(net.chambers):
        for j, s in enumerate(net.species):
            if np.max(p[j, i]) <= 0:
                continue
            ls = ["-", "--", ":", "-."][i % 4]
            axs[0].loglog(
                t, p[j, i], ls=ls, color=SERIES[j % len(SERIES)], lw=1.8, label=f"{ch.name}: {s}"
            )
    axs[0].set_ylim(max(np.max(p) * 1e-8, 1e-12), np.max(p) * 3)
    axs[0].set_xlabel("time [s]")
    axs[0].set_ylabel("partial pressure [Pa]")
    axs[0].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    axs[1].semilogx(t, tau, color=SERIES[0], lw=2)
    axs[1].set_xlabel("time [s]")
    axs[1].set_ylabel("EUV transmission of the path")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig
