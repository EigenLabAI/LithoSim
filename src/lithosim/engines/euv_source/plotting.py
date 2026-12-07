"""Figures for the source engine.

Colour use: fixed categorical slots per energy channel (the same channel keeps the
same colour in every figure), a one-hue ramp for temperature, text in neutral inks.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402

from .common.units import EV_K  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
# one colour per energy channel, fixed everywhere
CHANNEL = {
    "laser": "#7a7a7a",
    "abs": SERIES[0],
    "rad": SERIES[1],
    "band": SERIES[6],
    "exp": SERIES[2],
    "other": SERIES[3],
    "internal": SERIES[4],
    "unabsorbed": "#bdbdbd",
}
HEAT = LinearSegmentedColormap.from_list(
    "orange_ramp", ["#fff6ef", "#fdd3b5", "#f9a36c", "#f47230", "#cc5a1f", "#8f3a10"]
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
LABELS = {
    "laser": "laser",
    "abs": "absorbed",
    "rad": "radiated (all)",
    "band": "in-band (2 % BW)",
    "exp": "expansion work",
    "other": "other loss",
}


def pulse_timeseries(res, fig=None):
    """Powers, temperature and radius, and cumulative energies of one pulse."""
    fig = fig or plt.figure(figsize=(12, 3.8))
    axs = fig.subplots(1, 3)
    t = res.t * 1e9
    ax = axs[0]
    for k in ("laser", "abs", "rad", "exp", "band"):
        p = res.power[k]
        if np.any(p > 0):
            ax.plot(t, p / 1e6, color=CHANNEL[k], lw=2, label=LABELS[k])
    ax.set_xlabel("time [ns]")
    ax.set_ylabel("power [MW]")
    ax.set_title("Power flows", loc="left")
    ax.legend(fontsize=8)

    ax = axs[1]
    ax.plot(t, res.T / EV_K, color=CHANNEL["rad"], lw=2, label="temperature")
    ax.set_xlabel("time [ns]")
    ax.set_ylabel("temperature [eV]")
    ax.set_title("Plasma state", loc="left")
    ax2 = ax.twinx()
    ax2.plot(t, res.R * 1e6, color=CHANNEL["abs"], lw=2, ls="--", label="radius")
    ax2.set_ylabel("radius [µm]")
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")

    ax = axs[2]
    from scipy.integrate import cumulative_trapezoid

    for k in ("laser", "abs", "rad", "exp", "band"):
        p = res.power[k]
        if np.any(p > 0):
            e = cumulative_trapezoid(p, res.t, initial=0)
            ax.plot(t, e * 1e3, color=CHANNEL[k], lw=2, label=LABELS[k])
    ax.set_xlabel("time [ns]")
    ax.set_ylabel("cumulative energy [mJ]")
    ax.set_title("Energy", loc="left")
    fig.tight_layout()
    return fig


def budget_parts(res) -> dict[str, float]:
    """Where the laser energy ends up [J] (sums to the nominal laser energy)."""
    e = res.energy
    return {
        "unabsorbed": e["unabsorbed"] + e["laser_outside_window"],
        "in-band radiation": e["inband"],
        "out-of-band radiation": e["radiated"] - e["inband"],
        "ion kinetic energy": e["kinetic"],
        "other loss": e["other"],
        "left in plasma": e["internal_final"] - e["internal_initial"],
    }


def budget_bar(res, fig=None):
    fig = fig or plt.figure(figsize=(10, 1.9))
    ax = fig.subplots()
    parts = budget_parts(res)
    colors = [
        CHANNEL["unabsorbed"],
        CHANNEL["band"],
        CHANNEL["rad"],
        CHANNEL["exp"],
        CHANNEL["other"],
        CHANNEL["internal"],
    ]
    total = res.energy["laser_nominal"]
    left = 0.0
    for (name, val), c in zip(parts.items(), colors, strict=True):
        f = val / total
        ax.barh(0, f, left=left, color=c, edgecolor="white", linewidth=2, label=name)
        if f > 0.06:
            ax.text(left + f / 2, 0, f"{f:.0%}", ha="center", va="center", color="white")
        left += f
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.grid(False)
    ax.set_xlabel("share of laser pulse energy")
    ax.legend(ncol=6, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    return fig


def spectrum_plot(res, spectral, fig=None):
    fig = fig or plt.figure(figsize=(7, 3.6))
    ax = fig.subplots()
    lam = res.wavelength * 1e9
    ax.plot(lam, res.spectrum * 1e-9 * 1e3, color=CHANNEL["rad"], lw=2)
    lo, hi = spectral.band
    ax.axvspan(lo * 1e9, hi * 1e9, color=CHANNEL["band"], alpha=0.25, lw=0, label="in-band")
    ax.set_xlabel("wavelength [nm]")
    ax.set_ylabel("spectral energy [mJ/nm]")
    ax.set_title("Radiated spectrum of one pulse", loc="left")
    ax.legend()
    fig.tight_layout()
    return fig


def angular_plot(angular, samples=None, fig=None):
    fig = fig or plt.figure(figsize=(7, 3.6))
    ax = fig.subplots()
    th = np.linspace(0, np.pi, 361)
    ax.plot(np.degrees(th), angular(th) * 4 * np.pi, color=SERIES[0], lw=2, label="model")
    if samples is not None:
        mu = samples[:, 2]
        edges = np.linspace(-1, 1, 41)
        h, _ = np.histogram(mu, edges)
        dens = h / len(mu) / np.diff(edges) / (2 * np.pi) * 4 * np.pi
        c = np.degrees(np.arccos(0.5 * (edges[1:] + edges[:-1])))
        ax.plot(c, dens, "o", ms=5, color=SERIES[1], label=f"{len(mu):,} sampled rays")
    ax.axvline(90, color="#bdbdbd", lw=1)
    ax.set_xlabel("polar angle from the laser axis [deg]  (collector side > 90°)")
    ax.set_ylabel("w · 4π  (1 = isotropic)")
    ax.set_title("Angular emission", loc="left")
    ax.legend()
    fig.tight_layout()
    return fig


def train_plot(trains: dict, windows, reference: float, fig=None):
    """Per-pulse in-band energy and dose error vs pulses per exposure window."""
    fig = fig or plt.figure(figsize=(12, 3.8))
    axs = fig.subplots(1, 2)
    for i, (name, tr) in enumerate(trains.items()):
        n = min(400, len(tr.inband))
        axs[0].plot(np.arange(n), tr.inband[:n] / reference, color=SERIES[i], lw=1, label=name)
        err = tr.dose_error(windows)
        axs[1].loglog(windows, err * 100, "o-", color=SERIES[i], lw=2, ms=5, label=name)
    first = next(iter(trains.values()))
    s1 = np.std(first.inband) / np.mean(first.inband)
    w = np.asarray(windows, float)
    axs[1].loglog(w, s1 / np.sqrt(w) * 100, color=TEXT2, ls=":", lw=1.5, label="σ₁ / √N")
    axs[0].set_xlabel("pulse")
    axs[0].set_ylabel("in-band energy / nominal")
    axs[0].set_title("Pulse-to-pulse energy", loc="left")
    axs[0].legend(fontsize=8)
    axs[1].set_xlabel("pulses per exposure window N")
    axs[1].set_ylabel("dose error (rms) [%]")
    axs[1].set_title("Dose stability", loc="left")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    return fig


def _sphere(r, c=(0, 0, 0), n=40):
    u, v = np.mgrid[0 : 2 * np.pi : complex(0, n), 0 : np.pi : complex(0, n // 2)]
    return (
        c[0] + r * np.cos(u) * np.sin(v),
        c[1] + r * np.sin(u) * np.sin(v),
        c[2] + r * np.cos(v),
    )


def scene3d(res, i: int, rays=None, droplet_radius: float = 13.5e-6, fig=None, extent=None):
    """3-D view driven by the solved state at output index ``i``: the plasma sphere
    (radius R(t), coloured by T(t)), the initial droplet, the laser beam (1/e^2
    radius, travelling +z) and sampled emission directions (towards the collector
    in blue, away from it in grey). Sizes are to scale; ray lengths are schematic."""
    fig = fig or plt.figure(figsize=(6.4, 6.0))
    ax = fig.add_subplot(projection="3d")
    um = 1e6
    R = float(res.R[i])
    ext = extent or float(res.R.max()) * 1.15
    norm = Normalize(0, max(float(res.T.max()), 1.0) / EV_K)
    col = HEAT(norm(res.T[i] / EV_K))
    X, Y, Z = _sphere(R)
    ax.plot_surface(X * um, Y * um, Z * um, color=col, alpha=0.55, linewidth=0, shade=True)
    Xd, Yd, Zd = _sphere(droplet_radius, n=16)
    ax.plot_wireframe(Xd * um, Yd * um, Zd * um, color="#555555", lw=0.4)
    w = res.laser.waist
    zc = np.linspace(-ext, 0, 2)
    th = np.linspace(0, 2 * np.pi, 41)
    TH, ZC = np.meshgrid(th, zc)
    xo = res.laser.offset
    ax.plot_surface(
        (xo + w * np.cos(TH)) * um,
        w * np.sin(TH) * um,
        ZC * um,
        color="#e05656",
        alpha=0.12,
        linewidth=0,
    )
    if rays is not None:
        k = rays[:150]
        L = ext * 0.95
        for d in k:
            c = SERIES[0] if d[2] < 0 else "#9a9a9a"
            ax.plot(
                [R * d[0] * um, L * d[0] * um],
                [R * d[1] * um, L * d[1] * um],
                [R * d[2] * um, L * d[2] * um],
                color=c,
                lw=0.6,
                alpha=0.7,
            )
    for set_lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        set_lim(-ext * um, ext * um)
    ax.set_box_aspect((1, 1, 1))
    from matplotlib.ticker import MaxNLocator

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(3, symmetric=True))
    ax.set_xlabel("x [µm]")
    ax.set_ylabel("y [µm]")
    ax.set_zlabel("z [µm]  (laser →)")
    ax.set_title(
        f"t = {res.t[i] * 1e9:.1f} ns   R = {R * um:.0f} µm   T = {res.T[i] / EV_K:.1f} eV",
        loc="left",
        fontsize=10,
    )
    ax.view_init(elev=18, azim=-60)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=HEAT)
    fig.colorbar(sm, ax=ax, shrink=0.5, pad=0.16, label="plasma temperature [eV]")
    return fig


def save(fig, path: Path | str, dpi: int = 130) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
