"""Figures of a coupled run.

Colour use: one fixed colour per quantity within a figure, neutral inks for text,
a neutral band for the exposure window; maps use one sequential ramp, signed maps a
diverging one with a neutral midpoint.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .frames import Layout  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
TEXT2 = "#666666"
BAND = "#efefef"
ENGINE_COLOUR = {
    "source": SERIES[1],
    "collector": SERIES[3],
    "contract": "#9a9a9a",
    "illustrative": "#b9b9b9",
    "projection": SERIES[0],
    "mask": SERIES[6],
    "thermal and vacuum": SERIES[2],
    "resist": SERIES[5],
}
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
NM = 1e-9


def save(fig, path: Path | str, dpi: int = 130) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def ledger_plot(rows: list[dict], title: str = "Power arriving at each element"):
    """Log-scale bars, one per element, coloured by the engine that computed it."""
    fig, ax = plt.subplots(figsize=(8.6, 0.27 * len(rows) + 1.2))
    y = np.arange(len(rows))[::-1]
    ax.barh(
        y, [r["in_W"] for r in rows], color=[ENGINE_COLOUR[r["engine"]] for r in rows], height=0.62
    )
    for yi, r in zip(y, rows, strict=True):
        ax.text(r["in_W"] * 1.15, yi, f"{r['in_W']:.3g} W", va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(y, [r["element"] for r in rows], fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(min(r["in_W"] for r in rows) / 3, rows[0]["in_W"] * 12)
    ax.set_xlabel("power [W]")
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(axis="y", visible=False)
    seen = []
    for r in rows:
        if r["engine"] not in seen:
            seen.append(r["engine"])
    ax.legend(
        [plt.Rectangle((0, 0), 1, 1, color=ENGINE_COLOUR[e]) for e in seen],
        [f"{e} engine" if e not in ("contract", "illustrative") else e for e in seen],
        fontsize=8,
        loc="lower right",
    )
    return fig


def lot_plot(records: list[dict], baseline_cd: float, others: dict | None = None):
    """CD, placement, mirror temperature and wavefront error wafer by wafer.
    ``others`` maps a label to another run's records, drawn for comparison."""
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.6), sharex=True)
    runs = {"this run": records, **(others or {})}
    spec = [
        ("cd_m", 1e9, "printed CD [nm]"),
        ("placement_m", 1e9, "placement error [nm]"),
        ("mirror_peak_rise_K", 1.0, "mirror temperature rise [K]"),
        ("wavefront_rms_m", 1e12, "wavefront error [pm rms]"),
    ]
    for ax, (key, k, label) in zip(axes.ravel(), spec, strict=True):
        for i, (name, rec) in enumerate(runs.items()):
            w = [r["wafer"] + 1 for r in rec]
            ax.plot(w, [r[key] * k for r in rec], "o-", ms=3.5, lw=1.6, color=SERIES[i], label=name)
        if key == "cd_m":
            ax.axhline(baseline_cd * 1e9, color=TEXT2, lw=1, ls=":")
            ax.text(
                0.99,
                0.04,
                "dotted: cold, still machine",
                transform=ax.transAxes,
                ha="right",
                fontsize=8,
                color=TEXT2,
            )
        ax.set_ylabel(label)
    for ax in axes[1]:
        ax.set_xlabel("wafer")
    if len(runs) > 1:
        axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def exposure_plot(state):
    """Cold image, scan-integrated exposure, printed resist, and a cut through all."""
    S, last = state.setup, state.last
    g = S.patterning.grid
    x, y = g.x() / NM, g.y() / NM
    ext = [x[0], x[-1], y[0], y[-1]]
    fig, axes = plt.subplots(
        1, 4, figsize=(13.2, 3.3), gridspec_kw={"width_ratios": [1, 1, 1, 1.25]}
    )
    vmax = float(S.baseline_image.max())
    for ax, a, title in (
        (axes[0], S.baseline_image, "aerial image, cold and still"),
        (axes[1], last["exposure"], f"exposure of wafer {last['wafer'] + 1}"),
    ):
        im = ax.imshow(
            a, origin="lower", extent=ext, cmap="magma", vmin=0, vmax=vmax, aspect="equal"
        )
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("x [nm]")
        ax.grid(False)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.03, label="relative to clear field")
    axes[0].set_ylabel("y [nm]")
    axes[2].imshow(last["phi"] > 0, origin="lower", extent=ext, cmap="gray", aspect="equal")
    axes[2].contour(x, y, S.baseline_phi, [0], colors=[SERIES[0]], linewidths=1)
    axes[2].set_title(
        "resist (white = cleared)\nblue: cold, still machine", fontsize=10, loc="left"
    )
    axes[2].set_xlabel("x [nm]")
    axes[2].grid(False)
    j = g.ny // 2
    axes[3].plot(x, S.baseline_image[j], color=SERIES[0], lw=1.6, label="cold and still")
    axes[3].plot(
        x + last["shift"][0] / NM, last["exposure"][j], color=SERIES[1], lw=1.6, label="this wafer"
    )
    axes[3].set_xlabel("x [nm]")
    axes[3].set_ylabel("exposure, relative")
    axes[3].set_xlim(-S.patterning.pattern.pitch / NM, S.patterning.pattern.pitch / NM)
    axes[3].legend(fontsize=8)
    fig.tight_layout()
    return fig


def window_plot(state):
    """What one point sees while it crosses the slit: image motion, focus, pulses."""
    w = state.last["window"]
    t = (w.time - w.time[0]) * 1e3
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 6.0), sharex=True)
    axes[0].plot(t, w.ex / NM, color=SERIES[0], lw=1.2, label="x")
    axes[0].plot(t, w.ey / NM, color=SERIES[1], lw=1.2, label="y")
    axes[0].set_ylabel("image motion [nm]")
    axes[0].legend(ncols=2, fontsize=8)
    axes[1].plot(t, w.ez / NM, color=SERIES[2], lw=1.2)
    axes[1].set_ylabel("focus error [nm]")
    axes[2].plot(t, w.energy, color=SERIES[3], lw=1.0)
    axes[2].axhline(1.0, color=TEXT2, lw=1, ls=":")
    axes[2].set_ylabel("pulse energy per\nstage sample, relative")
    axes[2].set_xlabel("time since the point entered the slit [ms]")
    ma, msd = w.ma / NM, w.msd / NM
    axes[0].set_title(
        f"moving average x {ma[0]:+.2f} nm, y {ma[1]:+.2f} nm; moving standard deviation "
        f"x {msd[0]:.2f} nm, y {msd[1]:.2f} nm; dose error {100 * w.dose_error:+.3f} %",
        fontsize=9,
        loc="left",
    )
    fig.tight_layout()
    return fig


def wavefront_plot(state):
    """Wavefront error in the pupil and its largest Zernike terms."""
    from .engines.euv_projection.zernike import zernike
    from .engines.thermal_vacuum.zernike import NAMES

    last = state.last
    z = last["zernike"]
    g = np.linspace(-1, 1, 161)
    X, Y = np.meshgrid(g, g)
    R, TH = np.hypot(X, Y), np.arctan2(Y, X)
    W = sum((a * zernike(j, np.minimum(R, 1), TH) for j, a in z.items()), np.zeros_like(R)) * 1e12
    W = np.where(R <= 1, W, np.nan)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1, 1.5]})
    m = float(np.nanmax(np.abs(W))) or 1.0
    im = axes[0].imshow(W, origin="lower", extent=[-1, 1, -1, 1], cmap="RdBu_r", vmin=-m, vmax=m)
    axes[0].set_title("wavefront error in the pupil [pm]", fontsize=10, loc="left")
    axes[0].set_xlabel("pupil x")
    axes[0].set_ylabel("pupil y")
    axes[0].grid(False)
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.03)
    top = sorted(z.items(), key=lambda kv: -abs(kv[1]))[:10]
    lab = [f"Z{j} {NAMES.get(j, '')}".strip() for j, _ in top]
    axes[1].barh(np.arange(len(top))[::-1], [a * 1e12 for _, a in top], color=SERIES[0], height=0.6)
    axes[1].set_yticks(np.arange(len(top))[::-1], lab, fontsize=8)
    axes[1].axvline(0, color=TEXT2, lw=1)
    axes[1].set_xlabel("coefficient [pm]")
    axes[1].set_title(
        "largest Zernike terms handed to the projection engine", fontsize=10, loc="left"
    )
    axes[1].grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def machine_plot(collector_L: float = 1.0):
    """Side views of the schematic machine with the chief ray (not to be read as an
    optical design)."""
    lay = Layout(collector_L=collector_L)
    pts = np.array([p for _, p in lay.points()])
    F = lay.frames()
    plasma = F["source"].t
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (i, j, lx, ly) in zip(
        axes, ((0, 2, "x [m]", "z [m]"), (1, 2, "y (scan) [m]", "z [m]")), strict=True
    ):
        ax.plot(
            [plasma[i], pts[0, i]],
            [plasma[j], pts[0, j]],
            color=SERIES[3],
            lw=2,
            label="collector axis",
        )
        ax.plot(pts[:, i], pts[:, j], color=SERIES[6], lw=1.5, label="chief ray (schematic)")
        for m in lay.mirrors():
            p, n = m["position"], m["normal"]
            t = np.array([-n[j], n[i]])
            t = t / (np.linalg.norm(t) or 1) * 0.07
            c = SERIES[1] if m["name"] == "mask" else SERIES[0]
            ax.plot(
                [p[i] - t[0], p[i] + t[0]],
                [p[j] - t[1], p[j] + t[1]],
                color=c,
                lw=3,
                solid_capstyle="butt",
            )
        ax.plot(plasma[i], plasma[j], "o", color=SERIES[1], ms=7)
        ax.plot([-0.15, 0.15], [0, 0], color="#333333", lw=3)
        ax.set_xlabel(lx)
        ax.set_ylabel(ly)
        ax.set_aspect("equal")
    axes[0].annotate(
        "plasma",
        plasma[[0, 2]],
        textcoords="offset points",
        xytext=(8, -4),
        fontsize=8,
        color=TEXT2,
    )
    axes[0].annotate(
        "intermediate focus",
        pts[0, [0, 2]],
        textcoords="offset points",
        xytext=(8, -10),
        fontsize=8,
        color=TEXT2,
    )
    axes[0].annotate(
        "mask",
        lay.mask_point[[0, 2]],
        textcoords="offset points",
        xytext=(8, 4),
        fontsize=8,
        color=TEXT2,
    )
    axes[0].annotate(
        "wafer", (0.16, 0), textcoords="offset points", xytext=(4, -3), fontsize=8, color=TEXT2
    )
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def run_figures(state, out: Path) -> list[str]:
    files = []
    S = state.setup

    def put(fig, name):
        save(fig, out / name)
        files.append(name)

    put(
        ledger_plot(S.ledger_pattern, "Power arriving at each element (patterned field)"),
        "ledger.png",
    )
    if state.records:
        put(lot_plot(state.records, S.baseline["cd"]), "lot.png")
        put(exposure_plot(state), "exposure.png")
        put(window_plot(state), "window.png")
        if state.last.get("zernike"):
            put(wavefront_plot(state), "wavefront.png")
    put(machine_plot(), "machine.png")
    return files
