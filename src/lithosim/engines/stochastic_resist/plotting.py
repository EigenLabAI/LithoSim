"""Figures for the stochastic resist engine.

Colour use: fixed categorical slots for series (never re-ordered), one-hue ramps
for magnitudes (dose, acid, protected fraction), text in neutral inks.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .metrics import contour_lines  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
BLUES = LinearSegmentedColormap.from_list(
    "blue_ramp", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
ORANGES = LinearSegmentedColormap.from_list(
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
NM = 1e-9


def save(fig, path) -> str:
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return Path(path).name


def _extent(grid):
    x, y = grid.x() / NM, grid.y() / NM
    h = grid.pixel / NM / 2
    return [x[0] - h, x[-1] + h, y[0] - h, y[-1] + h]


def pipeline(img, grid, ex_det, ex_sto, title: str = ""):
    """Aerial image -> acids (one realisation) -> protected fraction -> printed edges."""
    fig, axs = plt.subplots(1, 4, figsize=(13, 4.4), constrained_layout=True, sharey=True)
    ext = _extent(grid)
    kw = dict(origin="lower", extent=ext, aspect="equal", interpolation="nearest")
    im = axs[0].imshow(img.intensity, cmap=BLUES, vmin=0, **kw)
    fig.colorbar(im, ax=axs[0], shrink=0.7, label="intensity (clear field = 1)")
    axs[0].set_title("Aerial image")
    acid_cols = ex_sto.acid0.sum(axis=0) * grid.pixel**2 * ex_sto.dz
    im = axs[1].imshow(acid_cols, cmap=ORANGES, vmin=0, **kw)
    fig.colorbar(im, ax=axs[1], shrink=0.7, label="acids per pixel column")
    axs[1].set_title("Acids after exposure (one trial)")
    im = axs[2].imshow(ex_sto.m[-1], cmap=BLUES.reversed(), vmin=0, vmax=1, **kw)
    fig.colorbar(im, ax=axs[2], shrink=0.7, label="protected fraction m")
    axs[2].set_title("After bake (film bottom)")
    axs[3].imshow(ex_sto.phi <= 0, cmap="Greys", vmin=0, vmax=1.6, **kw)
    for c in contour_lines(ex_sto.phi, grid):
        axs[3].plot(c[:, 0] / NM, c[:, 1] / NM, color=SERIES[1], lw=1.0)
    for c in contour_lines(ex_det.phi, grid):
        axs[3].plot(c[:, 0] / NM, c[:, 1] / NM, color=SERIES[0], lw=1.2, ls="--")
    axs[3].plot([], [], color=SERIES[1], label="stochastic edge")
    axs[3].plot([], [], color=SERIES[0], ls="--", label="deterministic edge")
    axs[3].legend(
        fontsize=7.5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
        handlelength=1.6,
        columnspacing=1.0,
    )
    axs[3].set_title("Developed resist (white = cleared)")
    for ax in axs:
        ax.set_xlabel("x [nm]")
        ax.grid(False)
    axs[0].set_ylabel("y [nm]")
    if title:
        fig.suptitle(title, fontsize=10.5)
    return fig


def dose_curves(summary, title: str = "", deterministic: bool = True):
    """CD, LER/LWR and defect probability against dose, with 95 % CIs."""
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    d = summary["dose_mJ_cm2"].to_numpy()
    ax = axs[0]
    ax.fill_between(d, summary.cd_lo / NM, summary.cd_hi / NM, color=SERIES[1], alpha=0.2, lw=0)
    ax.plot(
        d,
        summary.cd_mean / NM,
        color=SERIES[1],
        marker="o",
        ms=5,
        lw=2,
        label="stochastic (mean, 95 % CI)",
    )
    if deterministic and "cd_deterministic" in summary:
        ax.plot(
            d,
            summary.cd_deterministic / NM,
            color=SERIES[0],
            ls="--",
            marker="s",
            ms=4,
            lw=1.6,
            label="deterministic",
        )
    ax.set_xlabel("dose [mJ/cm²]")
    ax.set_ylabel("CD [nm]")
    ax.set_title("Printed CD")
    ax.legend(fontsize=8)
    ax = axs[1]
    if "ler_mean" in summary:
        for k, col, lab in (("ler", SERIES[1], "LER (3σ)"), ("lwr", SERIES[2], "LWR (3σ)")):
            ax.fill_between(
                d, summary[f"{k}_lo"] / NM, summary[f"{k}_hi"] / NM, color=col, alpha=0.2, lw=0
            )
            ax.plot(d, summary[f"{k}_mean"] / NM, color=col, marker="o", ms=5, lw=2, label=lab)
        ax.set_ylabel("roughness [nm]")
        ax.set_title("Line-edge and line-width roughness")
    else:
        ax.plot(
            d,
            summary.cdu_3sigma / NM,
            color=SERIES[1],
            marker="o",
            ms=5,
            lw=2,
            label="CDU between trials (3σ)",
        )
        ax.plot(
            d,
            3 * summary.cd_sigma_within / NM,
            color=SERIES[2],
            marker="o",
            ms=5,
            lw=2,
            label="CDU within a trial (3σ)",
        )
        ax.set_ylabel("CD uniformity [nm]")
        ax.set_title("Contact CD uniformity")
    ax.set_xlabel("dose [mJ/cm²]")
    ax.legend(fontsize=8)
    ax = axs[2]
    keys = (
        [("p_line_broken", "line broken"), ("p_space_bridged", "space bridged")]
        if "p_line_broken" in summary
        else [("p_contact_missing", "contact missing"), ("p_contact_merged", "contacts merged")]
    )
    for i, (k, lab) in enumerate(keys):
        col = SERIES[3 + i]
        y = summary[k].to_numpy()
        lo, hi = summary[f"{k}_lo"].to_numpy(), summary[f"{k}_hi"].to_numpy()
        seen = y > 0
        ax.errorbar(
            d[seen],
            y[seen],
            yerr=[y[seen] - np.maximum(lo[seen], 1e-6), hi[seen] - y[seen]],
            color=col,
            marker="o",
            ms=5,
            lw=2,
            capsize=3,
            label=f"{lab} (observed)",
        )
        ax.plot(
            d[~seen],
            hi[~seen],
            ls="none",
            marker="v",
            ms=7,
            mfc="white",
            mec=col,
            mew=1.6,
            label=f"{lab}: none seen, 95 % upper bound",
        )
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1.5)
    ax.set_xlabel("dose [mJ/cm²]")
    ax.set_ylabel("failure probability per feature")
    ax.set_title("Stochastic defects (Clopper–Pearson 95 %)")
    ax.legend(fontsize=8)
    if title:
        fig.suptitle(title, fontsize=10.5)
    return fig


def run_figures(img, grid, pat, ex_det, ex_sto, summary, out: Path) -> list[str]:
    out = Path(out)
    return [
        save(pipeline(img, grid, ex_det, ex_sto), out / "pipeline.png"),
        save(dose_curves(summary), out / "dose_curves.png"),
    ]
