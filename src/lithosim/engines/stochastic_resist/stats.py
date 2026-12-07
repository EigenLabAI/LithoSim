"""Monte Carlo summaries with confidence intervals.

Per dose: mean CD and its trial-to-trial spread (CDU = 3 sigma), mean LER and LWR
with Student-t 95 % intervals over trials, and defect probabilities per feature
with exact Clopper-Pearson 95 % intervals. Trials are independent (distinct
seeds), so trial means are the unit of replication for CD, LER and LWR.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .imaging import Contacts, LineSpace
from .metrics import clopper_pearson


def t_interval(x, level: float = 0.95) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (float(x.mean()) if len(x) else np.nan, np.nan, np.nan)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf(0.5 + level / 2, len(x) - 1) * se
    return float(m), float(m - h), float(m + h)


def summarise(trials: pd.DataFrame, pattern) -> pd.DataFrame:
    rows = []
    for d, g in trials.groupby("dose", sort=True):
        n = len(g)
        r = {"dose": float(d), "dose_mJ_cm2": float(d) / 10, "trials": n}
        cd = g["cd"].to_numpy(float)
        r["cd_mean"], r["cd_lo"], r["cd_hi"] = t_interval(cd)
        r["cdu_3sigma"] = float(3 * np.nanstd(cd, ddof=1)) if np.isfinite(cd).sum() > 1 else np.nan
        r["photons_mean"] = float(g["photons"].mean())
        if isinstance(pattern, LineSpace):
            for k in ("ler", "lwr"):
                r[f"{k}_mean"], r[f"{k}_lo"], r[f"{k}_hi"] = t_interval(g[k])
            nl = int(g["n_lines"].iloc[0]) * n
            ns = int(g["n_spaces"].iloc[0]) * n
            kb, kr = int(g["lines_broken"].sum()), int(g["spaces_bridged"].sum())
            r["p_line_broken"] = kb / nl
            r["p_line_broken_lo"], r["p_line_broken_hi"] = clopper_pearson(kb, nl)
            r["p_space_bridged"] = kr / ns
            r["p_space_bridged_lo"], r["p_space_bridged_hi"] = clopper_pearson(kr, ns)
            r["features"] = nl
        elif isinstance(pattern, Contacts):
            nc = int(g["n_contacts"].iloc[0]) * n
            km, kg = int(g["contacts_missing"].sum()), int(g["contacts_merged"].sum())
            r["p_contact_missing"] = km / nc
            r["p_contact_missing_lo"], r["p_contact_missing_hi"] = clopper_pearson(km, nc)
            r["p_contact_merged"] = kg / nc
            r["p_contact_merged_lo"], r["p_contact_merged_hi"] = clopper_pearson(kg, nc)
            r["cd_sigma_within"] = float(g["cd_sigma"].mean())
            r["features"] = nc
        rows.append(r)
    return pd.DataFrame(rows)


__all__ = ["t_interval", "summarise"]
