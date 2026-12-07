"""``euv-collector {run,validate,reflectivity,info} ...`` (also ``python -m euv_collector``)."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import yaml


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="euv-collector", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="trace a collector configuration")
    r.add_argument("--config", help="YAML config (defaults if omitted)")
    r.add_argument("--out", default="runs/collector")
    r.add_argument("--no-plots", action="store_true")
    sub.add_parser("validate", help="analytic / independent-solver checks")
    sub.add_parser("info", help="package and dependency versions")
    m = sub.add_parser("reflectivity", help="peak reflectance of a Mo/Si design")
    m.add_argument("--preset", choices=["ideal", "realistic"], default="realistic")
    m.add_argument("--angle-deg", type=float, default=0.0)
    m.add_argument("--wavelength-nm", type=float, default=13.5)
    args = ap.parse_args(argv)

    if args.cmd == "run":
        from .run import run

        cfg = yaml.safe_load(open(args.config)) if args.config else {}
        out = run(cfg, args.out, plots=not args.no_plots)
        m_ = out["metrics"]
        keys = (
            "geometric_2pi",
            "inband_mean_reflectance",
            "inband_ce_2pi",
            "inband_delivered_W",
            "budget_closure_residual_W",
            "if_rms_spot_m",
        )
        print(json.dumps({k: m_[k] for k in keys}, indent=1))
        print(f"wrote {args.out} in {out['elapsed_s']:.1f} s")
    elif args.cmd == "info":
        from .common.provenance import versions

        print(json.dumps(versions(), indent=1))
    elif args.cmd == "validate":
        from .validation import run_validation

        rows = run_validation()
        for x in rows:
            print(
                f"{'PASS' if x['pass'] else 'FAIL'}  {x['value']:.3e} {x['kind']} "
                f"{x['limit']:.1e}  {x['check']}"
            )
        bad = sum(not x["pass"] for x in rows)
        print(f"{len(rows) - bad}/{len(rows)} checks passed")
        return 1 if bad else 0
    elif args.cmd == "reflectivity":
        from .multilayer import ideal_mosi, optimize_period, realistic_mosi

        d = ideal_mosi() if args.preset == "ideal" else realistic_mosi()
        wl = args.wavelength_nm * 1e-9
        per, R = optimize_period(d, wl, np.radians(args.angle_deg))
        print(json.dumps({"preset": args.preset, "period_nm": per * 1e9, "R_peak": R}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
