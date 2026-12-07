"""``stochastic-resist {run,validate,info}`` (also ``python -m stochastic_resist``)."""

from __future__ import annotations

import argparse
import json
import sys

import yaml


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="stochastic-resist", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="deterministic + Monte Carlo exposure of a pattern")
    r.add_argument("--config", help="YAML config (defaults if omitted)")
    r.add_argument("--out", default="runs/demo")
    r.add_argument("--trials", type=int, help="override the number of trials per dose")
    r.add_argument("--no-plots", action="store_true")
    sub.add_parser("validate", help="closed-form, exact-law and convergence checks")
    sub.add_parser("info", help="package and dependency versions")
    args = ap.parse_args(argv)

    if args.cmd == "run":
        from .run import run

        cfg = yaml.safe_load(open(args.config)) if args.config else {}
        if args.trials is not None:
            cfg.setdefault("monte_carlo", {})["trials"] = args.trials
        out = run(cfg, args.out, plots=not args.no_plots)
        print(json.dumps(out["metrics"], indent=1, default=float))
        print(f"wrote {args.out} in {out['elapsed_s']:.1f} s")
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
    elif args.cmd == "info":
        from .common.provenance import versions

        print(json.dumps(versions(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
