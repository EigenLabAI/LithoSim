"""``lithosim {run,validate,info,serve,view}`` (also ``python -m lithosim``)."""

from __future__ import annotations

import argparse
import json
import sys

import yaml


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lithosim", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="coupled run of the whole machine over a lot")
    r.add_argument("--config", help="YAML config (default: three wafers of 16 nm lines)")
    r.add_argument("--out", default="runs/demo")
    r.add_argument("--no-plots", action="store_true")
    r.add_argument("--resume", help="checkpoint.json of an earlier run to continue")
    v = sub.add_parser("validate", help="coupling, conservation and reproducibility checks")
    v.add_argument("--group", action="append", help="run only this group (repeatable)")
    v.add_argument(
        "--engines", action="store_true", help="also run every engine's own validation suite"
    )
    sub.add_parser("info", help="versions and the vendored engines with their hashes")
    s = sub.add_parser("serve", help="local run service and 3-D viewer")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--runs", default="runs/service")
    w = sub.add_parser("view", help="write the self-contained 3-D viewer of a finished run")
    w.add_argument("run", help="run folder (with scene.json)")
    w.add_argument("--out", help="HTML file (default: <run>/viewer.html)")
    args = ap.parse_args(argv)

    if args.cmd == "run":
        from .run import run

        cfg = yaml.safe_load(open(args.config)) if args.config else {}
        out = run(cfg, args.out, plots=not args.no_plots, resume=args.resume)
        m = {k: v for k, v in out["metrics"].items() if k != "components"}
        print(json.dumps(m, indent=1, default=float))
        print(f"wrote {args.out} in {out['elapsed_s']:.1f} s")
    elif args.cmd == "validate":
        from .validation import run as run_validation

        rows = run_validation(args.group, engines=args.engines)
        for x in rows:
            print(
                f"{'PASS' if x['pass'] else 'FAIL'}  {x['value']:.3e} {x['kind']} "
                f"{x['limit']:.1e}  {x['check']}"
            )
        bad = sum(not x["pass"] for x in rows)
        print(f"{len(rows) - bad}/{len(rows)} checks passed")
        return 1 if bad else 0
    elif args.cmd == "info":
        from . import SCHEMA, __version__
        from .engines.euv_stage.common.provenance import versions
        from .run import components_report

        info = {"lithosim": __version__, "schema": SCHEMA, **versions()}
        info["engines"] = components_report()
        print(json.dumps(info, indent=1))
    elif args.cmd == "serve":
        from .service import serve

        serve(args.host, args.port, args.runs)
    elif args.cmd == "view":
        from pathlib import Path

        from .viewer_export import write

        run_dir = Path(args.run)
        out = write(
            args.out or run_dir / "viewer.html", json.loads((run_dir / "scene.json").read_text())
        )
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
