"""Copy the seven engine packages into ``src/lithosim/engines``.

Each engine is an independent project with its own repository. LithoSim does not
depend on them at install time: it carries a copy. This script makes that copy from
sibling checkouts (``../06_euv_collector`` and so on, or the paths given in
``ENGINES``), rewrites absolute self-imports to the vendored location, and writes
``COMPONENTS.json`` with the version and a content hash of every component, so a
copy that has drifted from its source can be detected (``lithosim info``).

    python tools/vendor_engines.py            # copy
    python tools/vendor_engines.py --check    # compare, change nothing
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "src" / "lithosim" / "engines"

# package -> (sibling folder, role, repository)
ENGINES = {
    "euv_source": ("09_euv_source", "source", "CommonCapital/EUV-Source-Simulator"),
    "euv_collector": ("06_euv_collector", "collector", "CommonCapital/EUV-Collector-Simulator"),
    "euv_mask": ("10_euv_mask", "mask", "CommonCapital/EUV-Mask-Simulator"),
    "euv_projection": (
        "11_euv_projection",
        "projection",
        "CommonCapital/EUV-Projection-Simulator",
    ),
    "euv_stage": ("12_euv_stage", "stage", "CommonCapital/EUV-Stage-Simulator"),
    "stochastic_resist": (
        "07_stochastic_resist",
        "resist",
        "CommonCapital/Stochastic-Resist-Simulator",
    ),
    "thermal_vacuum": (
        "08_thermal_vacuum",
        "thermal and vacuum",
        "CommonCapital/EUV-Thermal-Vacuum-Simulator",
    ),
}


def rewritten(text: str, pkg: str) -> str:
    """Absolute imports of the package itself, pointed at the vendored copy."""
    new = f"lithosim.engines.{pkg}"
    text = re.sub(rf"^(\s*from\s+){pkg}(\.|\s)", rf"\g<1>{new}\g<2>", text, flags=re.M)
    return re.sub(rf"^(\s*import\s+){pkg}(\.|\s|$)", rf"\g<1>{new}\g<2>", text, flags=re.M)


def files_of(src: Path) -> list[Path]:
    return sorted(p for p in src.rglob("*.py") if "__pycache__" not in p.parts)


def tree_hash(pairs: list[tuple[str, bytes]]) -> str:
    h = hashlib.sha256()
    for rel, data in pairs:
        h.update(rel.encode())
        h.update(b"\0")
        h.update(data)
    return h.hexdigest()[:16]


def collect(pkg: str, base: Path) -> tuple[dict, list[tuple[str, bytes]]]:
    folder, role, repo = ENGINES[pkg]
    project = base / folder
    src = project / "src" / pkg
    if not src.is_dir():
        raise SystemExit(f"{src} not found")
    version = tomllib.loads((project / "pyproject.toml").read_text())["project"]["version"]
    pairs = [
        (p.relative_to(src).as_posix(), rewritten(p.read_text(), pkg).encode())
        for p in files_of(src)
    ]
    info = {
        "package": pkg,
        "role": role,
        "repository": f"https://github.com/{repo}",
        "version": version,
        "files": len(pairs),
        "lines": sum(d.count(b"\n") for _, d in pairs),
        "sha256_16": tree_hash(pairs),
    }
    return info, pairs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default=str(ROOT.parent), help="folder holding the engine projects")
    ap.add_argument("--check", action="store_true", help="report drift, change nothing")
    a = ap.parse_args(argv)
    base = Path(a.base)
    manifest, drift = {}, []
    for pkg in ENGINES:
        info, pairs = collect(pkg, base)
        manifest[pkg] = info
        dest = DEST / pkg
        if a.check:
            have = (
                [(p.relative_to(dest).as_posix(), p.read_bytes()) for p in files_of(dest)]
                if dest.is_dir()
                else []
            )
            if tree_hash(have) != info["sha256_16"]:
                drift.append(pkg)
            continue
        if dest.exists():
            shutil.rmtree(dest)
        for rel, data in pairs:
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
    if a.check:
        print("in step with the sources" if not drift else f"drifted: {', '.join(drift)}")
        return 1 if drift else 0
    (DEST / "COMPONENTS.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for pkg, info in manifest.items():
        print(f"{pkg:18s} {info['version']}  {info['files']:3d} files  {info['sha256_16']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
