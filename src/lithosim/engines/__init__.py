"""Vendored copies of the seven engine packages (see ``COMPONENTS.json``).

Each is an independent project with its own repository, tests and validation suite.
The copies are made by ``tools/vendor_engines.py`` and are not edited here.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def components() -> dict:
    """The manifest written when the copies were made."""
    return json.loads((HERE / "COMPONENTS.json").read_text())


def current_hash(package: str) -> str:
    """Content hash of the copy as it is now (same rule as the vendoring script)."""
    root = HERE / package
    h = hashlib.sha256()
    for p in sorted(q for q in root.rglob("*.py") if "__pycache__" not in q.parts):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(b"\0")
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def intact() -> dict[str, bool]:
    """True for every component whose files still match the manifest."""
    return {k: current_hash(k) == v["sha256_16"] for k, v in components().items()}
