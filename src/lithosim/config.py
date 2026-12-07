"""Configuration: defaults, units at the boundary, declared model bounds, hashing.

Numbers are SI; strings may carry units (``"32 nm"``, ``"22 mJ/cm^2"``). Sections:

``source``, ``collector``
    passed to the source and collector engines (their own schemas).
``illumination``
    pupil fill: ``shape`` (disc, annular, dipole_x, dipole_y, quasar), ``sigma``,
    ``sigma_in``, ``radius``, ``n`` (source grid).
``optics``
    ``na``, mirror counts and reflectance, in-band ``losses`` (illustrative factors),
    slit and field size, static ``zernike`` {Noll index: metres}, ``focus`` offset and
    the focus grid of the image stack.
``pattern``
    ``kind`` (line_space, contacts), wafer-scale ``pitch`` and ``cd``, tile and pixel,
    mask ``model`` (thin only in the coupled run).
``dose``
    ``target``: ``"auto"`` (dose to size of the cold, still machine) or a dose;
    ``control``: ``fixed`` or ``hold_cd`` (fixed-point dose correction per wafer).
``stage``
    passed to the stage engine (``wafer``, ``mask``, ``scan`` overrides), ``fields``
    simulated per wafer and the exposure ``site``.
``thermal``
    heated projection ``mirror`` (thermal engine schema), which mirror, the Zernike
    terms the machine corrects, the optics refresh tolerance.
``vacuum``
    chamber network (thermal/vacuum engine schema).
``lot``
    ``wafers``, ``fields_per_wafer``, ``overhead`` per wafer.
``resist``
    ``stochastic`` trials per wafer (0 = deterministic only).
``couplings``
    switches for the study of joint effects: ``stage``, ``thermal``, ``dose_noise``.
"""

from __future__ import annotations

import copy
import hashlib
import json

import numpy as np

from .engines.euv_stage.common.units import to_si, ureg

DEFAULT = {
    "seed": 1,
    "source": {},
    "collector": {"sampling": {"n_beta": 40, "n_phi": 48}},
    "illumination": {"shape": "dipole_x", "sigma": 0.7, "sigma_in": 0.0, "radius": 0.2, "n": 15},
    "optics": {
        "na": 0.33,
        "wavelength": "13.5 nm",
        "mirrors_illuminator": 4,
        "mirrors_projection": 6,
        "mirror_reflectance": 0.67,
        # illustrative in-band factors; the gas transmission is computed, not listed
        "losses": {"spectral_filter": 0.80, "pellicle": 0.83, "field_and_slit": 0.60},
        "slit_width": "26 mm",
        "slit_height": "2 mm",
        "field_height": "33 mm",
        "zernike": {},
        "focus": "0 nm",
        "focus_range": "80 nm",
        "focus_planes": 9,
    },
    "pattern": {
        "kind": "line_space",
        "pitch": "32 nm",
        "cd": "16 nm",
        "n_pitches": 4,
        "length": "128 nm",
        "pixel": "1 nm",
        "model": "thin",
    },
    "dose": {"target": "auto", "control": "fixed", "tolerance": 1e-3, "max_iterations": 8},
    "stage": {"fields": 1, "site": 0.5, "wafer": {}, "mask": {}, "scan": {}, "max_speed": 0.5},
    "thermal": {
        "mirror": {},
        "element": "projection mirror 1",
        "modes": 30,
        "corrected": [1, 2, 3],
        "refresh_tolerance": "2 pm",
        "j_max": 36,
    },
    "vacuum": {
        "species": ["H2", "H2O", "N2"],
        "chambers": [
            {"name": "source", "volume": "1 m^3", "loads": {"H2": "2 Pa*m^3/s"}},
            {
                "name": "optics",
                "volume": "4 m^3",
                "loads": {"H2": "0.2 Pa*m^3/s", "N2": "1e-5 Pa*m^3/s"},
                "outgassing_area": "20 m^2",
                "outgassing": {"H2O": ["1e-6 Pa*m/s", 1.0]},
            },
            {
                "name": "wafer",
                "volume": "1 m^3",
                "outgassing_area": "5 m^2",
                "outgassing": {"H2O": ["2e-6 Pa*m/s", 1.0]},
            },
        ],
        "pumps": {
            "source": {"H2": "4 m^3/s", "H2O": "5 m^3/s", "N2": "5 m^3/s"},
            "optics": {"H2": "2 m^3/s", "H2O": "3 m^3/s", "N2": "2.5 m^3/s"},
            "wafer": {"H2": "1 m^3/s", "H2O": "1.5 m^3/s", "N2": "1.2 m^3/s"},
        },
        "links": [
            {"a": "source", "b": "optics", "kind": "aperture", "area": "5 cm^2"},
            {"a": "optics", "b": "wafer", "kind": "aperture", "area": "10 cm^2"},
        ],
        "path": [{"chamber": "source", "length": "1 m"}, {"chamber": "optics", "length": "8 m"}],
        "outgassing_time": "24 h",
    },
    "lot": {"wafers": 3, "fields_per_wafer": 96, "overhead": "12 s"},
    "resist": {"stochastic": 0},
    # disturbances applied to every wafer (a caller of Scanner.advance may override them)
    "inputs": {"focus_offset": "0 nm", "heat": "0 W", "dose_scale": 1.0},
    "couplings": {"stage": True, "thermal": True, "dose_noise": True},
}

# declared model bounds: (section, key) -> (kind, low, high)
BOUNDS = {
    ("optics", "na"): ("dimensionless", 0.05, 0.6),
    ("optics", "mirror_reflectance"): ("dimensionless", 0.3, 0.75),
    ("optics", "focus_range"): ("length", 10e-9, 400e-9),
    ("optics", "focus"): ("length", -300e-9, 300e-9),
    ("optics", "slit_height"): ("length", 0.2e-3, 10e-3),
    ("pattern", "pitch"): ("length", 16e-9, 400e-9),
    ("pattern", "pixel"): ("length", 0.25e-9, 4e-9),
    ("pattern", "length"): ("length", 16e-9, 1024e-9),
    ("illumination", "sigma"): ("dimensionless", 0.0, 1.0),
    ("lot", "wafers"): ("dimensionless", 1, 200),
    ("lot", "fields_per_wafer"): ("dimensionless", 1, 400),
    ("stage", "fields"): ("dimensionless", 1, 12),
    ("resist", "stochastic"): ("dimensionless", 0, 200),
    ("inputs", "focus_offset"): ("length", -200e-9, 200e-9),
    ("inputs", "heat"): ("power", 0.0, 20.0),
    ("inputs", "dose_scale"): ("dimensionless", 0.5, 2.0),
}
MAX_PIXELS = 512 * 512  # of the wafer tile


def dose_si(value) -> float:
    """Dose [J/m^2] from a number (SI) or a string such as ``"22 mJ/cm^2"``."""
    if isinstance(value, int | float | np.number):
        return float(value)
    q = ureg().Quantity(value)
    if not q.check("[mass] / [time] ** 2"):
        raise ValueError(f"{value!r} is not a dose (energy per area)")
    return float(q.to("J/m^2").magnitude)


def merged(cfg: dict | None, base: dict | None = None) -> dict:
    """``cfg`` laid over the defaults, key by key at every depth."""
    out = copy.deepcopy(DEFAULT if base is None else base)
    for k, v in (cfg or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merged(v, out[k])
        else:
            out[k] = copy.deepcopy(v)
    return out


def validate(c: dict) -> list[str]:
    """Raise on a value outside the declared bounds; return non-fatal warnings."""
    unknown = set(c) - set(DEFAULT)
    if unknown:
        raise ValueError(f"unknown configuration section(s): {sorted(unknown)}")
    for (sec, key), (kind, lo, hi) in BOUNDS.items():
        v = to_si(c[sec][key], kind)
        if not lo <= v <= hi:
            raise ValueError(
                f"{sec}.{key} = {c[sec][key]!r} is outside the model bounds [{lo}, {hi}]"
            )
    p = c["pattern"]
    if p["kind"] not in ("line_space", "contacts"):
        raise ValueError("pattern.kind must be line_space or contacts")
    if p["model"] != "thin":
        raise ValueError("pattern.model must be thin (the coupled run uses the thin-mask model)")
    pitch, cd, px = (to_si(p[k], "length") for k in ("pitch", "cd", "pixel"))
    if not 0 < cd < pitch:
        raise ValueError("pattern.cd must lie between 0 and the pitch")
    if abs(round(pitch / px) - pitch / px) > 1e-6:
        raise ValueError("pattern.pitch must be a whole number of pixels")
    nx = round(int(p["n_pitches"]) * pitch / px)
    ny = nx if p["kind"] == "contacts" else round(to_si(p["length"], "length") / px)
    if nx * ny > MAX_PIXELS:
        raise ValueError(f"wafer tile of {nx} x {ny} pixels exceeds the limit of {MAX_PIXELS}")
    if c["dose"]["control"] not in ("fixed", "hold_cd"):
        raise ValueError("dose.control must be fixed or hold_cd")
    if c["dose"]["target"] != "auto":
        d = dose_si(c["dose"]["target"])
        if not 10 <= d <= 5000:
            raise ValueError("dose.target must lie between 1 and 500 mJ/cm^2")
    warn = []
    k1 = cd * to_si(c["optics"]["na"], "dimensionless") / to_si(c["optics"]["wavelength"], "length")
    if k1 < 0.25:
        raise ValueError(f"k1 = {k1:.2f} is below the diffraction limit of 0.25")
    if k1 < 0.3:
        warn.append(f"k1 = {k1:.2f}: little image contrast")
    return warn


def config_hash(c: dict) -> str:
    return hashlib.sha256(json.dumps(c, sort_keys=True, default=str).encode()).hexdigest()[:12]


def sub_hash(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]
