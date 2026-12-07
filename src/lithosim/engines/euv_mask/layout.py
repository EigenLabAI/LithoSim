"""Mask layouts: polygons, test patterns, rasterisation and GDSII files.

A :class:`Layout` is a periodic tile of size ``(width, height)`` [m] holding simple
polygons (vertex lists) that mark the **absorber**. Dimensions are wafer-scale unless
``scale`` says otherwise; :meth:`Layout.scaled` converts to mask scale (x4 for the
default projection).

Rasterisation returns the absorber coverage of every pixel in [0, 1]: exact for
axis-aligned rectangles, supersampled (``s x s`` sub-pixels, even-odd rule) for any
other polygon. Pixel (i, j) covers ``[j dx, (j+1) dx] x [i dy, (i+1) dy]``.

GDSII: a minimal reader/writer for flat libraries of BOUNDARY elements (the subset
this engine produces and needs). Structure references are refused with a clear
error rather than silently flattened wrongly.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Polygon:
    vertices: tuple[tuple[float, float], ...]  # (x, y) [m], not closed

    @classmethod
    def rect(cls, x0: float, x1: float, y0: float, y1: float) -> Polygon:
        return cls(((x0, y0), (x1, y0), (x1, y1), (x0, y1)))

    @property
    def xy(self) -> np.ndarray:
        return np.asarray(self.vertices, float)

    @property
    def area(self) -> float:
        """Shoelace area (positive)."""
        x, y = self.xy[:, 0], self.xy[:, 1]
        return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    @property
    def is_rect(self) -> bool:
        v = self.xy
        return len(v) == 4 and len(set(v[:, 0])) == 2 and len(set(v[:, 1])) == 2

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        v = self.xy
        return (
            float(v[:, 0].min()),
            float(v[:, 0].max()),
            float(v[:, 1].min()),
            float(v[:, 1].max()),
        )

    def moved(self, dx: float, dy: float) -> Polygon:
        return Polygon(tuple((x + dx, y + dy) for x, y in self.vertices))

    def scaled(self, s: float) -> Polygon:
        return Polygon(tuple((x * s, y * s) for x, y in self.vertices))


@dataclass(frozen=True)
class Layout:
    width: float  # tile size along x [m]
    height: float
    polygons: tuple[Polygon, ...] = ()
    name: str = "layout"
    scale: float = 1.0  # 1 = wafer scale, 4 = mask scale
    layer: int = 1
    meta: dict = field(default_factory=dict)

    def scaled(self, s: float) -> Layout:
        return replace(
            self,
            width=self.width * s,
            height=self.height * s,
            polygons=tuple(p.scaled(s) for p in self.polygons),
            scale=self.scale * s,
        )

    @property
    def absorber_area(self) -> float:
        return float(sum(p.area for p in self.polygons))


# -------------------------------------------------------------- rasterisation
def _rect_coverage(x0, x1, y0, y1, nx, ny, dx, dy) -> np.ndarray:
    """Exact area fraction of the rectangle in every pixel of a non-periodic grid."""
    ex = np.arange(nx + 1) * dx
    ey = np.arange(ny + 1) * dy
    cx = np.clip(np.minimum(ex[1:], x1) - np.maximum(ex[:-1], x0), 0, None) / dx
    cy = np.clip(np.minimum(ey[1:], y1) - np.maximum(ey[:-1], y0), 0, None) / dy
    return cy[:, None] * cx[None, :]


def rect_coverage_periodic(x0, x1, y0, y1, nx, ny, dx, dy) -> np.ndarray:
    """As :func:`_rect_coverage` on a periodic tile (the rectangle may cross an edge)."""
    W, H = nx * dx, ny * dy
    out = np.zeros((ny, nx))
    kx0, kx1 = int(np.floor(x0 / W)), int(np.floor((x1 - 1e-18) / W))
    ky0, ky1 = int(np.floor(y0 / H)), int(np.floor((y1 - 1e-18) / H))
    for kx in range(kx0, kx1 + 1):
        for ky in range(ky0, ky1 + 1):
            out += _rect_coverage(
                x0 - kx * W, x1 - kx * W, y0 - ky * H, y1 - ky * H, nx, ny, dx, dy
            )
    return out


def points_inside(vertices: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Even-odd (crossing-number) test of the points ``(X, Y)`` against a polygon."""
    inside = np.zeros(X.shape, bool)
    x0, y0 = vertices[:, 0], vertices[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    for xa, ya, xb, yb in zip(x0, y0, x1, y1, strict=True):
        if ya == yb:
            continue
        straddle = (ya > Y) != (yb > Y)
        xi = xa + (Y - ya) * (xb - xa) / (yb - ya)
        inside ^= straddle & (xi > X)
    return inside


def rasterize(layout: Layout, nx: int, ny: int, supersample: int = 8) -> np.ndarray:
    """Absorber coverage (ny, nx) in [0, 1] of a periodic tile.

    Overlapping polygons are merged (coverage is clipped to 1)."""
    dx, dy = layout.width / nx, layout.height / ny
    cov = np.zeros((ny, nx))
    s = int(supersample)
    for p in layout.polygons:
        if p.is_rect:
            x0, x1, y0, y1 = p.bounds
            cov += rect_coverage_periodic(x0, x1, y0, y1, nx, ny, dx, dy)
            continue
        # supersampled even-odd test on the pixels of the bounding box (periodic images)
        x0, x1, y0, y1 = p.bounds
        j0, j1 = int(np.floor(x0 / dx)), int(np.ceil(x1 / dx))
        i0, i1 = int(np.floor(y0 / dy)), int(np.ceil(y1 / dy))
        sub = (np.arange(s) + 0.5) / s
        xs = (np.arange(j0, j1)[:, None] + sub[None, :]).ravel() * dx
        ys = (np.arange(i0, i1)[:, None] + sub[None, :]).ravel() * dy
        X, Y = np.meshgrid(xs, ys)
        inside = points_inside(p.xy, X, Y)
        frac = inside.reshape(i1 - i0, s, j1 - j0, s).mean(axis=(1, 3))
        ii = np.arange(i0, i1) % ny
        jj = np.arange(j0, j1) % nx
        np.add.at(cov, (ii[:, None], jj[None, :]), frac)
    return np.clip(cov, 0.0, 1.0)


# --------------------------------------------------------------- test patterns
def line_space(pitch: float, cd: float, periods: int = 1, height: float | None = None) -> Layout:
    """Vertical absorber lines of width ``cd`` on ``pitch`` (lines along y)."""
    W = pitch * periods
    H = height or pitch
    polys = tuple(
        Polygon.rect((k + 0.5) * pitch - cd / 2, (k + 0.5) * pitch + cd / 2, 0.0, H)
        for k in range(periods)
    )
    return Layout(W, H, polys, name=f"ls_p{pitch * 1e9:.0f}_cd{cd * 1e9:.0f}")


def isolated_line(cd: float, width: float, height: float | None = None) -> Layout:
    """One vertical line in a wide tile (periodic images ``width`` apart)."""
    H = height or width
    return Layout(
        width,
        H,
        (Polygon.rect(width / 2 - cd / 2, width / 2 + cd / 2, 0.0, H),),
        name=f"iso_cd{cd * 1e9:.0f}",
    )


def contact_array(pitch: float, cd: float) -> Layout:
    """Square absorber pillars of side ``cd`` on a square ``pitch`` (dark dots)."""
    c = pitch / 2
    return Layout(
        pitch,
        pitch,
        (Polygon.rect(c - cd / 2, c + cd / 2, c - cd / 2, c + cd / 2),),
        name=f"dots_p{pitch * 1e9:.0f}_cd{cd * 1e9:.0f}",
    )


def elbow(cd: float, arm: float, tile: float) -> Layout:
    """An L-shaped corner of line width ``cd`` and arm length ``arm``."""
    x0 = y0 = (tile - arm) / 2
    v = Polygon.rect(x0, x0 + cd, y0, y0 + arm)
    h = Polygon.rect(x0 + cd, x0 + arm, y0, y0 + cd)
    return Layout(tile, tile, (v, h), name=f"elbow_cd{cd * 1e9:.0f}")


def line_end(cd: float, gap: float, tile: float) -> Layout:
    """Two collinear vertical lines facing each other across ``gap`` (tip to tip)."""
    xc = tile / 2
    a = Polygon.rect(xc - cd / 2, xc + cd / 2, 0.0, tile / 2 - gap / 2)
    b = Polygon.rect(xc - cd / 2, xc + cd / 2, tile / 2 + gap / 2, tile)
    return Layout(tile, tile, (a, b), name=f"lineend_cd{cd * 1e9:.0f}_gap{gap * 1e9:.0f}")


def tee(cd: float, arm: float, tile: float) -> Layout:
    """A T junction: a horizontal bar with a vertical stem."""
    xc = tile / 2
    y0 = (tile - arm) / 2
    bar = Polygon.rect(xc - arm / 2, xc + arm / 2, y0 + arm - cd, y0 + arm)
    stem = Polygon.rect(xc - cd / 2, xc + cd / 2, y0, y0 + arm - cd)
    return Layout(tile, tile, (bar, stem), name=f"tee_cd{cd * 1e9:.0f}")


PATTERNS = {
    "line_space": line_space,
    "isolated_line": isolated_line,
    "contact_array": contact_array,
    "elbow": elbow,
    "line_end": line_end,
    "tee": tee,
}


# ---------------------------------------------------------------------- GDSII
_HEADER, _BGNLIB, _LIBNAME, _UNITS, _ENDLIB = 0x0002, 0x0102, 0x0206, 0x0305, 0x0400
_BGNSTR, _STRNAME, _ENDSTR, _BOUNDARY = 0x0502, 0x0606, 0x0700, 0x0800
_LAYER, _DATATYPE, _XY, _ENDEL = 0x0D02, 0x0E02, 0x1003, 0x1100
_SREF, _AREF = 0x0A00, 0x0B00


def _real8(x: float) -> bytes:
    """GDSII 8-byte excess-64 base-16 real."""
    if x == 0:
        return b"\x00" * 8
    sign = 0x80 if x < 0 else 0
    x = abs(x)
    e = 64
    while x >= 1:
        x /= 16
        e += 1
    while x < 1 / 16:
        x *= 16
        e -= 1
    mant = int(round(x * 2**56))
    if mant >= 2**56:
        mant //= 16
        e += 1
    return bytes([sign | e]) + mant.to_bytes(7, "big")


def _from_real8(b: bytes) -> float:
    sign = -1 if b[0] & 0x80 else 1
    e = (b[0] & 0x7F) - 64
    return sign * int.from_bytes(b[1:], "big") / 2**56 * 16.0**e


def _rec(tag: int, data: bytes = b"") -> bytes:
    if len(data) % 2:
        data += b"\x00"
    return struct.pack(">HH", len(data) + 4, tag) + data


def write_gds(layout: Layout, path: Path | str, db_unit: float = 1e-10, datatype: int = 0) -> int:
    """Write ``layout`` as one flat GDSII structure; returns the number of polygons.

    Coordinates are stored as integers in ``db_unit`` [m] (default 0.1 nm) at the
    layout's own scale; the user unit is 1 um."""
    stamp = struct.pack(">12h", *([2026, 1, 1, 0, 0, 0] * 2))
    out = [
        _rec(_HEADER, struct.pack(">h", 600)),
        _rec(_BGNLIB, stamp),
        _rec(_LIBNAME, b"EUVMASK"),
        _rec(_UNITS, _real8(db_unit / 1e-6) + _real8(db_unit)),
        _rec(_BGNSTR, stamp),
        _rec(_STRNAME, layout.name.upper().encode("ascii", "replace")[:32]),
    ]
    for p in layout.polygons:
        v = np.rint(p.xy / db_unit).astype(int)
        v = np.vstack([v, v[:1]])
        out += [
            _rec(_BOUNDARY),
            _rec(_LAYER, struct.pack(">h", layout.layer)),
            _rec(_DATATYPE, struct.pack(">h", datatype)),
            _rec(_XY, struct.pack(f">{v.size}i", *v.ravel())),
            _rec(_ENDEL),
        ]
    out += [_rec(_ENDSTR), _rec(_ENDLIB)]
    Path(path).write_bytes(b"".join(out))
    return len(layout.polygons)


def read_gds(
    path: Path | str,
    layer: int | None = None,
    width: float | None = None,
    height: float | None = None,
    scale: float = 1.0,
) -> Layout:
    """Read the BOUNDARY polygons of a flat GDSII file (optionally one ``layer``).

    ``width``/``height`` default to the bounding box measured from the origin."""
    data = Path(path).read_bytes()
    pos, db_m = 0, 1e-9
    polys: list[Polygon] = []
    name, cur_layer, in_boundary, xy = "gds", None, False, None
    while pos < len(data):
        size, tag = struct.unpack(">HH", data[pos : pos + 4])
        body = data[pos + 4 : pos + size]
        pos += size
        if tag == _UNITS:
            db_m = _from_real8(body[8:16])
        elif tag == _STRNAME:
            name = body.rstrip(b"\x00").decode("ascii").lower()
        elif tag in (_SREF, _AREF):
            raise NotImplementedError(
                "hierarchical GDSII (SREF/AREF) is not supported; flatten first"
            )
        elif tag == _BOUNDARY:
            in_boundary, cur_layer, xy = True, None, None
        elif tag == _LAYER and in_boundary:
            cur_layer = struct.unpack(">h", body)[0]
        elif tag == _XY and in_boundary:
            v = np.array(struct.unpack(f">{len(body) // 4}i", body), float).reshape(-1, 2) * db_m
            xy = v[:-1] if np.allclose(v[0], v[-1]) else v
        elif tag == _ENDEL and in_boundary:
            if xy is not None and (layer is None or cur_layer == layer):
                polys.append(Polygon(tuple(map(tuple, xy))))
            in_boundary = False
        elif tag == _ENDLIB:
            break
    if polys:
        allv = np.vstack([p.xy for p in polys])
        width = width or float(allv[:, 0].max())
        height = height or float(allv[:, 1].max())
    return Layout(
        width or 0.0, height or 0.0, tuple(polys), name=name, scale=scale, layer=layer or 1
    )


def coverage_to_rects(cov: np.ndarray, dx: float, dy: float, level: float = 0.5) -> list[Polygon]:
    """Rectangles covering the pixels with ``cov >= level`` (runs merged along x and
    then along y), for exporting a rasterised mask to GDSII."""
    b = cov >= level
    ny, nx = b.shape
    open_runs: dict[tuple[int, int], int] = {}
    rects: list[Polygon] = []
    for i in range(ny + 1):
        runs = set()
        if i < ny:
            row = np.concatenate([[False], b[i], [False]])
            d = np.diff(row.astype(int))
            runs = set(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))
        for r in list(open_runs):
            if r not in runs:
                i0 = open_runs.pop(r)
                rects.append(Polygon.rect(r[0] * dx, r[1] * dx, i0 * dy, i * dy))
        for r in runs:
            open_runs.setdefault(r, i)
    return rects
