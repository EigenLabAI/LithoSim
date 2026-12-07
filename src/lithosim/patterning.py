"""From a layout to a printed pattern: mask, projection and resist engines in a row.

The layout is given in the ``wafer`` frame, on the tile of the resist engine (sample
``j`` at ``(j - n // 2) pixel``). :func:`mask_field` maps it to the ``mask`` frame
(four times larger, inverted), has the mask engine turn it into a complex reflection
map, and :func:`to_projector` flips that map back onto the wafer grid, which is the
frame part of the mask -> projection contract. :class:`Patterning` then offers

* ``aerial(zernike)``: the through-focus image stack of the projection engine, cached
  and refreshed only when the wavefront changes by more than a tolerance;
* ``develop(exposure, dose)``: the resist engine, deterministic or one seeded
  stochastic trial;
* ``measure(phi)``: CD, placement, edge placement error, roughness and defects.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import config as cf
from .chain import cached
from .engines.euv_mask import layout as mly
from .engines.euv_mask.mask import MaskEngine
from .engines.euv_mask.thinmask import mask_field as thin_field
from .engines.euv_projection.common.contracts import MaskField as ProjectorMask
from .engines.euv_projection.projector import ProjectionEngine
from .engines.euv_projection.pupil import Pupil
from .engines.euv_projection.source import Source
from .engines.euv_stage.common.units import to_si
from .engines.stochastic_resist.common.contracts import AerialImage as ResistImage
from .engines.stochastic_resist.imaging import Contacts, Grid, LineSpace
from .engines.stochastic_resist.metrics import contact_metrics, line_metrics
from .engines.stochastic_resist.simulate import Resist, dose_to_size, simulate
from .frames import ImageMap, pixel_centres


# ----------------------------------------------------------------------- mask
def wafer_rects(pattern, grid: Grid) -> tuple[list[tuple[float, float, float, float]], bool]:
    """Rectangles ``(x0, x1, y0, y1)`` in the wafer frame and whether they are the
    absorber (dark features) or openings in an absorber (clear features)."""
    h = grid.height / 2
    if isinstance(pattern, LineSpace):
        return [
            (c - pattern.cd / 2, c + pattern.cd / 2, -h, h) for c in pattern.line_centres(grid)
        ], True
    s = pattern.size / 2
    return [(cx - s, cx + s, cy - s, cy + s) for cx, cy in pattern.centres(grid)], False


def mask_layout(rects, grid: Grid, image: ImageMap, ny: int | None = None) -> mly.Layout:
    """The wafer rectangles drawn on the reticle.

    A wafer point ``x`` lies at ``sign M x`` in the ``mask`` frame. The mask engine
    rasterises a tile ``[0, W_m]`` whose pixel ``i`` is centred at ``(i + 1/2) dx_m``;
    that centre is the mask-frame point ``(i - n/2 + 1) dx_m``, the image of wafer
    sample ``n - 1 - i``. Hence the offset ``W_m / 2 - dx_m / 2`` below."""
    ny = grid.ny if ny is None else ny
    dxm, dym = grid.pixel * image.mag_x, grid.pixel * image.mag_y
    Wm, Hm = grid.nx * dxm, ny * dym
    ox, oy = Wm / 2 - dxm / 2, Hm / 2 - dym / 2
    polys = []
    for x0, x1, y0, y1 in rects:
        (a0, b0), (a1, b1) = image.to_mask((x0, y0)), image.to_mask((x1, y1))
        if ny == 1:
            polys.append(mly.Polygon.rect(min(a0, a1) + ox, max(a0, a1) + ox, 0.0, Hm))
        else:
            polys.append(
                mly.Polygon.rect(
                    min(a0, a1) + ox, max(a0, a1) + ox, min(b0, b1) + oy, max(b0, b1) + oy
                )
            )
    return mly.Layout(Wm, Hm, tuple(polys), name="lithosim", scale=image.mag_x)


def to_projector(mf, r_clear: complex, image: ImageMap) -> ProjectorMask:
    """Mask -> projection: the reflection map relative to a clear mask, turned onto
    the wafer grid (the projection inverts the image), still at mask scale."""
    f = np.asarray(mf.field) / r_clear
    if image.sign_x < 0:
        f = f[:, ::-1]
    if image.sign_y < 0:
        f = f[::-1, :]
    out = ProjectorMask(
        np.ascontiguousarray(f),
        mf.dx,
        mf.dy,
        (image.mag_x, image.mag_y),
        mf.wavelength,
        mf.theta,
        mf.pol,
    )
    out.validate()
    return out


# ------------------------------------------------------------------ patterning
@dataclass
class Patterning:
    pattern: object
    grid: Grid
    image_map: ImageMap
    mask_engine: MaskEngine
    projector: ProjectionEngine
    resist: Resist
    focus: np.ndarray  # planes of the image stack [m]
    uniform_y: bool
    mask: object = None  # MaskField, mask frame
    r_clear: complex = 1.0
    refresh_tolerance: float = 2e-12
    refreshes: int = 0
    _stack: np.ndarray | None = None
    _zernike: dict = field(default_factory=dict)
    key: str = ""

    # ------------------------------------------------------------- building
    @classmethod
    def build(cls, c: dict) -> Patterning:
        p, o, il = c["pattern"], c["optics"], c["illumination"]
        pitch, cd, px = (to_si(p[k], "length") for k in ("pitch", "cd", "pixel"))
        n = int(p["n_pitches"])
        if p["kind"] == "line_space":
            pat = LineSpace(pitch, cd)
            grid = pat.grid(n, to_si(p["length"], "length"), px)
        else:
            pat = Contacts(pitch, cd)
            grid = pat.grid(n, px)
        wl = to_si(o["wavelength"], "length")
        image = ImageMap()
        me = MaskEngine(wavelength=wl)
        z0 = {int(j): to_si(a, "length") for j, a in (o.get("zernike") or {}).items()}
        proj = ProjectionEngine(
            Pupil(
                na=float(o["na"]), wavelength=wl, zernike=z0, mag_x=image.mag_x, mag_y=image.mag_y
            ),
            Source(
                il["shape"],
                sigma=float(il["sigma"]),
                sigma_in=float(il.get("sigma_in", 0.0)),
                radius=float(il.get("radius", 0.2)),
                n=int(il.get("n", 15)),
            ),
        )
        f0, fr = to_si(o["focus"], "length"), to_si(o["focus_range"], "length")
        focus = f0 + np.linspace(-fr, fr, int(o["focus_planes"]))
        self = cls(
            pat,
            grid,
            image,
            me,
            proj,
            Resist(),
            focus,
            isinstance(pat, LineSpace),
            refresh_tolerance=to_si(c["thermal"]["refresh_tolerance"], "length"),
            key=cf.sub_hash(p, o, il),
        )
        self._make_mask()
        return self

    def _make_mask(self, rects=None, dark: bool = True) -> None:
        """Mask of the configured pattern, or of the given wafer-frame rectangles."""
        if rects is None:
            rects, dark = wafer_rects(self.pattern, self.grid)
        self._stack, self._zernike = None, {}
        ny = 1 if self.uniform_y else self.grid.ny
        lay = mask_layout(rects, self.grid, self.image_map, ny)
        opt = self.mask_engine.optics()
        cov = mly.rasterize(lay, self.grid.nx, ny)
        if not dark:
            cov = 1.0 - cov
        self.mask = thin_field(cov, opt, lay.width / self.grid.nx, lay.height / ny, lay.scale)
        self.mask.meta.frame = "mask"
        self.mask.validate()
        self.r_clear = opt.r_clear

    # --------------------------------------------------------------- optics
    @property
    def mask_reflectance(self) -> float:
        """Reflectance of the clear mask (what the power budget needs)."""
        return float(abs(self.r_clear) ** 2)

    @property
    def pattern_reflected(self) -> float:
        """Mean reflectance of the patterned tile relative to a clear mask."""
        return float(np.mean(np.abs(np.asarray(self.mask.field) / self.r_clear) ** 2))

    def projector_mask(self) -> ProjectorMask:
        return to_projector(self.mask, self.r_clear, self.image_map)

    def _tile(self, stack: np.ndarray) -> np.ndarray:
        if stack.ndim == 2:
            stack = stack[None]
        if self.uniform_y and stack.shape[1] == 1:
            stack = np.repeat(stack, self.grid.ny, axis=1)
        return stack

    def image_at(self, focus, zernike: dict | None = None) -> np.ndarray:
        """Image planes at arbitrary defocus (not cached)."""
        out = self.projector.solve(
            {"mask": self.projector_mask(), "focus": np.atleast_1d(focus), "zernike": zernike}
        )
        return self._tile(np.asarray(out.intensity))

    def aerial(self, zernike: dict | None = None) -> tuple[np.ndarray, bool]:
        """The focus stack ``(n_focus, ny, nx)`` for a wavefront added to the pupil's
        own, and whether it was recomputed. The stack is held while every coefficient
        stays within ``refresh_tolerance`` of the one it was computed for."""
        z = {int(j): float(a) for j, a in (zernike or {}).items()}
        keys = set(z) | set(self._zernike)
        change = max((abs(z.get(j, 0.0) - self._zernike.get(j, 0.0)) for j in keys), default=0.0)
        if self._stack is not None and change <= self.refresh_tolerance:
            return self._stack, False
        self._stack = self.image_at(self.focus, z)
        self._zernike = z
        self.refreshes += 1
        return self._stack, True

    @property
    def held_zernike(self) -> dict:
        return dict(self._zernike)

    # --------------------------------------------------------------- resist
    def develop(self, exposure: np.ndarray, dose: float, seed: int | None = None):
        """Resist engine on a relative exposure map (clear field at nominal dose = 1).
        ``seed = None`` is the deterministic model, otherwise one stochastic trial."""
        img = ResistImage(np.asarray(exposure, float), self.grid.pixel)
        return simulate(img, dose, self.resist, seed=seed, stochastic=seed is not None)

    def dose_to_size(self) -> float:
        """Dose [J/m^2] at which the cold, still machine prints the drawn size."""

        def make():
            stack = self.image_at(float(self.focus[len(self.focus) // 2]))
            img = ResistImage(stack[0], self.grid.pixel)
            return dose_to_size(img, self.grid, self.pattern, self.resist)

        return cached(("dose", self.key), make)

    def measure(self, phi: np.ndarray, shift=(0.0, 0.0)) -> dict:
        """Metrics of a development map. ``shift`` is a rigid displacement of the whole
        pattern that was taken out of the exposure before the resist engine ran (see
        ``Scanner._expose`` for why) and is added back to every position here."""
        g, pat = self.grid, self.pattern
        sx, sy = float(shift[0]), float(shift[1])
        if isinstance(pat, LineSpace):
            m = line_metrics(phi, g, pat)
            e = m.pop("edges")
            L, R = e["left"] + sx, e["right"] + sx
            c = e["centres"][:, None]
            el, er = L - (c - pat.cd / 2), R - (c + pat.cd / 2)
            ok = np.isfinite(el) & np.isfinite(er)
            m["placement"] = float(np.mean(((L + R) / 2 - c)[ok])) if ok.any() else np.nan
            m["placement_y"] = 0.0
            both = np.concatenate([el[ok], er[ok]]) if ok.any() else np.array([np.nan])
            m["epe_rms"] = float(np.sqrt(np.mean(both**2)))
            m["epe_max"] = (
                float(max(abs(np.mean(el[ok])), abs(np.mean(er[ok])))) if ok.any() else np.nan
            )
            m["defects"] = m["rows_broken"] + m["rows_bridged"]
            return m
        m = contact_metrics(phi, g, pat)
        m.pop("areas")
        px, py = self._contact_placement(phi)
        m["placement"], m["placement_y"] = px + sx, py + sy
        m["ler"] = m["lwr"] = np.nan
        m["defects"] = m["contacts_missing"] + m["contacts_merged"]
        m["epe_max"] = float(np.hypot(px + sx, py + sy) + abs(m["cd"] - pat.size) / 2)
        m["epe_rms"] = m["epe_max"]
        return m

    def _contact_placement(self, phi: np.ndarray) -> tuple[float, float]:
        from scipy import ndimage

        g, pat = self.grid, self.pattern
        lab, _ = ndimage.label(phi > 0)
        x, y = pixel_centres(g.nx, g.pixel), pixel_centres(g.ny, g.pixel)
        sx, sy = [], []
        for cx, cy in pat.centres(g):
            k = lab[int(round(cy / g.pixel)) + g.ny // 2, int(round(cx / g.pixel)) + g.nx // 2]
            if k == 0:
                continue
            jj, ii = np.nonzero(lab == k)
            sx.append(x[ii].mean() - cx)
            sy.append(y[jj].mean() - cy)
        return (float(np.mean(sx)), float(np.mean(sy))) if sx else (np.nan, np.nan)
