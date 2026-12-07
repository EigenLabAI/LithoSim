"""The mask engine behind one small interface.

:class:`MaskEngine` holds a blank, an absorber and a pattern and answers the two
questions a projection engine asks of a mask:

* ``solve({"theta": ..., "pol": ..., "model": ...})`` -> :class:`DiffractionOrders`
  of the line/space pattern for one illumination direction (``model``: rigorous or
  kirchhoff);
* ``field(layout, nx, ny)`` -> :class:`MaskField`, the thin-mask complex reflection
  map of any layout.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .common.contracts import DiffractionOrders, MaskField, Meta
from .layout import Layout
from .multilayer import CRA, LAMBDA0, Absorber, MaskBlank
from .rcwa import LineSpaceMask
from .thinmask import ThinMaskOptics, from_layout, thin_optics


@dataclass
class MaskEngine:
    blank: MaskBlank = field(default_factory=MaskBlank)
    absorber: Absorber = field(default_factory=Absorber)
    pitch: float = 176e-9  # mask-scale pitch of the line/space pattern [m]
    line_cd: float = 88e-9
    sidewall_deg: float = 90.0
    wavelength: float = LAMBDA0
    harmonics: int = 20
    name: str = "euv_mask"

    @property
    def line_space(self) -> LineSpaceMask:
        return LineSpaceMask(self.pitch, self.line_cd, self.blank, self.absorber, self.sidewall_deg)

    def optics(self, theta: float = CRA, pol: str = "TE") -> ThinMaskOptics:
        return thin_optics(self.blank, self.absorber, theta, self.wavelength, pol)

    def solve(self, inputs: dict | None = None) -> DiffractionOrders:
        inputs = inputs or {}
        theta = float(inputs.get("theta", CRA))
        pol = inputs.get("pol", "TE")
        model = inputs.get("model", "rigorous")
        ls = self.line_space
        if model == "rigorous":
            o = ls.rigorous(theta, pol, self.harmonics, self.wavelength)
            meta = Meta(fidelity="high", flags=["rcwa", f"harmonics:{self.harmonics}"])
        elif model == "kirchhoff":
            o = ls.kirchhoff(theta, pol, self.harmonics, self.wavelength)
            meta = Meta(fidelity="reduced", flags=["thin_mask"])
        else:
            raise ValueError("model must be 'rigorous' or 'kirchhoff'")
        out = DiffractionOrders(
            o.m, o.amplitude, o.alpha, self.pitch, self.wavelength, theta, pol, meta
        )
        out.validate()
        return out

    def field(
        self, layout: Layout, nx: int, ny: int, theta: float = CRA, pol: str = "TE"
    ) -> MaskField:
        mf = from_layout(layout, self.optics(theta, pol), nx, ny)
        mf.validate()
        return mf
