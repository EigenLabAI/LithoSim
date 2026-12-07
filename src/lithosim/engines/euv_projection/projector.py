"""The projection engine behind one small interface.

:class:`ProjectionEngine` holds a pupil, a source and the imaging options and answers
the question a resist engine asks: what intensity reaches the wafer?

``solve({"mask": MaskField, "focus": z or [z...], "dose": D, "zernike": {j: a_j}})``
returns an :class:`AerialImage` on the wafer grid of the mask field (a stack when
several focus values are given). ``zernike`` adds to the pupil's own aberration, which
is how a thermal engine's mirror deformation enters.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .common.contracts import AerialImage, MaskField, Meta
from .imaging import imager_for
from .pupil import Pupil
from .source import Source
from .throughput import Throughput


@dataclass
class ProjectionEngine:
    pupil: Pupil = field(default_factory=Pupil)
    source: Source = field(default_factory=Source)
    vector: bool = False
    polarisation: str = "unpolarised"
    throughput: Throughput | None = None
    name: str = "euv_projection"

    def pupil_with(self, zernike: dict | None) -> Pupil:
        if not zernike:
            return self.pupil
        z = dict(self.pupil.zernike)
        for j, a in zernike.items():
            z[int(j)] = z.get(int(j), 0.0) + float(a)
        return self.pupil.with_(zernike=z)

    def imager(self, mask: MaskField, focus: float = 0.0, zernike: dict | None = None):
        return imager_for(
            mask,
            self.pupil_with(zernike),
            self.source,
            focus=float(focus),
            vector=self.vector,
            polarisation=self.polarisation,
        )

    def solve(self, inputs: dict) -> AerialImage:
        mask: MaskField = inputs["mask"]
        focus = np.atleast_1d(np.asarray(inputs.get("focus", 0.0), float))
        dose = inputs.get("dose", self.throughput.dose if self.throughput else None)
        ims = [self.imager(mask, z, inputs.get("zernike")) for z in focus]
        stack = np.array([im.image(mask.field) for im in ims])
        im0 = ims[0]
        flags = [
            "vector" if self.vector else "scalar",
            f"source_points:{im0.w.size}",
            f"na:{self.pupil.na}",
        ]
        if not im0.nyquist_ok:
            flags.append("undersampled")
        out = AerialImage(
            stack[0] if focus.size == 1 else stack,
            im0.dx,
            True,
            Meta(fidelity="medium", valid=im0.nyquist_ok, flags=flags),
            pixel_y=im0.dy,
            focus=focus,
            dose=dose,
            wavelength=self.pupil.wavelength,
        )
        out.validate()
        return out
