"""Optical throughput and dose calibration.

A chain of near-normal multilayer mirrors loses about a third of the light at every
bounce, so the power reaching the wafer is a small fraction of what enters the
illuminator:

``P_wafer = P_IF  R_m^(N_ill + N_po)  R_mask  T_pupil  T_other``

with ``T_pupil`` the fraction of the diffracted light the pupil accepts (1 for an
open frame, less behind an obscuration) and ``T_other`` everything else (pellicle,
spectral purity filter, gas absorption, slit and field losses).

The clear-field irradiance in the exposure slit, ``E0 = P_wafer / A_slit`` [W/m^2],
turns a normalised aerial image into an absolute one, and a scan at speed ``v``
across a slit of height ``h`` delivers the dose ``D = E0 h / v`` [J/m^2].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MJ_CM2 = 10.0  # 1 mJ/cm^2 in J/m^2


@dataclass(frozen=True)
class Throughput:
    power_if: float = 250.0  # in-band power at intermediate focus [W]
    mirror_reflectance: float = 0.67
    mirrors_illuminator: int = 4
    mirrors_projection: int = 6
    mask_reflectance: float = 0.66
    pupil_transmission: float = 1.0
    other: float = 0.40  # pellicle, filter, gas, field and slit losses
    slit_width: float = 26e-3  # across the scan [m]
    slit_height: float = 2.0e-3  # along the scan [m]
    dose: float = 300.0  # resist dose-to-size, clear field [J/m^2] (30 mJ/cm^2)
    field_height: float = 33e-3  # scan length of one field [m]
    fields: int = 96
    overhead: float = 12.0  # per wafer: exchange, alignment, stage stepping [s]

    @property
    def mirrors(self) -> int:
        return self.mirrors_illuminator + self.mirrors_projection

    @property
    def transmission(self) -> float:
        """Intermediate focus -> wafer."""
        return (
            self.mirror_reflectance**self.mirrors
            * self.mask_reflectance
            * self.pupil_transmission
            * self.other
        )

    @property
    def power_wafer(self) -> float:
        return self.power_if * self.transmission

    @property
    def irradiance(self) -> float:
        """Clear-field irradiance in the slit [W/m^2]."""
        return self.power_wafer / (self.slit_width * self.slit_height)

    @property
    def scan_speed(self) -> float:
        """Wafer scan speed that delivers ``dose`` [m/s]."""
        return self.irradiance * self.slit_height / self.dose

    @property
    def exposure_time(self) -> float:
        """Time a point on the wafer spends in the slit [s]."""
        return self.slit_height / self.scan_speed

    @property
    def wafers_per_hour(self) -> float:
        t_field = (self.field_height + self.slit_height) / self.scan_speed
        return 3600.0 / (self.fields * t_field + self.overhead)

    def budget(self) -> list[dict]:
        """Power after each element of the chain."""
        rows, p = (
            [{"element": "intermediate focus", "factor": 1.0, "power_W": self.power_if}],
            self.power_if,
        )
        steps = [
            (
                f"illuminator ({self.mirrors_illuminator} mirrors)",
                self.mirror_reflectance**self.mirrors_illuminator,
            ),
            ("mask", self.mask_reflectance),
            (
                f"projection optics ({self.mirrors_projection} mirrors)",
                self.mirror_reflectance**self.mirrors_projection,
            ),
            ("pupil", self.pupil_transmission),
            ("other losses", self.other),
        ]
        for name, f in steps:
            p *= f
            rows.append({"element": name, "factor": float(f), "power_W": float(p)})
        return rows

    def summary(self) -> dict:
        return {
            "transmission": self.transmission,
            "power_wafer_W": self.power_wafer,
            "irradiance_W_m2": self.irradiance,
            "dose_J_m2": self.dose,
            "dose_mJ_cm2": self.dose / MJ_CM2,
            "scan_speed_m_s": self.scan_speed,
            "exposure_time_s": self.exposure_time,
            "wafers_per_hour": self.wafers_per_hour,
        }


def photons_per_nm2(dose: float, wavelength: float = 13.5e-9) -> float:
    """Photons per nm^2 at ``dose`` [J/m^2] (the root of shot noise)."""
    h, c = 6.62607015e-34, 299792458.0
    return dose / (h * c / wavelength) * 1e-18


def bounces_for(transmission: float, reflectance: float) -> float:
    """Number of mirrors that give ``transmission`` at ``reflectance`` each."""
    return float(np.log(transmission) / np.log(reflectance))
