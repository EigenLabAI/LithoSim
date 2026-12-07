"""End-to-end resist simulation: image -> photons -> acids -> bake -> development.

``simulate`` runs one exposure, either deterministically (every random draw
replaced by its expectation) or as one seeded stochastic realisation;
``monte_carlo`` repeats seeded trials at each dose and tabulates CD, LER, LWR
and defect counts; ``dose_to_size`` finds the dose at which the deterministic
model prints the target CD.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

from .chemistry import Bake, bake_film
from .common.contracts import AerialImage
from .development import Developer, develop
from .exposure import Acid, Film, deterministic_acids, expected_photons, stochastic_acids
from .imaging import Contacts, Grid, LineSpace, aerial_image
from .metrics import contact_metrics, line_metrics


@dataclass(frozen=True)
class Resist:
    film: Film = field(default_factory=Film)
    acid: Acid = field(default_factory=Acid)
    bake: Bake = field(default_factory=Bake)
    developer: Developer = field(default_factory=Developer)


@dataclass
class Exposure:
    phi: np.ndarray  # development map (ny, nx); > 0 cleared
    acid0: np.ndarray  # acids after exposure [1/m^3] (nz, ny, nx)
    m: np.ndarray  # protected fraction after bake (nz, ny, nx)
    photons: float  # absorbed photons (expected or realised)
    dose: float  # [J/m^2] at clear-field intensity 1
    stochastic: bool
    seed: int | None
    dz: float = 0.0  # layer thickness [m]


def simulate(
    image: AerialImage,
    dose: float | None,
    resist: Resist,
    seed: int | None = None,
    stochastic: bool = True,
) -> Exposure:
    """One exposure. ``dose`` [J/m^2] is required for a normalised image."""
    image.validate()
    D = image.dose_map(dose)
    film = resist.film
    mu = expected_photons(D, image.pixel, film)
    vol = image.pixel**2 * film.dz
    if stochastic:
        rng = np.random.default_rng(seed)
        acids, n_ph = stochastic_acids(mu, resist.acid, image.pixel, film, rng)
    else:
        acids, n_ph = deterministic_acids(mu, resist.acid, image.pixel, film), float(mu.sum())
    a0 = acids / vol
    _, _, m = bake_film(a0, (film.dz, image.pixel, image.pixel), resist.bake)
    phi = develop(m, film.dz, resist.developer)
    return Exposure(phi, a0, m, float(n_ph), float(dose or 0.0), stochastic, seed, film.dz)


def measure(phi: np.ndarray, grid: Grid, pattern) -> dict:
    if isinstance(pattern, LineSpace):
        out = line_metrics(phi, grid, pattern)
        out.pop("edges")
        return out
    if isinstance(pattern, Contacts):
        out = contact_metrics(phi, grid, pattern)
        out.pop("areas")
        return out
    raise TypeError("pattern must be LineSpace or Contacts")


def dose_to_size(
    image: AerialImage,
    grid: Grid,
    pattern,
    resist: Resist,
    target: float | None = None,
    bracket: tuple[float, float] = (20.0, 2000.0),
) -> float:
    """Dose [J/m^2] at which the deterministic model prints ``target`` (default: the
    pattern's drawn size). For lines the printed CD shrinks with dose; for contacts
    it grows. Raises if the target is not bracketed."""
    if target is None:
        target = pattern.cd if isinstance(pattern, LineSpace) else pattern.size

    lines = isinstance(pattern, LineSpace)
    pitch = pattern.pitch

    def f(d):
        phi = simulate(image, d, resist, stochastic=False).phi
        cd = measure(phi, grid, pattern)["cd"]
        if not np.isfinite(cd):
            # no printed edge: decide by the cleared area which extreme we are at
            mostly_cleared = (phi > 0).mean() > 0.5
            if lines:
                cd = 0.0 if mostly_cleared else pitch
            else:
                cd = pitch if mostly_cleared else 0.0
        return target - cd if lines else cd - target

    lo, hi = bracket
    flo, fhi = f(lo), f(hi)
    if np.sign(flo) == np.sign(fhi):
        raise ValueError(f"dose-to-size not bracketed in {bracket} J/m^2 ({flo:.3g}, {fhi:.3g})")
    return float(brentq(f, lo, hi, xtol=1e-3, rtol=1e-6))


def monte_carlo(
    image: AerialImage,
    grid: Grid,
    pattern,
    resist: Resist,
    doses,
    trials: int = 20,
    seed: int = 0,
) -> list[dict]:
    """Seeded trials at each dose. Seeds are ``seed + 1000 * dose_index + trial`` so
    any single realisation can be reproduced on its own."""
    rows = []
    for di, d in enumerate(doses):
        for t in range(trials):
            s = seed + 1000 * di + t
            ex = simulate(image, d, resist, seed=s, stochastic=True)
            rows.append(
                {
                    "dose": float(d),
                    "trial": t,
                    "seed": s,
                    "photons": ex.photons,
                    **measure(ex.phi, grid, pattern),
                }
            )
    return rows


def default_line_space(
    pitch=32e-9,
    cd=16e-9,
    length=256e-9,
    pixel=1e-9,
    n_pitches=4,
    na=0.33,
    source=("dipole", {"inner": 0.5, "outer": 0.9, "opening_deg": 90.0}),
    defocus=0.0,
):
    """A line/space pattern with its grid and normalised aerial image."""
    pat = LineSpace(pitch, cd)
    g = pat.grid(n_pitches, length, pixel)
    I = aerial_image(pat.mask(g), g, na=na, source=source, defocus=defocus)
    return pat, g, AerialImage(I, pixel)


def default_contacts(
    pitch=48e-9,
    size=24e-9,
    pixel=1e-9,
    n_pitches=4,
    na=0.33,
    source=("annular", {"inner": 0.5, "outer": 0.9}),
    defocus=0.0,
):
    pat = Contacts(pitch, size)
    g = pat.grid(n_pitches, pixel)
    I = aerial_image(pat.mask(g), g, na=na, source=source, defocus=defocus)
    return pat, g, AerialImage(I, pixel)


__all__ = [
    "Resist",
    "Exposure",
    "simulate",
    "measure",
    "dose_to_size",
    "monte_carlo",
    "default_line_space",
    "default_contacts",
]
