"""Validation suite: closed forms, independent methods and conservation laws.

``euv-source validate`` runs every check; each returns a record
``{check, value, limit, kind, pass}``. The groups follow the specification's list
(§01): zero input, zero loss, exponential cooling with constant C_eff and a
linear loss, energy closure (< 1 %) and time-step refinement (< 1 %), plus checks
of every building block (pulse shapes, beam overlap, spectrum, angular sampling,
pulse trains and the engine contract).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import erf
from scipy.stats import kstest

from .angular import Angular
from .common.numerics import check, rel_l2
from .common.units import EV_K, SIGMA_SB, photon_energy
from .plasma import Laser, Plasma, solve_pulse
from .pulse import Pulse
from .spectrum import SpectralModel, planck
from .target import beam_fraction, beam_fraction_quadrature
from .train import DoseControl, Jitter, ResponseTable, simulate_train

SP = SpectralModel()


# ------------------------------------------------------------------------- pulse
def pulse_checks() -> list[dict]:
    out = []
    err_area, err_fwhm = 0.0, 0.0
    for kind in ("gaussian", "flat_top", "sech2"):
        p = Pulse(kind=kind, fwhm=20e-9, t_peak=60e-9, rise=4e-9)
        lo, hi = p.window()
        t = np.linspace(lo - 2e-9, hi + 2e-9, 400001)
        f = p(t)
        err_area = max(err_area, abs(np.trapezoid(f, t) - (1 - p.tail_fraction(t[0], t[-1]))))
        half = t[f >= f.max() / 2]
        err_fwhm = max(err_fwhm, abs((half[-1] - half[0]) - p.fwhm) / p.fwhm)
    out.append(check("Pulse: ∫f dt vs closed-form cumulative (3 shapes)", err_area, 1e-8))
    out.append(check("Pulse: measured FWHM vs nominal (3 shapes)", err_fwhm, 1e-3))
    return out


# ------------------------------------------------------------------------ target
def target_checks() -> list[dict]:
    out = []
    e_ev = photon_energy(13.5e-9) / 1.602176634e-19
    out.append(check("Photon energy at 13.5 nm vs hc/λ = 91.8401 eV", abs(e_ev - 91.8401), 1e-3))
    err = 0.0
    for R, d, w in [(50e-6, 0, 100e-6), (150e-6, 30e-6, 100e-6), (80e-6, 120e-6, 60e-6)]:
        err = max(err, abs(float(beam_fraction(R, d, w)) - beam_fraction_quadrature(R, d, w)))
    out.append(check("Beam overlap: Marcum Q vs 2-D quadrature (3 cases)", err, 1e-5))
    R, w = 70e-6, 100e-6
    exact = 1 - math.exp(-2 * R * R / w / w)
    out.append(
        check(
            "Beam overlap: centred disc vs 1 − exp(−2R²/w²)",
            abs(beam_fraction(R, 0, w) - exact),
            1e-12,
        )
    )
    return out


# ---------------------------------------------------------------------- spectrum
def spectrum_checks() -> list[dict]:
    out = []
    T = np.array([5, 20, 35, 80, 300]) * EV_K
    norm = SP.integrate(SP.shape(T))
    out.append(
        check("Spectrum: ∫S(λ,T) dλ = 1 over the window (5 T)", np.max(np.abs(norm - 1)), 1e-12)
    )
    s = SP.uta_fwhm / (2 * np.sqrt(2 * np.log(2)))
    z = lambda x: (x - SP.uta_center) / (s * np.sqrt(2))  # noqa: E731
    exact = (erf(z(SP.band[1])) - erf(z(SP.band[0]))) / (erf(z(SP.lam_max)) - erf(z(SP.lam_min)))
    out.append(
        check(
            "Spectrum: UTA in-band share vs erf closed form",
            abs(SP.uta_band_fraction - exact) / exact,
            1e-4,
        )
    )
    err = 0.0
    for t_ev in (2.0, 30.0, 200.0):
        Tk = t_ev * EV_K
        lam = np.geomspace(1e-11, 1e-2, 200001)
        err = max(err, abs(np.pi * np.trapezoid(planck(lam, Tk), lam) / (SIGMA_SB * Tk**4) - 1))
    out.append(check("Planck: π∫B_λ dλ vs σT⁴ (2, 30, 200 eV)", err, 1e-6))
    Tg = np.geomspace(1, 2000, 300) * EV_K
    exact = SP.band_fraction(Tg)
    out.append(
        check(
            "Spectrum: tabulated in-band share vs direct (1 eV–2 keV)",
            float(np.max(np.abs(SP.band_fraction_fast(Tg) - exact) / exact)),
            1e-5,
        )
    )
    return out


# ----------------------------------------------------------------------- balance
def balance_checks() -> list[dict]:
    out = []
    pulse = Pulse(fwhm=20e-9, t_peak=40e-9)

    r = solve_pulse(Laser(energy=0.0, pulse=pulse), Plasma(), SP)
    worst = max(abs(v) for v in r.energy.values()) + float(np.max(np.abs(r.U)))
    out.append(check("Zero input: no laser, T0 = 0 → all energies stay 0 [J]", worst, 1e-30))

    pl = Plasma(radiation="none", expansion=False, target_radius=60e-6)
    la = Laser(energy=0.1, pulse=pulse, waist=100e-6, absorptivity=0.7, offset=20e-6)
    r = solve_pulse(la, pl, SP, t_end=160e-9)
    expect = (
        0.7
        * float(beam_fraction(60e-6, 20e-6, 100e-6))
        * 0.1
        * (1 - pulse.tail_fraction(0, 160e-9))
    )
    out.append(
        check("Zero loss: U_end = A F E_L ∫f (relative)", abs(r.U[-1] - expect) / expect, 1e-8)
    )

    tau, T0 = 15e-9, 30 * EV_K
    pl = Plasma(radiation="linear", tau_rad=tau, expansion=False, initial_temperature=T0)
    r = solve_pulse(Laser(energy=0.0, pulse=pulse), pl, SP, t_end=100e-9, rtol=1e-10)
    U0 = pl.heat_capacity * T0
    out.append(
        check(
            "Exponential cooling: U(t) vs U₀ exp(−t/τ), rel. L2",
            rel_l2(r.U, U0 * np.exp(-r.t / tau)),
            1e-6,
        )
    )
    to = 40e-9
    pl2 = Plasma(
        radiation="linear", tau_rad=tau, tau_other=to, expansion=False, initial_temperature=T0
    )
    r2 = solve_pulse(Laser(energy=0.0, pulse=pulse), pl2, SP, t_end=100e-9, rtol=1e-10)
    ratio = r2.energy["radiated"] / r2.energy["other"]
    out.append(
        check(
            "Two linear losses: E_rad / E_other = τ_other / τ_rad",
            abs(ratio / (to / tau) - 1),
            1e-6,
        )
    )

    R0, eps = 100e-6, 0.01
    pl = Plasma(
        radiation="gray", emissivity=eps, target_radius=R0, expansion=False, initial_temperature=T0
    )
    r = solve_pulse(Laser(energy=0.0, pulse=pulse), pl, SP, t_end=200e-9, rtol=1e-10)
    U0 = pl.heat_capacity * T0
    a = eps * SIGMA_SB * 4 * np.pi * R0**2 / pl.heat_capacity**4
    out.append(
        check(
            "Gray radiative cooling: U(t) vs U₀(1+3aU₀³t)^(−1/3), rel. L2",
            rel_l2(r.U, U0 * (1 + 3 * a * U0**3 * r.t) ** (-1 / 3)),
            1e-6,
        )
    )

    g = 1.4
    pl = Plasma(radiation="none", gamma=g, target_radius=50e-6, initial_temperature=T0)
    r = solve_pulse(Laser(energy=0.0, pulse=pulse), pl, SP, t_end=100e-9, rtol=1e-11)
    inv = r.U * r.R ** (3 * (g - 1))
    out.append(
        check(
            "Adiabatic expansion: U R^{3(γ−1)} invariant",
            float(np.max(np.abs(inv / inv[0] - 1))),
            1e-6,
        )
    )
    K = 0.3 * pl.heated_mass * r.v**2
    tot = r.U + K
    out.append(
        check("Adiabatic expansion: U + K conserved", float(np.max(np.abs(tot / tot[0] - 1))), 1e-7)
    )

    r = solve_pulse(Laser(), Plasma(), SP)
    out.append(check("Energy closure, default pulse (integrated flows)", r.residual, 1e-2))
    out.append(
        check("Energy closure, default pulse (independent quadrature)", r.residual_quadrature, 1e-2)
    )
    out.append(check("Expansion work ∫p dV = ion kinetic energy", r.work_vs_kinetic, 1e-6))
    band_from_spectrum = SP.integrate(r.spectrum, band=True)
    out.append(
        check(
            "In-band energy: spectrum ∫_band E_λ vs integrated P_band",
            abs(band_from_spectrum / r.energy["inband"] - 1),
            1e-3,
        )
    )

    coarse = solve_pulse(Laser(), Plasma(), SP, rtol=1e-6, max_step=pulse.fwhm / 10)
    fine = solve_pulse(Laser(), Plasma(), SP, rtol=1e-10, max_step=pulse.fwhm / 80)
    out.append(
        check(
            "Time-step refinement: CE change (rtol 1e-6 → 1e-10)",
            abs(coarse.ce / fine.ce - 1),
            1e-2,
        )
    )
    lsoda = solve_pulse(Laser(), Plasma(), SP, rtol=1e-10, method="LSODA")
    out.append(
        check("Integrator independence: CE, Radau vs LSODA", abs(lsoda.ce / fine.ce - 1), 1e-5)
    )
    return out


# ----------------------------------------------------------------------- angular
def angular_checks() -> list[dict]:
    out = []
    ang = Angular(a=-0.3, b=0.2)
    mu = np.linspace(-1, 1, 200001)
    out.append(
        check(
            "Angular: 2π∫w dμ = 1 (quadratic)",
            abs(2 * np.pi * np.trapezoid(ang.density(mu), mu) - 1),
            1e-10,
        )
    )
    tab = Angular("table", theta_deg=(0, 45, 90, 135, 180), weight=(0.8, 0.9, 1.0, 1.2, 1.3))
    out.append(
        check(
            "Angular: 2π∫w dμ = 1 (table)",
            abs(2 * np.pi * np.trapezoid(tab.density(mu), mu) - 1),
            1e-6,
        )
    )
    a0 = Angular(a=-0.3)
    out.append(
        check(
            "Angular: collector hemisphere share vs ½ − a/4",
            abs(a0.collector_fraction() - (0.5 + 0.3 / 4)),
            1e-12,
        )
    )
    rng = np.random.default_rng(7)
    n = 200000
    s = ang.sample_mu(n, rng)
    var = 2 * np.pi * np.trapezoid(mu**2 * ang.density(mu), mu) - ang.mean_mu() ** 2
    z = abs(s.mean() - ang.mean_mu()) / math.sqrt(var / n)
    out.append(check("Angular sampling: sampled <μ> vs analytic [standard errors]", z, 4.0))
    mu_t, c_t = ang._cdf
    d = kstest(s, lambda x: np.interp(x, mu_t, c_t)).statistic
    out.append(
        check("Angular sampling: KS distance vs 1 % critical value 1.63/√n", d, 1.63 / math.sqrt(n))
    )
    dirs = ang.sample(1000, rng)
    out.append(
        check(
            "Angular sampling: unit direction vectors",
            float(np.max(np.abs(np.linalg.norm(dirs, axis=1) - 1))),
            1e-12,
        )
    )
    return out


# ------------------------------------------------------------------------- train
def train_checks() -> list[dict]:
    from .source import SourceEngine

    out = []
    table = ResponseTable(
        Laser(),
        Plasma(),
        SP,
        scales=np.linspace(0.8, 1.2, 7),
        offsets=np.linspace(0, 30e-6, 6),
        rtol=1e-7,
    )
    out.append(
        check("Response table: interpolated in-band energy vs direct solves", table.check(6), 5e-3)
    )
    j = Jitter(position=5e-6, energy=0.03, timing=0.0)
    tr = simulate_train(table, 40000, 50e3, j, DoseControl(0.0), np.random.default_rng(3))
    s1 = np.std(tr.inband) / np.mean(tr.inband)
    ratio = tr.dose_error([100])[0] * math.sqrt(100) / s1
    out.append(
        check("Open-loop dose error at N = 100 vs σ₁/√N (independent pulses)", abs(ratio - 1), 0.1)
    )

    eng = SourceEngine(table, Angular(a=-0.3), rep_rate=50e3, jitter=j)
    st = eng.advance(eng.initialize({"seed": 5}), None, 20e-3)
    src, recs = eng.observe(st)
    out.append(
        check("Engine: pulses fired in 20 ms at 50 kHz (|n − 1000|)", abs(len(recs) - 1000), 0)
    )
    p_band = src.band_power(*SP.band)
    mean_e = np.mean([x.inband for x in recs])
    out.append(
        check(
            "Engine: exported in-band power = f_rep × mean pulse in-band energy",
            abs(p_band / (50e3 * mean_e) - 1),
            5e-3,
        )
    )
    st2 = eng.advance(eng.initialize({"seed": 5}), None, 20e-3)
    same = max(abs(a.inband - b.inband) for a, b in zip(recs, eng.observe(st2)[1], strict=True))
    out.append(check("Engine: same seed reproduces the pulse train [J]", same, 0.0))
    return out


GROUPS = {
    "pulse": pulse_checks,
    "target": target_checks,
    "spectrum": spectrum_checks,
    "balance": balance_checks,
    "angular": angular_checks,
    "train": train_checks,
}


def run(groups: list[str] | None = None) -> list[dict]:
    rows = []
    for name, fn in GROUPS.items():
        if groups and name not in groups:
            continue
        for r in fn():
            r["group"] = name
            rows.append(r)
    return rows
