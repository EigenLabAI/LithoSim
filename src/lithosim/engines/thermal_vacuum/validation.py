"""Validation suite: every solver against closed forms, independent methods and
conservation laws. ``run()`` returns one record per check (see ``common.check``)."""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse.linalg as sla
from scipy.special import jv

from . import fem, heat1d, network, vacuum
from .common.numerics import check, observed_order
from .common.units import SIGMA_SB
from .footprints import footprint
from .materials import absorption_cross_section, gas, solid
from .mirror import Mirror, Surface
from .rom import ModalModel
from .zernike import project_harmonics, zernike


# -- lumped network --------------------------------------------------------------------
def _network():
    out = []
    n = network.ThermalNetwork()
    n.add_node("m", capacity=1000.0)
    n.add_node("s", fixed=290.0)
    n.connect("m", "s", 2.0)
    t = np.linspace(0, 3000, 31)
    r = n.transient(3000.0, 320.0, t_eval=t)
    ex = 290 + 30 * np.exp(-2.0 * t / 1000.0)
    out.append(
        check(
            "Network: RC cooling vs T_s + dT0 exp(-t/RC), max |error| [K]",
            np.max(np.abs(r["T"][0] - ex)),
            1e-6,
        )
    )
    n2 = network.ThermalNetwork()
    n2.add_node("m", capacity=1000.0)
    n2.add_node("s", fixed=0.0)
    n2.radiate("m", "s", 1e-8)
    r = n2.transient(5000.0, 400.0, t_eval=[5000.0])
    ex = (400.0**-3 + 3e-8 / 1000.0 * 5000.0) ** (-1 / 3)
    out.append(
        check(
            "Network: radiative cooling vs (T0^-3 + 3Rt/C)^(-1/3), rel. error",
            abs(r["T"][0, -1] - ex) / ex,
            1e-7,
        )
    )
    n.heat("m", lambda tt: 5.0 * (tt < 600) + 1.0)
    r = n.transient(4000.0, 300.0)
    out.append(
        check("Network: energy balance residual (pulsed source)", r["energy_residual"], 1e-8)
    )
    n3 = network.ThermalNetwork()
    n3.add_node("a", capacity=1.0)
    n3.add_node("b", capacity=1.0)
    n3.add_node("s", fixed=280.0)
    n3.connect("a", "b", 0.5)
    n3.radiate("b", "s", network.radiative_coefficient(0.1, 0.8))
    n3.heat("a", 3.0)
    T = n3.steady()
    q_rad = network.radiative_coefficient(0.1, 0.8) * (T[1] ** 4 - 280.0**4)
    out.append(
        check(
            "Network: steady chain, |P - G dT| and |P - q_rad| [W]",
            max(abs(3.0 - 0.5 * (T[0] - T[1])), abs(3.0 - q_rad)),
            1e-9,
        )
    )
    return out


# -- 1-D conduction --------------------------------------------------------------------
def _heat1d():
    out = []
    layers = [heat1d.Layer(0.01, 1.0, 1e6, 10), heat1d.Layer(0.02, 4.0, 2e6, 10)]
    x, T = heat1d.steady(layers, heat1d.End(temperature=300.0), heat1d.End(flux=500.0))
    ex = 300 + 500 * (0.01 / 1.0 + 0.02 / 4.0)
    out.append(check("1-D: steady layered wall vs series resistance [K]", abs(T[-1] - ex), 1e-9))
    x, T = heat1d.steady(
        [heat1d.Layer(0.02, 2.0, 1e6, 8)], heat1d.End(flux=800.0), heat1d.End(eps=0.6, t_sur=250.0)
    )
    from scipy.optimize import brentq

    Ts = brentq(lambda s: 0.6 * SIGMA_SB * (s**4 - 250.0**4) - 800.0, 250.0, 2000.0)
    out.append(
        check(
            "1-D: steady flux in, radiation out: surface T vs root [K]",
            max(abs(T[-1] - Ts), abs(T[0] - (Ts + 800 * 0.02 / 2.0))),
            1e-8,
        )
    )
    L, k, rc, h = 0.05, 1.31, 2210 * 767, 50.0
    errs = []
    for steps in (100, 200, 400):
        r = heat1d.solve(
            [heat1d.Layer(L, k, rc, 80)],
            heat1d.End(),
            heat1d.End(h=h, t_inf=290.0),
            320.0,
            2000.0,
            steps,
            theta=0.5,
        )
        ex = heat1d.slab_cooling(r["x"], 2000.0, L, k / rc, h * L / k, 320.0, 290.0)
        errs.append(np.max(np.abs(r["T"][-1] - ex)))
    out.append(
        check("1-D: Robin slab cooling vs eigen-series, max error / dT0", errs[-1] / 30.0, 1e-3)
    )

    # temporal order on a fixed mesh (self-convergence, free of the spatial error),
    # started from smooth data compatible with the Robin end (the exact field at
    # t = 200 s): a uniform start excites stiff mesh modes that Crank-Nicolson damps
    # only weakly, which makes the observed order pre-asymptotic.
    def smooth(xx):
        return heat1d.slab_cooling(xx, 200.0, L, k / rc, h * L / k, 320.0, 290.0)

    finals = []
    for steps in (90, 180, 360):
        r = heat1d.solve(
            [heat1d.Layer(L, k, rc, 80)],
            heat1d.End(),
            heat1d.End(h=h, t_inf=290.0),
            smooth,
            1800.0,
            steps,
            theta=0.5,
        )
        finals.append(r["T"][-1])
    d1 = np.max(np.abs(finals[0] - finals[1]))
    d2 = np.max(np.abs(finals[1] - finals[2]))
    out.append(
        check(
            "1-D: Crank-Nicolson observed order in time (self-convergence)",
            observed_order(d1, d2),
            1.9,
            ">=",
        )
    )
    r = heat1d.solve(
        [heat1d.Layer(0.05, 1.31, rc, 40)],
        heat1d.End(temperature=300.0),
        heat1d.End(flux=1000.0, eps=0.5, t_sur=280.0),
        300.0,
        5000.0,
        200,
        theta=0.5,
    )
    out.append(
        check(
            "1-D: energy balance residual (Dirichlet + flux + radiation)",
            r["energy_residual"],
            1e-9,
        )
    )
    return out


# -- FEM thermal ---------------------------------------------------------------------
def _fem_thermal():
    out = []
    errs = []
    for ne in (4, 8):
        M = fem.Mesh.disk(1.0, 0.5, ne, max(1, ne // 2))
        K, _ = fem.thermal_matrices(M, 1.0, 1.0, 2)
        RR, ZZ = np.meshgrid(M.r, M.z)
        Tex = (jv(2, 2.0 * RR) * np.cosh(2.0 * ZZ)).ravel()
        fixed = np.unique(
            np.concatenate([M.axis(), np.arange(M.nz) * M.nr + M.nr - 1, np.arange(M.nr), M.top()])
        )
        free = np.setdiff1d(np.arange(M.n_nodes), fixed)
        T = Tex.copy()
        T[free] = 0.0
        K = K.tocsr()
        T[free] = sla.spsolve(K[free][:, free].tocsc(), -(K @ T)[free])
        errs.append(np.max(np.abs(T - Tex)))
    out.append(
        check(
            "FEM thermal: harmonic m=2, J_2(kr)cosh(kz), observed order",
            observed_order(errs[0], errs[1]),
            2.5,
            ">=",
        )
    )
    mir = Mirror(
        material=solid("ULE"),
        top=Surface(),
        bottom=Surface(h=100.0, t_inf=290.0),
        side=Surface(),
        harmonics=0,
        ner=6,
        nez=4,
    )
    st = mir.steady(lambda r, th: np.full(np.broadcast(r, th).shape, 400.0))
    k = mir.material.k
    zt = mir.mesh.z
    ex = 290.0 + 400.0 / 100.0 + 400.0 * zt / k
    got = st.section()[:, 0]
    out.append(
        check(
            "FEM thermal: uniform flux through the thickness vs linear profile [K]",
            np.max(np.abs(got - ex)),
            1e-9,
        )
    )
    mir = Mirror(harmonics=8, ner=16, nez=4)
    q = footprint("dipole", 2.0, 0.07, mir.radius)
    st = mir.steady(q)
    b = st.balance
    out.append(
        check(
            "Mirror steady: |absorbed - lost| / absorbed",
            abs(b["absorbed_W"] - b["lost_W"]) / b["absorbed_W"],
            1e-9,
        )
    )
    out.append(
        check(
            "Mirror steady: absorbed power vs requested 2 W (load projection), rel.",
            abs(b["absorbed_W"] - 2.0) / 2.0,
            1e-3,
        )
    )
    sts = mir.transient(q, 3 * 3600.0, 36, save_every=36)
    b = sts[-1].balance
    out.append(
        check(
            "Mirror transient: energy balance residual",
            abs(b["absorbed_J"] - b["lost_J"] - b["stored_J"]) / b["absorbed_J"],
            1e-9,
        )
    )
    # rotating the footprint must rotate the field (checks the sine family and the
    # harmonic-balance radiation remainder)
    phi = np.pi / 6
    q_rot = footprint("dipole", 2.0, 0.07, mir.radius, angle=phi)
    st_rot = mir.steady(q_rot)
    r_s = np.linspace(0, mir.radius, 41)
    th_s = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    diff = np.max(np.abs(st_rot.on_top(r_s, th_s + phi) - st.on_top(r_s, th_s)))
    out.append(
        check(
            "Mirror: footprint rotated 30 deg rotates the temperature field, max |dT| [K]",
            diff,
            1e-7,
        )
    )
    lin = Mirror(harmonics=8, ner=16, nez=4, radiation="linear").steady(q)
    rel = np.max(np.abs(lin.section(0) - st.section(0))) / st.peak_rise()
    out.append(
        check(
            "Mirror: exact vs linearised radiation differ (remainder is active), rel.",
            rel,
            1e-4,
            ">=",
        )
    )
    # FEM vs lumped network: thin silicon disk, uniform flux, radiation from all faces
    si = solid("Si")
    R, H = 0.05, 0.002
    mir = Mirror(
        radius=R,
        thickness=H,
        material=si,
        aperture=0.04,
        top=Surface(eps=0.5),
        bottom=Surface(eps=0.5),
        side=Surface(eps=0.5),
        harmonics=0,
        ner=8,
        nez=2,
    )
    sts = mir.transient(
        lambda r, t: np.full(np.broadcast(r, t).shape, 300.0),
        1800.0,
        360,
        theta=0.5,
        save_every=360,
    )
    net = network.ThermalNetwork()
    area = 2 * np.pi * R**2 + 2 * np.pi * R * H
    net.add_node("disk", capacity=si.rho * si.cp * np.pi * R**2 * H)
    net.add_node("sur", fixed=mir.t_sur)
    net.radiate("disk", "sur", network.radiative_coefficient(area, 0.5))
    net.heat("disk", 300.0 * np.pi * R**2)
    r = net.transient(1800.0, mir.t_ref, t_eval=[1800.0])
    rise = r["T"][0, -1] - mir.t_ref
    out.append(
        check(
            "FEM vs lumped network: thin Si disk, mean rise after 30 min, rel.",
            abs(sts[-1].mean - mir.t_ref - rise) / rise,
            2e-3,
        )
    )
    return out


# -- FEM elasticity ------------------------------------------------------------------
def _elastic(mesh, mat, m, eth_nodal):
    eth = fem.at_gauss(mesh, eth_nodal)
    K, (f,) = fem.elastic_system(mesh, mat.E, mat.nu, m, [eth])
    T = fem.elastic_constraints(mesh, m)
    u = T @ sla.spsolve((T.T @ K @ T).tocsc(), T.T @ f)
    return u.reshape(-1, 2 if m == 0 else 3)


def _fem_elastic():
    out = []
    mat = solid("fused silica")
    mesh = fem.Mesh.disk(0.1, 0.03, 8, 3)
    R, Z = (a.ravel() for a in np.meshgrid(mesh.r, mesh.z))
    a, dT, g = mat.alpha0, 5.0, 100.0
    u = _elastic(mesh, mat, 0, a * dT * np.ones_like(R))
    err = max(np.max(np.abs(u[:, 0] - a * dT * R)), np.max(np.abs(u[:, 1] - a * dT * Z)))
    out.append(
        check("Elastic: free expansion under uniform dT, rel. error", err / (a * dT * 0.1), 1e-10)
    )
    dL = u[mesh.top()[0], 1] - u[0, 1]
    out.append(
        check(
            "Elastic: thickness change vs Delta L = alpha L dT, rel.",
            abs(dL - a * 0.03 * dT) / (a * 0.03 * dT),
            1e-10,
        )
    )
    u = _elastic(mesh, mat, 0, a * g * Z)
    sag = u[mesh.top(), 1] - u[mesh.top()[0], 1]
    ex = -a * g * mesh.r**2 / 2
    out.append(
        check(
            "Elastic: linear gradient through thickness, sag = -alpha g r^2/2, rel.",
            np.max(np.abs(sag - ex)) / np.max(np.abs(ex)),
            1e-10,
        )
    )
    u = _elastic(mesh, mat, 1, a * g * R)
    err = max(
        np.max(np.abs(u[:, 0] - a * g * (R**2 - Z**2) / 2)),
        np.max(np.abs(u[:, 1] - a * g * R * Z)),
        np.max(np.abs(u[:, 2] - a * g * (R**2 + Z**2) / 2)),
    )
    out.append(
        check(
            "Elastic: lateral gradient (m=1), exact stress-free field, rel.",
            err / (a * g * 0.01),
            1e-10,
        )
    )
    ule = solid("ULE", t_zc=300.0)
    mir = Mirror(material=ule, harmonics=0, ner=4, nez=2, t_ref=295.0)
    from .mirror import ThermalState

    st = ThermalState(mir, {0: (np.full(mir.mesh.n_nodes, 310.0), np.zeros(mir.mesh.n_nodes))})
    d = mir.deform(st)
    eth = ule.thermal_strain(310.0, 295.0)
    Rm, Zm = (a_.ravel() for a_ in np.meshgrid(mir.mesh.r, mir.mesh.z))
    uc = d.disp[0][0]
    err = max(np.max(np.abs(uc[:, 0] - eth * Rm)), np.max(np.abs(uc[:, 1] - eth * Zm)))
    out.append(
        check(
            "Elastic: ULE quadratic CTE, uniform T, strain = integral of alpha, rel.",
            err / abs(eth * 0.1),
            1e-10,
        )
    )
    rms = []
    for ner, nez in ((8, 2), (16, 4), (32, 8)):
        mir = Mirror(harmonics=6, ner=ner, nez=nez)
        q = footprint("dipole", 2.0, 0.07, mir.radius)
        rms.append(mir.deform(mir.steady(q)).surface(j_max=36).rms())
    p = observed_order(abs(rms[0] - rms[2]), abs(rms[1] - rms[2]))
    out.append(check("Mirror: wavefront RMS mesh self-convergence, observed order", p, 1.5, ">="))
    out.append(
        check(
            "Mirror: wavefront RMS change on the finest refinement, rel.",
            abs(rms[1] - rms[2]) / rms[2],
            1e-2,
        )
    )
    return out


# -- Zernike ---------------------------------------------------------------------------
def _zernike():
    out = []
    x, w = np.polynomial.legendre.leggauss(40)
    rho = 0.5 * (x + 1)
    th = np.arange(96) * 2 * np.pi / 96
    RH, TH = np.meshgrid(rho, th)
    W = np.outer(np.ones(96), 0.5 * w * rho) * (2 * np.pi / 96) / np.pi
    Zs = np.stack([zernike(j, RH, TH) for j in range(1, 37)])
    G = np.einsum("aij,bij,ij->ab", Zs, Zs, W)
    out.append(
        check(
            "Zernike: Gram matrix of j = 1..36 vs identity, max |error|",
            np.max(np.abs(G - np.eye(36))),
            1e-12,
        )
    )
    true = {4: 3.0, 6: -1.5, 11: 0.7, 7: 0.4}
    from .zernike import noll_to_nm, radial

    harm: dict = {}
    for j, c in true.items():
        n, m = noll_to_nm(j)
        key = (abs(m), "c" if m >= 0 else "s")
        f = lambda r, n=n, m=m, c=c: (
            c * (np.sqrt(n + 1) if m == 0 else np.sqrt(2 * (n + 1))) * radial(n, m, r / 0.05)
        )
        old = harm.get(key)
        harm[key] = f if old is None else (lambda r, f=f, old=old: f(r) + old(r))
    coeffs, rms = project_harmonics(harm, 0.05, 36)
    err = max(abs(coeffs[j] - true.get(j, 0.0)) for j in coeffs)
    out.append(check("Zernike: projection recovers known coefficients, max |error|", err, 1e-12))
    out.append(
        check(
            "Zernike: RMS = root sum of squares of coefficients, |error|",
            abs(rms - np.sqrt(sum(c * c for c in true.values()))),
            1e-12,
        )
    )
    return out


# -- vacuum ----------------------------------------------------------------------------
def _vacuum():
    out = []
    air, n2, T = gas("air"), gas("N2"), 295.15
    net = vacuum.Network(["N2"])
    net.add(vacuum.Chamber("c", 0.1))
    net.add(vacuum.Chamber("pump_port", 1e-4))
    net.link("c", "pump_port", vacuum.Fixed(0.02))
    net.pump("pump_port", 0.05)
    s_eff = vacuum.series(0.05, 0.02)
    single = vacuum.Network(["N2"])
    single.add(vacuum.Chamber("c", 0.1))
    single.pump("c", s_eff)
    t = np.linspace(0, 20, 11)
    r = single.transient(20.0, np.array([[100.0]]), t_eval=t)
    ex = 100 * np.exp(-s_eff * t / 0.1)
    out.append(
        check(
            "Vacuum: pressure decay vs p0 exp(-S_eff t/V), rel. error",
            np.max(np.abs(r["p"][0, 0] - ex) / ex),
            1e-6,
        )
    )
    net.chambers[0].loads = {"N2": 1e-3}
    p = net.steady()
    out.append(
        check(
            "Vacuum: steady p = Q / S_eff, 1/S_eff = 1/S + 1/C, rel.",
            abs(p[0, 0] - 1e-3 / s_eff) / (1e-3 / s_eff),
            1e-10,
        )
    )
    out.append(
        check(
            "Vacuum: throughput conservation Q = S p_pump, rel.",
            abs(0.05 * p[0, 1] - 1e-3) / 1e-3,
            1e-10,
        )
    )
    lp = vacuum.mean_free_path(air, 1.0, 293.15)
    out.append(
        check("Vacuum: air l*p vs textbook 6.6e-3 Pa m, rel.", abs(lp - 6.6e-3) / 6.6e-3, 0.02)
    )
    ca = vacuum.Aperture(1e-4).conductance(air, 293.15) * 1e3
    out.append(
        check(
            "Vacuum: air aperture conductance vs 11.6 L/s per cm^2, rel.",
            abs(ca - 11.6) / 11.6,
            0.01,
        )
    )
    worst = 0.0
    for x in (0.5, 1.0, 2.0, 5.0, 10.0):
        mc, se = vacuum.tube_transmission_mc(x, 1.0, 60_000, seed=int(10 * x))
        worst = max(worst, abs(vacuum.santeler(x, 1.0) - mc) / se)
    out.append(check("Vacuum: Santeler tube transmission vs test-particle MC, max |z|", worst, 4.0))
    tube = vacuum.Tube(0.02, 0.5, "knudsen")
    hi = tube.conductance(n2, T, 1e4) / tube.viscous(n2, 1e4)
    lo = tube.conductance(n2, T, 1e-4) / tube.molecular(n2, T)
    out.append(
        check(
            "Vacuum: Knudsen transition formula limits, max rel. deviation",
            max(abs(hi - 1), abs(lo - 1)),
            0.02,
        )
    )
    import periodictable.xsf as xsf

    from .materials import gas_cross_section

    wl = 13.5e-9
    n_den = 1e22
    rho_g = n_den * gas("N2").mass * 1e3 / 1e6  # g/cm^3
    beta = -np.imag(xsf.index_of_refraction("N2", density=rho_g, wavelength=wl * 1e10))
    mu = 4 * np.pi * beta / wl
    out.append(
        check(
            "Vacuum: N2 EUV cross section vs Henke index (independent path), rel.",
            abs(mu / n_den - gas_cross_section("N2", wl)) / gas_cross_section("N2", wl),
            1e-3,
        )
    )
    # external reference: CXRO gas transmission calculator (LBNL), 13.5 nm, 295 K
    worst = 0.0
    for formula, torr, cm, t_ref in CXRO_GAS_13P5NM:
        n = number_density_torr(torr, 295.0)
        od = n * absorption_cross_section(formula, wl) * cm / 100
        worst = max(worst, abs(od / -np.log(t_ref) - 1.0))
    out.append(
        check(
            "Vacuum: EUV gas transmission vs CXRO calculator, 13 cases, max |dOD/OD|",
            worst,
            2e-3,
        )
    )
    return out


# (formula, pressure [Torr], path [cm], transmission) at 13.5 nm and 295 K, retrieved
# 2026-12-06 from https://henke.lbl.gov/optical_constants/gastrn2.html (Center for
# X-Ray Optics, LBNL). Air uses CXRO's composition. Copy: data/cxro_gas_transmission.csv
CXRO_GAS_13P5NM = (
    ("H2", 1.0, 100.0, 0.84853),
    ("He", 1.0, 100.0, 0.17901),
    ("N2", 1.0, 100.0, 3.53830e-04),
    ("O2", 1.0, 100.0, 1.03493e-06),
    ("Ar", 1.0, 100.0, 1.07111e-02),
    ("H2O", 1.0, 100.0, 8.63220e-04),
    ("CO", 1.0, 100.0, 1.50857e-04),
    ("CO2", 1.0, 100.0, 1.53470e-07),
    ("H2", 10.0, 300.0, 7.24377e-03),
    ("H2", 0.1, 100.0, 0.98371),
    ("N2", 0.1, 50.0, 0.67211),
    ("N1.562O.42C.0003Ar.0094", 0.1, 100.0, 0.40077),
    ("N1.562O.42C.0003Ar.0094", 1.0, 100.0, 1.06898e-04),
)


def number_density_torr(torr: float, T: float) -> float:
    return vacuum.number_density(torr * 101325.0 / 760.0, T)


def _rom():
    out = []
    mir = Mirror(
        harmonics=4, ner=12, nez=3, top=Surface(h=5.0), bottom=Surface(h=20.0), side=Surface()
    )
    q = footprint("dipole", 2.0, 0.07, mir.radius)
    times = np.linspace(0, 3 * 3600, 7)
    full = mir.transient(q, 3 * 3600.0, 1440, theta=0.5, save_every=240)
    rom = ModalModel.build(mir, q).simulate(times)
    err = max(np.max(np.abs(a.section(0) - b.section(0))) for a, b in zip(full, rom, strict=True))
    rise = full[-1].peak_rise()
    out.append(
        check(
            "ROM: all modes vs full FE transient (linear case), max error / peak rise",
            err / rise,
            1e-4,
        )
    )
    rom5 = ModalModel.build(mir, q, k=5).simulate(times)
    err5 = max(np.max(np.abs(a.section(0) - b.section(0))) for a, b in zip(full, rom5, strict=True))
    out.append(
        check(
            "ROM: 5 modes per harmonic + static correction, max error / peak rise",
            err5 / rise,
            1e-2,
        )
    )
    return out


GROUPS = {
    "network": _network,
    "heat1d": _heat1d,
    "fem_thermal": _fem_thermal,
    "elastic": _fem_elastic,
    "zernike": _zernike,
    "vacuum": _vacuum,
    "rom": _rom,
}


def run(groups=None) -> list[dict]:
    out = []
    for name, fn in GROUPS.items():
        if groups and name not in groups:
            continue
        t0 = time.perf_counter()
        recs = fn()
        for r in recs:
            r["group"] = name
            r["seconds"] = (time.perf_counter() - t0) / len(recs)
        out += recs
    return out


def summary(records: list[dict]) -> dict:
    return {"passed": sum(r["pass"] for r in records), "total": len(records)}
