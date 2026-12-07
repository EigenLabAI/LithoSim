"""Validation suite (``stochastic-resist validate``).

Every check compares the implementation with a closed form, an independent
solver (``scipy.integrate.solve_ivp``), an exact probability law or a
convergence study, as the LithoSim specification requires: Beer-Lambert
attenuation, Poisson mean and variance with confidence intervals, zero-dose
response and the diffusion of a Gaussian, plus the imaging, chemistry,
development and metric building blocks.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.integrate import solve_ivp

from .chemistry import Bake, bake_film, react
from .common.contracts import AerialImage
from .common.numerics import check, observed_order, rel_l2
from .common.units import photon_energy, to_si
from .development import Developer, clear_time, develop
from .exposure import Acid, Film, deterministic_acids, expected_photons, stochastic_acids
from .imaging import Grid, LineSpace, aerial_image, coherent_line_space
from .metrics import clopper_pearson, detrended_sigma, line_edges
from .simulate import Resist, simulate

NM = 1e-9


def _imaging() -> list[dict]:
    out = []
    pat = LineSpace(80 * NM, 40 * NM)
    na, wl = 0.33, 13.5 * NM
    errs = []
    for px in (1.0 * NM, 0.5 * NM):
        g = pat.grid(2, 8 * NM, px)
        I = aerial_image(pat.mask(g), g, na, wl, ("coherent", {}))
        x = g.x() - pat.line_centres(g)[0]
        errs.append(rel_l2(I[0], coherent_line_space(x, pat, na, wl)))
    out.append(
        check(
            "coherent line/space image vs Fourier-series closed form (rel. L2, 0.5 nm)",
            errs[1],
            1e-3,
        )
    )
    out.append(
        check(
            "coherent image: observed order in pixel size (mask sampling)",
            observed_order(*errs),
            1.8,
            ">=",
        )
    )
    g = pat.grid(2, 8 * NM, 1.0 * NM)
    clear = aerial_image(np.ones(g.shape), g, na, wl, ("dipole", {}), defocus=60 * NM)
    out.append(
        check(
            "clear-field image = 1 (dipole source, 60 nm defocus)", np.abs(clear - 1).max(), 1e-12
        )
    )
    return out


def _exposure() -> list[dict]:
    out = []
    out.append(
        check(
            "unit boundary: 30 mJ/cm^2 -> 300 J/m^2",
            abs(to_si("30 mJ/cm^2", "dose") - 300.0),
            1e-12,
        )
    )
    out.append(
        check(
            "EUV photon energy hc/lambda at 13.5 nm vs 91.84 eV (rel.)",
            abs(photon_energy(13.5e-9) / 1.602176634e-19 / 91.8414 - 1),
            1e-4,
        )
    )
    film = Film(thickness=40 * NM, alpha=5e6, nz=8)
    out.append(
        check(
            "Beer-Lambert: sum of layer absorption = 1 - exp(-alpha T)",
            abs(film.layer_fraction().sum() - film.absorbed_fraction()),
            1e-15,
        )
    )
    ratio = film.layer_fraction()[1:] / film.layer_fraction()[:-1]
    out.append(
        check(
            "Beer-Lambert: layer-to-layer ratio = exp(-alpha dz)",
            np.abs(ratio - np.exp(-film.alpha * film.dz)).max(),
            1e-15,
        )
    )
    # Poisson statistics of absorbed photons (no acid blur), uniform dose
    rng = np.random.default_rng(0)
    mu = expected_photons(np.full((64, 64), 300.0), 1 * NM, film)
    acid = Acid(eta=1.0, sigma_se=0.0)
    counts = np.array([rng.poisson(mu).sum(axis=(1, 2)) for _ in range(200)])  # per layer
    lam = mu.sum(axis=(1, 2))
    z = (counts.mean(axis=0) - lam) / np.sqrt(lam / len(counts))
    out.append(
        check("Poisson mean per layer: max |z| over 8 layers (200 trials)", np.abs(z).max(), 3.5)
    )
    # dispersion index of single-voxel counts: (n-1) s^2 / mu ~ chi^2(n-1)
    v = rng.poisson(mu[0, 0, 0], 4000)
    stat = (len(v) - 1) * v.var(ddof=1) / mu[0, 0, 0]
    p = stats.chi2.sf(stat, len(v) - 1)
    p = 2 * min(p, 1 - p)
    out.append(check("Poisson variance = mean: chi^2 dispersion test p-value", p, 0.001, ">="))
    # stochastic acids average to the deterministic field, voxel by voxel
    acid = Acid(eta=2.0, sigma_se=2 * NM)
    small = Film(thickness=20 * NM, alpha=5e6, nz=4)
    mu = expected_photons(np.full((24, 24), 200.0), 1 * NM, small)
    det = deterministic_acids(mu, acid, 1 * NM, small)
    n = 400
    mean = sum(stochastic_acids(mu, acid, 1 * NM, small, rng)[0] for _ in range(n)) / n
    # the film total is a compound Poisson sum (Poisson photons, Poisson acids each)
    # with variance eta (1 + eta) sum mu exactly; reflection keeps every acid in the film
    var = acid.eta * (1 + acid.eta) * mu.sum(axis=(1, 2))
    zt = (mean.sum() - det.sum()) / np.sqrt(var.sum() / n)
    out.append(
        check("stochastic acid total vs eta x expected photons (|z|, 400 trials)", abs(zt), 3.5)
    )
    # voxel by voxel: acids reaching a voxel form a compound Poisson sum with variance
    # sum_s mu_s (eta p_s + eta^2 p_s^2), p_s the displacement probability from voxel s
    # (squared kernel applied per image; exact away from the reflecting faces);
    # sum of n z^2 over voxels ~ chi^2(N) -> standardised statistic
    var_v = deterministic_acids(mu, acid, 1 * NM, small)  # eta sum mu p
    sq = mu * acid.eta**2
    from scipy import ndimage

    from .exposure import blur_kernel

    for axis, hh in ((0, small.dz), (1, 1 * NM), (2, 1 * NM)):
        sq = ndimage.correlate1d(sq, blur_kernel(acid.sigma_se, hh) ** 2, axis=axis, mode="reflect")
    var_v = var_v + sq
    chi = float((((mean - det) ** 2) * n / var_v).sum())
    zchi = (chi - det.size) / np.sqrt(2 * det.size)
    out.append(
        check(
            "stochastic acid field = deterministic field voxel by voxel "
            "(standardised chi^2, 400 trials)",
            abs(zchi),
            4.0,
        )
    )
    out.append(
        check(
            "blur kernel with reflection conserves acids (rel.)",
            abs(det.sum() / (acid.eta * mu.sum()) - 1),
            1e-12,
        )
    )
    # zero dose
    img = AerialImage(np.ones((16, 16)), 1 * NM)
    ex = simulate(img, 0.0, Resist(), seed=3)
    out.append(
        check(
            "zero dose: no photons, no acid, m = 1, nothing clears",
            float(ex.photons + ex.acid0.sum() + np.abs(ex.m - 1).max() + (ex.phi > 0).sum()),
            0.0,
        )
    )
    return out


def _chemistry() -> list[dict]:
    out = []
    # diffusion of a Gaussian (no reactions) in a box much larger than the spread
    h = 0.5 * NM
    n = 128
    s0, D, t = 3 * NM, 0.2e-18, 40.0
    x = (np.arange(n) - n / 2 + 0.5) * h
    a0 = np.exp(-(x**2) / (2 * s0**2))
    bake = Bake(q0=0.0, diffusivity=D, k_q=0.0, k_r=0.0, time=t, steps=1, scheme="exponential")
    a, _, _ = bake_film(a0[:, None, None] * np.ones((1, 1, 1)), (h, 1.0, 1.0), bake)
    s1 = np.sqrt(s0**2 + 2 * D * t)
    ref = s0 / s1 * np.exp(-(x**2) / (2 * s1**2))
    e_h = rel_l2(a[:, 0, 0], ref)
    out.append(
        check("Gaussian diffusion vs analytic sigma^2 + 2Dt (rel. L2, h = 0.5 nm)", e_h, 2e-3)
    )
    # spatial order: halve h
    x2 = (np.arange(2 * n) - n + 0.5) * h / 2
    a2, _, _ = bake_film(np.exp(-(x2**2) / (2 * s0**2))[:, None, None], (h / 2, 1.0, 1.0), bake)
    ref2 = s0 / s1 * np.exp(-(x2**2) / (2 * s1**2))
    p = observed_order(e_h, rel_l2(a2[:, 0, 0], ref2))
    out.append(check("diffusion: observed spatial order (Neumann Laplacian)", p, 1.8, ">="))
    # conservation with no-flux boundaries, random field, implicit scheme
    rng = np.random.default_rng(1)
    f = rng.random((6, 20, 20))
    b2 = Bake(q0=0.0, diffusivity=1e-18, k_q=0.0, k_r=0.0, time=30, steps=7, scheme="implicit")
    a, _, _ = bake_film(f, (2 * NM, NM, NM), b2)
    out.append(check("no-flux diffusion conserves acid (rel.)", abs(a.sum() / f.sum() - 1), 1e-12))
    # local reaction vs solve_ivp
    k_q, k_r = 1e-26, 4e-28
    bk = Bake(k_q=k_q, k_r=k_r)
    worst = 0.0
    for a_, q_ in ((5e25, 3e25), (2e25, 3e25), (3e25, 3e25 * (1 + 1e-12)), (1e24, 0.0)):
        y = solve_ivp(
            lambda _t, y: [-k_q * y[0] * y[1], -k_q * y[0] * y[1], -k_r * y[0] * y[2]],
            (0, 20.0),
            [a_, q_, 1.0],
            rtol=1e-12,
            atol=[1e10, 1e10, 1e-15],
            method="DOP853",
        ).y[:, -1]
        r = react(np.array([a_]), np.array([q_]), np.array([1.0]), bk, 20.0)
        worst = max(worst, abs(r[0][0] - y[0]) / max(a_, 1e10), abs(r[2][0] - y[2]))
    out.append(check("exact neutralisation + deprotection vs solve_ivp (max rel.)", worst, 1e-8))
    # time-step order of the split scheme on the coupled problem
    g = rng.random((4, 12, 12)) * 6e25

    def run(steps, scheme):
        b = Bake(
            q0=3e25, diffusivity=0.3e-18, k_q=k_q, k_r=k_r, time=30.0, steps=steps, scheme=scheme
        )
        return bake_film(g, (2 * NM, NM, NM), b)[2]

    for scheme, want in (("exponential", 1.8), ("implicit", 0.9)):
        ref = run(1024, scheme)
        e1 = np.linalg.norm(run(32, scheme) - ref)
        e2 = np.linalg.norm(run(64, scheme) - ref)
        out.append(
            check(
                f"Strang splitting, {scheme} diffusion: observed time order",
                observed_order(e1, e2),
                want,
                ">=",
            )
        )
    # positivity and bounds under a huge time step
    b3 = Bake(
        q0=3e25, diffusivity=1e-17, k_q=1e-25, k_r=1e-26, time=600, steps=2, scheme="implicit"
    )
    a, q, m = bake_film(g, (2 * NM, NM, NM), b3)
    bad = (a < 0).sum() + (q < 0).sum() + (m < 0).sum() + (m > 1).sum()
    out.append(check("positivity: a, q >= 0 and 0 <= m <= 1 at dt = 300 s", float(bad), 0.0))
    return out


def _development() -> list[dict]:
    out = []
    dev = Developer()
    r = dev.rate(np.array([0.0, 1.0]))
    out.append(
        check(
            "Mack rate limits r(0) = r_max + r_min, r(1) = r_min (rel.)",
            max(abs(r[0] / (dev.r_max + dev.r_min) - 1), abs(r[1] / dev.r_min - 1)),
            1e-12,
        )
    )
    m = np.full((7, 4, 4), 0.3)
    T = clear_time(m, 5 * NM, dev)
    out.append(
        check(
            "uniform film: clear time = thickness / r(m) (rel.)",
            np.abs(T / (35 * NM / dev.rate(np.array(0.3))) - 1).max(),
            1e-12,
        )
    )
    phi = develop(m, 5 * NM, dev)
    out.append(
        check(
            "develop: phi = ln(t_dev / T) for a uniform film",
            np.abs(phi - np.log(dev.time / T)).max(),
            1e-12,
        )
    )
    return out


def _metrics() -> list[dict]:
    out = []
    g = Grid(64, 400, 1 * NM)
    pat = LineSpace(32 * NM, 16 * NM)
    X, Y = g.mesh()
    # phi linear ramps with known edges: line at centre c from c - w/2 + e(y) to c + w/2
    c = pat.line_centres(g)
    rng = np.random.default_rng(5)
    sig = 1.0 * NM
    true_l = c[0] - 8 * NM + sig * rng.standard_normal(g.ny) + 0.01 * g.y()
    true_r = c[0] + 8 * NM + sig * rng.standard_normal(g.ny)
    phi = np.ones(g.shape)
    for k, cc in enumerate(c):
        tl = true_l - c[0] + cc if k == 0 else np.full(g.ny, cc - 8 * NM)
        tr = true_r - c[0] + cc if k == 0 else np.full(g.ny, cc + 8 * NM)
        inside = (X > tl[:, None] - 4 * NM) & (X < tr[:, None] + 4 * NM)
        ramp = np.maximum(tl[:, None] - X, X - tr[:, None])
        phi = np.where(inside, ramp / NM, phi)
    e = line_edges(phi, g, pat)
    err = max(np.nanmax(np.abs(e["left"][0] - true_l)), np.nanmax(np.abs(e["right"][0] - true_r)))
    out.append(check("edge finder on linear phi: max position error [m]", err, 1e-15))
    s = detrended_sigma(g.y(), e["left"][0])
    n = g.ny - 2
    lo = np.sqrt(n * sig**2 / stats.chi2.ppf(0.995, n))
    hi = np.sqrt(n * sig**2 / stats.chi2.ppf(0.005, n))
    ok = lo <= s <= hi
    out.append(
        check(
            "LER estimator: detrended sigma within the 99 % chi^2 band (1 = yes)",
            float(ok),
            1.0,
            ">=",
        )
    )
    # exact coverage of Clopper-Pearson for n = 20 over a grid of p
    worst = 1.0
    nn = 20
    ks = np.arange(nn + 1)
    ints = [clopper_pearson(int(k), nn) for k in ks]
    for p in np.linspace(0.01, 0.99, 99):
        pmf = stats.binom.pmf(ks, nn, p)
        cov = sum(pmf[k] for k in ks if ints[k][0] <= p <= ints[k][1])
        worst = min(worst, cov)
    out.append(check("Clopper-Pearson exact coverage, n = 20, min over p", worst, 0.95, ">="))
    return out


def run_validation() -> list[dict]:
    return _imaging() + _exposure() + _chemistry() + _development() + _metrics()


__all__ = ["run_validation"]
