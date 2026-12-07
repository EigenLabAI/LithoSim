"""EUV mirror heating: temperature, thermoelastic deformation and wavefront error.

A mirror substrate (a flat disk of radius R and thickness H) absorbs a footprint of
EUV power on its optical surface (z = H). It loses heat by radiation to surroundings
at T_sur from every surface (emissivities per surface) and, optionally, by contact
with a coolant or mount (an effective heat-transfer coefficient per surface). The
temperature field drives a stress-free-supported (kinematic) thermoelastic
deformation; the surface sag becomes the reflected-wavefront error

    OPD(r, theta) = -2 cos(AOI) u_z(r, H, theta),

which is decomposed into orthonormal Zernike polynomials over the clear aperture.

Radiation couples the harmonics (T^4 is nonlinear). It is treated exactly by harmonic
balance: each harmonic carries the part of the radiated flux that is linear in it
(the full T^4 law for m = 0, 4 eps sigma T_0^3 T_m for m >= 1), and the remainder,
the m-th Fourier coefficient of eps sigma T^4 minus those parts, is evaluated on an
azimuthal grid and iterated to convergence. Dropping the remainder (pure
linearisation) makes an error of relative order (3/2) delta / T_0 in the radiated
flux harmonics, where delta is the non-axisymmetric temperature variation (about 1 %
for a few-kelvin footprint); because radiation from the front face is a small part of
the heat path, the effect on temperatures is far smaller (0.04 % of the peak rise in
the default dipole case). The exact treatment is kept so no approximation is hidden.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from . import fem
from .common.contracts import Meta, SurfaceDeformation
from .common.units import SIGMA_SB
from .materials import Solid, solid
from .zernike import project_harmonics

SURFACES = ("top", "bottom", "side")


@dataclass(frozen=True)
class Surface:
    eps: float = 0.0  # infrared emissivity
    h: float = 0.0  # contact / coolant heat-transfer coefficient [W/(m^2 K)]
    t_inf: float = 295.15  # coolant / mount temperature [K]


@dataclass
class Mirror:
    radius: float = 0.10
    thickness: float = 0.04
    material: Solid = field(default_factory=lambda: solid("ULE"))
    aperture: float = 0.09  # clear-aperture radius for the Zernike fit [m]
    aoi_deg: float = 0.0  # angle of incidence for OPD = -2 cos(AOI) sag
    top: Surface = field(default_factory=lambda: Surface(eps=0.2))
    bottom: Surface = field(default_factory=lambda: Surface(eps=0.9))
    side: Surface = field(default_factory=lambda: Surface(eps=0.9))
    t_sur: float = 295.15  # radiative surroundings [K]
    t_ref: float = 295.15  # stress-free / initial temperature [K]
    harmonics: int = 12  # highest azimuthal harmonic
    ner: int = 24
    nez: int = 6
    r_bias: float = 1.0
    n_gp: int = 4
    radiation: str = "exact"  # "exact" (harmonic balance) or "linear" (drop the remainder)

    def __post_init__(self):
        if self.aperture > self.radius:
            raise ValueError("clear aperture larger than the mirror")
        self.mesh = fem.Mesh.disk(self.radius, self.thickness, self.ner, self.nez, self.r_bias)
        mat = self.material
        self._K, self._M = {}, None
        for m in range(self.harmonics + 1):
            K, M = fem.thermal_matrices(self.mesh, mat.k, mat.rho * mat.cp, m)
            self._K[m] = K
            self._M = M
        self._surf = {s: getattr(self, s) for s in SURFACES}
        self._Hc = sum(
            (
                fem.boundary_matrix(self.mesh, s, sf.h, self.n_gp)
                for s, sf in self._surf.items()
                if sf.h
            ),
            sp.csr_matrix((self.mesh.n_nodes, self.mesh.n_nodes)),
        )
        self._fc = sum(
            (
                fem.boundary_load(self.mesh, s, np.full(self._shape(s), sf.h * sf.t_inf), self.n_gp)
                for s, sf in self._surf.items()
                if sf.h
            ),
            np.zeros(self.mesh.n_nodes),
        )
        self._free = {
            m: np.setdiff1d(np.arange(self.mesh.n_nodes), fem.thermal_axis_dofs(self.mesh, m))
            for m in range(self.harmonics + 1)
        }

    def _shape(self, s):
        return self.mesh.edges(s, self.n_gp)[2].shape

    # -- loads ------------------------------------------------------------------------
    def load_harmonics(self, q) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Nodal load vectors int q_m N r ds on the top surface for every harmonic."""
        _, _, _, s = self.mesh.edges("top", self.n_gp)
        nt = max(256, 8 * self.harmonics)
        th = np.arange(nt) * 2 * np.pi / nt
        vals = np.broadcast_to(q(s[..., None], th[None, None, :]), s.shape + (nt,))
        F = np.fft.rfft(vals, axis=-1) / nt
        out = {}
        for m in range(self.harmonics + 1):
            if m == 0:
                qc, qs = F[..., 0].real, np.zeros_like(F[..., 0].real)
            else:
                qc, qs = 2 * F[..., m].real, -2 * F[..., m].imag
            out[m] = (
                fem.boundary_load(self.mesh, "top", qc, self.n_gp),
                fem.boundary_load(self.mesh, "top", qs, self.n_gp),
            )
        return out

    # -- thermal ----------------------------------------------------------------------
    def _rad(self, T0: np.ndarray):
        """Radiation flux vector -int eps sigma (T^4 - Ts^4) N r ds and its Jacobian matrix,
        plus the linearised coefficient matrix for m >= 1."""
        f = np.zeros(self.mesh.n_nodes)
        J = sp.csr_matrix((self.mesh.n_nodes,) * 2)
        for s, sf in self._surf.items():
            if not sf.eps:
                continue
            Tg = fem.at_edges(self.mesh, s, T0, self.n_gp)
            f += fem.boundary_load(
                self.mesh, s, -sf.eps * SIGMA_SB * (Tg**4 - self.t_sur**4), self.n_gp
            )
            J = J + fem.boundary_matrix(self.mesh, s, 4 * sf.eps * SIGMA_SB * Tg**3, self.n_gp)
        return f, J

    def _remainder(self, field: dict) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], float]:
        """Harmonic-balance remainder of the radiated flux as nodal loads (to add to the
        right-hand side) and the exact total heat leaving the mirror [W]."""
        n, M = self.mesh.n_nodes, self.harmonics
        nt = max(32, 8 * M + 8)
        th = np.arange(nt) * 2 * np.pi / nt
        extra = {m: (np.zeros(n), np.zeros(n)) for m in range(M + 1)}
        loss = 0.0
        for s, sf in self._surf.items():
            _, _, wt, _ = self.mesh.edges(s, self.n_gp)
            T0g = fem.at_edges(self.mesh, s, field[0][0], self.n_gp)
            if sf.h:
                loss += np.sum(sf.h * (T0g - sf.t_inf) * wt)
            if not sf.eps:
                continue
            if self.radiation == "linear":
                loss += np.sum(sf.eps * SIGMA_SB * (T0g**4 - self.t_sur**4) * wt)
                continue
            harm = {
                m: (
                    fem.at_edges(self.mesh, s, c, self.n_gp),
                    fem.at_edges(self.mesh, s, sn, self.n_gp),
                )
                for m, (c, sn) in field.items()
                if m and (np.any(c) or np.any(sn))
            }
            es = sf.eps * SIGMA_SB
            if not harm:
                loss += np.sum(es * (T0g**4 - self.t_sur**4) * wt)
                continue
            Tg = np.repeat(T0g[..., None], nt, axis=-1)
            for m, (c, sn) in harm.items():
                Tg = Tg + c[..., None] * np.cos(m * th) + sn[..., None] * np.sin(m * th)
            F = np.fft.rfft(es * (Tg**4 - self.t_sur**4), axis=-1) / nt
            phi0 = F[..., 0].real
            loss += np.sum(phi0 * wt)
            r0 = phi0 - es * (T0g**4 - self.t_sur**4)
            extra[0][0][:] -= fem.boundary_load(self.mesh, s, r0, self.n_gp)
            h3 = 4 * es * T0g**3
            for m in range(1, M + 1):
                c, sn = harm.get(m, (0.0, 0.0))
                rc = 2 * F[..., m].real - h3 * c
                rs = -2 * F[..., m].imag - h3 * sn
                extra[m][0][:] -= fem.boundary_load(self.mesh, s, rc, self.n_gp)
                extra[m][1][:] -= fem.boundary_load(self.mesh, s, rs, self.n_gp)
        return extra, 2 * np.pi * loss

    def _solve_m0(self, rhs_const, a: float, b: float, guess):
        """Newton for  a M T + b [K T + Hc T - fc - frad(T)] = rhs_const."""
        T = guess.copy()
        A_lin = (a * self._M + b * (self._K[0] + self._Hc)).tocsc()
        for _ in range(60):
            frad, Jr = self._rad(T)
            R = A_lin @ T - b * (self._fc + frad) - rhs_const
            Jm = (A_lin + b * Jr).tocsc()
            d = sla.spsolve(Jm, -R)
            T = T + d
            if np.max(np.abs(d)) < 1e-11 * np.max(np.abs(T)):
                return T
        raise RuntimeError("Newton did not converge (axisymmetric thermal step)")

    def _solve_m(self, m, T0, rhs_c, rhs_s, a: float, b: float):
        _, Jr = self._rad(T0)
        A = (a * self._M + b * (self._K[m] + self._Hc + Jr)).tocsr()
        fr = self._free[m]
        lu = sla.splu(A[fr][:, fr].tocsc())
        out = []
        for rhs in (rhs_c, rhs_s):
            x = np.zeros(self.mesh.n_nodes)
            x[fr] = lu.solve(rhs[fr])
            out.append(x)
        return out

    def _active(self, loads, field, m) -> bool:
        c, s = loads[m]
        return bool(np.any(c) or np.any(s) or np.any(field[m][0]) or np.any(field[m][1]))

    def _sweep(self, loads, field, extra, a, b, rhs_fn) -> dict:
        """Solve every harmonic once for given remainder loads ``extra``."""
        n = self.mesh.n_nodes
        T0 = self._solve_m0(rhs_fn(0, 0, extra), a, b, field[0][0])
        new = {0: (T0, np.zeros(n))}
        for m in range(1, self.harmonics + 1):
            if not self._active(loads, field, m) and not (
                np.any(extra[m][0]) or np.any(extra[m][1])
            ):
                new[m] = (np.zeros(n), np.zeros(n))
                continue
            new[m] = tuple(self._solve_m(m, T0, rhs_fn(m, 0, extra), rhs_fn(m, 1, extra), a, b))
        return new

    @staticmethod
    def _change(a: dict, b: dict) -> float:
        return max(float(np.max(np.abs(a[m][i] - b[m][i]))) for m in a for i in (0, 1))

    def steady(self, q, tol: float = 1e-9, maxit: int = 60) -> ThermalState:
        """Steady temperature field for the load ``q`` (harmonic balance to ``tol`` K)."""
        loads = self.load_harmonics(q)
        n = self.mesh.n_nodes
        field = {
            m: (np.full(n, self.t_ref) if m == 0 else np.zeros(n), np.zeros(n))
            for m in range(self.harmonics + 1)
        }
        extra = {m: (np.zeros(n), np.zeros(n)) for m in range(self.harmonics + 1)}

        def rhs(m, i, ex):
            return loads[m][i] + ex[m][i]

        for it in range(maxit):
            new = self._sweep(loads, field, extra, 0.0, 1.0, rhs)
            extra, loss = self._remainder(new)
            done = self._change(new, field) < tol
            field = new
            if done and it:
                break
        else:
            raise RuntimeError("harmonic balance did not converge")
        state = ThermalState(self, field, time=np.inf)
        state.balance = {
            "absorbed_W": 2 * np.pi * loads[0][0].sum(),
            "lost_W": loss,
            "stored_W": 0.0,
            "iterations": it + 1,
        }
        return state

    def transient(
        self,
        q,
        t_end: float,
        steps: int,
        theta: float = 1.0,
        schedule=None,
        save_every: int = 1,
        initial: ThermalState | None = None,
        tol: float = 1e-9,
    ) -> list[ThermalState]:
        """theta-scheme time stepping. ``schedule(t)`` scales the load (default 1: power
        switched on at t = 0). Each saved state carries the running energy balance."""
        loads = self.load_harmonics(q)
        sched = schedule or (lambda t: 1.0)
        n, dt = self.mesh.n_nodes, t_end / steps
        if initial is None:
            field = {
                m: (np.full(n, self.t_ref) if m == 0 else np.zeros(n), np.zeros(n))
                for m in range(self.harmonics + 1)
            }
        else:
            field = {m: (v[0].copy(), v[1].copy()) for m, v in initial.field.items()}
        T_init = field[0][0].copy()
        Msum = self._M.sum(axis=0).A1
        e_in = e_out = 0.0
        t = 0.0
        out = [
            ThermalState(self, {m: (v[0].copy(), v[1].copy()) for m, v in field.items()}, time=0.0)
        ]
        out[0].balance = {"absorbed_J": 0.0, "lost_J": 0.0, "stored_J": 0.0}
        p_old = 2 * np.pi * loads[0][0].sum() * sched(0.0)
        extra_old, loss_old = self._remainder(field)
        for k in range(1, steps + 1):
            t1 = t + dt
            s0, s1 = sched(t), sched(t1)
            # explicit (old-time) parts of the theta scheme, per harmonic
            frad_old, Jr_old = self._rad(field[0][0])
            base = {}
            F0 = (
                -(self._K[0] + self._Hc) @ field[0][0]
                + self._fc
                + frad_old
                + s0 * loads[0][0]
                + extra_old[0][0]
            )
            base[(0, 0)] = (
                self._M @ field[0][0] + dt * (1 - theta) * F0 + dt * theta * s1 * loads[0][0]
            )
            for m in range(1, self.harmonics + 1):
                if (
                    not self._active(loads, field, m)
                    and not np.any(extra_old[m][0])
                    and not np.any(extra_old[m][1])
                ):
                    continue
                Aold = self._K[m] + self._Hc + Jr_old
                for i in (0, 1):
                    Fm = s0 * loads[m][i] - Aold @ field[m][i] + extra_old[m][i]
                    base[(m, i)] = (
                        self._M @ field[m][i]
                        + dt * (1 - theta) * Fm
                        + dt * theta * s1 * loads[m][i]
                    )

            def rhs(m, i, ex, base=base):
                b0 = base.get((m, i), np.zeros(n))
                return b0 + dt * theta * ex[m][i]

            extra = extra_old
            guess = field
            nonaxi = any(self._active(loads, field, m) for m in range(1, self.harmonics + 1))
            for _ in range(30):
                new = self._sweep(loads, guess, extra, 1.0, dt * theta, rhs)
                extra_new, loss_new = self._remainder(new)
                conv = self._change(new, guess) < tol
                guess, extra = new, extra_new
                if conv or not nonaxi:
                    break
            p_new = 2 * np.pi * loads[0][0].sum() * s1
            e_in += dt * (theta * p_new + (1 - theta) * p_old)
            e_out += dt * (theta * loss_new + (1 - theta) * loss_old)
            p_old, loss_old, extra_old = p_new, loss_new, extra
            field, t = guess, t1
            if k % save_every == 0 or k == steps:
                st = ThermalState(
                    self, {m: (v[0].copy(), v[1].copy()) for m, v in field.items()}, time=t
                )
                stored = 2 * np.pi * Msum @ (field[0][0] - T_init)
                st.balance = {"absorbed_J": e_in, "lost_J": e_out, "stored_J": stored}
                out.append(st)
        return out

    # -- mechanics --------------------------------------------------------------------
    def deform(self, state: ThermalState) -> Deformation:
        """Thermoelastic displacement harmonics for a temperature field."""
        mesh, mat, M = self.mesh, self.material, self.harmonics
        nt = 4 * M + 4
        th = np.arange(nt) * 2 * np.pi / nt
        Tg = np.zeros(mesh.rg.shape + (nt,))
        for m, (c, s) in state.field.items():
            Tg += fem.at_gauss(mesh, c)[..., None] * np.cos(m * th)
            if m:
                Tg += fem.at_gauss(mesh, s)[..., None] * np.sin(m * th)
        eps = mat.thermal_strain(Tg, self.t_ref)
        F = np.fft.rfft(eps, axis=-1) / nt
        disp = {}
        for m in range(M + 1):
            ec = F[..., 0].real if m == 0 else 2 * F[..., m].real
            es = np.zeros_like(ec) if m == 0 else -2 * F[..., m].imag
            if not (np.any(ec) or np.any(es)):
                nd = 2 if m == 0 else 3
                disp[m] = (np.zeros((mesh.n_nodes, nd)), np.zeros((mesh.n_nodes, nd)))
                continue
            K, (fc, fs) = fem.elastic_system(mesh, mat.E, mat.nu, m, [ec, es])
            Tm = fem.elastic_constraints(mesh, m)
            lu = sla.splu((Tm.T @ K @ Tm).tocsc())
            nd = 2 if m == 0 else 3
            uc = (Tm @ lu.solve(Tm.T @ fc)).reshape(-1, nd)
            us = (Tm @ lu.solve(Tm.T @ fs)).reshape(-1, nd) if m else np.zeros_like(uc)
            disp[m] = (uc, us)
        return Deformation(self, disp, state.time)


@dataclass
class ThermalState:
    mirror: Mirror
    field: dict[int, tuple[np.ndarray, np.ndarray]]
    time: float = 0.0
    balance: dict = field(default_factory=dict)

    def on_top(self, r: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Surface temperature on a polar grid (n_theta, n_r) [K]."""
        mesh = self.mirror.mesh
        out = np.zeros((len(theta), len(r)))
        for m, (c, s) in self.field.items():
            out += mesh.interp_top(c, r)[None, :] * np.cos(m * theta)[:, None]
            if m:
                out += mesh.interp_top(s, r)[None, :] * np.sin(m * theta)[:, None]
        return out

    def section(self, theta: float = 0.0) -> np.ndarray:
        """Temperature on the (r, z) half-plane at azimuth ``theta``, shape (nz, nr)."""
        mesh = self.mirror.mesh
        T = np.zeros(mesh.n_nodes)
        for m, (c, s) in self.field.items():
            T = T + c * np.cos(m * theta) + (s * np.sin(m * theta) if m else 0)
        return T.reshape(mesh.nz, mesh.nr)

    @property
    def mean(self) -> float:
        """Volume-average temperature [K]."""
        mesh = self.mirror.mesh
        w = mesh.wdet * mesh.rg
        return float(np.sum(fem.at_gauss(mesh, self.field[0][0]) * w) / np.sum(w))

    def peak_rise(self, n: int = 181) -> float:
        """Maximum temperature rise above T_ref on the optical surface [K]."""
        r = np.linspace(0, self.mirror.radius, n)
        th = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
        return float(self.on_top(r, th).max() - self.mirror.t_ref)


@dataclass
class Deformation:
    mirror: Mirror
    disp: dict[int, tuple[np.ndarray, np.ndarray]]  # m -> (cos family, sin family) (nodes, ndof)
    time: float = 0.0

    def sag_harmonics(self) -> dict[tuple[int, str], np.ndarray]:
        """Nodal u_z on the whole mesh per (m, family)."""
        out = {}
        for m, (c, s) in self.disp.items():
            out[(m, "c")] = c[:, 1]
            if m:
                out[(m, "s")] = s[:, 1]
        return out

    def sag(self, r: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Surface displacement u_z(r, H, theta) on a polar grid (n_theta, n_r) [m]."""
        mesh = self.mirror.mesh
        out = np.zeros((len(theta), len(r)))
        for (m, fam), v in self.sag_harmonics().items():
            ang = np.cos(m * theta) if fam == "c" else np.sin(m * theta)
            out += mesh.interp_top(v, r)[None, :] * ang[:, None]
        return out

    def surface(self, j_max: int = 36, n_r: int = 61, n_theta: int = 120) -> SurfaceDeformation:
        mir, mesh = self.mirror, self.mirror.mesh
        k = -2 * np.cos(np.deg2rad(mir.aoi_deg))
        harm = {
            key: (lambda r, v=v: k * mesh.interp_top(v, r))
            for key, v in self.sag_harmonics().items()
        }
        coeffs, rms_all = project_harmonics(harm, mir.aperture, j_max)
        r = np.linspace(0, mir.aperture, n_r)
        th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
        sag = self.sag(r, th)
        sd = SurfaceDeformation(
            sag=sag,
            opd=k * sag,
            r=r,
            theta=th,
            zernike=coeffs,
            aperture_radius=mir.aperture,
            meta=Meta(
                frame="mirror", time=self.time, fidelity="medium", producer="thermal_vacuum.mirror"
            ),
        )
        fitted = np.sqrt(sum(c * c for c in coeffs.values()))
        sd.meta.flags.append(f"fit residual rms {np.sqrt(max(rms_all**2 - fitted**2, 0.0)):.3e} m")
        sd.rms_total = rms_all  # type: ignore[attr-defined]
        return sd
