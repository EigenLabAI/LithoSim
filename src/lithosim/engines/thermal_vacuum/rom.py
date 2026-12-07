"""Reduced-order thermal model: truncated thermal eigenmodes with static correction.

About a linearisation temperature T_lin (radiation h_rad = 4 eps sigma T_lin^3), each
harmonic m of the mirror's semi-discrete heat equation is linear,

    M dT/dt + A_m T = s(t) f_m,

with A_m = K_m + H_conv + H_rad (symmetric positive definite). The generalised
eigenproblem A_m phi_i = lambda_i M phi_i (phi_i^T M phi_j = delta_ij) diagonalises it:
eta_i' = -lambda_i eta_i + s(t) phi_i^T f_m. Keeping the k slowest modes and adding the
quasi-static response of the discarded ones ("mode acceleration"),

    T(t) ~ sum_{i<=k} eta_i(t) phi_i + s(t) [A^-1 - sum_{i<=k} phi_i phi_i^T / lambda_i] f,

gives a model whose cost per time step is O(k) per harmonic and which is exact in the
steady state. Piecewise-constant schedules are integrated exactly in modal coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sl

from .mirror import Mirror, ThermalState


@dataclass
class ModalModel:
    mirror: Mirror
    modes: dict[
        int, tuple[np.ndarray, np.ndarray, np.ndarray]
    ]  # m -> (lambda, Phi (free, k), free idx)
    static: dict[
        int, tuple[np.ndarray, np.ndarray]
    ]  # m -> residual static response (c, s) per unit load
    forcing: dict[int, tuple[np.ndarray, np.ndarray]]  # m -> modal forcing (c, s)
    t_lin: np.ndarray

    @classmethod
    def build(
        cls, mirror: Mirror, q, linearise_about: ThermalState | None = None, k: int | None = None
    ):
        """Modes of every harmonic carrying load. ``k`` modes per harmonic (all if None)."""
        n = mirror.mesh.n_nodes
        T0 = (
            linearise_about.field[0][0] if linearise_about is not None else np.full(n, mirror.t_ref)
        )
        _, Jr = mirror._rad(T0)
        loads = mirror.load_harmonics(q)
        M = mirror._M.toarray()
        modes, static, forcing = {}, {}, {}
        for m, (fc, fs) in loads.items():
            if not (np.any(fc) or np.any(fs)):
                continue
            fr = mirror._free[m]
            A = (mirror._K[m] + mirror._Hc + Jr).toarray()[np.ix_(fr, fr)]
            Mf = M[np.ix_(fr, fr)]
            lam, Phi = sl.eigh(A, Mf)
            kk = len(lam) if k is None else min(k, len(lam))
            lam, Phi = lam[:kk], Phi[:, :kk]
            fcf, fsf = fc[fr], fs[fr]
            full_c = sl.solve(A, fcf, assume_a="pos")
            full_s = sl.solve(A, fsf, assume_a="pos")
            gc, gs = Phi.T @ fcf, Phi.T @ fsf
            static[m] = (full_c - Phi @ (gc / lam), full_s - Phi @ (gs / lam))
            modes[m] = (lam, Phi, fr)
            forcing[m] = (gc, gs)
        return cls(mirror, modes, static, forcing, T0)

    def simulate(
        self, times: np.ndarray, schedule=None, offset: ThermalState | None = None
    ) -> list[ThermalState]:
        """Temperature states at ``times`` (from a uniform start at T_ref, or ``offset``),
        for a load scaled by a schedule s(t) held constant between consecutive times."""
        mir = self.mirror
        n = mir.mesh.n_nodes
        sched = schedule or (lambda t: 1.0)
        eta = {m: (np.zeros(len(v[0])), np.zeros(len(v[0]))) for m, v in self.modes.items()}
        out = []
        t_prev = times[0]
        s_prev = sched(t_prev)
        for step, t in enumerate(times):
            dt = t - t_prev
            s_int = s_prev if step else 0.0  # load held over the interval just finished
            for m, (lam, _, _) in self.modes.items():
                e = np.exp(-lam * dt)
                gc, gs = self.forcing[m]
                ec, es = eta[m]
                eta[m] = (
                    ec * e + s_prev * gc / lam * (1 - e),
                    es * e + s_prev * gs / lam * (1 - e),
                )
            s_now = sched(t)
            field = {}
            for mm in range(mir.harmonics + 1):
                base = (np.full(n, mir.t_ref) if mm == 0 else np.zeros(n), np.zeros(n))
                if offset is not None:
                    base = (offset.field[mm][0].copy(), offset.field[mm][1].copy())
                if mm in self.modes:
                    lam, Phi, fr = self.modes[mm]
                    sc, ss = self.static[mm]
                    ec, es = eta[mm]
                    c, s = base[0].copy(), base[1].copy()
                    c[fr] += Phi @ ec + s_int * sc
                    s[fr] += Phi @ es + s_int * ss
                    base = (c, s)
                field[mm] = base
            out.append(ThermalState(mir, field, time=float(t)))
            t_prev, s_prev = t, s_now
        return out

    def time_constants(self, m: int = 0, k: int = 5) -> np.ndarray:
        """Slowest thermal time constants 1/lambda of harmonic m [s]."""
        return 1.0 / self.modes[m][0][:k]
