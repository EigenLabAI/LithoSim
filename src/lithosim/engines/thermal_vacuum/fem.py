"""Finite elements for a solid of revolution under non-axisymmetric loads.

The mirror substrate is a disk 0 <= r <= R, 0 <= z <= H. Every field is expanded in
azimuthal harmonics,

    T(r, z, theta)   = sum_m T_m^c(r, z) cos(m theta) + T_m^s(r, z) sin(m theta),
    u_r, u_z         = sum_m U_m(r, z) cos(m theta)       (and sin for the s family),
    u_theta          = sum_m V_m(r, z) sin(m theta)       (and -cos for the s family),

and for an axisymmetric geometry with linear operators every harmonic decouples into
an independent two-dimensional problem in (r, z). Each is discretised with 9-node
biquadratic Lagrange quadrilaterals on a structured mesh and 3x3 Gauss quadrature.

Heat conduction, harmonic m (the common factor from the theta integral cancels):

    K_ij = int k (dNi/dr dNj/dr + dNi/dz dNj/dz + m^2 Ni Nj / r^2) r dr dz,
    M_ij = int rho c_p Ni Nj r dr dz,   boundary terms  int (h Ni Nj, q Ni) r ds.

Linear thermoelasticity, harmonic m, strain vector
(eps_r, eps_z, eps_theta, gamma_rz, gamma_r theta, gamma_z theta):

    eps_r = dU/dr,  eps_z = dW/dz,  eps_theta = (U + m V)/r,
    gamma_rz = dU/dz + dW/dr,  gamma_r theta = -m U/r + dV/dr - V/r,
    gamma_z theta = -m W/r + dV/dz,

with K = int B^T D B r dr dz and thermal load f = int B^T D eps_th r dr dz. The sine
family uses the same matrices. Axis regularity: T_m = 0 for m >= 1; U = 0 for m = 0;
W = 0 and V = -U for m = 1; U = V = W = 0 for m >= 2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

_G3 = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)])
_W3 = np.array([5.0, 8.0, 5.0]) / 9.0


def _l(xi):
    """1-D quadratic Lagrange basis at nodes -1, 0, 1 and its derivative."""
    xi = np.asarray(xi, float)
    L = np.stack([0.5 * xi * (xi - 1), 1 - xi**2, 0.5 * xi * (xi + 1)], axis=-1)
    dL = np.stack([xi - 0.5, -2 * xi, xi + 0.5], axis=-1)
    return L, dL


@dataclass
class Mesh:
    """Structured mesh of 9-node quadrilaterals on [0, R] x [0, H]."""

    r_edges: np.ndarray
    z_edges: np.ndarray

    @classmethod
    def disk(cls, radius: float, thickness: float, ner: int, nez: int, r_bias: float = 1.0):
        """``r_bias`` > 1 grades elements finer towards the rim (geometric ratio)."""
        if r_bias == 1.0:
            re = np.linspace(0, radius, ner + 1)
        else:
            w = r_bias ** (-np.arange(ner))
            re = np.concatenate([[0.0], np.cumsum(w) / w.sum() * radius])
        return cls(re, np.linspace(0, thickness, nez + 1))

    def __post_init__(self):
        re, ze = np.asarray(self.r_edges, float), np.asarray(self.z_edges, float)
        self.r = np.empty(2 * len(re) - 1)
        self.r[0::2], self.r[1::2] = re, 0.5 * (re[:-1] + re[1:])
        self.z = np.empty(2 * len(ze) - 1)
        self.z[0::2], self.z[1::2] = ze, 0.5 * (ze[:-1] + ze[1:])
        self.nr, self.nz = len(self.r), len(self.z)
        self.ner, self.nez = len(re) - 1, len(ze) - 1
        self.R, self.H = float(re[-1]), float(ze[-1])
        conn = []
        for ez in range(self.nez):
            for er in range(self.ner):
                ids = [(2 * ez + b) * self.nr + (2 * er + a) for b in range(3) for a in range(3)]
                conn.append(ids)
        self.conn = np.array(conn)  # local node k = b*3 + a  (a along r, b along z)
        self.n_nodes = self.nr * self.nz
        # volume Gauss data
        L, dL = _l(_G3)
        a_idx, b_idx = np.meshgrid(range(3), range(3))
        a_idx, b_idx = a_idx.ravel(), b_idx.ravel()  # node order k = b*3+a
        gi, gj = np.meshgrid(range(3), range(3), indexing="ij")
        gi, gj = gi.ravel(), gj.ravel()  # gauss point (xi index, eta index)
        self.N = L[gi][:, a_idx] * L[gj][:, b_idx]  # (9 gp, 9 nodes)
        dNxi = dL[gi][:, a_idx] * L[gj][:, b_idx]
        dNeta = L[gi][:, a_idx] * dL[gj][:, b_idx]
        dr = np.diff(re)[np.tile(np.arange(self.ner), self.nez)]
        dz = np.diff(ze)[np.repeat(np.arange(self.nez), self.ner)]
        r0 = re[:-1][np.tile(np.arange(self.ner), self.nez)]
        z0 = ze[:-1][np.repeat(np.arange(self.nez), self.ner)]
        self.rg = r0[:, None] + 0.5 * (_G3[gi][None, :] + 1) * dr[:, None]  # (E, 9)
        self.zg = z0[:, None] + 0.5 * (_G3[gj][None, :] + 1) * dz[:, None]
        self.dNdr = dNxi[None] * (2 / dr)[:, None, None]  # (E, 9 gp, 9 nodes)
        self.dNdz = dNeta[None] * (2 / dz)[:, None, None]
        self.wdet = (_W3[gi] * _W3[gj])[None, :] * (0.25 * dr * dz)[:, None]  # (E, 9)

    # -- node sets ------------------------------------------------------------------
    def node(self, i: int, j: int) -> int:
        return j * self.nr + i

    def top(self) -> np.ndarray:
        return np.arange(self.nr) + (self.nz - 1) * self.nr

    def axis(self) -> np.ndarray:
        return np.arange(self.nz) * self.nr

    def edges(self, which: str, n_gp: int = 4):
        """Boundary edges: (node ids (n_edges, 3), shape (n_gp, 3), weights*r*ds (n_edges, n_gp),
        coordinate along the edge at the Gauss points (n_edges, n_gp))."""
        x, w = np.polynomial.legendre.leggauss(n_gp)
        L, _ = _l(x)
        if which in ("top", "bottom"):
            j = self.nz - 1 if which == "top" else 0
            ids = np.array([[self.node(2 * e + a, j) for a in range(3)] for e in range(self.ner)])
            re = self.r[0::2]
            h = np.diff(re)
            s = re[:-1, None] + 0.5 * (x[None] + 1) * h[:, None]
            wt = 0.5 * h[:, None] * w[None] * s  # ds * r
        elif which == "side":
            i = self.nr - 1
            ids = np.array([[self.node(i, 2 * e + b) for b in range(3)] for e in range(self.nez)])
            ze = self.z[0::2]
            h = np.diff(ze)
            s = ze[:-1, None] + 0.5 * (x[None] + 1) * h[:, None]
            wt = 0.5 * h[:, None] * w[None] * self.R
        else:
            raise ValueError(which)
        return ids, L, wt, s

    def interp_top(self, values: np.ndarray, r) -> np.ndarray:
        """Evaluate a nodal field on the top surface at radii ``r`` (exact FE interpolation)."""
        v = np.asarray(values)[self.top()]
        re = self.r[0::2]
        r = np.clip(np.asarray(r, float), 0, self.R)
        e = np.clip(np.searchsorted(re, r, side="right") - 1, 0, self.ner - 1)
        xi = 2 * (r - re[e]) / (re[e + 1] - re[e]) - 1
        L, _ = _l(xi)
        return np.sum(L * np.stack([v[2 * e], v[2 * e + 1], v[2 * e + 2]], axis=-1), axis=-1)


def _assemble(mesh: Mesh, Ke: np.ndarray, ndof: int) -> sp.csr_matrix:
    dofs = (mesh.conn[:, :, None] * ndof + np.arange(ndof)[None, None]).reshape(len(mesh.conn), -1)
    rows = np.repeat(dofs, dofs.shape[1], axis=1).ravel()
    cols = np.tile(dofs, (1, dofs.shape[1])).ravel()
    n = mesh.n_nodes * ndof
    return sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(n, n))


def thermal_matrices(mesh: Mesh, k: float, rho_cp: float, m: int):
    """Conduction K_m and capacity M (sparse)."""
    r, w = mesh.rg, mesh.wdet * mesh.rg
    N = mesh.N[None]
    Ke = np.einsum("eg,egi,egj->eij", w * k, mesh.dNdr, mesh.dNdr)
    Ke += np.einsum("eg,egi,egj->eij", w * k, mesh.dNdz, mesh.dNdz)
    if m:
        Ke += np.einsum(
            "eg,egi,egj->eij",
            w * k * m * m / r**2,
            np.broadcast_to(N, mesh.dNdr.shape),
            np.broadcast_to(N, mesh.dNdr.shape),
        )
    Me = np.einsum("eg,gi,gj->eij", w * rho_cp, mesh.N, mesh.N)
    return _assemble(mesh, Ke, 1), _assemble(mesh, Me, 1)


def boundary_matrix(mesh: Mesh, which: str, h_gp: np.ndarray, n_gp: int = 4) -> sp.csr_matrix:
    """int h Ni Nj r ds over a boundary; ``h_gp`` (n_edges, n_gp) or scalar."""
    ids, L, wt, _ = mesh.edges(which, n_gp)
    he = np.broadcast_to(np.asarray(h_gp, float), wt.shape) * wt
    Ke = np.einsum("eg,gi,gj->eij", he, L, L)
    rows = np.repeat(ids, 3, axis=1).ravel()
    cols = np.tile(ids, (1, 3)).ravel()
    n = mesh.n_nodes
    return sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(n, n))


def boundary_load(mesh: Mesh, which: str, q_gp: np.ndarray, n_gp: int = 4) -> np.ndarray:
    """int q Ni r ds over a boundary; ``q_gp`` (n_edges, n_gp)."""
    ids, L, wt, _ = mesh.edges(which, n_gp)
    fe = np.einsum("eg,gi->ei", np.asarray(q_gp, float) * wt, L)
    out = np.zeros(mesh.n_nodes)
    np.add.at(out, ids.ravel(), fe.ravel())
    return out


def at_edges(mesh: Mesh, which: str, values: np.ndarray, n_gp: int = 4) -> np.ndarray:
    """Interpolate a nodal field to the boundary Gauss points (n_edges, n_gp)."""
    ids, L, _, _ = mesh.edges(which, n_gp)
    return np.einsum("gi,ei->eg", L, np.asarray(values)[ids])


def at_gauss(mesh: Mesh, values: np.ndarray) -> np.ndarray:
    """Interpolate a nodal field to the volume Gauss points (E, 9)."""
    return np.einsum("gi,ei->eg", mesh.N, np.asarray(values)[mesh.conn])


# -- elasticity ---------------------------------------------------------------------------
def elastic_D(E: float, nu: float, m: int) -> np.ndarray:
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] = lam + 2 * mu
    D[3, 3] = D[4, 4] = D[5, 5] = mu
    return D if m else D[:4, :4]


def strain_B(mesh: Mesh, m: int) -> np.ndarray:
    """B (E, 9 gp, n_strain, 9 nodes * ndof); dof order per node (U, W[, V])."""
    E, G, nn = mesh.dNdr.shape
    ndof = 2 if m == 0 else 3
    ns = 4 if m == 0 else 6
    B = np.zeros((E, G, ns, nn, ndof))
    N = np.broadcast_to(mesh.N[None], (E, G, nn))
    inv_r = (1.0 / mesh.rg)[:, :, None]
    B[:, :, 0, :, 0] = mesh.dNdr
    B[:, :, 1, :, 1] = mesh.dNdz
    B[:, :, 2, :, 0] = N * inv_r
    B[:, :, 3, :, 0] = mesh.dNdz
    B[:, :, 3, :, 1] = mesh.dNdr
    if m:
        B[:, :, 2, :, 2] = m * N * inv_r
        B[:, :, 4, :, 0] = -m * N * inv_r
        B[:, :, 4, :, 2] = mesh.dNdr - N * inv_r
        B[:, :, 5, :, 1] = -m * N * inv_r
        B[:, :, 5, :, 2] = mesh.dNdz
    return B.reshape(E, G, ns, nn * ndof)


def elastic_system(mesh: Mesh, E: float, nu: float, m: int, eps_th_gp: list[np.ndarray]):
    """Stiffness K_m and thermal loads for each thermal-strain field (E, 9) given."""
    B = strain_B(mesh, m)
    D = elastic_D(E, nu, m)
    w = mesh.wdet * mesh.rg
    ndof = 2 if m == 0 else 3
    Ke = np.einsum("eg,egia,ij,egjb->eab", w, B, D, B, optimize=True)
    K = _assemble(mesh, Ke, ndof)
    loads = []
    unit = np.zeros(D.shape[0])
    unit[:3] = 1.0
    Du = D @ unit
    dofs = (mesh.conn[:, :, None] * ndof + np.arange(ndof)[None, None]).reshape(len(mesh.conn), -1)
    for eth in eps_th_gp:
        fe = np.einsum("eg,egia,i->ea", w * eth, B, Du, optimize=True)
        f = np.zeros(mesh.n_nodes * ndof)
        np.add.at(f, dofs.ravel(), fe.ravel())
        loads.append(f)
    return K, loads


def elastic_constraints(mesh: Mesh, m: int) -> sp.csr_matrix:
    """Map T from reduced to full dofs: axis regularity plus minimal (kinematic)
    rigid-body constraints that do not restrain thermal expansion."""
    ndof = 2 if m == 0 else 3
    n = mesh.n_nodes * ndof
    zero: set[int] = set()
    tie: dict[int, tuple[int, float]] = {}
    axis = mesh.axis()
    bc, rim = mesh.node(0, 0), mesh.node(mesh.nr - 1, 0)
    if m == 0:
        zero |= {a * 2 + 0 for a in axis}
        zero.add(bc * 2 + 1)  # vertical translation
    elif m == 1:
        zero |= {a * 3 + 1 for a in axis}
        for a in axis:
            tie[a * 3 + 2] = (a * 3 + 0, -1.0)  # V = -U on the axis
        zero.add(bc * 3 + 0)  # lateral translation
        zero.add(rim * 3 + 1)  # tilt
    else:
        zero |= {a * 3 + c for a in axis for c in range(3)}
    keep = [d for d in range(n) if d not in zero and d not in tie]
    col = {d: i for i, d in enumerate(keep)}
    rows, cols, vals = [], [], []
    for d in keep:
        rows.append(d)
        cols.append(col[d])
        vals.append(1.0)
    for d, (src, c) in tie.items():
        if src in col:
            rows.append(d)
            cols.append(col[src])
            vals.append(c)
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, len(keep)))


def thermal_axis_dofs(mesh: Mesh, m: int) -> np.ndarray:
    """Dofs fixed to zero for the temperature harmonic m (regularity on the axis)."""
    return mesh.axis() if m >= 1 else np.array([], int)
