"""Linear static FEM of a printed part from its STL: fTetWild tets, quadratic (P2) elements, isotropic PETG.

Used by cad/fem.py (the parts' supports and loads). Units mm, N, MPa.
Peak stresses: the solution's stress averaged over a ball of radius R_AVG (0.25 mm: about one 0.4 mm print bead),
so a sharp corner gives a value that does not grow without limit with the mesh. The raw maximum is reported too.
Contact zones (within `skip` of a loaded or held face) are left out: their stress is an artefact of how the load is put on.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg, splu
from scipy.spatial import cKDTree

E_PETG, NU_PETG = 2000.0, 0.38
R_AVG = 0.25


def read_surface(path):
    import pyvista as pv
    s = pv.read(str(path)).clean().triangulate()
    return np.asarray(s.points, float), np.asarray(s.faces).reshape(-1, 4)[:, 1:]


def tet_mesh(P, F, h, spots=(), eps=0.02, threads=2):
    """h: far element edge; spots: [((x, y, z), radius, h_fine)], graded to h over 4 h beyond the radius."""
    import pytetwild
    kw = {}
    lo, hi = P.min(0), P.max(0)
    diag = float(np.linalg.norm(hi - lo))
    if spots:
        import pyvista as pv
        step = max(0.6, diag / 60)
        n = [max(2, int(np.ceil((b - a + 2) / step)) + 1) for a, b in zip(lo, hi)]
        g = pv.ImageData(dimensions=n, spacing=[(b - a + 2) / (k - 1) for a, b, k in zip(lo, hi, n)], origin=lo - 1)
        t = g.to_tetrahedra(5)
        X = np.asarray(t.points, float)
        v = np.full(len(X), float(h))
        for c, r, hf in spots:
            d = np.linalg.norm(X - np.asarray(c, float), axis=1)
            v = np.minimum(v, hf + (h - hf) * np.clip((d - r) / (4 * h), 0, 1))
        kw = dict(bg_vertices=X, bg_tets=np.asarray(t.cells).reshape(-1, 5)[:, 1:].astype(np.int32), bg_values=v)
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:                         # fTetWild leaves __tracked_surface.stl in the current folder
        os.chdir(tmp)
        try:
            X, T = pytetwild.tetrahedralize(P, F.astype(np.int32), edge_length_abs=h, epsilon=eps / diag, num_threads=threads, quiet=True, **kw)
        finally:
            os.chdir(cwd)
    X, T = np.asarray(X, float), np.asarray(T, np.int64)
    d = np.einsum("ij,ij->i", np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]), X[T[:, 3]] - X[T[:, 0]])
    T[d < 0] = T[d < 0][:, [0, 2, 1, 3]]
    T = T[np.abs(d) > 1e-9]
    used, inv = np.unique(T, return_inverse=True)
    return X[used], inv.reshape(T.shape)


class Model:
    def __init__(self, X, T, E=E_PETG, nu=NU_PETG):
        from skfem import Basis, BilinearForm, ElementTetP2, ElementVector, MeshTet
        from skfem.helpers import ddot, sym_grad, trace
        self.m = MeshTet(X.T, T.T)
        self.b = Basis(self.m, ElementVector(ElementTetP2()), intorder=2)
        mu, lam = E / 2 / (1 + nu), E * nu / (1 + nu) / (1 - 2 * nu)
        self.mu, self.lam = mu, lam

        @BilinearForm
        def a(u, v, _):
            e, f = sym_grad(u), sym_grad(v)
            return 2 * mu * ddot(e, f) + lam * trace(e) * trace(f)
        self.K = a.assemble(self.b).tocsr()
        self.fac = self.m.boundary_facets()
        p = self.m.p.T
        f = self.m.facets[:, self.fac].T
        self.fc = p[f].mean(1)
        n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
        self.fa = np.linalg.norm(n, axis=1) / 2
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
        el = self.m.f2t[0, self.fac]
        out = np.einsum("ij,ij->i", n, self.fc - p[self.m.t[:, el].T].mean(1))
        self.fn = n * np.sign(out)[:, None]
        self.dl = self.b.doflocs.T
        self.vol = np.abs(np.linalg.det((p[self.m.t[1:].T] - p[self.m.t[0]][:, None]))) / 6
        self.cen = p[self.m.t.T].mean(1)

    def pick(self, sel):
        """sel(x, y, z, n) -> mask over the boundary triangles (centres, outward normals)."""
        k = np.where(sel(*self.fc.T, self.fn))[0]
        if len(k) == 0:
            raise ValueError("nothing selected")
        return k

    def solve(self, hold, loads, skip=0.6):
        """hold: [(sel, axes 'xyz' subset)] or [(sel, axes, displacement(x) -> (n, 3))]; loads: [(sel, ('force', F))
        | (sel, ('torque', T, (cx, cy)))]: spread evenly over the picked faces (torque about a z line)."""
        from skfem import FacetBasis, ElementTetP2, ElementVector, LinearForm
        rhs = np.zeros(self.b.N)
        zone = []
        got = np.zeros(3)
        for sel, ld in loads:
            k = self.pick(sel)
            fb = FacetBasis(self.m, ElementVector(ElementTetP2()), facets=self.fac[k], intorder=3)
            A = self.fa[k].sum()
            if ld[0] == "force":
                F = np.asarray(ld[1], float) / A
                rhs += LinearForm(lambda v, w: F[0] * v[0] + F[1] * v[1] + F[2] * v[2]).assemble(fb)
                got += np.asarray(ld[1], float)
            else:
                cx, cy = ld[2]
                r2 = float((((self.fc[k][:, 0] - cx) ** 2 + (self.fc[k][:, 1] - cy) ** 2) * self.fa[k]).sum())
                c = ld[1] / r2
                rhs += LinearForm(lambda v, w: c * (-(w.x[1] - cy) * v[0] + (w.x[0] - cx) * v[1])).assemble(fb)
            zone.append(self.fc[k])
        u = np.zeros(self.b.N)
        fixed = np.zeros(self.b.N, bool)
        for h in hold:
            k = self.pick(h[0])
            d = self.b.get_dofs(self.fac[k]).flatten()
            comp = self._comp(d)
            for ax, nm in enumerate("xyz"):
                if nm in h[1]:
                    q = d[comp == ax]
                    fixed[q] = True
                    if len(h) > 2:
                        u[q] = h[2](self.dl[q])[:, ax]
            zone.append(self.fc[k])
        I = ~fixed
        r = (rhs - self.K @ u)[I]
        Kii = self.K[I][:, I]
        x, info = cg(Kii, r, rtol=1e-6, maxiter=1500, M=self._precond(Kii, I))
        if info:                                                       # a sliver spoiled the coarse solve: plain Jacobi
            d = 1 / Kii.diagonal()
            x, info = cg(Kii, r, rtol=1e-6, maxiter=20000, M=LinearOperator(Kii.shape, matvec=lambda v: d * v))
        if info:
            raise RuntimeError(f"cg did not converge ({info})")
        u[I] = x
        return self._stress(u, np.vstack(zone), skip)

    def _precond(self, Kii, I):
        """Two levels: Jacobi on the P2 unknowns + a direct solve on the linear (P1) ones."""
        key = I.tobytes()
        if getattr(self, "_pc", (None,))[0] == key:
            return self._pc[1]
        nv, ne = self.m.p.shape[1], self.m.edges.shape[1]
        rows, cols, vals = [], [], []
        for ax in range(3):
            rows += [self.b.nodal_dofs[ax], self.b.edge_dofs[ax], self.b.edge_dofs[ax]]
            cols += [3 * np.arange(nv) + ax, 3 * self.m.edges[0] + ax, 3 * self.m.edges[1] + ax]
            vals += [np.ones(nv), np.full(ne, 0.5), np.full(ne, 0.5)]
        P = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(self.b.N, 3 * nv))
        fixed_v = np.zeros(3 * nv, bool)
        for ax in range(3):
            fixed_v[3 * np.arange(nv) + ax] = ~I[self.b.nodal_dofs[ax]]
        P = P[I][:, ~fixed_v]
        lu = splu((P.T @ Kii @ P).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        d = 1 / Kii.diagonal()
        M = LinearOperator(Kii.shape, matvec=lambda v: d * v + P @ lu.solve(P.T @ v))
        self._pc = (key, M)
        return M

    def _comp(self, d):
        if not hasattr(self, "_c"):
            c = np.full(self.b.N, -1)
            for ax in range(3):
                for a in (self.b.nodal_dofs, self.b.edge_dofs):
                    c[a[ax]] = ax
            self._c = c
        return self._c[d]

    def _stress(self, u, zone, skip):
        g = self.b.interpolate(u).grad                                     # (3, 3, elements, quadrature points)
        e = 0.5 * (g + g.transpose(1, 0, 2, 3))
        s = 2 * self.mu * e
        tr = self.lam * np.trace(e)
        for i in range(3):
            s[i, i] += tr
        sq = s.transpose(2, 3, 0, 1)                                       # per element, per quadrature point
        w = np.repeat(self.vol[:, None] / sq.shape[1], sq.shape[1], 1).ravel()
        X = self.b.global_coordinates().value.transpose(1, 2, 0).reshape(-1, 3)
        sq = sq.reshape(-1, 3, 3)
        near = cKDTree(zone).query(X, distance_upper_bound=skip)[0] < skip
        keep = np.where(~near)[0]
        vm = _vm(sq)
        s1 = np.linalg.eigvalsh(sq)[:, 2]
        cand = keep[np.argsort(-np.maximum(vm, s1)[keep])[:4000]]          # average round the worst points only
        cand = np.unique(np.r_[cand, keep[np.argsort(-s1[keep])[:2000]], keep[np.argsort(-sq[keep, 2, 2])[:2000]],
                               keep[np.argsort(-sq[keep, 1, 1])[:2000]]])
        T = cKDTree(X)
        nb = T.query_ball_point(X[cand], R_AVG)
        S = np.array([np.average(sq[n], axis=0, weights=w[n]) for n in nb])
        U = np.linalg.norm(u[self.b.nodal_dofs], axis=0)
        return dict(X=X, s=sq, vm=vm, cand=X[cand], S=S, vm_avg=_vm(S), s1_avg=np.linalg.eigvalsh(S)[:, 2],
                    raw_vm=float(vm[keep].max()), umax=float(U.max()), u=u, w=w, near=near)


def _vm(s):
    d = s - np.trace(s, axis1=-2, axis2=-1)[..., None, None] / 3 * np.eye(3)
    return np.sqrt(1.5 * np.einsum("...ij,...ij->...", d, d))


def summary(r, build=None):
    """Worst averaged von Mises and tension, and the tension across the printed layers (build: the axis they are stacked on)."""
    i, j = int(np.argmax(r["vm_avg"])), int(np.argmax(r["s1_avg"]))
    out = dict(vm=round(float(r["vm_avg"][i]), 2), at=[round(float(v), 1) for v in r["cand"][i]],
               s1=round(float(r["s1_avg"][j]), 2), raw_vm=round(r["raw_vm"], 2), u_mm=round(r["umax"], 4))
    if build is not None:
        n = np.asarray(build, float)
        sn = np.einsum("i,kij,j->k", n, r["S"], n)
        k = int(np.argmax(sn))
        out.update(layer=round(float(sn[k]), 2), layer_at=[round(float(v), 1) for v in r["cand"][k]])
    return out
