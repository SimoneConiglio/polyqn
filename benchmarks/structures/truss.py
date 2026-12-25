r"""Family B: plane trusses on a regular grid of nodes, one area per bar (sizing: x >= xmin > 0).

Domain 2 x 1 with 2k x k cells; every pair of nodes at most ``reach`` cells apart in each direction is
joined when no other node lies between them. Dimensionless data: load 1, stress limit 1, E = 1000.

- B1  min weighted compliance (divided by its value at the uniform start), linear row: volume <= V.
- B1v min volume, one nonlinear row: weighted compliance <= that of the uniform design of volume V / 2.
- B2  min volume, stresses of every bar in every load case, displacements of the loaded nodes.
- B3  B2 plus Euler buckling of every bar: -sigma_i <= kappa x_i / l_i^2.

``sym=True`` (B2, B3) adds linear rows: mirror bars have equal areas.
"""

from __future__ import annotations

from math import gcd

import numpy as np
import scipy.sparse as sp

from .fe import LinearFE

E, V0 = 1000.0, 10.0
# Displacement limits for which both stresses and displacements are active at the optimum of B2 (n = 130).
# At 5e-3 no stress row of the cantilever was active and B2 was a convex problem in disguise.
# "wall", "propped": 0.9 times the largest displacement at the optimum of B2 without limit (IPOPT, n = 130), two digits.
UBAR = {"cantilever": 7.5e-3, "bridge": 2.2e-3, "wall": 2.4e-3, "propped": 1.8e-3}


def ground(k, reach, config):
    nx, ny = 2 * k + 1, k + 1
    h = 1.0 / k
    node = lambda i, j: i * ny + j
    mirror, axis = None, 1  # direction of the loads: vertical (1) unless stated
    I, J = [a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")]
    a, b = [], []
    for dx in range(0, reach + 1):
        for dy in range(-reach, reach + 1):
            if (dx == 0 and dy <= 0) or gcd(dx, abs(dy)) != 1:
                continue
            ok = (I + dx < nx) & (J + dy >= 0) & (J + dy < ny)
            a.append(node(I[ok], J[ok])), b.append(node(I[ok] + dx, J[ok] + dy))
    a, b = np.concatenate(a), np.concatenate(b)
    if config == "cantilever":  # clamped left side; vertical load at one right corner, then at the other
        fixed = [node(0, j) for j in range(ny)]
        loaded = [node(nx - 1, 0), node(nx - 1, ny - 1)]
        mirror = node(I, ny - 1 - J)
    elif config == "bridge":  # pinned lower corners; vertical load at 1/4, 1/2 and 3/4 of the lower side
        fixed = [node(0, 0), node(nx - 1, 0)]
        q = max(1, round(k / 2))
        loaded = [node(q, 0), node(k, 0), node(2 * k - q, 0)]
        mirror = node(nx - 1 - I, J)
    elif config == "wall":  # clamped lower side; horizontal load at the upper right corner, vertical one at the middle of the top
        fixed = [node(i, 0) for i in range(nx)]
        loaded, axis = [node(nx - 1, ny - 1), node(k, ny - 1)], np.array([0, 1])
    elif config == "propped":  # clamped left side, pinned lower right corner; vertical load at 1/2 and 3/4 of the upper side
        fixed = [node(0, j) for j in range(ny)] + [node(nx - 1, 0)]
        loaded = [node(k, ny - 1), node(2 * k - max(1, round(k / 2)), ny - 1)]
    else:
        raise ValueError(config)
    keep = ~(np.isin(a, fixed) & np.isin(b, fixed))
    a, b = a[keep], b[keep]
    return h * np.c_[I, J], a, b, np.array(fixed), np.array(loaded), axis, mirror, h


class Truss(LinearFE):
    def __init__(self, k=3, reach=2, config="cantilever", kind="B2", sym=False):
        X, a, b, fixed, loaded, axis, mirror, h = ground(k, reach, config)
        if sym and mirror is None:
            raise ValueError(f"{config}: the loads are not symmetric")
        self.kind, self.h = kind, h
        self.n = n = len(a)
        d = X[b] - X[a]
        self.len = np.hypot(*d.T)
        cs = d / self.len[:, None]
        num = np.full(2 * len(X), -1)
        fr = np.setdiff1d(np.arange(2 * len(X)), np.r_[2 * fixed, 2 * fixed + 1])
        num[fr] = np.arange(len(fr))
        loc = num[np.c_[2 * a, 2 * a + 1, 2 * b, 2 * b + 1]]
        self._dir = np.c_[-cs, cs]  # elongation = dir . u_e
        F = np.zeros((len(fr), len(loaded)))
        self.ld = num[2 * loaded + axis]  # loaded dofs
        F[self.ld, np.arange(len(loaded))] = -1.0
        self.L = F.shape[1]
        self.wt = np.full(self.L, 1.0 / self.L)
        self.kappa = 1.2 * h if kind == "B3" else 0.0
        self.ubar = UBAR[config]
        self.m = {"B1": 0, "B1v": 1}.get(kind, (3 if kind == "B3" else 2) * n * self.L + 2 * self.L**2)
        super().__init__()
        Ke = (E / self.len)[:, None, None] * self._dir[:, :, None] * self._dir[:, None, :]
        self._setup(loc, Ke, F)
        self.xmin = 0.02 * h
        self.lb, self.ub = np.full(n, self.xmin), np.full(n, np.inf)
        unif = np.full(n, V0 / self.len.sum())
        self.C0 = 1.0
        rng = np.random.default_rng(0)
        noise = np.exp(rng.uniform(-0.7, 0.7, n))
        if kind == "B1":
            self.C0 = self._compliance(unif)
            self.A_ub, self.b_ub = sp.csr_matrix(self.len[None, :] / V0), np.ones(1)
            r = unif * noise
            self.starts = {"uniform": unif, "infeasible": 2.0 * unif, "random": r * min(1.0, V0 / (self.len @ r))}
        elif kind == "B1v":
            self.C0 = 2.0 * self._compliance(unif)
            self.starts = {"uniform": unif, "infeasible": 0.25 * unif, "random": unif * noise}
        else:
            u1 = np.ones(n)  # uniform design on the edge of the feasible set (stresses scale as 1/x)
            self._state(u1)
            S = self._sig()
            t = max(np.abs(S).max(), np.abs(self.U[self.ld]).max() / self.ubar)
            if kind == "B3":
                t = max(t, np.sqrt(np.max(-S * self.len[:, None] ** 2) / self.kappa))
            t = max(t, self.xmin)
            self.starts = {"uniform": t * u1, "infeasible": 0.25 * t * u1, "random": t * noise}
        if sym:
            key = {(min(p, q), max(p, q)): i for i, (p, q) in enumerate(zip(a, b))}
            other = np.array([key[tuple(sorted((mirror[p], mirror[q])))] for p, q in zip(a, b)])
            i = np.flatnonzero(np.arange(n) < other)
            self.A_eq = sp.csr_matrix((np.r_[np.ones(len(i)), -np.ones(len(i))],
                                       (np.r_[np.arange(len(i)), np.arange(len(i))], np.r_[i, other[i]])),
                                      shape=(len(i), n))
            self.b_eq = np.zeros(len(i))
            r = self.starts["random"]
            self.starts["random"] = 0.5 * (r + r[other])
        self.meta = dict(family=kind, config=config, k=k, reach=reach, sym=sym, loads=self.L, dofs=self.nd,
                         convexity="convex" if kind in ("B1", "B1v") else "nonconvex",
                         linear_rows=(0 if self.A_ub is None else 1) + (0 if self.A_eq is None else self.A_eq.shape[0]))
        self.name = f"{kind}{'sym' if sym else ''}-{config}-n{n}"
        self.counters.clear()

    def _s(self, x):
        return x

    def _ds(self, x):
        return np.ones(self.n)

    def _sig(self, ue=None):
        return np.einsum("ea,eal->el", self._dir, self._ue if ue is None else ue) * (E / self.len)[:, None]

    def _compliance(self, x):
        self._state(x)
        return np.sum(self.F * self.U, axis=0) @ self.wt

    def _dcompliance(self, x):
        self._state(x)
        return -(self._sig() ** 2 @ self.wt) * self.len / E

    def _f(self, x):
        return self._compliance(x) / self.C0 if self.kind == "B1" else self.len @ x

    def _g(self, x):
        return self._dcompliance(x) / self.C0 if self.kind == "B1" else self.len.copy()

    def _c(self, x):
        if self.kind == "B1v":
            return np.atleast_1d(self._compliance(x) / self.C0 - 1.0)
        self._state(x)
        s, u = self._sig().T.ravel(), (self.U[self.ld] / self.ubar).T.ravel()
        out = [s - 1.0, -s - 1.0]
        if self.kind == "B3":
            out.append(-s - np.tile(self.kappa * x / self.len**2, self.L))
        return np.concatenate(out + [u - 1.0, -u - 1.0])

    def _jvp(self, x, V):
        if self.kind == "B1v":
            return (self._dcompliance(x) @ V)[None, :] / self.C0
        self._state(x)
        D = self._du(V)
        s = np.vstack([self._sig(self._elem(d)) for d in D])
        u = np.vstack([d[self.ld] for d in D]) / self.ubar
        out = [s, -s]
        if self.kind == "B3":
            out.append(-s - np.tile((self.kappa / self.len**2)[:, None] * V, (self.L, 1)))
        return np.vstack(out + [u, -u])

    def _vjp(self, x, W):
        if self.kind == "B1v":
            return self._dcompliance(x)[:, None] @ W / self.C0
        self._state(x)
        N, r = self.n * self.L, W.shape[1]
        ws = W[:N] - W[N:2 * N]
        p = 2 * N
        direct = 0.0
        if self.kind == "B3":
            wb = W[p:p + N]
            ws, p = ws - wb, p + N
            direct = -(self.kappa / self.len**2)[:, None] * wb.reshape(self.L, self.n, r).sum(axis=0)
        q = self.L**2
        wu = (W[p:p + q] - W[p + q:]) / self.ubar
        Q = []
        for j in range(self.L):
            R = self._BT().T @ ws[j * self.n:(j + 1) * self.n]
            np.add.at(R, self.ld, wu[j * self.L:(j + 1) * self.L])
            Q.append(R)
        return self._adj(Q) + direct

    def _BT(self):
        """sigma = BT u (n x nd)."""
        if not hasattr(self, "_bt"):
            keep = self.loc >= 0
            e = np.repeat(np.arange(self.n), 4).reshape(-1, 4)
            self._bt = sp.csr_matrix((((E / self.len)[:, None] * self._dir)[keep], (e[keep], self.loc[keep])),
                                     shape=(self.n, self.nd))
        return self._bt

    def row_types(self):
        if self.kind not in ("B2", "B3"):
            return super().row_types()
        N = self.n * self.L
        e = 3 * N if self.kind == "B3" else 2 * N
        return [("stress", 0, 2 * N)] + ([("Euler", 2 * N, e)] if e > 2 * N else []) + [("displacement", e, self.m)]

    # -- reference: convex conic programme
    def reference(self, solver="clarabel", tol=1e-9):
        """B1, B1v: the global optimum. B2, B3: a lower bound only: compatibility and buckling are dropped,
        which leaves |q| <= x, equilibrium and, for each load case, compliance <= ubar (convex: the
        displacement of the loaded node under its own unit load)."""
        n, L, nd = self.n, self.L, self.nd
        Be = self._BT().multiply((self.len / E)[:, None]).T.tocsc()  # equilibrium: Be q = F
        # variables z = (x, q_1..q_L, w_1..w_L), w x >= q^2, q the bar force; energy = sum w l / E
        # units: energies are multiplied by E to keep the data near 1
        nz = n * (1 + 2 * L)
        X = sp.identity(nz, format="csr")
        ix, iq, iw = X[:n], [X[n * (1 + j):n * (2 + j)] for j in range(L)], [X[n * (1 + L + j):n * (2 + L + j)] for j in range(L)]
        eq_A, eq_b = [Be @ iq[j] for j in range(L)], [self.F[:, j] for j in range(L)]
        in_A, in_b = [-ix], [-self.lb]
        c = np.zeros(nz)
        stress = self.kind in ("B2", "B3")
        cost = np.concatenate([np.zeros(n * (1 + L))] + [self.wt[j] * self.len for j in range(L)])
        if self.kind == "B1":
            c, unit = cost, 1.0 / (E * self.C0)
            in_A.append(sp.csr_matrix(self.len / V0) @ ix), in_b.append(np.ones(1))
        else:
            c[:n], unit = self.len, 1.0
        if self.kind == "B1v":
            in_A.append(sp.csr_matrix(cost[None, :])), in_b.append(np.array([E * self.C0]))
        if stress:
            for j in range(L):
                in_A += [iq[j] - ix, -iq[j] - ix, sp.csr_matrix(self.len[None, :]) @ iw[j]]
                in_b += [np.zeros(n), np.zeros(n), np.array([E * self.ubar])]
        if self.A_eq is not None:
            eq_A.append(self.A_eq @ ix), eq_b.append(self.b_eq)
        # cones (w + x, w - x, 2 q), interleaved
        soc = sp.vstack([sp.vstack([-(iw[j] + ix), -(iw[j] - ix), -2.0 * iq[j]]).tocsr()[
            np.arange(3 * n).reshape(3, n).T.ravel()] for j in range(L)])
        Aeq, Ain = sp.vstack(eq_A), sp.vstack(in_A)
        A = sp.vstack([Aeq, Ain, soc], format="csc")
        rhs = np.concatenate(eq_b + in_b + [np.zeros(3 * n * L)])
        if solver == "clarabel":
            import clarabel as cl

            st = cl.DefaultSettings()
            st.verbose, st.max_threads = False, 1
            st.tol_gap_abs = st.tol_gap_rel = st.tol_feas = tol
            cones = [cl.ZeroConeT(Aeq.shape[0]), cl.NonnegativeConeT(Ain.shape[0])] + [cl.SecondOrderConeT(3)] * (n * L)
            r = cl.DefaultSolver(sp.csc_matrix((nz, nz)), c, A, rhs, cones, st).solve()
            z, status, dual, prim = np.array(r.x), str(r.status), r.obj_val_dual, r.obj_val
        else:
            import scs

            r = scs.solve(dict(A=A, b=rhs, c=c), dict(z=Aeq.shape[0], l=Ain.shape[0], q=[3] * (n * L)),
                          verbose=False, eps_abs=tol, eps_rel=tol, max_iters=200000)
            z, status, dual, prim = r["x"], r["info"]["status"], r["info"]["dobj"], r["info"]["pobj"]
        out = dict(status=status, lower_bound=unit * dual, how=f"SOCP, {solver}", socp_value=unit * prim)
        if stress:
            return dict(out, kind="lower bound", value=None, x=None)
        # a feasible point of the original problem, evaluated with the finite-element model
        x = np.maximum(z[:n], self.lb)
        if self.kind == "B1":  # shrink the part above xmin
            y = x - self.lb
            x = self.lb + y * min(1.0, (V0 - self.len @ self.lb) / (self.len @ y))
        else:
            x = x * max(1.0, float(self._c(x)[0]) + 1.0)
        return dict(out, kind="global", x=x, value=float(self._f(x)))
