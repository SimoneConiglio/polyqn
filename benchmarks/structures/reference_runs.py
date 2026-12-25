"""Reference solutions of B2, B3, C, Cs and D at n = 1000, by IPOPT with means that no compared solver has.

- B2, B3, C, Cs: the displacements are variables too and equilibrium is a set of equality rows (SAND form). It has the
  same feasible designs and the same optimum, with sparse derivatives. Exact Hessian, all rows. Only the design x is
  kept from the result: its displacements are recomputed by the finite-element model;
- D: the original form, with the exact Hessian of the Lagrangian. Only the rows that came within ``REACH`` of their
  limit are given to IPOPT; all are checked at the point returned, those violated or close are added and IPOPT
  starts again from there, until none is violated;
- the budget is per start and separate from that of the compared solvers.

A run counts as converged if, for the ORIGINAL problem with ALL its rows, the violation is at most 1e-6 and the KKT
residual at most 1e-4. First-order conditions only: nothing proves a global optimum, nor even a local one.
From benchmarks/: python -m structures.reference_runs FAMILY SPLIT SECONDS start... -> results/ref_<family>_<split>_M.json
Starts: those of the instance, and "MMA-KS", "ALGENCAN", "HomeoQN", "HomeoQN-step", "IPOPT-LBFGS": the final points
recorded in results/mf_<family>_M.json, hq_<family>_<split>_M.json and ip_<family>_<split>_M.json."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from .problem import kkt_residual  # noqa: E402
from .registry import load  # noqa: E402

OUT = Path(__file__).parent / "results"
REACH, VIOL, KKT = 0.3, 1e-6, 1e-4


def hessian(p, x, w, of=1.0):
    """Hessian of of * f + w^T c for the box (dense n x n), by complex steps of the gradient."""
    H = np.empty((p.n, p.n))
    W, z = np.asarray(w)[:, None], x.astype(complex)
    for i in range(p.n):
        z[i] += 1e-30j
        H[i] = (p._vjp(z, W)[:, 0] + of * p._g(z)).imag / 1e-30
        z[i] = x[i]
    return 0.5 * (H + H.T)


def two_sided(p):
    """The linear rows (A, lo, hi), the opposite rows a x <= b, -a x <= b' of Cs merged in one with two bounds."""
    A, lo, hi = p.linear_rows()
    h = A.shape[0] // 2
    if h and A.shape[0] == 2 * h and abs(A[:h] + A[h:]).max() == 0 and np.all(np.isinf(lo)):
        return A[:h], -hi[h:], hi[:h]
    return A, lo, hi


class Sand:
    """The finite-element problem in z = (x, u_1 / us, ..., u_L / us), for IPOPT. Rows: equilibrium of each load,
    divided by the largest load; then the bars (stress as a two-sided row, Euler) or the elements (von Mises); then the
    linear rows of the problem."""

    def __init__(self, p, x0):
        self.p, n, L, nd = p, p.n, p.L, p.nd
        p._state(x0)
        self.us, self.fs = np.abs(p.U).max(), np.abs(p.F).max()
        self.truss = p.meta["family"] not in ("C", "Cs")
        self.z0 = np.r_[x0, p.U.T.ravel() / self.us]
        big = np.full(nd * L, np.inf)
        lo, up = -big, big.copy()
        k = p._keep.reshape(n, -1)
        e, a = np.nonzero(k)
        self.e, self.a, d = e, a, p.loc[e, a]
        eb, ab, bb = np.nonzero(k[:, :, None] & k[:, None, :])
        self.eb, self.ab, self.bb = eb, ab, bb
        off = [n + j * nd for j in range(L)]
        jr = [np.r_[j * nd + d, j * nd + p.loc[eb, ab]] for j in range(L)]
        jc = [np.r_[e, off[j] + p.loc[eb, bb]] for j in range(L)]
        M = L * nd
        if self.truss:
            for j in range(L):
                lo[j * nd + p.ld], up[j * nd + p.ld] = -p.ubar / self.us, p.ubar / self.us
            self.T = p._BT().tocoo()
            for b in range(2 if p.kind == "B3" else 1):
                for j in range(L):
                    jr.append(M + self.T.row), jc.append(off[j] + self.T.col)
                    M += n
                    if b:
                        jr.append(M - n + np.arange(n)), jc.append(np.arange(n))
            cl = np.r_[np.full(n * L, -1.0), np.full(M - (nd + n) * L, -np.inf)]
            cu = np.r_[np.ones(n * L), np.zeros(M - (nd + n) * L)]
        else:
            jr += [M + np.arange(n), M + e]
            jc += [np.arange(n), n + d]
            M += n
            cl, cu = np.full(n, -np.inf), np.zeros(n)
        A, llo, lhi = two_sided(p)
        self.A = A.tocoo()
        jr.append(M + self.A.row), jc.append(self.A.col)
        cl, cu = np.r_[cl, llo], np.r_[cu, lhi]
        self.jr, self.jc = np.concatenate(jr), np.concatenate(jc)
        self.lb, self.ub = np.r_[p.lb, lo], np.r_[p.ub, up]
        self.cl, self.cu = np.r_[np.zeros(nd * L), cl], np.r_[np.zeros(nd * L), cu]
        # Hessian, lower triangle: (x, x) diagonal, (u, x) and, for the plate, (u, u)
        hr, hc = [np.arange(n)], [np.arange(n)]
        for j in range(L):
            hr.append(off[j] + d), hc.append(e)
        if not self.truss:
            r, c = n + p.loc[eb, ab], n + p.loc[eb, bb]
            self.low = r >= c
            hr.append(r[self.low]), hc.append(c[self.low])
        self.hr, self.hc = np.concatenate(hr), np.concatenate(hc)

    def _split(self, z):
        p = self.p
        return z[:p.n], p._elem(z[p.n:].reshape(p.L, p.nd).T * self.us)

    def objective(self, z):
        return float(self.p._f(z[:self.p.n]))

    def gradient(self, z):
        return np.r_[self.p._g(z[:self.p.n]), np.zeros(len(z) - self.p.n)]

    def _vm(self, ue):
        from .plate import SLIM, VM

        s = ue[:, :, 0] @ self.p.S.T / SLIM
        return s, np.sqrt(np.einsum("ei,ij,ej->e", s, VM, s) + 1e-12)

    def constraints(self, z):
        p = self.p
        x, ue = self._split(z)
        q = np.einsum("eab,ebl->eal", p.Ke, ue) * p._s(x)[:, None, None]
        out = []
        for j in range(p.L):
            r = np.zeros(p.nd + 1, q.dtype)
            np.add.at(r, p._pad, q[:, :, j])
            out.append((r[:-1] - p.F[:, j]) / self.fs)
        if self.truss:
            s = p._sig(ue)
            out.append(s.T.ravel())
            if p.kind == "B3":
                out.append((-s - (p.kappa * x / p.len**2)[:, None]).T.ravel())
        else:
            out.append(x * self._vm(ue)[1] - 1.0)
        out.append(self.A @ x)
        return np.concatenate(out)

    def jacobianstructure(self):
        return self.jr, self.jc

    def _dv(self, ue):
        from .plate import SLIM, VM

        s, v = self._vm(ue)
        return s @ VM, v, (s @ VM / v[:, None]) @ (self.p.S / SLIM)

    def jacobian(self, z):
        p, us = self.p, self.us
        x, ue = self._split(z)
        q = np.einsum("eab,ebl->eal", p.Ke, ue) * p._ds(x)[:, None, None]
        K = p.Ke[self.eb, self.ab, self.bb] * p._s(x)[self.eb] * us / self.fs
        out = []
        for j in range(p.L):
            out += [q[self.e, self.a, j] / self.fs, K]
        if self.truss:
            out += [self.T.data * us] * p.L
            if p.kind == "B3":
                out += [-self.T.data * us, -p.kappa / p.len**2] * p.L
        else:
            _, v, dv = self._dv(ue)
            out += [v, (x[:, None] * dv)[self.e, self.a] * us]
        return np.concatenate(out + [self.A.data])

    def hessianstructure(self):
        return self.hr, self.hc

    def hessian(self, z, y, of):
        p, us = self.p, self.us
        x, ue = self._split(z)
        N = p.nd * p.L
        lam = p._elem(y[:N].reshape(p.L, p.nd).T / self.fs)
        Kl = np.einsum("eab,ebl->eal", p.Ke, lam)
        xu = Kl * p._ds(x)[:, None, None]
        if self.truss:
            return np.r_[np.zeros(p.n), np.concatenate([xu[self.e, self.a, j] for j in range(p.L)]) * us]
        from .plate import SLIM, VM

        w = y[N:N + p.n]
        r, v, dv = self._dv(ue)
        C = ((w * x) / v)[:, None, None] * (VM - np.einsum("ei,ej->eij", r, r) / v[:, None, None] ** 2)
        S = p.S / SLIM
        uu = np.einsum("ia,eij,jb->eab", S, C, S, optimize=True)[self.eb, self.ab, self.bb][self.low] * us * us
        return np.r_[6 * x * np.sum(Kl * ue, axis=(1, 2)), (xu[:, :, 0] + w[:, None] * dv)[self.e, self.a] * us, uu]


def sand(p, x0, seconds, tol=1e-8, near=False):
    """``near``: stay close to x0 (small first barrier, start not pushed away from the bounds), to polish a point already good."""
    import cyipopt

    t0, q, its = time.perf_counter(), Sand(p, np.clip(x0, p.lb, p.ub)), [0]

    def intermediate(*a):
        its[0] = a[1]
        return time.perf_counter() - t0 < seconds

    q.intermediate = intermediate
    pb = cyipopt.Problem(n=len(q.z0), m=len(q.cl), problem_obj=q, lb=q.lb, ub=q.ub, cl=q.cl, cu=q.cu)
    for k, v in dict(tol=tol, max_iter=3000, print_level=0, sb="yes", mu_strategy="adaptive",
                     constr_viol_tol=1e-9, bound_relax_factor=1e-11).items():
        pb.add_option(k, v)
    if near:
        for k, v in dict(mu_strategy="monotone", mu_init=1e-8, bound_push=1e-8, bound_frac=1e-8, slack_bound_push=1e-8, slack_bound_frac=1e-8).items():
            pb.add_option(k, v)
    if p.meta["family"] == "Cs":
        pb.add_option("mumps_pivot_order", 4)  # PORD: the automatic choice is ten times slower with the slope rows
    z, info = pb.solve(q.z0)
    x, msg = np.clip(z[:p.n], p.lb, p.ub), info["status_msg"]
    return x, dict(f=p.f(x), viol=p.violation(x), iterations=its, rows=[p.m],
                   message=msg.decode() if isinstance(msg, bytes) else msg, time=time.perf_counter() - t0)


def ipopt_rows(p, x0, rows, end, tol):
    """IPOPT on the nonlinear rows ``rows`` only, exact Hessian. -> x, iterations, message."""
    import cyipopt

    il, jl = np.tril_indices(p.n)
    its = [0]

    class Obj:
        objective = staticmethod(p.f)
        gradient = staticmethod(p.grad)

        def constraints(self, x):
            return p.c(x)[rows]

        def jacobian(self, x):
            if len(rows) < p.n:
                E = np.zeros((p.m, len(rows)))
                E[rows, np.arange(len(rows))] = 1.0
                return p.vjp(x, E).T.ravel()
            return p.jvp(x, np.eye(p.n))[rows].ravel()

        def hessianstructure(self):
            return il, jl

        def hessian(self, x, y, of):
            w = np.zeros(p.m)
            w[rows] = y
            return hessian(p, x, w, of)[il, jl]

        def intermediate(self, *a):
            its[0] = a[1]
            return time.perf_counter() < end

    pb = cyipopt.Problem(n=p.n, m=len(rows), problem_obj=Obj(), lb=p.lb, ub=p.ub,
                         cl=np.full(len(rows), -np.inf), cu=np.zeros(len(rows)))
    for k, v in dict(tol=tol, max_iter=3000, print_level=0, sb="yes", mu_strategy="adaptive").items():
        pb.add_option(k, v)
    x, info = pb.solve(x0)
    msg = info["status_msg"]
    return np.clip(x, p.lb, p.ub), its[0], msg.decode() if isinstance(msg, bytes) else msg


def solve(p, x0, seconds, tol=1e-7):
    t0 = time.perf_counter()
    x, its, sizes, msg = np.clip(x0, p.lb, p.ub), [], [], ""
    rows = np.flatnonzero(p.c(x) > -REACH - max(0.0, p.c(x).max()))
    for _ in range(30):
        x, k, msg = ipopt_rows(p, x, rows, t0 + seconds, tol)
        its.append(k), sizes.append(len(rows))
        c = p.c(x)
        if c.max() <= VIOL or time.perf_counter() - t0 > seconds:
            break
        new = np.union1d(rows, np.flatnonzero(c > -REACH))
        if len(new) == len(rows):
            break
        rows = new
    t = time.perf_counter() - t0
    return x, dict(f=p.f(x), viol=p.violation(x), iterations=its, rows=sizes, message=msg, time=t)


def main():
    fam, split, seconds, names = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4:]
    path = OUT / f"ref_{fam}_{split}_M.json"
    for name in names:
        p = load(fam, "M", split)
        if name in p.starts:
            x0 = p.starts[name]
        else:
            src = (f"hq_{fam}_{split}_M.json" if name.startswith("HomeoQN") else
                   f"ip_{fam}_{split}_M.json" if name == "IPOPT-LBFGS" else f"mf_{fam}_M.json")
            x0 = next(np.array(q["x"]) for q in json.loads((OUT / src).read_text())
                      if q["split"] == split and q["solver"] == name)
        x, r = (solve if fam == "D" else sand)(p, x0, seconds)
        t = time.perf_counter()
        r["kkt"] = kkt_residual(p, x) if r["viol"] <= VIOL else None
        r["kkt_time"] = time.perf_counter() - t
        r = dict(instance=p.name, family=fam, split=split, size="M", solver="IPOPT, " + ("exact Hessian" if fam == "D" else "SAND"), start=name, seconds=seconds,
                 converged=bool(r["viol"] <= VIOL and r["kkt"] <= KKT), **r, x=[float(f"{v:.12g}") for v in x])
        old = json.loads(path.read_text()) if path.exists() else []
        path.write_text(json.dumps([q for q in old if q["start"] != name] + [r], indent=1))
        print(" ".join(f"{k}={v}" for k, v in r.items() if k not in ("x", "family", "split", "size", "solver", "seconds")), flush=True)


if __name__ == "__main__":
    main()
