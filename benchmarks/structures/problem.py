r"""Common interface of the structural sizing problems.

    min f(x)   s.t.  c_i(x) <= 0 (= 0 where is_eq),  A_ub x <= b_ub,  A_eq x = b_eq,  lb <= x <= ub.

Linear constraints are kept apart from the nonlinear ones ``c``. The nonlinear Jacobian is available
through the products ``jvp(x, v) = J v`` and ``vjp(x, w) = J^T w`` (``v``, ``w``: a vector or a matrix of
columns), and as a matrix with ``jac(x)`` when it fits in memory. Everything accepts complex ``x``, so
that derivatives can be checked by complex steps.

``counters`` counts the work the way a finite-element user pays for it: factorisations, right-hand
sides, and calls of each function. Values at the last point are cached: f, c and their derivatives at
one point cost one factorisation.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import scipy.sparse as sp

JAC_LIMIT = 2e9  # bytes: a larger dense Jacobian is refused (MemoryError)


class StructProblem:
    name = ""
    n = 0
    m = 0  # nonlinear rows
    A_ub = b_ub = A_eq = b_eq = None
    jac_is_sparse = False

    def __init__(self):
        self.counters = Counter()
        self.starts = {}  # name -> x; "uniform" is the default start
        self.meta = {}
        self.is_eq = np.zeros(self.m, bool)

    # -- to implement: _f, _g, and if m > 0: _c, _jvp, _vjp (matrices of columns)
    @property
    def x0(self):
        return self.starts["uniform"].copy()

    def f(self, x):
        self.counters["f"] += 1
        v = self._f(np.asarray(x))
        return v if np.iscomplexobj(v) else float(v)

    def grad(self, x):
        self.counters["grad"] += 1
        return self._g(np.asarray(x))

    def fg(self, x):
        return self.f(x), self.grad(x)

    def c(self, x):
        self.counters["c"] += 1
        return self._c(np.asarray(x)) if self.m else np.zeros(0)

    def jvp(self, x, v):
        v = np.asarray(v)
        V = v.reshape(self.n, -1)
        self.counters["jvp"] += V.shape[1]
        out = self._jvp(np.asarray(x), V) if self.m else np.zeros((0, V.shape[1]))
        return out.ravel() if v.ndim == 1 else out

    def vjp(self, x, w):
        w = np.asarray(w)
        W = w.reshape(self.m, -1) if self.m else np.zeros((0, 1 if w.ndim == 1 else w.shape[1]))
        self.counters["vjp"] += W.shape[1]
        out = self._vjp(np.asarray(x), W) if self.m else np.zeros((self.n, W.shape[1]))
        return out.ravel() if w.ndim == 1 else out

    def jac(self, x):
        """The nonlinear Jacobian (m x n): forward mode if n <= m, adjoint mode otherwise."""
        if 8.0 * self.m * self.n > JAC_LIMIT:
            raise MemoryError(f"dense Jacobian of {self.name}: {8e-9 * self.m * self.n:.1f} GB")
        self.counters["jac"] += 1
        k, out = min(self.n, self.m), np.empty((self.m, self.n))
        fwd = self.n <= self.m
        for i in range(0, k, 256):
            j = np.arange(i, min(i + 256, k))
            E = np.zeros((k, len(j)))
            E[j, j - i] = 1.0
            if fwd:
                out[:, j] = self._jvp(np.asarray(x), E)
            else:
                out[j] = self._vjp(np.asarray(x), E).T
        return out

    # -- for the solvers that aggregate the rows
    def row_types(self):
        """The nonlinear rows by type: [(name, start, stop)]."""
        return [("all", 0, self.m)]

    # -- measures, common to all solvers
    def violation(self, x):
        """Largest violation. Nonlinear rows are dimensionless by construction; a linear row or a bound
        is divided by max(1, |rhs|, sum_j |a_ij x_j|)."""
        x = np.asarray(x, float)
        v = [0.0]
        if self.m:
            c = self.c(x)
            v += [np.max(np.where(self.is_eq, np.abs(c), c))]
        for A, b, eq in ((self.A_ub, self.b_ub, False), (self.A_eq, self.b_eq, True)):
            if A is not None and A.shape[0]:
                r = A @ x - b
                v += [np.max((np.abs(r) if eq else r) / np.maximum(np.maximum(1.0, np.abs(b)), abs(A) @ np.abs(x)))]
        for r, b in ((self.lb - x, self.lb), (x - self.ub, self.ub)):
            v += [np.max(r / np.maximum(1.0, np.where(np.isfinite(b), np.abs(b), 0.0)))]
        return float(np.nan_to_num(max(v), nan=np.inf))

    def linear_rows(self):
        """All linear rows as (A, lo, hi)."""
        A, lo, hi = [sp.csr_matrix((0, self.n))], [np.zeros(0)], [np.zeros(0)]
        if self.A_ub is not None:
            A.append(sp.csr_matrix(self.A_ub)), lo.append(np.full(self.A_ub.shape[0], -np.inf)), hi.append(self.b_ub)
        if self.A_eq is not None:
            A.append(sp.csr_matrix(self.A_eq)), lo.append(self.b_eq), hi.append(self.b_eq)
        return sp.vstack(A, format="csr"), np.concatenate(lo), np.concatenate(hi)


class HiddenLinear(StructProblem):
    """The same problem with its linear rows moved among the nonlinear ones: same feasible set, same
    optimum. The difference between both forms is what a solver gains from knowing linear rows."""

    def __init__(self, p: StructProblem):
        self.p = p
        A, lo, hi = p.linear_rows()
        s = 1.0 / np.asarray(abs(A).max(axis=1).todense()).ravel()
        self._A, self._b = sp.diags(s) @ A, s * hi
        self.n, self.m = p.n, p.m + A.shape[0]
        super().__init__()
        self.is_eq = np.r_[p.is_eq, lo == hi]
        self.counters = p.counters
        self.lb, self.ub, self.starts = p.lb, p.ub, p.starts
        self.meta = dict(p.meta, linear="hidden")
        self.name = p.name + "-hidden"
        self.jac_is_sparse = p.jac_is_sparse or p.m == 0

    def _f(self, x):
        return self.p._f(x)

    def _g(self, x):
        return self.p._g(x)

    def _c(self, x):
        return np.r_[self.p._c(x) if self.p.m else np.zeros(0), self._A @ x - self._b]

    def _jvp(self, x, V):
        lin = self._A @ V
        return np.vstack([self.p._jvp(x, V), lin]) if self.p.m else lin

    def _vjp(self, x, W):
        lin = self._A.T @ W[self.p.m:]
        return self.p._vjp(x, W[:self.p.m]) + lin if self.p.m else lin

    def jac(self, x):
        if not self.p.m:
            return self._A.tocsr()
        J = self.p.jac(x)
        return sp.vstack([J, self._A], format="csr") if sp.issparse(J) else np.vstack([J, self._A.toarray()])


def kkt_residual(p: StructProblem, x, reach=0.1):
    """Optimality of ``x`` with the best multipliers, whatever the solver reported: the largest entry of the
    stationarity ||g + J^T y + ...|| / ||g||_inf and of the complementarity (slack times multiplier), for the
    multipliers y >= 0 that minimise the sum of squares of both. There is no active-set threshold: a row far
    from its limit is penalised by its slack. Slacks are relative (c itself for the nonlinear rows, divided
    by the size of the row or of the bound otherwise) and rows with a slack above ``reach`` are left out.
    Dense: for n up to a few hundred."""
    from scipy.optimize import nnls

    x = np.asarray(x, float)
    g = p.grad(x)
    rows, slack = [], []

    def add(R, s, eq):
        k = np.flatnonzero(eq | (s <= reach))
        R = R[k].toarray() if sp.issparse(R) else np.asarray(R)[k]
        rows.append(R), slack.append(np.where(eq[k], 0.0, np.maximum(s[k], 0.0)))
        if eq[k].any():  # free multiplier: both signs
            rows.append(-R[eq[k]]), slack.append(np.zeros(eq[k].sum()))

    no = np.zeros(p.n, bool)
    if p.m:
        add(p.jac(x), -p.c(x), p.is_eq)
    A, lo, hi = p.linear_rows()
    if A.shape[0]:
        add(A, (hi - A @ x) / np.maximum(np.abs(hi), abs(A) @ np.abs(x)), lo == hi)
    I = sp.identity(p.n, format="csr")
    size = lambda b: np.where(np.isfinite(b) & (b != 0), np.abs(b), 1.0)
    add(-I, (x - p.lb) / size(p.lb), no)
    add(I, (p.ub - x) / size(p.ub), no)
    M, s, gs = np.vstack(rows).T, np.concatenate(slack), np.max(np.abs(g))
    if not M.shape[1]:
        return 1.0
    M = M / np.maximum(np.linalg.norm(M, axis=0), 1e-300)
    z = nnls(np.vstack([M, np.diag(s)]), np.r_[-g / gs, np.zeros(len(s))], maxiter=50 * len(s) + 100)[0]
    return float(max(np.max(np.abs(M @ z + g / gs)), np.max(s * z)))
