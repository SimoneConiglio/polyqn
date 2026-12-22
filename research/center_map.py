r"""Weighted-centre map: a generic remapping of the orthant onto a polytope.

For :math:`P = \{x : A x \le b\}` (bounded, non-empty), a reference point :math:`x_r` and
:math:`\delta > 0`, the map sends weights :math:`w \in \mathbb{R}^m_+` (one per constraint) to the unique
solution :math:`x(w)` of

.. math::

    \delta (x - x_r) + A^\top \lambda = 0,\qquad s = b - A x \ge 0,\ \lambda \ge 0,\qquad
    \lambda_i s_i = w_i \quad (i = 1..m),

i.e. the minimiser of :math:`\tfrac\delta2 \|x - x_r\|^2 - \sum_i w_i \log s_i` over :math:`P`
(the constraints with :math:`w_i = 0` hold as constraints). Properties (see the notes):

- exact: :math:`x(w) \in P` for every :math:`w \ge 0`, strictly inside when :math:`w > 0`;
- onto: every point of :math:`P` is some :math:`x(w)`, because the rows of :math:`A` positively span
  :math:`\mathbb{R}^n` when :math:`P` is bounded;
- face-aligned: :math:`s_i = 0` requires :math:`w_i = 0`, so active constraints become active bounds;
- generic and sparse: one Newton solve with :math:`K = \delta I + A^\top \Lambda S^{-1} A` per evaluation,
  one more solve with the same matrix for the gradient.

The optimisation problem :math:`\min_x f(x),\ x \in P` becomes :math:`\min_{w \ge 0} f(x(w))`: a
bound-constrained problem for any off-the-shelf solver (L-BFGS-B here).
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize as sp_minimize


class CenterMap:
    def __init__(self, A, b, x_ref, delta=None, eps=1e-12, tol=1e-12, max_newton=60):
        A = sp.csr_matrix(A, dtype=float)
        nrm = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())
        keep = nrm > 0
        if not np.all(b[~keep] >= 0):
            raise ValueError("infeasible zero row")
        D = sp.diags(1.0 / nrm[keep])
        self.A = (D @ A[keep]).tocsr()
        self.b = np.asarray(b, float)[keep] / nrm[keep]
        self.AT = self.A.T.tocsr()
        self.m, self.n = self.A.shape
        self.xr = np.asarray(x_ref, float).copy()
        self.delta = 1.0 if delta is None else float(delta)
        self.eps, self.tol, self.max_newton = eps, tol, max_newton
        self.x, self.lam = None, None
        self.newton_total = 0
        self._K = None

    # ---------------------------------------------------------------- forward map
    def _start(self):
        # a strictly interior start for the Newton iterations: the analytic-centre-like point
        # of a short damped Newton on the plain barrier, from x_ref pulled inside.
        from scipy.optimize import linprog

        res = linprog(np.r_[np.zeros(self.n), -1.0], A_ub=sp.hstack([self.A, np.ones((self.m, 1))]).tocsr(),
                      b_ub=self.b, bounds=[(None, None)] * self.n + [(None, 1.0)], method="highs")
        if res.status != 0 or res.x[-1] <= 0:
            raise ValueError("P has no interior point")
        xc = res.x[: self.n]
        return xc, np.ones(self.m) * 1e-2

    def analytic_centre(self, x):
        """Analytic centre (unit weights) by damped Newton on -sum log s from an interior x.

        The barrier is self-concordant, so the damped steps 1/(1 + decrement) converge from any
        interior point. Returns x_c and lambda = (1/m) / s(x_c), which satisfies A^T lambda = 0.
        """
        for _ in range(500):
            s = self.b - self.A @ x
            g = self.AT @ (1.0 / s)
            H = (self.AT @ sp.diags(1.0 / s**2) @ self.A).tocsc()
            dx = -spla.spsolve(H, g)
            dec = float(np.sqrt(max(-g @ dx, 0.0)))
            x = x + dx / (1.0 + dec) if dec > 0.25 else x + dx
            if dec < 1e-12:
                break
        s = self.b - self.A @ x
        return x, (1.0 / self.m) / s

    def _newton(self, x, lam, wt):
        s = self.b - self.A @ x
        lam = np.maximum(lam, 1e-300)
        scale = 1.0 + np.abs(wt).max()
        err = np.inf
        for it in range(self.max_newton):
            r1 = self.delta * (x - self.xr) + self.AT @ lam
            ls = lam * s
            err = max(np.abs(r1).max() / (1.0 + self.delta * np.abs(x).max()) / (1.0 + np.abs(lam).max()),
                      np.abs(ls - wt).max() / scale)
            if err < self.tol:
                return True, x, lam, s, err
            # each complementarity product moves at most tenfold towards its target per step
            r2 = ls - np.maximum(wt, 0.1 * ls)
            d = lam / s
            K = (self.delta * sp.eye(self.n) + self.AT @ sp.diags(d) @ self.A).tocsc()
            dx = spla.spsolve(K, -r1 + self.AT @ (r2 / s))
            if not np.all(np.isfinite(dx)):
                return False, x, lam, s, err
            ds = -(self.A @ dx)
            dlam = (-r2 - lam * ds) / s
            ap, ad = 1.0, 1.0
            neg = ds < 0
            if np.any(neg):
                ap = min(1.0, 0.995 * np.min(-s[neg] / ds[neg]))
            neg = dlam < 0
            if np.any(neg):
                ad = min(1.0, 0.995 * np.min(-lam[neg] / dlam[neg]))
            if self.delta > 0:
                ap = ad = min(ap, ad)
            x, s, lam = x + ap * dx, s + ap * ds, lam + ad * dlam
            self.newton_total += 1
        return err < 1e-8, x, lam, s, err

    def __call__(self, w):
        wt = np.asarray(w, float) + self.eps
        if self.x is None:
            self.x, self.lam = self._start()
        ok, x, lam, s, err = False, None, None, None, np.inf
        if np.all(self.b - self.A @ self.x > 0):
            ok, x, lam, s, err = self._newton(self.x.copy(), self.lam.copy(), wt)
        good = getattr(self, "_good", None)
        if not ok and good is not None:
            # continuation from the last converged weights, geometric in each weight
            for stages in (8, 32, 128):
                xg, lg, wg = good
                for t in np.linspace(0.0, 1.0, stages + 1)[1:]:
                    wk = wg ** (1.0 - t) * wt ** t
                    ok, xg, lg, s, err = self._newton(xg, lg, wk)
                    if not ok:
                        break
                if ok:
                    x, lam = xg, lg
                    break
        if not ok:
            raise RuntimeError(f"centre map: Newton did not converge (err {err:.2e})")
        self.x, self.lam, self.s = x, lam, s
        self._good = (x.copy(), lam.copy(), wt.copy())
        return x

    # ---------------------------------------------------------------- pull-back of a gradient
    def pullback(self, gx):
        """Gradient with respect to w at the last evaluated point: -S^{-1} A K^{-1} g_x."""
        d = self.lam / self.s
        K = (self.delta * sp.eye(self.n) + self.AT @ sp.diags(d) @ self.A).tocsc()
        return -(self.A @ spla.spsolve(K, gx)) / self.s

    def weights_of(self, x):
        """Weights w with x(w) = x for a strictly interior x (least-norm nonnegative multipliers)."""
        from scipy.optimize import nnls

        s = self.b - self.A @ x
        lam, _ = nnls(self.A.T.toarray(), self.delta * (self.xr - x))
        return lam * s


def as_polytope(prob):
    """A_ub, b_ub, bounds and equalities of a Problem -> (A, b, x_p, Z): x = x_p + Z y, A y <= b."""
    n = prob.n
    rows, rhs = [], []
    if prob.A_ub is not None:
        rows.append(sp.csr_matrix(prob.A_ub))
        rhs.append(np.asarray(prob.b_ub, float))
    I = sp.eye(n, format="csr")
    fin = np.isfinite(prob.ub)
    if fin.any():
        rows.append(I[fin])
        rhs.append(prob.ub[fin])
    fin = np.isfinite(prob.lb)
    if fin.any():
        rows.append(-I[fin])
        rhs.append(-prob.lb[fin])
    A = sp.vstack(rows).tocsr()
    b = np.concatenate(rhs)
    if prob.A_eq is not None and prob.A_eq.shape[0] > 0:
        Ae = np.asarray(sp.csr_matrix(prob.A_eq).toarray())
        xp = np.linalg.lstsq(Ae, prob.b_eq, rcond=None)[0]
        _, sv, Vt = np.linalg.svd(Ae)
        r = int((sv > 1e-12 * sv[0]).sum())
        Z = Vt[r:].T
        return sp.csr_matrix(A @ Z), b - A @ xp, xp, Z
    return A, b, np.zeros(n), None


def is_bounded(A):
    """P = {A x <= b} (non-empty) is bounded iff rank A = n and some lambda > 0 has A^T lambda = 0."""
    from scipy.optimize import linprog

    m, n = A.shape
    if m <= n:
        return False
    res = linprog(np.zeros(m), A_eq=sp.csr_matrix(A).T, b_eq=np.zeros(n), bounds=[(1.0, None)] * m, method="highs")
    return res.status == 0 and np.linalg.matrix_rank(sp.csr_matrix(A).toarray()) == n if n <= 2000 else res.status == 0


def solve(prob, delta=None, maxiter=3000, mu0=1e-3, free_ref=None, maxcor=10, wmax=None):
    """min f(x) over the polytope of ``prob`` with L-BFGS-B on the weights of the centre map.

    Equalities are removed by x = x_p + Z y. Without inequalities the problem is solved in y directly.
    If the polytope is unbounded, the reference point becomes a free variable too (``free_ref``).
    """
    A, b, xp, Z = as_polytope(prob) if _has_ineq(prob) else (None, None, *_eq_only(prob))
    lift = (lambda y: xp + Z @ y) if Z is not None else (lambda y: y)
    y0 = (np.linalg.lstsq(Z, prob.x0 - xp, rcond=None)[0] if Z is not None else prob.x0.copy())
    nf = [0]
    hist = []
    t = time.time()

    def fx(y):
        x = lift(y)
        f, g = prob.fg(x)
        nf[0] += 1
        hist.append(f)
        return f, (Z.T @ g if Z is not None else g)

    if A is None:  # equalities only: a free problem in y
        res = sp_minimize(fx, y0, jac=True, method="L-BFGS-B",
                          options={"maxiter": maxiter, "maxfun": maxiter, "ftol": 1e-14, "gtol": 1e-9, "maxcor": maxcor})
        x = lift(res.x)
        return dict(x=x, f=prob.fg(x)[0], nfev=nf[0], viol=prob.violation(x), time=time.time() - t, newton=0,
                    msg=res.message, hist=hist, free_ref=None)
    if free_ref is None:
        free_ref = not is_bounded(A)
    D = max(1.0, np.abs(y0).max())
    if delta is None:
        delta = 1.0 / D**2
    cm = CenterMap(A, b, y0, delta=delta)
    k = cm.n if free_ref else 0

    def F(z):
        if free_ref:
            cm.xr = z[: k]
        y = cm(z[k:])
        f, gy = fx(y)
        gw = cm.pullback(gy)
        if free_ref:
            # dx/dr = delta K^{-1}
            d = cm.lam / cm.s
            K = (cm.delta * sp.eye(cm.n) + cm.AT @ sp.diags(d) @ cm.A).tocsc()
            gr = cm.delta * spla.spsolve(K, gy)
            return f, np.r_[gr, gw]
        return f, gw

    w0 = np.full(cm.m, mu0 * delta * D**2)
    z0 = np.r_[y0, w0] if free_ref else w0
    bounds = [(None, None)] * k + [(0, wmax)] * cm.m
    res = sp_minimize(F, z0, jac=True, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": maxiter, "maxfun": maxiter, "ftol": 1e-14, "gtol": 1e-9, "maxcor": maxcor})
    if free_ref:
        cm.xr = res.x[:k]
    y = cm(res.x[k:])
    x = lift(y)
    return dict(x=x, f=prob.fg(x)[0], nfev=nf[0], viol=prob.violation(x), time=time.time() - t,
                newton=cm.newton_total, msg=res.message, hist=hist, free_ref=free_ref, w=res.x[k:])


def _has_ineq(prob):
    return (prob.A_ub is not None and prob.A_ub.shape[0] > 0) or np.isfinite(prob.lb).any() or np.isfinite(prob.ub).any()


def _eq_only(prob):
    if prob.A_eq is None:
        return np.zeros(prob.n), None
    Ae = np.asarray(sp.csr_matrix(prob.A_eq).toarray())
    xp = np.linalg.lstsq(Ae, prob.b_eq, rcond=None)[0]
    _, sv, Vt = np.linalg.svd(Ae)
    r = int((sv > 1e-12 * sv[0]).sum())
    return xp, Vt[r:].T


# ============================================================================================
# Weighted analytic centre: x(w) maximises sum_i w_i log s_i(x) over P, with w normalised to sum 1.
# ============================================================================================
class WACMap(CenterMap):
    r"""x(w): A^T lambda = 0, lambda_i s_i = w_i / sum(w) + eps. Homogeneous of degree 0 in w.

    Defined on the box [0, 1]^m (minus the origin); onto the interior of P up to the floor eps,
    and face-aligned: s_i -> 0 requires w_i -> 0. P must be bounded.
    """

    def __init__(self, A, b, eps=1e-13, **kw):
        super().__init__(A, b, np.zeros(sp.csr_matrix(A).shape[1]), delta=0.0, eps=eps, **kw)

    def __call__(self, w):
        w = np.asarray(w, float)
        self.sw = w.sum()
        return super().__call__(w / self.sw)

    def pullback(self, gx):
        d = self.lam / self.s
        K = (self.AT @ sp.diags(d) @ self.A).tocsc()
        gh = -(self.A @ spla.spsolve(K, gx)) / self.s
        wh = self.lam * self.s - self.eps
        return (gh - wh @ gh) / self.sw

    def weights_of(self, x):
        """Weights (max 1) of a strictly interior point: w = lambda o s with A^T lambda = 0, lambda >= 1."""
        from scipy.optimize import linprog

        s = self.b - self.A @ x
        res = linprog(s, A_eq=self.AT, b_eq=np.zeros(self.n), bounds=[(1.0, None)] * self.m, method="highs")
        w = res.x * s
        self._seed = (x.copy(), res.x / w.sum())
        return w / w.max()


def solve_wac(prob, maxiter=3000, maxcor=10, pull=1e-3, eps=1e-13):
    """min f over the (bounded) polytope of ``prob``: L-BFGS-B on the box [0,1]^m of the WAC weights."""
    A, b, xp, Z = as_polytope(prob)
    lift = (lambda y: xp + Z @ y) if Z is not None else (lambda y: y)
    y0 = (np.linalg.lstsq(Z, prob.x0 - xp, rcond=None)[0] if Z is not None else prob.x0.copy())
    cm = WACMap(A, b, eps=eps)
    yc, _ = cm._start()
    # start point: x0 projected/pulled strictly inside towards the Chebyshev centre
    s0 = cm.b - cm.A @ y0
    sc = cm.b - cm.A @ yc
    th = 0.0
    if np.any(s0 < pull * sc):
        th = np.max(np.where(s0 < pull * sc, (pull * sc - s0) / (sc - s0), 0.0))
    ys = y0 + min(th, 1.0) * (yc - y0)
    w0 = cm.weights_of(ys)
    cm.x, cm.lam = cm._seed  # exact solution at w0: the Newton iterations start converged
    nf, hist = [0], []
    t = time.time()

    def F(w):
        y = cm(w)
        x = lift(y)
        f, g = prob.fg(x)
        nf[0] += 1
        hist.append(f)
        return f, cm.pullback(Z.T @ g if Z is not None else g)

    res = sp_minimize(F, w0, jac=True, method="L-BFGS-B", bounds=[(0.0, 1.0)] * cm.m,
                      options={"maxiter": maxiter, "maxfun": maxiter, "ftol": 1e-14, "gtol": 1e-10, "maxcor": maxcor})
    x = lift(cm(res.x))
    return dict(x=x, f=prob.fg(x)[0], nfev=nf[0], viol=prob.violation(x), time=time.time() - t,
                newton=cm.newton_total, msg=res.message, hist=hist, w=res.x)
