r"""Linear and nonlinear constraints: an elastic SQP that keeps the linear constraints exact.

The problem is

.. math::

    \min_x f(x) \quad \text{s.t.} \quad \text{linear constraints},\quad
    c_I(x) \le 0,\quad c_E(x) = 0.

The linear constraints are treated as in :func:`polyqn.minimize`: every iterate satisfies them.
The nonlinear ones enter the quadratic subproblem through their linearisation, with an
:math:`\ell_1` (elastic) penalty so that the subproblem is never infeasible:

.. math::

    \min_d\ g^\top d + \tfrac12 d^\top B d
    + \mu \sum_{i \in I} [c_i + \nabla c_i^\top d]_+ + \mu \sum_{i \in E} |c_i + \nabla c_i^\top d|
    \quad \text{s.t. the linear constraints on } d.

Its dual is the dual of the linear case with the nonlinear multipliers in boxes
(:math:`0 \le w_i \le \mu` and :math:`-\mu \le w_i \le \mu`), solved by the same projected
quasi-Newton method. The cap :math:`\mu` is raised while a multiplier sits at it with its linearised row still
violated, unless a larger cap no longer reduces the linearised violation (inconsistent
linearisation). The step is accepted by a backtracking line search on the exact penalty
:math:`\phi(x) = f(x) + \sum_i \rho_i\, v_i(x)`, :math:`v_i = [c_i]_+` or :math:`|c_i|`, with
weights that follow the multipliers (Powell's rule
:math:`\rho_i \leftarrow \max(|w_i|, (\rho_i + |w_i|)/2)`, as in SLSQP) and a second-order
correction against the Maratos effect. :math:`B` approximates the Hessian of the
Lagrangian (compact L-BFGS with Powell damping).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import numpy as np
import scipy.sparse as sp
from scipy.optimize import OptimizeResult

from polyqn._dual import solve_dual
from polyqn._lbfgs import CompactLBFGS

STATUS_MESSAGES_NL = {
    0: "Converged: KKT point (model decrement and constraint violation below the tolerances).",
    1: "Maximum number of function evaluations reached.",
    2: "Line search failed at round-off level.",
    3: "The linear constraints are infeasible (or the projection of the starting point failed).",
    4: "Maximum number of iterations reached.",
    5: "Stopped by the callback.",
    6: "Converged to an infeasible stationary point of the constraint violation.",
}


class NonlinearRows:
    """Stack nonlinear constraints given as :class:`scipy.optimize.NonlinearConstraint`-like objects.

    Each constraint has ``fun``, ``jac`` (a callable returning a dense or sparse Jacobian),
    ``lb`` and ``ub``. Each finite ``ub`` gives a row ``c - ub <= 0``, each finite ``lb`` a row
    ``lb - c <= 0``, and ``lb == ub`` gives an equality row ``c - ub = 0``.
    """

    def __init__(self, constraints: Sequence, x0: np.ndarray) -> None:
        self.items = []
        is_eq = []
        for con in constraints:
            if not callable(getattr(con, "jac", None)):
                raise ValueError("Each nonlinear constraint needs a callable jac.")
            c0 = np.atleast_1d(np.asarray(con.fun(x0), dtype=float))
            k = c0.size
            lb = np.broadcast_to(np.asarray(con.lb, dtype=float), k)
            ub = np.broadcast_to(np.asarray(con.ub, dtype=float), k)
            eq = np.isfinite(lb) & np.isfinite(ub) & (lb == ub)
            iu = np.flatnonzero(np.isfinite(ub))
            il = np.flatnonzero(np.isfinite(lb) & ~eq)
            self.items.append((con, iu, il, ub[iu], lb[il]))
            is_eq += [bool(e) for e in eq[iu]] + [False] * len(il)
        self.is_eq = np.array(is_eq, dtype=bool)
        self.m = len(self.is_eq)

    def values(self, x: np.ndarray) -> np.ndarray:
        out = []
        for con, iu, il, u, l in self.items:
            c = np.atleast_1d(np.asarray(con.fun(x), dtype=float))
            out += [c[iu] - u, l - c[il]]
        return np.concatenate(out) if out else np.zeros(0)

    def jacobian(self, x: np.ndarray) -> sp.csr_matrix:
        blocks = []
        n = len(x)
        for con, iu, il, _, _ in self.items:
            J = con.jac(x)
            J = sp.csr_matrix(J, dtype=float) if sp.issparse(J) else sp.csr_matrix(np.atleast_2d(np.asarray(J, float)))
            if J.shape[1] != n:
                J = J.reshape((-1, n)).tocsr()
            blocks += [J[iu], -J[il]]
        return sp.vstack(blocks, format="csr") if blocks else sp.csr_matrix((0, n))

    def viol(self, c: np.ndarray) -> np.ndarray:
        """The violation of each row."""
        return np.where(self.is_eq, np.abs(c), np.maximum(c, 0.0))

    def l1(self, c: np.ndarray) -> float:
        """The :math:`\\ell_1` violation."""
        return float(np.sum(np.abs(c[self.is_eq])) + np.sum(np.maximum(c[~self.is_eq], 0.0)))

    def linf(self, c: np.ndarray) -> float:
        """The maximum violation."""
        return float(max(np.max(np.abs(c[self.is_eq]), initial=0.0), np.max(c[~self.is_eq], initial=0.0), 0.0))


def minimize_nl(
    fun: Callable,
    grad: Callable,
    x0: np.ndarray,
    cons,
    nonlinear: Sequence,
    *,
    memory: int = 10,
    tol: float = 1e-12,
    feas_tol: float = 1e-10,
    cons_tol: float = 1e-8,
    max_eval: int = 1000,
    max_iter: int | None = None,
    initial_step: float = 1.0,
    dual_memory: int = 5,
    dual_rtol: float = 1e-2,
    penalty: float | None = None,
    callback: Callable | None = None,
    project=None,
) -> OptimizeResult:
    """Elastic SQP for linear and nonlinear constraints (see the module documentation).

    ``fun(x)`` returns ``f``; ``grad(x)`` returns its gradient. Values ``f`` and ``c`` are requested at
    every trial point; gradients and Jacobians only at accepted points. ``cons`` is a
    :class:`polyqn._solver.LinearConstraints`; ``project`` is :func:`polyqn._solver.project`.
    """
    t0 = time.time()
    n = len(x0)
    max_iter = max_iter or max_eval
    C, CT, rhs, n_ineq = cons.C, cons.CT, cons.rhs, cons.n_ineq
    m_lin = C.shape[0]
    C_in = C[:n_ineq]
    eq_proj = cons.equality_projector()

    x, viol = project(cons, x0, tol=feas_tol)
    x = cons.polish(x, 0.1 * feas_tol)
    if cons.violation(x) > max(1e-6, 100 * feas_tol):
        return OptimizeResult(x=x, fun=np.nan, status=3, message=STATUS_MESSAGES_NL[3], success=False,
                              nfev=0, njev=0, nit=0, maxcv=cons.violation(x), history=[])

    rows = NonlinearRows(nonlinear, x)
    m_nl = rows.m
    nfev = njev = 0

    def values(xx):
        nonlocal nfev
        nfev += 1
        return float(fun(xx)), rows.values(xx)

    def derivatives(xx):
        nonlocal njev
        njev += 1
        return np.asarray(grad(xx), dtype=float).ravel(), rows.jacobian(xx)

    f, c = values(x)
    g, J = derivatives(x)
    history = [(nfev, f, max(cons.violation(x), rows.linf(c)), time.time() - t0)]

    lin_lo = np.full(m_lin, -np.inf)
    lin_lo[:n_ineq] = 0.0
    lin_hi = np.full(m_lin, np.inf)
    nl_lo_unit = np.where(rows.is_eq, -1.0, 0.0)

    row_norms = np.sqrt(np.asarray(J.multiply(J).sum(axis=1)).ravel()) if m_nl else np.zeros(0)
    gnorm = np.linalg.norm(g)
    if penalty is None:
        ref = np.median(row_norms[row_norms > 0]) if np.any(row_norms > 0) else 1.0
        mu = max(1.0, 10.0 * gnorm / ref)
    else:
        mu = float(penalty)
    Bk = CompactLBFGS(n, memory, gamma=max(gnorm / initial_step, 1e-12) if gnorm > 0 else 1.0)
    z = np.zeros(m_lin + m_nl)
    status, dec, decrel = 4, np.nan, None
    nit = 0

    def solve_qp(g_, J_, s_nl, mu_, z0, pg_tol, h0, U, K):
        Cf = sp.vstack([C, J_], format="csr") if m_lin else J_
        CTf = Cf.T.tocsr()
        s = np.concatenate([rhs - C @ x, s_nl])
        lo = np.concatenate([lin_lo, mu_ * nl_lo_unit])
        hi = np.concatenate([lin_hi, np.full(m_nl, mu_)])
        res = solve_dual(g_, Cf, CTf, s, 0, h0, U, K, z0, pg_tol, memory=dual_memory, lo=lo, hi=hi)
        d = res.d
        if eq_proj is not None:
            d = eq_proj(d, s[n_ineq:m_lin])
        return res.z, d

    def ratio(d):
        if n_ineq == 0:
            return 1.0
        s_in = np.maximum(rhs[:n_ineq] - C_in @ x, 0.0)
        Cd = C_in @ d
        bad = Cd > s_in + feas_tol
        return 1.0 if not bad.any() else min(1.0, float(np.min((s_in[bad] + feas_tol) / Cd[bad])))

    rho = None  # merit weights, one per nonlinear row (Powell's rule)
    vvec = rows.viol(c)
    while nit < max_iter:
        nit += 1
        h0, U, K = Bk.inverse_factors()
        pg_tol = feas_tol if decrel is None else max(feas_tol, dual_rtol * min(1.0, decrel))
        prev = None  # the solution before the last increase of mu
        for _ in range(12):  # penalty steering and dual accuracy
            z, d = solve_qp(g, J, -c, mu, z, pg_tol, h0, U, K)
            amax = ratio(d)
            w = z[m_lin:]
            aw = np.abs(w)
            rho_k = aw.copy() if rho is None else np.maximum(aw, 0.5 * (rho + aw))
            c_lin = c + J @ d
            vlin_vec = rows.viol(c_lin)
            v_lin = float(np.sum(vlin_vec))
            Bd = Bk.B_mul(d)
            model_dec = -(g @ d) - 0.5 * d @ Bd
            gain = float(rho_k @ (vvec - vlin_vec))  # weighted reduction of the linearised violation
            slope = float(g @ d) - gain  # upper bound of the directional derivative of the merit
            dec = model_dec + gain
            inexact = amax < 0.9 or slope >= 0.0 or dec < 0.0
            if inexact and pg_tol > feas_tol * 1.0001:
                pg_tol = max(feas_tol, 1e-3 * pg_tol)
                continue
            if max(-slope, dec) <= tol * (1.0 + abs(f)) and pg_tol > feas_tol * 1.0001:
                pg_tol = feas_tol  # confirm convergence with an accurate dual solution
                continue
            if prev is not None and v_lin > 0.9 * prev[6]:
                # a larger cap no longer reduces the linearised violation: the linearisation is
                # inconsistent, keep the previous cap and its solution
                mu, z, d, amax, w, c_lin, v_lin, slope, dec, rho_k, vlin_vec = prev
                break
            # a multiplier at its cap with its linearised row still violated: the cap is too small
            elastic = m_nl and np.any((aw >= mu * (1 - 1e-6)) & (vlin_vec > 1e-3 * cons_tol))
            if elastic:
                prev = (mu, z, d, amax, w, c_lin, v_lin, slope, dec, rho_k, vlin_vec)
                mu *= 10.0
                continue
            break
        rho = rho_k
        v = float(np.sum(vvec))
        maxcv = rows.linf(c)
        small = max(-slope, dec) <= tol * (1.0 + abs(f)) or np.linalg.norm(d) <= 1e-14 * (1 + np.linalg.norm(x))
        if small and (maxcv <= cons_tol or v_lin >= 0.5 * v):
            status = 0 if maxcv <= cons_tol else 6
            break
        if slope >= 0.0 or amax < 1e-12:
            status = 2 if maxcv <= cons_tol else 6
            break

        def merit(fx, cx):
            if not (np.isfinite(fx) and np.all(np.isfinite(cx))):
                return np.inf
            return fx + float(rho @ rows.viol(cx))

        phi = merit(f, c)
        alpha = amax
        accepted = False
        tried_soc = False
        while nfev < max_eval:
            xn = cons.polish(x + alpha * d, 0.1 * feas_tol)
            fn, cn = values(xn)
            phin = merit(fn, cn)
            if phin <= phi + 1e-4 * alpha * slope + 1e-15 * abs(phi):
                accepted = True
                break
            if not tried_soc and alpha == amax and amax == 1.0 and m_nl and nfev < max_eval:
                tried_soc = True  # second-order correction: shift the linearisation by c(x+d) - c - J d
                _, d2 = solve_qp(g, J, -(cn - J @ d), mu, z, pg_tol, h0, U, K)
                if ratio(d2) >= 1.0 - 1e-12:
                    xs = cons.polish(x + d2, 0.1 * feas_tol)
                    fs, cs = values(xs)
                    phis = merit(fs, cs)
                    if phis <= phi + 1e-4 * slope + 1e-15 * abs(phi):
                        xn, fn, cn, accepted = xs, fs, cs, True
                        break
            if alpha < 1e-10:
                break
            if np.isfinite(phin):
                q = -slope * alpha / (2.0 * (phin - phi - slope * alpha))
                alpha *= max(0.1, min(0.5, q))
            else:
                alpha *= 0.1
        if not accepted:
            status = 1 if nfev >= max_eval else 2
            break
        gn, Jn = derivatives(xn)
        w = z[m_lin:]
        y = (gn - g) + (Jn.T @ w - J.T @ w if m_nl else 0.0)
        Bk.update(xn - x, y)
        x, f, c, g, J = xn, fn, cn, gn, Jn
        vvec = rows.viol(c)
        decrel = max(dec, 0.0) / (1.0 + abs(f))
        history.append((nfev, f, max(cons.violation(x), rows.linf(c)), time.time() - t0))
        if callback is not None and callback(x.copy(), f):
            status = 5
            break
        if nfev >= max_eval:
            status = 1
            break
    mult = cons.split_multipliers(z[:m_lin])
    mult["nonlinear"] = z[m_lin:]
    return OptimizeResult(
        x=x, fun=f, jac=g, nfev=nfev, njev=njev, nit=nit, status=status, message=STATUS_MESSAGES_NL[status],
        success=status == 0, maxcv=max(cons.violation(x), rows.linf(c)), decrement=dec, penalty=mu,
        multipliers=mult, history=history,
    )
