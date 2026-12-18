"""Feasible limited-memory quasi-Newton method for linearly constrained problems."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr, splu
from scipy.optimize import OptimizeResult

from polyqn._dual import solve_dual
from polyqn._lbfgs import CompactLBFGS

STATUS_MESSAGES = {
    0: "Converged: the model decrement is below the tolerance.",
    1: "Maximum number of function evaluations reached.",
    2: "Line search failed at round-off level.",
    3: "The feasible set is empty (or the projection of the starting point failed).",
    4: "Maximum number of iterations reached.",
    5: "Stopped by the callback.",
}


@dataclass
class LinearConstraints:
    """Linear constraints in the form ``A_ub x <= b_ub``, ``A_eq x = b_eq``, ``lb <= x <= ub``.

    Bounds with infinite values are ignored. All rows are stored in one sparse matrix
    ``C``: inequality rows first (general inequalities, then upper bounds, then lower bounds),
    then equality rows.
    """

    n: int
    A_ub: object = None
    b_ub: object = None
    A_eq: object = None
    b_eq: object = None
    bounds: object = None
    C: sp.csr_matrix = field(init=False)
    CT: sp.csr_matrix = field(init=False)
    rhs: np.ndarray = field(init=False)
    n_ineq: int = field(init=False)
    _blocks: dict = field(init=False)

    def __post_init__(self) -> None:
        n = self.n
        rows, rhs, blocks = [], [], {}
        start = 0

        def add(name, M, r):
            nonlocal start
            if M is None or M.shape[0] == 0:
                blocks[name] = (start, start, None)
                return
            rows.append(sp.csr_matrix(M, dtype=float))
            rhs.append(np.asarray(r, dtype=float).ravel())
            blocks[name] = (start, start + M.shape[0], None)
            start += M.shape[0]

        if self.A_ub is not None:
            A = sp.csr_matrix(self.A_ub, dtype=float)
            if A.shape[1] != n:
                raise ValueError("A_ub must have n columns.")
            add("ub", A, self.b_ub)
        else:
            add("ub", None, None)
        lb, ub = self._split_bounds(self.bounds, n)
        iu = np.flatnonzero(np.isfinite(ub))
        il = np.flatnonzero(np.isfinite(lb))
        add("upper", sp.csr_matrix((np.ones(len(iu)), (np.arange(len(iu)), iu)), shape=(len(iu), n)), ub[iu])
        add("lower", sp.csr_matrix((-np.ones(len(il)), (np.arange(len(il)), il)), shape=(len(il), n)), -lb[il])
        self.n_ineq = start
        if self.A_eq is not None:
            A = sp.csr_matrix(self.A_eq, dtype=float)
            if A.shape[1] != n:
                raise ValueError("A_eq must have n columns.")
            add("eq", A, self.b_eq)
        else:
            add("eq", None, None)
        self._iu, self._il = iu, il
        self.lb, self.ub = lb, ub
        self.C = sp.vstack(rows, format="csr") if rows else sp.csr_matrix((0, n))
        self.CT = self.C.T.tocsr()
        self.rhs = np.concatenate(rhs) if rhs else np.zeros(0)
        self._blocks = blocks

    @staticmethod
    def _split_bounds(bounds, n):
        lb = np.full(n, -np.inf)
        ub = np.full(n, np.inf)
        if bounds is None:
            return lb, ub
        if hasattr(bounds, "lb") and hasattr(bounds, "ub"):  # scipy.optimize.Bounds
            lb[:] = np.broadcast_to(bounds.lb, n)
            ub[:] = np.broadcast_to(bounds.ub, n)
            return lb, ub
        bounds = list(bounds)
        if len(bounds) != n:
            raise ValueError("bounds must have one (lower, upper) pair per variable.")
        for i, (lo, hi) in enumerate(bounds):
            lb[i] = -np.inf if lo is None else lo
            ub[i] = np.inf if hi is None else hi
        return lb, ub

    def equality_projector(self):
        """Return ``P(d, r)``: the closest ``d'`` to ``d`` with ``A_eq d' = r``, or ``None`` without equalities.

        It uses a sparse LU factorisation of :math:`A_{eq} A_{eq}^\top` (slightly regularised
        for redundant equalities), computed once.
        """
        if self.C.shape[0] == self.n_ineq:
            return None
        Ae = self.C[self.n_ineq :]
        rows = np.arange(Ae.shape[0])
        if Ae.shape[0] * Ae.shape[1] <= 4_000_000:  # drop redundant equalities (pivoted QR of A_eq^T)
            from scipy.linalg import qr

            _, R, piv = qr(Ae.toarray().T, mode="economic", pivoting=True)
            diag = np.abs(np.diag(R))
            rank = int(np.sum(diag > 1e-10 * max(diag.max(initial=0.0), 1e-300)))
            rows = np.sort(piv[:rank])
        Ae = Ae[rows]
        self._eq_rows = rows
        G = (Ae @ Ae.T).tocsc()
        G = G + 1e-14 * max(abs(G).max(), 1.0) * sp.identity(G.shape[0], format="csc")
        lu = splu(G)
        AeT = Ae.T.tocsr()

        def proj(d, r):
            r = r[rows]
            for _ in range(3):  # with iterative refinement
                d = d - AeT @ lu.solve(Ae @ d - r)
            return d

        return proj

    def polish(self, x: np.ndarray, tol: float) -> np.ndarray:
        """Clip ``x`` to the bounds and restore the equalities on the variables strictly inside them.

        Clipping is exact for the bounds but moves the equality residuals by up to
        ``|A_eq| * |clip|``. A minimum-norm correction on the free variables removes it.
        """
        x = np.clip(x, self.lb, self.ub)
        if self.C.shape[0] == self.n_ineq:
            return x
        if not hasattr(self, "_eq_rows"):
            self.equality_projector()
        Ae = self.C[self.n_ineq :][self._eq_rows]
        be = self.rhs[self.n_ineq :][self._eq_rows]
        for _ in range(3):
            r = be - Ae @ x
            if np.max(np.abs(r), initial=0.0) <= tol:
                break
            margin = np.minimum(x - self.lb, self.ub - x)
            free = margin > 1e3 * np.max(np.abs(r))
            AF = Ae[:, free]
            dx = lsqr(AF, r, atol=1e-15, btol=1e-15, iter_lim=10 * AF.shape[0] + 100)[0]  # minimum norm
            x = x.copy()
            x[free] += dx
            x = np.clip(x, self.lb, self.ub)
        return x

    def violation(self, x: np.ndarray) -> float:
        """Return the maximum constraint violation at ``x`` (0 if feasible)."""
        if self.C.shape[0] == 0:
            return 0.0
        r = self.C @ x - self.rhs
        v_in = np.max(r[: self.n_ineq], initial=0.0)
        v_eq = np.max(np.abs(r[self.n_ineq :]), initial=0.0)
        return float(max(v_in, v_eq, 0.0))

    def split_multipliers(self, z: np.ndarray) -> dict[str, np.ndarray]:
        """Split the multipliers by constraint block."""
        out = {}
        for name, (a, b, _) in self._blocks.items():
            out[name] = z[a:b] if len(z) else np.zeros(0)
        lower = np.zeros(self.n)
        upper = np.zeros(self.n)
        if len(z):
            upper[self._iu] = out.pop("upper")
            lower[self._il] = out.pop("lower")
        else:
            out.pop("upper"), out.pop("lower")
        out["upper"] = upper
        out["lower"] = lower
        return out


def project(constraints: LinearConstraints, x0: np.ndarray, tol: float = 1e-10, max_iter: int = 100000):
    """Euclidean projection of ``x0`` onto the feasible polytope.

    It is the subproblem with :math:`g = 0` and :math:`B = I`, solved through the same dual.

    Returns:
        The projection and the remaining constraint violation.
    """
    x0 = np.asarray(x0, dtype=float)
    C = constraints
    if C.violation(x0) <= tol:
        return x0.copy(), C.violation(x0)
    s = C.rhs - C.C @ x0
    res = solve_dual(
        np.zeros_like(x0), C.C, C.CT, s, C.n_ineq, 1.0, np.zeros((len(x0), 0)), np.zeros((0, 0)),
        np.zeros(len(s)), pg_tol=0.1 * tol, max_iter=max_iter,
    )
    d = res.d
    proj = C.equality_projector()
    if proj is not None:
        d = proj(d, C.rhs[C.n_ineq :] - C.C[C.n_ineq :] @ x0)
    x = x0 + d
    return x, C.violation(x)


def minimize(
    fun: Callable,
    x0,
    jac: Callable | bool | None = None,
    *,
    A_ub=None,
    b_ub=None,
    A_eq=None,
    b_eq=None,
    bounds=None,
    constraints=(),
    memory: int = 10,
    tol: float = 1e-12,
    feas_tol: float = 1e-10,
    max_eval: int = 1000,
    max_iter: int | None = None,
    initial_step: float = 1.0,
    dual_memory: int = 5,
    dual_rtol: float = 1e-2,
    cons_tol: float = 1e-8,
    penalty: float | None = None,
    subproblem: str = "auto",
    warm_start=None,
    callback: Callable | None = None,
) -> OptimizeResult:
    r"""Minimise a smooth function subject to linear constraints, with feasible iterates.

    The problem is

    .. math::

        \min_x f(x) \quad \text{s.t.} \quad A_{ub} x \le b_{ub},\quad A_{eq} x = b_{eq},\quad l \le x \le u.

    Each iteration minimises the quadratic model
    :math:`g^\top d + \tfrac12 d^\top B d` over the feasible set, where :math:`B` is a
    limited-memory BFGS matrix built from pairs :math:`(\Delta x, \Delta \nabla f)`.
    The model is minimised through its dual (see :func:`polyqn._dual.solve_dual`),
    which needs only sparse products with the constraint matrix. A backtracking
    line search follows along the segment :math:`[x, x + d]`, which lies in the feasible set
    because the set is convex.

    If ``x0`` is infeasible, it is first projected onto the feasible set.

    Args:
        fun: The objective. If ``jac is True``, it returns ``(f, grad)``.
        x0: The starting point.
        jac: The gradient, or ``True`` if ``fun`` returns it.
        A_ub: The matrix of the inequality constraints (dense or sparse).
        b_ub: The right-hand side of the inequality constraints.
        A_eq: The matrix of the equality constraints (dense or sparse).
        b_eq: The right-hand side of the equality constraints.
        bounds: The bounds, as a sequence of ``(lower, upper)`` pairs (``None`` for no bound) or a
            :class:`scipy.optimize.Bounds`.
        constraints: Nonlinear constraints, as :class:`scipy.optimize.NonlinearConstraint` objects
            (``lb <= fun(x) <= ub``) with a callable ``jac`` returning a dense or sparse Jacobian.
            With nonlinear constraints the method becomes an elastic SQP
            (see :mod:`polyqn._sqp`): the linear constraints still hold at every iterate, the
            nonlinear ones at convergence.
        memory: The number of BFGS pairs.
        tol: The tolerance on the model decrement :math:`-g^\top d` relative to :math:`1 + |f|`.
        feas_tol: The tolerated constraint violation.
        max_eval: The maximum number of evaluations of ``(f, grad)``.
        max_iter: The maximum number of iterations (default: ``max_eval``).
        initial_step: The length of the first step along the projected gradient direction.
        dual_memory: The number of quasi-Newton pairs in the dual solver.
        dual_rtol: The relative accuracy of the dual solve far from the solution.
        cons_tol: The tolerated violation of the nonlinear constraints at convergence.
        penalty: The initial weight of the exact penalty (default: from the gradients at ``x0``).
        callback: Called as ``callback(x, f)`` after each iteration; returning ``True`` stops.
        subproblem: The metric of the SQP subproblem: ``"auto"``, ``"lbfgs"`` or ``"diagonal"``
            (nonlinear constraints only; see :func:`polyqn._sqp.minimize_nl`).
        warm_start: The result of a previous run on the same variables and constraint rows, whose
            quasi-Newton pairs, penalty and multipliers are reused (nonlinear constraints only).

    Returns:
        A :class:`scipy.optimize.OptimizeResult` with ``x``, ``fun``, ``jac``, ``nfev``, ``nit``,
        ``status``, ``message``, ``success``, ``maxcv`` (the maximum constraint violation),
        ``decrement``, ``multipliers`` (a dict by constraint block) and ``history``
        (a list of ``(nfev, f, maxcv, time)``).
    """
    t0 = time.time()
    x0 = np.asarray(x0, dtype=float).ravel()
    n = len(x0)
    if jac is None:
        raise ValueError("polyqn.minimize is a gradient-based method: provide jac (a callable or True).")
    if jac is True:
        fg = fun
    else:
        def fg(x):
            return fun(x), jac(x)

    cons = LinearConstraints(n, A_ub, b_ub, A_eq, b_eq, bounds)
    if isinstance(constraints, dict) or hasattr(constraints, "fun"):
        constraints = [constraints]
    constraints = list(constraints or ())
    if constraints:
        from polyqn._sqp import minimize_nl

        if jac is True:
            f_only, g_only = (lambda x: fg(x)[0]), (lambda x: fg(x)[1])
        else:
            f_only, g_only = fun, jac
        return minimize_nl(
            f_only, g_only, x0, cons, constraints, memory=memory, tol=tol, feas_tol=feas_tol,
            cons_tol=cons_tol, max_eval=max_eval, max_iter=max_iter, initial_step=initial_step,
            dual_memory=dual_memory, dual_rtol=dual_rtol, penalty=penalty, callback=callback,
            project=project, subproblem=subproblem, warm_start=warm_start,
        )
    C, CT, rhs, n_ineq = cons.C, cons.CT, cons.rhs, cons.n_ineq
    C_in = C[:n_ineq]
    eq_proj = cons.equality_projector()
    max_iter = max_iter or max_eval

    lb, ub = cons.lb, cons.ub
    x, viol = project(cons, x0, tol=feas_tol)
    x = cons.polish(x, 0.1 * feas_tol)  # bounds hold exactly, equalities to round-off
    viol = cons.violation(x)
    if viol > max(1e-6, 100 * feas_tol):
        return OptimizeResult(x=x, fun=np.nan, status=3, message=STATUS_MESSAGES[3], success=False,
                              nfev=0, nit=0, maxcv=viol, history=[])

    nfev = 0

    def evaluate(xx):
        nonlocal nfev
        nfev += 1
        f_, g_ = fg(xx)
        return float(f_), np.asarray(g_, dtype=float).ravel()

    f, g = evaluate(x)
    history = [(nfev, f, cons.violation(x), time.time() - t0)]
    gnorm = np.linalg.norm(g)
    Bk = CompactLBFGS(n, memory, gamma=max(gnorm / initial_step, 1e-12))
    z = np.zeros(C.shape[0])
    status, dec, decrel = 4, np.nan, None
    nit = 0
    while nit < max_iter:
        nit += 1
        h0, U, K = Bk.inverse_factors()
        s = rhs - C @ x
        pg_tol = feas_tol if decrel is None else max(feas_tol, dual_rtol * min(1.0, decrel))
        while True:
            res = solve_dual(g, C, CT, s, n_ineq, h0, U, K, z, pg_tol, memory=dual_memory)
            z, d = res.z, res.d
            if eq_proj is not None:  # equalities exactly, whatever the dual accuracy
                d = eq_proj(d, s[n_ineq:])
            Cd = C_in @ d
            s_in = np.maximum(s[:n_ineq], 0.0)
            viol = Cd > s_in + feas_tol
            amax = 1.0 if not viol.any() else min(1.0, float(np.min((s_in[viol] + feas_tol) / Cd[viol])))
            looks_converged = -float(g @ d) <= tol * (1.0 + abs(f))
            if (amax >= 0.9 and not looks_converged) or pg_tol <= feas_tol * 1.0001:
                break
            if looks_converged:  # confirm convergence with an accurate dual solution
                pg_tol = feas_tol
                continue
            pg_tol = max(feas_tol, 1e-3 * pg_tol)  # the dual error cuts the step: solve more accurately
        slope = float(g @ d)
        dec = -slope
        if dec <= tol * (1.0 + abs(f)):
            status = 0
            break
        if slope >= 0.0 or amax < 1e-12:
            status = 2
            break
        alpha = amax
        accepted = False
        while nfev < max_eval:
            xn = cons.polish(x + alpha * d, 0.1 * feas_tol)  # bounds exact, equalities to round-off
            fn, gn = evaluate(xn)
            if np.isfinite(fn) and fn <= f + 1e-4 * alpha * slope + 1e-15 * abs(f):
                accepted = True
                break
            if alpha < 1e-10:
                break
            if np.isfinite(fn):
                q = -slope * alpha / (2.0 * (fn - f - slope * alpha))
                alpha *= max(0.1, min(0.5, q))
            else:
                alpha *= 0.1
        if not accepted:
            status = 1 if nfev >= max_eval else 2
            break
        Bk.update(xn - x, gn - g)
        x, f, g = xn, fn, gn
        decrel = dec / (1.0 + abs(f))
        history.append((nfev, f, cons.violation(x), time.time() - t0))
        if callback is not None and callback(x.copy(), f):
            status = 5
            break
        if nfev >= max_eval:
            status = 1
            break
    return OptimizeResult(
        x=x, fun=f, jac=g, nfev=nfev, nit=nit, status=status, message=STATUS_MESSAGES[status],
        success=status == 0, maxcv=cons.violation(x), decrement=dec,
        multipliers=cons.split_multipliers(z), history=history,
    )
