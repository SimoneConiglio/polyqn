r"""Dual solver for the quadratic subproblem.

The subproblem at an iterate :math:`x` is

.. math::

    \min_d\ g^\top d + \tfrac12 d^\top B d \quad \text{s.t.} \quad
    C_I d \le s_I,\quad C_E d = s_E,

with :math:`B^{-1} = H = h_0 I + U K U^\top`. Its dual has bound constraints only:

.. math::

    \min_{z_I \ge 0,\ z_E \text{ free}}\ \psi(z) = \tfrac12 r^\top H r + z^\top s,
    \qquad r = g + C^\top z, \qquad \nabla\psi = s - C\, d(z), \qquad d(z) = -H r.

More generally, each multiplier can have its own bounds :math:`l_i \le z_i \le u_i`. Finite upper
bounds come from :math:`\ell_1` (elastic) penalties: the dual of
:math:`\min_d\ g^\top d + \tfrac12 d^\top B d + \mu \sum_i [c_i d - s_i]_+` is the same problem
with :math:`0 \le z_i \le \mu`, and :math:`\mu |c_i d - s_i|` gives :math:`-\mu \le z_i \le \mu`.

It is solved by a projected quasi-Newton method in the spirit of Bertsekas (1982) and
Kim, Sra & Dhillon (2010):

- multipliers that are :math:`\varepsilon`-close to a bound, with a gradient pushing them
  against it, are sent to that bound;
- the other variables follow a compact L-BFGS direction;
- the step length is the exact minimiser along the direction (:math:`\psi` is quadratic), followed by
  projection and Armijo backtracking.

One iteration costs two or three sparse products with :math:`C` and :math:`O(m p)` vector operations,
for a memory of :math:`p` pairs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular


DENSE_MAX_ROWS = 1500
"""Up to this many rows, the dual matrix is formed and the dual is solved by projected Newton."""
DENSE_MAX_WORK = 5e7
"""... provided that ``nnz(C) * m`` (the cost of forming ``C C^T``) stays below this."""


@dataclass
class DualResult:
    """The result of :func:`solve_dual`."""

    z: np.ndarray
    """The multipliers (inequalities first, then equalities)."""
    d: np.ndarray
    """The primal step :math:`d(z)`."""
    n_iter: int
    """The number of iterations."""
    pg_norm: float
    """The infinity norm of the projected gradient at the end."""


def solve_dual(
    g: np.ndarray,
    C,
    CT,
    s: np.ndarray,
    n_ineq: int,
    h0: float,
    U: np.ndarray,
    K: np.ndarray,
    z0: np.ndarray,
    pg_tol: float,
    memory: int = 5,
    max_iter: int = 20000,
    eps_fix: float = 1e-8,
    lo: np.ndarray | None = None,
    hi: np.ndarray | None = None,
) -> DualResult:
    r"""Solve the dual of the quadratic subproblem.

    Args:
        g: The gradient of the model at :math:`d = 0`.
        C: The constraint matrix (sparse), inequality rows first.
        CT: Its transpose (sparse, CSR).
        s: The right-hand side :math:`(s_I, s_E)`.
        n_ineq: The number of inequality rows.
        h0: The scalar part of :math:`H`.
        U: The ``n x q`` low-rank factor of :math:`H`.
        K: The ``q x q`` middle matrix of :math:`H`.
        z0: The initial multipliers (warm start); inequality entries must be non-negative.
        pg_tol: The tolerance on the infinity norm of the projected gradient.
        memory: The number of quasi-Newton pairs in the dual.
        max_iter: The maximum number of iterations.
        eps_fix: The threshold :math:`\varepsilon` of the :math:`\varepsilon`-active set.
        lo: The lower bounds of the multipliers (default: 0 for the first ``n_ineq``, else
            :math:`-\infty`).
        hi: The upper bounds of the multipliers (default: :math:`+\infty`).

    Returns:
        The multipliers, the primal step and convergence information.
    """
    m = len(s)
    low_rank = U.shape[1] > 0

    def H_mul(r):
        return h0 * r + U @ (K @ (U.T @ r)) if low_rank else h0 * r

    if m == 0:
        return DualResult(np.zeros(0), -H_mul(g), 0, 0.0)
    if m <= DENSE_MAX_ROWS and C.nnz * m <= DENSE_MAX_WORK:
        res = _solve_dual_dense(g, C, CT, s, n_ineq, h0, U, K, z0, pg_tol, eps_fix, lo, hi, H_mul)
        if res is not None:
            return res

    if lo is None:
        lo = np.full(m, -np.inf)
        lo[:n_ineq] = 0.0
    if hi is None:
        hi = np.full(m, np.inf)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)

    def M_mul(v):
        return C @ H_mul(CT @ v)

    z = np.clip(np.array(z0, dtype=float), lo, hi)
    r = g + CT @ z
    Hr = H_mul(r)
    psi = 0.5 * r @ Hr + z @ s
    G = s + C @ Hr

    Sb = np.zeros((memory, m))
    Yb = np.zeros((memory, m))
    SY = np.zeros((memory, memory))
    YY = np.zeros((memory, memory))
    order: list[int] = []
    pg_norm = np.inf
    it = 0
    for it in range(max_iter):
        at_lo = z <= lo
        at_hi = z >= hi
        pg = np.where(at_lo, np.minimum(G, 0.0), np.where(at_hi, np.maximum(G, 0.0), G))
        pg_norm = float(np.max(np.abs(pg)))
        if pg_norm <= pg_tol:
            break
        w = np.linalg.norm(z - np.clip(z - G, lo, hi))
        eps = min(eps_fix, w)
        fix_lo = (z - lo <= eps) & (G > 0.0)
        fix_hi = (hi - z <= eps) & (G < 0.0)
        fixed = fix_lo | fix_hi
        to_bound = np.where(fix_lo, lo - z, np.where(fix_hi, hi - z, 0.0))
        q = np.where(fixed, 0.0, G)
        if order:
            o = np.array(order)
            last = order[-1]
            th = SY[last, last] / YY[last, last]
            a = (Sb @ q)[o]
            c = (Yb @ q)[o]
            SYo = SY[np.ix_(o, o)]
            R = np.triu(SYo)
            p1 = solve_triangular(R, a)
            top = solve_triangular(R, (np.diag(np.diag(SYo)) + th * YY[np.ix_(o, o)]) @ p1 - th * c, trans="T")
            tf = np.zeros(memory)
            pf = np.zeros(memory)
            tf[o] = top
            pf[o] = p1
            q = th * q + Sb.T @ tf - th * (Yb.T @ pf)
        p = np.where(fixed, to_bound, -q)
        gp = G @ p
        if gp >= 0.0:
            order = []
            p = np.where(fixed, to_bound, -G)
            gp = G @ p
        Mp = M_mul(p)
        pMp = p @ Mp
        alpha = -gp / pMp if pMp > 0.0 else 1.0
        for _ in range(50):
            trial = z + alpha * p
            zn = np.clip(trial, lo, hi)
            if not np.any((trial < lo) | (trial > hi)):
                dz = alpha * p
                Gn = G + alpha * Mp
                psin = psi + alpha * gp + 0.5 * alpha**2 * pMp
            else:
                dz = zn - z
                Md = M_mul(dz)
                Gn = G + Md
                psin = psi + G @ dz + 0.5 * dz @ Md
            if psin <= psi + 1e-4 * (G @ dz):
                break
            alpha *= 0.5
        else:
            break
        y = Gn - G
        if dz @ y > 1e-16 * (dz @ dz):
            if len(order) == memory:
                slot = order.pop(0)
            else:
                slot = next(i for i in range(memory) if i not in order)
            Sb[slot] = dz
            Yb[slot] = y
            SY[:, slot] = Sb @ y
            SY[slot, :] = Yb @ dz
            YY[:, slot] = Yb @ y
            YY[slot, :] = YY[:, slot]
            order.append(slot)
        z, G, psi = zn, Gn, psin
        if it % 50 == 49:  # refresh the incrementally updated gradient
            Hr = H_mul(g + CT @ z)
            G = s + C @ Hr
            psi = 0.5 * (g + CT @ z) @ Hr + z @ s
    d = -H_mul(g + CT @ z)
    return DualResult(z, d, it, pg_norm)


def _solve_dual_dense(g, C, CT, s, n_ineq, h0, U, K, z0, pg_tol, eps_fix, lo, hi, H_mul, max_iter=500):
    r"""Projected Newton method (Bertsekas, 1982) on the dual with its matrix formed.

    :math:`\psi(z) = \tfrac12 z^\top M z + q^\top z` (up to a constant) with
    :math:`M = C H C^\top = h_0 C C^\top + (CU) K (CU)^\top` and :math:`q = s + C H g`.
    Each iteration solves the Newton system on the free variables, so the number of
    iterations does not depend on the conditioning of :math:`M`. Returns ``None`` if it fails,
    so that the caller falls back on the matrix-free method.
    """
    m = len(s)
    if lo is None:
        lo = np.full(m, -np.inf)
        lo[:n_ineq] = 0.0
    if hi is None:
        hi = np.full(m, np.inf)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    M = h0 * (C @ CT).toarray()
    if U.shape[1] > 0:
        CU = C @ U
        M += CU @ K @ CU.T
    M = 0.5 * (M + M.T)
    q = s + C @ H_mul(g)
    shift = 1e-13 * max(float(np.max(np.abs(np.diag(M)), initial=0.0)), 1e-300)
    z = np.clip(np.array(z0, dtype=float), lo, hi)
    G = M @ z + q
    pg_norm = np.inf
    it = 0
    for it in range(max_iter):
        pg = np.where(z <= lo, np.minimum(G, 0.0), np.where(z >= hi, np.maximum(G, 0.0), G))
        pg_norm = float(np.max(np.abs(pg)))
        if pg_norm <= pg_tol:
            break
        w = np.linalg.norm(z - np.clip(z - G, lo, hi))
        eps = min(eps_fix, w)
        fix_lo = (z - lo <= eps) & (G > 0.0)
        fix_hi = (hi - z <= eps) & (G < 0.0)
        free = ~(fix_lo | fix_hi)
        p = np.where(fix_lo, lo - z, np.where(fix_hi, hi - z, 0.0))
        if free.any():
            F = np.flatnonzero(free)
            rhs = -(G[F] + M[np.ix_(F, ~free)] @ p[~free]) if (~free).any() else -G[F]
            MFF = M[np.ix_(F, F)]
            try:
                L = np.linalg.cholesky(MFF + shift * np.eye(len(F)))
                p[F] = solve_triangular(L.T, solve_triangular(L, rhs, lower=True), lower=False)
            except np.linalg.LinAlgError:
                p[F] = np.linalg.lstsq(MFF, rhs, rcond=None)[0]
        psi_drop = None
        alpha = 1.0
        for _ in range(60):
            dz = np.clip(z + alpha * p, lo, hi) - z
            Mdz = M @ dz
            psi_drop = G @ dz + 0.5 * dz @ Mdz
            if psi_drop <= 1e-4 * (G @ dz) or np.max(np.abs(dz), initial=0.0) == 0.0:
                break
            alpha *= 0.5
        else:
            return None
        if np.max(np.abs(dz), initial=0.0) == 0.0:
            # no progress along the Newton direction: a projected gradient step instead
            dz = np.clip(z - G / max(float(np.max(np.diag(M), initial=1.0)), 1e-300), lo, hi) - z
            if np.max(np.abs(dz), initial=0.0) == 0.0:
                break
            Mdz = M @ dz
        z = z + dz
        G = G + Mdz
    else:
        G = M @ z + q
        pg = np.where(z <= lo, np.minimum(G, 0.0), np.where(z >= hi, np.maximum(G, 0.0), G))
        pg_norm = float(np.max(np.abs(pg)))
        if pg_norm > max(pg_tol, 1e-6 * max(1.0, float(np.max(np.abs(q))))):
            return None
    d = -H_mul(g + CT @ z)
    return DualResult(z, d, it, pg_norm)
