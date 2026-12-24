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
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.linalg.blas import dsyrk as syrk
import scipy.sparse as sp


DENSE_MAX_ROWS = 1500
"""Up to this many rows, the dual matrix is formed and the dual is solved by projected Newton."""
DENSE_MAX_WORK = 5e7
DENSE_SHIFT = 1e-13
"""... provided that ``nnz(C) * m`` (the cost of forming ``C C^T``) stays below this."""
IP_MATFREE_ROWS = 500
"""Interior point: with more rows than this in the Newton system (dense rows), the system is solved by
preconditioned conjugate gradients with products by ``R`` and ``R^T`` instead of being formed."""
IP_PRECOND_ROWS = 800
"""Matrix-free interior point: the largest block of near-active rows factorised for the preconditioner."""
IP_STATS = {"cg_iter": 0, "systems": 0, "near_max": 0, "formed": 0}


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
    shift = DENSE_SHIFT * max(float(np.max(np.abs(np.diag(M)), initial=0.0)), 1e-300)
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



def _syrk(A):
    """A A^T (both triangles), with the BLAS symmetric rank-k update."""
    A = np.asarray(A, dtype=float)
    if A.shape[0] == 0:
        return np.zeros((0, 0))
    C = syrk(1.0, A)  # upper triangle (Fortran order)
    C = np.array(C, order="C")
    il = np.tril_indices(C.shape[0], -1)
    C[il] = C.T[il]
    return C


def _chol(M):
    try:
        return cho_factor(M, check_finite=False)
    except np.linalg.LinAlgError:
        return None


def _chol_solve(cf, M, b):
    if cf is None:
        return np.linalg.lstsq(M, b, rcond=None)[0]
    return cho_solve(cf, b, check_finite=False)


def _pcg(matvec, b, pre, rtol, max_iter=1000):  # pre: a function
    """Preconditioned conjugate gradients from zero; stops at ||r|| <= rtol ||b||."""
    x = np.zeros_like(b)
    r = b.copy()
    bn = np.linalg.norm(b)
    if bn == 0.0:
        return x
    y = pre(r)
    p = y.copy()
    ry = r @ y
    for k in range(max_iter):
        Ap = matvec(p)
        pAp = p @ Ap
        if pAp <= 0.0:
            break
        a = ry / pAp
        x += a * p
        r -= a * Ap
        if np.linalg.norm(r) <= rtol * bn:
            break
        y = pre(r)
        ry_new = r @ y
        p = y + (ry_new / ry) * p
        ry = ry_new
    IP_STATS["cg_iter"] += k + 1
    IP_STATS["systems"] += 1
    return x, k + 1


def _dense_or_sparse(R):
    if sp.issparse(R):
        m, n = R.shape
        if R.nnz > 0.2 * m * n or m * n <= 250_000:
            return R.toarray(), True
        return R.tocsr(), False
    return np.asarray(R), True


def _split_rows(R, few=0.05):
    """(R csr, sparse rows, dense rows, R[sparse], R[dense] as an array) when R is sparse, has more rows than
    columns and most of them hold few entries (at most ``few n``); None otherwise."""
    if not sp.issparse(R) or R.shape[0] <= R.shape[1] or R.shape[0] * R.shape[1] <= 250_000:
        return None
    R = R.tocsr()
    light = np.diff(R.indptr) <= few * R.shape[1]
    if light.sum() <= 0.5 * R.shape[0]:
        return None
    a, b = np.flatnonzero(light), np.flatnonzero(~light)
    return R, a, b, R[a], R[b].toarray()


def _factor_augmented(Sig, E, R, W, Mi):
    """Solver of [[diag(Sig) - W Mi W^T, R^T], [R, -E]] (dd, dz) = (rd, -rrow), scaled, with refinement."""
    from scipy.linalg import lu_factor, lu_solve

    n, m = len(Sig), R.shape[0]
    K = np.zeros((n + m, n + m))
    K[:n, :n] = np.diag(Sig)
    if W is not None:
        K[:n, :n] -= W @ Mi @ W.T
    K[:n, n:], K[n:, :n], K[n:, n:] = R.T, R, -np.diag(E)
    t = 1.0 / np.sqrt(np.abs(K).max(axis=1))
    t = t / np.sqrt((t[:, None] * np.abs(K) * t).max(axis=1))
    Ks = t[:, None] * K * t
    Kr = Ks + np.diag(np.r_[np.full(n, 1e-15), np.full(m, -1e-15)])
    lu = lu_factor(Kr, check_finite=False)

    def solve(rd, rrow):
        b = t * np.r_[rd, -rrow]
        x = lu_solve(lu, b, check_finite=False)
        for _ in range(3):
            x = x + lu_solve(lu, b - Ks @ x, check_finite=False)
        x = t * x
        return x[:n], x[n:]

    return solve


def solve_separable_qp(g, D, lo_d, hi_d, R, s, lo, hi, tol=1e-10, max_iter=100, verbose=False, W=None, Mi=None,
                       matfree=None, augmented=False):
    r"""Primal-dual interior point for the subproblem with a diagonal metric.

    The subproblem has the diagonal curvature ``D``, the bounds ``lo_d <= d <= hi_d`` and rows ``R d``
    against ``s`` whose multipliers lie in ``[lo, hi]``. The bounds are not dualised. In primal form it is

    .. math::

        \min\ g^\top d + \tfrac12 d^\top D d + \sum_i (u_i p_i - l_i q_i)
        \quad\text{s.t.}\quad R d - s = p - q,\ p, q \ge 0,\ l_d \le d \le u_d,

    where :math:`p_i` exists only when :math:`u_i < \infty` and :math:`q_i` only when :math:`l_i > -\infty`
    (an inequality row has :math:`[l_i, u_i] = [0, \infty)`, an elastic one :math:`[0, \mu]`).
    Mehrotra's predictor-corrector is used. The bounds of ``d`` only add to the diagonal, so each
    iteration solves one system with :math:`R\,\Sigma^{-1} R^\top + E` (or, when there are more rows than
    variables, with :math:`\Sigma + R^\top E^{-1} R`). These matrices stay positive definite when more
    rows than variables are active or the multipliers are not unique, which defeats active-set and
    projected Newton methods on the dual.

    With ``W`` (n x r) and ``Mi`` (r x r), the metric is :math:`\mathrm{diag}(D) - W M_i W^\top` instead of
    :math:`\mathrm{diag}(D)`, as the compact L-BFGS matrix (:math:`D = \gamma`): the systems are then
    solved with the Sherman-Morrison-Woodbury formula, at an extra cost of :math:`O((n + m) r)` per
    product and :math:`O(m^2 r)` per factorisation.

    ``augmented=True`` solves the ``(n + m)`` indefinite system instead of the normal equations (dense LU):
    slower, but its accuracy does not suffer from nearly dependent active rows. For small problems on which
    the default fails.

    When ``R`` is sparse, has more rows than columns and most rows hold few entries (slope or other local
    constraints next to a few dense ones), these rows are kept sparse in the ``(n x n)`` system.

    Returns ``(d, z, zeta, n_iter, converged)``: the step, the row multipliers, the bound multipliers
    (:math:`\zeta = \zeta_u - \zeta_l`), the number of iterations and whether the residual reached
    ``max(tol, 1e-8)`` (relative; otherwise the iterate with the smallest residual is returned).
    """
    n, m = len(g), len(s)
    # rows with a free multiplier (equalities) have E = 0, which the split factorisation divides by
    split = None if augmented or matfree or not np.all(np.isfinite(lo) | np.isfinite(hi)) else _split_rows(R)
    if split is not None:
        Rm, dense = split[0], False
    else:
        Rm, dense = _dense_or_sparse(R) if m else (np.zeros((0, n)), True)
    RT = Rm.T if dense else Rm.T.tocsr()
    hasl, hasu = np.isfinite(lo_d), np.isfinite(hi_d)
    hasp, hasq = np.isfinite(hi), np.isfinite(lo)
    L = np.where(hasl, lo_d, 0.0)
    U = np.where(hasu, hi_d, 0.0)
    HI = np.where(hasp, hi, 0.0)
    LO = np.where(hasq, lo, 0.0)
    scale = max(1.0, float(np.max(np.abs(g), initial=0.0)), float(np.max(np.abs(s), initial=0.0)))
    # starting point
    width = np.where(hasl & hasu, U - L, np.inf)
    marg = np.minimum(0.25 * width, 1.0)
    d = np.clip(np.zeros(n), np.where(hasl, L + marg, -np.inf), np.where(hasu, U - marg, np.inf))
    d = np.where(hasl & hasu & (width <= 0), 0.5 * (L + U), d)
    zl = np.where(hasl, 1.0, 0.0)
    zu = np.where(hasu, 1.0, 0.0)
    z = np.where(hasp & hasq, 0.5 * (HI + LO), np.where(hasq, LO + 1.0, np.where(hasp, HI - 1.0, 0.0)))
    pp = np.where(hasp, 1.0, 0.0)
    qq = np.where(hasq, 1.0, 0.0)
    r0 = (Rm @ d) - s if m else np.zeros(0)
    pp = np.where(hasp, np.maximum(r0, 0.0) + 1.0, 0.0)
    qq = np.where(hasq, np.maximum(-r0, 0.0) + 1.0, 0.0)
    ncomp = int(hasl.sum() + hasu.sum() + hasp.sum() + hasq.sum())
    tiny = 1e-300

    lowrank = W is not None and W.shape[1] > 0
    if lowrank:
        Mi_inv = np.linalg.inv(Mi)
        if m and not dense and split is None:
            Rm, dense = Rm.toarray(), True
            RT = Rm.T

    if matfree is None:
        matfree = dense and m > IP_MATFREE_ROWS
    R2 = Rm * Rm if (matfree and m) else None
    formed_from_now = [False]

    def B_mul(v):
        out = D * v
        return out - W @ (Mi @ (W.T @ v)) if lowrank else out

    def factor_kkt(Sig, E):
        """Return (solver of (R S^-1 R^T + E) dz = R S^-1 rd + rrow, product with S^-1), S = Sig - W Mi W^T."""
        Si = 1.0 / Sig
        if lowrank:
            SiW = Si[:, None] * W
            C = Mi_inv - W.T @ SiW  # Woodbury: S^-1 = Si + Si W C^-1 W^T Si
            Clu = np.linalg.inv(C)

            def Sinv(v):
                t = Si * v
                return t + SiW @ (Clu @ (W.T @ t))
        else:
            def Sinv(v):
                return Si * v
        if m == 0:
            return None, Sinv
        if split is not None:
            # S + R^T E^-1 R (n x n), the sparse rows by a sparse product, the dense ones by a rank-k update
            _, isp, idn, Rs, Rd_ = split
            Ei = 1.0 / np.maximum(E, 1e-100)
            A = (Rs.T @ sp.diags(Ei[isp]) @ Rs).toarray()
            if idn.size:
                A += _syrk((Rd_ * np.sqrt(Ei[idn])[:, None]).T)
            A[np.diag_indices(n)] += Sig + 1e-14 * max(np.trace(A) / n, 1e-300)
            if lowrank:
                A -= W @ Mi @ W.T
            cf = _chol(A)

            def once(b):
                t = Ei * b
                return t - Ei * (Rm @ _chol_solve(cf, A, RT @ t))

            def solve(rd, rrow):
                # the difference in ``once`` loses digits on the active rows (E small): refined
                b = Rm @ Sinv(rd) + rrow
                x = once(b)
                r = b - Rm @ Sinv(RT @ x) - E * x
                rn = np.linalg.norm(r)
                for _ in range(5):
                    if rn <= 1e-14 * np.linalg.norm(b):
                        break
                    x1 = x + once(r)
                    r1 = b - Rm @ Sinv(RT @ x1) - E * x1
                    rn1 = np.linalg.norm(r1)
                    if not rn1 < rn:
                        break
                    slow = rn1 > 0.5 * rn
                    x, r, rn = x1, r1, rn1
                    if slow:
                        break
                return x

            return solve, Sinv
        if matfree and not formed_from_now[0]:
            # preconditioned conjugate gradients on R S^-1 R^T + E. Preconditioner: exact on the rows
            # where E does not dominate (near-active, the ill-conditioned part), at most IP_PRECOND_ROWS
            # of them, diagonal on the others
            dRSR = R2 @ Si
            if lowrank:
                T = Rm @ SiW
                dRSR += np.einsum("ij,ij->i", T @ Clu, T)
            diagM = dRSR + E
            ratio = E / np.maximum(dRSR, 1e-300)
            A = np.flatnonzero(ratio < 10.0)
            IP_STATS["near_max"] = max(IP_STATS["near_max"], int(A.size))
            if A.size > IP_PRECOND_ROWS:
                A = A[np.argsort(ratio[A])[:IP_PRECOND_ROWS]]
            dinv = 1.0 / np.maximum(diagM, 1e-300)
            cfA = None
            if A.size:
                RA = Rm[A]
                MA = _syrk(RA * np.sqrt(Si))
                if lowrank:
                    TA = T[A]
                    MA += TA @ (Clu @ TA.T)
                    MA = 0.5 * (MA + MA.T)
                MA[np.diag_indices(A.size)] += E[A] + 1e-14 * max(np.trace(MA) / A.size, 1e-300)
                cfA = _chol(MA)

            def pre(r):
                y = dinv * r
                if A.size:
                    y[A] = _chol_solve(cfA, MA, r[A])
                return y

            def matvec(v):
                return Rm @ Sinv(RT @ v) + E * v

            def solve(rd, rrow):
                b = Rm @ Sinv(rd) + rrow
                x, k = _pcg(matvec, b, pre, cg_rtol)
                if k > 100:
                    IP_STATS["formed"] += 1
                    formed_from_now[0] = True  # conjugate gradients too slow here: form the matrix
                return x

            return solve, Sinv
        if dense:
            if m > n and np.all(E > 0):
                # Woodbury: (R S^-1 R^T + E)^-1 = E^-1 - E^-1 R (S + R^T E^-1 R)^-1 R^T E^-1
                Ei = 1.0 / E
                A = _syrk((RT * np.sqrt(Ei)))
                A[np.diag_indices(n)] += Sig + 1e-14 * max(np.trace(A) / n, 1e-300)
                if lowrank:
                    A -= W @ Mi @ W.T
                cf = _chol(A)

                def solve(rd, rrow):
                    t = Ei * (Rm @ Sinv(rd) + rrow)
                    return t - Ei * (Rm @ _chol_solve(cf, A, RT @ t))

                return solve, Sinv
            M = _syrk(Rm * np.sqrt(Si))
            if lowrank:
                T = Rm @ SiW
                M += T @ (Clu @ T.T)
                M = 0.5 * (M + M.T)
            M[np.diag_indices(m)] += E + 1e-14 * max(np.trace(M) / m, 1e-300)
            cf = _chol(M)
            return (lambda rd, rrow: _chol_solve(cf, M, Rm @ Sinv(rd) + rrow)), Sinv
        M = (Rm @ sp.diags(Si) @ RT).tocsc() + sp.diags(E + 1e-14)
        from scipy.sparse.linalg import splu as _splu

        lu = _splu(M)
        return (lambda rd, rrow: lu.solve(Rm @ (Si * rd) + rrow)), Sinv

    it = 0
    best = (np.inf, d, z, zu - zl)
    for it in range(max_iter):
        sl = np.where(hasl, np.maximum(d - L, tiny), 1.0)
        su = np.where(hasu, np.maximum(U - d, tiny), 1.0)
        pip = np.where(hasp, np.maximum(HI - z, tiny), 1.0)
        piq = np.where(hasq, np.maximum(z - LO, tiny), 1.0)
        Rd = Rm @ d if m else np.zeros(0)
        rd = g + B_mul(d) + (RT @ z if m else 0.0) - zl + zu
        rrow = Rd - s - pp + qq
        gap = float(zl @ np.where(hasl, sl, 0) + zu @ np.where(hasu, su, 0) + pp @ np.where(hasp, pip, 0)
                    + qq @ np.where(hasq, piq, 0))
        mu_c = gap / max(ncomp, 1)
        res = max(float(np.max(np.abs(rd), initial=0.0)), float(np.max(np.abs(rrow), initial=0.0)))
        if verbose:
            print(f"ip {it} res={res:.2e} mu={mu_c:.2e}")
        err = max(res, mu_c)
        if err < best[0]:
            best = (err, d.copy(), z.copy(), (zu - zl).copy())
        if err <= tol * scale or (it > 0 and err > 1e3 * best[0]) or mu_c < 1e-15 * scale:
            break
        Sig = D + np.where(hasl, zl / sl, 0.0) + np.where(hasu, zu / su, 0.0)
        E = np.where(hasp, pp / pip, 0.0) + np.where(hasq, qq / piq, 0.0)
        cg_rtol = max(1e-10, min(1e-6, 1e-3 * err / max(scale, 1e-300)))
        if augmented:
            kkt_aug = _factor_augmented(Sig, E, Rm if dense else Rm.toarray(), W, Mi)
        else:
            kkt, Sinv = factor_kkt(Sig, E)

        def direction(cl, cu, cp, cq):
            # complementarity targets: sl*zl = cl, su*zu = cu, p*pip = cp, q*piq = cq
            rdt = rd - np.where(hasl, cl / sl - zl, 0.0) + np.where(hasu, cu / su - zu, 0.0)
            ap = np.where(hasp, (cp - pp * pip) / pip, 0.0)
            aq = np.where(hasq, (cq - qq * piq) / piq, 0.0)
            # R dd - E dz = -rrow + ap - aq ; Sig dd + R^T dz = -rdt
            if augmented:
                dd, dz = kkt_aug(-rdt, rrow - ap + aq)
            else:
                dz = kkt(-rdt, rrow - ap + aq) if m else np.zeros(0)
                dd = Sinv(-rdt - (RT @ dz if m else 0.0))
            dzl = np.where(hasl, (cl - sl * zl - zl * dd) / sl, 0.0)
            dzu = np.where(hasu, (cu - su * zu + zu * dd) / su, 0.0)
            dp = np.where(hasp, ap + pp / pip * dz, 0.0)
            dq = np.where(hasq, aq - qq / piq * dz, 0.0)
            return dd, dz, dzl, dzu, dp, dq

        def steps(dd, dz, dzl, dzu, dp, dq):
            def mx(v, dv, mask):
                neg = mask & (dv < 0)
                return float(np.min(-v[neg] / dv[neg])) if neg.any() else np.inf
            ap_ = min(mx(sl, dd, hasl), mx(su, -dd, hasu), mx(pp, dp, hasp), mx(qq, dq, hasq), 1.0)
            ad_ = min(mx(zl, dzl, hasl), mx(zu, dzu, hasu), mx(pip, -dz, hasp), mx(piq, dz, hasq), 1.0)
            return ap_, ad_

        zero = np.zeros(n), np.zeros(n), np.zeros(m), np.zeros(m)
        aff = direction(*zero)
        ap_, ad_ = steps(*aff)
        dd, dz, dzl, dzu, dp, dq = aff
        gap_aff = float(
            np.where(hasl, (sl + ap_ * dd) * (zl + ad_ * dzl), 0).sum()
            + np.where(hasu, (su - ap_ * dd) * (zu + ad_ * dzu), 0).sum()
            + np.where(hasp, (pp + ap_ * dp) * (pip - ad_ * dz), 0).sum()
            + np.where(hasq, (qq + ap_ * dq) * (piq + ad_ * dz), 0).sum()
        )
        sig_c = (gap_aff / max(gap, tiny)) ** 3 if gap > 0 else 0.0
        tau = sig_c * mu_c
        cl = np.where(hasl, tau - dd * dzl, 0.0)
        cu = np.where(hasu, tau + dd * dzu, 0.0)
        cp = np.where(hasp, tau + dp * dz, 0.0)
        cq = np.where(hasq, tau - dq * dz, 0.0)
        dd, dz, dzl, dzu, dp, dq = direction(cl, cu, cp, cq)
        ap_, ad_ = steps(dd, dz, dzl, dzu, dp, dq)
        ap_ = min(1.0, 0.995 * ap_)
        ad_ = min(1.0, 0.995 * ad_)
        d = d + ap_ * dd
        pp = pp + ap_ * dp
        qq = qq + ap_ * dq
        z = z + ad_ * dz
        zl = zl + ad_ * dzl
        zu = zu + ad_ * dzu
    err_best, d, z, zeta = best
    d = np.clip(d, lo_d, hi_d)
    return d, z, zeta, it, bool(err_best <= max(tol, 1e-8) * scale)
