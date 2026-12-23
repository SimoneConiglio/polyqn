r"""HomeoQN with nonlinear constraints.

Linear constraints stay exact through the weighted-centre homeomorphism (``homeo_qn.py``). Nonlinear
constraints :math:`c_E(x) = 0`, :math:`c_I(x) \le 0` enter the x-step through their linearisation, as in an
SQP method:

.. math::

   \min_d\ g^\top d + \tfrac12 d^\top B d \quad\text{s.t.}\quad a_i^\top d = s_i\ (i \in \mathcal A_{lin}),\quad
   c_j + \nabla c_j^\top d = 0\ (j \in E \cup \mathcal A_{nl}),

with the same active-set rule (rows the step would cross are added, rows with a negative multiplier
released). The subproblem is solved by conjugate gradients on :math:`M H M^\top` with a small Tikhonov
term, which gives a least-squares (elastic-like) step when the linearisations are inconsistent.
The step is carried to the weights, the path is bent along the linear faces by the map, and an Armijo
search is done on the l1 merit :math:`f + \sum_j \rho_j |c_j|_+` with Powell's weights. B is updated with
differences of the Lagrangian gradient.
"""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from center_map import WACMap  # noqa: E402
from homeo_qn import _is_bounded, reduce_polytope  # noqa: E402
from polyqn import CompactLBFGS  # noqa: E402


class _Identity:
    """No linear inequality: x = y, every point allowed."""

    def __init__(self, n):
        self.n, self.m = n, 0
        self.A = sp.csr_matrix((0, n))


def homeo_nl(prob, cons, memory=10, max_eval=3000, ftol=1e-10, ctol=1e-7, eps_act=1e-2, box_radius=1e3,
             verbose=False):
    """``prob``: a Problem with the linear constraints. ``cons``: function x -> (c, J, is_eq) of the
    nonlinear constraints (c_eq = 0, c_ineq <= 0)."""
    lb0, ub0 = np.asarray(prob.lb, float), np.asarray(prob.ub, float)
    has_lin_ineq = (prob.A_ub is not None and prob.A_ub.shape[0] > 0) or np.isfinite(lb0).any() or np.isfinite(ub0).any()
    art_lb, art_ub = ~np.isfinite(lb0), ~np.isfinite(ub0)
    if has_lin_ineq and (art_lb.any() or art_ub.any()) and not _is_bounded(prob):
        R = box_radius * (1.0 + np.abs(prob.x0).max())
        prob = copy.copy(prob)
        prob.lb = np.where(art_lb, prob.x0 - R, lb0)
        prob.ub = np.where(art_ub, prob.x0 + R, ub0)
    if has_lin_ineq:
        # start strictly inside the linear polytope
        A, b, xp, Z = reduce_polytope(prob)
    else:
        from center_map import _eq_only

        xp, Z = _eq_only(prob)
        A, b = None, None
    lift = (lambda y: xp + Z @ y) if Z is not None else (lambda y: y)
    liftT = (lambda gx: Z.T @ gx) if Z is not None else (lambda gx: gx)
    Zm = Z if Z is not None else None
    y0 = np.linalg.lstsq(Z, prob.x0 - xp, rcond=None)[0] if Z is not None else prob.x0.astype(float).copy()
    nf = [0]
    hist = []
    t0 = time.time()

    if A is not None:
        cm = WACMap(A, b)
        s0 = cm.b - cm.A @ y0
        if s0.min() <= 0:
            yc, _ = cm._start()
            sc = cm.b - cm.A @ yc
            th = np.max(np.where(s0 < 1e-3 * sc, (1e-3 * sc - s0) / (sc - s0), 0.0))
            y0 = y0 + min(th, 1.0) * (yc - y0)
        sy = cm.b - cm.A @ y0
        D = 2.0 * float(np.max(sy)) + 1e-12
        xa, lam_c = cm.analytic_centre(y0.copy())
        cm.x, cm.lam = xa, lam_c
        cm._good = (xa.copy(), lam_c.copy(), np.full(cm.m, 1.0 / cm.m))
        w = lam_c * sy
        cm.x, cm.lam = y0.copy(), lam_c / w.sum()
        w = w / w.sum()
    else:
        cm = _Identity(len(y0))
        D = 1.0 + np.abs(y0).max()
        w = None

    def evaluate(wv, ytrial=None):
        if A is not None:
            y = cm(wv).copy()
            lam, s = cm.lam.copy(), cm.s.copy()
        else:
            y, lam, s = ytrial.copy(), None, None
        x = lift(y)
        f, g = prob.fg(x)
        c, J, is_eq = cons(x)
        nf[0] += 1
        hist.append(f)
        Jy = J @ Zm if Zm is not None else J
        return y, lam, s, f, liftT(g), c, np.atleast_2d(Jy), is_eq

    y, lam, s, f, g, c, J, is_eq = evaluate(w, y0)
    n = len(y)
    mnl = len(c)
    rho = np.zeros(mnl)
    z_nl = np.zeros(mnl)
    # B0 = |g| / L I: a first step of length L = max(1, D / 10): unit length as in PolyQN, longer when the
    # polytope is large (D / 10 alone made the first steps too short on small or unbounded domains)
    ql = CompactLBFGS(n, memory=memory, gamma=np.linalg.norm(g) / max(1.0, 0.1 * D) + 1e-12)
    act = np.array([], dtype=int)
    act_nl = np.flatnonzero(is_eq)
    msg = "max evaluations"
    it = 0

    def viol_of(c):
        return np.where(is_eq, np.abs(c), np.maximum(c, 0.0))

    def merit(f, c):
        return f + rho @ viol_of(c)

    warm = {}  # multipliers of the last full QP
    ref_hist = []  # last merit values, for the non-monotone (Grippo-Lampariello-Lucidi) test
    while nf[0] < max_eval:
        it += 1
        eps_s = eps_act * D
        if A is not None:
            act = act[s[act] <= eps_s]
        near_nl = np.flatnonzero(is_eq | (c >= -eps_act * (1.0 + np.abs(c))))
        act_nl = np.union1d(np.flatnonzero(is_eq), np.intersect1d(act_nl, near_nl))
        all_nl = np.arange(mnl)  # the step may add any row whose linearisation it crosses
        d, act, act_nl, z_lin, z_nl = _step(ql, g, cm.A if A is not None else None, act, s, eps_s, J, c, is_eq,
                                            act_nl, all_nl, warm=warm)
        # Powell's merit weights
        rho = np.maximum(2.0 * np.abs(z_nl), 0.5 * (rho + 2.0 * np.abs(z_nl)))
        v = viol_of(c)
        phi = f + rho @ v
        dphi = g @ d - rho @ v
        if dphi >= 0:
            ql = CompactLBFGS(n, memory=memory, gamma=ql.gamma)
            d, act, act_nl, z_lin, z_nl = _step(ql, g, cm.A if A is not None else None, act, s, eps_s, J, c, is_eq,
                                                act_nl, all_nl, warm=warm)
            rho = np.maximum(2.0 * np.abs(z_nl), rho)
            phi = f + rho @ v
            dphi = g @ d - rho @ v
        if np.abs(d).max() <= 1e-10 * (1.0 + np.abs(y).max()) and v.max(initial=0.0) <= ctol:
            msg = "small step"
            break
        if v.max(initial=0.0) <= 1e-6 and abs(dphi) <= 1e-7 * (1.0 + abs(phi)):
            msg = "converged (predicted decrease at round-off)"
            break
        dw = lam * (-(cm.A @ d)) if A is not None else None
        alpha, accepted, soc_done = 1.0, False, False
        dcur, dwcur = d, dw
        for ls_it in range(10 if ql.n_pairs > 0 else 30):
            if A is not None:
                w_try = np.maximum(w + alpha * dwcur, 0.0)
                trial = evaluate(w_try)
            else:
                w_try = None
                trial = evaluate(None, y + alpha * dcur)
            y1, lam1, s1, f1, g1, c1, J1, _ = trial
            m1 = merit(f1, c1)
            ref = phi
            if alpha == 1.0 and v.max(initial=0.0) <= 1e-3 and viol_of(c1).max(initial=0.0) <= 0.5 * v.max(initial=0.0):
                ref = max([phi] + ref_hist[-3:])  # Maratos: full step that restores feasibility
            if m1 <= ref + 1e-4 * alpha * min(dphi, 0.0):
                accepted = True
                break
            # at round-off level: accept a step that does not worsen the merit beyond rounding
            # and reduces the violation
            if m1 <= phi + 1e-13 * (1.0 + abs(phi)) and viol_of(c1).max(initial=0.0) < v.max(initial=0.0):
                accepted = True
                break
            if nf[0] >= max_eval:
                break
            if ls_it == 0 and not soc_done and act_nl.size:
                # second-order correction (Maratos effect): restore the active nonlinear rows at the
                # trial point with a minimum-norm step that keeps the active linear rows fixed
                soc_done = True
                rows, rhs = [], []
                if A is not None and act.size:
                    rows.append(cm.A[act])
                    rhs.append(np.zeros(act.size))
                rows.append(sp.csr_matrix(J[act_nl]))
                rhs.append(-(c1[act_nl] - J[act_nl] @ (y1 - y) - c[act_nl]) - c[act_nl] - J[act_nl] @ d)
                d2, _ = _solve(ql, np.zeros(n), sp.vstack(rows).tocsr(), np.concatenate(rhs))
                if np.all(np.isfinite(d2)) and np.abs(d2).max() <= np.abs(d).max():
                    dcur = d + d2
                    dwcur = lam * (-(cm.A @ dcur)) if A is not None else None
                    continue
            # quadratic interpolation of the merit along the step, safeguarded in [0.1, 0.5]
            den = 2.0 * (m1 - phi - min(dphi, 0.0) * alpha)
            q = -min(dphi, 0.0) * alpha / den if den > 0 else 0.5
            alpha *= max(0.1, min(0.5, q))
        if not accepted:
            if ql.n_pairs > 0 and nf[0] < max_eval:
                # the quasi-Newton step was poor: restart the memory (scaled gradient metric) and retry
                ql = CompactLBFGS(n, memory=memory, gamma=ql.gamma)
                continue
            msg = "converged (no further decrease, feasible)" if v.max(initial=0.0) <= 1e-6 else "line search failed"
            break
        # Lagrangian-gradient difference (the linear constraints cancel)
        sx = y1 - y
        sy_ = (g1 + J1.T @ z_nl) - (g + J.T @ z_nl)
        ql.update(sx, sy_)
        phi1 = merit(f1, c1)
        ref_hist.append(phi)
        if verbose:
            print(f"it {it:3d} nf {nf[0]:4d} f {f1:.10g} viol {viol_of(c1).max(initial=0):.1e} "
                  f"|act| {act.size}+{act_nl.size} alpha {alpha:.2g}")
        small = abs(phi - phi1) <= ftol * (1.0 + abs(phi)) and viol_of(c1).max(initial=0.0) <= ctol
        if A is not None:
            w = w_try / w_try.sum()
        y, lam, s, f, g, c, J = y1, lam1, s1, f1, g1, c1, J1
        if small:
            msg = "small decrease"
            break
    x = lift(y)
    return dict(x=x, f=f, nfev=nf[0], nit=it, viol_nl=float(viol_of(c).max(initial=0.0)),
                viol_lin=prob.violation(x), time=time.time() - t0, msg=msg, hist=hist)


def _step(ql, g, A, act, s, eps_s, J, c, is_eq, act_nl, near_nl, rounds=12, zcap=1e6, warm=None):
    """Landing / linearised step with the active-set rule on both kinds of rows.

    Any linear face or nonlinear row whose linearisation the step would cross is added; rows with a
    negative multiplier are released. If this does not settle in ``rounds``, the QP

        min g.d + 1/2 d.B d  s.t.  a_i.d <= s_i (all faces),  c_j + J_j d <= 0 (= 0 for equalities)

    is solved by PolyQN's dual solver, with the nonlinear multipliers in [-zcap, zcap] (an elastic l1
    QP, always solvable).
    """
    near = np.arange(A.shape[0]) if A is not None else np.array([], int)
    settled = False
    for _ in range(rounds):
        rows, rhs = [], []
        if A is not None and act.size:
            rows.append(A[act])
            rhs.append(s[act])
        if act_nl.size:
            rows.append(sp.csr_matrix(J[act_nl]))
            rhs.append(-c[act_nl])
        if rows:
            M = sp.vstack(rows).tocsr()
            r = np.concatenate(rhs)
            d, z = _solve(ql, g, M, r)
        else:
            d, z = -ql.H_mul(g), np.zeros(0)
        k = act.size if A is not None else 0
        z_lin, z_n = z[:k], z[k:]
        tolz = 1e-12 * (1.0 + (np.abs(z).max() if z.size else 0.0))
        keep_lin = z_lin >= -tolz
        keep_nl = (z_n >= -tolz) | is_eq[act_nl]
        cross = near[(A[near] @ d) > s[near] * (1.0 + 1e-9) + 1e-15] if (A is not None and near.size) else near
        cross = np.setdiff1d(cross, act)
        cross_nl = near_nl[(c[near_nl] + J[near_nl] @ d) > 1e-12 * (1.0 + np.abs(c[near_nl]))] if near_nl.size else near_nl
        cross_nl = np.setdiff1d(cross_nl, act_nl)
        if keep_lin.all() and keep_nl.all() and cross.size == 0 and cross_nl.size == 0:
            settled = True
            break
        act = np.union1d(act[keep_lin], cross)
        act_nl = np.union1d(act_nl[keep_nl], cross_nl)
    if not settled:
        return _qp_step(ql, g, A, s, J, c, is_eq, zcap, warm)
    zfull = np.zeros(len(c))
    zfull[act_nl] = z_n
    return d, act, act_nl, z_lin, zfull


def _qp_step(ql, g, A, s, J, c, is_eq, zcap, warm=None):
    """The step's QP on all rows, by PolyQN's primal-dual interior point (``solve_separable_qp``) with
    the compact L-BFGS metric: faces on a single variable become bounds of ``d``, the other faces
    inequality rows, the nonlinear rows elastic (multipliers in [0, zcap], or [-zcap, zcap] for
    equalities: an l1 QP, always solvable)."""
    from polyqn._dual import solve_separable_qp

    n = len(g)
    ml = A.shape[0] if A is not None else 0
    lo_d, hi_d = np.full(n, -np.inf), np.full(n, np.inf)
    gen = np.arange(0)
    single = np.zeros(ml, bool)
    if ml:
        Ac = sp.csr_matrix(A)
        nnz = np.diff(Ac.indptr)
        single = nnz == 1
        idx1 = np.flatnonzero(single)
        col = Ac.indices[Ac.indptr[idx1]]
        coef = Ac.data[Ac.indptr[idx1]]
        bnd = s[idx1] / np.abs(coef)  # coef * d_col <= s
        up = coef > 0
        np.minimum.at(hi_d, col[up], bnd[up])
        np.maximum.at(lo_d, col[~up], -bnd[~up])
        gen = np.flatnonzero(~single)
    blocks, rhs, lo, hi = [], [], [], []
    if gen.size:
        blocks.append(Ac[gen])
        rhs.append(s[gen])
        lo.append(np.zeros(gen.size))
        hi.append(np.full(gen.size, np.inf))
    blocks.append(sp.csr_matrix(J))
    rhs.append(-c)
    lo.append(np.where(is_eq, -zcap, 0.0))
    hi.append(np.full(len(c), zcap))
    R = sp.vstack(blocks).tocsr()
    W, Minv = ql._factors()[:2]
    W, Mi = (W, Minv) if W.shape[1] else (None, None)
    d, z, zeta, _, ok = solve_separable_qp(g, np.full(n, ql.gamma), lo_d, hi_d, R, np.concatenate(rhs),
                                           np.concatenate(lo), np.concatenate(hi), tol=1e-12, W=W, Mi=Mi)
    zf = np.zeros(ml)
    if ml:
        zf[gen] = z[:gen.size]
        zcol = zeta[col]
        zf[idx1] = np.where(up, np.maximum(zcol, 0.0), np.maximum(-zcol, 0.0)) / np.abs(coef)
        # a face is credited only when its bound is the binding one for that variable
        zf[idx1] *= np.isclose(np.where(up, hi_d[col], -lo_d[col]) * np.abs(coef), s[idx1], rtol=1e-12, atol=0)
    z_nl = z[gen.size:]
    tol = 1e-12 * (1.0 + (np.abs(z).max() if z.size else 0.0))
    act = np.flatnonzero(zf > tol)
    act_nl = np.union1d(np.flatnonzero(is_eq), np.flatnonzero(z_nl > tol))
    return d, act, act_nl, zf[act], z_nl


def _solve(ql, g, M, r, dense_max=4000):
    """argmin g.d + 1/2 d.B d s.t. M d = r (least squares if inconsistent), through the k x k system
    (M H M^T + tau I) z = -M H g - r. With H = h0 I + U K U^T the matrix is formed explicitly and
    factorised when k <= dense_max (exact and fast); otherwise conjugate gradients."""
    import scipy.linalg as sla

    Hg = ql.H_mul(g)
    k, n = M.shape
    MT = M.T.tocsr()
    rn = float(abs(M).power(2).sum(axis=1).max())
    h0, U, K = ql.inverse_factors()
    tau = 1e-10 * max(h0, 1e-300) * rn
    if k <= dense_max:
        Md = M.toarray()
        MU = Md @ U if U.shape[1] else None
        S = h0 * (Md @ Md.T)
        if MU is not None:
            S += MU @ K @ MU.T
        S[np.diag_indices(k)] += tau
        try:
            cf = sla.cho_factor(S, check_finite=False)
            sol = lambda b: sla.cho_solve(cf, b, check_finite=False)  # noqa: E731
        except np.linalg.LinAlgError:
            lu = sla.lu_factor(S, check_finite=False)
            sol = lambda b: sla.lu_solve(lu, b, check_finite=False)  # noqa: E731
    else:
        op = spla.LinearOperator((k, k), matvec=lambda z: M @ ql.H_mul(MT @ z) + tau * z, dtype=float)
        sol = lambda b: spla.cg(op, b, rtol=1e-12, maxiter=20 * k + 100)[0]  # noqa: E731
    z = sol(-(M @ Hg) - r)
    d = -(Hg + ql.H_mul(MT @ z))
    # iterative refinement: the constraints M d = r must hold to round-off (the map bends any
    # residual against the faces, which spoils the linearisation of the nonlinear rows)
    for _ in range(3):
        res = r - M @ d
        if np.abs(res).max() <= 1e-14 * (1.0 + np.abs(r).max()):
            break
        dz = sol(-res)
        z = z + dz
        d = d - ql.H_mul(MT @ dz)
    return d, z
