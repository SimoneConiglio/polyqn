r"""HomeoQN: quasi-Newton on a polytope through the weighted-analytic-centre homeomorphism.

The design is parametrised by normalised weights :math:`\hat w \ge 0` (one per constraint) through the
weighted analytic centre :math:`x(\hat w)`: :math:`A^\top\lambda = 0,\ \lambda_i s_i = \hat w_i`. Every
trial point is :math:`x(\hat w)` for some :math:`\hat w \ge 0`, hence feasible by construction.

The curvature is learnt in x-space (compact L-BFGS). A step :math:`d` in x is carried to the weights by

.. math::  \Delta \hat w = \lambda \circ (-A d),

which keeps :math:`A^\top\lambda = 0` and :math:`\sum \hat w = 1`; so :math:`x(\hat w + \Delta\hat w) = x + d`
**exactly** whenever :math:`x + d \in \operatorname{int} P`. Where the step would cross a face, the weight
of that face is clipped at 0 and the map bends the path along the face: a curvilinear projection given by
the homeomorphism, with an Armijo search along it.

Near-active faces whose weight would decrease are fixed (Bertsekas' projected Newton rule), and the x-step
is the L-BFGS step tangent to them.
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
from center_map import WACMap, as_polytope  # noqa: E402
from polyqn import CompactLBFGS  # noqa: E402


def homeo_qn(prob, keep_act=True, memory=10, max_eval=2000, gtol=1e-8, ftol=1e-9, eps_act=1e-2, pull=1e-9,
             verbose=False, box_radius=10.0, max_box_radius=1e6, ql0=None, cache=None, dtol=0.0):
    """HomeoQN. When the polytope is unbounded, an artificial box of radius box_radius (1 + |x0|_inf)
    is added; if it is active at the end, the run continues from there with a box 100 times wider
    (up to max_box_radius). A tight box keeps the map well conditioned.

    For repeated calls on the same polytope (the inner solves of an augmented Lagrangian), ``ql0`` is a
    quasi-Newton memory to start from (the one returned as ``r["ql"]``, warm start) and ``cache`` a dict
    in which the reduced polytope and its analytic centre are kept between calls. With ``dtol > 0`` the
    run also stops once the predicted decrease -g.d of the quasi-Newton step is below
    ``dtol * max(1, |f|)`` (an inexact solve)."""
    nf_total, hist_all, t0 = 0, [], time.time()
    orig = prob
    prob, c, S = _scaled(prob, None if cache is None else cache.get("S"))
    if cache is not None:
        cache["S"] = S  # the same variables in every call, so that ql0 stays meaningful
    q = prob
    while True:
        r = _homeo_qn(q, keep_act, memory, max_eval - nf_total, gtol, ftol, eps_act, pull, verbose, box_radius,
                      ql0, cache, dtol)
        ql0 = r["ql"]
        nf_total += r["nfev"]
        hist_all += r["hist"]
        if not r["artificial_bound_active"] or box_radius * 100 > max_box_radius or nf_total >= max_eval:
            break
        box_radius *= 100
        q = copy.copy(prob)
        q.x0 = r["x"]
    x = c + S * r["x"]
    r.update(x=x, viol=orig.violation(x), nfev=nf_total, hist=hist_all, time=time.time() - t0)
    return r


def _scaled(prob, S=None):
    """Diagonal change of variables x = S u: S_j = max(1, ub_j - lb_j) when both bounds are finite,
    max(1, 1 + |x0_j|) otherwise (large ranges brought to order one, small ones left alone)."""
    lb, ub = np.asarray(prob.lb, float), np.asarray(prob.ub, float)
    x0 = np.asarray(prob.x0, float)
    fin = np.isfinite(lb) & np.isfinite(ub)
    if S is None:
        S = np.maximum(1.0, np.where(fin, ub - lb, 1.0 + np.abs(x0)))  # only widen, never shrink
    if np.allclose(S, 1.0):
        return prob, np.zeros(prob.n), np.ones(prob.n)
    c = np.zeros(prob.n)
    q = copy.copy(prob)
    Sd = sp.diags(S)
    fg0 = prob.fg

    def fg(u):
        f, g = fg0(S * u)
        return f, S * g

    q.fg = fg
    q.x0 = x0 / S
    q.lb, q.ub = lb / S, ub / S
    if prob.A_ub is not None:
        q.A_ub = sp.csr_matrix(prob.A_ub) @ Sd
    if prob.A_eq is not None:
        q.A_eq = sp.csr_matrix(prob.A_eq) @ Sd
    return q, c, S


def _setup_map(prob, pull=1e-9, box_radius=10.0, cache=None):
    """The weighted-centre map of prob's polytope and the weights of a start pulled inside it.

    Returns a dict: ``prob`` (with any artificial box), ``cm`` (the map, set at the start), ``lift`` and
    ``Z`` (x = x_p + Z y), ``y`` and ``w`` (start and its weights), ``D`` (a length scale), ``R`` and
    ``art_lb``/``art_ub`` (the artificial box); ``single=True`` when the polytope is a point ``xp``.
    """
    import copy

    lb0, ub0 = np.asarray(prob.lb, float), np.asarray(prob.ub, float)
    R = box_radius * (1.0 + np.abs(prob.x0).max())
    art_lb, art_ub = ~np.isfinite(lb0), ~np.isfinite(ub0)
    if art_lb.any() or art_ub.any():
        orig = prob
        prob = copy.copy(prob)
        prob.lb = np.where(art_lb, orig.x0 - R, lb0)
        prob.ub = np.where(art_ub, orig.x0 + R, ub0)
    reuse = cache is not None and not (art_lb.any() or art_ub.any())  # an artificial box moves with x0
    if reuse and "poly" in cache:
        A, b, xp, Z = cache["poly"]
    else:
        A, b, xp, Z = reduce_polytope(prob)
        if reuse:
            cache["poly"] = (A, b, xp, Z)
    if Z is not None and Z.shape[1] == 0:
        # the linear constraints leave a single point
        return dict(single=True, xp=xp, prob=prob)
    lift = (lambda y: xp + Z @ y) if Z is not None else (lambda y: y)
    y0 = np.linalg.lstsq(Z, prob.x0 - xp, rcond=None)[0] if Z is not None else prob.x0.astype(float).copy()
    cm = WACMap(A, b)
    s0 = cm.b - cm.A @ y0
    if s0.min() > 0:  # strictly interior start: no linear programme
        ys = y0
    else:  # pull x0 inside, towards the Chebyshev-like centre of a linear programme
        yc, _ = cm._start()
        sc = cm.b - cm.A @ yc
        th = np.max(np.where(s0 < pull * sc, (pull * sc - s0) / (sc - s0), 0.0))
        ys = y0 + min(th, 1.0) * (yc - y0)
    sy = cm.b - cm.A @ ys
    D = 2.0 * float(np.max(sy)) + 1e-12  # a length scale of P
    # one positive lambda with A^T lambda = 0: the multipliers of the analytic centre (uniform weights)
    if reuse and "centre" in cache:
        xa, lam_c = cache["centre"]
    else:
        xa, lam_c = cm.analytic_centre(ys.copy())
        if reuse:
            cache["centre"] = (xa.copy(), lam_c.copy())
    cm.x, cm.lam = xa, lam_c
    cm._good = (xa.copy(), lam_c.copy(), np.full(cm.m, 1.0 / cm.m))
    # then x(w0) = x0 exactly for w0 = lam_c o s(x0)
    w = lam_c * sy
    cm.x, cm.lam = ys.copy(), lam_c / w.sum()
    w = w / w.sum()

    return dict(single=False, prob=prob, cm=cm, lift=lift, Z=Z, y=ys, w=w, D=D, R=R, art_lb=art_lb,
                art_ub=art_ub)


def _homeo_qn(prob, keep_act, memory, max_eval, gtol, ftol, eps_act, pull, verbose, box_radius, ql0=None,
              cache=None, dtol=0.0):
    # The map needs a bounded polytope: variables without a finite bound get an artificial one at
    # box_radius * (1 + |x0|_inf) from x0 (reported in the result when it is active at the end).
    import copy

    lb0, ub0 = np.asarray(prob.lb, float), np.asarray(prob.ub, float)
    if (prob.A_ub is None or prob.A_ub.shape[0] == 0) and not (np.isfinite(lb0).any() or np.isfinite(ub0).any()):
        return _free_qn(prob, memory=memory, max_eval=max_eval, ftol=min(ftol, 1e-12) if ql0 is None else ftol,
                        ql0=ql0, dtol=dtol)
    S_ = _setup_map(prob, pull, box_radius, cache)
    if S_["single"]:
        t0 = time.time()
        xp = S_["xp"]
        f, _ = S_["prob"].fg(xp)
        return dict(x=xp, f=f, nfev=1, nit=0, viol=S_["prob"].violation(xp), time=time.time() - t0,
                    msg="single feasible point", hist=[f], newton=0, artificial_bound_active=False, ql=ql0)
    prob, cm, lift, Z, ys, w, D, R = (S_[k] for k in ("prob", "cm", "lift", "Z", "y", "w", "D", "R"))
    art_lb, art_ub = S_["art_lb"], S_["art_ub"]
    s0 = cm.b - cm.A @ ys

    nf = [0]
    hist = []
    t0 = time.time()

    def evaluate(wv):
        y = cm(wv)
        f, g = prob.fg(lift(y))
        nf[0] += 1
        hist.append(f)
        g = Z.T @ g if Z is not None else g
        return y.copy(), cm.lam.copy(), cm.s.copy(), f, g

    y, lam, s, f, g = evaluate(w)
    f_first = f
    n = len(y)
    if ql0 is not None and ql0.n == n:
        ql = ql0
    else:
        ql = CompactLBFGS(n, memory=memory, gamma=np.linalg.norm(g) / (0.1 * D) + 1e-300)
    Aa_all = cm.A
    last_step = 0.1 * D
    it = 0
    small = 0
    msg = "max evaluations"
    while nf[0] < max_eval:
        it += 1
        # gradient with respect to the weights (sign tells whether leaving a face lowers f)
        eps_s = eps_act * D
        # the active set is built from the x-step alone (independent of the weights' scaling):
        # near-active faces the step would cross are landed on, those with a negative multiplier released
        act = np.array([], dtype=int) if it == 1 or not keep_act else act[s[act] <= eps_s]
        d, act = _active_step(ql, g, Aa_all, act, s, eps_s)
        if g @ d >= 0:  # not a descent direction: restart the memory
            ql = CompactLBFGS(n, memory=memory, gamma=ql.gamma)
            d, act = _active_step(ql, g, Aa_all, act, s, eps_s)
        if np.all(np.abs(d) <= gtol * (1.0 + np.abs(y))):
            msg = "small step"
            break
        if dtol > 0 and -(g @ d) <= dtol * max(1.0, abs(f)):
            # confirm with a metric-free measure: the projected-gradient step (identity metric)
            dpg, _ = _active_step(CompactLBFGS(n, memory=1, gamma=1.0), g, Aa_all, act.copy(), s, eps_s)
            if np.abs(dpg).max() <= dtol * max(1.0, abs(f)):
                msg = "predicted decrease below dtol"
                break
        dw = lam * (-(cm.A @ d))
        alpha = 1.0
        accepted = False
        for ls_it in range(12):
            if ls_it == 4 and ql.n_pairs > 0:  # the quasi-Newton step is poor: restart from a scaled gradient
                ql = CompactLBFGS(n, memory=memory, gamma=ql.gamma)
                d, act = _active_step(ql, g, Aa_all, act, s, eps_s)
                dw = lam * (-(cm.A @ d))
                alpha = 1.0
            wt = np.maximum(w + alpha * dw, 0.0)
            y1, lam1, s1, f1, g1 = evaluate(wt)
            dec = g @ (y1 - y)
            if f1 <= f + 1e-4 * min(dec, 0.0) and f1 <= f:
                accepted = True
                break
            alpha *= 0.5
            if nf[0] >= max_eval:
                break
        if not accepted:
            msg = "line search failed"
            break
        sx, sy = y1 - y, g1 - g
        ql.update(sx, sy)
        last_step = max(np.abs(sx).max(), 1e-16 * D)
        if verbose:
            print(f"it {it:3d} nf {nf[0]:4d} f {f1:.10g} |act| {act.size} alpha {alpha:.2g} step {last_step:.2e}")
        small = small + 1 if abs(f - f1) <= ftol * max(abs(f), 1e-3 * abs(f_first), 1e-300) else 0
        w, y, lam, s, f, g = wt / wt.sum(), y1, lam1, s1, f1, g1
        if small >= 1:
            msg = "small decrease"
            break
    x = lift(y)
    art = bool(np.any(art_lb & (x <= prob.lb + 1e-6 * R)) or np.any(art_ub & (x >= prob.ub - 1e-6 * R)))
    return dict(x=x, f=f, nfev=nf[0], nit=it, viol=prob.violation(x), time=time.time() - t0, msg=msg,
                hist=hist, newton=cm.newton_total, artificial_bound_active=art, ql=ql)


def _active_step(ql, g, A, act, s, eps_s=None, rounds=12):
    """Landing step on the near-active faces.

    Faces whose multiplier is negative are released; near-active faces that the step would cross are
    added (the step lands on them instead of being bent by the map).
    """
    near = np.flatnonzero(s <= eps_s) if eps_s is not None else np.array([], int)
    d = None
    for _ in range(rounds):
        if act.size == 0:
            d, z = -ql.H_mul(g), np.zeros(0)
        else:
            d, z = _tangent_step(ql, g, A[act], s[act], return_z=True)
        keep = z >= -1e-12 * (1.0 + (np.abs(z).max() if z.size else 0.0))
        cross = near[(A[near] @ d) > s[near] * (1.0 + 1e-9) + 1e-15] if near.size else near
        cross = np.setdiff1d(cross, act)
        if keep.all() and cross.size == 0:
            return d, act
        act = np.union1d(act[keep], cross)
    if near.size == 0:
        return d, act
    # the add/release rule did not settle: solve the step's QP on the near faces exactly
    return _dual_qp(ql, g, A, near, s, act, d)


def _dual_qp(ql, g, A, near, s, act, d0):
    """min g.d + 1/2 d.B d  s.t.  a_i.d <= s_i (i near), with PolyQN's dual solver (dense Cholesky
    active set for moderate sizes, projected quasi-Newton otherwise)."""
    from polyqn._dual import solve_dual

    An = sp.csr_matrix(A[near])
    sn = s[near]
    h0, U, K = ql.inverse_factors()
    z0 = np.zeros(near.size)
    res = solve_dual(g, An, An.T.tocsr(), sn, near.size, h0, U, K, z0,
                     pg_tol=1e-12 * (1.0 + np.abs(g).max()) * (1.0 + np.abs(sn).max()))
    z = res.z
    pos = near[z > 1e-12 * (1.0 + (z.max() if z.size else 0.0))]
    return res.d, pos


def _tangent_step(ql, g, Aa, sa=None, return_z=False):
    """argmin g.d + 1/2 d.B d subject to Aa d = sa: the step lands on the near-active faces
    (CG on Aa H Aa^T)."""
    if Aa is None:
        return -ql.H_mul(g)
    Hg = ql.H_mul(g)
    k = Aa.shape[0]
    tau = 1e-12 * ql.H_mul(np.ones(Aa.shape[1]) / np.sqrt(Aa.shape[1])).__abs__().max() * \
        float(abs(Aa).power(2).sum(axis=1).max() if sp.issparse(Aa) else (Aa**2).sum(axis=1).max())
    op = spla.LinearOperator((k, k), matvec=lambda z: Aa @ ql.H_mul(Aa.T @ z) + tau * z, dtype=float)
    rhs = -(Aa @ Hg) - sa
    z, _ = spla.cg(op, rhs, rtol=1e-10, maxiter=10 * k + 50)
    d = -(Hg + ql.H_mul(Aa.T @ z))
    return (d, z) if return_z else d


def _free_qn(prob, memory=10, max_eval=2000, ftol=1e-9, ql0=None, dtol=0.0):
    """Equalities only: L-BFGS with an Armijo search in y, x = x_p + Z y."""
    from center_map import _eq_only

    xp, Z = _eq_only(prob)
    lift = (lambda y: xp + Z @ y) if Z is not None else (lambda y: y)
    y = np.linalg.lstsq(Z, prob.x0 - xp, rcond=None)[0] if Z is not None else prob.x0.astype(float).copy()
    t0, nf, hist = time.time(), [0], []

    def fg(y):
        f, g = prob.fg(lift(y))
        nf[0] += 1
        hist.append(f)
        return f, (Z.T @ g if Z is not None else g)

    f, g = fg(y)
    if ql0 is not None and ql0.n == len(y):
        ql = ql0
    else:
        ql = CompactLBFGS(len(y), memory=memory, gamma=max(np.linalg.norm(g), 1e-12))
    msg = "max evaluations"
    while nf[0] < max_eval:
        d = -ql.H_mul(g)
        if -(g @ d) <= max(1e-14 * (1.0 + abs(f)), dtol * max(1.0, abs(f))):
            msg = "small decrement"
            break
        a = 1.0
        for _ in range(30):
            y1 = y + a * d
            f1, g1 = fg(y1)
            if f1 <= f + 1e-4 * a * (g @ d):
                break
            a *= 0.5
        else:
            msg = "line search failed"
            break
        ql.update(y1 - y, g1 - g)
        small = abs(f - f1) <= ftol * (1.0 + abs(f))
        y, f, g = y1, f1, g1
        if small:
            msg = "small decrease"
            break
    x = lift(y)
    return dict(x=x, f=f, nfev=nf[0], nit=nf[0], viol=prob.violation(x), time=time.time() - t0, msg=msg,
                hist=hist, newton=0, artificial_bound_active=False, ql=ql)


def reduce_polytope(prob, tol=1e-9):
    """(A, b, x_p, Z) with x = x_p + Z y and {y : A y <= b} full-dimensional.

    Implicit equalities (fixed variables, inequalities tight on the whole feasible set) are found
    by one linear programme, max sum t subject to A y + t <= b, 0 <= t <= 1: rows with t_i = 0 at
    the optimum are tight everywhere. They are moved to the equalities and the null space recomputed.
    """
    from scipy.optimize import linprog

    n = prob.n
    rows, rhs = [], []
    if prob.A_ub is not None and prob.A_ub.shape[0] > 0:
        rows.append(sp.csr_matrix(prob.A_ub))
        rhs.append(np.asarray(prob.b_ub, float))
    I = sp.eye(n, format="csr")
    for sign, bound in ((1.0, prob.ub), (-1.0, prob.lb)):
        fin = np.isfinite(bound)
        if fin.any():
            rows.append(sign * I[fin])
            rhs.append(sign * bound[fin])
    Ax = sp.vstack(rows).tocsr()
    bx = np.concatenate(rhs)
    Ae = np.zeros((0, n)) if prob.A_eq is None else np.asarray(sp.csr_matrix(prob.A_eq).toarray())
    be = np.zeros(0) if prob.A_eq is None else np.asarray(prob.b_eq, float)
    # a strictly interior start proves full dimension: no linear programme then; so does a box with
    # lb < ub and no other row
    pure_box = (prob.A_ub is None or prob.A_ub.shape[0] == 0) and Ae.shape[0] == 0
    if pure_box and np.all(np.asarray(prob.lb, float) < np.asarray(prob.ub, float)):
        tight_lp = False
    elif np.all(Ax @ prob.x0 < bx) and (Ae.shape[0] == 0 or np.abs(Ae @ prob.x0 - be).max() <= 1e-10 * (1 + np.abs(be).max())):
        tight_lp = False
    else:
        tight_lp = True
    for _ in range(3):
        if Ae.shape[0]:
            rn = np.linalg.norm(Ae, axis=1)
            rn = np.where(rn > 0, rn, 1.0)
            Aen, ben = Ae / rn[:, None], be / rn
            # particular solution next to x0 (x0 usually satisfies the equalities to round-off)
            x0 = np.asarray(prob.x0, float)
            xp = x0 - np.linalg.lstsq(Aen, Aen @ x0 - ben, rcond=None)[0]
            _, sv, Vt = np.linalg.svd(Aen)
            r = int((sv > 1e-10 * sv[0]).sum())
            Z = Vt[r:].T
        else:
            xp, Z = np.zeros(n), None
        A = sp.csr_matrix(Ax @ Z) if Z is not None else Ax.tocsr()
        b = bx - Ax @ xp
        if Z is None:
            Z = sp.identity(n, format="csr")  # only used below if implicit equalities appear
        m, k = A.shape
        nrm = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())
        zero = nrm <= 1e-14
        if not tight_lp:
            return A[~zero], b[~zero], (xp if Ae.shape[0] else np.zeros(n)), (Z if Ae.shape[0] else None)
        # homogenised: A y + t <= tau b, 0 <= t <= 1, tau >= 1. Scaling a strictly feasible average
        # point gives t_i = 1 to every row that is not tight everywhere, all at once.
        res = linprog(np.r_[np.zeros(k), -np.ones(m), 0.0],
                      A_ub=sp.hstack([A, sp.eye(m), sp.csr_matrix(-b.reshape(-1, 1))]).tocsr(), b_ub=np.zeros(m),
                      bounds=[(None, None)] * k + [(0.0, 1.0)] * m + [(1.0, None)], method="highs")
        if res.status != 0:
            # numerical trouble in the homogenised form: the plain one, max sum t, A y + t <= b
            res = linprog(np.r_[np.zeros(k), -np.ones(m)], A_ub=sp.hstack([A, sp.eye(m)]).tocsr(), b_ub=b,
                          bounds=[(None, None)] * k + [(0.0, 1.0)] * m, method="highs")
            if res.status != 0:
                raise ValueError("the linear constraints are infeasible")
            res.x = np.r_[res.x, 1.0]
            t = res.x[k:k + m]
            scale_t = np.maximum(1e-300, t.max())
            res.x[k:k + m] = np.where(t > 1e-9 * (1.0 + np.abs(b)), 1.0, 0.0)
        t = res.x[k:k + m]
        tight = (t <= 0.5) & ~zero
        if not tight.any():
            keep = ~zero
            return A[keep], b[keep], (xp if Ae.shape[0] else np.zeros(n)), (Z if Ae.shape[0] else None)
        Ae = np.vstack([Ae, Ax[tight].toarray()])
        be = np.r_[be, bx[tight]]
        Ax, bx = Ax[~tight], bx[~tight]
    raise ValueError("implicit equalities not resolved")


def _is_bounded(prob, seed=0):
    """No recession direction: max +-c.d over {A_ub d <= 0, bound signs, A_eq d = 0, |d| <= 1} is 0
    for a random c (a non-zero recession cone gives a positive value with probability one)."""
    from scipy.optimize import linprog

    n = prob.n
    lb = np.where(np.isfinite(prob.lb), -1.0, -1.0)
    bnds = [(0.0 if np.isfinite(prob.lb[j]) else -1.0, 0.0 if np.isfinite(prob.ub[j]) else 1.0) for j in range(n)]
    A_ub = None if prob.A_ub is None or prob.A_ub.shape[0] == 0 else sp.csr_matrix(prob.A_ub)
    A_eq = None if prob.A_eq is None or prob.A_eq.shape[0] == 0 else sp.csr_matrix(prob.A_eq)
    c = np.random.default_rng(seed).normal(size=n)
    for sign in (1.0, -1.0):
        res = linprog(-sign * c, A_ub=A_ub, b_ub=None if A_ub is None else np.zeros(A_ub.shape[0]),
                      A_eq=A_eq, b_eq=None if A_eq is None else np.zeros(A_eq.shape[0]), bounds=bnds, method="highs")
        if res.status != 0 or -res.fun > 1e-9 * np.abs(c).sum():
            return False
    return True
