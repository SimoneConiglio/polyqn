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


def homeo_qn(prob, keep_act=True, memory=10, max_eval=2000, gtol=1e-8, ftol=1e-9, eps_act=1e-2, pull=1e-3,
             verbose=False):
    A, b, xp, Z = as_polytope(prob)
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
    cm.x, cm.lam = ys.copy(), np.full(cm.m, 1.0 / cm.m) / sy
    cm(np.ones(cm.m))
    lam_c = cm.lam
    # then x(w0) = x0 exactly for w0 = lam_c o s(x0)
    w = lam_c * sy
    cm.x, cm.lam = ys.copy(), lam_c / w.sum()
    w = w / w.sum()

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
    n = len(y)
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
        if np.abs(d).max() <= gtol * (1.0 + np.abs(y).max()) * D:
            msg = "small step"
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
        small = small + 1 if abs(f - f1) <= ftol * (1.0 + abs(f)) else 0
        w, y, lam, s, f, g = wt / wt.sum(), y1, lam1, s1, f1, g1
        if small >= 1:
            msg = "small decrease"
            break
    x = lift(y)
    return dict(x=x, f=f, nfev=nf[0], nit=it, viol=prob.violation(x), time=time.time() - t0, msg=msg,
                hist=hist, newton=cm.newton_total)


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
    return d, act


def _tangent_step(ql, g, Aa, sa=None, return_z=False):
    """argmin g.d + 1/2 d.B d subject to Aa d = sa: the step lands on the near-active faces
    (CG on Aa H Aa^T)."""
    if Aa is None:
        return -ql.H_mul(g)
    Hg = ql.H_mul(g)
    k = Aa.shape[0]
    op = spla.LinearOperator((k, k), matvec=lambda z: Aa @ ql.H_mul(Aa.T @ z), dtype=float)
    rhs = -(Aa @ Hg) - sa
    z, _ = spla.cg(op, rhs, rtol=1e-10, maxiter=10 * k + 50)
    d = -(Hg + ql.H_mul(Aa.T @ z))
    return (d, z) if return_z else d
