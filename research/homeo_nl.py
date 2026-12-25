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
from polyqn import CompactLBFGS as _CompactLBFGS  # noqa: E402

class CompactLBFGS(_CompactLBFGS):
    """Scale gamma = s.y / s.s, the curvature along the step, instead of y.y / s.y, that of the stiffest
    direction (on the L-bracket it stays at 1e5 and more, and every step is tiny). Powell's damping alone
    would divide it by five at each step of negative curvature: it is kept above a tenth of |y| / |s|, y
    before damping. ``floor`` (|g| over the longest step allowed) keeps the metric from being flatter
    than any step could use: the step's QP is then almost a linear programme, solved less accurately."""

    floor = 0.0

    def update(self, s, y):
        if not super().update(s, y):
            return False
        s, yd = self._S[-1], self._Y[-1]
        ss = float(s @ s)
        self.gamma = max(float(s @ yd) / ss, 0.1 * float(np.linalg.norm(y)) / ss ** 0.5, self.floor)
        self._cache = None
        return True



class _Jac:
    """The constraint Jacobian at a point, in the variables y (x = x_p + Z y).

    Dense mode: the matrix. Matrix-free mode (``nl`` has ``jvp`` and ``vjp``): products J v and J^T z,
    and explicit rows computed on demand (one batch of adjoint right-hand sides) and cached: only the
    rows of the active set are ever formed.
    """

    def __init__(self, m, n, mat=None, nl=None, x=None, Z=None):
        self.m, self.n, self.mat, self.nl, self.x, self.Z = m, n, mat, nl, x, Z
        self._rows = {}

    def mv(self, v):
        if self.mat is not None:
            return self.mat @ v
        return np.asarray(self.nl.jvp(self.x, self.Z @ v if self.Z is not None else v), float)

    def rmv(self, z):
        if self.mat is not None:
            return self.mat.T @ z
        if not np.any(z):
            return np.zeros(self.n)
        gx = np.asarray(self.nl.vjp(self.x, z), float)
        return self.Z.T @ gx if self.Z is not None else gx

    def rows(self, idx):
        idx = np.asarray(idx, int)
        if self.mat is not None:
            return self.mat[idx]
        new = np.array([i for i in idx if i not in self._rows], int)
        if new.size:
            E = np.zeros((self.m, new.size))
            E[new, np.arange(new.size)] = 1.0
            G = np.asarray(self.nl.vjp(self.x, E), float)  # n_x x k
            if self.Z is not None:
                G = self.Z.T @ G
            for j, i in enumerate(new):
                self._rows[int(i)] = G[:, j]
        return np.array([self._rows[int(i)] for i in idx]).reshape(idx.size, self.n)


class _Identity:
    """No linear inequality: x = y, every point allowed."""

    def __init__(self, n):
        self.n, self.m = n, 0
        self.A = sp.csr_matrix((0, n))


def homeo_nl(prob, cons, memory=10, max_eval=3000, ftol=1e-10, ctol=1e-8, eps_act=1e-2, box_radius=1e3,
             verbose=False, tol=1e-9, stall=None):
    """``prob``: a Problem with the linear constraints. ``cons``: function x -> (c, J, is_eq) of the
    nonlinear constraints (c_eq = 0, c_ineq <= 0), or a matrix-free object with ``c(x)``,
    ``jvp(x, v) = J v``, ``vjp(x, W) = J^T W`` (W a vector or an m x k matrix) and ``is_eq``: then the
    Jacobian is never formed, only its rows in the active set (see :class:`_Jac`).

    Stops when the predicted decrease of the merit is below ``tol (1 + |merit|)`` at a point whose
    nonlinear violation is below ``ctol``; also when the merit gains less than ``ftol`` in relative
    value, or the step vanishes, under the same violation.

    Every such stop is confirmed with a fresh metric (|g|/L I, no pairs): refused, and the iterations
    restarted from that metric, if its step still predicts a decrease above ``1000 tol``.

    ``stall = (rtol, window, vmax)`` adds an engineering stop for costly problems: the objective varied
    by less than ``rtol`` (relative) over the last ``window`` iterations, feasible or not, and the
    current violation is at most ``vmax``, and a restart from a fresh metric gained less than ``rtol``
    too. (A loose ``tol`` is no substitute: the predicted decrease
    can be small at one isolated iterate, far from the end. Nor is the best feasible value: it stands
    still while the iterates make progress through slightly infeasible points.)"""
    kw = dict(memory=memory, ftol=ftol, ctol=ctol, eps_act=eps_act, box_radius=box_radius, verbose=verbose, tol=tol,
              stall=stall)
    r = _homeo_nl(prob, cons, max_eval=max_eval, **kw)
    # ended infeasible (stationary point of the violation, often a symmetric one): two more attempts, from
    # the end point then from x0, moved at random by a tenth of their size (fixed seed)
    rng = np.random.default_rng(0)
    for x in (r["x"], np.asarray(prob.x0, float)):
        if r["viol_nl"] <= max(1e-6, ctol) or r["nfev"] >= max_eval or r["msg"].startswith("stalled"):
            break
        p = copy.copy(prob)
        p.x0 = np.clip(x + 0.1 * rng.uniform(-1.0, 1.0, len(x)) * (1.0 + np.abs(x)), prob.lb, prob.ub)
        q = _homeo_nl(p, cons, max_eval=max_eval - r["nfev"], **kw)
        total = {k: r[k] + q[k] for k in ("nfev", "nit", "hist", "time")}
        r = {**(q if q["viol_nl"] < r["viol_nl"] else r), **total}
    return r


def _homeo_nl(prob, cons, memory, max_eval, ftol, ctol, eps_act, box_radius, verbose, tol, stall):
    matfree = hasattr(cons, "jvp")
    # bounds of 1e10 and more stand for "none" (CUTEst); kept as faces, they make D of that size, and
    # the slack eps / lambda the map keeps on every face, of the order of 1e-12 D, visible
    lb0 = np.where(np.asarray(prob.lb, float) <= -1e10, -np.inf, prob.lb)
    ub0 = np.where(np.asarray(prob.ub, float) >= 1e10, np.inf, prob.ub)
    if np.any(lb0 != prob.lb) or np.any(ub0 != prob.ub):
        prob = copy.copy(prob)
        prob.lb, prob.ub = lb0, ub0
    has_lin_ineq = (prob.A_ub is not None and prob.A_ub.shape[0] > 0) or np.isfinite(lb0).any() or np.isfinite(ub0).any()
    art_lb, art_ub = ~np.isfinite(lb0), ~np.isfinite(ub0)
    if has_lin_ineq and (art_lb.any() or art_ub.any()) and not _is_bounded(prob):
        R = box_radius + 10.0 * np.abs(prob.x0).max()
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
        cm = WACMap(A, b, eps=1e-13)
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

    def evaluate(wv, ytrial=None, guess=None):
        if A is not None:
            # lambda o s = wv + eps up to a common factor: w = lambda o (b - A y) - eps gives y back exactly
            wt = wv + cm.eps
            if guess is not None and np.all(cm.b - cm.A @ guess[0] > 0):
                # the straight point is inside: with the same lambda it solves the map's equations, the
                # Newton iterations start converged (their stopping test leaves errors of 1e-12 / lambda)
                cm.x, cm.lam = guess[0], guess[1] / wt.sum()
            y = cm.at(wt / wt.sum()).copy()
            lam, s = cm.lam.copy(), cm.s.copy()
        else:
            y, lam, s = ytrial.copy(), None, None
        x = lift(y)
        f, g = prob.fg(x)
        nf[0] += 1
        hist.append(f)
        if matfree:
            c = np.asarray(cons.c(x), float)
            return y, lam, s, f, liftT(g), c, _Jac(len(c), len(y), nl=cons, x=x, Z=Zm), cons.is_eq
        c, J, is_eq = cons(x)
        Jy = J @ Zm if Zm is not None else J
        Jy = np.atleast_2d(Jy)
        return y, lam, s, f, liftT(g), c, _Jac(len(c), len(y), mat=Jy), is_eq

    y, lam, s, f, g, c, J, is_eq = evaluate(w, y0)
    n = len(y)
    mnl = len(c)
    rho = np.zeros(mnl)
    z_nl = np.zeros(mnl)
    # B0 = |g| / L I: a first step of length L = max(1, D / 10): unit length as in PolyQN, longer when the
    # polytope is large (D / 10 alone made the first steps too short on small or unbounded domains)

    def step_max(y):
        """Longest step tried: with a flat metric (few pairs, negative curvature) the step has no other limit."""
        return 10.0 * (1.0 + np.abs(y).max())

    gn = float(np.linalg.norm(g))
    ql = CompactLBFGS(n, memory=memory, gamma=gn / min(max(1.0, 0.1 * D), step_max(y)) if gn > 1e-12 else 1.0)
    gamma0, restarts, small_msg = ql.gamma, 0, None
    act = np.array([], dtype=int)
    act_nl = np.flatnonzero(is_eq)
    msg = "max evaluations"
    it = 0

    def viol_of(c):
        return np.where(is_eq, np.abs(c), np.maximum(c, 0.0))

    def merit(f, c):
        return f + rho @ viol_of(c)

    warm = {"delta": 0.1 * D}  # trust radius of the elastic QP (Fletcher's Sl1QP), flag of its use
    warm["mu"] = warm["mu0"] = _initial_cap(g, J, c, is_eq)
    # as theta_max in filter methods: with weights still too small the merit can fall without bound along
    # a growing violation, and no later increase of the weights brings the iterates back
    v_cap = 10.0 * max(1.0, float(viol_of(c).max(initial=0.0)))
    short = 0  # successive short steps
    f_hist, f_stall = [], None  # objective of the iterates, value at the last plateau (``stall``)
    ref_hist = []  # last merit values, for the non-monotone (Grippo-Lampariello-Lucidi) test
    while nf[0] < max_eval:
        it += 1
        eps_s = eps_act * D
        if A is not None:
            act = act[s[act] <= eps_s]
            # the map keeps every slack above eps / lambda (weight 0): the step aims at that reachable
            # face, not at slack 0, otherwise the shortfall comes back as a violation of the nonlinear rows
            sr = np.maximum(s - cm.eps / lam, 0.0)
        else:
            sr = None
        near_nl = np.flatnonzero(is_eq | (c >= -eps_act * (1.0 + np.abs(c))))
        act_nl = np.union1d(np.flatnonzero(is_eq), np.intersect1d(act_nl, near_nl))
        all_nl = np.arange(mnl)  # the step may add any row whose linearisation it crosses
        d, act, act_nl, z_lin, z_nl = _steered_step(ql, g, cm.A if A is not None else None, act, sr, eps_s, J, c, is_eq,
                                            act_nl, all_nl, warm, ctol)
        # Powell's merit weights
        rho = np.maximum(2.0 * np.abs(z_nl), 0.5 * (rho + 2.0 * np.abs(z_nl)))
        v = viol_of(c)
        phi = f + rho @ v
        vlin = viol_of(c + J.mv(d)) if warm.get("fallback") else 0.0  # what the elastic step leaves
        dphi = g @ d - rho @ (v - vlin)
        if dphi >= 0:
            ql = CompactLBFGS(n, memory=memory, gamma=ql.gamma)
            d, act, act_nl, z_lin, z_nl = _steered_step(ql, g, cm.A if A is not None else None, act, sr, eps_s, J, c, is_eq,
                                                act_nl, all_nl, warm, ctol)
            rho = np.maximum(2.0 * np.abs(z_nl), rho)
            phi = f + rho @ v
            vlin = viol_of(c + J.mv(d)) if warm.get("fallback") else 0.0
            dphi = g @ d - rho @ (v - vlin)
        stop = small_msg
        if np.abs(d).max() <= 1e-10 * (1.0 + np.abs(y).max()) and v.max(initial=0.0) <= ctol:
            stop = "small step"
        elif v.max(initial=0.0) <= ctol and abs(dphi) <= tol * (1.0 + abs(phi)):
            stop = "converged (predicted decrease at round-off)"
        small_msg = None
        if stop is not None:
            if ql.n_pairs == 0 and ql.gamma <= gamma0 or restarts >= 5:
                msg = stop
                break
            # confirm with a fresh metric and weights: a secant metric that has blown up makes every step
            # tiny and looks like convergence. No evaluation, one more step computation. The cap stays: the
            # point is feasible, and a cap below its multipliers would predict a gain at any solution.
            q0 = CompactLBFGS(n, memory=memory, gamma=gamma0)
            d0, act0, nl0, zl0, z0 = _steered_step(q0, g, cm.A if A is not None else None, act, sr, eps_s, J, c,
                                                   is_eq, act_nl, all_nl, warm, ctol)
            vlin = viol_of(c + J.mv(d0)) if warm.get("fallback") else 0.0
            rho0 = 2.0 * np.abs(z0)
            dphi0 = g @ d0 - rho0 @ (v - vlin)
            if abs(dphi0) <= 1e3 * tol * (1.0 + abs(phi)):
                msg = stop
                break
            restarts += 1
            ql, d, act, act_nl, z_lin, z_nl = q0, d0, act0, nl0, zl0, z0
            rho = rho0
            phi, dphi = f + rho @ v, dphi0
            ref_hist = []
        zs = _secant_multipliers(ql, g, cm.A if A is not None else None, act, J, act_nl, is_eq, z_nl)
        Jtz_old = J.rmv(zs)  # before any trial point (matrix-free: the current factorisation)
        t = step_max(y) / max(np.abs(d).max(), 1e-300)
        if t < 1.0:
            d, dphi = t * d, t * dphi  # the model of the merit is convex: at least that decrease
        dw = lam * (-(cm.A @ d)) if A is not None else None
        alpha, accepted, soc_done = 1.0, False, False
        dcur, dwcur = d, dw
        for ls_it in range(10 if ql.n_pairs > 0 else 30):
            if A is not None:
                w_try = np.maximum(w + alpha * dwcur, 0.0)
                trial = evaluate(w_try, guess=(y + alpha * dcur, lam))
            else:
                w_try = None
                trial = evaluate(None, y + alpha * dcur)
            y1, lam1, s1, f1, g1, c1, J1, _ = trial
            m1 = merit(f1, c1)
            if not viol_of(c1).max(initial=0.0) <= max(v_cap, v.max(initial=0.0)):
                m1 = np.inf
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
            if nf[0] >= max_eval or alpha * abs(dphi) <= 1e-15 * (1.0 + abs(phi)):
                break  # budget spent, or the gain sought is below rounding
            if ls_it == 0:
                m1_plain = m1
            if ls_it == 0 and not soc_done and act_nl.size:
                # second-order correction (Maratos effect): restore the active nonlinear rows at the
                # trial point with a minimum-norm step that keeps the active linear rows fixed
                soc_done = True
                rows, rhs = [], []
                if A is not None and act.size:
                    rows.append(cm.A[act])
                    rhs.append(np.zeros(act.size))
                Ja = J.rows(act_nl)  # cached in the step
                rows.append(sp.csr_matrix(Ja))
                rhs.append(-(c1[act_nl] - Ja @ (y1 - y) - c[act_nl]) - c[act_nl] - Ja @ d)
                d2, _ = _solve(ql, np.zeros(n), sp.vstack(rows).tocsr(), np.concatenate(rhs))
                if np.all(np.isfinite(d2)) and np.abs(d2).max() <= np.abs(d).max():
                    dcur = d + d2
                    dwcur = lam * (-(cm.A @ dcur)) if A is not None else None
                    continue
            if dcur is not d:
                # the corrected full step failed too: backtrack along the step itself (d + d2 is a
                # correction of the full step, not a descent direction of the merit)
                dcur, dwcur = d, dw
                m1 = m1_plain  # the merit of the uncorrected full step, evaluated first
            # quadratic interpolation of the merit along the step, safeguarded in [0.1, 0.5]
            den = 2.0 * (m1 - phi - min(dphi, 0.0) * alpha)
            q = -min(dphi, 0.0) * alpha / den if den > 0 else 0.5  # m1 infinite: 0, hence 0.1
            alpha *= max(0.1, min(0.5, q))
        if not accepted:
            if ql.n_pairs > 0 and nf[0] < max_eval:
                # the quasi-Newton step was poor: restart the memory (scaled gradient metric) and retry
                ql = CompactLBFGS(n, memory=memory, gamma=ql.gamma)
                continue
            if ql.gamma > gamma0 and restarts < 5 and nf[0] < max_eval:
                # scaling, cap and weights may be inflated too: once more from their initial values
                restarts += 1
                ql, warm["mu"], rho, ref_hist = CompactLBFGS(n, memory=memory, gamma=gamma0), warm["mu0"], 0.0 * rho, []
                continue
            msg = "converged (no further decrease, feasible)" if v.max(initial=0.0) <= ctol else "line search failed"
            break
        if warm.get("fallback"):
            # the line search globalises; the radius only keeps the elastic step where the
            # linearisations hold: it grows after a full step (with or without the second-order
            # correction), shrinks to the accepted length otherwise, never below 1e-3 D
            if alpha == 1.0:
                warm["delta"] = min(2.0 * warm["delta"], 10.0 * D)
            else:
                warm["delta"] = max(np.abs(y1 - y).max(), 1e-3 * D)
        # Lagrangian-gradient difference (the linear constraints cancel)
        sx = y1 - y
        sy_ = (g1 + J1.rmv(zs)) - (g + Jtz_old)
        ql.floor = float(np.linalg.norm(g1)) / step_max(y1)
        ql.update(sx, sy_)
        short = short + 1 if alpha < 0.1 else 0
        if short >= 3:  # the memory describes a region the iterates have left: forget it, keep the scale
            ql, short = CompactLBFGS(n, memory=memory, gamma=ql.gamma), 0
        phi1 = merit(f1, c1)
        ref_hist.append(phi)
        if verbose:
            print(f"it {it:3d} nf {nf[0]:4d} f {f1:.10g} viol {viol_of(c1).max(initial=0):.1e} "
                  f"|act| {act.size}+{act_nl.size} alpha {alpha:.2g}")
        small = abs(phi - phi1) <= ftol * (1.0 + abs(phi)) and viol_of(c1).max(initial=0.0) <= ctol
        if A is not None:
            w = np.maximum(lam1 * s1 - cm.eps, 0.0)  # the weights of the point the map returned
        y, lam, s, f, g, c, J = y1, lam1, s1, f1, g1, c1, J1
        small_msg = "small decrease" if small else None  # confirmed at the next step
        if stall is not None:
            rtol, window, vmax = stall
            f_hist.append(f)
            recent = f_hist[-window - 1:]
            if len(recent) == window + 1 and viol_of(c).max(initial=0.0) <= vmax \
                    and max(recent) - min(recent) <= rtol * abs(f):
                if f_stall is not None and f_stall - f <= rtol * abs(f):
                    msg = "stalled (objective steady over the window, twice)"
                    break
                # first plateau, or progress since the last one: restart from a fresh metric, cap and
                # weights (a spoiled metric gives tiny steps, hence a plateau); stop if it does not help
                f_stall, f_hist = f, []
                ql, warm["mu"], rho, ref_hist = CompactLBFGS(n, memory=memory, gamma=gamma0), warm["mu0"], 0.0 * rho, []
    x = lift(y)
    return dict(x=x, f=f, nfev=nf[0], nit=it, viol_nl=float(viol_of(c).max(initial=0.0)),
                viol_lin=prob.violation(x), time=time.time() - t0, msg=msg, hist=hist)


def _initial_cap(g, J, c, is_eq, sample=10):
    """First cap on the nonlinear multipliers (PolyQN's rule): 10 |g| over the median norm of the rows,
    here of the ``sample`` rows nearest to activity or most violated (a matrix-free J gives rows one
    by one)."""
    if len(c) == 0:
        return 1.0
    idx = np.sort(np.argsort(np.where(is_eq, -np.abs(c), -c), kind="stable")[:sample])
    nr = np.linalg.norm(np.asarray(J.rows(idx)), axis=1)
    ref = np.median(nr[nr > 0]) if np.any(nr > 0) else 1.0
    return max(1.0, 10.0 * float(np.linalg.norm(g)) / float(ref))


def _secant_multipliers(ql, g, A, act, J, act_nl, is_eq, z_nl):
    """Multipliers of the nonlinear rows for the secant pair.

    Those of the step hold a term (J H J^T)^-1 c that repairs the violation, proportional to the metric B.
    In y it makes the next B grow, hence the next multipliers: gamma went from 1 to 1e12 in some ten
    iterations on the L-bracket. When they exceed ten times those of the same active rows with c = 0
    (independent of the scale of B), the latter are used."""
    zm = np.abs(z_nl).max(initial=0.0)
    if act_nl.size == 0 or zm == 0.0:
        return z_nl
    rows = [A[act]] if A is not None and act.size else []
    rows.append(sp.csr_matrix(J.rows(act_nl)))
    M = sp.vstack(rows).tocsr()
    _, z = _solve(ql, g, M, np.zeros(M.shape[0]))
    zn = z[-act_nl.size:]
    zn = np.where(is_eq[act_nl], zn, np.maximum(zn, 0.0))
    if not np.all(np.isfinite(zn)) or zm <= 10.0 * np.abs(zn).max():
        return z_nl
    out = np.zeros(len(z_nl))
    out[act_nl] = zn
    return out


def _steered_step(ql, g, A, act, s, eps_s, J, c, is_eq, act_nl, near_nl, warm, ctol):
    """:func:`_step` with the cap on the nonlinear multipliers raised only when it pays (penalty
    steering, as in PolyQN): a multiplier at its cap with its linearised row still violated raises the
    cap tenfold, unless the larger cap no longer reduces the linearised violation (inconsistent
    linearisations, or a step held by the trust box): then the previous cap and step are kept.

    A cap that is large from the start (1e6 before) puts multipliers of that size in the secant pairs
    and in the merit weights while the linearisations are inconsistent; both then take tens of
    iterations to come back to scale."""
    prev = None
    while True:
        out = _step(ql, g, A, act, s, eps_s, J, c, is_eq, act_nl, near_nl, zcap=warm["mu"], warm=warm)
        if not warm["fallback"]:
            return out
        cl = c + J.mv(out[0])
        vl = np.where(is_eq, np.abs(cl), np.maximum(cl, 0.0))
        if prev is not None and vl.sum() > 0.9 * prev[1]:
            warm["mu"] = prev[2]
            return prev[0]
        capped = np.any((np.abs(out[4]) >= warm["mu"] * (1.0 - 1e-6)) & (vl > 1e-3 * ctol))
        if not capped or warm["mu"] >= 1e6 * warm["mu0"]:
            return out
        prev = (out, vl.sum(), warm["mu"])
        warm["mu"] *= 10.0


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
    if J.mat is None:
        # matrix-free (large problems): each round costs a dense factorisation and new Jacobian rows,
        # and the interior-point QP is robust: hand over to it early
        rounds = min(rounds, 3)
    if warm is not None:
        warm["fallback"] = False
    for _ in range(rounds):
        if act.size + act_nl.size > len(g):
            break  # more active rows than variables (opposite faces collected over rounds): the QP decides
        rows, rhs = [], []
        if A is not None and act.size:
            rows.append(A[act])
            rhs.append(s[act])
        if act_nl.size:
            rows.append(sp.csr_matrix(J.rows(act_nl)))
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
        cross_nl = near_nl[(c[near_nl] + J.mv(d)[near_nl]) > 1e-12 * (1.0 + np.abs(c[near_nl]))] if near_nl.size else near_nl
        cross_nl = np.setdiff1d(cross_nl, act_nl)
        if keep_lin.all() and keep_nl.all() and cross.size == 0 and cross_nl.size == 0:
            settled = np.abs(z_n).max(initial=0.0) <= zcap  # beyond the cap: the elastic QP
            break
        act = np.union1d(act[keep_lin], cross)
        act_nl = np.union1d(act_nl[keep_nl], cross_nl)
    if not settled:
        return _qp_step(ql, g, A, s, J, c, is_eq, zcap, warm, eps_s)
    zfull = np.zeros(len(c))
    zfull[act_nl] = z_n
    return d, act, act_nl, z_lin, zfull


def _qp_step(ql, g, A, s, J, c, is_eq, zcap, warm=None, eps_s=None, rel=None, sig=None):
    """The step's QP on all rows, by PolyQN's primal-dual interior point (``solve_separable_qp``) with
    the compact L-BFGS metric: faces on a single variable become bounds of ``d``, the other faces
    inequality rows, the nonlinear rows elastic (multipliers in [0, zcap], or [-zcap, zcap] for
    equalities: an l1 QP, always solvable)."""
    from polyqn._dual import solve_separable_qp

    n = len(g)
    if warm is not None:
        warm["fallback"] = True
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
    # trust region |d_i| <= delta: the elastic step follows the linearisations only where they hold
    delta = warm.get("delta", np.inf) if warm is not None else np.inf
    lo_d, hi_d = np.maximum(lo_d, -delta), np.minimum(hi_d, delta)
    blocks, rhs, lo, hi = [], [], [], []
    if gen.size:
        blocks.append(Ac[gen])
        rhs.append(s[gen])
        lo.append(np.zeros(gen.size))
        hi.append(np.full(gen.size, np.inf))
    # dense Jacobian: every row; matrix-free: the rows near activity only (the others cannot bind
    # unless the step is long, and are caught below: the QP is then solved again with them). With more
    # general linear rows than variables the QP is n x n whatever the number of nonlinear rows taken: the
    # margin of the choice follows what the last steps needed. Otherwise more rows cost more than a new solve
    wide = J.mat is None and warm is not None and gen.size > n
    if rel is None:
        margin = warm.get("margin", 1e-2) if wide else 1e-2
        rel = np.arange(len(c)) if J.mat is not None else np.flatnonzero(is_eq | (c >= -margin * (1.0 + np.abs(c))))
        if wide:
            warm["margin"] = max(1e-2, 0.7 * margin)
    blocks.append(sp.csr_matrix(J.rows(rel)))
    rhs.append(-c[rel])
    lo.append(np.where(is_eq[rel], -zcap, 0.0))
    hi.append(np.full(rel.size, zcap))
    R = sp.vstack(blocks).tocsr()
    W, Minv = ql._factors()[:2]
    W, Mi = (W, Minv) if W.shape[1] else (None, None)
    # scaling: rows of unit norm, d in units of its expected length, objective of order one. The interior
    # point stops on absolute residuals relative to its largest datum, lost on badly scaled problems
    rn = np.sqrt(np.asarray(R.multiply(R).sum(axis=1)).ravel())
    rn = np.where(rn > 0, rn, 1.0)
    rhs, lo, hi = np.concatenate(rhs), np.concatenate(lo), np.concatenate(hi)
    gn = float(np.linalg.norm(g))
    if sig is None:
        sig = max(gn / ql.gamma, float(np.max(-rhs / rn, initial=0.0)), 1e-300)
        if J.mat is None and warm is not None and "dm" in warm:
            sig = min(sig, 10.0 * warm["dm"])  # from the length of the last step, instead of a second solve
    Rs = (sp.diags(1.0 / rn) @ R).tocsr()
    best = None
    for k in range(3):
        if k:  # rows out of reach (|R_i d| <= |d|, rows of norm 1): their huge slack is the scale of the
            # interior point's residuals; limited to a value still out of reach
            rhs = np.where(lo < 0.0, rhs, np.minimum(rhs, 1e2 * n ** 0.5 * sig * rn))
        U = gn * sig + ql.gamma * sig ** 2
        fz = U / (sig * rn)  # z = fz z_scaled
        q = Rs, rhs / (rn * sig), lo / fz, hi / fz
        for aug in (False, True):
            d, z, zeta, _, ok = solve_separable_qp(
                g * (sig / U), np.full(n, ql.gamma * sig ** 2 / U), lo_d / sig, hi_d / sig, *q, tol=1e-12, W=W,
                Mi=Mi * (sig ** 2 / U) if Mi is not None else None, augmented=aug)
            if ok or n + len(rhs) > 600:
                break  # else: nearly dependent active rows, the normal equations have lost their accuracy
        d, bad = _refine(ql, d, z, zeta, lo_d / sig, hi_d / sig, *q)
        dm = float(np.abs(d).max())
        if best is None or bad * sig < best[0]:
            best = (bad * sig, d, z, zeta, sig, U, fz)
        if J.mat is None and dm > 1e2:
            sig *= dm  # much longer than expected
            continue
        if dm > 1e-2 or dm == 0.0:
            break
        sig *= 2.0 * dm  # much shorter than expected: its digits are lost in the residual, solve again at its scale
    _, d, z, zeta, sig, U, fz = best
    d, z, zeta = np.clip(d * sig, lo_d, hi_d), z * fz, zeta * (U / sig)
    if warm is not None and np.abs(d).max() > 0.0:
        warm["dm"] = float(np.abs(d).max())
    zf = np.zeros(ml)
    if ml:
        zf[gen] = z[:gen.size]
        zcol = zeta[col]
        zf[idx1] = np.where(up, np.maximum(zcol, 0.0), np.maximum(-zcol, 0.0)) / np.abs(coef)
        # a face is credited only when its bound is the binding one for that variable
        zf[idx1] *= np.isclose(np.where(up, hi_d[col], -lo_d[col]) * np.abs(coef), s[idx1], rtol=1e-12, atol=0)
    z_nl = np.zeros(len(c))
    z_nl[rel] = z[gen.size:]
    tol = 1e-12 * (1.0 + (np.abs(z).max() if z.size else 0.0))
    act = np.flatnonzero(zf > tol)
    act_nl = np.union1d(np.flatnonzero(is_eq), np.flatnonzero(z_nl > tol))
    if rel.size < len(c):
        # rows left out of the QP: one J d checks them all; any the step violates joins the QP
        cd = c + J.mv(d)
        bad = np.setdiff1d(np.flatnonzero(cd > 1e-12 * (1.0 + np.abs(c))), rel)
        if bad.size:
            if wide:  # with the rows close to activity after this step, the next to be crossed
                need = -c[bad] / (1.0 + np.abs(c[bad]))
                warm["margin"] = max(warm["margin"], float(np.quantile(need, 0.9)))
                bad = np.union1d(bad, np.flatnonzero(cd >= -1e-2 * (1.0 + np.abs(c))))
            return _qp_step(ql, g, A, s, J, c, is_eq, zcap, warm, eps_s, np.union1d(rel, bad), sig)
    return d, act, act_nl, zf[act], z_nl


def _refine(ql, d, z, zeta, lo_d, hi_d, R, r, lo, hi):
    """Remove the residual the interior point leaves on the active rows (scaled QP of :func:`_qp_step`).

    That residual is relative to the largest datum of the QP; on badly scaled problems it stays far above
    the violation aimed at. The active rows and bounds are those whose multiplier exceeds their slack (the
    product of the two is the barrier parameter); the smallest correction in the metric puts them exactly
    at their limit. It is kept if the largest violation decreases. Elastic rows at their cap are violated
    on purpose and left alone. Returns the step and its largest violation."""
    n = len(d)
    free = (z < hi * (1.0 - 1e-6)) & ((z > lo * (1.0 - 1e-6)) | (lo == 0.0))
    eq = lo < 0.0

    def worst(x):
        v = R @ x - r
        return np.where(eq, np.abs(v), v)[free].max(initial=0.0)

    w0 = worst(d)
    dist = np.where(zeta > 0, hi_d - d, d - lo_d)
    fix = np.flatnonzero(np.abs(zeta) > dist)
    rows = np.flatnonzero(free & (eq | (z > r - R @ d)))
    if w0 == 0.0 or rows.size + fix.size == 0:
        return d, w0
    M = sp.vstack([sp.csr_matrix((np.ones(fix.size), (np.arange(fix.size), fix)), shape=(fix.size, n)), R[rows]]).tocsr()
    res = np.concatenate([np.where(zeta > 0, hi_d, lo_d)[fix] - d[fix], r[rows] - R[rows] @ d])
    d2, _ = _solve(ql, np.zeros(n), M, res)
    if not np.all(np.isfinite(d2)):
        return d, w0
    d1 = np.clip(d + d2, lo_d, hi_d)
    w1 = worst(d1)
    return (d1, w1) if w1 < w0 else (d, w0)


def _solve(ql, g, M, r, dense_max=4000):
    """argmin g.d + 1/2 d.B d s.t. M d = r (least squares if inconsistent).

    Rows of M on a single variable (bounds) fix that component of d and are eliminated exactly: the
    compact metric restricted to the free components, gamma I - W_f Minv W_f^T, is inverted by the
    Sherman-Morrison-Woodbury formula, and only the other rows enter the k x k system."""
    M = sp.csr_matrix(M)
    k, n = M.shape
    nnz = np.diff(M.indptr)
    single = np.flatnonzero(nnz == 1)
    cols = M.indices[M.indptr[single]]
    uniq, cnt = np.unique(cols, return_counts=True)
    ok = np.isin(cols, uniq[cnt == 1])
    single, cols = single[ok], cols[ok]
    if single.size == 0 or k - single.size > n - single.size:
        # nothing to eliminate, or more rows than free components (inconsistent: the full system's
        # Tikhonov term gives the least-squares compromise)
        return _solve_rows(ql.inverse_factors(), ql.B_mul, g, M, r, dense_max)
    coef = M.data[M.indptr[single]]
    dF = r[single] / coef
    free = np.ones(n, bool)
    free[cols] = False
    other = np.setdiff1d(np.arange(k), single)
    dfull = np.zeros(n)
    dfull[cols] = dF
    # metric on the free components and its inverse
    W, Minv = ql._factors()[:2]
    gam = ql.gamma
    Bd = ql.B_mul(dfull)
    gf = (g + Bd)[free]
    Wf = W[free]
    if W.shape[1]:
        Mid = np.linalg.inv(Minv)
        Kf = np.linalg.inv(Mid - (Wf.T @ Wf) / gam) / gam ** 2
    else:
        Kf = np.zeros((0, 0))
    fac = (1.0 / gam, Wf, Kf)
    nfree = int(free.sum())

    def Bf(v):
        return gam * v - Wf @ (Minv @ (Wf.T @ v)) if W.shape[1] else gam * v

    if other.size:
        M2 = M[other]
        rr = r[other] - M2 @ dfull
        u, z2 = _solve_rows(fac, Bf, gf, M2[:, np.flatnonzero(free)], rr, dense_max)
    else:
        h0, U, K = fac
        u = -(h0 * gf + (U @ (K @ (U.T @ gf)) if U.shape[1] else 0.0))
        z2 = np.zeros(0)
        M2 = sp.csr_matrix((0, n))
    d = dfull.copy()
    d[free] = u
    # multipliers of the eliminated rows: (g + B d + M2^T z2)_i + coef_i z_i = 0
    res = g + ql.B_mul(d) + (M2.T @ z2 if other.size else 0.0)
    z = np.zeros(k)
    z[single] = -res[cols] / coef
    z[other] = z2
    return d, z


def _solve_rows(fac, Bmul, g, M, r, dense_max=4000):
    """argmin g.d + 1/2 d.B d s.t. M d = r with H = B^-1 = h0 I + U K U^T, through the k x k system
    (M H M^T + tau I) z = -M H g - r: formed and factorised when k <= dense_max, else conjugate
    gradients."""
    import scipy.linalg as sla

    h0, U, K = fac

    def H_mul(v):
        return h0 * v + (U @ (K @ (U.T @ v)) if U.shape[1] else 0.0)

    Hg = H_mul(g)
    k, n = M.shape
    # rows of unit norm: tau is then relative to each of them. Relative to the largest one, it swamps
    # the faces (norm 1) next to a nonlinear row of norm 1e4, and M d = r is lost
    rn = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
    rn = np.where(rn > 0, rn, 1.0)
    M, r = (sp.diags(1.0 / rn) @ M).tocsr(), r / rn
    MT = M.T.tocsr()
    tau = 1e-10 * max(h0, 1e-300)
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
        op = spla.LinearOperator((k, k), matvec=lambda z: M @ H_mul(MT @ z) + tau * z, dtype=float)
        sol = lambda b: spla.cg(op, b, rtol=1e-10, maxiter=min(20 * k + 100, 2000))[0]  # noqa: E731
    z = sol(-(M @ Hg) - r)
    d = -(Hg + H_mul(MT @ z))
    # iterative refinement: the constraints M d = r must hold to round-off (the map bends any
    # residual against the faces, which spoils the linearisation of the nonlinear rows)
    for _ in range(5):
        res = r - M @ d
        if np.abs(res).max() <= 1e-14 * (1.0 + np.abs(r).max()):
            break
        dz = sol(-res)
        z = z + dz
        d = d - H_mul(MT @ dz)
    return d, z / rn
