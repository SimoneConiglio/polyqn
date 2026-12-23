"""HomeoQN-AL: an augmented Lagrangian whose subproblems are solved by HomeoQN.

The problem is

    min f(x)  s.t.  bounds and linear constraints (the polytope P),  c_E(x) = 0,  c_I(x) <= 0.

The polytope is handled exactly by the weighted analytic-centre map of HomeoQN; the nonlinear rows go
into the Powell-Hestenes-Rockafellar augmented Lagrangian

    L(x) = f(x) + sum_E (mu c + rho/2 c^2) + sum_I (max(0, mu + rho c)^2 - mu^2) / (2 rho),

whose gradient g + J^T y, y = mu + rho c (clipped at 0 on I), needs one vector-Jacobian product: one
adjoint solve whatever the number of constraints. The Jacobian is never formed and there is no
quadratic subproblem, so the cost per evaluation does not grow with the number of constraints.

Outer loop (Birgin & Martinez, ALGENCAN): mu <- max(0, mu + rho c) on I; rho <- 10 rho when the
infeasibility-complementarity measure V = max(c, -mu/rho) on I (c on E) has not halved. The inner
tolerances tighten with the outer iterations; the L-BFGS memory of an inner solve is the start of the
next one (warm start), and the reduced polytope and its analytic centre are computed once.
"""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402

from homeo_qn import _scaled, _setup_map, homeo_qn  # noqa: E402
from polyqn import CompactLBFGS  # noqa: E402


class NonlinearRows:
    """The nonlinear constraints, matrix-free: values ``c(x)``, products ``vjp(x, w) = J(x)^T w`` and,
    for the Gauss-Newton inner solver, ``jvp(x, v) = J(x) v``."""

    def __init__(self, c, vjp, is_eq, jvp=None):
        self.c, self.vjp, self.jvp, self.is_eq = c, vjp, jvp, np.asarray(is_eq, bool)

    @classmethod
    def from_dense(cls, cons, x0):
        """From ``cons(x) -> (c, J, is_eq)`` (the interface of :func:`homeo_nl.homeo_nl`)."""
        memo = {}

        def get(x):
            key = np.asarray(x, float).tobytes()
            if memo.get("key") != key:
                c, J, _ = cons(x)
                memo.update(key=key, c=np.asarray(c, float), J=J)
            return memo

        is_eq = np.asarray(cons(np.asarray(x0, float))[2], bool)
        return cls(lambda x: get(x)["c"], lambda x, w: np.asarray(get(x)["J"].T @ w).ravel(), is_eq,
                   jvp=lambda x, v: np.asarray(get(x)["J"] @ v).ravel())


def homeo_al(prob, nl: NonlinearRows, memory=10, max_eval=3000, ctol=1e-6, ftol=1e-9, gtol=1e-8,
             max_outer=None, tau=0.5, gamma=10.0, rho0=None, mu_max=1e20, rho_max=1e10, inner_max=None,
             inner="qn", verbose=False):
    """Minimise ``prob.fg`` over ``prob``'s polytope subject to ``nl``.

    Returns a dict with ``x, f, viol_nl, mu, rho, nfev`` (distinct points where ``f`` and ``c`` were
    evaluated), ``nvjp`` (gradients of the augmented Lagrangian: one adjoint each), ``outer``, ``msg``
    and ``hist`` (``(nfev, f, max c+)`` after each evaluation).

    ``inner_max`` caps the evaluations of each inner solve (None: solve to the outer tolerance). A small
    cap gives the "first-order" augmented Lagrangian of topology optimisation: frequent multiplier
    updates, the L-BFGS memory carried from one inner solve to the next.

    ``inner="gn"``: the inner solves use the metric B_LBFGS + rho J_A^T J_A (J_A: rows with
    mu + rho c > 0, and the equalities), whose second term is applied exactly with ``nl.jvp`` and
    ``nl.vjp`` (two products per conjugate-gradient iteration, no Jacobian, no second derivative); the
    L-BFGS memory learns only grad^2 f + sum y_i grad^2 c_i. ``nprod`` counts the Gauss-Newton products.
    """
    if max_outer is None:
        max_outer = 50 if inner_max is None else max_eval
    t0 = time.time()
    is_eq = nl.is_eq
    st = dict(key=None, nf=0, nvjp=0, nprod=0)
    hist = []

    def point(x):
        key = x.tobytes()
        if st["key"] != key:
            f, g = prob.fg(x)
            c = np.asarray(nl.c(x), float)
            st.update(key=key, f=f, g=np.asarray(g, float), c=c)
            st["nf"] += 1
            hist.append((st["nf"], f, float(np.max(viol(c), initial=0.0))))
        return st["f"], st["g"], st["c"]

    def viol(c):
        return np.where(is_eq, np.abs(c), np.maximum(c, 0.0))

    x = np.asarray(prob.x0, float).copy()
    f, g, c = point(x)
    m = len(c)
    mu = np.zeros(m)
    v0 = viol(c)
    rho = rho0 if rho0 is not None else float(np.clip(10.0 * max(1.0, abs(f)) / max(1.0, 0.5 * v0 @ v0), 1e-8, 1e8))
    ql, cache = None, {}
    V_prev = np.inf
    msg = "max evaluations"
    k = 0
    best = None
    for k in range(1, max_outer + 1):
        mu_k, rho_k = mu.copy(), rho

        def fgL(x, mu_k=mu_k, rho_k=rho_k):
            f, g, c = point(np.asarray(x, float))
            y = mu_k + rho_k * c
            y = np.where(is_eq, y, np.maximum(y, 0.0))
            L = f + float(np.sum(np.where(is_eq, mu_k * c + 0.5 * rho_k * c * c, (y * y - mu_k * mu_k) / (2.0 * rho_k))))
            st["nvjp"] += 1
            return L, g + np.asarray(nl.vjp(x, y), float)

        def gnop(x, v, mu_k=mu_k, rho_k=rho_k):
            _, _, c = point(np.asarray(x, float))
            on = is_eq | (mu_k + rho_k * c > 0.0)
            st["nprod"] += 1
            return np.asarray(nl.vjp(x, rho_k * on * np.asarray(nl.jvp(x, v), float)), float)

        q = copy.copy(prob)
        q.fg, q.x0 = fgL, x
        tol_k = 0.1 ** min(k + 1, 12)
        budget = max_eval - st["nf"] if inner_max is None else min(max_eval - st["nf"], inner_max)
        if inner == "gn":
            r = _gn_inner(q, fgL, gnop, ql, budget, max(ftol, tol_k), cache, memory=memory, verbose=verbose > 1)
        else:
            # inner stop on the predicted decrease only (a relative-decrease test fires spuriously when rho is large)
            r = homeo_qn(q, memory=memory, max_eval=budget, gtol=gtol, ftol=0.0, verbose=verbose > 1,
                         dtol=max(ftol, tol_k), ql0=ql, cache=cache)
        ql, x = r["ql"], np.asarray(r["x"], float)
        f, g, c = point(x)
        vmax = float(np.max(viol(c), initial=0.0))
        if vmax <= ctol and (best is None or f < best[1]):
            best = (x.copy(), f, vmax)
        V = np.where(is_eq, c, np.maximum(c, -mu / rho))
        Vn = float(np.max(np.abs(V), initial=0.0))
        if verbose:
            print(f"outer {k:2d} nf {st['nf']:4d} f {f:.8g} viol {vmax:.2e} V {Vn:.2e} rho {rho:.2e} "
                  f"|mu| {np.abs(mu).max(initial=0):.2e} inner {r['nfev']} ({r['msg']})")
        mu = mu + rho * c
        mu = np.clip(np.where(is_eq, mu, np.maximum(mu, 0.0)), -mu_max, mu_max)
        if Vn <= ctol and tol_k <= max(ftol, 1e-7) and r["msg"] in ("predicted decrease below dtol", "small step"):
            msg = "converged"
            break
        if st["nf"] >= max_eval - 1 or (inner_max is None and r["msg"] == "max evaluations"):
            msg = "max evaluations"
            break
        if Vn > tau * V_prev and rho < rho_max:
            rho = min(rho * gamma, rho_max)
        V_prev = Vn
    else:
        msg = "max outer iterations"
    if best is not None and float(np.max(viol(c), initial=0.0)) > ctol:
        x, f, _ = best
        c = nl.c(x)
    return dict(x=x, f=f, viol_nl=float(np.max(viol(np.asarray(c)), initial=0.0)), viol=prob.violation(x),
                mu=mu, rho=rho, nfev=st["nf"], nvjp=st["nvjp"], nprod=st["nprod"], outer=k, msg=msg, hist=hist,
                time=time.time() - t0)


# ---------------------------------------------------------------- Gauss-Newton + L-BFGS inner solver
def _projector(Aact):
    """Projection onto the null space of the rows ``Aact`` and the least-norm solution of Aact d = r."""
    if Aact is None or Aact.shape[0] == 0:
        return (lambda v: v), (lambda r: None), (lambda v: np.zeros(0))
    Aact = sp.csr_matrix(Aact)
    AAt = (Aact @ Aact.T).tocsc() + 1e-14 * sp.identity(Aact.shape[0], format="csc")
    lu = spla.splu(AAt)

    def proj(v):
        return v - Aact.T @ lu.solve(Aact @ v)

    def least_norm(r):
        return Aact.T @ lu.solve(r)

    def mult(v):  # z with Aact^T z closest to v
        return lu.solve(Aact @ v)

    return proj, least_norm, mult


def _pcg(g, Bop, Aact, s_act, tol, max_it):
    """min g.d + 1/2 d.B d  s.t.  Aact d = s_act, by CG projected on the null space of Aact.

    Returns the step, the multipliers of the rows (g + B d + Aact^T z = 0) and the number of products."""
    proj, least_norm, mult = _projector(Aact)
    d = least_norm(s_act) if Aact is not None and Aact.shape[0] else np.zeros_like(g)
    r = g + Bop(d) if np.any(d) else g.copy()
    nprod = int(np.any(d))
    gp = proj(r)
    rg = float(r @ gp)
    rg0 = rg
    p = -gp
    for _ in range(max_it):
        if rg <= tol * tol * rg0 or rg <= 1e-300:
            break
        Bp = Bop(p)
        nprod += 1
        curv = float(p @ Bp)
        if curv <= 1e-300 * float(p @ p):
            break
        a = rg / curv
        d = d + a * p
        r = r + a * Bp
        gp = proj(r)
        rg_new = float(r @ gp)
        p = -gp + (rg_new / rg) * p
        rg = rg_new
    z = -mult(r) if Aact is not None and Aact.shape[0] else np.zeros(0)
    return d, z, nprod


def _gn_inner(prob, ev, gn, ql, max_eval, dtol, cache, memory=10, eps_act=1e-2, pull=1e-9, cg_max=60,
              rounds=4, verbose=False):
    """Minimise ev(x) -> (L, grad L) over prob's polytope with the metric B = B_LBFGS + G(x), where
    gn(x, v) = G(x) v is the Gauss-Newton term (exact, matrix-free); the L-BFGS memory learns the rest
    of the Hessian from the structured secant y~ = grad L(x+) - grad L(x) - G(x+) s."""
    pq, c0, S = _scaled(prob, cache.get("S"))
    cache["S"] = S
    st = _setup_map(pq, pull, 10.0, cache) if _has_polytope(pq) else None
    if st is not None and st["single"]:
        x = c0 + S * st["xp"]
        L, _ = ev(x)
        return dict(x=x, f=L, nfev=1, msg="single feasible point", ql=ql, nprod=0)
    if st is None:  # no inequality and no bound: x = xp + Z y without a map
        from center_map import _eq_only

        xp, Z = _eq_only(pq)
        lift = (lambda y: xp + Z @ y) if Z is not None else (lambda y: y)
        y = np.linalg.lstsq(Z, pq.x0 - xp, rcond=None)[0] if Z is not None else pq.x0.astype(float).copy()
        cm, D, w = None, 1.0 + float(np.abs(y).max()), None
    else:
        cm, lift, Z, y, w, D = (st[k] for k in ("cm", "lift", "Z", "y", "w", "D"))
    tox = (lambda yv: c0 + S * lift(yv))
    Zt = (lambda v: Z.T @ v) if Z is not None else (lambda v: v)
    Zm = (lambda v: Z @ v) if Z is not None else (lambda v: v)

    def evaluate(yv):
        L, gx = ev(tox(yv))
        return L, Zt(S * gx)

    def Gy(yv, v):  # the Gauss-Newton term in the variables y
        return Zt(S * gn(tox(yv), S * Zm(v)))

    nf, nprod = 0, 0
    if cm is not None:
        y = cm(w).copy()
        lam, s = cm.lam.copy(), cm.s.copy()
    L, g = evaluate(y)
    nf += 1
    n = len(y)
    if ql is None or ql.n != n:
        ql = CompactLBFGS(n, memory=memory, gamma=np.linalg.norm(g) / (0.1 * D) + 1e-300)
    Afull = cm.A if cm is not None else None
    act = np.zeros(0, int)
    msg = "max evaluations"
    it = 0
    while nf < max_eval:
        it += 1
        Bop = (lambda v, yv=y: ql.B_mul(v) + Gy(yv, v))
        eps_s = eps_act * D
        if Afull is not None:
            act = act[s[act] <= eps_s]
            near = np.flatnonzero(s <= eps_s)
        for _ in range(rounds):
            Aact = Afull[act] if Afull is not None and act.size else None
            tol = min(0.5, np.sqrt(max(np.linalg.norm(g), 1e-300)))
            d, z, k = _pcg(g, Bop, Aact, s[act] if Aact is not None else None, tol, cg_max)
            nprod += k
            if Afull is None:
                break
            tolz = 1e-12 * (1.0 + (np.abs(z).max() if z.size else 0.0))
            keep = z >= -tolz
            cross = near[(Afull[near] @ d) > s[near] * (1.0 + 1e-9) + 1e-15]
            cross = np.setdiff1d(cross, act)
            if keep.all() and cross.size == 0:
                break
            act = np.union1d(act[keep], cross)
        # stationarity, metric-free: the projected-gradient step with the identity metric
        proj, least_norm, _ = _projector(Afull[act] if Afull is not None and act.size else None)
        d0 = least_norm(s[act]) if Afull is not None and act.size else np.zeros(n)
        dpg = d0 - proj(g + d0)
        if dtol > 0 and -(g @ d) <= dtol * max(1.0, abs(L)) and np.abs(dpg).max() <= dtol * max(1.0, abs(L)):
            msg = "predicted decrease below dtol"
            break
        if g @ d >= 0:  # not a descent direction: fall back to the projected gradient
            d = dpg
            if g @ d >= 0:
                msg = "no descent direction"
                break
        dw = lam * (-(Afull @ d)) if Afull is not None else None
        alpha, accepted = 1.0, False
        for _ in range(20):
            if cm is not None:
                wt = np.maximum(w + alpha * dw, 0.0)
                y1 = cm(wt).copy()
                lam1, s1 = cm.lam.copy(), cm.s.copy()
            else:
                y1 = y + alpha * d
            L1, g1 = evaluate(y1)
            nf += 1
            dec = g @ (y1 - y)
            if L1 <= L + 1e-4 * min(dec, 0.0) and L1 <= L:
                accepted = True
                break
            den = 2.0 * (L1 - L - min(dec, 0.0))
            q = -min(dec, 0.0) / den if den > 0 else 0.5
            alpha *= max(0.1, min(0.5, q))
            if nf >= max_eval:
                break
        if not accepted:
            if ql.n_pairs > 0:
                ql = CompactLBFGS(n, memory=memory, gamma=ql.gamma)
                continue
            msg = "line search failed"
            break
        sy = y1 - y
        yt = (g1 - g) - Gy(y1, sy)  # structured secant: the part of the Hessian G does not hold
        nprod += 1
        ql.update(sy, yt)
        if verbose:
            print(f"   gn it {it:3d} nf {nf:4d} L {L1:.10g} alpha {alpha:.2g} |act| {act.size} prods {nprod}")
        y, L, g = y1, L1, g1
        if cm is not None:
            w, lam, s = wt / wt.sum(), lam1, s1
    return dict(x=tox(y), f=L, nfev=nf, msg=msg, ql=ql, nprod=nprod)


def _has_polytope(prob):
    lb, ub = np.asarray(prob.lb, float), np.asarray(prob.ub, float)
    return (prob.A_ub is not None and prob.A_ub.shape[0] > 0) or np.isfinite(lb).any() or np.isfinite(ub).any()
