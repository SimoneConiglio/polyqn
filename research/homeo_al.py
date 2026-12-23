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
from homeo_qn import homeo_qn  # noqa: E402


class NonlinearRows:
    """The nonlinear constraints, matrix-free: values ``c(x)``, products ``vjp(x, w) = J(x)^T w``."""

    def __init__(self, c, vjp, is_eq):
        self.c, self.vjp, self.is_eq = c, vjp, np.asarray(is_eq, bool)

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
        return cls(lambda x: get(x)["c"], lambda x, w: np.asarray(get(x)["J"].T @ w).ravel(), is_eq)


def homeo_al(prob, nl: NonlinearRows, memory=10, max_eval=3000, ctol=1e-6, ftol=1e-9, gtol=1e-8,
             max_outer=None, tau=0.5, gamma=10.0, rho0=None, mu_max=1e20, rho_max=1e10, inner_max=None,
             verbose=False):
    """Minimise ``prob.fg`` over ``prob``'s polytope subject to ``nl``.

    Returns a dict with ``x, f, viol_nl, mu, rho, nfev`` (distinct points where ``f`` and ``c`` were
    evaluated), ``nvjp`` (gradients of the augmented Lagrangian: one adjoint each), ``outer``, ``msg``
    and ``hist`` (``(nfev, f, max c+)`` after each evaluation).

    ``inner_max`` caps the evaluations of each inner solve (None: solve to the outer tolerance). A small
    cap gives the "first-order" augmented Lagrangian of topology optimisation: frequent multiplier
    updates, the L-BFGS memory carried from one inner solve to the next.
    """
    if max_outer is None:
        max_outer = 50 if inner_max is None else max_eval
    t0 = time.time()
    is_eq = nl.is_eq
    st = dict(key=None, nf=0, nvjp=0)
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

        q = copy.copy(prob)
        q.fg, q.x0 = fgL, x
        tol_k = 0.1 ** min(k + 1, 12)
        budget = max_eval - st["nf"] if inner_max is None else min(max_eval - st["nf"], inner_max)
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
                mu=mu, rho=rho, nfev=st["nf"], nvjp=st["nvjp"], outer=k, msg=msg, hist=hist,
                time=time.time() - t0)
