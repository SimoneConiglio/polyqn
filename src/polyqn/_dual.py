r"""Dual solver for the quadratic subproblem.

The subproblem at an iterate :math:`x` is

.. math::

    \min_d\ g^\top d + \tfrac12 d^\top B d \quad \text{s.t.} \quad
    C_I d \le s_I,\quad C_E d = s_E,

with :math:`B^{-1} = H = h_0 I + U K U^\top`. Its dual has bound constraints only:

.. math::

    \min_{z_I \ge 0,\ z_E \text{ free}}\ \psi(z) = \tfrac12 r^\top H r + z^\top s,
    \qquad r = g + C^\top z, \qquad \nabla\psi = s - C\, d(z), \qquad d(z) = -H r.

It is solved by a projected quasi-Newton method in the spirit of Bertsekas (1982) and
Kim, Sra & Dhillon (2010):

- inequality multipliers that are :math:`\varepsilon`-active with a positive gradient are sent to 0;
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

    Returns:
        The multipliers, the primal step and convergence information.
    """
    m = len(s)
    low_rank = U.shape[1] > 0

    def H_mul(r):
        return h0 * r + U @ (K @ (U.T @ r)) if low_rank else h0 * r

    if m == 0:
        return DualResult(np.zeros(0), -H_mul(g), 0, 0.0)

    is_ineq = np.zeros(m, dtype=bool)
    is_ineq[:n_ineq] = True

    def M_mul(v):
        return C @ H_mul(CT @ v)

    z = np.array(z0, dtype=float)
    z[:n_ineq] = np.maximum(z[:n_ineq], 0.0)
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
        at_bound = is_ineq & (z <= 0.0)
        pg = np.where(at_bound, np.minimum(G, 0.0), G)
        pg_norm = float(np.max(np.abs(pg)))
        if pg_norm <= pg_tol:
            break
        w = np.linalg.norm(np.where(is_ineq, z - np.maximum(z - G, 0.0), G))
        fixed = is_ineq & (z <= min(eps_fix, w)) & (G > 0.0)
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
        p = np.where(fixed, -z, -q)
        gp = G @ p
        if gp >= 0.0:
            order = []
            p = np.where(fixed, -z, -G)
            gp = G @ p
        Mp = M_mul(p)
        pMp = p @ Mp
        alpha = -gp / pMp if pMp > 0.0 else 1.0
        for _ in range(50):
            trial = z + alpha * p
            zn = np.where(is_ineq, np.maximum(trial, 0.0), trial)
            if not np.any(is_ineq & (trial < 0.0)):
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
