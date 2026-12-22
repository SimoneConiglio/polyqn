"""Figures of the Theory page.  Run from the repository root:

    python docs/figures/theory_figures.py

Writes docs/source/_static/theory_simplex_map.png and theory_feasible_path.png.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize as sp_minimize

import polyqn
from polyqn.lift import simplex_map

OUT = os.path.join(os.path.dirname(__file__), "..", "source", "_static")
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"


def simplex_map_figure():
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.8))
    s = np.linspace(0, 1, 201)
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for v in np.linspace(0, 1, 11):
        for pts, col in ((np.c_[np.full_like(s, v), s], BLUE), (np.c_[s, np.full_like(s, v)], ORANGE)):
            axes[0].plot(pts[:, 0], pts[:, 1], color=col, lw=0.8)
            lam = np.array([simplex_map(p) for p in pts])
            axes[1].plot(lam[:, 0], lam[:, 1], color=col, lw=0.8)
    axes[1].plot([0, 1, 0, 0], [0, 0, 1, 0], color="k", lw=1.2)
    axes[0].set_title("unit box  $t \\in [0,1]^2$", fontsize=11)
    axes[1].set_title("simplex  $\\lambda = \\varphi(t)$", fontsize=11)
    axes[0].set_xlabel("$t_1$")
    axes[0].set_ylabel("$t_2$")
    axes[1].set_xlabel("$\\lambda_1$")
    axes[1].set_ylabel("$\\lambda_2$")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "theory_simplex_map.png"), dpi=150)
    plt.close(fig)


def feasible_path_figure():
    # Rosenbrock over a pentagon that cuts the unconstrained minimiser (1, 1) off
    A = np.array([[1.0, 1.0], [-1.0, 2.0], [2.0, -1.0], [-1.0, -1.0], [0.0, -1.0]])
    b = np.array([1.5, 1.6, 1.8, 1.0, 0.8])
    f = lambda x: (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2
    g = lambda x: np.array([-2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0] ** 2), 200 * (x[1] - x[0] ** 2)])
    x0 = np.array([-0.6, -0.4])  # every point evaluated by the three solvers stays in the pentagon
    paths = {}
    for name in ("PolyQN", "SLSQP", "MMA (NLopt)"):
        xs = []

        def fun(x, xs=xs):
            xs.append(np.array(x))
            return f(x)

        if name == "PolyQN":
            polyqn.minimize(fun, x0, g, A_ub=A, b_ub=b, tol=1e-12)
        elif name == "MMA (NLopt)":
            import nlopt

            def obj(x, grad):
                if grad.size:
                    grad[:] = g(x)
                return fun(x)

            def cons(res, x, grad):
                res[:] = A @ x - b
                if grad.size:
                    grad[:] = A

            o = nlopt.opt(nlopt.LD_MMA, 2)
            o.set_min_objective(obj)
            o.add_inequality_mconstraint(cons, [1e-10] * len(b))
            o.set_lower_bounds([-3.0, -3.0])
            o.set_upper_bounds([3.0, 3.0])
            o.set_maxeval(200)
            o.set_xtol_rel(1e-10)
            o.optimize(x0.copy())
        else:
            sp_minimize(fun, x0, jac=g, method="SLSQP",
                        constraints=[{"type": "ineq", "fun": lambda x: b - A @ x, "jac": lambda x: -A}])
        paths[name] = np.array(xs)
    X, Y = np.meshgrid(np.linspace(-1.2, 1.5, 300), np.linspace(-1.0, 1.6, 300))
    Z = (1 - X) ** 2 + 100 * (Y - X**2) ** 2
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0), sharey=True)
    poly = _polygon(A, b)
    for ax, (name, P) in zip(axes, paths.items()):
        ax.contour(X, Y, np.log1p(Z), levels=18, colors=GREY, linewidths=0.5)
        col = {"PolyQN": BLUE, "SLSQP": ORANGE}.get(name, "#2a9d8f")
        ax.fill(poly[:, 0], poly[:, 1], color=col, alpha=0.10)
        ax.plot(*np.r_[poly, poly[:1]].T, color="k", lw=1.0)
        inside = np.all(P @ A.T <= b + 1e-9, axis=1)
        ax.plot(P[:, 0], P[:, 1], "-", color=col, lw=1.0)
        ax.plot(P[inside, 0], P[inside, 1], "o", color=col, ms=3.5)
        ax.plot(P[~inside, 0], P[~inside, 1], "x", color="crimson", ms=6, mew=1.5)
        ax.set_title(f"{name}: {len(P)} evaluations, f = {f(P[-1]):.4f}", fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlim(-1.2, 1.5)
        ax.set_ylim(-1.0, 1.6)
        ax.set_xlabel("$x_1$")
    axes[0].set_ylabel("$x_2$")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "theory_feasible_path.png"), dpi=150)
    plt.close(fig)


def _polygon(A, b):
    from itertools import combinations

    pts = []
    for i, j in combinations(range(len(b)), 2):
        M = A[[i, j]]
        if abs(np.linalg.det(M)) < 1e-12:
            continue
        p = np.linalg.solve(M, b[[i, j]])
        if np.all(A @ p <= b + 1e-9):
            pts.append(p)
    pts = np.array(pts)
    c = pts.mean(axis=0)
    return pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]


if __name__ == "__main__":
    simplex_map_figure()
    feasible_path_figure()
