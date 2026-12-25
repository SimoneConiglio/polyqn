"""Figures and numbers of the page "HomeoQN expliqué simplement".  Run from the repository root:

    python docs/figures/homeo_figures.py

Example: a cantilever in two segments with a tip load, heights h1 (root) and h2 (tip), scaled. Minimise
h1 + h2 (mass) with 7 / h1^3 + 1 / h2^3 <= 1 (tip deflection), h1 - h2 <= 0.5 and 1 <= h1, h2 <= 3.
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("research", "benchmarks"):
    sys.path.insert(0, os.path.join(HERE, "..", "..", p))
from center_map import WACMap  # noqa: E402
from homeo_nl import homeo_nl  # noqa: E402
from problems import Problem  # noqa: E402

OUT = os.path.join(HERE, "..", "source", "_static")
BLUE, ORANGE, GREY, GREEN = "#257de0", "#f47230", "#8a8a8a", "#2a9d6a"
plt.rcParams.update({"font.size": 10, "savefig.dpi": 160, "savefig.bbox": "tight"})

A = np.array([[-1.0, 0], [0, -1.0], [1.0, 0], [0, 1.0], [1.0, -1.0]])
B = np.array([-1.0, -1.0, 3.0, 3.0, 0.5])
SCALE = np.linalg.norm(A, axis=1)  # the map uses unit normals: slacks are true distances to the walls
A, B = A / SCALE[:, None], B / SCALE
CORNERS = np.array([[1, 1], [1.5, 1], [3, 2.5], [3, 3], [1, 3]])


def new_map():
    return WACMap(A, B, eps=1e-13)


def piston():
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 3.9))
    L = 10.0
    for ax, w1, title in zip(axes, (0.3, 0.5, 1.0), (
            "w = (0,3 ; 0,7) : équilibre en x = 3", "w = (0,5 ; 0,5) : équilibre en x = 5",
            "w = (1 ; 0) : le coussin droit est vide, le piston touche la paroi, x = 10")):
        x = L * w1
        ax.add_patch(Rectangle((0, 0), x, 1, color=BLUE, alpha=0.18, lw=0))
        ax.add_patch(Rectangle((x, 0), L - x, 1, color=ORANGE, alpha=0.22, lw=0))
        ax.plot([0, 0], [-0.1, 1.1], color="k", lw=4)
        ax.plot([L, L], [-0.1, 1.1], color="k", lw=4)
        ax.plot([x, x], [0, 1], color=GREY, lw=7, solid_capstyle="butt")
        if w1 < 1:
            ax.annotate("", (x - 0.15, 0.5), (x - 1.35, 0.5), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2))
            ax.annotate("", (x + 0.15, 0.5), (x + 1.35, 0.5), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2))
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlim(-0.2, 10.2)
        ax.set_ylim(-0.15, 1.15)
        ax.set_yticks([])
        ax.set_xticks([0, 3, 5, 10])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "homeo_piston.png"))


def domain(ax):
    ax.add_patch(Polygon(CORNERS, closed=True, fc="#f3f6fa", ec="k", lw=1.6))
    ax.set_aspect("equal")
    ax.set_xlim(0.8, 3.2)
    ax.set_ylim(0.8, 3.2)
    ax.set_xlabel("h1 (encastrement)")
    ax.set_ylabel("h2 (bout)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def arrows(ax, x, lam):
    """Force of each wall on the point: lam_i along -a_i."""
    for a, l in zip(A, lam):
        F = -a * l * 0.75 / max(lam * np.linalg.norm(A, axis=1))
        ax.annotate("", x + F, x, arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.8))
    ax.plot(*x, "o", color=BLUE, ms=8, zorder=5)


def map_figure():
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
    cm = new_map()
    w = np.full(5, 0.2)
    x = cm(w).copy()
    lam = cm.lam.copy()
    domain(axes[0])
    arrows(axes[0], x, lam)
    axes[0].set_title("1. Équilibre avec cinq poids égaux", fontsize=10)
    print("equal weights: x", x, "slacks", cm.s, "forces", lam, "sum of forces", A.T @ lam)

    d = np.array([0.35, -0.10])
    w2 = lam * (B - A @ (x + d))
    y = new_map()(w2)
    print("transport: target", x + d, "reached", y, "new weights", w2, "sum", w2.sum())
    domain(axes[1])
    arrows(axes[1], y, lam)
    axes[1].plot(*x, "o", mfc="none", mec=BLUE, ms=8)
    axes[1].plot([x[0], y[0]], [x[1], y[1]], color=BLUE, lw=1)
    axes[1].set_title("2. Mêmes forces, poids ajustés :\nle point arrive où on veut", fontsize=10)

    d = np.array([1.2, -0.7])
    dw = lam * (-(A @ d))
    path = []
    m = new_map()
    for a in np.linspace(0, 1, 60):
        path.append(m(np.maximum(w + a * dw, 0.0)).copy())
    path = np.array(path)
    print("bent path: end", path[-1], "slacks", B - A @ path[-1], "weights", np.maximum(w + dw, 0))
    domain(axes[2])
    axes[2].annotate("", x + d, x, arrowprops=dict(arrowstyle="->", ls="--", color=GREY))
    axes[2].plot(path[:, 0], path[:, 1], color=BLUE, lw=2.4)
    axes[2].plot(*x, "o", mfc="none", mec=BLUE, ms=8)
    axes[2].plot(*path[-1], "o", color=BLUE, ms=8)
    axes[2].text(*(x + d + [-0.05, -0.13]), "pas demandé", color=GREY, fontsize=9, ha="center")
    axes[2].set_title("3. Pas trop long : poids coupé à zéro,\nle point glisse le long de la paroi", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "homeo_map.png"))


def solve_figure():
    log = []

    def fg(h):
        log.append(h.copy())
        return float(h.sum()), np.ones(2)

    def cons(h):
        return (np.array([7 / h[0] ** 3 + 1 / h[1] ** 3 - 1.0]),
                np.array([[-21 / h[0] ** 4, -3 / h[1] ** 4]]), np.array([False]))

    p = Problem("cantilever", 2, fg, np.array([2.4, 2.8]), np.ones(2), np.full(2, 3.0),
                A_ub=np.array([[1.0, -1.0]]), b_ub=np.array([0.5]))
    r = homeo_nl(p, cons)
    H = np.array(log)
    print(r["msg"], r["x"], r["f"], "evaluations", r["nfev"])
    for k, h in enumerate(H, 1):
        print(k, np.round(h, 4), "mass %.4f" % h.sum(), "deflection %.4f" % (cons(h)[0][0] + 1),
              "jump slack %.2e" % (0.5 - h[0] + h[1]))
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    domain(ax)
    g1, g2 = np.meshgrid(np.linspace(1, 3, 400), np.linspace(1, 3, 400))
    c = 7 / g1 ** 3 + 1 / g2 ** 3
    c = np.where(g1 - g2 <= 0.5, c, np.nan)
    ax.contourf(g1, g2, c, levels=[1.0, 1e9], colors=[ORANGE], alpha=0.18)
    ax.contour(g1, g2, c, levels=[1.0], colors=[ORANGE], linewidths=2)
    cs = ax.contour(g1, g2, np.where(g1 - g2 <= 0.5, g1 + g2, np.nan), levels=[3.0, r["f"], 4.5, 5.25], colors=[GREY],
                    linewidths=0.8, linestyles="--")
    ax.clabel(cs, fmt=lambda v: f"masse {v:.2f}".replace(".", ","), fontsize=7)
    ax.plot(H[:, 0], H[:, 1], "-o", color=BLUE, ms=5, lw=1.4)
    for k, off in enumerate([(6, 5), (-13, -3), (-13, -3), (-12, -10)]):
        ax.annotate(str(k + 1), H[k], xytext=off, textcoords="offset points", fontsize=9, color=BLUE)
    ax.plot(*r["x"], "*", color=GREEN, ms=15, zorder=6)
    ax.text(1.08, 1.12, "flèche\ntrop grande", color=ORANGE, fontsize=9)
    ax.text(2.28, 1.45, "saut de hauteur\ntrop grand", color="k", fontsize=9)
    fig.savefig(os.path.join(OUT, "homeo_cantilever.png"))


if __name__ == "__main__":
    piston()
    map_figure()
    solve_figure()
