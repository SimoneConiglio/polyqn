"""Tables and figures of the L-bracket benchmark (``python summarize.py results/lbracket.jsonl``).

A design counts as feasible when its largest stress constraint is at most ``FEAS`` (recomputed
from the stored designs, not taken from the solver). For each mesh, the *target* is the larger of
the two final feasible volumes; "FE to target" is the number of finite element solves after
which an algorithm has a feasible design at most 0.1 % above the target.
"""

import json
import sys

import numpy as np

from lbracket import LBracket

FEAS = 1e-6
COLORS = {"PolyQN": "#257de0", "IPOPT_LM": "#f47230"}  # categorical slots 1 and 2


def load(path):
    recs = [json.loads(line) for line in open(path)]
    return {(r["N"], r["algo"]): r for r in recs}


def best_curve(hist):
    """Number of evaluations, best feasible volume so far."""
    k, v = [], []
    best = np.inf
    for e, vol, g in hist:
        if g <= FEAS and vol < best:
            best = vol
        k.append(e)
        v.append(best)
    return np.array(k), np.array(v)


def table(recs):
    sizes = sorted({n for n, _ in recs})
    algos = [a for a in COLORS if any((n, a) in recs for n in sizes)]
    lines = ["| N | n = m | algorithm | stop | FE solves | adjoints | time (s) | volume | FE to target |",
             "|---|---|---|---|---|---|---|---|---|"]
    for N in sizes:
        finals = {}
        for a in algos:
            r = recs.get((N, a))
            if r and r.get("history"):
                finals[a] = best_curve(r["history"])[1][-1]
        target = max(finals.values()) if finals else np.nan
        for a in algos:
            r = recs.get((N, a))
            if r is None:
                continue
            if r.get("error"):
                lines.append(f"| {N} | {r.get('n', '')} | {a} | {r['error'][:30]} | | | | | |")
                continue
            k, v = best_curve(r["history"])
            hit = k[np.flatnonzero(v <= target * 1.001)]
            stop = "converged" if r["message"].startswith(("Converged", "Algorithm terminated successfully")) \
                else "budget" if "aximum" in r["message"] else r["message"][:25]
            lines.append(
                f"| {N} | {r['n']} / {r['m']} | {a} | {stop} | {r['fe_solves']} | {r['adjoints']} | {r['time']:.0f} "
                f"| {finals.get(a, np.nan):.4f} | {hit[0] if hit.size else '-'} |"
            )
    return "\n".join(lines)


def figures(recs, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    sizes = sorted({n for n, _ in recs})
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.2 * len(sizes), 2.8), squeeze=False)
    for ax, N in zip(axes[0], sizes):
        for a, col in COLORS.items():
            r = recs.get((N, a))
            if not r or not r.get("history"):
                continue
            k, v = best_curve(r["history"])
            ok = np.isfinite(v)
            ax.plot(k[ok], v[ok], color=col, lw=2, label=a)
        ax.set_title(f"N = {N} (n = {recs[(N, 'PolyQN')]['n'] if (N, 'PolyQN') in recs else ''})",
                     fontsize=9, color="#191919")
        ax.set_xlabel("finite element solves")
        ax.grid(color="#e5e5e5", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        lo = min(best_curve(recs[(N, a)]["history"])[1][-1] for a in COLORS if (N, a) in recs)
        ax.set_ylim(lo * 0.98, lo * 1.25)
    axes[0][0].legend(frameon=False, fontsize=8, loc="upper right")
    axes[0][0].set_ylabel(f"best volume (max g ≤ {FEAS:g})")
    fig.tight_layout()
    fig.savefig(f"{out}_history.png", dpi=200)

    fig, axes = plt.subplots(len(COLORS), len(sizes), figsize=(2.4 * len(sizes), 2.5 * len(COLORS)),
                             squeeze=False)
    for j, N in enumerate(sizes):
        pb = LBracket(N=N, sigma_lim=40)
        for i, a in enumerate(COLORS):
            ax = axes[i][j]
            ax.set_xticks([])
            ax.set_yticks([])
            for sp_ in ax.spines.values():
                sp_.set_visible(False)
            try:
                rho = np.load(f"results/designs/{a}_N{N}.npy")
            except FileNotFoundError:
                continue
            img = np.full((N, N), np.nan)
            img[pb.ej, pb.ei] = rho
            ax.imshow(img, origin="lower", cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
            r = recs[(N, a)]
            ax.set_title(f"{a}, N = {N}\nV = {best_curve(r['history'])[1][-1]:.4f}", fontsize=8, color="#191919")
    fig.tight_layout()
    fig.savefig(f"{out}_designs.png", dpi=200)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "results/lbracket.jsonl"
    recs = load(path)
    md = table(recs)
    print(md)
    out = path.rsplit(".", 1)[0]
    open(f"{out}.md", "w").write(md + "\n")
    figures(recs, out)
