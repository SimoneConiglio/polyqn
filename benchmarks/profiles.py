"""Performance and data profiles from the logs of ``run_benchmark.py``.

Convergence test (Moré & Wild, 2009), for a tolerance tau:

    x is feasible (relative violation <= feas_tol, default 1e-8; each row residual divided by
    max(1, |b_i|, sum_j |a_ij x_j|)) and f(x) <= f_L + tau (f(x_s) - f_L),

where x_s is the common feasible start and f_L is the smallest feasible value found by any
solver on the problem (or the known optimum, when it is lower).

- Performance profile (Dolan & Moré, 2002): rho_s(alpha) is the fraction of problems on which
  the cost of solver s is at most alpha times the best cost.
- Data profile (Moré & Wild, 2009): d_s(kappa) is the fraction of problems solved within
  kappa (n + 1) evaluations.

Cost = number of evaluations (one per distinct design vector) or wall time.

    python profiles.py results/hs.json results/cutest.json --out figures/
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np


def first_hit(run, f_start, f_low, tau, feas_tol):
    thr = f_low + tau * (f_start - f_low)
    for i, (f, v) in enumerate(zip(run["f"], run["viol"])):
        if v <= feas_tol and f <= thr:
            return i + 1, run["t"][i]
    return np.inf, np.inf


def costs(results, tau, feas_tol=1e-8):
    solvers = sorted({s for e in results.values() for s in e["solvers"]})
    names, ns, ev, tm = [], [], [], []
    for name, e in sorted(results.items()):
        if not all(s in e["solvers"] for s in solvers):
            continue
        feas = [f for r in e["solvers"].values() for f, v in zip(r["f"], r["viol"]) if v <= feas_tol]
        if not feas:
            continue
        f_low = min(feas)
        if e.get("fstar") is not None:
            f_low = min(f_low, e["fstar"])
        f_start = e["f_start"]
        if not np.isfinite(f_start) or f_start - f_low <= 1e-12 * max(1.0, abs(f_low)):
            continue  # the start is already optimal
        names.append(name)
        ns.append(e["n"])
        row_e, row_t = [], []
        for s in solvers:
            k, t = first_hit(e["solvers"][s], f_start, f_low, tau, feas_tol)
            row_e.append(k)
            row_t.append(t)
        ev.append(row_e)
        tm.append(row_t)
    return solvers, names, np.array(ns), np.array(ev, float), np.array(tm, float)


def performance_profile(T, alphas):
    best = np.min(T, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.where(np.isfinite(T), T / best, np.inf)
    return np.array([[np.mean(R[:, s] <= a) for a in alphas] for s in range(T.shape[1])])


def data_profile(T, ns, kappas):
    K = T / (ns[:, None] + 1)
    return np.array([[np.mean(K[:, s] <= k) for k in kappas] for s in range(T.shape[1])])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--taus", default="1e-3,1e-5,1e-7")
    ap.add_argument("--feas-tol", type=float, default=1e-8)
    ap.add_argument("--label", default="")
    args = ap.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = {}
    for fn in args.files:
        with open(fn) as fh:
            results.update(json.load(fh))
    os.makedirs(args.out, exist_ok=True)
    taus = [float(t) for t in args.taus.split(",")]
    summary = []
    fig, axes = plt.subplots(3, len(taus), figsize=(4.2 * len(taus), 10), squeeze=False)
    for j, tau in enumerate(taus):
        solvers, names, ns, ev, tm = costs(results, tau, args.feas_tol)
        if not names:
            continue
        alphas = np.logspace(0, 3, 200)
        kappas = np.logspace(-1, 3, 200)
        for row, (T, xs, prof, xlabel) in enumerate([
            (ev, alphas, performance_profile(ev, alphas), "ratio to best (evaluations)"),
            (tm, alphas, performance_profile(tm, alphas), "ratio to best (time)"),
            (ev, kappas, data_profile(ev, ns, kappas), "evaluations / (n + 1)"),
        ]):
            ax = axes[row, j]
            for s, name in enumerate(solvers):
                ax.step(xs, prof[s], where="post", label=name, lw=1.6)
            ax.set_xscale("log")
            ax.set_ylim(0, 1.02)
            ax.set_xlabel(xlabel)
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(f"tau = {tau:g}  ({len(names)} problems)")
            if j == 0:
                ax.set_ylabel(["performance profile", "performance profile", "data profile"][row])
        for s, name in enumerate(solvers):
            solved = np.isfinite(ev[:, s])
            summary.append((tau, name, int(solved.sum()), len(names),
                            float(np.median(ev[solved, s])) if solved.any() else np.inf,
                            float(np.mean(ev[:, s] == ev.min(axis=1)))))
    axes[0, 0].legend(loc="lower right", fontsize=8)
    fig.suptitle(args.label)
    fig.tight_layout()
    path = os.path.join(args.out, "profiles.png")
    fig.savefig(path, dpi=130)
    lines = ["| tau | solver | solved | median evaluations (solved) | fastest (evaluations) |", "|---|---|---|---|---|"]
    for tau, name, k, N, med, win in summary:
        lines.append(f"| {tau:g} | {name} | {k}/{N} | {med:.0f} | {100 * win:.0f} % |")
    table = "\n".join(lines)
    with open(os.path.join(args.out, "summary.md"), "w") as fh:
        fh.write(table + "\n")
    rst = [".. csv-table::", '   :header: "tau", "solver", "solved", "median evaluations (solved)", "fastest (evaluations)"', ""]
    for tau, name, k, N, med, win in summary:
        rst.append(f'   "{tau:g}", "{name}", "{k}/{N}", "{med:.0f}", "{100 * win:.0f} %"')
    with open(os.path.join(args.out, "summary.rst"), "w") as fh:
        fh.write("\n".join(rst) + "\n")
    print(table)
    print("figure:", path)


if __name__ == "__main__":
    main()
