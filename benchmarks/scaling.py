"""Scaling of polyqn on the panel-sizing family (direct API, no GEMSEO overhead).

    python scaling.py --sizes 5,10,20,35,50 [--slsqp-max-n 900]
"""

import argparse
import os
import sys
import time
import tracemalloc

import numpy as np
from scipy.optimize import minimize as sp_minimize

sys.path.insert(0, os.path.dirname(__file__))
from panels import panel_problem  # noqa: E402

import polyqn  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="5,10,20,35,50")
    ap.add_argument("--slsqp-max-n", type=int, default=900)
    args = ap.parse_args(argv)
    print("| n | m | nnz | polyqn evals | polyqn time [s] | polyqn peak memory [MB] | SLSQP calls | SLSQP time [s] |")
    print("|---|---|---|---|---|---|---|---|")
    for N in (int(s) for s in args.sizes.split(",")):
        A, b, fg, x0 = panel_problem(N)
        n = len(x0)
        t = time.perf_counter()
        r = polyqn.minimize(fg, x0, jac=True, A_ub=A, b_ub=b)
        el = time.perf_counter() - t
        tracemalloc.start()
        polyqn.minimize(fg, x0, jac=True, A_ub=A, b_ub=b)
        peak = tracemalloc.get_traced_memory()[1] / 1e6
        tracemalloc.stop()
        hist = np.array([h[1] for h in r.history])
        hit = int(np.argmax(hist - r.fun <= 1e-6 * (1 + abs(r.fun)))) + 1
        cell = "–", "–"
        if n <= args.slsqp_max_n:
            Ad = A.toarray()
            calls = [0]

            def fun(x):
                calls[0] += 1
                return fg(x)[0]

            def jac(x):
                calls[0] += 1
                return fg(x)[1]

            t = time.perf_counter()
            rs = sp_minimize(fun, x0, jac=jac, method="SLSQP",
                             constraints=[dict(type="ineq", fun=lambda x: b - Ad @ x, jac=lambda x: -Ad)],
                             options=dict(ftol=1e-12, maxiter=2000))
            cell = f"{calls[0]} (f={rs.fun:.8f})", f"{time.perf_counter() - t:.2f}"
        print(f"| {n} | {A.shape[0]} | {A.nnz} | {hit} (to 1e-6), {r.nfev} total, f={r.fun:.8f} | {el:.2f} | {peak:.1f} | {cell[0]} | {cell[1]} |",
              flush=True)


if __name__ == "__main__":
    main()
