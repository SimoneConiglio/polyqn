"""Cost of one evaluation. From benchmarks/: python -m structures.cost [families]  -> results/cost[_families].json"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from .registry import FAMILIES, load  # noqa: E402


def median(fun, k=3):
    t = []
    for _ in range(k):
        t0 = time.perf_counter()
        fun()
        t.append(time.perf_counter() - t0)
    return float(np.median(t))


def main():
    out = []
    print(f"{'instance':28s}{'n':>7s}{'m':>8s}{'linear':>7s}{'dofs':>7s}{'f+c':>9s}{'grad':>9s}{'jvp':>9s}{'vjp':>9s}  [ms]  dense J")
    for f in sys.argv[1:] or FAMILIES:
        for size in "SML":
            p = load(f, size, "validation")
            rng = np.random.default_rng(0)
            x, v, w = p.x0, rng.standard_normal(p.n), rng.standard_normal(p.m)

            def new():
                x[0] *= 1 + 1e-9
                p.f(x), p.c(x)

            r = dict(instance=p.name, n=p.n, m=p.m, linear=p.meta["linear_rows"], dofs=p.meta.get("dofs", 0), f_c=median(new),
                     grad=median(lambda: p.grad(x)), jvp=median(lambda: p.jvp(x, v)) if p.m else 0.0,
                     vjp=median(lambda: p.vjp(x, w)) if p.m else 0.0, dense_jacobian_GB=8e-9 * p.m * p.n)
            out.append(r)
            print(f"{r['instance']:28s}{r['n']:7d}{r['m']:8d}{r['linear']:7d}{r['dofs']:7d}"
                  + "".join(f"{1e3 * r[k]:9.2f}" for k in ("f_c", "grad", "jvp", "vjp"))
                  + f"        {'sparse' if p.jac_is_sparse else format(r['dense_jacobian_GB'], '.2f') + ' GB'}")
    (Path(__file__).parent / "results" / ("_".join(["cost", *sys.argv[1:]]) + ".json")).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
