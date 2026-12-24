"""HomeoQN, two versions, or IPOPT-LBFGS (first argument "ipopt"), on the same instances, starts and time limits as the matrix-free competitors
(``check_large.py``: 240 s at S, 900 s at M). From benchmarks/: python -m structures.check_homeo [ipopt] S|M family[:split]...
-> results/hq_<family>_<split>_<size>.json (ip_... for IPOPT), one run at a time."""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from .check_large import OUT  # noqa: E402
from .registry import load  # noqa: E402
from .runner import run  # noqa: E402


def main():
    args = sys.argv[1:]
    ipopt = args[0] == "ipopt"
    size, *fams = args[1:] if ipopt else args
    solvers, tag = (("IPOPT-LBFGS",), "ip") if ipopt else (("HomeoQN", "HomeoQN-step"), "hq")
    for a in fams:
        f, _, s = a.partition(":")
        for split in (s,) if s else ("tuning", "validation"):
            out = []
            for start in load(f, size, split).starts if size == "S" else ("uniform",):
                for solver in solvers:
                    r = run(dict(family=f, size=size, split=split, start=start, solver=solver,
                                 seconds=240.0 if size == "S" else 900.0, keep_x=True, memory=14.0 if ipopt else 3.0))  # address space: MUMPS reserves up to 10 GB, 1.4 GB used
                    for key in ("x", "x_feas"):
                        if key in r:
                            r[key] = [float(f"{v:.8g}") for v in r[key]]
                    out.append(r)
                    k = r.get("counters", {})
                    print(f"{r.get('instance', f)} {solver:13s}{start:11s}f={r.get('f', 0):.6g} viol={r.get('viol', 9):.1e} "
                          f"kkt={r.get('kkt', 9):.0e} t={r.get('time', 0):.0f}s it={sum(r.get('iterations', []))} nf={k.get('f', 0)} "
                          f"fact={k.get('factor', 0)} rhs={k.get('rhs', 0)} jvp={k.get('jvp', 0)} vjp={k.get('vjp', 0)} "
                          f"split={r.get('qp_split')}/{r.get('qp')} {r.get('solver_commit', '')} {r['cause']} {r['message'][:80]}",
                          flush=True)
                    (OUT / f"{tag}_{f}_{split}_{size}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
