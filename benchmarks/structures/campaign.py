"""Timed campaign: HomeoQN (two versions) and IPOPT-LBFGS on B2, B3, Cs, D at n = 1000, uniform start, 900 s, in a shuffled
order (fixed seed), so that the drift of the machine is not taken for a difference between solvers. Repeats: three for
Cs clamped and D, for HomeoQN and IPOPT-LBFGS. From benchmarks/: python -m structures.campaign NAME [processes, 2 by default]
-> results/NAME/<solver>_<family>_<split>_<repeat>.json, one file per run; runs already there are skipped.
python -m structures.campaign NAME collect: the first repeats, fixed beforehand as those of the tables, go to hq_*_M.json
and ip_*_M.json."""

from __future__ import annotations

import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from .check_large import OUT  # noqa: E402
from .runner import run  # noqa: E402

SOLVERS = ("HomeoQN", "HomeoQN-step", "IPOPT-LBFGS")
INSTANCES = [(f, s) for f in ("B2", "B3", "Cs", "D") for s in ("tuning", "validation")]


def jobs():
    out = [(s, f, sp, 1) for s in SOLVERS for f, sp in INSTANCES]
    out += [(s, f, sp, k) for s in ("HomeoQN", "IPOPT-LBFGS") for k in (2, 3)
            for f, sp in (("Cs", "validation"), ("D", "tuning"), ("D", "validation"))]
    random.Random(0).shuffle(out)
    return out


def one(folder, job):
    solver, f, split, k = job
    path = folder / f"{solver}_{f}_{split}_{k}.json"
    if path.exists():
        return
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    r = run(dict(family=f, size="M", split=split, start="uniform", solver=solver, seconds=900.0, keep_x=True,
                 memory=14.0 if solver == "IPOPT-LBFGS" else 3.0))
    for key in ("x", "x_feas"):
        if key in r:
            r[key] = [float(f"{v:.8g}") for v in r[key]]
    r.update(started=t0, repeat=k)
    path.write_text(json.dumps(r, indent=1, default=float))
    print(f"{t0} {r.get('instance', f)} {solver} #{k} f={r.get('f', 0):.6g} viol={r.get('viol', 9):.1e} t={r.get('time', 0):.0f}s "
          f"it={sum(r.get('iterations', []))} nf={r.get('counters', {}).get('f', 0)} {r.get('solver_commit', '')} {r['cause']} {r['message'][:50]}",
          flush=True)


def main():
    folder = OUT / sys.argv[1]
    folder.mkdir(exist_ok=True)
    arg = sys.argv[2] if len(sys.argv) > 2 else "2"
    if arg == "collect":
        for f, sp in INSTANCES:
            for tag, solvers in (("hq", SOLVERS[:2]), ("ip", SOLVERS[2:])):
                rs = [json.loads((folder / f"{s}_{f}_{sp}_1.json").read_text()) for s in solvers]
                (OUT / f"{tag}_{f}_{sp}_M.json").write_text(json.dumps(rs, indent=1, default=float))
        return
    with ThreadPoolExecutor(int(arg)) as ex:
        list(ex.map(lambda j: one(folder, j), jobs()))


if __name__ == "__main__":
    main()
