"""Second validation: the configurations of the splits "holdout1" and "holdout2" (registry.py), which no compared solver had seen when
they were fixed. The protocol is in SPEC.md, section 9; the solvers are those of the other campaigns, unchanged.
From benchmarks/:
python -m structures.holdout refs S|M [processes]     reference runs from the starts of each instance (reference_runs.py)
python -m structures.holdout run S|M [processes]      the solvers, in a shuffled order (fixed seed), one file per run
python -m structures.holdout polish S|M [processes]   reference runs again, from the final points of the solvers
python -m structures.holdout report S|M               references, verdicts, times -> results/holdout/report_<size>.json
Files in results/holdout/<size>/; what is already there is skipped, so an interrupted campaign can go on."""

from __future__ import annotations

import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from .check_large import OUT  # noqa: E402
from .problem import kkt_residual  # noqa: E402
from .registry import load  # noqa: E402
from .runner import LEVELS, run, verdict  # noqa: E402

HOLD = OUT / "holdout"
INSTANCES = [(f, s) for f in ("B2", "B3", "Cs", "D") for s in ("holdout1", "holdout2")]
SOLVERS = ("HomeoQN", "HomeoQN-step", "IPOPT-LBFGS", "MMA-KS", "ALGENCAN")
SECONDS = {"S": 240.0, "M": 900.0}


def jobs(size):
    out = []
    for f, sp in INSTANCES:
        starts = list(load(f, "S", sp).starts) if size == "S" else ["uniform"]
        for s in SOLVERS + (("SLSQP",) if size == "S" else ()):
            if (s, f) == ("MMA-KS", "Cs"):  # no linear rows
                continue
            three = size == "M" and f in ("Cs", "D") and s in ("HomeoQN", "IPOPT-LBFGS")
            out += [(s, f, sp, x, k) for x in starts for k in ((1, 2, 3) if three else (1,))]
    random.Random(0).shuffle(out)
    return out


def one(size, job):
    s, f, sp, start, k = job
    path = HOLD / size / f"{s}_{f}_{sp}_{start}_{k}.json"
    if path.exists():
        return
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    r = run(dict(family=f, size=size, split=sp, start=start, solver=s, seconds=SECONDS[size], keep_x=True,
                 memory=14.0 if s == "IPOPT-LBFGS" else 3.0))
    r.pop("log", None)
    for key in ("x", "x_feas"):
        if key in r:
            r[key] = [float(f"{v:.8g}") for v in r[key]]
    r.update(started=t0, repeat=k)
    path.write_text(json.dumps(r, indent=1, default=float))
    print(f"{t0} {r.get('instance', f)} {s} {start} #{k} f={r.get('f', 0):.7g} viol={r.get('viol', 9):.1e} t={r.get('time', 0):.1f}s "
          f"nf={r.get('counters', {}).get('f', 0)} {r.get('solver_commit', '')} {r['cause']} {r['message'][:50]}", flush=True)


def reference(a):
    size, f, sp, name, x0 = a
    from .reference_runs import sand, solve

    path = HOLD / size / f"ref_{f}_{sp}_{name}.json"
    if path.exists():
        return
    p = load(f, size, sp)
    x, r = (solve if f == "D" else sand)(p, p.starts[name] if x0 is None else np.array(x0), 1200.0 if f == "D" else 600.0)
    r.update(instance=p.name, family=f, split=sp, size=size, solver="reference", start=name, x=[float(f"{v:.12g}") for v in x])
    path.write_text(json.dumps(r, indent=1, default=float))
    print(p.name, name, f"f={r['f']:.8g} viol={r['viol']:.1e} t={r['time']:.0f}s it={sum(r['iterations'])} {r['message'][:45]}", flush=True)


def recorded(size, refs=False):
    return [json.loads(q.read_text()) for q in sorted((HOLD / size).glob("*.json")) if q.name.startswith("ref_") == refs]


def report(size):
    runs, refs, out = recorded(size), recorded(size, True), {}
    for f, sp in INSTANCES:
        p = load(f, size, sp)
        mine = [q for q in runs if (q["family"], q["split"]) == (f, sp)]
        rr = [q for q in refs if (q["family"], q["split"]) == (f, sp)]
        ok = [q for q in rr + mine if not q.get("cause") and q["viol"] <= 1e-6]
        b = min(ok, key=lambda q: q["f"])
        lb = p.reference()["lower_bound"] if f[0] == "B" else None
        v = sorted(q["f"] for q in rr if q["viol"] <= 1e-6)
        ref = dict(value=b["f"], by=f"{b['solver']} from {b['start']}", violation=b["viol"], lower_bound=lb,
                   kkt=kkt_residual(p, np.clip(b["x"], p.lb, p.ub)), reference_runs=len(rr), feasible=len(v), values=[v[0], v[-1]])
        out[p.name] = dict(reference=ref, runs=[dict({k: q.get(k) for k in ("solver", "start", "repeat", "cause", "message", "f", "viol", "kkt",
                           "time", "iterations", "counters", "solver_commit", "started")}, gap=None if q["cause"] else q["f"] / b["f"] - 1,
                           **{l: verdict(q, b["f"], l) for l in LEVELS}) for q in mine])
        print(f"\n{p.name} n={p.n} m={p.m} {ref}")
        for s in dict.fromkeys(q["solver"] for q in mine):
            q = [q for q in out[p.name]["runs"] if q["solver"] == s and q["repeat"] == 1]
            g = [100 * r["gap"] for r in q if r["gap"] is not None]
            t = [r["time"] for r in out[p.name]["runs"] if r["solver"] == s and r["time"]]
            print(f"  {s:13s}{[sum(r[l] == 'solved' for r in q) for l in LEVELS]} / {len(q)}  gap% {min(g, default=np.nan):.3f} "
                  f"{np.median(g or [np.nan]):.3f} {max(g, default=np.nan):.3f}  viol {max([r['viol'] for r in q if r['viol'] is not None], default=np.nan):.1e}  "
                  f"t {min(t, default=np.nan):.1f} to {max(t, default=np.nan):.1f}  nf {[r['counters'].get('f') for r in q if r['counters']][:3]} "
                  f"{ {r['cause'] for r in q if r['cause']} or ''}")
    (HOLD / f"report_{size}.json").write_text(json.dumps(out, indent=1, default=float))


def main():
    what, size = sys.argv[1:3]
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    (HOLD / size).mkdir(parents=True, exist_ok=True)
    if what == "run":
        with ThreadPoolExecutor(k) as ex:
            list(ex.map(lambda j: one(size, j), jobs(size)))
    elif what == "refs":
        with ProcessPoolExecutor(k) as ex:
            list(ex.map(reference, [(size, f, sp, x, None) for f, sp in INSTANCES for x in load(f, size, sp).starts]))
    elif what == "polish":
        todo = [(size, q["family"], q["split"], f"{q['solver']}_{q['start']}", q["x"]) for q in recorded(size)
                if q["repeat"] == 1 and "x" in q]
        with ProcessPoolExecutor(k) as ex:
            list(ex.map(reference, todo))
    else:
        report(size)


if __name__ == "__main__":
    main()
