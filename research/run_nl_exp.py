"""HomeoQN (nonlinear constraints) on experiments E2 and E3 of gemseo-nlp.

The instances (problem, seed, budget, timeout) are those of the reference records in
benchmarks/nonlinear/results/<E>.jsonl. Same records and same rules as there: f_best is the best value
among the evaluated points with violation <= 1e-6. Each evaluation computes f, grad f, c and its
(dense) Jacobian once: f = g = c = cj = evaluations. One process per run, killed at the timeout.

    GEMSEO_NLP=/path/to/gemseo-nlp python research/run_nl_exp.py E2 results.jsonl [processes]
"""

import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_nl_e1 as R1  # noqa: E402  (sets the paths of gemseo-nlp)

Hh = R1.Hh


def _dense(spec):
    """Linear rows as dense arrays, which is what ``build`` stacks."""
    for con in spec.cons:
        if con.linear and sp.issparse(con.matrix):
            object.__setattr__(con, "matrix", con.matrix.toarray())
    return spec


def child(task, conn):
    warnings.filterwarnings("ignore")
    spec = Hh.make_spec(task["problem"])
    x0 = Hh.starting_point(spec, task["seed"])
    p, cons, log = R1.build(_dense(spec), x0)
    fg0, best, hist = p.fg, [np.inf, None], []

    def fg(x):
        out = fg0(x)
        f, v = log[-1]
        if v <= 1e-6 and f < best[0]:
            best[:] = [f, np.array(x)]
            hist.append([len(log), f])
        return out

    p.fg = fg
    err = msg = ""
    x = None
    t = time.time()
    try:
        r = R1.homeo_nl(p, cons, max_eval=task["budget"])
        msg, x = r["msg"], r["x"]
    except Exception as exc:  # recorded, not fatal
        err = f"{type(exc).__name__}: {exc}"[:200]
    dt, k = time.time() - t, len(log)
    kkt = None
    if best[1] is not None:
        try:
            kkt = Hh.kkt_residual(Hh.make_spec(task["problem"]), best[1])
        except Exception:
            pass
    conn.send(dict(n=spec.n, history=hist, error=err, message=msg, time=dt, f=k, g=k, c=k, cj=k,
                   f_best=best[0] if best[1] is not None else None, kkt=kkt,
                   viol=Hh.violation(spec, best[1]) if best[1] is not None else (log[-1][1] if log else None),
                   viol_end=Hh.violation(spec, x) if x is not None else None, f_opt_known=spec.f_opt))


def run(task):
    a, b = mp.get_context("spawn").Pipe(False)
    pr = mp.get_context("spawn").Process(target=child, args=(task, b))
    t = time.time()
    pr.start()
    b.close()
    out = None
    try:
        if a.poll(task["timeout"] + 30):
            out = a.recv()
    except EOFError:
        pass
    if out is None:
        out = dict(error="timeout" if pr.is_alive() else "process died", message="", time=time.time() - t, f=0,
                   g=0, c=0, cj=0, f_best=None, kkt=None, viol=None, f_opt_known=None)
        pr.kill()
    pr.join()
    return {**task, **out}


def main(exp, out, procs=2):
    ref = os.path.join(HERE, "..", "benchmarks", "nonlinear", "results", f"{exp}.jsonl")
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    tasks = {}
    for l in open(ref):
        r = json.loads(l)
        rid = f"{exp}|{r['problem']}|HomeoQN|{r['seed']}"
        if rid not in done:
            tasks[rid] = dict(problem=r["problem"], algo="HomeoQN", seed=r["seed"], budget=r["budget"],
                              timeout=r["timeout"], exp=exp, id=rid, m=r["m"], family=r["family"])
    with open(out, "a") as fh, ThreadPoolExecutor(procs) as pool:
        for r in pool.map(run, tasks.values()):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{r['problem']:26s} {r['seed']} f={r['f']:5d} {r['time']:7.2f}s f_best={r['f_best']} "
                  f"kkt={r['kkt']} {r['error'] or r['message']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2)
