"""HomeoQN (nonlinear constraints) on experiment E1 of gemseo-nlp: 14 HS problems + Power2, 10 starts.

Reads the problem definitions of gemseo-nlp (not modified) and writes records in the format of
benchmarks/nonlinear/results/E1.jsonl, so that ``summarize.py`` compares HomeoQN with the solvers run
there. Every evaluation computes f, grad f, c and its Jacobian once: f = g = c = cj = evaluations.

    GEMSEO_NLP=/path/to/gemseo-nlp python research/run_nl_e1.py results.jsonl
"""

import json
import os
import sys
import time
import warnings

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "benchmarks"))
sys.path.insert(0, os.path.join(os.environ.get("GEMSEO_NLP", os.path.join(HERE, "..", "..", "gemseo-nlp")), "benchmarks"))
from nlpbench import experiments as E  # noqa: E402
from nlpbench import harness as Hh  # noqa: E402
from problems import Problem  # noqa: E402
from homeo_nl import homeo_nl  # noqa: E402


def build(spec, x0):
    Aub, bub, Aeq, beq, nls = [], [], [], [], []
    for con in spec.cons:
        if con.linear:
            (Aeq if con.kind == "eq" else Aub).append(np.atleast_2d(con.matrix))
            (beq if con.kind == "eq" else bub).append(-np.atleast_1d(con.offset))
        else:
            nls.append(con)
    log = []

    def cons(x):
        if not nls:
            return np.zeros(0), np.zeros((0, spec.n)), np.zeros(0, bool)
        vals = [np.atleast_1d(c.fun(x)) for c in nls]
        jacs = []
        for c in nls:
            j = c.jac(x)
            jacs.append(j.toarray() if sp.issparse(j) else np.atleast_2d(np.asarray(j, float)))
        kinds = np.concatenate([np.full(v.size, c.kind == "eq") for v, c in zip(vals, nls)])
        return np.concatenate(vals), np.vstack(jacs), kinds

    def fg(x):
        f = float(np.atleast_1d(spec.f(x))[0])
        log.append((f, Hh.violation(spec, x)))
        return f, np.asarray(spec.g(x), float)

    p = Problem(spec.name, spec.n, fg, x0, spec.lb.copy(), spec.ub.copy(),
                A_ub=np.vstack(Aub) if Aub else None, b_ub=np.concatenate(bub) if bub else None,
                A_eq=np.vstack(Aeq) if Aeq else None, b_eq=np.concatenate(beq) if beq else None)
    return p, cons, log


def main(out):
    warnings.filterwarnings("ignore")
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["id"] for l in open(out)}
    with open(out, "a") as fh:
        for key in E.HS:
            for seed in range(10):
                rid = f"E1|{key}|HomeoQN|{seed}"
                if rid in done:
                    continue
                spec = Hh.make_spec(key)
                x0 = Hh.starting_point(spec, seed)
                p, cons, log = build(spec, x0)
                t = time.time()
                err = ""
                try:
                    r = homeo_nl(p, cons, max_eval=5000)
                    msg = r["msg"]
                except Exception as exc:  # recorded, not fatal
                    err, msg = f"{type(exc).__name__}: {exc}"[:200], ""
                feas = [f for f, v in log if v <= 1e-6]
                k = len(log)
                rec = dict(problem=key, algo="HomeoQN", seed=seed, budget=5000, exp="E1", id=rid, n=spec.n,
                           error=err, message=msg, time=time.time() - t, f=k, g=k, c=k, cj=k,
                           f_best=min(feas) if feas else None, viol=log[-1][1] if log else None,
                           f_opt_known=spec.f_opt)
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(f"{key:7s} seed {seed}: {k:4d} ev  f_best={rec['f_best']}  {err or msg}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
