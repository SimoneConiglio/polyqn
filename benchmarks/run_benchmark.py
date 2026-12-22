"""Run optimisers through GEMSEO on a problem suite and store every evaluation.

Every solver starts from the same feasible point: the projection of the problem's
starting point onto the feasible set. ``polyqn`` requires a feasible start (it projects
by itself), and the others are not penalised by it. Every call to the objective is logged
with its value, constraint violation and time stamp. GEMSEO caches by design vector, so a
gradient at an already evaluated point is not counted twice.

Examples::

    python run_benchmark.py --suite hs --out results/hs.json
    python run_benchmark.py --suite cutest --s2mpj /path/to/S2MPJ --max-n 200 --out results/cutest.json
    python run_benchmark.py --suite panels --sizes 5,10,20 --solvers PolyQN,SLSQP --out results/panels.json
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import tempfile
import sys
import time
import traceback

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(__file__))
from problems import Problem, cutest_candidates, cutest_problem, hs_problems, panel_problems  # noqa: E402

from gemseo import configure_logger, execute_algo  # noqa: E402
from gemseo.algos.design_space import DesignSpace  # noqa: E402
from gemseo.algos.optimization_problem import OptimizationProblem  # noqa: E402
from gemseo.core.mdo_functions.mdo_function import MDOFunction  # noqa: E402
from gemseo.core.mdo_functions.mdo_linear_function import MDOLinearFunction  # noqa: E402

import polyqn  # noqa: E402

DEFAULT_SOLVERS = ["PolyQN", "SLSQP", "NLOPT_SLSQP", "NLOPT_MMA"]


def feasible_start(p: Problem) -> np.ndarray:
    x0 = np.clip(p.x0, p.lb, p.ub)
    x, viol = polyqn.project(polyqn.LinearConstraints(p.n, p.A_ub, p.b_ub, p.A_eq, p.b_eq,
                                                      list(zip(p.lb, p.ub))), x0, tol=1e-10)
    return x


def gemseo_problem(p: Problem, x_start: np.ndarray, log: list, dense: bool):
    ds = DesignSpace()
    ds.add_variable("x", size=p.n,
                    lower_bound=np.where(np.isfinite(p.lb), p.lb, -np.inf),
                    upper_bound=np.where(np.isfinite(p.ub), p.ub, np.inf),
                    value=np.clip(x_start, p.lb, p.ub))
    pb = OptimizationProblem(ds)
    cache = {}
    t0 = [None]

    def value_and_grad(x):
        key = x.tobytes()
        if key not in cache:
            if t0[0] is None:
                t0[0] = time.perf_counter()
            f, g = p.fg(x)
            cache.clear()
            cache[key] = (f, g)
            log.append((float(f), p.violation(x), time.perf_counter() - t0[0], p.violation(x, relative=False)))
        return cache[key]

    pb.objective = MDOFunction(lambda x: value_and_grad(x)[0], "f", jac=lambda x: value_and_grad(x)[1])

    def mat(A):
        return (A.toarray() if sp.issparse(A) else np.asarray(A)) if dense else sp.csr_matrix(A)

    if p.A_ub is not None:
        pb.add_constraint(MDOLinearFunction(mat(p.A_ub), "g", value_at_zero=-np.asarray(p.b_ub)),
                          constraint_type=MDOFunction.ConstraintType.INEQ)
    if p.A_eq is not None:
        pb.add_constraint(MDOLinearFunction(mat(p.A_eq), "h", value_at_zero=-np.asarray(p.b_eq)),
                          constraint_type=MDOFunction.ConstraintType.EQ)
    return pb


def _child(p, solver, x_start, max_iter, max_time, log_path):
    configure_logger(level=logging.ERROR)
    logging.getLogger("gemseo").setLevel(logging.ERROR)
    log = _FileLog(log_path)
    if solver == "HomeoQN":  # research solver (research/homeo_qn.py), run directly, same logging
        _child_homeo(p, x_start, max_iter, log, log_path)
        return
    dense = p.n * max(p.m, 1) <= 4_000_000
    pb = gemseo_problem(p, x_start, log, dense)
    settings = dict(max_iter=max_iter, max_time=max_time, ftol_rel=1e-14, ftol_abs=1e-14,
                    xtol_rel=1e-14, xtol_abs=1e-14)
    status = "ok"
    try:
        execute_algo(pb, algo_name=solver, **settings)
    except Exception as exc:  # a failing solver is recorded, not fatal
        status = f"error: {type(exc).__name__}: {exc}"[:300]
    with open(log_path + ".status", "w") as fh:
        fh.write(status)


def _child_homeo(p, x_start, max_iter, log, log_path):
    import copy

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research"))
    from homeo_qn import homeo_qn

    t0 = [None]

    def fg(x):
        if t0[0] is None:
            t0[0] = time.perf_counter()
        f, g = p.fg(x)
        log.append((float(f), p.violation(x), time.perf_counter() - t0[0], p.violation(x, relative=False)))
        return f, g

    q = copy.copy(p)
    q.fg, q.x0 = fg, np.clip(x_start, p.lb, p.ub)
    status = "ok"
    try:
        r = homeo_qn(q, max_eval=max_iter)
        if r["artificial_bound_active"]:
            status = "ok (artificial bound active)"
    except Exception as exc:
        status = f"error: {type(exc).__name__}: {exc}"[:300]
    with open(log_path + ".status", "w") as fh:
        fh.write(status)


class _FileLog(list):
    """List of evaluations that is also appended to a file (kept if the run is killed)."""

    def __init__(self, path):
        super().__init__()
        self._fh = open(path, "a")

    def append(self, item):
        super().append(item)
        self._fh.write(json.dumps(item) + "\n")
        self._fh.flush()


def run_one(p: Problem, solver: str, x_start, max_iter: int, max_time: float) -> dict:
    """Run one solver in a child process, killed after ``max_time + 30`` seconds."""
    with tempfile.TemporaryDirectory() as tmp:
        log_path = os.path.join(tmp, "log.jsonl")
        open(log_path, "w").close()
        ctx = mp.get_context("fork")
        proc = ctx.Process(target=_child, args=(p, solver, x_start, max_iter, max_time, log_path))
        t = time.perf_counter()
        proc.start()
        proc.join(max_time + 30)
        status = None
        if proc.is_alive():
            proc.kill()
            proc.join()
            status = "killed: time limit"
        wall = time.perf_counter() - t
        with open(log_path) as fh:
            log = [json.loads(line) for line in fh if line.strip()]
        if status is None:
            st = log_path + ".status"
            status = open(st).read() if os.path.exists(st) else f"crashed (exit code {proc.exitcode})"
    return {"f": [e[0] for e in log], "viol": [e[1] for e in log], "t": [e[2] for e in log],
            "viol_abs": [e[3] for e in log], "status": status, "wall": wall}


def problems_for(args):
    if args.suite == "hs":
        yield from hs_problems()
    elif args.suite == "panels":
        yield from panel_problems(tuple(int(s) for s in args.sizes.split(",")))
    elif args.suite == "cutest":
        if not args.s2mpj:
            raise SystemExit("--s2mpj is required for the cutest suite")
        names = cutest_candidates(args.s2mpj, args.max_n)
        if args.only:
            keep = set(args.only.split(","))
            names = [c for c in names if c[0] in keep]
        for name, classification in names:
            try:
                p = cutest_problem(args.s2mpj, name, args.max_n)
            except Exception:
                print(f"  skip {name}: load failed\n{traceback.format_exc(limit=1)}", flush=True)
                continue
            if p is None:
                continue
            p.info["classification"] = classification
            yield p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=["hs", "cutest", "panels"], default="hs")
    ap.add_argument("--s2mpj", help="path of a clone of https://github.com/GrattonToint/S2MPJ")
    ap.add_argument("--max-n", type=int, default=200)
    ap.add_argument("--only", help="comma-separated problem names")
    ap.add_argument("--sizes", default="5,10,20")
    ap.add_argument("--solvers", default=",".join(DEFAULT_SOLVERS))
    ap.add_argument("--budget", type=int, default=100, help="max evaluations per run = budget * (n + 1), capped by --max-iter")
    ap.add_argument("--max-iter", type=int, default=3000)
    ap.add_argument("--max-time", type=float, default=120.0)
    ap.add_argument("--out", default="results/results.json")
    args = ap.parse_args(argv)
    configure_logger(level=logging.ERROR)
    logging.getLogger("gemseo").setLevel(logging.ERROR)
    solvers = args.solvers.split(",")
    results = {}
    if os.path.exists(args.out):
        with open(args.out) as fh:
            results = json.load(fh)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for p in problems_for(args):
        entry = results.setdefault(p.name, {"n": p.n, "m": p.m, "solvers": {}, "info": p.info})
        try:
            x_start = feasible_start(p)
            entry["f_start"] = float(p.fg(x_start)[0])
            entry["viol_start"] = p.violation(x_start)
        except Exception as exc:  # the problem itself fails at the start: record and skip it
            entry["start_error"] = f"{type(exc).__name__}: {exc}"[:200]
            print(f"{p.name:10s} skipped: start evaluation failed ({entry['start_error'][:60]})", flush=True)
            continue
        entry["violation_measure"] = "relative"
        entry["fstar"] = p.fstar
        max_iter = min(args.max_iter, args.budget * (p.n + 1))
        line = [f"{p.name:10s} n={p.n:5d} m={p.m:5d}"]
        for s in solvers:
            if s in entry["solvers"]:
                continue
            r = run_one(p, s, x_start, max_iter, args.max_time)
            entry["solvers"][s] = r
            feas = [f for f, v in zip(r["f"], r["viol"]) if v <= 1e-6]
            line.append(f"{s}: {len(r['f'])} ev, f={min(feas) if feas else np.nan:.6g}"
                        + ("" if r["status"] == "ok" else " [" + r["status"][:40] + "]"))
        print(" | ".join(line), flush=True)
        with open(args.out, "w") as fh:
            json.dump(results, fh)


if __name__ == "__main__":
    main()
