"""Run solvers on the stress-constrained L-bracket through GEMSEO.

Usage::

    python run.py --sizes 20,30,40 --algos PolyQN,IPOPT_LM --sigma 40 --out results/lbracket.jsonl

Each run happens in a forked child (killed after ``--timeout``). It records the number of finite-element
solves (distinct designs) and of adjoint Jacobians (``m`` right-hand sides each), the wall time, the
final volume and maximum constraint value, and saves the final design (``results/designs``).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from lbracket import LBracket  # noqa: E402

SETTINGS = {
    "PolyQN": dict(algo_name="PolyQN"),
    "IPOPT_LM": dict(algo_name="IPOPT_LM"),
    "IPOPT_LM_adaptive": dict(algo_name="IPOPT_LM", mu_strategy="adaptive"),
    "SLSQP": dict(algo_name="SLSQP", ftol_rel=0.0, ftol_abs=0.0, xtol_rel=0.0, xtol_abs=0.0),
}


def build(pb: LBracket, x0: float):
    from gemseo.algos.design_space import DesignSpace
    from gemseo.algos.optimization_problem import OptimizationProblem
    from gemseo.core.mdo_functions.mdo_function import MDOFunction

    ds = DesignSpace()
    ds.add_variable("rho", pb.n, lower_bound=0.0, upper_bound=1.0, value=np.full(pb.n, x0))
    problem = OptimizationProblem(ds)
    problem.objective = MDOFunction(pb.volume, "volume", jac=pb.volume_grad)
    problem.add_constraint(MDOFunction(pb.constraints, "stress", jac=pb.jacobian),
                           constraint_type=MDOFunction.ConstraintType.INEQ)
    return problem


def run_one(task):
    from gemseo import configure_logger, execute_algo
    import logging

    configure_logger(level=logging.ERROR)
    import polyqn  # noqa: F401

    try:
        import gemseo_nlp  # noqa: F401
    except ImportError:
        pass
    pb = LBracket(N=task["N"], sigma_lim=task["sigma"])
    problem = build(pb, task["x0"])
    settings = dict(SETTINGS[task["algo"]])
    t0 = time.perf_counter()
    rec = dict(task, n=pb.n, m=pb.m, error="")
    try:
        res = execute_algo(problem, max_iter=task["budget"], store_jacobian=False, **settings)
        rec["message"] = str(res.message)[:150]
    except Exception as err:  # noqa: BLE001
        rec["error"] = f"{type(err).__name__}: {str(err)[:200]}"
    rec["time"] = time.perf_counter() - t0
    rec["fe_solves"], rec["adjoints"] = pb.n_solve, pb.n_adjoint
    # best design: lowest volume among designs with max constraint <= tol (constraints recomputed)
    best = None
    xs = problem.database.get_x_vect_history()
    hist = []
    for k, x in enumerate(xs):
        g = float(np.max(pb.constraints(x)))
        v = pb.volume(x)
        hist.append((k + 1, v, g))
        if g <= task["ctol"] and (best is None or v < best[1]):
            best = (x, v, g)
    rec["history"] = hist
    rec["n_designs"] = len(xs)
    if best is not None:
        rec["volume"], rec["max_g"] = best[1], best[2]
        os.makedirs("results/designs", exist_ok=True)
        np.save(f"results/designs/{task['algo']}_N{task['N']}.npy", pb.H @ best[0])
    else:
        rec["volume"], rec["max_g"] = None, min(h[2] for h in hist) if hist else None
    return rec


def _child(task, conn):
    try:
        conn.send(run_one(task))
    except BaseException as err:  # noqa: BLE001
        conn.send(dict(task, error=f"crash: {err}"))


def run(task):
    ctx = mp.get_context("fork")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(task, child))
    proc.start()
    if parent.poll(task["timeout"]):
        rec = parent.recv()
    else:
        rec = dict(task, error="timeout")
    proc.kill()
    proc.join()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="20,30,40")
    ap.add_argument("--algos", default="PolyQN,IPOPT_LM")
    ap.add_argument("--sigma", type=float, default=40.0)
    ap.add_argument("--x0", type=float, default=1.0)
    ap.add_argument("--budget", type=int, default=500)
    ap.add_argument("--ctol", type=float, default=1e-6)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--out", default="results/lbracket.jsonl")
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    for N in map(int, args.sizes.split(",")):
        for algo in args.algos.split(","):
            task = dict(N=N, algo=algo, sigma=args.sigma, x0=args.x0, budget=args.budget, ctol=args.ctol,
                        timeout=args.timeout)
            rec = run(task)
            with open(args.out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"N={N:3d} n={rec.get('n')} {algo:18s} vol={rec.get('volume')} max_g={rec.get('max_g')} "
                  f"fe={rec.get('fe_solves')} adj={rec.get('adjoints')} t={rec.get('time', 0):.1f}s "
                  f"{rec.get('error', '')} {rec.get('message', '')[:60]}", flush=True)


if __name__ == "__main__":
    main()
