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
    "PolyQN_ip": dict(algo_name="PolyQN", subproblem="ip"),
    "IPOPT_LM": dict(algo_name="IPOPT_LM"),
    "IPOPT_LM_adaptive": dict(algo_name="IPOPT_LM", mu_strategy="adaptive"),
    "NLOPT_MMA": dict(algo_name="NLOPT_MMA", ftol_rel=0.0, ftol_abs=0.0, xtol_rel=0.0, xtol_abs=0.0),
    "SLSQP": dict(algo_name="SLSQP", ftol_rel=0.0, ftol_abs=0.0, xtol_rel=0.0, xtol_abs=0.0),
}


AGG = {  # aggregate, its Jacobian, the local constraints it aggregates
    "uar": lambda pb: (pb.uar, pb.uar_jac),
    "ks": lambda pb: (pb.ks, pb.ks_jac),
}
LOCAL = {"uar": lambda pb: pb.uar_local, "ks": lambda pb: pb.constraints}


def build(pb: LBracket, x0, form: str = "local", P: float = 32.0, shift: float = 0.0):
    from gemseo.algos.design_space import DesignSpace
    from gemseo.algos.optimization_problem import OptimizationProblem
    from gemseo.core.mdo_functions.mdo_function import MDOFunction

    ds = DesignSpace()
    ds.add_variable("rho", pb.n, lower_bound=0.0, upper_bound=1.0, value=np.broadcast_to(np.asarray(x0, float), (pb.n,)).copy())
    problem = OptimizationProblem(ds)
    problem.objective = MDOFunction(pb.volume, "volume", jac=pb.volume_grad)
    if form in ("uar", "ks"):  # one constraint: UAR (Verbart et al. 2017) or KS of the qp constraints
        agg, agg_jac = AGG[form](pb)
        problem.add_constraint(MDOFunction(lambda x: agg(x, P) + shift, form, jac=lambda x: agg_jac(x, P)),
                               constraint_type=MDOFunction.ConstraintType.INEQ)
    else:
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
    problem = build(pb, task["x0"], task.get("form", "local"), task.get("P", 32.0))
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
    # best design: lowest volume among designs with max constraint <= tol (constraints recomputed).
    # "max_g" is always the largest *local* stress constraint of this file's problem (qp relaxation);
    # with the UAR formulation, "uar" is the aggregated constraint the solver saw.
    form, P = task.get("form", "local"), task.get("P", 32.0)
    best = None
    xs = problem.database.get_x_vect_history()
    hist = []
    for k, x in enumerate(xs):
        g = float(np.max(pb.constraints(x)))
        v = pb.volume(x)
        if form == "uar":
            gu = float(pb.uar(x, P)[0])
            hist.append((k + 1, v, g, gu))
            ok = gu <= task["ctol"]
        else:
            hist.append((k + 1, v, g))
            ok = g <= task["ctol"]
        if ok and (best is None or v < best[1]):
            best = (x, v, g)
    rec["history"] = hist
    rec["n_designs"] = len(xs)
    tag = f"{task['algo']}_N{task['N']}" + (f"_uar{P:g}" if form == "uar" else "")
    if best is not None:
        rec["volume"], rec["max_g"] = best[1], best[2]
        if form == "uar":
            rec["uar"] = float(pb.uar(best[0], P)[0])
            rec["max_uar_local"] = float(np.max(pb.uar_local(best[0])))
            st = pb.stress(best[0])[pb.cons]  # qp-relaxed stress / limit
            rho = (pb.H @ best[0])[pb.cons]
            solid = rho >= 0.5
            rec["max_stress_solid"] = float(np.max(pb._vm[pb.cons][solid] / pb.sigma_lim)) if solid.any() else None
            rec["n_violated_local"] = int(np.sum(st - 1.0 > 1e-6))
        os.makedirs("results/designs", exist_ok=True)
        np.save(f"results/designs/{tag}.npy", pb.H @ best[0])
    else:
        rec["volume"], rec["max_g"] = None, min(h[2] for h in hist) if hist else None
    return rec


def run_homeo(task):
    """HomeoQN (research/homeo_nl.py): bounds in the weighted-centre map, local stress constraints in the
    linearised step. Called directly (not through GEMSEO), same counters and best-design rule."""
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "..", "..", "research"))
    sys.path.insert(0, os.path.join(here, ".."))
    from homeo_nl import homeo_nl
    from problems import Problem

    pb = LBracket(N=task["N"], sigma_lim=task["sigma"])
    xs = []

    def fg(x):
        xs.append(np.array(x, float))
        return pb.volume(x), pb.volume_grad(x)

    def cons(x):
        return pb.constraints(x), pb.jacobian(x), np.zeros(pb.m, bool)

    if task["algo"] == "HomeoQN-MF":  # matrix-free: J v and J^T W, only the active rows formed
        from homeo_al import NonlinearRows

        cons = NonlinearRows(pb.constraints, pb.vjp, np.zeros(pb.m, bool), jvp=pb.jvp)

    x0 = np.full(pb.n, float(task["x0"]))
    prob = Problem("lbracket", pb.n, fg, x0, np.zeros(pb.n), np.ones(pb.n))
    t0 = time.perf_counter()
    rec = dict(task, n=pb.n, m=pb.m, error="")
    try:
        # engineering stop: volume steady within rtol over a window of iterations, violation <= ctol
        stall = (task["stall"], 20, task["ctol"]) if task.get("stall") else None
        r = homeo_nl(prob, cons, max_eval=task["budget"], tol=1e-7, ctol=min(task["ctol"], 1e-6), stall=stall)
        rec["message"] = r["msg"]
    except Exception as err:  # noqa: BLE001
        rec["error"] = f"{type(err).__name__}: {str(err)[:200]}"
    rec["time"] = time.perf_counter() - t0
    rec["fe_solves"], rec["adjoints"] = pb.n_solve, pb.n_adjoint
    rec["rhs"] = getattr(pb, "n_rhs", pb.n_adjoint * pb.m)  # back-substitutions (dense: m per Jacobian)
    best, hist = None, []
    for k, x in enumerate(xs):
        g = float(np.max(pb.constraints(x)))
        v = pb.volume(x)
        hist.append((k + 1, v, g))
        if g <= task["ctol"] and (best is None or v < best[1]):
            best = (x, v, g)
    rec["history"], rec["n_designs"] = hist, len(xs)
    if best is not None:
        rec["volume"], rec["max_g"] = best[1], best[2]
        os.makedirs("results/designs", exist_ok=True)
        np.save(f"results/designs/{task['algo']}_N{task['N']}.npy", pb.H @ best[0])
    else:
        rec["volume"], rec["max_g"] = None, min(h[2] for h in hist) if hist else None
    return rec


def run_corrected(task):
    """UAR with the adaptive correction of Le, Norato, Bruns, Ha and Tortorelli (2010), additive form.

    Outer loop: solve with ``G(x) + delta <= 0`` (``G``: lower-bound KS of the UAR local constraints
    ``g_i``), then set ``delta = alpha (max_i g_i(x*) - G(x*)) + (1 - alpha) delta`` at the solution and
    solve again from it, until ``max_i g_i <= corr_tol`` or the budget is spent. ``delta`` is constant
    within a solve, so the solvers see a fixed problem each time.
    """
    from gemseo import configure_logger, execute_algo
    import logging

    configure_logger(level=logging.ERROR)
    import polyqn  # noqa: F401

    pb = LBracket(N=task["N"], sigma_lim=task["sigma"])
    P, K, tolc = task["P"], task["correct"], task.get("corr_tol", 1e-3)
    form = task.get("form", "uar")
    agg, agg_jac = AGG[form](pb)
    local = LOCAL[form](pb)
    settings = dict(SETTINGS.get(task["algo"], {}))
    prev_res = None
    rec = dict(task, n=pb.n, m=pb.m, error="", outer=[])
    t0 = time.perf_counter()
    x, delta, hist, used = np.full(pb.n, float(task["x0"])), 0.0, [], 0
    tol_poly = task.get("poly_tol", 1e-8)
    for k in range(K):
        budget_k = task["budget"] - used
        if task["algo"] == "PolyQN_ws":
            # polyqn.minimize directly, so that each solve restarts from the quasi-Newton pairs, penalty and
            # multipliers of the previous one (the constraint only moves by delta)
            from scipy.optimize import NonlinearConstraint

            xs = []
            con = NonlinearConstraint(lambda xx, dd=delta: agg(xx, P) + dd, -np.inf, 0.0,
                                      jac=lambda xx: agg_jac(xx, P))

            def fun(xx):
                xs.append(np.array(xx))
                return pb.volume(xx)

            prev_res = polyqn.minimize(fun, x, pb.volume_grad, bounds=[(0, 1)] * pb.n, constraints=con,
                                       max_eval=budget_k, subproblem="ip", warm_start=prev_res, tol=tol_poly)
            x_end = prev_res.x
        else:
            problem = build(pb, x, form, P, delta)
            if task["algo"].startswith("PolyQN"):
                settings["tol"] = tol_poly
            try:
                res = execute_algo(problem, max_iter=budget_k, store_jacobian=False, **settings)
                x_end = np.asarray(res.x_opt, float)
            except Exception as err:  # noqa: BLE001
                rec["error"] = f"{type(err).__name__}: {str(err)[:200]}"
                break
            xs = problem.database.get_x_vect_history()
        for xx in xs:
            hist.append((len(hist) + 1, pb.volume(xx), float(np.max(pb.constraints(xx))),
                         float(np.max(local(xx)))))
        used += len(xs)
        x = x_end  # the design returned by the solver
        gmax, G = float(np.max(local(x))), float(agg(x, P)[0])
        rec["outer"].append(dict(delta=delta, volume=pb.volume(x), max_uar_local=gmax, G=G,
                                 max_g=float(np.max(pb.constraints(x))), evals=len(xs)))
        if abs(gmax) <= tolc or used >= task["budget"]:
            break
        alpha = 1.0 if k == 0 else 0.5
        delta = alpha * (gmax - G) + (1.0 - alpha) * delta
    rec["time"] = time.perf_counter() - t0
    rec["fe_solves"], rec["adjoints"] = pb.n_solve, pb.n_adjoint
    rec["history"] = hist
    rec["volume"] = pb.volume(x)
    rec["max_g"] = float(np.max(pb.constraints(x)))
    rec["max_uar_local"] = float(np.max(local(x)))
    pb._state(x)
    rho = (pb.H @ x)[pb.cons]
    solid = rho >= 0.5
    rec["max_stress_solid"] = float(np.max(pb._vm[pb.cons][solid] / pb.sigma_lim)) if solid.any() else None
    rec["n_violated_local"] = int(np.sum(pb.constraints(x) > 1e-6))
    rec["message"] = f"{len(rec['outer'])} outer solves"
    os.makedirs("results/designs", exist_ok=True)
    np.save(f"results/designs/{task['algo']}_N{task['N']}_{form}{P:g}_corr.npy", pb.H @ x)
    return rec


def _child(task, conn):
    try:
        if task["algo"] in ("HomeoQN", "HomeoQN-MF"):
            conn.send(run_homeo(task))
        else:
            conn.send(run_corrected(task) if task.get("correct") else run_one(task))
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
    ap.add_argument("--form", default="local", choices=["local", "uar", "ks"])
    ap.add_argument("--P", type=float, default=32.0)
    ap.add_argument("--correct", type=int, default=0, help="UAR: number of outer corrections (Le et al. 2010)")
    ap.add_argument("--stall", type=float, default=0.0,
                    help="HomeoQN: stop when the volume varies by less than this over 20 iterations (use 2e-3, --ctol 1e-3)")
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    for N in map(int, args.sizes.split(",")):
        for algo in args.algos.split(","):
            task = dict(N=N, algo=algo, sigma=args.sigma, x0=args.x0, budget=args.budget, ctol=args.ctol,
                        timeout=args.timeout, form=args.form, P=args.P, correct=args.correct, stall=args.stall)
            rec = run(task)
            with open(args.out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"N={N:3d} n={rec.get('n')} {algo:18s} vol={rec.get('volume')} max_g={rec.get('max_g')} "
                  f"fe={rec.get('fe_solves')} adj={rec.get('adjoints')} t={rec.get('time', 0):.1f}s "
                  f"uar={rec.get('uar')} max_uar_local={rec.get('max_uar_local')} solid_stress={rec.get('max_stress_solid')} n_viol={rec.get('n_violated_local')} "
                  f"{rec.get('error', '')} {rec.get('message', '')[:60]}", flush=True)


if __name__ == "__main__":
    main()
