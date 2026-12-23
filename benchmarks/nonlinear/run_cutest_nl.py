"""CUTEst problems with nonlinear constraints (S2MPJ translation): HomeoQN, PolyQN, IPOPT_LM, SLSQP.

Classification ``C-C[LQSO][QO]*``: quadratic or general constraints, with an objective (systems of
equations, objective type N, are left out). Rows S2MPJ declares linear are given as linear, after a
check that their Jacobian does not change. Every solver starts from x0 clipped to the bounds. Each
distinct point where f is computed counts as one evaluation; feasible: absolute violation <= 1e-6.

    GEMSEO_NLP=... python run_cutest_nl.py --s2mpj /path/to/S2MPJ --out results/cutest_nl.jsonl
"""

import argparse
import contextlib
import glob
import importlib
import io
import json
import logging
import multiprocessing as mp
import os
import re
import sys
import tempfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "research"))
FEAS = 1e-6
SOLVERS = ("HomeoQN", "PolyQN", "IPOPT_LM", "SLSQP")


def candidates(path, max_n):
    out = []
    for fn in sorted(glob.glob(os.path.join(path, "python_problems", "*.py"))):
        with open(fn, errors="ignore") as fh:
            m = re.search(r'classification\s*=\s*"([^"]+)"', fh.read(6000))
        if not m:
            continue
        p = m.group(1).split("-")
        if len(p) < 5 or len(p[1]) < 3 or p[1][1] not in "LQSO" or p[1][2] not in "QO":
            continue
        if p[3].isdigit() and int(p[3]) > max_n:
            continue
        out.append((os.path.basename(fn)[:-3], m.group(1)))
    return out


def load(path, name, max_n, max_m):
    """A gemseo-nlp Spec, or None when the default size is above the limits."""
    import run_nl_e1  # noqa: F401  (paths of gemseo-nlp)
    from nlpbench.problems import Con, Spec

    for p in (path, os.path.join(path, "python_problems")):
        if p not in sys.path:
            sys.path.insert(0, p)
    P = getattr(importlib.import_module(name), name)()
    n, m = int(P.n), int(P.m)
    if n > max_n or m > max_m:
        return None
    bound = lambda a, v: np.asarray(getattr(P, a, np.full(n, v)), float).ravel().copy()  # noqa: E731
    lb, ub = bound("xlower", -np.inf), bound("xupper", np.inf)
    lb[lb <= -1e20], ub[ub >= 1e20] = -np.inf, np.inf
    x0 = np.clip(np.asarray(P.x0, float).ravel(), lb, ub)
    cache = {}

    def cj(x):
        x = np.asarray(x, float).ravel()
        k = x.tobytes()
        if k not in cache:
            try:
                c, J = P.cJx(x.reshape(-1, 1))
                val = np.asarray(c, float).ravel(), np.asarray(sp.csr_matrix(J).toarray(), float)
            except (ArithmeticError, ValueError):  # outside the domain
                val = np.full(m, np.nan), np.full((m, n), np.nan)
            if len(cache) > 3:
                cache.clear()
            cache[k] = val
        return cache[k]

    fc = {}

    def fg(x):
        x = np.asarray(x, float).ravel()
        k = x.tobytes()
        if k not in fc:
            try:
                f, g = P.fgx(x.reshape(-1, 1))
                f = np.asarray(f.toarray() if sp.issparse(f) else f, float).ravel()[0]
                g = np.asarray(g.toarray() if sp.issparse(g) else g, float).ravel()
                val = float(f), g
            except (ArithmeticError, ValueError):
                val = np.nan, np.full(n, np.nan)
            if len(fc) > 3:
                fc.clear()
            fc[k] = val
        return fc[k]

    cl, cu = np.asarray(P.clower, float).ravel().copy(), np.asarray(P.cupper, float).ravel().copy()
    cl[cl <= -1e20], cu[cu >= 1e20] = -np.inf, np.inf
    c0, J0 = cj(x0)
    if not (np.all(np.isfinite(c0)) and np.isfinite(fg(x0)[0])):
        raise ValueError("not defined at x0")
    # linear rows: declared so, and with a constant Jacobian
    lin = np.zeros(m, bool)
    decl = np.asarray(getattr(P, "lincons", []), int).ravel()
    lin[decl[(decl >= 0) & (decl < m)]] = True
    rng = np.random.default_rng(0)
    for _ in range(2):
        xr = np.clip(x0 + rng.uniform(0.01, 0.1, n) * np.maximum(1, np.abs(x0)), lb, ub)
        cr, Jr = cj(xr)
        with np.errstate(all="ignore"):
            lin &= np.nan_to_num(np.abs(Jr - J0).max(axis=1), nan=np.inf) <= 1e-12 * (1 + np.abs(J0).max(axis=1))
            lin &= np.abs(cr - c0 - J0 @ (xr - x0)) <= 1e-9 * (1 + np.abs(c0) + np.abs(J0) @ np.abs(xr - x0))
    eq = cl == cu
    up, lo = ~eq & np.isfinite(cu), ~eq & np.isfinite(cl)
    cons = []
    for islin in (True, False):
        for tag, rows, sgn, rhs in (("eq", eq, 1.0, cu), ("up", up, 1.0, cu), ("lo", lo, -1.0, cl)):
            i = np.flatnonzero(rows & (lin == islin))
            if not i.size:
                continue
            kind = "eq" if tag == "eq" else "ineq"
            fun = lambda x, i=i, s=sgn, r=rhs[i]: s * (cj(x)[0][i] - r)  # noqa: E731
            jac = lambda x, i=i, s=sgn: s * cj(x)[1][i]  # noqa: E731
            nm = f"{'l' if islin else 'n'}{tag}"
            if islin:
                A = sgn * J0[i]
                cons.append(Con(nm, kind, fun, jac, True, A, sgn * (c0[i] - rhs[i]) - A @ x0))
            else:
                cons.append(Con(nm, kind, fun, jac))
    return Spec(name, n, lambda x: fg(x)[0], lambda x: fg(x)[1].copy(), x0, lb, ub, cons, family="CUTEst")


def child(args, name, solver, budget, limit, log_path):
    warnings.filterwarnings("ignore")
    np.seterr(all="ignore")
    logging.disable(logging.WARNING)
    fh = open(log_path, "a")

    def out(**kw):
        fh.write(json.dumps(kw) + "\n")
        fh.flush()

    with contextlib.redirect_stdout(io.StringIO()):
        spec = load(args.s2mpj, name, args.max_n, args.max_m)
        import run_nl_e1 as R1
        from nlpbench import harness as Hh
        from nlpbench import problems as PB

        f_user, best, count, last = spec.f, [np.inf, None], [0], [None]
        t0 = time.perf_counter()

        class Budget(Exception):
            pass

        def f_logged(x):
            x = np.array(x, float).ravel()
            f = f_user(x)
            if last[0] is not None and np.array_equal(x, last[0]):
                return f
            last[0] = x
            count[0] += 1
            v = Hh.violation(spec, x)
            if np.isfinite(f) and v <= FEAS and f < best[0]:
                best[:] = [f, x]
                out(k=count[0], f=f, t=time.perf_counter() - t0)
            elif count[0] % 50 == 0:
                out(n=count[0])
            if count[0] >= budget or time.perf_counter() - t0 > limit:
                raise Budget
            return f

        spec.f = f_logged
        msg = err = ""
        try:
            if solver == "HomeoQN":
                p, cons, _ = R1.build(spec, spec.x0)
                r = R1.homeo_nl(p, cons, max_eval=budget)
                msg = r["msg"]
            else:
                import gemseo_nlp  # noqa: F401
                import polyqn  # noqa: F401
                from gemseo import execute_algo

                pb, _ = PB.to_gemseo(spec, declare_linear=True, sparse=False, x0=spec.x0)
                pb.stop_if_nan = False
                st = dict(ftol_rel=1e-14, ftol_abs=1e-14, xtol_rel=1e-14, xtol_abs=1e-14) if solver == "SLSQP" else {}
                msg = str(execute_algo(pb, algo_name=solver, max_iter=budget, **st).message)[:120]
        except Budget:
            msg = "budget"
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"[:200]
        t = time.perf_counter() - t0
        kkt = None
        if best[1] is not None and spec.n <= 200:
            try:
                kkt = Hh.kkt_residual(spec, best[1])
            except Exception:
                pass
        out(end=True, message=msg, error=err, time=t, f_eval=count[0], kkt=kkt,
            viol_last=Hh.violation(spec, last[0]) if last[0] is not None else None)


def run(args, name, info, solver):
    budget = min(args.max_iter, args.budget * (info["n"] + 1))
    with tempfile.TemporaryDirectory() as tmp:
        lp = os.path.join(tmp, "log")
        open(lp, "w").close()
        pr = mp.get_context("spawn").Process(target=child, args=(args, name, solver, budget, args.max_time, lp))
        t = time.time()
        pr.start()
        pr.join(args.max_time + 30)
        killed = pr.is_alive()
        if killed:
            pr.kill()
            pr.join()
        rec = dict(problem=name, algo=solver, **info, history=[], message="", error="killed" if killed else "crashed",
                   time=time.time() - t, f_eval=0, kkt=None, viol_last=None)
        for line in open(lp):
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if "k" in e:
                rec["history"].append([e["k"], e["f"], round(e["t"], 4)])
                rec["f_eval"] = max(rec["f_eval"], e["k"])
            elif "n" in e:
                rec["f_eval"] = max(rec["f_eval"], e["n"])
            else:
                e.pop("end")
                rec.update(e)
    rec["f_best"] = rec["history"][-1][1] if rec["history"] else None
    return rec


def probe(args, name, q):
    warnings.filterwarnings("ignore")
    np.seterr(all="ignore")
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            s = load(args.s2mpj, name, args.max_n, args.max_m)
        q.put("size" if s is None else dict(n=s.n, m=s.m, m_lin=s.m_lin,
                                            m_eq=sum(np.size(c.fun(s.x0)) for c in s.cons if c.kind == "eq")))
    except Exception as exc:
        q.put(f"{type(exc).__name__}: {exc}"[:120])


def info_of(args, name):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    pr = ctx.Process(target=probe, args=(args, name, q))
    pr.start()
    try:
        r = q.get(timeout=40)
    except Exception:
        r = "load time > 40 s"
    pr.kill()
    pr.join()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2mpj", required=True)
    ap.add_argument("--out", default="results/cutest_nl.jsonl")
    ap.add_argument("--max-n", type=int, default=200)
    ap.add_argument("--max-m", type=int, default=500)
    ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--max-time", type=float, default=30.0)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--only")
    ap.add_argument("--solvers", default=",".join(SOLVERS))
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        done = {(r["problem"], r["algo"]) for r in map(json.loads, open(a.out))}
    names = [c for c in candidates(a.s2mpj, a.max_n) if not a.only or c[0] in a.only.split(",")]
    solvers = a.solvers.split(",")

    def job(c):
        name, cls = c
        if all((name, s) in done for s in solvers + ["skip"][:0]) or (name, "skip") in done:
            return []
        info = info_of(a, name)
        if not isinstance(info, dict):
            return [dict(problem=name, algo="skip", classification=cls, reason=info)]
        info["classification"] = cls
        return [run(a, name, info, s) for s in solvers if (name, s) not in done]

    with open(a.out, "a") as fh, ThreadPoolExecutor(a.procs) as pool:
        for recs in pool.map(job, names):
            for r in recs:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            if recs:
                print(recs[0]["problem"], recs[0].get("reason") or f"n={recs[0]['n']} m={recs[0]['m']}",
                      " | ".join(f"{r['algo']} {r['f_eval']} {r['f_best']} {r['error'][:40]}" for r in recs
                                 if r["algo"] != "skip"), flush=True)


if __name__ == "__main__":
    main()
