"""One run = one instance, one start, one solver, in its own process with time and memory limits.

A run that fails is kept in the results with its cause; no instance is ever removed. The verdict is
computed here from the returned point, never from the solver's own message.
"""

from __future__ import annotations

import multiprocessing as mp
import resource
import time

import numpy as np

LEVELS = {"tight": (1e-6, 1e-3), "loose": (1e-4, 1e-2), "one_percent": (1e-2, 1e-2)}  # (violation, relative gap)
VIOL_TOL = LEVELS["tight"][0]


def _child(conn, task):
    from .problem import kkt_residual
    from .registry import load
    from .solvers import ANYTIME, SOLVERS

    lim = int(task["memory"] * 1e9)
    resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    out = dict(cause="")
    try:
        p = load(task["family"], task["size"], task["split"], task.get("hidden", False))
        x0 = p.starts[task["start"]].copy()
        out.update(instance=p.name, n=p.n, m=p.m, linear=p.meta["linear_rows"])
        p.counters.clear()
        t0, c0 = time.perf_counter(), time.process_time()
        try:
            opts = dict(task.get("options", {}))
            if task["solver"] in ANYTIME:
                opts["seconds"] = task["seconds"]
            x, out["message"] = SOLVERS[task["solver"]](p, x0, **opts)
        finally:
            out.update(time=time.perf_counter() - t0, cpu=time.process_time() - c0, counters=dict(p.counters))
        x = np.asarray(x, float)
        x = np.clip(x, p.lb, p.ub)
        out.update(f=p.f(x), viol=p.violation(x), **getattr(p, "info", {}))
        if p.n <= 300:
            out["kkt"] = kkt_residual(p, x)
        if task.get("keep_x"):
            out["x"] = x
    except MemoryError as err:
        out.update(cause="memory", message=str(err)[:200])
    except Exception as err:  # noqa: BLE001
        out.update(cause="error", message=f"{type(err).__name__}: {err}"[:200])
    conn.send(out)


def run(task):
    """task: family, size, split, start, solver, seconds, memory (GB), hidden, keep_x."""
    task = dict(dict(size="S", split="tuning", start="uniform", seconds=60.0, memory=3.0), **task)
    a, b = mp.Pipe(duplex=False)
    q = mp.Process(target=_child, args=(b, task))
    q.start()
    b.close()
    out = dict(cause="time", message=f"stopped after {task['seconds']} s")
    if a.poll(1.1 * task["seconds"] + 15.0):  # the clock of the solver starts after the imports
        try:
            out = a.recv()
        except EOFError:
            out = dict(cause="crash", message="the process died (memory limit or solver crash)")
    if q.is_alive() and out["cause"] == "time":
        q.kill()
    q.join()
    return dict(task, **out)


def verdict(rec, best, level="tight"):
    """"solved", or the cause of the failure; ``best``: reference value (global optimum or best known)."""
    if rec["cause"]:
        return rec["cause"]
    viol, gap = LEVELS[level]
    if not rec["viol"] <= viol:
        return "infeasible"
    return "solved" if rec["f"] <= best + gap * abs(best) else "gap"
