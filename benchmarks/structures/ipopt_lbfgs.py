"""IPOPT with first derivatives only, on the original problem: the same f, gradient, c and Jacobian as HomeoQN.

- limited-memory Hessian with 10 pairs, as HomeoQN; tol = 1e-7, constr_viol_tol = 1e-6; no limit on the iterations;
  every other option at its default. Linear solver: MUMPS, that of the reference runs. IPOPT 3.11.9;
- the whole Jacobian is formed at each iterate, by blocks of 256 directions, forward or adjoint, whichever needs fewer
  (``StructProblem.jac``): the right-hand sides are counted. Entries that are zero whatever x are found at two random
  points and not given to IPOPT; an entry left out that later exceeds 1e-12 of the largest one stops the run with an error;
- IPOPT cannot be interrupted during a factorisation. It therefore runs in a process of its own, killed when the
  time is over. The current iterate (last point where IPOPT asked for the Jacobian, which it does at accepted points only)
  and the best feasible point met (violation at most 1e-6) are kept in shared memory. ``p.info`` has the second as
  ``x_feas``, the number of iterates, and the seconds spent in the Jacobian and in the other evaluations; the
  rest of the time is IPOPT's own, essentially the factorisations of MUMPS (``factorisation_share``)."""

from __future__ import annotations

import multiprocessing as mp
import time

import numpy as np

OPTIONS = dict(hessian_approximation="limited-memory", limited_memory_max_history=10, tol=1e-7, constr_viol_tol=1e-6,
               max_iter=10**6)
COUNTS = ("f", "grad", "c", "jac", "factor", "rhs")
VIOL = 1e-6


def structure(p):
    """Rows and columns of the Jacobian entries that are not always zero, and the mask of the others (None: dense)."""
    rng = np.random.default_rng(0)
    nz = np.zeros((p.m, p.n), bool)
    for _ in range(2):
        J = p.jac(p.starts["uniform"] * np.exp(rng.uniform(-0.2, 0.2, p.n)))
        nz |= (J.toarray() if hasattr(J, "toarray") else J) != 0
    r, c = np.nonzero(nz)
    return r, c, (None if nz.all() else ~nz)


def _child(p, x0, t0, sh, options, timing):
    import cyipopt

    A, lo, hi = p.linear_rows()
    A = A.tocoo()
    p.counters.clear()
    jr, jc, zero = structure(p)
    clock = sh["clock"]

    def timed(k, fun):
        def g(x, *a):
            t = time.perf_counter()
            out = fun(x)
            clock[k] += time.perf_counter() - t
            for i, name in enumerate(COUNTS):
                sh["counts"][i] = p.counters[name]
            return out
        return g

    def cons(x):
        c = np.r_[p.c(x), A @ x]
        lin = c[p.m:]
        v = max(c[:p.m].max(initial=0.0), (lin - hi).max(initial=0.0), (lo - lin).max(initial=0.0))
        f = float(p._f(x))
        if v <= VIOL and f < sh["best"][0]:
            sh["best"][0] = np.inf  # not readable while it is written
            sh["x_feas"][:] = np.clip(x, p.lb, p.ub)
            sh["best"][0] = f
        return c

    def jac(x):
        k = int(sh["n_it"][0])
        sh["x"][(k + 1) % 2][:] = x
        sh["n_it"][0] = k + 1
        J = p.jac(x)
        J = J.toarray() if hasattr(J, "toarray") else J
        if zero is not None and np.abs(J[zero]).max() > 1e-12 * np.abs(J).max():
            raise RuntimeError("a Jacobian entry left out is not zero: " + str(np.abs(J[zero]).max()))
        return np.r_[J[jr, jc], A.data]

    class Obj:
        objective = staticmethod(timed(1, p.f))
        gradient = staticmethod(timed(1, p.grad))
        constraints = staticmethod(timed(1, cons))
        jacobian = staticmethod(timed(0, jac))

        def jacobianstructure(self):
            return np.r_[jr, p.m + A.row], np.r_[jc, A.col]

    clock[2] = time.perf_counter() - t0  # structure of the Jacobian
    pb = cyipopt.Problem(n=p.n, m=p.m + A.shape[0], problem_obj=Obj(), lb=p.lb, ub=p.ub,
                         cl=np.r_[np.where(p.is_eq, 0.0, -np.inf), lo], cu=np.r_[np.zeros(p.m), hi])
    for k, v in options.items():
        pb.add_option(k, v)
    if timing:
        pb.add_option("print_timing_statistics", "yes"), pb.add_option("output_file", timing)
        pb.add_option("file_print_level", 5)
    pb.add_option("print_level", 0), pb.add_option("sb", "yes")
    x, info = pb.solve(np.array(x0, float))
    msg = info["status_msg"]
    msg = (msg if isinstance(msg, bytes) else msg.encode())[:200]
    sh["final"][:] = x
    sh["msg"].value = msg


def ipopt_lbfgs(p, x0, seconds=240.0, timing=None, **options):
    ctx, t0 = mp.get_context("fork"), time.perf_counter()
    vec = lambda n: np.frombuffer(ctx.RawArray("d", n))
    sh = dict(x=(vec(p.n), vec(p.n)), x_feas=vec(p.n), final=vec(p.n), best=vec(1), n_it=vec(1), clock=vec(3),
              counts=vec(len(COUNTS)), msg=ctx.Array("c", 256))
    sh["best"][0] = np.inf
    sh["x"][0][:] = x0
    q = ctx.Process(target=_child, args=(p, x0, t0, sh, dict(OPTIONS, **options), timing))
    q.start()
    q.join(max(0.0, seconds - (time.perf_counter() - t0)))
    late = q.is_alive()
    if late:
        q.kill()
        q.join()
    total = time.perf_counter() - t0
    k = int(sh["n_it"][0])
    msg = sh["msg"].value.decode()
    x = np.array(sh["final"] if msg else sh["x"][k % 2])
    if not msg:
        msg = "time limit" if late else f"the IPOPT process died (exit code {q.exitcode})"
    p.counters.clear()
    p.counters.update({name: int(c) for name, c in zip(COUNTS, sh["counts"])})
    p.info = dict(iterations=[max(k - 1, 0)], time_jacobian=sh["clock"][0], time_other_evaluations=sh["clock"][1],
                  time_structure=sh["clock"][2], time_ipopt=total - float(np.sum(sh["clock"])), wall=total)
    if np.isfinite(sh["best"][0]):
        p.info["x_feas"], p.info["f_feas"] = np.array(sh["x_feas"]), float(sh["best"][0])
    return np.clip(x, p.lb, p.ub), msg


def factorisation_share(p, seconds=300.0, **options):
    """Seconds of IPOPT and of its linear solver, from its own statistics, for a run that ends (use max_iter)."""
    import re
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".txt") as f:
        ipopt_lbfgs(p, p.x0, seconds, timing=f.name, **options)
        text = open(f.name).read()
    return {k.rstrip("."): float(v) for k, v in re.findall(r"^\s*(\w+)\.*:\s+[\d.]+ \(sys:\s+[\d.]+ wall:\s+([\d.]+)\)", text, re.M)}, text
