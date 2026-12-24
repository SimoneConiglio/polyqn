r"""Two competitors that never form the Jacobian: MMA on aggregated constraints, and ALGENCAN.

Both take ``seconds``: past it they stop and return their current point. Both leave in ``p.info`` the
number of blocks, the iterations of each block and why they stopped. A block has at most 200 iterations
and there are at most 15 blocks.

**MMA-KS** follows the protocol of S. Coniglio's thesis (``../lbracket/thesis.py``, whose MMA is reused):

- the rows of one type (stress, buckling, displacement...) are aggregated by the lower-bound KS function
  G = (1/P) ln((1/m) sum exp(P g_i)), P = 16; one J^T w per type gives all the gradients;
- g_i = demand_i / (r allowable_i) - 1 with one factor r per type, 1 at first. At the end of each block, r
  is multiplied by allowable / (largest actual demand), until all are met within 1 % (thesis eq. 3.115, after
  Le, Norato et al. 2010). Two cases the thesis does not have, because it has a single active type: a type
  that is satisfied and whose aggregate is inactive keeps its r (it would grow without limit), and the
  stopping test applies to the violated or active types;
- every row of these problems is already demand / allowable - 1, except Euler's in B3, a difference
  -sigma - kappa x / l^2 <= 0 whose allowable depends on x. It is kept as it is, 1 + c playing the part of the
  demand: its limit is thus shifted, in units of the stress limit, instead of multiplied. The ratio
  -sigma l^2 / (kappa x) - 1 was tried on the tuning split and diverged from every setting: its allowable is
  close to 0 for the thinnest bars;
- no relaxation: Verbart's weighting by the variable removes the singularity at x -> 0. Here x >= xmin > 0 and
  the rows of the thinnest members are part of the problem, so weighting them would solve another one;
- no continuation: these problems have no penalisation or projection parameter. Blocks are updates of r.

**ALGENCAN** 3.1.1 (Andreani, Birgin, Martinez, Schuverdt; TANGO), compiled from the authors' sources
(``build_algencan.sh``): Powell-Hestenes-Rockafellar augmented Lagrangian, inner solver GENCAN with truncated
Newton steps whose Hessian products are differences of gradients. Only J^T w is used. One block = one outer
iteration, after which the multipliers are updated. Its own scaling asks for the gradient of every row,
that is the full Jacobian, so it is off; instead the rows, dimensionless already, are written in variables
divided by the uniform start, and f is divided by its value there. Linear rows are passed as linear.
"""

from __future__ import annotations

import ctypes as ct
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

BLOCK, BLOCKS = 200, 15
# Asymptote distances (fractions of the range) and change of x that ends a block. Chosen on the tuning split
# only, among asymax = 0.003, 0.01, 0.03 at n = 100 and 1000 (wider ones at n = 100 only), then frozen. Trusses
# diverge or stop far above the reference with 0.03; the plate and the box progress too slowly with 0.003.
MMA_ASYMAX = {"B": 0.003, "C": 0.03, "D": 0.03}
MMA_SETTINGS = dict(asymin=1e-4, change=1e-4)


def scale_of(p):
    return np.abs(p.starts["uniform"])


def mma_dual(low, upp, alfa, beta, p0, q0, P, Q, b, c, d, tol=1e-10):
    """The MMA subproblem with a few constraints (a = 0) through its concave dual, by damped projected Newton steps.
    Same subproblem as ``_subsolv`` of ``thesis.py``, whose interior point stalls (0.2 s and more for each
    iteration at n = 100) when the asymptotes are as close as here; the port already does so for one constraint."""
    lam = np.zeros(len(b))

    def at(lam):
        pl, ql = p0 + lam @ P, q0 + lam @ Q
        sp_, sq_ = np.sqrt(pl), np.sqrt(ql)
        x = np.clip((sp_ * low + sq_ * upp) / (sp_ + sq_), alfa, beta)
        u, v, y = 1.0 / (upp - x), 1.0 / (x - low), np.maximum(0.0, (lam - c) / d)
        val = pl @ u + ql @ v - lam @ b + np.sum(c * y + 0.5 * d * y * y - lam * y)
        return val, P @ u + Q @ v - b - y, x, pl, ql, u, v

    W, size, mu = at(lam), 1.0 + np.abs(b), 1.0
    for _ in range(2000):
        val, g, x, pl, ql, u, v = W
        k = np.flatnonzero((lam > 0) | (g > 0))
        if np.all(np.abs(g[k]) <= tol * size[k]) or mu > 1e30:
            break
        inside = (x > alfa) & (x < beta)
        G = (P * u * u - Q * v * v)[:, inside]
        H = (G / (2.0 * (pl * u**3 + ql * v**3)[inside])) @ G.T + np.diag((lam > c) / d)
        # damped: the dual is piecewise linear where every variable is at a bound of its box
        step = np.zeros(len(b))
        step[k] = np.linalg.solve(H[np.ix_(k, k)] + mu * np.eye(len(k)), g[k])
        new = np.maximum(0.0, lam + step)
        Wn = at(new)
        up = g @ (new - lam)
        if up > 0 and Wn[0] >= val + 1e-4 * up - 1e-15 * abs(val):
            lam, W, mu = new, Wn, max(0.1 * mu, 1e-14)
        else:
            mu *= 5.0
    return W[2]


def mma_ks(p, x0, seconds=np.inf, P=16.0, corr=0.01, **settings):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lbracket"))
    import thesis

    thesis._subsolv = lambda m, n, eps, low, upp, alfa, beta, p0, q0, P, Q, a0, a, b, c, d: mma_dual(
        low, upp, alfa, beta, p0, q0, P, Q, b, c, d)
    if p.meta["linear_rows"] or p.is_eq.any():
        raise NotImplementedError("MMA-KS: bounds and nonlinear inequalities only (use hidden=True)")
    o = {"asymax": MMA_ASYMAX.get(p.meta["family"][0], 0.01), **MMA_SETTINGS, **settings}
    types, t0 = p.row_types(), time.perf_counter()
    s, f0 = scale_of(p), p.f(p.x0)
    hi = np.where(np.isfinite(p.ub), p.ub, 10.0 * s)  # MMA needs a finite range
    lo, span = p.lb, hi - p.lb
    r = np.ones(len(types))

    def aggregate(x):
        g = p.c(x)
        G, Y = np.empty(len(types)), np.zeros((p.m, len(types)))
        for k, (_, a, b) in enumerate(types):
            e = P * ((g[a:b] + 1.0) / r[k] - 1.0)
            top = e.max()
            q = np.exp(e - top)
            G[k] = (top + np.log(q.sum() / (b - a))) / P
            Y[a:b, k] = q / q.sum() / r[k]
        return G, p.vjp(x, Y).T

    mma = thesis.MMA(p.n, len(types), 0.0, 1.0, move=0.5, asyinit=0.5, asymax=o["asymax"], asymin=o["asymin"])
    x, its, msg, hist = np.clip(x0, lo, hi), [], "block limit", []
    for _ in range(BLOCKS):
        n = 0
        for n in range(1, BLOCK + 1):
            G, D = aggregate(x)
            y = mma.step((x - lo) / span, p.f(x) / f0, p.grad(x) * span / f0, G, D * span)
            xn = lo + span * np.clip(y, 0.0, 1.0)
            ch = np.max(np.abs(xn - x) / span)
            x = xn
            if ch <= o["change"] or time.perf_counter() - t0 > seconds:
                break
        its.append(n)
        g = p.c(x)
        G = aggregate_value(g, types, r, P)
        top = np.array([g[a:b].max() + 1.0 for _, a, b in types])
        hist.append(dict(f=float(p.f(x)), demand=top.tolist(), r=r.tolist()))
        live = (top > 1.0) | (G > -1e-3)
        if time.perf_counter() - t0 > seconds:
            msg = "time limit"
            break
        if np.all(np.abs(top[live] - 1.0) <= corr):
            msg = "allowables met within 1 %"
            break
        r[live] /= top[live]
    p.info = dict(blocks=len(its), iterations=its, stop=msg, history=hist, types=[t[0] for t in types],
                  at_artificial_bound=int(np.sum((x > 0.999 * hi) & ~np.isfinite(p.ub))))
    return x, msg


def aggregate_value(g, types, r, P):
    out = []
    for k, (_, a, b) in enumerate(types):
        e = P * ((g[a:b] + 1.0) / r[k] - 1.0)
        out.append((e.max() + np.log(np.mean(np.exp(e - e.max())))) / P)
    return np.array(out)


def algencan(p, x0, seconds=np.inf, epsfeas=1e-6, epsopt=1e-5):
    path = os.environ.get("ALGENCAN_LIB")
    if not path:
        raise RuntimeError("set ALGENCAN_LIB (see build_algencan.sh)")
    lib = ct.CDLL(path)
    A, lo, hi = p.linear_rows()
    ml, m, n = A.shape[0], p.m + A.shape[0], p.n
    s, f0, t0 = scale_of(p), abs(p.f(p.x0)), time.perf_counter()
    I, D, B = ct.c_int, ct.POINTER(ct.c_double), ct.POINTER(ct.c_bool)
    vec = lambda q, k: np.ctypeslib.as_array(q, (k,))
    last, late = dict(x=np.array(x0, float)), [False]
    sl = 1.0 / np.maximum(np.asarray(abs(A) @ s).ravel(), 1e-300) if ml else np.zeros(0)

    def guard(fun):
        def call(*a):
            flag = a[-1]
            try:
                if time.perf_counter() - t0 > seconds:
                    late[0] = True
                    flag[0] = -1
                    return
                fun(*a[:-1])
                flag[0] = 0
            except Exception as err:  # noqa: BLE001
                last["error"] = f"{type(err).__name__}: {err}"
                flag[0] = -1
        return call

    @guard
    def fc(n_, x, f, m_, c):
        z = s * vec(x, n)
        f[0] = p.f(z) / f0
        c = vec(c, m)
        if p.m:
            c[:p.m] = p.c(z)
        c[p.m:] = sl * (A @ z - hi)

    @guard
    def gjacp(n_, x, g, m_, u, q, work, gotj):
        z = s * vec(x, n)
        last["x"] = z.copy()
        if work in b"jJ":
            v = s * vec(q, n)
            vec(u, m)[:] = np.r_[p.jvp(z, v) if p.m else np.zeros(0), sl * (A @ v)]
        else:
            w = vec(u, m)
            t = p.vjp(z, w[:p.m].copy()) if p.m else 0.0
            vec(q, n)[:] = s * (t + (A.T @ (sl * w[p.m:]) if ml else 0.0))
        if work in b"JT":
            vec(g, n)[:] = s * p.grad(z) / f0
        gotj[0] = True

    FC = ct.CFUNCTYPE(None, I, D, D, I, D, ct.POINTER(I))
    GP = ct.CFUNCTYPE(None, I, D, D, I, D, D, ct.c_char, B, ct.POINTER(I))
    cbs = [ct.cast(None, ct.c_void_p)] * 11
    keep = FC(fc), GP(gjacp)
    cbs[6], cbs[8] = ct.cast(keep[0], ct.c_void_p), ct.cast(keep[1], ct.c_void_p)
    opts = ["OBJECTIVE-AND-CONSTRAINTS-SCALING-AVOIDED", "ITERATIONS-OUTPUT-DETAIL 10",
            f"INNER-ITERATIONS-LIMIT {BLOCK}", f"OUTER-ITERATIONS-LIMIT {BLOCKS}"]
    buf = [ct.create_string_buffer(o.encode(), 82) for o in opts]
    vp = (ct.c_void_p * len(buf))(*[ct.addressof(b) for b in buf])
    dbl = lambda v: ct.byref(ct.c_double(v))
    arr = lambda v: np.ascontiguousarray(v, float).ctypes.data_as(D)
    x = np.ascontiguousarray(x0 / s, float).copy()
    l = np.where(np.isfinite(p.lb), p.lb / s, -1e20)
    u = np.where(np.isfinite(p.ub), p.ub / s, 1e20)
    lam = np.zeros(max(m, 1))
    eq = (ct.c_bool * max(m, 1))(*np.r_[p.is_eq, lo == hi].tolist())
    lin = (ct.c_bool * max(m, 1))(*([False] * p.m + [True] * ml))
    coded = (ct.c_bool * 11)(*[i in (6, 8) for i in range(11)])
    f, cn, sn, nl, inform = ct.c_double(), ct.c_double(), ct.c_double(), ct.c_double(), I()
    lib.c_algencan.restype = None
    sys.stdout.flush()
    with tempfile.TemporaryFile() as log:  # its iterations are only given on the standard output
        old = os.dup(1)
        os.dup2(log.fileno(), 1)
        try:
            lib.c_algencan(*cbs, I(0), I(0), dbl(epsfeas), dbl(epsopt), dbl(epsfeas ** 0.5), dbl(epsopt ** 1.5),
                           dbl(-1.0), dbl(-1.0), ct.create_string_buffer(81), ct.create_string_buffer(81),
                           I(len(buf)), vp, I(n), arr(x), arr(l), arr(u), I(m), arr(lam), eq, lin, coded,
                           ct.c_bool(False), ct.byref(f), ct.byref(cn), ct.byref(sn), ct.byref(nl), ct.byref(inform))
            ct.CDLL(None).fflush(None)
        finally:
            if hasattr(lib, "_gfortran_flush_i4"):
                lib._gfortran_flush_i4(None)
            os.dup2(old, 1)
            os.close(old)
        log.seek(0)
        text = log.read().decode(errors="replace")
    if "error" in last:
        raise RuntimeError(last["error"])
    p.info = dict(inform=inform.value, log=text)
    p.info.update(read_log(text))
    msg = "time limit" if late[0] else p.info["stop"]
    p.info["stop"] = msg
    return (last["x"] if late[0] else s * x), msg


def read_log(text):
    """Outer iterations, inner iterations of each, and the reason of the stop, from ALGENCAN's output."""
    tot = [int(k) for k in re.findall(r"^ *\d+ .*?(\d+)[A-Z]? +\d+ +\d+ *$", text, re.M)]
    its = np.diff(tot).tolist() if tot else []
    flag = re.search(r"Flag of ALGENCAN[^:=]*[:=] *(.+)", text)
    return dict(blocks=len(its), iterations=its, stop=flag.group(1).strip()[:80] if flag else "unknown")
