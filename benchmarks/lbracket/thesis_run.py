"""Thesis protocol on the UAR L-bracket: classic MMA (Svanberg, asymptotes within 0.1) against PolyQN.

Both solvers go through the same stages:

1. continuation: stage s = 0..5 has SIMP penalty p = 3 and Heaviside beta = 1 + s; a stage
   ends at convergence (MMA: max |x_k - x_{k-1}| <= 1e-3; PolyQN: its own stopping test) or after
   300 iterations;
2. allowable update (thesis eq. 3.115): at each convergence of the last stage,
   sigma_lim <- sigma_lim * sigma_alw / sigma_max, until |sigma_max / sigma_alw - 1| <= 1 %.

Everything stops at the budget of finite-element solves.  Usage::

    python thesis_run.py --N 100 --P 16 --algos MMA,PolyQN --budget 3000 --out results/thesis.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from scipy.optimize import NonlinearConstraint

from thesis import MMA, UARBracket

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = [(3, 1 + s) for s in range(6)]  # (p, beta): SIMP p = 3, Heaviside beta 1 -> 6


def run(N, P, algo, budget, sigma_alw=100.0, stage_iter=300, change_tol=1e-3, corr_tol=0.01,
        max_corr=10, asymax=0.1, asymin=0.01, verbose=True):
    pb = UARBracket(N=N, sigma=sigma_alw, P=P)
    x = np.ones(pb.n)
    hist, events = [], []
    t0 = time.perf_counter()
    sig_lim = sigma_alw
    warm = None
    stage, corr = 0, 0

    def log(tag):
        smax = pb.sigma_max(x)
        events.append(dict(tag=tag, fe=pb.n_solve, vol=pb.vol(x), smax=smax / sigma_alw,
                           sig_lim=sig_lim / sigma_alw, t=time.perf_counter() - t0))
        if verbose:
            e = events[-1]
            print(f"{algo} N={N} {tag:>10} fe={e['fe']:5d} vol={e['vol']:.4f} smax/alw={e['smax']:.3f} "
                  f"slim/alw={e['sig_lim']:.3f} t={e['t']:.0f}s", flush=True)

    mma = MMA(pb.n, 1, 0.0, 1.0, move=0.5, asyinit=0.5, asymax=asymax, asymin=asymin) if algo == "MMA" else None
    while pb.n_solve < budget:
        p, beta = STAGES[min(stage, len(STAGES) - 1)]
        pb.set(p=p, beta=beta, sigma=sig_lim)
        left = budget - pb.n_solve
        if algo == "MMA":
            pass  # MMA keeps its asymptotes across stages (as the top88-based thesis code)
            for _ in range(min(stage_iter if stage < len(STAGES) - 1 else 10**9, left)):
                f0, df0 = pb.vol(x), pb.vol_grad(x)
                g, dg = pb.G(x), pb.G_grad(x)
                hist.append((pb.n_solve, f0, pb.sigma_max(x) / sigma_alw, float(g)))
                xn = mma.step(x, f0, df0, np.array([g]), dg[None, :])
                ch = float(np.max(np.abs(xn - x)))
                x = xn
                if ch <= change_tol or pb.n_solve >= budget:
                    break
        else:
            import polyqn

            def fun(z):
                return pb.vol(z)

            def cb(z, f=None):
                hist.append((pb.n_solve, pb.vol(z), pb.sigma_max(z) / sigma_alw, float(pb.G(z))))

            con = NonlinearConstraint(lambda z: np.array([pb.G(z)]), -np.inf, 0.0,
                                      jac=lambda z: pb.G_grad(z)[None, :])
            cap = stage_iter if stage < len(STAGES) - 1 else left
            res = polyqn.minimize(fun, x, pb.vol_grad, bounds=[(0.0, 1.0)] * pb.n, constraints=con,
                                  max_eval=min(cap, left), tol=1e-8, warm_start=warm, callback=cb)
            x = res.x
            warm = res if (stage >= len(STAGES) - 1 and os.environ.get("THESIS_WARM", "1") == "1") else None
        if stage < len(STAGES) - 1:
            log(f"p{p}b{beta}")
            stage += 1
            continue
        # last stage converged (or budget): allowable update
        log(f"corr{corr}")
        smax = pb.sigma_max(x)
        if abs(smax / sigma_alw - 1.0) <= corr_tol or corr >= max_corr:
            break
        sig_lim *= sigma_alw / smax
        corr += 1
    smax = pb.sigma_max(x)
    xp = pb.physical(x)
    rec = dict(N=N, n=pb.n, P=P, algo=algo, budget=budget, asymax=asymax, asymin=asymin, fe=pb.n_solve,
               adjoints=pb.n_adjoint, time=time.perf_counter() - t0, vol=pb.vol(x),
               smax=smax / sigma_alw, gray=float(np.mean((xp > 0.1) & (xp < 0.9))),
               sig_lim=sig_lim / sigma_alw, events=events, history=hist)
    os.makedirs(os.path.join(HERE, "results", "designs"), exist_ok=True)
    np.save(os.path.join(HERE, "results", "designs", f"thesis_{algo}_N{N}_P{P:g}.npy"), xp)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", default="100")
    ap.add_argument("--P", type=float, default=16.0)
    ap.add_argument("--algos", default="MMA,PolyQN")
    ap.add_argument("--budget", type=int, default=3000)
    ap.add_argument("--asymax", type=float, default=0.1)
    ap.add_argument("--asymin", type=float, default=0.01)
    ap.add_argument("--out", default="results/thesis.jsonl")
    a = ap.parse_args()
    for N in [int(v) for v in a.N.split(",")]:
        for algo in a.algos.split(","):
            rec = run(N, a.P, algo, a.budget, asymax=a.asymax, asymin=a.asymin)
            with open(os.path.join(HERE, a.out), "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"== {algo} N={N}: vol={rec['vol']:.4f} smax/alw={rec['smax']:.3f} gray={rec['gray']:.3f} "
                  f"fe={rec['fe']} t={rec['time']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
