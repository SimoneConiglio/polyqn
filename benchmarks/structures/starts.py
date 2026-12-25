"""Sensitivity to the start on Cs at n = 1000: five starts fixed beforehand (uniform, infeasible, random, random2, random3), HomeoQN and
IPOPT-LBFGS, 900 s, shuffled order (fixed seed). The uniform runs are those of results/campaign_9da28d8/, not run again.
HomeoQN-step comes afterwards, apart. The random starts follow the same law as at n = 100: uniform thickness times exp(U(-0.3, 0.3)).
From benchmarks/:
python -m structures.starts run [processes]      -> results/starts_Cs/<solver>_<split>_<start>.json, those already there are skipped
python -m structures.starts polish [processes]   the reference method (SAND) from every new final point -> results/starts_Cs/ref_*.json
python -m structures.starts report               KKT residuals, verdicts, medians -> results/starts_Cs/report.json
python -m structures.starts seeds [processes]    Cs clamped, n = 100: HomeoQN from 80 random starts (seeds 1000 to 1079), then the
                                                 reference method from each feasible point below the reference -> results/starts_Cs/seeds.json"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from .check_large import OUT  # noqa: E402
from .problem import kkt_residual  # noqa: E402
from .registry import load  # noqa: E402
from .runner import LEVELS, run, verdict  # noqa: E402

DIR = OUT / "starts_Cs"
STARTS = ("uniform", "infeasible", "random", "random2", "random3")
SPLITS = ("tuning", "validation")  # simple, clamped


def jobs():
    new = [(s, sp, x) for s in ("HomeoQN", "IPOPT-LBFGS") for sp in SPLITS for x in STARTS[1:]]
    random.Random(0).shuffle(new)
    return new, [("HomeoQN-step", sp, x) for sp in SPLITS for x in STARTS[1:]]


def one(job):
    s, sp, start = job
    path = DIR / f"{s}_{sp}_{start}.json"
    if path.exists():
        return
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    r = run(dict(family="Cs", size="M", split=sp, start=start, solver=s, seconds=900.0, keep_x=True,
                 memory=14.0 if s == "IPOPT-LBFGS" else 3.0))
    r.pop("log", None)
    for key in ("x", "x_feas"):
        if key in r:
            r[key] = [float(f"{v:.8g}") for v in r[key]]
    r["started"] = t0
    path.write_text(json.dumps(r, indent=1, default=float))
    print(f"{t0} {s} {sp} {start} f={r.get('f', 0):.7g} viol={r.get('viol', 9):.1e} t={r.get('time', 0):.0f}s {r['cause']} "
          f"{r['message'][:50]}", flush=True)


def recorded():
    out = [json.loads(q.read_text()) for q in sorted(DIR.glob("*.json")) if q.name.split("_")[0] in ("HomeoQN", "HomeoQN-step", "IPOPT-LBFGS")]
    return out + [json.loads((OUT / "campaign_9da28d8" / f"{s}_Cs_{sp}_1.json").read_text())
                  for s in ("HomeoQN", "HomeoQN-step", "IPOPT-LBFGS") for sp in SPLITS]


def reference(a):
    size, sp, name, x0 = a
    from .reference_runs import sand

    p = load("Cs", size, sp)
    x, r = sand(p, np.array(x0), 600.0, near=size == "S")  # n = 100: the usual options leave the point for a worse one (0.591395)
    r.update(instance=p.name, split=sp, start=name, kkt=kkt_residual(p, x) if r["viol"] <= 1e-6 else None,
             x=[float(f"{v:.12g}") for v in x])
    if size == "M":
        (DIR / f"ref_{sp}_{name}.json").write_text(json.dumps(r, indent=1, default=float))
    print(p.name, name, f"f={r['f']:.10g} viol={r['viol']:.1e} kkt={r['kkt']} t={r['time']:.0f}s {r['message'][:45]}", flush=True)
    return r


def _kkt(q):
    p = load("Cs", "M", q["split"])
    return None if q["cause"] else kkt_residual(p, np.clip(q["x"], p.lb, p.ub))


def report():
    runs, out = sorted(recorded(), key=lambda q: (q["split"], q["solver"], STARTS.index(q["start"]))), {}
    with ProcessPoolExecutor(4) as ex:
        kkt = list(ex.map(_kkt, runs))
    refs = [json.loads(q.read_text()) for q in DIR.glob("ref_*.json")]
    old = json.loads((OUT / "references.json").read_text())
    for sp in SPLITS:
        name = load("Cs", "M", sp).name
        ok = [q for q in refs if q["split"] == sp and q["viol"] <= 1e-6 and q["kkt"] <= 1e-4]
        best = min([old[name]["value"]] + [q["f"] for q in ok])
        below = [(q["solver"], q["start"], q["f"]) for q in runs if q["split"] == sp and not q["cause"] and q["viol"] <= 1e-6 and q["f"] < best]
        print(f"\n{name} reference {old[name]['value']:.9g} -> {best:.9g}; {len(ok)} new KKT points, "
              f"{min(q['f'] for q in ok) if ok else 0:.9g} to {max(q['f'] for q in ok) if ok else 0:.9g}; below it: {below}")
        rows = [dict({k: q.get(k) for k in ("solver", "start", "cause", "message", "f", "viol", "time", "counters", "solver_commit")}, kkt=k,
                     gap=None if q["cause"] else q["f"] / best - 1, **{l: verdict(q, best, l) for l in LEVELS})
                for q, k in zip(runs, kkt) if q["split"] == sp]
        out[name] = dict(before=old[name]["value"], reference=best, runs=rows)
        for r in rows:
            c = r["counters"] or {}
            print(f"  {r['solver']:13s}{r['start']:11s}" + (r["cause"] or f"gap {100 * r['gap']:.4f} % viol {r['viol']:.1e} kkt {r['kkt']:.0e} nf {c.get('f')}")
                  + f" t {r['time'] or 0:.0f} s {[r[l] for l in LEVELS]} {r['message'][:45]}")
        for s in dict.fromkeys(r["solver"] for r in rows):
            q = [r for r in rows if r["solver"] == s]
            g = [100 * r["gap"] if r["gap"] is not None else np.inf for r in q]
            print(f"  {s:13s}{[sum(r[l] == 'solved' for r in q) for l in LEVELS]} / {len(q)} gap median {np.median(g):.3f} worst {max(g):.3f} %")
    (DIR / "report.json").write_text(json.dumps(out, indent=1, default=float))


def _seed(i):
    from .solvers import SOLVERS

    p = load("Cs", "S", "validation")
    x0 = np.clip(p.starts["uniform"] * np.exp(np.random.default_rng(i).uniform(-0.3, 0.3, p.n)), p.lb, p.ub)
    x = np.clip(SOLVERS["HomeoQN"](p, x0, seconds=240.0)[0], p.lb, p.ub)
    return dict(seed=i, f=p.f(x), viol=p.violation(x), kkt=kkt_residual(p, x), x=x.tolist())


def seeds(k):
    ref = json.loads((OUT / "references.json").read_text())["Cs-clamped-n100"]["value"]
    with ProcessPoolExecutor(k) as ex:
        runs = list(ex.map(_seed, range(1000, 1080)))
        low = [q for q in runs if q["viol"] <= 1e-6 and q["f"] < ref]
        print("reference", ref, "feasible points below:", [(q["seed"], q["f"], q["viol"], q["kkt"]) for q in low], flush=True)
        pol = list(ex.map(reference, [("S", "validation", f"seed {q['seed']}", q["x"]) for q in low]))
    (DIR / "low_S.json").write_text(json.dumps([dict(q, solver="reference", cause="") for q in pol], indent=1, default=float))
    (DIR / "seeds.json").write_text(json.dumps(dict(reference_before=ref, runs=runs, polished=pol), indent=1, default=float))


def main():
    what, k = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2
    DIR.mkdir(exist_ok=True)
    if what == "run":
        for part in jobs():
            with ThreadPoolExecutor(k) as ex:
                list(ex.map(one, part))
    elif what == "polish":
        todo = [("M", q["split"], f"{q['solver']}_{q['start']}", q["x"]) for q in recorded() if q["start"] != "uniform" and "x" in q]
        with ProcessPoolExecutor(k) as ex:
            list(ex.map(reference, [a for a in todo if not (DIR / f"ref_{a[1]}_{a[2]}.json").exists()]))
    elif what == "seeds":
        seeds(k)
    else:
        report()


if __name__ == "__main__":
    main()
