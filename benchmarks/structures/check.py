"""Small-size check with third-party solvers. From benchmarks/: python -m structures.check [--size M] [families]
One run at a time; start one process per core on different families. Writes results/check_<family>_<size>.json. Not a comparison of solvers: tiny sizes,
default settings, and the best known values of B2, B3 and C are those of these very runs."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from .registry import FAMILIES, load  # noqa: E402
from .runner import VIOL_TOL, run, verdict  # noqa: E402

OUT = Path(__file__).parent / "results"


def check(f, seconds, size="S"):
    out = {}
    for s in ("tuning", "validation"):
        mine = [run(dict(family=f, split=s, start=x, solver=a, seconds=seconds, size=size))
                for x in (("uniform", "infeasible", "random") if size == "S" else ("uniform",))
                for a in (("IPOPT", "SLSQP") if size == "S" else ("IPOPT",))]
        p = load(f, size, s)
        r = p.reference() if hasattr(p, "reference") else dict(kind="none", lower_bound=None, value=None, how="")
        r.pop("x", None)
        ok = [q for q in mine if not q["cause"] and q["viol"] <= VIOL_TOL]
        if r["value"] is None and ok:
            b = min(ok, key=lambda q: q["f"])
            r.update(value=b["f"], best_known_by=f"{b['solver']} from {b['start']}")
        lb = r["lower_bound"]
        above = "-" if lb is None or r["value"] is None else format(r["value"] / lb - 1, ".1e")
        print(f"\n{p.name}: m={p.m} linear={p.meta['linear_rows']} value={r['value']} above bound: {above} ({r['kind']})")
        for q in mine:
            q["verdict"] = "no reference" if r["value"] is None else verdict(q, r["value"])
            q["verdict_loose"] = "no reference" if r["value"] is None else verdict(q, r["value"], "loose")
            q["gap"] = (q["f"] - r["value"]) / abs(r["value"]) if not q["cause"] and r["value"] else None
            head = f"  {q['solver']:6s}{q['start']:11s}{q['verdict']:11s}"
            if q["cause"]:
                print(head + q["message"][:80])
            else:
                k = q["counters"]
                print(f"{head}f={q['f']:.6g} viol={q['viol']:.0e} kkt={q.get('kkt', float('nan')):.0e} t={q['time']:.1f}s nf={k.get('f', 0)} "
                      f"fact={k.get('factor', 0)} rhs={k.get('rhs', 0)} {q['message'][:45]}")
        sys.stdout.flush()
        out[p.name] = dict(reference=r, runs=mine)
    return out


def main():
    args = sys.argv[1:]
    size = args.pop(args.index("--size") + 1) if "--size" in args else "S"
    OUT.mkdir(exist_ok=True)
    for f in [a for a in args if a != "--size"] or FAMILIES:
        res = check(f, 60.0, size)
        (OUT / f"check_{f}_{size}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
