"""The two matrix-free competitors on B2, B3, C, Cs and D. From benchmarks/:
python -m structures.check_large S|M family... -> results/mf_<family>_<size>.json, one run at a time."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from .registry import load  # noqa: E402
from .runner import run  # noqa: E402

OUT = Path(__file__).parent / "results"


def main():
    size, fams = sys.argv[1], sys.argv[2:]
    for f in fams:
        out = []
        for split in ("tuning", "validation"):
            for start in load(f, size, split).starts if size == "S" else ("uniform",):
                for solver in ("MMA-KS", "ALGENCAN") if f != "Cs" else ("ALGENCAN",):  # MMA-KS: no linear rows
                    r = run(dict(family=f, size=size, split=split, start=start, solver=solver,
                                 seconds=240.0 if size == "S" else 900.0, keep_x=size == "M"))
                    r["log"] = "\n".join(x for x in r.get("log", "").splitlines() if x[:3].strip().isdigit())
                    if "x" in r:
                        r["x"] = [float(f"{v:.8g}") for v in r["x"]]
                    out.append(r)
                    k = r.get("counters", {})
                    print(f"{r.get('instance', f)} {solver:9s}{start:11s}f={r.get('f', 0):.6g} viol={r.get('viol', 9):.1e} "
                          f"t={r.get('time', 0):.0f}s blocks={r.get('blocks')} it={sum(r.get('iterations', []))} nf={k.get('f', 0)} "
                          f"fact={k.get('factor', 0)} rhs={k.get('rhs', 0)} vjp={k.get('vjp', 0)} {r['cause']} {r['message'][:60]}", flush=True)
                    (OUT / f"mf_{f}_{size}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
