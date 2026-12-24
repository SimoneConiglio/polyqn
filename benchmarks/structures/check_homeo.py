"""HomeoQN, two versions, on the same instances, starts and time limits as the matrix-free competitors
(``check_large.py``: 240 s at S, 900 s at M). From benchmarks/: python -m structures.check_homeo S|M family[:split]...
-> results/hq_<family>_<split>_<size>.json, one run at a time."""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from .check_large import OUT  # noqa: E402
from .registry import load  # noqa: E402
from .runner import run  # noqa: E402


def main():
    size = sys.argv[1]
    for a in sys.argv[2:]:
        f, _, s = a.partition(":")
        for split in (s,) if s else ("tuning", "validation"):
            out = []
            for start in load(f, size, split).starts if size == "S" else ("uniform",):
                for solver in ("HomeoQN", "HomeoQN-step"):
                    r = run(dict(family=f, size=size, split=split, start=start, solver=solver,
                                 seconds=240.0 if size == "S" else 900.0, keep_x=True))
                    if "x" in r:
                        r["x"] = [float(f"{v:.8g}") for v in r["x"]]
                    out.append(r)
                    k = r.get("counters", {})
                    print(f"{r.get('instance', f)} {solver:13s}{start:11s}f={r.get('f', 0):.6g} viol={r.get('viol', 9):.1e} "
                          f"kkt={r.get('kkt', 9):.0e} t={r.get('time', 0):.0f}s it={sum(r.get('iterations', []))} nf={k.get('f', 0)} "
                          f"fact={k.get('factor', 0)} rhs={k.get('rhs', 0)} jvp={k.get('jvp', 0)} vjp={k.get('vjp', 0)} {r['cause']} {r['message'][:80]}",
                          flush=True)
                    (OUT / f"hq_{f}_{split}_{size}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
