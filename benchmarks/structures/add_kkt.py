"""KKT residual of the designs kept in the given results files, for n = 1000, where ``runner.py`` does not compute it
(a few seconds each). From benchmarks/: python -m structures.add_kkt results/hq_B2_tuning_M.json ..."""

import json
import sys
from pathlib import Path

import numpy as np

from .problem import kkt_residual
from .registry import load

for name in sys.argv[1:]:
    path = Path(__file__).parent / name
    runs = json.loads(path.read_text())
    for q in runs:
        if "x" in q:
            p = load(q["family"], q["size"], q["split"])
            x = np.clip(np.array(q["x"]), p.lb, p.ub)
            q["kkt"] = kkt_residual(p, x)
            print(q["instance"], q["solver"], f"f={p.f(x):.8g} viol={p.violation(x):.1e} kkt={q['kkt']:.1e}", flush=True)
    path.write_text(json.dumps(runs, indent=1))
