"""One large instance through the harness: python big.py sqc:10000:1000:1000:1000:0 PolyQN,IPOPT_LM"""
import json
import sys

import duel  # noqa: F401  (registers PolyQN, sets the path of gemseo-nlp)
from nlpbench import harness as H
import tracemalloc
for algo in sys.argv[2].split(","):
    t = dict(problem=sys.argv[1], algo=algo, seed=0, budget=5000, timeout=900, exp="big")
    tracemalloc.start()
    r = H.run_one(t)
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    print(json.dumps({k: r.get(k) for k in ("problem", "algo", "f", "g", "c", "cj", "time", "f_best", "viol", "error", "message")}), f"peak_py_mem={peak:.0f}MB", flush=True)
