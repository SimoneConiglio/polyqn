"""Run the benchmark harness of gemseo-nlp with PolyQN added (gemseo-nlp is not modified).

Usage::

    export GEMSEO_NLP=/path/to/gemseo-nlp      # a clone of https://github.com/SimoneConiglio/gemseo-nlp
    python duel.py E1 PolyQN,IPOPT_LM,SLSQP     # writes E1.jsonl (resumable)
    python duel.py E2 PolyQN,IPOPT_LM,SLSQP
    python duel.py E3 PolyQN,IPOPT_LM
    python summarize.py E1

E1: 14 Hock-Schittkowski problems + Power2, 10 starting points each. E2: scaling in n
(chained Rosenbrock with n - 2 trig-exp equalities; sparse problems with n/10 nonlinear
equalities, nonlinear inequalities and linear inequalities). E3: scaling in m at n = 500.
The costs are user-level counts of f, grad f, c and Jacobian evaluations.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.environ.get("GEMSEO_NLP", "../../../gemseo-nlp"), "benchmarks"))
from nlpbench import harness as H
from nlpbench import experiments as E
import polyqn  # noqa: F401

H.ALGORITHMS["PolyQN"] = dict(algo_name="PolyQN")
H.SPARSE_OK.add("PolyQN")

def tasks(exp, algos):
    out = []
    if exp == "E1":
        for p in E.HS:
            for s in range(10):
                for a in algos:
                    out.append(dict(problem=p, algo=a, seed=s, budget=5000, timeout=120))
    elif exp == "E2":
        for n in E.NS:
            for s in range({10: 3, 30: 3, 100: 3, 300: 3, 1000: 2, 3000: 1}[n]):
                for a in algos:
                    if a == "SLSQP" and n > 300:
                        continue
                    out.append(dict(problem=f"chained:{n}:{n - 2}", algo=a, seed=s, budget=E.budget(n), timeout=300))
                    k = max(1, n // 10)
                    out.append(dict(problem=f"sqc:{n}:{k}:{k}:{k}:{s}", algo=a, seed=0, budget=E.budget(n), timeout=300))
    elif exp == "E3":
        for k in [1, 3, 10, 30, 100, 300]:
            for s in range(3):
                for a in algos:
                    out.append(dict(problem=f"sqc:500:{k}:{k}:{k}:{s}", algo=a, seed=0, budget=E.budget(500), timeout=300))
    for t in out:
        t["exp"] = exp
        t["id"] = "|".join(str(t.get(k)) for k in ("exp", "problem", "algo", "seed"))
    return out

if __name__ == "__main__":
    exp, algos = sys.argv[1], sys.argv[2].split(",")
    H.run_many(tasks(exp, algos), f"results/{exp}.jsonl", processes=int(sys.argv[3]) if len(sys.argv) > 3 else 2)
