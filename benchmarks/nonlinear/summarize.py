"""Summary table of results/<E>.jsonl: python summarize.py E1"""
import json, sys, math, numpy as np
from collections import defaultdict
exp = sys.argv[1]
rs=[json.loads(l) for l in open(f"results/{exp}.jsonl")]
key=lambda r:(r["problem"],r["seed"])
best=defaultdict(lambda: math.inf)
for r in rs:
    if r["f_best"] is not None: best[key(r)]=min(best[key(r)],r["f_best"])
    if r.get("f_opt_known") is not None: best[key(r)]=min(best[key(r)],r["f_opt_known"])
algos=sorted({r["algo"] for r in rs})
inst=sorted({key(r) for r in rs})
byk={(key(r),r["algo"]):r for r in rs}
def ok(r,tau=1e-6):
    fb=r["f_best"]; fr=best[key(r)]
    return fb is not None and fb-fr<=tau*max(1,abs(fr))
print(f"| solver | runs | solved (1e-6) | KKT ≤ 1e-5 | median f+g (solved) | median c+cj | median time [s] |")
print("|---|---|---|---|---|---|---|")
for a in algos:
    R=[r for r in rs if r["algo"]==a]
    S=[r for r in R if ok(r)]
    kkt=sum(1 for r in R if r.get("kkt") is not None and r["kkt"]<=1e-5)
    print(f"| {a} | {len(R)} | {len(S)} | {kkt} | {np.median([r['f']+r['g'] for r in S]) if S else float('nan'):.0f} | {np.median([r['c']+r['cj'] for r in S]) if S else float('nan'):.0f} | {np.median([r['time'] for r in S]) if S else float('nan'):.2f} |")
# head to head on instances solved by both
if "PolyQN" in algos:
    for a in algos:
        if a=="PolyQN": continue
        both=[i for i in inst if (i,a) in byk and (i,"PolyQN") in byk and ok(byk[i,a]) and ok(byk[i,"PolyQN"])]
        if not both: continue
        rp=[ (byk[i,"PolyQN"]["f"]+byk[i,"PolyQN"]["g"]) / (byk[i,a]["f"]+byk[i,a]["g"]) for i in both]
        rt=[ byk[i,"PolyQN"]["time"] / max(byk[i,a]["time"],1e-9) for i in both]
        win=sum(1 for x in rp if x<1); tie=sum(1 for x in rp if x==1)
        print(f"PolyQN vs {a}: {len(both)} instances solved by both; geometric mean cost ratio {np.exp(np.mean(np.log(rp))):.2f}, time ratio {np.exp(np.mean(np.log(rt))):.2f}; PolyQN cheaper on {win}, tie {tie}, dearer {len(both)-win-tie}")
