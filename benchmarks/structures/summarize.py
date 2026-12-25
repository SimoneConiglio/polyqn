"""Verdicts of all the recorded runs, against references recomputed from all of them.
From benchmarks/: python -m structures.summarize -> results/references.json and tables on the screen.

Reference: the certified optimum if there is one, otherwise the lowest value among the points of any solver
and start whose violation is at most 1e-6, provided one of them satisfies the KKT conditions; otherwise there is no
reference, hence no verdict. At n = 1000 they come from the runs of ``reference_runs.py`` (ref_*.json). A point within 1 % only (MMA-KS) never sets a reference.
The runs set apart in results/before_*/ (older versions of a solver) have no verdict here, but they still set the best value:
a best known value must not rise because a solver has changed. So do the points of results/starts_Cs/low_*.json."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

from .registry import load
from .runner import LEVELS, verdict

OUT = Path(__file__).parent / "results"
KKT_TOL = 1e-4


def main():
    runs, refs = [], {}
    for f in sorted(glob.glob(str(OUT / "check_*.json"))):
        for name, d in json.loads(Path(f).read_text()).items():
            runs += [dict(q, instance=name) for q in d["runs"]]
            refs[name] = {k: d["reference"].get(k) for k in ("kind", "lower_bound", "value", "how")}
    for f in sorted(glob.glob(str(OUT / "mf_*.json")) + glob.glob(str(OUT / "hq_*.json"))
                    + glob.glob(str(OUT / "ip_*.json"))):
        runs += json.loads(Path(f).read_text())
    for f in sorted(glob.glob(str(OUT / "ref_*.json"))):
        runs += [dict(q, cause="", kkt=1.0 if q["kkt"] is None else q["kkt"]) for q in json.loads(Path(f).read_text())]
    old = [q for f in sorted(glob.glob(str(OUT / "before_*" / "*.json"))) + glob.glob(str(OUT / "starts_Cs" / "low_*.json")) for q in json.loads(Path(f).read_text())]
    first = {}
    for q in runs:
        first.setdefault(q["instance"], q)
    for name, q in first.items():
        if name not in refs and q["family"] in ("B2", "B3"):
            r = load(q["family"], q["size"], q["split"]).reference()
            refs[name] = {k: r[k] for k in ("kind", "lower_bound", "value", "how")}
        r = refs.setdefault(name, dict(kind="none", lower_bound=None, value=None, how=""))
        ok = [q for q in runs if q["instance"] == name and not q["cause"] and q["viol"] <= 1e-6]
        if r["kind"] != "global":
            r["value"] = None
            conv = [q for q in ok if q.get("kkt", 1) <= KKT_TOL]
            if conv:
                b = min(ok + [q for q in old if q["instance"] == name and not q["cause"] and q["viol"] <= 1e-6], key=lambda q: q["f"])
                r.update(value=b["f"], best_known_by=f"{b['solver']} from {b['start']}", violation=b["viol"], kkt=b.get("kkt"),
                         kkt_points=len(conv), kkt_values=sorted(float(f"{q['f']:.7g}") for q in conv))
    (OUT / "references.json").write_text(json.dumps(refs, indent=1))
    for size in ("S", "M"):
        print(f"\nsize {size}: solved / runs at each level {LEVELS}")
        for name in refs:
            for s in dict.fromkeys(q["solver"] for q in runs):
                q = [q for q in runs if q["instance"] == name and q["solver"] == s and q["size"] == size]
                if not q:
                    continue
                ref = refs[name]["value"]
                if ref is None:
                    lb = refs[name]["lower_bound"]
                    print(f"{name:24s}{s:13s} no reference: " + "; ".join(
                        r["cause"] or f"f={r['f']:.6g} viol={r['viol']:.0e} t={r['time']:.0f}s"
                        + (f" {100 * (r['f'] / lb - 1):.0f}% above the bound" if lb else "") for r in q))
                    continue
                if s.startswith("IPOPT, "):  # the reference runs are not a competitor
                    v = refs[name]["kkt_values"]
                    print(f"{name:24s}reference runs: {sum(r['converged'] for r in q)} / {len(q)} converged, {v[0]} to {v[-1]}")
                    continue
                n = [sum(verdict(r, ref, k) == "solved" for r in q) for k in LEVELS]
                pt = [r for r in q if not r["cause"]]
                gap = [100 * (r["f"] / ref - 1) for r in pt if r["viol"] <= 1.05e-2]
                kkt = sum(r["viol"] <= 1e-6 and r.get("kkt", 1) <= KKT_TOL for r in pt)
                g = f"gap% best {min(gap):.2f} median {np.median(gap):.2f} worst {max(gap):.2f}" if gap else "no point within 1e-2"
                print(f"{name:24s}{s:13s}{n} / {len(q)}  kkt {kkt}  {g}  ({len(gap)} points)  viol max "
                      f"{max([r['viol'] for r in pt], default=np.nan):.0e}  t median {np.median([r['time'] for r in q if 'time' in r] or [np.nan]):.1f}")
    for name, r in refs.items():
        if r["kind"] != "global":
            print(name, r["value"], r.get("best_known_by"), "bound", r["lower_bound"], "kkt", r.get("kkt"))


if __name__ == "__main__":
    main()
