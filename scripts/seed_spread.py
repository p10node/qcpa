#!/usr/bin/env python3
"""Across-seed spread of every numeric metric of an experiment whose whole pipeline was replicated with other seeds.

Usage: python scripts/seed_spread.py experiments/<dir>   (expects results/results.json and results/seed<k>/results.json)
Walks all numeric leaves under `metrics`, reports the leaves with the largest spread and writes results/seed_spread.json
with {path: {seed: value}} plus per-leaf mean / std / max-abs-deviation from seed 0. Needs only the standard library.
"""
import json, sys, pathlib, statistics

def leaves(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, path + (str(i),))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield ".".join(path), float(obj)

root = pathlib.Path(sys.argv[1]) / "results"
runs = {0: json.load(open(root / "results.json"))}
for d in sorted(root.glob("seed*")):
    if (d / "results.json").exists():
        runs[int(d.name.replace("seed", ""))] = json.load(open(d / "results.json"))
seeds = sorted(runs)
if len(seeds) < 2:
    sys.exit("need results/seed<k>/results.json")
table = {}
for s in seeds:
    for path, v in leaves(runs[s]["metrics"]):
        table.setdefault(path, {})[s] = v
out = {}
for path, vals in table.items():
    if len(vals) != len(seeds) or "time" in path or "wall" in path:
        continue
    xs = [vals[s] for s in seeds]
    out[path] = {"values": {str(s): vals[s] for s in seeds}, "mean": statistics.fmean(xs),
                 "std": statistics.stdev(xs) if len(xs) > 1 else 0.0, "max_abs_dev_from_seed0": max(abs(x - xs[0]) for x in xs[1:])}
json.dump({"seeds": seeds, "leaves": out}, open(root / "seed_spread.json", "w"), indent=1)
ranked = sorted(out.items(), key=lambda kv: -kv[1]["max_abs_dev_from_seed0"])
print(f"{len(out)} numeric leaves compared over seeds {seeds}; largest absolute deviations from seed 0:")
for path, e in ranked[:20]:
    print(f"  {path:70s} " + " / ".join(f"{e['values'][str(s)]:.4g}" for s in seeds) + f"   (max |Δ| {e['max_abs_dev_from_seed0']:.4g})")
print("wrote", root / "seed_spread.json")
