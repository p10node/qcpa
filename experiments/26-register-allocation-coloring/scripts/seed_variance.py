"""Seed variance of the stochastic solvers (mean-field annealer, SA on the QUBO, QAOA sampling, random-bit control).

`run.py --solver-seed k --out results/solver_seed<k>` reruns the harness with the instance RNG fixed (--seed 0) and only the
solver RNGs reseeded; this script pairs those runs with results/results.json entry by entry and writes
results/seed_variance.json. Run: uv run python scripts/seed_variance.py
"""
from __future__ import annotations
import json, sys, pathlib
import numpy as np
from qcore.stats import bootstrap_ci

root = pathlib.Path(__file__).resolve().parents[1] / "results"
runs = {0: json.load(open(root / "results.json"))}
for d in sorted(root.glob("solver_seed*")):
    if (d / "results.json").exists():
        runs[int(d.name.replace("solver_seed", ""))] = json.load(open(d / "results.json"))
seeds = sorted(runs)
if len(seeds) < 2:
    sys.exit("need results/solver_seed<k>/results.json from `run.py --solver-seed k --out results/solver_seed<k>`")

def series(r, pick):
    out = {}
    for row in r["instances"]:
        for key, val in pick(row):
            out[key] = val
    for row in r["metrics"].get("big", []):
        for key, val in pick(row, big=True):
            out[key] = val
    return out

def mk(method, field):
    def pick(row, big=False):
        if big:
            if field == "ratio" and method in row["methods"]:
                yield ("big", row["name"], row["k"], method), row["methods"][method]["ratio_to_best"]
        elif method in row["methods"]:
            yield (row["name"], row["k"], method), row["methods"][method][field]
    return pick
def pick_qaoa(row, big=False):
    if not big:
        for k, v in (row.get("qaoa") or {}).items():
            yield (row["name"], row["k"], k), v["ratio"]
def pick_qaoa_pf(row, big=False):
    if not big:
        for k, v in (row.get("qaoa") or {}).items():
            yield (row["name"], row["k"], k), v["p_feasible"]

kinds = {row["name"]: row["kind"] for r in runs.values() for row in r["instances"] + r["metrics"].get("big", [])}
report = {"seeds": seeds, "solvers": {}}
for label, pick in (("meanfield_ratio", mk("meanfield", "ratio")), ("sa_qubo_ratio", mk("sa_qubo", "ratio")),
                    ("sa_qubo_raw_valid", mk("sa_qubo", "raw_valid")), ("qaoa_ratio", pick_qaoa), ("qaoa_p_feasible", pick_qaoa_pf)):
    per_seed = {s: series(runs[s], pick) for s in seeds}
    keys = [k for k in per_seed[0] if all(k in per_seed[s] for s in seeds)]
    if not keys:
        continue
    M = np.array([[float(per_seed[s][k]) for k in keys] for s in seeds])
    e = {"n_paired": len(keys), "mean_per_seed": {str(s): float(M[i].mean()) for i, s in enumerate(seeds)},
         "mean_abs_diff_vs_seed0": {}, "frac_identical_to_seed0": {}, "paired_ci_vs_seed0": {}, "by_kind": {}}
    for i, s in enumerate(seeds[1:], start=1):
        d = M[i] - M[0]; mean, lo, hi = bootstrap_ci(list(d), seed=0)
        e["mean_abs_diff_vs_seed0"][str(s)] = float(np.abs(d).mean()); e["frac_identical_to_seed0"][str(s)] = float(np.mean(np.abs(d) < 1e-9))
        e["paired_ci_vs_seed0"][str(s)] = {"mean": mean, "ci_lo": lo, "ci_hi": hi, "excludes_zero": bool(lo > 0 or hi < 0)}
    for kind in sorted(set(kinds.values())):
        idx = [j for j, k in enumerate(keys) if kinds[k[1] if k[0] == "big" else k[0]] == kind]
        if idx:
            sub = M[:, idx]
            e["by_kind"][kind] = {"n": len(idx), "mean_per_seed": {str(s): float(sub[i].mean()) for i, s in enumerate(seeds)},
                                  "across_seed_std_of_mean": float(sub.mean(axis=1).std(ddof=1)), "max_abs_diff_vs_seed0": float(np.abs(sub[1:] - sub[0]).max())}
    report["solvers"][label] = e
json.dump(report, open(root / "seed_variance.json", "w"), indent=1)
for label, e in report["solvers"].items():
    print(f"{label:18s} n={e['n_paired']:4d} mean/seed={ {k: round(v, 4) for k, v in e['mean_per_seed'].items()} } mean|Δ| vs s0={ {k: round(v, 4) for k, v in e['mean_abs_diff_vs_seed0'].items()} } "
          f"paired CI={ {k: (round(v['mean'], 4), round(v['ci_lo'], 4), round(v['ci_hi'], 4)) for k, v in e['paired_ci_vs_seed0'].items()} }")
print("wrote", root / "seed_variance.json")
