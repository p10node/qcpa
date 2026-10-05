"""Seed variance of the stochastic solvers (list-scheduling SA = `local_search`, SA on the QUBO, QAOA sampling).

`run.py --solver-seed k --out results/solver_seed<k>` re-runs the full harness with the same instances (instance RNG
stays at --seed 0) and a different solver seed. This script pairs those runs with results/results.json (solver seed 0)
instance by instance and writes results/seed_variance.json: per kind and solver, the mean ratio under each seed, the
across-seed spread, and a paired bootstrap CI of (seed k - seed 0). Run: uv run python scripts/seed_variance.py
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
    """One value per (instance, lam[, block]) in a fixed order, or None when the entry is missing."""
    out = {}
    for inst in r["instances"]:
        for lam, blk in inst["lam"].items():
            for key, val in pick(inst["name"], lam, blk):
                out[key] = val
    return out

def pick_ls(name, lam, blk):
    yield (name, lam), blk["methods"]["local_search"]["ratio"]
def pick_sa(name, lam, blk):
    for q in blk.get("qubo", []):
        if q.get("sa"):
            yield (name, lam, q["slot"], q["horizon"], q["encoding"]), q["sa"]["ratio_true"]
def pick_sa_raw(name, lam, blk):
    for q in blk.get("qubo", []):
        if q.get("sa"):
            yield (name, lam, q["slot"], q["horizon"], q["encoding"]), q["sa"]["raw_ratio_true"]
def pick_qaoa(name, lam, blk):
    for q in blk.get("qubo", []):
        for k, v in (q.get("qaoa") or {}).items():
            yield (name, lam, q["slot"], q["horizon"], q["encoding"], k), v["ratio_true"]
def pick_qaoa_pf(name, lam, blk):
    for q in blk.get("qubo", []):
        for k, v in (q.get("qaoa") or {}).items():
            yield (name, lam, q["slot"], q["horizon"], q["encoding"], k), v["p_feasible"]

kinds = {inst["name"]: inst["kind"] for inst in runs[0]["instances"]}
report = {"seeds": seeds, "solvers": {}}
for label, pick in (("list_scheduling_sa_ratio", pick_ls), ("qubo_sa_ratio_true", pick_sa), ("qubo_sa_raw_ratio_true", pick_sa_raw),
                    ("qaoa_ratio_true", pick_qaoa), ("qaoa_p_feasible", pick_qaoa_pf)):
    per_seed = {s: series(runs[s], pick) for s in seeds}
    keys = [k for k in per_seed[0] if all(k in per_seed[s] for s in seeds)]
    if not keys:
        continue
    M = np.array([[per_seed[s][k] for k in keys] for s in seeds])          # (n_seeds, n_keys)
    entry = {"n_paired": len(keys), "mean_per_seed": {str(s): float(M[i].mean()) for i, s in enumerate(seeds)},
             "mean_over_seeds": float(M.mean()), "mean_abs_diff_vs_seed0": {}, "frac_identical_to_seed0": {},
             "paired_ci_vs_seed0": {}, "by_kind": {}}
    for i, s in enumerate(seeds[1:], start=1):
        d = M[i] - M[0]
        mean, lo, hi = bootstrap_ci(list(d), seed=0)
        entry["mean_abs_diff_vs_seed0"][str(s)] = float(np.abs(d).mean())
        entry["frac_identical_to_seed0"][str(s)] = float(np.mean(np.abs(d) < 1e-9))
        entry["paired_ci_vs_seed0"][str(s)] = {"mean": mean, "ci_lo": lo, "ci_hi": hi, "excludes_zero": bool(lo > 0 or hi < 0)}
    for kind in sorted(set(kinds.values())):
        idx = [j for j, k in enumerate(keys) if kinds[k[0]] == kind]
        if idx:
            sub = M[:, idx]
            entry["by_kind"][kind] = {"n": len(idx), "mean_per_seed": {str(s): float(sub[i].mean()) for i, s in enumerate(seeds)},
                                      "across_seed_std_of_mean": float(sub.mean(axis=1).std(ddof=1)) if len(seeds) > 1 else 0.0,
                                      "max_abs_diff_vs_seed0": float(np.abs(sub[1:] - sub[0]).max()) if len(seeds) > 1 else 0.0}
    report["solvers"][label] = entry
json.dump(report, open(root / "seed_variance.json", "w"), indent=1)
for label, e in report["solvers"].items():
    print(f"{label:26s} n={e['n_paired']:4d} mean/seed={ {k: round(v, 4) for k, v in e['mean_per_seed'].items()} } "
          f"mean|Δ| vs s0={ {k: round(v, 4) for k, v in e['mean_abs_diff_vs_seed0'].items()} } paired CI={ {k: (round(v['mean'], 4), round(v['ci_lo'], 4), round(v['ci_hi'], 4)) for k, v in e['paired_ci_vs_seed0'].items()} }")
print("wrote", root / "seed_variance.json")
