"""Wall-clock scans: the exponential classical cost of exact GBS vs the cost of the classical solvers."""
from __future__ import annotations

import itertools
import time

import numpy as np

from . import exact, gbs, samplers
from .graphs import erdos_renyi
from .hafnian import all_principal_hafnians, haf_bruteforce, haf_power_trace, masks_by_popcount


def _best_of(fn, reps: int = 3) -> float:
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(min(ts))


def hafnian_scan(rng, n_power: list[int], n_dp: list[int], n_brute: list[int], n_thr: list[int]) -> dict:
    out = {"power_trace": [], "subset_dp_all": [], "bruteforce": [], "threshold_all": [], "pnr_all": []}
    for n in n_power:
        A = erdos_renyi(n, 0.5, rng)
        out["power_trace"].append({"n": n, "s": _best_of(lambda: haf_power_trace(A), 3 if n <= 24 else 1)})
    for n in n_dp:
        A = erdos_renyi(n, 0.5, rng)
        lv = masks_by_popcount(n)
        out["subset_dp_all"].append({"n": n, "s": _best_of(lambda: all_principal_hafnians(A, levels=lv), 1)})
    for n in n_brute:
        A = erdos_renyi(n, 1.0, rng)
        out["bruteforce"].append({"n": n, "s": _best_of(lambda: haf_bruteforce(A), 1)})
    for n in n_thr:
        A = erdos_renyi(n, 0.3, rng)
        s, _ = gbs.takagi_real_symmetric(A)
        c = gbs.scale_for_mean_photons(s, n / 2)
        lv = masks_by_popcount(n)
        out["threshold_all"].append({"n": n, "s": _best_of(lambda: gbs.threshold_click_probs(A, c, levels=lv), 1)})
        out["pnr_all"].append({"n": n, "s": _best_of(lambda: gbs.pnr_collision_free(A, c, levels=lv), 1)})
    return out


def exact_solver_scan(rng, n_list: list[int], k: int, p: float, time_limit: float, n_enum_max: int) -> list[dict]:
    rows = []
    for n in n_list:
        A = erdos_renyi(n, p, rng)
        r = exact.ilp(A, k, time_limit=time_limit)
        row = {"n": n, "k": k, "p": p, "ilp_s": r["time_s"], "ilp_optimal": r.get("optimal", False),
               "ilp_edges": r["edges"], "ilp_dual_bound": r.get("dual_bound")}
        t0 = time.perf_counter()
        g = samplers.greedy_peel(A, k)
        row["greedy_s"] = time.perf_counter() - t0
        gb = samplers.bool_from_mask(g, n)
        row["greedy_edges"] = int(A[np.ix_(gb, gb)].sum() // 2)
        lrng = np.random.default_rng([n, 7])
        t0 = time.perf_counter()
        cur = samplers.local_search(A, k, 10000, lrng, first=gb)
        row["ls_greedy_start_10k_s"] = time.perf_counter() - t0
        row["ls_greedy_start_10k_edges"] = int(cur[-1])
        if n <= n_enum_max:
            t0 = time.perf_counter()
            km = np.fromiter((sum(1 << v for v in c) for c in itertools.combinations(range(n), k)), dtype=np.int64)
            bf = exact.brute_force(A, k, km)
            row["enum_s"] = time.perf_counter() - t0
            row["enum_edges"] = bf["edges"]
        rows.append(row)
    return rows
