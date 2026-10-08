"""What a classical computer needs for the same circuits (the honest comparison of README §5/§6).

For the full-region forward circuit U (Haar SU(2) + CZ over the three colours, the circuit whose output the device
samples before mirroring / patching), per (n, d):
* statevector: memory 16·2^n bytes; time = Σ_g 2^(n + k_g) complex multiply-adds at experiment 36's measured Aer rate;
* exact MPS: log2 of the bond bound max_cut min(#CZ straddling, min(b, n-b)) in breadth-first qubit order
  (experiment 36's `mps_exact_bond_bound`, generalised to an arbitrary order);
* one amplitude by tensor-network contraction: quimb + cotengra (greedy, time-limited, simplification ADCS, as in
  experiment 36 §3) -> contraction width W and cost; time = 36's per-amplitude overhead + cost / 36's contraction rate.
Experiment 36's rates are read from its results/results.json (read-only).
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

EXP36 = Path(__file__).resolve().parents[3] / "36-random-circuit-sampling-xeb" / "results" / "results.json"
FALLBACK = {"tn_rate_cmacs_per_s": 2.2e8, "tn_amp_overhead_s": 7.0e-3, "sv_rate_cmacs_per_s": 6.3e9}


def exp36_rates() -> dict:
    try:
        c = json.loads(EXP36.read_text())["metrics"]["crossover"]
        return {k: float(c[k]) for k in FALLBACK} | {"source": "experiments/36-random-circuit-sampling-xeb/results/results.json"}
    except Exception:
        return dict(FALLBACK, source="fallback constants (36 README §5.2)")


def sv_cost(n: int, ops) -> float:
    return float(sum(2.0 ** (n + (2 if op[0] == "cz" else 1)) for op in ops if op[0] not in ("barrier",)))


def mps_bound_log2(order: list[int], ops) -> int:
    pos = {q: i for i, q in enumerate(order)}
    n = len(order)
    cz = [(pos[a], pos[b]) for g, *rest in ops if g == "cz" for a, b in [rest]]
    best = 0
    for b in range(1, n):
        cross = sum(1 for a, c in cz if min(a, c) < b <= max(a, c))
        best = max(best, min(cross, min(b, n - b)))
    return best


def tn_amplitude(ops, qubits, max_time: float = 3.0, seed: int = 0, n_searches: int = 3) -> dict:
    """Width / cost of one amplitude <x|U|0^n> (no contraction is executed): best of `n_searches` independent
    time-limited greedy searches (single searches scatter by orders of magnitude, experiment 36 §5.2 item 3)."""
    os.environ.setdefault("COTENGRA_NUM_WORKERS", "2")
    import cotengra as ctg
    from qcore.providers.quimb_tn import to_quimb
    from .layered import to_qcore
    c = to_qcore(ops, qubits, measure=False)
    circ = to_quimb(c)
    rng = np.random.default_rng(seed)
    b = "".join(map(str, rng.integers(0, 2, len(qubits))))
    best, t, all_ = None, 0.0, []
    for _ in range(n_searches):
        opt = ctg.ReusableHyperOptimizer(methods=["greedy"], max_repeats=64, max_time=max_time, minimize="flops",
                                         progbar=False, directory=None, parallel=False)
        t0 = time.perf_counter()
        reh = circ.amplitude_rehearse(b=b, optimize=opt, simplify_sequence="ADCS")
        t += time.perf_counter() - t0
        C = float(reh["tree"].contraction_cost()) if reh["tn"].num_tensors > 1 else 1.0
        W = float(reh["tree"].contraction_width()) if reh["tn"].num_tensors > 1 else 0.0
        all_.append([round(W, 1), round(math.log10(max(C, 1.0)), 2)])
        if best is None or C < best[1]:
            best = (W, C)
    return {"W": best[0], "log10_cost": math.log10(max(best[1], 1.0)), "t_search_s": t, "searches": all_}


def cost_table(chip, sizes_regions: list[tuple[str, list[int]]], depths=(4, 8, 12), seed: int = 0, tn: bool = True,
               tn_time: float = 3.0, n_device: int | None = None, n_searches: int = 3) -> dict:
    from . import layered as L
    from .device import bfs_order
    rates = exp36_rates()
    out = {"rates_exp36": rates, "rows": []}
    nd = n_device or chip.n_device
    for tag, reg in sizes_regions:
        E = chip.edges_in(reg)
        order = bfs_order(chip.graph, reg)
        for d in depths:
            cz = L.cz_layers_for(reg, E, chip.colour, d)
            bw = L.haar_brickwork(reg, cz, d, seed, nd)
            ops = bw.forward_ops()
            n = len(reg)
            svc = sv_cost(n, ops)
            row = {"size": tag, "n": n, "depth": d, "n_cz": bw.n_cz(), "sv_memory_bytes": 16.0 * 2.0 ** n,
                   "log10_sv_cost": math.log10(svc), "sv_time_s": svc / rates["sv_rate_cmacs_per_s"],
                   "mps_exact_log2chi_bound": mps_bound_log2(order, ops)}
            if tn:
                try:
                    r = tn_amplitude(ops, reg, max_time=tn_time, seed=seed, n_searches=n_searches)
                    row.update({"tn_W": r["W"], "tn_log10_cost": r["log10_cost"], "tn_search_s": r["t_search_s"],
                                "tn_searches": r["searches"],
                                "tn_amp_time_s_est": rates["tn_amp_overhead_s"] + 10 ** r["log10_cost"] / rates["tn_rate_cmacs_per_s"]})
                except Exception as e:  # never lose the run to the cost estimate
                    row["tn_error"] = repr(e)[:160]
            out["rows"].append(row)
    return out
