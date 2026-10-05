"""Instances: unweighted MaxCut on random 3-regular graphs (GW warm start, eps = 0.1) and 3x3 assignment one-hot QUBOs
(greedy warm start, c = 0.9 / 0.1)."""
from __future__ import annotations
import time
import zlib
import numpy as np
from qcore import Hamiltonian

from .graphs import regular_graphs
from .classical import exact_maxcut, gw_warm_start, greedy_local_search, cut_value, warm_vector
from .assignment import (random_costs, build_qubo, feasible_mask, exact_assignment, greedy_assignment, perm_to_x, audit)
from .noise_eval import Problem


def stable_hash(name: str) -> int:
    """Process-independent 32-bit hash (Python's hash() is salted per process)."""
    return zlib.crc32(name.encode())


def maxcut_problems(n_values, per_n: int, seed: int) -> list[Problem]:
    out = []
    for name, g in regular_graphs(n_values, per_n, seed=seed):
        n = g.number_of_nodes(); h = stable_hash(name)
        H = Hamiltonian.maxcut(g)
        t = time.perf_counter(); E = H.diagonal(); emin, emax = exact_maxcut(H); t_exact = time.perf_counter() - t
        maxcut = -emin
        t = time.perf_counter()
        warm, x_gw, gw_cut = gw_warm_start(g, seed=int(np.random.default_rng([seed, h]).integers(2 ** 31)), eps=0.1)
        t_gw = time.perf_counter() - t
        t = time.perf_counter(); greedy = greedy_local_search(g, seed=seed); t_greedy = time.perf_counter() - t
        opt = E <= emin + 1e-9
        info = {"edges": g.number_of_edges(), "edge_list": [list(map(int, e)) for e in g.edges], "maxcut": maxcut,
                "gw_cut": gw_cut, "gw_ratio": gw_cut / maxcut, "gw_optimal": bool(abs(gw_cut - maxcut) < 1e-9),
                "gw_bits": "".join(map(str, x_gw)), "greedy_ratio": greedy / maxcut,
                "warm_rounded_ratio": cut_value(g, (warm > 0.5).astype(int)) / maxcut, "n_optimal_bitstrings": int(opt.sum()),
                "time_exact_s": t_exact, "time_gw_s": t_gw, "time_greedy_s": t_greedy}
        out.append(Problem(name, f"maxcut_n{n}", "maxcut", n, H, H, E, opt, None, warm, info))
    return out


def assignment_problems(n_inst: int, seed: int, m: int = 3) -> list[Problem]:
    out = []
    for k in range(n_inst):
        name = f"assign{m}x{m}_{k}"
        rng = np.random.default_rng([seed, stable_hash(name)])
        cost = random_costs(rng, m)
        qubo, lam = build_qubo(cost)
        H = qubo.to_hamiltonian(); E = H.diagonal()
        # cost-layer copy scaled so that max |coefficient| = 1 (only rescales gamma; the linear-ramp init stays sensible)
        scale = max(abs(t.coef) for t in H.terms if t.support)
        H_circ = H * (1.0 / scale)
        opt = E <= E.min() + 1e-9
        feas = feasible_mask(m)
        opt_cost, opt_perms = exact_assignment(cost)
        g_cost, g_perm = greedy_assignment(cost)
        warm = warm_vector(perm_to_x(g_perm, m), eps=0.1)
        info = {"cost": cost.tolist(), "lam": lam, "h_scale": float(scale), "optimal_cost": opt_cost,
                "optimal_perms": [list(p) for p in opt_perms], "greedy_cost": g_cost, "greedy_perm": list(g_perm),
                "greedy_optimal": bool(abs(g_cost - opt_cost) < 1e-9), "greedy_cost_ratio": opt_cost / g_cost,
                "audit": audit(qubo, cost), "n_optimal_bitstrings": int(opt.sum()), "n_feasible": int(feas.sum())}
        out.append(Problem(name, f"assign_{m}x{m}", "assignment", m * m, H, H_circ, E, opt, feas, warm, info))
    return out
