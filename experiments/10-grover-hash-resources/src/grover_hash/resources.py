"""Gate / T-count accounting and the extrapolation to cryptographic sizes."""
from __future__ import annotations
import math
from qcore import Circuit

T_PER_CCX = 7          # standard Toffoli decomposition (Amy et al. 2013); 4 with a measurement-assisted variant
T_PER_CCZ = 7


def count(c: Circuit) -> dict:
    ops = c.count_ops()
    ccx = ops.get("ccx", 0)
    return {"gates": len(c), "qubits": c.n_qubits, "ccx": ccx, "cx": ops.get("cx", 0), "cz": ops.get("cz", 0),
            "x": ops.get("x", 0), "h": ops.get("h", 0), "z": ops.get("z", 0), "two_qubit": c.n_two_qubit_gates,
            "depth": c.depth, "t_count": T_PER_CCX * ccx}


def per_iteration_model(w: int, t: int, rounds: int, shifts: int = 2) -> dict:
    """Closed-form counts for one Grover iteration from the construction (checked against count())."""
    hash_cx = rounds * sum(w - a for a in (1, 3)[:shifts])
    hash_ccx = rounds * w
    mcz_ccx = lambda k: 2 * (k - 2) if k >= 3 else 0
    ccx = 2 * hash_ccx + mcz_ccx(t) + mcz_ccx(w)
    return {"cx": 2 * hash_cx, "ccx": ccx, "t_count": T_PER_CCX * ccx, "qubits": w + max(w, t) - 2}


def extrapolate(w: int, t: int, rounds: int, logical_t_rates=(1e6, 1e9), M: int = 1) -> dict:
    """Grover second-preimage on a w-bit-state sponge with t-bit output: k = pi/4 * sqrt(2^t / M) iterations."""
    m = per_iteration_model(w, t, rounds)
    k = math.pi / 4 * math.sqrt(2 ** t / M)
    total_t = m["t_count"] * k
    out = {"w": w, "t": t, "rounds": rounds, "qubits": m["qubits"], "t_per_iteration": m["t_count"],
           "iterations": k, "log2_iterations": math.log2(k), "total_t": total_t, "log2_total_t": math.log2(total_t)}
    for rate in logical_t_rates:
        out[f"years_at_{rate:.0e}_T_per_s"] = total_t / rate / (365.25 * 86400)
    # NIST MAXDEPTH argument: with a depth cap D per attack, Grover needs (k * d_iter / D)^2 parallel instances (Zalka 1999)
    d_iter = m["t_count"]  # T-depth lower bound proxy: assume T gates are sequential in the worst case
    for D in (2 ** 40, 2 ** 64, 2 ** 96):
        seq_depth = k * d_iter
        instances = max(1.0, (seq_depth / D) ** 2)
        out[f"log2_instances_maxdepth_2^{int(math.log2(D))}"] = math.log2(instances)
        out[f"log2_gate_cost_maxdepth_2^{int(math.log2(D))}"] = math.log2(instances * min(seq_depth, D) * m["t_count"] / d_iter)
    return out
