"""Gate/qubit/T-count resource accounting + formula-only extrapolation to a 200-variable instance.

T-count convention: Clifford+T compilation of a Toffoli (ccx) costs 7 T gates (Amy/Maslov/Mosca
2013); h, x, cx are Clifford (0 T). No other non-Clifford gate is used by this oracle/diffusion.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from qcore import Circuit

from .cnf import CNF
from .oracle import qubit_budget, build_grover_circuit, apply_oracle, apply_diffusion


def gate_report(circuit: Circuit) -> dict:
    ops = circuit.count_ops()
    return {
        "count_ops": ops,
        "n_gates": len(circuit),
        "n_two_qubit_gates": circuit.n_two_qubit_gates,
        "depth": circuit.depth,
        "n_ccx": ops.get("ccx", 0),
        "t_count": 7 * ops.get("ccx", 0),
    }


def iteration_circuit(cnf: CNF):
    """A circuit holding exactly one Grover iteration (oracle + diffusion), no state prep."""
    layout = qubit_budget(cnf)
    c = Circuit(layout.total_qubits, name="grover_iteration")
    apply_oracle(c, cnf, layout)
    apply_diffusion(c, layout)
    return c, layout


def per_iteration_gate_report(cnf: CNF) -> dict:
    """Gate counts, two-qubit count and depth for exactly one Grover iteration."""
    c, layout = iteration_circuit(cnf)
    rep = gate_report(c)
    return {
        "count_ops_per_iteration": rep["count_ops"],
        "n_gates_per_iteration": rep["n_gates"],
        "n_two_qubit_gates_per_iteration": rep["n_two_qubit_gates"],
        "depth_per_iteration": rep["depth"],
        "n_ccx_per_iteration": rep["n_ccx"],
        "t_count_per_iteration": rep["t_count"],
        "total_qubits": layout.total_qubits,
        "n_vars": layout.n_vars,
        "n_clauses": cnf.n_clauses,
        "n_clause_flag_qubits": layout.n_acc + (1 if cnf.n_clauses else 0),
        "n_ladder_ancillas": len(layout.clause_scratch),
        "n_ancilla_total": layout.pool_size + 1,
    }


@dataclass
class Extrapolation200:
    assumptions: dict
    n_vars: int
    n_packages: int
    n_clauses: int
    total_qubits: int
    ccx_per_iteration: int
    t_count_per_iteration: int
    M_assumed: int
    k_opt: float
    total_t_count: float


def extrapolate_200_vars(avg_versions: float = 3.0, deps_per_package: float = 2.0,
                          avg_clause_len: float = 4.0, M_assumed: int = 1,
                          target_n_vars: int = 200) -> Extrapolation200:
    """Formula-only projection (no circuit is built): assume `avg_versions` versions/package
    (so exactly-one costs V + C(V,2) clauses/package), `deps_per_package` extra dependency/
    conflict clauses of length `avg_clause_len` per package, and a single satisfying assignment
    (M=1, the hardest realistic case: a fully-pinned dependency resolution). Ancilla-efficient
    oracle (this experiment's construction): qubits ~= n_vars + n_clauses + O(1); ccx per clause
    ladder ~= max(avg_clause_len-2, 0), doubled by the fold+recompute-uncompute pattern, plus
    ~1 fold ccx per clause (also ~doubled)."""
    V = avg_versions
    n_packages = max(1, round(target_n_vars / V))
    n_vars = round(n_packages * V)
    exactly_one_per_pkg = V + V * (V - 1) / 2
    n_clauses = round(n_packages * exactly_one_per_pkg + n_packages * deps_per_package)
    ladder_ccx_per_clause = max(avg_clause_len - 2, 0)
    fold_ccx_per_clause = 1
    ccx_per_clause = 2 * (ladder_ccx_per_clause + fold_ccx_per_clause)  # x2: forward + recompute-on-uncompute
    ccx_per_iteration = round(n_clauses * ccx_per_clause)
    t_count_per_iteration = 7 * ccx_per_iteration
    total_qubits = n_vars + n_clauses + 2  # + temp + output (pool dominated by n_clauses)
    theta = math.asin(math.sqrt(min(1.0, M_assumed / 2 ** n_vars)))
    k_opt = (math.pi / (4 * theta)) - 0.5 if theta > 0 else 0.0
    total_t_count = k_opt * t_count_per_iteration
    return Extrapolation200(
        assumptions={"avg_versions": V, "deps_per_package": deps_per_package,
                     "avg_clause_len": avg_clause_len, "M_assumed": M_assumed},
        n_vars=n_vars, n_packages=n_packages, n_clauses=n_clauses, total_qubits=total_qubits,
        ccx_per_iteration=ccx_per_iteration, t_count_per_iteration=t_count_per_iteration,
        M_assumed=M_assumed, k_opt=k_opt, total_t_count=total_t_count,
    )
