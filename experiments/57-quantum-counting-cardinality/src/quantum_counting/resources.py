"""Gate accounting for the oracles, the Grover operator and the counting circuits.

Built circuits are counted exactly with ``ir_ops.gate_report``; for circuits too large to build
(QPE with t > 8, Grover powers k > 64) the cost is the exact linear combination
(2^t - 1) x cost(controlled-G) + cost(QFT^-1) + 2 layers of H, which is checked against an explicit
build at t = 8 in run.py.
"""
from __future__ import annotations

import math

from qcore import Circuit

from .grover import grover_operator_circuit, qpe_counting_circuit, qpe_layout
from .ir_ops import gate_report, inverse_qft
from .oracles import Predicate


def oracle_report(pred: Predicate, controlled: bool = False) -> dict:
    n = pred.n
    s = max(n - 2, 0) if controlled else max(n - 3, 0)
    nq = n + s + (1 if controlled else 0)
    c = Circuit(nq)
    pred.apply_oracle(c, list(range(n)), list(range(n, n + s)), control=(nq - 1) if controlled else None)
    rep = gate_report(c)
    rep.pop("count_ops")
    return rep


def grover_report(pred: Predicate, controlled: bool = False) -> dict:
    rep = gate_report(grover_operator_circuit(pred, controlled))
    rep.pop("count_ops")
    return rep


def qft_report(t: int) -> dict:
    c = Circuit(t)
    inverse_qft(c, list(range(t)))
    rep = gate_report(c)
    rep.pop("count_ops")
    return rep


_ADD = ("n_gates", "n_ccx", "n_2q_native", "cx_equiv", "t_count")


def qpe_report_formula(pred: Predicate, t: int, cg: dict | None = None) -> dict:
    """Totals for the counting circuit with t counting qubits (no build). Depth is the serial bound
    (controlled-G blocks share the index register, so they cannot overlap)."""
    cg = cg or grover_report(pred, controlled=True)
    qf = qft_report(t)
    nq = qpe_layout(pred.n, t).n_qubits
    reps = 2 ** t - 1
    out = {k: reps * cg[k] + qf[k] for k in _ADD}
    out["n_gates"] += t + pred.n                         # initial Hadamards
    out["n_qubits"] = nq
    out["depth_upper"] = reps * cg["depth"] + qf["depth"] + 1
    out["queries"] = reps
    return out


def qpe_report_built(pred: Predicate, t: int) -> dict:
    c, _ = qpe_counting_circuit(pred, t)
    rep = gate_report(c)
    rep.pop("count_ops")
    return rep


def log2_binom(N: int, M: int) -> float:
    """Information content of an arbitrary M-subset of N rows: log2 C(N, M) bits -- a lower bound on
    the description length of any oracle that marks an arbitrary planted set."""
    return (math.lgamma(N + 1) - math.lgamma(M + 1) - math.lgamma(N - M + 1)) / math.log(2)
