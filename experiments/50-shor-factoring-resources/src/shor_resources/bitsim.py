"""Bit-sliced simulator for permutation circuits (x, cx, ccx, cswap, swap) and gate counting.

A circuit made only of these gates maps every computational basis state to one basis state with
amplitude exactly 1, so running the gate list on all basis inputs of interest *is* an exact simulation
of its unitary on that subspace. State = boolean bit planes, one row per qubit, one column per input.
"""
from __future__ import annotations

import numpy as np

from .arithmetic import Gate


def run_bits(gates: list[Gate], planes: np.ndarray) -> np.ndarray:
    """Bit-sliced simulation: planes[q, i] = value of qubit q in input i (bool, shape (n_qubits, batch))."""
    P = np.array(planes, dtype=bool, copy=True)
    for g in gates:
        name = g[0]
        if name == "x":
            np.logical_not(P[g[1]], out=P[g[1]])
        elif name == "cx":
            P[g[2]] ^= P[g[1]]
        elif name == "ccx":
            P[g[3]] ^= P[g[1]] & P[g[2]]
        elif name == "cswap":
            d = (P[g[2]] ^ P[g[3]]) & P[g[1]]
            P[g[2]] ^= d
            P[g[3]] ^= d
        elif name == "swap":
            P[[g[1], g[2]]] = P[[g[2], g[1]]]
        else:
            raise ValueError(f"not a permutation gate: {name}")
    return P


def pack(n_qubits: int, values: dict) -> np.ndarray:
    """Bit planes from {register (tuple of qubits) or single qubit: integer values (int64 arrays)}."""
    arrs = {k: np.asarray(v, dtype=np.int64) for k, v in values.items()}
    B = int(np.broadcast_shapes(*(a.shape for a in arrs.values()))[0])
    P = np.zeros((n_qubits, B), dtype=bool)
    for reg, v in arrs.items():
        qs = (reg,) if isinstance(reg, int) else reg
        v = np.broadcast_to(v, (B,))
        for i, q in enumerate(qs):
            P[q] = (v >> i) & 1
    return P


def unpack(P: np.ndarray, reg) -> np.ndarray:
    """Integer value of a register (<= 62 qubits) in every input."""
    qs = (reg,) if isinstance(reg, int) else reg
    out = np.zeros(P.shape[1], dtype=np.int64)
    for i, q in enumerate(qs):
        out |= P[q].astype(np.int64) << i
    return out


def big_endian_index(P: np.ndarray) -> np.ndarray:
    """qcore statevector index of each output basis state (qubit 0 = most significant bit)."""
    nq = P.shape[0]
    out = np.zeros(P.shape[1], dtype=np.int64)
    for q in range(nq):
        out |= P[q].astype(np.int64) << (nq - 1 - q)
    return out


# --------------------------------------------------------------------------- counting
TOFFOLI_GATES = ("ccx", "cswap")


def count_gates(gates: list, n_qubits: int, with_depth: bool = True) -> dict:
    """Gate counts; depth matches qcore Circuit.depth; toffoli_depth counts only CCX/CSWAP layers."""
    ops: dict[str, int] = {}
    for g in gates:
        ops[g[0]] = ops.get(g[0], 0) + 1
    ccx, cswap = ops.get("ccx", 0), ops.get("cswap", 0)
    out = {"gates": len(gates), "ccx": ccx, "cswap": cswap, "toffoli": ccx + cswap,
           "cx": ops.get("cx", 0), "x": ops.get("x", 0), "swap": ops.get("swap", 0),
           "multi_qubit": sum(v for k, v in ops.items() if k in ("cx", "ccx", "cswap", "swap", "cp", "cz")),
           # CNOT-equivalent two-qubit count: CCX = 6 CX (standard 7-T decomposition), CSWAP = CX.CCX.CX = 8 CX
           "cx_equivalent": ops.get("cx", 0) + 6 * ccx + 8 * cswap + 3 * ops.get("swap", 0) + 2 * ops.get("cp", 0),
           "t_count_7": 7 * (ccx + cswap), "t_count_4": 4 * (ccx + cswap), "qubits": n_qubits}
    if with_depth:
        layer = [0] * n_qubits
        tlayer = [0] * n_qubits
        for g in gates:
            qs = [q for q in g[1:] if isinstance(q, int)]
            d = max(layer[q] for q in qs) + 1
            td = max(tlayer[q] for q in qs) + (1 if g[0] in TOFFOLI_GATES else 0)
            for q in qs:
                layer[q] = d
                tlayer[q] = td
        out["depth"] = max(layer)
        out["toffoli_depth"] = max(tlayer)
    return out
