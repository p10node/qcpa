"""Grover second-preimage search with the in-place oracle O = P^-1 . Z_target . P on the qcore IR."""
from __future__ import annotations
import math
import numpy as np
from qcore import Circuit
from .hash import gate_list


def apply_gates(c: Circuit, gates, reverse: bool = False) -> None:
    seq = reversed(gates) if reverse else gates
    for g, q in seq:
        c.add(g, *q)


def mcz(c: Circuit, controls: list[int], ancillas: list[int]) -> None:
    """Multi-controlled Z via a CCX ladder into ancillas (needs len(controls)-2 ancillas), uncomputed."""
    k = len(controls)
    if k == 1:
        c.z(controls[0]); return
    if k == 2:
        c.cz(controls[0], controls[1]); return
    assert len(ancillas) >= k - 2
    c.ccx(controls[0], controls[1], ancillas[0])
    for i in range(2, k - 1):
        c.ccx(controls[i], ancillas[i - 2], ancillas[i - 1])
    c.cz(ancillas[k - 3], controls[k - 1])
    for i in range(k - 2, 1, -1):
        c.ccx(controls[i], ancillas[i - 2], ancillas[i - 1])
    c.ccx(controls[0], controls[1], ancillas[0])


def oracle(c: Circuit, gates, w: int, t: int, target: int, ancillas: list[int]) -> None:
    """Phase -1 on every x with trunc_t(P(x)) == target: compute P in place, mark, uncompute."""
    apply_gates(c, gates)
    out = list(range(t))
    for i in out:
        if not (target >> i) & 1:
            c.x(i)
    mcz(c, out, ancillas)
    for i in out:
        if not (target >> i) & 1:
            c.x(i)
    apply_gates(c, gates, reverse=True)


def diffusion(c: Circuit, w: int, ancillas: list[int]) -> None:
    qs = list(range(w))
    for q in qs:
        c.h(q); c.x(q)
    mcz(c, qs, ancillas)
    for q in qs:
        c.x(q); c.h(q)


def n_ancillas(w: int, t: int) -> int:
    return max(w, t) - 2


def grover_circuit(w: int, t: int, rounds: int, target: int, k: int, seed: int = 0) -> Circuit:
    gates = gate_list(w, rounds, seed)
    na = n_ancillas(w, t)
    c = Circuit(w + na)
    anc = list(range(w, w + na))
    for q in range(w):
        c.h(q)
    for _ in range(k):
        oracle(c, gates, w, t, target, anc)
        diffusion(c, w, anc)
    return c


def iteration_circuit(w: int, t: int, rounds: int, target: int, seed: int = 0) -> Circuit:
    """One Grover iteration alone (oracle + diffusion) for resource counting."""
    gates = gate_list(w, rounds, seed)
    na = n_ancillas(w, t)
    c = Circuit(w + na)
    anc = list(range(w, w + na))
    oracle(c, gates, w, t, target, anc)
    diffusion(c, w, anc)
    return c


def theta(N: int, M: int) -> float:
    return math.asin(math.sqrt(M / N))


def k_opt(N: int, M: int) -> int:
    return max(0, int(round(math.pi / (4 * theta(N, M)) - 0.5)))


def theory_success(N: int, M: int, k: int) -> float:
    return math.sin((2 * k + 1) * theta(N, M)) ** 2


def success_probability(backend, circuit: Circuit, w: int, solutions: np.ndarray) -> float:
    """Exact probability mass on the solution inputs (marginal over ancillas, which are |0>)."""
    p = backend.probabilities(circuit)
    n = circuit.n_qubits
    idx = np.arange(len(p))
    # qcore big-endian: qubit q is bit (n-1-q) of the statevector index; our word bit i <-> qubit i
    word = np.zeros(len(p), dtype=np.int64)
    for q in range(w):
        word |= ((idx >> (n - 1 - q)) & 1) << q
    mask = np.isin(word, solutions)
    return float(p[mask].sum())
