"""Integer comparator: flips an objective ancilla iff the m-bit index register (qubits[0] = MSB)
encodes an integer >= `threshold`.

Documented choice (contract allows either a ripple-carry adder or, for small m, a direct
multi-controlled construction over bit-pattern prefixes -- we use the latter, exact for m <= 5):
for an m-bit index, i >= t decomposes into m+1 *mutually exclusive* events on the bits of i:
  - for each position j where t's bit is 0: bits above j match t's bits exactly, and bit j of i is 1
    (i.e. i and t agree on the prefix and i is strictly greater at the first differing, 0, bit of t)
  - i == t exactly.
Exactly one of these fires for any given i >= t, and none fire for i < t, so each event can be
wired as its own multi-controlled X onto the objective qubit (via ir_ops.mcx) without needing to
compute an OR: the events cannot overlap so no double-flip occurs.
"""
from __future__ import annotations

from qcore import Circuit

from .ir_ops import mcx


def apply_comparator(circuit: Circuit, index_qubits: list[int], objective: int, threshold: int, ancillas: list[int]) -> None:
    m = len(index_qubits)
    n_bins = 2 ** m
    if threshold <= 0:
        circuit.x(objective)  # P(i >= threshold) = 1 for every i
        return
    if threshold >= n_bins:
        return  # P(i >= threshold) = 0 for every i: no-op

    t_bits = format(threshold, f"0{m}b")  # t_bits[0] = MSB, matches index_qubits[0] = MSB

    def with_flips(flip_qubits, body):
        for q in flip_qubits:
            circuit.x(q)
        body()
        for q in flip_qubits:
            circuit.x(q)

    for j in range(m):
        if t_bits[j] != "0":
            continue
        controls = index_qubits[: j + 1]
        flips = [index_qubits[k] for k in range(j) if t_bits[k] == "0"]
        with_flips(flips, lambda controls=controls: mcx(circuit, controls, objective, ancillas))

    flips_eq = [index_qubits[k] for k in range(m) if t_bits[k] == "0"]
    with_flips(flips_eq, lambda: mcx(circuit, index_qubits, objective, ancillas))
