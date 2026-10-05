"""Exact amplitude loading: probs[i] -> sum_i sqrt(probs[i]) |i> on `qubits` (qubit[0] = MSB,
matching qcore's big-endian statevector convention, backend.py).

Grover-Rudolph / uniformly-controlled-RY construction: for level j = 0..m-1 and each of the 2^j
bit prefixes seen so far, apply one multi-controlled RY (via ir_ops.mcry) on qubit j with angle
theta = 2*arcsin(sqrt(p1/(p0+p1))), where p0, p1 are the total probability mass of the prefix
followed by bit 0 / bit 1 respectively. This is the standard recursive binary-tree state
preparation (Grover & Rudolph, quant-ph/0208112); for m <= 5 it uses 2^m - 1 controlled rotations.
"""
from __future__ import annotations

import numpy as np

from qcore import Circuit

from .ir_ops import mcry


def load_distribution(circuit: Circuit, probs, qubits: list[int], ancillas: list[int]) -> None:
    probs = np.asarray(probs, dtype=float)
    m = len(qubits)
    if probs.shape != (2 ** m,):
        raise ValueError(f"probs must have shape (2**{m},), got {probs.shape}")
    tensor = probs.reshape([2] * m)

    def visit(level: int, prefix: tuple[int, ...]) -> None:
        if level == m:
            return
        sub = tensor
        for b in prefix:
            sub = sub[b]
        p0 = float(sub[0].sum())
        p1 = float(sub[1].sum())
        total = p0 + p1
        theta = 2.0 * np.arcsin(np.sqrt(p1 / total)) if total > 0 else 0.0
        controls = [qubits[k] for k in range(level)]
        flips = [qubits[k] for k in range(level) if prefix[k] == 0]
        for q in flips:
            circuit.x(q)
        mcry(circuit, controls, qubits[level], theta, ancillas)
        for q in flips:
            circuit.x(q)
        visit(level + 1, prefix + (0,))
        visit(level + 1, prefix + (1,))

    visit(0, ())
