"""Assembles the A operator (state prep + comparator [+ payoff]) and the Grover operator
Q = A S_0 A^dagger S_chi on top of the qcore IR, plus a qubit layout helper.

Qubit layout (single flat register, index_qubits[0] = MSB, matches qcore's big-endian convention):
    [0 .. m-1]        index register (loss bin)
    [m]               tail/comparator ancilla ("objective" for the P(L>=l) estimation)
    [m+1]             payoff ancilla (only used for the CVaR estimation; identity otherwise)
    [m+2 .. n-1]      shared work ancillas for the mcx/mcry/mcz ladders (all return to |0>)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qcore import Circuit

from .ir_ops import inverse, mcry, zero_reflection
from .state_prep import load_distribution
from .comparator import apply_comparator


@dataclass(frozen=True)
class Layout:
    m: int
    index: list[int]
    tail: int
    payoff: int
    work: list[int]

    @property
    def n_qubits(self) -> int:
        return self.m + 2 + len(self.work)


def make_layout(m: int) -> Layout:
    # worst case ancilla need: zero_reflection's mcz for the *payoff* Grover operator reflects
    # about |0> on {index, tail, payoff} = m+2 qubits, needing (m+2)-1 = m+1 ancillas.
    n_work = max(m + 1, 1)
    index = list(range(m))
    tail = m
    payoff = m + 1
    work = list(range(m + 2, m + 2 + n_work))
    return Layout(m, index, tail, payoff, work)


def build_tail_operator(probs, threshold: int, layout: Layout) -> Circuit:
    """A_tail: loads probs onto the index register and flips `layout.tail` iff index >= threshold.
    A_tail|0> = sqrt(1-a)|bad>|0> + sqrt(a)|good>|1>  with a = P(index >= threshold)."""
    A = Circuit(layout.n_qubits, name="A_tail")
    load_distribution(A, probs, layout.index, layout.work)
    apply_comparator(A, layout.index, layout.tail, threshold, layout.work)
    return A


def payoff_angle(i: int, threshold: int, top: int, c: float) -> float:
    """Woerner & Egger (arXiv:1806.06893) linear small-angle payoff: for i in the tail,
    f(i) = (i-threshold)/(top-threshold) in [0,1]; rotate by 2*theta(i) with
    theta(i) = c*(f(i)-1/2) + pi/4, so sin^2(theta(i)) ~= 1/2 + c*(f(i)-1/2) to O(c^3)."""
    f = (i - threshold) / (top - threshold) if top > threshold else 0.0
    return c * (f - 0.5) + np.pi / 4


def build_payoff_operator(probs, threshold: int, layout: Layout, c: float) -> Circuit:
    """A_payoff = A_tail extended with a payoff rotation on `layout.payoff`, applied only for
    i >= threshold (angle 0, i.e. identity, below threshold, so the payoff ancilla can only be 1
    inside the tail -- no need to gate on the tail ancilla too)."""
    A = build_tail_operator(probs, threshold, layout)
    m, top = layout.m, 2 ** layout.m - 1
    for i in range(threshold, top + 1):
        bits = format(i, f"0{m}b")
        flips = [layout.index[k] for k in range(m) if bits[k] == "0"]
        theta = payoff_angle(i, threshold, top, c)
        for q in flips:
            A.x(q)
        mcry(A, layout.index, layout.payoff, 2.0 * theta, layout.work)
        for q in flips:
            A.x(q)
    A.name = "A_payoff"
    return A


def grover_operator(A: Circuit, objective: int, layout: Layout, reflect_qubits: list[int] | None = None) -> Circuit:
    """Q = A S_0 A^dagger S_chi, S_chi = Z(objective).

    S_0 reflects about |0> on `reflect_qubits`: every qubit A leaves non-trivially populated
    (any other qubit, e.g. shared work ancillas, is guaranteed back to |0> after A and can be
    ignored -- see ir_ops.zero_reflection). Defaults to {index, objective} (correct when A is
    A_tail, whose only populated register besides work ancillas is index+tail). For A_payoff,
    pass reflect_qubits=index+[tail, payoff] explicitly since both ancillas are populated then.
    """
    if reflect_qubits is None:
        reflect_qubits = layout.index + [objective]
    Adag = inverse(A)
    Q = Circuit(layout.n_qubits, name="Q")
    Q.z(objective)
    Q.compose(Adag)
    zero_reflection(Q, reflect_qubits, layout.work)
    Q.compose(A)
    return Q


def apply_power(circuit: Circuit, op: Circuit, k: int) -> None:
    for _ in range(k):
        circuit.compose(op)
