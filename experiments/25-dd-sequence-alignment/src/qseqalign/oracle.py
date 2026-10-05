"""Grover oracles for barcode-at-offset search on the qcore IR.

Registers (qubit indices):
  O  offset register, n_o qubits, qubit i holds bit i of the offset (LSB = qubit 0 of O)
  D  data register, 2*n_r qubits: base j occupies qubits (2j, 2j+1) as (low bit, high bit)
  F  match flags, n_q qubits (oracle B only)
  A  ancillas for multi-controlled gates
Oracle A ("classical-data"): only O exists; the matching offsets are known classically and marked by
  X-conjugated multi-controlled Z on their bit patterns — a lookup table compiled into the circuit.
Oracle B ("quantum-data"): the read is loaded into D; a barrel shifter of controlled SWAPs (Fredkin)
  driven by O aligns read[s:] to positions 0..n_q-1; a comparator writes flag_j = [D_j == Q_j]; a
  threshold gate phases the exact-match pattern (or the n_q+1 patterns with <= 1 mismatch); then the
  comparator and shifter are uncomputed. Every gate is self-inverse, so uncomputation = reversal.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from qcore import Circuit
from .dna import CODE


@dataclass
class Layout:
    n_o: int; n_r: int; n_q: int; style: str
    O: list[int]; D: list[int]; F: list[int]; A: list[int]

    @property
    def n_qubits(self) -> int:
        return self.n_o + len(self.D) + len(self.F) + len(self.A)


def layout(n_o: int, n_r: int, n_q: int, style: str) -> Layout:
    O = list(range(n_o))
    if style == "A":
        na = max(n_o - 2, 0)
        return Layout(n_o, n_r, n_q, style, O, [], [], list(range(n_o, n_o + na)))
    D = list(range(n_o, n_o + 2 * n_r)); F = list(range(n_o + 2 * n_r, n_o + 2 * n_r + n_q))
    na = max(max(n_q, n_o) - 2, 0)
    A = list(range(n_o + 2 * n_r + n_q, n_o + 2 * n_r + n_q + na))
    return Layout(n_o, n_r, n_q, style, O, D, F, A)


def mcz(c: Circuit, controls: list[int], anc: list[int]) -> None:
    k = len(controls)
    if k == 1: c.z(controls[0]); return
    if k == 2: c.cz(controls[0], controls[1]); return
    c.ccx(controls[0], controls[1], anc[0])
    for i in range(2, k - 1):
        c.ccx(controls[i], anc[i - 2], anc[i - 1])
    c.cz(anc[k - 3], controls[k - 1])
    for i in range(k - 2, 1, -1):
        c.ccx(controls[i], anc[i - 2], anc[i - 1])
    c.ccx(controls[0], controls[1], anc[0])


def phase_pattern(c: Circuit, qubits: list[int], pattern: list[int], anc: list[int]) -> None:
    """Phase -1 on the basis state where qubits[i] == pattern[i]."""
    for q, b in zip(qubits, pattern):
        if not b: c.x(q)
    mcz(c, qubits, anc)
    for q, b in zip(qubits, pattern):
        if not b: c.x(q)


# ---------------------------------------------------------------- oracle A
def oracle_a(c: Circuit, lay: Layout, matches: list[int]) -> None:
    for s in matches:
        phase_pattern(c, lay.O, [(s >> i) & 1 for i in range(lay.n_o)], lay.A)


# ---------------------------------------------------------------- oracle B
def load_read(c: Circuit, lay: Layout, read: str) -> None:
    for j, b in enumerate(read):
        code = CODE[b]
        if code & 1: c.x(lay.D[2 * j])
        if code & 2: c.x(lay.D[2 * j + 1])


def _cycle_swaps(L: int, t: int) -> list[tuple[int, int]]:
    """Transpositions (i, j) whose product is the cyclic shift x[i] <- x[(i + t) mod L]."""
    t %= L
    if t == 0: return []
    g = math.gcd(L, t); swaps = []
    for start in range(g):
        cyc = [(start + m * t) % L for m in range(L // g)]
        for m in range(1, len(cyc)):              # ascending order along the cycle = left shift by t
            swaps.append((cyc[m - 1], cyc[m]))
    return swaps


def barrel_shift(c: Circuit, lay: Layout, reverse: bool = False) -> list:
    """Controlled cyclic left-shift of the base register by the offset value: for offset bit b,
    a controlled shift by 2**b positions (each position swap = 2 Fredkin gates)."""
    gates = []
    for b in range(lay.n_o):
        for (i, j) in _cycle_swaps(lay.n_r, 1 << b):
            gates.append(("cswap", (lay.O[b], lay.D[2 * i], lay.D[2 * j])))
            gates.append(("cswap", (lay.O[b], lay.D[2 * i + 1], lay.D[2 * j + 1])))
    for g, q in (reversed(gates) if reverse else gates):
        c.add(g, *q)
    return gates


def comparator(c: Circuit, lay: Layout, barcode: str) -> None:
    for j, b in enumerate(barcode):
        code = CODE[b]; lo, hi = lay.D[2 * j], lay.D[2 * j + 1]
        if not (code & 1): c.x(lo)
        if not (code & 2): c.x(hi)
        c.ccx(lo, hi, lay.F[j])
        if not (code & 1): c.x(lo)
        if not (code & 2): c.x(hi)


def threshold(c: Circuit, lay: Layout, max_mismatch: int) -> None:
    n_q = lay.n_q
    patterns = [[1] * n_q]
    if max_mismatch >= 1:
        for j in range(n_q):
            p = [1] * n_q; p[j] = 0; patterns.append(p)
    for p in patterns:                                   # disjoint patterns -> phases add up correctly
        phase_pattern(c, lay.F, p, lay.A)


def oracle_b(c: Circuit, lay: Layout, barcode: str, max_mismatch: int) -> None:
    barrel_shift(c, lay)
    comparator(c, lay, barcode)
    threshold(c, lay, max_mismatch)
    comparator(c, lay, barcode)          # self-inverse
    barrel_shift(c, lay, reverse=True)


def diffusion(c: Circuit, lay: Layout) -> None:
    for q in lay.O: c.h(q); c.x(q)
    mcz(c, lay.O, lay.A)
    for q in lay.O: c.x(q); c.h(q)


def grover_circuit(inst: dict, style: str, k: int, max_mismatch: int = 0, matches: list[int] | None = None) -> tuple[Circuit, Layout]:
    lay = layout(inst["n_o"], inst["n_r"], inst["n_q"], style)
    c = Circuit(lay.n_qubits)
    if style == "B":
        load_read(c, lay, inst["read"])
    for q in lay.O: c.h(q)
    for _ in range(k):
        if style == "A":
            oracle_a(c, lay, matches)
        else:
            oracle_b(c, lay, inst["barcode"], max_mismatch)
        diffusion(c, lay)
    return c, lay


def iteration_counts(inst: dict, style: str, max_mismatch: int, matches: list[int]) -> dict:
    lay = layout(inst["n_o"], inst["n_r"], inst["n_q"], style)
    c = Circuit(lay.n_qubits)
    if style == "A": oracle_a(c, lay, matches)
    else: oracle_b(c, lay, inst["barcode"], max_mismatch)
    diffusion(c, lay)
    ops = c.count_ops()
    return {"qubits": lay.n_qubits, "gates": len(c), "cswap": ops.get("cswap", 0), "ccx": ops.get("ccx", 0), "cz": ops.get("cz", 0),
            "x": ops.get("x", 0), "depth": c.depth, "t_count": 7 * (ops.get("cswap", 0) + ops.get("ccx", 0))}


def offset_from_bitstring(bits: str, lay: Layout) -> int:
    return sum(int(bits[q]) << i for i, q in enumerate(lay.O))
