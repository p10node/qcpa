"""A toy sponge-like hash built only from self-inverse reversible gates (CNOT, Toffoli, X), so that the
same gate list defines (a) a bit-exact classical function and (b) an in-place quantum permutation whose
inverse is the reversed gate list.

State: w bits, bit i <-> qubit i. One round =
  1. linear diffusion   x ^= x << a   for a in SHIFTS   (bit i ^= bit i-a, i descending: invertible)
  2. Toffoli mixing     bit i ^= bit (i+1) & bit (i+2)   for i = 0..w-1 sequentially (mod w)
  3. round constant     x ^= c_r                            (X gates)
Output: the t least-significant bits of the final state (truncation = compression).
"""
from __future__ import annotations
import numpy as np

SHIFTS = (1, 3)


def round_constants(w: int, rounds: int, seed: int = 0) -> list[int]:
    rng = np.random.default_rng(seed)
    return [int(rng.integers(0, 1 << w)) for _ in range(rounds)]


def gate_list(w: int, rounds: int, seed: int = 0) -> list[tuple[str, tuple[int, ...]]]:
    """Ordered list of (gate, qubits). Every gate is self-inverse."""
    gates: list[tuple[str, tuple[int, ...]]] = []
    consts = round_constants(w, rounds, seed)
    for r in range(rounds):
        for a in SHIFTS:
            for i in range(w - 1, a - 1, -1):
                gates.append(("cx", (i - a, i)))
        for i in range(w):
            gates.append(("ccx", ((i + 1) % w, (i + 2) % w, i)))
        for i in range(w):
            if (consts[r] >> i) & 1:
                gates.append(("x", (i,)))
    return gates


def apply_classical(x: int, gates, w: int) -> int:
    """Bit-exact classical evaluation of the same gate list on an integer state."""
    b = [(x >> i) & 1 for i in range(w)]
    for g, q in gates:
        if g == "x":
            b[q[0]] ^= 1
        elif g == "cx":
            b[q[1]] ^= b[q[0]]
        elif g == "ccx":
            b[q[2]] ^= b[q[0]] & b[q[1]]
        else:
            raise ValueError(g)
    return sum(bit << i for i, bit in enumerate(b))


def permutation_table(w: int, rounds: int, seed: int = 0) -> np.ndarray:
    """Vectorised evaluation of the full permutation P on all 2^w inputs (bit arrays)."""
    gates = gate_list(w, rounds, seed)
    N = 1 << w
    idx = np.arange(N, dtype=np.int64)
    B = ((idx[:, None] >> np.arange(w)[None, :]) & 1).astype(np.uint8)   # (N, w), column i = bit i
    for g, q in gates:
        if g == "x":
            B[:, q[0]] ^= 1
        elif g == "cx":
            B[:, q[1]] ^= B[:, q[0]]
        else:
            B[:, q[2]] ^= B[:, q[0]] & B[:, q[1]]
    return (B.astype(np.int64) << np.arange(w)[None, :]).sum(axis=1)


def truncated_hash_table(w: int, t: int, rounds: int, seed: int = 0) -> np.ndarray:
    return permutation_table(w, rounds, seed) & ((1 << t) - 1)


def preimages(table: np.ndarray, target: int) -> np.ndarray:
    return np.flatnonzero(table == target)
