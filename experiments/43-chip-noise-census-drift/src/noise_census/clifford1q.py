"""The 24 single-qubit Cliffords, a uniform sampler and exact inverses, for simultaneous randomized benchmarking.

Every Clifford is stored as its shortest word over {h, s} (found by breadth-first search) and as a 2×2 unitary with the
global phase fixed, so composition and inversion are table look-ups: ``MUL[a, b]`` is the index of "apply a, then b"
(U_b · U_a) and ``INV[a]`` the inverse of a. An RB sequence of length m is m uniform Cliffords followed by the one that
inverts their product, so its ideal outcome is |0⟩. The tables are checked against Stim tableaux in the tests."""
from __future__ import annotations

import numpy as np

_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_S = np.array([[1, 0], [0, 1j]], dtype=complex)
_GATES = {"h": _H, "s": _S}
STIM_NAME = {"h": "H", "s": "S"}


def _canon(u: np.ndarray) -> np.ndarray:
    flat = u.ravel()
    k = int(np.flatnonzero(np.abs(flat) > 1e-9)[0])
    return u * (abs(flat[k]) / flat[k])


def _key(u: np.ndarray) -> tuple:
    c = _canon(u)
    return tuple(np.round(np.concatenate([c.real.ravel(), c.imag.ravel()]), 6))


def _enumerate() -> tuple[list[tuple[str, ...]], list[np.ndarray]]:
    words: list[tuple[str, ...]] = [()]
    mats = [np.eye(2, dtype=complex)]
    seen = {_key(mats[0]): 0}
    frontier = [0]
    while frontier:
        nxt = []
        for i in frontier:
            for g in ("h", "s"):
                u = _GATES[g] @ mats[i]                # append gate g after word i
                k = _key(u)
                if k not in seen:
                    seen[k] = len(words)
                    words.append(words[i] + (g,))
                    mats.append(_canon(u))
                    nxt.append(seen[k])
        frontier = nxt
    return words, mats


WORDS, MATS = _enumerate()
N_CLIFFORD = len(WORDS)
_INDEX = {_key(u): i for i, u in enumerate(MATS)}
MUL = np.array([[_INDEX[_key(MATS[b] @ MATS[a])] for b in range(N_CLIFFORD)] for a in range(N_CLIFFORD)], dtype=np.int64)
INV = np.array([_INDEX[_key(MATS[a].conj().T)] for a in range(N_CLIFFORD)], dtype=np.int64)
assert N_CLIFFORD == 24


def compose(seq) -> int:
    """Index of the Clifford 'apply seq[0], then seq[1], …'."""
    acc = 0
    for c in seq:
        acc = int(MUL[acc, int(c)])
    return acc


def rb_sequence(rng: np.random.Generator, m: int) -> list[int]:
    """m uniform random Cliffords + the inverting Clifford (length m + 1); the product is the identity."""
    seq = [int(c) for c in rng.integers(N_CLIFFORD, size=m)]
    return seq + [int(INV[compose(seq)])]


def random_cliffords(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.integers(N_CLIFFORD, size=n)


def apply_word(qc, idx: int, qubit: int) -> None:
    """Append Clifford idx to a qiskit circuit on `qubit` (h/s word; the transpiler turns it into rz/sx)."""
    for g in WORDS[int(idx)]:
        getattr(qc, g)(qubit)


def apply_inverse_word(qc, idx: int, qubit: int) -> None:
    apply_word(qc, int(INV[int(idx)]), qubit)


def stim_ops(idx: int) -> list[str]:
    return [STIM_NAME[g] for g in WORDS[int(idx)]]
