"""Active (real-time) correction for the repetition code and its exact software twin.

Single-round decoder. For a syndrome s ∈ {0,1}^{d−1} (s_i = e_i ⊕ e_{i+1}) the two data-error patterns consistent
with s are the prefix XOR e = (0, s_0, s_0⊕s_1, …) and its complement; the lookup table (LUT) returns the lighter one
(weights w and d − w differ for odd d, so there is no tie). That is exactly what MWPM returns on the one-round
code-capacity matching graph (tested against PyMatching and brute force).

Device circuit. After each round's MR, the data qubits the LUT names are flipped with if_test on that round's
register: `tree` = a binary decision tree of nested if_test/else on single syndrome bits (depth d − 1, 2^{d−1} − 1
blocks in the program, d − 1 evaluated per shot), `flat` = one if_test((register, value)) per non-zero syndrome value.

Software twin. With Pauli noise the active circuit equals the passive one up to a known Pauli frame F (data X flips):
the active ancilla reads s_r = s'_r ⊕ H F_{r−1}, it applies C_r = LUT(s_r), F_r = F_{r−1} ⊕ C_r, and the active final
data read m = m' ⊕ F_R, where primes are the passive circuit's records. `emulate_active` runs that map on passive
records (what the device's real-time loop would have done), `undo_active` inverts it on active records (so MWPM
can decode them on the passive circuit's DEM). Both are exact for Pauli noise; on the device the difference
between the active circuit and the emulation on its passive twin is the cost of feed-forward (latency idle,
conditional-gate error).
"""
from __future__ import annotations

import numpy as np


def parity_check(d: int) -> np.ndarray:
    H = np.zeros((d - 1, d), dtype=np.uint8)
    for i in range(d - 1):
        H[i, i] = H[i, i + 1] = 1
    return H


def min_weight_correction(S: np.ndarray, d: int) -> np.ndarray:
    """Min-weight data correction for syndromes S (… × (d−1)) → (… × d), vectorised."""
    S = np.asarray(S, dtype=np.uint8)
    lead = S.shape[:-1]
    e = np.zeros(lead + (d,), dtype=np.uint8)
    e[..., 1:] = np.bitwise_xor.accumulate(S, axis=-1)
    flip = e.sum(-1) * 2 > d
    e[flip] ^= 1
    return e


def lut(d: int) -> np.ndarray:
    """(2^{d−1}, d) table: row v = correction for the syndrome with bit i = (v >> i) & 1 (qiskit register value)."""
    v = np.arange(2 ** (d - 1))
    S = ((v[:, None] >> np.arange(d - 1)) & 1).astype(np.uint8)
    return min_weight_correction(S, d)


def syndrome_value(S: np.ndarray) -> np.ndarray:
    return (np.asarray(S, dtype=np.int64) << np.arange(S.shape[-1])).sum(-1)


# ----------------------------------------------------------------------------------------------- device circuit
def make_feedforward(d: int, data_qubits: list[int], style: str = "tree"):
    """Return the converter hook that appends the LUT correction after a round register (see module doc)."""
    table = lut(d)

    def flat(qc, reg, _targets):
        for v in range(1, 2 ** (d - 1)):
            qs = [data_qubits[j] for j in np.flatnonzero(table[v])]
            with qc.if_test((reg, v)):
                for q in qs:
                    qc.x(q)

    def has(j: int, prefix: int) -> bool:          # any correction among syndromes whose low j bits are `prefix`
        return any(table[prefix | (rest << j)].any() for rest in range(2 ** (d - 1 - j)))

    def tree(qc, reg, _targets):
        def node(i: int, prefix: int):
            if i == d - 1:
                for j in np.flatnonzero(table[prefix]):
                    qc.x(data_qubits[j])
                return
            one = prefix | (1 << i)
            h1, h0 = has(i + 1, one), has(i + 1, prefix)
            if h1 and h0:
                with qc.if_test((reg[i], 1)) as else_:
                    node(i + 1, one)
                with else_:
                    node(i + 1, prefix)
            elif h1:
                with qc.if_test((reg[i], 1)):
                    node(i + 1, one)
            elif h0:
                with qc.if_test((reg[i], 0)):
                    node(i + 1, prefix)
        node(0, 0)

    if style not in ("tree", "flat"):
        raise ValueError(style)
    return tree if style == "tree" else flat


# ----------------------------------------------------------------------------------------------- software twin
def split_records(rec: np.ndarray, d: int, rounds: int) -> tuple[np.ndarray, np.ndarray]:
    """Measurement record (shots × (rounds (d−1) + d)) → syndromes (shots × rounds × (d−1)), final data (shots × d)."""
    a = d - 1
    S = rec[:, :rounds * a].reshape(-1, rounds, a)
    return S, rec[:, rounds * a:]


def join_records(S: np.ndarray, M: np.ndarray) -> np.ndarray:
    return np.hstack([S.reshape(S.shape[0], -1), M]).astype(np.uint8)


def emulate_active(rec_passive: np.ndarray, d: int, rounds: int) -> tuple[np.ndarray, np.ndarray]:
    """Passive records → the records the active circuit would have produced under the same errors, and the frame
    history (shots × rounds × d corrections applied)."""
    S, M = split_records(rec_passive.astype(np.uint8), d, rounds)
    H = parity_check(d)
    F = np.zeros((S.shape[0], d), dtype=np.uint8)
    Sa = np.empty_like(S)
    C = np.empty((S.shape[0], rounds, d), dtype=np.uint8)
    for r in range(rounds):
        Sa[:, r] = S[:, r] ^ ((F @ H.T) & 1).astype(np.uint8)
        C[:, r] = min_weight_correction(Sa[:, r], d)
        F ^= C[:, r]
    return join_records(Sa, M ^ F), C


def undo_active(rec_active: np.ndarray, d: int, rounds: int) -> np.ndarray:
    """Active records → the passive-equivalent records (inverse of emulate_active)."""
    S, M = split_records(rec_active.astype(np.uint8), d, rounds)
    H = parity_check(d)
    F = np.zeros((S.shape[0], d), dtype=np.uint8)
    Sp = np.empty_like(S)
    for r in range(rounds):
        Sp[:, r] = S[:, r] ^ ((F @ H.T) & 1).astype(np.uint8)
        F ^= min_weight_correction(S[:, r], d)
    return join_records(Sp, M ^ F)


def majority_fail(final_data: np.ndarray, state: int) -> np.ndarray:
    d = final_data.shape[1]
    return ((final_data ^ state).sum(1) * 2) > d
