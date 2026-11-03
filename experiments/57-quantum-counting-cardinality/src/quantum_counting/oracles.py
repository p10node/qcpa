"""Predicates over the row index of an N = 2^n row table, with matching phase oracles in qcore IR.

Three predicate families (all mark a set S of rows, |S| = M):

* ``range``  -- ``row < c`` (a range predicate on the row id / an indexed column). M = c.
  Phase oracle: an integer comparator decomposed into popcount(c) mutually exclusive prefix
  patterns, each a multi-controlled Z.  O(n * popcount(c)) Toffolis.
* ``hash``   -- ``F(row) < c`` where F is a 3-round Feistel permutation of the n index bits with a
  Toffoli (AND) round function and a key. F is a bijection, so M = c exactly, but the marked rows are
  scattered pseudo-randomly over the table ("hash-like" predicate). Oracle: F (in place, Toffolis
  and CNOTs on the index qubits, no ancilla), the comparator above, F^-1.
* ``lookup`` -- an arbitrary planted set S given as data (a lookup table). Oracle: one n-qubit
  multi-controlled Z per marked row, i.e. Theta(M * n) Toffolis -- the data-loading cost.

Qubit convention: index qubit 0 is the most significant bit of the row id, so the big-endian
statevector index of |row> is the row id itself (qcore convention).

Every oracle takes an optional ``control`` qubit; only the central multi-controlled Z of each
pattern needs the control (compute/uncompute layers cancel when the control is |0>).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from qcore import Circuit

from .ir_ops import mcz, mcz_toffolis


# ----------------------------------------------------------------------------- bit helpers
def to_bits(idx: np.ndarray, n: int) -> np.ndarray:
    """(len, n) uint8 array, column q = bit q of the row id, q = 0 the MSB."""
    idx = np.asarray(idx, dtype=np.int64)
    shifts = np.arange(n - 1, -1, -1, dtype=np.int64)
    return ((idx[:, None] >> shifts[None, :]) & 1).astype(np.uint8)


def from_bits(bits: np.ndarray) -> np.ndarray:
    n = bits.shape[1]
    w = (1 << np.arange(n - 1, -1, -1, dtype=np.int64))
    return (bits.astype(np.int64) * w[None, :]).sum(axis=1)


def comparator_patterns(c: int, n: int) -> list[tuple[int, list[int]]]:
    """Mutually exclusive prefix patterns whose union is {v : v < c}, v an n-bit integer.
    Pattern for every bit j (0 = MSB) where c has a 1: v agrees with c on bits 0..j-1 and v_j = 0.
    Returned as (j, [required bit values for positions 0..j])."""
    if not 0 <= c <= 2 ** n:
        raise ValueError("threshold out of range")
    if c == 2 ** n:
        return [(-1, [])]                 # every row: a global phase (-1), see apply_comparator
    cb = [(c >> (n - 1 - q)) & 1 for q in range(n)]
    pats = []
    for j in range(n):
        if cb[j] == 1:
            pats.append((j, cb[:j] + [0]))
    return pats


def apply_pattern_phase(c: Circuit, qubits: Sequence[int], values: Sequence[int],
                        scratch: Sequence[int], control: int | None) -> None:
    """Phase -1 on the basis states whose ``qubits`` equal ``values`` (and control = 1)."""
    zeros = [q for q, v in zip(qubits, values) if v == 0]
    for q in zeros:
        c.x(q)
    mcz(c, list(qubits) + ([control] if control is not None else []), scratch)
    for q in zeros:
        c.x(q)


def apply_comparator(c: Circuit, index: Sequence[int], thr: int, scratch: Sequence[int],
                     control: int | None = None) -> None:
    n = len(index)
    for j, vals in comparator_patterns(thr, n):
        if j < 0:                        # all rows marked: -I, observable only when controlled
            if control is not None:
                c.z(control)
            continue
        apply_pattern_phase(c, list(index[: j + 1]), vals, scratch, control)


# ----------------------------------------------------------------------------- Feistel hash
@dataclass(frozen=True)
class FeistelRound:
    targets: tuple[int, ...]                       # bit positions updated in this round
    and_pairs: tuple[tuple[int, int], ...]         # per target: two control bits (other half)
    xor_bits: tuple[int, ...]                      # per target: one more control bit (other half)
    key: tuple[int, ...]                           # per target: 0/1 key bit


def make_feistel(n: int, rounds: int, rng: np.random.Generator) -> tuple[FeistelRound, ...]:
    """Random keyed Feistel network on n bits: halves L = bits [0, n//2), R = [n//2, n);
    round r updates L from R (r even) or R from L (r odd): b_a ^= (b_x AND b_y) XOR b_z XOR key_a.
    Each round is a bijection because targets and controls are disjoint."""
    L = list(range(n // 2))
    R = list(range(n // 2, n))
    out = []
    for r in range(rounds):
        tgt, src = (L, R) if r % 2 == 0 else (R, L)
        pairs, xors, keys = [], [], []
        for _ in tgt:
            if len(src) >= 2:
                x, y = rng.choice(src, size=2, replace=False)
            else:
                x = y = src[0]
            pairs.append((int(x), int(y)))
            xors.append(int(rng.choice(src)))
            keys.append(int(rng.integers(0, 2)))
        out.append(FeistelRound(tuple(tgt), tuple(pairs), tuple(xors), tuple(keys)))
    return tuple(out)


def feistel_eval(idx: np.ndarray, n: int, net: Sequence[FeistelRound]) -> np.ndarray:
    bits = to_bits(idx, n)
    for rd in net:
        for a, (x, y), z, k in zip(rd.targets, rd.and_pairs, rd.xor_bits, rd.key):
            andv = bits[:, x] & bits[:, y] if x != y else bits[:, x]
            bits[:, a] ^= andv ^ bits[:, z] ^ k
    return from_bits(bits)


def apply_feistel(c: Circuit, index: Sequence[int], net: Sequence[FeistelRound], inverse: bool = False) -> None:
    ops = []
    for rd in net:
        for a, (x, y), z, k in zip(rd.targets, rd.and_pairs, rd.xor_bits, rd.key):
            ops.append((a, x, y, z, k))
    if inverse:
        ops = ops[::-1]                  # every gate is self-inverse
    for a, x, y, z, k in ops:
        if x != y:
            c.ccx(index[x], index[y], index[a])
        else:
            c.cx(index[x], index[a])
        c.cx(index[z], index[a])
        if k:
            c.x(index[a])


# ----------------------------------------------------------------------------- predicate
@dataclass
class Predicate:
    kind: str                     # "range" | "hash" | "lookup"
    n: int
    threshold: int | None = None  # range / hash: c
    net: tuple = ()               # hash: Feistel network
    rows: np.ndarray | None = None  # lookup: sorted marked rows
    meta: dict = field(default_factory=dict)

    @property
    def N(self) -> int:
        return 2 ** self.n

    def evaluate(self, idx) -> np.ndarray:
        """Classical predicate evaluation (vectorised): bool array."""
        idx = np.asarray(idx, dtype=np.int64)
        if self.kind == "range":
            return idx < self.threshold
        if self.kind == "hash":
            return feistel_eval(idx, self.n, self.net) < self.threshold
        if self.kind == "lookup":
            return np.isin(idx, self.rows)
        raise ValueError(self.kind)

    def marked_rows(self) -> np.ndarray:
        all_rows = np.arange(self.N)
        return all_rows[self.evaluate(all_rows)]

    @property
    def M(self) -> int:
        if self.kind in ("range", "hash"):
            return int(self.threshold)
        return int(len(self.rows))

    # ------------------------------------------------------------ quantum oracle
    def apply_oracle(self, c: Circuit, index: Sequence[int], scratch: Sequence[int],
                     control: int | None = None) -> None:
        """Phase oracle O|x> = (-1)^{f(x)} |x> (controlled on ``control`` if given)."""
        index = list(index)
        if self.kind == "range":
            apply_comparator(c, index, self.threshold, scratch, control)
        elif self.kind == "hash":
            apply_feistel(c, index, self.net)
            apply_comparator(c, index, self.threshold, scratch, control)
            apply_feistel(c, index, self.net, inverse=True)
        elif self.kind == "lookup":
            cur = np.zeros(self.n, dtype=np.uint8)       # X mask currently applied (X gates cancel between rows)
            for r in self.rows:
                want = 1 - to_bits(np.array([r]), self.n)[0]     # X where the row bit is 0
                for q in np.nonzero(cur ^ want)[0]:
                    c.x(index[int(q)])
                cur = want
                mcz(c, index + ([control] if control is not None else []), scratch)
            for q in np.nonzero(cur)[0]:
                c.x(index[int(q)])
        else:
            raise ValueError(self.kind)

    def oracle_toffolis_closed_form(self, controlled: bool = False) -> int:
        """Closed-form Toffoli count of the oracle (checked against the built circuit in tests)."""
        extra = 1 if controlled else 0
        if self.kind in ("range", "hash"):
            tof = sum(mcz_toffolis(j + 1 + extra) for j, _ in comparator_patterns(self.threshold, self.n) if j >= 0)
            if self.kind == "hash":
                tof += 2 * sum(1 for rd in self.net for (x, y) in rd.and_pairs if x != y)
            return tof
        return self.M * mcz_toffolis(self.n + extra)


def make_predicate(kind: str, n: int, M: int, rng: np.random.Generator, feistel_rounds: int = 3) -> Predicate:
    N = 2 ** n
    if not 0 <= M <= N:
        raise ValueError("M out of range")
    if kind == "range":
        return Predicate("range", n, threshold=M)
    if kind == "hash":
        return Predicate("hash", n, threshold=M, net=make_feistel(n, feistel_rounds, rng))
    if kind == "lookup":
        rows = np.sort(rng.choice(N, size=M, replace=False))
        return Predicate("lookup", n, rows=rows)
    raise ValueError(kind)
