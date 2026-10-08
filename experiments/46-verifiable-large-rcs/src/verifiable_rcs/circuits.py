"""Random circuits for random-circuit sampling (RCS) -- VERBATIM COPY of experiment 36's generator
(`experiments/36-random-circuit-sampling-xeb/src/rcs_xeb/circuits.py`, same repository, Apache-2.0), kept unchanged
so that `make_spec("1d", 20, d, s)` here builds bit-for-bit the circuits experiment 36 ran on ibm_fez (job
db1a71jid5ic73eqs8og) and the heavy-hex generator in `layered.py` follows the same conventions (Haar-SU(2) u3 layer
per cycle, ZYZ Euler angles, final single-qubit layer, numpy Generator seeded with a list). Only this header differs.

Original module docstring:
Random circuits for random-circuit sampling (RCS).

Cycle = one layer of Haar-random SU(2) single-qubit gates on every qubit, then one layer of CZ
gates on a fixed coupling pattern. A circuit of depth d has d cycles followed by a final
single-qubit layer (a CZ layer right before measurement is diagonal and would not change the
output distribution), then measurement of all qubits.

Single-qubit gates: u3(theta, phi, lam) = Rz(phi) Ry(theta) Rz(lam) (up to phase) with
phi, lam ~ U[0, 2pi) and theta = arccos(1 - 2u), u ~ U[0, 1): the ZYZ-Euler parametrisation of
the Haar measure on SU(2). One IR gate per qubit per layer, so the density backend applies one
depolarising channel per single-qubit gate.

Two-qubit patterns (CZ, as in Boixo et al. Nat. Phys. 14, 595 (2018)):
* 1-D chain (open boundary): brickwork, even bonds (0-1, 2-3, ...) then odd bonds (1-2, 3-4, ...).
* 2-D grid rows x cols, qubit index q = c * rows + r (column-major, so an MPS along the index
  runs column by column and a vertical cut between columns crosses `rows` bonds). Four staggered
  patterns cycled A, B, C, D: A horizontal bonds with (r + c) even, B horizontal (r + c) odd,
  C vertical (r + c) even, D vertical (r + c) odd (each pattern is a matching).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from qcore import Circuit

CHAIN_SIZES = [8, 12, 16, 20, 24]
GRID_SHAPES = {8: (2, 4), 12: (3, 4), 16: (4, 4), 20: (4, 5), 24: (4, 6), 10: (2, 5), 6: (2, 3), 32: (4, 8), 40: (4, 10)}


def chain_patterns(n: int) -> list[list[tuple[int, int]]]:
    even = [(i, i + 1) for i in range(0, n - 1, 2)]
    odd = [(i, i + 1) for i in range(1, n - 1, 2)]
    return [even, odd]


def grid_q(r: int, c: int, rows: int) -> int:
    return c * rows + r


def grid_patterns(rows: int, cols: int) -> list[list[tuple[int, int]]]:
    A, B, C, D = [], [], [], []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                (A if (r + c) % 2 == 0 else B).append((grid_q(r, c, rows), grid_q(r, c + 1, rows)))
            if r + 1 < rows:
                (C if (r + c) % 2 == 0 else D).append((grid_q(r, c, rows), grid_q(r + 1, c, rows)))
    return [A, B, C, D]


def haar_su2_angles(rng: np.random.Generator, size) -> np.ndarray:
    """(..., 3) array of (theta, phi, lam) for u3, Haar-distributed on SU(2)."""
    u = rng.random(size)
    theta = np.arccos(1.0 - 2.0 * u)
    phi = rng.uniform(0, 2 * np.pi, size)
    lam = rng.uniform(0, 2 * np.pi, size)
    return np.stack([theta, phi, lam], axis=-1)


@dataclass
class RCSpec:
    """A seeded random circuit: topology, per-cycle CZ layers and all single-qubit angles."""
    topology: str                 # "1d" | "2d"
    n: int
    depth: int
    seed: int
    shape: tuple[int, int] | None
    cz_layers: list[list[tuple[int, int]]]
    angles: np.ndarray            # (depth + 1, n, 3)
    halves: tuple[list[int], list[int]] = field(default_factory=lambda: ([], []))

    @property
    def cut_edges(self) -> set[tuple[int, int]]:
        A = set(self.halves[0])
        return {e for layer in self.cz_layers for e in layer if (e[0] in A) != (e[1] in A)}

    @property
    def n_cut_cz(self) -> int:
        """Number of CZ gates crossing the half cut (each can raise the Schmidt rank across it by <= 2x)."""
        cut = self.cut_edges
        return sum(1 for layer in self.cz_layers for e in layer if e in cut)

    def mps_exact_bond_bound(self) -> int:
        """Upper bound on the bond dimension an exact MPS (sites in qubit-index order) needs at the end of the circuit:
        max over bonds b of min(2^(# CZ with one qubit < b <= other), 2^min(b, n - b)). Each CZ has operator Schmidt
        rank 2 across any cut it straddles."""
        best = 1
        for b in range(1, self.n):
            cross = sum(1 for layer in self.cz_layers for (a, c) in layer if min(a, c) < b <= max(a, c))
            best = max(best, min(2 ** cross, 2 ** min(b, self.n - b)))
        return int(best)

    def circuit(self, drop_last_cz: int = 0, qubits: list[int] | None = None, measure: bool = True) -> Circuit:
        """Build the IR circuit.

        drop_last_cz: delete the last k CZ layers (all single-qubit gates kept) — the depth-truncated spoofer.
        qubits: restrict to this subset (relabelled 0..len-1 in the given order); CZs leaving it are dropped
                — the patch spoofer.
        """
        sub = list(range(self.n)) if qubits is None else list(qubits)
        pos = {q: i for i, q in enumerate(sub)}
        c = Circuit(len(sub), name=f"rcs_{self.topology}_n{self.n}_d{self.depth}_s{self.seed}")
        keep_cz = self.depth - drop_last_cz
        for cyc in range(self.depth):
            for q in sub:
                c.u3(*self.angles[cyc, q], pos[q])
            if cyc < keep_cz:
                for a, b in self.cz_layers[cyc]:
                    if a in pos and b in pos:
                        c.cz(pos[a], pos[b])
        for q in sub:
            c.u3(*self.angles[self.depth, q], pos[q])
        if measure:
            c.measure_all()
        return c

    def gate_counts(self) -> tuple[int, int]:
        """(# single-qubit gates, # CZ gates) of the full circuit."""
        return self.n * (self.depth + 1), sum(len(l) for l in self.cz_layers)


def make_spec(topology: str, n: int, depth: int, seed: int) -> RCSpec:
    rng = np.random.default_rng([seed, n, depth, 0 if topology == "1d" else 1])
    if topology == "1d":
        pats, shape = chain_patterns(n), None
        halves = (list(range(n // 2)), list(range(n // 2, n)))
    elif topology == "2d":
        shape = GRID_SHAPES[n]
        rows, cols = shape
        pats = grid_patterns(rows, cols)
        m = rows * (cols // 2)
        halves = (list(range(m)), list(range(m, n)))
    else:
        raise ValueError(topology)
    cz_layers = [pats[k % len(pats)] for k in range(depth)]
    angles = haar_su2_angles(rng, (depth + 1, n))
    return RCSpec(topology, n, depth, seed, shape, cz_layers, angles, halves)
