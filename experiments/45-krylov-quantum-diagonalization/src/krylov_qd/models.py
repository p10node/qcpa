"""Spin Hamiltonians on a graph (open chain or a device sub-graph), with matrix elements between computational-basis
configurations.

Configuration encoding (shared by every module): a configuration is a numpy uint64 `x = int(s, 2)` of the qubit-ordered
bitstring s (s[q] = qubit q), i.e. qubit q is bit (n - 1 - q) — the same index as qcore's big-endian statevectors, so
`psi[x]` is the amplitude of configuration x.

Models (Pauli normalisation, J = 1):
  XXZ   H = J Σ_<ij> (X_i X_j + Y_i Y_j + Δ Z_i Z_j)      U(1): Hamming weight conserved → sector filter
  TFIM  H = −J Σ_<ij> Z_i Z_j − h Σ_i X_i                  Z2: P = Π X_i, not diagonal in the Z basis → the subspace is
                                                           built from flip-symmetric states (|x⟩ + |x̄⟩)/√2, i.e. every
                                                           configuration is replaced by its representative min(x, x̄)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

U64 = np.uint64


@dataclass(frozen=True)
class SpinModel:
    kind: str                                   # "xxz" | "tfim"
    n: int
    edges: tuple[tuple[int, int], ...]
    J: float = 1.0
    delta: float = 1.0                          # XXZ anisotropy
    h: float = 1.0                              # TFIM field
    n_up: int | None = None                     # XXZ sector (Hamming weight); default n // 2
    graph: str = "chain"

    def __post_init__(self):
        if self.kind not in ("xxz", "tfim"):
            raise ValueError(self.kind)
        if not 2 <= self.n <= 63:
            raise ValueError("n must be in 2..63 (uint64 configurations)")
        if self.kind == "xxz" and self.n_up is None:
            object.__setattr__(self, "n_up", self.n // 2)

    # ------------------------------------------------------------------ bookkeeping
    @property
    def label(self) -> str:
        if self.kind == "xxz":
            return f"xxz_D{self.delta:g}_{self.graph}{self.n}"
        return f"tfim_h{self.h:g}_{self.graph}{self.n}"

    @property
    def z2(self) -> bool:
        return self.kind == "tfim"

    @property
    def full(self) -> np.uint64:
        return U64((1 << self.n) - 1)

    def mask(self, q: int) -> np.uint64:
        return U64(1 << (self.n - 1 - q))

    def bits(self, x: np.ndarray) -> np.ndarray:
        """(M, n) uint8 bits, column q = qubit q."""
        x = np.asarray(x, dtype=U64)
        sh = np.array([self.n - 1 - q for q in range(self.n)], dtype=U64)
        return ((x[:, None] >> sh[None, :]) & U64(1)).astype(np.uint8)

    def from_bits(self, b: np.ndarray) -> np.ndarray:
        b = np.asarray(b, dtype=U64)
        w = np.array([1 << (self.n - 1 - q) for q in range(self.n)], dtype=U64)
        return (b * w[None, :]).sum(axis=1, dtype=U64)

    def from_strings(self, strings) -> np.ndarray:
        return np.array([int(s, 2) for s in strings], dtype=U64)

    def to_string(self, x) -> str:
        return format(int(x), f"0{self.n}b")

    # ------------------------------------------------------------------ symmetry
    def sector_ok(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=U64)
        if self.kind == "xxz":
            return np.bitwise_count(x) == self.n_up
        return np.ones(x.shape, dtype=bool)

    def canon(self, x: np.ndarray) -> np.ndarray:
        """Representative of the symmetry orbit: min(x, x̄) for TFIM (Z2 flip), x itself for XXZ."""
        x = np.asarray(x, dtype=U64)
        return np.minimum(x, x ^ self.full) if self.z2 else x

    def prepare(self, x: np.ndarray) -> np.ndarray:
        """Symmetry filter + canonicalisation of raw samples (order kept, duplicates kept)."""
        x = np.asarray(x, dtype=U64)
        return self.canon(x[self.sector_ok(x)])

    # ------------------------------------------------------------------ matrix elements
    def _zz(self, x: np.ndarray, i: int, j: int) -> np.ndarray:
        a = (x >> U64(self.n - 1 - i)) ^ (x >> U64(self.n - 1 - j))
        return 1.0 - 2.0 * (a & U64(1)).astype(np.float64)

    def diagonal(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=U64)
        d = np.zeros(x.shape, dtype=np.float64)
        c = self.J * self.delta if self.kind == "xxz" else -self.J
        for i, j in self.edges:
            d += c * self._zz(x, i, j)
        return d

    def offdiag(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """targets (M, m) uint64 and coefficients (M, m): H|x⟩ = diag|x⟩ + Σ_k coeff[k] |target[k]⟩ (coeff 0 = absent)."""
        x = np.asarray(x, dtype=U64)
        if self.kind == "xxz":
            T = np.empty((x.size, len(self.edges)), dtype=U64)
            C = np.empty((x.size, len(self.edges)), dtype=np.float64)
            for k, (i, j) in enumerate(self.edges):
                T[:, k] = x ^ (self.mask(i) | self.mask(j))
                C[:, k] = np.where(self._zz(x, i, j) < 0, 2.0 * self.J, 0.0)   # XX + YY flips antiparallel pairs
            return T, C
        T = x[:, None] ^ np.array([self.mask(q) for q in range(self.n)], dtype=U64)[None, :]
        return T, np.full(T.shape, -self.h)

    def pauli_terms(self) -> list[tuple[float, str]]:
        """(coefficient, qcore-ordered Pauli string) — for dense checks and the Estimator path."""
        def s(ops):
            return "".join(ops.get(q, "I") for q in range(self.n))
        out = []
        if self.kind == "xxz":
            for i, j in self.edges:
                out += [(self.J, s({i: "X", j: "X"})), (self.J, s({i: "Y", j: "Y"})), (self.J * self.delta, s({i: "Z", j: "Z"}))]
        else:
            out += [(-self.J, s({i: "Z", j: "Z"})) for i, j in self.edges]
            out += [(-self.h, s({q: "X"})) for q in range(self.n)]
        return out

    def norm_bound(self) -> float:
        """Σ|coefficients| (an upper bound on ||H||)."""
        return float(sum(abs(c) for c, _ in self.pauli_terms()))


def bipartition(n: int, edges) -> list[int]:
    """2-colouring by BFS from qubit 0 (q % 2 on a chain); raises if the graph is not bipartite."""
    adj: dict[int, list[int]] = {q: [] for q in range(n)}
    for i, j in edges:
        adj[i].append(j); adj[j].append(i)
    col = [-1] * n
    for s in range(n):
        if col[s] >= 0:
            continue
        col[s] = 0
        stack = [s]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if col[v] < 0:
                    col[v] = 1 - col[u]; stack.append(v)
                elif col[v] == col[u]:
                    raise ValueError("graph is not bipartite")
    return col


def neel_config(model: "SpinModel") -> int:
    """Néel configuration: bit 1 on the second colour class of the bipartition (|0101…⟩ on a chain)."""
    col = bipartition(model.n, model.edges)
    return int("".join(str(c) for c in col), 2)


def chain_edges(n: int) -> tuple[tuple[int, int], ...]:
    return tuple((i, i + 1) for i in range(n - 1))


def xxz_chain(n: int, delta: float = 1.0, J: float = 1.0) -> SpinModel:
    return SpinModel("xxz", n, chain_edges(n), J=J, delta=delta)


def tfim_chain(n: int, h: float = 1.0, J: float = 1.0) -> SpinModel:
    return SpinModel("tfim", n, chain_edges(n), J=J, h=h)


def edge_colouring(n: int, edges) -> list[list[tuple[int, int]]]:
    """Greedy proper edge colouring (a chain gets 2 colours: even / odd bonds; heavy-hex gets 3)."""
    cols: list[list[tuple[int, int]]] = []
    used: list[set[int]] = []
    for e in sorted(edges, key=lambda e: (min(e), max(e))):
        for c, u in enumerate(used):
            if e[0] not in u and e[1] not in u:
                cols[c].append(e); u.update(e)
                break
        else:
            cols.append([e]); used.append(set(e))
    return cols


# ---------------------------------------------------------------------- families (Hamiltonian × initial state)
@dataclass(frozen=True)
class Family:
    key: str
    kind: str
    param: float           # Δ for XXZ, h for TFIM
    psi0: str              # "neel" | "zero" | "plus"
    dt: tuple[tuple[int, float], ...]   # (n, dt) pairs; Trotter = Krylov step per chain length (README §5.1)

    def dt_for(self, n: int) -> float:
        return min(self.dt, key=lambda p: (abs(p[0] - n), p[0]))[1]

    def model(self, n: int, edges=None, graph: str = "chain") -> SpinModel:
        e = tuple(tuple(map(int, x)) for x in edges) if edges is not None else chain_edges(n)
        if self.kind == "xxz":
            n_up = sum(bipartition(n, e))            # sector of the Néel state (n // 2 on a chain)
            return SpinModel("xxz", n, e, delta=self.param, graph=graph, n_up=n_up)
        return SpinModel("tfim", n, e, h=self.param, graph=graph)


# dt per (family, n): run.py's sweep (README §5.1, seed 0) — the dt with the lowest noiseless SKQD energy at equal shot
# budget (4 000 shots × 5 circuits) among the dt whose n = 12 Trotter infidelity at j = D, scaled by n / 12, is ≤ 0.1
# (so the circuit still approximates U(t) rather than scrambling). run.py recomputes it and flags any mismatch in
# results.json["metrics"]["dt_sweep"]; the hardware script always uses these values.
FAMILIES: dict[str, Family] = {f.key: f for f in [
    Family("xxz_d1", "xxz", 1.0, "neel", ((12, 0.2), (24, 0.05), (48, 0.05))),
    Family("xxz_d0.5", "xxz", 0.5, "neel", ((12, 0.3), (24, 0.05), (48, 0.05))),
    Family("tfim_h1_z", "tfim", 1.0, "zero", ((12, 0.2), (24, 0.15), (48, 0.1))),
    Family("tfim_h0.5_z", "tfim", 0.5, "zero", ((12, 0.3), (24, 0.2), (48, 0.2))),
    Family("tfim_h1_x", "tfim", 1.0, "plus", ((12, 0.1), (24, 0.3), (48, 0.2))),
    Family("tfim_h0.5_x", "tfim", 0.5, "plus", ((12, 0.1), (24, 0.2), (48, 0.3))),
]}
HARDWARE_DEFAULT_FAMILIES = ["xxz_d1", "tfim_h1_z"]
FULL_FAMILIES = ["xxz_d1", "xxz_d0.5", "tfim_h1_z", "tfim_h0.5_z"]
