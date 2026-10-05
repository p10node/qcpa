"""Synthetic, seeded instance families and their QUBO encodings.

(a) one-hot assignment  -- n x n integer costs C_ia ~ U{1..20}; x_{i,a} (n^2 qubits);
    E = sum C_ia x_ia + lam [sum_i (1 - sum_a x_ia)^2 + sum_a (1 - sum_i x_ia)^2],  lam = max C + 1.
    Feasible = permutation matrix; real objective = assignment cost; repair = Hungarian on the one-hot matrix
    (nearest permutation by agreement with the sample, ties broken at random -- it never looks at the costs).
(b) set cover with slack bits (Lucas, Front. Phys. 2, 5 (2014) sec. 5.1 with binary slack, as in experiment 27) --
    E = sum_i x_i + lam sum_e (sum_{i in cov(e)} x_i - 1 - sum_b 2^b y_{e,b})^2, lam = 2 (max weight + 1),
    ceil(log2 m_e) slack bits for an element with m_e coverers. Feasible = the x part is a cover; real objective =
    number of chosen sets; repair = greedy completion + redundant-set removal. Random coverage matrices
    (each element-set incidence with probability p; every element has >= 2 coverers, every set covers >= 1 element).
(c) linear ordering / feedback arc set in tournaments -- every node pair is joined by one arc, oriented along a hidden
    random order with probability 0.65 and against it otherwise (redrawn until the minimum number of backward arcs is
    >= 1 and fewer than half of all orders are optimal); one-hot position encoding x_{v,p} (n^2 qubits);
    E = sum_{(u,v) in A} sum_{p > q} x_{u,p} x_{v,q} + lam [row + column one-hot penalties], lam = max degree + 1
    (the largest objective contribution of one node, + 1). Real objective = number of backward arcs; repair = Hungarian.
(d) control without penalties -- MaxCut on random 3-regular graphs (networkx), QUBO = -cut (qcore QUBO.from_maxcut).

For every family the QUBO energy of an encoded feasible solution equals its real objective (MaxCut: -cut), so the QUBO
ground-state energy equals the optimum (checked by enumeration on the <= 20-qubit audit instances)."""
from __future__ import annotations
import itertools, math, zlib
import numpy as np
import networkx as nx
from scipy.optimize import linear_sum_assignment
from qcore.qubo import QUBO


def instance_rng(*key) -> np.random.Generator:
    """Per-instance RNG from a hash of the instance key (never a shared default_rng(seed) across instances)."""
    return np.random.default_rng([zlib.crc32(repr(key).encode()), *[abs(int(k)) for k in key if isinstance(k, (int, np.integer))]])


def _nearest_permutation(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permutation pi (row i -> column pi[i]) maximising agreement sum_i X[i, pi(i)]; random tie-break only."""
    n = X.shape[0]
    cost = -np.asarray(X, float) + 1e-3 * rng.random((n, n))
    r, c = linear_sum_assignment(cost)
    pi = np.empty(n, int); pi[r] = c
    return pi


def _onehot_penalty_rows(n: int) -> np.ndarray:
    """(2n, n^2) constraint matrix: rows (sum_a x_{i,a}) and columns (sum_i x_{i,a}); index i*n + a."""
    A = np.zeros((2 * n, n * n))
    for i in range(n):
        A[i, i * n:(i + 1) * n] = 1
        A[n + i, i::n] = 1
    return A


class Family:
    family: str; name: str; qubo: QUBO; sense: str = "min"; size: str

    @property
    def n_qubits(self) -> int:
        return self.qubo.n

    def ratio(self, obj: float, opt: float) -> float:
        """<= 1, 1 = optimal (OPT/obj for minimisation, obj/OPT for maximisation)."""
        if self.sense == "min":
            return float(opt / obj) if obj > 0 else (1.0 if opt == 0 else 0.0)
        return float(obj / opt) if opt > 0 else 1.0

    def energy_ratio(self, e: float, e_opt: float) -> float:
        """Penalty-landscape view: QUBO ground energy / sample energy (E_opt > 0) or sample / ground (E_opt < 0)."""
        if e_opt > 0:
            return float(e_opt / e) if e > 0 else 0.0
        if e_opt < 0:
            return float(e / e_opt)
        return 1.0 if e == 0 else 0.0

    def feasible_batch(self, X) -> np.ndarray:
        return np.array([self.feasible(x) for x in X])

    def penalty_batch(self, X) -> np.ndarray:
        return np.array([self.penalty(x) for x in X])


class _TwoWayOneHot(Family):
    """Shared vectorised checks for the n x n one-hot (permutation-matrix) encodings."""

    def feasible_batch(self, X) -> np.ndarray:
        Y = np.asarray(X).reshape(-1, self.n, self.n)
        return np.all(Y.sum(1) == 1, axis=1) & np.all(Y.sum(2) == 1, axis=1)

    def penalty_batch(self, X) -> np.ndarray:
        r = np.asarray(X, float) @ self.A.T - 1.0
        return self.lam * np.sum(r * r, axis=1)


# ------------------------------------------------------------------------------------------- (a) assignment
class Assignment(_TwoWayOneHot):
    family = "assignment"

    def __init__(self, n: int, seed: int):
        self.n = n; self.seed = seed; self.size = f"n={n}"; self.name = f"assign-n{n}-s{seed}"
        rng = instance_rng("assignment", n, seed)
        self.C = rng.integers(1, 21, size=(n, n)).astype(float)
        self.lam = float(self.C.max() + 1)
        self.A = _onehot_penalty_rows(n)
        self.qubo = QUBO(np.diag(self.C.ravel()), 0.0).add_penalty(self.A, np.ones(2 * n), self.lam)

    def penalty(self, x) -> float:
        r = self.A @ np.asarray(x, float) - 1.0
        return float(self.lam * r @ r)

    def feasible(self, x) -> bool:
        X = np.asarray(x).reshape(self.n, self.n)
        return bool(np.all(X.sum(0) == 1) and np.all(X.sum(1) == 1))

    def raw_objective(self, x) -> float:
        return float((self.C * np.asarray(x).reshape(self.n, self.n)).sum())

    def repair(self, x, rng):
        return _nearest_permutation(np.asarray(x).reshape(self.n, self.n), rng)

    def objective(self, pi) -> float:
        return float(self.C[np.arange(self.n), pi].sum())

    def encode(self, pi) -> np.ndarray:
        X = np.zeros((self.n, self.n), int); X[np.arange(self.n), pi] = 1
        return X.ravel()


# ------------------------------------------------------------------------------------------- (b) set cover
class SetCover(Family):
    family = "setcover"

    def __init__(self, n_sets: int, n_elems: int, seed: int, p: float | None = None, max_qubits: int | None = None):
        self.seed = seed; self.size = f"{n_sets}x{n_elems}"; self.name = f"cover-{n_sets}x{n_elems}-s{seed}"
        p = p if p is not None else min(0.35, 3.5 / n_sets + 0.02)
        rng = instance_rng("setcover", n_sets, n_elems, seed)
        for _ in range(1000):
            A = rng.random((n_elems, n_sets)) < p
            for e in range(n_elems):                                   # every element has >= 2 coverers
                while A[e].sum() < 2:
                    A[e, rng.integers(n_sets)] = True
            for i in range(n_sets):                                    # every set covers >= 1 element
                if not A[:, i].any():
                    A[rng.integers(n_elems), i] = True
            m = A.sum(axis=1)
            bits = [int(np.ceil(np.log2(k))) if k > 1 else 0 for k in m]
            if max_qubits is None or n_sets + sum(bits) <= max_qubits:
                break
        self.Acov = A; self.N = n_sets; self.E = n_elems; self.bits = bits; self.lam = 2.0
        n = n_sets + sum(bits)
        Q = np.zeros((n, n)); Q[np.arange(n_sets), np.arange(n_sets)] = 1.0
        M = np.zeros((n_elems, n)); off = n_sets
        for e in range(n_elems):
            M[e, :n_sets] = A[e]
            for b in range(bits[e]):
                M[e, off + b] = -(2 ** b)
            off += bits[e]
        self.M = M
        self.qubo = QUBO(Q, 0.0).add_penalty(M, np.ones(n_elems), self.lam)

    def covers(self, xs) -> bool:
        xs = np.asarray(xs, bool)
        return bool(np.all(self.Acov[:, xs].any(axis=1))) if xs.any() else self.E == 0

    def penalty(self, x) -> float:
        r = self.M @ np.asarray(x, float) - 1.0
        return float(self.lam * r @ r)

    def feasible(self, x) -> bool:
        return self.covers(np.asarray(x)[:self.N])

    def feasible_batch(self, X) -> np.ndarray:
        return np.all(np.asarray(X)[:, :self.N].astype(np.int32) @ self.Acov.T.astype(np.int32) >= 1, axis=1)

    def penalty_batch(self, X) -> np.ndarray:
        r = np.asarray(X, float) @ self.M.T - 1.0
        return self.lam * np.sum(r * r, axis=1)

    def raw_objective(self, x) -> float:
        return float(np.asarray(x)[:self.N].sum())

    def repair(self, x, rng=None):
        """Greedy completion (most uncovered elements first) then drop redundant sets (exp27 repair, unweighted)."""
        xs = np.asarray(x)[:self.N].astype(bool).copy()
        A = self.Acov.astype(np.int32)
        uncovered = ~self.Acov[:, xs].any(axis=1) if xs.any() else np.ones(self.E, bool)
        while uncovered.any():
            gain = (uncovered.astype(np.int32) @ A).astype(float); gain[xs] = -1
            i = int(np.argmax(gain)); xs[i] = True; uncovered &= ~self.Acov[:, i]
        cnt = A[:, xs].sum(axis=1)
        for i in np.flatnonzero(xs)[::-1]:
            if np.all(cnt[self.Acov[:, i]] >= 2):
                xs[i] = False; cnt -= A[:, i]
        return xs

    def objective(self, xs) -> float:
        return float(np.asarray(xs, bool).sum())

    def encode(self, xs) -> np.ndarray:
        xs = np.asarray(xs, bool)
        y = []
        cnt = self.Acov[:, xs].sum(axis=1) if xs.any() else np.zeros(self.E, int)
        for e in range(self.E):
            slack = int(cnt[e]) - 1
            y += [(slack >> b) & 1 for b in range(self.bits[e])]
        return np.concatenate([xs.astype(int), np.array(y, int)])


# ------------------------------------------------------------------------------------------- (c) linear ordering
class LinearOrdering(_TwoWayOneHot):
    family = "ordering"

    def __init__(self, n: int, seed: int, p_arc: float = 1.0, p_back: float = 0.35):
        self.n = n; self.seed = seed; self.size = f"n={n}"; self.name = f"order-n{n}-s{seed}"
        rng = instance_rng("ordering", n, seed)
        for _ in range(1000):
            hidden = rng.permutation(n); W = np.zeros((n, n), int)
            for a, b in itertools.combinations(range(n), 2):          # one arc per pair at most: no 2-cycles
                if rng.random() < p_arc:
                    u, v = (hidden[a], hidden[b]) if rng.random() >= p_back else (hidden[b], hidden[a])
                    W[u, v] = 1
            opt, _, n_opt = self.brute_force(W)
            if opt >= 1 and n_opt < 0.5 * math.factorial(n):
                break
        self.W = W; self.arcs = np.argwhere(W > 0); self.n_optimal_orders = n_opt
        deg = W.sum(0) + W.sum(1)
        self.lam = float(deg.max() + 1)
        N = n * n
        Q = np.zeros((N, N))
        for u, v in self.arcs:
            for pu in range(n):
                for qv in range(pu):                                    # p_u > q_v: arc u -> v points backwards
                    Q[u * n + pu, v * n + qv] += 1.0
        self.A = _onehot_penalty_rows(n)
        self.qubo = QUBO(Q, 0.0).add_penalty(self.A, np.ones(2 * n), self.lam)

    @staticmethod
    def backward(W, pos) -> int:
        pos = np.asarray(pos)
        return int((W * (pos[:, None] > pos[None, :])).sum())

    @staticmethod
    def brute_force(W):
        """Exact minimum number of backward arcs over all n! orders; also returns how many orders attain it."""
        n = W.shape[0]
        P = np.array(list(itertools.permutations(range(n))))           # P[k] = order (position -> node)
        pos = np.empty_like(P); pos[np.arange(len(P))[:, None], P] = np.arange(n)[None, :]
        back = np.einsum("uv,kuv->k", W, (pos[:, :, None] > pos[:, None, :]).astype(np.int8))
        k = int(np.argmin(back))
        return int(back[k]), pos[k].copy(), int(np.sum(back == back[k]))

    def penalty(self, x) -> float:
        r = self.A @ np.asarray(x, float) - 1.0
        return float(self.lam * r @ r)

    def feasible(self, x) -> bool:
        X = np.asarray(x).reshape(self.n, self.n)
        return bool(np.all(X.sum(0) == 1) and np.all(X.sum(1) == 1))

    def raw_objective(self, x) -> float:
        return float(self.backward(self.W, np.asarray(x).reshape(self.n, self.n).argmax(axis=1)))

    def repair(self, x, rng):
        return _nearest_permutation(np.asarray(x).reshape(self.n, self.n), rng)   # pos[v]

    def objective(self, pos) -> float:
        return float(self.backward(self.W, pos))

    def encode(self, pos) -> np.ndarray:
        X = np.zeros((self.n, self.n), int); X[np.arange(self.n), pos] = 1
        return X.ravel()


# ------------------------------------------------------------------------------------------- (d) MaxCut control
class MaxCut(Family):
    family = "maxcut"; sense = "max"

    def __init__(self, n: int, seed: int):
        self.n = n; self.seed = seed; self.size = f"n={n}"; self.name = f"maxcut-n{n}-s{seed}"
        rng = instance_rng("maxcut", n, seed)
        self.graph = nx.random_regular_graph(3, n, seed=int(rng.integers(2 ** 31)))
        self.graph = nx.convert_node_labels_to_integers(self.graph)
        self.edges = np.array(sorted(self.graph.edges()), int)
        self.qubo = QUBO.from_maxcut(self.graph)
        self.lam = 0.0

    def penalty(self, x) -> float:
        return 0.0

    def feasible(self, x) -> bool:
        return True

    def feasible_batch(self, X) -> np.ndarray:
        return np.ones(len(X), bool)

    def penalty_batch(self, X) -> np.ndarray:
        return np.zeros(len(X))

    def cut(self, x) -> float:
        x = np.asarray(x)
        return float(np.sum(x[self.edges[:, 0]] != x[self.edges[:, 1]]))

    def raw_objective(self, x) -> float:
        return self.cut(x)

    def repair(self, x, rng=None):
        return np.asarray(x, int).copy()

    def objective(self, x) -> float:
        return self.cut(x)

    def encode(self, x) -> np.ndarray:
        return np.asarray(x, int)


# ------------------------------------------------------------------------------------------- instance lists
FULL_SIZES = {
    "assignment": [4, 6, 8],
    "setcover": [(20, 15), (40, 25), (60, 40)],
    "ordering": [5, 6, 7],
    "maxcut": [16, 32, 64],
}
QUICK_SIZES = {"assignment": [4, 6], "setcover": [(20, 15)], "ordering": [5], "maxcut": [16]}


def make(family: str, size, seed: int) -> Family:
    if family == "assignment":
        return Assignment(size, seed)
    if family == "setcover":
        return SetCover(size[0], size[1], seed)
    if family == "ordering":
        return LinearOrdering(size, seed)
    if family == "maxcut":
        return MaxCut(size, seed)
    raise KeyError(family)


def audit_instances(seeds) -> list[Family]:
    """<= 20-qubit instances of every family for the enumeration audit (assignment n = 4 and MaxCut n = 16 are also
    main-benchmark sizes; set cover 8 x 5 and ordering n = 4 are audit-only because the main sizes exceed 20 qubits)."""
    out = []
    for s in seeds:
        out += [Assignment(4, s), SetCover(8, 5, s, p=0.3, max_qubits=20), LinearOrdering(4, s), MaxCut(16, s)]
    return out
