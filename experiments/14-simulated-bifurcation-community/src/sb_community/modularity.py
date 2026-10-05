"""Modularity maximisation as an Ising/QUBO problem (Newman 2006).

Bipartition (k=2): with spins s_i in {+1,-1} encoding the two communities and the modularity
matrix B_ij = A_ij - k_i k_j / (2m) (m = number of edges, k_i = degree of i),

    Q(s) = 1/(2m) * sum_ij B_ij * (1 + s_i s_j)/2 = (1 / 4m) * s^T B s

because the rows of B sum to zero (sum_j B_ij = k_i - k_i = 0), so the linear cross term vanishes
identically -- there is no separate additive constant. This is exactly the quantity reported by
`networkx.community.modularity` for the two-set partition induced by sign(s) (see
tests/test_encoding.py for a direct numerical check against networkx).

Maximising Q(s) is the same as maximising the (zero-diagonal) Ising objective
    F(s) = sum_{i<j} J_ij s_i s_j,   J_ij = B_ij / (2m)
since Q(s) = F(s) + trace(B)/(4m); the trace term is a constant that does not affect the
argmax. Solvers in solvers.py work directly with the symmetric zero-diagonal matrix J and
maximise F(s); modularity_of_spins() adds the constant back when reporting Q.

k > 2 (recursive bisection, Newman 2006 PNAS 103:8577 "Modularity and community structure in
networks", section on repeated division): after a subset g of nodes has been carved out, the
*additional* modularity gained by further splitting it is governed by the generalised
modularity matrix restricted to g,
    B^(g)_ij = B_ij - delta_ij * sum_{k in g} B_ik      (i, j in g)
and the gain of a candidate split s (defined on g only) is (1/4m) s^T B^(g) s. A split is only
kept if this gain is > 0 (Newman's stopping criterion) -- this is what makes recursive
bisection converge to a non-trivial number of communities instead of splitting forever.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import networkx as nx

from qcore import Hamiltonian
from qcore.qubo import QUBO


@dataclass
class ModularityProblem:
    graph: nx.Graph
    nodelist: list
    A: np.ndarray
    B: np.ndarray
    m: float

    @property
    def n(self) -> int:
        return self.A.shape[0]


def build_problem(graph: nx.Graph, nodelist: list | None = None) -> ModularityProblem:
    nodelist = nodelist if nodelist is not None else list(graph.nodes)
    A = nx.to_numpy_array(graph, nodelist=nodelist, weight="weight")
    m = graph.size(weight="weight")
    if m <= 0:
        raise ValueError("graph has no edges")
    k = A.sum(axis=1)
    B = A - np.outer(k, k) / (2.0 * m)
    return ModularityProblem(graph, nodelist, A, B, float(m))


def coupling_matrix(B: np.ndarray, m: float) -> np.ndarray:
    """J_ij = B_ij / (2m), zero diagonal, symmetric. Solvers maximise sum_{i<j} J_ij s_i s_j."""
    n = B.shape[0]
    J = B / (2.0 * m)
    np.fill_diagonal(J, 0.0)
    return J


def modularity_of_spins(B: np.ndarray, m: float, s) -> float:
    """Q(s) = (1/4m) s^T B s for a +-1 bipartition vector s."""
    s = np.asarray(s, float)
    return float(s @ B @ s) / (4.0 * m)


def modularity_ising_hamiltonian(B: np.ndarray, m: float) -> Hamiltonian:
    """Hamiltonian H(s) = -Q(s) whose ground state maximises modularity (qcore Z-basis: bit=1 -> s=-1)."""
    n = B.shape[0]
    J = coupling_matrix(B, m)
    Jd = {(i, j): float(-J[i, j]) for i in range(n) for j in range(i + 1, n) if J[i, j] != 0.0}
    offset = float(-np.trace(B) / (4.0 * m))
    return Hamiltonian.ising(n, {}, Jd, offset)


def modularity_qubo_from_J(J: np.ndarray) -> QUBO:
    """x in {0,1}^n with s = 1 - 2x (x=0 -> s=+1). QUBO energy(x) = -F(s(x)) = -sum_{i<j} J_ij s_i s_j;
    minimising it maximises F (and therefore modularity, up to the constant additive offset)."""
    n = J.shape[0]
    Q = np.zeros((n, n))
    offset = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            Jij = J[i, j]
            if Jij == 0.0:
                continue
            # -J_ij*(1-2xi)(1-2xj) = -J_ij + 2 J_ij xi + 2 J_ij xj - 4 J_ij xi xj
            offset -= Jij
            Q[i, i] += 2 * Jij
            Q[j, j] += 2 * Jij
            Q[i, j] += -4 * Jij
    return QUBO(Q, offset)


def modularity_qubo(B: np.ndarray, m: float) -> QUBO:
    """x in {0,1}^n with s = 1 - 2x (x=0 -> s=+1). energy(x) = -Q(s(x)); minimising it maximises Q."""
    return modularity_qubo_from_J(coupling_matrix(B, m))


def spins_to_communities(nodelist: list, s) -> list[list]:
    s = np.asarray(s)
    g1 = [nodelist[i] for i in range(len(nodelist)) if s[i] > 0]
    g2 = [nodelist[i] for i in range(len(nodelist)) if s[i] <= 0]
    return [c for c in (g1, g2) if c]


def communities_to_labels(nodelist: list, communities: list[list]) -> list[int]:
    lab = {}
    for cid, comm in enumerate(communities):
        for v in comm:
            lab[v] = cid
    return [lab[v] for v in nodelist]


def generalized_submatrix(B_full: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Newman's B^(g): restrict B to idx and re-zero row sums within the subset."""
    Bg = B_full[np.ix_(idx, idx)]
    row_sum = Bg.sum(axis=1)
    return Bg - np.diag(row_sum)


def recursive_bisection(problem: ModularityProblem, bisect_fn, min_gain: float = 1e-9,
                         max_communities: int | None = None) -> list[list]:
    """Newman (2006) recursive bisection. `bisect_fn(J)` takes a symmetric zero-diagonal coupling
    matrix (already normalised by the *full* graph's m) and returns a +-1 spin vector maximising
    sum_{i<j} J_ij s_i s_j (any solver from solvers.py qualifies). Returns list of node-id groups
    (indices into problem.nodelist)."""
    n = problem.n
    groups = [np.arange(n)]
    changed = True
    while changed:
        changed = False
        next_groups = []
        for idx in groups:
            if len(idx) < 2:
                next_groups.append(idx)
                continue
            Bg = generalized_submatrix(problem.B, idx)
            J = coupling_matrix(Bg, problem.m)
            s = bisect_fn(J)
            gain = modularity_of_spins(Bg, problem.m, s)
            g1 = idx[np.asarray(s) > 0]
            g2 = idx[np.asarray(s) <= 0]
            if gain > min_gain and len(g1) > 0 and len(g2) > 0:
                next_groups.extend([g1, g2])
                changed = True
            else:
                next_groups.append(idx)
        groups = next_groups
        if max_communities is not None and len(groups) >= max_communities:
            break
    return [[problem.nodelist[i] for i in idx] for idx in groups]
