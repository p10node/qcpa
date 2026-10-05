"""Transactions, OCC validation, the conflict digraph and the two objectives.

A batch of n concurrent transactions T_i = (R_i, W_i) over K items validates in a commit order pi
(Kung & Robinson 1981, backward validation): T_j aborts iff some transaction i that *committed* before it
wrote an item that j read (W_i ∩ R_j ≠ ∅). Aborted transactions never write, so they cannot invalidate anyone.

Conflict digraph G: edge i -> j iff W_i ∩ R_j ≠ ∅ (i ≠ j).
True objective  aborts(pi)  = number of transactions that fail validation when committing in order pi.
Proxy objective violations(pi) = number of edges i -> j with pi(i) < pi(j)  (what a linear-ordering QUBO counts).
Minimum aborts over all orders = minimum feedback vertex set of G (commit a maximum induced acyclic subgraph in
reverse topological order, then the rest); feedback_vertex_set_exact() enumerates it for n <= 20.
"""
from __future__ import annotations
from dataclasses import dataclass
import itertools
import numpy as np
import networkx as nx


@dataclass
class Batch:
    name: str
    reads: list[frozenset]
    writes: list[frozenset]
    K: int
    theta: float

    @property
    def n(self) -> int:
        return len(self.reads)

    def graph(self) -> nx.DiGraph:
        G = nx.DiGraph(); G.add_nodes_from(range(self.n))
        for i in range(self.n):
            for j in range(self.n):
                if i != j and self.writes[i] & self.reads[j]:
                    G.add_edge(i, j)
        return G

    def stats(self) -> dict:
        G = self.graph()
        return {"n": self.n, "K": self.K, "theta": self.theta, "n_edges": G.number_of_edges(),
                "density": G.number_of_edges() / max(self.n * (self.n - 1), 1),
                "mean_reads": float(np.mean([len(r) for r in self.reads])), "mean_writes": float(np.mean([len(w) for w in self.writes])),
                "n_cycles_2": sum(1 for i, j in G.edges if G.has_edge(j, i)) // 2, "is_dag": nx.is_directed_acyclic_graph(G)}


def zipf_items(K: int, theta: float, size: int, rng: np.random.Generator) -> np.ndarray:
    """YCSB-style Zipfian item popularity (Gray et al. 1994): P(rank r) ∝ r^-theta."""
    p = 1.0 / np.arange(1, K + 1) ** theta; p /= p.sum()
    return rng.choice(K, size=size, replace=False, p=p) if size <= K else rng.choice(K, size=size, p=p)


def make_batch(n: int, K: int, theta: float, rng: np.random.Generator, reads: tuple[int, int] = (4, 8),
               write_frac: float = 0.3, name: str = "") -> Batch:
    """Each transaction touches U(reads) items (Zipfian); each touched item is written with prob write_frac
    (read-modify-write, so W ⊆ R); at least one read."""
    R, W = [], []
    for _ in range(n):
        m = int(rng.integers(reads[0], reads[1] + 1))
        items = zipf_items(K, theta, m, rng)
        w = frozenset(int(x) for x in items if rng.random() < write_frac)
        R.append(frozenset(int(x) for x in items)); W.append(w)
    return Batch(name or f"n{n}_K{K}_t{theta}", R, W, K, theta)


# ---------------------------------------------------------------- objectives
def aborts(batch: Batch, order) -> tuple[int, list[int]]:
    """OCC validation in commit order: returns (#aborts, aborted ids). Aborted transactions never commit."""
    committed_writes: set = set(); ab = []
    for j in order:
        if batch.reads[j] & committed_writes:
            ab.append(int(j))
        else:
            committed_writes |= batch.writes[j]
    return len(ab), ab


def violations(G: nx.DiGraph, order) -> int:
    pos = {v: p for p, v in enumerate(order)}
    return sum(1 for i, j in G.edges if pos[i] < pos[j])


def order_from_kept(G: nx.DiGraph, kept: set) -> list[int]:
    """Commit the kept (acyclic) set in reverse topological order, then everything else."""
    sub = G.subgraph(kept)
    rest = [v for v in G.nodes if v not in kept]
    return list(reversed(list(nx.topological_sort(sub)))) + rest


def feedback_vertex_set_exact(G: nx.DiGraph, max_n: int = 20) -> tuple[set, dict]:
    """Largest induced acyclic subgraph by enumeration over subsets (largest first); exact for n <= max_n."""
    n = G.number_of_nodes()
    if n > max_n:
        raise ValueError("too large for enumeration")
    nodes = list(G.nodes)
    if nx.is_directed_acyclic_graph(G):
        return set(nodes), {"checked": 1}
    checked = 0
    for size in range(n - 1, 0, -1):
        for S in itertools.combinations(nodes, size):
            checked += 1
            if nx.is_directed_acyclic_graph(G.subgraph(S)):
                return set(S), {"checked": checked}
    return set(), {"checked": checked}
