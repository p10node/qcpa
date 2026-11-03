"""Coupling maps (physical devices). `heavy_hex(m, k)` is copied from experiment 38
(`experiments/38-ising-dynamics-trotter-utility/src/ising_dynamics/lattices.py`, same repository; copied, not imported,
so the folders stay independent): networkx `hexagonal_lattice_graph(m, k)` with a qubit on every vertex and on every
edge (the IBM Eagle / Heron heavy-hex topology; 12 qubits for one hexagon, 21 for two), numbered in reverse
Cuthill-McKee order. `grid(r, c)`, `line(n)` and the 7-qubit H-shaped `falcon7` (IBM Falcon r5.11H, a heavy-hex
fragment) complete the set. Every device carries its all-pairs shortest-path distance matrix (BFS hops)."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import networkx as nx
import numpy as np


@dataclass
class Device:
    name: str
    n: int
    edges: list[tuple[int, int]]
    kind: str
    info: dict = field(default_factory=dict)

    def graph(self) -> nx.Graph:
        g = nx.Graph()
        g.add_nodes_from(range(self.n))
        g.add_edges_from(self.edges)
        return g

    @cached_property
    def dist(self) -> np.ndarray:
        """All-pairs hop distance (int matrix, P x P)."""
        D = np.zeros((self.n, self.n), dtype=np.int64)
        for s, lengths in nx.all_pairs_shortest_path_length(self.graph()):
            for t, d in lengths.items():
                D[s, t] = d
        return D

    @property
    def diameter(self) -> int:
        return int(self.dist.max())

    @cached_property
    def adjacency(self) -> np.ndarray:
        return self.dist == 1

    def coupling_map(self):
        """Bidirectional qiskit CouplingMap."""
        from qiskit.transpiler import CouplingMap
        cm = CouplingMap()
        for q in range(self.n):
            cm.add_physical_qubit(q)
        for a, b in self.edges:
            cm.add_edge(a, b)
            cm.add_edge(b, a)
        return cm


def line(n: int) -> Device:
    return Device(f"line{n}", n, [(i, i + 1) for i in range(n - 1)], "line")


def grid(r: int, c: int) -> Device:
    idx = lambda i, j: i * c + j  # noqa: E731
    edges = []
    for i in range(r):
        for j in range(c):
            if j + 1 < c:
                edges.append((idx(i, j), idx(i, j + 1)))
            if i + 1 < r:
                edges.append((idx(i, j), idx(i + 1, j)))
    return Device(f"grid{r}x{c}", r * c, sorted(edges), "grid", {"rows": r, "cols": c})


def ring(n: int) -> Device:
    return Device(f"ring{n}", n, sorted([(i, i + 1) for i in range(n - 1)] + [(0, n - 1)]), "ring")


def falcon7() -> Device:
    """IBM 7-qubit Falcon (H shape): 0-1-2, 1-3, 3-5, 4-5-6 — the smallest heavy-hex fragment."""
    return Device("falcon7", 7, [(0, 1), (1, 2), (1, 3), (3, 5), (4, 5), (5, 6)], "heavy_hex_fragment")


def heavy_hex(m: int, k: int) -> Device:
    """Copied from experiment 38 (lattices.heavy_hex); returns a Device instead of a Lattice."""
    g = nx.hexagonal_lattice_graph(m, k)
    verts = {v: i for i, v in enumerate(g.nodes())}
    H = nx.Graph()
    H.add_nodes_from(range(len(verts)))
    nxt = len(verts)
    for u, v in g.edges():                      # one qubit on every edge
        H.add_edge(verts[u], nxt)
        H.add_edge(nxt, verts[v])
        nxt += 1
    order = list(nx.utils.reverse_cuthill_mckee_ordering(H))
    Hr = nx.relabel_nodes(H, {old: new for new, old in enumerate(order)})
    edges = sorted(tuple(sorted(e)) for e in Hr.edges())
    n = Hr.number_of_nodes()
    return Device(f"heavyhex{n}", n, edges, "heavy_hex",
                  {"m": m, "k": k, "n_vertex_qubits": len(verts), "n_edge_qubits": n - len(verts)})


def by_name(name: str) -> Device:
    if name.startswith("heavyhex"):
        return {"heavyhex12": lambda: heavy_hex(1, 1), "heavyhex21": lambda: heavy_hex(1, 2),
                "heavyhex30": lambda: heavy_hex(1, 3), "heavyhex35": lambda: heavy_hex(2, 2)}[name]()
    if name.startswith("grid"):
        r, c = name[4:].split("x")
        return grid(int(r), int(c))
    if name.startswith("line"):
        return line(int(name[4:]))
    if name.startswith("ring"):
        return ring(int(name[4:]))
    if name == "falcon7":
        return falcon7()
    raise KeyError(name)
