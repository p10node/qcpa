"""Qubit layouts. `chain(n)`: open 1-D chain. `heavy_hex(m, k)`: networkx `hexagonal_lattice_graph(m, k)` with a
qubit on every vertex and on every edge (the IBM Eagle / Heron heavy-hex topology; 12 qubits for one hexagon,
21 for two). Qubits are numbered in reverse Cuthill-McKee order so that qubit q is MPS site q with a small
bandwidth (longest edge in site distance)."""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx


@dataclass
class Lattice:
    name: str
    n: int
    edges: list[tuple[int, int]]
    bulk: int                       # a bulk site (vertex qubit of max degree and min eccentricity on heavy-hex; n//2 on the chain)
    bulk_edge: tuple[int, int]      # an edge at the bulk site
    kind: str                       # "chain" | "heavy_hex"
    info: dict = field(default_factory=dict)

    @property
    def bandwidth(self) -> int:
        return max(abs(i - j) for i, j in self.edges)

    def graph(self) -> nx.Graph:
        g = nx.Graph()
        g.add_nodes_from(range(self.n))
        g.add_edges_from(self.edges)
        return g


def chain(n: int) -> Lattice:
    b = n // 2
    return Lattice(f"chain{n}", n, [(i, i + 1) for i in range(n - 1)], b, (b, b + 1), "chain")


def heavy_hex(m: int, k: int) -> Lattice:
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
    ecc = nx.eccentricity(Hr)
    vertex_qubits = [rel for old, rel in ((o, list(order).index(o)) for o in range(len(verts)))]
    # bulk = a vertex qubit of maximal degree (3 once there are ≥ 2 hexagons) and minimal eccentricity
    bulk = min(vertex_qubits, key=lambda v: (-Hr.degree(v), ecc[v], v))
    nb = min(Hr.neighbors(bulk))
    n = Hr.number_of_nodes()
    return Lattice(f"heavyhex{n}", n, edges, bulk, tuple(sorted((bulk, nb))), "heavy_hex",
                   {"m": m, "k": k, "n_vertex_qubits": len(verts), "n_edge_qubits": n - len(verts)})
