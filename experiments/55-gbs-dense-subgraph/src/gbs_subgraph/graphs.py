"""Synthetic and named graph instances (all generated locally, seeded; no downloads).

Families (each instance = (name, adjacency, k)):
  planted-block   G(16, 0.25) background + 8 random vertices joined with p_in = 0.75,  k = 8
  planted-clique  G(14, 0.30) background + a planted 6-clique,                      k = 6
  er16            Erdős–Rényi G(16, 0.30),                                            k = 8
  er12            Erdős–Rényi G(12, 0.50),                                            k = 4
  named           Petersen, Frucht, Chvátal, icosahedron, truncated tetrahedron, Krackhardt kite,
                  Heawood (bipartite), Möbius–Kantor (bipartite), 4-cube Q4 (bipartite), Florentine families
                  (Padgett's marriage network as shipped with networkx; 15 nodes)
  matchless       complete split graph K_2 + independent 6-set (hubs joined to every leaf) next to a 3-cube with
                  G(8, 0.06) chords inside the cube, k = 6: the densest 6-sets hold both hubs and four leaves and
                  have no perfect matching, so pure-state PNR GBS gives them probability 0 (adversarial by construction)
Vertex labels of the synthetic families are randomly permuted per seed so that index order carries no signal.
"""
from __future__ import annotations

import zlib

import networkx as nx
import numpy as np


def instance_rng(seed: int, name: str) -> np.random.Generator:
    """Per-instance RNG: (global seed, crc32 of the instance name) -- never one shared stream (docs/04 §2 item 11)."""
    return np.random.default_rng([seed, zlib.crc32(name.encode())])


def _sym(A: np.ndarray) -> np.ndarray:
    A = np.triu(A, 1)
    return (A + A.T).astype(float)


def _permute(A: np.ndarray, rng) -> np.ndarray:
    p = rng.permutation(A.shape[0])
    return A[np.ix_(p, p)]


def erdos_renyi(n: int, p: float, rng) -> np.ndarray:
    return _sym(rng.random((n, n)) < p)


def planted_block(n: int, p: float, b: int, p_in: float, rng) -> np.ndarray:
    A = erdos_renyi(n, p, rng)
    blk = rng.choice(n, size=b, replace=False)
    inner = _sym(rng.random((b, b)) < p_in)
    A[np.ix_(blk, blk)] = np.maximum(A[np.ix_(blk, blk)], inner)
    return A


def planted_clique(n: int, p: float, b: int, rng) -> np.ndarray:
    A = erdos_renyi(n, p, rng)
    blk = rng.choice(n, size=b, replace=False)
    A[np.ix_(blk, blk)] = 1.0
    A[blk, blk] = 0.0
    return A


def matchless(rng, chord_p: float = 0.06) -> np.ndarray:
    """K_2 v independent 6-set (8 vertices, 13 edges) disjoint-union the 3-cube (8 vertices, 12 edges) with
    G(8, chord_p) chords added inside the cube; vertex labels randomly permuted."""
    split = nx.complete_graph(2)
    for leaf in range(2, 8):
        split.add_edge(0, leaf)
        split.add_edge(1, leaf)
    G = nx.disjoint_union(split, nx.convert_node_labels_to_integers(nx.hypercube_graph(3)))
    A = nx.to_numpy_array(G, nodelist=sorted(G.nodes()))
    A[8:, 8:] = np.maximum(A[8:, 8:], erdos_renyi(8, chord_p, rng))
    return _permute(A, rng)


NAMED = [
    ("petersen", nx.petersen_graph, 6),
    ("frucht", nx.frucht_graph, 6),
    ("chvatal", nx.chvatal_graph, 6),
    ("icosahedron", nx.icosahedral_graph, 6),
    ("trunc-tetrahedron", nx.truncated_tetrahedron_graph, 6),
    ("krackhardt-kite", nx.krackhardt_kite_graph, 4),
    ("heawood", nx.heawood_graph, 6),
    ("moebius-kantor", nx.moebius_kantor_graph, 8),
    ("hypercube-Q4", lambda: nx.convert_node_labels_to_integers(nx.hypercube_graph(4)), 8),
    ("florentine", lambda: nx.convert_node_labels_to_integers(nx.florentine_families_graph(), ordering="sorted"), 6),
]


def named_graph(fn) -> np.ndarray:
    G = fn()
    G = nx.convert_node_labels_to_integers(G)
    return nx.to_numpy_array(G, nodelist=sorted(G.nodes()))


FAMILIES = {
    "planted-block": dict(n=16, k=8, desc="G(16, 0.25) + planted 8-block p_in = 0.75"),
    "planted-clique": dict(n=14, k=6, desc="G(14, 0.30) + planted 6-clique"),
    "er16": dict(n=16, k=8, desc="G(16, 0.30)"),
    "er12": dict(n=12, k=4, desc="G(12, 0.50)"),
    "named": dict(n=None, k=None, desc="10 named graphs, n = 10-16, k = 4-8"),
    "matchless": dict(n=16, k=6, desc="K_2 v 6 leaves beside a 3-cube with G(8, 0.06) chords"),
}


def make_instances(seed: int, n_per_family: int, families=None, n_named: int | None = None) -> list[dict]:
    fams = families or list(FAMILIES)
    out = []
    for fam in fams:
        if fam == "named":
            for name, fn, k in NAMED[: (n_named or len(NAMED))]:
                out.append(dict(family=fam, name=name, A=named_graph(fn), k=k))
            continue
        for i in range(n_per_family):
            name = f"{fam}-{i}"
            rng = instance_rng(seed, name)
            if fam == "planted-block":
                A = planted_block(16, 0.25, 8, 0.75, rng)
                k = 8
            elif fam == "planted-clique":
                A = planted_clique(14, 0.30, 6, rng)
                k = 6
            elif fam == "er16":
                A = erdos_renyi(16, 0.30, rng)
                k = 8
            elif fam == "er12":
                A = erdos_renyi(12, 0.50, rng)
                k = 4
            elif fam == "matchless":
                A = matchless(rng)
                k = 6
            else:
                raise KeyError(fam)
            out.append(dict(family=fam, name=name, A=A, k=k))
    return out
