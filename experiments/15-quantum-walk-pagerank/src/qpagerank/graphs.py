"""Graph zoo.  Everything is generated locally by networkx: no downloads, no data files."""
from __future__ import annotations

import networkx as nx
import numpy as np
import scipy.sparse as sp


def adjacency(g, nodes=None) -> sp.csr_matrix:
    """Unweighted adjacency, A[i, j] = 1 for edge i -> j (undirected graphs give both)."""
    nodes = list(g.nodes()) if nodes is None else nodes
    return nx.to_scipy_sparse_array(g, nodelist=nodes, weight=None, format="csr", dtype=float)


def paparo7() -> nx.DiGraph:
    """7-node hand example with a primary and a secondary hub.

    Node 0 is the primary hub: its in-links (from 1, 2, 3) come from well-ranked nodes,
    so classical PageRank concentrates on it.  Node 1 is the secondary hub: it has a
    *larger* in-degree (0, 3, 4, 6) but is fed by peripheral nodes, so the Google matrix
    keeps it below 0.  This is the configuration in which Paparo & Martin-Delgado
    (arXiv:1112.2079) report that the Szegedy walk "unveils" secondary hubs; see README
    section 5 for the measured ordering.  Every node has an out-edge (no dangling node),
    so the alpha = 1 dangling policy is irrelevant here.
    """
    g = nx.DiGraph()
    g.add_nodes_from(range(7))
    g.add_edges_from([(0, 1), (0, 2), (0, 3),      # primary hub 0 spreads its mass
                      (1, 0), (1, 2), (2, 0), (3, 0), (3, 1),
                      (4, 1), (4, 5), (5, 4), (6, 1)])   # periphery feeding hub 1
    return g


def citation_dag(n: int = 24, seed: int = 0) -> nx.DiGraph:
    """Citation-like DAG: paper t cites 1-3 earlier papers, preferentially the cited ones."""
    rng = np.random.default_rng(seed)
    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    cited = np.ones(n)
    for t in range(1, n):
        k = min(t, int(rng.integers(1, 4)))
        w = cited[:t] / cited[:t].sum()
        for u in rng.choice(t, size=k, replace=False, p=w):
            g.add_edge(t, int(u))
            cited[int(u)] += 1.0
    return g


def scale_free_digraph(n: int, seed: int = 0) -> nx.DiGraph:
    """nx.scale_free_graph collapsed to a simple DiGraph, self-loops dropped."""
    g = nx.DiGraph(nx.scale_free_graph(n, seed=seed))
    g.remove_edges_from(nx.selfloop_edges(g))
    g.add_nodes_from(range(n))
    return g


def ba_graph(n: int, m: int = 3, seed: int = 0) -> nx.Graph:
    return nx.barabasi_albert_graph(n, m, seed=seed)


def graph_zoo(quick: bool, seed: int = 0):
    """Yield (name, graph, kind) in increasing cost order.  kind in {real, hand, synthetic}."""
    out = [("karate", nx.convert_node_labels_to_integers(nx.karate_club_graph()), "real"),
           ("les_miserables", nx.les_miserables_graph(), "real")]
    if quick:
        out += [("ba_100", ba_graph(100, seed=seed), "synthetic"),
                ("ba_2000", ba_graph(2000, seed=seed), "synthetic")]
        return out
    out += [("paparo7", paparo7(), "hand"),
            ("citation_dag_24", citation_dag(24, seed=seed), "hand"),
            ("circular_ladder_40", nx.circular_ladder_graph(20), "hand")]
    for n in (100, 500, 1000):
        out.append((f"ba_{n}", ba_graph(n, seed=seed), "synthetic"))
        out.append((f"scalefree_{n}", scale_free_digraph(n, seed=seed), "synthetic"))
    for n in (2000, 5000, 10000):
        out.append((f"ba_{n}", ba_graph(n, seed=seed), "synthetic"))
    return out


def remove_edge_fraction(g, frac: float, rng: np.random.Generator):
    """Copy of g with `frac` of its edges deleted at random (node set preserved)."""
    h = g.copy()
    edges = list(h.edges())
    k = int(round(frac * len(edges)))
    if k:
        idx = rng.choice(len(edges), size=k, replace=False)
        h.remove_edges_from([edges[i] for i in idx])
    return h
