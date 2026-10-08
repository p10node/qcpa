import networkx as nx
import pytest

from kicked_ising_156.device import (ChipGraph, check_colouring, chip_graph, edge_colouring, heavy_hex_patch, induced,
                                     subgraph, summary)


def test_colouring_heavy_hex_patches():
    for m, k in ((1, 2), (2, 2), (2, 3)):
        cg = heavy_hex_patch(m, k)
        assert check_colouring(cg.edges, cg.colours)
        assert len(cg.colours) == 3


def test_colouring_random_bipartite_degree3():
    import random
    rng = random.Random(3)
    for _ in range(20):
        g = nx.Graph()
        left, right = list(range(12)), list(range(12, 24))
        g.add_nodes_from(left + right)
        for u in left:
            for v in rng.sample(right, 3):
                if g.degree(u) < 3 and g.degree(v) < 3:
                    g.add_edge(u, v)
        edges = sorted(tuple(sorted(e)) for e in g.edges())
        assert check_colouring(edges, edge_colouring(edges))


def test_fake_fez_graph():
    from qiskit_ibm_runtime.fake_provider import FakeFez
    cg = chip_graph(FakeFez())
    g = cg.graph()
    assert nx.is_connected(g) and nx.is_bipartite(g)
    assert 140 <= cg.n <= 156 and len(set(cg.phys)) == cg.n
    assert check_colouring(cg.edges, cg.colours)
    assert g.degree(cg.bulk) == 3
    p = cg.path10
    assert len(p) == 10 and len(set(p)) == 10 and cg.bulk in p
    assert all(g.has_edge(a, b) for a, b in zip(p, p[1:]))
    assert len(cg.cluster17) == 17 and nx.is_connected(g.subgraph(cg.cluster17))
    broken = {tuple(d["edge"]) for d in cg.dropped["couplers"] if d["error"] >= 0.5}
    assert broken                                         # fake_fez has couplers marked broken (error 1.0)
    kept_phys = {tuple(sorted((cg.phys[i], cg.phys[j]))) for i, j in cg.edges}
    assert not (kept_phys & broken)
    assert ChipGraph.from_dict(cg.to_dict()).signature() == cg.signature()
    assert summary(cg)["bandwidth_rcm"] == cg.bandwidth


def test_subgraph_keeps_physical_qubits():
    cg = heavy_hex_patch(2, 2)
    s = subgraph(cg, 10)
    assert s.n == 10 and nx.is_connected(s.graph())
    assert [cg.phys[o] for o in s.dropped["parent_logical"]] == s.phys
    t = induced(cg, list(range(cg.n)))
    assert len(t.edges) == len(cg.edges)
