"""Classical baselines: exact Betti numbers (timed) and the graph-theoretic cycle diagnostics
that a dependency-analysis tool (pylint, madge, import-linter, go list) already reports."""
from __future__ import annotations

import time

import numpy as np
import networkx as nx

from .complex import CliqueComplex, clique_complex, betti_numbers, euler_characteristic

__all__ = ["exact_betti_timed", "cycle_diagnostics", "euler_identity_holds"]


def exact_betti_timed(G: nx.Graph, kmax: int = 2, repeats: int = 5) -> tuple[list[int], float, float, CliqueComplex]:
    """Exact Betti numbers by integer rank of the boundary matrices.
    Returns (betti, ms_complex_build, ms_ranks, complex)."""
    t0 = time.perf_counter()
    for _ in range(repeats):
        cx = clique_complex(G)
    t1 = time.perf_counter()
    for _ in range(repeats):
        b = betti_numbers(G, kmax=kmax, cx=cx)
    t2 = time.perf_counter()
    return b, (t1 - t0) * 1e3 / repeats, (t2 - t1) * 1e3 / repeats, cx


def cycle_diagnostics(digraph: nx.DiGraph, graph: nx.Graph) -> dict:
    """What existing tooling reports, for comparison with beta_1."""
    comps = nx.number_connected_components(graph)
    basis = nx.cycle_basis(graph)
    sccs = [c for c in nx.strongly_connected_components(digraph) if len(c) > 1]
    tri = sum(nx.triangles(graph).values()) // 3
    return {
        "n_components": int(comps),
        "circuit_rank": int(graph.number_of_edges() - graph.number_of_nodes() + comps),
        "n_cycle_basis": int(len(basis)),
        "shortest_basis_cycle": int(min((len(c) for c in basis), default=0)),
        "longest_basis_cycle": int(max((len(c) for c in basis), default=0)),
        "n_scc_nontrivial": int(len(sccs)),
        "largest_scc": int(max((len(c) for c in sccs), default=1)),
        "n_triangles": int(tri),
        "n_directed_2cycles": int(sum(1 for u, v in digraph.edges if digraph.has_edge(v, u)) // 2),
    }


def euler_identity_holds(cx: CliqueComplex, tol: int = 0) -> tuple[bool, int, int]:
    """sum_k (-1)^k n_k  ==  sum_k (-1)^k beta_k over the *whole* complex."""
    chi_faces = euler_characteristic(cx)
    b_all = betti_numbers(None, kmax=None, cx=cx)
    chi_betti = int(sum((-1) ** k * b for k, b in enumerate(b_all)))
    return abs(chi_faces - chi_betti) <= tol, chi_faces, chi_betti


def degree_preserving_control(G: nx.Graph, n_samples: int, seed: int, kmax: int = 2) -> dict:
    """Structure-removing control (docs/04 §5, item 7): rewire the graph keeping the degree
    sequence (double edge swaps) and, separately, draw G(n, m) with the same n and m; report the
    Betti numbers of the clique complexes. If the dependency graph's beta_1 sits inside the
    control distribution, beta_1 is a statement about density, not about engineering structure."""
    n, m = G.number_of_nodes(), G.number_of_edges()
    rewired, erdos = [], []
    for s in range(n_samples):
        H = G.copy()
        try:
            nx.double_edge_swap(H, nswap=4 * m, max_tries=200 * m, seed=seed * 131 + s)
        except (nx.NetworkXError, nx.NetworkXAlgorithmError):
            pass
        rewired.append(betti_numbers(H, kmax=kmax))
        R = nx.gnm_random_graph(n, m, seed=seed * 977 + s)
        erdos.append(betti_numbers(R, kmax=kmax))
    out = {}
    for tag, arr in (("rewired", rewired), ("gnm", erdos)):
        a = np.asarray(arr, dtype=float)
        out[tag] = {"beta_mean": a.mean(axis=0).tolist(), "beta_std": a.std(axis=0, ddof=1).tolist(),
                    "beta1_min": float(a[:, 1].min()), "beta1_max": float(a[:, 1].max()),
                    "n_samples": int(n_samples)}
    return out
