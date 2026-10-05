import networkx as nx
import numpy as np
import pytest

from qbetti.classical import cycle_diagnostics, euler_identity_holds
from qbetti.complex import betti_numbers, clique_complex, euler_characteristic
from qbetti.graphs import all_instances


@pytest.mark.parametrize("n", [4, 5, 6, 7, 8])
def test_cycle_graph_has_one_independent_1cycle(n):
    assert betti_numbers(nx.cycle_graph(n), kmax=2) == [1, 1, 0]


def test_triangle_is_filled():
    # C_3's clique complex contains the 2-simplex, so the cycle is a boundary
    assert betti_numbers(nx.cycle_graph(3), kmax=2) == [1, 0, 0]


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_complete_graph_is_contractible(n):
    cx = clique_complex(nx.complete_graph(n))
    assert cx.dim == n - 1                       # the solid (n-1)-simplex
    assert betti_numbers(nx.complete_graph(n), kmax=2) == [1, 0, 0]


def test_octahedron_is_a_hollow_2_sphere():
    G = nx.octahedral_graph()
    cx = clique_complex(G)
    assert cx.face_counts == [6, 12, 8]          # no 4-clique
    assert betti_numbers(G, kmax=2) == [1, 0, 1]


def test_two_triangles_sharing_a_vertex():
    G = nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2)])
    assert betti_numbers(G, kmax=2) == [1, 0, 0]


def test_beta0_equals_number_of_connected_components():
    for inst in all_instances(0):
        assert betti_numbers(inst.graph, kmax=0)[0] == nx.number_connected_components(inst.graph)


def test_euler_characteristic_identity_on_every_instance():
    for inst in all_instances(0):
        cx = clique_complex(inst.graph)
        ok, chi_faces, chi_betti = euler_identity_holds(cx)
        assert ok, (inst.name, chi_faces, chi_betti)
        assert chi_faces == euler_characteristic(cx)


def test_rank_and_kernel_methods_agree():
    for inst in all_instances(0):
        cx = clique_complex(inst.graph)
        assert (betti_numbers(inst.graph, 2, cx, "rank")
                == betti_numbers(inst.graph, 2, cx, "kernel")), inst.name


def test_boundary_of_boundary_is_zero():
    for inst in all_instances(0):
        cx = clique_complex(inst.graph)
        for k in range(2, cx.dim + 1):
            assert np.abs(cx.boundary(k - 1) @ cx.boundary(k)).max() < 1e-12


def test_laplacian_is_psd_and_symmetric():
    for inst in all_instances(0)[:6]:
        cx = clique_complex(inst.graph)
        for k in range(min(2, cx.dim) + 1):
            L = cx.laplacian(k)
            assert np.allclose(L, L.T)
            assert np.linalg.eigvalsh(L).min() > -1e-10


def test_beta1_is_at_most_the_cycle_basis_size():
    """beta_1 counts the 1-cycles that triangles do NOT fill, so it can only be smaller."""
    for inst in all_instances(0):
        d = cycle_diagnostics(inst.digraph, inst.graph)
        b = betti_numbers(inst.graph, kmax=1)
        assert d["circuit_rank"] == d["n_cycle_basis"]
        assert b[1] <= d["n_cycle_basis"], inst.name


def test_validation_graphs_match_their_documented_betti():
    for inst in all_instances(0):
        if inst.expected is not None:
            assert tuple(betti_numbers(inst.graph, kmax=2)) == inst.expected, inst.name
