import ast, random
import numpy as np
import networkx as nx
from qwalk_clones import ctqw
from qwalk_clones.data import build_corpus, type1_clone, type2_clone, type3_clone, ast_signature, canonical
from qwalk_clones.graphs import ast_graph, LabelVocab, to_data
from qwalk_clones import kernels as K


def _cycle(n):
    return nx.to_numpy_array(nx.cycle_graph(n))


def test_mixing_matrix_is_doubly_stochastic_and_amm_rows_sum_to_one():
    A = nx.to_numpy_array(nx.path_graph(6)) ; H = ctqw.hamiltonian(A)
    M = ctqw.mixing_matrix(H, t=1.7)
    assert np.allclose(M.sum(0), 1) and np.allclose(M.sum(1), 1) and (M >= -1e-12).all()
    Mbar = ctqw.average_mixing_matrix(H)
    assert np.allclose(Mbar.sum(1), 1) and (Mbar >= -1e-12).all()
    U = ctqw.unitary(H, 0.9); assert np.allclose(U @ U.conj().T, np.eye(6))


def test_qjsd_of_graph_with_itself():
    # split states coincide -> divergence 0; +/- states dephase to orthogonal states -> divergence 1 bit
    A = _cycle(7)
    q_split, q_pm = ctqw.qjsd_composite(A, A)
    assert abs(q_split) < 1e-9 and abs(q_pm - 1.0) < 1e-9
    # a different graph: split divergence > 0 and +/- divergence < 1
    B = nx.to_numpy_array(nx.star_graph(6))
    s2, p2 = ctqw.qjsd_composite(A, B)
    assert s2 > 1e-3 and p2 < 1.0 - 1e-3


def test_wl_and_qjsd_kernels_on_isomorphic_graphs():
    src_a = "def f(xs):\n    s = 0\n    for x in xs:\n        s += x\n    return s\n"
    src_b = "def g(ys):\n    t = 0\n    for y in ys:\n        t += y\n    return t\n"
    vocab = LabelVocab()
    datas = [to_data("a", ast_graph(src_a), vocab), to_data("b", ast_graph(src_b), vocab)]
    reps = K.build_reps(datas, vocab, need={"wl", "bag", "ctqw_qjsd"})
    assert abs(K.wl_kernel(reps["a"], reps["b"]) - 1.0) < 1e-9
    assert abs(K.bag_kernel(reps["a"], reps["b"]) - 1.0) < 1e-9
    assert abs(K.wl_kernel(reps["a"], reps["a"]) - 1.0) < 1e-9
    ks, kp = K.qjsd_kernels(reps["a"], reps["b"])
    assert abs(ks - 1.0) < 1e-6 and abs(kp - 1.0) < 1e-6


def test_clone_generators_produce_valid_python_and_type1_keeps_ast():
    rng = random.Random(0)
    src = canonical("def f(xs):\n    out = []\n    for x in xs:\n        if x > 0:\n            out.append(x * 2)\n    return out\n")
    for _ in range(5):
        t1 = type1_clone(src, rng); compile(t1, "<t1>", "exec"); assert ast_signature(t1) == ast_signature(src)
        t2 = type2_clone(src, rng); compile(t2, "<t2>", "exec")
        t3 = type3_clone(src, rng); compile(t3, "<t3>", "exec")
    corpus = build_corpus(seed=0, clones_per_type=1)
    assert len(corpus) > 100 and all(f.clone_type in ("orig", "T1", "T2", "T3") for f in corpus)
