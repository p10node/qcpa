import itertools
import numpy as np
from coldq.model import make_instance, Instance
from coldq.solvers import greedy, popularity, exact_ilp, local_search, enumerate_optimum, sb_minimize, evt_estimate, qubo_to_ising
from coldq.qubo_model import build_qubo, decode, raw_set, audit


def test_surrogate_is_second_order_inclusion_exclusion():
    rng = np.random.default_rng(0); inst = make_instance(300, 10, 3, rng)
    a, o = inst.audiences()
    for S in itertools.combinations(range(10), 3):
        ie2 = a[list(S)].sum() - sum(o[i, j] for i, j in itertools.combinations(S, 2))
        assert abs(inst.surrogate(S) - ie2) < 1e-12
        assert inst.coverage(S) <= a[list(S)].sum() + 1e-12          # union <= sum
    q, meta = build_qubo(inst)
    for S in itertools.combinations(range(10), 3):
        x = np.zeros(10); x[list(S)] = 1
        assert abs(q.energy(x) + inst.surrogate(S)) < 1e-9             # energy = -surrogate on feasible sets


def test_exact_matches_enumeration_and_greedy_bound():
    rng = np.random.default_rng(1); inst = make_instance(400, 14, 4, rng)
    opt, S = enumerate_optimum(inst); ex, info = exact_ilp(inst)
    assert info["optimal"] and abs(inst.coverage(ex) - opt) < 1e-9
    g, _ = greedy(inst); assert inst.coverage(g) >= (1 - 1 / np.e) * opt - 1e-9 and len(g) == 4
    p, _ = popularity(inst); assert len(p) == 4
    ls, _ = local_search(inst, g, rng, iters=50); assert len(set(ls)) == 4


def test_decode_repairs_cardinality():
    rng = np.random.default_rng(2); inst = make_instance(300, 12, 3, rng)
    S, ok = decode(np.zeros(12), inst); assert not ok and len(S) == 3
    S, ok = decode(np.ones(12), inst); assert not ok and len(S) == 3
    x = np.zeros(12); x[[1, 4, 7]] = 1; S, ok = decode(x, inst); assert ok and S == [1, 4, 7]


def test_sb_and_evt():
    rng = np.random.default_rng(3); inst = make_instance(300, 12, 3, rng)
    q, meta = build_qubo(inst); r = sb_minimize(q.Q, q.offset, R=32, n_steps=300)
    assert r["all_x"].shape == (32, 12)
    E = q.to_hamiltonian().diagonal(); emin = E.min()
    ev = evt_estimate(r["all_energy"]); assert ev["dannenbring"] <= ev["sample_min"] + 1e-9 and ev["m"] == 32
    h, J, c = qubo_to_ising(q.Q, q.offset); x = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0]); s = 1 - 2 * x
    assert abs(q.energy(x) - (s @ np.triu(J, 1) @ s + h @ s + c)) < 1e-9
    assert emin <= r["energy"] + 1e-9
