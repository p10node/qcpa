import numpy as np
from fuzzmin.targets import targets
from fuzzmin.tracer import grow_corpus, trace_edges
from fuzzmin.instance import from_coverage, reduce_instance, lift, Instance
from fuzzmin.solvers import afl_cmin, greedy, exact_ilp, enumerate_optima, sb_minimize, repair, qubo_to_ising, ising_energy, diversity
from fuzzmin.qubo_model import build_qubo, audit, decode


def _tiny():
    # 5 edges, 6 seeds; optimum = 2 seeds ({0,1}, {0,2}, {5,1}, {5,2}); every cover covers edge 4 twice
    A = np.array([[1, 0, 0, 1, 0, 1],
                  [1, 0, 0, 0, 1, 1],
                  [0, 1, 1, 1, 0, 0],
                  [0, 1, 1, 0, 1, 0],
                  [1, 1, 1, 0, 0, 1]], dtype=bool)
    return Instance("tiny", A, np.array([10, 20, 30, 40, 50, 5.0]), np.arange(6), np.arange(5), [])


def test_tracer_edges_deterministic_and_target_specific():
    t = targets()[0]
    e1 = trace_edges(t, t.seeds[0]); e2 = trace_edges(t, t.seeds[0]); e3 = trace_edges(t, b"not toml = = =")
    assert e1 == e2 and len(e1) > 10 and e3 != e1
    assert all("tomllib" in e[0] for e in e1)


def test_exact_and_reduction_agree_on_tiny_and_random():
    inst = _tiny()
    xe, ie = exact_ilp(inst); assert ie["optimal"] and inst.covers(xe) and inst.count(xe) == 2
    red = reduce_instance(inst)
    xr, _ = exact_ilp(red); xl = lift(red, xr, inst.N)
    assert inst.covers(xl) and inst.count(xl) == 2
    rng = np.random.default_rng(0)
    for _ in range(5):
        A = rng.random((12, 20)) < 0.25
        A[:, 0] |= ~A.any(axis=1)                       # make every edge coverable
        inst = Instance("r", A, rng.integers(1, 100, 20).astype(float), np.arange(20), np.arange(12), [])
        for weighted in (False, True):
            xe, _ = exact_ilp(inst, weighted); red = reduce_instance(inst, weighted); xr, _ = exact_ilp(red, weighted); xl = lift(red, xr, inst.N)
            assert inst.covers(xl)
            f = inst.size if weighted else inst.count
            assert abs(f(xl) - f(xe)) < 1e-9


def test_baselines_are_covers_and_greedy_not_better_than_exact():
    rng = np.random.default_rng(1)
    for t in targets()[:3]:
        seeds, covs = grow_corpus(t, 60, rng)
        inst = from_coverage(t.name, covs, [len(s) for s in seeds])
        xa, _ = afl_cmin(inst); xg, _ = greedy(inst); xe, _ = exact_ilp(inst)
        assert inst.covers(xa) and inst.covers(xg) and inst.covers(xe)
        assert inst.count(xe) <= inst.count(xg) <= inst.count(xa) + 5


def test_ising_conversion_and_sb_finds_tiny_optimum():
    rng = np.random.default_rng(2)
    Q = np.triu(rng.normal(size=(7, 7))); h, J, c = qubo_to_ising(Q, 0.5)
    for _ in range(30):
        x = rng.integers(0, 2, 7); s = 1 - 2 * x
        assert abs(x @ Q @ x + 0.5 - ising_energy(h, J, c, s)) < 1e-9
    inst = _tiny()
    q, meta = build_qubo(inst, "slack")
    r = sb_minimize(q.Q, q.offset, R=64, n_steps=600, seed=0)
    x = decode(r["x"], inst)
    assert inst.covers(x) and inst.count(x) == 2


def test_audit_slack_vs_exactly_one_on_tiny():
    inst = _tiny(); opt = 2
    q, _ = build_qubo(inst, "slack"); a = audit(inst, q, "slack", opt)
    assert a["global_argmin_is_cover"] and a["global_argmin_is_optimal"] and a["energy_equals_objective_at_best_cover"]
    q1, _ = build_qubo(inst, "exactly-one"); a1 = audit(inst, q1, "exactly-one", opt)
    # edge 4 is covered by seeds 0,1,2: any 2-cover covers some edge twice -> exactly-one penalises the optimum
    assert a1["min_energy_over_covers"] > opt
    opts, io = enumerate_optima(inst, max_k=10)
    assert io["complete"] and io["n"] == 4
    d = diversity(inst, opts[0]); assert 0 <= d["jaccard"] <= 1


def test_repair_produces_cover():
    inst = _tiny()
    x, ch = repair(inst, np.zeros(6, bool)); assert inst.covers(x)
    x, ch = repair(inst, np.ones(6, bool)); assert inst.covers(x) and inst.count(x) <= 3
