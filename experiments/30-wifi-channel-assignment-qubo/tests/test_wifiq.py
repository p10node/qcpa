import numpy as np
from wifiq.model import floor_instance, enumerate_optimum, Instance
from wifiq.solvers import first_fit, dsatur_greedy, local_search, exact_ilp, random_assign
from wifiq.qubo_model import build_qubo, decode, audit


def test_options_respect_bonding_alignment_and_overlap():
    rng = np.random.default_rng(0); inst = floor_instance(5, rng, S=8)
    for i in range(inst.n):
        w = int(inst.widths[i])
        assert all(a % w == 0 and a + w <= 8 for a in inst.options(i))
    inst.widths[:] = [4, 2, 1, 1, 4]
    assert inst.overlap(0, 0, 1, 2) == 2 and inst.overlap(0, 0, 1, 4) == 0 and inst.overlap(2, 3, 4, 0) == 1


def test_exact_matches_enumeration_and_qubo_energy():
    rng = np.random.default_rng(1)
    for band, S in (("2.4ghz", 3), ("5ghz", 8)):
        inst = floor_instance(6, rng, band=band, S=S)
        opt, ass = enumerate_optimum(inst)
        ex, info = exact_ilp(inst); assert info["optimal"] and abs(inst.interference(ex) - opt) < 1e-9
        q, var, meta = build_qubo(inst)
        x = np.zeros(q.n)
        for k, (i, a) in enumerate(var):
            if ass[i] == a:
                x[k] = 1
        assert abs(q.energy(x) - opt) < 1e-9
        for f in (first_fit, dsatur_greedy):
            asg, _ = f(inst); assert inst.is_valid(asg) and inst.interference(asg) >= opt - 1e-9
        ls, _ = local_search(inst, dsatur_greedy(inst)[0], rng, iters=300); assert inst.is_valid(ls)


def test_decode_repairs_invalid_bits():
    rng = np.random.default_rng(2); inst = floor_instance(6, rng, S=8)
    q, var, meta = build_qubo(inst)
    asg, ok = decode(np.zeros(q.n), var, inst); assert not ok and inst.is_valid(asg)
    asg, ok = decode(np.ones(q.n), var, inst); assert not ok and inst.is_valid(asg)


def test_audit_on_small_24ghz():
    rng = np.random.default_rng(3); inst = floor_instance(6, rng, band="2.4ghz")
    opt, _ = enumerate_optimum(inst); q, var, meta = build_qubo(inst)
    a = audit(inst, q, var, opt); assert a["global_argmin_one_hot"] and a["global_argmin_is_optimal"]
