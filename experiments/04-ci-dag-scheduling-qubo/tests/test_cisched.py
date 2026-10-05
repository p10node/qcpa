import itertools
import numpy as np
import networkx as nx
from cisched.instances import pipelines, topcuoglu, RUNNER_COST
from cisched.schedule import Schedule, evaluate, fifo_default, heft, local_search, list_schedule, critical_path_lb, upward_rank
from cisched.exact import milp_continuous, milp_discrete
from cisched.windows import windows
from cisched.qubo_model import build_qubo, decode, to_schedule, repair, audit


def _small():
    rng = np.random.default_rng(0)
    return {p.name: p for p in pipelines(rng)}


def test_instances_are_dags_with_compatible_machines():
    rng = np.random.default_rng(1)
    for inst in pipelines(rng) + [topcuoglu(12, rng), topcuoglu(30, rng, alpha=0.5, pool="std")]:
        assert nx.is_directed_acyclic_graph(inst.graph())
        for j in range(inst.J):
            assert inst.compatible(j), f"{inst.name} job {j} has no compatible machine"
        assert np.all(inst.dur[np.isfinite(inst.dur)] >= 1)


def test_evaluate_detects_violations():
    inst = _small()["chain3"]
    h, _ = heft(inst); assert evaluate(inst, h)["valid"]
    bad = Schedule(np.zeros(3), h.machine.copy())            # everything at t = 0 violates precedence
    assert not evaluate(inst, bad)["valid"]
    bad2 = Schedule(h.start.copy(), h.machine.copy()); bad2.machine[:] = inst.compatible(0)[0]; bad2.start[:] = 0
    assert evaluate(inst, bad2)["violations"] >= 1


def test_schedulers_valid_and_heft_not_worse_than_lower_bound():
    rng = np.random.default_rng(2)
    for inst in pipelines(rng) + [topcuoglu(10, rng)]:
        lb = critical_path_lb(inst)
        for fn in (fifo_default, heft, lambda I: local_search(I, iters=100, restarts=1)):
            s, _ = fn(inst)
            e = evaluate(inst, s)
            assert e["valid"], (inst.name, fn)
            assert e["makespan"] >= lb - 1e-9
            assert e["cost"] > 0


def test_milp_continuous_matches_bruteforce_on_chain_and_diamond():
    P = _small()
    for name in ("chain3", "diamond4"):
        inst = P[name]
        s, info = milp_continuous(inst)
        assert info["optimal"] and evaluate(inst, s)["valid"]
        # brute force: every machine assignment x every topological priority (small)
        best = float("inf")
        compat = [inst.compatible(j) for j in range(inst.J)]
        for mach in itertools.product(*compat):
            for perm in itertools.permutations(range(inst.J)):
                prio = np.zeros(inst.J); prio[list(perm)] = np.arange(inst.J)[::-1]
                sc = list_schedule(inst, prio, list(mach))
                best = min(best, evaluate(inst, sc)["makespan"])
        assert abs(evaluate(inst, s)["makespan"] - best) < 1e-9


def test_discrete_milp_and_qubo_agree_and_audit_passes():
    inst = _small()["fanout5"].rescale(5)
    T = int(np.ceil(evaluate(inst, heft(inst)[0])["makespan"])) + 1
    sd, info = milp_discrete(inst, T); assert info["optimal"]
    opt = evaluate(inst, sd)["makespan"]
    for enc in ("sink", "makespan"):
        q, var, meta = build_qubo(inst, T, enc)
        a = audit(inst, q, var, meta, opt, max_qubits=22)      # 28 qubits: one-hot enumeration only
        assert a["onehot_argmin_is_optimal"] and a["energy_equals_objective"]
        assert abs(a["onehot_min_energy"] - opt) < 1e-9
        assert a["n_optimal_schedules"] >= 1
    # tight horizon: 15/16 qubits, full 2^n audit
    T0 = T - 1
    sd0, _ = milp_discrete(inst, T0); opt0 = evaluate(inst, sd0)["makespan"]
    for enc in ("sink", "makespan"):
        q, var, meta = build_qubo(inst, T0, enc)
        a = audit(inst, q, var, meta, opt0)
        assert a["global_argmin_feasible"] and a["global_argmin_is_optimal"] and abs(a["global_min_energy"] - opt0) < 1e-9


def test_windows_contain_heft_schedule_and_repair_is_feasible():
    inst = _small()["web-app"].rescale(5)
    h, _ = heft(inst); T = int(np.ceil(evaluate(inst, h)["makespan"]))
    W = windows(inst, T)
    for j in range(inst.J):
        assert int(h.start[j]) in W[(j, int(h.machine[j]))]
    q, var, meta = build_qubo(inst, T, "sink")
    rng = np.random.default_rng(0)
    for _ in range(5):
        st, mc, ok, y = decode(rng.integers(0, 2, q.n), var, inst.J)
        assert evaluate(inst, repair(inst, st, mc))["valid"]
