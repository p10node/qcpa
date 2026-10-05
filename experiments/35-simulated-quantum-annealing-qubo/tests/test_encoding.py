"""Encodings: penalty zero exactly on feasible states, energy = real objective on encoded feasible solutions, the QUBO
ground state is feasible and optimal (enumeration), repair always returns a feasible solution."""
import numpy as np
from sqa_qubo import data, baselines, metrics


def _all_states(n):
    idx = np.arange(2 ** n)
    return ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int8)


def _small():
    return [data.Assignment(3, 0), data.LinearOrdering(3, 1), data.SetCover(6, 4, 0, p=0.3, max_qubits=14), data.MaxCut(8, 0)]


def test_penalty_zero_iff_feasible():
    for inst in _small():
        X = _all_states(inst.n_qubits)
        pen = inst.penalty_batch(X); feas = inst.feasible_batch(X)
        zero = np.isclose(pen, 0)
        assert np.all(feas[zero]), inst.name                                  # zero penalty -> feasible
        if isinstance(inst, data.SetCover):                                    # slack: every cover has a zero-penalty slack
            xs = X[:, :inst.N]
            for x in {tuple(r) for r in xs[feas]}:
                assert np.isclose(inst.penalty(inst.encode(np.array(x, bool))), 0)
        else:
            assert np.array_equal(zero, feas), inst.name
        assert np.allclose(pen, [inst.penalty(x) for x in X[:64]] + list(pen[64:]))


def test_energy_equals_objective_on_feasible():
    rng = np.random.default_rng(0)
    for inst in _small() + [data.make(f, s, 0) for f, s in [("assignment", 6), ("ordering", 6), ("setcover", (20, 15)), ("maxcut", 16)]]:
        for _ in range(20):
            sol = inst.repair(rng.integers(0, 2, inst.n_qubits), rng)
            x = inst.encode(sol)
            assert inst.feasible(x)
            e = inst.qubo.energy(x)
            obj = inst.objective(sol)
            assert np.isclose(e, obj if inst.sense == "min" else -obj), inst.name
            assert np.isclose(inst.raw_objective(x), obj)


def test_audit_ground_state_feasible_and_optimal():
    for inst in _small() + data.audit_instances([0])[:3]:
        ex = baselines.exact(inst)
        a = metrics.audit(inst, ex["opt"], max_qubits=20)
        assert a["ground_energy_equals_opt"] and a["all_minimisers_feasible"] and a["all_minimisers_optimal"], a


def test_repair_returns_feasible():
    rng = np.random.default_rng(1)
    for f, s in [("assignment", 6), ("ordering", 5), ("setcover", (40, 25)), ("maxcut", 16)]:
        inst = data.make(f, s, 1)
        for _ in range(30):
            sol = inst.repair(rng.integers(0, 2, inst.n_qubits), rng)
            assert inst.feasible(inst.encode(sol))


def test_local_search_preserves_feasibility_and_exact_is_best():
    rng = np.random.default_rng(2)
    for f, s in [("assignment", 6), ("ordering", 5), ("setcover", (20, 15)), ("maxcut", 16)]:
        inst = data.make(f, s, 0)
        opt = baselines.exact(inst)["opt"]
        for _ in range(5):
            sol, _ = baselines.local_search(inst, baselines.random_solution(inst, rng))
            assert inst.feasible(inst.encode(sol))
            v = inst.objective(sol)
            assert (v >= opt - 1e-9) if inst.sense == "min" else (v <= opt + 1e-9)


def test_maxcut_milp_matches_bruteforce():
    for seed in range(2):
        inst = data.MaxCut(18, seed)
        bf = baselines.exact(inst)
        ilp = baselines.exact(inst, force_milp=True)
        assert bf["method"].startswith("brute") and ilp["method"] == "HiGHS MILP" and ilp["optimal"]
        assert bf["opt"] == ilp["opt"]
