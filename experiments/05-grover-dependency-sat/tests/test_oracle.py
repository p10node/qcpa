"""Correctness of the CNF phase oracle, the Grover driver and the dependency encoding.

The central test is `test_oracle_flips_phase_of_exactly_the_satisfying_assignments`: it checks
the *full statevector* of one oracle application on a uniform superposition, basis state by basis
state, so a sign error or a dirty ancilla cannot hide behind a marginal probability.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from qcore import Circuit, available_backends, get_backend

from grover_deps.classical import brute_force, dpll_numpy, pysat_solve
from grover_deps.cnf import CNF
from grover_deps.deps import realistic_example, sized_instance
from grover_deps.grover import (bbht_expected_oracle_calls, grover_angle, optimal_iterations,
                                success_probability, theory_success_prob)
from grover_deps.oracle import apply_oracle, build_grover_circuit, mcx_ladder, qubit_budget
from grover_deps.resource import per_iteration_gate_report

BACKENDS = [b for b in ("numpy", "aer") if b in available_backends()]

TINY = {
    # 3 variables, mixed positive/negative literals, 2 solutions
    "toy3": CNF(3, [[1, 2], [-1, 3], [-2, -3]]),
    # 4 variables, a unit clause, a 3-literal clause, a unique solution
    "toy4": CNF(4, [[1, 2, 3], [-1, -2], [4], [-3, -4], [1, -4, 2]]),
    # 4 variables, unsatisfiable (M = 0): the oracle must flip nothing
    "toy4_unsat": CNF(4, [[1], [-1, 2], [-2], [3, 4]]),
}


def _oracle_amplitudes(be, cnf: CNF):
    """One oracle application on |s>|0..0>|->; returns {bitstring: (amp_out0, amp_out1)} and the
    total probability that leaked out of the ancillas-are-|0> subspace."""
    layout = qubit_budget(cnf)
    n, N = layout.n_vars, layout.total_qubits
    c = Circuit(N)
    for q in range(n):
        c.h(q)
    c.x(layout.output)
    c.h(layout.output)                      # phase-kickback ancilla in |->
    apply_oracle(c, cnf, layout)
    psi = be.statevector(c)
    amps = {}
    for code in range(2 ** n):
        base = code << (N - n)              # big-endian: qubit 0 is the MSB, output is the LSB
        amps[format(code, f"0{n}b")] = (psi[base], psi[base + 1])
    kept = sum(abs(a0) ** 2 + abs(a1) ** 2 for a0, a1 in amps.values())
    return amps, float(np.sum(np.abs(psi) ** 2) - kept)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("key", sorted(TINY))
def test_oracle_flips_phase_of_exactly_the_satisfying_assignments(backend, key):
    cnf = TINY[key]
    be = get_backend(backend, seed=0)
    amps, leaked = _oracle_amplitudes(be, cnf)
    assert leaked == pytest.approx(0.0, abs=1e-9), "ancillas were not returned to |0>"
    amp0 = 1.0 / math.sqrt(2 ** cnf.n_vars) / math.sqrt(2)
    for bits, (a0, a1) in amps.items():
        sign = -1.0 if cnf.is_satisfied_bitstring(bits) else 1.0
        assert a0 == pytest.approx(sign * amp0, abs=1e-9), f"{bits}: wrong phase on |out=0>"
        assert a1 == pytest.approx(-sign * amp0, abs=1e-9), f"{bits}: |-> ancilla disturbed"


@pytest.mark.parametrize("backend", BACKENDS)
def test_oracle_on_a_real_dependency_instance(backend):
    cnf, _, _ = realistic_example()
    be = get_backend(backend, seed=0)
    amps, leaked = _oracle_amplitudes(be, cnf)
    assert leaked == pytest.approx(0.0, abs=1e-9)
    flipped = {b for b, (a0, _) in amps.items() if a0.real < 0}
    expected = {b for b in amps if cnf.is_satisfied_bitstring(b)}
    assert flipped == expected
    assert len(expected) == 1, "the hand-written instance must have a unique resolution"


def test_mcx_ladder_is_a_multi_controlled_x():
    """Exhaustive truth table of the V-chain MCX on 4 controls, scratch restored to |0>."""
    be = get_backend("numpy", seed=0)
    k, scratch = 4, 2
    n = k + 1 + scratch
    controls, target = list(range(k)), k
    for code in range(2 ** k):
        c = Circuit(n)
        for q in range(k):
            if (code >> (k - 1 - q)) & 1:
                c.x(q)
        mcx_ladder(c, controls, target, list(range(k + 1, n)))
        psi = be.statevector(c)
        nz = np.flatnonzero(np.abs(psi) > 1e-9)
        assert len(nz) == 1
        out = format(int(nz[0]), f"0{n}b")
        assert out[:k] == format(code, f"0{k}b")
        assert out[target] == ("1" if code == 2 ** k - 1 else "0")
        assert out[k + 1:] == "0" * scratch


@pytest.mark.parametrize("backend", BACKENDS)
def test_grover_reaches_high_success_on_a_unique_solution_instance(backend):
    """M = 1 (a fully pinned resolution): P(success) after k_opt iterations must exceed 0.9."""
    cnf, _, _ = realistic_example()
    assert len(cnf.all_satisfying_assignments()) == 1
    be = get_backend(backend, seed=0)
    k_opt = optimal_iterations(cnf.n_vars, 1)
    assert k_opt == 6
    p = success_probability(be, cnf, k_opt)
    assert p > 0.9, f"P(success) = {p} after {k_opt} iterations"
    assert p == pytest.approx(theory_success_prob(cnf.n_vars, 1, k_opt), abs=1e-9)


def test_success_probability_matches_the_sin_squared_theory_curve():
    be = get_backend("numpy", seed=0)
    cnf = TINY["toy3"]
    M = len(cnf.all_satisfying_assignments())
    for k in range(0, optimal_iterations(cnf.n_vars, M) + 3):
        assert success_probability(be, cnf, k) == pytest.approx(
            theory_success_prob(cnf.n_vars, M, k), abs=1e-9)
    assert grover_angle(cnf.n_vars, M) == pytest.approx(math.asin(math.sqrt(M / 8)))


def test_unsatisfiable_instance_never_amplifies_anything():
    be = get_backend("numpy", seed=0)
    cnf = TINY["toy4_unsat"]
    assert brute_force(cnf).n_solutions == 0
    for k in (0, 1, 3):
        assert success_probability(be, cnf, k) == pytest.approx(0.0, abs=1e-12)


def test_realistic_example_agrees_with_pysat():
    cnf, prob, _ = realistic_example()
    bf = brute_force(cnf)
    ps = pysat_solve(cnf)
    dp = dpll_numpy(cnf)
    assert ps.sat is True and bf.sat is True and dp.sat is True
    assert cnf.is_satisfied(ps.solution)
    assert ps.solution == bf.solution == dp.solution   # unique solution, so all must agree
    chosen = {name.split("=")[0]: name.split("=")[1]
              for name, v in zip(cnf.var_names, ps.solution) if v == 1}
    assert chosen == {"app": "1.0", "web": "1.x", "json": "1.x", "plugin": "1.0"}


@pytest.mark.parametrize("n_vars", [4, 6, 8])
def test_sized_instances_agree_with_pysat_and_dpll(n_vars):
    for seed in range(3):
        cnf, _ = sized_instance(seed, n_vars)
        bf, ps, dp = brute_force(cnf), pysat_solve(cnf), dpll_numpy(cnf)
        assert bf.sat == ps.sat == dp.sat
        assert cnf.is_satisfied(ps.solution) and cnf.is_satisfied(dp.solution)
        assert bf.n_solutions == 2                     # root_versions = 2, nothing else is free


def test_grover_circuit_shape_and_qubit_accounting():
    cnf, _ = sized_instance(0, 8)
    layout = qubit_budget(cnf)
    c, _ = build_grover_circuit(cnf, 3)
    assert c.n_qubits == layout.total_qubits == cnf.n_vars + layout.pool_size + 1
    assert c.measured_qubits == list(range(cnf.n_vars))
    rep = per_iteration_gate_report(cnf)
    assert rep["t_count_per_iteration"] == 7 * rep["n_ccx_per_iteration"]
    # one iteration times 3, plus state preparation (H on vars, X+H on the kickback ancilla)
    assert len(c) == 3 * rep["n_gates_per_iteration"] + cnf.n_vars + 2 + cnf.n_vars


def test_bbht_expected_oracle_calls_is_near_the_sqrt_bound():
    import random
    est = bbht_expected_oracle_calls(8, 2, random.Random(0), reps=200)
    assert est["success_rate"] == 1.0
    assert 0.3 * est["sqrt_bound"] < est["mean_oracle_calls"] < 4 * est["sqrt_bound"]
