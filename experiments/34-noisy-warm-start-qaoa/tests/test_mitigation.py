import numpy as np
import networkx as nx
import pytest
from qcore import Circuit, Hamiltonian, get_backend
from qcore.ir import GATE_SPEC, gate_matrix

from noisy_wsqaoa.mitigation import (inverse_circuit, fold_global, zne, zne_weights, apply_readout, invert_readout)
from noisy_wsqaoa.noise_eval import gate_probabilities
from noisy_wsqaoa.qaoa import qaoa_circuit
from noisy_wsqaoa.classical import warm_vector

UNITARY_GATES = [g for g in GATE_SPEC if g not in ("measure", "reset")]


def circuit_unitary(c: Circuit) -> np.ndarray:
    n = c.n_qubits; U = np.eye(2 ** n, dtype=complex)
    for g in c.gates:
        # embed the gate (big-endian, qubit 0 most significant) by acting on the columns of U as states
        t = U.reshape([2] * n + [2 ** n]); k = len(g.qubits)
        G = gate_matrix(g).reshape([2] * (2 * k))
        t = np.tensordot(G, t, axes=(list(range(k, 2 * k)), list(g.qubits)))
        t = np.moveaxis(t, list(range(k)), list(g.qubits))
        U = t.reshape(2 ** n, 2 ** n)
    return U


def random_circuit(n, n_gates, rng):
    c = Circuit(n)
    for _ in range(n_gates):
        name = UNITARY_GATES[rng.integers(len(UNITARY_GATES))]
        nq, npar = GATE_SPEC[name]
        if nq > n:
            continue
        qs = [int(q) for q in rng.choice(n, nq, replace=False)]
        c.add(name, *qs, params=list(rng.uniform(-np.pi, np.pi, npar)))
    return c


def test_inverse_is_exact_for_every_gate_type():
    rng = np.random.default_rng(1)
    for _ in range(5):
        c = random_circuit(4, 60, rng)
        U = circuit_unitary(c); Ui = circuit_unitary(inverse_circuit(c))
        M = Ui @ U
        phase = M[0, 0] / abs(M[0, 0])          # exact up to a global phase (only sx -> rx(-pi/2) introduces one)
        np.testing.assert_allclose(M / phase, np.eye(16), atol=1e-10)
        np.testing.assert_allclose(Ui, phase * U.conj().T, atol=1e-10)


def test_inverse_exact_including_phase_without_sx():
    rng = np.random.default_rng(2)
    c = random_circuit(3, 80, rng)
    c = Circuit(3, [g for g in c.gates if g.name != "sx"])
    np.testing.assert_allclose(circuit_unitary(inverse_circuit(c)) @ circuit_unitary(c), np.eye(8), atol=1e-10)


def test_folding_preserves_ideal_unitary_and_scales_gate_count():
    g = nx.random_regular_graph(3, 6, seed=3); H = Hamiltonian.maxcut(g)
    c = qaoa_circuit(H, [0.4, 0.7], [0.5, 0.2], warm=warm_vector(np.array([1, 0, 1, 0, 1, 0])))
    for s in (3, 5):
        f = fold_global(c, s)
        assert len(f.gates) == s * len(c.gates)
        np.testing.assert_allclose(circuit_unitary(f), circuit_unitary(c), atol=1e-10)
    with pytest.raises(ValueError):
        fold_global(c, 2)


def test_zne_weights():
    np.testing.assert_allclose(zne_weights([1, 3, 5], "richardson"), [15 / 8, -5 / 4, 3 / 8])
    np.testing.assert_allclose(zne_weights([1, 3, 5], "linear"), [13 / 12, 4 / 12, -5 / 12])
    for m in ("linear", "richardson"):
        assert abs(zne([2.0, 2.0, 2.0], [1, 3, 5], m) - 2.0) < 1e-12       # constant -> itself
    assert abs(zne([1 - 0.1, 1 - 0.3, 1 - 0.5], [1, 3, 5], "linear") - 1.0) < 1e-12   # exact on a straight line
    assert abs(zne([1 + 0.1 + 0.01, 1 + 0.3 + 0.09, 1 + 0.5 + 0.25], [1, 3, 5], "richardson") - 1.0) < 1e-12


def test_zne_at_zero_noise_returns_noiseless_value():
    g = nx.random_regular_graph(3, 6, seed=4); H = Hamiltonian.maxcut(g)
    c = qaoa_circuit(H, [0.6], [0.4])
    E = H.diagonal()
    ideal = float(np.abs(get_backend("numpy").statevector(c)) ** 2 @ E)
    for impl in ("fast", "qcore"):
        # the zero-noise branch reuses scale 1, so also simulate the folded circuits explicitly through the density backend
        from noisy_wsqaoa.density_fast import make_density_backend
        be = make_density_backend(impl, None)
        vals = [float(np.real(np.diag(be.density_matrix(fold_global(c, s)))) @ E) for s in (1, 3, 5)]
        for m in ("linear", "richardson"):
            assert abs(zne(vals, [1, 3, 5], m) - ideal) < 1e-10
    probs, purity = gate_probabilities(c, 0.0, [1, 3, 5])
    assert abs(purity - 1) < 1e-10
    for s in (1, 3, 5):
        assert abs(probs[s] @ E - ideal) < 1e-10


def test_zne_improves_on_raw_under_weak_noise():
    g = nx.random_regular_graph(3, 6, seed=5); H = Hamiltonian.maxcut(g)
    c = qaoa_circuit(H, [0.6], [0.4]); E = H.diagonal()
    ideal = float(np.abs(get_backend("numpy").statevector(c)) ** 2 @ E)
    probs, _ = gate_probabilities(c, 1e-3, [1, 3, 5])
    vals = [probs[s] @ E for s in (1, 3, 5)]
    assert abs(zne(vals, [1, 3, 5], "richardson") - ideal) < 0.1 * abs(vals[0] - ideal)


def test_readout_inversion_recovers_exact_probabilities():
    rng = np.random.default_rng(6); n = 5
    p = rng.dirichlet(np.ones(2 ** n))
    for p01, p10 in [(0.02, 0.02), (0.05, 0.01)]:
        noisy = apply_readout(p, p01, p10, n)
        assert abs(noisy.sum() - 1) < 1e-12 and not np.allclose(noisy, p)
        np.testing.assert_allclose(invert_readout(noisy, p01, p10, n, clip=False), p, atol=1e-12)
        np.testing.assert_allclose(invert_readout(noisy, p01, p10, n, clip=True), p, atol=1e-12)


def test_readout_matches_qcore_sampler_statistics():
    """apply_readout reproduces the bit-flip readout that qcore's density backend applies in run()."""
    from qcore import NoiseModel
    c = Circuit(3).x(0).h(1)
    be = get_backend("density", noise=NoiseModel(readout=0.1), seed=0)
    counts = be.run(c.copy().measure_all(), shots=200_000).counts
    emp = np.zeros(8)
    for b, k in counts.items():
        emp[int(b, 2)] = k / 200_000
    exact = apply_readout(get_backend("density").probabilities(c), 0.1, 0.1, 3)
    np.testing.assert_allclose(emp, exact, atol=5e-3)
