import numpy as np
import pytest
from qcore import Circuit, Hamiltonian, get_backend, available_backends
from qcore.bench import random_layered_circuit

SIM = [b for b in available_backends() if b not in ("ibm",)]
NONCLIFF = [b for b in SIM if b != "stim"]


def bell():
    return Circuit(2).h(0).cx(0, 1)


@pytest.mark.parametrize("name", SIM)
def test_bell_counts(name):
    be = get_backend(name, seed=1)
    r = be.run(bell().copy().measure_all(), shots=500)
    assert set(r.counts) <= {"00", "11"}
    assert abs(r.counts.get("00", 0) - 250) < 80


@pytest.mark.parametrize("name", SIM)
def test_endianness(name):
    """X on qubit 0 only -> bitstring '10' (qubit-ordered), statevector index 0b10 = 2."""
    be = get_backend(name, seed=1)
    c = Circuit(2).x(0)
    r = be.run(c.copy().measure_all(), shots=10)
    assert r.counts == {"10": 10}
    psi = be.statevector(c)
    assert abs(psi[2]) == pytest.approx(1.0)


@pytest.mark.parametrize("name", NONCLIFF)
def test_statevector_agrees_with_numpy(name):
    ref = get_backend("numpy")
    be = get_backend(name)
    for seed in range(3):
        c = random_layered_circuit(5, 4, seed)
        # add every gate type once
        c.t(0).tdg(1).s(2).sdg(3).sx(4).p(0.3, 0).cz(0, 1).cy(1, 2).swap(2, 3).crx(0.4, 3, 4).cry(0.5, 0, 2)
        c.crz(0.6, 1, 3).cp(0.7, 2, 4).rxx(0.8, 0, 1).ryy(0.9, 1, 2).rzz(1.0, 2, 3).ccx(0, 1, 2).cswap(2, 3, 4)
        a, b = ref.statevector(c), be.statevector(c)
        # compare up to global phase
        k = np.argmax(np.abs(a)); phase = b[k] / a[k]
        assert np.allclose(a * phase, b, atol=1e-6), name


@pytest.mark.parametrize("name", NONCLIFF)
def test_expval_exact_and_shots(name):
    be = get_backend(name, seed=3)
    c = Circuit(3).h(0).cx(0, 1).ry(0.7, 2).rzz(0.4, 1, 2)
    H = Hamiltonian([(1.0, "ZZI"), (0.5, "IXY"), (-0.3, "XII"), (0.2, "III"), (0.7, "IIZ")])
    exact = be.expval(c, H)
    ref = get_backend("numpy").expval(c, H)
    assert exact == pytest.approx(ref, abs=1e-6)
    est = be.expval(c, H, shots=20000)
    assert est == pytest.approx(ref, abs=0.05)


def test_hamiltonian_maxcut_bruteforce():
    import networkx as nx
    g = nx.cycle_graph(5)
    H = Hamiltonian.maxcut(g)
    e, b = H.ground_state_bruteforce()
    assert e == pytest.approx(-4.0)   # max cut of C5 = 4


def test_qubo_roundtrip():
    from qcore.qubo import QUBO
    rng = np.random.default_rng(0)
    Q = np.triu(rng.normal(size=(6, 6)))
    q = QUBO(Q, 0.3)
    H = q.to_hamiltonian()
    e_bf, x = q.bruteforce()
    e_H, b = H.ground_state_bruteforce()
    assert e_bf == pytest.approx(e_H, abs=1e-9)
    assert H.energy_of_bitstring("".join(map(str, x))) == pytest.approx(e_bf, abs=1e-9)


def test_stim_clifford_only():
    if "stim" not in SIM:
        pytest.skip()
    be = get_backend("stim")
    with pytest.raises(ValueError):
        be.statevector(Circuit(1).t(0))
    psi = be.statevector(Circuit(2).h(0).cx(0, 1))
    assert np.allclose(np.abs(psi) ** 2, [0.5, 0, 0, 0.5])


def test_qasm2_export():
    s = Circuit(2).h(0).cx(0, 1).rz(0.5, 1).measure_all().to_qasm2()
    assert "OPENQASM 2.0" in s and "cx q[0],q[1];" in s and "measure q[1] -> c[1];" in s


# --------------------------------------------------------------------- density matrix backend
def _phase_align(a, b):
    k = int(np.argmax(np.abs(a)))
    return a * (b[k] / a[k])


def test_density_matches_pure_state_backends():
    from qcore.ir import Circuit as C
    dm, ref = get_backend("density"), get_backend("numpy")
    c = C(3).h(0).cx(0, 1).ry(0.7, 2).rzz(0.4, 1, 2).t(0).cswap(0, 1, 2).crx(0.3, 2, 0)
    assert np.allclose(dm.probabilities(c), ref.probabilities(c), atol=1e-12)
    assert np.allclose(_phase_align(dm.statevector(c), ref.statevector(c)), ref.statevector(c), atol=1e-10)
    H = Hamiltonian([(1.0, "ZZI"), (0.5, "IXY"), (-0.3, "XII"), (0.2, "III")])
    assert dm.expval(c, H) == pytest.approx(ref.expval(c, H), abs=1e-10)
    assert dm.purity(c) == pytest.approx(1.0, abs=1e-10)


def test_density_reset_and_mid_circuit_measurement():
    from qcore.ir import Circuit as C
    dm = get_backend("density", seed=0)
    bell = C(2).h(0).cx(0, 1)
    # reset qubit 0 of a Bell state -> maximally mixed on qubit 1, purity 1/2
    c = bell.copy().reset(0)
    assert dm.purity(c) == pytest.approx(0.5, abs=1e-12)
    assert np.allclose(dm.probabilities(c), [0.5, 0.5, 0, 0], atol=1e-12)
    # measuring one half of a Bell pair decoheres it into a classical mixture
    m = bell.copy(); m.add("measure", 0)
    rho = dm.density_matrix(m)
    assert np.allclose(np.real(np.diag(rho)), [0.5, 0, 0, 0.5], atol=1e-12)
    assert dm.purity(m) == pytest.approx(0.5, abs=1e-12)
    # reduced state of one qubit of a Bell pair is maximally mixed
    assert np.allclose(dm.reduced(bell, [1]), np.eye(2) / 2, atol=1e-12)
    # statevector() follows the base-class contract and strips measurements, so it still works here
    assert np.allclose(np.abs(dm.statevector(m)) ** 2, [0.5, 0, 0, 0.5], atol=1e-12)
    # but a genuinely mixed state (reset entangles the traced-out qubit) has no statevector
    with pytest.raises(ValueError):
        dm.statevector(c)


def test_density_noise_channels():
    from qcore.ir import Circuit as C
    from qcore import NoiseModel
    from qcore.noise import depolarizing, amplitude_damping, phase_damping, thermal_relaxation, kraus_is_cptp
    for kr in (depolarizing(0.1, 1), depolarizing(0.05, 2), amplitude_damping(0.3),
               phase_damping(0.2), thermal_relaxation(50e-6, 70e-6, 300e-9)):
        assert kraus_is_cptp(kr)
    bell = C(2).h(0).cx(0, 1)
    p_prev = 1.0
    for p in (0.0, 0.01, 0.1):
        be = get_backend("density", noise=NoiseModel.depolarizing_model(p), seed=1)
        pur = be.purity(bell)
        assert pur <= p_prev + 1e-12
        p_prev = pur
        assert np.trace(be.density_matrix(bell)).real == pytest.approx(1.0, abs=1e-10)
    # fully depolarising 2-qubit noise gives the maximally mixed state
    be = get_backend("density", noise=NoiseModel(two_qubit=depolarizing(1.0, 2)), seed=1)
    assert np.allclose(be.probabilities(bell), 0.25, atol=1e-12)
    # amplitude damping drives |1> to |0>
    be = get_backend("density", noise=NoiseModel(one_qubit=amplitude_damping(1.0)), seed=1)
    assert np.allclose(be.probabilities(C(1).x(0)), [1.0, 0.0], atol=1e-12)
    # readout error flips sampled bits
    be = get_backend("density", noise=NoiseModel(readout=1.0), seed=1)
    assert be.run(C(1).measure_all(), shots=64).counts == {"1": 64}
