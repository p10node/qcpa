"""Encoding tests: Hamiltonian conversion, HF reference, ansatz structure, gradients."""
import numpy as np
import pytest
from openfermion.ops import FermionOperator
from openfermion.transforms import jordan_wigner

from qcore import Circuit, get_backend
from qcore.hamiltonian import _P

from vqe_mol.ansatz import (double_excitation_terms, excitation_lists, hardware_efficient,
                            hf_circuit, pauli_exp, single_excitation_terms, uccsd)
from vqe_mol.molecules import H2_EQUILIBRIUM, build_molecule, to_qcore
from vqe_mol.vqe import energy_fn, parameter_shift_grad, shift_rule_points

# Reference values: pyscf FCI / RHF, STO-3G.
H2_FCI_EQUILIBRIUM = -1.1372701746609


def _dense(pauli_string: str) -> np.ndarray:
    out = np.array([[1.0]], dtype=complex)
    for c in pauli_string:
        out = np.kron(out, _P[c])
    return out


def test_to_qcore_reproduces_h2_ground_state_energy():
    point = build_molecule("H2", H2_EQUILIBRIUM)
    assert point.n_qubits == 4 and point.n_electrons == 2
    assert point.hamiltonian.n_qubits == 4
    assert point.hamiltonian.eigmin() == pytest.approx(H2_FCI_EQUILIBRIUM, abs=1e-8)
    # the qubit Hamiltonian is the full STO-3G space, so it must match pyscf's FCI
    assert point.e_fci_full == pytest.approx(H2_FCI_EQUILIBRIUM, abs=1e-8)
    assert point.e_exact == pytest.approx(point.e_fci_full, abs=1e-9)


def test_to_qcore_term_keys_map_to_qubit_indices():
    from openfermion.ops import QubitOperator
    H = to_qcore(QubitOperator("X0 Z2", 1.5) + QubitOperator("", -0.25), 4)
    assert H.n_qubits == 4
    assert {(t.coef, t.paulis) for t in H.terms} == {(1.5, "XIZI"), (-0.25, "IIII")}


@pytest.mark.parametrize("name,bond", [("H2", H2_EQUILIBRIUM), ("LiH", 1.5949)])
def test_hf_state_energy_equals_pyscf_scf_energy(name, bond):
    point = build_molecule(name, bond)
    backend = get_backend("numpy", seed=0)
    hf = hf_circuit(point.n_qubits, point.n_electrons)
    assert backend.expval(hf, point.hamiltonian) == pytest.approx(point.e_hf, abs=1e-8)


def test_lih_active_space_is_six_qubits_and_keeps_sigma_orbitals():
    point = build_molecule("LiH", 1.5949)
    assert point.n_qubits == 6 and point.n_electrons == 2
    assert point.occupied_indices == (0,)          # Li 1s frozen
    assert point.active_indices == (1, 2, 5)       # sigma manifold; the pi pair (3, 4) is dropped
    # the active space must be below the full-space FCI in correlation but well below HF
    assert point.e_hf > point.e_exact > point.e_fci_full


def test_parameter_counts_and_circuit_structure():
    for n in (4, 6):
        for layers in (1, 2, 4):
            a = hardware_efficient(n, layers, n_electrons=2)
            assert a.n_params == 2 * n * (layers + 1)
            stats = a.stats()
            assert stats["n_cx"] == layers * (n - 1)
            assert np.all(a.shift_orders == 1)
    a = uccsd(4, 2)
    assert a.meta["n_singles"] == 2 and a.meta["n_doubles"] == 1 and a.n_params == 3
    assert np.all(a.shift_orders == 2)
    singles, doubles = excitation_lists(6, 2)
    assert singles == [(0, 2), (0, 4), (1, 3), (1, 5)]
    assert doubles == [(0, 1, 2, 3), (0, 1, 2, 5), (0, 1, 3, 4), (0, 1, 4, 5)]
    assert uccsd(6, 2).n_params == 8


def test_uccsd_zero_parameters_is_the_hartree_fock_state():
    point = build_molecule("H2", H2_EQUILIBRIUM)
    a = uccsd(point.n_qubits, point.n_electrons)
    backend = get_backend("numpy", seed=0)
    assert backend.expval(a(np.zeros(a.n_params)), point.hamiltonian) == pytest.approx(point.e_hf, abs=1e-9)


def test_pauli_exp_implements_exp_minus_i_theta_p():
    backend = get_backend("numpy", seed=0)
    rng = np.random.default_rng(0)
    for paulis in ("XZIY", "YYII", "IZZI", "XIIX"):
        theta = float(rng.uniform(-2, 2))
        prep = Circuit(4)
        for q in range(4):                      # a generic, non-symmetric reference state
            prep.ry(float(rng.uniform(-2, 2)), q)
            prep.cx(q, (q + 1) % 4) if q < 3 else None
        psi0 = backend.statevector(prep)
        got = backend.statevector(pauli_exp(prep.copy(), paulis, theta))
        P = _dense(paulis)
        want = (np.cos(theta) * np.eye(16) - 1j * np.sin(theta) * P) @ psi0
        assert np.abs(got - want).max() < 1e-9


@pytest.mark.parametrize("args", [(0, 2, 4), (1, 3, 4), (0, 4, 6), (2, 5, 8)])
def test_single_excitation_matches_openfermion(args):
    i, a, n = args
    op = FermionOperator(f"{a}^ {i}") - FermionOperator(f"{i}^ {a}")
    assert _openfermion_pauli_dict(op, n) == _term_dict(single_excitation_terms(i, a, n))


@pytest.mark.parametrize("args", [(0, 1, 2, 3, 4), (0, 1, 2, 5, 6), (0, 1, 3, 4, 6),
                                 (0, 1, 4, 5, 6), (1, 3, 5, 7, 8)])
def test_double_excitation_eight_term_decomposition_matches_openfermion(args):
    i, j, a, b, n = args
    terms = double_excitation_terms(i, j, a, b, n)
    assert len(terms) == 8 and all(abs(abs(c) - 0.125) < 1e-12 for c, _ in terms)
    op = FermionOperator(f"{b}^ {a}^ {j} {i}") - FermionOperator(f"{i}^ {j}^ {a} {b}")
    assert _openfermion_pauli_dict(op, n) == _term_dict(terms)


def _openfermion_pauli_dict(fermion_op, n):
    qo = jordan_wigner(fermion_op)
    qo.compress()
    out = {}
    for key, coef in qo.terms.items():
        assert abs(coef.real) < 1e-12, "excitation generator must be purely imaginary"
        paulis = ["I"] * n
        for q, p in key:
            paulis[q] = p
        out["".join(paulis)] = round(float(coef.imag), 12)
    return out


def _term_dict(terms):
    return {p: round(float(c), 12) for c, p in terms}


def test_shift_rule_gradients_match_finite_differences():
    x, y = shift_rule_points(1)
    assert np.allclose(np.sort(x), [np.pi / 2, 3 * np.pi / 2])
    assert np.allclose(np.sort(np.abs(y)), [0.5, 0.5])
    point = build_molecule("H2", H2_EQUILIBRIUM)
    backend = get_backend("numpy", seed=0)
    rng = np.random.default_rng(3)
    for a in (hardware_efficient(4, 1, 2), uccsd(4, 2)):
        f = energy_fn(backend, point.hamiltonian, a)
        grad = parameter_shift_grad(f, a.shift_orders)
        theta = rng.uniform(-1.5, 1.5, a.n_params)
        eps, eye = 1e-5, np.eye(a.n_params)
        fd = np.array([(f(theta + eps * eye[k]) - f(theta - eps * eye[k])) / (2 * eps)
                       for k in range(a.n_params)])
        assert np.abs(grad(theta) - fd).max() < 1e-6, a.name


def test_uccsd_reaches_fci_on_h2():
    from vqe_mol.vqe import run_cobyla
    point = build_molecule("H2", H2_EQUILIBRIUM)
    a = uccsd(point.n_qubits, point.n_electrons)
    run = run_cobyla(get_backend("numpy", seed=0), point.hamiltonian, a, a.zero_init(), maxiter=300)
    assert run.energy == pytest.approx(H2_FCI_EQUILIBRIUM, abs=1e-7)
