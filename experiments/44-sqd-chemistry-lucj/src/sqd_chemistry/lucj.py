"""LUCJ ansatz from CCSD amplitudes (ffsim), its exact particle-sector state, energy and samples.

Qubit / bit convention (qcore order, used everywhere in this package): index p < norb is the alpha spin-orbital p,
index norb + p is the beta spin-orbital p; a sample is a bool row of length 2 norb with that column order. This is also
ffsim's Jordan-Wigner qubit order. qiskit-addon-sqd wants the little-endian string "b_{N-1} ... b_0 a_{N-1} ... a_0",
which is the qcore row reversed (`sqd.to_sqd_bits`).

Interaction pattern (Motta et al. 2023, the heavy-hex "zig-zag" LUCJ): alpha-alpha and beta-beta number-number terms on
neighbouring orbitals (p, p+1) only, so each spin is a line; alpha-beta terms on (p, p) for p = 0, 4, 8, ... only, the
orbitals that sit next to a heavy-hex bridge qubit when the two spin lines run along two neighbouring rows.
"""
from __future__ import annotations

import numpy as np


def interaction_pairs(norb: int, ab_stride: int = 4) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    pairs_aa = [(p, p + 1) for p in range(norb - 1)]
    pairs_ab = [(p, p) for p in range(0, norb, ab_stride)]
    return pairs_aa, pairs_ab


def lucj_operator(t2: np.ndarray, t1: np.ndarray | None, norb: int, n_reps: int = 1,
                  pairs_ab: list[tuple[int, int]] | None = None):
    """ffsim.UCJOpSpinBalanced from CCSD amplitudes (double factorisation of t2, truncated to n_reps terms, the
    diagonal Coulomb matrices zeroed outside the interaction pattern; t1 gives the final orbital rotation)."""
    import ffsim
    pairs_aa, default_ab = interaction_pairs(norb)
    return ffsim.UCJOpSpinBalanced.from_t_amplitudes(
        t2, t1=t1, n_reps=n_reps, interaction_pairs=(pairs_aa, default_ab if pairs_ab is None else pairs_ab))


def logical_circuit(op, norb: int, nelec: tuple[int, int], measure: bool = False):
    """2 norb-qubit circuit |HF> -> LUCJ (ffsim gates, not decomposed)."""
    import ffsim
    from qiskit import QuantumCircuit, QuantumRegister
    qr = QuantumRegister(2 * norb, "q")
    qc = QuantumCircuit(qr)
    qc.append(ffsim.qiskit.PrepareHartreeFockJW(norb, nelec), qr)
    qc.append(ffsim.qiskit.UCJOpSpinBalancedJW(op), qr)
    if measure:
        qc.measure_all()
    return qc


def decomposed_circuit(op, norb: int, nelec: tuple[int, int]):
    """ffsim's PRE_INIT (HF prep merged with the first orbital rotation into one Slater-determinant preparation) and one
    more decomposition level: every gate is then xx_plus_yy (Givens rotation, neighbouring orbitals of one spin),
    cp (number-number interaction on an interaction pair), p, x or a global phase."""
    import ffsim
    qc = ffsim.qiskit.PRE_INIT.run(logical_circuit(op, norb, nelec))
    return qc.decompose(reps=1)


def gate_census(qc) -> dict:
    """Two-qubit gates of a decomposed circuit by kind and qubit pair (logical indices)."""
    out: dict = {"xx_plus_yy": {}, "cp": {}, "other_2q": {}}
    for inst in qc.data:
        op = inst.operation
        if op.num_qubits != 2:
            continue
        q = tuple(sorted(qc.find_bit(x).index for x in inst.qubits))
        key = op.name if op.name in out else "other_2q"
        out[key][q] = out[key].get(q, 0) + 1
    return out


def lucj_state(op, norb: int, nelec: tuple[int, int]) -> np.ndarray:
    """Exact LUCJ state in the (n_alpha, n_beta) sector (ffsim; dim C(norb, n_a) C(norb, n_b))."""
    import ffsim
    return ffsim.apply_unitary(ffsim.hartree_fock_state(norb, nelec), op, norb=norb, nelec=nelec)


def energy(vec: np.ndarray, h1, h2, ecore: float, norb: int, nelec: tuple[int, int]) -> float:
    import ffsim
    lin = ffsim.linear_operator(ffsim.MolecularHamiltonian(h1, h2, constant=ecore), norb=norb, nelec=nelec)
    return float(np.vdot(vec, lin @ vec).real)
