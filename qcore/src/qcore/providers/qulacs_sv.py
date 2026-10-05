"""Qulacs adapter. Native Observable expval; statevector ~3x slower than Aer on arm64 in our bench."""
from __future__ import annotations

import time
import numpy as np

from ..backend import Backend, RunResult, little_to_big_endian
from ..ir import Circuit, gate_matrix
from ..hamiltonian import Hamiltonian


def to_qulacs(circuit: Circuit):
    from qulacs import QuantumCircuit as QC
    from qulacs.gate import DenseMatrix, RX, RY, RZ, CNOT, CZ, SWAP, TOFFOLI, H, X, Y, Z, S, Sdag, T, Tdag, sqrtX
    from qulacs.gate import to_matrix_gate
    qc = QC(circuit.n_qubits)
    for g in circuit.gates:
        n, q, p = g.name, g.qubits, g.params
        if n in ("measure", "id"): continue
        if n == "h": qc.add_gate(H(q[0]))
        elif n == "x": qc.add_gate(X(q[0]))
        elif n == "y": qc.add_gate(Y(q[0]))
        elif n == "z": qc.add_gate(Z(q[0]))
        elif n == "s": qc.add_gate(S(q[0]))
        elif n == "sdg": qc.add_gate(Sdag(q[0]))
        elif n == "t": qc.add_gate(T(q[0]))
        elif n == "tdg": qc.add_gate(Tdag(q[0]))
        elif n == "sx": qc.add_gate(sqrtX(q[0]))
        elif n == "rx": qc.add_gate(RX(q[0], -p[0]))   # qulacs RX(θ)=exp(+iθX/2)
        elif n == "ry": qc.add_gate(RY(q[0], -p[0]))
        elif n == "rz": qc.add_gate(RZ(q[0], -p[0]))
        elif n == "cx": qc.add_gate(CNOT(q[0], q[1]))
        elif n == "cz": qc.add_gate(CZ(q[0], q[1]))
        elif n == "swap": qc.add_gate(SWAP(q[0], q[1]))
        elif n == "ccx": qc.add_gate(TOFFOLI(q[0], q[1], q[2]))
        elif n == "reset": raise NotImplementedError("reset")
        else:
            # generic: dense matrix; qulacs DenseMatrix target list is little-endian => reverse qubit order
            # our matrix is big-endian over q (q[0]=MSB); qulacs target_list[0] is LSB -> pass reversed list
            qc.add_gate(DenseMatrix(list(q)[::-1], gate_matrix(g)))
    return qc


class QulacsBackend(Backend):
    name = "qulacs"
    max_qubits = 30

    def statevector(self, circuit: Circuit) -> np.ndarray:
        from qulacs import QuantumState
        st = QuantumState(circuit.n_qubits)
        to_qulacs(circuit.without_measurements()).update_quantum_state(st)
        return little_to_big_endian(np.asarray(st.get_vector(), dtype=complex), circuit.n_qubits)

    def run(self, circuit: Circuit, shots: int = 1024) -> RunResult:
        from qulacs import QuantumState
        t0 = time.perf_counter()
        n = circuit.n_qubits
        meas = circuit.measured_qubits or list(range(n))
        st = QuantumState(n)
        to_qulacs(circuit.without_measurements()).update_quantum_state(st)
        seed = int(self.rng.integers(0, 2**31 - 1))
        samples = st.sampling(shots, seed)
        counts: dict[str, int] = {}
        for s in samples:
            # qulacs index: qubit q is bit q (little-endian)
            key = "".join(str((s >> q) & 1) for q in meas)
            counts[key] = counts.get(key, 0) + 1
        return RunResult(counts, shots, self.name, time.perf_counter() - t0)

    def expval(self, circuit: Circuit, H: Hamiltonian, shots: int | None = None) -> float:
        if shots is not None:
            return super().expval(circuit, H, shots)
        from qulacs import QuantumState, Observable
        n = circuit.n_qubits
        st = QuantumState(n)
        to_qulacs(circuit.without_measurements()).update_quantum_state(st)
        obs = Observable(n)
        for t in H.terms:
            s = " ".join(f"{c} {q}" for q, c in enumerate(t.paulis) if c != "I")
            obs.add_operator(t.coef, s)
        return float(obs.get_expectation_value(st))
