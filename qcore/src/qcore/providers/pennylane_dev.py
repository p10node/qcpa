"""PennyLane adapter (lightning.qubit by default). Also exposes `qnode_factory` for autodiff workflows."""
from __future__ import annotations

import time
import numpy as np

from ..backend import Backend, RunResult
from ..ir import Circuit
from ..hamiltonian import Hamiltonian


def _apply(qml, g):
    q, p = g.qubits, g.params
    n = g.name
    if n == "id": return
    if n == "h": qml.Hadamard(q[0])
    elif n == "x": qml.PauliX(q[0])
    elif n == "y": qml.PauliY(q[0])
    elif n == "z": qml.PauliZ(q[0])
    elif n == "s": qml.S(q[0])
    elif n == "sdg": qml.adjoint(qml.S)(q[0])
    elif n == "t": qml.T(q[0])
    elif n == "tdg": qml.adjoint(qml.T)(q[0])
    elif n == "sx": qml.SX(q[0])
    elif n == "rx": qml.RX(p[0], q[0])
    elif n == "ry": qml.RY(p[0], q[0])
    elif n == "rz": qml.RZ(p[0], q[0])
    elif n == "p": qml.PhaseShift(p[0], q[0])
    elif n == "u3": qml.U3(p[0], p[1], p[2], q[0])
    elif n == "cx": qml.CNOT(q)
    elif n == "cz": qml.CZ(q)
    elif n == "cy": qml.CY(q)
    elif n == "swap": qml.SWAP(q)
    elif n == "crx": qml.CRX(p[0], q)
    elif n == "cry": qml.CRY(p[0], q)
    elif n == "crz": qml.CRZ(p[0], q)
    elif n == "cp": qml.ControlledPhaseShift(p[0], q)
    elif n == "rxx": qml.IsingXX(p[0], q)
    elif n == "ryy": qml.IsingYY(p[0], q)
    elif n == "rzz": qml.IsingZZ(p[0], q)
    elif n == "ccx": qml.Toffoli(q)
    elif n == "cswap": qml.CSWAP(q)
    elif n == "reset": qml.measure(q[0], reset=True)
    else: raise ValueError(n)


def to_pennylane_ops(circuit: Circuit):
    """Return a callable that queues the circuit's ops inside a qnode."""
    import pennylane as qml

    def _f():
        for g in circuit.gates:
            if g.name != "measure":
                _apply(qml, g)
    return _f


def hamiltonian_to_pennylane(H: Hamiltonian):
    import pennylane as qml
    ops, coefs = [], []
    for t in H.terms:
        coefs.append(t.coef)
        word = None
        for q, c in enumerate(t.paulis):
            P = {"I": qml.Identity, "X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}[c](q)
            word = P if word is None else word @ P
        ops.append(word)
    return qml.Hamiltonian(coefs, ops)


class PennyLaneBackend(Backend):
    name = "pennylane"
    max_qubits = 30

    def __init__(self, seed: int | None = None, device: str = "lightning.qubit", **kw):
        super().__init__(seed)
        import pennylane as qml
        self.qml = qml
        self.device_name = device
        self.device_kw = kw

    def _dev(self, n, shots=None):
        return self.qml.device(self.device_name, wires=n, shots=shots, seed=self.seed, **self.device_kw) \
            if self.device_name.startswith("default") else \
            self.qml.device(self.device_name, wires=n, shots=shots, **self.device_kw)

    def statevector(self, circuit: Circuit) -> np.ndarray:
        qml = self.qml
        ops = to_pennylane_ops(circuit.without_measurements())

        @qml.qnode(self._dev(circuit.n_qubits))
        def f():
            ops(); return qml.state()
        return np.asarray(f())

    def run(self, circuit: Circuit, shots: int = 1024) -> RunResult:
        qml = self.qml
        t0 = time.perf_counter()
        meas = circuit.measured_qubits or list(range(circuit.n_qubits))
        ops = to_pennylane_ops(circuit)

        @qml.qnode(self._dev(circuit.n_qubits, shots=shots))
        def f():
            ops(); return qml.counts(wires=meas)
        raw = f()
        counts = {k: int(v) for k, v in raw.items()}
        return RunResult(counts, shots, self.name, time.perf_counter() - t0)

    def expval(self, circuit: Circuit, H: Hamiltonian, shots: int | None = None) -> float:
        qml = self.qml
        ops = to_pennylane_ops(circuit.without_measurements())
        Hp = hamiltonian_to_pennylane(H)

        @qml.qnode(self._dev(circuit.n_qubits, shots=shots))
        def f():
            ops(); return qml.expval(Hp)
        return float(f())
