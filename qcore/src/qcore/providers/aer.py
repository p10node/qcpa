"""Qiskit Aer adapter (qiskit>=2, qiskit-aer>=0.17)."""
from __future__ import annotations

import time
import numpy as np

from ..backend import Backend, RunResult, little_to_big_endian, counts_reverse_keys
from ..ir import Circuit

_MAP = {  # ir name -> qiskit method
    "id": "id", "h": "h", "x": "x", "y": "y", "z": "z", "s": "s", "sdg": "sdg", "t": "t", "tdg": "tdg", "sx": "sx",
    "rx": "rx", "ry": "ry", "rz": "rz", "p": "p", "u3": "u",
    "cx": "cx", "cz": "cz", "cy": "cy", "swap": "swap", "crx": "crx", "cry": "cry", "crz": "crz", "cp": "cp",
    "rxx": "rxx", "ryy": "ryy", "rzz": "rzz", "ccx": "ccx", "cswap": "cswap", "reset": "reset",
}


def to_qiskit(circuit: Circuit, with_measure: bool = True):
    from qiskit import QuantumCircuit
    meas = circuit.measured_qubits
    qc = QuantumCircuit(circuit.n_qubits, len(meas) if (with_measure and meas) else 0)
    ci = 0
    for g in circuit.gates:
        if g.name == "measure":
            if with_measure:
                qc.measure(g.qubits[0], ci); ci += 1
            continue
        getattr(qc, _MAP[g.name])(*g.params, *g.qubits)
    return qc


class AerBackend(Backend):
    name = "aer"
    max_qubits = 30

    def __init__(self, seed: int | None = None, method: str = "automatic", **options):
        super().__init__(seed)
        from qiskit_aer import AerSimulator
        self.sim = AerSimulator(method=method, seed_simulator=seed, **options)

    def statevector(self, circuit: Circuit) -> np.ndarray:
        qc = to_qiskit(circuit.without_measurements(), with_measure=False)
        qc.save_statevector()
        res = self.sim.run(qc).result()
        psi = np.asarray(res.get_statevector(qc))
        return little_to_big_endian(psi, circuit.n_qubits)

    def run(self, circuit: Circuit, shots: int = 1024) -> RunResult:
        t0 = time.perf_counter()
        c = circuit if circuit.measured_qubits else circuit.copy().measure_all()
        qc = to_qiskit(c)
        counts = self.sim.run(qc, shots=shots).result().get_counts()
        counts = {k.replace(" ", ""): v for k, v in counts.items()}
        return RunResult(counts_reverse_keys(counts), shots, self.name, time.perf_counter() - t0)
