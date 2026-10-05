"""quimb tensor-network adapter. Exact contraction for low-entanglement / shallow circuits far beyond 30 qubits."""
from __future__ import annotations

import time
import numpy as np

from ..backend import Backend, RunResult
from ..ir import Circuit, gate_matrix
from ..hamiltonian import Hamiltonian

_NAMES = {"h": "H", "x": "X", "y": "Y", "z": "Z", "s": "S", "t": "T", "rx": "RX", "ry": "RY", "rz": "RZ",
          "u3": "U3", "cx": "CX", "cy": "CY", "cz": "CZ", "swap": "SWAP", "rxx": "RXX", "ryy": "RYY", "rzz": "RZZ",
          "crx": "CRX", "cry": "CRY", "crz": "CRZ", "ccx": "CCX", "cswap": "CSWAP"}


def to_quimb(circuit: Circuit, **kw):
    import quimb.tensor as qtn
    circ = qtn.Circuit(N=circuit.n_qubits, **kw)
    for g in circuit.gates:
        if g.name in ("measure", "id"): continue
        if g.name in _NAMES:
            circ.apply_gate(_NAMES[g.name], *g.params, *g.qubits)
        else:
            circ.apply_gate_raw(gate_matrix(g), g.qubits)
    return circ


class QuimbBackend(Backend):
    name = "quimb"
    max_qubits = 10_000

    def __init__(self, seed: int | None = None, max_dense_qubits: int = 26):
        super().__init__(seed)
        self.max_dense_qubits = max_dense_qubits

    def statevector(self, circuit: Circuit) -> np.ndarray:
        if circuit.n_qubits > self.max_dense_qubits:
            raise ValueError("too many qubits for dense statevector; use amplitude()/run()/expval()")
        return np.asarray(to_quimb(circuit.without_measurements()).to_dense()).reshape(-1)

    def amplitude(self, circuit: Circuit, bitstring: str) -> complex:
        return complex(to_quimb(circuit.without_measurements()).amplitude(bitstring))

    def run(self, circuit: Circuit, shots: int = 1024) -> RunResult:
        t0 = time.perf_counter()
        meas = circuit.measured_qubits or list(range(circuit.n_qubits))
        circ = to_quimb(circuit.without_measurements())
        counts: dict[str, int] = {}
        for b in circ.sample(shots, seed=self.seed):
            k = "".join(b[q] for q in meas)
            counts[k] = counts.get(k, 0) + 1
        return RunResult(counts, shots, self.name, time.perf_counter() - t0)

    def expval(self, circuit: Circuit, H: Hamiltonian, shots: int | None = None) -> float:
        if shots is not None:
            return super().expval(circuit, H, shots)
        circ = to_quimb(circuit.without_measurements())
        total = 0.0
        for t in H.terms:
            if set(t.paulis) == {"I"}:
                total += t.coef; continue
            import quimb as qu
            G = None
            for c in t.paulis:
                if c == "I": continue
                G = qu.pauli(c) if G is None else G & qu.pauli(c)
            total += t.coef * float(np.real(circ.local_expectation(G, t.support)))
        return total
