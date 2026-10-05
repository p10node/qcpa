"""Pure-NumPy statevector simulator. Reference implementation; zero extra deps. Fine up to ~22 qubits."""
from __future__ import annotations

import numpy as np

from ..backend import Backend
from ..ir import Circuit, gate_matrix


class NumpyBackend(Backend):
    name = "numpy"
    max_qubits = 24

    def statevector(self, circuit: Circuit) -> np.ndarray:
        n = circuit.n_qubits
        if n > self.max_qubits:
            raise ValueError(f"numpy backend limited to {self.max_qubits} qubits")
        psi = np.zeros([2] * n, dtype=complex)
        psi[(0,) * n] = 1.0
        for g in circuit.gates:
            if g.name in ("measure", "id"):
                continue
            if g.name == "reset":
                raise NotImplementedError("reset not supported in numpy backend")
            k = len(g.qubits)
            U = gate_matrix(g).reshape([2] * (2 * k))
            # contract U's input legs with psi's target axes
            psi = np.tensordot(U, psi, axes=(list(range(k, 2 * k)), list(g.qubits)))
            # tensordot puts the new output axes first -> move them back
            psi = np.moveaxis(psi, list(range(k)), list(g.qubits))
        return psi.reshape(-1)
