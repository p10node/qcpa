"""MPS simulation with a bounded bond dimension (quimb `CircuitMPS`; Zhou, Stoudenmire & Waintal, PRX 10, 041038
(2020)). qcore has no MPS backend, so quimb is used directly on the qcore IR; qubit q is MPS site q (the lattice
numbering is reverse Cuthill-McKee, so heavy-hex edges span at most `Lattice.bandwidth` sites and quimb inserts
the swaps). The circuit is applied step by step so that one run yields the state at every recorded step."""
from __future__ import annotations

import time

import numpy as np
from qcore import Circuit
from qcore.providers.quimb_tn import _NAMES


class MPSRunner:
    def __init__(self, n: int, chi: int, cutoff: float = 1e-12):
        import quimb.tensor as qtn
        self.circ = qtn.CircuitMPS(n, max_bond=chi, cutoff=cutoff)
        self.n, self.chi = n, chi
        self.gates = 0
        self.t_sim = 0.0

    def apply(self, circuit: Circuit) -> None:
        t0 = time.perf_counter()
        for g in circuit.gates:
            if g.name in ("measure", "id"):
                continue
            self.circ.apply_gate(_NAMES[g.name], *g.params, *g.qubits)
            self.gates += 1
        self.t_sim += time.perf_counter() - t0

    def dense(self) -> np.ndarray:
        v = np.asarray(self.circ.psi.to_dense()).reshape(-1)
        return v / np.sqrt(np.vdot(v, v).real)

    @property
    def max_bond(self) -> int:
        return int(self.circ.psi.max_bond())

    @property
    def fidelity_estimate(self) -> float:
        return float(self.circ.fidelity_estimate())
