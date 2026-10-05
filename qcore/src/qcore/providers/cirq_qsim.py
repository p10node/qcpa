"""Cirq adapter; uses qsim if installed, else cirq.Simulator."""
from __future__ import annotations

import time
import numpy as np

from ..backend import Backend, RunResult
from ..ir import Circuit


def to_cirq(circuit: Circuit, with_measure: bool = True):
    import cirq
    qs = cirq.LineQubit.range(circuit.n_qubits)
    ops = []
    for g in circuit.gates:
        q = [qs[i] for i in g.qubits]; p = g.params; n = g.name
        if n == "measure":
            if with_measure:
                ops.append(cirq.measure(q[0], key=f"m{g.qubits[0]}"))
            continue
        if n == "id": continue
        elif n == "h": ops.append(cirq.H(*q))
        elif n == "x": ops.append(cirq.X(*q))
        elif n == "y": ops.append(cirq.Y(*q))
        elif n == "z": ops.append(cirq.Z(*q))
        elif n == "s": ops.append(cirq.S(*q))
        elif n == "sdg": ops.append((cirq.S ** -1)(*q))
        elif n == "t": ops.append(cirq.T(*q))
        elif n == "tdg": ops.append((cirq.T ** -1)(*q))
        elif n == "sx": ops.append((cirq.X ** 0.5)(*q))
        elif n == "rx": ops.append(cirq.rx(p[0])(*q))
        elif n == "ry": ops.append(cirq.ry(p[0])(*q))
        elif n == "rz": ops.append(cirq.rz(p[0])(*q))
        elif n == "p": ops.append(cirq.ZPowGate(exponent=p[0] / np.pi)(*q))
        elif n == "u3":
            th, ph, la = p
            ops += [cirq.rz(la)(*q), cirq.ry(th)(*q), cirq.rz(ph)(*q)]  # global phase differs; fine for sim
        elif n == "cx": ops.append(cirq.CNOT(*q))
        elif n == "cz": ops.append(cirq.CZ(*q))
        elif n == "cy": ops.append(cirq.Y.controlled(1)(*q))
        elif n == "swap": ops.append(cirq.SWAP(*q))
        elif n == "crx": ops.append(cirq.rx(p[0]).controlled(1)(*q))
        elif n == "cry": ops.append(cirq.ry(p[0]).controlled(1)(*q))
        elif n == "crz": ops.append(cirq.rz(p[0]).controlled(1)(*q))
        elif n == "cp": ops.append(cirq.CZPowGate(exponent=p[0] / np.pi)(*q))
        elif n == "rxx": ops.append(cirq.XXPowGate(exponent=p[0] / np.pi, global_shift=-0.5)(*q))
        elif n == "ryy": ops.append(cirq.YYPowGate(exponent=p[0] / np.pi, global_shift=-0.5)(*q))
        elif n == "rzz": ops.append(cirq.ZZPowGate(exponent=p[0] / np.pi, global_shift=-0.5)(*q))
        elif n == "ccx": ops.append(cirq.CCX(*q))
        elif n == "cswap": ops.append(cirq.CSWAP(*q))
        elif n == "reset": ops.append(cirq.reset(*q))
        else: raise ValueError(n)
    return cirq.Circuit(ops), qs


class CirqBackend(Backend):
    name = "cirq"
    max_qubits = 30

    def __init__(self, seed: int | None = None, use_qsim: bool = True):
        super().__init__(seed)
        import cirq
        self.cirq = cirq
        self.sim = None
        if use_qsim:
            try:
                import qsimcirq
                self.sim = qsimcirq.QSimSimulator(seed=seed)
                self.name = "cirq-qsim"
            except ImportError:
                pass
        if self.sim is None:
            self.sim = cirq.Simulator(seed=seed)

    def statevector(self, circuit: Circuit) -> np.ndarray:
        c, qs = to_cirq(circuit.without_measurements(), with_measure=False)
        res = self.sim.simulate(c, qubit_order=qs)
        return np.asarray(res.final_state_vector, dtype=complex)

    def run(self, circuit: Circuit, shots: int = 1024) -> RunResult:
        t0 = time.perf_counter()
        c0 = circuit if circuit.measured_qubits else circuit.copy().measure_all()
        c, qs = to_cirq(c0)
        res = self.sim.run(c, repetitions=shots)
        meas = c0.measured_qubits
        cols = [res.measurements[f"m{q}"][:, 0] for q in meas]
        arr = np.stack(cols, axis=1) if cols else np.zeros((shots, 0), dtype=int)
        counts: dict[str, int] = {}
        for row in arr:
            k = "".join(str(int(b)) for b in row)
            counts[k] = counts.get(k, 0) + 1
        return RunResult(counts, shots, self.name, time.perf_counter() - t0)
