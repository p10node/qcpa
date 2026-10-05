"""Stim adapter: Clifford-only, scales to thousands of qubits. Non-Clifford gates raise."""
from __future__ import annotations

import time
import numpy as np

from ..backend import Backend, RunResult
from ..ir import Circuit


_NAME = {"h": "H", "x": "X", "y": "Y", "z": "Z", "s": "S", "sdg": "S_DAG", "sx": "SQRT_X",
         "cx": "CX", "cz": "CZ", "cy": "CY", "swap": "SWAP", "reset": "R"}
_ROT = {"rx": ("I", "SQRT_X", "X", "SQRT_X_DAG"), "ry": ("I", "SQRT_Y", "Y", "SQRT_Y_DAG"),
        "rz": ("I", "S", "Z", "S_DAG"), "p": ("I", "S", "Z", "S_DAG")}
_HALF_PI = np.pi / 2


def to_stim_text(circuit: Circuit, with_measure: bool = True) -> str:
    """Stim program text. Consecutive gates with the same instruction are merged into one line
    (Stim applies the target groups of one instruction in order, so this is semantically identical),
    which makes conversion ~50x faster than one `Circuit.append` per gate."""
    lines: list[str] = []
    cur_name: str | None = None
    cur_targets: list[str] = []

    def flush():
        if cur_name is not None:
            lines.append(cur_name + " " + " ".join(cur_targets))

    for g in circuit.gates:
        n = g.name
        if n == "id":
            continue
        if n == "measure":
            if not with_measure:
                continue
            name = "M"
        elif n in _NAME:
            name = _NAME[n]
        elif n in _ROT:
            k = g.params[0] / _HALF_PI
            kr = round(k)
            if abs(k - kr) > 1e-9:
                raise ValueError(f"stim backend: non-Clifford gate {g}")
            name = _ROT[n][int(kr) % 4]
            if name == "I":
                continue
        else:
            raise ValueError(f"stim backend: non-Clifford gate {g}")
        if name != cur_name:
            flush()
            cur_name, cur_targets = name, []
        cur_targets.extend(str(q) for q in g.qubits)
    flush()
    return "\n".join(lines)


def to_stim(circuit: Circuit, with_measure: bool = True):
    import stim
    return stim.Circuit(to_stim_text(circuit, with_measure))


class StimBackend(Backend):
    name = "stim"
    supports_nonclifford = False
    max_qubits = 100_000

    def statevector(self, circuit: Circuit) -> np.ndarray:
        import stim
        sim = stim.TableauSimulator()
        sim.do(to_stim(circuit.without_measurements(), with_measure=False))
        # stim's state_vector is little-endian by default -> ask big
        psi = sim.state_vector(endian="big")
        n = circuit.n_qubits
        if len(psi) < 2 ** n:  # stim only allocates touched qubits
            psi = np.kron(psi, np.eye(1, 2 ** n // len(psi), 0)[0])
        return np.asarray(psi, dtype=complex)

    def run(self, circuit: Circuit, shots: int = 1024) -> RunResult:
        t0 = time.perf_counter()
        c0 = circuit if circuit.measured_qubits else circuit.copy().measure_all()
        sampler = to_stim(c0).compile_sampler(seed=self.seed)
        arr = sampler.sample(shots)
        counts: dict[str, int] = {}
        for row in arr:
            k = "".join("1" if b else "0" for b in row)
            counts[k] = counts.get(k, 0) + 1
        return RunResult(counts, shots, self.name, time.perf_counter() - t0)
