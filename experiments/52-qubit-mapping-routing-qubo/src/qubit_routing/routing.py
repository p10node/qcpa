"""One routing pass for every layout, SABRE as the full baseline, metrics and the equivalence check.

* `Router`: qiskit `SabreSwap(heuristic="decay", seed=router_seed, trials=router_trials)` applied to the logical
  circuit placed on the physical register by a given layout. Every layout arm (QUBO, QAOA, SABRE's own layout,
  random, exact, hill climbing) goes through this same pass, so SWAP counts are comparable.
* `sabre_full`: qiskit `SabreLayout` (layout + routing, `layout_trials` x `swap_trials`, best of k), the strongest
  practical baseline; its layout is also re-routed by `Router` for the like-for-like comparison.
* Metrics: SWAP count; 2q-gate count after routing with SWAP = 3 CX; 2q depth (SWAP = 3 sequential 2q layers).
* `equivalence_fidelity`: simulate (random 1q prefix + logical circuit) on n qubits and (same prefix on the
  layout's physical qubits + routed circuit) on P qubits with the qcore numpy backend, and compare the routed state
  with the logical state placed at the final positions; 1.0 means equivalent up to the final permutation.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from qcore import Circuit, get_backend

from .circuits import LogicalCircuit, to_qiskit, from_qiskit
from .couplings import Device


@dataclass
class Routed:
    swaps: int
    n2q: int            # 2q gates after routing, SWAP = 3
    depth2q: int        # 2q depth, SWAP = 3 layers
    final_pos: list[int]  # physical position of logical i at the end
    time_s: float
    circuit: object = None  # routed qiskit circuit (kept only on request)


def tracked_final_positions(qc, layout) -> list[int]:
    """Independent of qiskit's final_layout: follow every SWAP in the routed circuit."""
    content = list(range(qc.num_qubits))
    for inst in qc.data:
        if inst.operation.name == "swap":
            a, b = (qc.find_bit(q).index for q in inst.qubits)
            content[a], content[b] = content[b], content[a]
    where = {c: p for p, c in enumerate(content)}
    return [int(where[int(p)]) for p in layout]


def metrics_from_ops(qc) -> tuple[int, int, int]:
    lvl = [0] * qc.num_qubits
    swaps = n2q = 0
    for inst in qc.data:
        if inst.operation.num_qubits != 2:
            continue
        a, b = (qc.find_bit(q).index for q in inst.qubits)
        w = 3 if inst.operation.name == "swap" else 1
        swaps += inst.operation.name == "swap"
        n2q += w
        t = max(lvl[a], lvl[b]) + w
        lvl[a] = lvl[b] = t
    return swaps, n2q, max(lvl) if lvl else 0


def _final_positions(property_set, dag_qubits, layout) -> list[int]:
    fl = property_set["final_layout"]
    if fl is None:
        return [int(p) for p in layout]
    v2p = fl.get_virtual_bits()
    idx = {q: i for i, q in enumerate(dag_qubits)}
    # final_layout maps each wire of the routed DAG's input (= physical qubit after the initial layout) to the
    # physical qubit where that wire's state ends up
    perm = {idx[q]: p for q, p in v2p.items()}
    return [int(perm[int(p)]) for p in layout]


class Router:
    def __init__(self, device: Device, seed: int = 11, trials: int = 4, heuristic: str = "decay"):
        from qiskit.transpiler.passes import SabreSwap
        self.device = device
        self.cm = device.coupling_map()
        self.seed, self.trials, self.heuristic = seed, trials, heuristic
        self._pass = SabreSwap(self.cm, heuristic=heuristic, seed=seed, trials=trials)
        self.n_calls = 0
        self._cache_qc = {}

    def _logical_qc(self, lc: LogicalCircuit):
        key = id(lc)
        if key not in self._cache_qc:
            self._cache_qc[key] = (lc, to_qiskit(lc.circuit))
        return self._cache_qc[key][1]

    def route(self, lc: LogicalCircuit, layout, keep: bool = False) -> Routed:
        from qiskit import QuantumCircuit
        from qiskit.converters import circuit_to_dag, dag_to_circuit
        layout = [int(p) for p in layout]
        assert len(set(layout)) == len(layout) == lc.n
        t0 = time.perf_counter()
        phys = QuantumCircuit(self.device.n)
        phys.compose(self._logical_qc(lc), qubits=layout, inplace=True)
        dag = circuit_to_dag(phys)
        # routing passes compose with an existing final_layout: reset it, the pass instance is reused
        self._pass.property_set["final_layout"] = None
        out = self._pass.run(dag)
        qc = dag_to_circuit(out)
        final = _final_positions(self._pass.property_set, list(dag.qubits), layout)
        dt = time.perf_counter() - t0
        self.n_calls += 1
        s, n2, d2 = metrics_from_ops(qc)
        return Routed(s, n2, d2, final, dt, qc if keep else None)


def sabre_full(lc: LogicalCircuit, device: Device, seed: int, trials: int, max_iterations: int = 4, keep: bool = False):
    """qiskit SabreLayout (forward-backward layout search + routing, best of `trials` layout and swap trials)."""
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import SabreLayout
    qc = to_qiskit(lc.circuit)
    t0 = time.perf_counter()
    pm = PassManager([SabreLayout(device.coupling_map(), seed=seed, max_iterations=max_iterations,
                                  layout_trials=trials, swap_trials=trials)])
    out = pm.run(qc)
    dt = time.perf_counter() - t0
    lay = pm.property_set["layout"]
    v2p = lay.get_virtual_bits()
    layout = [int(v2p[qc.qubits[i]]) for i in range(lc.n)]
    s, n2, d2 = metrics_from_ops(out)
    # final positions from the TranspileLayout attached by the pass manager
    fin = out.layout.final_index_layout(filter_ancillas=True) if out.layout is not None else layout
    return {"layout": layout, "swaps": s, "n2q": n2, "depth2q": d2, "time_s": dt, "final_pos": list(map(int, fin)),
            "circuit": out if keep else None}


# ------------------------------------------------------------------------------------------- equivalence check
def _random_prefix(n_or_qubits, rng) -> list[tuple[str, int, float]]:
    out = []
    for q in n_or_qubits:
        out.append(("ry", q, float(rng.uniform(0, np.pi))))
        out.append(("rz", q, float(rng.uniform(0, 2 * np.pi))))
    return out


def equivalence_fidelity(lc: LogicalCircuit, routed_qc, layout, final_pos, n_phys: int, seed: int = 0,
                         backend: str = "numpy") -> float:
    """|<placed logical state | routed state>|^2 with a random product-state input; 1.0 = equivalent up to the
    final permutation `final_pos` (logical i ends on physical final_pos[i]); ancillas must return to |0>."""
    if n_phys > 14:
        raise ValueError("statevector check limited to <= 14 physical qubits")
    rng = np.random.default_rng(seed)
    be = get_backend(backend)
    angles = _random_prefix(range(lc.n), rng)
    cl = Circuit(lc.n)
    for name, q, th in angles:
        cl.add(name, q, params=[th])
    cl = cl.compose(lc.circuit)
    psi_l = be.statevector(cl)
    cp = Circuit(n_phys)
    for name, q, th in angles:
        cp.add(name, int(layout[q]), params=[th])
    cp = cp.compose(routed_qc if isinstance(routed_qc, Circuit) else from_qiskit(routed_qc))
    psi_p = be.statevector(cp)
    # embed psi_l: big-endian, logical bit i -> physical bit final_pos[i], others 0
    expected = np.zeros(2 ** n_phys, dtype=complex)
    for b in range(2 ** lc.n):
        idx = 0
        for i in range(lc.n):
            if (b >> (lc.n - 1 - i)) & 1:
                idx |= 1 << (n_phys - 1 - int(final_pos[i]))
        expected[idx] = psi_l[b]
    return float(abs(np.vdot(expected, psi_p)) ** 2)
