"""Success probabilities via qcore aer (statevector) and via MQT DDSIM (decision diagrams) from OpenQASM 2."""
from __future__ import annotations
import math, time
import numpy as np
from qcore import Circuit
from .oracle import Layout, offset_from_bitstring


def theta(N: int, M: int) -> float: return math.asin(math.sqrt(M / N))
def k_opt(N: int, M: int) -> int: return max(0, int(round(math.pi / (4 * theta(N, M)) - 0.5)))
def theory(N: int, M: int, k: int) -> float: return math.sin((2 * k + 1) * theta(N, M)) ** 2


def success_aer(backend, c: Circuit, lay: Layout, matches: set[int]) -> float:
    p = backend.probabilities(c); n = c.n_qubits
    idx = np.arange(len(p))
    off = np.zeros(len(p), dtype=np.int64)
    for i, q in enumerate(lay.O):
        off |= ((idx >> (n - 1 - q)) & 1) << i
    return float(p[np.isin(off, list(matches))].sum())


def ddsim_run(c: Circuit, lay: Layout, matches: set[int], shots: int = 4096, seed: int = 0) -> dict:
    """Run the qcore circuit on MQT DDSIM through OpenQASM 2; returns success fraction, DD statistics and time."""
    from qiskit import QuantumCircuit
    from mqt import ddsim
    cm = c.copy()
    for q in lay.O:
        cm.add("measure", q)
    qc = QuantumCircuit.from_qasm_str(cm.to_qasm2())
    be = ddsim.DDSIMProvider().get_backend("qasm_simulator")
    t0 = time.perf_counter()
    res = be.run(qc, shots=shots, seed_simulator=seed).result()
    dt = time.perf_counter() - t0
    counts = res.get_counts()
    hits = 0
    for key, cnt in counts.items():
        bits = key.replace(" ", "")[::-1]          # qiskit little-endian -> creg index order = O qubit order
        off = sum(int(bits[i]) << i for i in range(lay.n_o))
        hits += cnt if off in matches else 0
    meta = {}
    try:
        d = res.to_dict()["results"][0]
        for key in ("dd_nodes", "max_nodes", "dd_size", "time_taken"):
            for src in (d, d.get("metadata", {}), d.get("header", {})):
                if isinstance(src, dict) and key in src:
                    meta[key] = src[key]
    except Exception:
        pass
    return {"success": hits / shots, "shots": shots, "time_s": dt, "qubits": qc.num_qubits, "meta": meta}
