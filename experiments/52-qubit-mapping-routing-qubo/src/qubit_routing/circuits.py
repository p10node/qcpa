"""Logical circuit families (seeded) on the qcore IR, interaction weights, and qcore <-> qiskit conversion.

* `qaoa_maxcut(n, seed)`: p = 1 QAOA for MaxCut on a random 3-regular graph (H layer, one RZZ per edge in a seeded
  random order, RX layer).
* `kicked_ising_chain(n, steps)`: experiment 38's kicked-Ising brickwork on a 1-D chain — per step one RZZ(-pi/2)
  layer per edge colour (even bonds, then odd bonds) followed by RX(theta_h) on every qubit.
* `random_layered(n, depth, seed)`: `depth` layers, each a uniformly random perfect matching of CX gates (one qubit
  idles when n is odd) preceded by random RY/RZ rotations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib

import networkx as nx
import numpy as np

from qcore import Circuit


@dataclass
class LogicalCircuit:
    name: str
    family: str
    n: int
    circuit: Circuit
    info: dict = field(default_factory=dict)

    @property
    def gates2q(self) -> list[tuple[int, int]]:
        return two_qubit_gates(self.circuit)


def instance_seed(*parts) -> int:
    """Stable per-instance seed (hash of the parts), so controls are seeded per instance, not from a shared stream."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little")


def qaoa_maxcut(n: int, seed: int, gamma: float = 0.616, beta: float = 0.393) -> LogicalCircuit:
    g = nx.random_regular_graph(3, n, seed=seed)
    rng = np.random.default_rng(seed)
    edges = [tuple(sorted(e)) for e in g.edges()]
    order = rng.permutation(len(edges))
    c = Circuit(n, name=f"qaoa{n}_s{seed}")
    for q in range(n):
        c.h(q)
    for e in order:
        i, j = edges[e]
        c.rzz(-gamma, i, j)
    for q in range(n):
        c.rx(2 * beta, q)
    return LogicalCircuit(f"qaoa_n{n}_s{seed}", "qaoa", n, c, {"graph_edges": edges, "p": 1})


def kicked_ising_chain(n: int, steps: int, theta_h: float = 0.8) -> LogicalCircuit:
    c = Circuit(n, name=f"kicked{n}_k{steps}")
    for _ in range(steps):
        for colour in (0, 1):
            for i in range(colour, n - 1, 2):
                c.rzz(-np.pi / 2, i, i + 1)
        for q in range(n):
            c.rx(theta_h, q)
    return LogicalCircuit(f"kicked_n{n}_k{steps}", "kicked_ising", n, c, {"steps": steps, "theta_h": theta_h})


def random_layered(n: int, depth: int, seed: int) -> LogicalCircuit:
    rng = np.random.default_rng(seed)
    c = Circuit(n, name=f"rand{n}_d{depth}_s{seed}")
    for _ in range(depth):
        for q in range(n):
            c.ry(float(rng.uniform(0, np.pi)), q)
            c.rz(float(rng.uniform(0, 2 * np.pi)), q)
        perm = rng.permutation(n)
        for k in range(0, n - 1, 2):
            c.cx(int(perm[k]), int(perm[k + 1]))
    return LogicalCircuit(f"random_n{n}_d{depth}_s{seed}", "random", n, c, {"depth": depth})


def two_qubit_gates(c: Circuit) -> list[tuple[int, int]]:
    return [tuple(g.qubits) for g in c.gates if len(g.qubits) == 2 and g.name != "barrier"]


def asap_layers(gates2q: list[tuple[int, int]], n: int) -> list[int]:
    """ASAP layer index (0-based) of every 2q gate in the 2q-gate dependency DAG (1q gates ignored)."""
    lvl = [0] * n
    out = []
    for a, b in gates2q:
        t = max(lvl[a], lvl[b])
        out.append(t)
        lvl[a] = lvl[b] = t + 1
    return out


def interaction_matrix(lc: LogicalCircuit, mode: str = "count", tau_frac: float = 0.5) -> np.ndarray:
    """Symmetric n x n interaction weights. 'count': W_ij = number of 2q gates on {i, j}. 'time': each gate weighted
    by exp(-t / tau) with t its ASAP 2q layer and tau = tau_frac * (number of 2q layers), so early gates count more."""
    g2 = lc.gates2q
    W = np.zeros((lc.n, lc.n))
    if mode == "count":
        for a, b in g2:
            W[a, b] += 1.0
            W[b, a] += 1.0
        return W
    if mode == "time":
        lay = asap_layers(g2, lc.n)
        T = max(lay) + 1 if lay else 1
        tau = max(tau_frac * T, 1e-9)
        for (a, b), t in zip(g2, lay):
            w = float(np.exp(-t / tau))
            W[a, b] += w
            W[b, a] += w
        return W
    raise ValueError(mode)


_QK_1Q = {"h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "rx", "ry", "rz", "p", "id"}


def to_qiskit(c: Circuit):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(c.n_qubits)
    for g in c.gates:
        if g.name == "measure":
            continue
        getattr(qc, g.name)(*g.params, *g.qubits)
    return qc


def from_qiskit(qc) -> Circuit:
    """Back to the qcore IR (gates used here only); used to check routed circuits with a qcore backend."""
    c = Circuit(qc.num_qubits)
    for inst in qc.data:
        name = inst.operation.name
        qs = [qc.find_bit(q).index for q in inst.qubits]
        params = [float(p) for p in inst.operation.params]
        if name in ("barrier",):
            continue
        c.add(name, *qs, params=params)
    return c
