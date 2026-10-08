"""The witness circuit: experiment 38's 21-qubit kicked-Ising utility circuit (θ_h = 0.8, 20 Floquet steps).

`Lattice` and `heavy_hex` are copied from experiments/38-ising-dynamics-trotter-utility/src/ising_dynamics/lattices.py
(same numbering: networkx hexagonal_lattice_graph(1, 2) with a qubit on every vertex and every edge, relabelled in
reverse Cuthill-McKee order), and the Floquet step from its circuits.py: one step = Π_<ij> rzz(−π/2) · Π_i rx(θ_h)
with rzz(θ) = exp(−iθ/2 Z⊗Z). Experiment 38's exact ⟨Z_b⟩ (bulk qubit b) after 20 steps at θ_h = 0.8 is read from its
results/results.json (read-only). Every rzz(−π/2) is written as CZ · rz(−π/2) ⊗ rz(−π/2) (equal up to a global phase),
so the compiled witness has exactly one CZ per edge per step (440 CZ), like experiment 38's opt-level-3 compilation."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx

EXP38_RESULTS = Path(__file__).resolve().parents[3] / "38-ising-dynamics-trotter-utility" / "results" / "results.json"


@dataclass
class Lattice:
    name: str
    n: int
    edges: list[tuple[int, int]]
    bulk: int
    bulk_edge: tuple[int, int]
    kind: str
    info: dict = field(default_factory=dict)

    def graph(self) -> nx.Graph:
        g = nx.Graph()
        g.add_nodes_from(range(self.n))
        g.add_edges_from(self.edges)
        return g


def heavy_hex(m: int, k: int) -> Lattice:
    """Copied from experiment 38 (lattices.heavy_hex)."""
    g = nx.hexagonal_lattice_graph(m, k)
    verts = {v: i for i, v in enumerate(g.nodes())}
    H = nx.Graph()
    H.add_nodes_from(range(len(verts)))
    nxt = len(verts)
    for u, v in g.edges():
        H.add_edge(verts[u], nxt)
        H.add_edge(nxt, verts[v])
        nxt += 1
    order = list(nx.utils.reverse_cuthill_mckee_ordering(H))
    Hr = nx.relabel_nodes(H, {old: new for new, old in enumerate(order)})
    edges = sorted(tuple(sorted(e)) for e in Hr.edges())
    ecc = nx.eccentricity(Hr)
    vertex_qubits = [rel for old, rel in ((o, list(order).index(o)) for o in range(len(verts)))]
    bulk = min(vertex_qubits, key=lambda v: (-Hr.degree(v), ecc[v], v))
    nb = min(Hr.neighbors(bulk))
    n = Hr.number_of_nodes()
    return Lattice(f"heavyhex{n}", n, edges, bulk, tuple(sorted((bulk, nb))), "heavy_hex",
                   {"m": m, "k": k, "n_vertex_qubits": len(verts), "n_edge_qubits": n - len(verts)})


def patch_lattice() -> Lattice:
    return heavy_hex(1, 2)


def exp38_exact(theta: float = 0.8, steps: int = 20, path: Path = EXP38_RESULTS) -> dict | None:
    """Exact ⟨Z_b⟩, M and ⟨Z_b Z_c⟩ of experiment 38 (statevector) for (θ_h, steps), or None if unavailable."""
    try:
        R = json.loads(Path(path).read_text())
        ex = R["metrics"]["kicked_ising"]["per_theta"][f"{theta:.4f}"]["exact"]
        return {k: float(ex[k][steps - 1]) for k in ("z_bulk", "m", "zz_bulk")} | {"source": str(path.name)}
    except (OSError, KeyError, IndexError, ValueError):
        return None


def append_kicked_ising(qc, phys: list[int], lat: Lattice, theta: float, steps: int) -> None:
    """Append `steps` Floquet steps on physical qubits phys[i] (lattice qubit i); CZ + rz form of rzz(−π/2)."""
    for _ in range(steps):
        for i, j in lat.edges:
            qc.cz(phys[i], phys[j])
            qc.rz(-math.pi / 2, phys[i])
            qc.rz(-math.pi / 2, phys[j])
        for i in range(lat.n):
            qc.rx(theta, phys[i])
