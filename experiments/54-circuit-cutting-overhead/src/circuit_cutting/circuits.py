"""Circuits on the qcore IR (every circuit acts on |0…0⟩) and their bipartition into two fragments.

Kicked Ising on an open chain — the brickwork of experiment 38 (`experiments/38-ising-dynamics-trotter-utility`,
`src/ising_dynamics/circuits.py`, `kicked_ising_step`; copied, not imported: experiments stay independent), after
Kim et al., Nature 618, 500 (2023): one Floquet step is [Π_i RX(θ_h)] · [Π_<ij> RZZ(−π/2)]. Experiment 38 applies
the RZZ layer first; on |0…0⟩ that first layer is a global phase, and a last RZZ layer before Z readout commutes
with every observable used here. Either way one of the k cut gates would be idle while still costing γ in the
sampler. We therefore prepend one RX(θ_h) layer: circuit(k) = [step]^k · RX(θ_h)-layer, so all k RZZ layers — and
the k cut gates, one per layer on the middle edge — act non-trivially on Z-basis observables.

QAOA p = 1 for MaxCut on a two-block graph: two random 3-regular halves joined by a few separator edges; the cost
layer exp(−iγC) with C = Σ_(uv) (1 − Z_u Z_v)/2 is Π RZZ(−γ) up to a phase, the mixer Π RX(2β)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from qcore import Circuit
from qcore.ir import Gate

from .qpd import QPD, rzz_qpd, wire_qpd

DIAG_GATES = {"id", "z", "s", "sdg", "t", "tdg", "rz", "p", "rzz", "cz"}


# ------------------------------------------------------------------------------------------------ circuits
def kicked_ising_chain(n: int, k: int, theta_h: float, theta_zz: float = -math.pi / 2,
                       theta_cut: float | None = None) -> Circuit:
    """RX layer, then k × [RZZ(θ_zz) on every chain edge, RX(θ_h) layer]. The middle edge (n/2 − 1, n/2) — the
    cut edge — uses θ_cut (default θ_zz)."""
    h = n // 2
    tc = theta_zz if theta_cut is None else theta_cut
    c = Circuit(n, name=f"ki_chain{n}_k{k}")
    for q in range(n):
        c.rx(theta_h, q)
    for _ in range(k):
        for i in range(n - 1):
            c.rzz(tc if i == h - 1 else theta_zz, i, i + 1)
        for q in range(n):
            c.rx(theta_h, q)
    return c


def two_block_graph(n_half: int, n_sep: int, seed: int = 0, max_sep: int = 4) -> tuple[nx.Graph, list[int], list[tuple[int, int]]]:
    """Two random 3-regular graphs on n_half nodes (left = 0..n_half−1, right = n_half..2n_half−1) joined by the first
    n_sep of max_sep separator edges with distinct endpoints (nested: the 3-edge graph contains the 2-edge one)."""
    rng = np.random.default_rng(seed)
    gl = nx.random_regular_graph(3, n_half, seed=int(rng.integers(1 << 30)))
    gr = nx.random_regular_graph(3, n_half, seed=int(rng.integers(1 << 30)))
    G = nx.Graph()
    G.add_nodes_from(range(2 * n_half))
    G.add_edges_from(gl.edges())
    G.add_edges_from((u + n_half, v + n_half) for u, v in gr.edges())
    lu = rng.choice(n_half, size=max_sep, replace=False)
    ru = rng.choice(n_half, size=max_sep, replace=False) + n_half
    sep = [(int(a), int(b)) for a, b in zip(lu, ru)][:n_sep]
    G.add_edges_from(sep)
    return G, list(range(n_half)), sep


def qaoa_p1(G: nx.Graph, gamma: float, beta: float) -> Circuit:
    n = G.number_of_nodes()
    c = Circuit(n, name=f"qaoa_p1_n{n}")
    for q in range(n):
        c.h(q)
    for u, v in sorted(tuple(sorted(e)) for e in G.edges()):
        c.rzz(-gamma, u, v)
    for q in range(n):
        c.rx(2 * beta, q)
    return c


def qaoa_p1_edge_expectations(G: nx.Graph, gamma: float, beta: float) -> dict[tuple[int, int], float]:
    """Analytic p = 1 ⟨Z_u Z_v⟩ for unweighted MaxCut (Wang, Hadfield, Jiang & Rieffel, PRA 97, 022304 (2018)):
    ⟨C_uv⟩ = ½ + ¼ sin4β sinγ (cos^d γ + cos^e γ) − ¼ sin²2β cos^(d+e−2f) γ (1 − cos^f 2γ), d = deg u − 1,
    e = deg v − 1, f = #triangles on (u, v); ⟨Z_u Z_v⟩ = 1 − 2⟨C_uv⟩. Checked against the statevector in tests."""
    out = {}
    for u, v in G.edges():
        d, e = G.degree(u) - 1, G.degree(v) - 1
        f = len(set(G[u]) & set(G[v]))
        cuv = (0.5 + 0.25 * math.sin(4 * beta) * math.sin(gamma) * (math.cos(gamma) ** d + math.cos(gamma) ** e)
               - 0.25 * math.sin(2 * beta) ** 2 * math.cos(gamma) ** (d + e - 2 * f) * (1 - math.cos(2 * gamma) ** f))
        out[tuple(sorted((u, v)))] = 1.0 - 2.0 * cuv
    return out


def qaoa_p1_optimal_angles(G: nx.Graph, grid: int = 60) -> tuple[float, float, float]:
    """Maximise the analytic expected cut over (γ, β) ∈ (0, π/2] × (0, π/2]: grid search + Nelder–Mead refine."""
    from scipy.optimize import minimize
    E = G.number_of_edges()

    def neg(x):
        zz = qaoa_p1_edge_expectations(G, x[0], x[1])
        return -(E - sum(zz.values())) / 2

    best = min(((neg((g, b)), g, b) for g in np.linspace(0.02, math.pi / 2, grid) for b in np.linspace(0.02, math.pi / 2, grid)))
    r = minimize(neg, [best[1], best[2]], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9})
    return float(r.x[0]), float(r.x[1]), float(-r.fun)


# ------------------------------------------------------------------------------------------------ bipartition
@dataclass
class CutProblem:
    """Two fragments of an n-qubit circuit. `progs[side]` is the fragment program on local qubits: items
    ("gate", Gate) or ("cut", j, q) — the slot of cut j on local qubit q, where the local op of the drawn QPD term
    acts. `observed[side]` maps global qubit → local qubit for the qubits whose final Z value is read there."""
    name: str
    n: int
    full: Circuit
    sizes: dict[str, int]
    progs: dict[str, list]
    qpds: list[QPD]
    observed: dict[str, dict[int, int]]
    info: dict = field(default_factory=dict)

    @property
    def k(self) -> int:
        return len(self.qpds)

    @property
    def gamma(self) -> float:
        return float(np.prod([q.gamma for q in self.qpds]))


def gate_cut(full: Circuit, left: list[int], name: str | None = None) -> CutProblem:
    """Cut every RZZ / CZ that crosses the bipartition (left, rest). CZ = e^{iπ/4} (RZ(π/2) ⊗ RZ(π/2)) RZZ(−π/2):
    the local RZs go to the fragments and the RZZ(−π/2) is cut. Other crossing gates are rejected."""
    L = list(left)
    R = [q for q in range(full.n_qubits) if q not in set(L)]
    loc = {**{q: ("L", i) for i, q in enumerate(L)}, **{q: ("R", i) for i, q in enumerate(R)}}
    progs = {"L": [], "R": []}
    qpds: list[QPD] = []
    for g in full.gates:
        if g.name == "measure":
            continue
        sides = {loc[q][0] for q in g.qubits}
        if len(sides) == 1:
            s = sides.pop()
            progs[s].append(("gate", Gate(g.name, tuple(loc[q][1] for q in g.qubits), g.params)))
            continue
        a, b = g.qubits
        if loc[a][0] == "R":
            a, b = b, a
        if g.name == "rzz":
            theta = g.params[0]
        elif g.name == "cz":
            theta = -math.pi / 2
            progs["L"].append(("gate", Gate("rz", (loc[a][1],), (math.pi / 2,))))
            progs["R"].append(("gate", Gate("rz", (loc[b][1],), (math.pi / 2,))))
        else:
            raise ValueError(f"cannot cut a crossing {g.name}")
        j = len(qpds)
        qpds.append(rzz_qpd(theta))
        progs["L"].append(("cut", j, loc[a][1]))
        progs["R"].append(("cut", j, loc[b][1]))
    observed = {"L": {q: i for i, q in enumerate(L)}, "R": {q: i for i, q in enumerate(R)}}
    return CutProblem(name or full.name, full.n_qubits, full, {"L": len(L), "R": len(R)}, progs, qpds, observed,
                      {"left": L, "right": R, "cut": "gate"})


def wire_cut_chain_k1(n: int, theta_h: float, theta_zz: float = -math.pi / 2, theta_cut: float | None = None) -> CutProblem:
    """The k = 1 kicked-Ising chain cut through one *wire* instead of the middle gate: qubit b = n/2 starts in the
    right fragment (RX, RZZ(b, b+1)), is measured there in a Pauli basis and re-prepared in the left fragment, where
    the middle RZZ(a, b) and its last RX act and its Z is read. All RZZ of the layer commute, so this ordering is the
    same circuit. Left fragment: qubits 0..b (b on local qubit n/2); right fragment: b..n−1 (b's final value unused)."""
    h = n // 2
    b = h
    tc = theta_zz if theta_cut is None else theta_cut
    full = kicked_ising_chain(n, 1, theta_h, theta_zz, theta_cut)
    L = []
    for q in range(h):
        L.append(("gate", Gate("rx", (q,), (theta_h,))))
    L.append(("cut", 0, h))                                     # prepare b' on local qubit h
    for i in range(h - 1):
        L.append(("gate", Gate("rzz", (i, i + 1), (theta_zz,))))
    L.append(("gate", Gate("rzz", (h - 1, h), (tc,))))
    for q in range(h + 1):
        L.append(("gate", Gate("rx", (q,), (theta_h,))))
    R = []
    m = n - h
    for q in range(m):
        R.append(("gate", Gate("rx", (q,), (theta_h,))))
    for i in range(m - 1):
        R.append(("gate", Gate("rzz", (i, i + 1), (theta_zz,))))
    R.append(("cut", 0, 0))                                     # measure b in the drawn basis
    for q in range(1, m):
        R.append(("gate", Gate("rx", (q,), (theta_h,))))
    observed = {"L": {**{q: q for q in range(h)}, b: h}, "R": {h + i: i for i in range(1, m)}}
    return CutProblem(f"wire_chain{n}_k1", n, full, {"L": h + 1, "R": m}, {"L": L, "R": R}, [wire_qpd()], observed,
                      {"left": list(range(h)), "right": list(range(h, n)), "cut": "wire", "moved_qubit": b})


# ------------------------------------------------------------------------------------------------ observables
@dataclass
class Observable:
    """const + Σ w · Π_{q ∈ mono} Z_q (global qubits)."""
    name: str
    terms: list[tuple[float, tuple[int, ...]]]
    const: float = 0.0
    pauli_product: bool = False            # a single ±1-valued Z string (its per-shot variance is γ^{2k} − ⟨O⟩²)


def obs_z(q: int) -> Observable:
    return Observable(f"Z{q}", [(1.0, (q,))], pauli_product=True)


def obs_zz(a: int, b: int) -> Observable:
    return Observable(f"Z{a}Z{b}", [(1.0, (a, b))], pauli_product=True)


def obs_magnetisation(n: int) -> Observable:
    return Observable("M", [(1.0 / n, (q,)) for q in range(n)])


def obs_cut_fraction(G: nx.Graph) -> Observable:
    E = G.number_of_edges()
    return Observable("cut_fraction", [(-0.5 / E, tuple(sorted(e))) for e in G.edges()], const=0.5)
