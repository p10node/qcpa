"""Classical referees for ⟨Z-string⟩ after k kicked-Ising steps, with the class of each number:

* "exact"      — full statevector (qcore `aer`, n ≤ 24): certifies;
* "clifford"   — θ_h = π/2, Stim tableau (any n): certifies;
* "lightcone"  — the backward light cone of the observable's support, cone = ball(support, k − 1), simulated as the
                 induced sub-circuit with the `aer` statevector while it has ≤ max_qubits qubits: certifies;
* "spd"        — sparse Pauli dynamics with truncation δ (uncontrolled error; the δ-spread is reported): bounds only;
* "mps"        — quimb CircuitMPS with bond dimension χ on the RCM ordering (fidelity estimate reported): bounds only.

Light-cone argument (README §2): the step is RZZ layers followed by an RX layer; going backwards, each RX layer keeps
the support of a Heisenberg-evolved string and each RZZ layer widens it by one coupler, and the first RZZ layer acts
on |0…0⟩, an eigenstate of every ZZ, so it only contributes a phase. Hence after k steps only gates inside
ball(support, k − 1) matter, and gates on couplers that leave the ball act either outside the support at their time or
in the first layer. Checked against the full statevector in tests/test_encoding.py."""
from __future__ import annotations

import math
import time

import networkx as nx
import numpy as np
from qcore import Circuit, get_backend
from qcore.ir import Gate

from .circuits import ZZ_ANGLE, ki_circuit, kicked_ising_step, support_of
from .lattices import Lattice, ball

CERTIFYING = ("exact", "clifford", "lightcone")


# ---------------------------------------------------------------------------------------------- probabilities
def z_from_probs(p: np.ndarray, n: int, support) -> float:
    """⟨Π_{q∈support} Z_q⟩ from a big-endian probability vector (qubit 0 = most significant bit)."""
    idx = np.arange(p.size, dtype=np.int64)
    par = np.zeros(p.size, dtype=np.int64)
    for q in support:
        par ^= (idx >> (n - 1 - q)) & 1
    return float(p @ (1 - 2 * par))


def all_z(p: np.ndarray, n: int) -> np.ndarray:
    out = np.empty(n)
    for q in range(n):
        t = p.reshape(2 ** q, 2, -1).sum(axis=(0, 2))
        out[q] = t[0] - t[1]
    return out


_SV = {}


def _sv_backend(seed: int = 0):
    if "aer" not in _SV:
        _SV["aer"] = get_backend("aer", seed=seed)
    return _SV["aer"]


def statevector_probs(c: Circuit) -> np.ndarray:
    psi = _sv_backend().statevector(c)
    p = np.abs(psi) ** 2
    return p / p.sum()


def exact_values(lat: Lattice, theta: float, k: int, strings: list[str], max_qubits: int = 24) -> list[float] | None:
    if lat.n > max_qubits:
        return None
    p = statevector_probs(ki_circuit(lat, theta, k))
    zs = all_z(p, lat.n)
    out = []
    for s in strings:
        sup = support_of(s)
        out.append(float(zs[sup[0]]) if len(sup) == 1 else z_from_probs(p, lat.n, sup))
    return out


# ---------------------------------------------------------------------------------------------- light cone
def cone(lat: Lattice, support, k: int, g: nx.Graph | None = None) -> list[int]:
    return sorted(ball(g or lat.graph(), support, max(k - 1, 0)))


def sub_circuit(lat: Lattice, nodes, theta: float, k: int) -> tuple[Circuit, dict]:
    loc = {q: i for i, q in enumerate(nodes)}
    c = Circuit(len(nodes), name="lightcone")
    zz = [[(loc[i], loc[j]) for i, j in col if i in loc and j in loc] for col in lat.colours]
    for _ in range(k):
        for col in zz:
            for i, j in col:
                c.gates.append(Gate("rzz", (i, j), (ZZ_ANGLE,)))
        for q in range(len(nodes)):
            c.gates.append(Gate("rx", (q,), (float(theta),)))
    return c, loc


def lightcone_values(lat: Lattice, theta: float, k: int, strings: list[str], max_qubits: int = 22) -> dict:
    """{index: (value, cone size)} for every string whose cone has ≤ max_qubits qubits. Cones are packed greedily
    (in RCM order) into simulation sets of ≤ max_qubits qubits; one statevector serves every string inside its set."""
    g = lat.graph()
    cones = {i: set(cone(lat, support_of(s), k, g)) for i, s in enumerate(strings)}
    todo = sorted((i for i, c in cones.items() if len(c) <= max_qubits), key=lambda i: (min(cones[i]), i))
    out: dict[int, tuple[float, int]] = {}
    t0 = time.perf_counter()
    n_sims = 0
    while todo:
        S = set(cones[todo[0]])
        members = [todo[0]]
        for i in todo[1:]:
            if len(S | cones[i]) <= max_qubits:
                S |= cones[i]
                members.append(i)
        nodes = sorted(S)
        c, loc = sub_circuit(lat, nodes, theta, k)
        p = statevector_probs(c)
        n_sims += 1
        for i in members:
            out[i] = (z_from_probs(p, len(nodes), [loc[q] for q in support_of(strings[i])]), len(cones[i]))
        todo = [i for i in todo if i not in members]
    return {"values": out, "n_sims": n_sims, "time_s": time.perf_counter() - t0,
            "max_cone": max((len(c) for c in cones.values()), default=0)}


# ---------------------------------------------------------------------------------------------- Clifford (Stim)
def stim_circuit(lat: Lattice, theta: float, k: int):
    """θ_h must be a multiple of π/2. RZZ(−π/2) ∝ SQRT_ZZ_DAG, RX(m·π/2) ∝ I / SQRT_X / X / SQRT_X_DAG."""
    import stim
    m = round(theta / (math.pi / 2))
    if abs(theta - m * math.pi / 2) > 1e-9:
        raise ValueError("Stim referee needs θ_h ∈ (π/2)·Z")
    rx = ("", "SQRT_X", "X", "SQRT_X_DAG")[m % 4]
    lines = []
    for _ in range(k):
        for col in lat.colours:
            if col:
                lines.append("SQRT_ZZ_DAG " + " ".join(f"{i} {j}" for i, j in col))
        if rx:
            lines.append(rx + " " + " ".join(str(q) for q in range(lat.n)))
    return stim.Circuit("\n".join(lines))


def _sim(lat: Lattice, theta: float, k: int):
    import stim
    sim = stim.TableauSimulator()
    sim.set_num_qubits(lat.n)
    sim.do(stim_circuit(lat, theta, k))
    return sim


def clifford_values(lat: Lattice, theta: float, k: int, strings: list[str]) -> list[float]:
    import stim
    sim = _sim(lat, theta, k)
    return [float(sim.peek_observable_expectation(stim.PauliString(s.replace("I", "_")))) for s in strings]


def z_stabilizer(lat: Lattice, k: int, theta: float = math.pi / 2, max_rounds: int = 200) -> dict | None:
    """A low-weight Z-type stabilizer of U^k|0…0⟩ at the Clifford point (value ±1 there, so it tests bias where noise
    pulls the raw value towards 0). Gaussian elimination of the canonical stabilizers on their X part gives the Z-type
    subgroup; the lightest element (preferring support close to the bulk qubit) of the basis and its pairwise
    products is then reduced greedily. None if the subgroup is trivial."""
    import stim
    sim = _sim(lat, theta, k)
    gens = [g for g in sim.canonical_stabilizers()]
    n = lat.n
    rows = list(gens)
    piv_row = 0
    for q in range(n):                                   # eliminate X components column by column
        pr = next((r for r in range(piv_row, len(rows)) if rows[r].to_numpy()[0][q]), None)
        if pr is None:
            continue
        rows[piv_row], rows[pr] = rows[pr], rows[piv_row]
        for r in range(len(rows)):
            if r != piv_row and rows[r].to_numpy()[0][q]:
                rows[r] = rows[r] * rows[piv_row]
        piv_row += 1
    zrows = [r for r in rows[piv_row:] if not r.to_numpy()[0].any()]
    if not zrows:
        return None
    dist = nx.single_source_shortest_path_length(lat.graph(), lat.bulk)

    def key(p):
        zs = np.nonzero(p.to_numpy()[1])[0]
        return (len(zs), float(np.mean([dist[q] for q in zs])) if len(zs) else 0.0)

    cands = list(zrows) + [a * b for i, a in enumerate(zrows) for b in zrows[i + 1:]]
    best = min(cands, key=key)
    for _ in range(max_rounds):                          # greedy weight reduction
        improved = False
        for b in zrows:
            t = best * b
            if key(t) < key(best) and key(t)[0] > 0:
                best, improved = t, True
        if not improved:
            break
    zs = np.nonzero(best.to_numpy()[1])[0]
    s = "".join("Z" if q in set(zs.tolist()) else "I" for q in range(n))
    val = float(sim.peek_observable_expectation(stim.PauliString(s.replace("I", "_"))))
    return {"string": s, "weight": int(len(zs)), "value": val, "z_subgroup_dim": len(zrows),
            "mean_distance_to_bulk": key(best)[1]}


# ---------------------------------------------------------------------------------------------- MPS
def _site_arrays(psi, n: int) -> list[np.ndarray]:
    """MPS site tensors as (left, right, phys) numpy arrays (dummy bonds of size 1 at the ends)."""
    out = []
    for i in range(n):
        t = psi[i]
        left = psi.bond(i - 1, i) if i > 0 else None
        right = psi.bond(i, i + 1) if i < n - 1 else None
        order = [x for x in (left, right) if x is not None] + [psi.site_ind(i)]
        a = np.asarray(t.transpose(*order).data)
        if left is None:
            a = a[None, ...]
        if right is None:
            a = a[:, None, :] if a.ndim == 2 else a
        out.append(a)
    return out


def mps_z_expectations(psi, n: int, strings: list[str]) -> list[float]:
    """⟨Z-string⟩ / ⟨ψ|ψ⟩ by transfer matrices: left/right environments once (O(n χ³)) for all single-Z strings, one
    sweep per longer string."""
    A = _site_arrays(psi, n)
    zsign = np.array([1.0, -1.0])
    L = [np.ones((1, 1), dtype=complex)]
    for a in A:
        L.append(np.einsum("ab,acp,bdp->cd", L[-1], a.conj(), a, optimize=True))
    Rr = [np.ones((1, 1), dtype=complex)]
    for a in reversed(A):
        Rr.append(np.einsum("acp,bdp,cd->ab", a.conj(), a, Rr[-1], optimize=True))
    Rr = Rr[::-1]                                         # Rr[i] = environment of sites i..n-1
    norm = float(np.real(L[-1][0, 0]))
    out = []
    for st in strings:
        sup = support_of(st)
        if len(sup) == 1:
            q = sup[0]
            v = np.einsum("ab,acp,p,bdp,cd->", L[q], A[q].conj(), zsign, A[q], Rr[q + 1], optimize=True)
        else:
            sset = set(sup)
            E = np.ones((1, 1), dtype=complex)
            for i, a in enumerate(A):
                if i in sset:
                    E = np.einsum("ab,acp,p,bdp->cd", E, a.conj(), zsign, a, optimize=True)
                else:
                    E = np.einsum("ab,acp,bdp->cd", E, a.conj(), a, optimize=True)
            v = E[0, 0]
        out.append(float(np.real(v)) / norm)
    return out


def mps_values(lat: Lattice, theta: float, steps: list[int], strings: list[str], chi: int, cutoff: float = 1e-10,
               time_limit: float | None = None) -> dict:
    """quimb CircuitMPS (qubit i = MPS site i, RCM order) applied step by step; at each requested step every string is
    evaluated by transfer matrices (`mps_z_expectations`)."""
    import quimb.tensor as qtn
    circ = qtn.CircuitMPS(lat.n, max_bond=chi, cutoff=cutoff)
    step = kicked_ising_step(lat, theta)
    out = {"chi": chi, "values": {}, "fidelity_estimate": {}, "max_bond": {}, "time_s": {}, "status": "ok"}
    t0 = time.perf_counter()
    for s in range(1, max(steps) + 1):
        for g in step.gates:
            circ.apply_gate("RZZ" if g.name == "rzz" else "RX", g.params[0], *g.qubits)
        if s in steps:
            out["values"][str(s)] = mps_z_expectations(circ.psi, lat.n, strings)
            out["fidelity_estimate"][str(s)] = float(circ.fidelity_estimate())
            out["max_bond"][str(s)] = int(circ.psi.max_bond())
            out["time_s"][str(s)] = time.perf_counter() - t0
        if time_limit is not None and time.perf_counter() - t0 > time_limit:
            out["status"] = "time_limit"
            break
    return out


def lightcone_mps_value(lat: Lattice, theta: float, k: int, string: str, chi: int) -> dict:
    """MPS (bond χ) of the light-cone sub-circuit of one string: near-exact when the cone is small, with the MPS
    fidelity estimate as the quality flag."""
    import quimb.tensor as qtn
    nodes = cone(lat, support_of(string), k)
    sub = lat.graph().subgraph(nodes)
    order = list(nx.utils.reverse_cuthill_mckee_ordering(sub))
    c, loc = sub_circuit(lat, order, theta, k)
    circ = qtn.CircuitMPS(len(order), max_bond=chi, cutoff=1e-12)
    t0 = time.perf_counter()
    for g in c.gates:
        circ.apply_gate("RZZ" if g.name == "rzz" else "RX", g.params[0], *g.qubits)
    local = "".join("Z" if q in set(support_of(string)) else "I" for q in order)
    v = mps_z_expectations(circ.psi, len(order), [local])[0]
    return {"value": v, "cone": len(order), "chi": chi, "fidelity_estimate": float(circ.fidelity_estimate()),
            "max_bond": int(circ.psi.max_bond()), "time_s": time.perf_counter() - t0}
