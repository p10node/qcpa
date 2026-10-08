"""Exact light-cone referee for shallow circuits.

For a Z-type observable with support S₀ measured after k Floquet steps on |0…0⟩, only the qubits within graph distance
k − 1 of S₀ matter: going backwards, each RZZ layer widens the support by one coupler (RX layers do not), and the
first RZZ layer acts on |0…0⟩, an eigenstate, so it contributes a global phase only. Because heavy-hex is bipartite,
every coupler with both ends in a ball touches its interior, so simulating the sub-circuit induced on
cone = ball(S₀, k − 1) — every gate of the full circuit whose qubits all lie in the cone — gives ⟨O⟩ exactly
(proof in README §2; checked against the full statevector in tests/test_lightcone.py). The cone is simulated with the
qcore `aer` statevector while it has ≤ `max_qubits` qubits.

For the magnetisation every qubit needs its own cone; cones are packed greedily into simulation sets of
≤ max_qubits qubits, and one statevector of a set gives every ⟨Z_q⟩ whose cone it contains."""
from __future__ import annotations

import math
import time

import networkx as nx
import numpy as np
from qcore import Circuit
from qcore.ir import Gate

from .circuits import ZZ_ANGLE
from .device import ChipGraph, ball


def cone(cg: ChipGraph, support, k: int, g: nx.Graph | None = None) -> list[int]:
    g = g or cg.graph()
    return sorted(ball(g, support, max(k - 1, 0)))


def sub_circuit(cg: ChipGraph, nodes: list[int], theta: float, k: int) -> tuple[Circuit, dict[int, int]]:
    """The kicked-Ising circuit induced on `nodes` (local qubit index = position in `nodes`)."""
    loc = {q: i for i, q in enumerate(nodes)}
    c = Circuit(len(nodes), name="lightcone")
    zz = [[(loc[i], loc[j]) for i, j in col if i in loc and j in loc] for col in cg.colours]
    for _ in range(k):
        for col in zz:
            for i, j in col:
                c.gates.append(Gate("rzz", (i, j), (ZZ_ANGLE,)))
        for q in range(len(nodes)):
            c.gates.append(Gate("rx", (q,), (float(theta),)))
    return c, loc


def _z_from_probs(p: np.ndarray, n: int, qubits) -> float:
    """⟨Π_{q ∈ qubits} Z_q⟩ from a big-endian probability vector."""
    idx = np.arange(p.size)
    par = np.zeros(p.size, dtype=np.int64)
    for q in qubits:
        par ^= (idx >> (n - 1 - q)) & 1
    return float(p @ (1 - 2 * par))


def pack_cones(cones: dict, max_qubits: int) -> list[tuple[list[int], list]]:
    """Greedy packing: [(simulation set, [keys whose cone ⊆ set])]. Keys whose cone alone exceeds max_qubits are skipped."""
    todo = {k: set(v) for k, v in cones.items() if len(v) <= max_qubits}
    out = []
    while todo:
        k0 = min(todo, key=lambda k: (-len(todo[k]), str(k)))
        S = set(todo.pop(k0))
        members = [k0]
        while True:
            best, best_size = None, None
            for k, cset in todo.items():
                u = len(S | cset)
                if u <= max_qubits and (best_size is None or u < best_size or (u == best_size and str(k) < str(best))):
                    best, best_size = k, u
            if best is None:
                break
            S |= todo.pop(best)
            members.append(best)
        # anything else already inside S comes for free
        for k in [k for k, cset in todo.items() if cset <= S]:
            todo.pop(k)
            members.append(k)
        out.append((sorted(S), members))
    return out


def exact_values(cg: ChipGraph, theta: float, k: int, observables: dict[str, list[int]], all_sites: bool,
                 max_qubits: int = 22, backend=None) -> dict:
    """Exact ⟨Z-string⟩ for every named observable whose cone fits, plus (all_sites) ⟨Z_q⟩ for every qubit q whose cone
    fits, by statevectors of light-cone sub-circuits. Returns values, cone sizes, the number of simulations and time."""
    from qcore import get_backend
    be = backend or get_backend("aer", seed=0)
    g = cg.graph()
    cones = {name: cone(cg, sup, k, g) for name, sup in observables.items()}
    if all_sites:
        site = {q: cone(cg, [q], k, g) for q in range(cg.n)}
        if max(len(v) for v in site.values()) <= max_qubits:      # M is exact only if every site's cone fits
            for q, v in site.items():
                cones[("site", q)] = v
        else:
            all_sites = False
    t0 = time.perf_counter()
    packs = pack_cones(cones, max_qubits)
    vals: dict = {}
    for nodes, members in packs:
        circ, loc = sub_circuit(cg, nodes, theta, k)
        psi = be.statevector(circ)
        p = np.abs(psi) ** 2
        p /= p.sum()
        for key in members:
            sup = [key[1]] if isinstance(key, tuple) else observables[key]
            vals[key] = _z_from_probs(p, len(nodes), [loc[q] for q in sup])
    sites = None
    if all_sites:
        if all(("site", q) in vals for q in range(cg.n)):
            sites = [vals[("site", q)] for q in range(cg.n)]
    named = {name: vals.get(name) for name in observables}
    return {"values": named, "sites": sites, "m": float(np.mean(sites)) if sites is not None else None,
            "cone_sizes": {name: len(cones[name]) for name in observables},
            "site_cone_max": max(len(cone(cg, [q], k, g)) for q in range(cg.n)) if cg.n <= 400 else None,
            "n_simulations": len(packs), "max_qubits": max_qubits, "time_s": time.perf_counter() - t0}


def cone_size_table(cg: ChipGraph, observables: dict[str, list[int]], ks) -> dict:
    g = cg.graph()
    out = {}
    for k in ks:
        row = {name: len(cone(cg, sup, k, g)) for name, sup in observables.items()}
        row["site_max"] = max(len(cone(cg, [q], k, g)) for q in range(cg.n))
        out[str(k)] = row
    return out


def mps_values(cg: ChipGraph, theta: float, k: int, observables: dict[str, list[int]], chi: int = 256,
               max_qubits: int = 64, cutoff: float = 1e-12) -> dict:
    """Light-cone MPS: the same induced sub-circuit as `exact_values`, too big for a statevector, simulated as an MPS
    (quimb, RCM order of the cone) with bond dimension χ. With truncation fidelity F the error on any ⟨O⟩ with
    ‖O‖ = 1 is ≤ 2√(1 − F) (for the MPS state it describes; F is quimb's product-of-truncations estimate), so a
    converged run (F ≥ 1 − 10⁻⁶ → ≤ 2·10⁻³, far below shot noise) is an exact referee in practice."""
    import networkx as nx
    from .device import induced
    from .mps import mps_arrays, z_expectations
    import quimb.tensor as qtn
    g = cg.graph()
    out = {}
    for name, sup in observables.items():
        nodes = cone(cg, sup, k, g)
        if len(nodes) > max_qubits:
            out[name] = {"cone": len(nodes), "status": "cone too large"}
            continue
        t0 = time.perf_counter()
        sub = induced(cg, nodes, f"cone_{name}_k{k}")
        rel = {old: new for new, old in enumerate(sub.dropped["parent_logical"])}
        circ = qtn.CircuitMPS(sub.n, max_bond=chi, cutoff=cutoff)
        for _ in range(k):
            for col in sub.colours:
                for i, j in col:
                    circ.apply_gate("RZZ", ZZ_ANGLE, i, j)
            for q in range(sub.n):
                circ.apply_gate("RX", float(theta), q)
        _, st = z_expectations(mps_arrays(circ.psi), {"o": [rel[q] for q in sup]})
        F = float(circ.fidelity_estimate())
        out[name] = {"value": st["o"], "fidelity_estimate": F, "error_bound": 2 * math.sqrt(max(0.0, 1 - F)),
                     "cone": len(nodes), "chi": chi, "max_bond": int(circ.psi.max_bond()), "bandwidth": sub.bandwidth,
                     "time_s": time.perf_counter() - t0, "status": "ok"}
    return out
