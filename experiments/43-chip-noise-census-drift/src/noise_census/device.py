"""Device graph, CZ-layer edge colouring, per-qubit calibration snapshot and the witness patch, all read from the
backend at build time (no hard-coded qubit numbers).

* usable qubits: every qubit with `measure` and `sx` in the target (real IBM targets drop faulty qubits);
* CZ edges: undirected `cz` pairs of the target whose calibrated error is < `max_cz_error` (IBM marks a broken coupler
  with error 1.0; fake_fez has 7 such pairs) and whose qubits have sx error < `max_q_error`;
* colouring: heavy-hex is bipartite with maximum degree 3, so by König's theorem its edges split into exactly 3
  perfect-or-partial matchings; `edge_colouring` does it by Kempe-chain (alternating path) flips;
* calibration: per-qubit T1, T2, readout error, P(1|0), P(0|1), sx / x error and per-edge CZ error and duration from
  backend.properties() (target as fallback) — the referee the census is compared with;
* witness patch: the union of two 12-cycles of the device graph sharing a 3-qubit path is a 21-qubit heavy-hex patch,
  mapped onto experiment 38's lattice numbering by graph isomorphism; the patch with the lowest summed CZ + readout
  error wins (what the transpiler's VF2 layout does), ties broken by qubit numbers."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import networkx as nx
from networkx.algorithms import isomorphism


def _err(target, gate: str, qargs: tuple) -> float | None:
    if gate not in target.operation_names:
        return None
    props = target[gate].get(tuple(qargs))
    if props is None and len(qargs) == 2:
        props = target[gate].get(tuple(reversed(qargs)))
    return None if props is None or props.error is None else float(props.error)


def _dur(target, gate: str, qargs: tuple) -> float | None:
    if gate not in target.operation_names:
        return None
    props = target[gate].get(tuple(qargs)) or (target[gate].get(tuple(reversed(qargs))) if len(qargs) == 2 else None)
    return None if props is None or props.duration is None else float(props.duration)


@dataclass
class DeviceGraph:
    backend: str
    num_qubits: int
    qubits: list[int]                       # measured / benchmarked qubits (ascending)
    edges: list[tuple[int, int]]            # usable CZ edges (sorted pairs)
    excluded_edges: list[tuple[int, int]]   # coupling-map edges left out of the CZ layers (broken / missing error)
    colours: list[list[tuple[int, int]]] = field(default_factory=list)

    def graph(self) -> nx.Graph:
        g = nx.Graph()
        g.add_nodes_from(self.qubits)
        g.add_edges_from(self.edges)
        return g


def device_graph(backend, max_cz_error: float = 0.5, max_q_error: float = 0.5) -> DeviceGraph:
    t = backend.target
    n = backend.num_qubits
    qubits = [q for q in range(n) if (q,) in t["measure"] and (q,) in t["sx"]]
    qset = set(qubits)
    twoq = "cz" if "cz" in t.operation_names else next(g for g in t.operation_names
                                                       if getattr(t.operation_from_name(g), "num_qubits", 0) == 2)
    all_edges = sorted({tuple(sorted(e)) for e in t[twoq] if e is not None and len(e) == 2})
    bad_q = {q for q in qubits if (_err(t, "sx", (q,)) or 0.0) >= max_q_error}
    edges, excluded = [], []
    for u, v in all_edges:
        e = _err(t, twoq, (u, v))
        if u in qset and v in qset and e is not None and e < max_cz_error and u not in bad_q and v not in bad_q:
            edges.append((u, v))
        else:
            excluded.append((u, v))
    dg = DeviceGraph(backend.name, n, qubits, edges, excluded)
    dg.colours = edge_colouring(edges)
    return dg


def edge_colouring(edges: list[tuple[int, int]], n_colours: int | None = None) -> list[list[tuple[int, int]]]:
    """Proper edge colouring of a bipartite graph with Δ colours (König) by alternating-path flips; raises on a
    non-bipartite graph. Deterministic for a given edge order."""
    g = nx.Graph()
    g.add_edges_from(edges)
    if g.number_of_edges() == 0:
        return [[] for _ in range(n_colours or 3)]
    if not nx.is_bipartite(g):
        raise ValueError("coupling graph is not bipartite; heavy-hex should be")
    delta = max(d for _, d in g.degree())
    k = max(delta, n_colours or 0)
    at: dict[int, dict[int, tuple[int, int]]] = {v: {} for v in g.nodes}   # vertex -> colour -> neighbour
    for u, v in sorted(tuple(sorted(e)) for e in edges):
        free_u = [c for c in range(k) if c not in at[u]]
        free_v = [c for c in range(k) if c not in at[v]]
        common = [c for c in free_u if c in free_v]
        if common:
            c = common[0]
        else:
            a, b = free_u[0], free_v[0]       # a free at u (used at v), b free at v (used at u)
            path, x, col = [], v, a           # alternating a/b path from v; it cannot reach u (bipartite)
            while col in at[x]:
                y = at[x][col]
                path.append((x, y, col))
                x, col = y, (b if col == a else a)
            for x, y, cc in path:             # remove then re-add with swapped colours
                del at[x][cc]
                del at[y][cc]
            for x, y, cc in path:
                nc = b if cc == a else a
                at[x][nc] = y
                at[y][nc] = x
            c = a
        at[u][c] = v
        at[v][c] = u
    colours = [sorted({tuple(sorted((x, y))) for x in at for cc, y in at[x].items() if cc == c}) for c in range(k)]
    assert sum(len(c) for c in colours) == len(set(map(tuple, map(sorted, edges))))
    return colours


def is_matching(edges) -> bool:
    seen = set()
    for u, v in edges:
        if u in seen or v in seen:
            return False
        seen |= {u, v}
    return True


def calibration_full(backend, qubits: list[int], edges: list[tuple[int, int]]) -> dict:
    """Per-qubit / per-edge calibration snapshot (lists aligned with `qubits` / `edges`); None where unavailable."""
    t = backend.target
    try:
        props = backend.properties()
    except Exception:
        props = None

    def qprop(q, name):
        if props is None:
            return None
        try:
            for p in props.qubits[q]:
                if p.name == name:
                    return float(p.value)
        except (IndexError, TypeError):
            return None
        return None

    def t_us(q, which):
        v = qprop(q, which)
        if v is not None:
            return v                                       # properties report µs
        qp = t.qubit_properties[q] if t.qubit_properties else None
        s = getattr(qp, which.lower(), None) if qp is not None else None
        return None if s is None else float(s) * 1e6

    ro = [_err(t, "measure", (q,)) for q in qubits]
    out = {
        "qubits": list(qubits),
        "t1_us": [t_us(q, "T1") for q in qubits],
        "t2_us": [t_us(q, "T2") for q in qubits],
        "readout_error": [qprop(q, "readout_error") if qprop(q, "readout_error") is not None else ro[i]
                          for i, q in enumerate(qubits)],
        "p1_given_0": [qprop(q, "prob_meas1_prep0") for q in qubits],
        "p0_given_1": [qprop(q, "prob_meas0_prep1") for q in qubits],
        "sx_error": [_err(t, "sx", (q,)) for q in qubits],
        "x_error": [_err(t, "x", (q,)) for q in qubits],
        "sx_duration_ns": [None if _dur(t, "sx", (q,)) is None else _dur(t, "sx", (q,)) * 1e9 for q in qubits],
        "edges": [list(e) for e in edges],
        "cz_error": [_err(t, "cz", e) for e in edges],
        "cz_duration_ns": [None if _dur(t, "cz", e) is None else _dur(t, "cz", e) * 1e9 for e in edges],
        "last_update": str(getattr(props, "last_update_date", "")) if props is not None else None,
        "source": "backend.properties()" if props is not None else "backend.target",
    }
    return out


def _twelve_cycles(g: nx.Graph) -> list[frozenset]:
    cyc = set()
    for c in nx.simple_cycles(g, length_bound=12):
        if len(c) == 12:
            cyc.add(frozenset(c))
    return sorted(cyc, key=lambda s: sorted(s))


def find_patch(dg: DeviceGraph, lat, cal: dict | None = None) -> dict:
    """Embed experiment 38's 21-qubit two-hexagon patch: returns {"phys": [physical qubit of lattice qubit i],
    "score": …, "n_candidates": …}. Score = Σ CZ error on the 22 patch edges + Σ readout error on the 21 qubits."""
    g = dg.graph()
    P = lat.graph()
    cz = {tuple(e): v for e, v in zip(map(tuple, (cal or {}).get("edges", [])), (cal or {}).get("cz_error", []))}
    ro = dict(zip((cal or {}).get("qubits", []), (cal or {}).get("readout_error", [])))
    cells = _twelve_cycles(g)
    best = None
    n_cand = 0
    for i, a in enumerate(cells):
        for b in cells[i + 1:]:
            if len(a & b) != 3:
                continue
            nodes = a | b
            sub = g.subgraph(nodes)
            if sub.number_of_edges() != len(lat.edges):
                continue
            gm = isomorphism.GraphMatcher(sub, P)
            for m in gm.isomorphisms_iter():
                inv = {v: k for k, v in m.items()}
                phys = [inv[i_] for i_ in range(lat.n)]
                n_cand += 1
                s_e = sum(cz.get(tuple(sorted((phys[x], phys[y]))), 0.0) or 0.0 for x, y in lat.edges)
                s_r = sum(ro.get(q, 0.0) or 0.0 for q in phys)
                key = (round(s_e + s_r, 12), (ro.get(phys[lat.bulk], 0.0) or 0.0), phys)
                if best is None or key < best[0]:
                    best = (key, phys, s_e, s_r)
    if best is None:
        raise SystemExit(f"no two-hexagon heavy-hex patch found on {dg.backend}")
    return {"phys": best[1], "score": best[0][0], "cz_error_sum": best[2], "readout_error_sum": best[3],
            "n_candidates": n_cand, "n_cells": len(cells)}


def median(xs) -> float | None:
    v = sorted(x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x)))
    if not v:
        return None
    k = len(v) // 2
    return float(v[k]) if len(v) % 2 else 0.5 * (v[k - 1] + v[k])
