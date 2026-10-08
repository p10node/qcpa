"""Problem graphs on the device's own coupling map, and the spin-glass instances on them.

* `calibration(backend)` reads per-edge CZ / RZZ errors and per-qubit readout errors (target first, BackendProperties
  for what the target lacks or for gates the harness patched in with stand-in values).
* `good_graph(backend, ...)` = the coupling graph minus outlier qubits (readout outliers + a minimum vertex cover of the
  outlier CZ edges) minus outlier RZZ edges (calibrated single-pulse RZZ error above threshold; the qubits stay, since
  dropping qubits would fragment the graph). On fake backends the snapshot's UNCALIBRATED RZZ couplers (error 1: 49
  of 176 on fake:fez) get their CZ error instead (`calibration(fill_uncalibrated_rzz=True)`); on a real backend an
  uncalibrated coupler counts as an outlier and is removed.
* `select(G, n, cal)` = an n-qubit BFS ball of the good graph (centre chosen for the most edges, then the lowest
  summed calibration error), relabelled 0..n-1 in BFS order; `select_all` = its largest connected component.
* `instance(sel, family, seed)` draws J_ij: "pmJ" = ±1, "wJ" = uniform |J| in [0, 1] with a random sign.

Heavy-hex is bipartite with maximum degree 3, so `edge_colouring` finds 3 matchings (König) and a QAOA cost layer has
two-qubit depth 3 (fractional RZZ) or 6 (two CZ per RZZ).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np


# ----------------------------------------------------------------------------- calibration
def _props_gate_errors(backend) -> dict[str, dict]:
    out: dict[str, dict] = {}
    try:
        props = backend.properties()
    except Exception:
        return out
    if props is None:
        return out
    for g in props.gates:
        e = next((p.value for p in g.parameters if p.name == "gate_error"), None)
        if e is not None:
            out.setdefault(g.gate, {})[tuple(sorted(g.qubits))] = float(e)
    return out


UNCALIBRATED = 0.5        # a reported gate error >= this is a placeholder (IBM reports 1 for an uncalibrated gate)


def calibration(backend, fill_uncalibrated_rzz: bool | None = None) -> dict:
    """{"cz": {(a,b): err}, "rzz": {(a,b): err} or {}, "ro": {q: err}, "sx": {q: err}, "rzz_source": str,
    "rzz_filled": [edges]}. Edges are sorted tuples of physical qubits. RZZ errors come from the target only when the
    device itself reports them (a harness-patched fake target carries copies of the CZ errors, so the fake's
    BackendProperties snapshot is used instead). fill_uncalibrated_rzz (default: True on fake backends) replaces an
    RZZ error >= 0.5 (uncalibrated in the snapshot: 45 of 176 couplers on fake:fez) by that coupler's CZ error, which
    is the stand-in the harness's patched target assumes; `noise.noise_model` applies the same fill."""
    t = backend.target
    fake = bool(getattr(backend, "_qcpa_fractional_patched", False)) or type(backend).__module__.startswith(
        "qiskit_ibm_runtime.fake_provider")
    if fill_uncalibrated_rzz is None:
        fill_uncalibrated_rzz = fake
    cz: dict = {}
    if "cz" in t.operation_names:
        for qargs, pr in t["cz"].items():
            if pr is not None and pr.error is not None:
                k = tuple(sorted(qargs))
                cz[k] = max(cz.get(k, 0.0), float(pr.error))
    ro = {q: float(t["measure"][(q,)].error) for q in range(backend.num_qubits)
          if (q,) in t["measure"] and t["measure"][(q,)] is not None and t["measure"][(q,)].error is not None}
    sx = {q: float(t["sx"][(q,)].error) for q in range(backend.num_qubits)
          if (q,) in t["sx"] and t["sx"][(q,)] is not None and t["sx"][(q,)].error is not None}
    props = _props_gate_errors(backend)
    rzz: dict = {}
    src = "none"
    patched = bool(getattr(backend, "_qcpa_fractional_patched", False))
    if "rzz" in t.operation_names and not patched:
        for qargs, pr in t["rzz"].items():
            if pr is not None and pr.error is not None:
                k = tuple(sorted(qargs))
                rzz[k] = max(rzz.get(k, 0.0), float(pr.error))
        src = "target"
    elif "rzz" in props:
        rzz = dict(props["rzz"])
        src = "properties"
    if not cz and "cz" in props:
        cz = dict(props["cz"])
    filled = []
    if fill_uncalibrated_rzz and rzz:
        for k, e in list(rzz.items()):
            if e >= UNCALIBRATED and k in cz:
                rzz[k] = cz[k]
                filled.append(k)
    return {"cz": cz, "rzz": rzz, "ro": ro, "sx": sx, "rzz_source": src, "rzz_filled": sorted(filled)}


def coupling_graph(backend) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(range(backend.num_qubits))
    G.add_edges_from(tuple(sorted(e)) for e in backend.coupling_map.get_edges())
    return G


def min_vertex_cover_bipartite(edges) -> set:
    """Minimum vertex cover of a bipartite edge set (König, Hopcroft–Karp per component), deterministic."""
    B = nx.Graph()
    B.add_edges_from(edges)
    cover: set = set()
    for comp in sorted(nx.connected_components(B), key=min):
        H = B.subgraph(comp)
        col = nx.bipartite.color(H)
        top = {v for v in comp if col[v] == col[min(comp)]}
        m = nx.bipartite.hopcroft_karp_matching(H, top)
        cover |= nx.bipartite.to_vertex_cover(H, m, top)
    return cover


@dataclass
class GoodGraph:
    G: nx.Graph                              # physical qubits, good edges only, largest component
    dropped_readout: list[int]
    dropped_cz_cover: list[int]
    bad_cz_edges: list[tuple[int, int]]
    bad_rzz_edges: list[tuple[int, int]]     # removed from the problem graph, qubits kept
    disconnected: list[int]                  # good qubits outside the largest component
    thresholds: dict
    rzz_source: str


def good_graph(backend, cal: dict | None = None, max_2q_error: float = 0.03, max_readout_error: float = 0.08,
               use_rzz: bool = True) -> GoodGraph:
    cal = cal or calibration(backend)
    G = coupling_graph(backend)
    bad_ro = sorted(q for q, e in cal["ro"].items() if e > max_readout_error)
    bad_cz = sorted(e for e in G.edges if cal["cz"].get(e, 1.0) > max_2q_error)
    cover = sorted(min_vertex_cover_bipartite([e for e in bad_cz if not (set(e) & set(bad_ro))]))
    bad_rzz = sorted(e for e in G.edges if use_rzz and cal["rzz"] and cal["rzz"].get(e, 1.0) > max_2q_error)
    H = G.copy()
    H.remove_nodes_from(bad_ro + cover)
    H.remove_edges_from(bad_rzz)
    H.remove_nodes_from([q for q in list(H.nodes) if H.degree(q) == 0])
    comps = sorted(nx.connected_components(H), key=lambda c: (-len(c), min(c)))
    big = comps[0] if comps else set()
    disc = sorted(q for c in comps[1:] for q in c)
    return GoodGraph(H.subgraph(big).copy(), bad_ro, cover, bad_cz, [e for e in bad_rzz if e[0] in H and e[1] in H],
                     disc, {"max_2q_error": max_2q_error, "max_readout_error": max_readout_error, "use_rzz": use_rzz},
                     cal["rzz_source"])


# ----------------------------------------------------------------------------- selection
@dataclass
class Selection:
    n: int
    phys: list[int]                          # logical qubit i -> physical qubit phys[i]
    edges: list[tuple[int, int]]             # logical edges (i < j), sorted
    center: int                              # physical centre qubit of the BFS ball
    info: dict = field(default_factory=dict)

    def graph(self) -> nx.Graph:
        g = nx.Graph()
        g.add_nodes_from(range(self.n))
        g.add_edges_from(self.edges)
        return g

    def to_dict(self) -> dict:
        return {"n": self.n, "phys": list(self.phys), "edges": [list(e) for e in self.edges], "center": self.center,
                "info": self.info}

    @classmethod
    def from_dict(cls, d: dict) -> "Selection":
        return cls(int(d["n"]), [int(q) for q in d["phys"]], [tuple(int(x) for x in e) for e in d["edges"]],
                   int(d["center"]), dict(d.get("info", {})))


def bfs_order(G: nx.Graph, root: int) -> list[int]:
    """Breadth-first order with neighbours visited in increasing qubit index (deterministic)."""
    seen = {root}
    order = [root]
    i = 0
    while i < len(order):
        for v in sorted(G.neighbors(order[i])):
            if v not in seen:
                seen.add(v)
                order.append(v)
        i += 1
    return order


def _make_selection(G: nx.Graph, nodes: list[int], center: int, cal: dict | None) -> Selection:
    idx = {q: i for i, q in enumerate(nodes)}
    sub = G.subgraph(nodes)
    edges = sorted(tuple(sorted((idx[a], idx[b]))) for a, b in sub.edges)
    info = {}
    if cal:
        e2 = [max(cal["cz"].get(tuple(sorted(e)), np.nan), cal["rzz"].get(tuple(sorted(e)), 0.0) if cal["rzz"] else 0.0)
              for e in sub.edges]
        info = {"cz_error_median": float(np.nanmedian([cal["cz"].get(tuple(sorted(e)), np.nan) for e in sub.edges])),
                "rzz_error_median": (float(np.nanmedian([cal["rzz"].get(tuple(sorted(e)), np.nan) for e in sub.edges]))
                                     if cal["rzz"] else None),
                "max_2q_error_sum": float(np.nansum(e2)),
                "readout_error_median": float(np.median([cal["ro"].get(q, np.nan) for q in nodes]))}
    return Selection(len(nodes), list(nodes), edges, center, info)


def select(gg: GoodGraph, n: int, cal: dict | None = None) -> Selection:
    """n-qubit BFS ball of the good graph. Centre: the most edges in the ball, then the lowest Σ 2q error + Σ readout
    error (calibration-aware, like a layout pass would be), then the lowest qubit index."""
    G = gg.G
    if n >= G.number_of_nodes():
        return select_all(gg, cal)
    best = None
    for c in sorted(G.nodes):
        nodes = bfs_order(G, c)[:n]
        if len(nodes) < n:
            continue
        m = G.subgraph(nodes).number_of_edges()
        err = 0.0
        if cal:
            err = sum(max(cal["cz"].get(e, 0.0), cal["rzz"].get(e, 0.0) if cal["rzz"] else 0.0)
                      for e in (tuple(sorted(x)) for x in G.subgraph(nodes).edges))
            err += sum(cal["ro"].get(q, 0.0) for q in nodes)
        key = (-m, err, c)
        if best is None or key < best[0]:
            best = (key, nodes, c)
    _, nodes, c = best
    return _make_selection(G, nodes, c, cal)


def select_all(gg: GoodGraph, cal: dict | None = None) -> Selection:
    G = gg.G
    ecc = nx.eccentricity(G)
    c = min(G.nodes, key=lambda v: (ecc[v], v))
    return _make_selection(G, bfs_order(G, c), c, cal)


# ----------------------------------------------------------------------------- instances
FAMILIES = ("pmJ", "wJ")


def instance(sel: Selection, family: str, seed: int) -> np.ndarray:
    """J per logical edge (in sel.edges order). pmJ: ±1; wJ: sign ±1 times |J| ~ U[0, 1]. Seeded by (family, seed, n)."""
    tag = {"pmJ": 1, "wJ": 2}[family]
    rng = np.random.default_rng([4747, tag, seed, sel.n])
    s = rng.choice([-1.0, 1.0], size=len(sel.edges))
    if family == "pmJ":
        return s
    return s * rng.uniform(0.0, 1.0, size=len(sel.edges))


def edge_colouring(n: int, edges: list[tuple[int, int]]) -> list[int]:
    """Proper edge colouring with Δ colours for bipartite graphs (König), via repeated alternating-path recolouring
    (simple O(|E|·n) version). Returns colour per edge (same order as `edges`)."""
    adj_col: list[dict[int, int]] = [dict() for _ in range(n)]      # vertex -> {colour: neighbour}
    deg = np.zeros(n, int)
    for a, b in edges:
        deg[a] += 1
        deg[b] += 1
    D = int(deg.max()) if len(edges) else 0
    col: dict[tuple[int, int], int] = {}

    def free(v):
        return next(c for c in range(D) if c not in adj_col[v])

    for a, b in edges:
        ca, cb = free(a), free(b)
        if ca != cb and ca in adj_col[b]:
            # flip the (ca, cb) alternating path starting at b; bipartite => it never reaches a
            path = []
            v, c = b, ca
            while c in adj_col[v]:
                w = adj_col[v][c]
                path.append((v, w, c))
                v, c = w, (cb if c == ca else ca)
            for v, w, c in path:
                del adj_col[v][c]
                del adj_col[w][c]
            for v, w, c in path:
                c2 = cb if c == ca else ca
                adj_col[v][c2] = w
                adj_col[w][c2] = v
                col[tuple(sorted((v, w)))] = c2
        c = ca
        adj_col[a][c] = b
        adj_col[b][c] = a
        col[tuple(sorted((a, b)))] = c
    out = [col[tuple(sorted(e))] for e in edges]
    for v in range(n):                                               # proper colouring check
        cs = [out[i] for i, e in enumerate(edges) if v in e]
        assert len(cs) == len(set(cs)), "edge colouring failed"
    return out
