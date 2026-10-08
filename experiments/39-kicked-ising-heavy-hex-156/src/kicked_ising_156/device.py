"""The device graph: every usable qubit of a heavy-hex IBM processor, numbered for the classical referees.

`chip_graph(backend)` reads the coupling map and the calibration in `backend.target`, drops couplers whose CZ (or
ECR) error is an outlier and qubits whose readout error is an outlier, keeps the largest connected component and
numbers its qubits in reverse Cuthill-McKee order (logical qubit i = MPS site i, small bandwidth). Logical qubit i
sits on physical qubit `phys[i]`. The Floquet step needs the couplers in three colour classes (heavy-hex is bipartite
with maximum degree 3, so König's theorem guarantees a proper 3-edge-colouring; `edge_colouring` builds it with
alternating-path recolouring), so that the RZZ layer is three CZ layers deep, as in Kim et al. (2023).

Outlier rule (simple and stated in README §3): a coupler is dropped when its two-qubit error exceeds
max(`cz_min` = 0.025, `cz_factor` = 6 × the median over all couplers) — IBM marks broken couplers with error 1.0 —
and a qubit is dropped when its readout error exceeds max(`ro_min` = 0.25, `ro_factor` = 10 × the median). Readout
error is not a reason to drop a qubit on its own (it scales ⟨Z⟩ by 1 − 2e and is reported per qubit), so only
near-useless readout is cut. Everything dropped is recorded with its value and the reason.

`heavy_hex_patch(m, k)` (copied from experiment 38's `lattices.heavy_hex`, MIT-style reuse inside this repository)
builds an abstract heavy-hex patch for tests and laptop-size checks; `subgraph(cg, nodes)` restricts a chip graph to a
connected set of its logical qubits (the `--sublattice` rehearsal)."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field

import networkx as nx
import numpy as np


@dataclass
class ChipGraph:
    name: str                                 # backend name or "heavyhex<n>"
    n: int
    phys: list[int]                           # logical qubit i -> physical qubit phys[i]
    edges: list[tuple[int, int]]              # logical couplers (i < j), sorted
    colours: list[list[tuple[int, int]]]      # three disjoint matchings covering `edges`
    bulk: int                                 # logical bulk qubit (degree 3, minimal eccentricity)
    path10: list[int]                         # logical support of the weight-10 Z string (a simple path through bulk)
    cluster17: list[int]                      # logical support of the weight-17 Z string (connected ball around bulk)
    n_device_qubits: int = 0
    calib: dict = field(default_factory=dict)     # per logical qubit / coupler error rates and times
    dropped: dict = field(default_factory=dict)   # what the outlier rule removed

    # ------------------------------------------------------------------ helpers
    def graph(self) -> nx.Graph:
        g = nx.Graph()
        g.add_nodes_from(range(self.n))
        g.add_edges_from(self.edges)
        return g

    @property
    def bandwidth(self) -> int:
        return max(abs(i - j) for i, j in self.edges) if self.edges else 0

    @property
    def degrees(self) -> list[int]:
        d = [0] * self.n
        for i, j in self.edges:
            d[i] += 1
            d[j] += 1
        return d

    def signature(self) -> str:
        """Short hash of (phys, edges): two graphs with the same signature give the same circuits."""
        h = hashlib.sha1(json.dumps([self.phys, [list(e) for e in self.edges]]).encode()).hexdigest()
        return h[:6]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["edges"] = [list(e) for e in self.edges]
        d["colours"] = [[list(e) for e in c] for c in self.colours]
        d["signature"] = self.signature()
        d["bandwidth"] = self.bandwidth
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ChipGraph":
        kw = {k: d[k] for k in ("name", "n", "phys", "bulk", "path10", "cluster17", "n_device_qubits", "calib", "dropped")
              if k in d}
        kw["edges"] = [tuple(e) for e in d["edges"]]
        kw["colours"] = [[tuple(e) for e in c] for c in d["colours"]]
        return cls(**kw)


# ---------------------------------------------------------------------- colouring and observables' supports
def edge_colouring(edges: list[tuple[int, int]], n_colours: int = 3) -> list[list[tuple[int, int]]]:
    """Proper edge colouring of a bipartite graph with max degree ≤ n_colours (König), by alternating-path
    (Kempe chain) recolouring: for edge (u, v) take a colour a free at u and b free at v; if a is not free at v, swap
    a and b along the a/b path that starts at v (it cannot reach u in a bipartite graph), then colour (u, v) with a."""
    col: dict[tuple[int, int], int] = {}
    at: dict[int, dict[int, tuple[int, int]]] = {}          # vertex -> {colour: edge}

    def free(v):
        used = at.get(v, {})
        return [c for c in range(n_colours) if c not in used]

    for (u, v) in sorted(tuple(sorted(e)) for e in edges):
        fu, fv = free(u), free(v)
        if not fu or not fv:
            raise ValueError(f"degree above {n_colours} at edge {(u, v)}")
        common = [c for c in fu if c in fv]
        if common:
            c = common[0]
        else:
            a, b = fu[0], fv[0]
            path, x, c_cur = [], v, a
            while c_cur in at.get(x, {}):
                e = at[x][c_cur]
                path.append(e)
                x = e[0] if e[1] == x else e[1]
                c_cur = b if c_cur == a else a
            if u in {w for e in path for w in e}:
                raise ValueError("graph is not bipartite: alternating path reached u")
            for e in path:                                  # remove, then re-add with swapped colours
                old = col[e]
                for w in e:
                    del at[w][old]
            for e in path:
                new = b if col[e] == a else a
                col[e] = new
                for w in e:
                    at.setdefault(w, {})[new] = e
            c = a
        col[(u, v)] = c
        at.setdefault(u, {})[c] = (u, v)
        at.setdefault(v, {})[c] = (u, v)
    out = [[] for _ in range(n_colours)]
    for e, c in sorted(col.items()):
        out[c].append(e)
    return out


def check_colouring(edges, colours) -> bool:
    flat = [tuple(e) for c in colours for e in c]
    if sorted(flat) != sorted(tuple(e) for e in edges):
        return False
    for c in colours:
        seen = set()
        for i, j in c:
            if i in seen or j in seen:
                return False
            seen.update((i, j))
    return True


def pick_bulk(g: nx.Graph) -> int:
    ecc = nx.eccentricity(g)
    return min(g.nodes, key=lambda v: (-g.degree(v), ecc[v], v))


def pick_path(g: nx.Graph, centre: int, length: int) -> list[int]:
    """A simple path of `length` qubits through `centre`, as balanced around it as the graph allows: two disjoint
    geodesic arms (strictly increasing distance from the centre) of lengths floor((L-1)/2) and ceil((L-1)/2), the
    lexicographically smallest pair (deterministic). Falls back to unbalanced arms if no balanced pair exists."""
    if length <= 1:
        return [centre]
    dist = nx.single_source_shortest_path_length(g, centre)

    def arms(L):
        out = []

        def dfs(path):
            if len(path) == L:
                out.append(list(path))
                return
            cur = path[-1] if path else centre
            for w in sorted(g.neighbors(cur)):
                if dist.get(w, -1) == dist[cur] + 1:
                    path.append(w)
                    dfs(path)
                    path.pop()
        dfs([])
        return out

    half = (length - 1) // 2
    splits = [(half, length - 1 - half)] + [(a, length - 1 - a) for a in range(length) if a != half]
    for la, lb in splits:
        A, B = arms(la), arms(lb)
        best = None
        for a in A:
            sa = set(a)
            for b in B:
                if sa.isdisjoint(b):
                    path = list(reversed(a)) + [centre] + b
                    if best is None or path < best:
                        best = path
        if best is not None:
            return best
    return _fallback_path(g, centre, length)


def _fallback_path(g: nx.Graph, centre: int, length: int, budget: int = 200_000) -> list[int]:
    """Small graphs: the longest simple path through `centre` found by a bounded DFS (two arms grown from the
    centre), cut to at most `length` qubits around the centre."""
    best = [centre]
    steps = 0

    def grow(arm, banned):
        nonlocal steps
        out = [list(arm)]
        stack = [(list(arm), set(banned))]
        while stack and steps < budget:
            path, ban = stack.pop()
            steps += 1
            cur = path[-1] if path else centre
            for w in sorted(g.neighbors(cur), reverse=True):
                if w not in ban:
                    out.append(path + [w])
                    stack.append((path + [w], ban | {w}))
        return out

    for a in grow([], {centre}):
        for b in grow([], {centre, *a}):
            p = list(reversed(a)) + [centre] + b
            if len(p) > len(best) or (len(p) == len(best) and p < best):
                best = p
            if len(best) >= length:
                break
        if len(best) >= length:
            break
    i = best.index(centre)
    lo = max(0, min(i - (length - 1) // 2, len(best) - length))
    return best[lo:lo + length]


def pick_cluster(g: nx.Graph, centre: int, size: int) -> list[int]:
    """The first `size` qubits of a BFS from `centre` (neighbours in index order): a connected cluster."""
    order = [centre]
    seen = {centre}
    k = 0
    while len(order) < size and k < len(order):
        for w in sorted(g.neighbors(order[k])):
            if w not in seen and len(order) < size:
                seen.add(w)
                order.append(w)
        k += 1
    if len(order) < size:
        raise ValueError(f"component around {centre} has fewer than {size} qubits")
    return sorted(order)


# ---------------------------------------------------------------------- outliers
def _outliers(values: np.ndarray, minimum: float, factor: float) -> np.ndarray:
    return values > max(minimum, factor * float(np.median(values)))


def _err(target, gate, qargs):
    if gate not in target.operation_names:
        return None
    props = target[gate].get(tuple(qargs))
    if props is None:
        props = target[gate].get(tuple(reversed(qargs)))
    return None if props is None else props.error


def _dur(target, gate, qargs):
    props = target[gate].get(tuple(qargs)) if gate in target.operation_names else None
    if props is None and gate in target.operation_names:
        props = target[gate].get(tuple(reversed(qargs)))
    return None if props is None else props.duration


def calibration_for(backend, phys: list[int], edges: list[tuple[int, int]]) -> dict:
    """Calibration of the physical qubits `phys` (logical i -> phys[i]) and the logical couplers `edges`."""
    t = backend.target
    g2 = next(g for g in ("cz", "ecr", "cx") if g in t.operation_names)
    props = None
    try:
        props = backend.properties()
    except Exception:
        pass

    def qprop(q, key):
        try:
            if props is not None:
                return float(getattr(props, key)(q))
        except Exception:
            pass
        qp = backend.qubit_properties(q) if hasattr(backend, "qubit_properties") else None
        return float(getattr(qp, key, None) or float("nan")) if qp is not None else float("nan")

    def ro(q):
        e = _err(t, "measure", (q,))
        return 1.0 if e is None else float(e)

    def ro_asym(q):
        try:
            qp = props.qubit_property(q)
            return float(qp["prob_meas1_prep0"][0]), float(qp["prob_meas0_prep1"][0])
        except Exception:
            return ro(q), ro(q)

    def e2(i, j):
        e = _err(t, g2, (phys[i], phys[j]))
        return 1.0 if e is None else float(e)

    return {
        "two_qubit_gate": g2,
        "readout": [ro(p) for p in phys],
        "readout_p01_p10": [list(ro_asym(p)) for p in phys],     # P(1|0), P(0|1)
        "sx": [float(_err(t, "sx", (p,)) or 0.0) for p in phys],
        "t1": [qprop(p, "t1") for p in phys],
        "t2": [qprop(p, "t2") for p in phys],
        "cz": {f"{i}-{j}": e2(i, j) for i, j in edges},
        "cz_duration": float(np.median([_dur(t, g2, (phys[i], phys[j])) or 0.0 for i, j in edges])) if edges else 84e-9,
        "sx_duration": float(np.median([_dur(t, "sx", (p,)) or 0.0 for p in phys])),
        "measure_duration": float(np.median([_dur(t, "measure", (p,)) or 0.0 for p in phys])),
    }


def relocated(cg: ChipGraph, backend, new_phys: list[int]) -> ChipGraph:
    """The same logical graph placed on other physical qubits (e.g. where the transpiler put it), with their calibration."""
    import copy
    c = copy.deepcopy(cg)
    c.phys = [int(p) for p in new_phys]
    c.calib = calibration_for(backend, c.phys, c.edges)
    c.dropped = {**c.dropped, "relocated_from": list(cg.phys)}
    return c


def chip_graph(backend, cz_min: float = 0.025, cz_factor: float = 6.0, ro_min: float = 0.25, ro_factor: float = 10.0,
               exclude: list[int] | None = None) -> ChipGraph:
    t = backend.target
    N = backend.num_qubits
    two_q = [g for g in ("cz", "ecr", "cx") if g in t.operation_names]
    if not two_q:
        raise ValueError(f"{backend.name}: no cz/ecr/cx in target")
    g2 = two_q[0]
    edges = sorted({tuple(sorted(e)) for e in backend.coupling_map.get_edges()})
    e_cz = np.array([_err(t, g2, e) if _err(t, g2, e) is not None else 1.0 for e in edges], dtype=float)
    e_ro = np.array([_err(t, "measure", (q,)) if _err(t, "measure", (q,)) is not None else 1.0 for q in range(N)])
    bad_e = _outliers(e_cz, cz_min, cz_factor)
    bad_q = _outliers(e_ro, ro_min, ro_factor)
    excl = set(exclude or [])
    G = nx.Graph()
    G.add_nodes_from(q for q in range(N) if not bad_q[q] and q not in excl)
    G.add_edges_from(e for e, b in zip(edges, bad_e) if not b and e[0] in G and e[1] in G)
    comps = sorted(nx.connected_components(G), key=lambda c: (-len(c), min(c)))
    keep = comps[0]
    H = G.subgraph(keep).copy()
    order = list(nx.utils.reverse_cuthill_mckee_ordering(H))
    # make the RCM order deterministic w.r.t. ties: networkx RCM starts from a min-degree node; fine as is (tested)
    rel = {p: i for i, p in enumerate(order)}
    l_edges = sorted(tuple(sorted((rel[a], rel[b]))) for a, b in H.edges())
    lg = nx.Graph()
    lg.add_nodes_from(range(len(order)))
    lg.add_edges_from(l_edges)
    bulk = pick_bulk(lg)
    path10 = pick_path(lg, bulk, min(10, len(order)))
    cluster17 = pick_cluster(lg, bulk, min(17, len(order)))
    colours = edge_colouring(l_edges)
    # calibration on the kept qubits / couplers (logical order)
    calib = calibration_for(backend, order, l_edges)
    dropped = {
        "rule": {"cz_min": cz_min, "cz_factor": cz_factor, "ro_min": ro_min, "ro_factor": ro_factor,
                 "cz_threshold": max(cz_min, cz_factor * float(np.median(e_cz))),
                 "readout_threshold": max(ro_min, ro_factor * float(np.median(e_ro))),
                 "median_cz": float(np.median(e_cz)), "median_readout": float(np.median(e_ro))},
        "couplers": [{"edge": list(e), "error": float(v)} for e, v, b in zip(edges, e_cz, bad_e) if b],
        "qubits_readout": [{"qubit": q, "readout_error": float(e_ro[q])} for q in range(N) if bad_q[q]],
        "qubits_excluded": sorted(excl),
        "qubits_off_component": sorted(q for q in G.nodes if q not in keep),
    }
    return ChipGraph(backend.name, len(order), [int(p) for p in order], l_edges, colours, bulk, path10, cluster17,
                     N, calib, dropped)


# ---------------------------------------------------------------------- abstract patches (tests, laptop checks)
def heavy_hex_patch(m: int, k: int, name: str | None = None) -> ChipGraph:
    """networkx `hexagonal_lattice_graph(m, k)` with a qubit on every vertex and on every edge, RCM-numbered
    (experiment 38's `lattices.heavy_hex`), as a ChipGraph with uniform placeholder calibration."""
    g = nx.hexagonal_lattice_graph(m, k)
    verts = {v: i for i, v in enumerate(g.nodes())}
    H = nx.Graph()
    H.add_nodes_from(range(len(verts)))
    nxt = len(verts)
    for u, v in g.edges():
        H.add_edge(verts[u], nxt)
        H.add_edge(nxt, verts[v])
        nxt += 1
    return from_graph(H, name or f"heavyhex{H.number_of_nodes()}")


def from_graph(H: nx.Graph, name: str, calib: dict | None = None) -> ChipGraph:
    order = list(nx.utils.reverse_cuthill_mckee_ordering(H))
    rel = {p: i for i, p in enumerate(order)}
    l_edges = sorted(tuple(sorted((rel[a], rel[b]))) for a, b in H.edges())
    lg = nx.Graph()
    lg.add_nodes_from(range(len(order)))
    lg.add_edges_from(l_edges)
    bulk = pick_bulk(lg)
    n = len(order)
    cal = calib or uniform_calib(n, l_edges)
    return ChipGraph(name, n, list(range(n)), l_edges, edge_colouring(l_edges), bulk,
                     pick_path(lg, bulk, min(10, n)), pick_cluster(lg, bulk, min(17, n)), n, cal, {})


def uniform_calib(n: int, edges, cz: float = 3e-3, sx: float = 2.5e-4, ro: float = 1e-2, t1: float = 150e-6,
                  t2: float = 100e-6) -> dict:
    return {"two_qubit_gate": "cz", "readout": [ro] * n, "readout_p01_p10": [[ro, ro]] * n, "sx": [sx] * n,
            "t1": [t1] * n, "t2": [t2] * n, "cz": {f"{i}-{j}": cz for i, j in edges}, "cz_duration": 84e-9,
            "sx_duration": 24e-9, "measure_duration": 1.56e-6}


def induced(cg: ChipGraph, nodes, name: str | None = None, centre: int | None = None) -> ChipGraph:
    """The sub-graph of `cg` induced on the logical qubits `nodes`, as a new ChipGraph on the same physical qubits
    (RCM-renumbered), with the calibration carried over; `centre` (a logical qubit of cg in `nodes`) becomes the bulk
    qubit if it has the maximal degree of the sub-graph. `parent_logical[i]` = cg-logical index of new qubit i."""
    g = cg.graph()
    H = g.subgraph(sorted(nodes)).copy()
    order = list(nx.utils.reverse_cuthill_mckee_ordering(H))
    rel = {p: i for i, p in enumerate(order)}
    l_edges = sorted(tuple(sorted((rel[a], rel[b]))) for a, b in H.edges())
    lg = nx.Graph()
    lg.add_nodes_from(range(len(order)))
    lg.add_edges_from(l_edges)
    c = cg.bulk if centre is None else centre
    if c in rel and lg.degree(rel[c]) == max(d for _, d in lg.degree()):
        bulk = rel[c]
    else:
        bulk = pick_bulk(lg)
    cal = {"two_qubit_gate": cg.calib.get("two_qubit_gate", "cz")}
    for key in ("readout", "readout_p01_p10", "sx", "t1", "t2"):
        if key in cg.calib:
            cal[key] = [cg.calib[key][o] for o in order]
    cal["cz"] = {f"{i}-{j}": cg.calib["cz"][f"{min(order[i], order[j])}-{max(order[i], order[j])}"] for i, j in l_edges}
    for key in ("cz_duration", "sx_duration", "measure_duration"):
        cal[key] = cg.calib.get(key)
    m = len(order)
    return ChipGraph(name or f"{cg.name}_sub{m}", m, [cg.phys[o] for o in order], l_edges, edge_colouring(l_edges),
                     bulk, pick_path(lg, bulk, min(10, m)), pick_cluster(lg, bulk, min(17, m)),
                     cg.n_device_qubits, cal, {"parent": cg.signature(), "parent_logical": [int(o) for o in order]})


def subgraph(cg: ChipGraph, size: int, centre: int | None = None) -> ChipGraph:
    """The `size` qubits nearest to `centre` (BFS, default the bulk qubit): the --sublattice rehearsal graph."""
    c = cg.bulk if centre is None else centre
    return induced(cg, pick_cluster(cg.graph(), c, size), f"{cg.name}_sub{size}", c)


def ball(g: nx.Graph, centres, radius: int) -> set[int]:
    """All qubits within graph distance `radius` of any centre."""
    out = set()
    for c in centres:
        out |= set(nx.single_source_shortest_path_length(g, c, cutoff=radius))
    return out


def summary(cg: ChipGraph) -> dict:
    d = cg.degrees
    cz = list(cg.calib.get("cz", {}).values())
    return {"name": cg.name, "signature": cg.signature(), "n": cg.n, "n_edges": len(cg.edges),
            "n_device_qubits": cg.n_device_qubits, "degree_hist": np.bincount(d).tolist(),
            "colour_sizes": [len(c) for c in cg.colours], "bandwidth_rcm": cg.bandwidth, "bulk": cg.bulk,
            "bulk_phys": cg.phys[cg.bulk], "path10": cg.path10, "cluster17": cg.cluster17,
            "median_cz": float(np.median(cz)) if cz else None,
            "median_readout": float(np.median(cg.calib["readout"])) if cg.calib.get("readout") else None,
            "dropped_couplers": len(cg.dropped.get("couplers", [])),
            "dropped_qubits": len(cg.dropped.get("qubits_readout", [])) + len(cg.dropped.get("qubits_off_component", []))
                              + len(cg.dropped.get("qubits_excluded", [])),
            "diameter": nx.diameter(cg.graph())}


def _nan_to_none(x):
    return None if isinstance(x, float) and math.isnan(x) else x
