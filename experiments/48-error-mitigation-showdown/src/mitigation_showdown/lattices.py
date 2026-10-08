"""Lattices: experiment 38's 21-qubit heavy-hex patch and BFS balls of 50 / 100 qubits on a device coupling map.

Every lattice is numbered in reverse Cuthill-McKee (RCM) order, so logical qubit i is MPS site i with a small bandwidth,
and carries `phys[i]`, the physical qubit it sits on. The Floquet step needs the couplers split into three matchings
(heavy-hex is bipartite with maximum degree 3, so König's theorem guarantees a proper 3-edge-colouring), which makes the
RZZ layer three CZ layers deep, as in Kim et al., Nature 618, 500 (2023).

`heavy_hex(m, k)` is copied from experiment 38 (`ising_dynamics.lattices.heavy_hex`, same RCM numbering, so qubit 7 is
the bulk qubit of the 21-qubit patch exactly as in 38's results.json). `device_graph(backend)` reads the coupling map and
calibration from `backend.target` and drops outliers with a stated rule:

* a coupler is dropped when its two-qubit error is missing or exceeds max(0.025, 6 × median) (IBM marks broken
  couplers with error 1.0);
* a qubit is dropped when its readout error is missing or exceeds max(0.25, 10 × median), or its sx error exceeds
  max(0.01, 10 × median).

Only the largest connected component survives; everything dropped is recorded with its value. `ball(...)` takes the
first n qubits of a breadth-first search from the device centre (the degree-3 qubit whose 50- and 100-qubit balls close
the most hexagons, then lowest mean CZ error, then minimal eccentricity), and `embed_patch(...)` finds a SWAP-free
embedding of the 21-qubit patch whose bulk qubit sits on that centre or on the nearest qubit that admits one (lowest
total CZ + readout error among the first 400 matches), so the three lattices sit around one region of the chip."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import networkx as nx
import numpy as np


@dataclass
class Lattice:
    name: str
    n: int
    edges: list[tuple[int, int]]                   # logical couplers (i < j), sorted
    colours: list[list[tuple[int, int]]]           # three disjoint matchings covering `edges`
    bulk: int                                      # logical bulk qubit
    path10: list[int]                              # support of the weight-10 Z string (simple path through bulk)
    phys: list[int] | None = None                  # logical qubit i -> physical qubit phys[i] (None: abstract)
    kind: str = "patch"                            # "patch" | "ball"
    info: dict = field(default_factory=dict)

    def graph(self) -> nx.Graph:
        g = nx.Graph()
        g.add_nodes_from(range(self.n))
        g.add_edges_from(self.edges)
        return g

    @property
    def bandwidth(self) -> int:
        return max(abs(i - j) for i, j in self.edges) if self.edges else 0

    def signature(self) -> str:
        """Hash of the logical graph (edges + bulk + path): equal signatures give identical logical circuits and referees."""
        h = hashlib.sha1(json.dumps([self.n, [list(e) for e in self.edges], self.bulk, self.path10]).encode())
        return h.hexdigest()[:8]

    def to_dict(self) -> dict:
        return {"name": self.name, "n": self.n, "kind": self.kind, "edges": [list(e) for e in self.edges],
                "colours": [[list(e) for e in c] for c in self.colours], "bulk": self.bulk, "path10": self.path10,
                "phys": self.phys, "bandwidth": self.bandwidth, "signature": self.signature(), "info": self.info}

    @classmethod
    def from_dict(cls, d: dict) -> "Lattice":
        return cls(d["name"], d["n"], [tuple(e) for e in d["edges"]], [[tuple(e) for e in c] for c in d["colours"]],
                   d["bulk"], list(d["path10"]), d.get("phys"), d.get("kind", "patch"), d.get("info", {}))


# ---------------------------------------------------------------------------------------------- edge colouring
def edge_colouring(edges, n_colours: int = 3) -> list[list[tuple[int, int]]]:
    """Proper edge colouring of a bipartite graph of max degree <= n_colours by alternating-path recolouring: for an
    uncoloured edge (u, v) take a colour a free at u and b free at v; if a is used at v, swap a <-> b along the a/b
    alternating path that starts at v (in a bipartite graph it cannot end at u), then colour (u, v) with a."""
    col: dict[tuple[int, int], int] = {}
    at: dict[int, dict[int, tuple[int, int]]] = {}

    def free(v):
        return [c for c in range(n_colours) if c not in at.get(v, {})]

    for e in sorted(tuple(sorted(e)) for e in edges):
        u, v = e
        fu, fv = free(u), free(v)
        if not fu or not fv:
            raise ValueError(f"degree above {n_colours} at {e}")
        common = [c for c in fu if c in fv]
        if common:
            c = common[0]
        else:
            a, b = fu[0], fv[0]
            path, x, cur = [], v, a
            while cur in at.get(x, {}):
                f = at[x][cur]
                path.append(f)
                x = f[0] if f[1] == x else f[1]
                cur = b if cur == a else a
            if any(u in f for f in path):
                raise ValueError("graph is not bipartite")
            for f in path:
                for w in f:
                    del at[w][col[f]]
            for f in path:
                col[f] = b if col[f] == a else a
                for w in f:
                    at.setdefault(w, {})[col[f]] = f
            c = a
        col[e] = c
        at.setdefault(u, {})[c] = e
        at.setdefault(v, {})[c] = e
    out: list[list[tuple[int, int]]] = [[] for _ in range(n_colours)]
    for e, c in sorted(col.items()):
        out[c].append(e)
    return out


def is_proper_colouring(edges, colours) -> bool:
    flat = sorted(tuple(e) for c in colours for e in c)
    if flat != sorted(tuple(sorted(e)) for e in edges):
        return False
    for c in colours:
        seen: set[int] = set()
        for i, j in c:
            if i in seen or j in seen:
                return False
            seen.update((i, j))
    return True


# ---------------------------------------------------------------------------------------------- supports
def pick_bulk(g: nx.Graph) -> int:
    ecc = nx.eccentricity(g)
    return min(g.nodes, key=lambda v: (-g.degree(v), ecc[v], v))


def path_through(g: nx.Graph, centre: int, length: int = 10) -> list[int]:
    """A simple path of `length` qubits through `centre`: two disjoint geodesic arms (strictly increasing distance from
    the centre) of floor((L-1)/2) and ceil((L-1)/2) qubits, lexicographically smallest; unbalanced splits as fallback."""
    if length <= 1:
        return [centre]
    dist = nx.single_source_shortest_path_length(g, centre)

    def arms(L):
        out = []

        def dfs(p):
            if len(p) == L:
                out.append(list(p))
                return
            cur = p[-1] if p else centre
            for w in sorted(g.neighbors(cur)):
                if dist.get(w, -1) == dist[cur] + 1:
                    p.append(w)
                    dfs(p)
                    p.pop()
        dfs([])
        return out

    half = (length - 1) // 2
    splits = [(half, length - 1 - half)] + [(a, length - 1 - a) for a in range(length) if a != half]
    for la, lb in splits:
        A, B = arms(la), arms(lb)
        best = None
        for a in A:
            for b in B:
                if set(a).isdisjoint(b):
                    p = list(reversed(a)) + [centre] + b
                    if best is None or p < best:
                        best = p
        if best is not None:
            return best
    raise ValueError(f"no simple path of {length} qubits through {centre}")


def ball(g: nx.Graph, support, radius: int) -> set[int]:
    """All nodes within graph distance `radius` of the set `support`."""
    seen = set(support)
    frontier = set(support)
    for _ in range(max(radius, 0)):
        nxt = {w for v in frontier for w in g.neighbors(v)} - seen
        seen |= nxt
        frontier = nxt
    return seen


# ---------------------------------------------------------------------------------------------- lattices
def _finish(name: str, H: nx.Graph, kind: str, phys_of: dict | None, info: dict, bulk_old=None) -> Lattice:
    """RCM-relabel the graph H (nodes = physical or abstract ids), colour it, choose bulk and path10."""
    order = list(nx.utils.reverse_cuthill_mckee_ordering(H))
    rel = {old: new for new, old in enumerate(order)}
    G = nx.relabel_nodes(H, rel)
    edges = sorted(tuple(sorted(e)) for e in G.edges())
    if bulk_old is not None:
        bulk = rel[bulk_old]
    else:                                   # degree-3 qubit within eccentricity min + 1, lowest readout error
        ecc = nx.eccentricity(G)
        dmax = max(dict(G.degree).values())
        cands = [v for v in G.nodes if G.degree(v) == dmax]
        emin = min(ecc[v] for v in cands)
        ro_of = (lambda v: H.nodes[order[v]].get("ro", 0.0)) if phys_of is not None else (lambda v: 0.0)
        bulk = min((v for v in cands if ecc[v] <= emin + 1), key=lambda v: (ro_of(v), ecc[v], v))
    path = path_through(G, bulk, 10) if G.number_of_nodes() >= 10 else sorted(G.nodes)
    phys = [int(phys_of[o]) for o in order] if phys_of is not None else None
    lat = Lattice(name, G.number_of_nodes(), edges, edge_colouring(edges), bulk, path, phys, kind, info)
    if not is_proper_colouring(lat.edges, lat.colours):
        raise RuntimeError("edge colouring failed")
    return lat


def heavy_hex(m: int, k: int) -> Lattice:
    """Experiment 38's patch (copied numbering): networkx hexagonal_lattice_graph(m, k) with a qubit on every vertex and
    every edge, RCM order, bulk = a vertex qubit of max degree and min eccentricity. heavy_hex(1, 2) = 21 qubits, bulk 7."""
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
    ecc = nx.eccentricity(Hr)
    vertex_qubits = [order.index(o) for o in range(len(verts))]
    bulk = min(vertex_qubits, key=lambda v: (-Hr.degree(v), ecc[v], v))
    edges = sorted(tuple(sorted(e)) for e in Hr.edges())
    n = Hr.number_of_nodes()
    lat = Lattice(f"heavyhex{n}", n, edges, edge_colouring(edges), bulk, path_through(Hr, bulk, 10) if n >= 10 else list(range(n)),
                  None, "patch", {"m": m, "k": k, "n_vertex_qubits": len(verts), "source": "experiment 38 lattices.heavy_hex"})
    return lat


# ---------------------------------------------------------------------------------------------- device
def _twoq_error(t, a: int, b: int):
    best = None
    for g in t.operation_names:
        op = t.operation_from_name(g)
        if getattr(op, "num_qubits", 0) != 2:
            continue
        for qa in ((a, b), (b, a)):
            p = t[g].get(qa)
            if p is not None and p.error is not None and np.isfinite(p.error):
                best = p.error if best is None else min(best, p.error)
    return best


def _one_error(t, gate: str, q: int):
    if gate not in t.operation_names:
        return None
    p = t[gate].get((q,))
    return None if p is None or p.error is None or not np.isfinite(p.error) else float(p.error)


def device_graph(backend, cz_min: float = 0.025, cz_factor: float = 6.0, ro_min: float = 0.25, ro_factor: float = 10.0,
                 sx_min: float = 0.01, sx_factor: float = 10.0) -> tuple[nx.Graph, dict]:
    """Undirected coupling graph with calibration attributes (edge 'e2', node 'ro', 'sx'), outliers removed."""
    t = backend.target
    cmap = backend.coupling_map
    pairs = sorted({tuple(sorted(e)) for e in cmap.get_edges()})
    e2 = {e: _twoq_error(t, *e) for e in pairs}
    nq = backend.num_qubits
    ro = {q: _one_error(t, "measure", q) for q in range(nq)}
    sx = {q: _one_error(t, "sx", q) for q in range(nq)}
    med2 = float(np.median([v for v in e2.values() if v is not None]))
    medro = float(np.median([v for v in ro.values() if v is not None]))
    medsx = float(np.median([v for v in sx.values() if v is not None]))
    cut2, cutro, cutsx = max(cz_min, cz_factor * med2), max(ro_min, ro_factor * medro), max(sx_min, sx_factor * medsx)
    dropped = {"couplers": [], "qubits": [], "outside_largest_component": []}
    G = nx.Graph()
    for q in range(nq):
        if ro[q] is None or ro[q] > cutro or sx[q] is None or sx[q] > cutsx:
            dropped["qubits"].append({"q": q, "readout_error": ro[q], "sx_error": sx[q]})
        else:
            G.add_node(q, ro=ro[q], sx=sx[q])
    for e in pairs:
        if e[0] in G and e[1] in G:
            if e2[e] is None or e2[e] > cut2:
                dropped["couplers"].append({"edge": list(e), "error": e2[e]})
            else:
                G.add_edge(*e, e2=e2[e])
    comp = max(nx.connected_components(G), key=len)
    for q in sorted(set(G.nodes) - comp):
        dropped["outside_largest_component"].append(q)
    G = G.subgraph(comp).copy()
    info = {"backend": backend.name, "n_device_qubits": nq, "n_kept": G.number_of_nodes(), "rule": {
        "coupler_cut": cut2, "readout_cut": cutro, "sx_cut": cutsx, "cz_median": med2, "readout_median": medro,
        "sx_median": medsx}, "dropped": dropped}
    return G, info


def device_centre(G: nx.Graph, sizes=(50, 100)) -> int:
    """The degree-3 qubit whose BFS balls of the given sizes close the most hexagons (cycles = edges − nodes + 1),
    then lowest mean CZ error inside the largest ball, then minimal eccentricity, then index. Deterministic."""
    ecc = nx.eccentricity(G)
    best, best_key = None, None
    for c in sorted(v for v in G.nodes if G.degree(v) == 3):
        cyc, err = [], 0.0
        try:
            for n in sizes:
                H = G.subgraph(bfs_ball(G, c, n))
                cyc.append(H.number_of_edges() - H.number_of_nodes() + 1)
                err = float(np.mean([d["e2"] for _, _, d in H.edges(data=True)])) if H.number_of_edges() else 1.0
        except ValueError:
            continue
        key = (tuple(-x for x in cyc), err, ecc[c], c)
        if best_key is None or key < best_key:
            best, best_key = c, key
    return pick_bulk(G) if best is None else best


def bfs_ball(G: nx.Graph, centre: int, n: int) -> list[int]:
    """First n nodes of a breadth-first search from `centre` (neighbours visited in index order)."""
    out, seen, queue = [centre], {centre}, [centre]
    while queue and len(out) < n:
        v = queue.pop(0)
        for w in sorted(G.neighbors(v)):
            if w not in seen:
                seen.add(w)
                out.append(w)
                queue.append(w)
                if len(out) == n:
                    break
    if len(out) < n:
        raise ValueError(f"device component has only {len(out)} qubits reachable from {centre}")
    return out


def ball_lattice(G: nx.Graph, info: dict, n: int, centre: int | None = None) -> Lattice:
    c = device_centre(G) if centre is None else centre
    nodes = bfs_ball(G, c, n)
    H = G.subgraph(nodes).copy()
    if not nx.is_connected(H):
        raise RuntimeError("BFS ball is not connected")
    ident = {q: q for q in H.nodes}
    lat = _finish(f"ball{n}", nx.Graph(H), "ball", ident,
                  {"centre_phys": int(c), "device": info.get("backend"), "dropped": info.get("dropped"),
                   "outlier_rule": info.get("rule")})
    return lat


def embed_patch(G: nx.Graph, patch: Lattice, centre: int, max_matches: int = 400, n_roots: int = 4) -> Lattice:
    """SWAP-free embedding of an abstract patch into the device graph with patch.bulk on one of the `n_roots` qubits
    nearest to `centre` that admit one; lowest Σ CZ error + Σ readout error + 10 × the bulk qubit's readout error
    among the first `max_matches` monomorphisms per root."""
    from networkx.algorithms import isomorphism as iso
    P = patch.graph()
    dist = nx.single_source_shortest_path_length(G, centre)
    roots = sorted((v for v in G.nodes if G.degree(v) >= P.degree(patch.bulk)), key=lambda v: (dist.get(v, 10**9), v))
    found = []
    for root in roots:
        G2, P2 = G.copy(), P.copy()
        nx.set_node_attributes(G2, {v: (v == root) for v in G2.nodes}, "root")
        nx.set_node_attributes(P2, {v: (v == patch.bulk) for v in P2.nodes}, "root")
        gm = iso.GraphMatcher(G2, P2, node_match=iso.categorical_node_match("root", False))
        best, best_cost, i = None, None, 0
        for i, m in enumerate(gm.subgraph_monomorphisms_iter()):       # m: device node -> patch node
            inv = {p: d for d, p in m.items()}
            cost = (sum(G[inv[a]][inv[b]]["e2"] for a, b in patch.edges) + sum(G.nodes[d]["ro"] for d in m)
                    + 10 * G.nodes[inv[patch.bulk]]["ro"])          # the bulk qubit carries ⟨Z_b⟩: weight its readout
            if best_cost is None or cost < best_cost:
                best, best_cost = inv, cost
            if i + 1 >= max_matches:
                break
        if best is not None:
            found.append((best_cost, root, best, i + 1))
            if len(found) >= n_roots:
                break
    if not found:
        raise RuntimeError("the patch has no SWAP-free embedding on this device")
    cost, root, best, nm = min(found, key=lambda f: (f[0], f[1]))
    phys = [int(best[i]) for i in range(patch.n)]
    info = dict(patch.info)
    info.update({"centre_phys": int(best[patch.bulk]), "root_distance_from_centre": dist.get(root),
                 "embedding_cost": float(cost), "matches_scored": nm,
                 "roots_tried": [{"root": int(r), "cost": float(c)} for c, r, _, _ in found]})
    return Lattice(patch.name, patch.n, list(patch.edges), [list(c) for c in patch.colours], patch.bulk,
                   list(patch.path10), phys, patch.kind, info)


def device_lattices(backend, sizes=(21, 50, 100)) -> tuple[list[Lattice], dict]:
    """The lattices of this experiment on `backend`: 21 = experiment 38's patch embedded around the device centre,
    12 = one hexagon (38's heavy_hex(1, 1); local-rehearsal size), other sizes = BFS balls around the same centre."""
    G, info = device_graph(backend)
    c = device_centre(G)
    out = []
    for n in sizes:
        if n == 21:
            out.append(embed_patch(G, heavy_hex(1, 2), c))
        elif n == 12:                                   # one hexagon: the small rehearsal lattice
            out.append(embed_patch(G, heavy_hex(1, 1), c))
        else:
            out.append(ball_lattice(G, info, n, c))
    return out, info


def lattice_calibration(G_or_backend, lat: Lattice) -> dict:
    """Per logical qubit / coupler error rates from a backend target (for the Pauli noise model)."""
    t = G_or_backend.target
    e2 = {}
    for a, b in lat.edges:
        e2[(a, b)] = _twoq_error(t, lat.phys[a], lat.phys[b])
    return {"cz": e2, "sx": [_one_error(t, "sx", lat.phys[q]) for q in range(lat.n)],
            "ro": [_one_error(t, "measure", lat.phys[q]) for q in range(lat.n)]}
