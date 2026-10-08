"""Device graph, calibration, outlier removal, heavy-hex edge 3-colouring and the nested 20-qubit patch partition.

Everything is read from the backend at build time (`backend.coupling_map`, `backend.target`); no qubit number is
hard-coded. The same functions run on `fake:fez` (laptop) and on a live Heron backend (hardware script), so the
regions a real job uses are chosen from that day's calibration.

Construction (deterministic given the calibration):
1. good graph = coupling graph minus edges whose two-qubit error is an outlier (> `edge_factor` x median, which drops
   the broken couplers that fake backends report with error 1.0) minus qubits whose readout error is an outlier
   (> `ro_factor` x median); keep the largest connected component ("chip").
2. 3-edge-colouring of the good graph (bipartite, max degree 3 -> 3 colours by Konig's theorem; Kempe-chain
   algorithm), so one cycle of the brickwork applies CZ on all edges of one colour (a matching).
3. patches: grown one after the other around the graph centre of the chip; patch k is seeded at the unassigned
   neighbour of the patches so far closest to the centre and grown (connected) to `patch_size` qubits by adding the
   adjacent unassigned qubit closest to the centre. Region(n = 20 m) = union of the first m patches, so regions are
   nested (20 ⊂ 40 ⊂ 80 ⊂ chip) and patch k is the same set of physical qubits in every region that contains it.
   Leftover fragments at the end of the chip are merged into an adjacent patch (if it stays <= `max_patch`) or kept as
   small patches.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import networkx as nx
import numpy as np


# ----------------------------------------------------------------------------- calibration
def two_qubit_gate_names(target) -> list[str]:
    return [g for g in target.operation_names if getattr(target.operation_from_name(g), "num_qubits", 0) == 2]


def read_calibration(backend) -> dict:
    """Per-edge 2q error (undirected, min over directions/gate names), per-qubit sx / x / readout error."""
    t = backend.target
    e2: dict[tuple[int, int], float] = {}
    for g in two_qubit_gate_names(t):
        for qargs, props in t[g].items():
            if qargs is None or props is None or props.error is None:
                continue
            k = tuple(sorted(int(q) for q in qargs))
            e2[k] = min(e2.get(k, 1.0), float(props.error))

    def one(gate):
        out = {}
        if gate not in t.operation_names:
            return out
        for qargs, props in t[gate].items():
            if qargs is not None and props is not None and props.error is not None:
                out[int(qargs[0])] = float(props.error)
        return out
    return {"cz": e2, "sx": one("sx"), "x": one("x"), "readout": one("measure"), "n_qubits": int(backend.num_qubits)}


def coupling_graph(backend) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(range(backend.num_qubits))
    G.add_edges_from((int(a), int(b)) for a, b in backend.coupling_map.get_edges() if a != b)
    return G


@dataclass
class Chip:
    """The usable part of the device: good graph, colouring, calibration and the nested patch partition."""
    backend_name: str
    n_device: int
    graph: nx.Graph                                   # good graph (largest connected component)
    colour: dict[tuple[int, int], int]                # sorted edge -> colour 0/1/2
    patches: list[list[int]]                          # physical qubits of each patch, in growth order
    cal: dict
    dropped_edges: list[tuple[int, int, float]] = field(default_factory=list)
    dropped_qubits: list[tuple[int, float]] = field(default_factory=list)   # readout outliers (kept out of the core)
    centre: int = -1
    thresholds: dict = field(default_factory=dict)

    @property
    def n_chip(self) -> int:
        return self.graph.number_of_nodes()

    def region(self, n_patches: int) -> list[int]:
        return [q for p in self.patches[:n_patches] for q in p]

    def region_for_size(self, n: int) -> tuple[list[int], int]:
        """Smallest prefix of patches with >= n qubits (n = 'chip' or >= n_chip -> all patches)."""
        tot = 0
        for k, p in enumerate(self.patches):
            tot += len(p)
            if tot >= n:
                return self.region(k + 1), k + 1
        return self.region(len(self.patches)), len(self.patches)

    def edges_in(self, qubits) -> list[tuple[int, int]]:
        s = set(qubits)
        return sorted(e for e in self.colour if e[0] in s and e[1] in s)

    def patch_of(self) -> dict[int, int]:
        return {q: k for k, p in enumerate(self.patches) for q in p}

    def summary(self) -> dict:
        return {"backend": self.backend_name, "n_device": self.n_device, "n_chip": self.n_chip,
                "n_good_edges": self.graph.number_of_edges(), "centre": self.centre,
                "patch_sizes": [len(p) for p in self.patches], "patches": self.patches,
                "colour_counts": [sum(1 for c in self.colour.values() if c == k) for k in range(3)],
                "dropped_edges": [[a, b, e] for a, b, e in self.dropped_edges],
                "dropped_qubits": [[q, e] for q, e in self.dropped_qubits], "thresholds": self.thresholds}


def good_graph(backend, cal: dict | None = None, edge_factor: float = 5.0, ro_factor: float = 5.0,
               edge_abs_max: float = 0.05, ro_abs_max: float = 0.10) -> tuple[nx.Graph, set, list, list, dict]:
    """(chip graph, core qubit set, dropped edges, readout-outlier qubits, thresholds).

    chip = largest connected component of the coupling graph without outlier/broken edges (error > min(edge_factor x
    median, edge_abs_max)); every qubit of it may be used at chip scale. core = largest connected component of the chip
    without readout outliers (> min(ro_factor x median, ro_abs_max)); the small regions are grown inside the core."""
    cal = cal or read_calibration(backend)
    G = coupling_graph(backend)
    e2 = cal["cz"]
    med2 = float(np.median([v for v in e2.values() if v < 0.5])) if e2 else 0.0
    ro = cal["readout"]
    medro = float(np.median(list(ro.values()))) if ro else 0.0
    thr2 = min(edge_factor * med2, edge_abs_max) if med2 > 0 else edge_abs_max
    thrro = min(ro_factor * medro, ro_abs_max) if medro > 0 else ro_abs_max
    dropped_e = []
    for a, b in list(G.edges):
        k = (min(a, b), max(a, b))
        err = e2.get(k)
        if err is None or err > thr2:
            G.remove_edge(a, b)
            dropped_e.append((k[0], k[1], float(err) if err is not None else float("nan")))
    comp = max(nx.connected_components(G), key=lambda c: (len(c), -min(c)))
    lost = sorted(set(G.nodes) - comp)
    G = G.subgraph(comp).copy()
    outl = [(q, float(ro[q])) for q in sorted(G.nodes) if q in ro and ro[q] > thrro]
    H = G.subgraph([q for q in G.nodes if q not in {o for o, _ in outl}])
    core = max(nx.connected_components(H), key=lambda c: (len(c), -min(c))) if H.number_of_nodes() else set()
    thr = {"edge_error_max": thr2, "edge_median": med2, "readout_max": thrro, "readout_median": medro,
           "edge_factor": edge_factor, "ro_factor": ro_factor, "qubits_off_chip": lost, "n_core": len(core)}
    return G, set(core), sorted(dropped_e), outl, thr


# ----------------------------------------------------------------------------- edge colouring
def bipartite_edge_colouring(G: nx.Graph, n_colours: int | None = None) -> dict[tuple[int, int], int]:
    """Proper edge colouring with Δ colours for a bipartite graph (Kempe-chain swaps). Deterministic order."""
    if not nx.is_bipartite(G):
        raise ValueError("graph is not bipartite")
    D = max((d for _, d in G.degree), default=0)
    k = n_colours or D
    col: dict[int, dict[int, int]] = {v: {} for v in G.nodes}     # v -> {colour: neighbour}

    def free(v):
        return [c for c in range(k) if c not in col[v]]

    for u, v in sorted((min(a, b), max(a, b)) for a, b in G.edges):
        fu, fv = free(u), free(v)
        common = sorted(set(fu) & set(fv))
        if common:
            c = common[0]
        else:
            a, b = fu[0], fv[0]                 # a free at u (used at v), b free at v (used at u)
            # swap colours a/b along the alternating path starting at v with colour a; bipartite => it never reaches u
            path, x, cur = [], v, a
            while cur in col[x]:
                y = col[x][cur]
                path.append((x, y, cur))
                x, cur = y, (b if cur == a else a)
            for x, y, c0 in path:
                del col[x][c0]
                del col[y][c0]
            for x, y, c0 in path:
                c1 = b if c0 == a else a
                col[x][c1] = y
                col[y][c1] = x
            c = a
        col[u][c] = v
        col[v][c] = u
    out = {}
    for v, m in col.items():
        for c, w in m.items():
            out[(min(v, w), max(v, w))] = c
    return out


def check_colouring(colour: dict[tuple[int, int], int]) -> bool:
    seen = set()
    for (a, b), c in colour.items():
        if (a, c) in seen or (b, c) in seen:
            return False
        seen.add((a, c))
        seen.add((b, c))
    return True


# ----------------------------------------------------------------------------- patches
def grow_patches(G: nx.Graph, patch_size: int = 20, max_patch: int = 24, core: set | None = None,
                 centre: int | None = None) -> tuple[list[list[int]], int]:
    """Nested connected patches grown around the centre of `core` (default: all of G).

    Phase 1 grows patches inside the core, phase 2 over the rest of the chip. Patch k is seeded at the unassigned
    neighbour of patches 0..k-1 with the best score and grown one adjacent qubit at a time; the score of a candidate is
    (not in core, qubits it would strand in unassigned components smaller than a patch, graph distance to the centre,
    index). The look-ahead term keeps heavy-hex dead ends from being cut
    off into 1-3 qubit fragments. A trailing remainder smaller than half a patch is merged into the last adjacent
    patch that is not full, if it stays <= max_patch; otherwise it is its own (small) patch."""
    core = set(G.nodes) if not core else set(core)
    C = G.subgraph(core)
    if centre is None:
        ecc = nx.eccentricity(C)
        r = min(ecc.values())
        centre = min(v for v, e in ecc.items() if e == r)
    dist = nx.single_source_shortest_path_length(G, centre)
    N = G.number_of_nodes()
    assigned: set[int] = set()
    patches: list[list[int]] = []
    phase: list[bool] = []                                   # True = grown inside the core

    def stranded(taken: set[int]) -> int:
        rest = [v for v in G.nodes if v not in taken]
        if len(rest) < patch_size:
            return 0
        return sum(len(c) for c in nx.connected_components(G.subgraph(rest)) if len(c) < patch_size)

    def score(w, taken):
        return (w not in core, stranded(taken | {w}), dist.get(w, 10 ** 6), w)

    for allowed in (core, set(G.nodes)):                     # phase 1: inside the core only; phase 2: the rest
        while any(v not in assigned for v in allowed):
            if not patches:
                seed = centre
            else:
                frontier = {w for v in assigned for w in G.neighbors(v) if w not in assigned and w in allowed}
                if not frontier:
                    break
                seed = min(frontier, key=lambda w: score(w, assigned))
            patch, pset = [seed], {seed}
            while len(patch) < patch_size:
                cand = {w for v in patch for w in G.neighbors(v) if w not in assigned and w not in pset and w in allowed}
                if not cand:
                    break
                taken = assigned | pset
                w = min(cand, key=lambda w: score(w, taken))
                patch.append(w)
                pset.add(w)
            patches.append(patch)
            phase.append(allowed is core)
            assigned |= pset
    # fragments (< half a patch) are merged into the latest adjacent patch of the same phase that stays <= max_patch,
    # so the core patches (the small regions) never receive readout outliers
    final = [list(p) for p in patches]
    ph = list(phase)
    changed = True
    while changed:
        changed = False
        for i, p in enumerate(final):
            if len(p) >= patch_size // 2:
                continue
            nbr = [k for k, q in enumerate(final) if k != i and ph[k] == ph[i] and len(q) + len(p) <= max_patch
                   and any(G.has_edge(a, b) for a in p for b in q)]
            if nbr:
                k = max(nbr)
                final[k] = final[k] + p
                del final[i]
                del ph[i]
                changed = True
                break
    return final, centre


def build_chip(backend, patch_size: int = 20, max_patch: int = 24, **kw) -> Chip:
    cal = read_calibration(backend)
    G, core, de, dq, thr = good_graph(backend, cal, **kw)
    colour = bipartite_edge_colouring(G)
    assert check_colouring(colour) and len(colour) == G.number_of_edges()
    patches, centre = grow_patches(G, patch_size, max_patch, core=core)
    assert sorted(q for p in patches for q in p) == sorted(G.nodes)
    return Chip(backend.name, int(backend.num_qubits), G, colour, patches, cal, de, dq, centre, thr)


def bfs_order(G: nx.Graph, nodes) -> list[int]:
    """Breadth-first order of `nodes` (low bandwidth for an MPS)."""
    S = set(nodes)
    H = G.subgraph(S)
    out, seen = [], set()
    for s in sorted(S, key=lambda v: (H.degree(v), v)):
        if s in seen:
            continue
        dq = deque([s])
        seen.add(s)
        while dq:
            v = dq.popleft()
            out.append(v)
            for w in sorted(H.neighbors(v)):
                if w not in seen:
                    seen.add(w)
                    dq.append(w)
    return out


# ----------------------------------------------------------------------------- (de)serialisation, for --job re-analysis
def chip_to_json(chip: Chip) -> dict:
    """Everything needed to rebuild the same circuits later (the live calibration changes daily)."""
    qs = sorted(chip.graph.nodes)
    return {"backend": chip.backend_name, "n_device": chip.n_device, "centre": chip.centre,
            "patches": [list(map(int, p)) for p in chip.patches],
            "edges": [[a, b, c] for (a, b), c in sorted(chip.colour.items())],
            "dropped_edges": [[a, b, e] for a, b, e in chip.dropped_edges],
            "dropped_qubits": [[q, e] for q, e in chip.dropped_qubits], "thresholds": chip.thresholds,
            "calibration": {"cz": [[a, b, chip.cal["cz"][(a, b)]] for (a, b) in sorted(chip.colour)],
                            "sx": {str(q): chip.cal["sx"].get(q) for q in qs},
                            "x": {str(q): chip.cal["x"].get(q) for q in qs},
                            "readout": {str(q): chip.cal["readout"].get(q) for q in qs}}}


def chip_from_json(d: dict) -> Chip:
    G = nx.Graph()
    colour = {}
    for a, b, c in d["edges"]:
        G.add_edge(int(a), int(b))
        colour[(int(a), int(b))] = int(c)
    for p in d["patches"]:
        G.add_nodes_from(p)
    cal = {"cz": {(int(a), int(b)): float(e) for a, b, e in d["calibration"]["cz"]},
           "sx": {int(q): v for q, v in d["calibration"]["sx"].items() if v is not None},
           "x": {int(q): v for q, v in d["calibration"]["x"].items() if v is not None},
           "readout": {int(q): v for q, v in d["calibration"]["readout"].items() if v is not None},
           "n_qubits": int(d["n_device"])}
    return Chip(d["backend"], int(d["n_device"]), G, colour, [list(map(int, p)) for p in d["patches"]], cal,
                [tuple(x) for x in d.get("dropped_edges", [])], [tuple(x) for x in d.get("dropped_qubits", [])],
                int(d.get("centre", -1)), d.get("thresholds", {}))
