"""Longest SWAP-free path on a device coupling graph, after dropping calibration outliers.

A GHZ chain needs nearest-neighbour CZs only, so any simple path of the coupling graph embeds it without SWAPs. The
longest simple path is NP-hard in general but heavy-hex graphs (≤ 156 nodes, max degree 3) are small: a depth-first
branch-and-bound with a deterministic expansion budget (several seeded start orders), followed by a local search
(segment replacement, end rerouting), finds 107 of 152 usable qubits on fake_fez after pruning (129 of 156 without
pruning, through broken couplers). The branch-and-bound is exact when it finishes inside the budget; the tests check it
against brute force on small graphs.

Outliers are dropped before the search (relative to the device medians, so the rule transfers between calibrations).
Heavy-hex is fragile — every degree-2 qubit is a cut vertex of its hexagon — so the default rule is lenient (a strict
rule, 0.02 / 5× couplers, 0.05 / 5× readout, T < 1/4 median, leaves a longest path of only 32–44 qubits on the fake
Herons):
  * couplers whose 2q error ≥ max(edge_abs, edge_rel × median)  (default 0.05 / 10×; catches the 1.0 "broken" ones);
  * qubits whose readout error ≥ max(ro_abs, ro_rel × median)    (default 0.10 / 10×);
  * qubits whose T1 or T2 < t_rel × median                        (default 0.1).
Windows of n qubits on the path are then ranked by Σ e_cz + Σ e_ro + Σ 1.5 µs/T2 (best_window).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np


# ----------------------------------------------------------------------------- calibration
def two_qubit_gate_name(target) -> str:
    for g in ("cz", "ecr", "cx"):
        if g in target.operation_names:
            return g
    raise ValueError("backend target has no cz / ecr / cx gate")


def edge_errors(backend) -> dict[tuple[int, int], float]:
    """Undirected edge -> 2q gate error (min over the two directions; None errors are skipped)."""
    t = backend.target
    g = two_qubit_gate_name(t)
    out: dict[tuple[int, int], float] = {}
    for qargs, props in t[g].items():
        if props is None or props.error is None or qargs[0] == qargs[1]:
            continue
        e = (min(qargs), max(qargs))
        out[e] = min(out.get(e, np.inf), float(props.error))
    return out


def qubit_calibration(backend) -> dict[str, np.ndarray]:
    """Per-qubit readout error, sx error, T1, T2 (s), durations of measure / reset / sx / 2q gate (s)."""
    t = backend.target
    n = backend.num_qubits

    def arr(gate, attr):
        v = np.full(n, np.nan)
        if gate in t.operation_names:
            for qargs, p in t[gate].items():
                if p is not None and len(qargs) == 1 and getattr(p, attr) is not None:
                    v[qargs[0]] = float(getattr(p, attr))
        return v

    qp = t.qubit_properties or [None] * n
    t1 = np.array([np.nan if (p is None or p.t1 is None) else float(p.t1) for p in qp])
    t2 = np.array([np.nan if (p is None or p.t2 is None) else float(p.t2) for p in qp])
    t2 = np.minimum(t2, 2 * t1)                     # T2 ≤ 2 T1 physically; clip inconsistent calibration entries
    g2 = two_qubit_gate_name(t)
    d2 = [p.duration for p in t[g2].values() if p is not None and p.duration]
    return {"readout": arr("measure", "error"), "sx": arr("sx", "error"), "t1": t1, "t2": t2,
            "dur_measure": arr("measure", "duration"), "dur_reset": arr("reset", "duration"),
            "dur_sx": arr("sx", "duration"), "dur_2q": float(np.median(d2)) if d2 else 7e-8}


@dataclass
class OutlierRule:
    edge_abs: float = 0.05
    edge_rel: float = 10.0
    ro_abs: float = 0.10
    ro_rel: float = 10.0
    t_rel: float = 0.10

    def apply(self, backend) -> dict:
        ee = edge_errors(backend)
        cal = qubit_calibration(backend)
        e_med = float(np.median([v for v in ee.values() if v < 0.5]))
        e_cut = max(self.edge_abs, self.edge_rel * e_med)
        bad_e = sorted(e for e, v in ee.items() if v >= e_cut)
        ro = cal["readout"]
        ro_cut = max(self.ro_abs, self.ro_rel * float(np.nanmedian(ro)))
        t1c = self.t_rel * float(np.nanmedian(cal["t1"]))
        t2c = self.t_rel * float(np.nanmedian(cal["t2"]))
        bad_q = sorted(int(q) for q in range(backend.num_qubits)
                       if not np.isfinite(ro[q]) or ro[q] >= ro_cut
                       or (np.isfinite(cal["t1"][q]) and cal["t1"][q] < t1c)
                       or (np.isfinite(cal["t2"][q]) and cal["t2"][q] < t2c))
        return {"edge_cut": e_cut, "readout_cut": ro_cut, "t1_cut_s": t1c, "t2_cut_s": t2c,
                "dropped_edges": [list(e) for e in bad_e], "dropped_qubits": bad_q, "edge_error_median": e_med}


def coupling_graph(backend, drop_qubits=(), drop_edges=()) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(range(backend.num_qubits))
    G.add_edges_from((int(a), int(b)) for a, b in backend.coupling_map.get_edges() if a != b)
    G.remove_edges_from([tuple(e) for e in drop_edges])
    G.remove_nodes_from(drop_qubits)
    return G


# ----------------------------------------------------------------------------- search
@dataclass
class PathResult:
    path: list[int]
    expansions: int
    exhausted: bool                      # True: branch-and-bound finished inside the budget → the path is a longest one
    improved_by_detours: int = 0
    log: list[str] = field(default_factory=list)


def _reach_size(G: nx.Graph, v: int, seen: set) -> int:
    """Number of unvisited nodes reachable from v without crossing `seen` (v itself excluded)."""
    stack, vis = [v], {v}
    while stack:
        u = stack.pop()
        for w in G.adj[u]:
            if w not in seen and w not in vis:
                vis.add(w)
                stack.append(w)
    return len(vis) - 1


def branch_and_bound(G: nx.Graph, budget: int = 100_000, starts=None) -> PathResult:
    """Depth-first search over simple paths from every start node (low degree first). Bound: current length + the
    number of free nodes reachable from the tail; children ordered by fewest free onward neighbours (Warnsdorff).
    Deterministic: the budget counts node expansions, not seconds."""
    best: list[int] = []
    n_exp = 0
    cut = False
    order = sorted(G.nodes, key=lambda v: (G.degree(v), v)) if starts is None else list(starts)
    for s in order:
        if n_exp >= budget:
            cut = True
            break
        if 1 + _reach_size(G, s, {s}) <= len(best):
            continue
        path, seen = [s], {s}
        stack = [iter(sorted((w for w in G.adj[s]), key=lambda w: (G.degree(w), w)))]
        while stack:
            if n_exp >= budget:
                cut = True
                break
            nxt = next(stack[-1], None)
            if nxt is None:
                stack.pop()
                seen.discard(path.pop())
                continue
            if nxt in seen:
                continue
            n_exp += 1
            path.append(nxt)
            seen.add(nxt)
            if len(path) > len(best):
                best = list(path)
            if len(path) + _reach_size(G, nxt, seen) <= len(best):
                seen.discard(path.pop())
                continue
            kids = sorted((w for w in G.adj[nxt] if w not in seen),
                          key=lambda w: (sum(1 for x in G.adj[w] if x not in seen), w))
            stack.append(iter(kids))
        if cut:
            break
    return PathResult(best, n_exp, exhausted=not cut)


def _longest_walk(G: nx.Graph, a: int, b: int | None, allowed: set, max_len: int, budget: int) -> list[int]:
    """Longest simple walk a → x1 … xk (→ b if given) with every xi in `allowed`, k ≤ max_len; returns [x1 … xk].
    Bounded DFS (at most `budget` expansions) used by the local search."""
    best: list[int] = []
    cnt = 0
    inner: list[int] = []
    seen: set[int] = set()

    def dfs(u):
        nonlocal best, cnt
        cnt += 1
        if cnt > budget:
            return
        for w in G.adj[u]:
            if b is not None and w == b:
                if len(inner) > len(best):
                    best = list(inner)
                continue
            if w not in allowed or w in seen or len(inner) >= max_len:
                continue
            inner.append(w)
            seen.add(w)
            if b is None and len(inner) > len(best):
                best = list(inner)
            dfs(w)
            inner.pop()
            seen.discard(w)

    dfs(a)
    return best


def improve_local(G: nx.Graph, path: list[int], window: int = 10, max_len: int = 24, budget: int = 4_000) -> tuple[list[int], int]:
    """Local search on a simple path. Moves (first improvement, repeated until none applies):
      * segment replacement: the inner nodes between path[i] and path[j] (j − i ≤ window) are replaced by the longest
        walk path[i] → … → path[j] through those nodes and the unused ones (detours are the j = i + 1 case);
      * end rerouting: the tail after path[j] (≤ window nodes) is replaced by the longest walk from path[j] through
        those nodes and the unused ones (both ends).
    Returns (path, number of improving moves)."""
    path = list(path)
    moves = 0
    improved = True
    while improved:
        improved = False
        free = set(G.nodes) - set(path)
        for flip in (False, True):                                        # end rerouting, both ends
            p = path[::-1] if flip else path
            for j in range(max(0, len(p) - 1 - window), len(p)):
                old = p[j + 1:]
                walk = _longest_walk(G, p[j], None, free | set(old), max_len, budget)
                if len(walk) > len(old):
                    p = p[:j + 1] + walk
                    path = p[::-1] if flip else p
                    moves += 1
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue
        for i in range(len(path) - 1):                                    # segment replacement
            for j in range(i + 1, min(len(path), i + window + 1)):
                old = path[i + 1:j]
                walk = _longest_walk(G, path[i], path[j], free | set(old), max_len, budget)
                if len(walk) > len(old):
                    path = path[:i + 1] + walk + path[j:]
                    moves += 1
                    improved = True
                    break
            if improved:
                break
    return path, moves


def longest_path(G: nx.Graph, budget: int = 50_000, restarts: int = 4, seed: int = 0, local: bool = True) -> PathResult:
    """Branch-and-bound (exact if it finishes inside the budget), else `restarts` extra seeded runs with shuffled
    start orders, each followed by the local search; the longest result wins (ties: the first found)."""
    if G.number_of_nodes() == 0:
        return PathResult([], 0, True)
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    H = G.subgraph(comps[0]).copy()                              # a path lives in one component
    res = branch_and_bound(H, budget)
    if res.exhausted:
        assert is_path(G, res.path)
        return res
    rng = np.random.default_rng(seed)
    runs = [res]
    nodes = sorted(H.nodes, key=lambda v: (H.degree(v), v))
    for _ in range(restarts):
        order = [int(v) for v in rng.permutation(nodes)]
        order.sort(key=lambda v: H.degree(v))                         # keep low-degree starts first, shuffled ties
        runs.append(branch_and_bound(H, budget, starts=order))
    best = None
    for k, r in enumerate(runs):
        p, m = improve_local(H, r.path) if local else (r.path, 0)
        r.log.append(f"run {k}: B&B {len(r.path)} -> local search {len(p)} ({m} moves)")
        if best is None or len(p) > len(best[0]):
            best = (p, r, len(p) - len(r.path))
    p, r, gain = best
    out = PathResult(p, sum(x.expansions for x in runs), False, gain, [line for x in runs for line in x.log])
    assert is_path(G, out.path)
    return out


def is_path(G: nx.Graph, p: list[int]) -> bool:
    return len(set(p)) == len(p) and all(G.has_edge(p[i], p[i + 1]) for i in range(len(p) - 1))


def brute_force_longest(G: nx.Graph) -> int:
    """Exact longest simple path length (nodes) by exhaustive DFS — tests only (tiny graphs)."""
    best = 0

    def dfs(u, seen):
        nonlocal best
        best = max(best, len(seen))
        for w in G.adj[u]:
            if w not in seen:
                seen.add(w)
                dfs(w, seen)
                seen.discard(w)

    for s in G.nodes:
        dfs(s, {s})
    return best


# ----------------------------------------------------------------------------- windows
def window_score(path: list[int], ee: dict, ro: np.ndarray, t2: np.ndarray | None = None, t_ref: float = 1.5e-6) -> float:
    """First-order GHZ infidelity proxy used to pick windows: Σ 2q errors along the window + Σ readout errors
    + Σ t_ref / T2 (dephasing during ≈ t_ref of idling per qubit, the order of a mid-circuit measurement)."""
    s = sum(ee.get((min(a, b), max(a, b)), 1.0) for a, b in zip(path[:-1], path[1:]))
    s += float(np.nansum(ro[path]))
    if t2 is not None:
        s += float(np.nansum(t_ref / t2[path]))
    return float(s)


def best_window(path: list[int], n: int, ee: dict, ro: np.ndarray, t2: np.ndarray | None = None,
                t_ref: float = 1.5e-6) -> tuple[int, list[int]]:
    """Contiguous sub-path of n qubits with the smallest window_score (ties → the most central one)."""
    if n > len(path):
        raise ValueError(f"window {n} longer than the path ({len(path)})")
    centre = (len(path) - n) / 2
    cands = [(window_score(path[s:s + n], ee, ro, t2, t_ref), abs(s - centre), s) for s in range(len(path) - n + 1)]
    _, _, s = min(cands)
    return s, path[s:s + n]


def orient_for_measurement(win: list[int], measured_positions: list[int], ro: np.ndarray) -> tuple[list[int], bool]:
    """Pick the direction of the window that puts the mid-circuit-measured positions on the qubits with the lower
    total readout error (reversing a window of even length swaps the measured and the surviving qubits)."""
    fwd = float(np.nansum(ro[[win[p] for p in measured_positions]]))
    rev = win[::-1]
    bwd = float(np.nansum(ro[[rev[p] for p in measured_positions]]))
    return (rev, True) if bwd < fwd else (list(win), False)
