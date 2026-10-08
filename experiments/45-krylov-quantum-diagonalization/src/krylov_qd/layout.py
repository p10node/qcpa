"""Physical layouts on an IBM heavy-hex device, read from backend.target at build time (no hard-coded qubits).

* `find_path`: a SWAP-free simple path of n qubits — randomised depth-first search from many starts, neighbours tried
  in order of increasing 2q error; the path with the lowest Σ −log(1 − e) over its CZ edges and readouts wins. If no
  path avoids every outlier, the outlier threshold is relaxed (k = 3 → 6 → 12 → none; recorded as outlier_k).
* `find_patch`: a compact connected heavy-hex sub-graph of n qubits (BFS ball around the best centre, so it contains
  whole hexagons), with every coupling edge inside it; logical qubits are numbered by reverse Cuthill–McKee so the MPS
  simulation of the noiseless Trotter states has a small bandwidth.
Qubits whose readout error and edges whose 2q error are outliers (> Q3 + 3·IQR, or ≥ 0.5, or missing) are excluded."""
from __future__ import annotations

import math

import numpy as np


def _twoq_name(target) -> str:
    names = [g for g in target.operation_names if getattr(target.operation_from_name(g), "num_qubits", 0) == 2]
    for pref in ("cz", "ecr", "cx"):
        if pref in names:
            return pref
    return names[0]


def device_errors(backend) -> tuple[dict, dict]:
    t = backend.target
    g2 = _twoq_name(t)
    e2: dict[tuple[int, int], float] = {}
    for qargs, p in t[g2].items():
        if p is None or p.error is None:
            continue
        k = tuple(sorted(qargs))
        e2[k] = min(e2.get(k, 1.0), float(p.error))
    ro: dict[int, float] = {}
    if "measure" in t.operation_names:
        for qargs, p in t["measure"].items():
            if p is not None and p.error is not None:
                ro[qargs[0]] = float(p.error)
    return e2, ro


def _thresh(vals, k: float) -> float:
    v = np.asarray(list(vals), dtype=float)
    q1, q3 = np.percentile(v, [25, 75])
    return float(min(0.5, q3 + k * (q3 - q1)))


OUTLIER_K = (3.0, 6.0, 12.0, math.inf)     # tried in turn until the layout exists (recorded as "outlier_k")


def usable_graph(backend, k: float = 3.0) -> tuple[dict[int, list[int]], dict, dict, dict]:
    e2, ro = device_errors(backend)
    t2, tro = _thresh(e2.values(), k), _thresh(ro.values(), k)
    good_q = {q for q, e in ro.items() if e <= tro}
    adj: dict[int, list[int]] = {q: [] for q in good_q}
    for (a, b), e in e2.items():
        if e <= t2 and a in good_q and b in good_q:
            adj[a].append(b); adj[b].append(a)
    info = {"outlier_k": k, "twoq_threshold": t2, "readout_threshold": tro, "qubits_excluded": sorted(set(ro) - good_q),
            "edges_excluded": sorted([list(k) for k, e in e2.items() if e > t2])}
    return adj, e2, ro, info


def _cost(path, e2, ro) -> float:
    c = sum(-math.log1p(-ro[q]) for q in path)
    c += sum(-math.log1p(-e2[tuple(sorted((a, b)))]) for a, b in zip(path, path[1:]))
    return c


def find_path(backend, n: int, seed: int = 0, restarts: int = 60, budget: int = 4000) -> tuple[list[int], dict]:
    for k in OUTLIER_K:
        try:
            return _find_path(backend, n, seed, restarts, budget, k)
        except LookupError:
            continue
    raise SystemExit(f"no SWAP-free path of {n} qubits found on {backend.name}")


def _find_path(backend, n, seed, restarts, budget, k):
    adj, e2, ro, info = usable_graph(backend, k)
    rng = np.random.default_rng(seed)
    nodes = sorted(adj)
    best, best_c = None, math.inf
    starts = rng.permutation(nodes)[:restarts]
    for s in starts:
        steps = 0
        stack = [(int(s), [int(s)])]
        while stack and steps < budget:
            u, path = stack.pop()
            steps += 1
            if len(path) == n:
                c = _cost(path, e2, ro)
                if c < best_c:
                    best, best_c = path, c
                continue
            nb = [v for v in adj[u] if v not in path]
            # push worst first so the best (lowest error, random tie-break) is expanded first
            nb.sort(key=lambda v: (e2[tuple(sorted((u, v)))] + 1e-6 * rng.random()), reverse=True)
            stack.extend((v, path + [v]) for v in nb)
    if best is None:
        raise LookupError(n)
    info.update({"n": n, "cost_neglog_fidelity": best_c,
                 "cz_errors": [e2[tuple(sorted((a, b)))] for a, b in zip(best, best[1:])],
                 "readout_errors": [ro[q] for q in best]})
    return best, info


def find_patch(backend, n: int) -> tuple[list[int], list[tuple[int, int]], dict]:
    """Connected n-qubit sub-graph (BFS ball, best centre). Returns physical qubits in logical order (RCM), the
    logical edge list, and info."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import reverse_cuthill_mckee
    adj, e2, ro, info = usable_graph(backend, OUTLIER_K[0])
    best, best_c = None, math.inf
    for s in sorted(adj):
        seen, order, frontier = {s}, [s], [s]
        while frontier and len(order) < n:
            nxt = []
            for u in frontier:
                for v in sorted(adj[u], key=lambda v: e2[tuple(sorted((u, v)))]):
                    if v not in seen:
                        seen.add(v); nxt.append(v)
            for v in nxt:
                if len(order) < n:
                    order.append(v)
            frontier = nxt
        if len(order) < n:
            continue
        S = set(order)
        edges = [k for k in e2 if k[0] in S and k[1] in S and k[1] in adj.get(k[0], [])]
        c = sum(-math.log1p(-ro[q]) for q in S) + sum(-math.log1p(-e2[k]) for k in edges) / max(1, len(edges)) * (n - 1)
        if c < best_c:
            best, best_c, best_edges = order, c, edges
    if best is None:
        raise SystemExit(f"no connected {n}-qubit patch on {backend.name}")
    idx = {q: i for i, q in enumerate(best)}
    rows = [idx[a] for a, b in best_edges] + [idx[b] for a, b in best_edges]
    cols = [idx[b] for a, b in best_edges] + [idx[a] for a, b in best_edges]
    A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    perm = list(reverse_cuthill_mckee(A, symmetric_mode=True))
    phys = [best[i] for i in perm]
    pos = {q: i for i, q in enumerate(phys)}
    edges = sorted(tuple(sorted((pos[a], pos[b]))) for a, b in best_edges)
    bw = max(abs(i - j) for i, j in edges)
    info.update({"n": n, "n_edges": len(edges), "bandwidth_rcm": bw, "cycles": len(edges) - (n - 1),
                 "cz_error_median": float(np.median([e2[k] for k in best_edges])),
                 "readout_error_median": float(np.median([ro[q] for q in phys]))})
    return phys, edges, info


def path_noise(backend, phys: list[int], logical_edges) -> dict:
    e2, ro = device_errors(backend)
    ce = [e2.get(tuple(sorted((phys[i], phys[j])))) for i, j in logical_edges]
    ce = [c for c in ce if c is not None]
    r = [ro[q] for q in phys if q in ro]
    return {"e2": float(np.median(ce)), "e_ro": float(np.median(r)), "source": "backend.target medians on the chosen qubits"}
