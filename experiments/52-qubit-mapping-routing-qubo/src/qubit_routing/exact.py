"""Exact references.

* `qap_bruteforce`: enumerate every injective layout (P! / (P - n)! of them) — the proxy optimum for tiny devices.
* `qap_milp`: the layout objective  min sum_{i<j} W_ij D[pi(i), pi(j)]  as a MILP for scipy's HiGHS, linearised in
  the Adams-Johnson (RLT-1) form restricted to interacting pairs e = (i, j):
      sum_p x_ip = 1,  sum_i x_ip <= 1,
      sum_{q != p} y_epq = x_ip  (all e, p),   sum_{p != q} y_epq = x_jq  (all e, q),   0 <= y <= 1,  x binary,
  objective sum_e W_e sum_{p != q} D_pq y_epq. For binary x these rows force y_epq = x_ip x_jq.
* `exact_routing_bfs`: SWAP-minimal routing by breadth-first search over (positions of unfinished logical qubits,
  per-wire progress) states. Gates respect the circuit's wire order (the same dependency DAG SabreSwap uses; no
  commutation rules); after every SWAP all executable gates are executed (this closure is unique and never hurts).
  With `layout=None` the search starts from every injective layout at once, giving the jointly optimal
  layout + routing (the exact-mapping objective of Wille et al. / Siraichi et al.).
"""
from __future__ import annotations

from itertools import permutations
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from .qubo_layout import layout_cost


def qap_bruteforce(W: np.ndarray, D: np.ndarray, return_all: bool = False):
    n, P = W.shape[0], D.shape[0]
    pairs = [(i, j, W[i, j]) for i in range(n) for j in range(i + 1, n) if W[i, j] != 0]
    best, arg, allc = np.inf, [], []
    t0 = time.perf_counter()
    for lay in permutations(range(P), n):
        c = 0.0
        for i, j, w in pairs:
            c += w * D[lay[i], lay[j]]
        if return_all:
            allc.append((lay, c))
        if c < best - 1e-9:
            best, arg = c, [lay]
        elif abs(c - best) <= 1e-9:
            arg.append(lay)
    out = {"cost": float(best), "layouts": [list(a) for a in arg], "time_s": time.perf_counter() - t0}
    if return_all:
        out["all"] = allc
    return out


def qap_milp(W: np.ndarray, D: np.ndarray, time_limit: float = 60.0, node_limit: int | None = None) -> dict:
    n, P = W.shape[0], D.shape[0]
    pairs = [(i, j, float(W[i, j])) for i in range(n) for j in range(i + 1, n) if W[i, j] != 0]
    off = [(p, q) for p in range(P) for q in range(P) if p != q]
    nx_, ny = n * P, len(pairs) * len(off)
    N = nx_ + ny
    c = np.zeros(N)
    for e, (i, j, w) in enumerate(pairs):
        base = nx_ + e * len(off)
        c[base:base + len(off)] = [w * D[p, q] for p, q in off]
    rows, cols, vals, lb, ub = [], [], [], [], []
    r = 0
    for i in range(n):                                  # each logical exactly once
        for p in range(P):
            rows.append(r); cols.append(i * P + p); vals.append(1.0)
        lb.append(1.0); ub.append(1.0); r += 1
    for p in range(P):                                  # each physical at most once
        for i in range(n):
            rows.append(r); cols.append(i * P + p); vals.append(1.0)
        lb.append(0.0); ub.append(1.0); r += 1
    off_idx = {pq: k for k, pq in enumerate(off)}
    for e, (i, j, w) in enumerate(pairs):
        base = nx_ + e * len(off)
        for p in range(P):                              # sum_q y_epq = x_ip
            for q in range(P):
                if q != p:
                    rows.append(r); cols.append(base + off_idx[(p, q)]); vals.append(1.0)
            rows.append(r); cols.append(i * P + p); vals.append(-1.0)
            lb.append(0.0); ub.append(0.0); r += 1
        for q in range(P):                              # sum_p y_epq = x_jq
            for p in range(P):
                if p != q:
                    rows.append(r); cols.append(base + off_idx[(p, q)]); vals.append(1.0)
            rows.append(r); cols.append(j * P + q); vals.append(-1.0)
            lb.append(0.0); ub.append(0.0); r += 1
    A = sp.csr_array((vals, (rows, cols)), shape=(r, N))
    integrality = np.zeros(N)
    integrality[:nx_] = 1
    t0 = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(A, lb, ub), integrality=integrality, bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "disp": False, "mip_rel_gap": 1e-9,
                        **({"node_limit": int(node_limit)} if node_limit else {})})
    dt = time.perf_counter() - t0
    out = {"status": int(res.status), "optimal": bool(res.status == 0), "time_s": dt, "n_vars": int(N),
           "nodes": int(getattr(res, "mip_node_count", -1) or -1),
           "n_rows": int(r), "message": str(res.message)}
    if res.x is not None:
        X = np.round(res.x[:nx_]).reshape(n, P)
        lay = X.argmax(axis=1)
        out["layout"] = [int(v) for v in lay]
        out["cost"] = layout_cost(lay, W, D)
        out["dual_bound"] = float(getattr(res, "mip_dual_bound", np.nan) or np.nan)
        out["gap"] = float(getattr(res, "mip_gap", np.nan) or 0.0)
    return out


# ------------------------------------------------------------------------------------------- exact routing
def exact_routing_bfs(gates2q, n: int, adj: np.ndarray, layout=None, max_states: int = 3_000_000,
                      time_limit: float = 120.0, layouts=None) -> dict:
    """`layout`: one start layout; `layouts`: a set of start layouts (minimum over them, e.g. all cost-optimal
    layouts); neither: every injective layout (joint optimum)."""
    P = adj.shape[0]
    adjl = [[bool(adj[a, b]) for b in range(P)] for a in range(P)]
    edges = [(a, b) for a in range(P) for b in range(a + 1, P) if adj[a, b]]
    wires = [[] for _ in range(n)]
    for g, (a, b) in enumerate(gates2q):
        wires[a].append(g)
        wires[b].append(g)
    L = [len(w) for w in wires]
    G = [tuple(g) for g in gates2q]

    def close(pos: list, prog: list):
        changed = True
        while changed:
            changed = False
            for q in range(n):
                if prog[q] < L[q]:
                    g = wires[q][prog[q]]
                    a, b = G[g]
                    if a != q:
                        continue
                    if prog[b] < L[b] and wires[b][prog[b]] == g and adjl[pos[a]][pos[b]]:
                        prog[a] += 1
                        prog[b] += 1
                        changed = True
        for q in range(n):
            if prog[q] >= L[q]:
                pos[q] = -1
        return tuple(pos), tuple(prog)

    def is_goal(prog):
        return all(prog[q] >= L[q] for q in range(n))

    t0 = time.perf_counter()
    starts = {}
    if layouts is not None:
        iterator = [tuple(int(v) for v in l) for l in layouts]
    else:
        iterator = [tuple(layout)] if layout is not None else permutations(range(P), n)
    for lay in iterator:
        st = close(list(lay), [0] * n)
        if st not in starts:
            starts[st] = tuple(int(v) for v in lay)
    parent = {st: None for st in starts}
    frontier = list(starts)
    for st in frontier:
        if is_goal(st[1]):
            return {"swaps": 0, "layout": list(starts[st]), "states": len(parent), "time_s": time.perf_counter() - t0,
                    "complete": True, "swap_edges": []}
    depth = 0
    while frontier:
        depth += 1
        nxt = []
        for st in frontier:
            pos, prog = st
            occ = {p: q for q, p in enumerate(pos) if p >= 0}
            for a, b in edges:
                qa, qb = occ.get(a), occ.get(b)
                if qa is None and qb is None:
                    continue
                npos = list(pos)
                if qa is not None:
                    npos[qa] = b
                if qb is not None:
                    npos[qb] = a
                ns = close(npos, list(prog))
                if ns in parent:
                    continue
                parent[ns] = (st, (a, b))
                if is_goal(ns[1]):
                    path = []
                    cur = ns
                    while parent[cur] is not None:
                        cur, e = parent[cur]
                        path.append(e)
                    return {"swaps": depth, "layout": list(starts[cur]), "states": len(parent),
                            "time_s": time.perf_counter() - t0, "complete": True, "swap_edges": path[::-1]}
                nxt.append(ns)
                if len(parent) > max_states or time.perf_counter() - t0 > time_limit:
                    return {"swaps": None, "lower_bound": depth, "states": len(parent),
                            "time_s": time.perf_counter() - t0, "complete": False}
        frontier = nxt
    return {"swaps": None, "states": len(parent), "time_s": time.perf_counter() - t0, "complete": False}


def realise_path(circuit, layout, swap_edges, adj: np.ndarray):
    """Turn a BFS solution (initial layout + SWAP edge sequence) into a physical qcore circuit, executing every gate
    of the logical circuit (1q and 2q) in wire order; raises if a 2q gate is never adjacent. Returns
    (physical circuit, final positions of the logical qubits). Independent of the search's own bookkeeping."""
    from qcore import Circuit
    P = adj.shape[0]
    n = circuit.n_qubits
    gates = [g for g in circuit.gates if g.name != "measure"]
    wires = [[] for _ in range(n)]
    for k, g in enumerate(gates):
        for q in g.qubits:
            wires[q].append(k)
    prog = [0] * n
    done = [False] * len(gates)
    pos = [int(p) for p in layout]
    out = Circuit(P)

    def flush():
        changed = True
        while changed:
            changed = False
            for q in range(n):
                while prog[q] < len(wires[q]):
                    k = wires[q][prog[q]]
                    g = gates[k]
                    if not all(prog[r] < len(wires[r]) and wires[r][prog[r]] == k for r in g.qubits):
                        break
                    if len(g.qubits) == 2 and not adj[pos[g.qubits[0]], pos[g.qubits[1]]]:
                        break
                    out.add(g.name, *[pos[r] for r in g.qubits], params=list(g.params))
                    done[k] = True
                    for r in g.qubits:
                        prog[r] += 1
                    changed = True
    flush()
    for a, b in swap_edges:
        if not adj[a, b]:
            raise ValueError("swap on a non-edge")
        out.swap(int(a), int(b))
        for q in range(n):
            if pos[q] == a:
                pos[q] = b
            elif pos[q] == b:
                pos[q] = a
        flush()
    if not all(done):
        raise ValueError(f"{len(done) - sum(done)} gates never became executable")
    return out, pos


def qubo_min_milp(qubo, time_limit: float = 60.0) -> dict:
    """Exact minimum of a QUBO whose off-diagonal coefficients are all >= 0 (true for the layout QUBO: distances,
    one-hot and collision penalties): min sum_i Q_ii x_i + sum_{i<j} Q_ij y_ij, y_ij >= x_i + x_j - 1, y >= 0."""
    Q = np.triu(qubo.Q) + np.tril(qubo.Q, -1).T
    N = Q.shape[0]
    iu, ju = np.nonzero(np.triu(Q, 1))
    if (Q[iu, ju] < 0).any():
        raise ValueError("negative off-diagonal coefficient: linearisation not exact")
    M = len(iu)
    c = np.concatenate([np.diag(Q), Q[iu, ju]])
    rows = np.repeat(np.arange(M), 3)
    cols = np.stack([iu, ju, N + np.arange(M)], axis=1).ravel()
    vals = np.tile([1.0, 1.0, -1.0], M)
    A = sp.csr_array((vals, (rows, cols)), shape=(M, N + M))
    integrality = np.concatenate([np.ones(N), np.zeros(M)])
    t0 = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(A, -np.inf, 1.0), integrality=integrality, bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "disp": False})
    out = {"optimal": bool(res.status == 0), "time_s": time.perf_counter() - t0, "status": int(res.status)}
    if res.x is not None:
        x = np.round(res.x[:N]).astype(int)
        out["x"] = x
        out["energy"] = float(qubo.energy(x))
        out["dual_bound"] = float(getattr(res, "mip_dual_bound", np.nan) or np.nan) + qubo.offset
    return out
