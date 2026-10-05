"""Two n^2-qubit encodings of the commit-order problem.

linear-ordering (proxy): x_{v,p} one-hot positions; E = sum_{i->j} sum_{p<q} x_{i,p} x_{j,q} + A(one-hot rows + cols).
    Counts violated edges, not aborted transactions, and ignores that an aborted writer invalidates nobody.
fvs (exact, Lucas 2014 §8.3): x_{v,p} = 1 iff v is kept (commits without abort) at position p;
    E = -sum x + A(sum_p sum_{u<v} x_{u,p} x_{v,p} + sum_v sum_{p<q} x_{v,p} x_{v,q}) + B sum_{i->j} sum_{p<q} x_{i,p} x_{j,q}.
    Kept vertices in reverse-topological order pay nothing; the minimiser keeps a maximum acyclic set.
Decoding: linear-ordering -> permutation (repair by argmax/greedy); fvs -> kept set (positions) -> order_from_kept.
"""
from __future__ import annotations
import itertools
import numpy as np
import networkx as nx
from qcore.qubo import QUBO
from .model import Batch, aborts, violations, order_from_kept


def var(v: int, p: int, n: int) -> int:
    return v * n + p


def build_qubo(batch: Batch, encoding: str) -> tuple[QUBO, dict]:
    G = batch.graph(); n = batch.n; N = n * n
    Q = np.zeros((N, N))
    if encoding == "linear":
        pen = float(G.number_of_edges() + 1)
        for i, j in G.edges:
            for p in range(n):
                for q in range(p + 1, n):
                    a, b = var(i, p, n), var(j, q, n); Q[min(a, b), max(a, b)] += 1.0
        M = np.zeros((2 * n, N))
        for v in range(n):
            for p in range(n):
                M[v, var(v, p, n)] = 1.0; M[n + p, var(v, p, n)] = 1.0
        q = QUBO(Q, 0.0).add_penalty(M, np.ones(2 * n), pen)
        return q, {"n_vars": N, "penalty": pen, "encoding": encoding}
    # fvs
    A = 2.0; B = 2.0                                        # objective gains at most 1 per kept vertex
    for v in range(n):
        for p in range(n):
            Q[var(v, p, n), var(v, p, n)] -= 1.0
        for p, q_ in itertools.combinations(range(n), 2):
            Q[var(v, p, n), var(v, q_, n)] += A                 # at most one position per vertex
    for p in range(n):
        for u, v in itertools.combinations(range(n), 2):
            Q[var(u, p, n), var(v, p, n)] += A                  # at most one vertex per position
    for i, j in G.edges:
        for p in range(n):
            for q_ in range(p + 1, n):
                a, b = var(i, p, n), var(j, q_, n); Q[min(a, b), max(a, b)] += B
    return QUBO(Q, 0.0), {"n_vars": N, "penalty": A, "encoding": encoding}


def decode_linear(x, n: int) -> tuple[list[int], bool]:
    X = np.asarray(x).reshape(n, n)
    ok = bool(np.all(X.sum(axis=1) == 1) and np.all(X.sum(axis=0) == 1))
    if ok:
        order = [0] * n
        for v in range(n):
            order[int(np.argmax(X[v]))] = v
        return order, True
    order = [None] * n; used = set()
    for v in range(n):
        for p in np.argsort(-X[v], kind="stable"):
            if int(p) not in used:
                order[int(p)] = v; used.add(int(p)); break
    rest = [v for v in range(n) if v not in order]
    for p in range(n):
        if order[p] is None:
            order[p] = rest.pop(0)
    return order, False


def decode_fvs(x, batch: Batch) -> tuple[list[int], set, bool]:
    n = batch.n; X = np.asarray(x).reshape(n, n)
    ok = bool(np.all(X.sum(axis=1) <= 1) and np.all(X.sum(axis=0) <= 1))
    kept = {v for v in range(n) if X[v].sum() >= 1}
    G = batch.graph()
    # kept set must be acyclic for the decode to be meaningful; drop vertices greedily otherwise
    sub = G.subgraph(kept).copy(); valid = ok and nx.is_directed_acyclic_graph(sub)
    while not nx.is_directed_acyclic_graph(sub):
        v = max(sub.nodes, key=lambda v: sub.in_degree(v) * sub.out_degree(v)); sub.remove_node(v)
    return order_from_kept(G, set(sub.nodes)), set(sub.nodes), valid


def audit_linear(batch: Batch, q: QUBO, opt_aborts: int, max_orders: int = 40320) -> dict | None:
    """All n! orders: Spearman(proxy violations, true aborts); does the proxy's argmin minimise aborts?"""
    import math
    n = batch.n
    if math.factorial(n) > max_orders:
        return None
    from scipy.stats import spearmanr
    G = batch.graph(); vio, ab = [], []
    best_v, best_v_ab = None, None
    for order in itertools.permutations(range(n)):
        v = violations(G, order); a = aborts(batch, order)[0]
        vio.append(v); ab.append(a)
        if best_v is None or v < best_v or (v == best_v and a < best_v_ab):
            best_v, best_v_ab = v, a
    rho = float(spearmanr(vio, ab).statistic) if len(set(vio)) > 1 and len(set(ab)) > 1 else 1.0
    return {"n_orders": len(vio), "spearman_violations_vs_aborts": rho, "proxy_argmin_aborts": best_v_ab, "proxy_argmin_is_optimal": best_v_ab == opt_aborts,
            "min_violations": best_v, "min_aborts": min(ab), "frac_orders_optimal": float(np.mean([a == opt_aborts for a in ab]))}
