"""Register allocation = k-colouring with spilling. All solvers return (spill_set, colouring, info).

Objective: minimise total spill weight sum_{v in S} w_v such that G - S is properly k-coloured.
"""
from __future__ import annotations
import time
import numpy as np
import networkx as nx
from .interference import Instance


def is_valid(inst: Instance, spill: set, colouring: dict, k: int) -> bool:
    G = inst.graph
    for v in G:
        if v in spill:
            continue
        if v not in colouring or not (0 <= colouring[v] < k):
            return False
        for u in G[v]:
            if u not in spill and colouring.get(u) == colouring[v]:
                return False
    return True


def spill_cost(inst: Instance, spill) -> float:
    w = inst.weights
    return float(sum(w[v] for v in spill))


# ---------------------------------------------------------------- exact branch and bound
def exact_spill(inst: Instance, k: int, node_budget: int = 2_000_000) -> tuple[set, dict, dict]:
    """Branch and bound: every node is either spilled or coloured; nodes are visited in order of
    decreasing degree (with the first node's colour fixed to break the colour symmetry).
    Lower bound = spilled weight so far; prune when >= incumbent. Exact unless the node budget
    is exhausted (reported in info['exact'])."""
    G = inst.graph; w = inst.weights
    order = sorted(G.nodes, key=lambda v: (-G.degree(v), -w[v], str(v)))
    nbrs = {v: list(G[v]) for v in G}
    # incumbent from a greedy solution (spill everything that cannot be coloured greedily)
    best = {"cost": float("inf"), "spill": set(), "col": {}}
    cb_spill, cb_col, _ = chaitin_briggs(inst, k)
    best["cost"], best["spill"], best["col"] = spill_cost(inst, cb_spill), set(cb_spill), dict(cb_col)
    colour: dict = {}
    spilled: set = set()
    expanded = [0]
    t0 = time.perf_counter()

    def rec(i: int, cost: float):
        if cost >= best["cost"] - 1e-12:
            return
        if i == len(order):
            best["cost"], best["spill"], best["col"] = cost, set(spilled), dict(colour)
            return
        expanded[0] += 1
        if expanded[0] > node_budget:
            return
        v = order[i]
        used = {colour[u] for u in nbrs[v] if u in colour}
        cmax = k if i > 0 else 1                       # symmetry breaking on the first node
        for c in range(cmax):
            if c not in used:
                colour[v] = c
                rec(i + 1, cost)
                del colour[v]
        spilled.add(v)
        rec(i + 1, cost + w[v])
        spilled.discard(v)

    rec(0, 0.0)
    return best["spill"], best["col"], {"exact": expanded[0] <= node_budget, "expanded": expanded[0],
                                        "time_s": time.perf_counter() - t0}


# ---------------------------------------------------------------- Chaitin-Briggs
def chaitin_briggs(inst: Instance, k: int) -> tuple[set, dict, dict]:
    """Simplify (remove degree < k nodes), pick spill candidates by w/degree when stuck,
    then select colours optimistically (Briggs et al. 1994): a candidate is only spilled
    if no colour is free when it is popped."""
    t0 = time.perf_counter()
    G = inst.graph.copy(); w = inst.weights
    stack = []
    potential = set()
    while G.number_of_nodes():
        low = [v for v in G if G.degree(v) < k]
        if low:
            v = max(low, key=lambda v: (G.degree(v), str(v)))
        else:
            v = min(G.nodes, key=lambda v: (w[v] / max(G.degree(v), 1), str(v)))
            potential.add(v)
        stack.append(v); G.remove_node(v)
    G = inst.graph
    colour: dict = {}; spill: set = set()
    while stack:
        v = stack.pop()
        used = {colour[u] for u in G[v] if u in colour}
        free = [c for c in range(k) if c not in used]
        if free:
            colour[v] = free[0]
        else:
            spill.add(v)
    return spill, colour, {"potential_spills": len(potential), "time_s": time.perf_counter() - t0}


# ---------------------------------------------------------------- DSATUR + greedy spill
def dsatur_spill(inst: Instance, k: int) -> tuple[set, dict, dict]:
    """DSATUR order (Brelaz 1979) with k colours; a node with no free colour is spilled
    (the simplest spill rule; cheaper-neighbour spilling would need recolouring)."""
    t0 = time.perf_counter()
    G = inst.graph
    colour: dict = {}; spill: set = set()
    remaining = set(G.nodes)
    while remaining:
        def sat(v):
            return len({colour[u] for u in G[v] if u in colour})
        v = max(remaining, key=lambda v: (sat(v), G.degree(v), str(v)))
        used = {colour[u] for u in G[v] if u in colour}
        free = [c for c in range(k) if c not in used]
        if free:
            colour[v] = free[0]
        else:
            spill.add(v)
        remaining.discard(v)
    return spill, colour, {"time_s": time.perf_counter() - t0}


def chromatic_number(inst: Instance, kmax: int = 12) -> int:
    for k in range(1, kmax + 1):
        s, _, info = exact_spill(inst, k)
        if not s and info["exact"]:
            return k
    return kmax + 1


# ---------------------------------------------------------------- repair
def repair(inst: Instance, spill: set, colour: dict, k: int) -> tuple[set, dict, int]:
    """Make (spill, colour) valid: uncoloured/invalid nodes are spilled, each conflicting edge
    spills its cheaper endpoint, then spilled nodes are re-inserted (heaviest first) wherever a
    colour is free. Returns the number of changes made."""
    G = inst.graph; w = inst.weights
    spill = set(spill); colour = {v: c for v, c in colour.items() if v not in spill and 0 <= c < k}
    changes = 0
    for v in G:
        if v not in spill and v not in colour:
            spill.add(v); changes += 1
    for u, v in G.edges:
        if u in colour and v in colour and colour[u] == colour[v]:
            loser = u if w[u] <= w[v] else v
            spill.add(loser); del colour[loser]; changes += 1
    for v in sorted(spill, key=lambda v: -w[v]):
        used = {colour[u] for u in G[v] if u in colour}
        free = [c for c in range(k) if c not in used]
        if free:
            colour[v] = free[0]; spill.discard(v); changes += 1
    return spill, colour, changes


# ---------------------------------------------------------------- qudit-inspired mean-field annealing
def meanfield_anneal(inst: Instance, k: int, steps: int = 300, beta0: float = 0.05, beta1: float = 8.0,
                     seed: int = 0, restarts: int = 8) -> tuple[set, dict, dict]:
    """Each variable is a (k+1)-level 'qudit' in a product state p_v (a probability vector over
    k colours + spill). The one-hot constraint is built into the simplex, so no penalty is needed:
        E(p) = sum_v w_v p_v[s] + B * sum_{(u,v) in E} sum_c p_u[c] p_v[c]
    Mean-field annealing: p_v <- softmax(-beta * dE/dp_v) with beta ramped from beta0 to beta1
    (Peterson & Anderson 1987 style; the classical algorithm behind 'qudit-inspired' colouring).
    Decoded by argmax and repaired. Cost O(steps * (n + m) * (k+1))."""
    t0 = time.perf_counter()
    G = inst.graph; w = inst.weights
    nodes = list(G.nodes); idx = {v: i for i, v in enumerate(nodes)}
    n = len(nodes); K = k + 1
    wv = np.array([w[v] for v in nodes])
    B = wv.max() + 1.0
    A = nx.to_numpy_array(G, nodelist=nodes)
    rng = np.random.default_rng(seed)
    best = None
    for r in range(restarts):
        p = rng.dirichlet(np.ones(K), size=n)
        for t in range(steps):
            beta = beta0 * (beta1 / beta0) ** (t / max(steps - 1, 1))
            grad = np.zeros((n, K))
            grad[:, :k] = B * (A @ p[:, :k])           # conflict gradient per colour
            grad[:, k] = wv                            # spill cost
            logits = -beta * grad
            logits -= logits.max(axis=1, keepdims=True)
            p = np.exp(logits); p /= p.sum(axis=1, keepdims=True)
        choice = p.argmax(axis=1)
        spill = {nodes[i] for i in range(n) if choice[i] == k}
        colour = {nodes[i]: int(choice[i]) for i in range(n) if choice[i] < k}
        raw_valid = is_valid(inst, spill, colour, k)
        spill, colour, _ = repair(inst, spill, colour, k)
        c = spill_cost(inst, spill)
        if best is None or c < best[0]:
            best = (c, spill, colour, raw_valid)
    return best[1], best[2], {"time_s": time.perf_counter() - t0, "raw_valid": best[3], "restarts": restarts}
