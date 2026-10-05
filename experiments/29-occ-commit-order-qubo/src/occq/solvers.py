"""Commit-order policies and the 2PL comparator."""
from __future__ import annotations
import time
import numpy as np
import networkx as nx
from .model import Batch, aborts, order_from_kept, feedback_vertex_set_exact


def fifo(batch: Batch) -> list[int]:
    return list(range(batch.n))


def writers_last(batch: Batch) -> list[int]:
    """Cheap heuristic: transactions with fewer writes commit first (they invalidate fewer readers)."""
    return sorted(range(batch.n), key=lambda i: (len(batch.writes[i]), i))


def greedy_fvs(batch: Batch) -> list[int]:
    """Classic FVS heuristic: repeatedly delete the vertex with the largest in*out degree until acyclic;
    commit the survivors in reverse topological order, deleted ones last."""
    G = batch.graph().copy()
    removed = []
    while not nx.is_directed_acyclic_graph(G):
        v = max(G.nodes, key=lambda v: (G.in_degree(v) * G.out_degree(v), G.in_degree(v) + G.out_degree(v), -v))
        G.remove_node(v); removed.append(v)
    return order_from_kept(batch.graph(), set(G.nodes))


def exact(batch: Batch) -> tuple[list[int], dict]:
    t0 = time.perf_counter()
    kept, info = feedback_vertex_set_exact(batch.graph())
    return order_from_kept(batch.graph(), kept), {"time_s": time.perf_counter() - t0, **info}


def rounds_until_all_commit(batch: Batch, policy, max_rounds: int = 50) -> dict:
    """Iterative OCC: aborted transactions form the next batch (same read/write sets) and are re-ordered by the
    same policy. Returns rounds, total executions (work), and per-round aborts."""
    remaining = list(range(batch.n)); per_round = []; execs = 0
    for r in range(max_rounds):
        if not remaining:
            break
        sub = Batch(batch.name, [batch.reads[i] for i in remaining], [batch.writes[i] for i in remaining], batch.K, batch.theta)
        order = policy(sub); execs += len(remaining)
        n_ab, ab = aborts(sub, order)
        per_round.append(n_ab)
        remaining = [remaining[i] for i in ab]
    return {"rounds": len(per_round), "executions": execs, "aborts_per_round": per_round, "all_committed": not remaining}


def two_phase_locking(batch: Batch, rng: np.random.Generator, max_ticks: int = 20_000) -> dict:
    """Strict 2PL with wait-die deadlock prevention (Rosenkrantz, Stearns & Lewis 1978): each transaction requests
    its items one per tick in a random access order (shared read locks, exclusive write locks, upgrade on write) and
    holds them until commit. On conflict, an older transaction waits; a younger one dies (aborts, releases its locks,
    restarts after a random backoff of 1-3 ticks with its ORIGINAL timestamp, so it eventually becomes the oldest).
    Deadlock-free by construction. Returns aborts (dies), total wait ticks, makespan ticks."""
    n = batch.n
    access = []
    for i in range(n):
        items = list(batch.reads[i]); rng.shuffle(items)
        access.append([(x, x in batch.writes[i]) for x in items])
    ts = list(range(n))                                   # timestamp = arrival order (smaller = older)
    step = [0] * n; done = [False] * n; held: dict[int, dict[int, str]] = {}
    sleeping = [0] * n
    waits = 0; dies = 0; t = 0
    while not all(done) and t < max_ticks:
        t += 1
        for i in range(n):
            if done[i]:
                continue
            if sleeping[i] > 0:
                sleeping[i] -= 1; continue
            if step[i] == len(access[i]):
                for x in list(held):
                    held[x].pop(i, None)
                done[i] = True; continue
            x, is_write = access[i][step[i]]
            holders = held.setdefault(x, {})
            conflict = [h for h, m in holders.items() if h != i and (is_write or m == "X")]
            if conflict:
                if all(ts[i] < ts[h] for h in conflict):     # older than every holder: wait
                    waits += 1
                else:                                         # younger than some holder: die and restart
                    dies += 1
                    for y in list(held):
                        held[y].pop(i, None)
                    step[i] = 0; sleeping[i] = int(rng.integers(1, 4))
                continue
            holders[i] = "X" if (is_write or holders.get(i) == "X") else "S"
            step[i] += 1
    return {"aborts": dies, "waits": waits, "makespan": t, "restarts": dies, "completed": all(done)}
