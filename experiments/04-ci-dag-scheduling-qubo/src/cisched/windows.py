"""Start-time windows for the time-indexed encodings (Venturelli et al., arXiv:1506.08479 §III.B):
job j on machine m may start at t in [ES_j, T - d_{j,m} - tail_j], with ES_j the longest path of
minimum durations into j and tail_j the longest path of minimum durations after j."""
from __future__ import annotations
from .instances import Instance


def windows(inst_s: Instance, T: int) -> dict[tuple[int, int], list[int]]:
    es, tail = {}, {}
    topo = inst_s.topo()
    for j in topo:
        es[j] = max((es[p] + inst_s.min_dur(p) for p in inst_s.preds(j)), default=0.0)
    for j in reversed(topo):
        tail[j] = max((tail[s] + inst_s.min_dur(s) for s in inst_s.succs(j)), default=0.0)
    W = {}
    for j in range(inst_s.J):
        for m in inst_s.compatible(j):
            d = inst_s.mdur(j, m)
            W[(j, m)] = [t for t in range(int(es[j]), int(T - d - tail[j]) + 1)]
    return W


def n_vars(inst_s: Instance, T: int) -> tuple[int, int]:
    """(pruned variable count, unpruned J*M*T count)."""
    W = windows(inst_s, T)
    return sum(len(v) for v in W.values()), inst_s.J * inst_s.M * T
