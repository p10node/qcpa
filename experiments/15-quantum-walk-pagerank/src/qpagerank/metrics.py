"""Ranking-comparison metrics."""
from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, spearmanr


def topk(x: np.ndarray, k: int) -> list[int]:
    k = min(k, x.size)
    return list(np.argsort(-x, kind="stable")[:k])


def topk_overlap(a: np.ndarray, b: np.ndarray, k: int = 10) -> float:
    k = min(k, a.size)
    return len(set(topk(a, k)) & set(topk(b, k))) / k


def tie_groups(x: np.ndarray, tol: float) -> list[np.ndarray]:
    """Indices grouped into maximal runs of values within `tol` of their predecessor."""
    order = np.argsort(x, kind="stable")
    xs = x[order]
    cuts = np.flatnonzero(np.diff(xs) > tol) + 1
    return [g for g in np.split(order, cuts) if g.size > 1]


def n_pairs(sizes) -> int:
    return int(sum(s * (s - 1) // 2 for s in sizes))


def ties_resolved(classical: np.ndarray, quantum: np.ndarray, rel: float = 1e-10) -> dict:
    """How many classically tied pairs does the quantum ranking separate?

    Two scores count as tied when they differ by less than `rel` times the mean score
    (= rel/N in absolute terms).  Both rankings are converged far below that: the power
    iteration stops at L1 error 1e-14 and exact ties (graph automorphisms, or the exact
    degree-proportionality of alpha = 1 PageRank on an undirected graph) come out equal
    to machine precision.
    """
    tol_c = rel * float(np.mean(classical))
    tol_q = rel * float(np.mean(quantum))
    groups = tie_groups(classical, tol_c)
    tied = n_pairs(g.size for g in groups)
    still = 0
    for g in groups:
        sub = quantum[g]
        still += n_pairs(h.size for h in tie_groups(sub, tol_q))
    return {"tied_pairs_classical": tied, "ties_resolved_quantum": tied - still,
            "tie_groups_classical": len(groups), "tie_rel_tol": rel}


def gini(x: np.ndarray) -> float:
    xs = np.sort(np.asarray(x, dtype=float))
    n = xs.size
    tot = xs.sum()
    if tot <= 0:
        return 0.0
    return float((2.0 * np.arange(1, n + 1) @ xs) / (n * tot) - (n + 1) / n)


def concentration(x: np.ndarray) -> dict:
    """How top-heavy a rank distribution is."""
    xs = np.sort(np.asarray(x, dtype=float))[::-1]
    n = xs.size
    k = max(1, int(round(0.1 * n)))
    p = np.maximum(xs, 1e-300)
    ent = float(-(p * np.log(p)).sum() / np.log(n)) if n > 1 else 1.0
    return {"top10pct_mass": float(xs[:k].sum()), "gini": gini(xs), "entropy_ratio": ent}


def corr(fn, a: np.ndarray, b: np.ndarray, rel: float = 1e-12):
    """Rank correlation, or None when it is undefined (a constant input = every node tied).

    "Constant" is relative: a spread below `rel` times the mean is rounding noise, not a
    ranking (this is what a vertex-transitive graph produces on both sides).
    """
    for v in (a, b):
        if np.ptp(v) <= rel * abs(float(np.mean(v))):
            return None
    v = fn(a, b).statistic
    return None if np.isnan(v) else float(v)


def compare(classical: np.ndarray, quantum: np.ndarray, k: int = 10) -> dict:
    rho = corr(spearmanr, classical, quantum)
    tau = corr(kendalltau, classical, quantum)
    ic, iq = int(np.argmax(classical)), int(np.argmax(quantum))
    out = {"spearman": rho, "kendall": tau,
           f"top{k}_overlap": topk_overlap(classical, quantum, k),
           "top1_share_classical": float(classical[ic]),
           "top1_share_quantum": float(quantum[iq]),
           "top1_node_classical": ic, "top1_node_quantum": iq,
           "hub_suppression": float(quantum[iq] / classical[ic]),
           "hub_suppression_same_node": float(quantum[ic] / classical[ic])}
    for tag, v in (("classical", classical), ("quantum", quantum)):
        for kk, vv in concentration(v).items():
            out[f"{kk}_{tag}"] = vv
    out.update(ties_resolved(classical, quantum))
    return out


def convergence(checkpoints: dict[int, np.ndarray], final: np.ndarray) -> dict:
    ts = sorted(checkpoints)
    return {"T": ts,
            "l1_to_final": [float(np.abs(checkpoints[t] - final).sum()) for t in ts],
            "kendall_to_final": [corr(kendalltau, checkpoints[t], final) for t in ts]}


def loglog_slope(n: list[float], t: list[float]) -> dict:
    n = np.asarray(n, dtype=float)
    t = np.asarray(t, dtype=float)
    ok = (n > 0) & (t > 0)
    if ok.sum() < 2:
        return {"exponent": None, "r2": None, "points": int(ok.sum())}
    x, y = np.log(n[ok]), np.log(t[ok])
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    ss = float(((y - y.mean()) ** 2).sum())
    return {"exponent": float(slope), "intercept": float(intercept),
            "r2": float(1 - (resid ** 2).sum() / ss) if ss > 0 else None,
            "points": int(ok.sum())}
