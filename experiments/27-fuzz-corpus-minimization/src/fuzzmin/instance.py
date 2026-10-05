"""Corpus-minimisation instance = weighted set cover: seeds (sets) cover edges (elements); minimise the number
of seeds (afl-cmin's objective) or their total size in bytes, subject to covering every edge the full corpus covers.
Includes the standard set-cover reductions (essential seeds, dominated edges, dominated seeds) that OptiMin
(Herrera et al., ISSTA 2021) also applies before its MaxSAT call."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Instance:
    name: str
    A: np.ndarray                       # (E, N) bool: edge e covered by seed i
    w: np.ndarray                       # (N,) seed sizes in bytes
    seed_ids: np.ndarray = None         # original indices (after reduction)
    edge_ids: np.ndarray = None
    forced: list[int] = field(default_factory=list)   # original seed indices forced into every cover

    @property
    def N(self) -> int:
        return self.A.shape[1]

    @property
    def E(self) -> int:
        return self.A.shape[0]

    def covers(self, x) -> bool:
        x = np.asarray(x, bool)
        return bool(np.all(self.A[:, x].any(axis=1))) if self.E else True

    def count(self, x) -> int:
        return int(np.sum(np.asarray(x, bool)))

    def size(self, x) -> float:
        return float(self.w[np.asarray(x, bool)].sum())

    def stats(self) -> dict:
        m = self.A.sum(axis=1)
        return {"N": self.N, "E": self.E, "density": float(self.A.mean()) if self.A.size else 0.0,
                "min_coverers": int(m.min()) if self.E else 0, "median_coverers": float(np.median(m)) if self.E else 0,
                "max_coverers": int(m.max()) if self.E else 0, "n_forced": len(self.forced),
                "slack_bits": int(sum(int(np.ceil(np.log2(k))) for k in m if k > 1)) if self.E else 0}


def from_coverage(name: str, covs: list[frozenset], sizes) -> Instance:
    edges = sorted(set().union(*covs), key=repr)
    eidx = {e: i for i, e in enumerate(edges)}
    A = np.zeros((len(edges), len(covs)), dtype=bool)
    for i, c in enumerate(covs):
        for e in c:
            A[eidx[e], i] = True
    return Instance(name, A, np.maximum(np.asarray(sizes, float), 1.0), np.arange(len(covs)), np.arange(len(edges)), [])   # an empty file still costs one file


def reduce_instance(inst: Instance, weighted: bool = False) -> Instance:
    """Fixpoint of: (0) collapse identical coverage sets to one representative; (1) an edge with a single coverer forces that seed; drop the edges it covers;
    (2) edge dominance: cov(e1) ⊆ cov(e2) ⇒ drop e2; (3) seed dominance: edges(a) ⊆ edges(b) and w_a ≥ w_b
    (unweighted: always) ⇒ drop a. Every optimal cover of the reduced instance plus the forced seeds is an
    optimal cover of the original (standard set-cover preprocessing; ties broken towards keeping lower index)."""
    A = inst.A.copy(); w = inst.w.copy()
    seeds = np.arange(inst.N); edges = np.arange(inst.E)
    forced = list(inst.forced)
    # (0) identical coverage sets: keep one representative per distinct column (the lightest one when weighted,
    #     else the first); this is what makes the O(N^2) dominance step below affordable at 10^5-10^6 inputs,
    #     since a fuzzing queue has far fewer distinct edge sets than inputs.
    if A.shape[1] > 1:
        keys = {}
        for i in range(A.shape[1]):
            key = np.packbits(A[:, i]).tobytes()
            j = keys.get(key)
            if j is None or (weighted and w[i] < w[j]):
                keys[key] = i
        rep = np.array(sorted(keys.values()))
        A = A[:, rep]; w = w[rep]; seeds = seeds[rep]
    changed = True
    while changed and A.size:
        changed = False
        useless = ~A.any(axis=0)                            # seeds covering no remaining edge
        if useless.any():
            A = A[:, ~useless]; w = w[~useless]; seeds = seeds[~useless]
        m = A.sum(axis=1)
        # (1) essential seeds
        ess = np.flatnonzero(m == 1)
        if len(ess):
            fseeds = sorted(set(int(np.flatnonzero(A[e])[0]) for e in ess))
            covered = A[:, fseeds].any(axis=1)
            forced += [int(seeds[i]) for i in fseeds]
            keep_e = ~covered
            keep_s = np.ones(A.shape[1], bool); keep_s[fseeds] = False
            A = A[keep_e][:, keep_s]; w = w[keep_s]; seeds = seeds[keep_s]; edges = edges[keep_e]
            changed = True
            continue
        # (2) edge dominance (cov(e1) subset of cov(e2) -> drop e2); among identical rows keep the first
        Ai = A.astype(np.int32)
        inter = Ai @ Ai.T                                   # |cov(e1) ∩ cov(e2)|
        sub = inter == m[:, None]                           # e1 ⊆ e2
        np.fill_diagonal(sub, False)
        drop = np.zeros(A.shape[0], bool)
        for e2 in range(A.shape[0]):
            dominators = np.flatnonzero(sub[:, e2])
            if len(dominators) == 0:
                continue
            # drop e2 unless every dominator is an identical row with a higher index (keep the first of a tie group)
            if any((m[e1] < m[e2]) or (e1 < e2) for e1 in dominators):
                drop[e2] = True
        if drop.any():
            A = A[~drop]; edges = edges[~drop]; changed = True
            continue
        # (3) seed dominance
        k = A.sum(axis=0)
        inter_s = Ai.T @ Ai                                 # |edges(a) ∩ edges(b)|
        subs = inter_s == k[:, None]                        # a ⊆ b
        np.fill_diagonal(subs, False)
        drop_s = np.zeros(A.shape[1], bool)
        for a in range(A.shape[1]):
            for b in np.flatnonzero(subs[a]):
                if drop_s[b]:
                    continue
                if weighted and w[a] < w[b]:
                    continue
                if k[a] < k[b] or (not weighted and a > b) or (weighted and (w[a] > w[b] or a > b)):
                    drop_s[a] = True; break
        if drop_s.any():
            A = A[:, ~drop_s]; w = w[~drop_s]; seeds = seeds[~drop_s]; changed = True
            # edges left with zero coverers cannot happen: a dropped seed's edges are covered by its dominator
    if A.shape[0] == 0:                                     # nothing left to cover: no free seed is needed
        A = np.zeros((0, 0), bool); w = w[:0]; seeds = seeds[:0]
    return Instance(inst.name, A, w, seeds, edges, forced)


def lift(reduced: Instance, x_reduced, N_orig: int) -> np.ndarray:
    """Reduced-instance selection + forced seeds -> selection over the original seeds."""
    x = np.zeros(N_orig, bool)
    x[reduced.forced] = True
    x[reduced.seed_ids[np.asarray(x_reduced, bool)]] = True
    return x
