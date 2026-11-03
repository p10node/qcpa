"""Exhaustive audits of a factoring QUBO (<= 24 variables): ground states, first excited energy, 1-flip local minima and
the exact basin of the ground states under steepest-descent local search.

State index s <-> bitstring x with x_i = bit i of s. Energies of all 2^n states come from a split hi/lo matrix product
(exact in float64 for integer coefficients below 2^53).
"""
from __future__ import annotations
import numpy as np


def all_energies(Q: np.ndarray, offset: float = 0.0, k_lo: int | None = None) -> np.ndarray:
    Q = np.asarray(Q, float)
    n = Q.shape[0]
    if n == 0:
        return np.array([offset])
    U = np.triu(Q + Q.T, 1) if not np.allclose(Q, np.triu(Q)) else np.triu(Q, 1)
    d = np.diag(Q).copy()
    k = n // 2 if k_lo is None else k_lo
    lo_idx = np.arange(1 << k); hi_idx = np.arange(1 << (n - k))
    L = ((lo_idx[:, None] >> np.arange(k)) & 1).astype(float)           # (2^k, k)
    H = ((hi_idx[:, None] >> np.arange(n - k)) & 1).astype(float)       # (2^(n-k), n-k)
    Ulo, Uhi, C = U[:k, :k], U[k:, k:], U[:k, k:]
    e_lo = L @ d[:k] + np.einsum("si,ij,sj->s", L, Ulo, L)
    e_hi = H @ d[k:] + np.einsum("si,ij,sj->s", H, Uhi, H)
    cross = (H @ C.T) @ L.T                                              # (2^(n-k), 2^k)
    E = e_hi[:, None] + e_lo[None, :] + cross + offset
    return E.reshape(-1)


def flip_deltas(E: np.ndarray, n: int):
    """Yield (i, E[s ^ 2^i] - E[s]) for every variable i (contiguous reshapes, no fancy indexing)."""
    for i in range(n):
        A = E.reshape(-1, 2, 1 << i)
        yield i, (A[:, ::-1, :] - A).reshape(-1)


def audit(enc, max_vars: int = 24, basin: bool = True, proxy: bool = True) -> dict:
    """Ground-state set, gap, spurious 1-flip local minima and exact steepest-descent basins."""
    n = enc.n_vars
    if n > max_vars:
        return {"exhaustive": False, "n_vars": n}
    E = all_energies(enc.qubo.Q, enc.qubo.offset)
    idx = np.arange(1 << n)
    succ = _success_mask(enc, idx, n)
    e0 = float(E.min())
    gs = np.flatnonzero(np.isclose(E, e0))
    pos = E[E > e0 + 1e-9]
    out = {"exhaustive": True, "n_vars": n, "e_ground": e0, "n_ground": int(len(gs)),
           "ground_all_factor": bool(np.all(succ[gs])), "n_factor_states": int(succ.sum()),
           "planted_is_ground": bool(np.isclose(enc.qubo.energy(enc.planted()), e0)),
           "e_first_excited": float(pos.min()) if pos.size else None}
    out["gap"] = (out["e_first_excited"] - e0) if pos.size else None
    out["gap_over_max_coef"] = out["gap"] / enc.info["qubo_max"] if out["gap"] and enc.info["qubo_max"] else None
    best = np.zeros(len(E)); arg = np.full(len(E), -1, np.int16)
    for i, de in flip_deltas(E, n):
        better = de < best - 1e-9
        best = np.where(better, de, best); arg = np.where(better, i, arg)
    is_min = arg < 0
    spurious = is_min & ~np.isclose(E, e0)
    out.update({"n_local_minima": int(is_min.sum()), "n_spurious_minima": int(spurious.sum()),
                "frac_spurious_minima": float(spurious.mean()),
                "spurious_decode_factor": int((spurious & succ).sum()),
                "min_spurious_energy": float(E[spurious].min()) if spurious.any() else None})
    if basin:
        nxt = np.where(arg >= 0, idx ^ (1 << np.maximum(arg, 0).astype(np.int64)), idx)
        for _ in range(64):
            nn = nxt[nxt]
            if np.array_equal(nn, nxt):
                break
            nxt = nn
        end_ground = np.isclose(E[nxt], e0)
        out["basin_ground"] = float(end_ground.mean())          # exact P(success) of steepest descent per restart
        out["basin_factor"] = float(succ[nxt].mean())           # endpoint decodes to the factors
        out["uniform_factor"] = float(succ.mean())              # P(decoded factors) of a uniform bitstring
    if proxy and n >= 4:
        out["proxy"] = proxy_audit(enc, E)
    return out


def decode_index(enc, idx: np.ndarray):
    """Decoded (p, q) for state indices (bit i of the index = QUBO variable i)."""
    S = enc.system; pos = {v: i for i, v in enumerate(enc.var_ids)}
    def val(vs):
        out = np.zeros(len(idx), dtype=np.int64)
        for i, v in enumerate(vs):
            c0, s, y = S.resolve(v)
            b = np.full(len(idx), c0, dtype=np.int64)
            if s:
                b = b + s * ((idx >> pos[y]) & 1)
            out += b << i
        return out
    return val(S.P), val(S.Q)


def _success_mask(enc, idx: np.ndarray, n: int) -> np.ndarray:
    p, q = decode_index(enc, idx)
    return p * q == enc.sp.N


def factor_distance(sp, p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Hamming distance of the decoded (p, q) bits to the nearest factor assignment ((p*, q*) or swapped)."""
    p = np.asarray(p, np.int64); q = np.asarray(q, np.int64)
    d1 = np.bitwise_count(p ^ sp.p) + np.bitwise_count(q ^ sp.q)
    d2 = np.bitwise_count(p ^ sp.q) + np.bitwise_count(q ^ sp.p)
    return np.minimum(d1, d2).astype(np.int64)


def proxy_audit(enc, E: np.ndarray, seed: int = 0, n_sub: int = 200_000) -> dict:
    """Does lower QUBO energy mean 'closer to the factors'? Spearman(energy, Hamming distance of decoded p, q bits to
    the factors) over all states and over the lowest-energy 1 % of states; distance profile of first-excited states."""
    from scipy.stats import spearmanr
    n = enc.n_vars
    idx = np.arange(1 << n)
    p, q = decode_index(enc, idx)
    dist = factor_distance(enc.sp, p, q)
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(idx), size=min(n_sub, len(idx)), replace=False)
    rho_all = float(spearmanr(E[sub], dist[sub]).statistic) if len(sub) > 2 else None
    thr = np.quantile(E, 0.01)
    low = np.flatnonzero(E <= thr)
    rho_low = float(spearmanr(E[low], dist[low]).statistic) if len(low) > 2 and np.ptp(E[low]) > 0 and np.ptp(dist[low]) > 0 else None
    e0 = E.min(); pos = E[E > e0]
    e1 = pos.min() if pos.size else None
    first = np.flatnonzero(np.isclose(E, e1)) if e1 is not None else np.array([], int)
    live_pq = sum(k in "pq" for k in enc.kinds)
    return {"spearman_energy_distance_all": rho_all, "spearman_energy_distance_low1pct": rho_low,
            "n_first_excited": int(len(first)),
            "first_excited_mean_distance": float(dist[first].mean()) if len(first) else None,
            "first_excited_frac_decode_factor": float((dist[first] == 0).mean()) if len(first) else None,
            "uniform_mean_distance": float(dist.mean()), "live_pq_bits": int(live_pq)}


def direct_landscape(sp, max_free: int = 22) -> dict:
    """The higher-order objective (N - p q)^2 over the free p, q bits only (LSB = MSB = 1): ground states and 1-flip
    local minima of the quartic landscape (no aux, no carries)."""
    fp, fq = sp.bp - 2, sp.bq - 2
    F = fp + fq
    if F > max_free or F < 0:
        return {"exhaustive": False, "free": F}
    idx = np.arange(1 << F)
    p = 1 + (1 << (sp.bp - 1)) + sum(((idx >> i) & 1) << (i + 1) for i in range(fp)) if fp else np.full(len(idx), 1 + (1 << (sp.bp - 1)))
    q = 1 + (1 << (sp.bq - 1)) + sum(((idx >> (fp + k)) & 1) << (k + 1) for k in range(fq)) if fq else np.full(len(idx), 1 + (1 << (sp.bq - 1)))
    if sp.bp == 2:
        p = np.full(len(idx), 3)
    if sp.bq == 2:
        q = np.full(len(idx), 3)
    E = (float(sp.N) - p.astype(float) * q.astype(float)) ** 2
    best = np.zeros(len(E)); arg = np.full(len(E), -1, np.int16)
    for i, de in flip_deltas(E, F):
        better = de < best - 1e-9
        best = np.where(better, de, best); arg = np.where(better, i, arg)
    is_min = arg < 0
    gs = E == 0
    nxt = np.where(arg >= 0, idx ^ (1 << np.maximum(arg, 0).astype(np.int64)), idx)
    for _ in range(64):
        nn = nxt[nxt]
        if np.array_equal(nn, nxt):
            break
        nxt = nn
    return {"exhaustive": True, "free": F, "n_ground": int(gs.sum()), "n_local_minima": int(is_min.sum()),
            "n_spurious_minima": int((is_min & ~gs).sum()), "basin_ground": float(gs[nxt].mean()),
            "uniform_ground": float(gs.mean())}
