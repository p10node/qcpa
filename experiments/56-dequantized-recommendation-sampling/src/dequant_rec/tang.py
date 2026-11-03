"""Tang's dequantised recommendation algorithm (arXiv:1807.04271) on top of SQ access, plus the equal-budget
uniform-sampling control.

Three stages, each with its logical cost in SQ operations recorded separately from wall-clock:

1. ModFKV (Frieze–Kannan–Vempala as modified by Tang).  Sample r rows i_t ~ ‖A_i‖²/‖A‖_F², rescale them to
   S_t = A_{i_t} ‖A‖_F / (√r ‖A_{i_t}‖) (every S_t then has norm ‖A‖_F/√r).  Sample c columns: t uniform in [r],
   then j ~ S_tj²/‖S_t‖² — which is exactly j ~ ‖S_{:,j}‖²/‖S‖_F².  Rescale W_{:,l} = S_{:,j_l} ‖S‖_F/(√c ‖S_{:,j_l}‖).
   Take the top-k left singular pairs (u_i, σ_i) of the r × c matrix W and return V̂ = Sᵀ U Σ⁻¹ implicitly as the
   r × k coefficient matrix U Σ⁻¹ over the sampled rows: v̂_j costs r entry queries.
   Cost: r row samples, c entry samples, r + 1 norm queries, r·c entry queries, an r × c SVD.

2. Inner products λ_i = ⟨a_u, v̂^(i)⟩ for a user row a_u (SQ access) and v̂^(i) (query access, r queries per entry):
   draw j ~ a_uj²/‖a_u‖², Z = ‖a_u‖² v̂_j / a_uj is unbiased for ⟨a_u, v̂⟩ with variance ≤ ‖a_u‖²‖v̂‖²; median of
   n_groups means of n_ip/n_groups samples gives additive error ε‖a_u‖‖v̂‖ w.p. 1 − δ with
   n_ip = O(ε⁻² log 1/δ).  Cost: n_ip entry samples, n_ip·r queries.

3. Sampling a recommendation ∝ ŵ_j², ŵ = V̂ λ̂ = Sᵀ z, z = U Σ⁻¹ λ̂ — what the quantum algorithm outputs.
   Rejection sampling over the r' distinct sampled rows: propose t ∝ z_t²‖S_t‖², j ~ S_tj²/‖S_t‖² (an SQ sample in
   row i_t), accept with probability ŵ_j² / (r' Σ_t z_t² S_tj²) ≤ 1 (Cauchy–Schwarz).  The acceptance rate is
   ‖Sᵀz‖² / (r' Σ_t z_t²‖S_t‖²); each trial costs 1 entry sample and r' queries.

Implementation cache: the r sampled rows are copied once into a dense n × r array, so an "r-query" lookup of v̂_j is a
contiguous row read.  This is O(r·n) memory — fine for n ≤ 2 000, and a sublinear-in-n implementation would replace
it by per-entry SQ queries; the logical query counts reported are those of the algorithm, not of the cache.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.linalg import svds

from .sq import SQMatrix


@dataclass
class SubspaceModel:
    kind: str                 # "l2" (Tang / ModFKV) or "uniform" (equal-budget control)
    rows: np.ndarray          # (r,) sampled row ids, with repetition
    scale: np.ndarray         # (r,) row rescaling
    ST: np.ndarray            # (n, r) cache of Sᵀ
    coef: np.ndarray          # (r, k): V̂ = Sᵀ coef
    sigma: np.ndarray         # (k,) singular values of W
    cols: np.ndarray          # (c,) sampled column ids
    cost: dict = field(default_factory=dict)
    time_s: float = 0.0
    # distinct-row view for the rejection sampler
    urows: np.ndarray | None = None
    ufirst: np.ndarray | None = None
    uinv: np.ndarray | None = None
    STu: np.ndarray | None = None

    @property
    def r(self) -> int:
        return int(self.rows.size)

    @property
    def k(self) -> int:
        return int(self.coef.shape[1])

    def vhat(self) -> np.ndarray:
        """Explicit V̂ (n × k).  Evaluation only — the algorithm never forms it."""
        return self.ST @ self.coef

    def vhat_rows(self, j) -> np.ndarray:
        """v̂_j for the requested items (len(j) × k); r logical queries per item."""
        return self.ST[np.asarray(j)] @ self.coef


def _topk_left(W: np.ndarray, k: int, seed: int):
    if min(W.shape) <= 600 or k >= min(W.shape) - 1:
        U, s, _ = np.linalg.svd(W, full_matrices=False)
        return U[:, :k], s[:k]
    v0 = np.random.default_rng(seed).standard_normal(min(W.shape))
    U, s, _ = svds(W, k=k, v0=v0, tol=1e-10)
    o = np.argsort(s)[::-1]
    return U[:, o], s[o]


def build_subspace(sq: SQMatrix, k: int, r: int, c: int, rng: np.random.Generator, kind: str = "l2") -> SubspaceModel:
    """ModFKV (kind="l2") or the same pipeline with uniform row/column sampling (kind="uniform")."""
    t0 = time.perf_counter()
    m, n = sq.shape
    cost = {"row_samples": 0, "entry_samples": 0, "norm_queries": 0, "entry_queries": 0}
    if kind == "l2":
        fro2 = sq.fro2
        rows = sq.sample_rows(r, rng)
        rn2 = sq.row_norm2(rows)
        scale = np.sqrt(fro2 / (r * rn2))
        cost.update(row_samples=r, norm_queries=r + 1)
    elif kind == "uniform":
        rows = rng.integers(0, m, size=r)
        scale = np.full(r, np.sqrt(m / r))
    else:
        raise ValueError(kind)
    ST = (sq.rows_dense(rows) * scale[:, None]).T.copy()      # n × r
    if kind == "l2":
        ts = rng.integers(0, r, size=c)
        cols, _ = sq.sample_in_rows(rows[ts], rng)
        Sc = ST[cols].T                                         # r × c  (r·c entry queries)
        cn2 = np.sum(Sc ** 2, axis=0)
        W = Sc * np.sqrt(fro2 / (c * cn2))[None, :]             # ‖S‖_F² = ‖A‖_F²
        cost["entry_samples"] = c
    else:
        cols = rng.integers(0, n, size=c)
        W = ST[cols].T * np.sqrt(n / c)
    cost["entry_queries"] = r * c
    U, s = _topk_left(W, k, int(rng.integers(2**31)))
    good = s > 1e-12 * max(float(s[0]), 1e-300)
    coef = np.where(good[None, :], U / np.where(good, s, 1.0)[None, :], 0.0)
    urows, ufirst, uinv = np.unique(rows, return_index=True, return_inverse=True)
    model = SubspaceModel(kind, rows, scale, ST, coef, s, cols, cost)
    model.urows, model.ufirst, model.uinv = urows, ufirst, uinv
    model.STu = ST[:, ufirst].copy()                            # n × r' (distinct rows)
    model.time_s = time.perf_counter() - t0
    return model


def estimate_coefficients(sq_u: SQMatrix, users: np.ndarray, model: SubspaceModel, n_ip: int, n_groups: int,
                          rng: np.random.Generator, kind: str = "l2", max_block: int = 4_000_000):
    """λ̂_u ≈ a_u V̂ for each user (rows of sq_u) by median-of-means sampling estimators.

    kind="l2": j ~ a_uj²/‖a_u‖², Z = ‖a_u‖² v̂_j / a_uj.  kind="uniform": j uniform over u's observed items,
    Z = nnz_u · a_uj · v̂_j.  Both are unbiased.  Returns (λ̂ (U × k), cost dict)."""
    users = np.asarray(users, dtype=np.int64)
    k = model.k
    lam = np.zeros((users.size, k))
    per = max(1, n_ip // n_groups)
    n_ip = per * n_groups
    nnz = sq_u.nnz_per_row[users]
    has = nnz > 0
    chunk = max(1, max_block // max(1, n_ip * model.r))
    idx = np.flatnonzero(has)
    rn2_all = sq_u.rows.leaf(users)
    for a in range(0, idx.size, chunk):
        sel = idx[a:a + chunk]
        rep = np.repeat(users[sel], n_ip)
        if kind == "l2":
            cols, vals = sq_u.sample_in_rows(rep, rng)
            w = np.repeat(rn2_all[sel], n_ip) / vals
        else:
            lo = sq_u.indptr[rep]
            pos = lo + np.floor(rng.random(rep.size) * sq_u.nnz_per_row[rep]).astype(np.int64)
            cols, vals = sq_u.indices[pos], sq_u.data[pos]
            w = np.repeat(nnz[sel], n_ip) * vals
        Z = w[:, None] * model.vhat_rows(cols)
        Z = Z.reshape(sel.size, n_groups, per, k).mean(axis=2)
        lam[sel] = np.median(Z, axis=1)
    sq_u.counts["norm_queries"] += int(users.size)
    cost = {"entry_samples": int(has.sum()) * n_ip, "entry_queries": int(has.sum()) * n_ip * model.r,
            "norm_queries": int(users.size)}
    return lam, cost


def sample_recommendations(sq: SQMatrix, sq_u: SQMatrix, u_local: int, model: SubspaceModel, lam_u: np.ndarray,
                           n_rec: int, rng: np.random.Generator, max_trials: int = 200_000, max_block: int = 4_000_000):
    """Rejection-sample up to n_rec unobserved items j with P(j) ∝ ŵ_j², ŵ = V̂ λ̂_u.

    Accepted items the user already observed are discarded (one query each).  Returns a dict with the accepted
    items in order, their ŵ values, the number of trials, accepted-but-observed discards and logical cost."""
    z = model.coef @ lam_u                                     # (r,)
    zu = np.bincount(model.uinv, weights=z, minlength=model.urows.size)   # merge repeated rows
    rn2 = sq.rows.leaf(model.urows) * model.scale[model.ufirst] ** 2      # ‖S'_t‖²
    prop = zu ** 2 * rn2
    tot = prop.sum()
    out = {"items": [], "values": [], "trials": 0, "discarded_observed": 0, "accepted": 0, "entry_samples": 0,
           "entry_queries": 0}
    if not np.isfinite(tot) or tot <= 0:
        return out
    nzr = np.flatnonzero(prop > 0)
    r_eff = int(nzr.size)
    prop = prop[nzr] / tot
    zz = zu[nzr]
    STz = model.STu[:, nzr]
    acc_est = 0.05
    bmax = max(64, max_block // max(1, r_eff))
    while len(out["items"]) < n_rec and out["trials"] < max_trials:
        need = n_rec - len(out["items"])
        B = int(min(bmax, max_trials - out["trials"], max(64, 1.5 * need / acc_est)))
        t = rng.choice(r_eff, size=B, p=prop)
        cols, _ = sq.sample_in_rows(model.urows[nzr[t]], rng)
        Sj = STz[cols]                                         # B × r'  (r' queries per trial)
        wj = Sj @ zz
        den = r_eff * ((Sj ** 2) @ (zz ** 2))
        acc = rng.random(B) * den < wj ** 2
        out["trials"] += B
        out["entry_samples"] += B
        out["entry_queries"] += B * r_eff
        na = int(acc.sum())
        out["accepted"] += na
        acc_est = max(1e-5, na / B)
        if na == 0:
            continue
        ja, wa = cols[acc], wj[acc]
        obs = sq_u.query(np.full(ja.size, u_local), ja) != 0
        out["entry_queries"] += int(ja.size)
        out["discarded_observed"] += int(obs.sum())
        for j, wv in zip(ja[~obs], wa[~obs]):
            if len(out["items"]) >= n_rec:
                break
            out["items"].append(int(j))
            out["values"].append(float(wv))
    return out


def top_from_samples(items, values, K: int = 10) -> np.ndarray:
    """Top-K distinct sampled items ranked by their estimated preference ŵ_j (−1 pads short lists)."""
    best = {}
    for j, v in zip(items, values):
        best[j] = v
    order = sorted(best, key=lambda j: -best[j])[:K]
    return np.array(order + [-1] * (K - len(order)), dtype=np.int64)
