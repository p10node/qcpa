"""Unit tests: SQ trees, the sampling estimators, the FKV/Tang error bounds on exact low-rank matrices, metrics."""
import numpy as np
import scipy.sparse as sp

from dequant_rec.baselines import exact_truncated_svd, randomized_svd
from dequant_rec.data import make_instance
from dequant_rec.metrics import (l2_sample_hit_rate, precision_recall_at_k, residual_fro2, sampled_topk_precision,
                                 topk_unobserved)
from dequant_rec.sq import L2Tree, SQMatrix
from dequant_rec.tang import build_subspace, estimate_coefficients, sample_recommendations


def _lowrank(m, n, k, rng, noise=0.0):
    A = rng.standard_normal((m, k)) @ np.diag(np.linspace(3, 1, k)) @ rng.standard_normal((k, n))
    return A + noise * rng.standard_normal((m, n))


# ---------------------------------------------------------------------------- SQ trees
def test_tree_marginals():
    rng = np.random.default_rng(1)
    w = rng.standard_normal(37)
    w[[3, 10, 11]] = 0.0
    t = L2Tree(w ** 2)
    assert np.isclose(t.total, np.sum(w ** 2))
    N = 200_000
    counts = np.bincount(t.sample(N, rng), minlength=37)
    p = w ** 2 / np.sum(w ** 2)
    assert counts[[3, 10, 11]].sum() == 0                         # zero-weight leaves never drawn
    assert np.all(np.abs(counts / N - p) <= 5 * np.sqrt(p * (1 - p) / N) + 1e-12)
    assert t.node_reads == 2 * t.depth * N                        # O(log n) reads per sample


def test_tree_prefix_range_and_update():
    rng = np.random.default_rng(2)
    w2 = rng.random(50)
    t = L2Tree(w2)
    idx = np.arange(51)
    assert np.allclose(t.prefix(idx), np.concatenate([[0], np.cumsum(w2)]))
    lo, hi = np.full(100_000, 7), np.full(100_000, 12)
    c = np.bincount(t.sample_range(lo, hi, rng), minlength=50)
    p = w2[7:12] / w2[7:12].sum()
    assert c[:7].sum() == 0 and c[12:].sum() == 0
    assert np.allclose(c[7:12] / 100_000, p, atol=0.01)
    t.update(20, 5.0)
    w2[20] = 5.0
    assert np.isclose(t.total, w2.sum()) and np.allclose(t.prefix(idx), np.concatenate([[0], np.cumsum(w2)]))


def test_sq_matrix_marginals_and_queries():
    rng = np.random.default_rng(3)
    D = rng.standard_normal((30, 20)) * (rng.random((30, 20)) < 0.4)
    D[5] = 0.0                                                    # an empty row
    sq = SQMatrix(sp.csr_matrix(D))
    assert np.isclose(sq.fro2, np.sum(D ** 2))
    assert np.allclose(sq.row_norm2(np.arange(30)), np.sum(D ** 2, axis=1))
    N = 100_000
    rows = sq.sample_rows(N, rng)
    p = np.sum(D ** 2, 1) / np.sum(D ** 2)
    assert np.all(np.abs(np.bincount(rows, minlength=30) / N - p) <= 5 * np.sqrt(p * (1 - p) / N) + 1e-12)
    cols, vals = sq.sample_in_rows(np.full(N, 7), rng)
    q = D[7] ** 2 / np.sum(D[7] ** 2)
    assert np.allclose(np.bincount(cols, minlength=20) / N, q, atol=0.01)
    assert np.allclose(vals, D[7, cols])
    I, J = np.meshgrid(np.arange(30), np.arange(20), indexing="ij")
    assert np.allclose(sq.query(I, J), D)                         # every entry, including zeros
    assert sq.cost()["queries"] == 600 and sq.cost()["row_samples"] == N


# ---------------------------------------------------------------------------- estimators
def test_inner_product_estimator_unbiased():
    rng = np.random.default_rng(4)
    D = rng.standard_normal((6, 25)) * (rng.random((6, 25)) < 0.6)
    sq_u = SQMatrix(sp.csr_matrix(D))
    A = _lowrank(80, 25, 3, rng, 0.1)
    model = build_subspace(SQMatrix(sp.csr_matrix(A)), 3, 40, 40, rng)
    V = model.vhat()
    exact = D @ V
    for u in range(6):                                            # exact expectation of the single-sample estimator
        x, nz = D[u], np.flatnonzero(D[u])
        p_l2 = x[nz] ** 2 / np.sum(x ** 2)
        E_l2 = np.sum(p_l2[:, None] * (np.sum(x ** 2) / x[nz])[:, None] * V[nz], axis=0)
        E_un = np.sum((1 / nz.size) * (nz.size * x[nz])[:, None] * V[nz], axis=0)
        assert np.allclose(E_l2, exact[u]) and np.allclose(E_un, exact[u])
    for kind in ("l2", "uniform"):                                # Monte-Carlo mean within 5 standard errors
        lam, cost = estimate_coefficients(sq_u, np.arange(6), model, 60_000, 1, np.random.default_rng(5), kind=kind)
        x2 = np.sum(D ** 2, 1)
        se = np.sqrt(x2 * np.sum(V ** 2) / 60_000)[:, None] if kind == "l2" else 0.05 * np.abs(exact).max()
        assert np.all(np.abs(lam - exact) <= 5 * se + 1e-9)
        assert cost["entry_queries"] == 6 * 60_000 * model.r


def test_rejection_sampler_targets_preference_squared():
    rng = np.random.default_rng(6)
    A = np.abs(_lowrank(60, 15, 2, rng, 0.0)) + 0.1
    sq = SQMatrix(sp.csr_matrix(A))
    model = build_subspace(sq, 2, 30, 30, rng)
    user = np.zeros((1, 15))
    user[0, [0, 4]] = 1.0                                         # observed items 0 and 4 must be skipped
    sq_u = SQMatrix(sp.csr_matrix(user))
    lam = np.array([1.0, 0.3])
    o = sample_recommendations(sq, sq_u, 0, model, lam, 40_000, rng, max_trials=10**7)
    w = model.vhat() @ lam
    target = w ** 2
    target[[0, 4]] = 0
    target /= target.sum()
    emp = np.bincount(o["items"], minlength=15) / len(o["items"])
    assert 0.5 * np.abs(emp - target).sum() < 0.02                # total-variation distance
    assert np.allclose(np.array(o["values"]), w[np.array(o["items"])])


# ---------------------------------------------------------------------------- FKV / Tang error bounds
def test_fkv_recovers_row_space_of_exact_lowrank():
    rng = np.random.default_rng(7)
    A = _lowrank(60, 40, 3, rng)
    sq = SQMatrix(sp.csr_matrix(A))
    for seed in range(5):
        model = build_subspace(sq, 3, 12, 12, np.random.default_rng(seed))
        Q, _ = np.linalg.qr(model.vhat())
        assert np.linalg.norm(A - A @ Q @ Q.T) <= 1e-8 * np.linalg.norm(A)   # span(V̂) = rowspace(A)


def test_tang_error_bound_exact_lowrank():
    """Per draw, for exact rank-k A: ‖A − AV̂V̂ᵀ‖_F ≤ ‖A‖_F σ1(S) e / (σk(S)(σk(S)² − e)), e = ‖WWᵀ − SSᵀ‖₂ < σk(S)²
    (derived in README §2); and the column-sampling identity E‖WWᵀ − SSᵀ‖_F² ≤ ‖S‖_F⁴ / c."""
    rng = np.random.default_rng(8)
    k, p, c = 3, 40, 200
    A = _lowrank(80, 50, k, rng)
    sq = SQMatrix(sp.csr_matrix(A))
    fa = np.linalg.norm(A)
    checked, dev = 0, []
    for seed in range(40):
        model = build_subspace(sq, k, p, c, np.random.default_rng(seed))
        S = model.ST.T
        Sc = S[:, model.cols]
        W = Sc * np.sqrt(np.sum(S ** 2) / (c * np.sum(Sc ** 2, 0)))[None, :]
        D = W @ W.T - S @ S.T
        dev.append(np.sum(D ** 2))
        sv = np.linalg.svd(S, compute_uv=False)
        e = np.linalg.norm(D, 2)
        if e < sv[k - 1] ** 2:
            Vh = model.vhat()
            err = np.linalg.norm(A - A @ Vh @ Vh.T)
            assert err <= fa * sv[0] * e / (sv[k - 1] * (sv[k - 1] ** 2 - e)) * (1 + 1e-9)
            checked += 1
    assert checked >= 20
    assert np.mean(dev) <= np.sum(A ** 2) ** 2 / c                # ‖S‖_F = ‖A‖_F by construction


def test_fkv_row_stage_dkm_expectation_bound():
    """E‖A − A Π_k(S)‖_F² ≤ ‖A − A_k‖_F² + 2√(k/p) ‖A‖_F² for ℓ² row sampling (Drineas–Kannan–Mahoney 2006)."""
    rng = np.random.default_rng(9)
    k, p = 3, 20
    A = _lowrank(70, 40, k, rng, noise=0.3)
    s = np.linalg.svd(A, compute_uv=False)
    opt, f2 = np.sum(s[k:] ** 2), np.sum(A ** 2)
    sq = SQMatrix(sp.csr_matrix(A))
    errs = []
    for seed in range(100):
        r = np.random.default_rng(seed)
        rows = sq.sample_rows(p, r)
        S = A[rows] * np.sqrt(f2 / (p * np.sum(A[rows] ** 2, 1)))[:, None]
        Vk = np.linalg.svd(S, full_matrices=False)[2][:k].T
        errs.append(np.sum((A - A @ Vk @ Vk.T) ** 2))
    assert np.mean(errs) <= opt + 2 * np.sqrt(k / p) * f2
    assert np.mean(errs) >= opt - 1e-9                            # never below Eckart–Young


# ---------------------------------------------------------------------------- baselines and metrics
def test_rsvd_and_exact_svd_agree_on_lowrank():
    rng = np.random.default_rng(10)
    A = sp.csr_matrix(_lowrank(300, 80, 5, rng, 0.01))
    V, s, _ = exact_truncated_svd(A, 5)
    Vr, sr, _ = randomized_svd(A, 5, rng)
    assert np.allclose(s, sr, rtol=1e-6)
    assert np.isclose(residual_fro2(A, V), residual_fro2(A, Vr), rtol=1e-6)
    assert np.isclose(residual_fro2(A, V), np.sum(np.linalg.svd(A.toarray(), compute_uv=False)[5:] ** 2), rtol=1e-8)


def test_recommendation_metrics_bruteforce():
    rng = np.random.default_rng(11)
    U, n, K = 12, 30, 10
    scores = rng.standard_normal((U, n))
    observed = rng.random((U, n)) < 0.3
    relevant = (rng.random((U, n)) < 0.2) & ~observed
    recs = topk_unobserved(scores, observed, K)
    prec, rec = precision_recall_at_k(recs, relevant, K)
    for u in range(U):
        cand = sorted([j for j in range(n) if not observed[u, j]], key=lambda j: -scores[u, j])[:K]
        assert list(recs[u][recs[u] >= 0]) == cand
        hits = sum(relevant[u, j] for j in cand)
        assert np.isclose(prec[u], hits / K)
        assert np.isclose(rec[u], hits / relevant[u].sum() if relevant[u].sum() else 0.0)
        w = [scores[u, j] ** 2 for j in range(n) if not observed[u, j]]
        h = sum(scores[u, j] ** 2 for j in range(n) if not observed[u, j] and relevant[u, j])
        assert np.isclose(l2_sample_hit_rate(scores, observed, relevant)[u], h / sum(w))
    short = np.array([[3, -1, -1]])                               # padded list: misses count against precision
    assert np.isclose(precision_recall_at_k(short, np.eye(1, n, 3, dtype=bool), K)[0][0], 0.1)
    pos = np.abs(scores) + 0.5                                    # non-negative preferences, as in the data model
    many = sampled_topk_precision(pos, observed, relevant, 20_000, rng, K)
    assert np.allclose(many, precision_recall_at_k(topk_unobserved(pos, observed, K), relevant, K)[0])


def test_data_seeded_and_families():
    a = make_instance("lowrank", 400, 120, 5, 0.2, seed=3, n_eval=50)
    b = make_instance("lowrank", 400, 120, 5, 0.2, seed=3, n_eval=50)
    assert (a.A_train != b.A_train).nnz == 0 and np.array_equal(a.relevant, b.relevant)
    assert a.A_train.shape == (350, 120) and a.T_eval.shape == (50, 120)
    assert abs(a.meta["density_realised"] - 0.2) < 0.01
    assert not (a.relevant & a.observed_eval).any()
    ic = make_instance("illcond", 400, 120, 5, 1.0, seed=3, n_eval=50, eval_density=0.3)
    s_lr = np.linalg.svd(a.A_train.toarray(), compute_uv=False)
    s_ic = np.linalg.svd(ic.A_train.toarray(), compute_uv=False)
    kf = lambda s: np.sqrt(np.sum(s ** 2)) / s[4]
    assert kf(s_ic) > 3 * kf(s_lr)                               # the ill-conditioned family has large ‖A‖_F/σ_k
    pl = make_instance("powerlaw", 2000, 200, 5, 0.1, seed=3, n_eval=50, eval_density=0.2)
    assert pl.meta["top1pct_rows_share_of_fro2"] > 3 * a.meta["top1pct_rows_share_of_fro2"]
