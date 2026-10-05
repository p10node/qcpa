import numpy as np

from qsimhash.lsh import build_tables, evaluate_index, query_candidates


def test_lsh_recovers_exact_duplicates():
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, size=(50, 8)).astype(np.int8)
    bits[10] = bits[0]  # exact duplicate of point 0
    tables, _ = build_tables(bits, K=8, L=1)
    cand = query_candidates(bits[0], K=8, L=1, tables=tables)
    assert 0 in cand and 10 in cand


def test_evaluate_index_recall_is_1_when_k_is_0_effectively_all_candidates():
    """K=0 bits per table means every point matches the query (trivial all-candidates case)."""
    rng = np.random.default_rng(1)
    N = 30
    bits = rng.integers(0, 2, size=(N, 4)).astype(np.int8)
    query_idx = np.array([0, 1, 2])
    true_neighbors = [set(range(1, N)) & set(range(N)) - {i} for i in query_idx]
    true_neighbors = [set(list(t)[:5]) for t in true_neighbors]
    res = evaluate_index(bits, K=0, L=1, query_idx=query_idx, true_neighbors=true_neighbors)
    assert res["recall_at_10_mean"] == 1.0
    assert res["candidate_fraction_mean"] > 0.9
