"""Generic K-bit / L-table LSH index built from a precomputed (N, >= K*L) hash-bit pool.
Candidate set for a query = union over the L tables of points that match the query on all K
bits of that table (standard AND-of-K / OR-of-L LSH construction)."""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np


def build_tables(bits: np.ndarray, K: int, L: int) -> tuple[list[dict], float]:
    """bits: (N, >=K*L) int8 pool, sliced into L tables of K bits (columns [l*K:(l+1)*K)).
    Returns (tables, build_time_s)."""
    if bits.shape[1] < K * L:
        raise ValueError(f"pool has {bits.shape[1]} bits, need >= K*L={K * L}")
    t0 = time.perf_counter()
    tables: list[dict] = []
    for l in range(L):
        cols = bits[:, l * K:(l + 1) * K]
        table: dict[tuple, list[int]] = defaultdict(list)
        for i in range(cols.shape[0]):
            table[tuple(cols[i].tolist())].append(i)
        tables.append(table)
    return tables, time.perf_counter() - t0


def query_candidates(query_bits: np.ndarray, K: int, L: int, tables: list[dict]) -> set[int]:
    cand: set[int] = set()
    for l in range(L):
        key = tuple(query_bits[l * K:(l + 1) * K].tolist())
        cand.update(tables[l].get(key, ()))
    return cand


def evaluate_index(bits: np.ndarray, K: int, L: int, query_idx: np.ndarray, true_neighbors: list[set[int]]) -> dict:
    """Builds a K/L index over all rows of `bits`, then for every query index measures
    recall@|true_neighbors[i]| and candidate-set fraction. Returns summary dict + timings."""
    N = bits.shape[0]
    tables, build_s = build_tables(bits, K, L)
    recalls, frac, t_per_query = [], [], []
    for qi, q in zip(query_idx, true_neighbors):
        t0 = time.perf_counter()
        cand = query_candidates(bits[qi], K, L, tables)
        cand.discard(int(qi))
        t_per_query.append(time.perf_counter() - t0)
        recalls.append(len(cand & q) / len(q) if q else 1.0)
        frac.append(len(cand) / N)
    return {
        "K": K, "L": L,
        "build_time_s": build_s,
        "query_time_s_mean": float(np.mean(t_per_query)),
        "recall_at_10_mean": float(np.mean(recalls)),
        "candidate_fraction_mean": float(np.mean(frac)),
    }
