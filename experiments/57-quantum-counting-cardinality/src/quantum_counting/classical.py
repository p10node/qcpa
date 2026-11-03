"""Classical referees that are not sampling estimators.

* exact scan: evaluate the predicate on all N rows (Q = N, error 0);
* white-box count: if the predicate's *structure* is known (a range on an ordered column, or a
  bijective hash followed by a threshold), the count needs O(log N) or zero evaluations -- binary
  search for the boundary of a monotone predicate; M = c for a threshold on a permutation;
* wall-clock of one classical predicate evaluation (numpy, vectorised over the table).
"""
from __future__ import annotations

import time

import numpy as np

from .oracles import Predicate


def exact_scan(pred: Predicate) -> int:
    return int(np.count_nonzero(pred.evaluate(np.arange(pred.N))))


def binary_search_count(pred: Predicate) -> tuple[int, int]:
    """Count rows of a monotone (prefix) predicate by locating its boundary.
    Returns (count, number of predicate evaluations)."""
    lo, hi, evals = 0, pred.N, 0          # invariant: rows < lo satisfy, rows >= hi do not
    while lo < hi:
        mid = (lo + hi) // 2
        evals += 1
        if bool(pred.evaluate(np.array([mid]))[0]):
            lo = mid + 1
        else:
            hi = mid
    return lo, evals


def time_predicate_ns(pred: Predicate, repeats: int = 20) -> dict:
    """Median wall-clock per row of a vectorised full-table predicate evaluation + count."""
    rows = np.arange(pred.N)
    pred.evaluate(rows)                    # warm-up
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        int(np.count_nonzero(pred.evaluate(rows)))
        ts.append(time.perf_counter() - t0)
    scan_s = float(np.median(ts))
    return {"scan_s": scan_s, "ns_per_row": 1e9 * scan_s / pred.N, "N": pred.N}
