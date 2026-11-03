"""Synthetic tables and streams (no external data; contract rule 7).

* ``make_table(kind, n, M, seed)`` -- an N = 2^n row table whose predicate marks exactly M rows:
  ``range`` (row < M), ``hash`` (Feistel(row) < M, rows scattered pseudo-randomly) or ``lookup``
  (M rows planted uniformly at random and handed over as data). The selectivity M / N is planted, so
  the exact answer is known by construction and re-checked by a full scan in run.py.
* ``distinct_stream(D, dup_factor, rng)`` -- a stream of D distinct 64-bit keys in which every key
  re-appears ~dup_factor times in random order (the COUNT(DISTINCT) setting HyperLogLog targets).
"""
from __future__ import annotations

import zlib

import numpy as np

from .oracles import Predicate, make_predicate


def instance_rng(seed: int, tag: str, *ints: int) -> np.random.Generator:
    """Independent, reproducible stream per (seed, tag, instance ids)."""
    return np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(tag.encode()), *[int(i) for i in ints]]))


def make_table(kind: str, n: int, M: int, seed: int) -> Predicate:
    return make_predicate(kind, n, M, instance_rng(seed, f"table-{kind}", n, M))


def distinct_stream(D: int, dup_factor: float, rng: np.random.Generator) -> np.ndarray:
    keys = rng.integers(0, 2 ** 63, size=D, dtype=np.int64).astype(np.uint64)
    keys = np.unique(keys)
    extra = rng.choice(keys, size=int(round((dup_factor - 1) * len(keys))), replace=True)
    stream = np.concatenate([keys, extra])
    rng.shuffle(stream)
    return stream
