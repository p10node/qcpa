"""Playability, distribution fidelity, novelty and diversity of generated level sets."""
from __future__ import annotations
import numpy as np
from .levels import K, playable


def ngrams(level, n):
    return {tuple(level[i:i + n]) for i in range(len(level) - n + 1)}


def evaluate(levels: list[list[int]], train: list[list[int]]) -> dict:
    ok = [playable(l)[0] for l in levels]
    reasons = {}
    for l in levels:
        p, why = playable(l)
        if not p:
            key = why.split(" at ")[0]; reasons[key] = reasons.get(key, 0) + 1
    hist = np.bincount(np.concatenate(levels), minlength=K) / sum(len(l) for l in levels)
    hist_t = np.bincount(np.concatenate(train), minlength=K) / sum(len(l) for l in train)
    eps = 1e-9; m = 0.5 * (hist + hist_t)
    js = 0.5 * np.sum(hist * np.log((hist + eps) / (m + eps))) + 0.5 * np.sum(hist_t * np.log((hist_t + eps) / (m + eps)))
    tri_train = set().union(*[ngrams(l, 3) for l in train]); tri_gen = [ngrams(l, 3) for l in levels]
    novelty = float(np.mean([len(g - tri_train) / max(len(g), 1) for g in tri_gen]))
    bi_train = set().union(*[ngrams(l, 2) for l in train]); illegal_bigrams = float(np.mean([len(ngrams(l, 2) - bi_train) / max(len(ngrams(l, 2)), 1) for l in levels]))
    # diversity: mean normalised Hamming distance between generated levels (same length)
    A = np.array(levels); n = len(A)
    div = float(np.mean([np.mean(A[i] != A[j]) for i in range(n) for j in range(i + 1, n)])) if n > 1 else 0.0
    dup = 1 - len({tuple(l) for l in levels}) / len(levels)
    # per-level 4-gram entropy as within-level variety
    return {"playable": float(np.mean(ok)), "failure_reasons": reasons, "js_divergence_tiles": float(js), "novel_trigram_frac": novelty,
            "illegal_bigram_frac": illegal_bigrams, "diversity_hamming": div, "duplicate_frac": float(dup), "tile_hist": hist.tolist()}
