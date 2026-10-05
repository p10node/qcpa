"""Offline commit-message dataset (see data/README.md): label ∈ {fix, feat, refactor}, text = subject without prefix."""
from __future__ import annotations
import csv
import re
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data" / "commits.csv"
LABELS = ["fix", "feat", "refactor"]
LEAK = {"fix", "fixes", "fixed", "fixing", "hotfix", "bugfix", "feat", "feature", "features", "refactor", "refactoring", "refactored", "refacto"}
_TOK = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOK.findall(text.lower())


def load(mask_leak: bool = False, max_len: int = 8) -> tuple[list[list[str]], np.ndarray]:
    X, y = [], []
    with open(DATA) as f:
        for row in csv.DictReader(f):
            toks = tokenize(row["text"])
            if mask_leak:
                toks = ["<m>" if t in LEAK else t for t in toks]
            toks = toks[:max_len] if max_len else toks
            if toks:
                X.append(toks); y.append(LABELS.index(row["label"]))
    return X, np.array(y)


def split(X, y, rng: np.random.Generator, test_frac: float = 0.2):
    idx = rng.permutation(len(X)); n_test = int(test_frac * len(X))
    te, tr = idx[:n_test], idx[n_test:]
    return [X[i] for i in tr], y[tr], [X[i] for i in te], y[te]


def balanced_subset(X, y, per_class: int, rng: np.random.Generator):
    keep = []
    for c in range(len(LABELS)):
        idx = np.flatnonzero(y == c); keep += list(rng.choice(idx, min(per_class, len(idx)), replace=False))
    keep = np.array(sorted(keep)); return [X[i] for i in keep], y[keep]


class Vocab:
    def __init__(self, X, min_freq: int = 2, max_size: int = 800):
        from collections import Counter
        cnt = Counter(t for toks in X for t in toks)
        words = [w for w, c in cnt.most_common() if c >= min_freq][:max_size]
        self.itos = ["<unk>"] + words; self.stoi = {w: i for i, w in enumerate(self.itos)}

    def ids(self, toks):
        return [self.stoi.get(t, 0) for t in toks]

    def __len__(self):
        return len(self.itos)
