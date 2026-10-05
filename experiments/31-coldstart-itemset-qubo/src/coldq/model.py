"""Cold-start seed-item selection: choose k of I candidate items so that as many users as possible find at least one
relevant item among them (maximum coverage), with an optional diversity term.

Synthetic implicit-feedback data with the MovieLens-1M shape (Harper & Konstan 2015: long-tailed item popularity,
users concentrated on a few taste clusters): C taste clusters; item i has popularity p_i ~ Zipf and belongs to one
cluster; user u belongs to a primary cluster (80 % of its relevance mass) and a secondary one; R_ui ~ Bernoulli(p_i *
affinity(u, i)) thinned to a target density.

True objective  cov(S) = |{u : ∃ i ∈ S, R_ui = 1}| / U   (monotone submodular; greedy is (1 - 1/e)-optimal)
QUBO surrogate  the second-order inclusion-exclusion truncation  |∪ A_i| ≈ Σ|A_i| - Σ_{i<j}|A_i ∩ A_j| , i.e.
    E(x) = -Σ_i a_i x_i + Σ_{i<j} o_ij x_i x_j + A (Σ_i x_i - k)^2   with a_i = |A_i| / U, o_ij = |A_i ∩ A_j| / U.
The truncation overcounts overlaps (users liked by three seeds are subtracted three times and added back zero
times), so it under-values redundant popular items — which is also what a diversity term would do."""
from __future__ import annotations
from dataclasses import dataclass
import itertools
import numpy as np


@dataclass
class Instance:
    name: str
    R: np.ndarray            # (U, I) bool relevance
    cluster: np.ndarray      # item clusters
    k: int

    @property
    def U(self) -> int:
        return self.R.shape[0]

    @property
    def I(self) -> int:
        return self.R.shape[1]

    def coverage(self, S) -> float:
        S = list(S)
        return float(self.R[:, S].any(axis=1).mean()) if S else 0.0

    def audiences(self) -> tuple[np.ndarray, np.ndarray]:
        """(a_i, o_ij) = audience sizes and pairwise overlaps as fractions of U; computed once and cached."""
        if not hasattr(self, "_aud"):
            a = self.R.mean(axis=0); Ri = self.R.astype(np.int32)
            o = (Ri.T @ Ri) / self.U; np.fill_diagonal(o, 0.0)
            self._aud = (a, o)
        return self._aud

    def surrogate(self, S) -> float:
        a, o = self.audiences(); S = list(S)
        return float(a[S].sum() - sum(o[i, j] for i, j in itertools.combinations(S, 2)))

    def diversity(self, S) -> float:
        """Mean pairwise (1 - Jaccard) of audiences."""
        S = list(S)
        if len(S) < 2:
            return 0.0
        Ri = self.R[:, S].astype(np.int32); inter = Ri.T @ Ri; sz = np.diag(inter)
        iu = np.triu_indices(len(S), 1); union = sz[:, None] + sz[None, :] - inter
        return float(np.mean(1 - inter[iu] / np.maximum(union[iu], 1)))

    def stats(self) -> dict:
        pop = self.R.mean(axis=0)
        return {"U": self.U, "I": self.I, "k": self.k, "density": float(self.R.mean()), "pop_max": float(pop.max()), "pop_median": float(np.median(pop)),
                "n_clusters": int(len(set(self.cluster))), "users_with_any": float(self.R.any(axis=1).mean())}


def make_instance(U: int, I: int, k: int, rng: np.random.Generator, C: int = 8, zipf: float = 1.0, density: float = 0.05, name: str = "") -> Instance:
    pop = 1.0 / np.arange(1, I + 1) ** zipf; pop = pop / pop.max()
    rng.shuffle(pop)
    cluster = rng.integers(0, C, I)
    primary = rng.integers(0, C, U); secondary = (primary + rng.integers(1, C, U)) % C
    aff = np.where(cluster[None, :] == primary[:, None], 1.0, np.where(cluster[None, :] == secondary[:, None], 0.35, 0.05))
    P = pop[None, :] * aff
    P = P * (density / P.mean())
    R = rng.random((U, I)) < np.minimum(P, 0.95)
    return Instance(name or f"U{U}_I{I}_k{k}", R, cluster, k)
