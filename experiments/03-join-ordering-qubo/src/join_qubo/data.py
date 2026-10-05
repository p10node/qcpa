"""Query graphs, cardinalities, selectivities and the C_out cost model for left-deep plans."""
from __future__ import annotations
from dataclasses import dataclass, field
import itertools
import math
import numpy as np


@dataclass
class Query:
    name: str
    card: np.ndarray                      # |R_i|, shape (n,)
    sel: dict[tuple[int, int], float]     # join selectivity f_ij for edges (i<j)
    kind: str = "synthetic"
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.card)

    def edges(self) -> list[tuple[int, int]]:
        return sorted(self.sel)

    def with_noise(self, sigma: float, rng: np.random.Generator) -> "Query":
        """Cardinality-estimation error: multiplicative log-normal noise on every base cardinality
        (and half the sigma on selectivities), as a query optimiser would see it."""
        if sigma == 0:
            return self
        card = self.card * np.exp(rng.normal(0.0, sigma, size=self.n))
        sel = {e: f * math.exp(rng.normal(0.0, sigma / 2)) for e, f in self.sel.items()}
        return Query(self.name + f"+noise{sigma}", card, sel, self.kind, dict(self.meta, sigma=sigma))


# ----------------------------------------------------------------------------------- cost model
def intermediate_size(q: Query, subset: tuple[int, ...] | frozenset[int]) -> float:
    """|join of subset| = prod |R_i| * prod_{edges inside subset} f_ij (cross product if no edge)."""
    s = set(subset)
    size = float(np.prod([q.card[i] for i in s]))
    for (i, j), f in q.sel.items():
        if i in s and j in s:
            size *= f
    return size


def c_out(q: Query, order: list[int] | tuple[int, ...]) -> float:
    """C_out of a left-deep plan = sum of all intermediate result sizes (k = 2..n)."""
    total = 0.0
    prefix: list[int] = []
    for k, r in enumerate(order):
        prefix.append(r)
        if k >= 1:
            total += intermediate_size(q, prefix)
    return total


def all_orders_cost(q: Query) -> dict[tuple[int, ...], float]:
    return {perm: c_out(q, perm) for perm in itertools.permutations(range(q.n))}


# ----------------------------------------------------------------------------------- generators
def _pkfk_selectivity(ci: float, cj: float, rng: np.random.Generator) -> float:
    # PK-FK-like: join size ~ max(|R_i|,|R_j|) * U(0.5, 5)  ->  f = size / (|R_i| |R_j|)
    return float(rng.uniform(0.5, 5.0) * max(ci, cj) / (ci * cj))


def synthetic_query(n: int, kind: str, seed: int) -> Query:
    rng = np.random.default_rng(seed)
    card = 10 ** rng.uniform(3, 6, size=n)
    if kind == "chain":
        edges = [(i, i + 1) for i in range(n - 1)]
    elif kind == "star":
        edges = [(0, i) for i in range(1, n)]
    elif kind == "cycle":
        edges = [(i, i + 1) for i in range(n - 1)] + [(0, n - 1)]
    else:
        raise ValueError(kind)
    sel = {(min(i, j), max(i, j)): _pkfk_selectivity(card[i], card[j], rng) for i, j in edges}
    return Query(f"{kind}_n{n}_s{seed}", card, sel, kind, {"seed": seed})


def job_like_query() -> Query:
    """Hand-written 6-relation IMDB-style subquery (illustrative, JOB-flavoured; cardinalities are
    post-filter estimates, not the real JOB numbers):
      t = title (filtered on production_year)         120 000
      mi = movie_info (filtered on info_type)         800 000
      mk = movie_keyword                             4 500 000
      k = keyword (filtered on keyword LIKE ...)          2 000
      ci = cast_info (filtered on role)             12 000 000
      n = name                                       4 200 000
    Joins: t-mi, t-mk, mk-k, t-ci, ci-n (a star on title plus two PK-FK chains)."""
    names = ["t", "mi", "mk", "k", "ci", "n"]
    card = np.array([120_000, 800_000, 4_500_000, 2_000, 12_000_000, 4_200_000], dtype=float)
    # selectivities chosen so that join sizes are: t⋈mi 900k, t⋈mk 220k (year filter), mk⋈k 9k, t⋈ci 600k, ci⋈n 12M
    sel = {(0, 1): 900_000 / (card[0] * card[1]), (0, 2): 220_000 / (card[0] * card[2]),
           (2, 3): 9_000 / (card[2] * card[3]), (0, 4): 600_000 / (card[0] * card[4]),
           (4, 5): 12_000_000 / (card[4] * card[5])}
    return Query("job_like_6", card, sel, "job", {"relations": names})
