"""Clique (flag) complex of a graph, boundary operators, combinatorial Laplacians, Betti numbers.

Conventions
-----------
* Vertices are integers ``0 .. n-1``.
* A ``k``-simplex is a sorted tuple of ``k+1`` vertices that forms a clique of ``G``.
* ``simplices[k]`` is the lexicographically sorted list of ``k``-simplices.
* Boundary ``d_k : C_k -> C_{k-1}``, ``d_k [v_0..v_k] = sum_i (-1)^i [v_0..^v_i..v_k]``;
  matrix shape ``(n_{k-1}, n_k)``.
* Combinatorial (Hodge) Laplacian on ``C_k``: ``L_k = d_k^T d_k + d_{k+1} d_{k+1}^T``
  (shape ``n_k x n_k``), and ``beta_k = dim ker L_k`` (Eckmann's theorem).

No ripser/gudhi dependency: the clique complex of a graph with n <= 10 vertices has at most
2^n - 1 = 1023 simplices and is enumerated exactly.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import networkx as nx

__all__ = ["CliqueComplex", "clique_complex", "betti_numbers", "euler_characteristic",
           "laplacian", "boundary"]


@dataclass(frozen=True)
class CliqueComplex:
    """All cliques of a graph, grouped by dimension."""
    n: int                                   # number of vertices
    simplices: tuple[tuple[tuple[int, ...], ...], ...]   # simplices[k] = k-simplices

    @property
    def dim(self) -> int:
        """Top dimension (= max clique size - 1); -1 for the empty complex."""
        return len(self.simplices) - 1

    def count(self, k: int) -> int:
        return len(self.simplices[k]) if 0 <= k <= self.dim else 0

    @cached_property
    def index(self) -> tuple[dict[tuple[int, ...], int], ...]:
        return tuple({s: i for i, s in enumerate(level)} for level in self.simplices)

    @property
    def face_counts(self) -> list[int]:
        return [self.count(k) for k in range(self.dim + 1)]

    # ------------------------------------------------------------------ operators
    def boundary(self, k: int) -> np.ndarray:
        """d_k as a dense (n_{k-1}, n_k) matrix. d_0 is the zero map to the trivial group."""
        nk = self.count(k)
        if k <= 0:
            return np.zeros((0, nk))
        nkm = self.count(k - 1)
        D = np.zeros((nkm, nk))
        idx = self.index[k - 1]
        for j, s in enumerate(self.simplices[k]):
            for i in range(len(s)):
                face = s[:i] + s[i + 1:]
                D[idx[face], j] = -1.0 if i % 2 else 1.0
        return D

    def laplacian(self, k: int) -> np.ndarray:
        """L_k = d_k^T d_k + d_{k+1} d_{k+1}^T on C_k (n_k x n_k, symmetric PSD)."""
        nk = self.count(k)
        L = np.zeros((nk, nk))
        if nk == 0:
            return L
        Dk = self.boundary(k)                       # (n_{k-1}, n_k)
        if Dk.size:
            L += Dk.T @ Dk
        if k + 1 <= self.dim:
            Dk1 = self.boundary(k + 1)              # (n_k, n_{k+1})
            L += Dk1 @ Dk1.T
        return L


def clique_complex(G: nx.Graph, kmax: int | None = None) -> CliqueComplex:
    """Enumerate every clique of ``G`` (up to size kmax+1 if given). Nodes must be 0..n-1."""
    n = G.number_of_nodes()
    nodes = sorted(G.nodes)
    if nodes != list(range(n)):
        raise ValueError("graph must be relabelled to vertices 0..n-1")
    levels: list[list[tuple[int, ...]]] = []
    for clique in nx.enumerate_all_cliques(G):
        k = len(clique) - 1
        if kmax is not None and k > kmax:
            break                                   # enumerate_all_cliques yields by size
        while len(levels) <= k:
            levels.append([])
        levels[k].append(tuple(sorted(clique)))
    return CliqueComplex(n, tuple(tuple(sorted(level)) for level in levels))


def boundary(G: nx.Graph, k: int) -> np.ndarray:
    return clique_complex(G).boundary(k)


def laplacian(G: nx.Graph, k: int) -> np.ndarray:
    return clique_complex(G).laplacian(k)


def betti_numbers(G: nx.Graph, kmax: int | None = 2, cx: CliqueComplex | None = None,
                  method: str = "rank") -> list[int]:
    """Exact Betti numbers of the clique complex of ``G`` for k = 0 .. kmax.

    ``method="rank"``  : beta_k = n_k - rank(d_k) - rank(d_{k+1})   (exact integer ranks)
    ``method="kernel"``: beta_k = dim ker L_k from eigenvalues of L_k (cross-check)

    ``kmax=None`` computes every dimension of the complex (needed for the Euler identity).
    """
    cx = cx if cx is not None else clique_complex(G)
    top = cx.dim if kmax is None else kmax
    out: list[int] = []
    for k in range(top + 1):
        nk = cx.count(k)
        if nk == 0:
            out.append(0)
            continue
        if method == "rank":
            rk = _rank(cx.boundary(k))
            rk1 = _rank(cx.boundary(k + 1)) if k + 1 <= cx.dim else 0
            out.append(int(nk - rk - rk1))
        elif method == "kernel":
            ev = np.linalg.eigvalsh(cx.laplacian(k))
            tol = max(1e-9, 1e-9 * max(1.0, float(np.abs(ev).max())))
            out.append(int((ev < tol).sum()))
        else:
            raise ValueError(method)
    return out


def _rank(D: np.ndarray) -> int:
    if D.size == 0:
        return 0
    return int(np.linalg.matrix_rank(D, tol=1e-8))


def euler_characteristic(cx: CliqueComplex) -> int:
    """sum_k (-1)^k n_k over the whole complex."""
    return int(sum((-1) ** k * cx.count(k) for k in range(cx.dim + 1)))
