"""Python source -> labelled undirected graph.

Two views:

``ast``
    Plain abstract syntax tree: one node per ``ast.AST`` node, an undirected edge for every
    parent-child link.  ``ast.expr_context`` nodes (``Load``/``Store``/``Del``) are dropped --
    they are pure syntax bookkeeping and would inflate every graph by ~30 % with a constant
    pattern.  Operator nodes (``Add``, ``Lt``, ...) are kept: they carry real information.

``faast``
    A simplified *flow-augmented AST* in the spirit of Wang et al., "Detecting code clones with
    graph neural network and flow-augmented abstract syntax tree" (SANER 2020, arXiv:2002.08653):
    the AST plus ``NextSib`` edges (consecutive children of the same parent) and ``NextToken``
    edges (the leaf chain in source order).  The data-flow edges of the original FA-AST
    (``NextUse``, ``ComputeFrom``) are *not* implemented; see README section 6.

Node labels are AST node *type* names, with the Python type of a ``Constant`` appended
(``Constant:int``, ``Constant:str``).  Identifier spellings are deliberately **not** part of the
label: that is what makes the representation invariant to Type-2 renaming.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass

import networkx as nx
import numpy as np


def node_label(node: ast.AST) -> str:
    name = type(node).__name__
    if isinstance(node, ast.Constant):
        return f"Constant:{type(node.value).__name__}"
    return name


def ast_graph(source: str, view: str = "ast") -> nx.Graph:
    """Parse ``source`` and return the labelled undirected graph for ``view``."""
    tree = ast.parse(source)
    g = nx.Graph()
    counter = 0
    leaves: list[int] = []

    def add(node: ast.AST, parent: int | None) -> None:
        nonlocal counter
        idx = counter
        counter += 1
        g.add_node(idx, label=node_label(node))
        if parent is not None:
            g.add_edge(parent, idx)
        children = [c for c in ast.iter_child_nodes(node) if not isinstance(c, ast.expr_context)]
        if not children:
            leaves.append(idx)
        prev: int | None = None
        for child in children:
            first = counter
            add(child, idx)
            if view == "faast" and prev is not None:
                g.add_edge(prev, first)
            prev = first

    add(tree, None)
    if view == "faast":
        for u, v in zip(leaves, leaves[1:]):
            g.add_edge(u, v)
    return g


# --------------------------------------------------------------------------- label vocabulary
class LabelVocab:
    """Global AST-node-type -> integer id map, shared by every kernel."""

    def __init__(self) -> None:
        self._ids: dict[str, int] = {}

    def id(self, label: str) -> int:
        if label not in self._ids:
            self._ids[label] = len(self._ids)
        return self._ids[label]

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def labels(self) -> list[str]:
        return [k for k, _ in sorted(self._ids.items(), key=lambda kv: kv[1])]


@dataclass
class GraphData:
    """Dense arrays for one graph (n <= a few hundred, so dense is fine)."""

    fid: str
    n: int
    A: np.ndarray  # adjacency, float64, symmetric, zero diagonal
    labels: np.ndarray  # int label ids, shape (n,)
    degrees: np.ndarray
    edges: np.ndarray  # shape (m, 2), u < v


def to_data(fid: str, g: nx.Graph, vocab: LabelVocab) -> GraphData:
    order = sorted(g.nodes())
    pos = {u: i for i, u in enumerate(order)}
    n = len(order)
    A = np.zeros((n, n))
    edges = []
    for u, v in g.edges():
        i, j = pos[u], pos[v]
        A[i, j] = A[j, i] = 1.0
        edges.append((min(i, j), max(i, j)))
    labels = np.array([vocab.id(g.nodes[u]["label"]) for u in order], dtype=np.int64)
    return GraphData(fid, n, A, labels, A.sum(1), np.array(sorted(edges), dtype=np.int64).reshape(-1, 2))
