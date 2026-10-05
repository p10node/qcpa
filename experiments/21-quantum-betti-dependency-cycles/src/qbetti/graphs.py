"""Instances: software dependency graphs + validation graphs with known Betti numbers.

Everything is generated in-process (contract rule 7: no downloads). Dependency graphs are
hand-written from public, textbook import structures (Django app layout; the canonical
`a imports b imports c imports a` circular import; a microservice call graph) or generated
as seeded layered DAGs with injected back-edges.

*Why undirected?* The clique (flag) complex is defined for an undirected graph: a k-simplex is
a (k+1)-clique. Directed flag complexes (Lutgehetmann et al., arXiv:1906.10458) exist but change
the boundary operator and are out of scope. We therefore build the clique complex on the
underlying undirected graph and keep the digraph only to report the classical directed
diagnostics (strongly connected components, cycle basis).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx

__all__ = ["Instance", "all_instances", "quick_instances", "layered_dependency_dag"]


@dataclass(frozen=True)
class Instance:
    name: str
    kind: str                       # "dependency" | "validation"
    labels: tuple[str, ...]         # labels[v] = module / vertex name
    digraph: nx.DiGraph             # directed import graph (identity for validation graphs)
    graph: nx.Graph                 # undirected version -> clique complex
    expected: tuple[int, ...] | None = None   # known (beta_0, beta_1, beta_2) where applicable
    note: str = ""

    @property
    def n(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def m(self) -> int:
        return self.graph.number_of_edges()


def _from_named_edges(name: str, kind: str, nodes: list[str], edges: list[tuple[str, str]],
                      expected=None, note: str = "") -> Instance:
    idx = {v: i for i, v in enumerate(nodes)}
    dg = nx.DiGraph()
    dg.add_nodes_from(range(len(nodes)))
    for a, b in edges:
        dg.add_edge(idx[a], idx[b])
    ug = nx.Graph()
    ug.add_nodes_from(range(len(nodes)))
    ug.add_edges_from((idx[a], idx[b]) for a, b in edges)
    ug.remove_edges_from(nx.selfloop_edges(ug))
    return Instance(name, kind, tuple(nodes), dg, ug, expected, note)


def _from_graph(name: str, G: nx.Graph, expected=None, note: str = "") -> Instance:
    G = nx.convert_node_labels_to_integers(G, ordering="sorted")
    dg = nx.DiGraph((u, v) for u, v in G.edges)
    dg.add_nodes_from(G.nodes)
    return Instance(name, "validation", tuple(f"v{i}" for i in G.nodes), dg, G, expected, note)


# --------------------------------------------------------------------- (a) seeded synthetic
def layered_dependency_dag(n: int, seed: int = 0, n_back: int | None = None,
                           n_layers: int = 3, p_forward: float = 0.55) -> Instance:
    """Layered module DAG (layer i may import layer i-1) with `n_back` circular-dependency
    back-edges injected from a later layer to an earlier one."""
    import random
    rng = random.Random(seed * 7919 + n)
    layers: list[list[int]] = [[] for _ in range(n_layers)]
    for v in range(n):
        layers[min(v * n_layers // n, n_layers - 1)].append(v)
    edges: list[tuple[int, int]] = []
    for li in range(1, n_layers):
        for v in layers[li]:
            parents = layers[li - 1]
            forced = rng.choice(parents)
            edges.append((v, forced))
            for u in parents:
                if u != forced and rng.random() < p_forward:
                    edges.append((v, u))
    n_back = 2 if n_back is None else n_back
    deep = [v for li in range(1, n_layers) for v in layers[li]]
    shallow = layers[0] + layers[1]
    back = set()
    tries = 0
    while len(back) < n_back and tries < 200:
        tries += 1
        u, v = rng.choice(shallow), rng.choice(deep)
        if u != v and (u, v) not in edges and (v, u) not in edges:
            back.add((u, v))
    edges.extend(sorted(back))
    names = [f"m{v}" for v in range(n)]
    inst = _from_named_edges(f"dep_layered_n{n}_s{seed}", "dependency", names,
                             [(names[a], names[b]) for a, b in edges],
                             note=f"{n_layers} layers, {len(back)} injected back-edges, seed {seed}")
    return inst


# --------------------------------------------------------------------- (b) hand-written
def django_app() -> Instance:
    nodes = ["urls", "views", "forms", "models", "signals", "utils", "admin"]
    edges = [("urls", "views"), ("views", "forms"), ("forms", "models"), ("models", "signals"),
             ("signals", "utils"), ("utils", "views"), ("admin", "models"), ("admin", "forms"),
             ("views", "models")]
    return _from_named_edges("dep_django_app", "dependency", nodes, edges,
                             note="Django-app layout; views->forms->models->signals->utils->views is circular")


def circular_import_abc() -> Instance:
    nodes = ["a", "b", "c", "d", "e", "f", "g"]
    edges = [("a", "b"), ("b", "c"), ("c", "a"),                      # textbook 3-module cycle
             ("c", "d"),
             ("d", "e"), ("e", "f"), ("f", "g"), ("g", "d")]          # 4-module cycle
    return _from_named_edges("dep_circular_import", "dependency", nodes, edges,
                             note="a->b->c->a (3-module) plus d->e->f->g->d (4-module)")


def microservices() -> Instance:
    nodes = ["gateway", "auth", "users", "orders", "payments", "inventory", "notify", "audit"]
    edges = [("gateway", "auth"), ("gateway", "orders"), ("auth", "users"), ("users", "orders"),
             ("orders", "payments"), ("payments", "orders"),
             ("orders", "inventory"), ("inventory", "notify"), ("notify", "audit"),
             ("audit", "orders")]
    return _from_named_edges("dep_microservices", "dependency", nodes, edges,
                             note="two chordless 4-cycles of service calls; payments<->orders is mutual")


def split_packages() -> Instance:
    """Two independent packages in one repo -> beta_0 = 2."""
    nodes = ["core", "coreio", "coreutil", "plugin", "pluginapi", "pluginimpl"]
    edges = [("core", "coreio"), ("coreio", "coreutil"), ("coreutil", "core"),
             ("plugin", "pluginapi"), ("pluginapi", "pluginimpl"), ("pluginimpl", "plugin"),
             ("plugin", "pluginimpl")]
    return _from_named_edges("dep_split_packages", "dependency", nodes, edges,
                             note="two disconnected packages, each with a 3-module cycle")


# --------------------------------------------------------------------- (c) validation graphs
def validation_graphs(quick: bool = False) -> list[Instance]:
    out = [
        _from_graph("val_cycle_c4", nx.cycle_graph(4), (1, 1, 0), "C_n: beta_1 = 1 for n >= 4"),
        _from_graph("val_cycle_c5", nx.cycle_graph(5), (1, 1, 0), "C_n: beta_1 = 1"),
        _from_graph("val_complete_k4", nx.complete_graph(4), (1, 0, 0),
                    "K_4's clique complex contains the solid tetrahedron: beta_1 = beta_2 = 0"),
        _from_graph("val_bowtie", nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2)]),
                    (1, 0, 0), "two triangles sharing a vertex: both are filled"),
        _from_graph("val_wheel_w7", nx.wheel_graph(7), (1, 0, 0),
                    "hub triangles fill the rim cycle"),
    ]
    if not quick:
        out += [
            _from_graph("val_cycle_c6", nx.cycle_graph(6), (1, 1, 0), "C_n: beta_1 = 1"),
            _from_graph("val_complete_k5", nx.complete_graph(5), (1, 0, 0), "solid 4-simplex"),
            _from_graph("val_octahedron", nx.octahedral_graph(), (1, 0, 1),
                        "8 triangles, no 4-clique: the clique complex is a hollow 2-sphere"),
            _from_graph("val_two_c4", nx.disjoint_union(nx.cycle_graph(4), nx.cycle_graph(4)),
                        (2, 2, 0), "two disjoint 4-cycles"),
        ]
    return out


# --------------------------------------------------------------------- selection
def all_instances(seed: int = 0) -> list[Instance]:
    deps = [django_app(), circular_import_abc(), microservices(), split_packages(),
            layered_dependency_dag(6, seed), layered_dependency_dag(8, seed),
            layered_dependency_dag(10, seed), layered_dependency_dag(10, seed + 1)]
    return deps + validation_graphs(quick=False)


def quick_instances(seed: int = 0) -> list[Instance]:
    deps = [django_app(), circular_import_abc(), split_packages(),
            layered_dependency_dag(6, seed), layered_dependency_dag(7, seed)]
    return deps + validation_graphs(quick=True)
