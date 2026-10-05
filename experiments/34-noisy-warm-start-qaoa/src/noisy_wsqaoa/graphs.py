"""Instance generation: random 3-regular graphs (standard QAOA benchmark family) + small named graphs."""
from __future__ import annotations
import networkx as nx


def regular_graphs(n_values, per_n: int, degree: int = 3, seed: int = 0) -> list[tuple[str, nx.Graph]]:
    out = []
    for n in n_values:
        for k in range(per_n):
            g = nx.random_regular_graph(degree, n, seed=seed * 1000 + n * 10 + k)
            for u, v in g.edges:
                g[u][v]["weight"] = 1.0
            out.append((f"reg{degree}_n{n}_{k}", g))
    return out
