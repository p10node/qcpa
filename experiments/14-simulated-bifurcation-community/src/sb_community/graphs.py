"""Graph instances: real named graphs + synthetic planted-partition graphs with ground-truth blocks.

Real: Zachary karate club (34 nodes), Les Miserables co-appearance (77), Florentine families (15) -
all built in to networkx, no network access at import/run time (contract rule 7).

Synthetic: nx.planted_partition_graph(l, k, p_in, p_out) with l equal-size blocks of k nodes each.
p_in/p_out are derived from a target average degree `c` and mixing parameter `mu` (fraction of a
node's edges that leave its own block, in expectation) so that graphs at different mu are otherwise
comparable:
    within-degree  = (1 - mu) * c = p_in  * (k - 1)
    between-degree =      mu  * c = p_out * (l - 1) * k
Ground truth communities are the `block` node attribute networkx attaches to each node.
"""
from __future__ import annotations
import networkx as nx


def real_graphs() -> list[tuple[str, nx.Graph]]:
    return [
        ("karate", nx.karate_club_graph()),
        ("les_miserables", nx.les_miserables_graph()),
        ("florentine_families", nx.florentine_families_graph()),
    ]


def planted_partition(n: int, l: int, mu: float, avg_degree: float = 16.0, seed: int = 0) -> nx.Graph:
    """l equal blocks summing to (close to) n nodes; mu = expected fraction of external edges.

    n is not always exactly divisible by l (e.g. n=50, l=4); in that case k = n // l and the
    realised graph has l*k <= n nodes. The realised node count is stored as graph attribute 'n'.
    """
    k = max(2, n // l)
    p_in = min(1.0, (1 - mu) * avg_degree / max(1, k - 1))
    p_out = min(1.0, mu * avg_degree / max(1, (l - 1) * k))
    g = nx.planted_partition_graph(l, k, p_in, p_out, seed=seed)
    g.graph.update(n=l * k, l=l, k=k, mu=mu, p_in=p_in, p_out=p_out, avg_degree=avg_degree)
    return g


def planted_graphs(n_values, l_values, mu_values, avg_degree: float = 16.0, seed: int = 0) -> list[tuple[str, nx.Graph]]:
    out = []
    for n in n_values:
        for l in l_values:
            if n // l < 2:
                continue
            for mu in mu_values:
                g = planted_partition(n, l, mu, avg_degree, seed=seed)
                name = f"planted_n{g.graph['n']}_l{l}_mu{mu}"
                out.append((name, g))
    return out


def true_labels(g: nx.Graph) -> list[int]:
    """Ground-truth block id per node, in g.nodes() order. Only defined for planted-partition graphs."""
    return [g.nodes[v]["block"] for v in g.nodes]
