"""Classical baselines for the MaxCut instances. Copied from experiments/01-qaoa-maxcut-scaling/src/qaoa_maxcut/classical.py
(exact optimum from the diagonal, Goemans-Williamson SDP rounding, greedy 1-flip local search, GW warm start) and the
equal-budget uniform-sampling control, generalised from cuts to any diagonal Hamiltonian (lower energy = better)."""
from __future__ import annotations
import numpy as np
import networkx as nx


def cut_value(g: nx.Graph, x: np.ndarray) -> float:
    nodes = list(g.nodes); idx = {v: i for i, v in enumerate(nodes)}
    return float(sum(d.get("weight", 1.0) for u, v, d in g.edges(data=True) if x[idx[u]] != x[idx[v]]))


def exact_maxcut(H) -> tuple[float, float]:
    """Returns (E_min, E_max) of the Ising Hamiltonian (E_min corresponds to max cut)."""
    d = H.diagonal()
    return float(d.min()), float(d.max())


def goemans_williamson(g: nx.Graph, seed: int = 0, n_rounds: int = 50) -> tuple[float, np.ndarray, np.ndarray]:
    """GW SDP relaxation + hyperplane rounding. Returns (best cut, best x, SDP vectors)."""
    import cvxpy as cp
    nodes = list(g.nodes); idx = {v: i for i, v in enumerate(nodes)}; n = len(nodes)
    W = np.zeros((n, n))
    for u, v, d in g.edges(data=True):
        W[idx[u], idx[v]] = W[idx[v], idx[u]] = d.get("weight", 1.0)
    X = cp.Variable((n, n), PSD=True)
    obj = cp.Maximize(0.25 * cp.sum(cp.multiply(W, 1 - X)))
    prob = cp.Problem(obj, [cp.diag(X) == 1])
    prob.solve(solver=cp.SCS, eps=1e-6, max_iters=20000)
    Xv = np.asarray(X.value); Xv = (Xv + Xv.T) / 2
    w, V = np.linalg.eigh(Xv); w = np.clip(w, 0, None)
    vecs = V * np.sqrt(w)
    rng = np.random.default_rng(seed)
    best, bx = -1.0, None
    for _ in range(n_rounds):
        r = rng.normal(size=n)
        x = (vecs @ r >= 0).astype(int)
        c = cut_value(g, x)
        if c > best:
            best, bx = c, x
    return best, bx, vecs


def greedy_local_search(g: nx.Graph, seed: int = 0, restarts: int = 20) -> float:
    rng = np.random.default_rng(seed); n = g.number_of_nodes()
    best = -1.0
    for _ in range(restarts):
        x = rng.integers(0, 2, n); cur = cut_value(g, x); improved = True
        while improved:
            improved = False
            for i in range(n):
                x[i] ^= 1; c = cut_value(g, x)
                if c > cur: cur, improved = c, True
                else: x[i] ^= 1
        best = max(best, cur)
    return best


def warm_vector(x: np.ndarray, eps: float = 0.1) -> np.ndarray:
    """c_i = 1-eps if x_i = 1 else eps (Egger et al., Quantum 5, 479 (2021), rounded-solution warm start)."""
    return np.where(np.asarray(x) == 1, 1 - eps, eps).astype(float)


def gw_warm_start(g: nx.Graph, seed: int = 0, eps: float = 0.1) -> tuple[np.ndarray, np.ndarray, float]:
    """Warm-start vector from the GW rounded solution (exp01). NOTE: the convex-QP relaxation warm start is degenerate
    for unweighted MaxCut (c = 1/2 by the global bit-flip symmetry) and is deliberately not used.
    Returns (c, x_gw, gw_cut)."""
    cut, x, _ = goemans_williamson(g, seed=seed)
    return warm_vector(x, eps), np.asarray(x, int), float(cut)


def uniform_sampling_baseline(energies: np.ndarray, shots: int, feasible: np.ndarray | None = None, tol: float = 1e-9) -> dict:
    """Equal-budget control: `shots` bitstrings drawn uniformly at random. From the full diagonal (lower = better):
    P(one draw is optimal), P(one draw is feasible), the normalised-energy ratio of one draw, and the expected
    best-of-`shots` ratio E[max of S iid draws] = sum_v v (F(v)^S - F(v^-)^S), computed exactly (exp01)."""
    d = np.asarray(energies, float); emin, emax = d.min(), d.max()
    r = (emax - d) / (emax - emin)
    vals, counts = np.unique(np.round(r, 12), return_counts=True)
    p = counts / counts.sum(); F = np.cumsum(p); F_prev = np.concatenate([[0.0], F[:-1]])
    e_best = float(np.sum(vals * (F ** shots - F_prev ** shots)))
    opt = d <= emin + tol
    out = {"p_optimal": float(np.mean(opt)), "n_optimal_bitstrings": int(opt.sum()), "mean_ratio": float(np.mean(r)),
           "best_of_shots_ratio": e_best, "p_any_optimal_in_shots": float(1 - (1 - np.mean(opt)) ** shots)}
    if feasible is not None:
        out["p_feasible"] = float(np.mean(feasible))
    return out
