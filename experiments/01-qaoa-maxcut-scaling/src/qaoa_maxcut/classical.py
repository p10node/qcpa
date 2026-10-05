"""Classical baselines: exact (brute force via diagonal), Goemans-Williamson SDP, greedy 1-flip local search, SA, QP relaxation for warm start."""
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


def simulated_annealing(g: nx.Graph, seed: int = 0, sweeps: int = 300, reads: int = 10) -> float:
    rng = np.random.default_rng(seed); n = g.number_of_nodes(); best = -1.0
    for _ in range(reads):
        x = rng.integers(0, 2, n); cur = cut_value(g, x)
        for s in range(sweeps):
            T = 2.0 * (0.02 / 2.0) ** (s / sweeps)
            for i in rng.permutation(n):
                x[i] ^= 1; c = cut_value(g, x)
                if c >= cur or rng.random() < np.exp((c - cur) / T): cur = c
                else: x[i] ^= 1
        best = max(best, cur)
    return best


def gw_warm_start(g: nx.Graph, seed: int = 0, eps: float = 0.1) -> np.ndarray:
    """Warm-start vector from the GW rounded solution: c_i = 1-eps if x_i = 1 else eps.
    Egger et al. (Quantum 5, 479 (2021)) §4: any feasible binary solution can seed WS-QAOA;
    eps keeps the mixer non-degenerate so the algorithm can still leave the classical solution."""
    _, x, _ = goemans_williamson(g, seed=seed)
    return np.where(np.asarray(x) == 1, 1 - eps, eps).astype(float)


def qp_relaxation(g: nx.Graph, eps: float = 0.25) -> np.ndarray:
    """Convex QP relaxation of the MaxCut QUBO (Egger et al. 2021): shift diagonal to make Q PSD, solve
    min c^T Q_psd c, c in [0,1]^n by projected L-BFGS-B. Clip to [eps, 1-eps] to keep mixer non-degenerate.

    NOTE (finding): for unweighted MaxCut this relaxation is degenerate. The QUBO is invariant under
    global bit flip, so the convex QP has its minimum at the symmetric point c_i = 1/2 for all i.
    Rounding it yields the trivial all-one-side partition (cut = 0) and the warm-started ansatz
    reduces exactly to the standard |+>^n QAOA, since RY(2 arcsin(sqrt(1/2))) = RY(pi/2). We keep it
    as a documented negative control and use gw_warm_start() for the real WS-QAOA arm."""
    from scipy.optimize import minimize
    nodes = list(g.nodes); idx = {v: i for i, v in enumerate(nodes)}; n = len(nodes)
    Q = np.zeros((n, n))
    for u, v, d in g.edges(data=True):
        w = d.get("weight", 1.0); i, j = idx[u], idx[v]
        Q[i, i] -= w; Q[j, j] -= w; Q[i, j] += w; Q[j, i] += w
    lam = np.linalg.eigvalsh(Q).min()
    Qp = Q - (lam - 1e-6) * np.eye(n) if lam < 0 else Q
    lin = np.diag(Q) - np.diag(Qp)  # keep objective equal on binary points: c_i^2 = c_i
    f = lambda c: c @ Qp @ c + lin @ c
    grad = lambda c: 2 * Qp @ c + lin
    r = minimize(f, np.full(n, 0.5), jac=grad, bounds=[(0, 1)] * n, method="L-BFGS-B")
    return np.clip(r.x, eps, 1 - eps)


def uniform_sampling_baseline(H, shots: int) -> dict:
    """Equal-budget control: `shots` bitstrings drawn uniformly at random (what a completely untrained sampler
    gives). From the full diagonal: P(one draw is optimal), the mean cut ratio of one draw, and the expected
    best-of-`shots` cut ratio, E[max of S iid draws] = sum_v v (F(v)^S - F(v^-)^S), computed exactly."""
    d = H.diagonal(); emin = d.min(); maxcut = -emin
    cuts = -d
    vals, counts = np.unique(cuts, return_counts=True)
    p = counts / counts.sum(); F = np.cumsum(p); F_prev = np.concatenate([[0.0], F[:-1]])
    e_best = float(np.sum(vals * (F ** shots - F_prev ** shots)))
    return {"p_optimal": float(np.mean(cuts == maxcut)), "mean_ratio": float(np.mean(cuts) / maxcut),
            "best_of_shots_ratio": e_best / maxcut, "n_optimal_bitstrings": int(np.sum(cuts == maxcut))}
