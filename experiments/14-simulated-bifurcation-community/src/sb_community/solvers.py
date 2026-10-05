"""Solvers for the bipartition objective F(s) = sum_{i<j} J_ij s_i s_j, s in {+1,-1}^n
(J symmetric, zero diagonal -- see modularity.py for how J relates to modularity Q).

Implements:
  (a)/(b)/(c) adiabatic / ballistic / discrete simulated bifurcation (SB), vectorised over
      R parallel trajectories, following Goto, Tatsumura, Dixon, Sci. Adv. 5, eaav2372 (2019)
      [arXiv:1902.09979] for aSB and Goto et al., Sci. Adv. 7, eabe7953 (2021)
      [arXiv:2010.11574] for the ballistic/discrete variants.
  (d) simulated annealing: dwave-neal via qcore.qubo.QUBO.solve_sa, and an independent numpy
      spin-flip Metropolis SA.
  (e) networkx Louvain / greedy-modularity wrappers.
  (f) spectral bisection: sign of the eigenvector of J for its largest eigenvalue (Newman 2006's
      "leading eigenvector" method; loosely called the "Fiedler vector of B" in some references,
      even though the classical Fiedler vector is defined from the graph Laplacian, not B).
  (g) exact brute force (n <= 24, guarded at 20 by the caller per spec).
  NMI helper against planted ground truth.
"""
from __future__ import annotations
import itertools
import numpy as np
import networkx as nx

from .modularity import coupling_matrix, modularity_of_spins


# --------------------------------------------------------------------- simulated bifurcation
def sb_maximize(J: np.ndarray, variant: str = "dSB", R: int = 32, n_steps: int = 1000,
                 dt: float = 0.25, seed: int = 0, a0: float = 1.0, x0_scale: float = 0.1):
    """Batched SB maximising F(s) = sum_{i<j} J_ij s_i s_j = 1/2 s^T J s (J zero-diag, symmetric).

    variant: 'aSB' (quartic confinement, Goto 2019), 'bSB' (hard wall, continuous coupling),
    'dSB' (hard wall, sign-discretised coupling) -- both from Goto et al. 2021.
    Linear pumping schedule a(t) = a0 * t / n_steps, symplectic Euler integration.
    c0 = 0.5 / (sqrt(N) * sqrt(mean(J**2)))  as in the experiment spec / common SB practice.

    Returns dict with best_s (N,), best_obj (float), all_s (R,N), all_obj (R,), n_success
    (trajectories tied with the batch's own best, for a same-run success-probability estimate).
    """
    variant = variant.upper()
    if variant not in ("ASB", "BSB", "DSB"):
        raise ValueError(f"unknown SB variant {variant!r}")
    n = J.shape[0]
    rng = np.random.default_rng(seed)
    mean_j2 = float(np.mean(J ** 2)) if np.any(J) else 1.0
    c0 = 0.5 / (np.sqrt(n) * np.sqrt(mean_j2)) if mean_j2 > 0 else 0.5 / np.sqrt(n)

    x = rng.uniform(-x0_scale, x0_scale, size=(R, n))
    y = rng.uniform(-x0_scale, x0_scale, size=(R, n))
    Jt = J.T  # symmetric, kept explicit for clarity of the (R,n) @ (n,n) contraction

    for step in range(n_steps):
        at = a0 * (step / n_steps)
        if variant == "ASB":
            coupling = x @ Jt
            dy = (at - a0) * x - x ** 3 + c0 * coupling
            y = y + dt * dy
            x = x + dt * a0 * y
        else:
            coupling = (np.sign(x) if variant == "DSB" else x) @ Jt
            dy = (at - a0) * x + c0 * coupling
            y = y + dt * dy
            x = x + dt * a0 * y
            mask = np.abs(x) > 1.0
            x = np.clip(x, -1.0, 1.0)
            y = np.where(mask, 0.0, y)

    s_all = np.sign(x)
    s_all[s_all == 0] = 1.0
    obj_all = 0.5 * np.einsum("ri,ij,rj->r", s_all, J, s_all)
    best_idx = int(np.argmax(obj_all))
    best_obj = float(obj_all[best_idx])
    n_success = int(np.sum(obj_all >= best_obj - 1e-9))
    return {"best_s": s_all[best_idx].copy(), "best_obj": best_obj, "all_s": s_all,
            "all_obj": obj_all, "n_success": n_success, "R": R, "c0": c0}


# --------------------------------------------------------------------- classical baselines
def spin_sa_maximize(J: np.ndarray, num_reads: int = 10, sweeps: int = 1000, seed: int = 0,
                      T0: float = 2.0, T1: float = 0.02):
    """Independent numpy Metropolis SA directly on the spin objective F(s)=sum_{i<j}J_ij s_i s_j.
    Maintains the local field h = J @ s and updates it incrementally in O(n) per flip."""
    rng = np.random.default_rng(seed)
    n = J.shape[0]
    best_obj, best_s = -np.inf, None
    for _ in range(num_reads):
        s = rng.choice([-1.0, 1.0], size=n)
        field = J @ s  # field[i] = sum_j J_ij s_j
        obj = 0.5 * float(s @ field)
        for sweep in range(sweeps):
            T = T0 * (T1 / T0) ** (sweep / max(1, sweeps - 1))
            for i in rng.permutation(n):
                d_obj = -2.0 * s[i] * field[i]  # change in F if s_i flips
                if d_obj > 0 or rng.random() < np.exp(d_obj / max(T, 1e-12)):
                    s[i] = -s[i]
                    field += 2.0 * s[i] * J[:, i]
                    obj += d_obj
        if obj > best_obj:
            best_obj, best_s = obj, s.copy()
    return {"best_s": best_s, "best_obj": float(best_obj)}


def sa_neal_maximize(J: np.ndarray, num_reads: int = 100, seed: int = 0):
    """Simulated annealing via dwave-neal (falls back to qcore's numpy SA if not installed),
    routed through qcore.qubo.QUBO on the x in {0,1} encoding (s = 1 - 2x)."""
    from .modularity import modularity_qubo_from_J
    qubo = modularity_qubo_from_J(J)
    energy, x = qubo.solve_sa(num_reads=num_reads, seed=seed)
    s = 1 - 2 * np.asarray(x, float)
    obj = 0.5 * float(s @ J @ s)
    return {"best_s": s, "best_obj": obj}


def spectral_bisection(J: np.ndarray):
    """Sign of the eigenvector of J for its largest eigenvalue (Newman 2006 leading-eigenvector
    method applied to the coupling matrix J = B/2m; classical warm start / baseline)."""
    n = J.shape[0]
    if n < 2:
        return {"best_s": np.ones(n), "best_obj": 0.0}
    w, V = np.linalg.eigh(J)
    v = V[:, -1]
    s = np.sign(v)
    s[s == 0] = 1.0
    obj = 0.5 * float(s @ J @ s)
    return {"best_s": s, "best_obj": obj}


def brute_force_maximize(J: np.ndarray):
    """Exact optimum by enumeration (n <= ~20; s and -s are equivalent so we fix s_0 = +1)."""
    n = J.shape[0]
    if n > 24:
        raise ValueError("brute force limited to n <= 24")
    best_obj, best_s = -np.inf, None
    for bits in itertools.product([1.0, -1.0], repeat=n - 1):
        s = np.array((1.0,) + bits)
        obj = 0.5 * float(s @ J @ s)
        if obj > best_obj:
            best_obj, best_s = obj, s
    return {"best_s": best_s, "best_obj": float(best_obj)}


# --------------------------------------------------------------------- networkx baselines
def louvain(graph: nx.Graph, seed: int = 0) -> list[list]:
    return [list(c) for c in nx.community.louvain_communities(graph, weight="weight", seed=seed)]


def greedy_modularity(graph: nx.Graph) -> list[list]:
    return [list(c) for c in nx.community.greedy_modularity_communities(graph, weight="weight")]


# --------------------------------------------------------------------- metrics
def nmi(labels_true, labels_pred) -> float:
    from sklearn.metrics import normalized_mutual_info_score
    return float(normalized_mutual_info_score(labels_true, labels_pred))


# --------------------------------------------------------------------- implicit-coupling SB for large graphs
def sb_maximize_implicit(matvec, n: int, variant: str = "dSB", R: int = 8, n_steps: int = 1000, dt: float = 0.25,
                         seed: int = 0, a0: float = 1.0, c0: float | None = None, x0_scale: float = 0.1):
    """Batched dSB/bSB with the coupling applied through `matvec(X) -> X @ J^T` for an (R, n) batch, so the dense
    modularity coupling J is never formed: J s = (A s - k (k·s) / 2m) / 2m costs O(m + n) per trajectory with a
    sparse adjacency A. `c0` should be 0.5 / (sqrt(n) * rms(J)) as in `sb_maximize`; run.py computes rms(J) from
    ||B||_F in closed form. When `c0` is None it is estimated from the matvec itself: for Z with i.i.d. N(0, 1)
    entries E||J z||^2 = ||J||_F^2, so rms(J) = ||J||_F / n is read off R random probes (one extra matvec)."""
    variant = variant.upper()
    rng = np.random.default_rng(seed)
    x = rng.uniform(-x0_scale, x0_scale, size=(R, n)); y = rng.uniform(-x0_scale, x0_scale, size=(R, n))
    if c0 is None:
        Z = rng.standard_normal(size=(R, n))
        frob2 = float(np.mean(np.sum(matvec(Z) ** 2, axis=1)))
        c0 = 0.5 / (np.sqrt(n) * np.sqrt(frob2) / n) if frob2 > 0 else 0.5 / np.sqrt(n)
    for step in range(n_steps):
        at = a0 * (step / n_steps)
        coupling = matvec(np.sign(x) if variant == "DSB" else x)
        y = y + dt * ((at - a0) * x + c0 * coupling); x = x + dt * a0 * y
        mask = np.abs(x) > 1.0; x = np.clip(x, -1.0, 1.0); y = np.where(mask, 0.0, y)
    s = np.sign(x); s[s == 0] = 1.0
    return s
