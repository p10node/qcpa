"""Classical subspace builders at equal subspace size (no samples): the strongest cheap classical competitors.

* `bfs_order`: local-move (Lanczos-like) expansion — start from the lowest-diagonal configuration(s), add every
  configuration reachable by one off-diagonal move of H, repeat (k-th shell = configurations at k moves); the last
  shell is truncated at random. This is the support of the Krylov space {ψ, Hψ, H²ψ, …} built classically.
* `cipsi_order`: selected CI (CIPSI-like; Huron, Malrieu & Rancurel 1973): diagonalise in the current set, score every
  outside neighbour by its Epstein–Nesbet second-order energy |⟨e|H|ψ⟩|² / |E − H_ee|, add the best ones (the set
  doubles per iteration), repeat. Deterministic.
Both return an ordering, so the subspace of size K is the first K entries."""
from __future__ import annotations

import numpy as np

from .models import U64, SpinModel, neel_config
from .subspace import lowest, projected_hamiltonian


def seed_configs(model: SpinModel) -> np.ndarray:
    """Lowest-diagonal-energy configurations among the obvious product states (Néel pair for XXZ, |0…0⟩ for TFIM)."""
    if model.kind == "xxz":
        a = neel_config(model)
        b = a ^ int(model.full)
        cand = np.array([a, b], dtype=U64)
        cand = cand[model.sector_ok(cand)]
        if cand.size == 0:
            raise ValueError("Néel configuration not in the sector")
        return model.canon(cand)
    return model.canon(np.array([0], dtype=U64))


def _neighbours(model: SpinModel, S: np.ndarray):
    T, C = model.offdiag(S)
    if model.z2:
        T = model.canon(T)
    keep = C != 0
    return T, C, keep


def bfs_order(model: SpinModel, K_max: int, rng: np.random.Generator) -> np.ndarray:
    order = list(np.unique(seed_configs(model)))
    seen = set(int(v) for v in order)
    frontier = np.array(order, dtype=U64)
    while len(order) < K_max and frontier.size:
        T, _, keep = _neighbours(model, frontier)
        new = np.unique(T[keep])
        new = np.array([v for v in new if int(v) not in seen], dtype=U64)
        if new.size == 0:
            break
        rng.shuffle(new)
        take = new[: K_max - len(order)]
        order.extend(take)
        seen.update(int(v) for v in take)
        frontier = new
    return np.array(order, dtype=U64)


def cipsi_order(model: SpinModel, K_max: int, min_add: int = 8) -> np.ndarray:
    S = np.unique(seed_configs(model))
    order = list(S)
    while len(order) < K_max:
        Ssorted = np.sort(np.array(order, dtype=U64))
        H = projected_hamiltonian(model, Ssorted)
        E, c = lowest(H)
        T, C, keep = _neighbours(model, Ssorted)
        idx = np.minimum(np.searchsorted(Ssorted, T), Ssorted.size - 1)
        outside = keep & (Ssorted[idx] != T)
        if not outside.any():
            break
        rows = np.broadcast_to(np.arange(Ssorted.size)[:, None], T.shape)[outside]
        tgt = T[outside]
        contrib = C[outside] * c[rows]
        u, inv = np.unique(tgt, return_inverse=True)
        num = np.bincount(inv, weights=contrib, minlength=u.size)
        den = np.abs(E - model.diagonal(u))
        score = num ** 2 / np.maximum(den, 1e-3)
        m = min(max(len(order), min_add), K_max - len(order))
        top = np.argsort(-score, kind="stable")[:m]
        order.extend(u[top])
    return np.array(order[:K_max], dtype=U64)
