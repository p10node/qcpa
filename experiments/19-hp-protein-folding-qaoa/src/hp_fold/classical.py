"""Classical baselines: exact DFS folding, simulated annealing on a diagonal objective,
random-restart hill climbing over self-avoiding conformations."""
from __future__ import annotations

import time
import numpy as np

from .hp import DIRS, OPPOSITE, n_qubits, bits_to_bonds, bonds_to_positions


# ------------------------------------------------------------------ exact DFS over conformations
def dfs_fold(seq: str) -> dict:
    """Exact minimum-energy self-avoiding walk by pruned depth-first enumeration.

    Same symmetry reduction as the encoding (b_1 = +x, b_2 in {+x, +y}), so the count of
    optimal conformations is directly comparable to the exhaustive bitstring enumeration.
    """
    t0 = time.perf_counter()
    N = len(seq)
    H = [i for i in range(N) if seq[i] == "H"]
    best = [0]          # best (most negative) energy found
    count = [0]
    nodes = [0]
    occupied: dict[tuple[int, int], int] = {(0, 0): 0}
    pos = [(0, 0)] * N
    # remaining-contact bound: an H bead can touch at most 2 not-yet-placed H beads
    def rec(i: int, bond_prev: int, energy: int):
        nodes[0] += 1
        if i == N:
            if energy < best[0]:
                best[0] = energy; count[0] = 1
            elif energy == best[0]:
                count[0] += 1
            return
        remaining_H = sum(1 for k in range(i, N) if seq[k] == "H")
        # every future contact touches an H bead with index >= i; such a bead has <= 2 free
        # lattice neighbours (3 for the chain end), so the gain is at most 2*remaining_H + 1
        if energy - (2 * remaining_H + 1) > best[0]:
            return
        choices = range(4) if i > 2 else ([0] if i == 1 else [0, 2])
        for d in choices:
            if i > 1 and d == OPPOSITE[bond_prev]:
                continue
            x, y = pos[i - 1]
            nx, ny = x + int(DIRS[d][0]), y + int(DIRS[d][1])
            if (nx, ny) in occupied:
                continue
            de = 0
            if seq[i] == "H":
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    j = occupied.get((nx + dx, ny + dy))
                    if j is not None and j <= i - 2 and seq[j] == "H":
                        de -= 1
            occupied[(nx, ny)] = i
            pos[i] = (nx, ny)
            rec(i + 1, d, energy + de)
            del occupied[(nx, ny)]
    rec(1, -1, 0)
    return {"E_min": float(best[0]), "n_optimal": int(count[0]), "nodes": int(nodes[0]),
            "time_s": time.perf_counter() - t0}


# ------------------------------------------------------------------ SA on a diagonal objective
def sa_diagonal(E: np.ndarray, n: int, num_reads: int = 200, sweeps: int | None = None,
                T0: float = 3.0, T1: float = 0.05, seed: int = 0) -> dict:
    """Metropolis SA over the 2^n bitstrings with single-bit-flip moves and a geometric schedule.

    O(1) energy lookup: flipping qubit q maps statevector index k -> k ^ (1 << (n-1-q)).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    sweeps = sweeps if sweeps is not None else 20 * n
    masks = 1 << np.arange(n - 1, -1, -1)
    idx = rng.integers(0, 1 << n, size=num_reads)
    e = E[idx].copy()
    best_idx = idx.copy()
    best_e = e.copy()
    for s in range(sweeps):
        T = T0 * (T1 / T0) ** (s / max(sweeps - 1, 1))
        for _ in range(n):
            q = rng.integers(0, n, size=num_reads)
            cand = idx ^ masks[q]
            ec = E[cand]
            acc = (ec <= e) | (rng.random(num_reads) < np.exp(-(ec - e) / T))
            idx = np.where(acc, cand, idx)
            e = np.where(acc, ec, e)
            imp = e < best_e
            best_idx = np.where(imp, idx, best_idx)
            best_e = np.where(imp, e, best_e)
    k = int(np.argmin(best_e))
    return {"best_energy": float(best_e[k]), "best_index": int(best_idx[k]),
            "reads": int(num_reads), "sweeps": int(sweeps),
            "time_s": time.perf_counter() - t0}


# ------------------------------------------------------------------ conformation-space hill climb
def _random_saw_bits(seq_len: int, rng: np.random.Generator, tries: int = 200) -> np.ndarray | None:
    """Random self-avoiding walk in the encoding's bit space (rejection + regrowth)."""
    N = seq_len
    n = n_qubits(N)
    for _ in range(tries):
        bits = rng.integers(0, 2, n).astype(np.uint8)
        bonds = bits_to_bonds(bits[None, :], N)
        pos = bonds_to_positions(bonds)[0]
        if len({tuple(p) for p in pos}) == N:
            return bits
    return None


def hill_climb(seq: str, E_true: np.ndarray, restarts: int = 50, seed: int = 0,
               max_steps: int = 200) -> dict:
    """Random-restart hill climb over conformations: 1-bit turn moves, only feasible walks
    accepted, strictly-improving HP energy. E_true is the exhaustive diagonal (inf = infeasible)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    N = len(seq)
    n = n_qubits(N)
    masks = 1 << np.arange(n - 1, -1, -1)
    best = np.inf
    hits = 0
    energies = []
    for _ in range(restarts):
        bits = _random_saw_bits(N, rng)
        if bits is None:
            continue
        k = int("".join(map(str, bits)), 2)
        e = E_true[k]
        for _ in range(max_steps):
            order = rng.permutation(n)
            moved = False
            for q in order:
                k2 = k ^ int(masks[q])
                if E_true[k2] < e:
                    k, e, moved = k2, E_true[k2], True
                    break
            if not moved:
                break
        energies.append(float(e))
        best = min(best, float(e))
    emin = float(E_true.min())
    hits = sum(1 for e in energies if e == emin)
    return {"best_energy": best, "mean_local_optimum": float(np.mean(energies)) if energies else None,
            "restarts": len(energies), "hit_rate": hits / len(energies) if energies else 0.0,
            "time_s": time.perf_counter() - t0}
