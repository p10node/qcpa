"""Noiseless Stim context: entanglement of the monitored state, deterministic fraction, the transition.

Entanglement of a pure stabilizer state on n qubits with generators g_1 … g_n (binary rows (x | z)):
S_A = rank_GF(2)(generators restricted to A) − |A| (bits; Fattal et al., quant-ph/0406168). For Clifford circuits
with Pauli measurements the unsigned stabilizer group — hence every entropy and the set of deterministic final bits —
does not depend on the measurement outcomes, so one simulated trajectory per circuit gives the exact numbers for every
shot of that circuit.

The transition sweep uses the same gate set (random 1q Cliffords + CZ brickwork) on a periodic chain run for
T = t_factor · n layers from |0…0⟩ and the tripartite mutual information of four quarters,
I3 = S_A + S_B + S_C − S_AB − S_BC − S_AC + S_ABC, whose curves for different n cross at p_c (Zabalo et al.,
PRB 101, 060301 (2020)). Li, Chen & Fisher (PRB 100, 134306 (2019)) and Gullans & Huse (PRX 10, 041020 (2020)) find
p_c ≈ 0.16 for brickworks of uniformly random TWO-qubit Cliffords; a CZ + random 1q Clifford brick is a smaller gate
set, so its p_c is measured here rather than assumed.
"""
from __future__ import annotations

import time

import numpy as np
import stim

from .model import Spec, make_spec, to_stim


def gf2_rank(M: np.ndarray) -> int:
    A = np.array(M, dtype=bool, copy=True)
    r = 0
    rows, cols = A.shape
    for c in range(cols):
        if r >= rows:
            break
        piv = np.flatnonzero(A[r:, c])
        if piv.size == 0:
            continue
        k = r + piv[0]
        if k != r:
            A[[r, k]] = A[[k, r]]
        mask = A[:, c].copy()
        mask[r] = False
        if mask.any():
            A[mask] ^= A[r]
        r += 1
    return r


def run_state(spec: Spec, seed: int = 0) -> stim.TableauSimulator:
    """The monitored state after T layers (mid-circuit measurements done with random outcomes, no final readout)."""
    sim = stim.TableauSimulator(seed=seed)
    sim.set_num_qubits(spec.n)
    sim.do(to_stim(spec, final=False))
    return sim


def stabilizer_matrix(sim: stim.TableauSimulator, n: int) -> tuple[np.ndarray, np.ndarray]:
    tab = sim.current_inverse_tableau().inverse()
    _, _, z2x, z2z, _, _ = tab.to_numpy()
    return z2x[:n, :n], z2z[:n, :n]


def entropy(X: np.ndarray, Z: np.ndarray, region) -> int:
    A = np.asarray(sorted(region), dtype=int)
    if A.size == 0 or A.size == X.shape[1]:
        return 0
    return gf2_rank(np.concatenate([X[:, A], Z[:, A]], axis=1)) - A.size


def state_metrics(spec: Spec, seed: int = 0, i3: bool = False, profile: bool = False) -> dict:
    sim = run_state(spec, seed)
    n = spec.n
    X, Z = stabilizer_matrix(sim, n)
    det = np.array([sim.peek_z(q) != 0 for q in range(n)])
    out = {"S_half": entropy(X, Z, range(n // 2)), "det_fraction": float(det.mean()),
           "S_profile": [entropy(X, Z, range(x)) for x in range(1, n)] if profile else None}
    if i3:
        q = n // 4
        A, B, C = range(0, q), range(q, 2 * q), range(2 * q, 3 * q)
        s = lambda *rs: entropy(X, Z, [i for r in rs for i in r])  # noqa: E731
        out["I3"] = s(A) + s(B) + s(C) - s(A, B) - s(B, C) - s(A, C) + s(A, B, C)
    return out


def device_context(ns, ps, Ts, reals: int, seed: int = 0) -> dict:
    """Mean ± SE over `reals` realisations of S_half and the deterministic final-bit fraction for the device family
    (open chain), at every (n, p, T)."""
    rows = []
    for n in ns:
        for p in ps:
            for T in Ts:
                S, D = [], []
                for r in range(reals):
                    m = state_metrics(make_spec(n, p, T, seed=seed, real=r))
                    S.append(m["S_half"])
                    D.append(m["det_fraction"])
                S, D = np.array(S, float), np.array(D, float)
                rows.append({"n": n, "p": p, "T": T, "reals": reals, "S_half_mean": float(S.mean()),
                             "S_half_se": float(S.std(ddof=1) / np.sqrt(reals)) if reals > 1 else None,
                             "det_fraction_mean": float(D.mean()),
                             "det_fraction_se": float(D.std(ddof=1) / np.sqrt(reals)) if reals > 1 else None})
    return {"rows": rows}


def transition_sweep(ns, ps, reals, t_factor: int = 2, seed: int = 0) -> dict:
    """Steady-state S_half / n and I3 on periodic chains, mean ± SE over realisations (int, or {n: reals});
    p_c from I3 crossings of consecutive sizes."""
    rows, t0 = [], time.perf_counter()
    for n in ns:
        R = reals[n] if isinstance(reals, dict) else reals
        for p in ps:
            S, I = [], []
            for r in range(R):
                spec = make_spec(n, p, t_factor * n, seed=seed + 1000, real=r, pbc=True)
                m = state_metrics(spec, seed=r, i3=True)
                S.append(m["S_half"])
                I.append(m["I3"])
            S, I = np.array(S, float), np.array(I, float)
            rows.append({"n": n, "p": p, "T": t_factor * n, "reals": R,
                         "S_half_mean": float(S.mean()), "S_half_se": float(S.std(ddof=1) / np.sqrt(R)),
                         "I3_mean": float(I.mean()), "I3_se": float(I.std(ddof=1) / np.sqrt(R))})
    crossings = []
    for a, b in zip(ns[:-1], ns[1:]):
        ya = np.array([r["I3_mean"] for r in rows if r["n"] == a])
        yb = np.array([r["I3_mean"] for r in rows if r["n"] == b])
        d = yb - ya                      # below p_c the larger chain has more negative I3 → d < 0; above, d → 0+
        pc = None
        for i in range(len(ps) - 1):
            if d[i] < 0 <= d[i + 1] or d[i] <= 0 < d[i + 1]:
                pc = float(ps[i] - d[i] * (ps[i + 1] - ps[i]) / (d[i + 1] - d[i]))
                break
        crossings.append({"n_pair": [a, b], "p_c": pc})
    return {"rows": rows, "crossings": crossings, "wall_s": round(time.perf_counter() - t0, 2), "t_factor": t_factor,
            "pbc": True}
