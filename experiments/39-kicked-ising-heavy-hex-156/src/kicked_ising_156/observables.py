"""Observables from Z-basis counts (qubit-ordered bitstrings, s[i] = logical qubit i) with shot standard errors, the
Clifford-point Z-stabiliser ("plaquette") checks from Stim, and two-point ZNE.

Named observables (README §2): z_bulk = ⟨Z_b⟩ on the bulk degree-3 qubit; m = M = (1/n) Σ_q ⟨Z_q⟩; z10 = ⟨Π Z⟩ on a
10-qubit path through b; z17 = ⟨Π Z⟩ on the 17-qubit BFS cluster around b. SEs: √((1 − v²)/S) for a ±1-valued
observable; for M the standard deviation of the per-shot magnetisation over √S (it includes the correlations)."""
from __future__ import annotations

import math

import numpy as np

from .device import ChipGraph

NAMES = ("z_bulk", "m", "z10", "z17")


def supports(cg: ChipGraph) -> dict[str, list[int]]:
    return {"z_bulk": [cg.bulk], "z10": list(cg.path10), "z17": list(cg.cluster17)}


def bits_from_counts(counts: dict[str, int], n: int) -> np.ndarray:
    keys = list(counts)
    arr = np.frombuffer("".join(keys).encode(), dtype=np.uint8).reshape(len(keys), -1)[:, :n] - 48
    reps = np.array([counts[k] for k in keys], dtype=np.int64)
    return np.repeat(arr.astype(np.int8), reps, axis=0)


def from_bits(B: np.ndarray, cg: ChipGraph, plaquettes: list[dict] | None = None) -> dict:
    S = B.shape[0]
    spin = 1 - 2 * B.astype(np.int64)                  # ±1
    z = spin.mean(axis=0)
    out = {"shots": int(S), "all_z": [float(v) for v in z]}
    zb = float(z[cg.bulk])
    out["z_bulk"] = zb
    out["se_z_bulk"] = math.sqrt(max(0.0, 1 - zb ** 2) / S)
    m_s = spin.mean(axis=1)
    out["m"] = float(m_s.mean())
    out["se_m"] = float(m_s.std(ddof=1) / math.sqrt(S)) if S > 1 else 0.0
    for name, sup in (("z10", cg.path10), ("z17", cg.cluster17)):
        v = float(np.prod(spin[:, sup], axis=1).mean())
        out[name] = v
        out[f"se_{name}"] = math.sqrt(max(0.0, 1 - v ** 2) / S)
    if plaquettes:
        vals = []
        per_shot = np.zeros(S)
        for p in plaquettes:
            par = np.prod(spin[:, p["support"]], axis=1) * p["sign"]
            vals.append(float(par.mean()))
            per_shot += par
        per_shot /= len(plaquettes)
        out["plaquettes"] = vals
        out["plaquette_mean"] = float(per_shot.mean())
        out["se_plaquette_mean"] = float(per_shot.std(ddof=1) / math.sqrt(S)) if S > 1 else 0.0
    return out


def from_counts(counts: dict[str, int], cg: ChipGraph, plaquettes: list[dict] | None = None) -> dict:
    return from_bits(bits_from_counts(counts, cg.n), cg, plaquettes)


def zne_linear(v1: float, se1: float, v3: float, se3: float, s1: float = 1.0, s3: float = 3.0) -> tuple[float, float]:
    """Two-point linear (= Richardson) extrapolation to zero noise from scales s1 < s3."""
    w1, w3 = s3 / (s3 - s1), -s1 / (s3 - s1)
    return w1 * v1 + w3 * v3, math.hypot(w1 * se1, w3 * se3)


# ---------------------------------------------------------------------- Clifford-point Z stabilisers
def z_stabilisers(cg: ChipGraph, theta: float, k: int, max_weight: int = 12) -> dict:
    """The Z-type stabiliser subgroup of the (Clifford) state after k steps: its dimension and a weight-reduced
    generating set; generators of weight ≤ max_weight are returned as checks {support, sign} (exact value = sign).
    For θ_h = π/2 on heavy-hex these are hexagon plaquettes (weight 6: the six degree-2 qubits of a hexagon) at even k,
    and there are none at k = 5: the Z-basis output is then exactly uniform."""
    import stim
    from .circuits import stim_circuit
    sim = stim.TableauSimulator()
    sim.do(stim_circuit(cg, theta, k, measure=False))
    rows = list(sim.canonical_stabilizers())
    n = cg.n
    M = np.array([[1 if p in (1, 2) else 0 for p in st] for st in rows], dtype=np.uint8)
    r = 0
    for c in range(n):
        piv = [i for i in range(r, len(rows)) if M[i, c]]
        if not piv:
            continue
        p = piv[0]
        if p != r:
            M[[r, p]] = M[[p, r]]
            rows[r], rows[p] = rows[p], rows[r]
        for i in range(len(rows)):
            if i != r and M[i, c]:
                M[i] ^= M[r]
                rows[i] = rows[i] * rows[r]
        r += 1
    zrows = rows[r:]
    S = [set(q for q in range(n) if st[q] != 0) for st in zrows]
    P = list(zrows)
    improved = True
    while improved:                                      # greedy weight reduction of the generators
        improved = False
        for i in range(len(S)):
            for j in range(len(S)):
                if i != j and len(S[i] ^ S[j]) < len(S[i]):
                    S[i] = S[i] ^ S[j]
                    P[i] = P[i] * P[j]
                    improved = True
    checks = []
    for s, p in sorted(zip(S, P), key=lambda t: (len(t[0]), sorted(t[0]))):
        sign = int(round(p.sign.real))
        if len(s) <= max_weight:
            checks.append({"support": sorted(int(q) for q in s), "sign": sign})
    return {"dimension": len(zrows), "weights": sorted(len(s) for s in S), "checks": checks}


def stim_exact(cg: ChipGraph, theta: float, k: int) -> dict:
    """Exact Clifford values of the named observables (each is 0 or ±1)."""
    import stim
    from .circuits import stim_circuit
    sim = stim.TableauSimulator()
    sim.do(stim_circuit(cg, theta, k, measure=False))
    n = cg.n

    def zs(sup):
        s = set(sup)
        return float(sim.peek_observable_expectation(stim.PauliString("".join("Z" if q in s else "_" for q in range(n)))))
    z = [zs([q]) for q in range(n)]
    return {"z_bulk": z[cg.bulk], "m": float(np.mean(z)), "z10": zs(cg.path10), "z17": zs(cg.cluster17), "all_z": z}
