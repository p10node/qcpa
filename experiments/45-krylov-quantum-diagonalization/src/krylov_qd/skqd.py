"""SKQD post-processing and the equal-subspace-size comparison of sample sources ("arms").

An arm is a pool of raw computational-basis shots (uint64 configurations, see models.py). Its subspace of size K is
the first K distinct configurations, after the symmetry filter (XXZ: Hamming weight) and canonicalisation (TFIM: flip
representative), of a random ordering of its shots. Replicates: fixed pools (device, fake rehearsal) are re-ordered
(subsampling CI); classical arms are re-drawn (sampling CI). Every subspace energy is a variational upper bound on E_0,
so a lower energy at equal K is a better subspace whatever produced it.

Sample-quality numbers per arm: fraction of shots in the right sector (Wilson CI), distinct in-sector configurations,
ground-state weight captured W = Σ_{x ∈ S} |⟨x|ψ_0⟩|² (TFIM: over both members of each orbit), and the ground-state
cross-entropy ratio  XEB_gs = E_shots[p_0(x)] / Σ_x p_0(x)²  (1 for an ideal ground-state sampler, ≈ 0 for uniform)."""
from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np

from .heuristic import bfs_order, cipsi_order
from .models import U64, SpinModel
from .states import DenseState
from .subspace import (basis_from, distinct_in_order, lowest, occupations, projected_hamiltonian,
                       recover_configurations, subspace_energy)

SIZES = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def gs_prob(model: SpinModel, gs, x: np.ndarray) -> np.ndarray:
    """Ground-state probability of raw configurations. TFIM: of the flip-symmetrised state, (p(x) + p(x̄)) / 2 —
    DMRG may return one of the two quasi-degenerate symmetry-broken states in the ordered phase (h < 1), whose
    symmetric combination is the P = +1 ground state (cross terms vanish when the two have disjoint support)."""
    x = np.asarray(x, dtype=U64)
    if model.z2:
        return 0.5 * (gs.prob(x) + gs.prob(x ^ model.full))
    return gs.prob(x)


def gs_sum_p2(gs, rng: np.random.Generator, M: int = 20000, model: SpinModel | None = None) -> float:
    """Σ_x p0(x)² (of the symmetrised distribution for a Z2 model), exact for a dense state, sampled for an MPS."""
    if model is not None and model.z2:
        x = gs.sample(M, rng) if not isinstance(gs, DenseState) else gs.configs
        if isinstance(gs, DenseState):
            return float(np.sum(gs_prob(model, gs, x) * gs.p))      # = Σ p_sym² when the dense state is symmetric
        flip = rng.random(M) < 0.5
        x = np.where(flip, x ^ model.full, x)
        return float(np.mean(gs_prob(model, gs, x)))
    if isinstance(gs, DenseState):
        return gs.sum_p2()
    return float(np.mean(gs.prob(gs.sample(M, rng))))


def sample_quality(model: SpinModel, pool: np.ndarray, gs=None, sum_p2: float | None = None) -> dict:
    pool = np.asarray(pool, dtype=U64)
    ok = model.sector_ok(pool)
    k = int(ok.sum())
    distinct = np.unique(model.canon(pool[ok]))
    out = {"shots": int(pool.size), "in_sector": k / max(1, pool.size), "in_sector_ci": wilson(k, pool.size),
           "distinct_in_sector": int(distinct.size), "distinct_raw": int(np.unique(pool).size)}
    if gs is not None:
        W = gs.prob(distinct).sum()
        if model.z2:
            W += gs.prob(distinct ^ model.full).sum()
        out["gs_weight_captured"] = float(W)
        if sum_p2:
            p = gs_prob(model, gs, pool)
            out["gs_xeb"] = float(p.mean() / sum_p2)
            out["gs_xeb_se"] = float(p.std(ddof=1) / math.sqrt(pool.size) / sum_p2) if pool.size > 1 else None
    return out


def _err(E: float, E0: float) -> float:
    return float(E - E0)


def curve(model: SpinModel, replicates: list[np.ndarray], sizes: list[int], E0: float) -> dict:
    """E(first K distinct prepared configs) − E0 for each replicate ordering; median and 95 % percentile band."""
    seqs = [distinct_in_order(model.prepare(r)) for r in replicates]
    out = {"sizes": [], "median": [], "lo": [], "hi": [], "n_rep": []}
    for K in sizes:
        errs = [_err(subspace_energy(model, s[:K], prepared=True), E0) for s in seqs if s.size >= K]
        out["sizes"].append(int(K))
        out["n_rep"].append(len(errs))
        if errs:
            out["median"].append(float(np.median(errs)))
            out["lo"].append(float(np.percentile(errs, 2.5)))
            out["hi"].append(float(np.percentile(errs, 97.5)))
        else:
            out["median"].append(None); out["lo"].append(None); out["hi"].append(None)
    out["available"] = [int(s.size) for s in seqs]
    return out


def full_pool_energy(model: SpinModel, pool: np.ndarray, E0: float) -> dict:
    E, basis, v = subspace_energy(model, pool, return_vec=True)
    return {"E": float(E), "err": _err(E, E0), "rel_err": _err(E, E0) / abs(E0), "dim": int(basis.size)}, basis, v


def order_curve(model: SpinModel, order: np.ndarray, sizes: list[int], E0: float) -> dict:
    out = {"sizes": [], "err": []}
    for K in sizes:
        if order.size >= K:
            out["sizes"].append(int(K))
            out["err"].append(_err(subspace_energy(model, order[:K], prepared=True), E0))
    return out


def oracle_order(model: SpinModel, gs: DenseState) -> np.ndarray:
    """Configurations by decreasing ground-state weight (per orbit for TFIM): the best K-subspace a sampler could hope
    for (not exactly optimal, but the standard 'ideal truncation' ceiling)."""
    c = model.canon(gs.configs)
    u, inv = np.unique(c, return_inverse=True)
    w = np.bincount(inv, weights=gs.p, minlength=u.size)
    return u[np.argsort(-w, kind="stable")]


def compare_arms(model: SpinModel, E0: float, arms: dict[str, dict], sizes: list[int], B: int, seed: int,
                 gs=None, sum_p2: float | None = None, heuristics: bool = True, recover: bool = True,
                 log: Callable[[str], None] | None = None) -> dict:
    """arms: name → {"pool": raw shots (fixed; replicates = re-orderings)} or {"draw": fn(rng) → raw shots}.
    Returns sample quality, the full-pool subspace energy and the equal-K curve for each arm (+ '+rec' variants
    with configuration recovery for XXZ arms that leave the sector), and the classical BFS / CIPSI / oracle orders."""
    rng = np.random.default_rng(seed)
    res: dict = {"E0": E0, "B": B, "arms": {}, "classical": {}}
    pools0 = {name: np.asarray(spec["pool"] if "pool" in spec else spec["draw"](rng), dtype=U64)
              for name, spec in arms.items()}
    quality = {name: sample_quality(model, p, gs, sum_p2) for name, p in pools0.items()}
    # common size: every sampled arm reaches it (95 % of the smallest distinct count, so re-drawn replicates do too)
    K_common = int(0.95 * min(q["distinct_in_sector"] for q in quality.values()))
    sizes = sorted(set(list(sizes) + ([K_common] if K_common >= 2 else [])))
    res.update({"sizes": list(map(int, sizes)), "K_common": K_common})
    for name, spec in arms.items():
        t0 = time.perf_counter()
        pool0, q = pools0[name], quality[name]
        reps = [rng.permutation(pool0) if "pool" in spec or b == 0 else rng.permutation(spec["draw"](rng))
                for b in range(B)]
        full, basis, v = full_pool_energy(model, pool0, E0)
        r = {"quality": q, "full_pool": full, "curve": curve(model, reps, sizes, E0), "kind": "fixed" if "pool" in spec else "redrawn"}
        res["arms"][name] = r
        if recover and model.kind == "xxz" and q["in_sector"] < 1.0 and basis.size and not name.startswith("gs_"):
            occ = occupations(model, basis, v)
            rec0 = recover_configurations(model, pool0, occ, rng)
            rreps = [recover_configurations(model, x, occ, rng) for x in reps]
            fr, _, _ = full_pool_energy(model, rec0, E0)
            res["arms"][name + "+rec"] = {"quality": sample_quality(model, rec0, gs, sum_p2), "full_pool": fr,
                                          "curve": curve(model, rreps, sizes, E0), "kind": r["kind"],
                                          "occupation_spread": float(np.ptp(occ))}
        if log:
            log(f"      arm {name:14s} in-sector {q['in_sector']:.3f} distinct {q['distinct_in_sector']:6d} "
                f"W {q.get('gs_weight_captured', float('nan')):.3f} XEB_gs {q.get('gs_xeb', float('nan')):.3f}  "
                f"full-pool ΔE {full['err']:.4g} (dim {full['dim']})  [{time.perf_counter() - t0:.1f} s]")
    if heuristics:
        K_max = max(sizes)
        t0 = time.perf_counter()
        res["classical"]["cipsi"] = order_curve(model, cipsi_order(model, K_max), sizes, E0)
        res["classical"]["bfs"] = order_curve(model, bfs_order(model, K_max, np.random.default_rng(seed + 1)), sizes, E0)
        if isinstance(gs, DenseState):
            res["classical"]["oracle_topK"] = order_curve(model, oracle_order(model, gs), sizes, E0)
        if log:
            log(f"      classical orders (CIPSI, BFS{', oracle' if isinstance(gs, DenseState) else ''}) "
                f"[{time.perf_counter() - t0:.1f} s]")
    return res


def sizes_for(available: int, extra: list[int] | None = None, cap: int = 16384) -> list[int]:
    s = [k for k in SIZES if k <= min(available, cap)]
    s += [int(e) for e in (extra or []) if 0 < e <= min(available, cap)]
    return sorted(set(s))


def headline_at(res: dict, K: int) -> dict:
    """Energy error of every arm and classical order at subspace size K (None where unavailable)."""
    out = {}
    for name, r in res["arms"].items():
        c = r["curve"]
        if K in c["sizes"]:
            i = c["sizes"].index(K)
            out[name] = {"median": c["median"][i], "lo": c["lo"][i], "hi": c["hi"][i]}
    for name, c in res["classical"].items():
        if K in c["sizes"]:
            out[name] = {"median": c["err"][c["sizes"].index(K)]}
    return out
