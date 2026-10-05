"""Scoring of sampler outputs (raw vs repaired, real objective vs QUBO energy) and the 2^n enumeration audit."""
from __future__ import annotations
import numpy as np


def score_samples(inst, samples: np.ndarray, energies: np.ndarray, opt: float, e_opt: float, rng) -> dict:
    """samples (R, n) raw bit vectors. Returns
    p_feasible_raw   fraction of raw samples satisfying the real constraints,
    ratio_raw        best real-objective ratio among raw-feasible samples (None if no sample is feasible),
    ratio_repaired   best ratio after the family's repair (every sample repaired),
    mean_ratio_repaired  mean over samples of the repaired ratio,
    energy_ratio     QUBO ground energy vs the lowest sampled QUBO energy (penalty-landscape view),
    p_opt_repaired   fraction of samples that are optimal after repair."""
    feas = np.array([inst.feasible(x) for x in samples])
    better = min if inst.sense == "min" else max
    raw = [inst.raw_objective(x) for x, f in zip(samples, feas) if f]
    rep = np.array([inst.objective(inst.repair(x, rng)) for x in samples])
    rep_ratio = np.array([inst.ratio(v, opt) for v in rep])
    e_best = float(np.min(energies))
    return {
        "p_feasible_raw": float(feas.mean()),
        "ratio_raw": inst.ratio(better(raw), opt) if raw else None,
        "ratio_repaired": inst.ratio(better(rep), opt),
        "mean_ratio_repaired": float(rep_ratio.mean()),
        "p_opt_repaired": float(np.mean(np.isclose(rep_ratio, 1.0))),
        "energy_ratio": inst.energy_ratio(e_best, e_opt),
        "best_energy": e_best,
        "energy_below_opt": bool(e_best < e_opt - 1e-9),               # would reveal an encoding bug
    }


def audit(inst, opt: float, max_qubits: int = 20) -> dict | None:
    """Enumerate all 2^n QUBO states: is the global minimiser feasible and optimal? Is the penalty zero exactly on
    feasible states (for the slack encoding: on feasible x with the matching slack bits)?"""
    n = inst.n_qubits
    if n > max_qubits:
        return None
    Q = np.asarray(inst.qubo.Q, float)
    idx = np.arange(2 ** n, dtype=np.int64)
    X = ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int8)
    Xf = X.astype(float); E = np.sum((Xf @ Q) * Xf, axis=1) + inst.qubo.offset
    emin = float(E.min()); argmins = np.flatnonzero(np.abs(E - emin) < 1e-9)
    feas_min = [inst.feasible(X[k]) for k in argmins]
    opt_min = [f and np.isclose(inst.raw_objective(X[k]), opt) for k, f in zip(argmins, feas_min)]
    feas_all = inst.feasible_batch(X)
    pen = inst.penalty_batch(X)
    zero_pen = np.isclose(pen, 0.0)
    return {
        "name": inst.name, "family": inst.family, "n_qubits": n, "opt": opt, "ground_energy": emin,
        "ground_energy_equals_opt": bool(np.isclose(emin, opt if inst.sense == "min" else -opt)),
        "n_minimisers": int(len(argmins)), "all_minimisers_feasible": bool(all(feas_min)),
        "all_minimisers_optimal": bool(all(opt_min)),
        "zero_penalty_implies_feasible": bool(np.all(feas_all[zero_pen])),
        "fraction_states_feasible": float(feas_all.mean()),
        "fraction_states_zero_penalty": float(zero_pen.mean()),
    }


def paired_diff(a, b, seed: int = 0):
    """Mean of a - b over paired instances with a bootstrap 95 % CI (qcore.stats.bootstrap_ci)."""
    from qcore.stats import bootstrap_ci
    d = np.asarray(a, float) - np.asarray(b, float)
    m, lo, hi = bootstrap_ci(d, seed=seed)
    return {"mean": m, "lo": lo, "hi": hi, "n": int(len(d)), "wins": int(np.sum(d > 1e-9)), "losses": int(np.sum(d < -1e-9)),
            "ties": int(np.sum(np.abs(d) <= 1e-9))}
