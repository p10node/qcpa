"""Turning device / rehearsal results into the observables of the showdown (⟨Z_b⟩, M, W10, stabilizer) with SEs."""
from __future__ import annotations

import math

import numpy as np

from .circuits import support_of
from .lattices import Lattice
from .predict import extrapolate_linear


def estimator_point(lat: Lattice, names: list[str], evs, stds, extra: dict | None = None) -> dict:
    """Estimator results (one ⟨O⟩ ± std per observable, qcore order of `names`) -> the four showdown observables.
    M's SE assumes independent single-qubit estimates (the Estimator returns no covariances); the fully correlated
    upper bound Σ std / n is recorded too."""
    n = lat.n
    evs, stds = np.asarray(evs, float), np.asarray(stds, float)
    idx = {nm: i for i, nm in enumerate(names)}
    out = {"zb": {"value": float(evs[lat.bulk]), "se": float(stds[lat.bulk])},
           "m": {"value": float(evs[:n].mean()), "se": float(math.sqrt(np.sum(stds[:n] ** 2)) / n),
                 "se_upper_correlated": float(np.sum(stds[:n]) / n)},
           "w10": {"value": float(evs[idx["w10"]]), "se": float(stds[idx["w10"]])}}
    if "stab" in idx:
        out["stab"] = {"value": float(evs[idx["stab"]]), "se": float(stds[idx["stab"]])}
    nf = (extra or {}).get("evs_noise_factors")
    if nf is not None:
        a = np.asarray(nf, float)
        if a.ndim == 2 and a.shape[0] == len(names):
            out["zb"]["noise_factor_values"] = a[lat.bulk].tolist()
            out["m"]["noise_factor_values"] = a[:n].mean(axis=0).tolist()
            out["w10"]["noise_factor_values"] = a[idx["w10"]].tolist()
            if "stab" in idx:
                out["stab"]["noise_factor_values"] = a[idx["stab"]].tolist()
    ex = (extra or {}).get("evs_extrapolated")             # (n_obs, n_extrapolators, [0, *noise_factors])
    if ex is not None:
        a = np.asarray(ex, float)
        if a.ndim == 3 and a.shape[0] == len(names):
            out["zb"]["extrapolated_at_0"] = a[lat.bulk, :, 0].tolist()
            out["m"]["extrapolated_at_0"] = a[:n, :, 0].mean(axis=0).tolist()
            out["w10"]["extrapolated_at_0"] = a[idx["w10"], :, 0].tolist()
            if "stab" in idx:
                out["stab"]["extrapolated_at_0"] = a[idx["stab"], :, 0].tolist()
    return out


def readout_rates(c0: dict | None, c1: dict | None) -> dict | None:
    """Per-qubit flip rates from the all-|0⟩ and all-|1⟩ calibration counts (qubit-ordered bitstrings):
    e0[q] = P(read 1 | prepared 0), e1[q] = P(read 0 | prepared 1); α = e1 − e0, β = 1 − e0 − e1."""
    if not c0 or not c1:
        return None

    def ones(c):
        S = sum(c.values())
        n = len(next(iter(c)))
        f = np.zeros(n)
        for s, k in c.items():
            f += k * (np.frombuffer(s.encode(), dtype=np.uint8).astype(np.int64) - 48)
        return f / S
    e0 = ones(c0)
    e1 = 1.0 - ones(c1)
    return {"e0": e0.tolist(), "e1": e1.tolist(), "alpha": (e1 - e0).tolist(), "beta": (1 - e0 - e1).tolist()}


def counts_matrix(counts: dict) -> tuple[np.ndarray, np.ndarray]:
    keys = list(counts)
    B = np.array([np.frombuffer(k.encode(), dtype=np.uint8).astype(np.int64) - 48 for k in keys], dtype=np.int8)
    return B, np.array([counts[k] for k in keys], dtype=float)


def mitigated_estimates(counts: dict, strings: list[str], names: list[str], n: int, bulk: int, ro: dict | None) -> dict:
    """Readout-inverted estimates from counts: every shot's ±1 outcome of qubit q becomes z̃ = ((−1)^m − α_q)/β_q, which
    is unbiased for ⟨Z_q⟩ under uncorrelated readout error, and a Z string is the shot-wise product of its z̃'s. SEs from
    the shot-wise sample variance."""
    B, c = counts_matrix(counts)
    S = c.sum()
    z = 1.0 - 2.0 * B
    if ro is not None:
        z = (z - np.asarray(ro["alpha"])[None, :]) / np.asarray(ro["beta"])[None, :]

    def stat(v):
        m = float(np.sum(c * v) / S)
        var = float(np.sum(c * v ** 2) / S - m ** 2)
        return m, math.sqrt(max(var, 0.0) / S)
    out = {}
    out["zb"] = stat(z[:, bulk])
    out["m"] = stat(z[:, :n].mean(axis=1))
    for nm in ("w10", "stab"):
        if nm in names:
            sup = support_of(strings[names.index(nm)])
            out[nm] = stat(np.prod(z[:, sup], axis=1))
    return out


def fold_point(lat: Lattice, names: list[str], strings: list[str], by_scale: dict, ro: dict | None) -> dict:
    """Experiment 38's Sampler-side estimate: readout-inverted values at every folding scale, then the linear
    (Richardson for two scales) extrapolation to scale 0, SE propagated with the extrapolation weights."""
    scales = sorted(by_scale)
    per = {s: mitigated_estimates(by_scale[s].counts, strings, names, lat.n, lat.bulk, ro) for s in scales}
    out = {}
    xs = np.asarray(scales, float)
    A = np.vstack([np.ones_like(xs), xs]).T
    w = np.linalg.pinv(A)[0]
    for nm in per[scales[0]]:
        ys = np.array([per[s][nm][0] for s in scales])
        ses = np.array([per[s][nm][1] for s in scales])
        val = extrapolate_linear(xs, ys) if len(scales) > 1 else float(ys[0])
        se = float(math.sqrt(np.sum((w * ses) ** 2))) if len(scales) > 1 else float(ses[0])
        out[nm] = {"value": float(val), "se": se, "noise_factor_values": ys.tolist(),
                   "readout_inverted": ro is not None}
    return out
