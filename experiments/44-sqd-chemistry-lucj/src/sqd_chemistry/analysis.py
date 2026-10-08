"""Shared SQD evaluation of one sample set (run.py arms and the hardware analysis use the same function).

`SQD_SETTINGS[space]` fixes the classical budget per active space: samples_per_batch, iterations, the grid of
single-spin string caps K (subspace dimension <= K^2) and the headline K at which bootstrap CIs are computed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .chem import (CHEM_ACC_MHA, R_EQ, System, aufbau_strings, build_system, run_fci_symm, subspace_energy)
from .sqd import SQDConfig, bootstrap_sqd, run_sqd, sector_stats

SQD_SETTINGS = {
    "10o": {"samples_per_batch": 1000, "max_iterations": 5, "K_grid": [30, 60, 120], "K_headline": 60},
    "16o": {"samples_per_batch": 2000, "max_iterations": 5, "K_grid": [100, 200, 400], "K_headline": 400},
}


def sqd_config(space: str, K: int) -> SQDConfig:
    st = SQD_SETTINGS[space]
    return SQDConfig(samples_per_batch=st["samples_per_batch"], num_batches=1, max_dim=K,
                     max_iterations=st["max_iterations"])


def evaluate_samples(sysm: System, bits: np.ndarray, *, seed: int, n_boot: int, K_grid=None, K_headline=None,
                     anc: np.ndarray | None = None) -> dict:
    """Sector statistics + SQD at every K of the grid (one run each) + bootstrap at the headline K."""
    st = SQD_SETTINGS[sysm.space]
    K_grid = K_grid or st["K_grid"]
    K_headline = K_headline or st["K_headline"]
    out = {"sector": sector_stats(bits, sysm.norb, sysm.nelec), "per_K": {}}
    if anc is not None and anc.size:
        flag = anc.any(axis=1)
        f = float(flag.mean())
        out["ancilla_flag_rate"] = f
        out["ancilla_flag_se"] = float(np.sqrt(max(f * (1 - f), 1e-300) / len(flag)))
        out["sector_given_anc_clean"] = sector_stats(bits[~flag], sysm.norb, sysm.nelec) if (~flag).any() else None
    for K in K_grid:
        r = run_sqd(sysm, bits, sqd_config(sysm.space, K), seed=seed + K)
        r.pop("trace_full", None)
        out["per_K"][str(K)] = r
    if n_boot > 0:
        out["bootstrap"] = bootstrap_sqd(sysm, bits, sqd_config(sysm.space, K_headline), n_boot, seed=seed + 7919)
        out["bootstrap"]["K"] = K_headline
    return out


def aufbau_reference(sysm: System, K_grid) -> dict:
    out = {}
    for K in K_grid:
        s = aufbau_strings(sysm, K)
        e = subspace_energy(sysm, s, s)
        out[str(K)] = {"energy": e, "dim": int(len(s) ** 2),
                       "error_mha": (e - sysm.e_fci) * 1000 if sysm.e_fci is not None else None}
    return out


def fci_16o(sysm: System, cache_dir: Path, compute: bool = True) -> tuple[float | None, np.ndarray | None, dict]:
    """E_FCI and the FCI vector of a 16o system: from results/fci_reference.json + fci_vec_<label>.npy (written by
    scripts/fci_reference.py --save-vec), else computed now with the symmetry-adapted solver (~1 min)."""
    label = sysm.label
    jpath = cache_dir / "fci_reference.json"
    vpath = cache_dir / f"fci_vec_{label}.npy"
    info = {}
    e = None
    if jpath.exists():
        rec = json.loads(jpath.read_text()).get("systems", {}).get(label)
        if rec:
            e = rec["E_FCI"]
            info = {"source": "results/fci_reference.json", "wall_s": rec.get("wall_s"), "c0_sq": rec.get("c0_sq")}
    vec = np.load(vpath) if vpath.exists() else None
    if (e is None or vec is None) and compute:
        e, vec, wall = run_fci_symm(sysm.R, sysm.space)
        info = {"source": "computed in run.py", "wall_s": wall}
    return e, vec, info


def error_row(sysm: System, E: float | None) -> dict:
    if E is None:
        return {"energy": None}
    d = {"energy": E}
    if sysm.e_fci is not None:
        d["error_mha"] = (E - sysm.e_fci) * 1000
        d["chem_acc"] = bool(d["error_mha"] < CHEM_ACC_MHA)
    if sysm.e_ccsd_t is not None:
        d["minus_ccsd_t_mha"] = (E - sysm.e_ccsd_t) * 1000
    return d


def load_system(key: str, results_dir: Path) -> System:
    """System for analysis: referees + FCI energy (10o exact now; 16o from the cache)."""
    from .circuits import SYSTEMS
    R, space = SYSTEMS[key]
    s = build_system(R, space, cisd=False)
    if space == "16o":
        e, _, _ = fci_16o(s, results_dir, compute=False)
        s.e_fci = e
    return s


__all__ = ["SQD_SETTINGS", "sqd_config", "evaluate_samples", "aufbau_reference", "fci_16o", "error_row",
           "load_system", "R_EQ"]


def shot_sweep(sysm: System, bits: np.ndarray, shot_list, n_rep: int, seed: int, K: int | None = None) -> dict:
    """SQD error at the headline K on `n_rep` random subsets (without replacement) of each size in `shot_list`: how
    much of an arm's result depends on the shot budget (a device sampler may beat uniform noise only at low shots)."""
    K = K or SQD_SETTINGS[sysm.space]["K_headline"]
    rng = np.random.default_rng(seed)
    out = {"K": K}
    for n in shot_list:
        if n > len(bits):
            continue
        errs, dims = [], []
        for _ in range(n_rep):
            idx = rng.choice(len(bits), size=n, replace=False)
            r = run_sqd(sysm, bits[idx], sqd_config(sysm.space, K), seed=int(rng.integers(2**31)))
            errs.append(r.get("error_mha"))
            dims.append(r["dim"])
        ok = [e for e in errs if e is not None]
        out[str(n)] = {"error_mha": errs, "dims": dims, "n_failed": len(errs) - len(ok),
                       "error_mha_mean": float(np.mean(ok)) if ok else None,
                       "error_mha_min": float(np.min(ok)) if ok else None,
                       "error_mha_max": float(np.max(ok)) if ok else None}
    return out
