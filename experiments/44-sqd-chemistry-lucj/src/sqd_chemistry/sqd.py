"""SQD post-processing shared by run.py and the hardware analysis: qiskit-addon-sqd's configuration recovery +
subspace diagonalisation (`diagonalize_fermionic_hamiltonian`) on bitstring samples, bootstrap CIs, sample-quality
numbers, and the classical / uniform sample generators used as controls.

Samples are bool matrices (shots, 2 norb) in qcore order (column p = alpha p, column norb + p = beta p). Every arm is
run through exactly the same call with the same `samples_per_batch`, `num_batches`, `max_dim` (cap on the number of
single-spin strings, spin-symmetrised, so the subspace dimension is at most max_dim^2), `max_iterations` and seed
schedule, which is what "equal classical cost" means here; the subspace dimension actually used is reported.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .chem import CHEM_ACC_MHA, System, ci_strings, strings_to_bits


@dataclass
class SQDConfig:
    samples_per_batch: int = 300
    num_batches: int = 3
    max_dim: int = 200
    max_iterations: int = 5
    energy_tol: float = 1e-6
    occupancies_tol: float = 1e-4
    carryover_threshold: float = 1e-4

    def public(self) -> dict:
        return dict(vars(self))


def counts_to_bits(counts: dict, norb: int) -> np.ndarray:
    """qcore-ordered counts {"0110...": n} -> (shots, 2 norb) bool matrix with repeated rows."""
    keys = list(counts)
    arr = np.frombuffer("".join(keys).encode(), dtype=np.uint8).reshape(len(keys), -1) == ord("1")
    if arr.shape[1] != 2 * norb:
        raise ValueError(f"bitstrings have {arr.shape[1]} bits, expected {2 * norb}")
    return np.repeat(arr, [counts[k] for k in keys], axis=0)


def bits_to_counts(bits: np.ndarray) -> dict:
    keys, cnt = np.unique(bits.astype(np.uint8), axis=0, return_counts=True)
    return {"".join("1" if b else "0" for b in row): int(c) for row, c in zip(keys, cnt)}


def to_bitarray(bits: np.ndarray):
    """qcore matrix -> qiskit BitArray in qiskit-addon-sqd's convention (clbit i = qcore column i, alpha on the right
    of the printed string)."""
    from qiskit.primitives import BitArray
    return BitArray.from_bool_array(np.asarray(bits, dtype=bool), order="little")


def sector_stats(bits: np.ndarray, norb: int, nelec: tuple[int, int]) -> dict:
    na = bits[:, :norb].sum(1)
    nb = bits[:, norb:].sum(1)
    ok = (na == nelec[0]) & (nb == nelec[1])
    n = len(bits)
    f = float(ok.mean()) if n else 0.0
    return {"shots": int(n), "right_sector_fraction": f, "right_sector_se": math.sqrt(max(f * (1 - f), 1e-300) / max(n, 1)),
            "n_electrons_mean": float((na + nb).mean()) if n else None,
            "n_unique": int(len(np.unique(np.packbits(bits, axis=1), axis=0))) if n else 0,
            "n_unique_right_sector": int(len(np.unique(np.packbits(bits[ok], axis=1), axis=0))) if ok.any() else 0}


def run_sqd(sysm: System, bits: np.ndarray, cfg: SQDConfig, seed: int, keep_strings: bool = False) -> dict:
    """One SQD run: returns the variational energy (total, Ha), its error vs FCI (mHa, if known), the subspace
    dimension of the best diagonalisation and the per-iteration trace. `keep_strings` adds the best subspace's
    single-spin strings (`ci_strs_a`, `ci_strs_b`, integer arrays) for support diagnostics."""
    from qiskit_addon_sqd.fermion import diagonalize_fermionic_hamiltonian
    trace = []

    def cb(results):
        best = min(results, key=lambda r: r.energy)
        trace.append({"energy": float(best.energy + sysm.ecore),
                      "dims": [int(r.sci_state.amplitudes.size) for r in results]})

    t0 = time.perf_counter()
    try:
        res = diagonalize_fermionic_hamiltonian(
            sysm.h1, sysm.h2, to_bitarray(bits), samples_per_batch=cfg.samples_per_batch, norb=sysm.norb,
            nelec=sysm.nelec, num_batches=cfg.num_batches, energy_tol=cfg.energy_tol,
            occupancies_tol=cfg.occupancies_tol, max_iterations=cfg.max_iterations, symmetrize_spin=True,
            max_dim=cfg.max_dim, carryover_threshold=cfg.carryover_threshold, callback=cb, seed=seed)
    except ValueError as e:                              # no right-sector bitstring at all
        return {"energy": None, "error_mha": None, "dim": 0, "failed": repr(e)[:160],
                "seconds": time.perf_counter() - t0, "trace": trace}
    E = float(res.energy + sysm.ecore)
    st = res.sci_state
    out = {"energy": E, "dim": int(st.amplitudes.size), "dim_a": int(len(st.ci_strs_a)),
           "seconds": time.perf_counter() - t0, "n_iterations": len(trace), "trace": trace}
    if sysm.e_fci is not None:
        out["error_mha"] = (E - sysm.e_fci) * 1000
    if keep_strings:
        out["ci_strs_a"] = np.asarray(st.ci_strs_a)
        out["ci_strs_b"] = np.asarray(st.ci_strs_b)
    return out


def bootstrap_sqd(sysm: System, bits: np.ndarray, cfg: SQDConfig, n_boot: int, seed: int,
                  frac: float = 0.5) -> dict:
    """Subset bootstrap: SQD on `n_boot` random subsets of round(frac * shots) samples drawn WITHOUT replacement
    (half-sampling, the m-out-of-n bootstrap), each with its own SQD seed. Resampling with replacement would drop ~37 %
    of the singleton bitstrings, which is where a concentrated sampler's rare configurations live. The interval
    therefore describes an experiment with frac * shots samples: mean, percentile 95 % interval, min, mean dimension."""
    rng = np.random.default_rng(seed)
    m = max(1, int(round(frac * len(bits))))
    runs = []
    for _ in range(n_boot):
        idx = rng.choice(len(bits), size=m, replace=False)
        runs.append(run_sqd(sysm, bits[idx], cfg, seed=int(rng.integers(2**31))))
    E = np.array([r["energy"] for r in runs if r["energy"] is not None], dtype=float)
    out = {"n_boot": n_boot, "shots_per_subset": m, "subset_fraction": frac, "replace": False,
           "n_failed": int(sum(r["energy"] is None for r in runs)), "seconds": float(sum(r["seconds"] for r in runs)),
           "dim_mean": float(np.mean([r["dim"] for r in runs])), "dims": [r["dim"] for r in runs],
           "energies": E.tolist()}
    if len(E):
        out.update({"energy_mean": float(E.mean()), "energy_lo": float(np.percentile(E, 2.5)),
                    "energy_hi": float(np.percentile(E, 97.5)), "energy_min": float(E.min()),
                    "energy_sd": float(E.std(ddof=1)) if len(E) > 1 else 0.0})
        if sysm.e_fci is not None:
            err = (E - sysm.e_fci) * 1000
            out.update({"error_mha_mean": float(err.mean()), "error_mha_lo": float(np.percentile(err, 2.5)),
                        "error_mha_hi": float(np.percentile(err, 97.5)),
                        "chem_acc_fraction": float(np.mean(err < CHEM_ACC_MHA))})
    return out


# ----------------------------------------------------------------------------- sample generators (controls)
def uniform_bits(norb: int, shots: int, rng: np.random.Generator) -> np.ndarray:
    """Uniformly random 2 norb-bit strings: the no-information control (fully depolarised device)."""
    return rng.random((shots, 2 * norb)) < 0.5


def uniform_sector_bits(norb: int, nelec: tuple[int, int], shots: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform over the right (n_alpha, n_beta) sector: no information beyond the particle number."""
    sa, sb = ci_strings(norb, nelec[0]), ci_strings(norb, nelec[1])
    return strings_to_bits(sa[rng.integers(len(sa), size=shots)], sb[rng.integers(len(sb), size=shots)], norb)


def depolarise(bits_ideal: np.ndarray, fidelity: float, readout: np.ndarray | None, rng: np.random.Generator):
    """Global-depolarising + independent readout-flip model of a device: each shot keeps the ideal sample with
    probability `fidelity`, otherwise is a uniformly random string; then bit q flips with probability readout[q]."""
    n, m = bits_ideal.shape
    keep = rng.random(n) < fidelity
    out = np.where(keep[:, None], bits_ideal, rng.random((n, m)) < 0.5)
    if readout is not None:
        out = out ^ (rng.random((n, m)) < np.asarray(readout)[None, :])
    return out
