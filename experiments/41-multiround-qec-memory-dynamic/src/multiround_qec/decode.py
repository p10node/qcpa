"""Decoding the measurement record of a memory circuit: detectors, MWPM on the circuit's own DEM, baselines.

`MemoryModel(d, rounds, state)` owns the noiseless Stim circuit that was converted for the device, its
measurement→detector converter (detector values relative to the noiseless reference, so |1…1⟩ needs no special
case) and the detector coordinates. Decoders on a record (shots × measurements, Stim order = item.joint order):
  * mwpm(model)   PyMatching on `add_noise(circuit, model).detector_error_model()`
  * majority      majority vote of the final data bits only (ignores every syndrome)          — baseline
  * greedy        the per-round lookup decoder an active controller runs (feedforward.emulate_active), then majority
Uniform-p prior: the p maximising the (independent-detector) likelihood of the observed detector counts, with each
detector's firing probability computed exactly from the DEM.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pymatching
import stim
from scipy.optimize import minimize_scalar

CHI95 = 3.841458820694124

from .feedforward import emulate_active, majority_fail, split_records
from .stimgen import (NoiseModel, UniformNoise, add_noise, detector_ancilla, detector_probabilities, detector_rounds,
                      memory_circuit)


def counts_to_records(counts: dict[str, int]) -> np.ndarray:
    """Qubit-ordered joint counts → per-shot uint8 record matrix (row order: sorted keys, repeated by count)."""
    keys = sorted(counts)
    if not keys:
        return np.zeros((0, 0), dtype=np.uint8)
    B = (np.frombuffer("".join(keys).encode(), dtype=np.uint8) - 48).reshape(len(keys), -1).astype(np.uint8)
    return np.repeat(B, [counts[k] for k in keys], axis=0)


def dem_of(c: stim.Circuit) -> stim.DetectorErrorModel:
    return c.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)


class MemoryModel:
    def __init__(self, d: int, rounds: int, state: int = 0):
        self.d, self.rounds, self.state = d, rounds, state
        self.circuit = memory_circuit(d, rounds, state)
        self.m2d = self.circuit.compile_m2d_converter()
        self.det_round = detector_rounds(self.circuit)
        self.det_anc = detector_ancilla(self.circuit)
        self.n_meas = self.circuit.num_measurements
        self.n_det = self.circuit.num_detectors

    # -------------------------------------------------------------------------------- record → detectors
    def detectors(self, rec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if rec.shape[1] != self.n_meas:
            raise ValueError(f"record has {rec.shape[1]} bits, circuit has {self.n_meas} measurements")
        det, obs = self.m2d.convert(measurements=rec.astype(bool), separate_observables=True)
        return det.astype(np.uint8), obs[:, 0].astype(np.uint8)

    def noisy(self, model: NoiseModel, active_ff: bool = False) -> stim.Circuit:
        return add_noise(self.circuit, model, active_ff=active_ff)

    def dem(self, model: NoiseModel, active_ff: bool = False) -> stim.DetectorErrorModel:
        return dem_of(self.noisy(model, active_ff))

    def matcher(self, model: NoiseModel, active_ff: bool = False) -> pymatching.Matching:
        return pymatching.Matching.from_detector_error_model(self.dem(model, active_ff))

    # -------------------------------------------------------------------------------- decoders
    def mwpm_fail(self, rec: np.ndarray, matcher: pymatching.Matching) -> np.ndarray:
        det, obs = self.detectors(rec)
        pred = matcher.decode_batch(det)[:, 0].astype(np.uint8)
        return pred != obs

    def majority_fail(self, rec: np.ndarray) -> np.ndarray:
        _, M = split_records(rec, self.d, self.rounds)
        return majority_fail(M, self.state)

    def greedy_fail(self, rec: np.ndarray) -> np.ndarray:
        act, _ = emulate_active(rec, self.d, self.rounds)
        return self.majority_fail(act)

    # -------------------------------------------------------------------------------- uniform-p prior
    def uniform_det_probs(self, p: float) -> np.ndarray:
        return _uniform_det_probs(self.d, self.rounds, self.state, round(float(p), 12))

    def fit_uniform_p(self, det_counts: np.ndarray, shots: int, p_lo: float = 1e-4, p_hi: float = 0.2) -> dict:
        return fit_uniform_p([self], [det_counts], [shots], p_lo, p_hi)

    # -------------------------------------------------------------------------------- Stim sampling (predictions)
    def sample(self, model: NoiseModel, shots: int, seed: int, active_ff: bool = False) -> np.ndarray:
        c = self.noisy(model, active_ff)
        return c.compile_sampler(seed=seed).sample(shots).astype(np.uint8)


_SENTINEL = 0.031415          # Stim prints 6 significant digits: the sentinel must survive str()


@lru_cache(maxsize=256)
def _uniform_template(d, rounds, state) -> str:
    """Text of the uniform-noise circuit with a sentinel probability: every channel of UniformNoise(p) prints exactly
    p, so substituting the sentinel gives the circuit at any p without re-running the (slow, Python) noise pass."""
    txt = str(add_noise(memory_circuit(d, rounds, state), UniformNoise(_SENTINEL)))
    assert repr(_SENTINEL) in txt and txt.count("(") == txt.count(repr(_SENTINEL)) + txt.count("DETECTOR(") + txt.count("OBSERVABLE_INCLUDE(")
    return txt


def uniform_circuit(d, rounds, state, p) -> stim.Circuit:
    return stim.Circuit(_uniform_template(d, rounds, state).replace(repr(_SENTINEL), repr(float(p))))


@lru_cache(maxsize=4096)
def _uniform_det_probs(d, rounds, state, p):
    return detector_probabilities(dem_of(uniform_circuit(d, rounds, state, p)))


def _det_loglik(q: np.ndarray, k: np.ndarray, n: int) -> float:
    q = np.clip(q, 1e-12, 1 - 1e-12)
    return float(np.sum(k * np.log(q) + (n - k) * np.log1p(-q)))


def fit_uniform_p(models: list[MemoryModel], det_counts: list[np.ndarray], shots: list[int], p_lo=1e-4, p_hi=0.2,
                  n_grid: int = 25) -> dict:
    """Joint uniform-p MLE over one or more circuits from their per-detector firing counts (detectors treated as
    independent binomials: a pseudo-likelihood; their correlations do not move the point estimate much but make the
    interval optimistic, so the CI is reported as 'pseudo-likelihood 95 %')."""
    def ll(logp):
        p = math.exp(logp)
        return sum(_det_loglik(m.uniform_det_probs(p), k, n) for m, k, n in zip(models, det_counts, shots))

    grid = np.linspace(math.log(p_lo), math.log(p_hi), n_grid)
    vals = np.array([ll(g) for g in grid])
    i = int(np.argmax(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, n_grid - 1)]
    r = minimize_scalar(lambda x: -ll(x), bounds=(lo, hi), method="bounded", options={"xatol": 1e-3})
    best, best_ll = float(r.x), -float(r.fun)
    # 95 % interval: the two crossings of the χ²₁ level, by bisection in log p
    def edge(direction):
        a, step = best, 0.01
        while True:
            b = a + direction * step
            if b < grid[0] or b > grid[-1]:
                return math.exp(grid[0] if direction < 0 else grid[-1]), True
            if 2 * (best_ll - ll(b)) > CHI95:
                break
            a, step = b, step * 2
        lo_, hi_ = (b, a) if direction < 0 else (a, b)
        for _ in range(30):
            mid = (lo_ + hi_) / 2
            inside = 2 * (best_ll - ll(mid)) <= CHI95
            if direction < 0:
                lo_, hi_ = (lo_, mid) if inside else (mid, hi_)
            else:
                lo_, hi_ = (mid, hi_) if inside else (lo_, mid)
        return math.exp((lo_ + hi_) / 2), False
    (lo, lo_e), (hi, hi_e) = edge(-1), edge(+1)
    return {"p": math.exp(best), "ci": [lo, hi], "ci_at_grid_edge": [lo_e, hi_e], "at_bound": bool(i in (0, n_grid - 1)),
            "loglik": best_ll, "interval": "pseudo-likelihood 95 % (detectors treated as independent)"}


def per_round_rates(model: MemoryModel, det: np.ndarray) -> dict:
    """Detector firing rate per round t (t = rounds is the final data layer) and per ancilla × round."""
    R = model.rounds
    by_round = [float(det[:, model.det_round == t].mean()) for t in range(R + 1)]
    anc = sorted(set(model.det_anc.tolist()))
    grid = np.zeros((len(anc), R + 1))
    for i, a in enumerate(anc):
        for t in range(R + 1):
            sel = (model.det_anc == a) & (model.det_round == t)
            grid[i, t] = det[:, sel].mean()
    return {"by_round": by_round, "by_ancilla_round": grid.tolist(), "ancillas_stim": anc}


def flatness(by_round: list[float], shots: int, n_anc: int) -> dict | None:
    """Weighted LSQ slope of the interior rounds' detector rate (t = 1 … R−1) vs t, with its binomial SE.
    A significant slope means the syndrome extraction degrades from round to round (ancilla reset or leakage)."""
    y = np.array(by_round[1:-1])
    if len(y) < 3:
        return None
    t = np.arange(1, len(y) + 1, dtype=float)
    n = shots * n_anc
    var = np.maximum(y * (1 - y), 1 / n) / n
    w = 1 / var
    X = np.stack([np.ones_like(t), t], 1)
    M = X.T @ (w[:, None] * X)
    beta = np.linalg.solve(M, X.T @ (w * y))
    cov = np.linalg.inv(M)
    se = float(math.sqrt(cov[1, 1]))
    chi2 = float(np.sum(w * (y - X @ beta) ** 2))
    return {"slope_per_round": float(beta[1]), "slope_se": se, "z": float(beta[1] / se), "mean_interior": float(y.mean()),
            "first_round": by_round[0], "final_layer": by_round[-1], "chi2_red": chi2 / max(len(y) - 2, 1),
            "flat": bool(abs(beta[1] / se) < 3)}
