"""Laptop prediction of every arm's bias and cost from the device calibration (a Pauli noise model + noisy SPD).

Noise model (per logical qubit / coupler, from `backend.target` of the qubits actually used):
  * after every RZZ(−π/2) (one CZ): two-qubit depolarising, damping f2 = 1 − 4r/3 (r = the coupler's CZ error);
  * after every RX(θ) (two sx pulses, one at θ = π/2): f1 = (1 − 2 r_sx)^2 (resp. 1 − 2 r_sx);
  * symmetric readout error e: a Z string on S is measured as Π_{q∈S}(1 − 2e_q) × its value.
This is the error budget of `AerSimulator.from_backend` lumped into depolarising channels (no idle, crosstalk, leakage
or coherent errors: a real device is noisier, so the model is a lower bound on the noise).

Arms in the model (E(λ2, λ1) = noisy value with 2q / 1q noise amplified by λ, readout excluded):
  raw   R·E(1, 1)                      TREX   E(1, 1)  (ideal readout correction)
  zne   extrapolate E(λ, 1), λ = 1, 3, 5  (2q gate folding of a Clifford CZ layer amplifies exactly λ-fold)
  pea   extrapolate E(λ, 1), λ = 1, 1.5, 2 (ideal PEA: perfectly learned Pauli-Lindblad layer noise)
  fold  2-point linear extrapolation of E(λ, λ), λ = 1, 3 (global folding amplifies 1q and 2q noise), readout inverted
In this model ZNE and PEA differ only in their noise factors; what makes them differ on hardware (coherent errors that
twirling has not removed, mis-learned layer noise, drift between learning and execution) is exactly what the laptop
cannot model and the device run measures.

Shot noise: an estimate of a ±1-valued observable with measured mean y has per-shot variance 1 − y²; readout
correction divides by R; extrapolation multiplies by ‖w‖ with w_i = ∂(extrapolated value)/∂y_i (numerical).
Cost to target: the shots S* with |bias| + 1.96·σ/√S* ≤ ε (ε = 0.02), times 1.4 QPU s per 4 000 shots per noise factor;
infinite when |bias| ≥ ε."""
from __future__ import annotations

import math

import numpy as np

from .arms import ARMS, SECONDS_PER_4000_SHOT_CIRCUIT, Arm
from .circuits import is_clifford_theta
from .lattices import Lattice
from .spd import GateNoise

EPS_TARGET = 0.02
Z95 = 1.96


# ---------------------------------------------------------------------------------------------- noise model
def lattice_noise(lat: Lattice, backend, theta: float) -> dict:
    from .lattices import _one_error, _twoq_error
    t = backend.target
    n_sx = 1 if is_clifford_theta(theta) else 2
    sx = [_one_error(t, "sx", p) or 0.0 for p in lat.phys]
    ro = [_one_error(t, "measure", p) or 0.0 for p in lat.phys]
    cz = {e: (_twoq_error(t, lat.phys[e[0]], lat.phys[e[1]]) or 0.0) for e in lat.edges}
    f1 = [(1 - 2 * r) ** n_sx for r in sx]
    f2 = {e: 1 - 4 * r / 3 for e, r in cz.items()}
    return {"f1": f1, "f2": f2, "ro": ro, "sx": sx, "cz": cz, "n_sx_per_rx": n_sx,
            "summary": {"cz_median": float(np.median(list(cz.values()))), "cz_max": float(max(cz.values())),
                        "sx_median": float(np.median(sx)), "readout_median": float(np.median(ro)),
                        "readout_max": float(max(ro))}}


def lattice_noise_from_calibration(lat: Lattice, cal: dict, theta: float) -> dict:
    """The same noise model from a stored per-qubit / per-coupler calibration instead of `backend.target` (used offline
    for the real device: `cal` = {"sx_error": {q: r}, "readout_error": {q: e}, "cz_error": {"a-b": r}} with physical
    qubit keys, e.g. results/hardware/ibm_fez_calibration_2026-10-08.json)."""
    n_sx = 1 if is_clifford_theta(theta) else 2
    sx = [float(cal["sx_error"][str(p)]) for p in lat.phys]
    ro = [float(cal["readout_error"][str(p)]) for p in lat.phys]

    def cz_of(a: int, b: int) -> float:
        v = cal["cz_error"].get(f"{a}-{b}", cal["cz_error"].get(f"{b}-{a}"))
        if v is None:
            raise KeyError(f"no CZ calibration for coupler {a}-{b}")
        return float(v)
    cz = {e: cz_of(lat.phys[e[0]], lat.phys[e[1]]) for e in lat.edges}
    f1 = [(1 - 2 * r) ** n_sx for r in sx]
    f2 = {e: 1 - 4 * r / 3 for e, r in cz.items()}
    return {"f1": f1, "f2": f2, "ro": ro, "sx": sx, "cz": cz, "n_sx_per_rx": n_sx,
            "summary": {"cz_median": float(np.median(list(cz.values()))), "cz_max": float(max(cz.values())),
                        "sx_median": float(np.median(sx)), "readout_median": float(np.median(ro)),
                        "readout_max": float(max(ro)), "source": cal.get("source", "stored calibration")}}


def gate_noise(nm: dict, lam2: float = 1.0, lam1: float = 1.0) -> GateNoise:
    return GateNoise(nm["f1"], nm["f2"], lam1, lam2)


def readout_factor(nm: dict, support) -> float:
    return float(np.prod([1 - 2 * nm["ro"][q] for q in support]))


# noise settings the arms need: (label, λ2, λ1)
SETTINGS = [("ideal", 0.0, 0.0), ("l1", 1.0, 1.0), ("l1.5", 1.5, 1.0), ("l2", 2.0, 1.0), ("l3", 3.0, 1.0),
            ("l5", 5.0, 1.0), ("g3", 3.0, 3.0)]


def arm_settings(arm: Arm) -> list[str]:
    if arm.amplifier is None:
        return ["l1"]
    if arm.amplifier == "global_folding":
        return ["l1", "g3"]
    return ["l1" if f == 1 else f"l{f:g}" for f in arm.factors]


# ---------------------------------------------------------------------------------------------- extrapolation
def extrapolate_linear(xs, ys) -> float:
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    A = np.vstack([np.ones_like(xs), xs]).T
    return float(np.linalg.lstsq(A, ys, rcond=None)[0][0])


def extrapolate_exponential(xs, ys) -> float | None:
    """f(x) = A·exp(−x/τ), τ > 0 (qiskit-ibm-runtime's "exponential"), least squares in log space; None (failure) unless
    every value has the same sign, is nonzero, and the fit decays with |A| ≤ 1."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if np.any(ys == 0) or not (np.all(ys > 0) or np.all(ys < 0)):
        return None
    sgn = 1.0 if ys[0] > 0 else -1.0
    A = np.vstack([np.ones_like(xs), xs]).T
    c0, c1 = np.linalg.lstsq(A, np.log(np.abs(ys)), rcond=None)[0]
    if not np.isfinite(c0) or c1 >= 0:
        return None
    a = sgn * math.exp(c0)
    if abs(a) > 1.0 + 1e-9:
        return None
    return float(a)


def extrapolate(xs, ys, extrapolators=("exponential", "linear")) -> dict:
    """First successful extrapolator in order (as the runtime does); all values reported."""
    vals = {}
    for e in extrapolators:
        v = extrapolate_exponential(xs, ys) if e == "exponential" else extrapolate_linear(xs, ys)
        vals[e] = v
    used = next((e for e in extrapolators if vals[e] is not None), None)
    return {"value": vals[used] if used else float("nan"), "used": used, "all": vals}


def extrapolation_weights(xs, ys, extrapolators=("exponential", "linear"), h: float = 1e-5) -> np.ndarray:
    """w_i = ∂(extrapolated)/∂y_i by central differences (the extrapolator chosen at y is kept fixed)."""
    used = extrapolate(xs, ys, extrapolators)["used"]
    ys = np.asarray(ys, float)
    w = np.zeros(len(ys))
    for i in range(len(ys)):
        yp, ym = ys.copy(), ys.copy()
        yp[i] += h
        ym[i] -= h
        fp = extrapolate(xs, yp, (used,))["value"]
        fm = extrapolate(xs, ym, (used,))["value"]
        w[i] = (fp - fm) / (2 * h) if np.isfinite(fp) and np.isfinite(fm) else np.nan
    return w


# ---------------------------------------------------------------------------------------------- one point
def predict_arm(arm: Arm, E: dict, R: float, shots: int = 4000, n_avg: int = 1, eps: float = EPS_TARGET) -> dict:
    """E: {setting: noisy value without readout}, R: readout factor of the observable, n_avg: number of single-qubit
    observables averaged (the magnetisation; independence assumed for its variance)."""
    st = arm_settings(arm)
    ys = np.array([E[s] for s in st], float)
    meas = R * ys                                         # what the device's counts average to
    var1 = np.clip(1.0 - meas ** 2, 0.0, 1.0)            # per-shot variance of each measured mean
    if arm.amplifier is None:
        val = ys[0] if arm.readout_mitigated else meas[0]
        w = np.array([1.0])
        used = None
    else:
        xs = arm.factors
        ex = extrapolate(xs, ys, arm.extrapolators)
        val, used = ex["value"], ex["used"]
        w = extrapolation_weights(xs, ys, arm.extrapolators)
    scale = (1.0 / R) if arm.readout_mitigated else 1.0
    sigma1 = float(math.sqrt(np.nansum(w ** 2 * var1)) * scale / math.sqrt(n_avg))   # per-shot σ of the estimator
    se = sigma1 / math.sqrt(shots)
    bias = float(val - E["ideal"])
    qpu = SECONDS_PER_4000_SHOT_CIRCUIT * arm.n_factors * shots / 4000
    if abs(bias) < eps and np.isfinite(sigma1):
        s_star = (Z95 * sigma1 / (eps - abs(bias))) ** 2
        qpu_star = SECONDS_PER_4000_SHOT_CIRCUIT * arm.n_factors * s_star / 4000
    else:
        s_star = qpu_star = math.inf
    return {"value": float(val), "bias": bias, "se": se, "sigma_per_shot": sigma1, "qpu_s": qpu,
            "shots_to_target": s_star, "qpu_s_to_target": qpu_star, "extrapolator": used,
            "weights": [float(x) for x in w], "measured_means": [float(x) for x in meas]}


def predict_all(E: dict, R: float, shots: int = 4000, n_avg: int = 1, arms=tuple(ARMS)) -> dict:
    return {a: predict_arm(ARMS[a], E, R, shots, n_avg) for a in arms}
