"""Grover search driver: iteration-count formulas (known M and Boyer-Brassard-Hoyer-Tapp
unknown-M exponential search), success-probability evaluation, and the theory curve."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from qcore import Backend

from .cnf import CNF
from .oracle import build_grover_circuit, qubit_budget


def grover_angle(n_vars: int, M: int) -> float:
    """theta = asin(sqrt(M / 2^n)), the half-angle of one Grover rotation."""
    return math.asin(math.sqrt(min(1.0, max(0.0, M / 2 ** n_vars))))


def optimal_iterations(n_vars: int, M: int) -> int:
    """k = round(pi/4 * sqrt(2^n / M)), the standard known-M Grover iteration count."""
    if M <= 0:
        return 0
    theta = grover_angle(n_vars, M)
    return max(0, round((math.pi / (4 * theta)) - 0.5)) if theta > 0 else 0


def theory_success_prob(n_vars: int, M: int, k: int) -> float:
    """sin^2((2k+1) theta), theta = asin(sqrt(M/2^n))."""
    theta = grover_angle(n_vars, M)
    return math.sin((2 * k + 1) * theta) ** 2


def success_probability(be: Backend, cnf: CNF, k: int) -> float:
    """Exact success probability (from the statevector, no shot noise) of measuring a
    variable-qubit assignment that satisfies `cnf` after k Grover iterations."""
    circuit, layout = build_grover_circuit(cnf, k)
    probs = be.probabilities(circuit.without_measurements())
    n = layout.total_qubits
    nv = layout.n_vars
    # marginal over the first n_vars qubits (big-endian: qubit 0 = MSB)
    idx = np.arange(len(probs))
    var_bits = idx >> (n - nv)
    p_var = np.zeros(2 ** nv)
    np.add.at(p_var, var_bits, probs)
    total = 0.0
    for code in range(2 ** nv):
        bits = [int(b) for b in format(code, f"0{nv}b")]
        if cnf.is_satisfied(bits):
            total += p_var[code]
    return float(total)


def sample_measurement(be: Backend, cnf: CNF, k: int, shots: int = 1) -> list[bool]:
    """Run the k-iteration circuit through the backend's shot sampler and classically check
    each sampled assignment against the CNF (used by the unknown-M / BBHT search below)."""
    circuit, layout = build_grover_circuit(cnf, k)
    res = be.run(circuit, shots=shots)
    out = []
    for bitstr, count in res.counts.items():
        ok = cnf.is_satisfied([int(b) for b in bitstr])
        out.extend([ok] * count)
    return out


@dataclass
class BBHTResult:
    found: bool
    total_iterations: int   # total Grover-iteration-equivalents (oracle applications) used
    trials: int


def bbht_unknown_m(be: Backend, cnf: CNF, rng: random.Random, lam: float = 1.25,
                    max_trials: int = 40) -> BBHTResult:
    """Boyer-Brassard-Hoyer-Tapp (1998) exponential-search schedule for unknown M: repeatedly
    pick j uniform in [0, m), run j Grover iterations, measure once, check classically; on
    failure grow m by `lam` (capped at sqrt(2^n)). Returns as soon as a satisfying assignment is
    sampled, or after `max_trials` attempts."""
    n = cnf.n_vars
    m = 1.0
    cap = math.sqrt(2 ** n)
    total_iters = 0
    for trial in range(1, max_trials + 1):
        j = rng.randrange(max(1, int(m)))   # j uniform in [0, m)
        total_iters += j
        [ok] = sample_measurement(be, cnf, j, shots=1)
        if ok:
            return BBHTResult(True, total_iters, trial)
        m = min(lam * m, cap)
    return BBHTResult(False, total_iters, max_trials)


def bbht_expected_oracle_calls(n_vars: int, M: int, rng: random.Random, lam: float = 1.25,
                                reps: int = 400, max_trials: int = 60) -> dict:
    """Monte-Carlo estimate of the *expected* number of Grover-oracle applications BBHT needs
    when M is unknown, using the exact analytic success probability sin^2((2j+1)theta) for a
    j-iteration run (validated against the simulated circuits for j <= k_opt+2, see run.py).
    Simulating the schedule analytically rather than through 400 statevector runs is the only
    way to get an *expectation* (a single circuit-level BBHT run is one sample); the circuit-level
    driver `bbht_unknown_m` is run on the small instances as a cross-check."""
    if M <= 0:
        return {"mean_oracle_calls": float("inf"), "success_rate": 0.0, "reps": reps}
    theta = grover_angle(n_vars, M)
    cap = math.sqrt(2 ** n_vars)
    totals, successes = [], 0
    for _ in range(reps):
        m, total = 1.0, 0
        for _ in range(max_trials):
            j = rng.randrange(max(1, int(m)))
            total += j
            if rng.random() < math.sin((2 * j + 1) * theta) ** 2:
                successes += 1
                break
            m = min(lam * m, cap)
        totals.append(total)
    return {"mean_oracle_calls": float(np.mean(totals)), "median_oracle_calls": float(np.median(totals)),
            "success_rate": successes / reps, "reps": reps,
            "sqrt_bound": float(math.pi / 4 * math.sqrt(2 ** n_vars / M))}
