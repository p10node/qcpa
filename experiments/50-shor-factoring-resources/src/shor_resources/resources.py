"""Resource accounting: counted gate lists, fits vs n, extrapolation to 2048 bits, literature, a naive
surface-code model and the log-scale decomposition of the gap."""
from __future__ import annotations

import math

import numpy as np

from .arithmetic import block_count_model, controlled_modmul, n_work_qubits, nbits, work_layout
from .bitsim import count_gates, pack, run_bits, unpack

# ----------------------------------------------------------------------------------------------- literature
# Numbers below are copied from the papers (abstracts / tables) and only used as reference rows.
LITERATURE = {
    "beauregard2003": {"cite": "Beauregard 2003, arXiv:quant-ph/0205095", "logical_qubits": lambda n: 2 * n + 3,
                       "gates": "O(n^3 lg n) elementary gates (QFT adders, rotations; no Toffolis)"},
    "haner2017": {"cite": "Haener, Roetteler, Svore 2017, arXiv:1611.07995", "logical_qubits": lambda n: 2 * n + 2,
                  "gates": "O(n^3 log n) (Toffoli-based, dirty-ancilla constant adders)"},
    "gidney_ekera2019": {"cite": "Gidney & Ekera 2021, Quantum 5, 433, arXiv:1905.09749",
                         "logical_qubits": lambda n: 3 * n + 0.002 * n * math.log2(n),
                         "toffoli": lambda n: 0.3 * n ** 3 + 0.0005 * n ** 3 * math.log2(n),
                         "measurement_depth": lambda n: 500 * n ** 2 + n ** 2 * math.log2(n),
                         "physical_qubits_2048": 20e6, "runtime_hours_2048": 8.0,
                         "assumptions": "p = 1e-3, 1 us surface-code cycle, 10 us reaction time, planar nearest-neighbour"},
    "cfs2025": {"cite": "Chevignard, Fouque, Schrottenloher, CRYPTO 2025 (IACR ePrint 2024/222)",
                "logical_qubits_2048": 1730, "toffoli_per_run_2048": 2 ** 36, "runs_2048": 40,
                "logical_qubits_scaling": "n/2 + o(n)"},
    "gidney2025": {"cite": "Gidney 2025, arXiv:2505.15917", "logical_qubits_2048": 1399, "toffoli_2048": 6.5e9,
                   "physical_qubits_2048": 897_864, "runtime_days_2048": 4.96,
                   "assumptions": "p = 1e-3, 1 us cycle, 10 us reaction time; yoked surface codes, magic-state cultivation"},
}
CLASSICAL_RECORDS = {
    "rsa250": {"bits": 829, "year": 2020, "core_years": 2700.0,
               "cite": "Boudot, Gaudry, Guillevic, Heninger, Thome, Zimmermann (CRYPTO 2020 paper, RSA-250 note; CADO-NFS)"},
    "rsa260": {"bits": 862, "year": 2026, "gpu_days": 4923, "core_years_estimate_by_authors": 7010.0,
               "cite": "E. Lu (Cognition), 'Factoring RSA-260', blog post 2026-09-09; GPU GNFS"},
    "rsa896": {"bits": 896, "year": 2026, "gpu_years": 30.0,
               "cite": "S. A. Weis, 'RSA-896', blog post 2026-09; CADO-NFS ported to GPUs"},
}


# ----------------------------------------------------------------------------------------------- counting
def modexp_counts(a: int, N: int, m: int | None = None) -> dict:
    """Exact counts of the m-block modular exponentiation (default m = 2n) from the verified model."""
    n = nbits(N)
    m = 2 * n if m is None else m
    tot = {"ccx": 0, "cswap": 0, "cx": 0, "x": 0, "toffoli": 0}
    for j in range(m):
        c = block_count_model(pow(a, 2 ** j, N), N)
        for k in tot:
            tot[k] += c[k]
    tot["blocks"] = m
    tot["logical_qubits_semiclassical"] = n_work_qubits(n) + 1
    tot["logical_qubits_full_qft"] = n_work_qubits(n) + m
    return tot


def audit_block_at_size(n: int, rng: np.random.Generator, n_inputs: int = 256, exhaustive_up_to: int = 12) -> dict:
    """Build one controlled-U block for a random n-bit semiprime, check model == counted gates, measure
    depth / Toffoli depth, and verify the arithmetic on all (n <= exhaustive_up_to) or random x < N."""
    from .numtheory import random_semiprime
    N = random_semiprime(n, rng)
    while True:
        a = int(rng.integers(2, N - 1))
        if math.gcd(a, N) == 1:
            break
    L = work_layout(n, 1)
    gates = controlled_modmul(a, N, 0, L)
    cnt = count_gates(gates, n_work_qubits(n) + 1)
    model = block_count_model(a, N)
    model_ok = all(cnt[k] == model[k] for k in ("ccx", "cswap", "cx", "x"))
    if n <= exhaustive_up_to:
        X = np.arange(N, dtype=np.int64)
    else:
        X = rng.integers(0, N, size=n_inputs).astype(np.int64)
    out = run_bits(gates, pack(n_work_qubits(n) + 1, {0: np.ones_like(X), L.x: X}))
    expected = np.array([(a * int(v)) % N for v in X], dtype=np.int64)
    ok = bool(np.all(unpack(out, L.x) == expected) and not out[n + 1:].any() and out[0].all())
    return {"n": n, "N": N, "a": a, "block": cnt, "model_matches_count": model_ok, "arithmetic_ok": ok,
            "inputs_checked": int(X.size), "exhaustive": n <= exhaustive_up_to}


def fit_poly(ns, ys, powers) -> dict:
    A = np.array([[n ** p for p in powers] for n in ns], float)
    coef, *_ = np.linalg.lstsq(A, np.asarray(ys, float), rcond=None)
    pred = A @ coef
    rel = np.max(np.abs(pred - ys) / np.asarray(ys, float))
    return {"powers": list(powers), "coef": [float(c) for c in coef], "max_rel_residual": float(rel)}


def eval_poly(fit: dict, n: float) -> float:
    return float(sum(c * n ** p for c, p in zip(fit["coef"], fit["powers"])))


def loglog_slope(ns, ys) -> float:
    return float(np.polyfit(np.log(ns), np.log(ys), 1)[0])


# ----------------------------------------------------------------------------------------------- surface code
def surface_code_model(logical_qubits: float, toffoli_depth: float, p: float = 1e-3, t_toffoli_s: float = 10e-6,
                       cycle_s: float = 1e-6, target_failure: float = 0.1) -> dict:
    """Naive model: sequential Toffolis, each limited by the 10 us reaction time; logical error per qubit per
    cycle P_L(d) = 0.1 (p / 0.01)^{(d+1)/2}; smallest odd d with Q_L * cycles * P_L <= target; physical
    qubits = Q_L * 2 (d+1)^2 (data patches only: no routing space, no magic-state factories)."""
    runtime = toffoli_depth * t_toffoli_s
    cycles = runtime / cycle_s
    d = 3
    while logical_qubits * cycles * 0.1 * (p / 0.01) ** ((d + 1) / 2) > target_failure:
        d += 2
    phys = logical_qubits * 2 * (d + 1) ** 2
    return {"runtime_s": runtime, "runtime_days": runtime / 86400, "code_distance": d,
            "physical_qubits_data_patches": phys, "spacetime_qubit_s": phys * runtime}
