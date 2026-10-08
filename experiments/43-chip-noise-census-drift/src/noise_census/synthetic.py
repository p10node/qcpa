"""Synthetic census records with known ground truth, for the tests (estimators and aggregation).

A synthetic device is a path of n qubits (edges i–i+1, two colours). Readout flips are independent per qubit with
rates e01/e10, plus optional correlated pair flips (qubits u, v flip together with probability `pair_rate` on top) and
optional bursts (every qubit flips with probability `burst_rate` per shot). RB survival follows P0(m) = B + A p^m,
T1 / Ramsey follow the analysis model exactly. Counts are qubit-ordered strings like the harness writes them."""
from __future__ import annotations

import numpy as np


def _counts(B: np.ndarray) -> dict:
    keys, cnt = np.unique(B.astype(np.uint8), axis=0, return_counts=True)
    return {"".join(map(str, k)): int(c) for k, c in zip(keys, cnt)}


def synthetic_record(n: int = 16, shots: int = 4000, seed: int = 0, tag: str = "2026-10-01", backend: str = "ibm_synth",
                     fake: bool = False, e01=None, e10=None, pair: tuple[int, int] | None = None, pair_rate: float = 0.0,
                     burst_rate: float = 0.0, epc=None, t1_us=None, t2_us=None, rb_lengths=(1, 4, 16, 64),
                     taus_us=(5.0, 20.0, 80.0), n_random: int = 4, calibration_scale: float = 1.0) -> dict:
    rng = np.random.default_rng(seed)
    e01 = np.full(n, 0.01) if e01 is None else np.asarray(e01, float)
    e10 = np.full(n, 0.02) if e10 is None else np.asarray(e10, float)
    epc = np.full(n, 5e-4) if epc is None else np.asarray(epc, float)
    t1 = np.full(n, 150.0) if t1_us is None else np.asarray(t1_us, float)
    t2 = np.full(n, 100.0) if t2_us is None else np.asarray(t2_us, float)
    nbar = 0.8333333333333334
    qubits = list(range(n))
    edges = [[i, i + 1] for i in range(n - 1)]
    cal = {"qubits": qubits, "t1_us": list(t1 * calibration_scale), "t2_us": list(t2 * calibration_scale),
           "readout_error": list((e01 + e10) / 2 * calibration_scale), "p1_given_0": list(e01 * calibration_scale),
           "p0_given_1": list(e10 * calibration_scale), "sx_error": list(epc / nbar * calibration_scale),
           "x_error": list(epc / nbar * calibration_scale), "sx_duration_ns": [24.0] * n, "edges": edges,
           "cz_error": [3e-3] * len(edges), "cz_duration_ns": [84.0] * len(edges), "last_update": tag, "source": "synthetic"}
    plan = {"backend": backend, "num_qubits": n, "qubits": qubits, "edges": edges, "excluded_edges": [],
            "colours": [edges[0::2], edges[1::2], []], "dt": None, "granularity": 1, "min_length": 1,
            "calibration": cal, "config": {}}
    items = []

    def readout_bits(prep: np.ndarray) -> np.ndarray:
        flip = np.where(prep[None, :] == 0, rng.random((shots, n)) < e01, rng.random((shots, n)) < e10)
        if pair is not None and pair_rate > 0:
            both = rng.random(shots) < pair_rate
            flip[both, pair[0]] = True
            flip[both, pair[1]] = True
        if burst_rate > 0:
            flip |= (rng.random(shots) < burst_rate)[:, None]
        return (prep[None, :] ^ flip).astype(np.uint8)

    preps = [("ro_zeros", np.zeros(n, int)), ("ro_ones", np.ones(n, int))]
    preps += [(f"ro_rand{k}", rng.integers(2, size=n)) for k in range(n_random)]
    for lab, prep in preps:
        items.append({"label": lab, "meta": {"family": "readout", "measured": qubits}, "physical_qubits": [],
                      "exact": {"target": "".join(map(str, prep))}, "counts": _counts(readout_bits(prep)),
                      "shots": shots, "ops": {}})
    p = 1 - 2 * epc
    Bfl = 0.5 * (1 - e01) + 0.5 * e10
    A = 1 - e01 - Bfl
    for m in rb_lengths:
        for k in range(2):
            P0 = Bfl + A * p ** m
            bits = (rng.random((shots, n)) > P0[None, :]).astype(np.uint8)
            items.append({"label": f"rb_m{m:03d}_s{k}", "meta": {"family": "rb", "m": m, "seq": k, "measured": qubits},
                          "physical_qubits": [], "exact": {"target": "0" * n}, "counts": _counts(bits), "shots": shots,
                          "ops": {"sx": int(round(nbar * n * (m + 1))), "x": 0}})
    for kind in ("t1", "t2"):
        for tau in taus_us:
            x = np.exp(-tau / (t1 if kind == "t1" else t2))
            P1 = e01 + (1 - e01 - e10) * (x if kind == "t1" else (1 + x) / 2)
            bits = (rng.random((shots, n)) < P1[None, :]).astype(np.uint8)
            items.append({"label": f"{kind}_tau{tau:g}", "meta": {"family": kind, "tau_us": tau, "measured": qubits},
                          "physical_qubits": [], "exact": {}, "counts": _counts(bits), "shots": shots, "ops": {}})
    items[0]["meta"]["plan"] = plan
    return {"name": "exp43-noise-census", "timestamp": f"{tag}T06:00:00+00:00", "backend": backend, "fake": fake,
            "shots": shots, "job_id": f"synthetic{seed}", "args": {"tag": tag}, "items": items, "metrics": None}
