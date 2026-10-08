"""Experiment 41: offline re-analysis of a finished hardware record (no IBM access, no API key) — README §5.9.

Input: results/hardware/exp41-multiround-qec_<backend>_<JOB>.json, written by `hardware_run_ibm.py --job` through
qcore.hwjob. items[*].joint is Stim's measurement record (bit for bit, §5.1); items[*].exact is the Stim referee that
build() computed from the day's per-qubit calibration on the submitted line (identical in the pending record);
metrics is analyse()'s output. The fake:fez rehearsal record (Aer with true amplitude damping and no feed-forward
latency) is re-analysed the same way as the control of every method below.

Adds what analyse() does not compute (all classical, from the stored counts):
  1  prediction on the submitted line: ε per round and Λ from the referee counts (items[*].exact), same fits as the
     device series; the uniform p that the referee's detector rates imply;
  2  re-decoding check: majority, greedy lookup and uniform-p MWPM recomputed from the joint counts = the record's;
  3  error mechanisms from detection-event correlations (p_ij method, Google Quantum AI, Nature 595, 383 (2021),
     supplement): every edge of the circuit's detector graph gets a probability fitted to the device data —
     time-like edges (ancilla measurement + reset), space-like and boundary edges (data flips between rounds),
     diagonal edges (mid-round data errors) — with bootstrap 95 % intervals over shots; |1…1⟩ − |0…0⟩ on the same
     qubits isolates the state-dependent (T1) part; the median-calibration model gives the same edges for comparison;
  4  device-fitted DEM: sample the fitted graph (independent errors at the measured rates) and decode it with its
     own MWPM → the LER and Λ those rates imply; counterfactuals (|1⟩ data decaying at the calibrated T1 rate; every
     edge class at its median = no spatial inhomogeneity); the device data decoded with the fitted prior (in sample);
  5  leakage / reset signatures: edge rates vs round index; isolated 'stuck' ancillas (raw syndrome 1 for ≥ 3
     consecutive rounds while both neighbours read 0) and same-ancilla bursts (≥ 3 detection events in one shot),
     device vs the fitted independent-error model;
  6  active vs passive twin on detection events: extra data flips per round in the active circuit → latency window,
     with the rehearsal (no latency, true amplitude damping) as the zero.

    uv run python scripts/reanalyse_hardware.py --job db3s0m2mb58s7388a9s0          # ≈ 50 s on a laptop, no network
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymatching
import stim

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from multiround_qec import hw  # noqa: E402
from multiround_qec.decode import MemoryModel, fit_uniform_p  # noqa: E402
from multiround_qec.feedforward import split_records, undo_active  # noqa: E402
from multiround_qec.stats import rate, wilson  # noqa: E402
from multiround_qec.stimgen import NoiseModel, UniformNoise  # noqa: E402

NAME = hw.NAME
B_EDGES = 200            # bootstrap replicates for edge probabilities
B_MODEL = 60             # bootstrap replicates for the fitted-model LER / Λ (each samples MODEL_SHOTS_BOOT shots)
MODEL_SHOTS = 400_000
MODEL_SHOTS_BOOT = 100_000


# ----------------------------------------------------------------------------------------------- records
def unique_records(joint: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    keys = sorted(joint)
    B = (np.frombuffer("".join(keys).encode(), dtype=np.uint8) - 48).reshape(len(keys), -1).astype(np.uint8)
    return B, np.array([joint[k] for k in keys], dtype=np.int64)


def expand(B: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.repeat(B, w, axis=0)


class Circ:
    """One circuit of a record: model, unique passive-equivalent records with counts, detectors."""

    def __init__(self, it: dict):
        self.label, self.meta, self.exact = it["label"], it["meta"], it.get("exact") or {}
        self.kind, self.d, self.R, self.s = self.meta["kind"], self.meta["d"], self.meta["rounds"], self.meta["state"]
        self.phys = self.meta["phys"]
        self.m = hw.model_of(self.d, self.R, self.s)
        Braw, self.w = unique_records(it["joint"])
        self.Braw = Braw
        self.B = undo_active(Braw, self.d, self.R) if self.kind == "active" else Braw
        det, obs = self.m.detectors(self.B)
        self.D, self.obs = det.astype(np.float64), obs
        self.n = int(self.w.sum())


# ----------------------------------------------------------------------------------------------- detector graph
def symptoms(m: MemoryModel) -> list[dict]:
    """Edges of the circuit's detector graph (structure from the uniform-noise DEM; decomposed components merged by
    XOR into the full symptom), classified by geometry: detector coordinates (x = Stim ancilla index, t = round)."""
    dem = m.dem(UniformNoise(0.01))
    co = m.circuit.get_detector_coordinates()
    out: dict[tuple, int] = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        dets, obs = set(), 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id():
                obs ^= 1
        key = tuple(sorted(dets))
        if not key:
            continue
        if key in out and out[key] != obs:
            raise ValueError(f"symptom {key} with two observable flags")
        out[key] = obs
    d = m.d
    edges = []
    for key, obs in sorted(out.items()):
        xs = [int(round(co[k][0])) for k in key]
        ts = [int(round(co[k][1])) for k in key]
        if len(key) == 1:
            x, t = xs[0], ts[0]
            if x not in (1, 2 * d - 3):
                raise ValueError(f"boundary symptom at interior ancilla {x}")
            q = 0 if (x == 1 and not obs) else 2 * d - 2
            if d == 2:
                q = 0 if not obs else 2
            cls, stim_q, t0 = "boundary", q, t
        elif len(key) == 2:
            (x1, t1), (x2, t2) = sorted(zip(xs, ts), key=lambda v: (v[1], v[0]))
            if x1 == x2 and abs(t1 - t2) == 1:
                cls, stim_q, t0 = "time", x1, min(t1, t2)
            elif t1 == t2 and abs(x1 - x2) == 2:
                cls, stim_q, t0 = "space", (x1 + x2) // 2, t1
            elif abs(x1 - x2) == 2 and abs(t1 - t2) == 1:
                cls, stim_q, t0 = "diag", (x1 + x2) // 2, min(t1, t2)
            else:
                raise ValueError(f"unexpected edge {key} at {list(zip(xs, ts))}")
        else:
            raise ValueError(f"hyperedge {key}")
        edges.append({"dets": key, "obs": obs, "cls": cls, "stim_q": stim_q, "t": t0})
    return edges


def edge_kind(e: dict, R: int) -> str:
    """Physical meaning: data-idle (a data flip in an inter-round window, t = 1 … R−1), data-final (last window +
    data readout, t = R), data-prep (t = 0), anc-first (time-like 0→1: measurement + initial ancilla preparation),
    anc-mr (time-like t→t+1, t ≥ 1: measurement + mid-circuit reset), mid-round (diagonal)."""
    if e["cls"] in ("space", "boundary"):
        return "data-prep" if e["t"] == 0 else ("data-final" if e["t"] == R else "data-idle")
    if e["cls"] == "time":
        return "anc-first" if e["t"] == 0 else "anc-mr"
    return "mid-round"


def fit_edges(D: np.ndarray, w: np.ndarray, edges: list[dict]) -> np.ndarray:
    """p_ij for two-detector edges, the residual single-detector probability for boundary edges:
    p_ij = ½ − ½ √(1 − 4(⟨x_i x_j⟩ − ⟨x_i⟩⟨x_j⟩)/(1 − 2⟨x_i⟩ − 2⟨x_j⟩ + 4⟨x_i x_j⟩)),
    (1 − 2⟨x_i⟩) = (1 − 2 p_i) Π_j (1 − 2 p_ij). Clipped to [1e-7, 0.45]."""
    n = w.sum()
    mu = (w @ D) / n
    M2 = (D.T * w) @ D / n
    p = np.zeros(len(edges))
    prod = np.ones(D.shape[1])
    for k, e in enumerate(edges):
        if len(e["dets"]) == 2:
            i, j = e["dets"]
            num = 4 * (M2[i, j] - mu[i] * mu[j])
            den = 1 - 2 * mu[i] - 2 * mu[j] + 4 * M2[i, j]
            v = 1 - num / den if den > 0 else 1.0
            p[k] = 0.5 - 0.5 * math.sqrt(max(v, 0.0))
            p[k] = min(max(p[k], 1e-7), 0.45)
            prod[i] *= 1 - 2 * p[k]
            prod[j] *= 1 - 2 * p[k]
    for k, e in enumerate(edges):
        if len(e["dets"]) == 1:
            i = e["dets"][0]
            v = (1 - (1 - 2 * mu[i]) / prod[i]) / 2
            p[k] = min(max(v, 1e-7), 0.45)
    return p


def dem_text(edges: list[dict], p: np.ndarray) -> stim.DetectorErrorModel:
    lines = []
    for e, pk in zip(edges, p):
        tg = " ".join(f"D{k}" for k in e["dets"]) + (" L0" if e["obs"] else "")
        lines.append(f"error({float(pk):.10g}) {tg}")
    return stim.DetectorErrorModel("\n".join(lines))


def model_ler(edges, p, shots, seed) -> tuple[int, int]:
    dem = dem_text(edges, p)
    det, obs, _ = dem.compile_sampler(seed=seed).sample(shots)
    mt = pymatching.Matching.from_detector_error_model(dem)
    pred = mt.decode_batch(det)
    return int((pred[:, 0] != obs[:, 0]).sum()), shots


def fitted_prior_ler(c: Circ, edges, p) -> dict:
    mt = pymatching.Matching.from_detector_error_model(dem_text(edges, p))
    pred = mt.decode_batch(c.D.astype(np.uint8))[:, 0]
    k = int((c.w * (pred != c.obs)).sum())
    return rate(k, c.n)


# ----------------------------------------------------------------------------------------------- calibration proxy
@dataclass
class MedianCalNoise(NoiseModel):
    """The calibration model of stimgen.CalibrationNoise with every qubit at the line's median (the record keeps only
    medians): ancilla / |0⟩ readout P(1|0), |1⟩ data readout P(0|1), reset = P(1|0), CX = DEPOLARIZE2(5/4 e_cz),
    data of a |1…1⟩ memory flip with γ = 1 − e^{−t/T1} per measure + reset window, nothing else (sx error, CX-moment
    idling and T2 are not in the record; none flips a Z-memory at the 10⁻³ level)."""
    ro10: float
    ro01: float
    e2q: float
    t1: float
    t_mr: float
    state: int
    name: str = "median calibration"

    def after_reset(self, q):
        return self.ro10

    def before_measure(self, q):
        return self.ro01 if (q % 2 == 0 and self.state == 1) else self.ro10

    def after_cx(self, c, t):
        return 1.25 * self.e2q, 0.0

    def moment_duration(self, kinds, qubits):
        return self.t_mr if "MR" in kinds else 0.0

    def idle(self, q, kind, dur):
        if q % 2 == 0 and self.state == 1 and dur > 0:
            return 1 - math.exp(-dur / self.t1), 0.0, 0.0
        return 0.0, 0.0, 0.0


def median_cal(lc: dict, state: int) -> MedianCalNoise:
    return MedianCalNoise(ro10=lc["readout_p10_median"], ro01=lc["readout_p01_median"], e2q=lc["e2q_median"],
                          t1=lc["t1_median_us"] * 1e-6, t_mr=(lc["t_meas_us"] + lc["t_reset_us"]) * 1e-6, state=state)


def model_edges(m: MemoryModel, model: NoiseModel, edges: list[dict]) -> np.ndarray:
    """Edge probabilities of a noise model's DEM on the same graph (mechanisms merged by symptom)."""
    dem = m.dem(model)
    acc: dict[tuple, float] = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        dets = set()
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
        key = tuple(sorted(dets))
        if key:
            q = acc.get(key, 0.0)
            pk = inst.args_copy()[0]
            acc[key] = q + pk - 2 * q * pk
    return np.array([acc.get(e["dets"], 0.0) for e in edges])


# ----------------------------------------------------------------------------------------------- helpers
def pct(x, lo=2.5, hi=97.5):
    return [float(np.percentile(x, lo)), float(np.percentile(x, hi))]


def summarise_kinds(edges, P0, Pb, R, phys) -> dict:
    """Mean edge probability per physical kind (point and bootstrap interval) and per physical qubit / round."""
    kinds = {}
    for kd in ("data-prep", "data-idle", "data-final", "anc-first", "anc-mr", "mid-round"):
        idx = [k for k, e in enumerate(edges) if edge_kind(e, R) == kd]
        if idx:
            kinds[kd] = {"mean": float(P0[idx].mean()), "ci": pct(Pb[:, idx].mean(1)), "n_edges": len(idx)}
    ia = [k for k, e in enumerate(edges) if edge_kind(e, R) == "anc-mr"]
    i0 = [k for k, e in enumerate(edges) if edge_kind(e, R) == "anc-first"]
    if ia and i0:            # mid-circuit reset error minus initial-preparation error (both edges carry one measurement)
        kinds["reset_minus_init"] = {"mean": float(P0[ia].mean() - P0[i0].mean()),
                                     "ci": pct(Pb[:, ia].mean(1) - Pb[:, i0].mean(1))}
    per_q, per_round = {}, {}
    for kd in ("data-idle", "anc-mr"):
        by_q, by_t = {}, {}
        for k, e in enumerate(edges):
            if edge_kind(e, R) == kd:
                by_q.setdefault(phys[e["stim_q"]], []).append(k)
                by_t.setdefault(e["t"], []).append(k)
        per_q[kd] = {str(q): {"mean": float(P0[ix].mean()), "ci": pct(Pb[:, ix].mean(1))} for q, ix in sorted(by_q.items())}
        per_round[kd] = {str(t): {"mean": float(P0[ix].mean()), "ci": pct(Pb[:, ix].mean(1))} for t, ix in sorted(by_t.items())}
    return {"by_kind": kinds, "by_qubit": per_q, "by_round": per_round}


def slope_vs_round(per_round: dict, Pb_round: dict) -> dict | None:
    """Least-squares slope of an edge class vs round index, interval from the bootstrap replicates."""
    ts = sorted(int(t) for t in per_round)
    if len(ts) < 3:
        return None
    y = np.array([per_round[str(t)]["mean"] for t in ts])
    sl = float(np.polyfit(ts, y, 1)[0])
    reps = np.array([np.polyfit(ts, Pb_round[:, i], 1)[0] for i in range(Pb_round.shape[1])])
    return {"slope_per_round": sl, "ci": pct(reps), "rounds": ts}


def stuck_flags(D: np.ndarray, m: MemoryModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw syndromes from detectors (s^(r) = XOR of the ancilla's detectors up to round r; the reference syndrome is 0
    for |0…0⟩ and |1…1⟩). stuck: an interior ancilla reads 1 for ≥ 3 consecutive rounds while both neighbours read 0
    in those rounds (a data flip sets two neighbours, a measurement or reset error one round; a leaked or unreset
    ancilla reads 1 round after round). burst: ≥ 3 detection events on one ancilla's R + 1 detectors in one shot.
    Returns per row: stuck windows per ancilla (rows × ancillas), burst ancillas (rows), stuck (rows, bool)."""
    d, R = m.d, m.rounds
    a = d - 1
    Dd = D.astype(np.uint8)
    grid = np.zeros((Dd.shape[0], R + 1, a), dtype=np.uint8)
    anc_idx = ((m.det_anc - 1) // 2).astype(int)
    grid[:, m.det_round, anc_idx] = Dd
    S = np.bitwise_xor.accumulate(grid[:, :R, :], axis=1)            # raw syndromes, rounds 0 … R−1
    per_anc = np.zeros((Dd.shape[0], a), dtype=np.int64)
    for i in range(1, a - 1):
        for r in range(R - 2):
            win = S[:, r:r + 3, :]
            per_anc[:, i] += (win[:, :, i].all(1)) & (~win[:, :, i - 1].any(1)) & (~win[:, :, i + 1].any(1))
    burst = (grid.sum(1) >= 3).sum(1)
    return per_anc, burst, per_anc.sum(1) > 0


def stuck_and_bursts(D: np.ndarray, w: np.ndarray, m: MemoryModel, phys=None) -> dict:
    per_anc, burst, stuck = stuck_flags(D, m)
    out = {"stuck_shots": int((w * stuck).sum()), "stuck_windows": int((w @ per_anc).sum()),
           "burst_ancilla_shots": int((w * burst).sum()), "shots": int(w.sum()), "interior_ancillas": max(m.d - 3, 0)}
    if phys is not None:
        out["stuck_windows_by_ancilla"] = {str(phys[2 * i + 1]): int(v) for i, v in enumerate(w @ per_anc) if v}
    return out


# ----------------------------------------------------------------------------------------------- analysis
def analyse_record(rec: dict, rng: np.random.Generator) -> dict:
    circs = [Circ(it) for it in rec["items"]]
    lc = rec["args"]["exp41"]["line_calibration"]
    out = {"circuits": {}}
    edge_cache: dict[tuple, list] = {}
    fits = {}
    t0 = time.perf_counter()
    for c in circs:
        key = (c.d, c.R, c.s)
        if key not in edge_cache:
            edge_cache[key] = symptoms(c.m)
        edges = edge_cache[key]
        P0 = fit_edges(c.D, c.w.astype(float), edges)
        Pb = np.empty((B_EDGES, len(edges)))
        pr = c.w / c.n
        for b in range(B_EDGES):
            wb = rng.multinomial(c.n, pr).astype(float)
            Pb[b] = fit_edges(c.D, wb, edges)
        fits[c.label] = (edges, P0, Pb)
        summ = summarise_kinds(edges, P0, Pb, c.R, c.phys)
        # rates vs round index (leakage / reset build-up)
        trend = {}
        for kd in ("data-idle", "anc-mr"):
            pr_ = summ["by_round"].get(kd, {})
            ts = sorted(int(t) for t in pr_)
            if len(ts) >= 3:
                idx_t = [[k for k, e in enumerate(edges) if edge_kind(e, c.R) == kd and e["t"] == t] for t in ts]
                Pb_round = np.stack([Pb[:, ix].mean(1) for ix in idx_t], 0)
                trend[kd] = slope_vs_round(pr_, Pb_round)
        # median-calibration model on the same graph
        mc = median_cal(lc, c.s)
        Pm = model_edges(c.m, mc, edges)
        med_kinds = {}
        for kd in ("data-prep", "data-idle", "data-final", "anc-first", "anc-mr", "mid-round"):
            idx = [k for k, e in enumerate(edges) if edge_kind(e, c.R) == kd]
            if idx:
                med_kinds[kd] = float(Pm[idx].mean())
        # detection rates of the median model vs the referee (per-qubit model): is the proxy fair?
        from multiround_qec.stimgen import detector_probabilities
        dp = detector_probabilities(c.m.dem(mc))
        mc_by_round = [float(dp[c.m.det_round == t].mean()) for t in range(c.R + 1)]
        entry = {"kind": c.kind, "d": c.d, "rounds": c.R, "state": c.s, "shots": c.n, "edges": summ,
                 "edge_trend_vs_round": trend, "median_cal_model": {"by_kind": med_kinds, "detector_rate_by_round": mc_by_round},
                 "referee_detector_rate_by_round": c.exact.get("detector_rate_by_round"),
                 "leakage_signatures": stuck_and_bursts(c.D, c.w, c.m, c.phys)}
        out["circuits"][c.label] = entry
    out["wall_s_edges"] = time.perf_counter() - t0
    out["_fits"] = fits
    out["_circs"] = circs
    return out


def interior_rate(c: "Circ", w) -> float:
    sel = (c.m.det_round >= 1) & (c.m.det_round <= c.R - 1)
    return float((np.asarray(w, float) @ c.D[:, sel]).sum() / (np.sum(w) * sel.sum()))


def gamma_from_rates(r1: float, r0: float) -> float:
    """Flip probability per window on each of an ancilla's two data neighbours that turns the |0…0⟩ interior detector
    rate r0 into the |1…1⟩ rate r1: (1 − 2 r1) = (1 − 2 r0)(1 − 2γ)²."""
    return float((1 - math.sqrt((1 - 2 * r1) / (1 - 2 * r0))) / 2)


def state_dependent(fits, circs, rng, t_mr: float = 3.344e-6) -> dict:
    """|1…1⟩ − |0…0⟩ on the same qubits (same d, R): γ = (p1 − p0)/(1 − 2 p0) per data-idle edge (a data flip per
    inter-round window that only a decaying |1⟩ has), per circuit and per physical data qubit, with bootstrap."""
    by = {(c.kind, c.d, c.R, c.s): c for c in circs}
    out = {}
    for c in circs:
        if c.kind != "passive" or c.s != 1:
            continue
        z = by.get(("passive", c.d, c.R, 0))
        if z is None:
            continue
        e1, P1, P1b = fits[c.label]
        e0, P0, P0b = fits[z.label]
        if [e["dets"] for e in e0] != [e["dets"] for e in e1]:
            raise ValueError(f"{c.label} and {z.label} have different detector graphs")
        idx = [k for k, e in enumerate(e1) if edge_kind(e, c.R) == "data-idle"]
        g = (P1[idx] - P0[idx]) / (1 - 2 * P0[idx])
        gb = (P1b[:, idx] - P0b[:, idx]) / (1 - 2 * P0b[:, idx])
        perq = {}
        for j, k in enumerate(idx):
            perq.setdefault(c.phys[e1[k]["stim_q"]], []).append(j)
        # all state-dependent mechanisms together, from interior detector rates (the referee's per-qubit calibration
        # model gives the same quantity: it is the calibrated T1 flip of the data per window, averaged over the code)
        g_det = gamma_from_rates(interior_rate(c, c.w), interior_rate(z, z.w))
        gdb = [gamma_from_rates(interior_rate(c, rng.multinomial(c.n, c.w / c.n)), interior_rate(z, rng.multinomial(z.n, z.w / z.n)))
               for _ in range(B_EDGES)]
        ri = lambda it: float(np.mean(it.exact["detector_rate_by_round"][1:-1]))  # noqa: E731
        g_ref = gamma_from_rates(ri(c), ri(z)) if c.exact and z.exact else None
        out[c.label] = {"twin_zero": z.label, "gamma_mean": float(g.mean()), "ci": pct(gb.mean(1)),
                        "gamma_median_edges": float(np.median(g)),
                        "from_detector_rates": {"device": g_det, "ci": pct(gdb), "referee": g_ref,
                                                "device_interior_rate": [interior_rate(c, c.w), interior_rate(z, z.w)],
                                                "referee_interior_rate": [ri(c), ri(z)] if g_ref is not None else None},
                        "equivalent_window_s": None if not g_ref else {
                            "note": "scheduled measure + reset window × ln(1 − γ_data-idle) / ln(1 − γ_referee): the idle time "
                                    "at the referee's per-qubit T1 that gives the measured data flips",
                            "scheduled_s": t_mr, "value": t_mr * math.log(1 - g.mean()) / math.log(1 - g_ref),
                            "ci": [t_mr * math.log(1 - x) / math.log(1 - g_ref) for x in pct(gb.mean(1))]},
                        "by_qubit": {str(q): {"gamma": float(g[ix].mean()), "ci": pct(gb[:, ix].mean(1))} for q, ix in sorted(perq.items())}}
    return out


def fitted_models(fits, circs, lc) -> dict:
    """Section 4: sample the device-fitted graph; counterfactuals for the |1…1⟩ series."""
    t0 = time.perf_counter()
    gamma_cal = 1 - math.exp(-(lc["t_meas_us"] + lc["t_reset_us"]) / lc["t1_median_us"])
    by = {(c.kind, c.d, c.R, c.s): c for c in circs}
    out = {"gamma_cal_median": gamma_cal, "model_shots": MODEL_SHOTS, "bootstrap": {"replicates": B_MODEL, "shots": MODEL_SHOTS_BOOT}}
    variants = ("fitted", "data_decay_at_calibration", "homogeneous")
    res = {v: {} for v in variants}
    boots = {v: {} for v in variants}
    for c in circs:
        if c.kind != "passive":
            continue
        edges, P, Pb = fits[c.label]
        seed = zlib.crc32(f"model|{c.label}".encode()) & 0x7FFFFFFF
        k, n = model_ler(edges, P, MODEL_SHOTS if c.s == 1 else MODEL_SHOTS // 4, seed)
        res["fitted"][c.label] = {"k": k, "n": n, "rate": k / n, "ci": list(wilson(k, n)[1:])}
        res["fitted"][c.label]["device_mwpm_fitted_prior"] = fitted_prior_ler(c, edges, P)
        if c.s != 1:
            continue
        z = by.get(("passive", c.d, c.R, 0))
        variants_P = {}
        if z is not None:
            _, P0, P0b = fits[z.label]
            idx = np.array([edge_kind(e, c.R) in ("data-idle",) for e in edges])
            g = (P - P0) / (1 - 2 * P0)
            scale = gamma_cal / max(float(np.mean(g[idx])), 1e-9)
            Pc = P.copy()
            gc = np.clip(g * scale, 0, 0.45)
            Pc[idx] = (P0 + gc - 2 * P0 * gc)[idx]
            variants_P["data_decay_at_calibration"] = (Pc, scale)
        Ph = P.copy()
        for kd in {edge_kind(e, c.R) for e in edges}:
            ix = [k for k, e in enumerate(edges) if edge_kind(e, c.R) == kd]
            Ph[ix] = np.median(P[ix])
        variants_P["homogeneous"] = (Ph, None)
        for v, (Pv, scale) in variants_P.items():
            k, n = model_ler(edges, Pv, MODEL_SHOTS, seed + 1)
            res[v][c.label] = {"k": k, "n": n, "rate": k / n, "ci": list(wilson(k, n)[1:])}
            if scale is not None:
                res[v][c.label]["decay_scale"] = scale
        # bootstrap (parameter uncertainty): refit from resampled shots → resample the model
        for b in range(B_MODEL):
            Pbb = Pb[b]
            boots["fitted"].setdefault(c.label, []).append(model_ler(edges, Pbb, MODEL_SHOTS_BOOT, seed + 100 + b)[0])
    out["ler"] = res
    # Λ of the |1…1⟩ series under each variant (profile likelihood on the simulated counts) + bootstrap of the fitted
    lam = {}
    ones = sorted([c for c in circs if c.kind == "passive" and c.s == 1], key=lambda c: c.d)
    ds = [c.d for c in ones]
    for v in variants:
        if not all(c.label in res[v] for c in ones):
            continue
        per_d = {str(c.d): hw.series_point([c.R], [res[v][c.label]["k"]], [res[v][c.label]["n"]]) for c in ones}
        sr = hw.series_lambdas(ds, per_d)
        g = sr["lambda_global"]
        lam[v] = {"lambda": g["lambda"], "ci_sim": g["ci"], "text": g["text"], "fit": g["fit"],
                  "eps": {d: per_d[d]["eps"] for d in per_d}}
    if all(c.label in boots["fitted"] for c in ones):
        reps = []
        for b in range(B_MODEL):
            ks = [boots["fitted"][c.label][b] for c in ones]
            if min(ks) == 0:
                eps = [max(hw.series_point([c.R], [k], [MODEL_SHOTS_BOOT])["eps"], 1e-9) for c, k in zip(ones, ks)]
            else:
                eps = [hw.series_point([c.R], [k], [MODEL_SHOTS_BOOT])["eps"] for c, k in zip(ones, ks)]
            sl = np.polyfit(ds, np.log(eps), 1)[0]
            reps.append(math.exp(-2 * sl))
        lam["fitted"]["ci_bootstrap_params"] = pct(reps)
        lam["fitted"]["bootstrap_note"] = ("Λ from a log-linear least-squares fit of the replicate ε_d; replicates refit "
                                           "the edges on resampled device shots and resample the model")
    out["lambda_one"] = lam
    out["wall_s"] = time.perf_counter() - t0
    return out


def referee_series(items) -> dict:
    """Section 1: ε per round and Λ of the Stim referee (items[*].exact, 20 000 shots per circuit, the day's per-qubit
    calibration on the submitted line), with the fits the device series uses."""
    out = {}
    for s in (0, 1):
        rows = [it for it in items if it["meta"]["kind"] == "passive" and it["meta"]["state"] == s]
        ds = sorted({it["meta"]["d"] for it in rows})
        for dec in ("mwpm_calib", "majority", "greedy_lut"):
            per_d = {}
            for d in ds:
                rr = sorted((it for it in rows if it["meta"]["d"] == d), key=lambda it: it["meta"]["rounds"])
                per_d[str(d)] = hw.series_point([it["meta"]["rounds"] for it in rr], [it["exact"][dec]["k"] for it in rr],
                                                [it["exact"][dec]["n"] for it in rr])
                per_d[str(d)]["ler"] = [it["exact"][dec]["rate"] for it in rr]
            sr = hw.series_lambdas(ds, per_d)
            g = sr["lambda_global"]
            out[f"{hw.STATES[s]}_{dec}"] = {
                "per_d": {d: {"eps": v["eps"], "ci": v["ci"], "failures": v["failures"], "shots": v["shots"]} for d, v in per_d.items()},
                "lambda_global": None if g is None else {k: g[k] for k in ("lambda", "ci", "text", "verdict", "fit")},
                "lambda_pairs": sr["lambda_pairs"]}
    return out


def referee_uniform_p(items) -> dict:
    """The uniform p whose detector rates best match the referee's per-round detector rates (expected counts at
    20 000 shots), joint per state: the referee's own 'physical p' on the scale of uniform_p_joint."""
    out = {}
    for s in (0, 1):
        ms, ks, ns = [], [], []
        for it in items:
            if it["meta"]["kind"] != "passive" or it["meta"]["state"] != s:
                continue
            m = hw.model_of(it["meta"]["d"], it["meta"]["rounds"], s)
            n = it["exact"]["stim_shots"]
            br = np.array(it["exact"]["detector_rate_by_round"])
            ms.append(m)
            ks.append(np.round(br[m.det_round] * n))
            ns.append(n)
        f = fit_uniform_p(ms, ks, ns)
        out[hw.STATES[s]] = {"p": f["p"], "ci": f["ci"]}
    return out


def redecode_check(circs, rec) -> dict:
    """Section 2: majority, greedy lookup and uniform-p MWPM recomputed from the joint counts (the calibration-prior
    MWPM needs the per-qubit calibration, which the record does not keep)."""
    C = rec["metrics"]["circuits"]
    ok, rows = True, {}
    for c in circs:
        rec_ = expand(c.B, c.w)
        mv = int(c.m.majority_fail(rec_).sum())
        gr = int(c.m.greedy_fail(rec_).sum())
        up = C[c.label]["uniform_p"]["p"]
        mu = int(c.m.mwpm_fail(rec_, c.m.matcher(UniformNoise(up))).sum())
        want = (C[c.label]["majority"]["k"], C[c.label]["greedy_lut"]["k"], C[c.label]["mwpm_uniform"]["k"])
        rows[c.label] = {"majority": mv, "greedy_lut": gr, "mwpm_uniform": mu, "record": list(want)}
        ok &= (mv, gr, mu) == want
        if c.kind == "active":
            S, M = split_records(expand(c.Braw, c.w), c.d, c.R)
            direct = int((((M ^ c.s).sum(1) * 2) > c.d).sum())
            rows[c.label]["active_direct"] = direct
            ok &= direct == C[c.label]["active_direct"]["k"]
    return {"all_equal": bool(ok), "circuits": rows}


def active_latency(fits, circs, lc) -> dict:
    """Section 6: extra data flips per inter-round window in the active circuit over its passive twin (data-idle edges:
    space-like for the middle data qubit, boundary for the two end qubits), bootstrap interval, converted into a
    latency window (a) at the calibrated median T1 and (b) at the twin's own measured decay rate per scheduled
    window (state-dependent part, |1…1⟩ only)."""
    by = {(c.kind, c.d, c.R, c.s): c for c in circs}
    t_mr = (lc["t_meas_us"] + lc["t_reset_us"]) * 1e-6
    T1 = lc["t1_median_us"] * 1e-6
    out = {}
    for c in circs:
        if c.kind != "active":
            continue
        tw = by.get(("passive", c.d, c.R, c.s))
        if tw is None:
            continue
        ea, Pa, Pab = fits[c.label]
        et, Pt, Ptb = fits[tw.label]
        idx = [k for k, e in enumerate(ea) if edge_kind(e, c.R) == "data-idle"]
        g = ((Pa[idx] - Pt[idx]) / (1 - 2 * Pt[idx])).mean()
        gb = ((Pab[:, idx] - Ptb[:, idx]) / (1 - 2 * Ptb[:, idx])).mean(1)
        rows = {"twin": tw.label, "extra_flip_per_window": float(g), "ci": pct(gb),
                "active_data_idle": {"mean": float(Pa[idx].mean()), "ci": pct(Pab[:, idx].mean(1))},
                "twin_data_idle": {"mean": float(Pt[idx].mean()), "ci": pct(Ptb[:, idx].mean(1))},
                "interior_detector_rate": {
                    "active": float(np.mean(hwrate(c)[1:-1])), "twin": float(np.mean(hwrate(tw)[1:-1]))}}
        conv = lambda x: float(-T1 * math.log(1 - x)) if 0 < x < 1 else (0.0 if x <= 0 else None)  # noqa: E731
        rows["t_ff_at_calibrated_T1_s"] = conv(g)
        rows["t_ff_at_calibrated_T1_ci_s"] = [conv(v) for v in pct(gb)]
        z = by.get(("passive", c.d, c.R, 0))
        if c.s == 1 and z is not None:
            _, P0, P0b = fits[z.label]
            gs = ((Pt[idx] - P0[idx]) / (1 - 2 * P0[idx])).mean()
            gsb = ((Ptb[:, idx] - P0b[:, idx]) / (1 - 2 * P0b[:, idx])).mean(1)
            rate_dev = -math.log(1 - gs) / t_mr
            rows["twin_state_dependent_flip_per_window"] = {"gamma": float(gs), "ci": pct(gsb)}
            rows["t_ff_at_device_decay_rate_s"] = float(-math.log(1 - g) / rate_dev) if 0 < g < 1 else 0.0
            ratio = -np.log(1 - np.clip(gb, -0.4, 0.4)) / -np.log(1 - np.clip(gsb, 1e-6, 0.4)) * t_mr
            rows["t_ff_at_device_decay_rate_ci_s"] = pct(ratio)
            rows["note"] = ("(a) assumes the calibrated median T1 and charges every extra flip to idling; (b) assumes the "
                            "passive window's state-dependent flips happen within the scheduled measure + reset window "
                            f"({t_mr * 1e6:.3f} µs), i.e. measures the latency in units of the device's own decay")
        out[c.label] = rows
    return out


def device_greedy_series(rec) -> dict:
    """ε per round and Λ of the greedy per-round lookup on the device (the record's series cover MWPM and majority)."""
    C = rec["metrics"]["circuits"]
    out = {}
    for s in (0, 1):
        rows = [c for c in C.values() if c["kind"] == "passive" and c["state"] == s]
        ds = sorted({c["d"] for c in rows})
        per_d = {}
        for d in ds:
            rr = sorted((c for c in rows if c["d"] == d), key=lambda c: c["rounds"])
            per_d[str(d)] = hw.series_point([c["rounds"] for c in rr], [c["greedy_lut"]["k"] for c in rr],
                                            [c["greedy_lut"]["n"] for c in rr])
        g = hw.series_lambdas(ds, per_d)["lambda_global"]
        out[f"{hw.STATES[s]}_greedy_lut"] = {"per_d": {d: {"eps": v["eps"], "ci": v["ci"]} for d, v in per_d.items()},
                                            "lambda_global": {k: g[k] for k in ("lambda", "ci", "text", "verdict")}}
    return out


def ff_consistency(act: dict, lc: dict) -> dict:
    """Does an extra data flip γ_x per window explain the device's LER cost of feed-forward? Median-calibration model
    with the data flip per window set to γ_d (calibrated T1, or the twin's measured data-idle rate), plus γ_x after
    every MR; greedy LER with and without γ_x (400 000 Stim shots each)."""
    a = act.get("act_d03_r04_one")
    if not a:
        return {}
    m = hw.model_of(3, 4, 1)

    @dataclass
    class FixedFlip(MedianCalNoise):
        gd: float = 0.0
        gx: float = 0.0

        def idle(self, q, kind, dur):
            return (self.gd, 0.0, 0.0) if (q % 2 == 0 and dur > 0) else (0.0, 0.0, 0.0)

        def extra_idle_after_mr(self, q):
            return (self.gx, 0.0, 0.0) if q % 2 == 0 else (0.0, 0.0, 0.0)

    base = median_cal(lc, 1)
    gcal = 1 - math.exp(-base.t_mr / base.t1)
    out = {"gamma_x": a["extra_flip_per_window"], "device_delta": None}
    for name, gd in (("calibrated_decay", gcal), ("device_twin_data_idle", a["twin_data_idle"]["mean"])):
        row = {}
        for tag, gx in (("without", 0.0), ("with", a["extra_flip_per_window"])):
            mdl = FixedFlip(ro10=base.ro10, ro01=base.ro01, e2q=base.e2q, t1=base.t1, t_mr=base.t_mr, state=1, gd=gd, gx=gx)
            r = m.noisy(mdl, active_ff=True).compile_sampler(seed=7).sample(400_000).astype(np.uint8)
            row[tag] = float(m.greedy_fail(r).mean())
        row["delta"] = row["with"] - row["without"]
        row["gamma_d"] = gd
        out[name] = row
    return out


def leakage_vs_model(fits, circs, rec) -> dict:
    """Section 5: the stuck / burst statistics of the device against the same statistics on shots sampled from the
    device-fitted DEM (independent errors at the measured rates; 10× the device shots); and, per circuit, the record's
    uniform-prior MWPM failure rate in shots with and without a stuck ancilla, and the LER with those shots removed
    (a post-selection diagnostic, not a result)."""
    C = rec["metrics"]["circuits"]
    out = {}
    for c in circs:
        if c.kind != "passive" or c.R < 4:
            continue
        edges, P, _ = fits[c.label]
        dem = dem_text(edges, P)
        ns = 10 * c.n
        det, _, _ = dem.compile_sampler(seed=zlib.crc32(f"leak|{c.label}".encode()) & 0x7FFFFFFF).sample(ns)
        mdl = stuck_and_bursts(det.astype(np.float64), np.ones(ns, dtype=np.int64), c.m, c.phys)
        dev = stuck_and_bursts(c.D, c.w, c.m, c.phys)
        row = {"device": dev, "model_per_device_shots": {k: (v / 10 if isinstance(v, int) else {q: x / 10 for q, x in v.items()})
                                                         for k, v in mdl.items() if k not in ("shots", "interior_ancillas")}}
        # failures with / without a stuck ancilla (uniform-prior MWPM: reproduces the record offline)
        up = C[c.label]["uniform_p"]["p"]
        mt = c.m.matcher(UniformNoise(up))
        fail = (mt.decode_batch(c.D.astype(np.uint8))[:, 0] != c.obs)
        _, _, stuck = stuck_flags(c.D, c.m)
        kf, nf = int((c.w * (fail & stuck)).sum()), int((c.w * stuck).sum())
        ko, no = int((c.w * (fail & ~stuck)).sum()), int((c.w * ~stuck).sum())
        row["mwpm_uniform_failures"] = {"with_stuck": rate(kf, nf) if nf else None, "without_stuck": rate(ko, no),
                                        "all": rate(kf + ko, nf + no)}
        out[c.label] = row
    # Λ of the |1…1⟩ series after removing shots with a stuck ancilla (diagnostic)
    ones = sorted([c for c in circs if c.kind == "passive" and c.s == 1], key=lambda c: c.d)
    if ones and all(c.label in out for c in ones):
        per_d = {str(c.d): hw.series_point([c.R], [out[c.label]["mwpm_uniform_failures"]["without_stuck"]["k"]],
                                           [out[c.label]["mwpm_uniform_failures"]["without_stuck"]["n"]]) for c in ones}
        g = hw.series_lambdas([c.d for c in ones], per_d)["lambda_global"]
        out["one_mwpm_uniform_lambda_without_stuck_shots"] = {"lambda": g["lambda"], "ci": g["ci"], "text": g["text"]}
    return out


def ladder(fits, circs, lc) -> dict:
    """Section 4b: which mechanism costs Λ (|1…1⟩ series). Start from the median-calibration model's edge probabilities
    on the same graph, then put in the device-fitted values class by class (data-idle → data-final + prep → mid-round →
    ancilla), and the reverse: the device-fitted model with one class reverted to the median-calibration value. Each
    variant is sampled (MODEL_SHOTS) and decoded with its own MWPM."""
    ones = sorted([c for c in circs if c.kind == "passive" and c.s == 1], key=lambda c: c.d)
    groups = [("data-idle",), ("data-final", "data-prep"), ("mid-round",), ("anc-first", "anc-mr")]
    names = ["data-idle", "data-final+prep", "mid-round", "ancilla"]
    variants = {"median_calibration": [], **{f"+{n}": [] for n in names}, **{f"device_but_{n}_at_calibration": [] for n in names}}
    for c in ones:
        edges, P, _ = fits[c.label]
        Pm = model_edges(c.m, median_cal(lc, 1), edges)
        kinds = np.array([edge_kind(e, c.R) for e in edges])
        seed = zlib.crc32(f"ladder|{c.label}".encode()) & 0x7FFFFFFF
        cur = Pm.copy()
        variants["median_calibration"].append(model_ler(edges, np.clip(cur, 1e-7, 0.45), MODEL_SHOTS, seed))
        for n, g in zip(names, groups):
            sel = np.isin(kinds, g)
            cur[sel] = P[sel]
            variants[f"+{n}"].append(model_ler(edges, np.clip(cur, 1e-7, 0.45), MODEL_SHOTS, seed + 1))
            rev = P.copy()
            rev[sel] = Pm[sel]
            variants[f"device_but_{n}_at_calibration"].append(model_ler(edges, np.clip(rev, 1e-7, 0.45), MODEL_SHOTS, seed + 2))
    ds = [c.d for c in ones]
    out = {}
    for v, kn in variants.items():
        per_d = {str(d): hw.series_point([4], [k], [n]) for d, (k, n) in zip(ds, kn)}
        g = hw.series_lambdas(ds, per_d)["lambda_global"]
        out[v] = {"ler": {str(d): k / n for d, (k, n) in zip(ds, kn)}, "failures": {str(d): k for d, (k, _) in zip(ds, kn)},
                  "lambda": None if g is None else g["lambda"], "ci_sim": None if g is None else g["ci"],
                  "text": None if g is None else g["text"]}
    out["note"] = ("'+X' accumulates left to right: +ancilla = every class at the device value (= the fitted model, "
                   "different seed); 'device_but_X_at_calibration' reverts one class")
    return out


def hwrate(c: Circ) -> list[float]:
    return [float((c.w @ c.D[:, c.m.det_round == t]).sum() / (c.n * (c.m.det_round == t).sum())) for t in range(c.R + 1)]


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--job", required=True)
    ap.add_argument("--backend", default="ibm_fez")
    ap.add_argument("--dir", default=str(ROOT / "results" / "hardware"))
    ap.add_argument("--rehearsal", default="exp41-multiround-qec_fake_fez_local.json")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.perf_counter()
    hd = Path(a.dir)
    rec = json.loads((hd / f"{NAME}_{a.backend}_{a.job}.json").read_text())
    pend_p = hd / f"{NAME}_pending_{a.job}.json"
    pend = json.loads(pend_p.read_text()) if pend_p.exists() else None
    rng = np.random.default_rng(a.seed)
    lc = rec["args"]["exp41"]["line_calibration"]

    dev = analyse_record(rec, rng)
    sd = state_dependent(dev["_fits"], dev["_circs"], rng, (lc["t_meas_us"] + lc["t_reset_us"]) * 1e-6)
    models = fitted_models(dev["_fits"], dev["_circs"], lc)
    act = active_latency(dev["_fits"], dev["_circs"], lc)
    leak = leakage_vs_model(dev["_fits"], dev["_circs"], rec)
    ffc = ff_consistency(act, lc)
    ffc["device_delta"] = rec["metrics"]["active"]["act_d03_r04_one"]["feedforward_cost"]
    ffc["record_t_ff_fit"] = {k: rec["metrics"]["active"]["act_d03_r04_one"]["t_ff_fit"][k] for k in ("t_ff_s", "ci_s", "stim_active_ler", "t_ff_grid_s")}
    lad = ladder(dev["_fits"], dev["_circs"], lc)
    out = {
        "source": {"record": f"{NAME}_{a.backend}_{a.job}.json", "pending": pend_p.name if pend else None,
                   "job": a.job, "backend": a.backend, "calibration_last_update": rec["calibration"].get("last_update"),
                   "referee_identical_in_pending_record": bool(pend and all(x["exact"] == y["exact"] for x, y in zip(pend["items"], rec["items"]))),
                   "line": rec["args"]["exp41"]["line_choice"]["line"], "seed": a.seed,
                   "usage": {"pending_usage_consumed_s": (pend or {}).get("usage_before", {}).get("usage_consumed_seconds"),
                             "after_usage_consumed_s": (rec.get("usage_after") or {}).get("usage_consumed_seconds"),
                             "after_usage_remaining_s": (rec.get("usage_after") or {}).get("usage_remaining_seconds"),
                             "quantum_seconds": rec.get("quantum_seconds")}},
        "prediction_submitted_line": {"series": referee_series(rec["items"]), "uniform_p_joint": referee_uniform_p(rec["items"])},
        "redecode_check": redecode_check(dev["_circs"], rec),
        "edges": dev["circuits"],
        "state_dependent_data_flip": sd,
        "fitted_model": models,
        "mechanism_ladder_one": lad,
        "leakage_vs_model": leak,
        "active_latency": act,
        "active_latency_consistency": ffc,
        "device_greedy_series": device_greedy_series(rec),
    }
    # control: the fake:fez rehearsal (true amplitude damping, no feed-forward latency) through the same edge analysis
    rp = hd / a.rehearsal
    if rp.exists():
        rrec = json.loads(rp.read_text())
        reh = analyse_record(rrec, np.random.default_rng(a.seed + 1))
        rsd = state_dependent(reh["_fits"], reh["_circs"], np.random.default_rng(a.seed + 2), rrec["args"]["exp41"]["idle_delay_dt"]["MR"] * rrec["args"]["exp41"]["dt_s"])
        rlc = rrec["args"]["exp41"]["line_calibration"]
        ract = active_latency(reh["_fits"], reh["_circs"], rlc)
        # ground truth of the rehearsal: fake:fez's own T1 on the qubits of the |1…1⟩ circuits (offline, no network)
        truth = {}
        try:
            from qiskit_ibm_runtime.fake_provider import FakeFez
            props = FakeFez().properties()
            win = rrec["args"]["exp41"]["idle_delay_dt"]["MR"] * rrec["args"]["exp41"]["dt_s"]
            for c in reh["_circs"]:
                if c.kind == "passive" and c.s == 1:
                    dq = [c.phys[i] for i in range(0, 2 * c.d - 1, 2)]
                    truth[c.label] = float(np.mean([1 - math.exp(-win / props.t1(q)) for q in dq]))
        except Exception as e:      # noqa: BLE001
            truth = {"unavailable": repr(e)[:120]}
        out["rehearsal_control"] = {
            "record": rp.name,
            "state_dependent_data_flip": rsd, "gamma_true_amplitude_damping_mean": truth,
            "active_latency": ract,
            "edges_summary": {lab: v["edges"]["by_kind"] for lab, v in reh["circuits"].items()},
            "leakage_signatures": {lab: v["leakage_signatures"] for lab, v in reh["circuits"].items()}}
    out["wall_s"] = time.perf_counter() - t0
    p = hd / f"{NAME}_{a.backend}_{a.job}_offline.json"
    p.write_text(json.dumps(strip(out), indent=1))
    print(f"wrote {p} in {out['wall_s']:.0f} s")
    _print(strip(out))


def _print(o):
    print("redecode check:", o["redecode_check"]["all_equal"])
    for k, v in o["prediction_submitted_line"]["series"].items():
        g = v["lambda_global"]
        print(f"referee {k}: " + ", ".join(f"d={d}: {x['eps']:.2e}" for d, x in v["per_d"].items()) + (f"; {g['text']}" if g else ""))
    print("referee uniform p:", o["prediction_submitted_line"]["uniform_p_joint"])
    for lab, v in o["edges"].items():
        bk = v["edges"]["by_kind"]
        print(f"{lab:20s} " + " ".join(f"{k} {x['mean']:.4f}" for k, x in bk.items()), "| med-cal",
              " ".join(f"{k} {x:.4f}" for k, x in v["median_cal_model"]["by_kind"].items()), "| leak", v["leakage_signatures"])
    print("state-dependent:", {k: (round(v["gamma_mean"], 4), [round(x, 4) for x in v["ci"]]) for k, v in o["state_dependent_data_flip"].items()})
    print("fitted model λ:", json.dumps(o["fitted_model"]["lambda_one"])[:800])
    print("fitted model ler:", {v: {k: x["rate"] for k, x in d.items() if "_one" in k} for v, d in o["fitted_model"]["ler"].items()})
    print("active:", json.dumps(o["active_latency"])[:1500])
    print("ff consistency:", json.dumps(o["active_latency_consistency"])[:900])
    print("greedy series:", {k: v["lambda_global"]["text"] for k, v in o["device_greedy_series"].items()})
    print("sd from rates:", {k: v["from_detector_rates"] for k, v in o["state_dependent_data_flip"].items()})
    for k, v in o["mechanism_ladder_one"].items():
        if isinstance(v, dict):
            print(f"ladder {k:45s} Λ {v['text']}  LER {v['ler']}")
    for k, v in o["leakage_vs_model"].items():
        if k.startswith("pas"):
            print(k, "dev stuck", v["device"]["stuck_windows"], "model", v["model_per_device_shots"]["stuck_windows"],
                  "bursts dev", v["device"]["burst_ancilla_shots"], "model", v["model_per_device_shots"]["burst_ancilla_shots"],
                  "by anc dev", v["device"].get("stuck_windows_by_ancilla"), "fail w/ stuck", v["mwpm_uniform_failures"]["with_stuck"],
                  "w/o", v["mwpm_uniform_failures"]["without_stuck"]["rate"])
        else:
            print(k, v)
    if "rehearsal_control" in o:
        rc = o["rehearsal_control"]
        print("rehearsal sd:", {k: round(v["gamma_mean"], 4) for k, v in rc["state_dependent_data_flip"].items()}, "truth", rc["gamma_true_amplitude_damping_mean"])
        print("rehearsal active:", json.dumps(rc["active_latency"])[:1200])


if __name__ == "__main__":
    main()
