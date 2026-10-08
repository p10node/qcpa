"""GHZ fidelity estimators from Z- and X-basis readout (device counts or Stim samples), with shot-bootstrap CIs.

Generators of |GHZ_n⟩: g_i = Z_i Z_{i+1} (i = 0 … n−2) and g_n = X^⊗n. From the two readout settings:
  F_TG  = 1 − Σ_i (1 − ⟨g_i⟩)/2                      Tóth–Gühne generator bound (PRL 94, 060501 (2005)): F ≥ F_TG
  F_pop = P(0…0) + P(1…1) − (1 − ⟨X^⊗n⟩)/2          two-setting bound: P_Z and (1+X^⊗n)/2 are commuting projectors
                                                     whose product is |GHZ⟩⟨GHZ|, so F ≥ P_Z + (1+⟨X⟩)/2 − 1 ≥ F_TG
  W     = 1 − 2 F_pop                                  Tóth–Gühne two-setting GHZ witness: W < 0 ⇒ genuine n-partite
                                                     entanglement (equivalently F_pop > 1/2)
  F_po  = (P_Z + C)/2                                  parity oscillations (n + 1 phases φ_j = jπ/(n+1)):
                                                     C = 2|ρ_{0…0,1…1}| = (2/(n+1)) |Σ_j ⟨M(φ_j)^⊗n⟩ e^{−i n φ_j}|
                                                     (an estimate of F, not a bound; cross-check of F_pop for n ≤ 10)
Readout mitigation (optional): tensor-product readout model with P(read 1 | 0) = a_q, P(read 0 | 1) = b_q; unbiased
per-shot estimators Π_q (m_q − β_q)/α_q for Pauli-Z products (α = 1 − a − b, β = b − a, m = ±1) and
Π_q A_q⁻¹[t_q, m_q] for the populations. Mid-circuit readout errors are NOT mitigated (they act as state errors through
the frame). Mitigated numbers are estimates under that model, not bounds.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .circuits import Plan, frame_bits, ghz_positions, without_frame


# ----------------------------------------------------------------------------- data
def counts_to_arrays(counts: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """Qubit-ordered counts → (unique rows uint8 (u, w), weights (u,))."""
    keys = list(counts)
    w = len(keys[0])
    U = (np.frombuffer("".join(keys).encode(), dtype=np.uint8) - 48).reshape(len(keys), w).astype(np.uint8)
    return U, np.array([counts[k] for k in keys], dtype=np.int64)


def samples_to_arrays(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(shots, w) bit samples → unique rows and weights."""
    if S.shape[1] == 0:
        return S[:1].astype(np.uint8), np.array([S.shape[0]])
    U, c = np.unique(S.astype(np.uint8), axis=0, return_counts=True)
    return U, c.astype(np.int64)


@dataclass
class ReadoutModel:
    a: np.ndarray          # P(read 1 | prepared 0), per GHZ position
    b: np.ndarray          # P(read 0 | prepared 1)
    source: str = "target"

    @classmethod
    def symmetric(cls, e: np.ndarray, source: str = "target") -> "ReadoutModel":
        e = np.asarray(e, dtype=float)
        return cls(e.copy(), e.copy(), source)

    @property
    def alpha(self):
        return 1 - self.a - self.b

    @property
    def beta(self):
        return self.b - self.a

    def inv(self):
        """Per-qubit inverse confusion matrices, shape (n, 2 true, 2 measured)."""
        A = np.stack([np.stack([1 - self.a, self.b], -1), np.stack([self.a, 1 - self.b], -1)], 1)   # [q, m, t]
        return np.linalg.inv(A)                                                                      # [q, t, m]


# ----------------------------------------------------------------------------- per-row statistics
def z_row_stats(fin: np.ndarray, mid: np.ndarray, plan: Plan, ro: ReadoutModel | None = None) -> np.ndarray:
    """Per unique row: columns [ZZ_0 … ZZ_{g-2}, 1{all equal}] (+ the same mitigated if ro) with the X frame applied.
    g = number of GHZ positions."""
    pos = ghz_positions(plan)
    f = frame_bits(mid, plan.frame_x)[:, pos] if plan.n_mid else np.zeros((fin.shape[0], len(pos)), np.uint8)
    raw = fin[:, pos]
    z = raw ^ f
    s = 1 - 2 * z.astype(np.int64)
    zz = s[:, :-1] * s[:, 1:]
    pz = (np.all(z == z[:, :1], axis=1)).astype(float)
    cols = [zz.astype(float), pz[:, None]]
    if ro is not None:
        m = 1 - 2 * raw.astype(float)                                # physical ±1 readout
        est = (m - ro.beta[None, :]) / ro.alpha[None, :]              # unbiased for the physical Z_q
        sf = 1 - 2 * f.astype(float)
        zz_m = est[:, :-1] * est[:, 1:] * sf[:, :-1] * sf[:, 1:]
        inv = ro.inv()                                                # [q, t, m]
        q_idx = np.arange(len(pos))[None, :]
        p_f = np.prod(inv[q_idx, f, raw], axis=1)                     # P(true physical = f)
        p_fb = np.prod(inv[q_idx, 1 - f, raw], axis=1)                # P(true physical = f̄)
        cols += [zz_m, (p_f + p_fb)[:, None]]
    return np.concatenate(cols, axis=1)


def x_row_stats(fin: np.ndarray, mid: np.ndarray, plan: Plan, ro: ReadoutModel | None = None) -> np.ndarray:
    """Per unique row: [X^⊗g parity] (+ mitigated). An X frame does not change X readout; a Z frame flips it."""
    pos = ghz_positions(plan)
    fz = frame_bits(mid, plan.frame_z)[:, pos] if plan.n_mid else np.zeros((fin.shape[0], len(pos)), np.uint8)
    raw = fin[:, pos]
    par = 1 - 2 * ((raw.sum(1) + fz.sum(1)) % 2).astype(float)
    cols = [par[:, None]]
    if ro is not None:
        m = 1 - 2 * raw.astype(float)
        est = np.prod((m - ro.beta[None, :]) / ro.alpha[None, :], axis=1) * (1 - 2 * (fz.sum(1) % 2))
        cols.append(est[:, None])
    return np.concatenate(cols, axis=1)


def phase_row_stats(fin: np.ndarray, plan: Plan) -> np.ndarray:
    pos = ghz_positions(plan)
    return (1 - 2 * (fin[:, pos].astype(np.int64).sum(1) % 2)).astype(float)[:, None]


def split(U: np.ndarray, n_mid: int) -> tuple[np.ndarray, np.ndarray]:
    return U[:, :n_mid], U[:, n_mid:]


# ----------------------------------------------------------------------------- estimators
def _boot_means(R: np.ndarray, c: np.ndarray, B: int, rng) -> np.ndarray:
    """(B, k) bootstrap replicate means of the per-row statistics R (u, k) with shot weights c."""
    S = int(c.sum())
    W = rng.multinomial(S, c / S, size=B).astype(float)
    return W @ R / S


def fidelity_from_rows(Rz: np.ndarray, cz: np.ndarray, Rx: np.ndarray, cx: np.ndarray, g: int, mitigated: bool,
                       n_boot: int = 500, seed: int = 0) -> dict:
    """Point estimates + SEs + bootstrap 95 % CIs of every GHZ quantity from the per-row statistics of the Z and X
    circuits (independent shots, resampled independently)."""
    rng = np.random.default_rng(seed)
    k = g - 1
    out = {}
    variants = [("raw", 0, 0)] + ([("mit", k + 1, 1)] if mitigated else [])
    Sz, Sx = cz.sum(), cx.sum()
    mz, mx = cz @ Rz / Sz, cx @ Rx / Sx
    bz, bx = _boot_means(Rz, cz, n_boot, rng), _boot_means(Rx, cx, n_boot, rng)
    for name, oz, ox in variants:
        zz, pz, xx = mz[oz:oz + k], mz[oz + k], mx[ox]
        zzB, pzB, xxB = bz[:, oz:oz + k], bz[:, oz + k], bx[:, ox]
        ftg = 1 - np.sum((1 - zz) / 2) - (1 - xx) / 2
        ftgB = 1 - np.sum((1 - zzB) / 2, axis=1) - (1 - xxB) / 2
        fpop = pz - (1 - xx) / 2
        fpopB = pzB - (1 - xxB) / 2
        # analytic shot SEs (per-row second moments) for the single expectation values
        var_z = cz @ (Rz[:, oz:oz + k + 1] ** 2) / Sz - mz[oz:oz + k + 1] ** 2
        var_x = cx @ (Rx[:, ox] ** 2) / Sx - xx ** 2
        ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        out[name] = {"zz": zz.tolist(), "zz_mean": float(np.mean(zz)), "zz_min": float(np.min(zz)),
                     "zz_se": np.sqrt(np.maximum(var_z[:k], 0) / Sz).tolist(),
                     "zz_mean_se": float(np.std(np.mean(zzB, axis=1), ddof=1)), "zz_mean_ci95": ci(np.mean(zzB, axis=1)),
                     "p_z": float(pz), "p_z_se": float(np.sqrt(max(var_z[k], 0) / Sz)), "p_z_ci95": ci(pzB),
                     "x_all": float(xx), "x_all_se": float(np.sqrt(max(var_x, 0) / Sx)), "x_all_ci95": ci(xxB),
                     "F_TG": float(ftg), "F_TG_se": float(np.std(ftgB, ddof=1)), "F_TG_ci95": ci(ftgB),
                     "F_pop": float(fpop), "F_pop_se": float(np.std(fpopB, ddof=1)), "F_pop_ci95": ci(fpopB),
                     "witness": float(1 - 2 * fpop), "witness_se": float(2 * np.std(fpopB, ddof=1)),
                     "witness_ci95": [float(1 - 2 * np.percentile(fpopB, 97.5)), float(1 - 2 * np.percentile(fpopB, 2.5))],
                     "gme_certified_2se": bool(fpop - 2 * np.std(fpopB, ddof=1) > 0.5)}
        out[name]["_boot_pz"] = pzB              # kept in memory for the parity-oscillation combination
        out[name]["_boot_x"] = xxB               # … and for bootstrap CIs of derived numbers (latency estimate)
    return out


def parity_oscillation(phase_rows: list[tuple[np.ndarray, np.ndarray]], phis: list[float], g: int,
                       pz: float, pz_boot: np.ndarray | None, n_boot: int = 500, seed: int = 0) -> dict:
    """C and F_po = (P_Z + C)/2 from the parity ⟨M(φ_j)^⊗g⟩ at φ_j = jπ/(g+1), j = 0 … g."""
    rng = np.random.default_rng(seed + 7)
    phis = np.asarray(phis, dtype=float)
    P = np.array([c @ R[:, 0] / c.sum() for R, c in phase_rows])
    PB = np.stack([_boot_means(R, c, n_boot, rng)[:, 0] for R, c in phase_rows], axis=1)        # (B, J)
    ph = np.exp(-1j * g * phis)
    C = 2 / len(phis) * abs(np.sum(P * ph))
    CB = 2 / len(phis) * np.abs(PB @ ph)
    pzB = pz_boot if pz_boot is not None and len(pz_boot) == len(CB) else np.full(len(CB), pz)
    F = (pz + C) / 2
    FB = (pzB + CB) / 2
    return {"phis": phis.tolist(), "parity": P.tolist(), "parity_ideal": np.cos(g * phis).tolist(),
            "C": float(C), "C_se": float(np.std(CB, ddof=1)), "F_po": float(F), "F_po_se": float(np.std(FB, ddof=1)),
            "F_po_ci95": [float(np.percentile(FB, 2.5)), float(np.percentile(FB, 97.5))]}


def strip_private(d):
    """Drop the in-memory bootstrap arrays (keys starting with '_') before writing JSON."""
    if isinstance(d, dict):
        return {k: strip_private(v) for k, v in d.items() if not str(k).startswith("_")}
    if isinstance(d, list):
        return [strip_private(v) for v in d]
    return d


def readout_from_cal_counts(c0: dict, c1: dict, positions: list[int]) -> ReadoutModel:
    """Per-qubit a = P(1|0), b = P(0|1) from the all-|0⟩ and all-|1⟩ calibration circuits (qubit-ordered counts)."""
    U0, w0 = counts_to_arrays(c0)
    U1, w1 = counts_to_arrays(c1)
    a = (w0 @ U0 / w0.sum())[positions]
    b = 1 - (w1 @ U1 / w1.sum())[positions]
    return ReadoutModel(np.clip(a, 1e-6, 0.49), np.clip(b, 1e-6, 0.49), "calibration circuits")


def summarise_circuit_pair(plan: Plan, z_counts, x_counts, ro: ReadoutModel | None, n_boot: int = 500,
                           seed: int = 0, z_is_samples: bool = False) -> dict:
    """Z and X data (qubit-ordered joint counts dicts, or (mid, fin) sample arrays if z_is_samples) → fidelity dict."""
    def rows(data, fn):
        if z_is_samples:
            mid, fin = data
            U, c = samples_to_arrays(np.concatenate([mid, fin], axis=1))
        else:
            U, c = counts_to_arrays(data)
        mid_u, fin_u = split(U, plan.n_mid)
        return fn(fin_u, mid_u, plan, ro), c
    Rz, cz = rows(z_counts, z_row_stats)
    Rx, cx = rows(x_counts, x_row_stats)
    return fidelity_from_rows(Rz, cz, Rx, cx, len(ghz_positions(plan)), ro is not None, n_boot, seed)


def ff_contrast(data, plan_dyn: Plan, deferred: bool, is_samples: bool = False) -> dict | None:
    """Feed-forward diagnostic on a Z-basis circuit of the dynamic family. For every correction block (one `if_test`
    of the dynamic plan: qubits Q, condition c = ⊕ mid bits), take the stabilizer Z_a Z_b across the block's inner
    boundary (towards the reference block) and average it separately over shots with c = 0 and c = 1.
    Perfect conditional X ⇒ equal; a conditional X that misfires with probability ε lowers the c = 1 average by ≈ 2ε
    (dynamic). For the deferred circuit the frame is applied in software, so the contrast measures only readout
    asymmetry. Returns {zz_c0, zz_c1, contrast, contrast_se, shots_c0, shots_c1}."""
    if is_samples:
        mid, fin = data
        U, c = samples_to_arrays(np.concatenate([mid, fin], axis=1))
    else:
        U, c = counts_to_arrays(data)
    mid, fin = split(U, plan_dyn.n_mid)
    if plan_dyn.n_mid == 0:
        return None
    groups = [o for kind, L in plan_dyn.layers if kind == "ff" for o in L]
    r = plan_dyn.ref_block
    lo_ref, hi_ref = 2 * r, 2 * r + 1
    z = fin.copy()
    if deferred:
        frames = [()] * plan_dyn.n
        for o in groups:
            for q in o.qubits:
                frames[q] = o.cond
        z = z ^ frame_bits(mid, frames)
    s = 1 - 2 * z.astype(np.int64)
    acc = {0: [0.0, 0.0, 0.0], 1: [0.0, 0.0, 0.0]}           # Σ w·zz, Σ w·zz², Σ w
    for o in groups:
        Q = sorted(o.qubits)
        if Q[0] > hi_ref:                                    # block right of the reference block
            a, b = Q[0] - 1, Q[0]
        elif Q[-1] < lo_ref:                                 # block left of it
            a, b = Q[-1], Q[-1] + 1
        else:
            continue
        cond = np.bitwise_xor.reduce(mid[:, list(o.cond)], axis=1)
        zz = s[:, a] * s[:, b]
        for v in (0, 1):
            m = cond == v
            acc[v][0] += float(c[m] @ zz[m])
            acc[v][1] += float(c[m] @ (zz[m] ** 2))
            acc[v][2] += float(c[m].sum())
    if acc[0][2] == 0 or acc[1][2] == 0:
        return None
    mean = {v: acc[v][0] / acc[v][2] for v in (0, 1)}
    se = {v: np.sqrt(max(acc[v][1] / acc[v][2] - mean[v] ** 2, 0) / acc[v][2]) for v in (0, 1)}
    return {"zz_c0": mean[0], "zz_c1": mean[1], "contrast": mean[0] - mean[1],
            "contrast_se": float(np.hypot(se[0], se[1])), "samples_c0": acc[0][2], "samples_c1": acc[1][2],
            "note": "samples = shots × blocks (blocks share shots, so the SE is approximate)"}


def mid_bit_stats(data, n_mid: int) -> dict | None:
    """Mean of each mid-circuit bit (ideal 0.5: the fusion parities are uniformly random)."""
    if n_mid == 0:
        return None
    U, c = counts_to_arrays(data)
    p = c @ U[:, :n_mid] / c.sum()
    return {"mean": float(np.mean(p)), "min": float(np.min(p)), "max": float(np.max(p))}


def cz_depth(isa) -> int:
    """Depth counted over 2q gates only, ignoring control-flow boxes (qiskit's depth() counts an if_else touching
    two qubits as a 2q layer and serialises if_else blocks that read the same classical bits)."""
    from qiskit.converters import circuit_to_dag
    qc = isa.copy_empty_like()
    for inst in isa.data:
        if inst.operation.num_qubits == 2 and not getattr(inst.operation, "blocks", None):
            qc.append(inst.operation, inst.qubits)
    return int(qc.depth()) if len(qc.data) else 0


def feedforward_latency_estimate(xb: float, xb_se: float, xc: float, xc_se: float, t2s) -> dict | None:
    """Effective feed-forward latency from the coherence of B (dynamic) and C (deferred) on the same qubits: B idles
    every qubit for t_ff longer, and a T2 idle multiplies ⟨X^⊗n⟩ by Π_q e^{−t/T2_q}, so
    t_ff ≈ ln(⟨X⟩_C / ⟨X⟩_B) / Σ_q 1/T2_q (conditional-gate errors, ~1e-3, are neglected). SE by the delta method.
    None when either coherence is below 3 SE (no signal)."""
    if xb <= 3 * xb_se or xc <= 3 * xc_se:
        return None
    rate = float(np.sum(1.0 / np.asarray(t2s, dtype=float)))
    t = np.log(xc / xb) / rate
    se = np.hypot(xb_se / xb, xc_se / xc) / rate
    return {"t_ff_us": float(t * 1e6), "t_ff_se_us": float(se * 1e6), "sum_inv_t2_per_us": rate * 1e-6}
