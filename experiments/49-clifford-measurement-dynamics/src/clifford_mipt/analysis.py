"""Shared analysis (run.py and the hardware script): per-shot Stim replay of every recorded joint string, scores,
controls, calibration-model predictions and the detector-error-model fit of three noise scales.

Per circuit (`circuit_metrics`):
  * deterministic final bits — final qubits whose Z is fixed by the circuit and the recorded mid-circuit outcomes
    (Affine.det_final): accuracy with a Wilson interval over bits AND a shot-level standard error (bits of one shot
    are correlated; the larger of the two is the honest one), P(all deterministic final bits right), per-qubit
    accuracy, accuracy by dependence class (constant / copy of one earlier outcome / parity of ≥ 2) and by "age"
    (layers back to the oldest outcome the bit depends on; T for constant bits);
  * mid-circuit inconsistencies — recorded outcomes that the ideal circuit forbids given the earlier record, per
    layer (opportunities = determined measurements × shots);
  * exact distribution — given the record, the ideal final string is uniform on an affine subspace: P(final string in
    that support) and P(whole record consistent), against the uniform-sampler value 2^-(#constraints);
  * uniformity — the random positions must be fair coins: χ² of their marginals against 1/2 (dof = #positions), and
    the mean P(1); Pauli noise cannot bias a random outcome, readout asymmetry and T1 decay can.
Across circuits (`fit_scales`): the detectors (determined mid-circuit outcomes + deterministic final bits) of every
circuit, their flip counts, and for each noise class (gate / idle / readout, noise.py) the circuit's Stim detector
error model at calibration strength; P_D(λ) = ½(1 − Π_c Π_{e∈c, e flips D}(1 − 2 λ_c p_e)). λ = (λ_gate, λ_idle,
λ_readout) maximises the composite binomial likelihood Σ_D [k_D log P_D + (S − k_D) log(1 − P_D)]; intervals come
from a shot bootstrap (shots resampled within each circuit, refit), which also covers the correlation between
detectors that the composite likelihood ignores. Implied rates = λ × calibrated per-qubit Pauli-error probability
per gate layer / per spectator per measurement layer / per readout.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize, sparse, stats

from .noise import CLASSES, StimModel
from .replay import Affine, counts_to_records, evaluate

Z95 = 1.959963984540054


def wilson(k: float, n: float, z: float = Z95) -> dict:
    if n <= 0:
        return {"k": int(k), "n": int(n), "rate": None, "lo": None, "hi": None}
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"k": int(k), "n": int(n), "rate": float(p), "lo": float(max(0.0, c - h)), "hi": float(min(1.0, c + h))}


def records_from_counts(counts: dict, M: int) -> tuple[np.ndarray, np.ndarray]:
    B, w = counts_to_records(counts)
    if B.shape[1] != M:
        raise SystemExit(f"joint strings have {B.shape[1]} bits, the rebuilt circuit expects {M}: rebuild with the "
                         "submission's options (--n/--p/--T/--reals/--circuit-seed)")
    return B, w


def bit_ages(spec, aff: Affine) -> np.ndarray:
    """Age of each deterministic final bit: T − (oldest layer it depends on) + 1; T for constant bits."""
    ages = []
    for j in aff.final_det_idx:
        sup = aff.support(int(j))
        lay = aff.layer[sup]
        lay = lay[lay > 0]
        ages.append(spec.T - int(lay.min()) + 1 if lay.size else spec.T)
    return np.array(ages, dtype=int)


def bit_kinds(aff: Affine) -> np.ndarray:
    k = np.array([len(aff.support(int(j))) for j in aff.final_det_idx], dtype=int)
    return np.where(k == 0, 0, np.where(k == 1, 1, 2))          # 0 const, 1 copy, 2 parity


KIND = {0: "const", 1: "copy", 2: "parity"}


def circuit_metrics(spec, aff: Affine, B: np.ndarray, w: np.ndarray, p1_model: np.ndarray | None = None) -> dict:
    W = w.astype(np.float64)
    S = float(W.sum())
    ev = evaluate(aff, B)
    wrong = ev["wrong"]
    out = {"shots": int(S), "distinct_records": int(len(w)), "M": aff.M, "n_mid": aff.n_mid,
           "n_random_mid": int(aff.random[: aff.n_mid].sum()), "n_det_mid": int(len(aff.mid_det_idx)),
           "n_det_final": int(aff.det_final.sum()), "n_random_final_seq": int(aff.random[aff.n_mid:].sum())}
    # ---- deterministic final bits
    fd = aff.final_det_idx
    if fd.size:
        E = wrong[:, fd].astype(np.float64)                        # (U, nd)
        errs = W @ E
        nd = fd.size
        out["det_final"] = wilson(errs.sum(), S * nd)
        out["det_final"]["accuracy"] = 1 - out["det_final"]["rate"]
        e_shot = E.mean(axis=1)
        mu = float(W @ e_shot / S)
        out["det_final"]["shot_se"] = float(math.sqrt(max(W @ (e_shot - mu) ** 2, 0.0) / max(S - 1, 1) / S))
        out["det_final"]["p_all_right"] = float(W @ (E.sum(axis=1) == 0) / S)
        kinds = bit_kinds(aff)
        out["det_final"]["by_kind"] = {KIND[k]: wilson(errs[kinds == k].sum(), S * (kinds == k).sum())
                                       for k in (0, 1, 2) if (kinds == k).any()}
        ages = bit_ages(spec, aff)
        out["det_final"]["ages"] = ages.tolist()
        out["det_final"]["errors_per_bit"] = errs.astype(int).tolist()
        out["det_final"]["qubits"] = [int(aff.qubit[j]) for j in fd]
    else:
        out["det_final"] = None
    # ---- mid-circuit inconsistencies
    md = aff.mid_det_idx
    if md.size:
        errs = W @ wrong[:, md].astype(np.float64)
        out["mid_inconsistent"] = wilson(errs.sum(), S * md.size)
        layers = aff.layer[md]
        out["mid_inconsistent"]["by_layer"] = [{"layer": int(t), "positions": int((layers == t).sum()),
                                                **wilson(errs[layers == t].sum(), S * (layers == t).sum())}
                                               for t in sorted(set(layers.tolist()))]
    else:
        out["mid_inconsistent"] = None
    # ---- exact-distribution checks
    det_all = aff.det_idx
    fin_det = det_all[det_all >= aff.n_mid]
    out["p_record_consistent"] = float(W @ (~wrong[:, det_all].any(axis=1)) / S) if det_all.size else 1.0
    out["p_record_consistent_uniform"] = float(2.0 ** -det_all.size)
    out["p_final_in_support"] = float(W @ (~wrong[:, fin_det].any(axis=1)) / S) if fin_det.size else 1.0
    out["p_final_in_support_uniform"] = float(2.0 ** -fin_det.size)
    out["n_constraints_final"] = int(fin_det.size)
    # ---- uniformity of the random positions
    ri = aff.rand_idx
    k1 = W @ B[:, ri].astype(np.float64)
    chi2 = float(((k1 - S / 2) ** 2 / (S / 4)).sum())
    p1 = k1 / S
    out["uniformity"] = {"positions": int(ri.size), "chi2": chi2, "dof": int(ri.size),
                         "p_value": float(stats.chi2.sf(chi2, ri.size)) if ri.size else None,
                         "mean_p1": float(p1.mean()) if ri.size else None,
                         "mean_p1_se": float(math.sqrt(0.25 / S / max(ri.size, 1))) if ri.size else None,
                         "mean_p1_mid": float(p1[ri < aff.n_mid].mean()) if (ri < aff.n_mid).any() else None,
                         "mean_p1_final": float(p1[ri >= aff.n_mid].mean()) if (ri >= aff.n_mid).any() else None}
    if p1_model is not None and ri.size:
        pm = np.clip(p1_model[ri], 1e-6, 1 - 1e-6)
        c2 = float(((k1 - S * pm) ** 2 / (S * pm * (1 - pm))).sum())
        out["uniformity"].update({"mean_p1_model": float(pm.mean()), "chi2_vs_model": c2,
                                  "p_value_vs_model": float(stats.chi2.sf(c2, ri.size))})
    return out


def p1_readout_model(aff: Affine, phys: list[int], cal) -> np.ndarray | None:
    """P(1) of a fair random outcome after the calibrated asymmetric readout: ½ + (P(1|0) − P(0|1))/2."""
    if cal is None or not cal.ro10:
        return None
    q = [phys[int(i)] for i in aff.qubit]
    return np.array([0.5 + (cal.ro10[x] - cal.ro01[x]) / 2 for x in q])


# ----------------------------------------------------------------------------- DEM model per circuit
class DemTerms:
    """Per-class detector error mechanisms of one circuit (headline detectors), at calibration strength."""

    def __init__(self, qc, cal, aff: Affine, t_extra: float):
        self.supports = aff.detector_supports("headline")
        self.D = len(self.supports)
        self.n_mid_det = len(aff.mid_det_idx)
        self.cls: dict[str, tuple[np.ndarray, sparse.csr_matrix]] = {}
        dep = aff.A.any(axis=1)
        ro_const = {int(j): int(aff.const[j]) for j in np.flatnonzero((~aff.random) & (~dep))}
        full = StimModel(qc, cal, t_extra=t_extra, ro_const=ro_const)
        self.base = dict(full.base)
        self.counts = dict(full.counts)
        if not self.D:
            return
        for c in CLASSES:
            m = StimModel(qc, cal, classes=(c,), t_extra=t_extra, tag=True, ro_const=ro_const)
            ps, dets = m.dem_mechanisms(self.supports)
            rows = [d for dl in dets for d in dl]
            cols = [e for e, dl in enumerate(dets) for _ in dl]
            inc = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(self.D, len(ps)))
            self.cls[c] = (ps, inc)

    def flip_prob(self, lam) -> np.ndarray:
        if not self.D:
            return np.zeros(0)
        L = np.zeros(self.D)
        for c, l in zip(CLASSES, lam):
            ps, inc = self.cls[c]
            if ps.size:
                L += inc @ np.log1p(-2 * np.clip(l * ps, 0.0, 0.4999))
        return 0.5 * (1 - np.exp(L))


def _nll(theta, terms, ks, Ss):
    lam = np.exp(theta)
    tot = 0.0
    for t, k, S in zip(terms, ks, Ss):
        if not t.D:
            continue
        P = np.clip(t.flip_prob(lam), 1e-12, 1 - 1e-12)
        tot -= float((k * np.log(P) + (S - k) * np.log1p(-P)).sum())
    return tot


def fit_scales(terms: list[DemTerms], ks: list[np.ndarray], Ss: list[float], x0=None) -> dict:
    x0 = np.zeros(3) if x0 is None else x0
    res = optimize.minimize(_nll, x0, args=(terms, ks, Ss), method="L-BFGS-B", bounds=[(-6.0, 3.0)] * 3,
                            options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 500})
    lam = np.exp(res.x)
    return {"lambda": dict(zip(CLASSES, map(float, lam))), "theta": res.x, "nll": float(res.fun),
            "at_bound": [c for c, th in zip(CLASSES, res.x) if th <= -5.99 or th >= 2.99], "success": bool(res.success)}


def base_rates(terms: list[DemTerms], specs) -> dict:
    """Calibrated per-qubit Pauli-error probability per gate layer, per spectator per measurement layer, per readout
    (pooled over the circuits that have detectors)."""
    g = sum(t.base["gate_sum"] for t in terms)
    gl = sum(s.n * s.T for s in specs)
    i = sum(t.base["idle_sum"] for t in terms)
    il = sum(t.base["idle_n"] for t in terms)
    r = sum(t.base["ro_sum"] for t in terms)
    rl = sum(t.base["ro_n"] for t in terms)
    return {"gate_per_qubit_layer": g / gl if gl else None, "idle_per_spectator_meas_layer": i / il if il else None,
            "readout_per_bit": r / rl if rl else None}


def implied(lam: dict, base: dict) -> dict:
    eg = lam["gate"] * base["gate_per_qubit_layer"]
    ei = lam["idle"] * base["idle_per_spectator_meas_layer"] if base["idle_per_spectator_meas_layer"] else None
    return {"gate_layer": eg, "meas_layer_idle": ei, "readout": lam["readout"] * base["readout_per_bit"],
            "ratio_meas_over_gate": (ei / eg) if (ei is not None and eg > 0) else None}


def decay_fit(ages, k, n):
    """Weighted LSQ of log(1 − 2ε) = log A + a·log(1 − 2e) over ages a; returns e per layer and A (None if any
    polarisation ≤ 0 or < 2 ages)."""
    ages, k, n = map(lambda v: np.asarray(v, float), (ages, k, n))
    ok = n > 0
    ages, k, n = ages[ok], k[ok], n[ok]
    if len(np.unique(ages)) < 2:
        return None
    eps = k / n
    y = 1 - 2 * eps
    if (y <= 0).any():
        return None
    var = 4 * np.maximum(eps * (1 - eps), 0.25 / n) / n / y ** 2        # delta method on log y, floored
    wts = 1 / var
    b, a = np.polyfit(ages, np.log(y), 1, w=np.sqrt(wts))
    f = math.exp(b)
    return {"err_per_layer": (1 - f) / 2, "f_per_layer": f, "A": math.exp(a)}


# ----------------------------------------------------------------------------- full analysis
def analyse_circuits(circs: list[dict], cal, t_extra: float, n_boot: int = 200, seed: int = 0, fit: bool = True) -> dict:
    """circs: list of {label, spec, aff, isa (circuit that ran), counts (joint counts)}. Returns the metrics dict."""
    rng = np.random.default_rng([seed, 4901])
    rows, terms, ks, Ss, wrongs, ws, specs = [], [], [], [], [], [], []
    for c in circs:
        spec, aff = c["spec"], c["aff"]
        B, w = records_from_counts(c["counts"], spec.M)
        p1m = p1_readout_model(aff, c["phys"], cal) if c.get("phys") is not None else None
        m = circuit_metrics(spec, aff, B, w, p1m)
        t = DemTerms(c["isa"], cal, aff, t_extra) if cal is not None else None
        row = {"label": c["label"], "n": spec.n, "p": spec.p, "T": spec.T, "real": spec.real, **m}
        if t is not None and t.D:
            P = t.flip_prob(np.ones(3))
            nm = t.n_mid_det
            if nm and row["mid_inconsistent"]:
                lay = aff.layer[aff.mid_det_idx]
                for b in row["mid_inconsistent"]["by_layer"]:
                    b["model_k"] = float(w.sum() * P[:nm][lay == b["layer"]].sum())
            if row["det_final"] is not None:
                row["det_final"]["model_errors_per_bit"] = (w.sum() * P[nm:]).tolist()
            row["model"] = {"det_final_accuracy": float(1 - P[t.n_mid_det:].mean()) if t.D > t.n_mid_det else None,
                            "mid_inconsistent_rate": float(P[: t.n_mid_det].mean()) if t.n_mid_det else None}
            wrong = evaluate(aff, B)["wrong"]
            cols = np.array([j for j, _ in t.supports], dtype=int)
            Wd = wrong[:, cols].astype(np.float64)
            terms.append(t)
            ks.append(w.astype(np.float64) @ Wd)
            Ss.append(float(w.sum()))
            wrongs.append(Wd)
            ws.append(w)
            specs.append(spec)
            if row["det_final"] is not None and row["model"]["det_final_accuracy"] is not None:
                se = max(row["det_final"]["shot_se"], 1e-12)
                row["model"]["z_det_final"] = float((row["det_final"]["accuracy"] - row["model"]["det_final_accuracy"]) / se)
        elif t is not None:
            row["model"] = None
        rows.append(row)
    out = {"per_circuit": rows}
    out["by_p_layer"] = mid_by_layer(rows)
    out["det_final_by_point"] = [{"label": r["label"], "n": r["n"], "p": r["p"], "T": r["T"],
                                  "n_det": r["n_det_final"],
                                  "accuracy": r["det_final"]["accuracy"] if r["det_final"] else None,
                                  "wilson": [1 - r["det_final"]["hi"], 1 - r["det_final"]["lo"]] if r["det_final"] else None,
                                  "shot_se": r["det_final"]["shot_se"] if r["det_final"] else None,
                                  "model": (r.get("model") or {}).get("det_final_accuracy")} for r in rows]
    # age decay per p (pooled over n, T)
    out["age_decay"] = age_decay(rows)
    out["headline"] = pooled(rows, out["age_decay"])
    if fit and terms:
        base = base_rates(terms, specs)
        pt = fit_scales(terms, ks, Ss)
        boots = []
        for _ in range(n_boot):
            kb = []
            for Wd, w in zip(wrongs, ws):
                wb = rng.multinomial(int(w.sum()), w / w.sum()).astype(np.float64)
                kb.append(wb @ Wd)
            boots.append(np.exp(fit_scales(terms, kb, Ss)["theta"]))         # cold start: no shrinkage to the point fit
        boots = np.array(boots) if boots else np.zeros((0, 3))
        imp = implied(pt["lambda"], base)
        ci = {}
        if len(boots) > 2:
            for i, cl in enumerate(CLASSES):
                ci[cl] = [float(np.percentile(boots[:, i], 2.5)), float(np.percentile(boots[:, i], 97.5))]
            ib = [implied(dict(zip(CLASSES, b)), base) for b in boots]
            ci_imp = {k: [float(np.percentile([x[k] for x in ib], 2.5)), float(np.percentile([x[k] for x in ib], 97.5))]
                      for k in ("gate_layer", "meas_layer_idle", "readout", "ratio_meas_over_gate") if imp[k] is not None}
        else:
            ci_imp = {}
        out["fit"] = {"lambda": pt["lambda"], "lambda_ci95": ci, "at_bound": pt["at_bound"], "success": pt["success"],
                      "n_detectors": int(sum(t.D for t in terms)), "n_circuits": len(terms), "n_boot": n_boot,
                      "base_rates": base, "implied": imp, "implied_ci95": ci_imp,
                      "measurement_layers_cost_more": (ci_imp.get("ratio_meas_over_gate", [None])[0] or 0) > 1
                      if ci_imp.get("ratio_meas_over_gate") else None}
    return out


def mid_by_layer(rows) -> list[dict]:
    acc: dict[tuple, list] = {}
    for r in rows:
        mi = r.get("mid_inconsistent")
        if not mi:
            continue
        for b in mi["by_layer"]:
            key = (r["p"], b["layer"])
            a = acc.setdefault(key, [0, 0, 0.0])
            a[0] += b["k"]
            a[1] += b["n"]
            a[2] += b.get("model_k", float("nan"))
    return [{"p": p, "layer": t, **wilson(k, n), "model_rate": mk / n if n else None}
            for (p, t), (k, n, mk) in sorted(acc.items())]


def age_decay(rows) -> dict:
    out = {}
    for p in sorted({r["p"] for r in rows}):
        agg: dict[int, list] = {}
        for r in rows:
            if r["p"] != p or not r["det_final"]:
                continue
            me = r["det_final"].get("model_errors_per_bit") or [float("nan")] * len(r["det_final"]["ages"])
            for a, e, m in zip(r["det_final"]["ages"], r["det_final"]["errors_per_bit"], me):
                x = agg.setdefault(a, [0, 0, 0.0])
                x[0] += e
                x[1] += r["shots"]
                x[2] += m
        if not agg:
            continue
        ages = sorted(agg)
        k = [agg[a][0] for a in ages]
        n = [agg[a][1] for a in ages]
        mk = [agg[a][2] for a in ages]
        out[f"{p:.2f}"] = {"ages": ages, "errors": k, "trials": n, "rate": [kk / nn for kk, nn in zip(k, n)],
                           "wilson": [[wilson(kk, nn)["lo"], wilson(kk, nn)["hi"]] for kk, nn in zip(k, n)],
                           "model_rate": [m / nn for m, nn in zip(mk, n)], "fit": decay_fit(ages, k, n),
                           "model_fit": decay_fit(ages, mk, n) if all(np.isfinite(mk)) else None}
    return out


def pooled(rows, ages) -> dict:
    """Per p, pooled over n and T: deterministic final-bit error (Wilson, bits; and the model's expectation), split by
    dependence kind, mid-circuit inconsistency rate, and the age-decay error per layer."""
    out = {}
    for p in sorted({r["p"] for r in rows}):
        rr = [r for r in rows if r["p"] == p]
        k = sum(sum(r["det_final"]["errors_per_bit"]) for r in rr if r["det_final"])
        nb = sum(r["shots"] * r["n_det_final"] for r in rr if r["det_final"])
        mk = sum(sum(r["det_final"].get("model_errors_per_bit") or [np.nan]) for r in rr if r["det_final"])
        kinds = {}
        for r in rr:
            if not r["det_final"]:
                continue
            for name, w in r["det_final"]["by_kind"].items():
                a = kinds.setdefault(name, [0, 0])
                a[0] += w["k"]
                a[1] += w["n"]
        mi_k = sum(r["mid_inconsistent"]["k"] for r in rr if r["mid_inconsistent"])
        mi_n = sum(r["mid_inconsistent"]["n"] for r in rr if r["mid_inconsistent"])
        mi_m = sum(sum(b.get("model_k", np.nan) for b in r["mid_inconsistent"]["by_layer"]) for r in rr if r["mid_inconsistent"])
        a = ages.get(f"{p:.2f}") or {}
        out[f"{p:.2f}"] = {"det_final_error": wilson(k, nb), "det_final_error_model": (mk / nb) if nb else None,
                           "det_final_error_by_kind": {kk: wilson(*v) for kk, v in kinds.items()},
                           "mid_inconsistent": wilson(mi_k, mi_n), "mid_inconsistent_model": (mi_m / mi_n) if mi_n else None,
                           "err_per_layer_age_fit": (a.get("fit") or {}).get("err_per_layer"),
                           "err_per_layer_age_fit_model": (a.get("model_fit") or {}).get("err_per_layer")}
    return out
