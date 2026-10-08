"""The device run, offline: tables derived from a qcore.hwjob record of the job (no network, no simulation).

Every number is a function of the record (`items[*].counts / exact / meta / n_2q / physical_qubits`, `metrics` = the
script's analyse() output, `args.chip_info`, `calibration`, `usage_*`), of results/results.json for the fake:fez
twin's null values, and of experiment 36's hardware record (read-only) for the anchor's qubits.

Added to the record's own `metrics`:
  A_pairs      decay between consecutive depths of one region: r = P(d2)/P(d1), ε per CZ = 1 − r^(1/ΔN_CZ) with ΔN_CZ
               the extra CZ of the deeper mirror (= the lumped ε of the added cycles), f per cycle = r^(1/Δcycles).
               95 % interval from the Clopper–Pearson interval of k2/(k1 + k2) (equal shots); finite when k2 = 0.
  spectator    the same physical qubits measured inside growing regions (angles are drawn per device qubit, so their
               gates are the same; only the CZs to the new neighbours are added): mean polarisation 2 P(bit right) − 1
               of the n20 (and n40) qubits in A d = 4 / 8 and C k = 0, shot-bootstrap SE; the twin's values as null.
               Plus the B same-patch z of the record, combined into one patch-fidelity factor large/small region.
  C_T_control  λ_T of the k = 8 circuit against the k = 0 polarisation of the same qubits (same Clifford core and
               Pauli layer; only the T gates differ), weighted by the k = 8 exact ⟨Z⟩², bootstrap SE.
  anchor       X36 vs experiment 36 on the identical circuit, with both physical layouts and calibration models.
  extrapolation_sensitivity   chip-scale F(d = 8) from the pairwise slopes instead of the three-point fit.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta

from . import stats as S
from .analysis import EXP36, counts_matrix

ROOT = Path(__file__).resolve().parents[2]
N_BOOT = 400


def cp_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def _items(rec: dict) -> dict:
    return {it["label"]: it for it in rec["items"]}


def _bits(it: dict) -> tuple[np.ndarray, np.ndarray]:
    return counts_matrix(it["counts"], it["meta"]["n"])


# ----------------------------------------------------------------------------- A
def a_table(rec: dict) -> list[dict]:
    M, its = rec["metrics"], _items(rec)
    rows = []
    for lab, a in M["A"].items():
        it = its[lab]
        k = int(round(a["p_success"] * a["shots"]))
        rows.append({"label": lab, "size": it["meta"]["size"], "n": a["n"], "depth": a["depth"], "cycles": a["cycles"],
                     "n_cz": it["n_2q"], "target_weight": it["exact"]["target_weight"], "shots": a["shots"], "k": k,
                     "P": a["p_success"], "P_ci95": a["p_success_ci95"], "gamma": a["gamma"], "gamma_se": a["gamma_se"],
                     "mean_hamming": a["mean_hamming"], "F_cal": a["F_pred_cal"], "F_cal_proc": a["F_pred_cal_proc"],
                     "P_over_F_cal_proc": a["p_success"] / a["F_pred_cal_proc"]})
    return rows


def _pair(k1, S1, k2, S2, dN, dcyc) -> dict:
    lo, hi = cp_interval(k2, k1 + k2) if k1 + k2 else (0.0, 1.0)
    scale = S1 / S2

    def r_of(pi):
        return math.inf if pi >= 1 else pi / (1 - pi) * scale

    r = (k2 / S2) / (k1 / S1) if k1 else math.nan
    r_lo, r_hi = r_of(lo), r_of(hi)
    out = {"k1": k1, "k2": k2, "dN_cz": dN, "d_cycles": dcyc, "r": r, "r_ci95": [r_lo, r_hi]}
    eps = (lambda x: 1 - x ** (1 / dN) if 0 < x < math.inf else (1.0 if x == 0 else -math.inf))
    fcy = (lambda x: x ** (1 / dcyc) if 0 <= x < math.inf else math.inf)
    out["eps"] = eps(r) if k2 else None
    out["eps_ci95"] = [eps(r_hi), eps(r_lo)]
    out["f_cycle"] = fcy(r) if k2 else None
    out["f_cycle_ci95"] = [fcy(r_lo), fcy(r_hi)]
    if k1 and k2:                                          # delta method, for the Monte Carlo extrapolation
        se_ln = math.sqrt(max(1 / k1 + 1 / k2 - 1 / S1 - 1 / S2, 0.0))
        out["eps_se"] = (1 - out["eps"]) * se_ln / dN
    return out


def a_pairs(rec: dict, twin: dict | None = None) -> dict:
    """Consecutive-depth decay per region on the device; the calibration model (process e) and the Clifford twin
    (results.json, fake:fez regions) for the same depth pairs."""
    M, its = rec["metrics"], _items(rec)
    out = {}
    sizes = sorted({a["n"] for a in M["A"].values()})
    for n in sizes:
        labs = sorted((a["depth"], lab) for lab, a in M["A"].items() if a["n"] == n)
        size = its[labs[0][1]]["meta"]["size"]
        rows = []
        for (d1, l1), (d2, l2) in zip(labs, labs[1:]):
            a1, a2 = M["A"][l1], M["A"][l2]
            k1, k2 = (int(round(a["p_success"] * a["shots"])) for a in (a1, a2))
            dN = its[l2]["n_2q"] - its[l1]["n_2q"]
            row = {"d1": d1, "d2": d2, **_pair(k1, a1["shots"], k2, a2["shots"], dN, a2["cycles"] - a1["cycles"])}
            rc = a2["F_pred_cal_proc"] / a1["F_pred_cal_proc"]
            row["eps_cal_proc"] = 1 - rc ** (1 / dN)
            rr = a2["F_pred_cal"] / a1["F_pred_cal"]
            row["eps_cal"] = 1 - rr ** (1 / dN)
            if twin:
                t1, t2 = twin["per_circuit"].get(f"T_{size}_d{d1:02d}_s0"), twin["per_circuit"].get(f"T_{size}_d{d2:02d}_s0")
                jc = twin["n_cz"]
                if t1 and t2 and t2["p_success"] > 0 and f"A_{size}_d{d1:02d}_s0" in jc:
                    dNt = jc[f"A_{size}_d{d2:02d}_s0"] - jc[f"A_{size}_d{d1:02d}_s0"]
                    row["twin_n"] = t1["n"]
                    row["twin_eps"] = 1 - (t2["p_success"] / t1["p_success"]) ** (1 / dNt)
            rows.append(row)
        out[size] = {"n": n, "pairs": rows}
    return out


# ----------------------------------------------------------------------------- B, C
def b_table(rec: dict) -> list[dict]:
    rows = []
    for lab, b in rec["metrics"]["B"].items():
        fp = b.get("per_patch_F_pred_cal_proc") or [None] * len(b["patches"])
        for p, F in zip(b["patches"], fp):
            rows.append({"label": lab, "n": b["n"], "depth": b["depth"], "patch": p["patch"], "size": p["size"],
                         "xeb": p["xeb"], "xeb_se": p["xeb_se"], "xeb_ideal": p["xeb_ideal"], "ratio": p["ratio"],
                         "ratio_se": p["ratio_se"], "F_cal_proc": F, "ratio_over_F_cal_proc": p["ratio"] / F if F else None,
                         "in_product": p["in_product"]})
        rows.append({"label": lab, "n": b["n"], "depth": b["depth"], "patch": "product", "size": b["qubits_in_product"],
                     "ratio": b["product_ratio"], "ratio_se": b["product_ratio_se"], "F_cal": b["F_pred_cal"],
                     "F_cal_proc": b["F_pred_cal_proc"], "ratio_over_F_cal_proc": b["product_ratio"] / b["F_pred_cal_proc"]})
    return rows


def _zdev_boot(it: dict, rng, n_boot: int) -> tuple[np.ndarray, np.ndarray]:
    B, w = _bits(it)
    Z = 1.0 - 2.0 * B
    Wb = rng.multinomial(int(w.sum()), w / w.sum(), size=n_boot).astype(float)
    return (w @ Z) / w.sum(), (Wb @ Z) / w.sum()


def c_table(rec: dict, seed: int = 0) -> dict:
    M, its = rec["metrics"], _items(rec)
    rng = np.random.default_rng([seed, 46, 3])
    rows = []
    for lab, c in M["C"].items():
        m, se = c["metrics"], c["se"]
        rows.append({"label": lab, "n": c["n"], "depth": c["depth"], "k": c["k"], "support": c["support"],
                     "n_det": c["n_det"], "n_T": c["n_nontrivial"], "F_xeb": m["F_xeb"], "F_xeb_se": se.get("F_xeb"),
                     "F_cal": c["F_pred_cal"], "F_cal_proc": c["F_pred_cal_proc"], "F_over_F_cal_proc": m["F_xeb"] / c["F_pred_cal_proc"],
                     "lambda_det": m["lambda_det"], "lambda_det_se": se.get("lambda_det"),
                     "lambda_T": m["lambda_T"] if math.isfinite(m["lambda_T"]) else None, "lambda_T_se": se.get("lambda_T"),
                     "marg_err": m["marg_err"], "marg_err_scaled": m["marg_err_scaled"], "zz_pol": m.get("zz_pol"),
                     "zz_pol_se": se.get("zz_pol"), "p_in_support": c["p_in_support"]})
    control = {}
    for lab, c in M["C"].items():                          # λ_T of k > 0 vs the k = 0 polarisation of the same qubits
        if c["k"] == 0:
            continue
        lab0 = lab.replace(f"_k{c['k']}_", "_k0_")
        if lab0 not in M["C"]:
            continue
        z8, z0 = np.array(its[lab]["exact"]["z"]), np.array(its[lab0]["exact"]["z"])
        zd8, b8 = _zdev_boot(its[lab], rng, N_BOOT)
        zd0, b0 = _zdev_boot(its[lab0], rng, N_BOOT)
        tq = np.abs(z8) < 1 - 1e-9
        det = ~tq
        w = z8[tq] ** 2
        lt, lt_b = (zd8[tq] @ z8[tq]) / w.sum(), (b8[:, tq] @ z8[tq]) / w.sum()
        l0, l0_b = (np.sign(z0[tq]) * zd0[tq] * w).sum() / w.sum(), (np.sign(z0[tq]) * b0[:, tq] * w).sum(axis=1) / w.sum()
        ld8 = float(np.mean(np.sign(z8[det]) * zd8[det]))
        ld0 = float(np.mean(np.sign(z0[det]) * zd0[det]))
        ld8_b = np.mean(np.sign(z8[det]) * b8[:, det], axis=1)
        ld0_b = np.mean(np.sign(z0[det]) * b0[:, det], axis=1)
        control[lab] = {"n_T_qubits": int(tq.sum()), "n_T_weighted": int((w > 1e-12).sum()),
                        "lambda_T_k": float(lt), "lambda_k0_same_qubits": float(l0),
                        "diff": float(lt - l0), "diff_se": float(np.std(lt_b - l0_b, ddof=1)),
                        "lambda_det_k": ld8, "lambda_k0_det_qubits": ld0,
                        "diff_det": ld8 - ld0, "diff_det_se": float(np.std(ld8_b - ld0_b, ddof=1))}
    return {"rows": rows, "T_control": control}


# ----------------------------------------------------------------------------- spectators / crosstalk
def _pol_of(it: dict, family: str, idx: list[int], rng, per_qubit: bool = False):
    """Mean polarisation 2 P(bit right) − 1 of positions idx, with a shot-bootstrap SE (keeps bit correlations);
    with per_qubit, also the per-position polarisations."""
    B, w = _bits(it)
    if family == "A":
        t = np.frombuffer(it["exact"]["target"].encode(), dtype=np.uint8) - 48
    else:
        t = np.frombuffer(next(iter(it["exact"]["dist"])).encode(), dtype=np.uint8) - 48
    ok = (B[:, idx] == t[None, idx]).astype(float)
    v = 2 * ok.mean(axis=1) - 1
    Wb = rng.multinomial(int(w.sum()), w / w.sum(), size=N_BOOT).astype(float)
    m, se = float(w @ v / w.sum()), float(np.std(Wb @ v / w.sum(), ddof=1))
    if per_qubit:
        return m, se, (2 * (w @ ok) / w.sum() - 1)
    return m, se


def spectator(rec: dict, twin_null: dict | None = None, seed: int = 0) -> dict:
    its = _items(rec)
    rng = np.random.default_rng([seed, 46, 7])
    out = {"A": [], "C": []}
    fams = (("A", [(d, f"A_{{s}}_d{d:02d}_s0") for d in (4, 8)]), ("C", [(8, "C_{s}_d08_k0_s0")]))
    sizes = sorted({it["meta"]["size"] for it in rec["items"] if it["meta"]["family"] == "A"},
                   key=lambda s: its[f"A_{s}_d04_s0"]["meta"]["n"])
    for fam, variants in fams:
        for d, pat in variants:
            for i, small in enumerate(sizes[:-1]):
                ref = its.get(pat.format(s=small))
                if ref is None:
                    continue
                Q = ref["meta"]["qubits"]
                row = {"depth": d, "qubits_of": small, "n_qubits": len(Q), "cells": {}}
                pq = {}
                for big in sizes[i:]:
                    it = its.get(pat.format(s=big))
                    if it is None:
                        continue
                    pos = {q: j for j, q in enumerate(it["meta"]["qubits"])}
                    m, se, pq[big] = _pol_of(it, fam, [pos[q] for q in Q], rng, per_qubit=True)
                    row["cells"][big] = {"n_region": it["meta"]["n"], "pol": m, "pol_se": se}
                c = list(row["cells"].values())
                drop = pq[small] - pq[list(pq)[-1]]                # per qubit, smallest minus largest region
                order = np.argsort(-drop)
                row["per_qubit_drop_median"] = float(np.median(drop))
                row["per_qubit_drop_top"] = [[int(Q[j]), float(drop[j])] for j in order[:6]]
                row["diff_small_minus_large"] = c[0]["pol"] - c[-1]["pol"]
                row["z"] = row["diff_small_minus_large"] / math.hypot(c[0]["pol_se"], c[-1]["pol_se"])
                if twin_null and fam in twin_null and (d, small) in twin_null[fam]:
                    row["twin"] = twin_null[fam][(d, small)]
                out[fam].append(row)
    # B: the record's same-patch test, and the combined patch-fidelity factor largest/smallest region
    same = rec["metrics"].get("B_same_patch_across_n") or {}
    lr, lse, zs = [], [], {}
    for key, d in same.items():
        cells = [v for v in d.values() if isinstance(v, dict)]
        a, b = cells[0], cells[-1]
        lr.append(math.log(b["ratio"] / a["ratio"]))
        lse.append(math.hypot(a["ratio_se"] / a["ratio"], b["ratio_se"] / b["ratio"]))
        zs[key] = d["z_smallest_minus_largest"]
    bout = {"z": zs, "max_abs_z": max((abs(v) for v in zs.values()), default=None)}
    if lr:
        m, s, chi = S.weighted_mean(lr, lse)
        bout.update({"ln_factor_large_over_small": m, "ln_factor_se": s, "chi2_red": chi, "factor": math.exp(m),
                     "factor_ci95": [math.exp(m - 1.96 * s), math.exp(m + 1.96 * s)],
                     "z_combined": -m / s})
    out["B"] = bout
    return out


def twin_spectator_null(results: dict) -> dict:
    """The same per-qubit polarisation differences in the Clifford twin (A, 4 000 shots, binomial SE ignoring bit
    correlations) and the rehearsal (C k = 0, 400 shots, from the stored ⟨Z⟩) of results.json (fake:fez regions)."""
    from . import jobs as J
    from .device import chip_from_json
    chip = chip_from_json(results["config"]["chip_info"])
    sizes = [J.size_tag(s) for s in results["config"]["job"]["sizes"]]
    regs = {J.size_tag(s): J.region_of(chip, s)[0] for s in results["config"]["job"]["sizes"]}
    tw = results["metrics"]["predictions"]["clifford_twin"]["per_circuit"]
    reh = ((results["metrics"].get("rehearsal") or {}).get("analysis") or {}).get("C") or {}
    out = {"A": {}, "C": {}}
    for i, small in enumerate(sizes[:-1]):
        Q = regs[small]
        for d in (4, 8):
            cells = []
            for big in (small, sizes[-1]):
                t = tw.get(f"T_{big}_d{d:02d}_s0")
                if t is None:
                    continue
                pos = {q: j for j, q in enumerate(regs[big])}
                s = np.array([t["per_qubit_success"][pos[q]] for q in Q])
                cells.append((float(np.mean(2 * s - 1)), float(2 * math.sqrt(np.sum(s * (1 - s) / t["shots"])) / len(Q))))
            if len(cells) == 2:
                out["A"][(d, small)] = {"pol_small": cells[0][0], "pol_large": cells[1][0],
                                        "diff": cells[0][0] - cells[1][0], "z": (cells[0][0] - cells[1][0]) / math.hypot(cells[0][1], cells[1][1])}
        cells = []
        for big in (small, sizes[-1]):
            r = reh.get(f"C_{big}_d08_k0_s0")
            if r is None:
                continue
            pos = {q: j for j, q in enumerate(regs[big])}
            z, zd = np.array(r["z_exact"]), np.array(r["z_device"])
            v = np.array([np.sign(z[pos[q]]) * zd[pos[q]] for q in Q])
            cells.append((float(v.mean()), float(math.sqrt(np.sum(1 - np.clip(v, -1, 1) ** 2) / r["shots"]) / len(Q))))
        if len(cells) == 2:
            out["C"][(8, small)] = {"pol_small": cells[0][0], "pol_large": cells[1][0], "diff": cells[0][0] - cells[1][0],
                                    "z": (cells[0][0] - cells[1][0]) / math.hypot(cells[0][1], cells[1][1])}
    return out


# ----------------------------------------------------------------------------- anchor, extrapolation, calibration
def anchor(rec: dict) -> dict:
    out = {}
    hw36 = sorted((EXP36 / "results" / "hardware").glob("exp36-rcs-xeb_ibm_*.json")) if EXP36.exists() else []
    hw36 = [p for p in hw36 if "pending" not in p.name and "dry_run" not in p.name]
    r36 = json.loads(hw36[0].read_text()) if hw36 else None
    for lab, x in rec["metrics"]["X36"].items():
        e = x.get("exp36_same_circuit")
        row = {"label": lab, "ratio": x["ratio"], "ratio_se": x["ratio_se"], "xeb": x["xeb"], "xeb_se": x["xeb_se"],
               "xeb_ideal": x["xeb_ideal"], "F_cal": x["F_pred_cal"], "F_cal_proc": x["F_pred_cal_proc"],
               "physical_qubits": x["physical_qubits"]}
        if e:
            R = x["ratio"] / e["ratio"]
            Rse = R * math.hypot(x["ratio_se"] / x["ratio"], e["ratio_se"] / e["ratio"])
            n_cz = next(it["n_2q"] for it in rec["items"] if it["label"] == lab)
            row.update({"exp36_ratio": e["ratio"], "exp36_ratio_se": e["ratio_se"], "z_vs_exp36": x["z_vs_exp36"],
                        "ratio_today_over_36": R, "ratio_today_over_36_se": Rse, "n_cz": n_cz,
                        "extra_eps_per_cz": -math.log(R) / n_cz,
                        "extra_eps_per_cz_ci95": [-math.log(R + 1.96 * Rse) / n_cz, -math.log(max(R - 1.96 * Rse, 1e-9)) / n_cz]})
        if r36:
            l36 = x.get("exp36_same_circuit") and lab.replace("X36_", "")
            it36 = next((it for it in r36["items"] if it["label"] == l36), None)
            cp36 = (r36["metrics"].get("calibration_prediction") or {})
            row.update({"exp36_job": r36.get("job_id"), "exp36_physical_qubits": it36["physical_qubits"] if it36 else None,
                        "exp36_record_F_cal_same_circuit": (cp36.get("F_pred_per_circuit") or {}).get(l36),
                        "exp36_record_calibration_last_update": (r36.get("calibration") or {}).get("last_update"),
                        "shared_qubits": sorted(set(x["physical_qubits"]) & set(it36["physical_qubits"])) if it36 else None})
        out[lab] = row
    return out


def extrapolation(rec: dict, pairs: dict) -> dict:
    H = rec["metrics"]["headline"]
    ex = H["extrapolation"]
    out = {"record": {k: ex.get(k) for k in ("A", "B", "A+B", "exp36_scaled", "calibration_direct_chip")},
           "c_chip": H["chip_cz_per_cycle"], "n_chip": H["chip_n"], "depth": H["depth"]}
    for d1, d2 in ((4, 8), (8, 16)):
        pts = [{"n": v["n"], "eps": p["eps"], "eps_se": p["eps_se"]} for v in pairs.values() for p in v["pairs"]
               if (p["d1"], p["d2"]) == (d1, d2) and p.get("eps_se")]
        e = S.extrapolate_chip(pts, H["chip_cz_per_cycle"], H["chip_n"], H["depth"])
        out[f"A_pairs_d{d1}_d{d2}"] = e
    return out


def calibration_summary(rec: dict) -> dict:
    ci = rec["args"]["chip_info"]
    cal = ci["calibration"]
    cz = {(a, b): e for a, b, e in cal["cz"]}
    ro = {int(q): v for q, v in cal["readout"].items() if v is not None}
    sx = {int(q): v for q, v in cal["sx"].items() if v is not None}
    regions = {}
    for it in rec["items"]:
        m = it["meta"]
        if m["family"] == "A" and m["depth"] == 4:
            Q = m["qubits"]
            E = [tuple(e) for e in m["edges_used"]]
            regions[m["size"]] = {"n": m["n"], "qubits": Q, "n_couplers": len(E),
                                  "cz_error_median": float(np.median([cz[e] for e in E])), "cz_error_max": float(max(cz[e] for e in E)),
                                  "readout_median": float(np.median([ro[q] for q in Q])), "readout_max": float(max(ro[q] for q in Q)),
                                  "sx_median": float(np.median([sx[q] for q in Q]))}
    rows = {sz: {k: r.get(k) for k in ("n", "A_cz_per_cycle", "A_cal_fit", "A_calp_fit", "Acal_eps_lumped", "Acalp_eps_lumped",
                                         "B_cal_fit", "B_calp_fit", "f36_for_A_circuit", "e1q_per_u3_cal")}
            for sz, r in rec["metrics"]["per_size"].items()}
    direct = rec["metrics"]["headline"].get("calibration_direct") or {}
    chip = rec["metrics"]["chip"]
    return {"snapshot": rec.get("calibration"), "calibration_used_by_analysis": "args.chip_info (the submission record's)",
            "chip": {k: chip.get(k) for k in ("n_device", "n_chip", "n_good_edges", "patch_sizes", "colour_counts")},
            "n_dropped_couplers": len(chip["dropped_edges"]), "n_readout_outliers": len(chip["dropped_qubits"]),
            "n_core": chip["thresholds"].get("n_core"), "qubits_off_chip": chip["thresholds"].get("qubits_off_chip"),
            "regions": regions, "model_per_size": rows, "model_forward_circuit": direct}


def verify_reanalysis(rec: dict) -> dict:
    """Rebuild the submitted circuits from the pinned partition (aer statevector for the patch referees, ≈ 10 s),
    attach the stored counts, re-run analyse_job and compare every number with the record's metrics."""
    from qcore import get_backend
    from . import jobs as J
    from .analysis import analyse_job
    from .device import chip_from_json
    chip = chip_from_json(rec["args"]["chip_info"])
    cfg = J.JobConfig(**rec["args"]["job_config"])
    cfg.c_variants = [tuple(v) for v in cfg.c_variants]
    cfg.a_extra = [tuple(v) for v in cfg.a_extra]
    items = J.to_items(J.build_specs(chip, cfg, sv=get_backend("aer", seed=0), verbose=False), chip.n_device)
    st = _items(rec)
    refs_ok = True
    for it in items:
        s = st[it.label]
        it.counts, it.physical_qubits = s["counts"], s["physical_qubits"]
        fam = it.meta["family"]
        refs_ok &= it.meta.get("qubits", s["meta"].get("qubits")) == s["meta"].get("qubits")
        if fam == "A":
            refs_ok &= it.exact["target"] == s["exact"]["target"]
        elif fam == "C":
            refs_ok &= it.exact["dist"] == s["exact"]["dist"]
        elif fam == "B":
            refs_ok &= bool(np.allclose(it.exact["patch_xeb_ideal"], s["exact"]["patch_xeb_ideal"]))
        elif fam == "X36":
            refs_ok &= abs(it.exact["xeb_ideal"] - s["exact"]["xeb_ideal"]) < 1e-9
    job = analyse_job(items, chip.cal, min_patch=cfg.min_patch_for_product, n_boot=rec["args"]["n_boot"],
                      seed=rec["args"]["seed"])
    diffs = []

    def cmp(a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in a:
                if k in b:
                    cmp(a[k], b[k])
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for x, y in zip(a, b):
                cmp(x, y)
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            if math.isfinite(a) and math.isfinite(b):
                diffs.append(abs(a - b))

    for fam in ("A", "B", "C", "X36", "B_same_patch_across_n", "per_size"):
        cmp(job[fam], rec["metrics"][fam])
    return {"references_match": bool(refs_ok), "n_numbers_compared": len(diffs), "max_abs_diff": max(diffs) if diffs else None}


def comparisons(h: dict) -> dict:
    """95 % intervals (± 1.96 SE) of the fitted f and ε, and z of the device ε against experiment 36's chain value,
    the fake:fez twin and the ibm_fez calibration model (process e) of the same circuits."""
    e36 = h["exp36"]
    e36_se = e36["f_se"] * e36["f"] ** (1 / e36["cz_per_cycle"] - 1) / e36["cz_per_cycle"]
    twin = {r["size"]: r for r in (h.get("twin_reference") or {}).get("rows", [])}
    cal = h["calibration"]["model_per_size"]
    out = {"exp36_eps": e36["eps_lumped"], "exp36_eps_se": e36_se, "A": {}}
    for sz, v in h["A_fits"].items():
        if v.get("eps") is None:
            continue
        f, fse, e, ese = v["fit"]["f"], v["fit"]["f_se"], v["eps"], v["eps_se"]
        row = {"n": v["n"], "f": f, "f_ci95": [f - 1.96 * fse, f + 1.96 * fse], "eps": e,
               "eps_ci95": [e - 1.96 * ese, e + 1.96 * ese],
               "z_vs_exp36": (e - e36["eps_lumped"]) / math.hypot(ese, e36_se),
               "z_vs_cal_proc": (e - cal[sz]["Acalp_eps_lumped"]) / ese, "ratio_to_cal_proc": e / cal[sz]["Acalp_eps_lumped"],
               "ratio_to_cal_reported": e / cal[sz]["Acal_eps_lumped"], "ratio_to_exp36": e / e36["eps_lumped"]}
        t = twin.get(sz)
        if t and t.get("A_eps_lumped") is not None:
            row.update({"twin_n": t["n"], "z_vs_twin": (e - t["A_eps_lumped"]) / math.hypot(ese, t["A_eps_lumped_se"])})
        out["A"][sz] = row
    c = h["extrapolation"]["record"]["A"]["constant"]
    out["A_constant"] = {"eps": c["eps"], "eps_se": c["eps_se"],
                         "z_vs_exp36": (c["eps"] - e36["eps_lumped"]) / math.hypot(c["eps_se"], e36_se)}
    tc = (h.get("twin_reference") or {}).get("extrapolation_A_constant")
    if tc:
        out["A_constant"]["z_vs_twin"] = (c["eps"] - tc["eps"]) / math.hypot(c["eps_se"], tc["eps_se"])
    out["B_products_ci95"] = {r["label"]: [r["ratio"] - 1.96 * r["ratio_se"], r["ratio"] + 1.96 * r["ratio_se"]]
                              for r in h["B"] if r["patch"] == "product"}
    for lab, a in h["anchor"].items():
        if a.get("exp36_record_F_cal_same_circuit"):
            out.setdefault("anchor", {})[lab] = {
                "calibration_ratio_today_layout_over_36_layout": a["F_cal"] / a["exp36_record_F_cal_same_circuit"],
                "ratio_today_over_36_ci95": [a["ratio_today_over_36"] - 1.96 * a["ratio_today_over_36_se"],
                                             a["ratio_today_over_36"] + 1.96 * a["ratio_today_over_36_se"]],
                "residual_beyond_calibration": a["ratio_today_over_36"] / (a["F_cal"] / a["exp36_record_F_cal_same_circuit"])}
    return out


# ----------------------------------------------------------------------------- all
def summarise(record_path: Path, results_path: Path | None = None, verify: bool = True) -> dict:
    rec = json.loads(Path(record_path).read_text())
    res = json.loads(Path(results_path).read_text()) if results_path and Path(results_path).exists() else None
    twin = None
    null = None
    if res:
        tw = res["metrics"]["predictions"]["clifford_twin"]
        twin = {"per_circuit": tw["per_circuit"], "n_cz": {r["label"]: r["n_2q"] for r in res["metrics"]["job"]["circuits"]}}
        null = twin_spectator_null(res)
    pending = Path(record_path).with_name(Path(record_path).name.replace(f"_{rec['backend']}_", "_pending_"))
    usage_sub = json.loads(pending.read_text()).get("usage_before") if pending.exists() else None
    strip = lambda u: {k: v for k, v in (u or {}).items() if k not in ("instance_id", "plan_id")} or None  # noqa: E731
    pairs = a_pairs(rec, twin)
    M = rec["metrics"]
    out = {
        "source": str(Path(record_path).resolve().relative_to(ROOT)),
        "job": {"job_id": rec["job_id"], "backend": rec["backend"], "fetched_at": rec["timestamp"],
                "quantum_seconds": rec["quantum_seconds"], "estimated_qpu_s": rec["estimated_qpu_s"],
                "n_circuits": len(rec["items"]), "shots": rec["shots"], "opt_level": rec["opt_level"],
                "dd": rec["dd"], "twirl": rec["twirl"], "usage_at_submission": strip(usage_sub),
                "usage_after": strip(rec.get("usage_after")), "skipped": M.get("skipped_labels")},
        "calibration": calibration_summary(rec),
        "A": a_table(rec),
        "A_fits": {sz: {"n": r["n"], "fit": r.get("A_fit_p_success"), "fit_gamma": r.get("A_fit_gamma"),
                        "eps": r.get("A_eps_lumped"), "eps_se": r.get("A_eps_lumped_se"), "eps_net": r.get("A_eps_net"),
                        "cz_per_cycle": r.get("A_cz_per_cycle")} for sz, r in M["per_size"].items()},
        "A_pairs": pairs,
        "B": b_table(rec),
        "B_fits": {sz: {"n": r["n"], "fit": r.get("B_fit"), "eps": r.get("B_eps_lumped"), "eps_se": r.get("B_eps_lumped_se"),
                        "cz_per_cycle": r.get("B_cz_per_cycle")} for sz, r in M["per_size"].items()},
        "C": c_table(rec),
        "spectator": spectator(rec, null),
        "anchor": anchor(rec),
        "headline_rows": M["headline"]["rows"],
        "extrapolation": extrapolation(rec, pairs),
        "exp36": M["exp36"],
    }
    if res:
        th = res["metrics"]["predictions"]["clifford_twin"]["headline"]
        out["twin_reference"] = {"rows": [{k: r.get(k) for k in ("size", "n", "A_f", "A_f_se", "A_eps_lumped", "A_eps_lumped_se")}
                                          for r in th["rows"]], "extrapolation_A_constant": th["extrapolation"]["A"]["constant"]}
    out["comparisons"] = comparisons(out)
    if verify:
        out["reanalysis_check"] = verify_reanalysis(rec)
    out["per_qubit_map"] = {lab: {"qubits": _items(rec)[lab]["meta"]["qubits"], "success": M["A"][lab]["per_qubit_success"],
                                  "cycles": M["A"][lab]["cycles"]}
                            for lab in M["A"] if lab.endswith("_d04_s0")}
    out["device_graph"] = {"n_device": rec["args"]["chip_info"]["n_device"],
                           "edges": [[a, b] for a, b, _ in rec["args"]["chip_info"]["edges"]],
                           "dropped_edges": [[a, b] for a, b, _ in rec["args"]["chip_info"]["dropped_edges"]]}
    out["C_marginals"] = {lab: {"z_exact": c["z_exact"], "z_device": c["z_device"], "lambda_det": c["metrics"]["lambda_det"],
                                "n": c["n"]} for lab, c in M["C"].items() if c["k"] > 0}
    return out
