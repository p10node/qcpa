"""From counts to the per-cycle fidelity vs n: one analysis for the device job, the fake:fez rehearsal and run.py.

Counts are qcore-ordered over the classical register: s[i] = measured bit of meta["qubits"][i] (region order).

A (mirror)  success probability P(s = target) (Wilson CI) and Proctor's effective polarisation
            γ = (Σ_w h_w (−1/2)^w − 4^−n)/(1 − 4^−n), h_w = fraction of shots at Hamming distance w from the target
            (unbiased for a depolarised output, uses near misses; SE = shot std / √S); per-qubit success map.
            Fit P(d) = A f^(2d) over depths (a mirror of depth d has 2d cycles) -> f per cycle (headline; readout and
            state preparation sit in A). The same fit of γ is reported too: at 40-150 qubits readout near misses
            (w = 1, 2) pull γ below P and its relative SE is larger, so P is the better-conditioned slope here.
B (patch)   per patch j: linear XEB of the device substrings vs the exact patch distribution p_j and its ratio to the
            ideal XEB 2^m Σ p_j² − 1 (experiment 36's estimator; the ratio, not the raw XEB, estimates the fidelity
            because shallow patches are far from Porter-Thomas); product over patches (patches smaller than
            `min_patch_for_product` reported, not multiplied); SE by a shot bootstrap. Fit F_B(d) = A f^d.
C (Clifford+T)  exact sparse distribution p: normalised linear XEB F_C = E_dev[p(x)] / Σ p² (= the fidelity of a
            globally depolarised output, at any n); ⟨Z_q⟩ and ⟨Z_a Z_b⟩ (region edges) device vs exact: polarisation of
            the deterministic qubits λ_det = mean sign·⟨Z⟩, least-squares scale λ_T of the T-affected qubits
            (|⟨Z⟩_exact| < 1), mean |Δ⟨Z⟩| raw and after scaling the exact values by λ_det; the same numbers on
            ideal samples at the same shot count ("floor").
X36         experiment 36's chain20 circuit: XEB ratio vs 36's own ibm_fez number for the very same circuit.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import stats as S
from .predict import isa_gate_census, log_fidelity, median_1q_error_per_u3

ROOT = Path(__file__).resolve().parents[2]
EXP36 = ROOT.parent / "36-random-circuit-sampling-xeb"
EXP36_FALLBACK = {"f": 0.9626, "f_se": 0.0027, "cz_per_cycle": 9.5, "n": 20, "eps_lumped": 1 - 0.9626 ** (1 / 9.5),
                  "source": "experiment 36 README §5.10 (constants; hardware record not found)"}


# ----------------------------------------------------------------------------- helpers
def counts_matrix(counts: dict, n: int) -> tuple[np.ndarray, np.ndarray]:
    keys = list(counts)
    B = (np.frombuffer("".join(keys).encode(), dtype=np.uint8) - 48).reshape(len(keys), n)
    w = np.array([counts[k] for k in keys], dtype=np.float64)
    return B, w


def exp36_reference() -> dict:
    """Experiment 36's ibm_fez XEB job (read-only): f per cycle, per-circuit XEB of the chain20 circuits."""
    hw = sorted((EXP36 / "results" / "hardware").glob("exp36-rcs-xeb_ibm_*.json")) if EXP36.exists() else []
    hw = [p for p in hw if "pending" not in p.name and "dry_run" not in p.name]
    if not hw:
        return dict(EXP36_FALLBACK)
    R = json.loads(hw[0].read_text())
    m = R["metrics"]
    h = m["headline"]
    cz = m["fit"]["all"].get("cz_per_cycle", 9.5)
    out = {"f": h["f_per_cycle"], "f_se": h["f_per_cycle_se"], "cz_per_cycle": cz, "n": m["n"],
           "eps_lumped": h["error_per_cz_implied"], "job_id": R.get("job_id"), "backend": R.get("backend"),
           "timestamp": R.get("timestamp"), "source": str(hw[0].relative_to(ROOT.parent.parent)),
           "per_circuit": {k: {"xeb_device": v["xeb_device"], "se_device": v["se_device"], "xeb_ideal": v["xeb_ideal"],
                               "ratio": v["ratio"], "ratio_se": v["ratio_se"]} for k, v in m["per_circuit"].items()},
           "calibration_cz_median": (m.get("calibration_prediction") or {}).get("cz_error_median"),
           "calibration_sx_median": (m.get("calibration_prediction") or {}).get("sx_error_median")}
    return out


def region_phys(it) -> list[int]:
    """Physical qubit of each classical bit. Full-width circuits keep the trivial layout (qcore.hwjob pins it), so it is
    meta["qubits"] itself; checked against the ISA layout when one is attached."""
    q = it.meta.get("qubits")
    if q is None:
        return list(it.physical_qubits[:it.meta["n"]])
    isa = getattr(it, "isa", None)
    lay = getattr(isa, "layout", None) if isa is not None else None
    if lay is not None:
        fil = lay.final_index_layout()
        return [int(fil[v]) for v in q]
    return list(q)


# ----------------------------------------------------------------------------- A
def analyse_A(it) -> dict:
    n = it.meta["n"]
    t = np.frombuffer(it.exact["target"].encode(), dtype=np.uint8) - 48
    B, w = counts_matrix(it.counts, n)
    Sh = w.sum()
    err = B != t[None, :]
    hw = err.sum(axis=1)
    k = int(w[hw == 0].sum())
    ps = k / Sh
    lo, hi = S.wilson(k, int(Sh))
    v = (-0.5) ** hw
    mean = float((w * v).sum() / Sh)
    var = float((w * v * v).sum() / Sh - mean ** 2)
    g = (mean - 4.0 ** -n) / (1 - 4.0 ** -n)
    gse = math.sqrt(max(var, 0) / Sh) / (1 - 4.0 ** -n)
    perq = 1 - (w @ err) / Sh
    hist = np.bincount(hw.astype(int), weights=w, minlength=n + 1)[: n + 1] / Sh
    return {"n": n, "depth": it.meta["depth"], "seed": it.meta["seed"], "cycles": 2 * it.meta["depth"], "shots": int(Sh),
            "p_success": ps, "p_success_ci95": [lo, hi], "p_success_se": math.sqrt(max(ps * (1 - ps), 1 / Sh) / Sh),
            "gamma": g, "gamma_se": gse, "mean_hamming": float((w * hw).sum() / Sh),
            "per_qubit_success": perq.tolist(), "hamming_hist": hist.tolist()}


# ----------------------------------------------------------------------------- B
def _patch_index(B: np.ndarray, pos: list[int]) -> np.ndarray:
    m = len(pos)
    wts = (1 << (m - 1 - np.arange(m))).astype(np.int64)
    return B[:, pos].astype(np.int64) @ wts


def analyse_B(it, probs: list[np.ndarray], min_patch: int, n_boot: int, rng) -> dict:
    n = it.meta["n"]
    B, w = counts_matrix(it.counts, n)
    Sh = w.sum()
    rows, V = [], []
    for j, pos in enumerate(it.meta["patch_positions"]):
        p = probs[j]
        m = len(pos)
        v = (2.0 ** m) * p[_patch_index(B, pos)]          # per distinct string
        x = float((w * v).sum() / Sh - 1)
        se = math.sqrt(max(float((w * v * v).sum() / Sh - (x + 1) ** 2), 0) / Sh)
        ideal = float(len(p) * np.dot(p, p) - 1)
        rows.append({"patch": int(it.meta["patch_ids"][j]), "size": m, "xeb": x, "xeb_se": se, "xeb_ideal": ideal,
                     "ratio": x / ideal, "ratio_se": se / ideal, "in_product": m >= min_patch})
        V.append(v)
    V = np.array(V)                                        # (patches, distinct strings)
    use = np.array([r["in_product"] for r in rows])
    ideal = np.array([r["xeb_ideal"] for r in rows])
    prod = float(np.prod([r["ratio"] for r in rows if r["in_product"]])) if use.any() else None
    boot = []
    if use.any() and n_boot:
        Wb = rng.multinomial(int(Sh), w / Sh, size=n_boot).astype(np.float64)
        X = (Wb @ V[use].T) / Sh - 1                       # (n_boot, patches used)
        boot = np.prod(X / ideal[use][None, :], axis=1)
    out = {"n": n, "depth": it.meta["depth"], "seed": it.meta["seed"], "shots": int(Sh), "patches": rows,
           "product_ratio": prod, "product_ratio_se": float(np.std(boot, ddof=1)) if len(boot) else None,
           "n_patches_in_product": int(use.sum()), "qubits_in_product": int(sum(r["size"] for r in rows if r["in_product"]))}
    if len(rows) <= 3:                                     # joint XEB of the whole patch circuit (product distribution)
        vj = np.prod(V, axis=0)
        xj = float((w * vj).sum() / Sh - 1)
        sej = math.sqrt(max(float((w * vj * vj).sum() / Sh - (xj + 1) ** 2), 0) / Sh)
        idj = float(np.prod(ideal + 1) - 1)
        out.update({"joint_xeb": xj, "joint_xeb_se": sej, "joint_xeb_ideal": idj, "joint_ratio": xj / idj,
                    "joint_ratio_se": sej / idj})
    return out


# ----------------------------------------------------------------------------- C
def c_metrics(B: np.ndarray, W: np.ndarray, z_ex: np.ndarray, zz_ex: np.ndarray, edges: np.ndarray,
              p_of: np.ndarray, sum_p2: float) -> dict:
    """Vectorised over weight rows W (r, U) of the distinct strings B (U, n)."""
    Sh = W.sum(axis=1, keepdims=True)
    Z = 1.0 - 2.0 * B
    zd = (W @ Z) / Sh
    det = np.abs(z_ex) > 1 - 1e-9
    tq = ~det
    out = {}
    out["F_xeb"] = (W @ p_of)[:, None][:, 0] / Sh[:, 0] / sum_p2
    out["lambda_det"] = (zd[:, det] * np.sign(z_ex[det])).mean(axis=1) if det.any() else np.full(len(W), np.nan)
    if tq.any() and np.sum(z_ex[tq] ** 2) > 1e-12:
        out["lambda_T"] = (zd[:, tq] @ z_ex[tq]) / np.sum(z_ex[tq] ** 2)
    else:
        out["lambda_T"] = np.full(len(W), np.nan)
    out["marg_err"] = np.abs(zd - z_ex[None, :]).mean(axis=1)
    lam = out["lambda_det"][:, None]
    out["marg_err_scaled"] = np.abs(zd - lam * z_ex[None, :]).mean(axis=1)
    out["marg_err_T"] = np.abs(zd[:, tq] - z_ex[None, tq]).mean(axis=1) if tq.any() else np.full(len(W), np.nan)
    out["marg_err_T_scaled"] = np.abs(zd[:, tq] - lam * z_ex[None, tq]).mean(axis=1) if tq.any() else np.full(len(W), np.nan)
    if len(edges):
        zzd = (W @ (Z[:, edges[:, 0]] * Z[:, edges[:, 1]])) / Sh
        out["zz_err"] = np.abs(zzd - zz_ex[None, :]).mean(axis=1)
        nzz = np.abs(zz_ex) > 1e-9
        out["zz_pol"] = ((zzd[:, nzz] * zz_ex[nzz]).sum(axis=1) / np.sum(zz_ex[nzz] ** 2)) if nzz.any() else np.full(len(W), np.nan)
    return out


def analyse_C(it, n_boot: int, rng) -> dict:
    n = it.meta["n"]
    ex = it.exact
    dist = ex["dist"]
    z_ex, zz_ex = np.array(ex["z"]), np.array(ex["zz"])
    edges = np.array(ex["edges_pos"], dtype=int).reshape(-1, 2)
    sum_p2 = ex["sum_p2"]
    B, w = counts_matrix(it.counts, n)
    keys = list(it.counts)
    p_of = np.array([dist.get(k, 0.0) for k in keys])
    Sh = int(w.sum())
    point = {k: float(v[0]) for k, v in c_metrics(B, w[None, :], z_ex, zz_ex, edges, p_of, sum_p2).items()}
    se = {}
    if n_boot:
        Wb = rng.multinomial(Sh, w / Sh, size=n_boot).astype(np.float64)
        bs = c_metrics(B, Wb, z_ex, zz_ex, edges, p_of, sum_p2)
        se = {k: float(np.nanstd(v, ddof=1)) if np.isfinite(v).any() else None for k, v in bs.items()}
    # floor: a perfect device with the same number of shots
    ks = list(dist)
    pv = np.array([dist[k] for k in ks])
    draw = rng.multinomial(Sh, pv / pv.sum())
    Bf = (np.frombuffer("".join(ks).encode(), dtype=np.uint8) - 48).reshape(len(ks), n)
    floor = {k: float(v[0]) for k, v in c_metrics(Bf, draw[None, :].astype(float), z_ex, zz_ex, edges, pv, sum_p2).items()}
    in_support = float(w[p_of > 0].sum() / Sh)
    zdev = (w @ (1.0 - 2.0 * B)) / Sh
    return {"n": n, "depth": it.meta["depth"], "k": it.meta["k"], "seed": it.meta["seed"], "shots": Sh,
            "support": ex["support"], "n_det": ex["n_det"], "n_nontrivial": ex["n_nontrivial"],
            "p_in_support": in_support, "metrics": point, "se": se, "floor": floor,
            "z_exact": [round(float(v), 6) for v in z_ex], "z_device": [round(float(v), 5) for v in zdev]}


# ----------------------------------------------------------------------------- X36
def analyse_X36(it, p: np.ndarray, ref36: dict) -> dict:
    n = 20
    B, w = counts_matrix(it.counts, n)
    idx = B.astype(np.int64) @ (1 << (n - 1 - np.arange(n))).astype(np.int64)
    v = (2.0 ** n) * p[idx]
    Sh = w.sum()
    x = float((w * v).sum() / Sh - 1)
    se = math.sqrt(max(float((w * v * v).sum() / Sh - (x + 1) ** 2), 0) / Sh)
    ideal = float(len(p) * np.dot(p, p) - 1)
    out = {"depth": it.meta["depth"], "xeb": x, "xeb_se": se, "xeb_ideal": ideal, "ratio": x / ideal, "ratio_se": se / ideal,
           "physical_qubits": [int(q) for q in it.physical_qubits[:20]]}
    r36 = (ref36.get("per_circuit") or {}).get(it.meta["exp36_label"])
    if r36:
        out["exp36_same_circuit"] = r36
        out["exp36_ideal_matches"] = abs(r36["xeb_ideal"] - ideal) < 1e-6
        out["z_vs_exp36"] = (x / ideal - r36["ratio"]) / math.hypot(se / ideal, r36["ratio_se"])
    return out


# ----------------------------------------------------------------------------- calibration model
def calibration_predictions(items, cal: dict) -> dict:
    """Per circuit: F of the digital error model (A: success probability; B: per patch and product; C: F)."""
    out = {}
    for it in items:
        if it.isa is None:
            continue
        cen = isa_gate_census(it.isa)
        fam = it.meta["family"]
        if fam == "B":
            phys = region_phys(it)
            per = []
            for pos in it.meta["patch_positions"]:
                per.append(log_fidelity(cen, cal, [phys[i] for i in pos]))
            out[it.label] = {"F": float(np.prod([p["F"] for p in per])), "F_proc": float(np.prod([p["F_proc"] for p in per])),
                             "per_patch_F": [p["F"] for p in per], "per_patch_F_proc": [p["F_proc"] for p in per],
                             "per_patch_F_gates": [p["F_gates"] for p in per]}
        else:
            out[it.label] = log_fidelity(cen, cal)
    return out


# ----------------------------------------------------------------------------- aggregate
def _slope_fit(xs, Fs) -> dict | None:
    if len(set(xs)) < 2:
        return None
    b, a = np.polyfit(np.asarray(xs, float), np.log(np.asarray(Fs, float)), 1)
    return {"f": float(math.exp(b)), "A": float(math.exp(a))}


def analyse_job(items, cal: dict, min_patch: int = 8, n_boot: int = 200, seed: int = 0, ref36: dict | None = None) -> dict:
    rng = np.random.default_rng([seed, 46])
    ref36 = ref36 or exp36_reference()
    pred = calibration_predictions(items, cal)
    A, Bm, C, X = {}, {}, {}, {}
    for it in items:
        if not it.counts:                                  # not run / skipped by the local rehearsal
            continue
        fam = it.meta["family"]
        if fam == "A":
            A[it.label] = analyse_A(it)
        elif fam == "B":
            sp = getattr(it, "_spec", None)
            probs = [sp._pcache[k] for k in sp._pkeys]
            Bm[it.label] = analyse_B(it, probs, min_patch, n_boot, rng)
        elif fam == "C":
            C[it.label] = analyse_C(it, n_boot, rng)
        elif fam == "X36":
            sp = it._spec
            X[it.label] = analyse_X36(it, sp._pcache[sp._pkeys[0]], ref36)
        if it.label in pred:
            for D in (A, Bm, C, X):
                if it.label in D:
                    D[it.label]["F_pred_cal"] = pred[it.label]["F"]
                    D[it.label]["F_pred_cal_proc"] = pred[it.label]["F_proc"]
                    if fam == "B":
                        D[it.label]["per_patch_F_pred_cal"] = pred[it.label]["per_patch_F"]
                        D[it.label]["per_patch_F_pred_cal_proc"] = pred[it.label]["per_patch_F_proc"]
    meta = {it.label: it.meta for it in items}
    sizes = []
    for it in items:
        if it.meta["family"] in "ABC" and it.meta["size"] not in sizes:
            sizes.append(it.meta["size"])
    per_size = {}
    e1q_all = []
    for sz in sizes:
        row = {"size": sz}
        its = [it for it in items if it.meta.get("size") == sz]
        row["n"] = its[0].meta["n"]
        row["cz_per_cycle_full"] = its[0].meta["cz_per_cycle_full"]
        phys = sorted({q for it in its if it.meta["family"] != "X36" for q in region_phys(it)})
        e1q = median_1q_error_per_u3(cal, phys)
        e1q_all.append(e1q)
        row["e1q_per_u3_cal"] = e1q
        # A (calibration fit from every A circuit of this size, measured fit from those with counts)
        ia = [it for it in its if it.meta["family"] == "A"]
        if ia:
            row["A_cz_per_cycle"] = float(np.mean([it.meta["cz_per_cycle"] for it in ia]))
            for key, nm in (("F", "A_cal_fit"), ("F_proc", "A_calp_fit")):
                pa = [(it.meta["cycles"], pred[it.label][key]) for it in ia if it.label in pred]
                if pa:
                    row[nm] = _slope_fit(*zip(*pa))
        ra = [(lab, r) for lab, r in A.items() if meta[lab]["size"] == sz]
        if ra:
            cyc = [r["cycles"] for _, r in ra]
            for key in ("gamma", "p_success"):
                row[f"A_fit_{key}"] = S.fit_exp(cyc, [r[key] for _, r in ra], [r[key + "_se"] for _, r in ra])
        # B
        ib = [it for it in its if it.meta["family"] == "B"]
        if ib:
            row["B_cz_per_cycle"] = float(np.mean([it.meta["cz_per_cycle"] for it in ib]))
            row["B_cz_cut_per_cycle"] = float(np.mean([it.meta["cz_cut_per_cycle"] for it in ib]))
            use = [sz_ >= min_patch for sz_ in ib[0].meta["patch_sizes"]]
            row["B_qubits_in_product"] = int(sum(sz_ for sz_, u in zip(ib[0].meta["patch_sizes"], use) if u))
            for key, nm in (("per_patch_F", "B_cal_fit"), ("per_patch_F_proc", "B_calp_fit")):
                pb = [(it.meta["depth"], float(np.prod([F for F, u in zip(pred[it.label][key], use) if u])))
                      for it in ib if it.label in pred]
                if pb:
                    row[nm] = _slope_fit(*zip(*pb))
        rb = [(lab, r) for lab, r in Bm.items() if meta[lab]["size"] == sz and r["product_ratio"] is not None]
        if rb:
            row["B_fit"] = S.fit_exp([r["depth"] for _, r in rb], [r["product_ratio"] for _, r in rb],
                                     [r["product_ratio_se"] for _, r in rb])
        # per-cycle error per CZ (lumped and net of the calibrated 1q error)
        for fam, fkey, ckey in (("A", "A_fit_p_success", "A_cz_per_cycle"), ("Agamma", "A_fit_gamma", "A_cz_per_cycle"),
                                ("B", "B_fit", "B_cz_per_cycle"),
                                ("Acal", "A_cal_fit", "A_cz_per_cycle"), ("Bcal", "B_cal_fit", "B_cz_per_cycle"),
                                ("Acalp", "A_calp_fit", "A_cz_per_cycle"), ("Bcalp", "B_calp_fit", "B_cz_per_cycle")):
            f = row.get(fkey)
            c = row.get(ckey)
            if f and c:
                fval = f["f"]
                row[f"{fam}_eps_lumped"] = S.eps_lumped(fval, c)
                n1q = row["n"] if fam.startswith("A") else (row.get("B_qubits_in_product") or row["n"])
                row[f"{fam}_eps_net"] = S.eps_net(fval, c, n1q, e1q)
                if "f_se" in f:
                    row[f"{fam}_eps_lumped_se"] = f["f_se"] * fval ** (1 / c - 1) / c
        # experiment 36's chain value scaled to this region (lumped per-CZ and per-qubit)
        if ref36:
            c_full = row["cz_per_cycle_full"]
            row["f36_scaled_per_cz"] = (1 - ref36["eps_lumped"]) ** c_full
            row["f36_scaled_per_qubit"] = ref36["f"] ** (row["n"] / ref36["n"])
            if row.get("A_cz_per_cycle"):
                row["f36_for_A_circuit"] = (1 - ref36["eps_lumped"]) ** row["A_cz_per_cycle"]
            if row.get("B_cz_per_cycle"):
                row["f36_for_B_circuit"] = (1 - ref36["eps_lumped"]) ** row["B_cz_per_cycle"]
        # C summary at this size
        rc = {lab: r for lab, r in C.items() if meta[lab]["size"] == sz}
        if rc:
            row["C"] = {lab: {"k": r["k"], "depth": r["depth"], "F_xeb": r["metrics"]["F_xeb"],
                              "F_xeb_se": r["se"].get("F_xeb"), "lambda_det": r["metrics"]["lambda_det"],
                              "lambda_T": r["metrics"]["lambda_T"], "marg_err": r["metrics"]["marg_err"],
                              "marg_err_floor": r["floor"]["marg_err"], "F_pred_cal": r.get("F_pred_cal")}
                        for lab, r in rc.items()}
        per_size[sz] = row
    # the same patch circuit (same qubits, same gates) measured inside regions of different size: crosstalk test
    same = {}
    for lab, r in Bm.items():
        for p in r["patches"]:
            if p["in_product"]:
                key = f"patch{p['patch']}_d{r['depth']:02d}_s{r['seed']}"
                same.setdefault(key, {})[meta[lab]["size"]] = {"n_region": r["n"], "ratio": p["ratio"], "ratio_se": p["ratio_se"]}
    for key, d in list(same.items()):
        if len(d) < 2:
            del same[key]
            continue
        szs = list(d)
        a, b = d[szs[0]], d[szs[-1]]
        d["z_smallest_minus_largest"] = (a["ratio"] - b["ratio"]) / math.hypot(a["ratio_se"], b["ratio_se"])
    out = {"A": A, "B": Bm, "C": C, "X36": X, "per_size": per_size, "B_same_patch_across_n": same, "exp36": {k: v for k, v in ref36.items() if k != "per_circuit"},
           "calibration_prediction": pred}
    return out


def headline(job: dict, chip_c_full: float, chip_n: int, depth: int = 8, direct: dict | None = None) -> dict:
    """The table f per cycle vs n (A, B, 36 scaled, calibration) and the chip-scale extrapolation at `depth`."""
    rows = []
    ptsA, ptsB = [], []
    for sz, r in job["per_size"].items():
        fa, fb, fg = r.get("A_fit_p_success"), r.get("B_fit"), r.get("A_fit_gamma")
        row = {"size": sz, "n": r["n"], "cz_per_cycle_full": r["cz_per_cycle_full"],
               "A_f": fa["f"] if fa else None, "A_f_se": fa["f_se"] if fa else None,
               "A_gamma_f": fg["f"] if fg else None, "A_gamma_f_se": fg["f_se"] if fg else None,
               "A_cz_per_cycle": r.get("A_cz_per_cycle"),
               "B_f": fb["f"] if fb else None, "B_f_se": fb["f_se"] if fb else None,
               "B_cz_per_cycle": r.get("B_cz_per_cycle"),
               "A_cal_f": (r.get("A_cal_fit") or {}).get("f"), "B_cal_f": (r.get("B_cal_fit") or {}).get("f"),
               "A_calp_f": (r.get("A_calp_fit") or {}).get("f"), "B_calp_f": (r.get("B_calp_fit") or {}).get("f"),
               "Acalp_eps_lumped": r.get("Acalp_eps_lumped"), "Bcalp_eps_lumped": r.get("Bcalp_eps_lumped"),
               "f36_for_A_circuit": r.get("f36_for_A_circuit"), "f36_for_B_circuit": r.get("f36_for_B_circuit"),
               "A_eps_lumped": r.get("A_eps_lumped"), "A_eps_lumped_se": r.get("A_eps_lumped_se"),
               "B_eps_lumped": r.get("B_eps_lumped"), "B_eps_lumped_se": r.get("B_eps_lumped_se"),
               "Acal_eps_lumped": r.get("Acal_eps_lumped"), "Bcal_eps_lumped": r.get("Bcal_eps_lumped"),
               "A_eps_net": r.get("A_eps_net"), "B_eps_net": r.get("B_eps_net")}
        rows.append(row)
        if r["n"] >= chip_n:                      # the chip-scale region itself is a direct measurement, not an input
            continue
        if row["A_eps_lumped"] is not None and row["A_eps_lumped_se"]:
            ptsA.append({"n": r["n"], "eps": row["A_eps_lumped"], "eps_se": row["A_eps_lumped_se"]})
        if row["B_eps_lumped"] is not None and row["B_eps_lumped_se"]:
            ptsB.append({"n": r["n"], "eps": row["B_eps_lumped"], "eps_se": row["B_eps_lumped_se"]})
    ext = {"A": S.extrapolate_chip(ptsA, chip_c_full, chip_n, depth),
           "B": S.extrapolate_chip(ptsB, chip_c_full, chip_n, depth),
           "A+B": S.extrapolate_chip(ptsA + ptsB, chip_c_full, chip_n, depth)}
    chip_rows = [r for r in rows if r["n"] >= chip_n]
    if chip_rows:                                 # --full: the chip-scale circuits were measured directly
        cr = chip_rows[0]
        dm = {}
        for fam in ("A", "B"):
            f, se, c = cr.get(f"{fam}_f"), cr.get(f"{fam}_f_se"), cr.get(f"{fam}_cz_per_cycle")
            if f:
                eps = 1 - f ** (1 / c) if c else None
                F = (1 - eps) ** (chip_c_full * depth) if eps is not None else f ** depth
                lo, hi = max(0.0, f - 1.96 * se), min(1.0, f + 1.96 * se)
                dm[fam] = {"f": f, "f_se": se, "eps_lumped": eps, "F": F,
                           "F_ci95": [(1 - (1 - lo ** (1 / c))) ** (chip_c_full * depth) if c else lo ** depth,
                                      (1 - (1 - hi ** (1 / c))) ** (chip_c_full * depth) if c else hi ** depth]}
        ext["direct_chip_measured"] = dm or None
    e36 = job["exp36"]["eps_lumped"]
    ext["exp36_scaled"] = {"eps": e36, "F": float((1 - e36) ** (chip_c_full * depth)), "f_cycle": float((1 - e36) ** chip_c_full)}
    if direct and "chip" in direct and f"d{depth}" in direct["chip"]:
        dd = direct["chip"][f"d{depth}"]
        ext["calibration_direct_chip"] = {"F_gates": dd["F_gates"], "F_gates_proc": dd["F_gates_proc"],
                                          "note": "digital error model of the chip-scale forward circuit itself (includes "
                                                  "the readout-outlier qubits and worse couplers the small regions avoid)"}
    return {"rows": rows, "extrapolation": ext, "chip_cz_per_cycle": chip_c_full, "chip_n": chip_n, "depth": depth,
            "calibration_direct": direct}
