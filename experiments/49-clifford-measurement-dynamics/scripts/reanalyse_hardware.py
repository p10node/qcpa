"""Offline re-analysis of the experiment-49 ibm_fez record (no IBM access, nothing submitted or fetched).

Inputs (results/hardware/): the collected record exp49-clifford-mipt_ibm_fez_<JOB>.json (joint counts, metrics, the
collect-time Calibration repr in args.mipt_cal) and the pending record exp49-clifford-mipt_pending_<JOB>.json (the
submission-time Calibration repr). Output: results/hardware/reanalysis_<JOB>.json and a printed summary.

  1. Rebuild the 18 circuits from the record's options and transpile them on fake:fez with the target's sx / x / cz /
     measure errors replaced by the record's calibration (opt-level 3, seed 0, trivial layout). The ISA op counts must
     equal the record's for every circuit.
  2. Re-run clifford_mipt.analysis.analyse_circuits on the stored joint counts with the collect-time calibration and
     the record's seed: must reproduce `metrics` exactly (checked, max |Δ| reported).
  3. Same analysis with the SUBMISSION-time calibration (only readout differs between the two snapshots).
  4. Fit diagnostics: Pearson χ² of the 282 detectors at the fitted scales, bootstrap correlation of the scales,
     profile of the likelihood in λ_gate, finer noise classes (clifford_mipt.diagnostics), the p = 0 circuits'
     final-parity detectors (no mid-circuit measurement anywhere), and joint fits over all 18 circuits.
  5. Uniformity: random positions per circuit against ½ and against both readout-asymmetry models; which qubits drive
     χ²; the T1 signature (bias of fair final bits on spectators of the last measurement layer; copy errors by ideal
     value).

    uv run python scripts/reanalyse_hardware.py                  # ≈ 2–3 min on a laptop
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from scipy import stats  # noqa: E402

from clifford_mipt.analysis import analyse_circuits, bit_kinds, records_from_counts  # noqa: E402
from clifford_mipt.device import Calibration, sub_chain  # noqa: E402
from clifford_mipt.diagnostics import CircuitData, bootstrap, fit, flip_prob, pearson, synthetic_counts  # noqa: E402
from clifford_mipt.model import make_spec, to_qiskit, to_stim  # noqa: E402
from clifford_mipt.replay import compile_affine, predicted_values  # noqa: E402

NAME = "exp49-clifford-mipt"


def parse_cal(s: str) -> Calibration:
    node = ast.parse(s, mode="eval").body
    assert isinstance(node, ast.Call) and node.func.id == "Calibration"
    return Calibration(**{k.arg: ast.literal_eval(k.value) for k in node.keywords})


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rebuild(rec: dict, cal: Calibration):
    """Specs, compiled replays and ISA circuits of the record's items (fake:fez target patched to `cal`)."""
    from qiskit.transpiler import InstructionProperties
    from qcore.hwjob import Item, get_backend, transpile_items
    be = get_backend("fake:fez")
    tg = be.target
    for q in range(be.num_qubits):
        for g in ("sx", "x"):
            pr = tg[g][(q,)]
            tg.update_instruction_properties(g, (q,), InstructionProperties(duration=pr.duration, error=cal.sx[q]))
        pr = tg["measure"][(q,)]
        tg.update_instruction_properties("measure", (q,), InstructionProperties(duration=pr.duration, error=cal.readout[q]))
    for qa in list(tg["cz"].keys()):
        pr = tg["cz"][qa]
        tg.update_instruction_properties("cz", qa, InstructionProperties(duration=pr.duration, error=cal.edge_error(*qa)))
    chain = rec["metrics"]["config"]["chain"]["chain"]
    items = []
    for r in rec["items"]:
        m = r["meta"]
        spec = make_spec(m["n"], m["p"], m["T"], seed=m["circuit_seed"], real=m["real"])
        assert spec.label == r["label"] and sub_chain(chain, m["n"]) == m["chain"]
        it = Item(label=spec.label, circuit=to_qiskit(spec, m["chain"], be.num_qubits),
                  meta={"layout_group": f"chain{m['n']}", "final_register": "fin"})
        it._spec, it._aff = spec, compile_affine(spec)
        items.append(it)
    transpile_items(items, be, rec["opt_level"], rec["args"]["seed"])
    mism = [it.label for it, r in zip(items, rec["items"]) if it.ops != r["ops"]]
    circs = [{"label": it.label, "spec": it._spec, "aff": it._aff, "isa": it.isa,
              "counts": r.get("joint") or r["counts"], "phys": r["meta"]["chain"]} for it, r in zip(items, rec["items"])]
    return circs, mism, chain


def max_diff(a, b, path="") -> tuple[float, str]:
    """Largest absolute numeric difference between two JSON-like trees (keys of a)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = (0.0, "")
        for k in a:
            if k in b:
                out = max(out, max_diff(a[k], b[k], f"{path}.{k}"))
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = (0.0, "")
        for i, (x, y) in enumerate(zip(a, b)):
            out = max(out, max_diff(x, y, f"{path}[{i}]"))
        return out
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if math.isnan(a) and math.isnan(b):
            return 0.0, path
        return abs(float(a) - float(b)), path
    return 0.0, path


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


def ci(bs: np.ndarray) -> list:
    return np.percentile(bs, [2.5, 97.5], axis=0).T.tolist()


# ----------------------------------------------------------------------------- class schemes
def is_gate(r):
    return r["kind"] in ("g1q", "gcz")


def k_idle(r):
    return r["kind"] == "idle"


def k_ro(r):
    return r["kind"] == "readout"


BASE = {"gate": is_gate, "idle": k_idle, "readout": k_ro}


def schemes(pos: dict) -> dict:
    blk = lambda r: min(pos[x] for x in r["q"]) // 10  # noqa: E731
    return {
        "base": BASE,
        "gate_1q_vs_cz": {"gate_1q": lambda r: r["kind"] == "g1q", "gate_cz": lambda r: r["kind"] == "gcz", "idle": k_idle, "readout": k_ro},
        "gate_pauli_z_vs_xy": {"gate_z": lambda r: "z" if is_gate(r) else False, "gate_xy": lambda r: "xy" if is_gate(r) else False,
                               "idle": k_idle, "readout": k_ro},
        "gate_after_measurement": {"gate_after_meas": lambda r: is_gate(r) and r["fresh"],
                                   "gate_other": lambda r: is_gate(r) and not r["fresh"], "idle": k_idle, "readout": k_ro},
        "plus_meas_decay": {**BASE, "meas_decay": lambda r: r["kind"] == "decay"},
        "readout_mid_vs_final": {"gate": is_gate, "idle": k_idle, "readout_mid": lambda r: k_ro(r) and r["mid"],
                                 "readout_final": lambda r: k_ro(r) and not r["mid"]},
        "gate_by_chain_block": {**{f"gate_block{b}": (lambda b: lambda r: is_gate(r) and blk(r) == b)(b) for b in range(4)},
                                "idle": k_idle, "readout": k_ro},
        "idle_by_chain_block": {"gate": is_gate, **{f"idle_block{b}": (lambda b: lambda r: k_idle(r) and blk(r) == b)(b) for b in range(4)},
                                "readout": k_ro},
        "idle_T2_plus_uniform_z_xy": {"gate": is_gate, "idle": k_idle, "idle_uniform_z": lambda r: "uz" if k_idle(r) else False,
                                      "idle_uniform_xy": lambda r: "uxy" if k_idle(r) else False, "readout": k_ro},
    }


def implied_ratio(names, lam, base_sums, nT, n_idle):
    g = sum(l * b for n_, l, b in zip(names, lam, base_sums) if n_.startswith("gate"))
    i = sum(l * b for n_, l, b in zip(names, lam, base_sums) if n_.startswith("idle"))
    if not g or not i:
        return None
    return {"gate_layer": g / nT, "meas_layer_idle": i / n_idle, "ratio_meas_over_gate": (i / n_idle) / (g / nT)}


def run_scheme(cds, cl, n_boot, seed, uniform=None, fixed=None):
    TB = [cd.terms(cl, uniform) for cd in cds]
    T = [t for t, _ in TB]
    base_sums = np.sum([b for _, b in TB], axis=0)
    ks, Ss = [cd.k for cd in cds], [cd.S for cd in cds]
    lam, f0 = fit(T, ks, Ss, len(cl), fixed)
    chi, D, zs = pearson(T, ks, Ss, lam)
    bs = bootstrap(cds, T, len(cl), n_boot, seed, fixed) if n_boot else np.zeros((0, len(cl)))
    return {"T": T, "base_sums": base_sums, "lam": lam, "nll": f0, "chi2": chi, "D": D, "z": zs, "boot": bs}


def summarise(name, cl, r, nT, n_idle, n_free):
    out = {"classes": list(cl), "lambda": dict(zip(cl, r["lam"])), "nll": r["nll"], "n_detectors": r["D"],
           "pearson_chi2": r["chi2"], "chi2_per_dof": r["chi2"] / (r["D"] - n_free),
           "lambda_ci95_bootstrap": dict(zip(cl, ci(r["boot"]))) if len(r["boot"]) else None,
           "calibrated_marginal_per_class": dict(zip(cl, r["base_sums"]))}
    imp = implied_ratio(list(cl), r["lam"], r["base_sums"], nT, n_idle)
    if imp:
        out["implied"] = imp
        if len(r["boot"]):
            rb = [implied_ratio(list(cl), b, r["base_sums"], nT, n_idle)["ratio_meas_over_gate"] for b in r["boot"]]
            out["implied"]["ratio_ci95_bootstrap"] = np.percentile(rb, [2.5, 97.5]).tolist()
    return out


def inflate(lam: float, lo: float, hi: float, phi: float) -> list:
    """Bootstrap interval widened on the log scale by sqrt(χ²/dof) (quasi-likelihood overdispersion)."""
    s = math.sqrt(max(phi, 1.0))
    return [lam * (lo / lam) ** s, lam * (hi / lam) ** s]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--job", default="db3llrsvf2bc73ctdgdg")
    ap.add_argument("--dir", default=str(ROOT / "results" / "hardware"))
    ap.add_argument("--n-boot", type=int, default=200, help="bootstrap replicas of the base fits")
    ap.add_argument("--n-boot-alt", type=int, default=50, help="bootstrap replicas of the alternative class sets")
    a = ap.parse_args()
    t_start = time.perf_counter()
    d = Path(a.dir)
    f_rec, f_pen = d / f"{NAME}_ibm_fez_{a.job}.json", d / f"{NAME}_pending_{a.job}.json"
    rec, pen = json.loads(f_rec.read_text()), json.loads(f_pen.read_text())
    cal_c, cal_s = parse_cal(rec["args"]["mipt_cal"]), parse_cal(pen["args"]["mipt_cal"])
    t_extra = rec["args"]["t_extra_us"] * 1e-6
    seed, n_boot_rec = rec["args"]["seed"], rec["args"]["n_boot"]
    out = {"job": a.job, "inputs": {"record": f_rec.name, "record_sha256": sha256(f_rec), "pending": f_pen.name,
                                    "pending_sha256": sha256(f_pen)},
           "calibration_snapshots": {"submission": pen["calibration"], "collection": rec["calibration"]}}

    # 1-2. rebuild + exact reproduction of the record's metrics
    circs, mism, chain = rebuild(rec, cal_c)
    pos = {q: i for i, q in enumerate(chain)}
    print(f"[rebuild] 18 circuits on fake:fez patched to the record's calibration; ISA op-count mismatches: {mism or 'none'}")
    m_c = analyse_circuits(circs, cal_c, t_extra, n_boot=n_boot_rec, seed=seed)
    R = rec["metrics"]
    dmax, where = max_diff({k: R[k] for k in ("per_circuit", "by_p_layer", "age_decay", "headline", "fit")},
                           jsonable({k: m_c[k] for k in ("per_circuit", "by_p_layer", "age_decay", "headline", "fit")}))
    out["reproduction"] = {"isa_op_count_mismatches": mism, "max_abs_diff_vs_record_metrics": dmax, "at": where}
    print(f"[repro] max |Δ| vs the record's metrics = {dmax:.3g}")

    # which calibration was in force: readout changes on the chain, qubit 23
    changed = []
    for q in chain:
        a_, b_ = cal_s.readout[q], cal_c.readout[q]
        if max(a_, b_) > 1.5 * min(a_, b_) and abs(a_ - b_) > 0.004:
            changed.append({"qubit": q, "chain_pos": pos[q], "readout_submit": a_, "readout_collect": b_,
                            "p10_submit": cal_s.ro10[q], "p10_collect": cal_c.ro10[q], "p01_submit": cal_s.ro01[q], "p01_collect": cal_c.ro01[q]})
    for nm in ("sx", "t1", "t2", "t_meas"):
        assert all(getattr(cal_s, nm)[q] == getattr(cal_c, nm)[q] for q in chain), nm
    assert all(cal_s.cz[e] == cal_c.cz[e] for e in cal_s.cz)
    out["readout_changes_on_chain"] = changed

    # 3. submission-time calibration
    m_s = analyse_circuits(circs, cal_s, t_extra, n_boot=n_boot_rec, seed=seed)
    out["submit_calibration_metrics"] = jsonable(m_s)

    # 4. diagnostics
    D_all = {}
    for tag, cal in (("collect", cal_c), ("submit", cal_s)):
        cds = [CircuitData(c, cal, t_extra) for c in circs]
        cds = [c for c in cds if c.D]
        nT = sum(c.spec.n * c.spec.T for c in cds)
        n_idle = sum(c.n_idle for c in cds)
        r = run_scheme(cds, BASE, a.n_boot, seed)
        s = summarise("base", BASE, r, nT, n_idle, 3)
        lb = np.log(r["boot"])
        s["bootstrap_corr_log_lambda"] = np.corrcoef(lb.T).tolist()
        phi = s["chi2_per_dof"]
        s["lambda_ci95_inflated_sqrt_chi2dof"] = {k: inflate(s["lambda"][k], *s["lambda_ci95_bootstrap"][k], phi) for k in BASE}
        prof = []
        ks, Ss = [c.k for c in cds], [c.S for c in cds]
        for g in (1.0, 1.25, 1.5, 2.0, 3.0, 4.0, float(r["lam"][0]), 6.0):
            lam_g, f_g = fit(r["T"], ks, Ss, 3, fixed={0: g})
            prof.append({"lambda_gate": g, "lambda_idle": lam_g[1], "lambda_readout": lam_g[2], "delta_nll": f_g - r["nll"],
                         "delta_nll_over_chi2dof": (f_g - r["nll"]) / phi})
        s["profile_lambda_gate"] = prof
        # residuals
        rows = []
        for cd, zz in zip(cds, r["z"]):
            P = flip_prob(r["T"][cds.index(cd)], r["lam"])
            for i, (j, sup) in enumerate(cd.supports):
                kind = "mid" if j < cd.aff.n_mid else ("const" if len(sup) == 0 else ("copy" if len(sup) == 1 else "parity"))
                rows.append({"circuit": cd.label, "kind": kind, "qubit": cd.chain[int(cd.aff.qubit[j])], "layer": int(cd.aff.layer[j]),
                             "support": len(sup), "observed": cd.k[i] / cd.S, "fitted": float(P[i]), "z": float(zz[i])})
        zarr = np.array([x["z"] for x in rows])
        srt = sorted(rows, key=lambda x: -abs(x["z"]))
        s["residuals"] = {"abs_z_quantiles_50_90_99": np.percentile(np.abs(zarr), [50, 90, 99]).tolist(),
                          "chi2_share_top10": sum(x["z"] ** 2 for x in srt[:10]) / float((zarr ** 2).sum()),
                          "top": srt[:12],
                          "by_kind": {k: {"n": int(sum(1 for x in rows if x["kind"] == k)),
                                          "mean_z": float(np.mean([x["z"] for x in rows if x["kind"] == k])),
                                          "chi2_per_detector": float(np.mean([x["z"] ** 2 for x in rows if x["kind"] == k]))}
                                      for k in ("mid", "copy", "parity", "const") if any(x["kind"] == k for x in rows)}}
        D_all[tag] = s
        print(f"[fit {tag}] λ = " + ", ".join(f"{k} {v:.3f}" for k, v in s["lambda"].items())
              + f"; Pearson χ²/dof = {phi:.1f}; ratio {s['implied']['ratio_meas_over_gate']:.2f}; corr(gate, idle) = {s['bootstrap_corr_log_lambda'][0][1]:.2f}")
        if tag == "submit":
            cds_submit, nT_s, nidle_s = cds, nT, n_idle
    out["fit_diagnostics"] = D_all

    # finer class sets (submission calibration)
    med = {"t1": float(np.median([cal_s.t1[q] for q in chain])), "t2": float(np.median([cal_s.t2[q] for q in chain])),
           "t": float(np.median([cal_s.t_meas[q] for q in chain])) + t_extra}
    alt, alt_T = {}, {}
    cds_decay = [CircuitData(c, cal_s, t_extra, decay_cal=cal_s) for c in circs]
    cds_decay = [c for c in cds_decay if c.D]
    for name, cl in schemes(pos).items():
        cds = cds_decay if name == "plus_meas_decay" else cds_submit
        r = run_scheme(cds, cl, a.n_boot_alt, seed + 7, uniform=med)
        alt[name] = summarise(name, cl, r, nT_s, nidle_s, len(cl))
        alt_T[name] = r["T"]
        print(f"[alt] {name:28s} χ²/dof {alt[name]['chi2_per_dof']:5.1f}  " + "  ".join(f"{k} {v:.2f}" for k, v in alt[name]["lambda"].items())
              + (f"  ratio {alt[name]['implied']['ratio_meas_over_gate']:.2f}" if alt[name].get("implied") else ""))
    out["alternative_class_sets_submit"] = {"uniform_idle_params": med, **alt}

    # p = 0 circuits: final-parity detectors only, no mid-circuit measurement
    p0 = [CircuitData(c, cal_s, t_extra, which="all") for c in circs if c["spec"].p == 0]
    p0 = [c for c in p0 if c.D]
    r0 = run_scheme(p0, BASE, a.n_boot, seed + 11, fixed={1: 1.0})
    s0 = {"circuits": [c.label for c in p0], "n_detectors": r0["D"], "lambda_gate": r0["lam"][0], "lambda_readout": r0["lam"][2],
          "ci95_bootstrap": {"gate": ci(r0["boot"])[0], "readout": ci(r0["boot"])[2]}, "chi2_per_dof": r0["chi2"] / (r0["D"] - 2)}
    s0["ci95_inflated"] = {"gate": inflate(r0["lam"][0], *s0["ci95_bootstrap"]["gate"], s0["chi2_per_dof"])}
    for g in (1.0, float(D_all["submit"]["lambda"]["gate"]), float(D_all["collect"]["lambda"]["gate"])):
        s0[f"delta_nll_at_gate_{g:.2f}"] = fit(r0["T"], [c.k for c in p0], [c.S for c in p0], 3, fixed={0: g, 1: 1.0})[1] - r0["nll"]
    s0["per_circuit"] = [{"label": c.label, "detectors": c.D, "support_sizes": [len(sp) for _, sp in c.supports],
                          "observed_mean_flip": float((c.k / c.S).mean()), "model_mean_flip_lambda1": float(flip_prob(t, np.ones(3)).mean()),
                          "model_mean_flip_fit": float(flip_prob(t, r0["lam"]).mean())} for c, t in zip(p0, r0["T"])]
    out["p0_final_parity_fit_submit"] = s0
    print(f"[p=0] λ_gate = {s0['lambda_gate']:.2f} {np.round(s0['ci95_bootstrap']['gate'], 2).tolist()} over {r0['D']} final-parity detectors "
          f"(χ²/dof {s0['chi2_per_dof']:.1f}); ΔNLL at λ_gate=1: {s0['delta_nll_at_gate_1.00']:.0f}")

    # joint fits over all 18 circuits (p = 0: 'all' detectors; p > 0: headline detectors)
    pm = [c for c in cds_submit if c.spec.p > 0]         # n40_p0.00_T4's one constant bit is already among p0's detectors
    J = p0 + pm
    n_p0 = len(p0)
    joint = {}
    gp0 = lambda r: is_gate(r)  # noqa: E731
    for name, cl_of in {
        "J1_base": lambda i: BASE,
        "J2_gate_scale_by_p": lambda i: {"gate_p0": gp0 if i < n_p0 else (lambda r: False),
                                         "gate_pmeas": (lambda r: False) if i < n_p0 else gp0, "idle": k_idle, "readout": k_ro},
        "J3_idle_T2_plus_uniform_z_xy": lambda i: {"gate": is_gate, "idle": k_idle, "idle_uniform_z": lambda r: "uz" if k_idle(r) else False,
                                                   "idle_uniform_xy": lambda r: "uxy" if k_idle(r) else False, "readout": k_ro},
    }.items():
        TB = [cd.terms(cl_of(i), med) for i, cd in enumerate(J)]
        T = [t for t, _ in TB]
        names = list(cl_of(n_p0))
        ks, Ss = [c.k for c in J], [c.S for c in J]
        lam, f0 = fit(T, ks, Ss, len(names))
        chi, D, _ = pearson(T, ks, Ss, lam)
        bs = bootstrap(J, T, len(names), a.n_boot_alt, seed + 13)
        js = {"classes": names, "lambda": dict(zip(names, lam)), "lambda_ci95_bootstrap": dict(zip(names, ci(bs))), "nll": f0,
              "n_detectors": D, "chi2_per_dof": chi / (D - len(names))}
        if name == "J2_gate_scale_by_p":
            gate_sum = sum(b[1] for _, b in TB[n_p0:])           # calibrated gate marginal sum, p > 0 circuits
            idle_sum = sum(b[2] for _, b in TB[n_p0:])
            nT_pm = sum(c.spec.n * c.spec.T for c in pm)
            nL_pm = sum(c.spec.n * c.spec.n_meas_layers for c in pm)
            nid = sum(c.n_idle for c in pm)

            def attrib(l):
                gate_layer = l[0] * gate_sum / nT_pm
                excess = (l[1] - l[0]) * gate_sum / nL_pm             # per qubit per measurement layer
                meas = l[2] * idle_sum / nid + excess
                return gate_layer, meas, meas / gate_layer
            g_, m_, r_ = attrib(lam)
            rb = np.array([attrib(b) for b in bs])
            js["attribution_excess_to_measurement_layers"] = {
                "gate_layer": g_, "meas_layer": m_, "ratio_meas_over_gate": r_,
                "ci95_bootstrap": {"gate_layer": np.percentile(rb[:, 0], [2.5, 97.5]).tolist(),
                                   "meas_layer": np.percentile(rb[:, 1], [2.5, 97.5]).tolist(),
                                   "ratio_meas_over_gate": np.percentile(rb[:, 2], [2.5, 97.5]).tolist()},
                "calibrated_gate_layer": gate_sum / nT_pm, "calibrated_meas_layer_idle": idle_sum / nid,
                "sum_nT": nT_pm, "sum_nL": nL_pm}
        joint[name] = js
        if name == "J2_gate_scale_by_p":
            T_J2 = T
        print(f"[joint] {name:30s} χ²/dof {js['chi2_per_dof']:5.1f}  " + "  ".join(f"{k} {v:.2f}" for k, v in js["lambda"].items()))
    out["joint_fits_submit"] = joint
    at = joint["J2_gate_scale_by_p"]["attribution_excess_to_measurement_layers"]
    print(f"[joint] excess → measurement layers: gate layer {at['gate_layer']:.4f}, measurement layer {at['meas_layer']:.4f}, "
          f"ratio {at['ratio_meas_over_gate']:.2f} {np.round(at['ci95_bootstrap']['ratio_meas_over_gate'], 2).tolist()}")

    # closure: the same class sets fitted to data sampled from the model itself (one class scale for all gates)
    closure = []
    sch = schemes(pos)
    for ti, truth in enumerate(({"gate": float(D_all["submit"]["lambda"]["gate"]), "idle": float(D_all["submit"]["lambda"]["idle"]),
                                 "readout": float(D_all["submit"]["lambda"]["readout"])}, {"gate": 1.8, "idle": 1.0, "readout": 0.9})):
        ks = [synthetic_counts(c, truth, int(c.S), 1000 * (ti + 1) + i) for i, c in enumerate(cds_submit)]
        Ss = [c.S for c in cds_submit]
        row = {"truth": truth, "fits": {}}
        for name in ("base", "gate_1q_vs_cz", "gate_pauli_z_vs_xy", "gate_after_measurement", "idle_T2_plus_uniform_z_xy"):
            lam, _ = fit(alt_T[name], ks, Ss, len(sch[name]))
            chi, D, _ = pearson(alt_T[name], ks, Ss, lam)
            row["fits"][name] = {"lambda": dict(zip(sch[name], lam)), "chi2_per_dof": chi / (D - len(lam))}
        kJ = [synthetic_counts(c, truth, int(c.S), 1000 * (ti + 1) + 500 + i) for i, c in enumerate(J)]
        lam, _ = fit(T_J2, kJ, [c.S for c in J], 4)
        row["fits"]["J2_gate_scale_by_p"] = {"lambda": dict(zip(("gate_p0", "gate_pmeas", "idle", "readout"), lam))}
        closure.append(row)
        print(f"[closure] truth {truth}: base χ²/dof {row['fits']['base']['chi2_per_dof']:.2f}; "
              + "; ".join(f"{k} " + " ".join(f"{n} {v:.2f}" for n, v in f_["lambda"].items()) for k, f_ in row["fits"].items() if k != "base"))
    out["closure_model_sampled"] = closure

    # 5. uniformity
    uni = []
    agg = {}
    bias_rows = {}
    copy_err = {}
    for c in circs:
        spec, aff, phys = c["spec"], c["aff"], c["phys"]
        B, w = records_from_counts(c["counts"], spec.M)
        W = w.astype(float)
        S = W.sum()
        ri = aff.rand_idx
        k1 = W @ B[:, ri].astype(float)
        p1 = k1 / S
        qs = [phys[int(aff.qubit[i])] for i in ri]
        pm_s = np.array([0.5 + (cal_s.ro10[x] - cal_s.ro01[x]) / 2 for x in qs])
        pm_c = np.array([0.5 + (cal_c.ro10[x] - cal_c.ro01[x]) / 2 for x in qs])
        c_half = (k1 - S / 2) ** 2 / (S / 4)
        c_s = (k1 - S * pm_s) ** 2 / (S * pm_s * (1 - pm_s))
        c_c = (k1 - S * pm_c) ** 2 / (S * pm_c * (1 - pm_c))
        n = len(ri)
        row = {"label": c["label"], "positions": n, "mean_p1": float(p1.mean()), "mean_p1_se": math.sqrt(0.25 / S / n),
               "mean_p1_model_submit": float(pm_s.mean()), "mean_p1_model_collect": float(pm_c.mean()),
               "chi2_dof_vs_half": float(c_half.sum() / n), "p_vs_half": float(stats.chi2.sf(c_half.sum(), n)),
               "chi2_dof_vs_submit_model": float(c_s.sum() / n), "p_vs_submit_model": float(stats.chi2.sf(c_s.sum(), n)),
               "chi2_dof_vs_collect_model": float(c_c.sum() / n), "p_vs_collect_model": float(stats.chi2.sf(c_c.sum(), n))}
        if spec.p == 0:
            import stim
            sim = stim.TableauSimulator()
            sim.do(to_stim(spec, final=False))
            top = np.argsort(-c_s)[:4]
            tl = []
            for i in top:
                qi = int(aff.qubit[ri[i]])
                ent = all(sim.peek_observable_expectation(stim.PauliString("_" * qi + P + "_" * (spec.n - qi - 1))) == 0 for P in "XYZ")
                tl.append({"qubit": qs[i], "entangled": bool(ent), "p1": float(p1[i]), "model_submit": float(pm_s[i]),
                           "model_collect": float(pm_c[i]), "z_submit": float((k1[i] - S * pm_s[i]) / math.sqrt(S * pm_s[i] * (1 - pm_s[i])))})
            row["top_positions"] = tl
            row["chi2_share_top4"] = float(c_s[top].sum() / c_s.sum())
        uni.append(row)
        for i, x in enumerate(qs):
            if ri[i] >= aff.n_mid:
                g = agg.setdefault(x, [0.0, 0.0])
                g[0] += k1[i]
                g[1] += S
        if spec.p > 0:
            last = set(spec.measured(spec.T))
            for i, j in enumerate(ri):
                if j < aff.n_mid:
                    continue
                qi = int(aff.qubit[j])
                role = "spectator_of_last_meas_layer" if (last and qi not in last) else "no_meas_in_last_layer"
                x = qs[i]
                b = bias_rows.setdefault(role, [0, 0.0, 0.0, 0.0, 0.0])
                b[0] += 1
                b[1] += p1[i] - pm_s[i]
                b[2] += 0.25 / S
                b[3] += -(1 - math.exp(-cal_s.t_meas[x] / cal_s.t1[x])) / 2
                b[4] += -(1 - math.exp(-(cal_s.t_meas[x] + t_extra) / cal_s.t1[x])) / 2
            pv = predicted_values(aff, B)
            for kk, j in zip(bit_kinds(aff), aff.final_det_idx):
                v = pv[:, j]
                wr = B[:, j] != v
                x = phys[int(aff.qubit[j])]
                for val in (0, 1):
                    m = v == val
                    e = copy_err.setdefault(f"{['const', 'copy', 'parity'][int(kk)]}_ideal{val}", [0.0, 0.0, 0.0])
                    e[0] += W[m] @ wr[m]
                    e[1] += W[m].sum()
                    e[2] += W[m].sum() * (cal_s.ro10[x] if val == 0 else cal_s.ro01[x])
    per_q = []
    for x, (k, nn) in agg.items():
        pm = 0.5 + (cal_s.ro10[x] - cal_s.ro01[x]) / 2
        per_q.append({"qubit": x, "p1": k / nn, "trials": int(nn), "model_submit": pm,
                      "model_collect": 0.5 + (cal_c.ro10[x] - cal_c.ro01[x]) / 2, "z_submit": (k - nn * pm) / math.sqrt(nn * pm * (1 - pm))})
    per_q.sort(key=lambda r_: r_["z_submit"])
    zq = np.array([r_["z_submit"] for r_ in per_q])
    out["uniformity"] = {
        "per_circuit": uni,
        "final_random_bits_per_qubit_pooled": per_q,
        "per_qubit_z_summary": {"mean": float(zq.mean()), "sd": float(zq.std()), "frac_negative": float((zq < 0).mean()), "n": len(zq)},
        "final_random_bit_bias_p_gt_0": {k: {"bits": v[0], "mean_p1_minus_readout_model": v[1] / v[0], "se": math.sqrt(v[2]) / v[0],
                                             "amplitude_damping_t_meas": v[3] / v[0], "amplitude_damping_t_meas_plus_extra": v[4] / v[0]}
                                         for k, v in bias_rows.items()},
        "det_final_error_by_ideal_value_p_gt_0": {k: {"error": v[0] / v[1], "se": math.sqrt(v[0] / v[1] * (1 - v[0] / v[1]) / v[1]),
                                                      "trials": int(v[1]), "readout_only": v[2] / v[1]} for k, v in sorted(copy_err.items()) if v[1]}}
    q23 = next(r_ for r_ in per_q if r_["qubit"] == 23)
    out["uniformity"]["qubit23"] = q23
    print(f"[uniformity] qubit 23 pooled P(1) = {q23['p1']:.4f} (submit model {q23['model_submit']:.4f}, collect model {q23['model_collect']:.4f})")
    for k, v in out["uniformity"]["final_random_bit_bias_p_gt_0"].items():
        print(f"[uniformity] p > 0 final random bits, {k}: P(1) − readout model = {v['mean_p1_minus_readout_model']:+.4f} ± {v['se']:.4f} "
              f"(amplitude damping over t_meas {v['amplitude_damping_t_meas']:+.4f}, over t_meas + 1.5 µs {v['amplitude_damping_t_meas_plus_extra']:+.4f})")

    # age decay of the deterministic final bits: shot-bootstrap interval of the error per layer (the record has none)
    from clifford_mipt.analysis import bit_ages, decay_fit
    from clifford_mipt.replay import evaluate
    rng = np.random.default_rng([seed, 4902])
    per_p = {}
    for c in circs:
        spec, aff = c["spec"], c["aff"]
        if spec.p == 0 or not aff.det_final.any():
            continue
        B, w = records_from_counts(c["counts"], spec.M)
        E = evaluate(aff, B)["wrong"][:, aff.final_det_idx].astype(float)
        per_p.setdefault(spec.p, []).append((w, E, bit_ages(spec, aff)))
    age_ci = {}
    for p_, lst in per_p.items():
        ages = sorted({int(a_) for _, _, ag in lst for a_ in ag})

        def agg(ws):
            k = np.zeros(len(ages))
            n = np.zeros(len(ages))
            for wv, (_, E, ag) in zip(ws, lst):
                errs = wv @ E
                for a_, e in zip(ag, errs):
                    k[ages.index(int(a_))] += e
                    n[ages.index(int(a_))] += wv.sum()
            return decay_fit(ages, k, n)
        f0 = agg([w.astype(float) for w, _, _ in lst])
        bs = []
        for _ in range(a.n_boot):
            fb = agg([rng.multinomial(int(w.sum()), w / w.sum()).astype(float) for w, _, _ in lst])
            if fb:
                bs.append(fb["err_per_layer"])
        age_ci[f"{p_:.2f}"] = {"err_per_layer": f0["err_per_layer"], "A": f0["A"], "ci95_shot_bootstrap": np.percentile(bs, [2.5, 97.5]).tolist(),
                               "n_boot_ok": len(bs),
                               "model_err_per_layer_collect": R["age_decay"][f"{p_:.2f}"]["model_fit"]["err_per_layer"],
                               "model_err_per_layer_submit": m_s["age_decay"][f"{p_:.2f}"]["model_fit"]["err_per_layer"]}
        print(f"[age] p = {p_}: {f0['err_per_layer']:.4f} per layer {np.round(age_ci[f'{p_:.2f}']['ci95_shot_bootstrap'], 4).tolist()}")
    out["age_decay_ci"] = age_ci

    # calibration maps of the chain (submission snapshot; readout of both)
    out["chain_calibration_maps"] = {
        "qubits": [{"qubit": q, "pos": i, "readout_submit": cal_s.readout[q], "readout_collect": cal_c.readout[q], "sx": cal_s.sx[q],
                    "t1_us": cal_s.t1[q] * 1e6, "t2_us": cal_s.t2[q] * 1e6,
                    "idle_error_meas_layer": cal_s.idle_error(q, cal_s.t_meas[q] + t_extra)} for i, q in enumerate(chain)],
        "bonds": [{"a": chain[i], "b": chain[i + 1], "pos": i, "cz": cal_s.edge_error(chain[i], chain[i + 1])} for i in range(len(chain) - 1)]}

    # cost
    nl = [it["meta"]["n_meas_layers"] for it in rec["items"]]
    out["cost"] = {"quantum_seconds": rec["quantum_seconds"], "estimated_qpu_s": rec["estimated_qpu_s"],
                   "sum_cost_factor": sum(it["meta"]["cost_factor"] for it in rec["items"]), "circuits": len(rec["items"]),
                   "qpu_s_per_circuit": rec["quantum_seconds"] / len(rec["items"]),
                   "duration_estimate_qpu_s": 18 * 1.4 * 1.1, "sum_meas_layers": sum(nl),
                   "usage_consumed_s_at_submission": pen["usage_before"]["usage_consumed_seconds"],
                   "usage_consumed_s_at_collection": rec["usage_after"]["usage_consumed_seconds"],
                   "usage_remaining_s_at_collection": rec["usage_after"]["usage_remaining_seconds"],
                   "usage_limit_s": rec["usage_after"]["usage_limit_seconds"]}
    out["wall_s"] = round(time.perf_counter() - t_start, 1)
    p = d / f"reanalysis_{a.job}.json"
    p.write_text(json.dumps(jsonable(out), indent=1))
    print(f"[done] {p} ({out['wall_s']} s)")


if __name__ == "__main__":
    main()
