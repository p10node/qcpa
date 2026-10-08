"""Offline analysis of the finished ibm_fez run of experiment 40 (no IBM access, nothing submitted or fetched).

Inputs (all on disk, in this folder):
  results/hardware/exp40-dynamic-ghz_ibm_fez_<JOB>.json   the qcore.hwjob record: qubit-ordered final counts, joint
                                                           (mid + fin) counts of the dynamic circuits, `metrics` = the
                                                           hardware script's analyse() at fetch time, `calibration`
  results/hardware/ibm_fez_calibration_<JOB>.json          per-qubit calibration of the 109-qubit path at analysis time.
                                                           The record keeps only medians, so this snapshot is extracted
                                                           once (--calib-from) from the experiment-39 record fetched in the
                                                           same minute with the same `last_update`; it is accepted only if
                                                           it reproduces every `stim_model` number of this record exactly.
  results/results.json                                     pre-registered fake_fez predictions (other windows), run.py
  results/hardware/exp40-dynamic-ghz_fake_fez_local.json   the fake:fez rehearsal through the harness (Aer MPS)
What it adds to the record's own metrics
  1. a re-analysis of the stored counts with the script's estimators (must equal `metrics`), plus bootstrap 95 % CIs on
     P_Z, ⟨X^⊗n⟩, mean ⟨ZZ⟩ and the witness (the record has SEs only);
  2. the exact Stim model (detector error model) on the run-time calibration of the same qubits: per-generator ⟨ZZ⟩,
     the loss decomposition readout / gate / idle / feed-forward, and the latency estimator applied to the model;
  3. the feed-forward latency t_ff = ln(⟨X⟩_C/⟨X⟩_B)/Σ 1/T2 with bootstrap CIs and its inverse-variance combination;
  4. the feed-forward contrast of B against C with a shot-bootstrap SE (blocks share shots);
  5. device vs model, vs the pre-registered fake_fez prediction and vs the fake:fez rehearsal (z everywhere);
  6. certified sizes, protocol orderings, per-generator outliers (bad couplers / qubits);
and re-draws results/fidelity_vs_n.png and results/feedforward_latency.png with the device points.

    uv run python scripts/analyse_hardware_record.py
    uv run python scripts/analyse_hardware_record.py --calib-from ../39-kicked-ising-heavy-hex-156/results/hardware/\
exp39-kicked-ising-156_ibm_fez_db3l144vf2bc73ctclkg.json        # (re)extract the calibration snapshot first
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from dynamic_entanglement.analysis import (ReadoutModel, counts_to_arrays, feedforward_latency_estimate,  # noqa: E402
                                           ff_contrast, split, strip_private, summarise_circuit_pair, x_row_stats)
from dynamic_entanglement.circuits import PROTOCOLS, SHORT, make_plan                  # noqa: E402
from dynamic_entanglement.noise import Calibration                                    # noqa: E402
from dynamic_entanglement.predict import MECHANISMS, model_expectations, stim_predict  # noqa: E402

JOB = "db3l194vf2bc73ctclpg"
HW = ROOT / "results" / "hardware"
KEYS = ("F_TG", "F_pop", "zz_mean", "p_z", "x_all")


# ----------------------------------------------------------------------------- calibration snapshot
def extract_calibration(src: Path, record: dict, out: Path) -> dict:
    """Per-qubit calibration of this record's path from another record of the same backend and calibration cycle."""
    E = json.loads(src.read_text())
    if E["backend"] != record["backend"] or E["calibration"]["last_update"] != record["calibration"]["last_update"]:
        raise SystemExit(f"{src.name}: other backend or calibration cycle "
                         f"({E['backend']} {E['calibration']['last_update']} vs {record['calibration']['last_update']})")
    g = next(it["meta"]["graph"] for it in E["items"] if "graph" in it["meta"])
    c, phys = g["calib"], [int(p) for p in g["phys"]]
    idx = {p: i for i, p in enumerate(phys)}
    cz = {}
    for k, v in c["cz"].items():
        a, b = (phys[int(x)] for x in k.split("-"))
        cz[(min(a, b), max(a, b))] = float(v)
    for d in g["dropped"]["couplers"]:                     # couplers that experiment dropped, with their errors
        a, b = d["edge"]
        cz.setdefault((min(a, b), max(a, b)), float(d["error"]))
    path = [int(q) for q in record["args"]["build_info"]["path"]]
    rows = record["metrics"]["per_circuit_pair"].values()
    t_reset = {round(r["calibration_on_qubits"]["t_reset_us"], 9) for r in rows}
    assert len(t_reset) == 1, t_reset
    snap = {"backend": record["backend"], "last_update": E["calibration"]["last_update"],
            "source": f"experiments/39-kicked-ising-heavy-hex-156/results/hardware/{src.name} (items[0].meta.graph.calib, "
                      f"fetched {E['timestamp']}); this record fetched {record['timestamp']}",
            "note": "target errors as reported by the backend: readout = measure error, p01_p10 = P(1|0), P(0|1); sx error; "
                    "T1, T2 in s; CZ error per coupler (min over directions); t_reset from this record "
                    "(calibration_on_qubits.t_reset_us, the backend-wide median)",
            "durations_s": {"sx": c["sx_duration"], "cz": c["cz_duration"], "measure": c["measure_duration"],
                            "reset": t_reset.pop() * 1e-6},
            "qubits": {str(q): {"readout": c["readout"][idx[q]], "p01_p10": c["readout_p01_p10"][idx[q]],
                                "sx": c["sx"][idx[q]], "t1": c["t1"][idx[q]], "t2": c["t2"][idx[q]]} for q in path},
            "couplers": {f"{min(a, b)}-{max(a, b)}": cz[(min(a, b), max(a, b))] for a, b in zip(path[:-1], path[1:])}}
    out.write_text(json.dumps(snap, indent=1))
    print(f"wrote {out.relative_to(ROOT)} ({len(snap['qubits'])} qubits, {len(snap['couplers'])} couplers)")
    return snap


def calibration(snap: dict, phys: list[int]) -> Calibration:
    q = snap["qubits"]
    get = lambda k: np.array([float(q[str(p)][k]) for p in phys])
    t1 = get("t1")
    t2 = np.minimum(get("t2"), 2 * t1)                     # as path.qubit_calibration
    e_cz = np.array([snap["couplers"][f"{min(a, b)}-{max(a, b)}"] for a, b in zip(phys[:-1], phys[1:])], dtype=float)
    d = snap["durations_s"]
    return Calibration(list(map(int, phys)), get("sx"), get("readout"), t1, t2, e_cz, d["sx"], d["cz"], d["measure"],
                       d["reset"])


# ----------------------------------------------------------------------------- helpers
def counts_of(it: dict) -> dict:
    return it.get("joint") or it["counts"]


def resample(counts: dict, rng) -> dict:
    keys = list(counts)
    w = np.array([counts[k] for k in keys])
    draw = rng.multinomial(int(w.sum()), w / w.sum())
    return {k: int(v) for k, v in zip(keys, draw) if v}


def x_boot(counts: dict, plan, B: int, rng) -> np.ndarray:
    U, c = counts_to_arrays(counts)
    mid, fin = split(U, plan.n_mid)
    par = x_row_stats(fin, mid, plan)[:, 0]
    W = rng.multinomial(int(c.sum()), c / c.sum(), size=B)
    return W @ par / c.sum()


def z_of(a, sa, b, sb):
    s = math.hypot(sa, sb)
    return (a - b) / s if s > 0 else None


def model_se(m: dict, k: str, shots: int) -> float:
    """Sampling SE of the record's Stim-model numbers (20 000 shots per circuit): bootstrap SE for F_pop, binomial for
    P_Z and ⟨X^⊗n⟩; ⟨ZZ⟩ means average n − 1 generators and their sampling SE (≲ 1e-3) is neglected."""
    if k == "F_pop":
        return m["F_pop_se"]
    if k == "p_z":
        return math.sqrt(max(m["p_z"] * (1 - m["p_z"]), 0) / shots)
    if k == "x_all":
        return math.sqrt(max(1 - m["x_all"] ** 2, 0) / shots)
    return 0.0


def maxdiff(a: dict, b: dict, keys) -> float:
    return max(abs(float(a[k]) - float(b[k])) for k in keys)


def order(vals: dict) -> str:
    return " > ".join(SHORT[p] for p in sorted(vals, key=lambda p: -vals[p]))


def resolved(vals: dict) -> str:
    """Ordering with '≈' between neighbours that differ by less than 2 combined SE."""
    ps = sorted(vals, key=lambda p: -vals[p][0])
    s = SHORT[ps[0]]
    for a, b in zip(ps[:-1], ps[1:]):
        gap = vals[a][0] - vals[b][0]
        s += (" > " if gap > 2 * math.hypot(vals[a][1], vals[b][1]) else " ≈ ") + SHORT[b]
    return s


# ----------------------------------------------------------------------------- analysis
def analyse(R: dict, snap: dict, prereg: dict, reh: dict | None, n_boot_ff: int = 400, check_model: bool = True) -> dict:
    seed, n_boot = R["args"]["seed"], R["args"]["n_boot"]
    t_ff = R["args"]["t_ff_us"] * 1e-6
    M = R["metrics"]
    rows = M["per_circuit_pair"]
    by = {(it["meta"]["n"], it["meta"]["protocol"], it["meta"]["basis"]): it for it in R["items"]
          if it["meta"]["kind"] == "ghz"}
    sizes = sorted({k[0] for k in by})
    out = {"record": f"results/hardware/exp40-dynamic-ghz_ibm_fez_{JOB}.json", "job_id": R["job_id"],
           "backend": R["backend"], "quantum_seconds": R["quantum_seconds"], "shots": R["shots"],
           "calibration_snapshot_last_update": snap["last_update"], "pairs": {}, "checks": {}}
    fids, cals, plans, exact = {}, {}, {}, {}
    worst_repro, worst_model = 0.0, 0.0
    for n in sizes:
        for proto in PROTOCOLS:
            lab = f"{proto}_n{n}"
            row, itz, itx = rows[lab], by[(n, proto, "Z")], by[(n, proto, "X")]
            plan = make_plan(n, proto, reuse=itz["meta"]["reuse"], ladder=itz["meta"]["ladder"])
            phys = row["physical_qubits"]
            assert phys == [int(q) for q in itz["meta"]["window"]], lab
            cal = calibration(snap, phys)
            cs, cr = cal.summary(), row["calibration_on_qubits"]
            assert all(abs(cs[k] - cr[k]) <= 1e-9 * max(1.0, abs(cr[k])) for k in cr), (lab, cs, cr)
            fid = summarise_circuit_pair(plan, counts_of(itz), counts_of(itx), ReadoutModel.symmetric(cal.e_ro),
                                         n_boot, seed)
            for v in ("raw", "mit"):                         # the offline re-analysis must equal the record
                worst_repro = max(worst_repro, maxdiff(fid[v], row["measured"][v], KEYS + ("F_pop_se", "F_TG_se")))
            if check_model:                                  # and the snapshot must reproduce the record's model
                p = stim_predict(plan, cal, R["args"]["stim_shots"], seed + n, t_ff, mitigate=True, n_boot=100)
                worst_model = max(worst_model, maxdiff(p["raw"], row["stim_model"]["raw"], KEYS),
                                  maxdiff(p["mit"], row["stim_model"]["mit"], KEYS))
            ex = {m: model_expectations(plan, cal, t_ff, **MECHANISMS[m]) for m in ("all", "readout_only", "gate_only",
                                                                                  "idle_only")}
            if proto == "dynamic":
                ex["tff0"] = model_expectations(plan, cal, 0.0)
            fids[lab], cals[lab], plans[lab], exact[lab] = fid, cal, plan, ex
    out["checks"] = {"reanalysis_max_abs_diff_vs_record_metrics": worst_repro,
                     "model_max_abs_diff_vs_record_stim_model": worst_model if check_model else None,
                     "calibration_summary_matches_record": True}

    # ---- per pair: device numbers with CIs, the model on the same qubits, pre-registration, rehearsal, residuals
    edges_bad = []
    for lab, fid in fids.items():
        row, ex, cal = rows[lab], exact[lab], cals[lab]
        raw, mit = strip_private(fid["raw"]), strip_private(fid["mit"])
        sm = row["stim_model"]
        n, proto = row["n"], row["protocol"]
        dev_zz, se_zz, mod_zz = np.array(raw["zz"]), np.array(raw["zz_se"]), np.array(ex["all"]["zz"])
        res = dev_zz - mod_zz
        zres = res / np.maximum(se_zz, 1e-9)
        phys = row["physical_qubits"]
        for i in np.argsort(zres)[:3]:
            if zres[i] < -5 and res[i] < -0.05:
                edges_bad.append({"pair": lab, "edge": [phys[i], phys[i + 1]], "zz_device": float(dev_zz[i]),
                                  "zz_model": float(mod_zz[i]), "z": float(zres[i]),
                                  "e_cz": float(cal.e_cz[i]), "e_ro": [float(cal.e_ro[i]), float(cal.e_ro[i + 1])],
                                  "t2_us": [float(cal.t2[i] * 1e6), float(cal.t2[i + 1] * 1e6)]})
        if proto == "unitary":
            classes = {"all": {"mean_residual": float(res.mean()), "median_residual": float(np.median(res)),
                               "se": float(np.sqrt(np.sum(se_zz ** 2)) / len(res)), "k": len(res)}}
        else:                                                # which generators carry a mid-circuit outcome in their sign
            fx = make_plan(n, "deferred", reuse=plans[lab].reuse).frame_x
            across = [i for i in range(n - 1) if set(fx[i]) ^ set(fx[i + 1])]
            within = [i for i in range(n - 1) if i not in across]
            classes = {nm: {"mean_residual": float(res[ix].mean()), "median_residual": float(np.median(res[ix])),
                            "se": float(np.sqrt(np.sum(se_zz[ix] ** 2)) / len(ix)), "k": len(ix),
                            "device_mean": float(dev_zz[ix].mean()), "model_mean": float(mod_zz[ix].mean()),
                            "frac_below_model_by_0.05": float(np.mean(res[ix] < -0.05))}
                       for nm, ix in (("within_pair", within), ("across_fusion", across))}
            worst = sorted(across, key=lambda i: res[i])[:5]       # boundary i+1 is the measured (fusion) qubit
            classes["across_fusion"]["worst"] = [{"measured_qubit": phys[i + 1], "edge": [phys[i], phys[i + 1]],
                                                  "residual": float(res[i]), "z": float(zres[i]),
                                                  "e_ro_measured": float(cal.e_ro[i + 1])} for i in worst]
        pr = prereg.get(lab, {}).get("all", {}).get("raw")
        rh = reh["metrics"]["per_circuit_pair"].get(lab) if reh else None
        loss_model = {m: 1 - ex[m]["F_TG"] for m in ("all", "readout_only", "gate_only", "idle_only")}
        o = {"n": n, "protocol": proto, "physical_qubits": phys, "device_raw": raw, "device_mit": mit,
             "model_run_time": {"raw": {k: sm["raw"][k] for k in KEYS + ("F_pop_se",)},
                                "mit": {k: sm["mit"][k] for k in KEYS + ("F_pop_se",)},
                                "exact": {k: ex["all"][k] for k in ("zz_mean", "x_all", "F_TG")},
                                "tff0_raw": row.get("stim_model_tff0")},
             "z_vs_model": {k: z_of(raw[k], raw[f"{k}_se"], sm["raw"][k], model_se(sm["raw"], k, R["args"]["stim_shots"]))
                            for k in ("F_pop", "p_z", "x_all", "zz_mean")},
             "z_vs_model_mit_F_pop": z_of(mit["F_pop"], mit["F_pop_se"], sm["mit"]["F_pop"], sm["mit"]["F_pop_se"]),
             "per_generator_residual": {"mean": float(res.mean()), "min": float(res.min()),
                                        "min_edge": [phys[int(np.argmin(res))], phys[int(np.argmin(res)) + 1]],
                                        "n_below_3se": int((zres < -3).sum()), "n_generators": len(res),
                                        "classes": classes},
             "loss_F_TG": {"device_total": 1 - raw["F_TG"], "device_total_se": raw["F_TG_se"],
                           "device_readout_tensor_model": mit["F_TG"] - raw["F_TG"],
                           "device_after_readout_mitigation": 1 - mit["F_TG"],
                           "model_total": loss_model["all"], "model_readout": loss_model["readout_only"],
                           "model_gate": loss_model["gate_only"], "model_idle": loss_model["idle_only"],
                           "model_after_readout_mitigation": 1 - sm["mit"]["F_TG"],
                           "excess_over_model": ex["all"]["F_TG"] - raw["F_TG"],
                           "excess_over_model_after_mitigation": sm["mit"]["F_TG"] - mit["F_TG"]},
             "calibration_on_qubits": row["calibration_on_qubits"],
             "worst_qubits": {"readout": [phys[int(np.argmax(cal.e_ro))], float(cal.e_ro.max())],
                              "t2_us": [phys[int(np.argmin(cal.t2))], float(cal.t2.min() * 1e6)],
                              "cz": ([phys[int(np.argmax(cal.e_cz))], phys[int(np.argmax(cal.e_cz)) + 1]],
                                     float(cal.e_cz.max())) if len(cal.e_cz) else None},
             "duration_us": {"harness": row["duration_us_harness"], "model": row["duration_us_model"]}}
        if pr:
            o["prereg_fake_fez"] = {k: pr[k] for k in KEYS + ("F_pop_se",)}
            o["z_vs_prereg_F_pop"] = z_of(raw["F_pop"], raw["F_pop_se"], pr["F_pop"], pr["F_pop_se"])
        if rh:
            r = rh["measured"]["raw"]
            o["rehearsal_fake_fez"] = {k: r[k] for k in KEYS + ("F_pop_se", "x_all_se")} | {"shots": rh["shots"][0]}
            o["z_vs_rehearsal"] = {"F_pop": z_of(raw["F_pop"], raw["F_pop_se"], r["F_pop"], r["F_pop_se"]),
                                   "x_all": z_of(raw["x_all"], raw["x_all_se"], r["x_all"], r["x_all_se"])}
        if "control_no_frame" in row:
            o["control_no_frame"] = row["control_no_frame"]
        out["pairs"][lab] = o
    out["per_generator_outliers"] = edges_bad

    # ---- comparisons between protocols, latency, feed-forward contrast
    comps, lat = {}, {}
    rng_master = np.random.default_rng(seed + 4242)
    for n in sizes:
        L = {p: f"{p}_n{n}" for p in PROTOCOLS}
        d = {p: out["pairs"][L[p]]["device_raw"] for p in PROTOCOLS}
        dm = {p: out["pairs"][L[p]]["device_mit"] for p in PROTOCOLS}
        c = {"order_device": {k: order({p: d[p][k] for p in PROTOCOLS}) for k in KEYS},
             "order_device_resolved_2se": {k: resolved({p: (d[p][k], d[p][f"{k}_se"]) for p in PROTOCOLS}) for k in KEYS},
             "order_model": {k: order({p: rows[L[p]]["stim_model"]["raw"][k] for p in PROTOCOLS}) for k in KEYS}}
        for a, b, nm in (("dynamic", "deferred", "B-C"), ("deferred", "unitary", "C-A"), ("dynamic", "unitary", "B-A")):
            c[nm] = {}
            for k in KEYS:
                se_a, se_b = d[a][f"{k}_se"], d[b][f"{k}_se"]
                ma, mb = rows[L[a]]["stim_model"]["raw"][k], rows[L[b]]["stim_model"]["raw"][k]
                c[nm][k] = {"device": d[a][k] - d[b][k], "se": math.hypot(se_a, se_b),
                            "z": z_of(d[a][k], se_a, d[b][k], se_b), "model": ma - mb}
            c[nm]["F_TG_mit"] = {"device": dm[a]["F_TG"] - dm[b]["F_TG"], "se": math.hypot(dm[a]["F_TG_se"], dm[b]["F_TG_se"])}
            c[nm]["F_TG_exact_model"] = exact[L[a]]["all"]["F_TG"] - exact[L[b]]["all"]["F_TG"]
        # B − C at zero latency in the model (B's conditional gates only)
        c["B-C"]["F_pop"]["model_tff0"] = rows[L["dynamic"]]["stim_model_tff0"]["F_pop"] - rows[L["deferred"]]["stim_model"]["raw"]["F_pop"]
        # latency: t_ff = ln(<X>_C/<X>_B)/Σ 1/T2 (record), bootstrap CI, and the same estimator on the exact model
        xb, xc = d["dynamic"], d["deferred"]
        rate = float(np.sum(1.0 / cals[L["dynamic"]].t2))
        est = feedforward_latency_estimate(xb["x_all"], xb["x_all_se"], xc["x_all"], xc["x_all_se"], cals[L["dynamic"]].t2)
        rec_est = M["comparisons"][str(n)].get("t_ff_estimate")
        mod1 = math.log(exact[L["deferred"]]["all"]["x_all"] / exact[L["dynamic"]]["all"]["x_all"]) / rate * 1e6
        mod0 = math.log(exact[L["deferred"]]["all"]["x_all"] / exact[L["dynamic"]]["tff0"]["x_all"]) / rate * 1e6
        t = {"record": rec_est, "sum_inv_t2_per_us": rate * 1e-6, "model_estimator_at_tff_1us": mod1,
             "model_estimator_at_tff_0": mod0}
        if est:
            r1, r2 = np.random.default_rng(rng_master.integers(2**32)), np.random.default_rng(rng_master.integers(2**32))
            bB = x_boot(counts_of(by[(n, "dynamic", "X")]), plans[L["dynamic"]], 2000, r1)
            bC = x_boot(counts_of(by[(n, "deferred", "X")]), plans[L["deferred"]], 2000, r2)
            ok = (bB > 0) & (bC > 0)
            tb = np.log(bC[ok] / bB[ok]) / rate * 1e6
            t.update({"t_ff_us": est["t_ff_us"], "se_us": est["t_ff_se_us"], "boot_se_us": float(np.std(tb, ddof=1)),
                      "ci95_boot_us": [float(np.percentile(tb, 2.5)), float(np.percentile(tb, 97.5))],
                      "corrected_for_model_offset_us": est["t_ff_us"] - mod0, "_boot": tb})
        # the same latency read from the populations: B − C in mean <ZZ> against the exact model at t_ff = 0 and 1 µs
        # (idle T1 decay during the feed-forward wait flips Z; conditional-gate errors and misfires are included)
        zb1, zb0 = exact[L["dynamic"]]["all"]["zz_mean"], exact[L["dynamic"]]["tff0"]["zz_mean"]
        zc = exact[L["deferred"]]["all"]["zz_mean"]
        dz, dz_se = xb["zz_mean"] - xc["zz_mean"], math.hypot(xb["zz_mean_se"], xc["zz_mean_se"])
        slope = (zb1 - zc) - (zb0 - zc)
        t["from_zz"] = {"device_dzz": dz, "device_dzz_se": dz_se, "model_dzz_tff0": zb0 - zc, "model_dzz_tff1us": zb1 - zc,
                        "t_ff_us": (dz - (zb0 - zc)) / slope, "se_us": dz_se / abs(slope)}
        lat[str(n)] = t
        # feed-forward contrast: B against C, shot bootstrap of the Z circuits (blocks share shots)
        fc = {}
        for p in ("dynamic", "deferred"):
            f = rows[L[p]]["ff_contrast"]
            cz_ = counts_of(by[(n, p, "Z")])
            dyn = make_plan(n, "dynamic", reuse=by[(n, p, "Z")]["meta"]["reuse"])
            rb = np.random.default_rng(rng_master.integers(2**32))
            reps = [ff_contrast(resample(cz_, rb), dyn, deferred=p == "deferred")["contrast"] for _ in range(n_boot_ff)]
            fc[SHORT[p]] = {"contrast": f["contrast"], "se_record": f["contrast_se"], "se_boot": float(np.std(reps, ddof=1))}
        diff = fc["B"]["contrast"] - fc["C"]["contrast"]
        se = math.hypot(fc["B"]["se_boot"], fc["C"]["se_boot"])
        fc["B-C"] = {"diff": diff, "se_boot": se, "z": diff / se, "misfire_rate_if_positive": max(diff, 0) / 2}
        c["ff_contrast"] = fc
        c["mid_bits"] = {SHORT[p]: rows[L[p]]["mid_bits"] for p in ("dynamic", "deferred")}
        comps[str(n)] = c
    good = {n: t for n, t in lat.items() if "t_ff_us" in t}
    if good:
        w = np.array([1 / t["se_us"] ** 2 for t in good.values()])
        v = np.array([t["t_ff_us"] for t in good.values()])
        comb = float(w @ v / w.sum())
        se = float(1 / math.sqrt(w.sum()))
        k = min(len(t["_boot"]) for t in good.values())
        tb = sum(wi * t["_boot"][:k] for wi, t in zip(w, good.values())) / w.sum()
        off = float(w @ np.array([t["model_estimator_at_tff_0"] for t in good.values()]) / w.sum())
        lat["combined"] = {"sizes": [int(n) for n in good], "t_ff_us": comb, "se_us": se,
                           "ci95_us": [comb - 1.96 * se, comb + 1.96 * se],
                           "ci95_boot_us": [float(np.percentile(tb, 2.5)), float(np.percentile(tb, 97.5))],
                           "model_offset_at_tff_0_us": off, "corrected_us": comb - off,
                           "z_vs_assumed_1us": (comb - 1.0) / se, "z_vs_0": comb / se}
    def ivw(ns):                                             # inverse-variance mean of the population latencies
        v = [lat[n]["from_zz"] for n in ns if n in lat]
        w = np.array([1 / x["se_us"] ** 2 for x in v])
        return {"sizes": [int(n) for n in ns if n in lat], "t_ff_us": float(w @ np.array([x["t_ff_us"] for x in v]) / w.sum()),
                "se_us": float(1 / math.sqrt(w.sum()))}
    small, large = [n for n in lat if n.isdigit() and int(n) <= 32], [n for n in lat if n.isdigit() and int(n) >= 64]
    if small and large:
        a, b = ivw(small), ivw(large)
        lat["from_zz_combined"] = {"n_le_32": a, "n_ge_64": b, "difference_us": b["t_ff_us"] - a["t_ff_us"],
                                   "difference_se_us": math.hypot(a["se_us"], b["se_us"])}
    for t in lat.values():
        t.pop("_boot", None)
    out["comparisons"] = comps
    out["latency"] = lat

    # ---- certification
    cert = {}
    for proto in PROTOCOLS:
        for v in ("raw", "mit"):
            ok = [n for n in sizes if out["pairs"][f"{proto}_n{n}"][f"device_{v}"]["gme_certified_2se"]]
            ok_ci = [n for n in sizes if out["pairs"][f"{proto}_n{n}"][f"device_{v}"]["F_pop_ci95"][0] > 0.5]
            cert[f"{proto}_{v}"] = {"certified_2se": ok, "largest_n": max(ok) if ok else None,
                                    "certified_ci95_lower": ok_ci}
        m_ok = [n for n in sizes if rows[f"{proto}_n{n}"]["stim_model"]["raw"]["F_pop"]
                - 2 * rows[f"{proto}_n{n}"]["stim_model"]["raw"]["F_pop_se"] > 0.5]
        cert[f"{proto}_model_raw"] = {"certified_2se": m_ok}
        p_ok = [n for n in sizes if prereg.get(f"{proto}_n{n}", {}).get("all", {}).get("raw", {}).get("gme_certified_2se")]
        cert[f"{proto}_prereg_fake_fez_raw"] = {"certified_2se": p_ok}
    out["certification"] = cert
    return out


# ----------------------------------------------------------------------------- outputs
def write_csv(path: Path, A: dict):
    rows = []
    for lab, o in A["pairs"].items():
        d, m, mo = o["device_raw"], o["device_mit"], o["model_run_time"]
        r = {"label": lab, "n": o["n"], "protocol": o["protocol"]}
        for k in ("F_TG", "F_pop", "p_z", "x_all", "zz_mean"):
            r[f"dev_{k}"] = round(d[k], 5)
            r[f"dev_{k}_se"] = round(d[f"{k}_se"], 5)
            r[f"dev_{k}_ci95"] = [round(x, 5) for x in d[f"{k}_ci95"]]
            r[f"model_{k}"] = round(mo["raw"][k], 5)
        r["dev_witness"] = round(d["witness"], 5)
        r["dev_witness_ci95"] = [round(x, 5) for x in d["witness_ci95"]]
        r["dev_mit_F_pop"] = round(m["F_pop"], 5)
        r["dev_mit_F_pop_se"] = round(m["F_pop_se"], 5)
        r["model_mit_F_pop"] = round(mo["mit"]["F_pop"], 5)
        r["z_F_pop_vs_model"] = round(o["z_vs_model"]["F_pop"], 2)
        r["gme_raw"] = d["gme_certified_2se"]
        r["gme_mit"] = m["gme_certified_2se"]
        if "prereg_fake_fez" in o:
            r["prereg_F_pop"] = round(o["prereg_fake_fez"]["F_pop"], 5)
        if "rehearsal_fake_fez" in o:
            r["rehearsal_F_pop"] = round(o["rehearsal_fake_fez"]["F_pop"], 5)
            r["rehearsal_F_pop_se"] = round(o["rehearsal_fake_fez"]["F_pop_se"], 5)
            r["z_F_pop_vs_rehearsal"] = round(o["z_vs_rehearsal"]["F_pop"], 2)
        for k, v in o["loss_F_TG"].items():
            r[f"loss_{k}"] = round(v, 5)
        rows.append(r)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def device_for_figures(A: dict) -> dict:
    dev = {}
    for lab, o in A["pairs"].items():
        d, mo = o["device_raw"], o["model_run_time"]
        dev[lab] = {"n": o["n"], "protocol": o["protocol"], **{k: d[k] for k in KEYS},
                    **{f"{k}_se": d[f"{k}_se"] for k in KEYS},
                    "model_F_pop": mo["raw"]["F_pop"], "model_zz_mean": mo["exact"]["zz_mean"],
                    "model_x_all": mo["exact"]["x_all"]}
    dev["_latency"] = A["latency"]
    dev["_label"] = f"ibm_fez {A['job_id']}"
    return dev


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--record", default=str(HW / f"exp40-dynamic-ghz_ibm_fez_{JOB}.json"))
    ap.add_argument("--calib", default=str(HW / f"ibm_fez_calibration_{JOB}.json"))
    ap.add_argument("--calib-from", default=None, help="record of another experiment (same backend, same last_update) "
                                                       "to extract the per-qubit calibration snapshot from")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--no-model-check", action="store_true", help="skip re-sampling the Stim model (≈ 1 min)")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    R = json.loads(Path(args.record).read_text())
    cal_path = Path(args.calib)
    snap = (extract_calibration(Path(args.calib_from), R, cal_path) if args.calib_from
            else json.loads(cal_path.read_text()))
    if snap["last_update"] != R["calibration"]["last_update"]:
        raise SystemExit("calibration snapshot is from another calibration cycle")
    res = json.loads((ROOT / "results" / "results.json").read_text())
    prereg = res["metrics"]["predictions"]
    rp = HW / "exp40-dynamic-ghz_fake_fez_local.json"
    reh = json.loads(rp.read_text()) if rp.exists() else None
    A = analyse(R, snap, prereg, reh, check_model=not args.no_model_check)
    A["usage"] = {"before": {k: R["usage_before"][k] for k in ("usage_consumed_seconds", "usage_remaining_seconds",
                                                                "usage_limit_seconds", "usage_period")},
                  "after": {k: R["usage_after"][k] for k in ("usage_consumed_seconds", "usage_remaining_seconds",
                                                              "usage_limit_seconds", "usage_period")}}
    A["calibration_record"] = R["calibration"]
    A["path"] = {"path": R["args"]["build_info"]["path"], "len": R["args"]["build_info"]["path_len"],
                 "pinned": R["args"]["build_info"]["pinned"], "dropped_qubits": R["args"]["build_info"]["dropped_qubits"],
                 "dropped_edges": R["args"]["build_info"]["dropped_edges"],
                 "windows": {n: w["qubits"] for n, w in R["args"]["build_info"]["windows"].items()}}
    pend = HW / f"exp40-dynamic-ghz_pending_{JOB}.json"
    if pend.exists():
        P = json.loads(pend.read_text())
        A["path"]["same_as_submission"] = (P["args"]["build_info"]["path"] == R["args"]["build_info"]["path"]
                                           and P["args"]["build_info"]["windows"] == R["args"]["build_info"]["windows"])
        A["path"]["submitted"] = P["timestamp"]
        A["path"]["submission_calibration"] = P["calibration"]
    A["wall_s"] = round(time.perf_counter() - t0, 1)
    out = Path(args.out)
    (out / "hardware_analysis.json").write_text(json.dumps(A, indent=1, default=float))
    write_csv(out / "hardware_vs_model.csv", A)
    if not args.no_figures:
        import run
        m = res["metrics"]
        run.figures(out, prereg, m["extrapolation"], m["rehearsal_vs_model"], m["ablations"], device=device_for_figures(A))
    # ---- printout
    print(f"[exp40 offline] {A['job_id']} on {A['backend']}: re-analysis max |Δ| vs record {A['checks']['reanalysis_max_abs_diff_vs_record_metrics']:.2e}, "
          f"model max |Δ| {A['checks']['model_max_abs_diff_vs_record_stim_model']}")
    for lab, o in A["pairs"].items():
        d = o["device_raw"]
        print(f"  {lab:14s} F_TG {d['F_TG']:7.3f} {d['F_TG_ci95']}  F_pop {d['F_pop']:6.3f} ± {d['F_pop_se']:.3f}  "
              f"P_Z {d['p_z']:.3f}  X {d['x_all']:6.3f} ± {d['x_all_se']:.3f}  model F_pop {o['model_run_time']['raw']['F_pop']:6.3f} "
              f"z {o['z_vs_model']['F_pop']:+.1f}  excess loss {o['loss_F_TG']['excess_over_model']:+.3f}")
    print("  latency:", json.dumps(A["latency"].get("combined"), default=float))
    for n, c in A["comparisons"].items():
        print(f"  n={n}: order F_pop dev {c['order_device']['F_pop']} / model {c['order_model']['F_pop']}; "
              f"zz dev {c['order_device']['zz_mean']} / model {c['order_model']['zz_mean']}; ff contrast B−C "
              f"{c['ff_contrast']['B-C']['diff']:+.4f} ± {c['ff_contrast']['B-C']['se_boot']:.4f}")
    for n, t in A["latency"].items():
        if "from_zz" in t:
            f = t["from_zz"]
            print(f"  n={n}: latency from <ZZ> {f['t_ff_us']:+.2f} ± {f['se_us']:.2f} µs"
                  + (f"; from <X> {t['t_ff_us']:+.2f} ± {t['se_us']:.2f} µs" if "t_ff_us" in t else ""))
    for lab, o in A["pairs"].items():
        cl = o["per_generator_residual"]["classes"]
        print(f"  {lab:14s} residual vs exact model: " + ", ".join(f"{k} {v['mean_residual']:+.4f} ± {v['se']:.4f} (k={v['k']})"
                                                                    for k, v in cl.items()))
    print(f"  outliers: {[(e['pair'], e['edge'], round(e['z'], 1)) for e in A['per_generator_outliers']]}")
    print(f"  wrote {out / 'hardware_analysis.json'} and hardware_vs_model.csv ({A['wall_s']} s)")
    return A


if __name__ == "__main__":
    main()
