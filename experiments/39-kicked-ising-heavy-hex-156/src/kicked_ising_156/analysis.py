"""Device-side analysis: observables from counts vs referees and calibration-model predictions, Clifford checks,
two-point ZNE, an effective noise scale, and the comparison with experiment 38's 21-qubit patch."""
from __future__ import annotations

import math

import numpy as np

from .device import ChipGraph
from .observables import NAMES, from_counts, zne_linear


def _z(dev, se, ref, unc):
    s = math.hypot(se, unc or 0.0)
    return (dev - ref) / s if s > 0 else None


def analyse_records(records: list[dict], cg: ChipGraph, baseline: dict | None = None, verbose: bool = True) -> dict:
    """records: [{label, theta, k, scale, counts, exact, n_2q?}] (counts qubit-ordered over the n logical qubits)."""
    rows = {}
    for r in records:
        ex = r.get("exact") or {}
        zs = ex.get("zstab") or {}
        checks = zs.get("checks") or None
        o = from_counts(r["counts"], cg, checks)
        row = {"theta": r["theta"], "k": r["k"], "scale": r["scale"], "shots": o["shots"], "n_2q": r.get("n_2q"),
               "device": {n: o[n] for n in NAMES}, "se": {n: o[f"se_{n}"] for n in NAMES}, "per_obs": {}}
        pred = ex.get("prediction_calibration_model") or {}
        for n in NAMES:
            ref = (ex.get("observables") or {}).get(n) or {}
            d, se = o[n], o[f"se_{n}"]
            po = {"device": d, "se": se, "class": ref.get("class"), "referee": ref.get("value"),
                  "referee_uncertainty": ref.get("uncertainty"), "referee_source": ref.get("source"),
                  "prediction": pred.get(n)}
            if ref.get("value") is not None:
                po["abs_err"] = abs(d - ref["value"])
                po["z_vs_referee"] = _z(d, se, ref["value"], ref.get("uncertainty"))
                if ref.get("spd"):
                    po["abs_diff_spd"] = abs(d - ref["spd"]["value"])
                if ref.get("mps"):
                    po["abs_diff_mps"] = abs(d - ref["mps"]["value"])
                    if ref.get("spd"):
                        po["abs_mps_minus_spd"] = abs(ref["mps"]["value"] - ref["spd"]["value"])
            if pred.get(n) is not None:
                po["z_vs_prediction"] = _z(d, se, pred[n], 0.0)
            row["per_obs"][n] = po
        if checks:
            row["clifford_checks"] = {"n_checks": len(checks), "weights": [len(c["support"]) for c in checks],
                                      "device_mean": o["plaquette_mean"], "se": o["se_plaquette_mean"], "exact": 1.0,
                                      "device_per_check": o["plaquettes"], "prediction": pred.get("plaquette_mean")}
        if zs and zs.get("dimension") == 0:
            z = np.array(o["all_z"])
            row["uniform_control"] = {"note": "Z-stabiliser group is trivial: the exact Z-basis output is uniform, every "
                                              "⟨Z-string⟩ = 0; deviations measure readout/T1 bias",
                                      "mean_z": float(z.mean()), "max_abs_z": float(np.abs(z).max()),
                                      "n_sites_beyond_3se": int(np.sum(np.abs(z) > 3 / math.sqrt(o["shots"])))}
        if r["theta"] == 0.0:
            row["readout_control"] = {"p1_given_0_per_qubit": [(1 - v) / 2 for v in o["all_z"]]}
        row["all_z"] = o["all_z"]
        rows[r["label"]] = row
    # ---- ZNE (scale 1 and 3 of the same θ, k)
    zne = {}
    for lab, row in rows.items():
        if row["scale"] == 1:
            continue
        base = next((w for w in rows.values() if w["theta"] == row["theta"] and w["k"] == row["k"] and w["scale"] == 1), None)
        if base is None:
            continue
        e = {}
        for n in NAMES:
            v, s = zne_linear(base["device"][n], base["se"][n], row["device"][n], row["se"][n], 1, row["scale"])
            ref = base["per_obs"][n]
            e[n] = {"zne": v, "se": s, "raw": base["device"][n], "folded": row["device"][n], "referee": ref["referee"],
                    "class": ref["class"], "abs_err": abs(v - ref["referee"]) if ref["referee"] is not None else None,
                    "raw_abs_err": ref.get("abs_err")}
        zne[f"{row['theta']:.4f}_k{row['k']}"] = e
    # ---- effective noise scale vs the calibration model, from the exactly refereed unfolded points (M retention)
    lam = []
    for row in rows.values():
        p = row["per_obs"]["m"]
        if row["scale"] != 1 or p["class"] != "exact" or p["prediction"] is None or not p["referee"]:
            continue
        r_dev, r_mod = p["device"] / p["referee"], p["prediction"] / p["referee"]
        if 0 < r_dev < 1 and 0 < r_mod < 1:
            lam.append({"theta": row["theta"], "k": row["k"], "retention_device": r_dev, "retention_model": r_mod,
                        "noise_scale": math.log(r_dev) / math.log(r_mod)})
    cl = [row["clifford_checks"] for row in rows.values() if "clifford_checks" in row]
    for row in rows.values():
        c = row.get("clifford_checks")
        if c and c.get("prediction") and 0 < c["device_mean"] < 1 and 0 < c["prediction"] < 1:
            lam.append({"theta": row["theta"], "k": row["k"], "retention_device": c["device_mean"],
                        "retention_model": c["prediction"], "noise_scale": math.log(c["device_mean"]) / math.log(c["prediction"]),
                        "from": "Clifford Z-stabiliser checks"})
    classes = {}
    for row in rows.values():
        for n, p in row["per_obs"].items():
            classes.setdefault(p["class"] or "none", 0)
            classes[p["class"] or "none"] += 1
    out = {"per_circuit": rows, "zne": zne, "effective_noise_scale": lam,
           "effective_noise_scale_median": float(np.median([x["noise_scale"] for x in lam])) if lam else None,
           "referee_class_counts": classes, "clifford_checks": cl}
    if baseline:
        out["exp38_patch21_hardware"] = baseline.get("hardware")
    if verbose:
        _print(out, cg)
    return out


def _fmt(v, nd=3):
    return "   –  " if v is None else f"{v:+.{nd}f}"


def _print(out, cg):
    print(f"  {'label':34s} {'obs':6s} {'device':>14s} {'class':12s} {'referee':>8s} {'±unc':>6s} {'|Δ|':>6s} {'model':>7s}")
    for lab, row in out["per_circuit"].items():
        for n, p in row["per_obs"].items():
            unc = p.get("referee_uncertainty")
            print(f"  {lab:34s} {n:6s} {p['device']:+.4f}±{p['se']:.4f} {str(p['class']):12s} {_fmt(p['referee'])} "
                  f"{('  –  ' if unc is None else f'{unc:.3f}'):>6s} {('  –  ' if p.get('abs_err') is None else f'{p['abs_err']:.3f}'):>6s} "
                  f"{_fmt(p['prediction'])}")
        c = row.get("clifford_checks")
        if c:
            print(f"  {lab:34s} Clifford Z-stabiliser checks ({c['n_checks']}, weights {sorted(set(c['weights']))}): device "
                  f"{c['device_mean']:.3f} ± {c['se']:.3f} (exact 1, model {_fmt(c['prediction'])})")
        u = row.get("uniform_control")
        if u:
            print(f"  {lab:34s} uniform control: mean ⟨Z⟩ {u['mean_z']:+.4f}, max |⟨Z_q⟩| {u['max_abs_z']:.3f}, "
                  f"{u['n_sites_beyond_3se']} sites beyond 3 SE")
    for key, e in out["zne"].items():
        print(f"  ZNE {key}: " + ", ".join(f"{n} {v['zne']:+.3f}±{v['se']:.3f} (raw {v['raw']:+.3f}, ref {_fmt(v['referee'])} {v['class']})"
                                          for n, v in e.items()))
    if out["effective_noise_scale"]:
        print(f"  effective noise scale vs calibration model (median over {len(out['effective_noise_scale'])} exact points): "
              f"{out['effective_noise_scale_median']:.2f}")
    print(f"  referee classes over (circuit, observable): {out['referee_class_counts']}")
