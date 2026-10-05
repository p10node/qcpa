"""Linear cross-entropy benchmarking (XEB) of an IBM Heron device on a 20-qubit chain, with experiment 36's circuits.

Circuits: experiment 36's Haar-SU(2) + CZ brickwork on the open 1-D chain (`rcs_xeb.circuits.make_spec("1d", n, d, s)`,
identical to the circuits of results/results.json for the same n, d, seed), n = 20, d ∈ {2, 4, 6, 8, 12, 16} cycles,
circuit seeds {0, 1}: 12 circuits in ONE SamplerV2 job (qcore.hwjob), all on the same physical qubits
(meta["layout_group"] = "chain20"). A path is a sub-graph of heavy-hex, so the embedding is SWAP-free; the harness
refuses to run otherwise. 4 000 shots per circuit ≈ 17 QPU s.

Analysis (classical; exact 2^20 probabilities from the qcore `aer` statevector):
* linear XEB of the device samples ± SE (`rcs_xeb.xeb.xeb_from_indices`, the estimator of experiment 36);
* controls: expected XEB of the ideal sampler (2^n Σp² − 1) and of the uniform sampler (0), both also sampled at the
  device's shot count;
* headline = device XEB / ideal XEB per depth. The 20-qubit chain is far from Porter–Thomas at d ≤ 8 (ideal XEB 3–45,
  README §5.5), so the raw XEB is not a fidelity; the ratio is (global-depolarising reading, README §5.6);
* fit ratio(d) = A·f^d: f = fidelity per cycle, 1 − f = error per cycle (one CZ layer + one SU(2) layer), and the
  implied error per CZ 1 − f^(1/9.5) (all 1q, idle and crosstalk error lumped onto the 9.5 CZ per layer);
* spoofers on the same circuits at zero quantum cost: product of exact single-qubit marginals (the cheapest one) and
  patch (two exact halves, cut bond deleted); the depth at which the device's XEB falls below each;
* a digital-error prediction from the backend's calibration (CZ / sx / readout errors on the chosen qubits);
* experiment 36's n = 20 chain numbers from results/results.json (§5.5, §5.7, §5.8): a check that the circuits are the
  same, its stronger spoofers on these very circuits (patch + top-1-of-10 post-selection, MPS χ = 16 / 64), the 3-seed
  spoofer table with its model noise thresholds, and the exact noisy XEB curve vs p1 (Pauli
  trajectories, d = 4 and 12, seed 0), which turns the device's XEB into an effective p1 of that noise model.

    uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --backend fake:fez     # dry run
    uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --submit --no-wait     # real device
    uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --job JOB_ID           # analyse later
A local noisy rehearsal (`--backend fake:fez --submit`) runs Aer trajectories at 20 qubits, ≈ 0.035 s per shot per
cycle on an idle laptop: `--depths 2 4 6 8 --shots 500` (≈ 12 min; 19 min under load) or `--shots 200` (all depths,
≈ 13 min). `--job` must be given the same --n/--depths/--circuit-seeds as the submission (the record lists the labels).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from qcore import get_backend
from qcore.hwjob import Item, run_cli
from rcs_xeb import xeb as X
from rcs_xeb.circuits import make_spec
from rcs_xeb.spoofers import patch_probs, probs_of, product_of_marginals

ROOT = Path(__file__).resolve().parents[1]
NAME = "exp36-rcs-xeb"
DEPTHS = [2, 4, 6, 8, 12, 16]
SIM_S_PER_SHOT_CYCLE = 0.035      # local noisy Aer, n = 20, fake:fez, idle M1 Pro (slower under load); warning only
_P: dict[str, np.ndarray] = {}     # label -> ideal probabilities (big-endian), filled by build()
_M: dict[str, np.ndarray] = {}     # label -> exact single-qubit marginals P(x_q = 1)


def extra(ap):
    ap.add_argument("--n", type=int, default=20, help="chain length (exact analysis by statevector: n <= 24)")
    ap.add_argument("--depths", type=int, nargs="+", default=DEPTHS, help="cycles (fake rehearsal: e.g. 2 4 6 8)")
    ap.add_argument("--circuit-seeds", type=int, nargs="+", default=[0, 1])


# ----------------------------------------------------------------------------- circuits + exact references
def build(args) -> list[Item]:
    if not 4 <= args.n <= 24:
        raise SystemExit("--n must be in 4..24 (the analysis needs the exact 2^n output distribution)")
    depths = sorted(set(args.depths))
    if args.hw_fake and args.submit:
        t = SIM_S_PER_SHOT_CYCLE * 2 ** (args.n - 20) * sum(d + 1 for d in depths) * len(args.circuit_seeds) * args.shots
        print(f"[{NAME}] local noisy Aer simulation: roughly {t / 60:.0f} min "
              f"(≈ {SIM_S_PER_SHOT_CYCLE} s per shot per cycle at n = 20); --depths 2 4 6 8 --shots 500 ≈ 12 min")
    sv = get_backend("aer", seed=args.seed)
    items = []
    for d in depths:
        for s in args.circuit_seeds:
            spec = make_spec("1d", args.n, d, s)
            c = spec.circuit()
            label = f"chain{args.n}_d{d:02d}_s{s}"
            p = probs_of(sv, c)
            m, q = product_of_marginals(p, args.n)
            qA, qB = patch_probs(sv, spec)
            _P[label], _M[label] = p, m
            n1, n2 = spec.gate_counts()
            items.append(Item(label, c,
                              meta={"layout_group": f"chain{args.n}", "topology": "1d", "n": args.n, "depth": d,
                                    "seed": s, "n_1q": n1, "n_cz": n2},
                              exact={"xeb_ideal": X.ideal_xeb(p), "xeb_uniform": 0.0,
                                     "xeb_product_marginals": X.xeb_exact(p, q),
                                     "xeb_patch": X.xeb_exact(p, np.kron(qA, qB))}))
    return items


# ----------------------------------------------------------------------------- analysis helpers
def device_xeb(p: np.ndarray, counts: dict) -> tuple[float, float]:
    """Linear XEB ± SE of qubit-ordered counts (s[q] = qubit q = big-endian index bit n-1-q, so index = int(s, 2))."""
    keys = list(counts)
    idx = np.repeat(np.array([int(k, 2) for k in keys], dtype=np.int64), [counts[k] for k in keys])
    return X.xeb_from_indices(p, idx)


def fit_exp(d, r, se) -> dict | None:
    """Weighted least squares of ln r = ln A + d ln f (σ_ln = se / r) on the points with r > 2 se; the covariance is
    inflated by the reduced χ² when that exceeds 1."""
    d, r, se = (np.asarray(v, dtype=float) for v in (d, r, se))
    ok = (r > 0) & (r > 2 * se)
    if ok.sum() < 3 or len(set(d[ok])) < 2:
        return None
    x, y, w = d[ok], np.log(r[ok]), (r[ok] / se[ok]) ** 2
    A_ = np.stack([np.ones_like(x), x], axis=1)
    M = A_.T @ (w[:, None] * A_)
    beta = np.linalg.solve(M, A_.T @ (w * y))
    dof = len(x) - 2
    chi2 = float(np.sum(w * (y - A_ @ beta) ** 2))
    cov = np.linalg.inv(M) * (max(1.0, chi2 / dof) if dof > 0 else 1.0)
    A, f = math.exp(beta[0]), math.exp(beta[1])
    return {"A": A, "A_se": A * math.sqrt(cov[0, 0]), "f": f, "f_se": f * math.sqrt(cov[1, 1]),
            "error_per_cycle": 1 - f, "chi2_red": chi2 / dof if dof > 0 else None,
            "depths_used": sorted({int(v) for v in x}), "n_points": int(ok.sum())}


def calibration_prediction(items, backend) -> dict:
    """Digital error model from the backend target: F = Π_CZ (1 − e_CZ(edge)) · (1 − e_sx)^{#sx + #x} · Π_q (1 − e_ro(q)),
    per circuit, on the physical qubits actually used. No idle / T1 / crosstalk term."""
    t = backend.target

    def err(gate, qargs):
        if gate not in t.operation_names:
            return None
        props = t[gate].get(tuple(qargs)) or t[gate].get(tuple(reversed(qargs)))
        return None if props is None else props.error

    twoq = [g for g in t.operation_names if getattr(t.operation_from_name(g), "num_qubits", 0) == 2]
    phys = items[0].physical_qubits
    n = len(phys)
    e2 = {}
    for i in range(n - 1):
        e = next((err(g, (phys[i], phys[i + 1])) for g in twoq if err(g, (phys[i], phys[i + 1])) is not None), None)
        e2[(i, i + 1)] = e
    e_sx = [err("sx", (q,)) for q in phys]
    e_ro = [err("measure", (q,)) for q in phys]
    if any(v is None for v in e2.values()) or any(v is None for v in e_sx + e_ro):
        return {"unavailable": "missing gate errors in backend.target"}
    e_sx_med = float(np.median(e_sx))
    per = {}
    for it in items:
        logF = sum(math.log1p(-e2[tuple(sorted(g.qubits))]) for g in it.circuit.gates if g.name == "cz")
        logF += (it.ops.get("sx", 0) + it.ops.get("x", 0)) * math.log1p(-e_sx_med)
        logF += sum(math.log1p(-e) for e in e_ro)
        per[it.label] = math.exp(logF)
    ds = np.array([it.meta["depth"] for it in items], dtype=float)
    lf = np.log([per[it.label] for it in items])
    slope, icpt = np.polyfit(ds, lf, 1)
    return {"model": "Π(1−e_CZ)·(1−e_sx)^(#sx+#x)·Π(1−e_readout), no idle/crosstalk", "physical_qubits": phys,
            "cz_error_chain": [e2[(i, i + 1)] for i in range(n - 1)], "cz_error_median": float(np.median(list(e2.values()))),
            "sx_error_median": e_sx_med, "readout_error_median": float(np.median(e_ro)),
            "readout_fidelity_product": float(np.prod([1 - e for e in e_ro])),
            "F_pred_per_circuit": per, "f_pred_per_cycle": float(math.exp(slope)), "A_pred": float(math.exp(icpt)),
            "same_layout_all_items": all(it.physical_qubits == phys for it in items)}


def exp36_reference(n: int, depths: list[int], rows: dict) -> dict | None:
    """Matching numbers of experiment 36's results/results.json (1-D chain, same n): circuit identity check, spoofer
    table with model thresholds (§5.7, 3-seed means), exact noisy XEB curve and its spoofer thresholds (§5.8, seed 0)."""
    path = ROOT / "results" / "results.json"
    if not path.exists():
        return None
    sys.path.insert(0, str(ROOT))
    from run import _cross_from_curve                    # experiment 36's own log-log curve inversion
    R = json.loads(path.read_text())
    met = R["metrics"]
    recs = {(r["topology"], r["n"], r["depth"], r["seed"]): r for r in R["records"]}
    diffs = []
    for row in rows.values():
        rec = recs.get(("1d", n, row["depth"], row["seed"]))
        if rec is not None:
            diffs.append(abs(rec["xeb_ideal_exact"] - row["xeb_ideal"]))
            diffs.append(abs(rec["spoofers"]["product_exact_marginals"]["exact"] - row["product_expected"]))
            diffs.append(abs(rec["spoofers"]["patch"]["exact"] - row["patch_expected"]))
    out = {"source": "results/results.json", "same_circuits_checked": len(diffs) // 3,
           "max_abs_diff_vs_exp36": float(max(diffs)) if diffs else None, "same_circuits_strong_spoofers": {},
           "per_depth_3seed": {}, "exact_noisy_n20": {}}
    for d in depths:                                     # exp36's stronger spoofers on exactly these circuits
        rr = [(r, recs[("1d", n, d, r["seed"])]) for r in rows.values()
              if r["depth"] == d and ("1d", n, d, r["seed"]) in recs]
        if not rr:
            continue
        dev = float(np.mean([r["xeb_device"] for r, _ in rr]))
        se = math.sqrt(sum(r["se_device"] ** 2 for r, _ in rr)) / len(rr)
        sp = {}
        for k in ("patch_top1of10", "mps_chi16", "mps_chi64"):
            vals = [rec["spoofers"].get(k) or {} for _, rec in rr]
            vals = [v.get("exact") if v.get("exact") is not None else v.get("xeb") for v in vals]
            if vals and all(v is not None for v in vals):
                x = float(np.mean(vals))
                sp[k] = {"xeb": x, "z_device_minus_spoofer": (dev - x) / se}
        out["same_circuits_strong_spoofers"][str(d)] = {"seeds": [r["seed"] for r, _ in rr], "xeb_device": dev,
                                                        "spoofers": sp}
    for d in depths:
        g = met["per_point"].get(f"1d_n{n}_d{d}")
        if g is None:
            continue
        sp = {k: {"xeb": v.get("exact") if v.get("exact") is not None else v.get("sampled"),
                  "p1_cross_model": v.get("p1_cross")} for k, v in g["spoofers"].items()}
        out["per_depth_3seed"][str(d)] = {"xeb_ideal": g["xeb_ideal_exact"], "p1_verifiable_model": g["p1_verifiable"],
                                          "spoofers": sp}
        cr = met.get("trajectory_validation", {}).get("crossing", {}).get(f"1d_n{n}_d{d}")
        row = next((r for r in rows.values() if r["depth"] == d and r["seed"] == (cr or {}).get("seed")), None)
        if cr is None or row is None:
            continue
        p1s, ys = cr["p1_grid"], cr["xeb_exact"]
        p1_eff = _cross_from_curve(p1s, ys, row["xeb_device"]) if row["xeb_device"] > 0 else None
        sp = {k: v for k, v in cr["spoofers"].items() if not k.startswith("_")}
        out["exact_noisy_n20"][str(d)] = {
            "seed": cr["seed"], "p1_grid": p1s, "xeb_exact_vs_p1": ys, "device_xeb": row["xeb_device"],
            "device_xeb_se": row["se_device"], "device_p1_eff": p1_eff,
            "p1_verifiable_2SE_exact": cr["spoofers"].get("_verifiable_2SE", {}).get("p1_cross_exact"),
            "spoofers": {k: {"xeb": v["spoofer_xeb"], "p1_cross_exact": v["p1_cross_exact"],
                             "z_device_minus_spoofer": (row["xeb_device"] - v["spoofer_xeb"]) / row["se_device"]}
                         for k, v in sp.items()},
            "note": "p1_eff = p1 of exp36's depolarising model (p2 = 10 p1, NO readout error) whose exact XEB equals "
                    "the device's (None: below the curve at p1 = 3e-2); readout error is folded into p1_eff, so it "
                    "overstates the gate noise. p1_cross_exact = p1 where that curve meets the spoofer (0: spoofer >= "
                    "noiseless, None: never on the grid)"}
    return out


# ----------------------------------------------------------------------------- analyse
def analyse(items, args) -> dict:
    n = args.n
    sv = None
    rows = {}
    for it in items:
        d, s = it.meta["depth"], it.meta["seed"]
        p = _P.get(it.label)
        if p is None:                                      # build() always fills it; recompute defensively
            sv = sv or get_backend("aer", seed=args.seed)
            p = probs_of(sv, it.circuit)
        S = it.shots
        rng = np.random.default_rng([args.seed, d, s, 36])
        xd, sd = device_xeb(p, it.counts)
        xi = it.exact["xeb_ideal"]
        ideal_s = X.xeb_from_indices(p, X.sample_indices(p, S, rng))
        unif_s = X.xeb_from_indices(p, X.uniform_indices(n, S, rng))
        prod_s = X.xeb_from_indices(p, X.sample_product(_M[it.label], S, rng)) if it.label in _M else (None, None)
        rows[it.label] = {
            "depth": d, "seed": s, "n_cz": it.meta["n_cz"], "shots": S, "n_2q_isa": it.n_2q, "swaps": it.swaps,
            "xeb_device": xd, "se_device": sd, "xeb_ideal": xi, "ratio": xd / xi, "ratio_se": sd / xi,
            "ideal_sampled": list(ideal_s), "uniform_sampled": list(unif_s), "product_sampled": list(prod_s),
            "product_expected": it.exact["xeb_product_marginals"], "patch_expected": it.exact["xeb_patch"],
            "z_device_vs_product": (xd - it.exact["xeb_product_marginals"]) / sd,
            "z_device_vs_patch": (xd - it.exact["xeb_patch"]) / sd}
    depths = sorted({r["depth"] for r in rows.values()})
    per_depth = {}
    for d in depths:
        rr = [r for r in rows.values() if r["depth"] == d]
        k = len(rr)
        se_dev = math.sqrt(sum(r["se_device"] ** 2 for r in rr)) / k
        dev = float(np.mean([r["xeb_device"] for r in rr]))
        pd = {"ratio": float(np.mean([r["ratio"] for r in rr])),
              "ratio_se": math.sqrt(sum(r["ratio_se"] ** 2 for r in rr)) / k,
              "xeb_device": dev, "xeb_device_se": se_dev,
              "xeb_ideal": float(np.mean([r["xeb_ideal"] for r in rr])),
              "xeb_uniform_sampled": float(np.mean([r["uniform_sampled"][0] for r in rr])),
              "xeb_product": float(np.mean([r["product_expected"] for r in rr])),
              "xeb_patch": float(np.mean([r["patch_expected"] for r in rr])), "n_circuits": k}
        pd["z_device_vs_product"] = (dev - pd["xeb_product"]) / se_dev
        pd["z_device_vs_patch"] = (dev - pd["xeb_patch"]) / se_dev
        per_depth[str(d)] = pd
    below = {}
    for sp in ("product", "patch"):                       # depths where the seed-mean device XEB < the spoofer's
        bl = [d for d in depths if per_depth[str(d)]["xeb_device"] < per_depth[str(d)][f"xeb_{sp}"]]
        tail = [d for d in depths if all(e in bl for e in depths if e >= d)]
        below[sp] = {"depths_below": bl, "below_from_depth": min(tail) if tail else None}
    rl = list(rows.values())
    fit_all = fit_exp([r["depth"] for r in rl], [r["ratio"] for r in rl], [r["ratio_se"] for r in rl])
    deep = [r for r in rl if r["depth"] >= 8]
    fit_deep = fit_exp([r["depth"] for r in deep], [r["ratio"] for r in deep], [r["ratio_se"] for r in deep])
    cz_per_cycle = float(np.mean([r["n_cz"] / r["depth"] for r in rl]))
    for f in (fit_all, fit_deep):
        if f:
            f["cz_per_cycle"] = cz_per_cycle
            f["error_per_cz_implied"] = 1 - f["f"] ** (1 / cz_per_cycle)
    try:
        cal = calibration_prediction(items, args.hw_backend)
    except Exception as e:                                   # never lose a device run to the comparison
        cal = {"unavailable": repr(e)[:200]}
    if "F_pred_per_circuit" in cal:
        for d in depths:
            per_depth[str(d)]["ratio_pred_calibration"] = float(np.mean(
                [cal["F_pred_per_circuit"][lab] for lab, r in rows.items() if r["depth"] == d]))
    try:
        ref = exp36_reference(n, depths, rows)
    except Exception as e:
        ref = {"unavailable": repr(e)[:200]}

    print(f"[{NAME}] n = {n} chain, {len(rows)} circuits, {rl[0]['shots']} shots each")
    print("    d   dev/ideal ± SE      XEB dev ± SE     ideal  uniform(samp)  product   patch   cal-pred")
    for d in depths:
        q = per_depth[str(d)]
        print(f"  {d:3d}   {q['ratio']:6.3f} ± {q['ratio_se']:.3f}   {q['xeb_device']:7.3f} ± {q['xeb_device_se']:.3f}"
              f"  {q['xeb_ideal']:7.2f}   {q['xeb_uniform_sampled']:+7.3f}     {q['xeb_product']:6.3f}  {q['xeb_patch']:6.3f}"
              f"   {q.get('ratio_pred_calibration', float('nan')):6.3f}")
    for nm, f in (("all depths", fit_all), ("d >= 8", fit_deep)):
        if f:
            print(f"  fit ratio = A f^d ({nm}): A = {f['A']:.3f} ± {f['A_se']:.3f}, f = {f['f']:.4f} ± {f['f_se']:.4f} "
                  f"(error per cycle {f['error_per_cycle']:.4f}, per CZ {f['error_per_cz_implied']:.4f}), χ²_red {f['chi2_red']}")
    if "f_pred_per_cycle" in cal:
        print(f"  calibration model: f = {cal['f_pred_per_cycle']:.4f}, A = {cal['A_pred']:.3f} "
              f"(median CZ {cal['cz_error_median']:.2e}, sx {cal['sx_error_median']:.2e}, readout {cal['readout_error_median']:.2e})")
    for sp, b in below.items():
        print(f"  device XEB below the {sp} spoofer at depths {b['depths_below']} (from depth {b['below_from_depth']} on)")
    for d, v in ((ref or {}).get("same_circuits_strong_spoofers") or {}).items():
        print(f"  d = {d:>2}: exp36 spoofers on the same circuits: "
              + ", ".join(f"{k} {w['xeb']:.3f} (z dev − spoofer {w['z_device_minus_spoofer']:+.1f})" for k, w in v["spoofers"].items()))
    if ref and "exact_noisy_n20" in ref:
        for d, v in ref["exact_noisy_n20"].items():
            print(f"  exp36 exact noisy curve d = {d} (seed {v['seed']}): device p1_eff = {v['device_p1_eff']}; device "
                  f"above {[k for k, w in v['spoofers'].items() if w['z_device_minus_spoofer'] > 2]} (> 2 SE)")

    return {"n": n, "topology": "1d", "depths": depths, "circuit_seeds": sorted({r["seed"] for r in rl}),
            "headline": {"ratio_device_over_ideal": {str(d): [per_depth[str(d)]["ratio"], per_depth[str(d)]["ratio_se"]]
                                                     for d in depths},
                         "f_per_cycle": fit_all["f"] if fit_all else None,
                         "f_per_cycle_se": fit_all["f_se"] if fit_all else None,
                         "error_per_cz_layer": fit_all["error_per_cycle"] if fit_all else None,
                         "error_per_cz_implied": fit_all["error_per_cz_implied"] if fit_all else None,
                         "device_below_spoofer": below},
            "per_depth": per_depth, "fit": {"quantity": "XEB_device / XEB_ideal per circuit", "all": fit_all,
                                            "d_ge_8": fit_deep},
            "calibration_prediction": cal, "exp36_reference": ref, "per_circuit": rows}


if __name__ == "__main__":
    run_cli(NAME, build, analyse, extra=extra, default_shots=4000,
            description="Linear XEB of an IBM device on experiment 36's 20-qubit chain random circuits (qcore.hwjob)")
