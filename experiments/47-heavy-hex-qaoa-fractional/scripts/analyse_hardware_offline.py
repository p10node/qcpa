"""Experiment 47: offline analysis of the two finished ibm_fez records (no IBM access, nothing submitted or fetched).

Inputs (written by `hardware_run_ibm.py --job`, i.e. by qcore.hwjob + this experiment's analyse()):
    results/hardware/fractional/exp47-heavyhex-qaoa_ibm_fez_<JOB_F>.json
    results/hardware/cz/exp47-heavyhex-qaoa_ibm_fez_<JOB_C>.json
(the most recent `ibm_*` record in each directory, or --frac / --cz).

1. Re-derives every device metric from the stored counts with the script's own `hw.analyse_counts` and checks that it
   reproduces `metrics.per_circuit[*].device` of the record. The noise-model predictions need the device calibration
   of the analysis time and are taken from the records as they are.
2. Paired fractional-vs-CZ energy-error ratios η = ΔE_frac / ΔE_cz, ΔE = E_exact − E_device, per circuit with a
   shot-bootstrap 95 % CI, and pooled over circuit sets: ratio of summed errors (shot bootstrap, and circuit + shot
   bootstrap), inverse-variance mean with χ² heterogeneity and the DerSimonian–Laird random-effects mean.
3. Readout-corrected η from the records' readout-corrected retentions (readout divided out with the calibration's
   per-edge factor), and the noise model's raw η (records) and approximate readout-removed η.
4. Classical baselines at the same 4 000-sample budget on the ibm_fez instances: SA (100 reads × 40 sweeps, seed 0;
   the uniform sampler and 1+2-flip local search numbers are in the records), and the ideal (noiseless) QAOA sampler
   of the same circuits (exact statevector at n = 20, noiseless MPS at p = 1 above).
5. Grid diagnostics: the 0.5β*/1.5β* pairs (same exact energy), and the γ dependence of the fractional − CZ retention
   along the β* row (the RZZ angle-dependence test).

    uv run python scripts/analyse_hardware_offline.py            # ≈ 1–2 min (bootstrap + noiseless MPS at n = 100)
-> results/hardware/ibm_fez_offline_analysis.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from heavyhex_qaoa import classical as C          # noqa: E402
from heavyhex_qaoa import graphs as Gm             # noqa: E402
from heavyhex_qaoa import hw                       # noqa: E402

NAME = "exp47-heavyhex-qaoa"
HW = ROOT / "results" / "hardware"
OPT = ["pmJ0_n020_p1_opt", "pmJ0_n050_p1_opt", "pmJ0_n100_p1_opt",
       "pmJ0_n020_p2_opt", "pmJ0_n050_p2_opt", "pmJ0_n100_p2_opt"]


def latest(d: Path) -> Path:
    c = sorted(d.glob(f"{NAME}_ibm_*.json"), key=lambda p: p.stat().st_mtime)
    if not c:
        raise SystemExit(f"no finished ibm_* record in {d}")
    return c[-1]


def item_ns(it: dict) -> SimpleNamespace:
    return SimpleNamespace(label=it["label"], meta=it["meta"], exact=it["exact"], counts=it["counts"])


def shot_energies(it: dict) -> tuple[np.ndarray, np.ndarray]:
    sel = Gm.Selection.from_dict(it["meta"]["selection"])
    bits, w = C.counts_to_arrays(it["counts"])
    return C.energies(bits, sel.edges, np.asarray(it["meta"]["J"], float)), w


def boot_means(E: np.ndarray, w: np.ndarray, B: int, rng) -> np.ndarray:
    m = int(w.sum())
    return rng.multinomial(m, w / m, size=B) @ E / m


def ci(x, q=(2.5, 97.5)):
    return [float(v) for v in np.percentile(x, q)]


def reproduce(rec: dict) -> dict:
    """Max |Δ| between the record's device metrics and a fresh hw.analyse_counts on the stored counts."""
    stored = {r["base"]: r["device"] for r in rec["metrics"]["per_circuit"]}
    worst = {}
    for it in rec["items"]:
        an = hw.analyse_counts(item_ns(it), shots_seed=0)
        st = stored[it["meta"]["base"]]
        for k, f in (("energy", lambda d: d["energy"]), ("energy_se", lambda d: d["energy_se"]),
                     ("p_ground", lambda d: d["p_ground"]), ("ratio_best", lambda d: d["ratio_best"]),
                     ("ls_mean", lambda d: d["after_local_search"]["mean"]),
                     ("ls_p_ground", lambda d: d["after_local_search"]["p_ground"]),
                     ("uniform_ls_p_ground", lambda d: d["uniform_after_local_search"]["p_ground"])):
            worst[k] = max(worst.get(k, 0.0), abs(f(an) - f(st)))
    return worst


def ivw(eta, se):
    eta, se = np.asarray(eta, float), np.asarray(se, float)
    w = 1 / se ** 2
    m = float(np.sum(w * eta) / np.sum(w))
    chi2 = float(np.sum(w * (eta - m) ** 2))
    k = len(eta)
    tau2 = max(0.0, (chi2 - (k - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w))) if k > 1 else 0.0
    wr = 1 / (se ** 2 + tau2)
    mr = float(np.sum(wr * eta) / np.sum(wr))
    return {"ivw_mean": m, "ivw_se": float(1 / math.sqrt(np.sum(w))), "chi2": chi2, "dof": k - 1,
            "p_homogeneous": float(stats.chi2.sf(chi2, k - 1)) if k > 1 else None,
            "birge_ratio": float(math.sqrt(chi2 / (k - 1))) if k > 1 else None,
            "dl_tau2": float(tau2), "dl_mean": mr, "dl_se": float(1 / math.sqrt(np.sum(wr)))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frac", default=None)
    ap.add_argument("--cz", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-ideal", action="store_true", help="skip the noiseless MPS samples at n = 50 / 100")
    ap.add_argument("--out", default=str(HW / "ibm_fez_offline_analysis.json"))
    args = ap.parse_args()
    t0 = time.perf_counter()
    pf = Path(args.frac) if args.frac else latest(HW / "fractional")
    pc = Path(args.cz) if args.cz else latest(HW / "cz")
    RF, RC = json.loads(pf.read_text()), json.loads(pc.read_text())
    rng = np.random.default_rng(args.seed)

    # ---- 0. pairing and reproduction
    IF = {it["meta"]["base"]: it for it in RF["items"]}
    IC = {it["meta"]["base"]: it for it in RC["items"]}
    MF = {r["base"]: r for r in RF["metrics"]["per_circuit"]}
    MC = {r["base"]: r for r in RC["metrics"]["per_circuit"]}
    bases = [b for b in IF if b in IC]
    paired = all(IF[b]["meta"]["selection"]["phys"] == IC[b]["meta"]["selection"]["phys"] and IF[b]["meta"]["J"] == IC[b]["meta"]["J"]
                 and IF[b]["meta"]["gammas"] == IC[b]["meta"]["gammas"] and IF[b]["meta"]["betas"] == IC[b]["meta"]["betas"]
                 and IF[b]["physical_qubits"] == IC[b]["physical_qubits"] for b in bases)
    repro = {"frac": reproduce(RF), "cz": reproduce(RC)}
    print(f"[offline] {pf.name} + {pc.name}: {len(bases)} paired circuits, identical qubits/J/angles: {paired}")
    print(f"[offline] re-analysis of stored counts vs record, max |Δ|: {repro}")

    # ---- 1. per-circuit shot bootstrap
    boot, per = {}, {}
    for b in bases:
        Ex = IF[b]["exact"]["energy"]
        Ef, wf = shot_energies(IF[b])
        Ec, wc = shot_energies(IC[b])
        bf, bc = boot_means(Ef, wf, args.boot, rng), boot_means(Ec, wc, args.boot, rng)
        boot[b] = (Ex, bf, bc)
        df, dc = Ex - MF[b]["device"]["energy"], Ex - MC[b]["device"]["energy"]
        sf, sc = MF[b]["device"]["energy_se"], MC[b]["device"]["energy_se"]
        eta = df / dc
        eta_b = (Ex - bf) / (Ex - bc)
        rcf, rcc = MF[b]["readout_corrected"], MC[b]["readout_corrected"]
        Rf, Rc = MF[b]["device"]["retention"], MC[b]["device"]["retention"]
        qf, qc = 1 - rcf["retention_readout_corrected"], 1 - rcc["retention_readout_corrected"]
        sqf, sqc = rcf["retention_readout_corrected_se"], rcc["retention_readout_corrected_se"]
        f_eff_f, f_eff_c = Rf / rcf["retention_readout_corrected"], Rc / rcc["retention_readout_corrected"]
        pf_, pc_ = MF[b]["prediction"], MC[b]["prediction"]
        # model, readout removed (approximate: the record keeps the per-edge readout factors only through the device
        # correction, so the device's effective factor f = R / R_rc is used for the model as well)
        mq_f, mq_c = 1 - pf_["retention"] / f_eff_f, 1 - pc_["retention"] / f_eff_c
        per[b] = {
            "n": IF[b]["meta"]["n"], "p": IF[b]["meta"]["p"], "kind": IF[b]["meta"]["kind"],
            "gammas": IF[b]["meta"]["gammas"], "betas": IF[b]["meta"]["betas"], "exact": Ex,
            "ground": IF[b]["exact"]["ground"], "ratio_exact": IF[b]["exact"]["ratio"],
            "dE_frac": df, "dE_frac_se": sf, "dE_cz": dc, "dE_cz_se": sc,
            "eta": eta, "eta_se_delta": abs(eta) * math.hypot(sf / df, sc / dc), "eta_ci95_boot": ci(eta_b),
            "d_retention": Rf - Rc, "d_retention_se": math.hypot(MF[b]["device"]["retention_se"], MC[b]["device"]["retention_se"]),
            "eta_readout_corrected": qf / qc, "eta_readout_corrected_se": abs(qf / qc) * math.hypot(sqf / qf, sqc / qc),
            "readout_factor_effective": {"frac": f_eff_f, "cz": f_eff_c},
            "pred_eta": (Ex - pf_["energy"]) / (Ex - pc_["energy"]),
            "pred_eta_readout_removed_approx": mq_f / mq_c,
            "pred_method": pc_["method"].split(":")[0],
        }
        for comp, M, pr_, rc_ in (("frac", MF, pf_, rcf), ("cz", MC, pc_, rcc)):
            d = M[b]["device"]
            Rrc, N = rc_["retention_readout_corrected"], rc_["cone_2q_mean"]
            lam = 1 - Rrc ** (1 / N) if 0 < Rrc < 1 else None
            per[b][comp] = {"E": d["energy"], "E_se": d["energy_se"], "R": d["retention"], "R_se": d["retention_se"],
                            "R_pred": pr_["retention"], "E_pred_se": pr_.get("energy_se", 0.0),
                            "z": pr_["z_device_minus_prediction"], "R_rc": Rrc, "R_rc_se": rc_["retention_readout_corrected_se"],
                            "cone_2q": N, "lambda_implied": lam,
                            "lambda_implied_se": None if lam is None else Rrc ** (1 / N - 1) / N * rc_["retention_readout_corrected_se"],
                            "r": d["ratio"], "r_best": d["ratio_best"], "best": d["best"], "p_ground": d["p_ground"],
                            "p_ground_ci95": d["p_ground_ci95"], "ls_p_ground": d["after_local_search"]["p_ground"],
                            "ls_p_ground_ci95": d["after_local_search"]["p_ground_ci95"], "ls_best": d["after_local_search"]["best"],
                            "uniform_best": d["uniform"]["best"], "uniform_r_best": d["uniform"]["ratio_best"],
                            "uniform_ls_p_ground": d["uniform_after_local_search"]["p_ground"],
                            "uniform_ls_p_ground_ci95": d["uniform_after_local_search"]["p_ground_ci95"],
                            "uniform_ls_best": d["uniform_after_local_search"]["best"],
                            "n_2q": M[b]["isa"]["n_2q"], "depth_2q": M[b]["isa"]["depth_2q"], "n_1q": M[b]["isa"]["n_1q"],
                            "x": M[b]["isa"]["x"], "duration_us": M[b]["isa"]["duration_us"]}
        lf, lc = per[b]["frac"]["lambda_implied"], per[b]["cz"]["lambda_implied"]
        if lf and lc and lf > 0 and lc > 0:
            per[b]["lambda_ratio_frac_over_cz"] = lf / lc
            per[b]["lambda_ratio_se"] = lf / lc * math.hypot(per[b]["frac"]["lambda_implied_se"] / lf,
                                                             per[b]["cz"]["lambda_implied_se"] / lc)
        # SE of the model η where a prediction is itself sampled (n = 20, p ≥ 2)
        ef, ec = pf_.get("energy_se", 0.0) or 0.0, pc_.get("energy_se", 0.0) or 0.0
        pdf, pdc = Ex - pf_["energy"], Ex - pc_["energy"]
        per[b]["pred_eta_se"] = abs(pdf / pdc) * math.hypot(ef / pdf, ec / pdc)

    # ---- 2. pooled η
    def pooled(sel: list[str]) -> dict:
        Ex = np.array([boot[b][0] for b in sel])
        bf = np.array([boot[b][1] for b in sel])          # (k, B)
        bc = np.array([boot[b][2] for b in sel])
        df = np.array([per[b]["dE_frac"] for b in sel])
        dc = np.array([per[b]["dE_cz"] for b in sel])
        ros = float(df.sum() / dc.sum())
        ros_b = (Ex[:, None] - bf).sum(0) / (Ex[:, None] - bc).sum(0)
        # circuits resampled with replacement on top of the shot resampling
        k, B = len(sel), bf.shape[1]
        idx = rng.integers(0, k, size=(B, k))
        num = np.array([(Ex[idx[j]] - bf[idx[j], j]).sum() for j in range(B)])
        den = np.array([(Ex[idx[j]] - bc[idx[j], j]).sum() for j in range(B)])
        ros_cb = num / den
        iv = ivw([per[b]["eta"] for b in sel], [per[b]["eta_se_delta"] for b in sel])
        qf = np.array([per[b]["exact"] * (1 - per[b]["frac"]["R_rc"]) for b in sel])
        qc = np.array([per[b]["exact"] * (1 - per[b]["cz"]["R_rc"]) for b in sel])
        # readout-corrected ratio of sums; bootstrap through the shot means scaled by each circuit's effective factor
        ff = np.array([per[b]["readout_factor_effective"]["frac"] for b in sel])
        fc = np.array([per[b]["readout_factor_effective"]["cz"] for b in sel])
        Ef = np.array([MF[b]["device"]["energy"] for b in sel])
        Ec = np.array([MC[b]["device"]["energy"] for b in sel])
        qf_b = qf[:, None] + (Ef[:, None] - bf) / ff[:, None]
        qc_b = qc[:, None] + (Ec[:, None] - bc) / fc[:, None]
        rc_b = qf_b.sum(0) / qc_b.sum(0)
        pr_f = np.array([per[b]["exact"] - MF[b]["prediction"]["energy"] for b in sel])
        pr_c = np.array([per[b]["exact"] - MC[b]["prediction"]["energy"] for b in sel])
        mr_f = np.array([per[b]["exact"] * (1 - per[b]["frac"]["R_pred"] / per[b]["readout_factor_effective"]["frac"]) for b in sel])
        mr_c = np.array([per[b]["exact"] * (1 - per[b]["cz"]["R_pred"] / per[b]["readout_factor_effective"]["cz"]) for b in sel])
        return {"circuits": sel, "eta_ratio_of_sums": ros, "eta_ratio_of_sums_ci95_shot": ci(ros_b),
                "eta_ratio_of_sums_se_shot": float(np.std(ros_b, ddof=1)),
                "eta_ratio_of_sums_ci95_circuit_and_shot": ci(ros_cb), **iv,
                "eta_readout_corrected_ratio_of_sums": float(qf.sum() / qc.sum()),
                "eta_readout_corrected_ci95_shot": ci(rc_b),
                "pred_eta_ratio_of_sums": float(pr_f.sum() / pr_c.sum()),
                "pred_eta_readout_removed_approx_ratio_of_sums": float(mr_f.sum() / mr_c.sum()),
                "d_retention_mean": float(np.mean([per[b]["d_retention"] for b in sel])),
                "eta_median": float(np.median([per[b]["eta"] for b in sel]))}

    grid = [b for b in bases if "_g" in b]
    sets = {"opt_all6": OPT, "opt_p1": OPT[:3], "opt_p2": OPT[3:],
            "beta_star_row_and_opt": OPT + ["pmJ0_n050_p1_g05b10", "pmJ0_n050_p1_g15b10"],
            "all15": bases, "grid8": grid}
    pool = {k: pooled([b for b in v if b in per]) for k, v in sets.items()}
    for k, v in pool.items():
        print(f"[η] {k:22s} ratio-of-sums {v['eta_ratio_of_sums']:.3f} shot CI {v['eta_ratio_of_sums_ci95_shot'][0]:.3f}–"
              f"{v['eta_ratio_of_sums_ci95_shot'][1]:.3f}, circuit+shot CI {v['eta_ratio_of_sums_ci95_circuit_and_shot'][0]:.3f}–"
              f"{v['eta_ratio_of_sums_ci95_circuit_and_shot'][1]:.3f}; IVW {v['ivw_mean']:.3f} ± {v['ivw_se']:.3f} (χ² {v['chi2']:.1f}/"
              f"{v['dof']}, p {v['p_homogeneous']:.2g}); DL {v['dl_mean']:.3f} ± {v['dl_se']:.3f}; readout-corr "
              f"{v['eta_readout_corrected_ratio_of_sums']:.3f} {v['eta_readout_corrected_ci95_shot']}; model {v['pred_eta_ratio_of_sums']:.3f}")

    # ---- 3. grid diagnostics
    gd = {"beta_pairs": {}, "beta_star_row": {}}
    for g in ("05", "10", "15"):
        lo, hi = f"pmJ0_n050_p1_g{g}b05", f"pmJ0_n050_p1_g{g}b15"
        if lo not in per or hi not in per:
            continue
        row = {"exact_lo": per[lo]["exact"], "exact_hi": per[hi]["exact"]}
        for comp in ("frac", "cz"):
            a, b_ = per[lo][comp], per[hi][comp]
            d = b_["R"] - a["R"]
            row[comp] = {"R_b05": a["R"], "R_b15": b_["R"], "R_b15_minus_b05": d, "se": math.hypot(a["R_se"], b_["R_se"]),
                         "mixer_offset_equiv_rad": (math.atan(a["R"] / b_["R"]) - math.pi / 4) / 4}
        dfp = per[lo]["dE_frac"] + per[hi]["dE_frac"]
        dcp = per[lo]["dE_cz"] + per[hi]["dE_cz"]
        row["eta_pair_sum"] = dfp / dcp
        row["eta_pair_sum_se"] = abs(dfp / dcp) * math.hypot(math.hypot(per[lo]["dE_frac_se"], per[hi]["dE_frac_se"]) / dfp,
                                                             math.hypot(per[lo]["dE_cz_se"], per[hi]["dE_cz_se"]) / dcp)
        gd["beta_pairs"][f"g{g}"] = row
    for g, b in (("05", "pmJ0_n050_p1_g05b10"), ("10", "pmJ0_n050_p1_opt"), ("15", "pmJ0_n050_p1_g15b10")):
        gd["beta_star_row"][f"g{g}"] = {"gamma": per[b]["gammas"][0], "R_frac": per[b]["frac"]["R"], "R_cz": per[b]["cz"]["R"],
                                        "d_retention": per[b]["d_retention"], "d_retention_se": per[b]["d_retention_se"],
                                        "eta": per[b]["eta"], "eta_se": per[b]["eta_se_delta"]}
    xs = np.array([v["gamma"] for v in gd["beta_star_row"].values()])
    ys = np.array([v["d_retention"] for v in gd["beta_star_row"].values()])
    ss = np.array([v["d_retention_se"] for v in gd["beta_star_row"].values()])
    w = 1 / ss ** 2
    xm = np.sum(w * xs) / np.sum(w)
    slope = float(np.sum(w * (xs - xm) * (ys - np.sum(w * ys) / np.sum(w))) / np.sum(w * (xs - xm) ** 2))
    gd["beta_star_row_slope_d_retention_per_rad"] = {"slope": slope, "se": float(1 / math.sqrt(np.sum(w * (xs - xm) ** 2)))}
    for comp in ("frac", "cz"):
        ys2 = np.array([v[f"R_{comp}"] for v in gd["beta_star_row"].values()])
        gd[f"beta_star_row_R_{comp}_g15_minus_g05"] = float(ys2[-1] - ys2[0])

    # ---- 4. n dependence and per-edge spread
    ndep = {}
    for comp, M in (("frac", MF), ("cz", MC)):
        for p in (1, 2):
            a, b = M[f"pmJ0_n020_p{p}_opt"]["device"], M[f"pmJ0_n100_p{p}_opt"]["device"]
            ndep[f"{comp}_p{p}"] = {"R_n100_minus_n20": b["retention"] - a["retention"],
                                    "se": math.hypot(a["retention_se"], b["retention_se"]),
                                    "R_pred_n100_minus_n20": M[f"pmJ0_n100_p{p}_opt"]["prediction"]["retention"]
                                    - M[f"pmJ0_n020_p{p}_opt"]["prediction"]["retention"]}
    edges = {}
    for comp, I, M in (("frac", IF, MF), ("cz", IC, MC)):
        for b in OPT:
            zx = np.asarray(I[b]["exact"]["zz"], float)
            zd = np.asarray(M[b]["device_zz"], float)
            ok = np.abs(zx) > 0.05
            r = zd[ok] / zx[ok]
            edges[f"{comp}:{b}"] = {"edges": int(ok.sum()), "median": float(np.median(r)), "mean": float(np.mean(r)),
                                    "p10": float(np.percentile(r, 10)), "min": float(r.min()),
                                    "frac_below_0.8": float(np.mean(r < 0.8))}

    # ---- 5. classical baselines and the ideal sampler on the ibm_fez instances
    import run as R_
    cls = {}
    for b in ("pmJ0_n020_p1_opt", "pmJ0_n050_p1_opt", "pmJ0_n100_p1_opt"):
        it = IF[b]
        sel = Gm.Selection.from_dict(it["meta"]["selection"])
        J = np.asarray(it["meta"]["J"], float)
        eg = it["exact"]["ground"]
        sa = C.simulated_annealing(sel.n, sel.edges, J, reads=100, sweeps=40, seed=0)
        ss = C.sample_stats(sa["energies"], None, eg)
        ilp = C.ground_ilp(sel.n, sel.edges, J)
        row = {"n": sel.n, "n_edges": len(sel.edges), "ground": eg, "ilp_energy": ilp["energy"], "ilp_time_s": ilp["time_s"],
               "sum_absJ": float(np.abs(J).sum()), "unsatisfied_bonds_at_ground": (float(np.abs(J).sum()) + eg) / 2,
               "sa": {"best": ss["best"], "ratio_best": ss["ratio_best"], "p_ground": ss["p_ground"],
                      "p_ground_ci95": ss["p_ground_ci95"], "mean": ss["mean"], "time_s": sa["time_s"],
                      "budget": "100 reads × 40 sweeps, seed 0"}}
        if sel.n <= 24:
            bf = C.ground_bruteforce(sel.n, sel.edges, J)
            row.update(bruteforce_energy=bf["energy"], degeneracy=bf["degeneracy"],
                       p_ground_uniform_exact=bf["degeneracy"] / 2 ** sel.n)
        cls[b.split("_p")[0]] = row
        print(f"[classical] {b.split('_p')[0]}: E_g {eg} (ILP {ilp['time_s'] * 1e3:.0f} ms) SA best {ss['best']} P(gs) "
              f"{ss['p_ground']:.3f} ({sa['time_s'] * 1e3:.0f} ms)")
    ideal = {}
    for b in OPT:
        it = IF[b]
        n, p = it["meta"]["n"], it["meta"]["p"]
        if n > 22 and (p > 1 or args.no_ideal):
            continue
        sel = Gm.Selection.from_dict(it["meta"]["selection"])
        tt = time.perf_counter()
        st = R_.ideal_sample(sel, np.asarray(it["meta"]["J"], float), it["meta"]["gammas"], it["meta"]["betas"], 4000,
                             [args.seed, n, p, 11], it["exact"]["ground"])
        ideal[b] = {k: st[k] for k in ("mean", "se", "best", "ratio_best", "p_ground", "p_ground_ci95", "p_ground_exact",
                                       "method")}
        ideal[b]["z_vs_exact"] = (st["mean"] - it["exact"]["energy"]) / st["se"]
        ideal[b]["time_s"] = time.perf_counter() - tt
        print(f"[ideal] {b}: mean {st['mean']:.3f} ± {st['se']:.3f} (exact {it['exact']['energy']:.3f}), best/E_g "
              f"{st['ratio_best']:.3f}, P(gs) {st['p_ground']:.4f} exact {st['p_ground_exact']} ({ideal[b]['time_s']:.0f} s)")

    out = {"records": {"frac": str(pf.relative_to(ROOT)), "cz": str(pc.relative_to(ROOT))},
           "jobs": {"frac": RF["job_id"], "cz": RC["job_id"]}, "backend": RF["backend"],
           "paired_identical_qubits_J_angles": paired, "reanalysis_max_abs_diff": repro,
           "per_circuit": per, "pooled": pool, "grid": gd, "n_dependence": ndep, "per_edge_zz_ratio": edges,
           "classical_ibm_fez_instances": cls, "ideal_sampler": ideal,
           "lambda_fit_model": {"frac": RF["metrics"]["lambda_fit"], "cz": RC["metrics"]["lambda_fit"]},
           "lambda_fit_device": {"frac": RF["metrics"]["device_lambda_fit"], "cz": RC["metrics"]["device_lambda_fit"]},
           "settings": {"bootstrap": args.boot, "seed": args.seed},
           "wall_s": round(time.perf_counter() - t0, 1)}
    Path(args.out).write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"[offline] wrote {Path(args.out).relative_to(ROOT)} in {out['wall_s']} s")


if __name__ == "__main__":
    main()
