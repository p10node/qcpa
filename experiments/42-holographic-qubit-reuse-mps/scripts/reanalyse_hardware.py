"""Offline re-analysis of the ibm_fez record of experiment 42 (no IBM access, no key: reads the stored counts only).

    uv run python scripts/reanalyse_hardware.py            # 808 s on a laptop at load 40–130 (HMM and χ = 4 fits)
    uv run python scripts/reanalyse_hardware.py --parts glitch spectrum   # recompute single parts into the JSON

Input:  results/hardware/exp42-holographic-mps_ibm_fez_<JOB>.json (written by scripts/hardware_run_ibm.py --job),
        results/hardware/exp42-holographic-mps_pending_<JOB>.json (the submission-time calibration of the star),
        results/results.json (the fake:fez rehearsal, for the figures).
Output: results/hardware/exp42-holographic-mps_ibm_fez_<JOB>_reanalysis.json and the figures of results/ with the
        device points (run.figures with run.hw_overlay).

What it adds to the record (README §5.9):
  0. the calibration context of the star is rebuilt from the record (gate durations solved from the stored noise
     parameters) and every holographic per-circuit statistic of the record is reproduced bit for bit from the counts;
  1. shot-bootstrap CIs of TVD3, F3 and the late-chain bias (the record has the decay-ratio SEs only);
  2. the static readout of p at site 1 (no reset has happened yet) against the per-reuse fit's e10 = 5 %;
  3. the X-memory excess over the calibration model, expressed as a stochastic phase flip per reuse / per measurement,
     an equivalent T_φ, and an equivalent coherent Z rotation of the bond;
  4. the rate of isolated one-site flips of the record along the chain (does the readout degrade with repetition?),
     and two-state hidden-Markov fits of the full L-bit strings of the 12 χ = 2 circuits, which separate persistent bond
     flips (transitions) from one-site glitches of the record (emissions): plain readout (P0), readout that differs at
     site 1 (P1), a reset that fails after a true 1 (R), and both (RP);
  5. the χ = 4 (tfim4) decay-ratio > 1 anomaly against alternative per-reuse channels: the calibration model, the χ = 2
     fit transferred, a failed reset, stochastic dephasing, and a coherent Z rotation of the bond qubits (with the
     angle taken from GHZ-X, then fitted), plus one joint fit of GHZ-X and tfim4;
  6. the per-reuse noise fit with a free reset error (what `--job --fit-reset` would have added).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from holographic_mps import analysis as A  # noqa: E402
from holographic_mps import hw as HW  # noqa: E402
from holographic_mps import mps as M  # noqa: E402
from holographic_mps import noise as N  # noqa: E402
from holographic_mps import states as S  # noqa: E402

JOB = "db3l1jsvf2bc73ctcm60"
G = 1.2
CHI2_LABS = [f"holo_{f}_L{L:03d}" for f in ("ghz_z", "ghz_x", "xi5_z") for L in HW.DEFAULT_L]
TFIM_LABS = [f"holo_tfim4_L{L:03d}" for L in HW.DEFAULT_L]
GHZX_LABS = [f"holo_ghz_x_L{L:03d}" for L in HW.DEFAULT_L]


def log(*a):
    print("[reanalyse]", *a, flush=True)


# ----------------------------------------------------------------------------- 0. context + reproduction
def context(rec: dict) -> dict:
    """Calibration context of the star as hw.build() had it at --job time, from the record alone. The 1q / 2q gate
    durations are not stored; they are solved from the stored per-item noise parameters (p1, p2) and must reproduce
    them to 1e-12."""
    ss = rec["metrics"]["star_summary"]
    qs = [ss["p"]] + ss["bonds"]
    base = {"t1": {q: ss["t1_us"][str(q)] * 1e-6 for q in qs}, "t2": {q: ss["t2_us"][str(q)] * 1e-6 for q in qs},
            "sx": {q: ss["sx"][str(q)] for q in qs},
            "e2": {tuple(sorted(map(int, k.split("-")))): v for k, v in ss["e2q"].items()},
            "ro01": {ss["p"]: ss["readout_p_e01"]}, "ro10": {ss["p"]: ss["readout_p_e10"]},
            "readout": {ss["p"]: ss["readout_p"]}}
    ref = next(it["meta"]["noise_calibration"] for it in rec["items"] if it["meta"].get("family") == "tfim4")
    e = rec["args"]["exp42"]
    for t_sx in np.arange(16, 64.01, 0.5) * 1e-9:
        for t_2q in np.arange(40, 120.01, 0.5) * 1e-9:
            ctx = {"cal": {**base, "t_sx": float(t_sx), "t_2q_median": float(t_2q)},
                   "star": {"p": ss["p"], "bonds": ss["bonds"]}, "idle_dt": e["idle_dt"], "dt": e["dt_s"]}
            pub = HW.calibration_noise(ctx, HW.family_spec("tfim4", G)).public()
            if all(abs(pub["p1"][k] - ref["p1"][k]) < 1e-12 for k in ref["p1"]) and \
                    all(abs(pub["p2"][k] - ref["p2"][k]) < 1e-12 for k in ref["p2"]):
                return ctx
    raise SystemExit("could not rebuild the calibration context from the record")


def bits_of(it: dict) -> np.ndarray:
    return A.bits_from_counts(it["counts"], it["meta"]["L"])


def reproduce(rec, ctx, items) -> dict:
    out, worst = {}, 0.0
    for lab, it in items.items():
        if it["meta"]["kind"] != "holo":
            continue
        m = it["meta"]
        s = A.summarise(bits_of(it), HW.exact_chain(m["family"], m["L"], G), HW.model_chain(m, ctx), seed=0)
        pc = rec["metrics"]["per_circuit"][lab]
        for a, b in ((s["decay_ratio"], pc["decay_ratio"]), (s["marg3"]["tvd_mean"], pc["marg3"]["tvd_mean"]),
                     (s["z_chi2_vs_model"], pc["z_chi2_vs_model"]),
                     (s["marg3"]["tvd_model_sampled_mean"], pc["marg3"]["tvd_model_sampled_mean"])):
            worst = max(worst, abs(a - b))
        out[lab] = s
    if worst > 1e-12:
        raise SystemExit(f"re-analysis does not reproduce the record (max deviation {worst})")
    log(f"reproduced the record's holographic statistics from the counts (max deviation {worst:.1e})")
    return out


# ----------------------------------------------------------------------------- 1. bootstrap CIs
def bootstrap(items, n_boot: int = 200, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for lab, it in items.items():
        m = it["meta"]
        L = m["L"]
        bits = bits_of(it)
        ex = HW.exact_chain(m["family"], L, G)
        Pe = ex.window_marginals(3)
        ze = ex.z()
        W = L - 2
        idx = (bits[:, :W].astype(np.int64) * 4 + bits[:, 1:W + 1] * 2 + bits[:, 2:W + 2]) + 8 * np.arange(W)[None, :]
        Z = 1.0 - 2.0 * bits
        half = np.arange(L) >= L // 2

        def stats(rows):
            P = np.bincount(idx[rows].ravel(), minlength=8 * W).reshape(W, 8) / len(rows)
            tv = A.tvd_rows(P, Pe).mean()
            fi = A.bhattacharyya_rows(P, Pe).mean()
            lb = np.mean(np.abs(Z[rows].mean(0) - ze)[half])
            return tv, fi, lb
        full = stats(np.arange(len(bits)))
        bs = np.array([stats(rng.integers(0, len(bits), len(bits))) for _ in range(n_boot)])
        out[lab] = {"tvd3": full[0], "tvd3_se": float(bs[:, 0].std(ddof=1)), "fid3": full[1],
                    "fid3_se": float(bs[:, 1].std(ddof=1)), "late_bias": full[2], "late_bias_se": float(bs[:, 2].std(ddof=1))}
    log(f"bootstrap CIs ({n_boot} shot resamples) for {len(out)} circuits")
    return out


# ----------------------------------------------------------------------------- 2. static readout at site 1
def site1_readout(items, ctx) -> dict:
    """At site 1 no reset has happened yet. ⟨Z_1⟩_rec = (1 − e01 − e10) z1 + (e10 − e01), with z1 the calibration
    model's site-1 value without readout error (gate noise only): a 2-parameter weighted LSQ over the 12 χ = 2
    circuits (GHZ: z1 ≈ 0 measures e10 − e01; ξ = 5: z1 = −0.57 measures the sum)."""
    X, y, w, rows = [], [], [], []
    for lab in CHI2_LABS:
        it = items[lab]
        sp = HW.family_spec(it["meta"]["family"], G)
        nz = copy.deepcopy(HW.calibration_noise(ctx, sp))
        nz.e01 = nz.e10 = 0.0
        z1 = float(M.Chain(N.instrument(sp, nz), N.init_rho(sp, nz), 2).z()[0])
        b = bits_of(it)[:, 0]
        zr = 1 - 2 * b.mean()
        se = math.sqrt(max(1 - zr ** 2, 1e-9) / len(b))
        # zr − z1 = e01 (−1 − z1) + e10 (1 − z1)
        X.append([-1 - z1, 1 - z1])
        y.append(zr - z1)
        w.append(1 / se ** 2)
        rows.append({"label": lab, "z1_model_no_readout": z1, "z1_device": zr, "z1_se": se})
    X, y, w = np.array(X), np.array(y), np.array(w)
    Mx = X.T @ (w[:, None] * X)
    beta = np.linalg.solve(Mx, X.T @ (w * y))
    cov = np.linalg.inv(Mx)
    chi2 = float(np.sum(w * (y - X @ beta) ** 2))
    out = {"e01_site1": float(beta[0]), "e01_site1_se": float(math.sqrt(cov[0, 0])), "e10_site1": float(beta[1]),
           "e10_site1_se": float(math.sqrt(cov[1, 1])), "chi2_red": chi2 / (len(y) - 2), "rows": rows}
    log(f"site-1 readout: e01 {beta[0]:.4f} ± {out['e01_site1_se']:.4f}, e10 {beta[1]:.4f} ± {out['e10_site1_se']:.4f}")
    return out


# ----------------------------------------------------------------------------- 3. X-memory excess
def true_transitions(fam: str, ctx, L: int = 60) -> tuple[float, float]:
    """Bulk transition probabilities a = P(s'=1|s=0), c = P(s'=0|s=1) of the *true* site values (no readout error)
    under the calibration model."""
    sp = HW.family_spec(fam, G)
    nz = copy.deepcopy(HW.calibration_noise(ctx, sp))
    nz.e01 = nz.e10 = 0.0
    P2 = M.Chain(N.instrument(sp, nz), N.init_rho(sp, nz), L).window_marginals(2)[L // 2]
    return float(P2[1] / (P2[0] + P2[1])), float(P2[2] / (P2[2] + P2[3]))


def x_memory(rec, ctx) -> dict:
    h = rec["metrics"]["headline"]
    t = rec["args"]["exp42"]["idle_dt"] * rec["args"]["exp42"]["dt_s"]
    out = {"t_idle_us": t * 1e6}
    for key in ("holo_ghz_z", "holo_ghz_x"):
        f = h["families"][key]
        lam = 1 - f["error_per_reuse_wmean"]
        se = f["error_per_reuse_wmean_se"]
        lam_m = float(np.mean(f["decay_ratio_model"]))
        R = lam / lam_m
        out[key] = {"lambda_device": lam, "lambda_device_se": se, "lambda_model": lam_m, "excess_factor": R,
                    "excess_factor_se": se / lam_m, "model_error_per_reuse": 1 - lam_m}
    R, Rse = out["holo_ghz_x"]["excess_factor"], out["holo_ghz_x"]["excess_factor_se"]
    out["excess_phase_flip_per_reuse"] = (1 - R) / 2
    out["excess_phase_flip_per_reuse_se"] = Rse / 2
    out["excess_phase_flip_per_measurement"] = (1 - math.sqrt(R)) / 2          # 2 measurements per reuse (site + reset)
    out["excess_phase_flip_per_measurement_se"] = Rse / (4 * math.sqrt(R))
    out["equivalent_T_phi_us"] = -t / math.log(R) * 1e6
    out["equivalent_T_phi_us_se"] = t / (R * math.log(R) ** 2) * Rse * 1e6
    out["equivalent_coherent_angle_rad"] = math.acos(R)
    out["equivalent_coherent_angle_rad_se"] = Rse / math.sqrt(1 - R ** 2)
    out["equivalent_frequency_offset_kHz"] = math.acos(R) / (2 * math.pi * t) * 1e-3
    out["equivalent_frequency_offset_kHz_se"] = out["equivalent_coherent_angle_rad_se"] / (2 * math.pi * t) * 1e-3
    ss = rec["metrics"]["star_summary"]
    b0 = str(ss["bonds"][0])
    out["bond_T2_us"] = ss["t2_us"][b0]
    out["bond_T1_us"] = ss["t1_us"][b0]
    out["p_T2_us"] = ss["t2_us"][str(ss["p"])]
    a_cal, c_cal = true_transitions("ghz_x", ctx)
    out["ghz_x_calibration_transitions"] = {"a_0to1": a_cal, "c_1to0": c_cal}
    a_z, c_z = true_transitions("ghz_z", ctx)
    out["ghz_z_calibration_transitions"] = {"a_0to1": a_z, "c_1to0": c_z}
    ez = out["holo_ghz_z"]
    out["ghz_z_excess_population_loss_per_reuse"] = 1 - ez["excess_factor"]
    out["ghz_z_excess_population_loss_per_reuse_se"] = ez["excess_factor_se"]
    log(f"X memory: excess factor {R:.5f} ± {Rse:.5f} → phase flip {out['excess_phase_flip_per_reuse']:.4f}/reuse, "
        f"T_φ {out['equivalent_T_phi_us']:.1f} µs, coherent {out['equivalent_coherent_angle_rad']:.3f} rad")
    return out


def glitch_profile(items, n_boot: int = 100, seed: int = 11) -> dict:
    """Model-light check of "does the readout of p degrade with repeated measurement?": the rate of isolated one-site
    flips of the record, r_{i−1} r_i r_{i+1} = 1 0 1 among 1 · 1 (and 0 1 0 among 0 · 0), in windows of site index i.
    In GHZ chains a true flip-and-back costs a·c ≲ 0.3 % (GHZ-X) or ≲ 0.01 % (GHZ-Z), so these rates are the
    one-site glitches (readout error or failed reset). SEs from shot bootstrap."""
    rng = np.random.default_rng(seed)
    wins = [(2, 5), (6, 20), (21, 50), (51, 100), (101, 199)]
    out = {"windows": wins}
    for lab in ["holo_ghz_z_L100", "holo_ghz_z_L200", "holo_ghz_x_L100", "holo_ghz_x_L200"]:
        b = bits_of(items[lab]).astype(np.int8)
        L = b.shape[1]
        rec = {}
        for lo_, hi_ in wins:
            if hi_ > L - 1:
                continue
            i = np.arange(lo_, hi_ + 1) - 1                     # 0-based site index of the middle bit
            p, c, n = b[:, i - 1], b[:, i], b[:, i + 1]

            def rates(rows):
                one = (p[rows] == 1) & (n[rows] == 1)
                zer = (p[rows] == 0) & (n[rows] == 0)
                return (float(((c[rows] == 0) & one).sum() / max(one.sum(), 1)),
                        float(((c[rows] == 1) & zer).sum() / max(zer.sum(), 1)))
            full = rates(np.arange(len(b)))
            bsr = np.array([rates(rng.integers(0, len(b), len(b))) for _ in range(n_boot)])
            rec[f"{lo_}-{hi_}"] = {"glitch_1to0": full[0], "glitch_1to0_se": float(bsr[:, 0].std(ddof=1)),
                                   "glitch_0to1": full[1], "glitch_0to1_se": float(bsr[:, 1].std(ddof=1))}
        out[lab] = rec
    log("glitch profile: " + ", ".join(f"{k} {v['glitch_1to0']:.4f}" for k, v in out["holo_ghz_z_L200"].items()))
    return out


# ----------------------------------------------------------------------------- 4. hidden-Markov fits
HMM_SHARED = {"P0": ["e01", "e10"], "P1": ["e01_1", "e10_1", "e01", "e10"], "R": ["e01", "e10", "rho0", "rho1"],
              "RP": ["e01_1", "e10_1", "e01", "e10", "rho0", "rho1"]}


def hmm_data(it, ctx):
    L = it["meta"]["L"]
    keys = list(it["counts"])
    w = np.array([it["counts"][k] for k in keys], float)
    B = (np.frombuffer("".join(keys).encode(), dtype=np.uint8).reshape(len(keys), L) - 48).astype(bool)
    sp = HW.family_spec(it["meta"]["family"], G)
    nz = copy.deepcopy(HW.calibration_noise(ctx, sp))
    nz.e01 = nz.e10 = 0.0
    z1 = float(M.Chain(N.instrument(sp, nz), N.init_rho(sp, nz), 2).z()[0])
    return B, w, (1 - z1) / 2                      # P(s_1 = 1) fixed by the referee (gate noise only)


def hmm_nll(B, w, p1, d, a, c) -> float:
    """−log likelihood of the recorded strings under a 2-state HMM: hidden true site values s_i (bond value copied
    to p) with transitions a = P(1|0), c = P(0|1); the recorded bit is s_i flipped by readout (e01, e10; e01_1, e10_1
    at site 1 if given) and, with probability rho_{s_{i−1}}, by a failed reset after the previous true value."""
    S_ = lambda e01, e10: np.array([[1 - e01, e01], [e10, 1 - e10]])
    E1 = S_(d["e01_1"], d["e10_1"]) if "e01_1" in d else S_(d["e01"], d["e10"])
    Sb = S_(d["e01"], d["e10"])
    T = np.array([[1 - a, a], [c, 1 - c]])
    Gm = np.zeros((2, 2, 2))
    for sp in (0, 1):
        rho = d.get("rho0", 0.0) if sp == 0 else d.get("rho1", 0.0)
        for s in (0, 1):
            e = (1 - rho) * Sb[s] + rho * Sb[1 - s]
            Gm[0, sp, s], Gm[1, sp, s] = T[sp, s] * e[0], T[sp, s] * e[1]
    al = np.where(B[:, :1], np.array([[(1 - p1) * E1[0, 1], p1 * E1[1, 1]]]),
                  np.array([[(1 - p1) * E1[0, 0], p1 * E1[1, 0]]]))
    ll = 0.0
    for i in range(1, B.shape[1]):
        cs = al.sum(1)
        ll += w @ np.log(cs)
        al = al / cs[:, None]
        al = np.where(B[:, i:i + 1], al @ Gm[1], al @ Gm[0])
    ll += w @ np.log(al.sum(1))
    return -float(ll)


def hmm_fit(model, DS, x0=None) -> dict:
    from scipy.optimize import minimize
    names = HMM_SHARED[model]
    ns, nc = len(names), len(DS)

    def split(x):
        return dict(zip(names, x[:ns])), x[ns:].reshape(nc, 2)

    def fg(x, h=1e-7):
        d, loc = split(x)
        base = [hmm_nll(B, w, p1, d, *loc[j]) for j, (B, w, p1) in enumerate(DS)]
        F = sum(base)
        g = np.zeros_like(x)
        for k in range(ns):
            xk = x.copy()
            xk[k] += h
            dk, _ = split(xk)
            g[k] = (sum(hmm_nll(B, w, p1, dk, *loc[j]) for j, (B, w, p1) in enumerate(DS)) - F) / h
        for j, (B, w, p1) in enumerate(DS):
            for m in range(2):
                l2 = loc[j].copy()
                l2[m] += h
                g[ns + 2 * j + m] = (hmm_nll(B, w, p1, d, *l2) - base[j]) / h
        return F, g
    if x0 is None:
        x0 = np.concatenate([[0.01] * ns, np.tile([0.03, 0.03], nc)])
    bnds = [(0.0, 0.3)] * ns + [(1e-6, 0.5)] * (2 * nc)
    r = minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=bnds, options={"maxiter": 500, "ftol": 1e-13, "gtol": 1e-3})
    # Fisher SEs from a central-difference Hessian of the gradient; parameters at the 0 bound are held fixed
    free = [k for k in range(len(r.x)) if r.x[k] > 2e-4]
    Hm = np.zeros((len(free), len(free)))
    for ii, k in enumerate(free):
        h = max(1e-5, 1e-3 * r.x[k])
        xp, xm = r.x.copy(), r.x.copy()
        xp[k] += h
        xm[k] -= h
        gp, gm = fg(xp)[1], fg(xm)[1]
        Hm[:, ii] = (gp[free] - gm[free]) / (2 * h)
    Hm = 0.5 * (Hm + Hm.T)
    cov = np.linalg.pinv(Hm)
    se = np.full(len(r.x), float("nan"))
    se[free] = np.sqrt(np.clip(np.diag(cov), 0, None))
    d, loc = split(r.x)
    dse, locse = split(se)
    return {"nll": float(r.fun), "n_params": len(r.x), "shared": {k: float(v) for k, v in d.items()},
            "shared_se": {k: float(v) for k, v in dse.items()},
            "transitions": [{"a_0to1": float(a), "a_se": float(sa), "c_1to0": float(c), "c_se": float(sc)}
                            for (a, c), (sa, sc) in zip(loc, locse)], "success": bool(r.success), "nfev": int(r.nfev)}


def hmm_all(items, ctx) -> dict:
    DS = [hmm_data(items[lab], ctx) for lab in CHI2_LABS]
    out = {"circuits": CHI2_LABS, "p1_fixed": [p for _, _, p in DS], "models": {}}
    for model in ("P0", "P1", "R", "RP"):
        t0 = time.perf_counter()
        f = hmm_fit(model, DS)
        out["models"][model] = f
        log(f"HMM {model}: −log L {f['nll']:.2f} ({time.perf_counter() - t0:.0f} s) " +
            ", ".join(f"{k} {v:.4f} ± {f['shared_se'][k]:.4f}" for k, v in f["shared"].items()))
    best = min(out["models"].values(), key=lambda f: 2 * f["n_params"] + 2 * f["nll"])
    for name, f in out["models"].items():
        f["delta_nll_vs_P0"] = out["models"]["P0"]["nll"] - f["nll"]
        f["aic"] = 2 * f["n_params"] + 2 * f["nll"]
        f["delta_aic_vs_best"] = f["aic"] - (2 * best["n_params"] + 2 * best["nll"])
    return out


# ----------------------------------------------------------------------------- 5. chi = 4 anomaly
def instrument_ext(spec, nz, phi=None, psi=None, rho=(0.0, 0.0), dephase_b=None):
    """Calibration instrument plus, after p is projected onto its true outcome s: a coherent Rz(phi[b] + s psi[b])
    on bond qubit b, an extra stochastic phase flip dephase_b[b]; and a failed reset: p starts the next step in |1⟩
    with probability rho[s] (a classical flag carried as an extra diagonal register). Returns (K, chi_total)."""
    k = spec.k
    n = k + 1
    chi = 2 ** k
    S_ = N.step_superop(spec.step, n, nz)
    idle = N.bond_idle_superop(k, nz)
    D = 2 * chi
    Proj = np.zeros((2, chi * chi, D * D), dtype=complex)
    for s in (0, 1):
        for a in range(chi):
            for b in range(chi):
                Proj[s, a * chi + b, (2 * a + s) * D + (2 * b + s)] = 1

    def emb(f):
        E = np.zeros((D * D, chi * chi), dtype=complex)
        for a in range(chi):
            for b in range(chi):
                E[(2 * a + f) * D + (2 * b + f), a * chi + b] = 1
        return E
    post = []
    for s in (0, 1):
        P = np.eye(chi * chi, dtype=complex)
        for b in range(k):
            ang = (phi[b] if phi is not None else 0.0) + (s * psi[b] if psi is not None else 0.0)
            if ang:
                P = N.sup_unitary(N.embed(S.rz(ang), (b,), k)) @ P
            if dephase_b is not None and dephase_b[b] > 0:
                P = N.sup_1q_channel(N.kraus_phase_flip(dephase_b[b]), b, k) @ P
        post.append(P)
    Kt = {(f, s): post[s] @ idle @ Proj[s] @ S_ @ emb(f) for f in (0, 1) for s in (0, 1)}
    conf = np.array([[1 - nz.e01, nz.e10], [nz.e01, 1 - nz.e10]])
    if not any(rho):
        return np.stack([sum(conf[r, s] * Kt[(0, s)] for s in (0, 1)) for r in (0, 1)]), chi
    C2 = 2 * chi

    def lift(Kb, f, fp):
        out = np.zeros((C2 * C2, C2 * C2), dtype=complex)
        for a in range(chi):
            for b in range(chi):
                col = (2 * a + f) * C2 + (2 * b + f)
                for a2 in range(chi):
                    for b2 in range(chi):
                        out[(2 * a2 + fp) * C2 + (2 * b2 + fp), col] = Kb[a2 * chi + b2, a * chi + b]
        return out
    K = []
    for r in (0, 1):
        acc = np.zeros((C2 * C2, C2 * C2), dtype=complex)
        for f in (0, 1):
            for s in (0, 1):
                for fp in (0, 1):
                    pf = rho[s] if fp == 1 else 1 - rho[s]
                    if pf and conf[r, s]:
                        acc += conf[r, s] * pf * lift(Kt[(f, s)], f, fp)
        K.append(acc)
    return np.stack(K), C2


def chain_ext(spec, nz, L, **kw) -> M.Chain:
    K, C = instrument_ext(spec, nz, **kw)
    r0 = N.init_rho(spec, nz)
    chi = 2 ** spec.k
    if C == chi:
        return M.Chain(K, r0, L)
    v = np.zeros(C * C, dtype=complex)
    R = r0.reshape(chi, chi)
    for a in range(chi):
        for b in range(chi):
            v[(2 * a) * C + 2 * b] = R[a, b]
    return M.Chain(K, v, L)


class Circ:
    def __init__(self, it, ctx, bits=None):
        m = it["meta"]
        self.lab, self.L, self.fam = it["label"], m["L"], m["family"]
        self.sp = HW.family_spec(self.fam, G)
        self.nz = HW.calibration_noise(ctx, self.sp)
        bits = bits_of(it) if bits is None else bits
        s = A.summarise(bits, HW.exact_chain(self.fam, self.L, G), None, seed=0)
        self.z, self.zse = np.array(s["z"]), np.array(s["z_se"])
        self.cb, self.cbse = np.array(s["cbar"]), np.array(s["cbar_se"])
        self.fd = s["fit_device"]
        self.r = np.arange(1, len(self.cb) + 1)
        self.lam_e = A.fit_decay_like(self.r, np.array(s["cbar_exact"]), self.fd)["lambda"]

    def chain(self, par: dict) -> M.Chain:
        nz = copy.deepcopy(self.nz)
        for key in ("e01", "e10", "gamma", "dephase", "depol"):
            if key in par:
                setattr(nz, key, par[key])
        if par.get("fit_model"):                    # the per-reuse fit model replaces the idle relaxation
            nz.t_idle = 0.0
        k = self.sp.k
        kw = {"phi": [par.get("phi0", 0.0), par.get("phi1", 0.0)][:k], "psi": [par.get("psi0", 0.0), par.get("psi1", 0.0)][:k]}
        if par.get("rho1", 0.0) > 0 or par.get("rho0", 0.0) > 0:
            kw["rho"] = (par.get("rho0", 0.0), par.get("rho1", 0.0))
        if "dephase_b0" in par:
            kw["dephase_b"] = [par["dephase_b0"], par.get("dephase_b1", 0.0)][:k]
        return chain_ext(self.sp, nz, self.L, **kw)

    def resid(self, par):
        ch = self.chain(par)
        cb = A.cbar_from_cov(ch.cov_matrix(), len(self.cb), self.L // 2)
        return np.concatenate([(ch.z() - self.z) / self.zse, (cb - self.cb) / np.maximum(self.cbse, 1e-4)])

    def score(self, par) -> dict:
        ch = self.chain(par)
        z = ch.z()
        cb = A.cbar_from_cov(ch.cov_matrix(), len(self.cb), self.L // 2)
        fl = A.fit_decay_like(self.r, cb, self.fd)
        return {"decay_ratio": (fl["lambda"] / self.lam_e) if fl else None,
                "chi2_site_z": float(np.mean(((z - self.z) / self.zse) ** 2)),
                "chi2_site_cbar": float(np.mean(((cb - self.cb) / np.maximum(self.cbse, 1e-4)) ** 2)),
                "cbar_r1": float(cb[0]), "late_z": float(np.mean(z[self.L // 2:])), "cbar": cb.tolist()}


def lsq(circs, keys, x0, lo, hi, fixed=None):
    from scipy.optimize import least_squares
    fixed = fixed or {}
    f = lambda x: np.concatenate([c.resid({**fixed, **dict(zip(keys, x))}) for c in circs])
    r = least_squares(f, np.array(x0, float), bounds=(lo, hi), x_scale="jac", max_nfev=300)
    dof = max(1, len(r.fun) - len(keys))
    chi2r = float(np.sum(r.fun ** 2) / dof)
    try:
        cov = np.linalg.pinv(r.jac.T @ r.jac) * max(1.0, chi2r)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(len(keys), np.nan)
    return {**fixed, **dict(zip(keys, map(float, r.x)))}, dict(zip(keys, map(float, se))), chi2r


def batch_se(items, ctx, labs, keys, x0, lo, hi, fixed=None, K=5):
    vals = []
    for j in range(K):
        circs = []
        for lab in labs:
            b = np.array_split(A.shuffle_rows(bits_of(items[lab]), 1), K)[j]
            circs.append(Circ(items[lab], ctx, b))
        p, _, _ = lsq(circs, keys, x0, lo, hi, fixed)
        vals.append([p[k] for k in keys])
    v = np.array(vals)
    return dict(zip(keys, map(float, v.std(axis=0, ddof=1) / math.sqrt(K))))


def chi4_anomaly(rec, items, ctx, xm, hmm) -> dict:
    tf = [Circ(items[lab], ctx) for lab in TFIM_LABS]
    gx = [Circ(items[lab], ctx) for lab in GHZX_LABS]
    phi_x = xm["equivalent_coherent_angle_rad"]
    fitp = dict(rec["metrics"]["noise_fit"]["chi2_joint"]["params"])
    rR = hmm["models"]["R"]["shared"]
    models = {}

    def add(name, par, free, note, circs=tf):
        models[name] = {"params": {k: v for k, v in par.items() if k != "fit_model"}, "free_params": free, "note": note,
                        "per_L": {c.lab: {k: v for k, v in c.score(par).items() if k != "cbar"} for c in circs}}
        rs = [v["decay_ratio"] for v in models[name]["per_L"].values()]
        log(f"χ=4 {name}: ratio " + " / ".join("—" if x is None else f"{x:.3f}" for x in rs))
    add("calibration", {}, 0, "calibration model (record)")
    add("chi2_fit_transfer", {**fitp, "fit_model": True}, 0, "per-reuse χ = 2 joint fit of the record (stochastic dephasing 4.2 %, e10 5 %)")
    add("reset_failure", {"rho1": rR["rho1"], "rho0": rR["rho0"], "e01": rR["e01"], "e10": rR["e10"]}, 0,
        "calibration + failed reset after a true 1 and static readout from the HMM (model R)")
    add("stochastic_dephasing", {"dephase_b0": xm["excess_phase_flip_per_reuse"], "dephase_b1": xm["excess_phase_flip_per_reuse"]}, 0,
        "calibration + the GHZ-X excess as a stochastic phase flip on both bond qubits")
    add("coherent_bond0_plus", {"phi0": phi_x}, 0, "calibration + Rz(+φ_X) on bond 0 (φ_X from the GHZ-X decay)")
    add("coherent_bond0_minus", {"phi0": -phi_x}, 0, "calibration + Rz(−φ_X) on bond 0 (φ_X from the GHZ-X decay)")
    lo, hi = [-1.5], [1.5]
    p, se, c2 = lsq(tf, ["phi1"], [0.2], lo, hi, fixed={"phi0": -phi_x})
    se_b = batch_se(items, ctx, TFIM_LABS, ["phi1"], [p["phi1"]], lo, hi, fixed={"phi0": -phi_x})
    add("coherent_bond0_minus_bond1_fitted", p, 1, f"Rz(−φ_X) on bond 0, Rz(φ1) on bond 1 fitted on tfim4 (χ²_red {c2:.2f})")
    models["coherent_bond0_minus_bond1_fitted"].update({"se_jac": se, "se_batch": se_b, "chi2_red": c2})
    best = None
    for x0 in ([-0.4, 0.3], [-0.2, 0.5], [0.3, -0.3], [0.4, 0.4]):       # the tfim4-only landscape has two minima
        p, se, c2 = lsq(tf, ["phi0", "phi1"], x0, [-1.5, -1.5], [1.5, 1.5])
        models.setdefault("_free_minima", []).append({"start": x0, "params": p, "chi2_red": c2})
        if best is None or c2 < best[2] - 1e-6:
            best = (p, se, c2)
    p, se, c2 = best
    add("coherent_free_2", p, 2, f"Rz(φ0), Rz(φ1) on the two bond qubits, both fitted on tfim4 (χ²_red {c2:.2f})")
    models["coherent_free_2"].update({"se_jac": se, "chi2_red": c2})
    # one joint fit: GHZ-X + tfim4, coherent phases (unconditional φ_b and outcome-conditional ψ_b), failed reset,
    # static readout
    keys = ["phi0", "psi0", "phi1", "psi1", "rho1", "e01", "e10"]
    lo7, hi7 = [-1.5, -1.5, -1.5, -1.5, 0, 0, 0], [1.5, 1.5, 1.5, 1.5, 0.3, 0.2, 0.2]
    p, se, c2 = lsq(gx + tf, keys, [-0.37, -0.06, 0.33, 0.17, 0.005, 0.015, 0.025], lo7, hi7)
    r_cal = np.concatenate([c.resid({}) for c in gx + tf])
    c2_cal = float(np.sum(r_cal ** 2) / len(r_cal))                    # calibration model, no free parameter
    add("joint_ghzx_tfim4", p, 7, f"GHZ-X + tfim4 jointly: coherent Rz(φ_b + s ψ_b) on both bonds, failed reset, static "
        f"readout (χ²_red {c2:.2f}; calibration model on the same data {c2_cal:.1f})", circs=gx + tf)
    models["joint_ghzx_tfim4"].update({"se_jac": se, "chi2_red": c2, "chi2_red_calibration_same_data": c2_cal})
    # curves for the figures (L = 200)
    c200, g200 = tf[-1], gx[-1]
    curves = {c200.lab: {"calibration + coherent bond phases (tfim4 fit)": c200.score(models["coherent_free_2"]["params"])["cbar"],
                         "χ = 2 per-reuse fit transferred (stochastic dephasing)": c200.score({**fitp, "fit_model": True})["cbar"]},
              g200.lab: {f"calibration + coherent bond phase {phi_x:.2f} rad": g200.score({"phi0": phi_x})["cbar"]}}
    return {"models": models, "figure_curves": curves}


def chi4_spectrum(ctx, coherent_params: dict, L: int = 80) -> dict:
    """Why a coherent bond phase raises the χ = 4 decay ratio: |eigenvalues| of the transfer channel E = K0 + K1 and the
    successive ratios C̄(r+1)/C̄(r) of the bulk correlator, for the ideal MPS, the calibration model and the calibration
    model plus the fitted coherent phases (coherent_free_2)."""
    sp = HW.family_spec("tfim4", G)
    nz = HW.calibration_noise(ctx, sp)
    out = {}
    for name, ch in (("ideal", M.Chain(M.ideal_instrument(sp), N.init_rho(sp, None), L)),
                     ("calibration", chain_ext(sp, nz, L)),
                     ("calibration_plus_coherent_phases", chain_ext(sp, nz, L, phi=[coherent_params.get("phi0", 0.0),
                                                                                    coherent_params.get("phi1", 0.0)]))):
        E = ch.E[0]
        ev = np.linalg.eigvals(E)
        ev = ev[np.argsort(-np.abs(ev))]
        cb = A.cbar_from_cov(ch.cov_matrix(), 30, L // 2)
        out[name] = {"abs_eigenvalues": [float(x) for x in np.abs(ev[:6])], "cbar_r1": float(cb[0]),
                     "cbar_successive_ratios_r1_to_12": [float(x) for x in cb[1:13] / cb[:12]]}
    return out


# ----------------------------------------------------------------------------- 6. per-reuse fit with reset error
def fit_with_reset(rec, summaries, ctx) -> dict:
    ds = [{"spec": HW.family_spec(summaries[lab]["_fam"], G), "L": summaries[lab]["L"], "z": np.array(summaries[lab]["z"]),
           "z_se": np.array(summaries[lab]["z_se"]), "cbar": np.array(summaries[lab]["cbar"]),
           "cbar_se": np.array(summaries[lab]["cbar_se"])} for lab in CHI2_LABS]
    x0 = {**rec["metrics"]["noise_fit"]["chi2_joint"]["params"], "reset_err": 1e-3}
    f = HW.fit_noise(ds, ctx, HW.FIT_KEYS + ("reset_err",), x0)
    log(f"per-reuse fit with reset error: reset_err {f['params']['reset_err']:.4f}, e10 {f['params']['e10']:.4f}, "
        f"χ²_red {f['chi2_red']:.2f}")
    return f


# ----------------------------------------------------------------------------- main
def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else str(v)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--job", default=JOB)
    ap.add_argument("--backend", default="ibm_fez")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--parts", nargs="*", default=None,
                    help="recompute only these parts (glitch, spectrum, bootstrap, site1, x_memory) into the existing re-analysis JSON")
    a = ap.parse_args(argv)
    hwdir = ROOT / "results" / "hardware"
    src = hwdir / f"{HW.NAME}_{a.backend}_{a.job}.json"
    rec = json.loads(src.read_text())
    pend = hwdir / f"{HW.NAME}_pending_{a.job}.json"
    t0 = time.perf_counter()
    ctx = context(rec)
    items = {it["label"]: it for it in rec["items"]}
    summ = reproduce(rec, ctx, items)
    for lab, s in summ.items():
        s["_fam"] = items[lab]["meta"]["family"]
    out = {"source_record": src.name, "job_id": rec["job_id"], "backend": rec["backend"],
           "context": {"t_sx_ns": ctx["cal"]["t_sx"] * 1e9, "t_2q_ns": ctx["cal"]["t_2q_median"] * 1e9,
                       "star": ctx["star"], "idle_dt": ctx["idle_dt"]},
           "calibration_at_submission": json.loads(pend.read_text())["args"]["exp42"]["star_summary"] if pend.exists() else None,
           "calibration_at_fetch": rec["metrics"]["star_summary"],
           "calibration_cycle": {"submission": json.loads(pend.read_text())["calibration"]["last_update"] if pend.exists() else None,
                                 "fetch": rec["calibration"]["last_update"]}}
    dst = hwdir / f"{HW.NAME}_{a.backend}_{a.job}_reanalysis.json"
    if a.parts:
        old = json.loads(dst.read_text())
        fns = {"glitch": lambda: glitch_profile(items), "bootstrap": lambda: bootstrap(items),
               "spectrum": lambda: chi4_spectrum(ctx, old["chi4_anomaly"]["coherent_free_2"]["params"]),
               "site1": lambda: site1_readout(items, ctx), "x_memory": lambda: x_memory(rec, ctx)}
        key = {"glitch": "glitch_profile", "site1": "site1_readout", "spectrum": "chi4_spectrum"}
        for part in a.parts:
            old[key.get(part, part)] = _clean(fns[part]())
        dst.write_text(json.dumps(old, indent=1))
        log(f"updated {', '.join(a.parts)} in {dst.relative_to(ROOT)}")
        return
    out["bootstrap"] = bootstrap(items)
    out["site1_readout"] = site1_readout(items, ctx)
    out["x_memory"] = x_memory(rec, ctx)
    out["glitch_profile"] = glitch_profile(items)
    out["hmm"] = hmm_all(items, ctx)
    ch4 = chi4_anomaly(rec, items, ctx, out["x_memory"], out["hmm"])
    out["chi4_anomaly"] = ch4["models"]
    out["figure_curves"] = ch4["figure_curves"]
    out["chi4_spectrum"] = chi4_spectrum(ctx, ch4["models"]["coherent_free_2"]["params"])
    out["fit_with_reset"] = fit_with_reset(rec, summ, ctx)
    out["wall_s"] = time.perf_counter() - t0
    dst.write_text(json.dumps(_clean(out), indent=1))
    log(f"wrote {dst.relative_to(ROOT)} ({out['wall_s']:.0f} s)")
    if not a.no_figures:
        import run
        res = json.loads((ROOT / "results" / "results.json").read_text())
        cfg = res["config"]
        files = run.figures(res["metrics"], ROOT / "results", cfg, hw=run.hw_overlay(ROOT / "results"))
        log("figures: " + ", ".join(files))


if __name__ == "__main__":
    main()
