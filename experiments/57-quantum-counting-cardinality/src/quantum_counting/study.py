"""The measurement code behind run.py, one function per README section."""
from __future__ import annotations

import math
import time

import numpy as np

from qcore import Circuit, get_backend

from . import hll as H
from .classical import binary_search_count, exact_scan, time_predicate_ns
from .data import distinct_stream, instance_rng, make_table
from .estimators import (boot_stats, coin_hits, fit_slope, grover_hits, iqae, lis_schedule, mlae_batch,
                         qpe_mhat, qpe_queries, random_mhat, random_phase_mhat, rel_errors,
                         sample_with_replacement, sample_without_replacement, schedule_queries)
from .grover import (counting_register_distribution, grover_layout, grover_power_circuit,
                     grover_restricted_unitary, grover_theta, index_register_distribution, mhat_from_k,
                     qpe_counting_circuit, qpe_distribution, qpe_error_bound, p_good)
from .resources import (grover_report, log2_binom, oracle_report, qpe_report_built, qpe_report_formula)

QUANTUM_ARMS = ("qpe1", "qpe5", "mlae", "iqae")
SLOPE_ARMS = ("qpe1", "qpe5", "mlae", "iqae", "samp_wr", "samp_wor")


# ============================================================================ [0] circuit checks
def verify_circuits(be, cfg: dict, seed: int, backend_name: str | None, log) -> dict:
    out: dict = {}
    # (a) oracles mark exactly the planted rows
    n = cfg["verify_oracle_n"]
    mism, checked = 0, 0
    for kind in ("range", "hash", "lookup"):
        for M in cfg["verify_oracle_Ms"]:
            pred = make_table(kind, n, M, seed)
            lay = grover_layout(n)
            c = Circuit(lay.n_qubits)
            for q in lay.index:
                c.h(q)
            pred.apply_oracle(c, lay.index, lay.scratch)
            psi = be.statevector(c).reshape(2 ** n, -1)
            anc_leak = float(np.abs(psi[:, 1:]).max()) if psi.shape[1] > 1 else 0.0
            flipped = set(np.nonzero(psi[:, 0].real < 0)[0].tolist())
            mism += len(flipped ^ set(pred.marked_rows().tolist())) + int(anc_leak > 1e-9)
            checked += 1
    out["oracle_marks"] = {"n": n, "instances": checked, "mismatched_rows": mism}
    log(f"  oracle marks: {checked} instances (range/hash/lookup, n = {n}), mismatched rows = {mism}")

    # (b) Grover powers follow sin^2((2k+1) theta)
    n = cfg["verify_grover_n"]
    dev = 0.0
    for kind in ("range", "hash", "lookup"):
        for M in cfg["verify_grover_Ms"]:
            pred = make_table(kind, n, M, seed)
            rows = pred.marked_rows()
            for k in range(cfg["verify_grover_k"] + 1):
                c, lay = grover_power_circuit(pred, k)
                p = index_register_distribution(be.probabilities(c), lay)
                dev = max(dev, abs(float(p[rows].sum()) - float(p_good(k, M, 2 ** n))))
    out["grover_powers"] = {"n": n, "qubits": grover_layout(n).n_qubits, "k_max": cfg["verify_grover_k"],
                            "max_abs_dev": dev}
    log(f"  Grover powers k <= {cfg['verify_grover_k']} at n = {n}: max |P_circuit - sin^2((2k+1)theta)| = {dev:.2e}")

    # (c) eigenphases of the Grover operator (standard sign = minus the IR circuit)
    eig = []
    for n_e, kind, M in cfg["verify_eig"]:
        pred = make_table(kind, n_e, M, seed)
        U = -grover_restricted_unitary(pred, be)
        ph = np.angle(np.linalg.eigvals(U))
        th = grover_theta(M, 2 ** n_e)
        err = max(float(np.min(np.abs(np.angle(np.exp(1j * (ph - s * 2 * th)))))) for s in (1, -1))
        rest = np.sort(np.abs(ph))
        eig.append({"n": n_e, "kind": kind, "M": M, "theta": th, "max_err_pm2theta": err,
                    "unitarity_err": float(np.abs(U.conj().T @ U - np.eye(len(U))).max())})
    out["eigenphases"] = eig
    log("  eigenphases: " + "; ".join(f"n={e['n']} M={e['M']}: |phase - (+-2theta)| <= {e['max_err_pm2theta']:.1e}" for e in eig))

    # (d) full QPE counting circuits vs the closed-form distribution
    rows = []
    for n_q, t, kind, M in cfg["verify_qpe"]:
        pred = make_table(kind, n_q, M, seed)
        c, lay = qpe_counting_circuit(pred, t)
        t0 = time.perf_counter()
        pk = counting_register_distribution(be.probabilities(c), lay)
        dt = time.perf_counter() - t0
        tv = 0.5 * float(np.abs(pk - qpe_distribution(t, M, 2 ** n_q)).sum())
        rows.append({"n": n_q, "t": t, "kind": kind, "M": M, "qubits": lay.n_qubits, "gates": len(c),
                     "two_qubit_gates": c.n_two_qubit_gates, "queries": 2 ** t - 1, "tv": tv, "sim_s": dt})
        log(f"  QPE n={n_q} t={t} {kind} M={M}: {lay.n_qubits} qubits, {len(c)} gates, TV(circuit, closed form) = {tv:.1e} ({dt:.1f} s)")
    out["qpe_vs_closed_form"] = rows

    # (e) shot-level run through backend.run with a fresh seed
    n_s, t_s, kind, M, shots = cfg["verify_shots"]
    pred = make_table(kind, n_s, M, seed)
    c, lay = qpe_counting_circuit(pred, t_s)
    for q in lay.counting:
        c.measure(q)
    fresh = int(instance_rng(seed, "shots-backend", n_s, t_s).integers(2 ** 31))
    res = get_backend(backend_name, seed=fresh).run(c, shots=shots)
    T = 2 ** t_s
    emp = np.zeros(T)
    for bits, cnt in res.counts.items():
        emp[int(bits, 2)] += cnt
    emp /= shots
    pa = qpe_distribution(t_s, M, 2 ** n_s)
    tv = 0.5 * float(np.abs(emp - pa).sum())
    rr = instance_rng(seed, "shots-ref", n_s, t_s)
    ref = [0.5 * float(np.abs(rr.multinomial(shots, pa) / shots - pa).sum()) for _ in range(400)]
    ks = np.repeat(np.arange(T), (emp * shots).round().astype(int))
    out["qpe_shots"] = {"n": n_s, "t": t_s, "kind": kind, "M": M, "shots": shots, "tv": tv,
                        "tv_sampling_ref_mean": float(np.mean(ref)), "tv_sampling_ref_q95": float(np.quantile(ref, 0.95)),
                        "median_mhat": float(np.median(mhat_from_k(ks, t_s, 2 ** n_s)))}
    log(f"  QPE shots ({shots}, backend.run, seed {fresh}): TV = {tv:.3f} vs multinomial reference "
        f"{np.mean(ref):.3f} (95% {np.quantile(ref, 0.95):.3f}); median M_hat = {out['qpe_shots']['median_mhat']:.2f} (M = {M})")
    return out


# ============================================================================ [1] scaling study
def _point(Q, err, rng, n_boot, keep: dict | None, key=None, mhat=None, M=None, extra=None) -> dict:
    st = boot_stats(err, rng, n_boot=n_boot)
    rec = {"Q": float(Q), **st, "frac_le_0.1": float(np.mean(err <= 0.1))}
    if mhat is not None and M:
        rec["mean_rel_bias"] = float(np.mean(mhat) / M - 1.0)
    if extra:
        rec.update(extra)
    if keep is not None:
        idx = rng.integers(0, len(err), size=(keep["B"], len(err)))
        keep.setdefault(key, []).append((float(Q), np.median(err[idx], axis=1), np.sqrt(np.mean(err[idx] ** 2, axis=1))))
    return rec


def scaling_instance(n: int, M: int, cfg: dict, seed: int) -> tuple[dict, dict]:
    """All arms for one table (N = 2^n rows, M marked). Returns (curves, bootstrap store)."""
    N = 2 ** n
    R, Rm, Ri, nb = cfg["R"], cfg["R_mlae"], cfg["R_iqae"], cfg["n_boot"]
    brng = instance_rng(seed, "boot", n, M)
    keep = {"B": cfg["n_boot_slope"]}
    pred = make_table("hash", n, M, seed)
    scan = exact_scan(pred)
    rpred = make_table("range", n, M, seed)
    bs_count, bs_evals = binary_search_count(rpred)
    arms: dict[str, list] = {a: [] for a in ("qpe1", "qpe5", "ctrl_phase1", "ctrl_phase5", "mlae", "ctrl_mlae_coin",
                                              "iqae", "samp_wr", "samp_wor", "iqae_paired_wor")}
    budgets = set()
    for t in range(1, n + cfg["t_extra"] + 1):
        for reps, arm, carm in ((1, "qpe1", "ctrl_phase1"), (cfg["qpe_reps"], "qpe5", "ctrl_phase5")):
            Q = qpe_queries(t, reps)
            budgets.add(Q)
            mh = qpe_mhat(instance_rng(seed, arm, n, M, t), t, M, N, R, reps)
            arms[arm].append(_point(Q, rel_errors(mh, M), brng, nb, keep, arm, mh, M, {"t": t}))
            mc = random_phase_mhat(instance_rng(seed, carm, n, M, t), t, N, R, reps)
            arms[carm].append(_point(Q, rel_errors(mc, M), brng, nb, None, None, mc, M, {"t": t}))
    shots = cfg["mlae_shots"]
    for J in range(cfg["mlae_J"][n] + 1):
        sch = lis_schedule(J)
        Q = schedule_queries(sch, shots)
        budgets.add(Q)
        hits = grover_hits(instance_rng(seed, "mlae", n, M, J), sch, shots, M, N, Rm)
        mh = N * np.sin(mlae_batch(hits, sch, shots)) ** 2
        arms["mlae"].append(_point(Q, rel_errors(mh, M), brng, nb, keep, "mlae", mh, M, {"k_max": sch[-1]}))
        ch = coin_hits(instance_rng(seed, "mlae-coin", n, M, J), sch, shots, Rm)
        mc = N * np.sin(mlae_batch(ch, sch, shots)) ** 2
        arms["ctrl_mlae_coin"].append(_point(Q, rel_errors(mc, M), brng, nb, None, None, mc, M, {"k_max": sch[-1]}))
    for r in cfg["iqae_eps_rel"]:
        rng = instance_rng(seed, "iqae", n, M, int(round(1e4 * r)))
        crng = instance_rng(seed, "iqae-paired-wor", n, M, int(round(1e4 * r)))
        res = [iqae(rng, M, N, r * M / N, shots_per_round=cfg["iqae_shots"]) for _ in range(Ri)]
        mh = np.array([x.a_hat for x in res]) * N
        qs = np.array([x.queries for x in res])
        cover = float(np.mean([(x.ci_lo * N <= M <= x.ci_hi * N) for x in res]))
        arms["iqae"].append(_point(qs.mean(), rel_errors(mh, M), brng, nb, keep, "iqae", mh, M,
                                   {"eps_rel": r, "Q_median": float(np.median(qs)), "ci_coverage": cover,
                                    "max_k": int(max(x.max_k for x in res))}))
        mc = np.array([sample_without_replacement(crng, int(q), M, N, 1)[0] for q in qs])
        arms["iqae_paired_wor"].append(_point(qs.mean(), rel_errors(mc, M), brng, nb, None, None, mc, M, {"eps_rel": r}))
    for Q in sorted(budgets):
        for arm, fn in (("samp_wr", sample_with_replacement), ("samp_wor", sample_without_replacement)):
            mh = fn(instance_rng(seed, arm, n, M, Q), Q, M, N, R)
            arms[arm].append(_point(Q, rel_errors(mh, M), brng, nb, keep, arm, mh, M))
    grid = np.unique(np.round(np.geomspace(1, 4 * N, cfg["classical_grid"])).astype(int))
    fine = {}
    for arm, fn in (("samp_wr", sample_with_replacement), ("samp_wor", sample_without_replacement)):
        meds = []
        for Q in grid:
            mh = fn(instance_rng(seed, arm + "-grid", n, M, int(Q)), int(Q), M, N, R)
            meds.append(float(np.median(rel_errors(mh, M))))
        fine[arm] = {"Q": grid.tolist(), "median": meds}
    mr = random_mhat(instance_rng(seed, "ctrl-random-mhat", n, M), N, R)
    curves = {
        "n": n, "N": N, "M": M, "selectivity": M / N, "exact_scan_count": scan, "exact_scan_Q": N,
        "white_box_binary_search": {"count": bs_count, "evaluations": bs_evals},
        "ctrl_random_mhat": boot_stats(rel_errors(mr, M), brng, n_boot=nb),
        "arms": arms, "classical_fine": fine,
    }
    return curves, keep


# ============================================================================ [2] slopes + crossover
def _window(arm: str, Qs, meds, N: int, cap: float) -> np.ndarray:
    Qs, meds = np.asarray(Qs), np.asarray(meds)
    ok = (meds > 0) & (meds < cap)
    if arm == "samp_wor":
        ok &= Qs <= N / 4
    return ok


def slopes_for(curves: dict, keep: dict, cap: float) -> dict:
    N = curves["N"]
    out = {}
    for arm in SLOPE_ARMS:
        pts = curves["arms"][arm]
        Qs = np.array([p["Q"] for p in pts])
        med = np.array([p["median"] for p in pts])
        rms = np.array([p["rms"] for p in pts])
        ok = _window(arm, Qs, med, N, cap)
        rec = {"window_Q": [float(Qs[ok].min()), float(Qs[ok].max())] if ok.any() else None}
        for metric, vals, col in (("median", med, 1), ("rms", rms, 2)):
            f = fit_slope(Qs[ok], vals[ok])
            boots = []
            if ok.sum() >= 3:
                kb = keep[arm]
                kb_ok = [kb[i] for i in np.nonzero(ok)[0]]
                B = len(kb_ok[0][1])
                for b in range(B):
                    boots.append(fit_slope(Qs[ok], [x[col][b] for x in kb_ok])["slope"])
                boots = np.array([v for v in boots if np.isfinite(v)])
                f["ci"] = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))] if len(boots) else None
            rec[metric] = f
        out[arm] = rec
    return out


def pooled_slopes(all_curves: list, all_keep: list, cap: float) -> dict:
    """One slope per arm pooled over every M < N/2 of one table size, errors normalised by the
    common prefactor sqrt((N - M)/M) of both theories."""
    out = {}
    for arm in SLOPE_ARMS:
        for metric, col in (("median", 1), ("rms", 2)):
            X, Y, BOOT = [], [], []
            for cv, kp in zip(all_curves, all_keep):
                N, M = cv["N"], cv["M"]
                if 2 * M >= N:
                    continue
                pts = cv["arms"][arm]
                Qs = np.array([p["Q"] for p in pts])
                vals = np.array([p[metric] for p in pts])
                med = np.array([p["median"] for p in pts])
                ok = _window(arm, Qs, med, N, cap) & (vals > 0)
                norm = math.sqrt((N - M) / M)
                for i in np.nonzero(ok)[0]:
                    X.append(Qs[i]); Y.append(vals[i] / norm); BOOT.append(kp[arm][i][col] / norm)
            f = fit_slope(X, Y)
            if len(X) >= 3:
                B = np.array(BOOT)
                bs = np.array([fit_slope(X, B[:, b])["slope"] for b in range(B.shape[1])])
                bs = bs[np.isfinite(bs)]
                f["ci"] = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
            out.setdefault(arm, {})[metric] = f
    return out


def first_Q_below(Qs, meds, eps: float):
    """Smallest *evaluated* budget from which the median relative error stays <= eps at every larger
    evaluated budget (no interpolation: QPE and MLAE only run at their discrete budgets; "stays" removes
    single lucky lattice points of the discrete QPE / binomial estimators)."""
    Qs, meds = np.asarray(Qs, float), np.asarray(meds, float)
    o = np.argsort(Qs)
    Qs, meds = Qs[o], meds[o]
    bad = np.nonzero(meds > eps)[0]
    if len(bad) == 0:
        return float(Qs[0])
    j = int(bad[-1]) + 1
    return float(Qs[j]) if j < len(Qs) else None


def crossover_for(curves: dict, eps_list, resolved: float = 0.5) -> dict:
    N, M = curves["N"], curves["M"]
    wor = {p["Q"]: p for p in curves["arms"]["samp_wor"]}
    out = {"N": N, "M": M, "selectivity": M / N, "arms": {}}
    for arm in QUANTUM_ARMS:
        pts = curves["arms"][arm]
        win, lose, tie = [], [], []
        ref_pts = curves["arms"]["iqae_paired_wor"] if arm == "iqae" else [wor[p["Q"]] for p in pts]
        for p, c in zip(pts, ref_pts):
            # a win/loss needs disjoint 95% CIs on the median AND an informative winner (median < resolved);
            # two estimates that both still return ~0 (relative error ~1) are a tie, not a win
            if p["median_ci"][1] < c["median_ci"][0] and p["median"] < resolved:
                win.append(p["Q"])
            elif c["median_ci"][1] < p["median_ci"][0] and c["median"] < resolved:
                lose.append(p["Q"])
            else:
                tie.append(p["Q"])
        rec = {"win_Q": win, "lose_Q": lose, "n_tie": len(tie), "n_lose_below_N": sum(1 for q in lose if q < N),
               "win_window": [min(win), max(win)] if win else None,
               "best_ratio": float(min((p["median"] / c["median"]) for p, c in zip(pts, ref_pts) if c["median"] > 0)) if any(c["median"] > 0 for c in ref_pts) else None}
        for eps in eps_list:
            rec[f"Q_needed_{eps}"] = first_Q_below([p["Q"] for p in pts], [p["median"] for p in pts], eps)
        out["arms"][arm] = rec
    for arm in ("samp_wr", "samp_wor"):
        fine = curves["classical_fine"][arm]
        out["arms"][arm] = {f"Q_needed_{eps}": first_Q_below(fine["Q"], fine["median"], eps) for eps in eps_list}
    for eps in eps_list:
        q_wr = 0.4549 * (N - M) / (M * eps ** 2)                       # median |z| = 0.674 sigma
        out[f"theory_{eps}"] = {"sampling_wr": q_wr, "sampling_wor": q_wr / (1 + q_wr / N),
                                "quantum_sqrt": math.sqrt(N / M) / eps}
    return out


# ============================================================================ [3] QPE bias (exact)
def qpe_bias_study(n: int, ts, near: int, step_half: int) -> dict:
    N = 2 ** n
    Ms = sorted(set(list(range(0, near + 1)) + list(range(N // 2 - near, N // 2 + 1, step_half))))
    out = {"n": n, "N": N, "Ms": Ms, "t": {}}
    min_cov = 1.0
    for t in ts:
        k = np.arange(2 ** t)
        mh = mhat_from_k(k, t, N)
        rows = []
        for M in Ms:
            p = qpe_distribution(t, M, N)
            mean = float(p @ mh)
            o = np.argsort(mh)
            cdf = np.cumsum(p[o])
            med = float(mh[o][np.searchsorted(cdf, 0.5)])
            mae = float(p @ np.abs(mh - M))
            cov = float(p[np.abs(mh - M) <= qpe_error_bound(t, M, N) + 1e-9].sum())
            min_cov = min(min_cov, cov)
            rows.append({"M": M, "mean": mean, "bias": mean - M, "median": med, "mae": mae, "bhmt_coverage": cov})
        out["t"][str(t)] = rows
    out["min_bhmt_coverage"] = min_cov
    out["bhmt_guarantee"] = 8 / math.pi ** 2
    return out


def _median_of_r_pmf(p_sorted: np.ndarray, r: int) -> np.ndarray:
    """pmf of the median of r i.i.d. draws (r odd) from a discrete pmf given on sorted support."""
    from math import comb
    F = np.clip(np.cumsum(p_sorted), 0.0, 1.0)
    Fm = np.concatenate([[0.0], F[:-1]])
    h = (r + 1) // 2
    G = lambda x: sum(comb(r, j) * x ** j * (1 - x) ** (r - j) for j in range(h, r + 1))
    return G(F) - G(Fm)


def qpe_tail_study(n: int, ts, band_starts, band_width: int, reps: int, fit_from_t: int) -> dict:
    """Exact (closed-form, no sampling) RMS and median relative error of the single-readout and
    median-of-r QPE estimators, averaged over a band of consecutive M (averages out the fractional
    part of 2^t theta / pi that makes single instances lucky or unlucky), against the exact RMS of
    sampling with replacement sqrt((N - M) / (M Q))."""
    N = 2 ** n
    out = {"n": n, "N": N, "t": list(ts), "reps": reps, "bands": []}
    for M0 in band_starts:
        Ms = list(range(M0, M0 + band_width))
        rec = {"M_from": M0, "M_to": M0 + band_width - 1, "Q1": [], "Qr": [], "rms1": [], "rmsr": [],
               "med1": [], "medr": [], "samp_wr_rms_at_Q1": [], "samp_wr_rms_at_Qr": []}
        for t in ts:
            mh = mhat_from_k(np.arange(2 ** t), t, N)
            o = np.argsort(mh)
            x = mh[o]
            ms1, msr, md1, mdr = [], [], [], []
            for M in Ms:
                p = qpe_distribution(t, M, N)[o]
                pr = _median_of_r_pmf(p, reps)
                e = np.abs(x - M) / M
                ms1.append(float(p @ e ** 2)); msr.append(float(pr @ e ** 2))
                oe = np.argsort(e)
                md1.append(float(e[oe][np.searchsorted(np.cumsum(p[oe]), 0.5)]))
                mdr.append(float(e[oe][np.searchsorted(np.cumsum(pr[oe]), 0.5)]))
            Q1, Qr = 2 ** t - 1, reps * (2 ** t - 1)
            rec["Q1"].append(Q1); rec["Qr"].append(Qr)
            rec["rms1"].append(math.sqrt(np.mean(ms1))); rec["rmsr"].append(math.sqrt(np.mean(msr)))
            rec["med1"].append(float(np.mean(md1))); rec["medr"].append(float(np.mean(mdr)))
            rec["samp_wr_rms_at_Q1"].append(float(np.mean([math.sqrt((N - M) / (M * Q1)) for M in Ms])))
            rec["samp_wr_rms_at_Qr"].append(float(np.mean([math.sqrt((N - M) / (M * Qr)) for M in Ms])))
        k = [i for i, t in enumerate(ts) if t >= fit_from_t]
        sel = lambda a: [a[i] for i in k]
        rec["slope_rms1"] = fit_slope(sel(rec["Q1"]), sel(rec["rms1"]))
        rec["slope_rmsr"] = fit_slope(sel(rec["Qr"]), sel(rec["rmsr"]))
        rec["slope_med1"] = fit_slope(sel(rec["Q1"]), sel(rec["med1"]))
        rec["slope_medr"] = fit_slope(sel(rec["Qr"]), sel(rec["medr"]))
        out["bands"].append(rec)
    return out


# ============================================================================ [4] HyperLogLog
def hll_study(cfg: dict, seed: int, table_n: int, table_Ms) -> dict:
    ps = cfg["hll_ps"]
    out: dict = {"ps": ps, "m": [2 ** p for p in ps], "memory_bits": [H.memory_bits(2 ** p) for p in ps],
                 "theory_rse": [H.theory_rse(2 ** p) for p in ps]}
    brng = instance_rng(seed, "hll-boot")

    def summarise(errs: np.ndarray) -> dict:
        st = boot_stats(errs, brng, n_boot=cfg["n_boot"])
        idx = brng.integers(0, len(errs), size=(cfg["n_boot"], len(errs)))
        bias_b = errs[idx].mean(axis=1)
        return {"bias": float(errs.mean()), "bias_ci": [float(np.quantile(bias_b, 0.025)), float(np.quantile(bias_b, 0.975))],
                "rmse": float(np.sqrt(np.mean(errs ** 2))), "rmse_ci": st["rms_ci"], "std": float(errs.std(ddof=1)),
                "median_abs": float(np.median(np.abs(errs)))}

    # (a) large random set with duplicates: error vs memory
    D, R = cfg["hll_D_large"], cfg["hll_R"]
    errs = {e: {p: [] for p in ps} for e in H.ESTIMATORS}
    t_ins, n_ins = 0.0, 0
    for r in range(R):
        stream = distinct_stream(D, cfg["hll_dup"], instance_rng(seed, "hll-large", r))
        Dtrue = len(np.unique(stream))
        t0 = time.perf_counter()
        h = H.hash64(stream, salt=int(instance_rng(seed, "hll-salt", r).integers(2 ** 62)))
        for p in ps:
            reg = H.registers(h, p)
            for e, f in H.ESTIMATORS.items():
                errs[e][p].append(f(reg) / Dtrue - 1.0)
        t_ins += time.perf_counter() - t0
        n_ins += len(stream) * len(ps)
    out["large_set"] = {"D": D, "dup_factor": cfg["hll_dup"], "R": R,
                        "ns_per_insert": 1e9 * t_ins / n_ins,
                        "by_estimator": {e: [summarise(np.array(errs[e][p])) for p in ps] for e in H.ESTIMATORS}}
    # (b) bias vs cardinality
    grid_out = {}
    for p in cfg["hll_bias_ps"]:
        rows = []
        for Dg in cfg["hll_D_grid"]:
            er = {e: [] for e in H.ESTIMATORS}
            for r in range(cfg["hll_R_grid"]):
                h = H.hash64(np.arange(Dg, dtype=np.uint64), salt=int(instance_rng(seed, "hll-grid", p, Dg, r).integers(2 ** 62)))
                reg = H.registers(h, p)
                for e, f in H.ESTIMATORS.items():
                    er[e].append(f(reg) / Dg - 1.0)
            rows.append({"D": Dg, **{e: summarise(np.array(v)) for e, v in er.items()}})
        grid_out[str(2 ** p)] = rows
    out["bias_vs_cardinality"] = grid_out
    # (c) the table's own marked-row stream (one pass = N predicate evaluations)
    tab = []
    for M in table_Ms:
        pred = make_table("hash", table_n, M, seed)
        rows = pred.marked_rows()
        er = {p: [] for p in ps}
        for r in range(cfg["hll_R"]):
            h = H.hash64(rows.astype(np.uint64), salt=int(instance_rng(seed, "hll-table", M, r).integers(2 ** 62)))
            for p in ps:
                er[p].append(H.estimate_ertl(H.registers(h, p)) / M - 1.0)
        tab.append({"M": M, "N": 2 ** table_n, "predicate_evaluations": 2 ** table_n,
                    "rel_rmse": [float(np.sqrt(np.mean(np.square(er[p])))) for p in ps],
                    "median_abs": [float(np.median(np.abs(er[p]))) for p in ps]})
    out["table_stream"] = tab
    return out


# ============================================================================ [5] circuit costs
def cost_study(cfg: dict, seed: int, crossovers: dict, timing: dict) -> dict:
    out: dict = {"oracles": [], "grover": [], "qpe_check": None, "deepest": [], "per_estimate": []}
    for n in cfg["cost_ns"]:
        for M in cfg["cost_Ms"][str(n)]:
            row = {"n": n, "M": M, "log2_binom_bits": log2_binom(2 ** n, M)}
            for kind in ("range", "hash", "lookup"):
                pred = make_table(kind, n, M, seed)
                row[kind] = {"plain": oracle_report(pred), "controlled": oracle_report(pred, controlled=True)}
            out["oracles"].append(row)
        for kind in ("range", "hash", "lookup"):
            pred = make_table(kind, n, max(1, 2 ** n // 16), seed)
            out["grover"].append({"n": n, "kind": kind, "M": pred.M, "G": grover_report(pred),
                                  "cG": grover_report(pred, controlled=True)})
    n_b, t_b = cfg["cost_qpe_build"]
    pred = make_table("hash", n_b, max(1, 2 ** n_b // 16), seed)
    built = qpe_report_built(pred, t_b)
    form = qpe_report_formula(pred, t_b)
    out["qpe_check"] = {"n": n_b, "t": t_b, "M": pred.M, "built": built, "formula": form,
                        "match": all(built[k] == form[k] for k in ("n_gates", "n_ccx", "cx_equiv"))}
    for n in cfg["ns"]:
        pred = make_table("hash", n, max(1, 2 ** n // 16), seed)
        cg = grover_report(pred, controlled=True)
        g = grover_report(pred)
        t = n + cfg["t_extra"]
        q = qpe_report_formula(pred, t, cg)
        kmax = 2 ** cfg["mlae_J"][n]
        out["deepest"].append({"n": n, "M": pred.M, "qpe_t": t, "qpe": q,
                               "mlae_k_max": kmax, "mlae_circuit": {"queries": kmax, "cx_equiv": kmax * g["cx_equiv"],
                                                                     "depth_upper": kmax * g["depth"], "n_qubits": g["n_qubits"]}})
    eps = cfg["cost_eps"]
    for key, cv in crossovers.items():
        n, M = cv["N"].bit_length() - 1, cv["M"]
        pred, lk = make_table("hash", n, M, seed), make_table("lookup", n, M, seed)
        ops = {"hash": (grover_report(pred), grover_report(pred, controlled=True)),
               "lookup": (grover_report(lk), grover_report(lk, controlled=True))}
        qc = cv["arms"]["samp_wor"].get(f"Q_needed_{eps}")
        tm = timing[str(n)]
        rec = {"n": n, "M": M, "selectivity": M / 2 ** n, "eps": eps,
               "classical_wor_evals": qc, "classical_wor_time_s": qc * tm["ns_per_row"] * 1e-9 if qc else None,
               "exact_scan_evals": 2 ** n, "exact_scan_time_s": tm["scan_s"], "arms": {}}
        best = None
        for arm in QUANTUM_ARMS:
            q = cv["arms"][arm].get(f"Q_needed_{eps}")
            if q is None:
                rec["arms"][arm] = None
                continue
            k = 1 if arm in ("qpe1", "qpe5") else 0            # QPE uses controlled-G, MLAE / IQAE plain G
            a = {"queries": q}
            for kind, pair in ops.items():
                a[f"cx_equiv_{kind}"] = q * pair[k]["cx_equiv"]
                a[f"depth_{kind}"] = q * pair[k]["depth"]
            a["break_even_gate_time_s_vs_scan"] = tm["scan_s"] / a["cx_equiv_hash"]
            a["break_even_layer_time_s_vs_scan"] = tm["scan_s"] / a["depth_hash"]
            a["break_even_gate_time_s_vs_sampling"] = (qc * tm["ns_per_row"] * 1e-9) / a["cx_equiv_hash"] if qc else None
            rec["arms"][arm] = a
            if best is None or a["cx_equiv_hash"] < rec["arms"][best]["cx_equiv_hash"]:
                best = arm
        rec["best_arm_by_gates"] = best
        out["per_estimate"].append(rec)
    return out


def timing_study(ns, seed: int) -> dict:
    out = {}
    for n in ns:
        pred = make_table("hash", n, 2 ** n // 16, seed)
        out[str(n)] = time_predicate_ns(pred)
    return out
