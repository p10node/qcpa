"""Statistics of L-bit site strings (device, rehearsal or model) against the exact referee and the noise models.

Conventions: `bits` is a (shots × L) uint8 array, bits[:, i] = site i + 1 (the harness's qubit-ordered counts of the
`sites` register: s[i] = clbit i). Z = 1 − 2 bit.

Quantities (all with shot-noise CIs):
  * z_i = ⟨Z_i⟩ ± SE (binomial);
  * C̄(r) = mean over i ∈ [0, W) of the connected correlation C(i, i + r) = ⟨Z_i Z_{i+r}⟩ − ⟨Z_i⟩⟨Z_{i+r}⟩, W = L/2,
    r ≤ L/2 (a fixed window of anchors, so the r-dependence is not biased by the transient); SE by batch means
    (20 batches of shots);
  * decay fit C̄(r) = A λ^r (weighted LSQ on ln C̄ over the leading r with C̄ > 3 SE), ξ = −1/ln λ; the exact and
    the model curves are fitted on the same r points with the same weights (fit_decay_like), so λ_device / λ_exact
    is the measured decay per reuse even when C̄ has several modes (χ = 4);
  * drift: residual δ_i = z_i(device) − z_i(exact) fitted to δ_∞ (1 − μ^i) [build-up of bias with rate 1 − μ per
    reuse] and, separately, a linear slope of z_i(device) − z_i(model) over the second half of the chain, model = the
    stationary calibration noise model (a slope there is accumulation the per-reuse model does not have: leakage,
    heating, drift during the shot); χ² per site of z against the exact and against the model;
  * windowed decay: λ fitted on four consecutive windows of anchors → does the error per reuse grow along the chain?
  * TVD and Bhattacharyya fidelity F_i = (Σ_x √(p̂ p))² of every 2- and 3-site window marginal vs exact; the
    per-site "fidelity proxy" is F_i of the 3-site window starting at i. Controls at the same shot count: the ideal
    sampler (exact sequential sampling, seeded), the uniform sampler, and the product of exact single-site marginals;
    the noise-model prediction is given both exactly and sampled at the device's shot count (TVD is not additive, so
    the sampled one is what a device that follows the model would score).
"""
from __future__ import annotations

import math

import numpy as np

N_BATCH = 20


# ----------------------------------------------------------------------------- data conversion
def bits_from_counts(counts: dict, L: int) -> np.ndarray:
    keys = list(counts)
    if any(len(k) != L for k in keys):
        raise ValueError(f"count keys are not {L}-bit strings")
    B = np.frombuffer("".join(keys).encode(), dtype=np.uint8).reshape(len(keys), L) - 48
    return np.repeat(B, [counts[k] for k in keys], axis=0).astype(np.uint8)


def shuffle_rows(bits: np.ndarray, seed: int) -> np.ndarray:
    """Counts lose the shot order; batch means need exchangeable batches, so shuffle (seeded) once."""
    rng = np.random.default_rng(seed)
    return bits[rng.permutation(len(bits))]


# ----------------------------------------------------------------------------- one- and two-point statistics
def z_stats(bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Z = 1.0 - 2.0 * bits
    z = Z.mean(axis=0)
    return z, np.sqrt(np.maximum(1 - z ** 2, 1e-12) / len(bits))


def cov_from_bits(bits: np.ndarray) -> np.ndarray:
    Z = 1.0 - 2.0 * bits
    mu = Z.mean(axis=0)
    return (Z.T @ Z) / len(Z) - np.outer(mu, mu)


def cbar_from_cov(C: np.ndarray, rmax: int | None = None, W: int | None = None) -> np.ndarray:
    """C̄(r), r = 1 … rmax: mean of C[i, i + r] over anchors i ∈ [0, W)."""
    L = C.shape[0]
    W = W or L // 2
    rmax = rmax or L - W
    rmax = min(rmax, L - W)
    return np.array([float(np.mean(C[np.arange(W), np.arange(W) + r])) for r in range(1, rmax + 1)])


def cbar_stats(bits: np.ndarray, rmax: int | None = None, W: int | None = None, n_batch: int = N_BATCH):
    full = cbar_from_cov(cov_from_bits(bits), rmax, W)
    parts = np.array_split(np.arange(len(bits)), n_batch)
    bm = np.array([cbar_from_cov(cov_from_bits(bits[ix]), rmax, W) for ix in parts])
    se = bm.std(axis=0, ddof=1) / math.sqrt(n_batch)
    return full, se


def window_marginals_emp(bits: np.ndarray, m: int) -> np.ndarray:
    L = bits.shape[1]
    w = 1 << np.arange(m)[::-1]
    out = np.zeros((L - m + 1, 2 ** m))
    for i in range(L - m + 1):
        idx = bits[:, i:i + m].astype(np.int64) @ w
        out[i] = np.bincount(idx, minlength=2 ** m) / len(bits)
    return out


def tvd_rows(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    return 0.5 * np.abs(P - Q).sum(axis=1)


def bhattacharyya_rows(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    return np.sum(np.sqrt(np.clip(P, 0, None) * np.clip(Q, 0, None)), axis=1) ** 2


def product_marginals(z: np.ndarray, m: int) -> np.ndarray:
    """Window marginals of independent bits with P(bit = 1) = (1 − z_i)/2 (structure-removing control)."""
    p1 = (1 - z) / 2
    L = len(z)
    out = np.zeros((L - m + 1, 2 ** m))
    for i in range(L - m + 1):
        for x in range(2 ** m):
            pr = 1.0
            for d in range(m):
                b = (x >> (m - 1 - d)) & 1
                pr *= p1[i + d] if b else 1 - p1[i + d]
            out[i, x] = pr
    return out


# ----------------------------------------------------------------------------- fits
def fit_decay(r, c, se, min_points: int = 3, snr: float = 3.0, rmax: int | None = None) -> dict | None:
    """Weighted LSQ of ln C̄ = ln A + r ln λ on points with C̄ > snr·SE (σ_ln = SE/C̄), χ²-inflated covariance."""
    r, c, se = (np.asarray(v, dtype=float) for v in (r, c, se))
    ok = (c > snr * np.maximum(se, 1e-12))
    if rmax is not None:
        ok &= r <= rmax
    # stop at the first point that falls below the threshold (later upward noise is not signal)
    if ok.any():
        first_bad = np.argmax(~ok) if (~ok).any() else len(ok)
        ok[first_bad:] = False
    if ok.sum() < min_points:
        return None
    x, y = r[ok], np.log(c[ok])
    w = (c[ok] / np.maximum(se[ok], 1e-12)) ** 2
    A_ = np.stack([np.ones_like(x), x], axis=1)
    Mx = A_.T @ (w[:, None] * A_)
    beta = np.linalg.solve(Mx, A_.T @ (w * y))
    dof = len(x) - 2
    chi2 = float(np.sum(w * (y - A_ @ beta) ** 2))
    cov = np.linalg.inv(Mx) * (max(1.0, chi2 / dof) if dof > 0 else 1.0)
    lam = math.exp(beta[1])
    lam_se = lam * math.sqrt(cov[1, 1])
    xi = math.inf if lam >= 1 else -1.0 / math.log(lam)
    return {"A": math.exp(beta[0]), "A_se": math.exp(beta[0]) * math.sqrt(cov[0, 0]), "lambda": lam, "lambda_se": lam_se,
            "xi": xi, "r_used": [int(v) for v in x], "w_used": [float(v) for v in w], "n_points": int(ok.sum()),
            "chi2_red": chi2 / dof if dof > 0 else None}


def fit_decay_like(r, c, fit: dict | None) -> dict | None:
    """Fit a noiseless curve (exact / model) with exactly the r points and weights the data fit `fit` used, so a
    multi-mode C̄(r) (χ = 4) is reduced to one λ the same way for data, model and exact."""
    if not fit:
        return None
    r, c = np.asarray(r, float), np.asarray(c, float)
    idx = np.searchsorted(r, np.asarray(fit["r_used"], float))
    cc = c[idx]
    if np.any(cc <= 0):
        return None
    x, y, w = r[idx], np.log(cc), np.asarray(fit["w_used"], float)
    A_ = np.stack([np.ones_like(x), x], axis=1)
    beta = np.linalg.solve(A_.T @ (w[:, None] * A_), A_.T @ (w * y))
    lam = math.exp(beta[1])
    return {"A": math.exp(beta[0]), "lambda": lam, "xi": math.inf if lam >= 1 else -1.0 / math.log(lam),
            "r_used": fit["r_used"]}


def fit_decay_exact(r, c, rmax: int | None = None, floor: float = 1e-6) -> dict | None:
    """Same fit on a noiseless curve (model / exact): unit weights in ln space on the points above `floor`, over the
    same r range as the data fit (pass rmax = last r used by the data)."""
    r, c = np.asarray(r, float), np.asarray(c, float)
    ok = c > floor
    if rmax is not None:
        ok &= r <= rmax
    if ok.any():
        first_bad = np.argmax(~ok) if (~ok).any() else len(ok)
        ok[first_bad:] = False
    if ok.sum() < 2:
        return None
    x, y = r[ok], np.log(c[ok])
    b, a = np.polyfit(x, y, 1)
    lam = math.exp(b)
    return {"A": math.exp(a), "lambda": lam, "xi": math.inf if lam >= 1 else -1.0 / math.log(lam),
            "r_used": [int(v) for v in x]}


def fit_bias_buildup(i, d, se) -> dict | None:
    """δ_i = δ_∞ (1 − μ^{i+1}): grid over μ then a bounded scalar refinement (closed-form δ_∞ for each μ), weighted
    by 1/SE². The rate 1 − μ is the per-reuse relaxation rate of the single-site bias (for GHZ-Z it is the same
    per-reuse error as the correlation decay, measured from a different statistic)."""
    from scipy.optimize import minimize_scalar
    i, d, se = (np.asarray(v, float) for v in (i, d, se))
    w = 1 / np.maximum(se, 1e-9) ** 2

    def chi2_of(mu):
        f = 1 - mu ** (i + 1)
        den = np.sum(w * f * f)
        if den <= 0:
            return 1e300, 0.0
        dinf = float(np.sum(w * f * d) / den)
        return float(np.sum(w * (d - dinf * f) ** 2)), dinf

    grid = np.concatenate([np.linspace(0.0, 0.99, 100), 1 - np.logspace(-2, -4, 30)])
    vals = [chi2_of(m)[0] for m in grid]
    k = int(np.argmin(vals))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    res = minimize_scalar(lambda m: chi2_of(m)[0], bounds=(lo, hi), method="bounded", options={"xatol": 1e-6})
    mu = float(res.x) if res.fun <= vals[k] else float(grid[k])
    chi2, dinf = chi2_of(mu)
    dof = max(1, len(i) - 2)
    return {"delta_inf": dinf, "mu": mu, "rate_per_reuse": 1 - mu, "chi2_red": chi2 / dof}


def bias_buildup_batches(bits: np.ndarray, z_ref: np.ndarray, n_batch: int = 10) -> dict | None:
    """fit_bias_buildup on the full data plus the spread over shot batches (SE = std / √K)."""
    idx = np.arange(bits.shape[1])
    z, zse = z_stats(bits)
    full = fit_bias_buildup(idx, z - z_ref, zse)
    if full is None:
        return None
    rates, dinfs = [], []
    for ix in np.array_split(np.arange(len(bits)), n_batch):
        zb, zbse = z_stats(bits[ix])
        f = fit_bias_buildup(idx, zb - z_ref, zbse)
        if f:
            rates.append(f["rate_per_reuse"])
            dinfs.append(f["delta_inf"])
    full["rate_se"] = float(np.std(rates, ddof=1) / math.sqrt(len(rates))) if len(rates) > 1 else None
    full["delta_inf_se"] = float(np.std(dinfs, ddof=1) / math.sqrt(len(dinfs))) if len(dinfs) > 1 else None
    full["significant"] = bool(full["delta_inf_se"] and abs(full["delta_inf"]) > 5 * full["delta_inf_se"]
                               and full["rate_se"] is not None and full["rate_se"] < 0.5 * full["rate_per_reuse"])
    return full


def linear_slope(i, d, se) -> dict:
    i, d, se = (np.asarray(v, float) for v in (i, d, se))
    w = 1 / np.maximum(se, 1e-9) ** 2
    A_ = np.stack([np.ones_like(i), i], axis=1)
    Mx = A_.T @ (w[:, None] * A_)
    beta = np.linalg.solve(Mx, A_.T @ (w * d))
    dof = max(1, len(i) - 2)
    chi2 = float(np.sum(w * (d - A_ @ beta) ** 2))
    cov = np.linalg.inv(Mx) * max(1.0, chi2 / dof)
    return {"slope_per_site": float(beta[1]), "slope_se": float(math.sqrt(cov[1, 1])),
            "z_score": float(beta[1] / math.sqrt(cov[1, 1])), "chi2_red": chi2 / dof}


def batch_slope(bits: np.ndarray, z_ref: np.ndarray, idx: np.ndarray, n_batch: int = N_BATCH) -> dict:
    """Unweighted LSQ slope of z_i(data) − z_ref_i over sites idx; SE by batch means over shots (the z_i of one
    shot batch are correlated along the chain through the state's own correlations, so per-site SEs would
    overstate the significance)."""
    def slope(b):
        d = (1.0 - 2.0 * b[:, idx]).mean(axis=0) - z_ref[idx]
        return float(np.polyfit(idx.astype(float), d, 1)[0])
    s0 = slope(bits)
    parts = np.array_split(np.arange(len(bits)), n_batch)
    sb = np.array([slope(bits[ix]) for ix in parts])
    se = float(sb.std(ddof=1) / math.sqrt(n_batch))
    return {"slope_per_site": s0, "slope_se": se, "z_score": s0 / se if se > 0 else None, "method": "batch means"}


# ----------------------------------------------------------------------------- per-circuit summary
def summarise(bits: np.ndarray, exact, model=None, seed: int = 0, rmax_fit: int | None = None,
              windows: int = 4) -> dict:
    """bits vs the exact mps.Chain `exact` (and optionally a noisy-model Chain `model`). Returns arrays + scalars."""
    S_, L = bits.shape
    bits = shuffle_rows(bits, seed)
    z, zse = z_stats(bits)
    ze = exact.z()
    Ce = exact.cov_matrix()
    W = L // 2
    cb, cbse = cbar_stats(bits, None, W)
    r = np.arange(1, len(cb) + 1)
    cbe = cbar_from_cov(Ce, None, W)
    fit_dev = fit_decay(r, cb, cbse, rmax=rmax_fit)
    rm = max(fit_dev["r_used"]) if fit_dev else None
    fit_ex = fit_decay_like(r, cbe, fit_dev)
    out = {"L": L, "shots": S_, "z": z.tolist(), "z_se": zse.tolist(), "z_exact": ze.tolist(),
           "cbar": cb.tolist(), "cbar_se": cbse.tolist(), "cbar_exact": cbe.tolist(),
           "fit_device": fit_dev, "fit_exact_same_r": fit_ex}
    if model is not None:
        zm = model.z()
        Cm = model.cov_matrix()
        cbm = cbar_from_cov(Cm, None, W)
        out.update({"z_model": zm.tolist(), "cbar_model": cbm.tolist(),
                    "fit_model_same_r": fit_decay_like(r, cbm, fit_dev)})
    if fit_dev and fit_ex and fit_ex["lambda"] > 0:
        ratio = fit_dev["lambda"] / fit_ex["lambda"]
        out["decay_ratio"] = ratio
        out["decay_ratio_se_fit"] = fit_dev["lambda_se"] / fit_ex["lambda"]
        # the C̄(r) of one shot set are correlated across r, so the fit SE is optimistic: refit on 5 disjoint shot
        # batches and use the larger of the two SEs
        rb = []
        for ix in np.array_split(np.arange(S_), 5):
            cbb, cbseb = cbar_stats(bits[ix], None, W, n_batch=10)
            fb = fit_decay(r, cbb, cbseb, rmax=rmax_fit)
            feb = fit_decay_like(r, cbe, fb)
            if fb and feb and feb["lambda"] > 0:
                rb.append(fb["lambda"] / feb["lambda"])
        out["decay_ratio_se_batch"] = float(np.std(rb, ddof=1) / math.sqrt(len(rb))) if len(rb) >= 3 else None
        out["decay_ratio_se"] = max(out["decay_ratio_se_fit"], out["decay_ratio_se_batch"] or 0.0)
        out["error_per_reuse_from_decay"] = 1 - ratio
    # drift of the single-site bias
    idx = np.arange(L)
    d = z - ze
    out["bias_buildup"] = bias_buildup_batches(bits, ze)
    half = idx >= L // 2
    out["late_slope_vs_exact"] = linear_slope(idx[half], d[half], zse[half])
    out["mean_abs_bias_late"] = float(np.mean(np.abs(d[half])))
    if model is not None:
        dm = z - np.asarray(out["z_model"])
        out["late_slope"] = batch_slope(bits, np.asarray(out["z_model"]), idx[half])   # vs the stationary noise model
        out["mean_abs_bias_late_model"] = float(np.mean(np.abs(np.asarray(out["z_model"])[half] - ze[half])))
        out["z_chi2_vs_model"] = float(np.mean((dm / zse) ** 2))
        out["z_chi2_vs_exact"] = float(np.mean((d / zse) ** 2))
    else:
        out["late_slope"] = out["late_slope_vs_exact"]
    # windowed decay (anchors in consecutive windows, r ≤ window length)
    Cd = cov_from_bits(bits)
    wl = L // (windows + 1)
    wins = []
    if wl >= 6:
        parts = np.array_split(np.arange(len(bits)), N_BATCH)
        Cparts = [cov_from_bits(bits[ix]) for ix in parts]
        for k in range(windows):
            a0 = k * wl
            rr = np.arange(1, wl + 1)
            cw = np.array([np.mean(Cd[np.arange(a0, a0 + wl), np.arange(a0, a0 + wl) + rv]) for rv in rr])
            bw = np.array([[np.mean(Cp[np.arange(a0, a0 + wl), np.arange(a0, a0 + wl) + rv]) for rv in rr] for Cp in Cparts])
            sw = bw.std(axis=0, ddof=1) / math.sqrt(N_BATCH)
            ce = np.array([np.mean(Ce[np.arange(a0, a0 + wl), np.arange(a0, a0 + wl) + rv]) for rv in rr])
            fd = fit_decay(rr, cw, sw)
            fe = fit_decay_like(rr, ce, fd)
            wins.append({"anchors": [int(a0), int(a0 + wl)], "fit_device": fd, "fit_exact": fe,
                         "ratio": (fd["lambda"] / fe["lambda"]) if fd and fe else None,
                         "ratio_se": (fd["lambda_se"] / fe["lambda"]) if fd and fe else None})
    out["windowed_decay"] = wins
    # window marginals: TVD / fidelity proxy vs exact, with controls at the same shot count
    rng = np.random.default_rng([seed, L, 42])
    ideal_bits = exact.sample(S_, rng)
    uni_bits = (rng.random((S_, L)) < 0.5).astype(np.uint8)
    model_bits = model.sample(S_, rng) if model is not None else None
    for m in (2, 3):
        Pe = exact.window_marginals(m)
        Pd = window_marginals_emp(bits, m)
        Pi = window_marginals_emp(ideal_bits, m)
        Pu = window_marginals_emp(uni_bits, m)
        Pp = product_marginals(ze, m)
        tv, fi = tvd_rows(Pd, Pe), bhattacharyya_rows(Pd, Pe)
        rec = {"tvd": tv.tolist(), "fid": fi.tolist(), "tvd_mean": float(tv.mean()), "tvd_mean_se": float(tv.std(ddof=1) / math.sqrt(len(tv))),
               "fid_mean": float(fi.mean()), "tvd_ideal_sampler_mean": float(tvd_rows(Pi, Pe).mean()),
               "fid_ideal_sampler_mean": float(bhattacharyya_rows(Pi, Pe).mean()),
               "tvd_uniform_sampler_mean": float(tvd_rows(Pu, Pe).mean()),
               "tvd_product_marginals_mean": float(tvd_rows(Pp, Pe).mean()),
               "tvd_late_mean": float(tv[len(tv) // 2:].mean()), "tvd_early_mean": float(tv[:len(tv) // 2].mean())}
        if model is not None:
            Pm = model.window_marginals(m)
            rec["tvd_model_expected_mean"] = float(tvd_rows(Pm, Pe).mean())
            rec["fid_model_expected_mean"] = float(bhattacharyya_rows(Pm, Pe).mean())
            rec["tvd_device_vs_model_mean"] = float(tvd_rows(Pd, Pm).mean())
            Ps = window_marginals_emp(model_bits, m)            # the model sampled at the device's shot count
            rec["tvd_model_sampled_mean"] = float(tvd_rows(Ps, Pe).mean())
            rec["fid_model_sampled_mean"] = float(bhattacharyya_rows(Ps, Pe).mean())
        out[f"marg{m}"] = rec
    out["fidelity_proxy"] = out["marg3"]["fid"]
    return out


def compact(summary: dict) -> dict:
    """Scalars only (for the record's headline tables)."""
    keep = {}
    for k, v in summary.items():
        if isinstance(v, (int, float)) or v is None:
            keep[k] = v
        elif isinstance(v, dict):
            keep[k] = {kk: vv for kk, vv in v.items() if not isinstance(vv, list) or len(vv) <= 8}
        elif k == "windowed_decay":
            keep[k] = [{"anchors": w["anchors"], "ratio": w["ratio"], "ratio_se": w["ratio_se"],
                        "lambda_dev": (w["fit_device"] or {}).get("lambda"), "lambda_exact": (w["fit_exact"] or {}).get("lambda")}
                       for w in v]
    return keep
