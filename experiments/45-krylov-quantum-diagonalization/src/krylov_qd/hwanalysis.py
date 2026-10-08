"""Offline analysis of a finished Sampler record of scripts/hardware_run_ibm.py (qcore.hwjob). It needs no IBM access:
everything comes from the stored counts (`items[*].counts`, classical bit k = chain site k), the pending record of the
same job (the paths that were actually submitted and the submission-time calibration snapshot) and run.py's
results/results.json (the fake:fez predictions).

* `recheck`: re-runs the script's own `analyse()` step (krylov_qd.pipeline.analyse_family, same seed, B, noise medians)
  on the stored counts and compares every number with the record's `metrics.groups`.
* `extended`: confidence intervals the record's 8 replicates cannot give.
    - Equal size K_common (the record's headline): the device pool re-ordered B_dev times (a subset CI: which K of its
      distinct configurations come first), every simulated arm re-drawn B_fresh times (a sampling CI).
    - Equal size K_boot: the device's shots resampled with replacement per circuit (stratified bootstrap), so its CI is a
      sampling CI like the re-drawn arms'. K_boot is 95 % of the smallest distinct count over every replicate.
    - Calibration of that bootstrap: one fixed draw of the noiseless and noise-model arms is bootstrapped the same way,
      and its spread is compared with fresh draws of the same arm (the true sampling spread).
    - Paired differences device − arm (all pairs of independent replicates), full-pool (equal-shot) energies and sample
      quality per replicate, and the device / noiseless / noise-model curves on the record's K grid (K-dependence).
* `sector_leakage`: the XXZ in-sector fraction per circuit against the depolarising + readout model (closed form) for
  three sets of noise parameters, and the effective error per CZ that the same model needs to reproduce the device.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from .heuristic import bfs_order, cipsi_order
from .models import FAMILIES, U64
from .pipeline import noise_model_draw, reference, trotter_draw, trotter_states
from .skqd import sample_quality, wilson
from .states import uniform_sector
from .subspace import distinct_in_order, subspace_energy

PCT = (2.5, 97.5)


# ---------------------------------------------------------------------- record access
def load(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def pending_for(record_path: Path) -> dict | None:
    R = load(record_path)
    p = Path(record_path).parent / f"{R['name']}_pending_{R['job_id']}.json"
    return load(p) if p.exists() else None


def device_pools(R: dict) -> dict:
    """(family, n) → list over j of raw uint64 shot arrays (site-ordered counts, as the script's analyse())."""
    out: dict = {}
    for it in R["items"]:
        m = it["meta"]
        if m.get("graph", "chain") != "chain":
            continue
        model = FAMILIES[m["family"]].model(m["n"])
        keys = list(it["counts"])
        x = np.repeat(model.from_strings(keys), [it["counts"][k] for k in keys])
        out.setdefault((m["family"], m["n"]), {})[m["j"]] = x
    return {k: [v[j] for j in sorted(v)] for k, v in out.items()}


def ci(v) -> dict:
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {"median": None, "lo": None, "hi": None, "n": 0}
    lo, hi = np.percentile(v, PCT)
    return {"median": float(np.median(v)), "lo": float(lo), "hi": float(hi), "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0, "n": int(v.size)}


def diff_ci(a, b) -> dict:
    """CI of a − b for independent replicate sets (all pairs)."""
    a = np.asarray([x for x in a if x is not None], dtype=float)
    b = np.asarray([x for x in b if x is not None], dtype=float)
    d = (a[:, None] - b[None, :]).ravel()
    lo, hi = np.percentile(d, PCT)
    return {"median": float(np.median(d)), "lo": float(lo), "hi": float(hi),
            "p_le_0": float(np.mean(d <= 0)), "n_pairs": int(d.size)}


# ---------------------------------------------------------------------- 1. re-check of the record's metrics
def _numeric_diff(a, b, path="", out=None):
    out = out if out is not None else {"n": 0, "max_abs": 0.0, "where": None, "mismatch_keys": []}
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in ("time_s", "cached", "source"):
                continue
            if k not in b:
                out["mismatch_keys"].append(path + "/" + k)
                continue
            _numeric_diff(a[k], b[k], path + "/" + k, out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            _numeric_diff(x, y, f"{path}[{i}]", out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        d = abs(float(a) - float(b))
        out["n"] += 1
        if d > out["max_abs"]:
            out["max_abs"], out["where"] = d, path
    return out


def recheck(R: dict, cache: Path, log=print) -> dict:
    from .pipeline import analyse_family
    pools = device_pools(R)
    a = R["args"]
    arm = "device"
    out = {}
    for (fk, n), pj in pools.items():
        t0 = time.perf_counter()
        g = R["metrics"]["groups"][f"{fk}_chain{n}"]
        fam = FAMILIES[fk]
        model = fam.model(n)
        ref = reference(model, cache, a["seed"], log=lambda s: None)
        res = analyse_family(fam, n, D=len(pj) - 1, shots=int(pj[0].size), B=a["boot"], seed=a["seed"],
                             cache_dir=cache, size_cap=a["size_cap"], noise=g["noise_model"],
                             extra_pools={arm: np.concatenate(pj)}, ref=ref, model=model, log=lambda s: None)
        res = json.loads(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        d = _numeric_diff({k: res[k] for k in ("E0", "arms", "classical", "K_common", "sizes")},
                          {k: g[k] for k in ("E0", "arms", "classical", "K_common", "sizes")})
        out[f"{fk}_chain{n}"] = d
        log(f"  recheck {fk} n={n}: {d['n']} numbers, max |diff| {d['max_abs']:.2e} at {d['where']}, "
            f"missing keys {len(d['mismatch_keys'])} [{time.perf_counter() - t0:.0f} s]")
    return out


# ---------------------------------------------------------------------- 2. sector leakage (XXZ)
def readout_survival(n: int, n_up: int, e_ro: float) -> float:
    """P(Hamming weight unchanged) for an in-sector string under independent symmetric bit flips e_ro."""
    a, b = n_up, n - n_up
    return float(sum(math.comb(a, k) * math.comb(b, k) * e_ro ** (2 * k) * (1 - e_ro) ** (n - 2 * k)
                     for k in range(min(a, b) + 1)))


def sector_fraction_model(n: int, n_up: int, n_cz: int, e2: float, e_ro: float) -> float:
    """Closed form of pipeline.noise_model_draw's in-sector fraction: F·S(e_ro) + (1 − F)·u, F = (1 − e2)^#CZ, u the
    sector's share of all 2^n strings (a uniform string stays uniform under bit flips)."""
    F = (1 - e2) ** n_cz
    u = math.comb(n, n_up) / 2 ** n
    return F * readout_survival(n, n_up, e_ro) + (1 - F) * u


def _fit_eeff(k: np.ndarray, N: np.ndarray, ncz: np.ndarray, u: float) -> float:
    """MLE of the per-CZ depolarising rate e with p_j = R0 F_j + (1 − F_j) u, F_j = (1 − e)^ncz_j, R0 = k_0 / N_0."""
    R0 = k[0] / N[0]

    def nll(e):
        F = (1 - e) ** ncz[1:]
        p = np.clip(R0 * F + (1 - F) * u, 1e-12, 1 - 1e-12)
        return -float(np.sum(k[1:] * np.log(p) + (N[1:] - k[1:]) * np.log(1 - p)))
    return float(minimize_scalar(nll, bounds=(0.0, 0.05), method="bounded", options={"xatol": 1e-8}).x)


def sector_leakage(R: dict, pending: dict | None, preds: dict, B: int = 2000, seed: int = 0) -> dict:
    groups = R["metrics"]["groups"]
    sub = (pending or {}).get("calibration", {})
    out = {"submission_calibration": sub, "fetch_calibration": R.get("calibration"), "per_n": {}}
    rng = np.random.default_rng([seed, 4545, 7])
    for key, g in groups.items():
        if g["family"] != "xxz_d1":
            continue
        n = g["n"]
        model = FAMILIES["xxz_d1"].model(n)
        pc = g["per_circuit_device"]
        ncz_isa = np.array([p["n_2q_isa"] for p in pc])
        ncz_log = np.array(g["trotter"]["n_cz_logical"])
        N = np.full(len(pc), g["shots_per_circuit"])
        k = np.array([round(p["in_sector"] * N[i]) for i, p in enumerate(pc)])
        u = math.comb(n, model.n_up) / 2 ** n
        nm = g["noise_model"]
        rows = {"j": [p["j"] for p in pc], "n_cz_isa": ncz_isa.tolist(), "n_cz_logical": ncz_log.tolist(),
                "device": [p["in_sector"] for p in pc], "device_ci": [p["in_sector_ci"] for p in pc],
                "model_record": [sector_fraction_model(n, model.n_up, int(c), nm["e2"], nm["e_ro"]) for c in ncz_log],
                "model_record_params": nm}
        if sub.get("two_qubit_error_median"):
            e2s, ros = sub["two_qubit_error_median"], sub["readout_error_median"]
            rows["model_submission"] = [sector_fraction_model(n, model.n_up, int(c), e2s, ros) for c in ncz_log]
            rows["model_submission_params"] = {"e2": e2s, "e_ro": ros, "source": "pending record calibration "
                                               "(submission time, medians over all submitted qubits)"}
        pr = preds.get("xxz_d1", {}).get(str(n))
        if pr:
            rows["model_fake_fez_runpy"] = pr["noise_model_in_sector_per_circuit"]
        e_hat = _fit_eeff(k, N, ncz_isa, u)
        boots = []
        p_obs = k / N
        for _ in range(B):
            kb = rng.binomial(N, p_obs)
            boots.append(_fit_eeff(kb, N, ncz_isa, u))
        F = (1 - e_hat) ** ncz_isa
        fit = p_obs[0] * F + (1 - F) * u
        chi2 = float(np.sum((k[1:] - N[1:] * fit[1:]) ** 2 / (N[1:] * fit[1:] * (1 - fit[1:]))))
        rows["fit"] = {"e_eff": e_hat, "e_eff_ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                       "R0": float(p_obs[0]), "u": u, "pred": fit.tolist(), "chi2": chi2, "dof": int(len(k) - 2),
                       "cz_count": "ISA (what ran)", "B": B}
        # readout survival the model assumes vs the j = 0 (readout-only) device point
        rows["readout_only"] = {"device_j0": float(p_obs[0]), "device_j0_ci": pc[0]["in_sector_ci"],
                                "model_record": readout_survival(n, model.n_up, nm["e_ro"]),
                                "model_submission": (readout_survival(n, model.n_up, sub["readout_error_median"])
                                                     if sub.get("readout_error_median") else None),
                                "e_ro_equivalent": float(minimize_scalar(
                                    lambda e: (readout_survival(n, model.n_up, e) - p_obs[0]) ** 2,
                                    bounds=(0, 0.1), method="bounded").x)}
        out["per_n"][str(n)] = rows
    return out


def readout_from_j0(R: dict) -> dict:
    """Per-site flip rates measured by the product-state circuits j = 0 (Néel: P(1→0) on odd sites, P(0→1) on even
    sites; |0…0⟩: P(0→1) on every site). Same chain sites on the same physical qubits for both families of one n."""
    out = {}
    for it in R["items"]:
        m = it["meta"]
        if m["j"] != 0:
            continue
        n = m["n"]
        ideal = "".join(str(q % 2) for q in range(n)) if m["psi0"] == "neel" else "0" * n
        tot = sum(it["counts"].values())
        flips = np.zeros(n)
        for s, c in it["counts"].items():
            flips += c * (np.frombuffer(s.encode(), np.uint8) != np.frombuffer(ideal.encode(), np.uint8))
        fr = flips / tot
        ones = [q for q in range(n) if ideal[q] == "1"]
        zeros = [q for q in range(n) if ideal[q] == "0"]
        d = out.setdefault(str(n), {})
        d[m["family"]] = {"p10_median": float(np.median(fr[ones])) if ones else None,
                          "p10_mean": float(np.mean(fr[ones])) if ones else None,
                          "p01_median": float(np.median(fr[zeros])), "p01_mean": float(np.mean(fr[zeros])),
                          "max": float(fr.max()), "argmax_site": int(np.argmax(fr)),
                          "p_ideal_string": it["counts"].get(ideal, 0) / tot}
    return out


def site_excess(R: dict, pending: dict | None, D: int = 4, M: int = 50000, seed: int = 0) -> dict:
    """Per-site P(bit = 1) of the device minus that of the noiseless Trotter state (M samples), per circuit j, with the
    physical qubit of each site from the pending record (the submitted path). Under the depolarising + readout model
    the excess is small and spread evenly; a localised excess points at particular qubits or couplers."""
    pools = device_pools(R)
    paths = {it["meta"]["n"]: it["meta"]["path"] for it in (pending or R)["items"]}
    out = {}
    for (fk, n), pj in pools.items():
        fam = FAMILIES[fk]
        model = fam.model(n)
        states, _ = trotter_states(fam, model, len(pj) - 1)
        rng = np.random.default_rng([seed, n, 99])
        rows = []
        for j, x in enumerate(pj):
            dv = model.bits(x).mean(axis=0)
            nl = model.bits(states[j].sample(M, rng)).mean(axis=0)
            d = dv - nl
            w = np.bitwise_count(x).astype(float)
            top = np.argsort(-d)[:6]
            rows.append({"j": j, "weight_mean": float(w.mean()), "weight_se": float(w.std(ddof=1) / math.sqrt(w.size)),
                         "weight_noiseless": float(np.bitwise_count(states[j].sample(M, rng)).mean()),
                         "p_weight_below": float(np.mean(w < model.n_up)) if model.kind == "xxz" else None,
                         "p_weight_above": float(np.mean(w > model.n_up)) if model.kind == "xxz" else None,
                         "excess_sum": float(d.sum()), "excess_top6": [[int(q), int(paths[n][q]), float(d[q])] for q in top],
                         "excess_top6_share": float(d[top].sum() / d.sum()) if d.sum() > 0 else None,
                         "excess_per_site": d.tolist()})
        out[f"{fk}_chain{n}"] = {"path_submitted": paths[n], "per_j": rows}
    return out


def equivalent_size(order_err: tuple[list, list], target: float) -> float | None:
    """Smallest K at which a classical order's error reaches `target` (log-log interpolation on its grid)."""
    Ks, es = order_err
    for i, (K, e) in enumerate(zip(Ks, es)):
        if e <= target:
            if i == 0:
                return float(K)
            K0, e0 = Ks[i - 1], es[i - 1]
            if e0 <= 0 or e <= 0:
                return float(K)
            f = (math.log(target) - math.log(e0)) / (math.log(e) - math.log(e0))
            return float(math.exp(math.log(K0) + f * (math.log(K) - math.log(K0))))
    return None


# ---------------------------------------------------------------------- 3. extended CIs
def _seq(model, x, rng):
    return distinct_in_order(model.prepare(rng.permutation(x)))


def _e_at(model, seq, K, E0):
    if seq.size < K:
        return None
    return float(subspace_energy(model, seq[:K], prepared=True) - E0)


def _boot(pj, rng):
    return np.concatenate([p[rng.integers(0, p.size, p.size)] for p in pj])


def _q(model, x, gs, sp2):
    q = sample_quality(model, x, gs, sp2)
    return {k: q.get(k) for k in ("in_sector", "distinct_in_sector", "distinct_raw", "gs_weight_captured", "gs_xeb")}


def extended_group(fk: str, n: int, pj: list, g: dict, cache: Path, *, B_fresh: int, B_dev: int, B_cal: int,
                   B_grid: int, seed: int, extra_noise: dict | None = None, grid_arms: bool = False, log=print) -> dict:
    t0 = time.perf_counter()
    fam = FAMILIES[fk]
    model = fam.model(n)
    E0, gs, ginfo = reference(model, cache, seed, log=lambda s: None)
    sp2 = ginfo.get("sum_p2")
    D = len(pj) - 1
    shots = int(pj[0].size)
    M = shots * (D + 1)
    states, tinfo = trotter_states(fam, model, D)
    nm = g["noise_model"]
    draws = {"gs_exact": lambda r: gs.sample(M, r),
             "trotter_noiseless": trotter_draw(states, shots),
             "uniform_sector": lambda r: uniform_sector(model, M, r),
             "noise_model": noise_model_draw(model, states, shots, tinfo["n_cz_logical"], nm["e2"], nm["e_ro"])}
    if extra_noise:
        draws["noise_model_submission"] = noise_model_draw(model, states, shots, tinfo["n_cz_logical"],
                                                           extra_noise["e2"], extra_noise["e_ro"])
    rng = np.random.default_rng([seed, n, 4545, list(FAMILIES).index(fk)])
    dev = np.concatenate(pj)
    rec: dict = {}
    # fresh draws of every simulated arm
    for name, fn in draws.items():
        r = rec[name] = {"seq": [], "q": [], "full": [], "pj0": None}
        for b in range(B_fresh):
            x = fn(rng)
            if b == 0 and name in ("trotter_noiseless", "noise_model"):
                r["pj0"] = np.split(x, D + 1)
            r["q"].append(_q(model, x, gs, sp2))
            r["full"].append(float(subspace_energy(model, x) - E0))
            r["seq"].append(_seq(model, x, rng))
    # device: re-orderings (subset CI) and stratified bootstrap (sampling CI)
    rec["device_reorder"] = {"seq": [_seq(model, dev, rng) for _ in range(B_dev)]}
    rb = rec["device_boot"] = {"seq": [], "q": [], "full": []}
    for _ in range(B_dev):
        x = _boot(pj, rng)
        rb["q"].append(_q(model, x, gs, sp2))
        rb["full"].append(float(subspace_energy(model, x) - E0))
        rb["seq"].append(_seq(model, x, rng))
    # bootstrap calibration: one fixed draw of a simulated arm, bootstrapped like the device
    for name in ("trotter_noiseless", "noise_model"):
        pj0 = rec[name]["pj0"]
        rc = rec[name + "_boot1"] = {"seq": [], "q": [], "full": []}
        for _ in range(B_cal):
            x = _boot(pj0, rng)
            rc["q"].append(_q(model, x, gs, sp2))
            rc["full"].append(float(subspace_energy(model, x) - E0))
            rc["seq"].append(_seq(model, x, rng))
    K_common = int(g["K_common"])
    minD = min(s.size for r in rec.values() for s in r["seq"])
    K_boot = int(0.95 * minD)
    # classical orders exactly as compare_arms builds them (K_max = the record's largest grid size)
    K_max = max(g["sizes"])
    orders = {"cipsi": cipsi_order(model, K_max), "bfs": bfs_order(model, K_max, np.random.default_rng(seed + 1))}
    out = {"family": fk, "n": n, "E0": E0, "K_common": K_common, "K_boot": K_boot, "B_fresh": B_fresh, "B_dev": B_dev,
           "B_cal": B_cal, "noise_model": nm, "noise_model_submission": extra_noise, "at": {}, "quality": {},
           "full_pool": {}, "diff": {}, "classical": {}}
    obs_q = _q(model, dev, gs, sp2)
    obs_full = float(subspace_energy(model, dev) - E0)
    for K, tag in ((K_common, "K_common"), (K_boot, "K_boot")):
        vals = {name: [_e_at(model, s, K, E0) for s in r["seq"]] for name, r in rec.items()
                if not (tag == "K_common" and name.endswith("boot1"))}
        if tag == "K_common":
            vals.pop("device_boot", None)
        out["at"][tag] = {"K": K, **{name: ci([v / abs(E0) if v is not None else None for v in vs])
                                     for name, vs in vals.items()}}
        out["at"][tag].update({c: float(subspace_energy(model, o[:K], prepared=True) - E0) / abs(E0)
                               for c, o in orders.items()})
        dkey = "device_reorder" if tag == "K_common" else "device_boot"
        dv = [v / abs(E0) for v in vals[dkey] if v is not None]
        out["diff"][tag] = {f"device-{a}": diff_ci(dv, [v / abs(E0) for v in vals[a] if v is not None])
                            for a in draws}
        for c in orders:
            cv = out["at"][tag][c]
            out["diff"][tag][f"device-{c}"] = {"median": float(np.median(dv) - cv),
                                               "lo": float(np.percentile(dv, PCT[0]) - cv),
                                               "hi": float(np.percentile(dv, PCT[1]) - cv),
                                               "ratio_median": float(np.median(dv) / cv)}
    # equal shots: full-pool energies and sample quality
    for name, r in rec.items():
        if "q" not in r:
            continue
        out["full_pool"][name] = ci([v / abs(E0) for v in r["full"]])
        out["quality"][name] = {k: ci([q[k] for q in r["q"]]) for k in r["q"][0] if r["q"][0][k] is not None}
    out["device_observed"] = {"quality": obs_q, "full_pool_rel_err": obs_full / abs(E0)}
    # how well the stratified bootstrap of ONE pool reproduces fresh draws of the same arm (its true sampling spread)
    cal = {}
    for name in ("trotter_noiseless", "noise_model"):
        b1 = out["at"]["K_boot"][name + "_boot1"]
        fr = out["at"]["K_boot"][name]
        cal[name] = {"K_boot_sd_ratio": b1["sd"] / fr["sd"] if fr["sd"] else None,
                     "K_boot_median_shift": b1["median"] - fr["median"],
                     "K_boot_width_ratio": (b1["hi"] - b1["lo"]) / (fr["hi"] - fr["lo"]) if fr["hi"] > fr["lo"] else None,
                     "full_sd_ratio": (out["full_pool"][name + "_boot1"]["sd"] / out["full_pool"][name]["sd"]
                                       if out["full_pool"][name]["sd"] else None),
                     "distinct_sd_ratio": (out["quality"][name + "_boot1"]["distinct_in_sector"]["sd"]
                                           / out["quality"][name]["distinct_in_sector"]["sd"]
                                           if out["quality"][name]["distinct_in_sector"]["sd"] else None)}
    out["bootstrap_calibration"] = cal
    # equal shots for the device: observed value ± 1.96 × bootstrap SD (the bootstrap mean is biased low for distinct
    # counts and high for energies — resampling repeats shots — but its spread is the sampling spread, see above)
    dq = out["quality"]["device_boot"]
    out["device_observed"]["ci"] = {
        "full_pool_rel_err": [obs_full / abs(E0) - 1.96 * out["full_pool"]["device_boot"]["sd"],
                              obs_full / abs(E0) + 1.96 * out["full_pool"]["device_boot"]["sd"]],
        **{k: [obs_q[k] - 1.96 * dq[k]["sd"], obs_q[k] + 1.96 * dq[k]["sd"]]
           for k in ("distinct_in_sector", "gs_weight_captured", "gs_xeb") if k in dq and obs_q.get(k) is not None}}
    # CIPSI on a fine grid: the classical size that matches the device
    fine = sorted(set(int(k) for k in np.geomspace(16, K_max, 48).round()))
    cf = [float(subspace_energy(model, orders["cipsi"][:K], prepared=True) - E0) / abs(E0) for K in fine]
    dK = out["at"]["K_common"]["device_reorder"]["median"]
    out["cipsi_equivalent"] = {"fine_sizes": fine, "cipsi_rel_err": cf,
                               "K_for_device_at_K_common": equivalent_size((fine, cf), dK),
                               "K_for_device_full_pool": equivalent_size((fine, cf), obs_full / abs(E0)),
                               "device_full_pool_dim": obs_q["distinct_in_sector"]}
    # K-dependence: the record's grid, device re-orderings (first B_grid) and, at n = 48, the noiseless / model arms
    grid = [K for K in g["sizes"]]
    curves = {"device": [[_e_at(model, s, K, E0) for s in rec["device_reorder"]["seq"][:B_grid]] for K in grid]}
    if grid_arms:
        for name in ("trotter_noiseless", "noise_model", "gs_exact"):
            curves[name] = [[_e_at(model, s, K, E0) for s in rec[name]["seq"]] for K in grid]
    out["grid"] = {"sizes": grid, **{name: [ci(v) for v in cv] for name, cv in curves.items()},
                   **{c: [float(subspace_energy(model, o[:K], prepared=True) - E0) if o.size >= K else None
                          for K in grid] for c, o in orders.items()}}
    out["time_s"] = time.perf_counter() - t0
    log(f"  extended {fk} n={n}: K_common {K_common}, K_boot {K_boot} [{out['time_s']:.0f} s]")
    return out


def extended(R: dict, pending: dict | None, cache: Path, B_fresh: int = 40, B_dev: int = 200, B_cal: int = 100,
             B_grid: int = 50, seed: int = 0, only: list[str] | None = None, log=print) -> dict:
    pools = device_pools(R)
    sub = (pending or {}).get("calibration", {})
    extra = ({"e2": sub["two_qubit_error_median"], "e_ro": sub["readout_error_median"],
              "source": "pending record calibration (submission time, medians over all submitted qubits)"}
             if sub.get("two_qubit_error_median") else None)
    out = {}
    for (fk, n), pj in pools.items():
        key = f"{fk}_chain{n}"
        if only and key not in only:
            continue
        out[key] = extended_group(fk, n, pj, R["metrics"]["groups"][key], cache, B_fresh=B_fresh, B_dev=B_dev,
                                  B_cal=B_cal, B_grid=B_grid, seed=seed, extra_noise=extra, grid_arms=(n == 48),
                                  log=log)
    return out
