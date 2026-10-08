"""Per-lattice laptop pipeline shared by run.py and the hardware script's analysis: observables, referees (with class)
and the noise-model prediction of every arm."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from . import referees as R
from .arms import ARMS
from .circuits import is_clifford_theta, kicked_ising_step, observable_set, support_of
from .lattices import Lattice
from .predict import SETTINGS, gate_noise, lattice_noise, predict_all, readout_factor
from .spd import evolve_steps

CLASS_RANK = {"exact": 0, "clifford": 1, "lightcone": 2, "lightcone-mps": 3, "spd/mps": 4, "none": 5}
OBS = ("zb", "m", "w10", "stab")


@dataclass
class Config:
    exact_max: int = 24            # full statevector up to this many qubits
    lc_max: int = 22               # light-cone statevector up to this many qubits
    lc_mps_chi: int = 128          # light-cone MPS for cones above lc_max (k <= lc_mps_kmax)
    lc_mps_kmax: int = 5
    lc_mps_max_cone: int = 60
    spd_deltas: tuple = (1e-2, 1e-3)
    spd_max_terms: int = 2_000_000
    spd_time_limit: float = 120.0
    mps_chis: tuple = (64, 128)
    mps_time_limit: float = 600.0
    model_delta_fine: float = 1e-4  # noisy SPD for the predictions: first try (single strings) ...
    model_delta: float = 1e-3       # ... fallback for the steps the fine run could not reach within the budget
    model_delta_sum: float = 1e-2   # Σ_q Z_q when n > 24 (fine try = model_delta)
    shots: int = 4000
    run_mps: bool = True


def observables_for(lat: Lattice, steps) -> dict:
    """{k: {"names", "strings", "stab"}}: the stabilizer string depends on k (Clifford state after k steps)."""
    out = {}
    for k in steps:
        st = R.z_stabilizer(lat, k)
        obs = observable_set(lat, st["string"] if st else None)
        obs["stab"] = st
        out[k] = obs
    return out


def _agg(lat: Lattice, obs: dict, vals: list[float], classes: list[str]) -> dict:
    n = lat.n
    names = obs["names"]
    idx = {nm: i for i, nm in enumerate(names)}
    worst = lambda cl: max(cl, key=lambda c: CLASS_RANK[c])
    out = {"zb": {"value": vals[lat.bulk], "class": classes[lat.bulk]},
           "m": {"value": float(np.mean(vals[:n])), "class": worst(classes[:n])},
           "w10": {"value": vals[idx["w10"]], "class": classes[idx["w10"]]}}
    if "stab" in idx:
        out["stab"] = {"value": vals[idx["stab"]], "class": classes[idx["stab"]]}
    return out


# ---------------------------------------------------------------------------------------------- referees
def _pick(cand: dict, cfg: Config) -> float:
    """Best guess among bounded referees: the finest SPD unless it collapsed (every coefficient truncated: exactly 0),
    then the largest-χ MPS, then anything."""
    for c in (f"spd{min(cfg.spd_deltas):g}", f"mps{max(cfg.mps_chis)}"):
        if c in cand and not (c.startswith("spd") and cand[c] == 0.0):
            return cand[c]
    return next(iter(cand.values()))


def spd_groups(lat: Lattice, obs: dict) -> dict:
    """SPD observable groups: name -> list of (coef, string)."""
    n = lat.n
    g = {"zb": [(1.0, obs["strings"][lat.bulk])], "sumz": [(1.0, s) for s in obs["strings"][:n]],
         "w10": [(1.0, obs["strings"][n])]}
    if "stab" in obs["names"]:
        g["stab"] = [(1.0, obs["strings"][n + 1])]
    return g


def referees_lattice(lat: Lattice, theta: float, steps, obs_by_k: dict, cfg: Config, log=print) -> dict:
    """{k: {name: {"value", "class", ...}}, "_runs": diagnostics} for one θ."""
    out, diag = {}, {}
    K = max(steps)
    t0 = time.perf_counter()
    if is_clifford_theta(theta):
        for k in steps:
            obs = obs_by_k[k]
            vals = R.clifford_values(lat, theta, k, obs["strings"])
            out[k] = _agg(lat, obs, vals, ["clifford"] * len(vals))
            if lat.n <= cfg.exact_max:
                ex = R.exact_values(lat, theta, k, obs["strings"], cfg.exact_max)
                diag[f"k{k}_clifford_vs_exact_max_abs"] = float(np.max(np.abs(np.array(ex) - np.array(vals))))
        diag["time_s"] = time.perf_counter() - t0
        out["_runs"] = diag
        return out
    if lat.n <= cfg.exact_max:
        for k in steps:
            obs = obs_by_k[k]
            vals = R.exact_values(lat, theta, k, obs["strings"], cfg.exact_max)
            out[k] = _agg(lat, obs, vals, ["exact"] * len(vals))
        diag["time_s"] = time.perf_counter() - t0
    # global SPD / MPS (bounded classes) — always for diagnostics at small n, needed at large n
    spd = {}
    for d in cfg.spd_deltas:
        for k in steps:
            for gname, terms in spd_groups(lat, obs_by_k[k]).items():
                key = (gname, d, k if gname == "stab" else None)
                if key in spd:
                    continue
                r = evolve_steps(lat.n, terms, kicked_ising_step(lat, theta), k if gname == "stab" else K, d,
                                 max_terms=cfg.spd_max_terms, time_limit=cfg.spd_time_limit)
                spd[key] = r
    diag["spd"] = {f"{g}|{d:g}|{kk}": {"status": r["status"], "peak_terms": r["peak_terms"], "time_s": r["time_s"],
                                        "values": r["values"]} for (g, d, kk), r in spd.items()}
    mps = {}
    if cfg.run_mps and lat.n > cfg.exact_max:
        for chi in cfg.mps_chis:
            strings = sorted({s for k in steps for s in obs_by_k[k]["strings"]})
            r = R.mps_values(lat, theta, list(steps), strings, chi, time_limit=cfg.mps_time_limit)
            r["strings"] = strings
            mps[chi] = r
            log(f"    MPS χ={chi}: {r['status']}, F_est {r['fidelity_estimate']}, {max(r['time_s'].values(), default=0):.0f} s")
    diag["mps"] = {str(chi): {k: v for k, v in r.items() if k != "strings"} for chi, r in mps.items()}
    if lat.n <= cfg.exact_max:
        out["_runs"] = diag
        return out
    for k in steps:
        obs = obs_by_k[k]
        strings = obs["strings"]
        vals = [math.nan] * len(strings)
        classes = ["none"] * len(strings)
        details = {}
        lc = R.lightcone_values(lat, theta, k, strings, cfg.lc_max)
        for i, (v, csize) in lc["values"].items():
            vals[i], classes[i] = v, "lightcone"
        details["lightcone"] = {"n_sims": lc["n_sims"], "time_s": lc["time_s"], "max_cone": lc["max_cone"],
                                "n_covered": len(lc["values"])}
        if k <= cfg.lc_mps_kmax:
            for i, s in enumerate(strings):
                if classes[i] == "none":
                    cs = len(R.cone(lat, support_of(s), k))
                    if cs <= cfg.lc_mps_max_cone:
                        r = R.lightcone_mps_value(lat, theta, k, s, cfg.lc_mps_chi)
                        vals[i], classes[i] = r["value"], "lightcone-mps"
                        details[f"lightcone_mps_{obs['names'][i]}"] = r
        # remaining: SPD / MPS bracket
        n = lat.n
        for i, s in enumerate(strings):
            if classes[i] != "none":
                continue
            nm = obs["names"][i]
            cand = {}
            if nm.startswith("z"):
                for chi, r in mps.items():
                    if str(k) in r["values"]:
                        cand[f"mps{chi}"] = r["values"][str(k)][r["strings"].index(s)]
            else:
                g = "w10" if nm == "w10" else "stab"
                for d in cfg.spd_deltas:
                    r = spd[(g, d, k if g == "stab" else None)]
                    if len(r["values"]) >= k:
                        cand[f"spd{d:g}"] = r["values"][k - 1]
                for chi, r in mps.items():
                    if str(k) in r["values"]:
                        cand[f"mps{chi}"] = r["values"][str(k)][r["strings"].index(s)]
            if cand:
                pick = _pick(cand, cfg)
                vals[i], classes[i] = pick, "spd/mps"
                details[f"bracket_{nm}"] = cand
        agg = _agg(lat, obs, vals, classes)
        # magnetisation / bulk bracket from the aggregate SPD runs where the light cone did not cover every qubit
        for name, g in (("m", "sumz"), ("zb", "zb"), ("w10", "w10"), ("stab", "stab")):
            if name not in agg:
                continue
            br = {}
            for d in cfg.spd_deltas:
                r = spd.get((g, d, k if g == "stab" else None))
                if r is not None and len(r["values"]) >= k:
                    br[f"spd{d:g}"] = r["values"][k - 1] / (n if g == "sumz" else 1)
            for chi, r in mps.items():
                if str(k) in r["values"]:
                    v = r["values"][str(k)]
                    idx = [r["strings"].index(s) for s in (strings[:n] if name == "m" else [strings[obs["names"].index(name if name != "zb" else f"z{lat.bulk}")]])]
                    br[f"mps{chi}"] = float(np.mean([v[j] for j in idx]))
            agg[name]["bracket"] = br
            if br:
                agg[name]["bracket_spread"] = float(max(br.values()) - min(br.values()))
            if br and (math.isnan(agg[name]["value"]) or CLASS_RANK[agg[name]["class"]] >= CLASS_RANK["spd/mps"]):
                agg[name]["value"] = _pick(br, cfg)
                agg[name]["class"] = "spd/mps"
        agg["_details"] = details
        out[k] = agg
    diag["time_s"] = time.perf_counter() - t0
    out["_runs"] = diag
    return out


# ---------------------------------------------------------------------------------------------- predictions
def _model_runs(lat, terms, step, K, d_fine, d_coarse, nm, cfg) -> dict:
    """All noise settings of one observable group: the fine-δ runs where the noiseless fine run fits the term budget,
    the coarse-δ runs for the steps it could not reach. Returns {k: (δ, {setting: value})} for k = 1..K."""
    def run(label, l2, l1, d, kmax):
        noise = None if label == "ideal" else gate_noise(nm, l2, l1)
        return evolve_steps(lat.n, terms, step, kmax, d, noise=noise, max_terms=cfg.spd_max_terms,
                            time_limit=cfg.spd_time_limit)
    out = {}
    if d_fine is not None:
        ideal = run("ideal", 0, 0, d_fine, K)
        kf = ideal["steps_done"]
        if kf >= 1:
            fine = {"ideal": ideal}
            for label, l2, l1 in SETTINGS[1:]:
                fine[label] = run(label, l2, l1, d_fine, kf)
            kf = min(len(r["values"]) for r in fine.values())
            for k in range(1, kf + 1):
                out[k] = (d_fine, {lb: fine[lb]["values"][k - 1] for lb in fine})
    if len(out) < K and d_coarse is not None:
        coarse = {label: run(label, l2, l1, d_coarse, K) for label, l2, l1 in SETTINGS}
        kc = min(len(r["values"]) for r in coarse.values())
        for k in range(1, kc + 1):
            if k not in out:
                out[k] = (d_coarse, {lb: coarse[lb]["values"][k - 1] for lb in coarse})
    return out


def predictions_lattice(lat: Lattice, backend, theta: float, steps, obs_by_k: dict, cfg: Config, log=print,
                        noise: dict | None = None) -> dict:
    """{"noise": summary, k: {name: {"E": {setting: value}, "R": readout factor, "arms": {arm: prediction}}}}.
    `noise` (from predict.lattice_noise_from_calibration) replaces the backend's calibration when given."""
    nm = noise if noise is not None else lattice_noise(lat, backend, theta)
    K = max(steps)
    step = kicked_ising_step(lat, theta)
    clifford = is_clifford_theta(theta)
    series = {}
    t0 = time.perf_counter()
    for k in steps:
        for g, terms in spd_groups(lat, obs_by_k[k]).items():
            key = (g, k if g == "stab" else None)
            if key in series:
                continue
            kmax = k if g == "stab" else K
            if clifford:
                series[key] = _model_runs(lat, terms, step, kmax, 0.0, None, nm, cfg)
            elif g == "sumz" and lat.n > cfg.exact_max:
                series[key] = _model_runs(lat, terms, step, kmax, cfg.model_delta, cfg.model_delta_sum, nm, cfg)
            else:
                series[key] = _model_runs(lat, terms, step, kmax, cfg.model_delta_fine, cfg.model_delta, nm, cfg)
    out = {"noise": nm["summary"], "time_s": None}
    for k in steps:
        obs = obs_by_k[k]
        n = lat.n
        per = {}
        for name, g in (("zb", "zb"), ("m", "sumz"), ("w10", "w10"), ("stab", "stab")):
            key = (g, k if g == "stab" else None)
            if key not in series:
                continue
            if k not in series[key]:
                continue
            delta, vals = series[key][k]
            div = n if g == "sumz" else 1
            E = {s: vals[s] / div for s, _, _ in SETTINGS}
            if name == "m":
                Rf = float(np.mean([readout_factor(nm, [q]) for q in range(n)]))
                n_avg = n
            else:
                sup = support_of(obs["strings"][lat.bulk] if name == "zb" else obs["strings"][obs["names"].index(name)])
                Rf, n_avg = readout_factor(nm, sup), 1
            per[name] = {"E": E, "R": Rf, "delta": delta,
                         "collapsed": bool(all(v == 0.0 for v in E.values())),
                         "arms": predict_all(E, Rf, cfg.shots, n_avg)}
        out[k] = per
    out["time_s"] = time.perf_counter() - t0
    out["spd_status"] = {f"{g}|{kk}": {str(k): d[k][0] for k in sorted(d)} for (g, kk), d in series.items()}
    return out
