"""Experiment 37 on an IBM Heron device: one-round repetition-code Z-memory, decoded with the experiment's own MWPM.

The Open Plan Sampler job uses final measurements only, so this is a ONE-round memory experiment on a line of 2d − 1
qubits (data on even, ancillas on odd positions; a path, hence a SWAP-free embedding that qcore.hwjob enforces):
prepare the data in |0…0⟩ (or |1…1⟩ with X), idle τ on the data, one round of ZZ-parity extraction (CX data → ancilla,
left then right neighbour), measure everything. All codes are nested sub-paths of one 2·d_max − 1 qubit path (one
layout group), so a physical qubit is data (or ancilla) in every code and the per-qubit flip map is comparable.

Decoding is exactly experiment 37's Stim model `repetition_code:memory` with rounds = 1 (codes.make_circuit): its
measurement record is [ancillas, data]; detectors = ancilla bits (layer 1) and ancilla ⊕ data_i ⊕ data_{i+1} (layer
2); observable = last data bit. Hardware bits (XOR the prepared value) go through Stim's measurement→detector
converter and the experiment's PyMatching decoder (decoders.MWPMDecoder) built on that DEM. The uniform physical p
the same model needs to reproduce each measured rate is fitted from Stim simulations of that model decoded by the
same decoder, and compared with experiment 37's repetition-code grid (results/results.json, rounds = d).

    uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --backend fake:fez     # dry run
    uv run --with 'qiskit-ibm-runtime>=0.40' --with 'qiskit-aer>=0.17' python scripts/hardware_run_ibm.py \
        --backend fake:fez --submit                                                                       # local noisy rehearsal
    uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --submit --no-wait     # real device
    uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --job JOB_ID           # analyse later
"""
from __future__ import annotations

import importlib.util
import json
import math
import zlib
from pathlib import Path

import numpy as np

from qcore.hwjob import Item, run_cli
from qec_decoders.codes import dem_to_matrices, make_circuit
from qec_decoders.decoders import MWPMDecoder
from qec_decoders.stats import wilson

ROOT = Path(__file__).resolve().parents[1]
NAME = "exp37-repetition-memory"


# ----------------------------------------------------------------------------------------------------------- build
def _delay_dt(target, tau_s: float) -> int:
    """τ in units of the target's dt, rounded to its granularity (IBM rejects delays off the sample grid)."""
    g = max(int(getattr(target, "granularity", 1) or 1), 1)
    n = int(round(tau_s / target.dt / g)) * g
    return max(n, int(getattr(target, "min_length", 0) or 0)) if n else 0


def build(args) -> list[Item]:
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    target = args.hw_backend.target
    if args.hw_fake and args.submit:
        if importlib.util.find_spec("qiskit_aer") is None:      # without Aer, runtime falls back to a noiseless simulator
            raise SystemExit("the local noisy rehearsal needs qiskit-aer: add --with 'qiskit-aer>=0.17' to uv run")
        # exact (untruncated) MPS trajectories: a 25-qubit line with thermal-relaxation noise is out of reach for the
        # statevector method that Aer picks automatically; the noise model itself is unchanged
        args.hw_backend.set_options(method=args.fake_method, seed_simulator=args.seed)
    plan = [(0, d, t) for d in args.ds for t in args.taus_us] + [(1, d, t) for d in args.ones_ds for t in args.ones_taus_us]
    if any(d < 3 or d % 2 == 0 for _, d, _ in plan):
        raise SystemExit("distances must be odd and ≥ 3 (majority vote, and data on even path positions in every code)")
    dmax = max(d for _, d, _ in plan)
    L = 2 * dmax - 1
    exp37 = _exp37_rep()
    items = []
    for state, d, tau_us in plan:
        off = dmax - d                                          # even (all d odd): data stay on even path positions
        data = [off + 2 * i for i in range(d)]
        anc = [off + 2 * i + 1 for i in range(d - 1)]
        qc = QuantumCircuit(QuantumRegister(L, "q"), ClassicalRegister(2 * d - 1, "c"))
        if state:
            qc.x(data)
        qc.barrier(data + anc)
        n_dt = _delay_dt(target, tau_us * 1e-6) if tau_us > 0 else 0
        if n_dt:
            qc.delay(n_dt, data, unit="dt")
            qc.barrier(data + anc)
        for i in range(d - 1):                                  # ZZ parities: left neighbour, then right neighbour
            qc.cx(data[i], anc[i])
        for i in range(d - 1):
            qc.cx(data[i + 1], anc[i])
        qc.barrier(data + anc)
        qc.measure(data + anc, list(range(2 * d - 1)))          # clbits [0, d) = data, [d, 2d − 1) = ancillas
        ref = None
        if exp37 and f"d={d}" in exp37:
            ref = {"exp37_mwpm_ler_rounds_d": {p: v["decoders"]["mwpm"]["ler"] for p, v in exp37[f"d={d}"].items()}}
        items.append(Item(
            label=f"d{d:02d}_{'one' if state else 'zero'}_tau{tau_us:g}us", circuit=qc, exact={"ideal_ler": 0.0, **(ref or {})},
            meta={"d": d, "state": state, "tau_us": tau_us, "delay_dt": n_dt, "tau_actual_s": n_dt * target.dt if n_dt else 0.0,
                  "data_virtual": data, "anc_virtual": anc, "layout_group": f"path{L}"}))
    if len(items) > 24:
        print(f"[{NAME}] warning: {len(items)} circuits (> 24, the budgeted ≈ 35 QPU s)")
    return items


# ----------------------------------------------------------------------------------------------------------- model
def _exp37_rep() -> dict | None:
    p = ROOT / "results" / "results.json"
    return json.loads(p.read_text())["metrics"]["repetition"] if p.exists() else None


class Model:
    """Experiment 37's repetition-code model, rounds = 1, uniform circuit-level p, decoded at a fixed prior p_dec."""

    def __init__(self, d: int, p_dec: float, p_grid: np.ndarray, shots: int, seed: int):
        self.d = d
        c = make_circuit(d, p_dec, rounds=1, family="repetition")
        self.m2d = c.compile_m2d_converter()
        self.dec = MWPMDecoder(c)
        dm = dem_to_matrices(c.detector_error_model(decompose_errors=False))
        self.dem = {"n_detectors": int(dm.H.shape[0]), "n_mechanisms": int(dm.H.shape[1]), "n_hyperedges": dm.n_hyperedges}
        self.p = p_grid
        self.shots = shots
        cols = {k: [] for k in ("mwpm", "mv", "data_flip", "anc_flip")}
        for p in p_grid:
            meas = make_circuit(d, float(p), rounds=1, family="repetition").compile_sampler(
                seed=zlib.crc32(f"{seed}|{d}|{p:.6g}".encode()) & 0x7FFFFFFF).sample(shots)
            r = self.decode(meas[:, d - 1:].astype(np.uint8), meas[:, :d - 1].astype(np.uint8))
            cols["mwpm"].append(r["fail_mwpm"].mean())
            cols["mv"].append(r["fail_mv"].mean())
            cols["data_flip"].append(float(meas[:, d - 1:].mean()))
            cols["anc_flip"].append(float(meas[:, :d - 1].mean()))
        self.curves = {k: np.maximum.accumulate(np.array(v, float)) for k, v in cols.items()}   # monotone in p

    def decode(self, data: np.ndarray, anc: np.ndarray) -> dict:
        """data, anc: error frames (bit XOR prepared value), uint8 rows. Stim record order is [ancillas, data]."""
        det, obs = self.m2d.convert(measurements=np.hstack([anc, data]).astype(bool), separate_observables=True)
        det, obs = det.astype(np.uint8), obs[:, 0].astype(np.uint8)
        explicit = np.hstack([anc, anc ^ data[:, :-1] ^ data[:, 1:]])
        assert np.array_equal(det, explicit) and np.array_equal(obs, data[:, -1]), "detector convention mismatch"
        pred = self.dec.decode_batch(det)[:, 0]
        return {"det": det, "fail_mwpm": pred != obs, "fail_mv": data.sum(1) > self.d // 2}

    def at(self, key: str, p: float) -> float:
        y = np.maximum(self.curves[key], 0.5 / self.shots)
        return float(np.exp(np.interp(math.log(p), np.log(self.p), np.log(y))))

    def invert(self, key: str, y: float):
        """p at which the model curve equals y (log-log interpolation); None when y = 0, clipped at the grid ends."""
        c = self.curves[key]
        ok = c > 0
        if y <= 0 or ok.sum() < 2:
            return None
        cp, pp = c[ok], self.p[ok]
        if y <= cp[0]:
            return float(pp[0])
        if y >= cp[-1]:
            return float(pp[-1])
        return float(np.exp(np.interp(math.log(y), np.log(cp), np.log(pp))))


# ----------------------------------------------------------------------------------------------------------- stats
def _rate(k: int, n: int) -> dict:
    ler, lo, hi = wilson(int(k), int(n))
    return {"failures": int(k), "shots": int(n), "ler": ler, "ci": [lo, hi]}


def _slope(ds, ks, ns, b_range=(-5.0, 2.0)) -> dict | None:
    """Binomial MLE of log LER = a + b·d with a profile-likelihood 95 % CI on b (valid with zero-failure points,
    which a bootstrap from the point estimates would treat as certain). b is searched in b_range; an end of the
    interval sitting on the range edge means "at least this steep" (e.g. every d > 3 had zero failures)."""
    from scipy.optimize import minimize_scalar
    ds, ks, ns = (np.asarray(x, float) for x in (ds, ks, ns))
    if len(ds) < 2 or ks.sum() == 0:
        return None

    def prof(b):                                           # min over the intercept a, for fixed slope b
        def nll(a):
            q = np.clip(np.exp(a + b * ds), 1e-300, 1 - 1e-12)
            return -float(np.sum(ks * np.log(q) + (ns - ks) * np.log1p(-q)))
        r = minimize_scalar(nll, bounds=(-60.0, -1e-9 - b * ds.min() if b < 0 else -1e-9 - b * ds.max()), method="bounded")
        return r.fun, r.x
    bg = np.linspace(*b_range, 1401)
    pr = [prof(b) for b in bg]
    nll = np.array([x[0] for x in pr])
    i = int(np.argmin(nll))
    inside = bg[2 * (nll - nll[i]) <= 3.841]
    b, a, lo, hi = float(bg[i]), float(pr[i][1]), float(inside.min()), float(inside.max())
    verdict = ("below threshold: LER falls with d (slope CI < 0)" if hi < 0 else
               "above threshold: LER grows with d (slope CI > 0)" if lo > 0 else "inconclusive (slope CI contains 0)")
    return {"slope_per_d": b, "slope_ci": [lo, hi], "lambda_per_2d": math.exp(-2 * b),
            "lambda_ci": [math.exp(-2 * hi), math.exp(-2 * lo)], "intercept": a,
            "at_range_edge": bool(b <= b_range[0] + 1e-9 or lo <= b_range[0] + 1e-9), "verdict": verdict}


def _slope_text(sl: dict) -> str:
    lo, hi = sl["slope_ci"]
    if sl["at_range_edge"]:
        return (f"log LER vs d: failures only at the smallest d, slope at the search bound; slope ≤ {hi:+.2f}/d (95 %), "
                f"Λ(d→d+2) ≥ {math.exp(-2 * hi):.3g}: {sl['verdict']}. ")
    return (f"log LER vs d slope {sl['slope_per_d']:+.2f}/d, CI [{lo:+.2f}, {hi:+.2f}], "
            f"Λ(d→d+2) = {sl['lambda_per_2d']:.3g} [{sl['lambda_ci'][0]:.3g}, {sl['lambda_ci'][1]:.3g}]: {sl['verdict']}. ")


def _joint_p(models: list, ks, ns, args) -> dict:
    """One uniform p for a whole d series: binomial MLE on a fine log grid of p, 95 % profile interval."""
    pf = np.geomspace(args.p_min, args.p_max, 400)
    ll = np.array([sum(k * math.log(mm.at("mwpm", p)) + (n - k) * math.log1p(-min(mm.at("mwpm", p), 1 - 1e-12))
                       for mm, k, n in zip(models, ks, ns)) for p in pf])
    i = int(np.argmax(ll))
    inside = pf[2 * (ll[i] - ll) <= 3.841]
    return {"p": float(pf[i]), "ci": [float(inside.min()), float(inside.max())], "at_grid_edge": i in (0, len(pf) - 1),
            "model_mwpm_ler": [mm.at("mwpm", float(pf[i])) for mm in models]}


# ----------------------------------------------------------------------------------------------------------- analyse
def analyse(items: list[Item], args) -> dict:
    p_grid = np.geomspace(args.p_min, args.p_max, args.p_points)
    ds = sorted({it.meta["d"] for it in items})
    models = {d: Model(d, args.p_decode, p_grid, args.model_shots, args.seed) for d in ds}
    exp37 = _exp37_rep()
    e37_ps = sorted({float(p) for v in (exp37 or {}).values() for p in v})
    circuits, perq, checks = {}, {}, {"m2d_matches_explicit_detectors": True, "mv_mwpm_agree_on_trivial_syndrome": True}
    for it in items:
        d, st, m = it.meta["d"], it.meta["state"], models[it.meta["d"]]
        keys = list(it.counts)
        w = np.array([it.counts[k] for k in keys], float)
        bits = np.frombuffer("".join(keys).encode(), np.uint8).reshape(len(keys), -1) - 48
        data, anc = bits[:, :d] ^ st, bits[:, d:]                  # error frames
        r = m.decode(data, anc)
        n = int(w.sum())
        k_mw, k_mv = int(w[r["fail_mwpm"]].sum()), int(w[r["fail_mv"]].sum())
        triv = ~r["det"].any(1)
        agree_triv = bool(np.array_equal(r["fail_mwpm"][triv], r["fail_mv"][triv]))
        checks["mv_mwpm_agree_on_trivial_syndrome"] &= agree_triv
        dflip = (w @ data) / n
        aflip = (w @ anc) / n
        phys = [it.physical_qubits[v] for v in it.meta["data_virtual"] + it.meta["anc_virtual"]]
        for j, q in enumerate(phys):
            role, x = ("data", data[:, j]) if j < d else ("ancilla", anc[:, j - d])
            rec = perq.setdefault(q, {"role": role, "virtual": (it.meta["data_virtual"] + it.meta["anc_virtual"])[j], "by_family": {}})
            fam = f"{'one' if st else 'zero'}_tau{it.meta['tau_us']:g}us"
            f = rec["by_family"].setdefault(fam, [0, 0])
            f[0] += int(w @ x)
            f[1] += n
        mw, mv = _rate(k_mw, n), _rate(k_mv, n)
        fit = {}
        for key, (y, lo, hi) in {"mwpm": (mw["ler"], *mw["ci"]), "mv": (mv["ler"], *mv["ci"])}.items():
            fit[f"p_from_{key}_ler"] = {"p": m.invert(key, y), "ci": [m.invert(key, lo), m.invert(key, hi)],
                                        "upper_bound_only": y == 0}
        fit["p_from_data_flip"] = m.invert("data_flip", float(dflip.mean()))
        fit["p_from_anc_flip"] = m.invert("anc_flip", float(aflip.mean()))
        p_fit = fit["p_from_mwpm_ler"]["p"] or fit["p_from_mwpm_ler"]["ci"][1]
        cmp37 = None
        if exp37 and p_fit:
            pn = min(e37_ps, key=lambda g: abs(math.log(g) - math.log(p_fit)))
            pt = next((v for p, v in exp37.get(f"d={d}", {}).items() if float(p) == pn), None)
            cmp37 = {"p_fit": p_fit, "nearest_grid_p": pn, "p_fit_outside_grid": not (e37_ps[0] <= p_fit <= e37_ps[-1]),
                     "model_1round_mwpm_ler_at_grid_p": m.at("mwpm", pn),
                     "exp37_rounds_d_mwpm": None if pt is None else
                     {"ler": pt["decoders"]["mwpm"]["ler"], "ci": [pt["decoders"]["mwpm"]["ci_lo"], pt["decoders"]["mwpm"]["ci_hi"]],
                      "shots": pt["decoders"]["mwpm"]["shots"], "no_decoder_ler": pt["decoders"]["none"]["ler"]},
                     "note": None if pt is not None else f"exp37 ran d = 3–9 only (d = {d} not in results.json)"}
        circuits[it.label] = {
            "d": d, "state": st, "tau_us": it.meta["tau_us"], "delay_dt": it.meta["delay_dt"], "physical_qubits": phys,
            "mwpm": mw, "majority_vote": mv, "no_decoder_last_data_bit": _rate(int(w @ data[:, -1]), n),
            "mv_vs_mwpm": {"agree_frac": float(w[r["fail_mwpm"] == r["fail_mv"]].sum() / n),
                           "mwpm_only_fail": int(w[r["fail_mwpm"] & ~r["fail_mv"]].sum()),
                           "mv_only_fail": int(w[~r["fail_mwpm"] & r["fail_mv"]].sum()),
                           "trivial_syndrome_frac": float(w[triv].sum() / n), "agree_on_trivial_syndrome": agree_triv},
            "flip_rate_data": [float(x) for x in dflip], "flip_rate_anc": [float(x) for x in aflip],
            "mean_flip_data": float(dflip.mean()), "mean_flip_anc": float(aflip.mean()),
            "detector_rate_layer1": float((w @ r["det"][:, :d - 1]).mean() / n),
            "detector_rate_layer2": float((w @ r["det"][:, d - 1:]).mean() / n),
            "fitted_p": fit, "model_mwpm_ler_at_p_from_data_flip": (ml := m.at("mwpm", fit["p_from_data_flip"]) if fit["p_from_data_flip"] else None),
            "expected_mwpm_failures_at_p_from_data_flip": None if ml is None else ml * n,
            "exp37_comparison": cmp37}

    # ---- LER vs d per (state, τ) series: slope (below threshold?) and a joint uniform-p fit over all d
    series = {}
    for st in (0, 1):
        for tau in sorted({c["tau_us"] for c in circuits.values() if c["state"] == st}):
            rows = sorted((c for c in circuits.values() if c["state"] == st and c["tau_us"] == tau), key=lambda c: c["d"])
            dd = [c["d"] for c in rows]
            s = {"ds": dd, "mwpm_ler": [c["mwpm"]["ler"] for c in rows], "mv_ler": [c["majority_vote"]["ler"] for c in rows],
                 "mwpm_failures": [c["mwpm"]["failures"] for c in rows], "shots": [c["mwpm"]["shots"] for c in rows],
                 "mean_flip_data": [c["mean_flip_data"] for c in rows], "mean_flip_anc": [c["mean_flip_anc"] for c in rows],
                 "p_fit_mwpm": [c["fitted_p"]["p_from_mwpm_ler"]["p"] for c in rows],
                 "p_from_data_flip": [c["fitted_p"]["p_from_data_flip"] for c in rows],
                 "p_from_anc_flip": [c["fitted_p"]["p_from_anc_flip"] for c in rows]}
            for key, fld in (("mwpm", "mwpm"), ("mv", "majority_vote")):
                ks, ns = [c[fld]["failures"] for c in rows], [c[fld]["shots"] for c in rows]
                s[f"{key}_slope"] = _slope(dd, ks, ns)
                s[f"{key}_monotone_nonincreasing"] = all(x >= y for x, y in zip(s[f"{key}_ler"], s[f"{key}_ler"][1:]))
            s["p_joint_fit_mwpm"] = _joint_p([models[d] for d in dd], s["mwpm_failures"], s["shots"], args)
            series[f"{'one' if st else 'zero'}_tau{tau:g}us"] = s

    # ---- per-physical-qubit flip map and outliers
    flip_map, bad = {}, []
    for q, rec in sorted(perq.items()):
        fams = {f: v[0] / v[1] for f, v in rec["by_family"].items()}
        flip_map[str(q)] = {"role": rec["role"], "virtual": rec["virtual"], **{f: round(v, 5) for f, v in fams.items()}}
    for role in ("data", "ancilla"):
        vals = {q: v.get("zero_tau0us") for q, v in flip_map.items() if v["role"] == role and v.get("zero_tau0us") is not None}
        if vals:
            med = float(np.median(list(vals.values())))
            bad += [{"qubit": int(q), "role": role, "flip_zero_tau0": v, "role_median": med}
                    for q, v in vals.items() if v > 2 * med and v - med > 0.01]
    asym = {}
    both = [q for q, v in flip_map.items() if v["role"] == "data" and "one_tau0us" in v and "zero_tau0us" in v]
    if both:
        asym = {"data_qubits": len(both), "mean_flip_prep0": float(np.mean([flip_map[q]["zero_tau0us"] for q in both])),
                "mean_flip_prep1": float(np.mean([flip_map[q]["one_tau0us"] for q in both]))}

    # ---- headline: per series, below threshold? which p? how does it compare with experiment 37?
    head = {}
    for name, s in series.items():
        pj = s["p_joint_fit_mwpm"]
        p_ref = pj["p"] if sum(s["mwpm_failures"]) else pj["ci"][1]
        h = {"slope": s["mwpm_slope"], "p_joint": pj, "p_ref_for_exp37": p_ref}
        txt = (f"{name}: MWPM LER " + ", ".join(f"d={d}: {l:.2e}" for d, l in zip(s["ds"], s["mwpm_ler"]))
               + " (majority " + ", ".join(f"{l:.2e}" for l in s["mv_ler"]) + "). "
               + (_slope_text(s["mwpm_slope"]) if s["mwpm_slope"] else
                  "No logical failure at any d (slope not estimable; LER < 1e-3 at every d). ")
               + (f"Uniform-p model (exp37, rounds = 1) needs p = {pj['p']:.4f} [{pj['ci'][0]:.4f}, {pj['ci'][1]:.4f}]"
                  if sum(s["mwpm_failures"]) else f"Uniform-p model (exp37, rounds = 1): p ≤ {pj['ci'][1]:.4f} (95 %)")
               + f"; raw flips imply p ≈ {np.median([x for x in s['p_from_data_flip'] if x] or [np.nan]):.4f} (data), "
               + f"{np.median([x for x in s['p_from_anc_flip'] if x] or [np.nan]):.4f} (ancilla).")
        if exp37 and p_ref:
            pn = min(e37_ps, key=lambda g: abs(math.log(g) - math.log(p_ref)))
            e = {d: next(v for p, v in exp37[f"d={d}"].items() if float(p) == pn)["decoders"]["mwpm"]["ler"]
                 for d in s["ds"] if f"d={d}" in exp37}
            h.update({"exp37_nearest_grid_p": pn, "exp37_p_ref_outside_grid": not (e37_ps[0] <= p_ref <= e37_ps[-1]),
                      "exp37_mwpm_ler_by_d_rounds_d": {str(d): v for d, v in e.items()},
                      "model_1round_mwpm_ler_by_d_at_grid_p": {str(d): models[d].at("mwpm", pn) for d in s["ds"]}})
            txt += (f" Exp37 (rounds = d, 20 000 shots) at the nearest grid p = {pn:g}"
                    + (" (device p outside exp37's grid 0.001–0.01)" if h["exp37_p_ref_outside_grid"] else "")
                    + ": MWPM LER " + ", ".join(f"d={d}: {v:.2e}" for d, v in e.items()) + ".")
        h["statement"] = txt
        head[name] = h
    head["below_threshold"] = {k: (v["mwpm_slope"] or {}).get("verdict", "no failures") for k, v in series.items()}
    out = {"config": {"p_decode": args.p_decode, "model_shots": args.model_shots, "p_grid": [float(p) for p in p_grid],
                      "decoder": "qec_decoders.MWPMDecoder on stim repetition_code:memory, rounds=1, uniform p_decode",
                      "dem": {str(d): mm.dem for d, mm in models.items()}},
           "headline": head, "series": series, "readout_asymmetry_data": asym, "bad_qubits": bad, "flip_map": flip_map,
           "checks": checks, "circuits": circuits}
    _print(out)
    return out


def _print(m: dict) -> None:
    print(f"\n{'label':24s} {'MWPM LER [95% CI]':30s} {'majority LER':12s} {'p_fit':>8s} {'p(flips)':>8s} {'flip d/a':>13s} {'agree':>6s}")
    for lab, c in m["circuits"].items():
        f = c["fitted_p"]
        pf = f["p_from_mwpm_ler"]["p"]
        pf = f"{pf:.4f}" if pf else f"≤{f['p_from_mwpm_ler']['ci'][1]:.4f}" if f["p_from_mwpm_ler"]["ci"][1] else "-"
        pd = f"{f['p_from_data_flip']:.4f}" if f["p_from_data_flip"] else "-"
        print(f"{lab:24s} {c['mwpm']['ler']:.2e} [{c['mwpm']['ci'][0]:.1e}, {c['mwpm']['ci'][1]:.1e}]   "
              f"{c['majority_vote']['ler']:.2e}     {pf:>8s} {pd:>8s} {c['mean_flip_data']:.3f}/{c['mean_flip_anc']:.3f} "
              f"{c['mv_vs_mwpm']['agree_frac']:6.3f}")
    print(f"\nbad qubits {m['bad_qubits']}; data readout asymmetry {m['readout_asymmetry_data']}; checks {m['checks']}")
    for k, h in m["headline"].items():
        if k != "below_threshold":
            print("-", h["statement"])


def _extra(p):
    p.add_argument("--ds", type=int, nargs="+", default=[3, 5, 7, 9, 11, 13], help="distances, |0…0⟩ family")
    p.add_argument("--taus-us", type=float, nargs="+", default=[0.0, 2.0, 10.0], help="idle τ (µs), |0…0⟩ family")
    p.add_argument("--ones-ds", type=int, nargs="*", default=[3, 7, 13], help="distances, |1…1⟩ family")
    p.add_argument("--ones-taus-us", type=float, nargs="*", default=[0.0, 10.0], help="idle τ (µs), |1…1⟩ family")
    p.add_argument("--p-decode", type=float, default=0.01, help="uniform prior p of the decoder's DEM")
    p.add_argument("--model-shots", type=int, default=100_000, help="Stim shots per p-grid point of the fitting model")
    p.add_argument("--p-min", type=float, default=5e-4)
    p.add_argument("--p-max", type=float, default=0.25)
    p.add_argument("--p-points", type=int, default=24)
    p.add_argument("--fake-method", default="matrix_product_state", help="Aer method for fake-backend rehearsals")


if __name__ == "__main__":
    run_cli(NAME, build, analyse, extra=_extra, description=__doc__.split("\n")[0])
