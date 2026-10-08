"""Experiment 41, laptop side: multi-round repetition-code memory with dynamic circuits. See README.

Sections
  A  converter check: every circuit of the plan (passive and active), with random injected X errors, run noiselessly on
     Aer (stabilizer, through SamplerV2 and qcore.hwjob's joint-register reader) vs Stim's record (passive) or the
     software twin of the real-time correction (active) — must agree bit for bit.
  B  the hardware circuits (multiround_qec.hw.build on the --backend twin, default fake:fez: the line, the delays, the
     Stim referee numbers of every circuit under that device's calibration noise).
  C  predictions: LER(d, R) under the calibration model on the chosen line for the default and the --full plan
     (decoders: MWPM with the calibration prior, majority vote, per-round greedy lookup), ε per round, Λ; plus the
     uniform-p model at p ∈ {0.002, 0.005, 0.01, 0.02} (where Λ comes from and where it ends).
  D  rehearsal: the default hardware circuits through the fake backend's calibration-derived Aer noise model
     (matrix_product_state), analysed by the same analyse() the hardware script uses.
  E  figures (device points and that day's referee added when results/hardware holds a real-device record and its
     offline re-analysis, scripts/reanalyse_hardware.py), csv, results.json. `--figures-only` redraws them from
     results.json without simulating.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import time
import warnings
import zlib
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=DeprecationWarning)

from multiround_qec import hw  # noqa: E402
from multiround_qec.convert import stim_to_qiskit  # noqa: E402
from multiround_qec.decode import MemoryModel, counts_to_records  # noqa: E402
from multiround_qec.feedforward import emulate_active, make_feedforward  # noqa: E402
from multiround_qec.stimgen import UniformNoise, data_qubits, moments  # noqa: E402

UNIFORM_P = [0.002, 0.005, 0.01, 0.02]


def parse():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backend", default="fake:fez", help="device twin for the line + calibration (fake:fez|marrakesh|torino|kingston)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="d ≤ 7, rounds ≤ 4, few shots (< 2 min)")
    p.add_argument("--out", default="results")
    p.add_argument("--shots", type=int, default=None, help="rehearsal shots per circuit (default 4000; quick 300)")
    p.add_argument("--stim-shots", type=int, default=None, help="Stim shots per prediction point (default 100 000; quick 4 000)")
    p.add_argument("--no-rehearsal", action="store_true")
    p.add_argument("--figures-only", action="store_true",
                   help="redraw the figures from <out>/results.json and the device record in results/hardware (no simulation)")
    return p.parse_args()


def hw_args(a, plan: str, stim_shots: int, backend, fake: bool, submit: bool) -> SimpleNamespace:
    ns = SimpleNamespace(full=plan == "full", ds=None, rounds=None, ones_ds=None, ones_rounds=None, active_ds=None,
                         active_states=None, active_rounds=None, ff_style="tree", line=None, no_idle_delays=False,
                         stim_shots=stim_shots, fake_method="matrix_product_state", path_expansions=50_000,
                         seed=a.seed, opt_level=3, job=None, out="results/hardware", hw_backend=backend, hw_fake=fake,
                         submit=submit, p_min=1e-4, p_max=0.2)
    if plan == "quick":
        ns.ds, ns.rounds, ns.ones_ds, ns.ones_rounds = [3, 5, 7], [1, 2, 4], [3, 7], [4]
        ns.active_ds, ns.active_states, ns.active_rounds = [3], [0, 1], [4]
    return ns


# ----------------------------------------------------------------------------------------------- A
def converter_check(plan, seed: int, trials: int) -> dict:
    from qiskit_aer.primitives import SamplerV2
    from qcore.hwjob import pub_joint_counts
    sampler = SamplerV2(default_shots=4, seed=seed, options={"backend_options": {"method": "stabilizer"}})
    rng = np.random.default_rng(seed)
    rows, ok = [], True
    t0 = time.perf_counter()
    for kind, d, R, s in plan:
        m = MemoryModel(d, R, s)
        nmom = len(moments(m.circuit))
        ff = make_feedforward(d, data_qubits(d), "tree") if kind == "active" else None
        circs, wants = [], []
        for t in range(trials):
            errs = [(int(rng.integers(0, nmom - 1)), int(rng.integers(0, 2 * d - 1))) for _ in range(t % 4)]
            c = _inject(m.circuit, errs)
            want = c.compile_sampler(seed=1).sample(1).astype(np.uint8)
            if kind == "active":
                want, _ = emulate_active(want, d, R)
            circs.append(stim_to_qiskit(c, idle_delay_dt={"MR": 786, "M": 390}, feedforward=ff))
            wants.append(want[0])
        res = sampler.run(circs).result()
        good = 0
        for pub, want in zip(res, wants):
            got = counts_to_records(pub_joint_counts(pub))
            good += int((got == want).all())
        rows.append({"label": hw.label_of(kind, d, R, s), "trials": trials, "match": good})
        ok &= good == trials
    return {"all_records_match": bool(ok), "circuits": rows, "wall_s": time.perf_counter() - t0,
            "method": "Aer stabilizer via qiskit_aer SamplerV2 + qcore.hwjob.pub_joint_counts vs Stim (passive) / "
                      "Stim + emulate_active (active); random X injections, up to 3 per circuit"}


def _inject(c, errors):
    import stim
    out, k, pend = stim.Circuit(), 0, {}
    for kk, q in errors:
        pend.setdefault(kk, []).append(q)
    for inst in c.flattened():
        if inst.name == "TICK":
            for q in pend.get(k, []):
                out.append("X", [q])
            k += 1
        out.append(inst)
    return out


# ----------------------------------------------------------------------------------------------- C
def prediction_series(items, decoders=("mwpm_calib", "majority", "greedy_lut")) -> dict:
    """ε per round and Λ from the Stim referee numbers stored in Item.exact (calibration noise on the line), with the
    same fits the hardware analysis uses (hw.series_point / hw.series_lambdas)."""
    out = {}
    for s in (0, 1):
        rows = [it for it in items if it.meta["kind"] == "passive" and it.meta["state"] == s]
        ds = sorted({it.meta["d"] for it in rows})
        if not ds:
            continue
        for dec in decoders:
            per_d = {}
            for d in ds:
                rr = sorted((it for it in rows if it.meta["d"] == d), key=lambda it: it.meta["rounds"])
                Rs = [it.meta["rounds"] for it in rr]
                per_d[str(d)] = hw.series_point(Rs, [it.exact[dec]["k"] for it in rr], [it.exact[dec]["n"] for it in rr])
                per_d[str(d)]["ler"] = [it.exact[dec]["rate"] for it in rr]
            out[f"{hw.STATES[s]}_{dec}"] = hw.series_lambdas(ds, per_d)
    return out


def uniform_sweep(ds, Rs, ps, shots, seed) -> dict:
    """Stim's repetition-code noise at one p (plus the idle depolarisation), MWPM at the true p, majority, greedy."""
    out = {}
    for p in ps:
        per_d = {}
        for d in ds:
            ks, ns, kmv, kgr = [], [], [], []
            for R in Rs:
                mm = MemoryModel(d, R, 0)
                rec = mm.sample(UniformNoise(p), shots, zlib.crc32(f"{seed}|{d}|{R}|{p}".encode()) & 0x7FFFFFFF)
                ks.append(int(mm.mwpm_fail(rec, mm.matcher(UniformNoise(p))).sum()))
                kmv.append(int(mm.majority_fail(rec).sum()))
                kgr.append(int(mm.greedy_fail(rec).sum()))
                ns.append(shots)
            per_d[str(d)] = hw.series_point(Rs, ks, ns)
            per_d[str(d)].update({"majority_failures": kmv, "greedy_failures": kgr})
        out[str(p)] = hw.series_lambdas(ds, per_d)
    return out


# ----------------------------------------------------------------------------------------------- D
def rehearsal(items, args_ns, shots: int) -> dict:
    from qcore.hwjob import item_counts_from_pub, make_sampler, transpile_items
    be = args_ns.hw_backend
    t0 = time.perf_counter()
    transpile_items(items, be, args_ns.opt_level, args_ns.seed)
    sampler = make_sampler(be, shots)
    sampler.options.simulator.seed_simulator = args_ns.seed        # reproducible (see hw.configure_fake_rehearsal)
    # one Aer call for the whole batch: every circuit runs with the same method (MPS), so the mixed-method problem
    # that made qcore.hwjob run circuits one by one does not arise, and the noise model is serialised once
    res = sampler.run([it.isa for it in items]).result()
    for it, pub in zip(items, res):
        item_counts_from_pub(it, pub)
    t_sim = time.perf_counter() - t0
    m = hw.analyse(items, args_ns)
    m["wall_s"] = {"simulate": t_sim, "total": time.perf_counter() - t0}
    m["shots"] = shots
    m["method"] = "fake backend calibration noise (pruned to the line, T2 ≤ 2 T1), Aer matrix_product_state"
    return m


# ----------------------------------------------------------------------------------------------- E
# colours: validated categorical palette (CVD-separated); a series keeps its colour in every panel
COL = {"zero": "#2a78d6", "one": "#eb6834", "majority": "#1baf7a", "greedy": "#eda100", "ink": "#52514e", "grid": "#e1e0d9"}


def load_device(hw_dir: Path) -> dict | None:
    """The newest real-device record in results/hardware (qcore.hwjob, `--job`) and its offline re-analysis
    (scripts/reanalyse_hardware.py), for the device points of the figures. None if there is none."""
    recs = []
    for f in sorted(hw_dir.glob(f"{hw.NAME}_ibm_*.json")):
        if f.stem.endswith("_offline"):
            continue
        try:
            r = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if r.get("metrics") and not r.get("fake"):
            recs.append((r.get("timestamp", ""), f, r))
    if not recs:
        return None
    _, f, r = max(recs, key=lambda x: x[0])
    off = f.with_name(f.stem + "_offline.json")
    return {"record": r, "offline": json.loads(off.read_text()) if off.exists() else None,
            "label": f"{r['backend']} {r['job_id']}"}


def _style(ax):
    ax.grid(True, which="major", color=COL["grid"], lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def _eps_points(per_d):
    ds = sorted(int(d) for d in per_d)
    pts = [(d, per_d[str(d)]["eps"], per_d[str(d)]["ci"]) for d in ds if sum(per_d[str(d)].get("failures", [1]))]
    ub = [(d, per_d[str(d)]["ci"][1]) for d in ds if not sum(per_d[str(d)].get("failures", [1]))]
    return pts, ub


def figures(out: Path, pred: dict, reh: dict | None, sweep: dict, dev: dict | None = None) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = []
    # 1: ε per round vs d — (a) fake:fez prediction + rehearsal, (b) the device against that day's referee, (c) uniform p
    npan = 3 if dev else 2
    fig, ax = plt.subplots(1, npan, figsize=(5.4 * npan, 6.0 if dev else 4.4))
    for key, st, col in (("zero_mwpm_calib", "o-", COL["zero"]), ("one_mwpm_calib", "s-", COL["one"]),
                         ("zero_majority", "o:", COL["majority"]), ("zero_greedy_lut", "o--", COL["greedy"])):
        if key in pred:
            pts, ub = _eps_points(pred[key]["per_d"])
            if pts:
                ax[0].semilogy([p[0] for p in pts], [p[1] for p in pts], st, color=col, lw=1.5, ms=5,
                               label=f"Stim, calibration model: {key}")
            if ub:
                ax[0].semilogy(*zip(*ub), "v", color=col, alpha=0.6, ms=5)
    if reh:
        for key, st in (("zero_mwpm_calib", "D"), ("one_mwpm_calib", "^")):
            if key in reh["series"]:
                pts, _ = _eps_points(reh["series"][key]["per_d"])
                if pts:
                    e = np.array([p[1] for p in pts])
                    ax[0].errorbar([p[0] for p in pts], e, yerr=[np.maximum(e - [p[2][0] for p in pts], 0), np.array([p[2][1] for p in pts]) - e],
                                   fmt=st, color="k", mfc="white", capsize=3, ms=6, label=f"fake:fez rehearsal {key}")
    ax[0].set_xlabel("distance d")
    ax[0].set_ylabel("logical error per round ε_d")
    ax[0].set_title("Prediction on fake:fez's line (▽ = 95 % upper bound, 0 failures)", fontsize=9)
    ax[0].legend(fontsize=6)
    if dev:
        r, off = dev["record"], dev["offline"]
        a1 = ax[1]
        ref = (off or {}).get("prediction_submitted_line", {}).get("series", {})
        for key, col, mk, name in (("zero_mwpm_calib", COL["zero"], "o", "|0…0⟩ MWPM"), ("one_mwpm_calib", COL["one"], "s", "|1…1⟩ MWPM"),
                                   ("one_majority", COL["majority"], "^", "|1…1⟩ majority")):
            if key in ref:
                pts, ub = _eps_points(ref[key]["per_d"])
                if pts:
                    a1.semilogy([p[0] for p in pts], [p[1] for p in pts], "--", color=col, lw=1.2,
                                label=f"Stim referee, day's calibration: {name}")
                if ub:
                    a1.semilogy(*zip(*ub), "v", color=col, alpha=0.5, ms=4)
            sr = r["metrics"]["series"].get(key)
            if sr:
                pts, ub = _eps_points(sr["per_d"])
                if pts:
                    e = np.array([p[1] for p in pts])
                    lo = np.array([p[2][0] for p in pts])
                    hi = np.array([p[2][1] for p in pts])
                    g = sr["lambda_global"]
                    a1.errorbar([p[0] for p in pts], e, yerr=[np.maximum(e - lo, 0), hi - e], fmt=mk + "-", color=col, mec="k",
                                capsize=3, ms=7, lw=1.5, label=f"{dev['label'].split()[0]}: {name}" + (f", {g['text']}" if g else ""))
                if ub:
                    a1.semilogy(*zip(*ub), "v", color=col, mec="k", ms=6)
        if off and off.get("fitted_model", {}).get("lambda_one", {}).get("fitted"):
            fm = off["fitted_model"]["lambda_one"]["fitted"]
            ds = sorted(int(d) for d in fm["eps"])
            a1.semilogy(ds, [fm["eps"][str(d)] for d in ds], ":", color=COL["one"], lw=1.5,
                        label=f"independent errors at the device's fitted rates, {fm['text']}")
        a1.set_xlabel("distance d")
        a1.set_title(f"{dev['label']}: device (markers) vs that day's referee (dashed)", fontsize=9)
        a1.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1, frameon=False)
    axs = ax[-1]
    for (p, v), col in zip(sweep.items(), (COL["zero"], COL["one"], COL["majority"], COL["greedy"], COL["ink"])):
        ds = sorted(int(d) for d in v["per_d"])
        pts = [(d, v["per_d"][str(d)]["eps"]) for d in ds if sum(v["per_d"][str(d)]["failures"])]
        if pts:
            axs.semilogy(*zip(*pts), "o-", color=col, lw=1.5, ms=5, label=f"uniform p = {p}" + (f", Λ = {v['lambda_global']['lambda']:.1f}" if v["lambda_global"] else ""))
    axs.set_xlabel("distance d")
    axs.set_title("Uniform circuit noise (Stim generator noise + idle)", fontsize=9)
    axs.legend(fontsize=7)
    for a_ in ax:
        _style(a_)
    fig.tight_layout()
    fig.savefig(out / "eps_vs_d.png", dpi=120)
    files.append("eps_vs_d.png")
    plt.close(fig)
    if reh or dev:
        # 2: detector rate by round — rehearsal and device (with that day's referee, dashed)
        srcs = [("fake:fez rehearsal", reh["circuits"], None)] if reh else []
        if dev:
            srcs.append((f"device {dev['label']}", dev["record"]["metrics"]["circuits"],
                         {it["label"]: it.get("exact") for it in dev["record"]["items"]}))
        fig, ax = plt.subplots(1, len(srcs), figsize=(6.2 * len(srcs), 4.4), squeeze=False)
        dcol = {3: COL["zero"], 7: COL["one"], 13: COL["majority"]}
        for a_, (title, circ, exact) in zip(ax[0], srcs):
            rmax0 = max(c["rounds"] for c in circ.values() if c["state"] == 0)
            for lab, c in circ.items():
                if c["kind"] != "passive" or c["d"] not in dcol:
                    continue
                if not ((c["state"] == 0 and c["rounds"] == rmax0) or (c["state"] == 1 and exact is not None)):
                    continue
                br = c["detector_rate_by_round"]
                mk = "o-" if c["state"] == 0 else "s-"
                a_.plot(range(len(br)), br, mk, color=dcol[c["d"]], lw=1.5, ms=5, label=lab)
                if exact and exact.get(lab):
                    a_.plot(range(len(br)), exact[lab]["detector_rate_by_round"], "--", color=dcol[c["d"]], lw=1, alpha=0.8)
            a_.set_xlabel("round t (last = final data layer)")
            a_.set_ylabel("detector firing rate")
            a_.set_title(f"Detector rate per round, {title}" + ("\n(dashed: Stim referee of that day)" if exact else ""), fontsize=9)
            a_.legend(fontsize=7)
            _style(a_)
        fig.tight_layout()
        fig.savefig(out / "detector_rate_by_round.png", dpi=120)
        files.append("detector_rate_by_round.png")
        plt.close(fig)
        # 3: active vs passive — one panel per (source, state); the referee's active-direct prediction as a tick
        srcs = []
        if reh and reh.get("active"):
            srcs.append(("fake:fez rehearsal", reh["active"]))
        if dev and dev["record"]["metrics"].get("active"):
            srcs.append((f"device {dev['label']}", dev["record"]["metrics"]["active"]))
        if srcs:
            fig, ax = plt.subplots(len(srcs), 2, figsize=(10, 3.4 * len(srcs)), squeeze=False)
            keys = (("active_direct", "active,\nread directly", COL["one"]), ("twin_greedy_lut", "passive twin,\nLUT in software", COL["greedy"]),
                    ("twin_majority", "passive twin,\nmajority", COL["majority"]), ("twin_mwpm_calib", "passive twin,\nMWPM", COL["zero"]))
            for row, (title, act) in enumerate(srcs):
                for col_, st in enumerate(("zero", "one")):
                    a_ = ax[row][col_]
                    lab = next((l for l in act if l.endswith(st)), None)
                    if lab is None:
                        a_.axis("off")
                        continue
                    A = act[lab]
                    v = [A.get(k, {}).get("rate", np.nan) for k, _, _ in keys]
                    ci = [A.get(k, {}).get("ci", [np.nan, np.nan]) for k, _, _ in keys]
                    xs = np.arange(len(keys))
                    a_.bar(xs, v, 0.7, color=[c for _, _, c in keys],
                           yerr=[[max(a - c[0], 0) for a, c in zip(v, ci)], [c[1] - a for a, c in zip(v, ci)]], capsize=3,
                           edgecolor="white", linewidth=2)
                    sa = A.get("stim_active_direct")
                    if sa:
                        a_.plot([-0.4, 0.4], [sa["rate"]] * 2, "k--", lw=1.2, label="Stim referee (active)")
                        a_.legend(fontsize=7, loc="upper right")
                    fc = A.get("feedforward_cost")
                    tf = (A.get("t_ff_fit") or {})
                    sub = f"Δ(active − twin LUT) = {fc['diff']:+.2e} [{fc['ci'][0]:+.1e}, {fc['ci'][1]:+.1e}]" if fc else ""
                    if tf.get("t_ff_s") is not None:
                        sub += f"\nLER-fitted t_ff = {tf['t_ff_s'] * 1e6:.1f} µs"
                    a_.set_xticks(xs, [n for _, n, _ in keys], fontsize=7)
                    a_.set_ylabel("logical error rate")
                    a_.set_title(f"{title}: {lab}\n{sub}", fontsize=8)
                    _style(a_)
            fig.tight_layout()
            fig.savefig(out / "active_vs_passive.png", dpi=120)
            files.append("active_vs_passive.png")
            plt.close(fig)
    return files


def write_csv(out: Path, items) -> None:
    with open(out / "predicted_ler.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "kind", "d", "rounds", "state", "stim_shots", "mwpm_calib", "mwpm_lo", "mwpm_hi", "majority",
                    "greedy_lut", "detector_rate_round0", "detector_rate_mid", "detector_rate_final"])
        for it in items:
            e = it.exact
            br = e["detector_rate_by_round"]
            w.writerow([it.label, it.meta["kind"], it.meta["d"], it.meta["rounds"], it.meta["state"], e["stim_shots"],
                        f"{e['mwpm_calib']['rate']:.4e}", f"{e['mwpm_calib']['ci'][0]:.3e}", f"{e['mwpm_calib']['ci'][1]:.3e}",
                        f"{e['majority']['rate']:.4e}", f"{e['greedy_lut']['rate']:.4e}", f"{br[0]:.4f}",
                        f"{br[len(br) // 2]:.4f}", f"{br[-1]:.4f}"])


def main():
    a = parse()
    t0 = time.perf_counter()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.figures_only:
        m = json.loads((out / "results.json").read_text())["metrics"]
        dev = load_device(ROOT / "results" / "hardware")
        files = figures(out, m["prediction"]["calibration"]["series"], m.get("rehearsal"), m["prediction"]["uniform_sweep"], dev)
        print(f"[run] figures {files} redrawn" + (f" with the device record {dev['label']}" if dev else ""))
        return
    stim_shots = a.stim_shots or (4000 if a.quick else 100_000)
    shots = a.shots or (300 if a.quick else 4000)
    from qcore.hwjob import get_backend, is_fake
    be = get_backend(a.backend)
    fake = is_fake(a.backend)
    timings = {}

    # B: hardware circuits + Stim referee (default plan; quick plan with --quick)
    t = time.perf_counter()
    ns = hw_args(a, "quick" if a.quick else "default", stim_shots, be, fake, submit=not a.no_rehearsal)
    items = hw.build(ns)
    timings["build_default_s"] = time.perf_counter() - t
    plan = hw.plan_from_args(ns)

    # A: converter check on every circuit of the plan
    t = time.perf_counter()
    conv = converter_check(plan, a.seed, trials=3 if a.quick else 8)
    timings["converter_check_s"] = time.perf_counter() - t
    print(f"[A] converter check: all records match = {conv['all_records_match']} ({len(plan)} circuits)")

    # C: predictions on the calibration model (default plan), full plan, uniform sweep
    pred = prediction_series(items)
    full_pred = None
    if not a.quick:
        t = time.perf_counter()
        be_full = get_backend(a.backend)
        ns_full = hw_args(a, "full", stim_shots // 2, be_full, fake, submit=False)
        items_full = hw.build(ns_full)
        full_pred = {"line": ns_full.exp41["line_choice"]["line"], "series": prediction_series(items_full),
                     "circuits": {it.label: it.exact for it in items_full},
                     "estimated_qpu_s_4000_shots": 1.4 * sum(it.cost_factor for it in items_full)}
        timings["build_full_s"] = time.perf_counter() - t
    t = time.perf_counter()
    sweep = uniform_sweep([3, 5, 7] if a.quick else [3, 5, 7, 9, 11, 13], [1, 2, 4] if a.quick else [1, 2, 4, 8],
                          UNIFORM_P[1:3] if a.quick else UNIFORM_P, stim_shots, a.seed)
    timings["uniform_sweep_s"] = time.perf_counter() - t

    # D: rehearsal
    reh = None
    if not a.no_rehearsal:
        reh = rehearsal(items, ns, shots)
        timings["rehearsal_s"] = reh["wall_s"]["total"]

    files = figures(out, pred, reh, sweep, load_device(ROOT / "results" / "hardware"))
    write_csv(out, items)
    metrics = {
        "line": ns.exp41["line_choice"], "line_calibration": ns.exp41["line_calibration"],
        "idle_delay_dt": ns.exp41["idle_delay_dt"], "plan": [list(p) for p in plan],
        "estimated_qpu_s_4000_shots": 1.4 * sum(it.cost_factor for it in items),
        "converter_check": conv,
        "prediction": {"calibration": {"series": pred, "circuits": {it.label: it.exact for it in items}},
                       "calibration_full_plan": full_pred, "uniform_sweep": sweep},
        "rehearsal": reh, "exp37_one_round": hw.EXP37_ONE_ROUND, "timings_s": timings, "figures": files}
    payload = {"timestamp": datetime.now(timezone.utc).isoformat(), "seed": a.seed,
               "backend": f"{a.backend} (calibration + Aer MPS rehearsal); Stim + PyMatching for predictions",
               "qcore_version": __import__("qcore").__version__, "platform": platform.platform(),
               "python": platform.python_version(), "wall_clock_s": round(time.perf_counter() - t0, 2),
               "config": {"quick": a.quick, "stim_shots": stim_shots, "rehearsal_shots": shots, "uniform_p": UNIFORM_P,
                          "plan": "quick" if a.quick else "default (= hardware script defaults)"},
               "metrics": metrics}
    (out / "results.json").write_text(json.dumps(payload, indent=1, default=_json))
    print(f"[run] wrote {out / 'results.json'} in {payload['wall_clock_s']:.1f} s")
    _summary(metrics)


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def _summary(m):
    for k, v in m["prediction"]["calibration"]["series"].items():
        g = v["lambda_global"]
        print(f"[C] {k}: ε/round " + ", ".join(f"d={d}: {x['eps']:.2e}" for d, x in v["per_d"].items())
              + (f"; {g['text']}" if g else ""))
    for p, v in m["prediction"]["uniform_sweep"].items():
        g = v["lambda_global"]
        print(f"[C] uniform p = {p}: {g['text']}" if g else f"[C] uniform p = {p}: no failures")


if __name__ == "__main__":
    main()
