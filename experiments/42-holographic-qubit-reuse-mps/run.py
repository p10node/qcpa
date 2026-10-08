"""Experiment 42 — holographic (qubit-reuse) MPS sampling: laptop side.

Builds exactly the circuits scripts/hardware_run_ibm.py submits (holographic_mps.hw.build on the fake backend),
computes every exact referee (transfer-matrix contraction, closed forms, brute-force checks, TFIM exact
diagonalisation for the χ = 4 state), checks the circuits noiselessly on Aer, rehearses them on the fake backend's
calibration noise model through qcore.hwjob's own transpile + SamplerV2 path, analyses the rehearsal with the same
code the hardware script uses, fits the per-reuse noise model and writes results/results.json, figures and tables.

    uv run python run.py --quick        # L ≤ 50, unitary L = 25 (< 2 min on an idle laptop)
    uv run python run.py                # the default hardware plan: L ∈ {25, 50, 100, 200}, unitary L ∈ {25, 50, 100}
    uv run python run.py --full         # the --full hardware plan (+ L = 300, + families, + unitary GHZ)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from holographic_mps import analysis as A  # noqa: E402
from holographic_mps import hw as HW  # noqa: E402
from holographic_mps import mps as M  # noqa: E402
from holographic_mps import noise as N  # noqa: E402
from holographic_mps import states as S  # noqa: E402
from holographic_mps import tfim as T  # noqa: E402


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="toy scale for the test suite")
    ap.add_argument("--full", action="store_true", help="the --full hardware plan")
    ap.add_argument("--backend", default="fake:fez")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shots", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--no-rehearsal", action="store_true")
    ap.add_argument("--reoptimise", action="store_true", help="re-run the χ = 4 holoVQE optimisation (rewrites chi4_params.json)")
    return ap.parse_args(argv)


def config(a) -> dict:
    if a.smoke:
        return {"mode": "smoke", "L": [12], "families": ["ghz_z", "xi5_z", "tfim4"], "unitary_L": [12],
                "shots": a.shots or 300, "ed_L": 10, "aer_check_L": 5, "aer_check_shots": 2000}
    if a.quick:
        return {"mode": "quick", "L": [25, 50], "families": HW.DEFAULT_FAMILIES, "unitary_L": [25],
                "shots": a.shots or HW.DEFAULT_SHOTS, "ed_L": 16, "aer_check_L": 8, "aer_check_shots": 4000}
    if a.full:
        return {"mode": "full", "L": HW.DEFAULT_L + HW.FULL_EXTRA_L, "families": HW.DEFAULT_FAMILIES + HW.FULL_EXTRA_FAMILIES,
                "unitary_L": None, "full_plan": True, "shots": a.shots or HW.DEFAULT_SHOTS, "ed_L": 20,
                "aer_check_L": 8, "aer_check_shots": 20000}
    return {"mode": "default", "L": HW.DEFAULT_L, "families": HW.DEFAULT_FAMILIES, "unitary_L": [25, 50, 100],
            "shots": a.shots or HW.DEFAULT_SHOTS, "ed_L": 20, "aer_check_L": 8, "aer_check_shots": 20000}


# ----------------------------------------------------------------------------- 1. exact referees
def exact_referees(cfg, g) -> dict:
    t0 = time.perf_counter()
    out = {"families": {}}
    for fam in sorted(set(HW.DEFAULT_FAMILIES + HW.FULL_EXTRA_FAMILIES)):
        sp = HW.family_spec(fam, g)
        K = M.ideal_instrument(sp)
        xi = M.xi_from_instrument(K)
        bulk = M.bulk_values(K, 20)
        rec = {"chi": sp.chi, "n_2q_per_site": sp.n_2q(), "xi_transfer": xi["xi"], "lambda_transfer": xi["lambda"],
               "lambda_arg": xi.get("lambda_arg", 0.0), "transfer_spectrum_abs": [float(abs(v)) for v in M.transfer_spectrum(sp)],
               "z_bulk": bulk["z"], "zz_bulk_r1_to_10": bulk["zz"][:10].tolist()}
        if sp.meta.get("family") == "markov":
            th = sp.meta["theta"]
            ch = M.chain(sp, 60)
            rec.update({"theta": th, "memory": sp.meta["memory"], "xi_closed_form": S.xi_markov(th),
                        "max_dev_z_closed_form": float(np.abs(ch.z() - S.markov_exact_z(th, 60)).max()),
                        "max_dev_zz_closed_form": float(np.abs(ch.zz_from(10, 30) - math.cos(th) ** np.arange(1, 31)).max())})
        Lb = 8 if sp.k == 1 else 6
        rec["brute_force_L"] = Lb
        rec["brute_force_tvd"] = M.tvd(M.brute_force_distribution(sp, Lb), M.mps_distribution(sp, Lb))
        # bulk decay fitted on the exact C(r) vs the transfer-matrix λ (r ∈ [5, 25], above 1e-9)
        if math.isfinite(xi["xi"]) and xi["xi"] > 0:
            r = np.arange(1, 41)
            C = M.bulk_values(K, 40)["zz"] - bulk["z"] ** 2
            f = A.fit_decay_exact(r[4:25], np.abs(C[4:25]), floor=1e-9)
            rec["lambda_fit_bulk_r5_25"] = f["lambda"] if f else None
        out["families"][fam] = rec
    # timing of the exact referee at the largest size (classical cost of every number here)
    t1 = time.perf_counter()
    ch = M.chain(HW.family_spec("tfim4", g), 300)
    ch.cov_matrix()
    ch.window_marginals(3)
    out["exact_cost_L300_chi4_s"] = time.perf_counter() - t1
    out["wall_s"] = time.perf_counter() - t0
    return out


def chi4_reference(cfg, g, reopt: bool) -> dict:
    d = T.load_or_optimise(g, force=reopt, restarts=12, seed=0)
    sp = HW.family_spec("tfim4", g)
    en = T.energy_density(sp, g)
    ed = T.tfim_reference(cfg["ed_L"], g, rmax=9)
    bulk = M.bulk_values(M.ideal_instrument(sp), 9)
    return {"g": g, "holo_energy_density": en["e"], "e0_exact": d["e0_exact"], "rel_error": d["rel_error"],
            "bulk_z": en["z"], "bulk_x": en["x"], "bulk_zz_r1_to_9": bulk["zz"].tolist(), "xi_mps": sp.meta["xi_exact"],
            "xi_tfim_exact": T.xi_exact_tfim(g), "optimisation": {k: v for k, v in d.items() if k != "params"},
            "ed": ed}


# ----------------------------------------------------------------------------- 2. noiseless Aer check
def aer_noiseless_check(cfg, g, seed) -> dict:
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    from holographic_mps.circuits import holographic_circuit, unitary_circuit
    L, shots = cfg["aer_check_L"], cfg["aer_check_shots"]
    sim = AerSimulator(method="density_matrix", seed_simulator=seed, max_parallel_threads=1)
    out = {}
    w = 1 << np.arange(L)[::-1]
    for fam in ["ghz_z", "ghz_x", "xi5_z", "xi5_x", "tfim4"]:
        sp = HW.family_spec(fam, g)
        for kind in ("holo", "unit"):
            if kind == "unit" and sp.k != 1:
                continue
            qc = holographic_circuit(sp, L, idle_dt=16) if kind == "holo" else unitary_circuit(sp, L)
            cnt = sim.run(transpile(qc, sim), shots=shots).result().get_counts()
            bits = A.bits_from_counts({k[::-1]: v for k, v in cnt.items()}, L)
            emp = np.bincount(bits.astype(np.int64) @ w, minlength=2 ** L) / shots
            ex = M.mps_distribution(sp, L)
            rng = np.random.default_rng([seed, L, 7])
            ide = np.bincount(M.chain(sp, L).sample(shots, rng).astype(np.int64) @ w, minlength=2 ** L) / shots
            out[f"{kind}_{fam}"] = {"L": L, "shots": shots, "tvd_aer_vs_exact": M.tvd(emp, ex),
                                    "tvd_ideal_sampler_vs_exact": M.tvd(ide, ex)}
    return out


# ----------------------------------------------------------------------------- 3. build + dry run + rehearsal
def make_args(cfg, a, backend):
    ns = argparse.Namespace(full=bool(cfg.get("full_plan")), L=cfg["L"], families=cfg["families"],
                            unitary_L=cfg["unitary_L"], star=None, path=None, g=T.G_DEFAULT,
                            fake_method="matrix_product_state", no_idle_delays=False, fit_reset=True,
                            seed=a.seed, submit=not a.no_rehearsal, job=None, out=str(Path(a.out) / "hardware"),
                            opt_level=3, allow_swaps=False, shots=cfg["shots"])
    ns.hw_backend = backend
    ns.hw_fake = True
    return ns


def rehearse(cfg, a) -> tuple[dict, list, argparse.Namespace]:
    from qcore.hwjob import (estimate_qpu_seconds, get_backend, item_counts_from_pub, make_sampler, transpile_items)
    be = get_backend(a.backend)
    ns = make_args(cfg, a, be)
    t0 = time.perf_counter()
    items = HW.build(ns)
    transpile_items(items, be, ns.opt_level, ns.seed, ns.allow_swaps)
    t_build = time.perf_counter() - t0
    dry = [{"label": it.label, "n_2q": it.n_2q, "depth_2q": it.depth_2q, "swaps": it.swaps,
            "n_qubits": len(it.physical_qubits), "physical_qubits": it.physical_qubits if len(it.physical_qubits) <= 5 else None,
            "duration_us": (it.duration_s or 0) * 1e6, "cost_factor": it.cost_factor,
            "measure": it.ops.get("measure", 0), "reset": it.ops.get("reset", 0)} for it in items]
    est = estimate_qpu_seconds(items, cfg["shots"])
    out = {"dry_run": dry, "qpu_seconds_estimate": est, "build_transpile_s": t_build, "exp42": ns.exp42}
    if a.no_rehearsal:
        return out, items, ns
    sampler = make_sampler(be, cfg["shots"], seed=a.seed)
    t1 = time.perf_counter()
    times = {}
    for it in items:
        ts = time.perf_counter()
        pub = sampler.run([it.isa]).result()[0]
        item_counts_from_pub(it, pub)
        times[it.label] = time.perf_counter() - ts
    out["rehearsal_sim_s"] = time.perf_counter() - t1
    out["rehearsal_sim_s_per_circuit"] = times
    t2 = time.perf_counter()
    out["analysis"] = HW.analyse(items, ns)
    out["analysis_s"] = time.perf_counter() - t2
    return out, items, ns


# ----------------------------------------------------------------------------- figures and tables
HW_RECORD_GLOB = f"{HW.NAME}_ibm_*.json"


def hw_overlay(out: Path) -> dict | None:
    """Device data to overlay on the figures: the newest real-device record in <out>/hardware (written by
    scripts/hardware_run_ibm.py --job) and, if present, its offline re-analysis (scripts/reanalyse_hardware.py)."""
    recs = sorted(p for p in (out / "hardware").glob(HW_RECORD_GLOB)
                  if "_pending_" not in p.name and not p.name.endswith("_reanalysis.json"))
    if not recs:
        return None
    rec = json.loads(recs[-1].read_text())
    hw = {"arrays": rec["metrics"]["arrays"], "headline": rec["metrics"]["headline"],
          "tag": f"{rec['backend']} {rec.get('job_id', '')}".strip(), "extra_cbar": {}}
    ra = recs[-1].with_name(recs[-1].stem + "_reanalysis.json")
    if ra.exists():
        hw["extra_cbar"] = json.loads(ra.read_text()).get("figure_curves", {})
    return hw


def figures(res, out: Path, cfg, hw: dict | None = None):
    """Rehearsal figures; with `hw` (hw_overlay) the device points are drawn on top of the same panels (the
    rehearsal is then shown faint, and the device's own calibration model dashed)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    an = res["rehearsal"].get("analysis")
    if not an:
        return []
    arr = an["arrays"]
    harr = (hw or {}).get("arrays") or {}
    tag = (hw or {}).get("tag", "device")
    fams = [f for f in cfg["families"]]
    Lmax = max(cfg["L"])
    files = []
    # (1) <Z_i> drift
    fig, axs = plt.subplots(1, len(fams), figsize=(4.2 * len(fams), 3.4), squeeze=False)
    for ax, fam in zip(axs[0], fams):
        lab = HW.label_of("holo", fam, Lmax)
        if lab not in arr:
            continue
        d = arr[lab]
        i = np.arange(1, len(d["z"]) + 1)
        if lab in harr:
            h = harr[lab]
            ax.plot(i, d["z"], ".", ms=2, color="#4c72b0", alpha=0.35, label="fake:fez rehearsal")
            ax.plot(i, d["z_model"], ":", color="#4c72b0", lw=1.0, alpha=0.7, label="fake:fez calibration model")
            ax.errorbar(i, h["z"], yerr=h["z_se"], fmt=".", ms=3, lw=0.6, color="#c44e52", label=tag)
            ax.plot(i, h["z_model"], "--", color="#dd8452", lw=1.2, label="device calibration model")
        else:
            ax.errorbar(i, d["z"], yerr=d["z_se"], fmt=".", ms=3, lw=0.6, color="#4c72b0", label="fake:fez rehearsal")
            ax.plot(i, d["z_model"], "--", color="#dd8452", lw=1.2, label="calibration model")
        ax.plot(i, d["z_exact"], "-", color="black", lw=1.2, label="exact MPS")
        ax.set_title(f"{fam}, L = {Lmax}")
        ax.set_xlabel("site i")
        ax.set_ylabel("⟨Z_i⟩")
    axs[0][0].legend(fontsize=7)
    fig.tight_layout()
    p = out / "z_drift.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    files.append(p.name)
    # (2) correlation decay
    cols = ["#8172b3", "#55a868", "#c44e52", "#4c72b0", "#937860"]
    fig, axs = plt.subplots(1, len(fams), figsize=(4.2 * len(fams), 3.4), squeeze=False)
    for ax, fam in zip(axs[0], fams):
        src = harr if HW.label_of("holo", fam, Lmax) in harr else arr
        who = tag if src is harr else "rehearsal"
        for L, col in zip(sorted(cfg["L"]), cols):
            lab = HW.label_of("holo", fam, L)
            if lab not in src:
                continue
            d = src[lab]
            r = np.arange(1, len(d["cbar"]) + 1)
            m = r <= 60
            ax.errorbar(r[m], np.clip(d["cbar"], 1e-4, None)[m], yerr=np.array(d["cbar_se"])[m], fmt=".", ms=3, lw=0.5,
                        color=col, label=f"L={L} {who}")
            if src is arr or L == Lmax:
                ax.plot(r[m], np.clip(d["cbar_model"], 1e-4, None)[m], "--", color=col, lw=0.9,
                        label="device calibration model" if src is harr else None)
        lab = HW.label_of("holo", fam, Lmax)
        d = arr[lab]
        r = np.arange(1, len(d["cbar"]) + 1)
        m = r <= 60
        if src is harr:
            ax.plot(r[m], np.clip(d["cbar"], 1e-4, None)[m], "o", mfc="none", ms=2.5, color="gray", lw=0,
                    label=f"L={Lmax} fake:fez rehearsal")
        for name, cur in ((hw or {}).get("extra_cbar") or {}).get(lab, {}).items():
            c = np.asarray(cur)
            rr = np.arange(1, len(c) + 1)
            mm = rr <= 60
            ax.plot(rr[mm], np.clip(c, 1e-4, None)[mm], "-", lw=1.1, color="#2ca02c" if "coherent" in name else "#7f7f7f",
                    label=name)
        ax.plot(r[m], np.clip(d["cbar_exact"], 1e-4, None)[m], "-", color="black", lw=1.2, label="exact")
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 1.5)
        ax.set_title(f"{fam}: C̄(r)")
        ax.set_xlabel("r")
        ax.legend(fontsize=5.5)
    fig.tight_layout()
    p = out / "correlation_decay.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    files.append(p.name)
    # (3) fidelity proxy per site: holographic vs unitary at equal L
    hu = an["headline"].get("holographic_vs_unitary", {})
    if hu:
        Ls = [L for L in sorted(cfg["unitary_L"] or HW.DEFAULT_UNITARY["xi5_z"]) if HW.label_of("holo", "xi5_z", L) in arr]
        fig, axs = plt.subplots(1, len(Ls), figsize=(4.2 * len(Ls), 3.2), squeeze=False)
        srcs = [s_ for s_ in (arr, harr) if s_]
        fmin = min(min(s_[HW.label_of(k, "xi5_z", L)]["fidelity_proxy"]) for s_ in srcs for L in Ls for k in ("holo", "unit")
                   if HW.label_of(k, "xi5_z", L) in s_)
        for ax, L in zip(axs[0], Ls):
            for kind, col in (("holo", "#4c72b0"), ("unit", "#c44e52")):
                lab = HW.label_of(kind, "xi5_z", L)
                name = "holographic (2 qubits)" if kind == "holo" else f"unitary ({L + 1} qubits)"
                if lab in harr:
                    f = harr[lab]["fidelity_proxy"]
                    ax.plot(np.arange(1, len(f) + 1), f, ".-", ms=2, lw=0.7, color=col, label=f"{name}, {tag.split()[0]}")
                    if lab in arr:
                        f = arr[lab]["fidelity_proxy"]
                        ax.plot(np.arange(1, len(f) + 1), f, "-", lw=0.6, color=col, alpha=0.35, label=f"{name}, fake:fez")
                elif lab in arr:
                    f = arr[lab]["fidelity_proxy"]
                    ax.plot(np.arange(1, len(f) + 1), f, ".-", ms=2, lw=0.6, color=col, label=name)
            ax.set_title(f"xi5_z, L = {L}: 3-site window fidelity")
            ax.set_xlabel("window start i")
            ax.set_ylim(min(0.9, fmin - 0.01), 1.002)
        axs[0][0].legend(fontsize=6.5)
        fig.tight_layout()
        p = out / "holographic_vs_unitary.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        files.append(p.name)
    # (4) decay ratio vs L
    fig, ax = plt.subplots(figsize=(5.6 if hw else 5.2, 4.4 if hw else 3.6))
    hfam = ((hw or {}).get("headline") or {}).get("families", {})
    pal = dict(zip(an["headline"]["families"], ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860", "#da8bc3"]))
    for key, t in an["headline"]["families"].items():
        ok = [i for i, v in enumerate(t["decay_ratio"]) if v is not None]
        if not ok:
            continue
        Ls = [t["L"][i] for i in ok]
        col = pal.get(key)
        if key in hfam:
            ax.errorbar(Ls, [t["decay_ratio"][i] for i in ok], yerr=[t["decay_ratio_se"][i] for i in ok], fmt="o:", ms=3,
                        mfc="none", lw=0.6, color=col, alpha=0.6)
            th = hfam[key]
            okh = [i for i, v in enumerate(th["decay_ratio"]) if v is not None]
            ax.errorbar([th["L"][i] for i in okh], [th["decay_ratio"][i] for i in okh],
                        yerr=[th["decay_ratio_se"][i] for i in okh], fmt="o-", ms=4, lw=0.9, color=col, label=key)
            pm = [(th["L"][i], th["lambda_model_same_r"][i] / th["lambda_exact_same_r"][i]) for i in okh
                  if th["lambda_model_same_r"][i] and th["lambda_exact_same_r"][i]]
        else:
            ax.errorbar(Ls, [t["decay_ratio"][i] for i in ok], yerr=[t["decay_ratio_se"][i] for i in ok], fmt="o-", ms=4,
                        lw=0.8, color=col, label=key)
            pm = [(t["L"][i], t["lambda_model_same_r"][i] / t["lambda_exact_same_r"][i]) for i in ok
                  if t["lambda_model_same_r"][i] and t["lambda_exact_same_r"][i]]
        if pm:
            ax.plot([x for x, _ in pm], [y for _, y in pm], "x", color=col, ms=5)
    ax.axhline(1.0, color="black", lw=0.6)
    ax.set_xscale("log")
    ax.set_xticks(sorted(cfg["L"]))
    ax.set_xticklabels([str(v) for v in sorted(cfg["L"])])
    ax.minorticks_off()
    ax.set_xlabel("L")
    if hw:
        ax.set_ylabel("λ_device / λ_exact")
        ax.set_title(f"filled: {tag.split()[0]}; open: fake:fez; ×: device calibration model", fontsize=8)
        ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    else:
        ax.set_ylabel("λ_device / λ_exact (× = calibration model)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    p = out / "decay_ratio_vs_L.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    files.append(p.name)
    # (5) chi = 4 TFIM state vs exact diagonalisation
    c4 = res["chi4"]
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    r = np.arange(1, len(c4["bulk_zz_r1_to_9"]) + 1)
    ax.semilogy(r, c4["bulk_zz_r1_to_9"], "o-", label="χ = 4 sequential MPS (bulk)")
    ax.semilogy(np.arange(1, len(c4["ed"]["zz_center"]) + 1), c4["ed"]["zz_center"], "s--", label=f"TFIM ED, L = {c4['ed']['L']} (centre)")
    ax.set_xlabel("r")
    ax.set_ylabel("⟨Z_0 Z_r⟩")
    ax.set_title(f"g = {c4['g']}: e_MPS − e0 = {c4['holo_energy_density'] - c4['e0_exact']:.1e}")
    ax.legend(fontsize=7)
    fig.tight_layout()
    p = out / "tfim_chi4.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    files.append(p.name)
    return files


def tables(res, out: Path):
    files = []
    dr = res["rehearsal"]["dry_run"]
    with open(out / "dry_run.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dr[0].keys()))
        w.writeheader()
        w.writerows(dr)
    files.append("dry_run.csv")
    an = res["rehearsal"].get("analysis")
    if an:
        with open(out / "families.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["family", "L", "decay_ratio", "decay_ratio_se", "lambda_device", "lambda_exact_same_r",
                        "lambda_model_same_r", "xi_device", "tvd3", "tvd3_model", "tvd3_model_sampled", "tvd3_ideal_sampler",
                        "tvd3_product_marginals", "fid3", "fid3_model", "late_abs_bias", "late_slope_z"])
            for key, t in an["headline"]["families"].items():
                for i, L in enumerate(t["L"]):
                    w.writerow([key, L] + [t[k][i] for k in ("decay_ratio", "decay_ratio_se", "lambda_device",
                                                             "lambda_exact_same_r", "lambda_model_same_r", "xi_device",
                                                             "tvd3_mean", "tvd3_model", "tvd3_model_sampled", "tvd3_ideal_sampler",
                                                             "tvd3_product_marginals", "fid3_mean", "fid3_model",
                                                             "late_bias", "late_slope_z")])
        files.append("families.csv")
    with open(out / "exact_referee.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "chi", "n_2q_per_site", "xi_transfer", "xi_closed_form", "lambda_fit_bulk_r5_25",
                    "z_bulk", "zz_bulk_r1", "zz_bulk_r5", "brute_force_tvd"])
        for fam, r in res["exact"]["families"].items():
            w.writerow([fam, r["chi"], r["n_2q_per_site"], r["xi_transfer"], r.get("xi_closed_form"),
                        r.get("lambda_fit_bulk_r5_25"), r["z_bulk"], r["zz_bulk_r1_to_10"][0], r["zz_bulk_r1_to_10"][4],
                        r["brute_force_tvd"]])
    files.append("exact_referee.csv")
    return files


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else (str(v))
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def main(argv=None):
    a = parse(argv)
    cfg = config(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    g = T.G_DEFAULT
    import qcore
    res = {"chi4": chi4_reference(cfg, g, a.reoptimise)}
    print(f"[run] χ = 4 TFIM state: e = {res['chi4']['holo_energy_density']:.6f} vs exact {res['chi4']['e0_exact']:.6f} "
          f"(rel {res['chi4']['rel_error']:.1e}); ED L = {res['chi4']['ed']['L']} χ=4 max discarded "
          f"{res['chi4']['ed']['chi4_truncation']['max_discarded']:.1e}")
    res["exact"] = exact_referees(cfg, g)
    print(f"[run] exact referees: " + ", ".join(f"{k} ξ={v['xi_transfer']:.2f}" for k, v in res["exact"]["families"].items()))
    res["aer_noiseless"] = aer_noiseless_check(cfg, g, a.seed)
    print("[run] noiseless Aer vs exact (TVD; ideal sampler at same shots): " +
          ", ".join(f"{k} {v['tvd_aer_vs_exact']:.3f}/{v['tvd_ideal_sampler_vs_exact']:.3f}" for k, v in res["aer_noiseless"].items()))
    reh, items, ns = rehearse(cfg, a)
    res["rehearsal"] = reh
    res["figures"] = figures(res, out, cfg, hw=hw_overlay(out) if cfg["mode"] == "default" else None)
    res["tables"] = tables(res, out)
    wall = time.perf_counter() - t0
    payload = {"seed": a.seed, "backend": a.backend, "qcore_version": getattr(qcore, "__version__", "0.1.0"),
               "timestamp": datetime.now(timezone.utc).isoformat(), "config": {**cfg, "wall_s": wall},
               "metrics": _clean(res)}
    (out / "results.json").write_text(json.dumps(payload, indent=1, default=str))
    print(f"[run] {cfg['mode']} done in {wall:.0f} s → {out / 'results.json'}")
    return payload


if __name__ == "__main__":
    main()
