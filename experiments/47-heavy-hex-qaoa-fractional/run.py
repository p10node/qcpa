"""Experiment 47 — laptop side: QAOA on the native heavy-hex graph, fractional RZZ vs CZ-decomposed.

Builds exactly the circuits scripts/hardware_run_ibm.py submits (heavyhex_qaoa.hw.make_plan on the same fake device:
--quick = n ∈ {20, 50}, p = 1; default = the hardware script's --full plan, which contains its default 15-circuit job)
and computes every number the device has to match:

1. exact QAOA energies at any n by light cones (p ≤ 3), the ILP ground energy (HiGHS; brute force at n = 20), the
   approximation ratio, light-cone-optimal angles and experiment 01's transferred angles;
2. classical baselines at the 4 000-shot budget: uniform sampler, 1+2-flip local search from 4 000 uniform starts,
   simulated annealing with 4 000 sweeps in total (100 reads × 40 sweeps);
3. the ideal (noiseless) sample statistics of every circuit: P(ground) and best-of-4 000 (statevector at n ≤ 22,
   noiseless MPS above);
4. both compilations transpiled for the fake device with the pinned layout: 2q count, 2q depth, duration;
5. the noise-model prediction of every circuit in both compilations by light-cone density matrices (exact for the
   model at any n; fake:fez snapshot noise model with its uncalibrated RZZ couplers given CZ errors);
6. the sampled rehearsal (noisy Aer): statevector at n = 20 (p ≤ 2), matrix_product_state at n = 50 / 100 (p = 1),
   which also cross-checks 5.

    uv run python run.py --quick          # < 2 min on an idle laptop
    uv run python run.py                  # full plan, see README §4 for the wall-clock
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from heavyhex_qaoa import classical as C          # noqa: E402
from heavyhex_qaoa import graphs as Gm             # noqa: E402
from heavyhex_qaoa import hw                       # noqa: E402
from heavyhex_qaoa import lightcone as L           # noqa: E402

SHOTS = 4000


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- ideal samples
def ideal_sample(sel, J, gam, bet, shots, seed, eg):
    """Noiseless samples of the QAOA circuit: exact distribution (statevector) at n ≤ 22, noiseless MPS above."""
    if sel.n <= 22:
        psi = L.statevector(sel.n, sel.edges, J, gam, bet)
        pr = np.abs(psi) ** 2
        D = L.diag_energies(sel.n, sel.edges, J)
        p_ground_exact = float(pr[D <= eg + 1e-9].sum())
        idx = np.random.default_rng(seed).choice(len(pr), size=shots, p=pr / pr.sum())
        bits = ((idx[:, None] >> (sel.n - 1 - np.arange(sel.n))) & 1).astype(np.uint8)
        method = "statevector"
    else:
        import networkx as nx
        from qiskit_aer import AerSimulator
        from heavyhex_qaoa.circuits import qaoa_qiskit
        # MPS site order = reverse Cuthill–McKee of the graph (≤ 9 edges cross any cut here; BFS order: up to 18)
        order = list(nx.utils.reverse_cuthill_mckee_ordering(sel.graph()))
        pos = {q: i for i, q in enumerate(order)}
        edges_m = [(pos[a], pos[b]) for a, b in sel.edges]
        qc = qaoa_qiskit(sel.n, edges_m, J, gam, bet)
        sim = AerSimulator(method="matrix_product_state", max_parallel_threads=4,
                           seed_simulator=int(np.random.default_rng(seed).integers(2 ** 31)))
        cnt = sim.run(qc, shots=shots).result().get_counts()
        cnt = {k.replace(" ", "")[::-1]: v for k, v in cnt.items()}
        b, w = C.counts_to_arrays(cnt)
        bits = np.repeat(b, w, axis=0)[:, [pos[q] for q in range(sel.n)]]
        p_ground_exact = None
        method = "mps (noiseless, RCM order)"
    E = C.energies(bits, sel.edges, J)
    st = C.sample_stats(E, None, eg)
    st.update(method=method, p_ground_exact=p_ground_exact)
    return st


# ----------------------------------------------------------------------------- figures
def device_overlay(out: Path) -> dict | None:
    """ibm_fez device points for the figures: <out>/hardware/ibm_fez_offline_analysis.json, written by
    scripts/analyse_hardware_offline.py from the two finished hardware records. None if absent (e.g. a fresh --out)."""
    p = out / "hardware" / "ibm_fez_offline_analysis.json"
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except (OSError, ValueError):
        return None


def figures(out: Path, M: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    circ = M["circuits"]
    dev = device_overlay(out)
    DP = dev["per_circuit"] if dev else {}
    # 1. retention vs cone 2q count
    nrows = len(M["fractional_vs_cz_prediction"]["rows"])
    fig, ax = plt.subplots(1, 2, figsize=(12, max(4.2, 0.17 * nrows + 1.2)))
    for comp, mk, colr in (("cz", "o", "tab:blue"), ("frac", "s", "tab:orange")):
        xs, ys, rx, ry, re_ = [], [], [], [], []
        for base, c in circ.items():
            pr = c.get(comp, {}).get("prediction")
            if pr and "retention" in pr:
                xs.append(pr["cone_2q_mean"])
                ys.append(pr["retention"])
            rh = c.get(comp, {}).get("rehearsal")
            if rh and pr:
                rx.append(pr["cone_2q_mean"])
                ry.append(rh["retention"])
                re_.append(rh["retention_se"])
        ax[0].scatter(xs, ys, marker=mk, color=colr, label=f"{comp}: noise model (exact p = 1; λ-extrapolated p ≥ 2)")
        if rx:
            ax[0].errorbar(rx, ry, yerr=re_, fmt=mk, mfc="none", color="k", ms=8, label=f"{comp}: sampled rehearsal")
    for comp, mk, colr in (("cz", "o", "navy"), ("frac", "s", "darkred")):
        if not DP:
            break
        vs = list(DP.values())
        xs = [v[comp]["cone_2q"] for v in vs]
        ax[0].errorbar(xs, [v[comp]["R"] for v in vs], yerr=[1.96 * v[comp]["R_se"] for v in vs], fmt=mk, color=colr,
                       ms=5, capsize=2, lw=0.8, label=f"{comp}: ibm_fez device (95 % CI)")
        ax[0].scatter(xs, [v[comp]["R_pred"] for v in vs], marker="x", color=colr, s=24,
                      label=f"{comp}: ibm_fez calibration model")
    ax[0].set_xlabel("ISA two-qubit gates in an edge's light cone (|J⟨ZZ⟩|-weighted mean)")
    ax[0].set_ylabel("⟨H⟩_noisy / ⟨H⟩_exact")
    ax[0].set_title("Energy retention: fake:fez model" + (" and ibm_fez device" if DP else ""))
    ax[0].legend(fontsize=7)
    rows = M["fractional_vs_cz_prediction"]["rows"]
    lab = [r["base"].replace("pmJ", "±J").replace("_opt", "") for r in rows]
    ax[1].barh(range(len(rows)), [np.nan if r["pred_eta"] is None else r["pred_eta"] for r in rows], color="tab:green",
               label="η, fake:fez noise model (raw)")
    ax[1].scatter([np.nan if r.get("pred_eta_readout_corrected") is None else r["pred_eta_readout_corrected"] for r in rows],
                  range(len(rows)), color="k", s=12, zorder=3, label="η, fake:fez model, readout error divided out")
    if DP:
        XMAX = 2.0
        pts = [(i, DP[r["base"]]) for i, r in enumerate(rows) if r["base"] in DP]
        x = np.array([min(v["eta"], XMAX - 0.04) for _, v in pts])
        lo = np.array([max(0.0, v["eta"] - v["eta_ci95_boot"][0]) if v["eta"] < XMAX else 0.0 for _, v in pts])
        hi = np.array([v["eta_ci95_boot"][1] - v["eta"] if v["eta"] < XMAX else 0.0 for _, v in pts])
        ax[1].errorbar(x, [i for i, _ in pts], xerr=[lo, hi], fmt="o", color="crimson", ms=4, capsize=2, lw=0.9, zorder=4,
                       label="η, ibm_fez device (95 % shot-bootstrap CI)")
        for (i, v), xx in zip(pts, x):
            if v["eta"] >= XMAX:
                ax[1].annotate(f"{v['eta']:.1f} →", (xx, i), xytext=(-30, -3), textcoords="offset points", fontsize=6,
                               color="crimson")
        po = dev["pooled"]["opt_all6"]
        ax[1].axvspan(*po["eta_ratio_of_sums_ci95_circuit_and_shot"], color="crimson", alpha=0.12,
                      label=f"device, 6 optimal-angle circuits pooled: {po['eta_ratio_of_sums']:.2f} (95 % CI)")
        ax[1].set_xlim(0, XMAX)
    ax[1].legend(fontsize=7, loc="lower right")
    ax[1].axvline(0.5, color="k", ls="--", lw=0.8)
    ax[1].set_yticks(range(len(rows)))
    ax[1].set_yticklabels(lab, fontsize=6)
    ax[1].set_xlabel("η = ΔE_frac / ΔE_cz (0.5 = error halved)")
    ax[1].set_title("Energy-error ratio per circuit: fake:fez model" + (", ibm_fez device" if DP else ""))
    fig.tight_layout()
    fig.savefig(out / "retention_fractional_vs_cz.png", dpi=130)
    plt.close(fig)
    # 2. ratio vs n
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    A = M["angles"]
    for fam in sorted({v["family"] for v in A.values()}):
        for p in (1, 2, 3):
            pts = sorted((v["n"], v["ratio"]) for v in A.values() if v["family"] == fam and v["p"] == p and v["seed"] == 0)
            if pts:
                ax.plot(*zip(*pts), marker="o", label=f"{fam} QAOA p={p} exact (opt angles)")
        pts = sorted((v["n"], v["x01_ratio"]) for v in A.values() if v["family"] == fam and v["p"] == 1 and v["seed"] == 0)
        if pts:
            ax.plot(*zip(*pts), ls=":", marker="x", label=f"{fam} p=1, experiment-01 angles")
    for base, c in circ.items():
        for comp, mk in (("cz", "v"), ("frac", "^")):
            pr = c.get(comp, {}).get("prediction")
            if pr and c["kind"] == "opt" and c["seed"] == 0:
                ax.scatter(c["n"], pr["energy"] / c["ground"], marker=mk, color="gray", s=18)
    cl = M["classical"]
    for key, fld, ls_, nm in (("uniform", "ratio_mean", "--", "±J: uniform 4000, mean"),
                              ("uniform", "ratio_best", "-.", "±J: uniform 4000, best"),
                              ("sa", "ratio_best", "-", "±J: SA 100×40 sweeps, best of 100 reads")):
        pts = sorted((v["n"], v[key][fld]) for k, v in cl.items() if v["family"] == "pmJ" and v["seed"] == 0)
        ax.plot(*zip(*pts), color="k", ls=ls_, lw=0.8, label=nm)
    ax.scatter([], [], marker="v", color="gray", label="noise model, CZ")
    ax.scatter([], [], marker="^", color="gray", label="noise model, fractional")
    for p, colr in ((1, "darkcyan"), (2, "olivedrab")):
        vs = sorted((v for v in DP.values() if v["kind"] == "opt" and v["p"] == p), key=lambda v: v["n"])
        if not vs:
            continue
        ax.plot([v["n"] for v in vs], [v["ratio_exact"] for v in vs], color=colr, ls=":", lw=1, marker="o", mfc="none",
                label=f"ibm_fez instance, p={p}: exact")
        for comp, mk, dx in (("cz", "v", -2), ("frac", "^", 2)):
            ax.errorbar([v["n"] + dx for v in vs], [v[comp]["r"] for v in vs],
                        yerr=[1.96 * v[comp]["E_se"] / abs(v["ground"]) for v in vs], fmt=mk, color=colr, ms=6, capsize=2,
                        label=f"ibm_fez device, p={p}, {comp}: mean (95 % CI)")
        ax.scatter([v["n"] for v in vs], [max(v["frac"]["r_best"], v["cz"]["r_best"]) for v in vs], marker="*", s=60,
                   color=colr, label=f"ibm_fez device, p={p}: best of 4000 shots")
    ax.set_xlabel("n (qubits)")
    ax.set_ylabel("⟨H⟩ / E_ground")
    ax.set_title("QAOA vs classical on the heavy-hex sub-graph of fake:fez" + (" (and ibm_fez)" if DP else ""))
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(out / "ratio_vs_n.png", dpi=130)
    plt.close(fig)
    # 3. grid landscape
    g = [c for c in circ.values() if c["family"] == "pmJ" and c["seed"] == 0 and c["p"] == 1 and
         c["n"] == M["config"]["grid_n_actual"] and (c["kind"].startswith("g") or c["kind"] == "opt")]
    if len(g) == 9:
        gn = M["config"]["grid_n_actual"]
        dg = [dict(v, kind=v["kind"]) for v in DP.values() if v["n"] == gn and v["p"] == 1 and
              (v["kind"].startswith("g") or v["kind"] == "opt")]
        panels = [[("fake:fez: exact ⟨H⟩", g, lambda c: c["exact_energy"], None),
                   ("fake:fez: noise model, CZ", g, lambda c: c["cz"]["prediction"]["energy"], None),
                   ("fake:fez: noise model, fractional", g, lambda c: c["frac"]["prediction"]["energy"], None)]]
        if len(dg) == 9:
            panels.append([("ibm_fez: exact ⟨H⟩ (own instance)", dg, lambda c: c["exact"], None),
                           ("ibm_fez device, CZ: ⟨H⟩, retention", dg, lambda c: c["cz"]["E"], lambda c: c["cz"]["R"]),
                           ("ibm_fez device, fractional: ⟨H⟩, retention", dg, lambda c: c["frac"]["E"],
                            lambda c: c["frac"]["R"])])
        fig, axs = plt.subplots(len(panels), 3, figsize=(12, 3.6 * len(panels)), squeeze=False)
        for r_, row in enumerate(panels):
            for k, (ttl, cs, f, fr) in enumerate(row):
                ax = axs[r_, k]
                Z, Rz = np.zeros((3, 3)), np.full((3, 3), np.nan)
                for c in cs:
                    kd = c["kind"]
                    i, j = (1, 1) if kd == "opt" else (hw.GRID.index(int(kd[1:3]) / 10), hw.GRID.index(int(kd[4:6]) / 10))
                    Z[i, j] = f(c)
                    if fr:
                        Rz[i, j] = fr(c)
                im = ax.imshow(Z, origin="lower", cmap="viridis")
                ax.set_xticks(range(3))
                ax.set_xticklabels([f"{x}β*" for x in hw.GRID])
                ax.set_yticks(range(3))
                ax.set_yticklabels([f"{x}γ*" for x in hw.GRID])
                for i in range(3):
                    for j in range(3):
                        t = f"{Z[i, j]:.1f}" if np.isnan(Rz[i, j]) else f"{Z[i, j]:.1f}\nR {Rz[i, j]:.3f}"
                        light = (Z[i, j] - Z.min()) / (np.ptp(Z) or 1.0) > 0.6
                        ax.text(j, i, t, ha="center", va="center", color="k" if light else "w", fontsize=8)
                ax.set_title(ttl, fontsize=9)
                fig.colorbar(im, ax=ax, fraction=0.046)
        fig.suptitle(f"n = {gn}, p = 1 angle grid around the optimum (±J instance)"
                     + ("; bottom: ibm_fez, 4 000 shots per point (retention SE 0.004–0.010)" if len(panels) > 1 else ""))
        fig.tight_layout()
        fig.savefig(out / "grid_landscape.png", dpi=130)
        plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backend", default="fake:fez", help="fake device whose graph / calibration is used")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--rehearsal-shots", type=int, default=None, help="noisy rehearsal shots at n = 20, p ≤ 2 "
                    "(default 4000; quick 1000)")
    ap.add_argument("--mps-shots", type=int, default=None, help="noisy rehearsal shots at n = 50 / 100, p = 1 "
                    "(default 1000 at n = 50 and 200 at n = 100; quick 200 at n = 50; 0 = skip)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-rehearsal", action="store_true")
    ap.add_argument("--replot", action="store_true", help="redraw the figures from <out>/results.json and exit")
    ap.add_argument("--smoke", action="store_true", help="test-suite smoke run: n = 20, p = 1, 200 rehearsal shots")
    args = ap.parse_args()
    t_start = time.perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.replot:
        R = json.loads((out / "results.json").read_text())
        figures(out, {**R["metrics"], "config": R["config"]})
        return
    from qcore.hwjob import get_backend, transpile_items, item_counts_from_pub, estimate_qpu_seconds
    from heavyhex_qaoa.noise import MethodSampler, noise_model
    import qcore

    cfg = hw.Config.quick() if args.quick else hw.Config.full()
    if args.smoke:
        cfg = hw.Config(sizes=[20], ps=[1], instances=[("pmJ", 0)], grid_n=None, transfer=[(20, 1)])
        args.quick, args.rehearsal_shots, args.mps_shots = True, args.rehearsal_shots or 200, 0
    rh_shots = args.rehearsal_shots or (1000 if args.quick else SHOTS)
    mps_shots = args.mps_shots if args.mps_shots is not None else (200 if args.quick else 1000)
    T = {}

    # ---- plan (same function, same backend as the hardware script)
    t0 = time.perf_counter()
    be_cz = get_backend(args.backend)
    be_fr = get_backend(args.backend, fractional=True)
    plan = hw.make_plan(be_cz, cfg, log=log)
    T["plan_s"] = time.perf_counter() - t0
    # the fractional script builds its own plan from the patched backend: its selections and instances must be the
    # same (checked on a p = 1 plan, which shares the selection and instance code paths and is cheap)
    import dataclasses
    cfg1 = dataclasses.replace(cfg, ps=[1], p3_sizes=[], grid_n=None, transfer=[])
    plan_fr = hw.make_plan(be_fr, cfg1, log=None)
    same = (all(plan.selections[k].phys == plan_fr.selections[k].phys and plan.selections[k].edges == plan_fr.selections[k].edges
                for k in plan_fr.selections)
            and all(np.array_equal(plan.instances[k]["J"], plan_fr.instances[k]["J"]) for k in plan_fr.instances))
    log(f"[run] plan identical for both compilations: {same}")

    # ---- instances, classical baselines
    t0 = time.perf_counter()
    inst_out, classical = {}, {}
    for (fam, seed, nreq), inst in plan.instances.items():
        sel = plan.selections[nreq]
        J = inst["J"]
        eg = inst["ground"]
        key = f"{fam}{seed}_n{sel.n:03d}"
        unsat = (inst["sum_absJ"] + eg) / 2
        inst_out[key] = {"family": fam, "seed": seed, "n": sel.n, "n_edges": len(sel.edges), "ground": eg,
                         "ground_method": inst["ground_method"], "ground_time_s": inst["ground_time_s"],
                         "ground_optimal": inst["ground_optimal"], "bruteforce": inst.get("bruteforce"),
                         "bruteforce_time_s": inst.get("bruteforce_time_s"), "degeneracy": inst.get("degeneracy"),
                         "sum_absJ": inst["sum_absJ"], "unsatisfied_weight_at_ground": unsat,
                         "ratio_of_bipartite_bound": eg / -inst["sum_absJ"]}
        rng_seed = [args.seed, sel.n, seed, 7]
        ub = C.uniform_bits(sel.n, SHOTS, rng_seed)
        su = C.sample_stats(C.energies(ub, sel.edges, J), None, eg)
        ls = C.local_search(ub, sel.edges, J)
        sl = C.sample_stats(ls["energies"], None, eg)
        sa = C.simulated_annealing(sel.n, sel.edges, J, reads=100, sweeps=40, seed=args.seed)
        ss = C.sample_stats(sa["energies"], None, eg)
        classical[key] = {"family": fam, "seed": seed, "n": sel.n,
                          "uniform": {**su, "budget": f"{SHOTS} uniform bitstrings"},
                          "local_search": {**sl, "time_s": ls["time_s"], "moves_per_start": ls["moves"] / SHOTS,
                                           "budget": f"1+2-flip steepest descent from the same {SHOTS} uniform bitstrings"},
                          "sa": {**ss, "time_s": sa["time_s"], "budget": "100 reads × 40 sweeps = 4 000 sweeps "
                                 "(one sweep = n spin proposals per shot-equivalent)"},
                          "ilp": {"energy": eg, "time_s": inst["ground_time_s"]}}
        log(f"[classical] {key}: E_g {eg:.3f} (ILP {inst['ground_time_s'] * 1e3:.0f} ms) | uniform best {su['best']:.2f} "
            f"P(gs) {su['p_ground']:.4f} | LS best {sl['best']:.2f} P(gs) {sl['p_ground']:.3f} ({ls['time_s'] * 1e3:.0f} ms)"
            f" | SA best {ss['best']:.2f} P(gs) {ss['p_ground']:.2f} ({sa['time_s'] * 1e3:.0f} ms)")
    T["classical_s"] = time.perf_counter() - t0

    # ---- angles table (exact light-cone energies) + experiment 01 transfer at every (instance, n, p)
    angles = {}
    for (fam, seed, nreq, p), a in plan.angles.items():
        sel = plan.selections[nreq]
        inst = plan.instances[(fam, seed, nreq)]
        gx, bx = plan.exp01["angles"][p]
        ex = L.energy(sel.n, sel.edges, inst["J"], gx, bx)
        angles[f"{fam}{seed}_n{sel.n:03d}_p{p}"] = {
            "family": fam, "seed": seed, "n": sel.n, "p": p, "gammas": a["gammas"], "betas": a["betas"],
            "energy": a["energy"], "ratio": a["ratio"], "time_s": a["time_s"], "nfev": a["nfev"],
            "max_cone_qubits": a.get("max_cone_qubits"), "distinct_cones": a.get("distinct_cones"),
            "x01_energy": ex, "x01_ratio": ex / inst["ground"], "x01_gap": (a["energy"] - ex) / inst["ground"]}

    # ---- circuits: ideal samples
    t0 = time.perf_counter()
    circuits = {}
    for s in plan.specs:
        sel = plan.selections[s.n_req]
        inst = plan.instances[(s.family, s.seed, s.n_req)]
        tt = time.perf_counter()
        if sel.n <= 22 or s.p == 1:
            st = ideal_sample(sel, inst["J"], s.gammas, s.betas, SHOTS, [args.seed, sel.n, s.p, 11], inst["ground"])
        else:       # noiseless MPS of a p ≥ 2 circuit at n ≥ 50 costs minutes to hours (bond dimension ~2^(p·cut))
            st = {"mean": None, "se": None, "best": None, "ratio_best": None, "p_ground": None, "p_ground_ci95": None,
                  "p_ground_exact": None, "method": "skipped (noiseless MPS at p ≥ 2, n ≥ 50 too slow; energy is exact)"}
        z = (st["mean"] - s.exact["energy"]) / st["se"] if st["mean"] is not None and st["se"] else float("nan")
        log(f"  ideal {s.base:28s} {st['method']:16.16s} {time.perf_counter() - tt:6.1f} s; sampled mean vs exact z = {z:+.2f}")
        circuits[s.base] = {"family": s.family, "seed": s.seed, "n": sel.n, "p": s.p, "kind": s.kind,
                            "gammas": s.gammas, "betas": s.betas, "exact_energy": s.exact["energy"],
                            "ground": s.exact["ground"], "ratio_exact": s.exact["ratio"],
                            "ideal_sample": {k: st[k] for k in ("mean", "se", "best", "ratio_best", "p_ground",
                                                                "p_ground_ci95", "p_ground_exact", "method")}}
    T["ideal_samples_s"] = time.perf_counter() - t0
    log(f"[ideal] {len(circuits)} circuits sampled noiselessly in {T['ideal_samples_s']:.1f} s")

    # ---- both compilations: transpile (pinned), predict by light cones, rehearse by sampling
    est, lam_fit, transfer_check = {}, {}, {}
    for comp, be in (("cz", be_cz), ("frac", be_fr)):
        t0 = time.perf_counter()
        items = hw.items_for(plan, fractional=(comp == "frac"))
        hw.pin_layouts({it.label: it.meta["pinned_layout"] for it in items})
        transpile_items(items, be, 3, args.seed)
        bad = hw.check_pins(items)
        if bad:
            raise SystemExit(f"layout pin violated for {bad}")
        est[comp] = estimate_qpu_seconds(items, SHOTS)
        T[f"transpile_{comp}_s"] = time.perf_counter() - t0
        cal = Gm.calibration(be)
        nm = noise_model(be, cal)
        t0 = time.perf_counter()
        lam_fit[comp] = hw.predict_items(items, nm, threads=args.threads, log=log, cal_shots=rh_shots, seed=args.seed)
        # transfer check of the per-gate model across n (what the p ≥ 2 extrapolation relies on): λ fitted on the
        # n = 20, p = 1 circuit alone, applied to every other exact p = 1 circuit
        ref = next((it for it in items if it.meta["n"] <= 26 and it.meta["p"] == 1 and it.meta["kind"] == "opt"
                    and str(it._pred.get("method", "")).startswith("exact")), None)
        if ref is not None:
            f20 = hw.fit_lambda([(ref._pred, ref.exact)])
            chk = {}
            for it in items:
                if it is ref or it.meta["p"] != 1 or not str(it._pred.get("method", "")).startswith("exact"):
                    continue
                ex = hw.predict_item(it, nm, max_dm=0, lam=f20["lambda"], lam_source=ref.label)
                chk[it.meta["base"]] = {"n": it.meta["n"], "R_exact": it._pred["retention"], "R_extrapolated": ex["retention"]}
            dmax = max((abs(v["R_exact"] - v["R_extrapolated"]) for v in chk.values()), default=None)
            transfer_check[comp] = {"lambda_n20": f20["lambda"], "reference": ref.label, "max_abs_dR": dmax,
                                    "per_circuit": chk}
            log(f"[{comp}] λ-model transfer check (fit on {ref.label}, applied to {len(chk)} exact p = 1 circuits): "
                f"max |ΔR| = {dmax:.4f}")
        for it in items:
            pr = it._pred
            c = circuits[it.meta["base"]]
            c[comp] = {"label": it.label, "isa": hw.isa_summary(it),
                       "prediction": {k: v for k, v in pr.items() if k not in ("zz", "cone_2q", "readout_factor")}}
            if "readout_factor" in pr:
                c[comp]["prediction"]["readout_factor_mean"] = float(np.mean(pr["readout_factor"]))
                c[comp]["prediction"]["energy_readout_corrected"] = float(np.dot(
                    np.asarray(it.meta["J"]), np.asarray(pr["zz"]) / np.asarray(pr["readout_factor"])))
        T[f"predict_{comp}_s"] = time.perf_counter() - t0
        log(f"[{comp}] transpiled + light-cone noise-model predictions for {len(items)} circuits "
            f"({T[f'transpile_{comp}_s']:.1f} s + {T[f'predict_{comp}_s']:.1f} s); estimate {est[comp]:.1f} QPU s")
        if args.no_rehearsal:
            continue
        t0 = time.perf_counter()
        for it in items:
            n, p = it.meta["n"], it.meta["p"]
            if it.meta["kind"] != "opt" or it.meta["family"] != "pmJ" or it.meta["seed"] != 0:
                continue
            if n <= 26 and p <= 2:
                shots = rh_shots
            elif p == 1 and it.meta["n_req"] in (50, 100) and mps_shots > 0:
                shots = mps_shots if it.meta["n_req"] == 50 else max(100, mps_shots // 5)   # n = 100: ≈ 1–2 s per shot
            else:
                continue
            smp = MethodSampler(nm, shots, seed=args.seed, max_sv=0, threads=args.threads, log=None)
            tt = time.perf_counter()
            try:
                if getattr(it, "_cal_counts", None) is not None and sum(it._cal_counts.values()) == shots:
                    it.counts, it.shots = it._cal_counts, shots      # already sampled to calibrate λ_p
                    smp.methods.append("matrix_product_state")
                else:
                    res = smp.run([it.isa]).result()
                    item_counts_from_pub(it, res[0])
                an = hw.analyse_counts(it, shots_seed=args.seed)
            except Exception as e:                 # document what fails
                circuits[it.meta["base"]][comp]["rehearsal"] = {"failed": repr(e)[:300], "method": smp.methods[-1:]}
                log(f"  rehearsal {it.label} FAILED: {e!r}"[:200])
                continue
            pr = it._pred
            rc = hw.retention_corrected(an, pr, it.meta["J"])
            rh = {k: v for k, v in an.items() if k != "zz"}
            is_cal = str(pr.get("method", "")).startswith("sampled")
            rh.update(method=smp.methods[-1], wall_s=time.perf_counter() - tt,
                      z_vs_prediction=None if is_cal else (an["energy"] - pr["energy"]) / math.hypot(an["energy_se"], pr["energy_se"]),
                      prediction_is_this_sample=is_cal, readout_corrected=rc)
            circuits[it.meta["base"]][comp]["rehearsal"] = rh
            zs = "λ_p calibration sample" if is_cal else f"z {rh['z_vs_prediction']:+.2f}"
            log(f"  rehearsal {it.label:28s} {smp.methods[-1]:20s} {shots:5d} shots: E {an['energy']:8.3f} ± "
                f"{an['energy_se']:.3f} (model {pr['energy']:8.3f}, exact {it.exact['energy']:8.3f}; {zs})"
                f" P(gs) {an['p_ground']:.4f}, best/E_g {an['ratio_best']:.3f}, {rh['wall_s']:.0f} s")
        T[f"rehearsal_{comp}_s"] = time.perf_counter() - t0

    # ---- fractional vs CZ (noise model, and rehearsal where both ran)
    rows = []
    for base, c in circuits.items():
        if "cz" not in c or "frac" not in c:
            continue
        Ex = c["exact_energy"]
        pa, pb = Ex - c["cz"]["prediction"]["energy"], Ex - c["frac"]["prediction"]["energy"]
        qa = Ex - c["cz"]["prediction"]["energy_readout_corrected"]
        qb = Ex - c["frac"]["prediction"]["energy_readout_corrected"]
        r = {"base": base, "n": c["n"], "p": c["p"], "kind": c["kind"], "family": c["family"], "exact": Ex,
             "pred_dE_cz": pa, "pred_dE_frac": pb, "pred_eta": pb / pa if abs(pa) > 1e-12 else None,
             "pred_eta_readout_corrected": qb / qa if abs(qa) > 1e-12 else None,
             "pred_method": c["cz"]["prediction"].get("method", "")[:9],
             "pred_retention_cz": c["cz"]["prediction"]["retention"], "pred_retention_frac": c["frac"]["prediction"]["retention"],
             "n_2q_cz": c["cz"]["isa"]["n_2q"], "n_2q_frac": c["frac"]["isa"]["n_2q"],
             "depth_2q_cz": c["cz"]["isa"]["depth_2q"], "depth_2q_frac": c["frac"]["isa"]["depth_2q"],
             "n_1q_cz": c["cz"]["isa"]["n_1q"], "n_1q_frac": c["frac"]["isa"]["n_1q"],
             "duration_us_cz": c["cz"]["isa"]["duration_us"], "duration_us_frac": c["frac"]["isa"]["duration_us"],
             "cone_2q_cz": c["cz"]["prediction"]["cone_2q_mean"], "cone_2q_frac": c["frac"]["prediction"]["cone_2q_mean"]}
        ra, rb = c["cz"].get("rehearsal"), c["frac"].get("rehearsal")
        if ra and rb and "energy" in ra and "energy" in rb:
            da, db = Ex - ra["energy"], Ex - rb["energy"]
            r.update(rehearsal_dE_cz=da, rehearsal_dE_frac=db, rehearsal_eta=db / da if abs(da) > 1e-12 else None,
                     rehearsal_eta_se=abs(db / da) * math.hypot(ra["energy_se"] / da, rb["energy_se"] / db)
                     if abs(da) > 1e-12 and abs(db) > 1e-12 else None)
        rows.append(r)
    etas = [r["pred_eta"] for r in rows if r["pred_eta"] is not None]
    etas_rc = [r["pred_eta_readout_corrected"] for r in rows if r["pred_eta_readout_corrected"] is not None]
    by_p = {}
    for p_ in sorted({r["p"] for r in rows}):
        e1 = [r["pred_eta"] for r in rows if r["p"] == p_ and r["pred_eta"] is not None]
        e2 = [r["pred_eta_readout_corrected"] for r in rows if r["p"] == p_ and r["pred_eta_readout_corrected"] is not None]
        by_p[str(p_)] = {"eta_median": float(np.median(e1)), "eta_readout_corrected_median": float(np.median(e2)),
                         "n": len(e1)}
    fvc = {"rows": rows, "pred_eta_median": float(np.median(etas)) if etas else None,
           "pred_eta_range": [float(min(etas)), float(max(etas))] if etas else None,
           "pred_eta_readout_corrected_median": float(np.median(etas_rc)) if etas_rc else None,
           "by_p": by_p,
           "note": "η = (E_exact − E_frac)/(E_exact − E_cz): the energy error of the fractional compilation relative "
                   "to the CZ one on the same qubits; 0.5 = halved. Noise model = fake:fez snapshot (RZZ error median "
                   f"{plan.cal_summary['rzz_error_median']}, CZ {plan.cal_summary['cz_error_median']:.4g})."}

    sizes_actual = {str(k): v.n for k, v in plan.selections.items()}
    M = {"device_graph": {"backend": plan.backend, "good_graph": plan.good, "calibration": plan.cal_summary,
                          "selections": {str(k): v.to_dict() for k, v in plan.selections.items()}},
         "instances": inst_out, "classical": classical, "angles": angles, "exp01_source": plan.exp01["source"],
         "circuits": circuits, "fractional_vs_cz_prediction": fvc,
         "qpu_seconds_estimate": {"this_plan_per_compilation": est, "n_circuits_per_compilation": len(plan.specs)},
         "lambda_fit": lam_fit, "lambda_transfer_check": transfer_check,
         "plan_identical_for_both_compilations": same, "timings": {**T, **{f"plan_{k}": v for k, v in plan.timings.items()}},
         "config": {**cfg.to_dict(), "sizes_actual": sizes_actual, "shots": SHOTS, "rehearsal_shots": rh_shots,
                    "mps_rehearsal_shots": mps_shots,
                    "grid_n_actual": plan.selections[cfg.grid_n].n if cfg.grid_n else None}}
    # the hardware script's default 15-circuit job inside this plan
    dflt = hw.Config.default()
    M["default_job_labels"] = [b for b in circuits if b.startswith("pmJ0_") and
                               any(b.startswith(f"pmJ0_n{plan.selections[n].n:03d}_") for n in dflt.sizes if n in plan.selections)
                               and (int(b.split("_p")[1][0]) in dflt.ps)]

    figures(out, M)
    with open(out / "circuits.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["base", "n", "p", "kind", "exact_energy", "ratio_exact", "ideal_p_ground", "ideal_ratio_best",
                    "cz_2q", "cz_depth2q", "cz_dur_us", "cz_pred_retention", "frac_2q", "frac_depth2q", "frac_dur_us",
                    "frac_pred_retention", "pred_eta", "cz_rehearsal_retention", "frac_rehearsal_retention"])
        for base, c in circuits.items():
            r = next((x for x in rows if x["base"] == base), {})
            w.writerow([base, c["n"], c["p"], c["kind"], f"{c['exact_energy']:.4f}", f"{c['ratio_exact']:.4f}",
                        c["ideal_sample"]["p_ground"], "" if c["ideal_sample"]["ratio_best"] is None else f"{c['ideal_sample']['ratio_best']:.4f}",
                        c["cz"]["isa"]["n_2q"], c["cz"]["isa"]["depth_2q"], f"{c['cz']['isa']['duration_us']:.2f}",
                        f"{c['cz']['prediction']['retention']:.4f}", c["frac"]["isa"]["n_2q"], c["frac"]["isa"]["depth_2q"],
                        f"{c['frac']['isa']['duration_us']:.2f}", f"{c['frac']['prediction']['retention']:.4f}",
                        f"{r.get('pred_eta', float('nan')):.3f}",
                        (c["cz"].get("rehearsal") or {}).get("retention", ""), (c["frac"].get("rehearsal") or {}).get("retention", "")])
    wall = time.perf_counter() - t_start
    payload = {"seed": args.seed, "backend": f"{args.backend} (graph, calibration, transpile, Aer noise model); exact "
               "energies: numpy light-cone statevectors", "qcore_version": qcore.__version__,
               "timestamp": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
               "python": platform.python_version(), "wall_clock_s": round(wall, 1), "quick": args.quick,
               "config": M.pop("config"), "metrics": M}
    (out / "results.json").write_text(json.dumps(payload, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    log(f"[run] wrote {out / 'results.json'} in {wall:.0f} s; predicted η median {fvc['pred_eta_median']}")


if __name__ == "__main__":
    main()
