"""Data re-uploading QNNs as truncated Fourier series: spectrum extraction, reachable-coefficient probe,
equal-spectrum classical controls on six tasks, shot-noise ablation and gradient-variance diagnostic. See README."""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from qcore import get_backend
from qcore.stats import bootstrap_ci

from qnn_fourier.common import parse_args, write_results
from qnn_fourier import experiments as E
from qnn_fourier.data import TASKS
from qnn_fourier.qnn import QNN, random_theta

LOG: list[str] = []
OUT: Path | None = None


def log(msg: str):
    print(msg, flush=True); LOG.append(msg)
    if OUT is not None:
        (OUT / "run.log").write_text("\n".join(LOG) + "\n")


def pmap(fn, jobs: list[dict], workers: int) -> list:
    if workers <= 1:
        return [fn(**j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, **j) for j in jobs]
        return [f.result() for f in futs]


def ci(x) -> dict:
    x = np.asarray(x, float)
    m, lo, hi = bootstrap_ci(x, n_boot=2000, seed=0) if len(x) > 1 else (float(x[0]), float(x[0]), float(x[0]))
    return {"mean": m, "lo": lo, "hi": hi, "median": float(np.median(x)), "n": int(len(x)), "values": [float(v) for v in x]}


def plan(quick: bool) -> dict:
    if quick:
        return dict(seeds=3, steps=40, lr=0.05, n_cls_train=100, n_cls_test=300,
                    configs={"in_spectrum": [(1, 3), (2, 2)], "above_cutoff": [(1, 3)], "square_wave": [(1, 3)],
                             "product_2d": [(2, 2)], "fourier_cls_4d": [(4, 2)], "qnn_teacher_cls_4d": [(4, 2)]},
                    spec_n=[1, 2, 4], spec_L=[1, 2], degree_cfgs=[(4, 2), (6, 1)],
                    reach_cfgs_1d=[(1, 2), (3, 1)], reach_cfgs_2d=[], reach_targets=2, reach_targets_2d=0, restarts=2, reach_iter=150,
                    task_reach=[("in_spectrum", 3, 1, True)],
                    lc_sizes=[50, 100], lc_seeds=1, lc_steps=30,
                    shot_seeds=1, shot_steps=3, shot_binom=[1000], shot_binom_steps=20,
                    gv_n=[1, 2, 4], gv_L=[1, 2], gv_theta=64, gv_x=4)
    return dict(seeds=5, steps=300, lr=0.05, n_cls_train=None, n_cls_test=None,
                configs={"in_spectrum": [(1, 3), (2, 2), (4, 1), (6, 1)], "above_cutoff": [(1, 3), (2, 2)],
                         "square_wave": [(1, 3), (2, 2)], "product_2d": [(2, 2), (2, 3)],
                         "fourier_cls_4d": [(4, 2)], "qnn_teacher_cls_4d": [(4, 2)]},
                spec_n=[1, 2, 4, 6], spec_L=[1, 2, 3], degree_cfgs=[(2, 2), (2, 3), (4, 2), (6, 1), (6, 2)],
                reach_cfgs_1d=[(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (3, 1), (4, 1)], reach_cfgs_2d=[(2, 2), (2, 3)],
                reach_targets=30, reach_targets_2d=8, restarts=4, reach_iter=300,
                task_reach=[("in_spectrum", 1, 3, True), ("in_spectrum", 2, 2, True), ("in_spectrum", 4, 1, True), ("in_spectrum", 6, 1, True),
                            ("product_2d", 2, 2, False), ("product_2d", 2, 3, False),
                            ("fourier_cls_4d", 4, 2, False), ("qnn_teacher_cls_4d", 4, 2, False)],
                lc_sizes=[100, 200, 400, 800], lc_seeds=3, lc_steps=300,
                shot_seeds=3, shot_steps=100, shot_binom=[100, 1000, 10000], shot_binom_steps=100,
                gv_n=[1, 2, 4, 6, 8], gv_L=[1, 2, 4, 8], gv_theta=250, gv_x=8)


def validate_kernel(be, rng) -> float:
    """Max |f_kernel - qcore expval| over random configs, theta and inputs."""
    worst = 0.0
    for n, L, ro, od in [(1, 3, "z0", True), (2, 2, "z0", True), (4, 2, "z0", False), (6, 1, "z0", True), (3, 2, "parity", True)]:
        q = QNN(n, L, ro, od); th = random_theta(q, rng)
        X = rng.uniform(0, 2 * np.pi, size=(3,) if od else (3, n)); A = q.angles(X); f = q.forward(th, X)
        for i in range(3):
            worst = max(worst, abs(f[i] - be.expval(q.to_circuit(th, A[i]), q.observable())))
    return float(worst)


def summarise_tasks(rows: list[dict]) -> dict:
    out = {}
    keys = sorted({(r["task"], r["n"], r["L"]) for r in rows}, key=lambda k: (list(TASKS).index(k[0]), k[1], k[2]))
    for task, n, L in keys:
        rs = sorted([r for r in rows if (r["task"], r["n"], r["L"]) == (task, n, L)], key=lambda r: r["seed"])
        reg = rs[0]["metric"] == "mse"; arms = list(rs[0]["arms"])
        s = {"task": task, "n": n, "L": L, "P": rs[0]["P"], "degrees": rs[0]["degrees"], "n_fourier": rs[0]["n_fourier"],
             "max_frequency": rs[0]["max_frequency"],
             "n_train": rs[0]["n_train"], "n_test": rs[0]["n_test"], "metric": rs[0]["metric"], "seeds": [r["seed"] for r in rs], "arms": {}}
        for a in arms:
            vals = [r["arms"][a]["test"] for r in rs]
            s["arms"][a] = {"test": ci(vals), "n_params": rs[0]["arms"][a]["n_params"],
                            "train_s_mean": float(np.mean([r["arms"][a]["train_s"] for r in rs]))}
            if "train_mse" in rs[0]["arms"][a]:
                s["arms"][a]["train_mse_mean"] = float(np.mean([r["arms"][a]["train_mse"] for r in rs]))
        classical = [a for a in arms if not a.startswith("qnn")]
        best = (min if reg else max)(classical, key=lambda a: s["arms"][a]["test"]["mean"])
        s["best_classical"] = best
        q = np.array([r["arms"]["qnn"]["test"] for r in rs])
        s["paired_qnn_minus"] = {a: ci(q - np.array([r["arms"][a]["test"] for r in rs])) for a in arms if a != "qnn"}
        s["qnn_better_seeds"] = {a: int(np.sum((q < np.array([r["arms"][a]["test"] for r in rs])) if reg else
                                         (q > np.array([r["arms"][a]["test"] for r in rs])))) for a in arms if a != "qnn"}
        s["optimisation_gap"] = ci([r["optimisation_gap"] for r in rs]); s["ols_train_mse_mean"] = float(np.mean([r["ols_train_mse"] for r in rs]))
        if "truncation_floor" in rs[0]:
            s["truncation_floor"] = rs[0]["truncation_floor"]
        if "majority_test" in rs[0]:
            s["majority_test_mean"] = float(np.mean([r["majority_test"] for r in rs]))
        s["qnn_curve_seed0"] = rs[0]["qnn_curve"]
        s["qnn_circuit_evals"] = rs[0]["arms"]["qnn"]["circuit_evals"]
        out[f"{task}|n{n}L{L}"] = s
    return out


def fit_decay(gv: list[dict]) -> dict:
    """log Var = a + b n per (readout, L) over n >= 2 (least squares); b < 0 means exponential decay in n."""
    out = {}
    for ro in sorted({g["readout"] for g in gv}):
        for L in sorted({g["L"] for g in gv}):
            pts = sorted([(g["n"], g["var_grad"]) for g in gv if g["readout"] == ro and g["L"] == L and g["n"] >= 2])
            if len(pts) >= 2:
                ns, vs = np.array(pts).T
                b, a = np.polyfit(ns, np.log(vs), 1)
                out[f"{ro}|L{L}"] = {"slope_log_var_per_qubit": float(b), "decay_factor_per_qubit": float(np.exp(b)), "n_values": ns.tolist()}
    return out


def figures(out: Path, M: dict):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    # --- spectrum + reachability
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for r in M["spectrum"]["sweep"]:
        if r["L"] == 2 or (r["n"] == 1 and r["L"] == 3):
            pw = np.array(r["power_by_frequency"]); k = np.arange(len(pw))
            ax[0].semilogy(k, np.maximum(pw, 1e-34), "o-", ms=3, label=f"n={r['n']}, L={r['L']} (K_lc={r['K_lightcone']}, nL={r['K_bound_nL']})")
    ax[0].set_xlabel("integer frequency k"); ax[0].set_ylabel("E_theta |c_k|^2"); ax[0].set_title("random-theta power spectrum (1-D model)")
    ax[0].legend(fontsize=6); ax[0].grid(alpha=.3)
    sw = M["spectrum"]["sweep"]; lab = [f"{r['n']},{r['L']}" for r in sw]; xs = np.arange(len(sw))
    ax[1].bar(xs - 0.2, [r["K_bound_nL"] for r in sw], 0.4, label="bound nL", color="#bbb")
    ax[1].bar(xs + 0.2, [r["K_empirical"] for r in sw], 0.4, label="FFT max frequency", color="#1f77b4")
    ax[1].plot(xs + 0.2, [r["K_lightcone"] for r in sw], "k_", ms=14, label="light-cone prediction")
    ax[1].set_xticks(xs); ax[1].set_xticklabels(lab, fontsize=7); ax[1].set_xlabel("(n, L)"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3, axis="y")
    ax[1].set_title("accessible spectrum vs the nL bound")
    rr = M["reachability"]["random_targets"]
    if rr:
        names = list(rr); ax[2].bar(range(len(names)), [rr[k]["fraction_reached"] for k in names], color="#2ca02c")
        ax[2].set_xticks(range(len(names))); ax[2].set_xticklabels([k.replace("|", "\n") for k in names], fontsize=6)
        ax[2].set_ylim(0, 1.05); ax[2].set_ylabel("fraction of random bounded targets reached"); ax[2].grid(alpha=.3, axis="y")
        ax[2].set_title("reachable fraction (Fourier model: 1.0)")
    fig.tight_layout(); fig.savefig(out / "spectrum_reach.png", dpi=130); plt.close(fig)
    # --- tasks
    T = M["tasks"]; keys = list(T)
    fig, axs = plt.subplots(2, (len(keys) + 1) // 2, figsize=(4.2 * ((len(keys) + 1) // 2), 7.5)); axs = np.atleast_1d(axs).ravel()
    for a, k in zip(axs, keys):
        s = T[k]; arms = list(s["arms"]); m = [s["arms"][x]["test"]["mean"] for x in arms]
        lo = [s["arms"][x]["test"]["mean"] - s["arms"][x]["test"]["lo"] for x in arms]; hi = [s["arms"][x]["test"]["hi"] - s["arms"][x]["test"]["mean"] for x in arms]
        cols = ["#d62728" if x.startswith("qnn") else "#1f77b4" for x in arms]
        a.bar(range(len(arms)), m, yerr=[lo, hi], color=cols, capsize=2)
        a.set_xticks(range(len(arms))); a.set_xticklabels(arms, rotation=60, ha="right", fontsize=6)
        if s["metric"] == "mse":
            a.set_yscale("log"); a.set_ylabel("test MSE (L2 to target)")
            if "truncation_floor" in s:
                a.axhline(s["truncation_floor"], color="k", ls=":", lw=1)
        else:
            a.set_ylim(0.4, 1.0); a.set_ylabel("test accuracy")
        a.set_title(f"{s['task']} n={s['n']} L={s['L']} (P={s['P']})", fontsize=8); a.grid(alpha=.3, axis="y")
    for a in axs[len(keys):]:
        a.axis("off")
    fig.tight_layout(); fig.savefig(out / "tasks.png", dpi=130); plt.close(fig)
    # --- gradient variance
    gv = M["gradient_variance"]["rows"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for j, ro in enumerate(["z0", "parity"]):
        for L in sorted({g["L"] for g in gv}):
            pts = sorted([(g["n"], g["var_grad"]) for g in gv if g["readout"] == ro and g["L"] == L])
            if pts:
                ax[j].semilogy(*np.array(pts).T, "o-", label=f"L={L}")
        ax[j].axhline(0.5, color="k", ls="--", lw=1, label="Fourier model, Var_x[cos x] = 1/2")
        ax[j].set_xlabel("qubits n"); ax[j].set_ylabel("Var[d f / d theta_1]"); ax[j].grid(alpha=.3); ax[j].legend(fontsize=7)
        ax[j].set_title("local readout <Z_0>" if ro == "z0" else "global readout <Z...Z>")
    fig.tight_layout(); fig.savefig(out / "gradient_variance.png", dpi=130); plt.close(fig)
    # --- shots
    sh = M["shots"]["rows"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for r in sh:
        if r["seed"] == min(x["seed"] for x in sh):
            ax.semilogy(r["curve"], label=f"{r['mode']} {r['shots'] if r['mode'] != 'exact' else ''}".strip())
    ax.set_xlabel("Adam step (full batch = epoch)"); ax.set_ylabel("exact training MSE"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "shots.png", dpi=130); plt.close(fig)
    # --- learning curve
    lc = M["learning_curve"]["summary"]
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = {"qnn": "#d62728", "logreg_fourier": "#1f77b4", "logreg_fourier_qnn_prior": "#ff7f0e", "logreg_fourier_sparse_P": "#2ca02c", "rbf_krr": "#7f7f7f"}
    for a in lc["arms"]:
        m = [lc["by_size"][str(n)][a]["mean"] for n in lc["sizes"]]
        lo = [lc["by_size"][str(n)][a]["lo"] for n in lc["sizes"]]; hi = [lc["by_size"][str(n)][a]["hi"] for n in lc["sizes"]]
        ax.plot(lc["sizes"], m, "o-", label=a, color=colors.get(a)); ax.fill_between(lc["sizes"], lo, hi, color=colors.get(a), alpha=0.12)
    ax.set_xscale("log"); ax.set_xlabel("training points"); ax.set_ylabel("test accuracy"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    ax.set_title("QNN-teacher task: sample efficiency")
    fig.tight_layout(); fig.savefig(out / "learning_curve.png", dpi=130); plt.close(fig)


def main():
    global OUT
    args = parse_args("Re-uploading QNN vs equal-spectrum Fourier controls",
                      extra=lambda p: p.add_argument("--workers", type=int, default=4, help="process pool size (results do not depend on it)"))
    t0 = time.perf_counter(); OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
    be = get_backend(args.backend or "aer", seed=args.seed); shot_mode = be.name
    cfg = plan(args.quick); seeds = [args.seed + i for i in range(cfg["seeds"])]; W = args.workers
    log(f"[setup] backend={be.name} seeds={seeds} workers={W} quick={args.quick}")
    M: dict = {}
    M["kernel_validation_max_abs_diff"] = validate_kernel(be, np.random.default_rng(args.seed))
    log(f"[setup] numpy kernel vs qcore {be.name} expval: max |diff| = {M['kernel_validation_max_abs_diff']:.2e}")

    # ---------------------------------------------------------------- (b) spectrum
    ts = time.perf_counter()
    sweep = pmap(E.spectrum_job, [dict(n=n, L=L, M=64, N=128, seed=args.seed) for n in cfg["spec_n"] for L in cfg["spec_L"]], W)
    degs = pmap(E.degree_job, [dict(n=n, L=L, seed=args.seed) for n, L in cfg["degree_cfgs"]], W)
    for r in sweep:
        log(f"[spectrum] n={r['n']} L={r['L']} P={r['P']} bound nL={r['K_bound_nL']} light-cone K={r['K_lightcone']} FFT K={r['K_empirical']} "
            f"max|c| above K={r['max_abs_coeff_above_K']:.1e} jac rank={r['jacobian_rank']}/{r['fourier_dim']}")
    for r in degs:
        log(f"[degrees] n={r['n']} L={r['L']} per-feature light-cone={r['degrees_predicted']} FFT={r['degrees_empirical']} "
            f"product-set dim={r['product_set_dim']} accessible dim={r['fourier_dim']} P={r['P']} jac rank={r['jacobian_rank']}")
    M["spectrum"] = {"sweep": sweep, "multi_d_degrees": degs,
                     "lightcone_sum_attained": {f"n{r['n']}L{r['L']}": bool(r["K_empirical"] == r["K_lightcone"]) for r in sweep},
                     "per_feature_degrees_match": bool(all(r["degrees_empirical"] == r["degrees_predicted"] for r in degs)),
                     "never_above_bound": bool(all(r["K_empirical"] <= r["K_lightcone"] <= r["K_bound_nL"] for r in sweep)),
                     "wall_s": time.perf_counter() - ts}

    # ---------------------------------------------------------------- reachability
    ts = time.perf_counter()
    jobs = [dict(n=n, L=L, one_d=True, target="random", idx=i, restarts=cfg["restarts"], maxiter=cfg["reach_iter"], seed=args.seed)
            for n, L in cfg["reach_cfgs_1d"] for i in range(cfg["reach_targets"])]
    jobs += [dict(n=n, L=L, one_d=False, target="random", idx=i, restarts=cfg["restarts"], maxiter=cfg["reach_iter"], seed=args.seed)
             for n, L in cfg["reach_cfgs_2d"] for i in range(cfg["reach_targets_2d"])]
    jobs += [dict(n=n, L=L, one_d=od, target=t, idx=0, restarts=cfg["restarts"] * 2, maxiter=cfg["reach_iter"] * 2, seed=args.seed)
             for t, n, L, od in cfg["task_reach"]]
    rr = pmap(E.reach_job, jobs, W)
    rand = {}
    for key in sorted({(r["n"], r["L"], r["one_d"]) for r in rr if r["target"] == "random"}, key=lambda k: (not k[2], k[0], k[1])):
        v = [r["best_rel_mse"] for r in rr if r["target"] == "random" and (r["n"], r["L"], r["one_d"]) == key]
        r0 = next(r for r in rr if (r["n"], r["L"], r["one_d"]) == key)
        rand[f"{'1d' if key[2] else str(key[0]) + 'd'}|n{key[0]}L{key[1]}"] = {
            "P": r0["P"], "fourier_dim": r0["fourier_dim"], "targets": len(v), "fraction_reached": float(np.mean(np.array(v) < 1e-4)),
            "median_rel_mse": float(np.median(v)), "max_rel_mse": float(np.max(v))}
    task_t = {f"{r['target']}|n{r['n']}L{r['L']}": {"best_rel_mse": r["best_rel_mse"], "P": r["P"], "fourier_dim": r["fourier_dim"]}
              for r in rr if r["target"] != "random"}
    for k, v in rand.items():
        log(f"[reach] random bounded targets {k}: P={v['P']} dim={v['fourier_dim']} reached {v['fraction_reached']:.2f} "
            f"(median rel MSE {v['median_rel_mse']:.1e}, max {v['max_rel_mse']:.1e})")
    for k, v in task_t.items():
        log(f"[reach] task target {k}: best rel MSE {v['best_rel_mse']:.2e}")
    M["reachability"] = {"random_targets": rand, "task_targets": task_t, "threshold_rel_mse": 1e-4, "restarts": cfg["restarts"],
                         "wall_s": time.perf_counter() - ts}

    # ---------------------------------------------------------------- tasks
    ts = time.perf_counter()
    jobs = []
    for task, cfgs in cfg["configs"].items():
        for n, L in cfgs:
            for s in seeds:
                kw = dict(task=task, n=n, L=L, seed=s, steps=cfg["steps"], lr=cfg["lr"])
                if TASKS[task].kind == "cls" and args.quick:
                    kw |= dict(n_train=cfg["n_cls_train"], n_test=cfg["n_cls_test"])
                jobs.append(kw)
    jobs.sort(key=lambda j: -(TASKS[j["task"]].kind == "cls"))   # long jobs first
    rows = pmap(E.task_job, jobs, W)
    M["tasks"] = summarise_tasks(rows)
    for k, s in M["tasks"].items():
        parts = [f"{a}={v['test']['mean']:.4f}[{v['test']['lo']:.4f},{v['test']['hi']:.4f}]" for a, v in s["arms"].items()]
        log(f"[task] {k} P={s['P']} fourier={s['n_fourier']} " + " ".join(parts))
        d = s["paired_qnn_minus"]["fourier_ridge" if "fourier_ridge" in s["arms"] else "logreg_fourier_sparse_P"]
        b = s["paired_qnn_minus"][s["best_classical"]]
        log(f"        qnn - best classical ({s['best_classical']}) = {b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}];  "
            f"optimisation gap (train MSE - OLS) = {s['optimisation_gap']['mean']:.4f}")
    M["tasks_wall_s"] = time.perf_counter() - ts

    # ---------------------------------------------------------------- learning curve on the teacher task
    ts = time.perf_counter()
    lc_seeds = seeds[:cfg["lc_seeds"]]
    jobs = [dict(task="qnn_teacher_cls_4d", n=4, L=2, seed=s, steps=cfg["lc_steps"], lr=cfg["lr"], n_train=m, n_test=1000 if not args.quick else 300,
                 arms=("qnn", "logreg_fourier", "logreg_fourier_qnn_prior", "logreg_fourier_sparse_P", "rbf_krr"))
            for m in cfg["lc_sizes"] for s in lc_seeds]
    jobs.sort(key=lambda j: -j["n_train"])
    lcr = pmap(E.task_job, jobs, W)
    lc_arms = ["qnn", "logreg_fourier", "logreg_fourier_qnn_prior", "logreg_fourier_sparse_P", "rbf_krr"]
    by = {}
    for m in cfg["lc_sizes"]:
        rs = sorted([r for r in lcr if r["n_train"] == m], key=lambda r: r["seed"])
        by[str(m)] = {a: ci([r["arms"][a]["test"] for r in rs]) for a in lc_arms}
        q = np.array([r["arms"]["qnn"]["test"] for r in rs])
        by[str(m)]["paired_qnn_minus_best_classical"] = ci(q - np.array([max(r["arms"][a]["test"] for a in lc_arms[1:]) for r in rs]))
        by[str(m)]["paired_qnn_minus"] = {a: ci(q - np.array([r["arms"][a]["test"] for r in rs])) for a in lc_arms[1:]}
        by[str(m)]["qnn_train_s_mean"] = float(np.mean([r["arms"]["qnn"]["train_s"] for r in rs]))
        log(f"[learning curve] n_train={m}: " + " ".join(f"{a}={by[str(m)][a]['mean']:.3f}" for a in lc_arms) +
            f"  qnn - best classical (per seed) = {by[str(m)]['paired_qnn_minus_best_classical']['mean']:+.3f}")
    M["learning_curve"] = {"summary": {"sizes": cfg["lc_sizes"], "arms": lc_arms, "by_size": by, "seeds": lc_seeds}, "wall_s": time.perf_counter() - ts}

    # ---------------------------------------------------------------- (e) shot noise
    ts = time.perf_counter()
    sh_seeds = seeds[:cfg["shot_seeds"]]
    exact_needed = sorted({(s, cfg["shot_steps"]) for s in sh_seeds} | {(s, cfg["shot_binom_steps"]) for s in seeds})
    jobs = [dict(seed=s, mode=shot_mode, shots=1000, steps=cfg["shot_steps"], lr=cfg["lr"]) for s in sh_seeds]
    jobs += [dict(seed=s, mode="exact", shots=0, steps=st, lr=cfg["lr"]) for s, st in exact_needed]
    jobs += [dict(seed=s, mode="binomial", shots=k, steps=cfg["shot_binom_steps"], lr=cfg["lr"]) for s in seeds for k in cfg["shot_binom"]]
    shr = pmap(E.shot_job, jobs, W)
    shs = {}
    for mode, shots, steps in sorted({(r["mode"], r["shots"], r["steps"]) for r in shr}):
        if mode == "exact":
            continue
        rs = sorted([r for r in shr if (r["mode"], r["shots"], r["steps"]) == (mode, shots, steps)], key=lambda r: r["seed"])
        ex = {r["seed"]: r for r in shr if r["mode"] == "exact" and r["steps"] == steps}
        d = [r["test_mse"] - ex[r["seed"]]["test_mse"] for r in rs]
        shs[f"{mode}|{shots}|{steps}"] = {"mode": mode, "shots": shots, "steps": steps, "seeds": [r["seed"] for r in rs],
                                          "test_mse": ci([r["test_mse"] for r in rs]), "exact_test_mse": ci([ex[r["seed"]]["test_mse"] for r in rs]),
                                          "paired_shots_minus_exact": ci(d), "ratio_mean": float(np.mean([r["test_mse"] / ex[r["seed"]]["test_mse"] for r in rs])),
                                          "shots_per_epoch": rs[0]["shots_per_epoch"], "circuits_per_epoch": rs[0]["circuits_per_epoch"],
                                          "inference_mse_penalty_1000_shots": ci([r["inference_mse_penalty_1000_shots"] for r in rs]),
                                          "sim_s_per_epoch": float(np.mean([r["sim_s"] for r in rs]) / steps),
                                          "wall_s_per_epoch": float(np.mean([r["wall_s"] for r in rs]) / steps)}
        v = shs[f"{mode}|{shots}|{steps}"]
        log(f"[shots] {mode} {shots} shots, {steps} steps: test MSE {v['test_mse']['mean']:.4f} vs exact {v['exact_test_mse']['mean']:.4f} "
            f"(paired diff {v['paired_shots_minus_exact']['mean']:+.4f} [{v['paired_shots_minus_exact']['lo']:+.4f}, {v['paired_shots_minus_exact']['hi']:+.4f}]); "
            f"{v['shots_per_epoch']:,} shots / {v['circuits_per_epoch']} circuits per epoch, {v['wall_s_per_epoch']:.3f} s per epoch")
    ex_wall = [r["wall_s"] / r["steps"] for r in shr if r["mode"] == "exact"]
    pen = [r["inference_mse_penalty_1000_shots"] for r in shr if r["mode"] == "exact" and r["steps"] == cfg["shot_binom_steps"]]
    log(f"[shots] predicting with 1 000 shots per test point adds E[1 - f^2]/1000 = {np.mean(pen):.5f} to the exact-model test MSE")
    M["shots"] = {"summary": shs, "rows": shr, "exact_wall_s_per_epoch": float(np.mean(ex_wall)), "task": "in_spectrum", "n": 1, "L": 3,
                  "inference_mse_penalty_1000_shots_exact_models": ci(pen),
                  "wall_s": time.perf_counter() - ts}

    # ---------------------------------------------------------------- (f) gradient variance
    ts = time.perf_counter()
    jobs = [dict(n=n, L=L, readout=ro, n_theta=cfg["gv_theta"], n_x=cfg["gv_x"], seed=args.seed)
            for ro in ("z0", "parity") for n in cfg["gv_n"] for L in cfg["gv_L"]]
    gv = pmap(E.gradvar_job, jobs, W)
    fits = fit_decay(gv)
    for g in gv:
        log(f"[gradvar] {g['readout']:6s} n={g['n']} L={g['L']} P={g['P']} Var[df/dtheta_1]={g['var_grad']:.3e} "
            f"[{g['var_grad_ci'][0]:.3e}, {g['var_grad_ci'][1]:.3e}] Var[f]={g['var_f']:.3e}")
    for k, v in fits.items():
        log(f"[gradvar] fit {k}: Var ~ {v['decay_factor_per_qubit']:.3f}^n")
    M["gradient_variance"] = {"rows": gv, "fits": fits, "fourier_model_var_grad": 0.5, "wall_s": time.perf_counter() - ts}

    figures(OUT, M)
    config = {"quick": args.quick, "seeds": seeds, "plan": {k: (v if not isinstance(v, dict) else {kk: [list(c) for c in vv] for kk, vv in v.items()})
                                                          for k, v in cfg.items()},
              "model": "R_0; [RX(x) layer; CZ ring; R_l] x L; readout RZ,RY on qubit 0; observable Z_0; R_l = RY,RZ on every qubit",
              "optimiser": f"qcore.optim.adam on exact parameter-shift gradients, full batch, lr {cfg['lr']}", "shot_backend": shot_mode,
              "workers": W}
    log(f"[done] wall-clock {time.perf_counter() - t0:.1f} s")
    write_results(OUT, config, M, be.name, args.seed, t0)


if __name__ == "__main__":
    main()
