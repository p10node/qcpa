"""Born machine rhythm generation benchmark. See README."""
from __future__ import annotations

import time
import numpy as np

from born_rhythm.common import parse_args, write_results
from born_rhythm import data, circuits, kernel, training, baselines, metrics


def add_args(p):
    p.add_argument("--qcbm-layers", type=int, nargs="+", default=None, help="QCBM depths to sweep")
    p.add_argument("--iqp-layers", type=int, default=None)
    p.add_argument("--steps", type=int, default=None, help="Adam steps per model (repeat 0)")
    p.add_argument("--n-samples", type=int, default=None, help="samples drawn per model for eval")
    p.add_argument("--seeds", type=int, default=None,
                    help="number of training-seed repeats for the multi-seed CI sweep "
                         "(default: 1 in --quick, 3 in full). Repeat 0 always uses the full "
                         "--steps and reproduces the single-seed numbers; repeats >=1 use "
                         "round(steps*2/3) Adam steps to keep the full run under 15 min.")


GENRE_OR_OTHER = ("rock", "funk", "techno", "breakbeat")
TRACKED_METRICS = ("mmd2_test", "nll_test", "novelty", "diversity")


def classifier_label(row: dict) -> str:
    return row["genre"] if row["category"] == "genre" else "other"


def evaluate(samples, test_bits, train_bits_set, n_qubits, euclid_ks, clf,
             p_vector=None, p_estimated=False, report_nll=False):
    out: dict = {"n_samples": len(samples)}
    if p_vector is not None:
        out["mmd2_test"] = metrics.mmd2(p_vector, test_bits, n_qubits)
        out["mmd2_test_estimated"] = bool(p_estimated)
        if report_nll and not p_estimated:
            out["nll_test"] = metrics.nll_exact(p_vector, test_bits)
    out["novelty"] = metrics.novelty(samples, train_bits_set)
    out["diversity"] = metrics.diversity(samples)
    sync = [metrics.syncopation_score(s) for s in samples]
    dens = [metrics.onset_density(s) for s in samples]
    ned = [metrics.nearest_euclidean_distance(s, euclid_ks) for s in samples]
    out["syncopation_mean"] = float(np.mean(sync))
    out["syncopation_std"] = float(np.std(sync))
    out["onset_density_mean"] = float(np.mean(dens))
    out["nearest_euclidean_mean"] = float(np.mean(ned))
    out["genre_distribution"] = metrics.genre_distribution(clf, samples)
    prec, rec = metrics.precision_recall(test_bits, samples, k=5)
    out["precision"] = prec
    out["recall"] = rec
    return out, sync, dens


def make_plots(out_dir, curves, gallery, real_sync, real_dens, gen_sync, gen_dens, pr_points, n_qubits):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # (1) MMD^2 training curves
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, hist in curves.items():
        ax.plot(hist, label=name)
    ax.set_xlabel("Adam step"); ax.set_ylabel("MMD$^2$ (exact, train set)")
    ax.set_yscale("log"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    ax.set_title(f"Born machine training curves ({n_qubits} qubits, seed 0)")
    fig.tight_layout(); fig.savefig(f"{out_dir}/mmd_training_curves.png", dpi=150); plt.close(fig)

    # (2) gallery of generated patterns as grids
    n_models = len(gallery)
    fig, axes = plt.subplots(1, n_models, figsize=(2.4 * n_models, 3.2))
    if n_models == 1:
        axes = [axes]
    for ax, (name, pats) in zip(axes, gallery.items()):
        grid = np.array([[int(c) for c in p] for p in pats[:12]])
        ax.imshow(grid, cmap="Greys", aspect="auto", vmin=0, vmax=1)
        ax.set_title(name, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("12 generated patterns per model (columns = steps, rows = samples, seed 0)", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{out_dir}/pattern_gallery.png", dpi=150); plt.close(fig)

    # (3) syncopation / density histograms, real vs generated
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.5))
    axs[0].hist(real_sync, bins=15, alpha=.5, density=True, label="real (test)")
    axs[0].hist(gen_sync, bins=15, alpha=.5, density=True, label="generated (all models pooled)")
    axs[0].set_xlabel("syncopation score"); axs[0].legend(fontsize=8); axs[0].grid(alpha=.3)
    axs[1].hist(real_dens, bins=15, alpha=.5, density=True, label="real (test)")
    axs[1].hist(gen_dens, bins=15, alpha=.5, density=True, label="generated (all models pooled)")
    axs[1].set_xlabel("onset density"); axs[1].legend(fontsize=8); axs[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{out_dir}/syncopation_density_hist.png", dpi=150); plt.close(fig)

    # (4) precision-recall scatter (zoomed to where the points actually fall: this corpus
    # is small/structured enough that every reasonably-trained model scores high on both,
    # see README S5 -- precision/recall is the least discriminating metric here)
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    vals = [v for pr in pr_points.values() for v in pr if np.isfinite(v)]
    lo = max(0.0, min(vals) - 0.03) if vals else 0.0
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<"]
    for i, (name, (prec, rec)) in enumerate(pr_points.items()):
        ax.scatter([rec], [prec], s=70, marker=markers[i % len(markers)], label=name, edgecolors="k", linewidths=.5)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax.set_xlabel("recall (5-NN Hamming)"); ax.set_ylabel("precision (5-NN Hamming)")
    ax.set_xlim(lo, 1.02); ax.set_ylim(lo, 1.02); ax.grid(alpha=.3)
    ax.set_title("Improved precision/recall (Kynkaanniemi et al. 2019, seed 0)")
    fig.savefig(f"{out_dir}/precision_recall.png", dpi=150, bbox_inches="tight"); plt.close(fig)


# --------------------------------------------------------------------- multi-seed statistics
def aggregate_metric(values: list, seed: int = 0) -> dict | None:
    """Mean + 95% CI over training-seed repeats. n>=2: percentile bootstrap
    (qcore.stats.bootstrap_ci, 2000 resamples). n==1: point estimate only, no CI
    (flagged explicitly rather than reporting a misleading zero-width interval)."""
    vals = [float(v) for v in values if isinstance(v, (int, float)) and np.isfinite(v)]
    n = len(vals)
    if n == 0:
        return None
    if n == 1:
        return {"mean": vals[0], "n": 1, "ci_lo": None, "ci_hi": None, "std": None,
                "note": "single seed, no CI"}
    from qcore.stats import bootstrap_ci
    point, lo, hi = bootstrap_ci(vals, seed=seed)
    return {"mean": point, "n": n, "ci_lo": lo, "ci_hi": hi, "std": float(np.std(vals, ddof=1))}


def paired_comparison(a_values: list, b_values: list, seed: int = 0) -> dict | None:
    """Per-seed differences a-b, mean + 95% bootstrap CI, and whether the CI excludes 0."""
    diffs = [a - b for a, b in zip(a_values, b_values)
             if isinstance(a, (int, float)) and isinstance(b, (int, float))
             and np.isfinite(a) and np.isfinite(b)]
    n = len(diffs)
    if n == 0:
        return None
    if n == 1:
        return {"mean_diff": diffs[0], "n": 1, "ci_lo": None, "ci_hi": None,
                "excludes_zero": None, "note": "single seed, no CI"}
    from qcore.stats import bootstrap_ci
    point, lo, hi = bootstrap_ci(diffs, seed=seed)
    return {"mean_diff": point, "n": n, "ci_lo": lo, "ci_hi": hi, "excludes_zero": bool(lo > 0 or hi < 0)}


# --------------------------------------------------------------------- one training-seed repeat
def run_one_repeat(run_seed, steps_i, n_qubits, qcbm_layer_list, iqp_layers, data_terms,
                    train_bits, test_bits, train_bits_set, euclid_ks, clf, n_samples,
                    capture_extra=False):
    """Train QCBM (all depths) + IQP + refit all classical baselines with training-seed
    `run_seed` (init/optimiser RNG for QCBM/IQP; sampling RNG for Markov/Bernoulli/
    memorisation; fit+sampling RNG for the RBM). Corpus/split is fixed by the caller and
    NOT re-derived here. Returns (model_results, extra) where extra (curves/gallery/
    pr_points/pooled sync+density) is only populated when capture_extra=True (repeat 0)."""
    rng = np.random.default_rng(run_seed)
    model_results: dict = {}
    extra = {"curves": {}, "gallery": {}, "pr_points": {}, "gen_sync_all": [], "gen_dens_all": []} \
        if capture_extra else None

    for L in qcbm_layer_list:
        name = f"qcbm_L{L}"
        theta, hist, wall = training.train("qcbm", n_qubits, L, data_terms, steps=steps_i,
                                            seed=run_seed, log_prefix=f"[seed{run_seed} {name}] ")
        p = training.probabilities("qcbm", theta, n_qubits, L)
        assert abs(p.sum() - 1.0) < 1e-6
        samples = training.sample("qcbm", theta, n_qubits, L, n_samples, seed=run_seed)
        res, sync, dens = evaluate(samples, test_bits, train_bits_set, n_qubits, euclid_ks, clf,
                                    p_vector=p, report_nll=True)
        res.update({"n_params": circuits.qcbm_n_params(n_qubits, L), "n_layers": L,
                    "wall_clock_train_s": round(wall, 2), "mmd2_train_final": hist[-1]})
        model_results[name] = res
        if capture_extra:
            extra["curves"][name] = hist
            extra["gallery"][name] = samples[:12]
            extra["pr_points"][name] = (res["precision"], res["recall"])
            extra["gen_sync_all"] += sync
            extra["gen_dens_all"] += dens
        # equal-budget controls (contract checklist item 8): (a) the training's own initial point, untrained;
        # (b) random search that spends `steps_i` forward evaluations of the exact training MMD^2 on uniformly
        # random parameter vectors (Adam spends one forward + one backward pass per step, so this is <= the budget).
        n_par = circuits.qcbm_n_params(n_qubits, L)
        theta0 = np.random.default_rng(run_seed).uniform(0, 2 * np.pi, n_par)     # identical to training.train's init
        p0 = training.probabilities("qcbm", theta0, n_qubits, L)
        res0, _, _ = evaluate(training.sample("qcbm", theta0, n_qubits, L, n_samples, seed=run_seed), test_bits,
                              train_bits_set, n_qubits, euclid_ks, clf, p_vector=p0, report_nll=True)
        res0.update({"n_params": n_par, "n_layers": L,
                     "mmd2_train_final": float(kernel.mmd2_from_data_terms(p0, data_terms, n_qubits))})
        model_results[f"{name}_untrained"] = res0
        rs_rng = np.random.default_rng(10_000 + 100 * run_seed + L); best_t, best_m = theta0, np.inf
        trs = time.perf_counter()
        for _ in range(steps_i):
            t = rs_rng.uniform(0, 2 * np.pi, n_par)
            mval = float(kernel.mmd2_from_data_terms(training.probabilities("qcbm", t, n_qubits, L), data_terms, n_qubits))
            if mval < best_m:
                best_m, best_t = mval, t
        wall_rs = time.perf_counter() - trs
        p_rs = training.probabilities("qcbm", best_t, n_qubits, L)
        res_rs, _, _ = evaluate(training.sample("qcbm", best_t, n_qubits, L, n_samples, seed=run_seed), test_bits,
                                train_bits_set, n_qubits, euclid_ks, clf, p_vector=p_rs, report_nll=True)
        res_rs.update({"n_params": n_par, "n_layers": L, "wall_clock_train_s": round(wall_rs, 2),
                       "mmd2_train_final": best_m, "random_search_evals": steps_i})
        model_results[f"{name}_random_search"] = res_rs
        print(f"  [seed{run_seed} {name}] controls: untrained MMD^2(train)={res0['mmd2_train_final']:.5f} "
              f"random-search best of {steps_i} = {best_m:.5f} ({wall_rs:.1f}s) vs trained {hist[-1]:.5f}", flush=True)

    name = f"iqp_L{iqp_layers}"
    theta, hist, wall = training.train("iqp", n_qubits, iqp_layers, data_terms, steps=steps_i,
                                        seed=run_seed, log_prefix=f"[seed{run_seed} {name}] ")
    p = training.probabilities("iqp", theta, n_qubits, iqp_layers)
    assert abs(p.sum() - 1.0) < 1e-6
    samples = training.sample("iqp", theta, n_qubits, iqp_layers, n_samples, seed=run_seed)
    res, sync, dens = evaluate(samples, test_bits, train_bits_set, n_qubits, euclid_ks, clf,
                                p_vector=p, report_nll=True)
    res.update({"n_params": circuits.iqp_n_params(n_qubits, iqp_layers), "n_layers": iqp_layers,
                "wall_clock_train_s": round(wall, 2), "mmd2_train_final": hist[-1]})
    model_results[name] = res
    if capture_extra:
        extra["curves"][name] = hist
        extra["gallery"][name] = samples[:12]
        extra["pr_points"][name] = (res["precision"], res["recall"])
        extra["gen_sync_all"] += sync
        extra["gen_dens_all"] += dens

    # classical baselines: Markov/Bernoulli/memorisation fits are deterministic given
    # train_bits (no RNG in the MLE), so only their *sampling* RNG varies with run_seed;
    # the RBM's contrastive-divergence fit is itself stochastic, seeded with run_seed.
    mc = baselines.PositionMarkovChain(n_qubits).fit(train_bits)
    bp = baselines.BernoulliProduct(n_qubits).fit(train_bits)
    mem = baselines.MemorisationBaseline(n_qubits).fit(train_bits)
    tb = time.perf_counter()
    rbm = baselines.RBMBaseline(n_qubits, n_hidden=32, seed=run_seed).fit(train_bits)
    rbm_wall = time.perf_counter() - tb

    for tag, model, p_vec, estimated, report_nll in [
        ("markov", mc, mc.exact_distribution(), False, True),
        ("bernoulli", bp, bp.exact_distribution(), False, True),
        ("memorisation", mem, mem.exact_distribution(), False, False),
    ]:
        samples = model.sample(n_samples, rng)
        res, sync, dens = evaluate(samples, test_bits, train_bits_set, n_qubits, euclid_ks, clf,
                                    p_vector=p_vec, p_estimated=estimated, report_nll=report_nll)
        model_results[tag] = res
        if capture_extra:
            extra["gallery"][tag] = samples[:12]
            extra["pr_points"][tag] = (res["precision"], res["recall"])
            extra["gen_sync_all"] += sync
            extra["gen_dens_all"] += dens

    rbm_samples = rbm.sample(n_samples, rng)
    rbm_p = rbm.estimate_distribution(max(20000, 10 * n_samples), rng)
    res, sync, dens = evaluate(rbm_samples, test_bits, train_bits_set, n_qubits, euclid_ks, clf,
                                p_vector=rbm_p, p_estimated=True, report_nll=False)
    res["wall_clock_fit_s"] = round(rbm_wall, 2)
    res["nll_test"] = "N/A (BernoulliRBM partition function intractable without AIS)"
    model_results["rbm"] = res
    if capture_extra:
        extra["gallery"]["rbm"] = rbm_samples[:12]
        extra["pr_points"]["rbm"] = (res["precision"], res["recall"])
        extra["gen_sync_all"] += sync
        extra["gen_dens_all"] += dens

    return model_results, extra


def main():
    args = parse_args("Born machine rhythm generation benchmark", add_args)
    t0 = time.perf_counter()

    if args.quick:
        n_qubits = 8
        qcbm_layer_list = args.qcbm_layers or [2]
        iqp_layers = args.iqp_layers or 2
        steps = args.steps or 60
        n_samples = args.n_samples or 500
        n_seeds = args.seeds or 1
        rows = data.build_corpus_small(seed=args.seed, n_steps=n_qubits)
        euclid_ks = (2, 3, 5)
    else:
        n_qubits = 16
        qcbm_layer_list = args.qcbm_layers or [2, 4, 6]
        iqp_layers = args.iqp_layers or 4
        steps = args.steps or 300
        n_samples = args.n_samples or 2000
        n_seeds = args.seeds or 3
        rows = data.build_corpus(seed=args.seed)
        euclid_ks = (3, 5, 7, 9, 11)

    # Corpus/split is fixed once (by --seed, default 0) for the whole multi-seed sweep, so
    # that training-seed repeat 0 (run_seed=0) exactly reproduces the original single-seed
    # numbers when --seed defaults to 0. Only the *training/sampling* RNG (run_seed = 0..N-1)
    # varies across repeats.
    train_rows, test_rows = data.train_test_split(rows, test_frac=0.2, seed=args.seed)
    train_bits = [r["bits"] for r in train_rows]
    test_bits = [r["bits"] for r in test_rows]
    train_bits_set = set(train_bits)

    print(f"corpus: {len(rows)} patterns ({len(train_bits)} train / {len(test_bits)} test), "
          f"n_qubits={n_qubits}, steps={steps}, n_samples={n_samples}, seeds={n_seeds}", flush=True)

    q_train = kernel.empirical_vector([int(b, 2) for b in train_bits], n_qubits)
    data_terms = kernel.precompute_data_terms(q_train, n_qubits)

    clf = metrics.train_genre_classifier(train_bits, [classifier_label(r) for r in train_rows])
    real_label_hist = {}
    for lab in [classifier_label(r) for r in train_rows]:
        real_label_hist[lab] = real_label_hist.get(lab, 0) + 1
    real_label_hist = {k: v / len(train_rows) for k, v in real_label_hist.items()}

    # ------------------------------------------------------------ multi-seed sweep
    per_seed_results: list[dict] = []
    per_seed_wall: list[float] = []
    per_seed_steps: list[int] = []
    extra0 = None
    for i in range(n_seeds):
        run_seed = i
        steps_i = steps if i == 0 else max(1, round(steps * 2 / 3))
        per_seed_steps.append(steps_i)
        ts = time.perf_counter()
        model_results, extra = run_one_repeat(run_seed, steps_i, n_qubits, qcbm_layer_list, iqp_layers,
                                               data_terms, train_bits, test_bits, train_bits_set,
                                               euclid_ks, clf, n_samples, capture_extra=(i == 0))
        wall_i = time.perf_counter() - ts
        per_seed_wall.append(round(wall_i, 2))
        per_seed_results.append(model_results)
        print(f"-- seed {run_seed} done in {wall_i:.1f}s (steps={steps_i}) --", flush=True)
        if i == 0:
            extra0 = extra

    # repeat-0 detailed results (backward compatible with the original single-seed report/plots)
    model_results0 = per_seed_results[0]
    curves, gallery, pr_points = extra0["curves"], extra0["gallery"], extra0["pr_points"]
    gen_sync_all, gen_dens_all = extra0["gen_sync_all"], extra0["gen_dens_all"]

    # ------------------------------------------------------------ multi-seed aggregation
    model_names = list(model_results0.keys())
    multi_seed: dict = {}
    for name in model_names:
        agg = {}
        for metric_name in TRACKED_METRICS:
            vals = [r[name].get(metric_name) for r in per_seed_results]
            a = aggregate_metric(vals, seed=args.seed)
            if a is not None:
                agg[metric_name] = a
        multi_seed[name] = agg

    paired_qcbm_l6_vs_markov = {}
    top_qcbm = f"qcbm_L{max(qcbm_layer_list)}"
    if top_qcbm in model_results0 and "markov" in model_results0:
        for metric_name in ("mmd2_test", "nll_test"):
            a_vals = [r[top_qcbm].get(metric_name) for r in per_seed_results]
            b_vals = [r["markov"].get(metric_name) for r in per_seed_results]
            pc = paired_comparison(a_vals, b_vals, seed=args.seed)
            if pc is not None:
                paired_qcbm_l6_vs_markov[metric_name] = pc

    paired_qcbm_top_vs_random_search = {}
    if f"{top_qcbm}_random_search" in model_results0:
        for metric_name in ("mmd2_test", "nll_test"):
            a_vals = [r[top_qcbm].get(metric_name) for r in per_seed_results]
            b_vals = [r[f"{top_qcbm}_random_search"].get(metric_name) for r in per_seed_results]
            pc = paired_comparison(a_vals, b_vals, seed=args.seed)
            if pc is not None:
                paired_qcbm_top_vs_random_search[metric_name] = pc

    # ------------------------------------------------------------ real-data reference stats + plots
    real_sync = [metrics.syncopation_score(s) for s in test_bits]
    real_dens = [metrics.onset_density(s) for s in test_bits]
    make_plots(args.out, curves, gallery, real_sync, real_dens, gen_sync_all, gen_dens_all, pr_points, n_qubits)

    config = {
        "n_qubits": n_qubits, "qcbm_layers": qcbm_layer_list, "iqp_layers": iqp_layers,
        "steps": steps, "n_samples": n_samples, "corpus_size": len(rows),
        "n_train": len(train_bits), "n_test": len(test_bits),
        "kernel_sigmas": list(kernel.DEFAULT_SIGMAS), "euclid_ks": list(euclid_ks),
        "rbm_hidden": 32, "n_seeds": n_seeds, "per_seed_steps": per_seed_steps,
        "per_seed_wall_clock_s": per_seed_wall,
    }
    metrics_out = {
        "models": model_results0,
        "multi_seed": multi_seed,
        "paired_qcbm_top_vs_markov": {"model": top_qcbm, **paired_qcbm_l6_vs_markov},
        "paired_qcbm_top_vs_random_search": {"model": top_qcbm, **paired_qcbm_top_vs_random_search},
        "real_reference": {
            "syncopation_mean": float(np.mean(real_sync)), "onset_density_mean": float(np.mean(real_dens)),
            "label_distribution": real_label_hist,
        },
    }
    write_results(args.out, config, metrics_out, "numpy (+pennylane for training)", args.seed, t0,
                  extra={"training_curves": curves})
    print(f"done in {time.perf_counter() - t0:.1f}s ({n_seeds} seed(s), "
          f"per-seed wall-clock: {per_seed_wall})", flush=True)


if __name__ == "__main__":
    main()
