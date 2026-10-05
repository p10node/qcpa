"""Platformer level generation: quantum reservoir readout vs Markov chains, an echo-state network and 1-D WFC,
unfiltered and under a playability filter; held-out NLL, playability, fidelity, novelty, diversity. See README."""
from __future__ import annotations
import time
import numpy as np
from qcore import get_backend
from qcore.stats import bootstrap_ci
from qrclevel.common import parse_args, write_results
from qrclevel.levels import training_set, render, playable, K
from qrclevel.models import Markov, ReservoirGenerator, QuantumReservoir, EchoState, WFC, constrained_sample
from qrclevel.metrics import evaluate


def main():
    args = parse_args("QRC level generation")
    t0 = time.perf_counter(); be = get_backend(args.backend, seed=args.seed); rng = np.random.default_rng(args.seed)
    if args.quick:
        n_train, n_test, n_gen, length, seeds, qrc_cfgs = 100, 50, 50, 32, 1, [(2, 3)]
    else:
        n_train, n_test, n_gen, length, seeds, qrc_cfgs = 300, 150, 200, 40, 3, [(1, 1), (2, 3), (3, 3)]
    train = training_set(n_train, rng, length); test = training_set(n_test, rng, length)
    train_stats = evaluate(train[: n_gen], train)
    rows = {}
    def run_model(name, factory, has_nll=True, can_filter=True):
        res = []
        for s in range(seeds):
            r = np.random.default_rng(1000 * args.seed + s)
            m = factory(s); t1 = time.perf_counter(); m.fit(train); t_fit = time.perf_counter() - t1
            t1 = time.perf_counter(); gen = [m.sample(r, length) for _ in range(n_gen)]; t_gen = time.perf_counter() - t1
            ev = evaluate(gen, train); out = {"seed": s, "fit_s": t_fit, "gen_s_per_level": t_gen / n_gen, "unfiltered": ev, "example": render(gen[0])}
            if has_nll:
                out["nll_test"] = m.nll(test); out["nll_train"] = m.nll(train[:n_test])
            if can_filter:
                t1 = time.perf_counter(); genf = [constrained_sample(m, r, length) for _ in range(n_gen)]; out["filtered"] = evaluate(genf, train); out["filter_s_per_level"] = (time.perf_counter() - t1) / n_gen
            res.append(out)
        rows[name] = res
        u = res[0]["unfiltered"]; f = res[0].get("filtered")
        print(f"{name:14s} fit {res[0]['fit_s']:.1f}s | nll={res[0].get('nll_test', float('nan')):.3f} | playable={np.mean([x['unfiltered']['playable'] for x in res]):.2f} JS={u['js_divergence_tiles']:.4f} novel3={u['novel_trigram_frac']:.2f} illegal2={u['illegal_bigram_frac']:.3f} div={u['diversity_hamming']:.2f}"
              + (f" | filtered: JS={f['js_divergence_tiles']:.4f} novel3={f['novel_trigram_frac']:.2f} div={f['diversity_hamming']:.2f} dup={f['duplicate_frac']:.2f}" if f else "") + f" | {res[0]['example']}", flush=True)
    run_model("markov1", lambda s: Markov(1)); run_model("markov2", lambda s: Markov(2)); run_model("markov3", lambda s: Markov(3))
    run_model("wfc2", lambda s: WFC(2), has_nll=False, can_filter=False); run_model("wfc3", lambda s: WFC(3), has_nll=False, can_filter=False)
    for depth, taps in qrc_cfgs:
        run_model(f"esn_taps{taps}", lambda s, taps=taps: ReservoirGenerator(EchoState(taps=taps, seed=s)))
        run_model(f"qrc_d{depth}_taps{taps}", lambda s, depth=depth, taps=taps: ReservoirGenerator(QuantumReservoir(depth=depth, taps=taps, seed=s)))
    # ---------------------------------------------------------------- aggregate
    agg = {"train_reference": {"playable": 1.0, "diversity_hamming": train_stats["diversity_hamming"], "novel_trigram_frac_within_train": train_stats["novel_trigram_frac"]}, "models": {}}
    for name, res in rows.items():
        a = {"n_seeds": len(res), "fit_s": float(np.mean([x["fit_s"] for x in res])), "gen_s_per_level": float(np.mean([x["gen_s_per_level"] for x in res]))}
        for key in ("playable", "js_divergence_tiles", "novel_trigram_frac", "illegal_bigram_frac", "diversity_hamming", "duplicate_frac"):
            vals = [x["unfiltered"][key] for x in res]; mean, lo, hi = bootstrap_ci(vals, seed=args.seed) if len(vals) > 1 else (float(np.mean(vals)),) * 3
            a[f"unfiltered_{key}"] = {"mean": mean, "ci_lo": lo, "ci_hi": hi}
            if "filtered" in res[0]:
                vals = [x["filtered"][key] for x in res]; mean, lo, hi = bootstrap_ci(vals, seed=args.seed) if len(vals) > 1 else (float(np.mean(vals)),) * 3
                a[f"filtered_{key}"] = {"mean": mean, "ci_lo": lo, "ci_hi": hi}
        if "nll_test" in res[0]:
            vals = [x["nll_test"] for x in res]; mean, lo, hi = bootstrap_ci(vals, seed=args.seed) if len(vals) > 1 else (float(np.mean(vals)),) * 3
            a["nll_test"] = {"mean": mean, "ci_lo": lo, "ci_hi": hi}; a["nll_train"] = float(np.mean([x["nll_train"] for x in res]))
        fr = {}
        for x in res:
            for k_, v in x["unfiltered"]["failure_reasons"].items():
                fr[k_] = fr.get(k_, 0) + v
        a["failure_reasons"] = fr
        agg["models"][name] = a
    # ---------------------------------------------------------------- figures
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from pathlib import Path
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    names = list(rows); xs = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].bar(xs, [agg["models"][n]["unfiltered_playable"]["mean"] for n in names]); axes[0].set_ylabel("playable fraction (unfiltered)"); axes[0].set_ylim(0, 1.05)
    axes[1].bar(xs, [agg["models"][n].get("nll_test", {"mean": np.nan})["mean"] for n in names]); axes[1].set_ylabel("held-out NLL per column (nats)")
    axes[2].bar(xs - 0.2, [agg["models"][n]["unfiltered_novel_trigram_frac"]["mean"] for n in names], 0.4, label="novel 3-grams")
    axes[2].bar(xs + 0.2, [agg["models"][n]["unfiltered_illegal_bigram_frac"]["mean"] for n in names], 0.4, label="illegal 2-grams"); axes[2].legend(fontsize=8)
    for ax in axes:
        ax.set_xticks(xs); ax.set_xticklabels(names, rotation=45, fontsize=7); ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(out / "generation_metrics.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for n in names:
        if "filtered_js_divergence_tiles" in agg["models"][n]:
            ax.scatter(agg["models"][n]["filtered_novel_trigram_frac"]["mean"], agg["models"][n]["filtered_js_divergence_tiles"]["mean"], label=n)
    ax.set_xlabel("novel 3-gram fraction (filtered, all playable)"); ax.set_ylabel("JS divergence of tile histogram to training"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "filtered_fidelity_novelty.png", dpi=150); plt.close(fig)
    write_results(args.out, {"n_train": n_train, "n_test": n_test, "n_gen": n_gen, "length": length, "seeds": seeds, "qrc_configs": qrc_cfgs, "K": K},
                  agg, be.name, args.seed, t0, extra={"per_seed": {n: [{k: v for k, v in x.items()} for x in res] for n, res in rows.items()}})


if __name__ == "__main__":
    main()
