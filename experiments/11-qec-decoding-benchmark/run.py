"""Surface-code syndrome decoding as a tabular ML benchmark. See README.

Usage: uv run python run.py [--quick] [--seed N] [--out results]

Note on --backend: this experiment bypasses qcore's backend abstraction entirely (it uses Stim
directly for circuit generation and detector sampling — see src/qec_tabular/data.py for why),
so --backend is accepted for CLI-contract consistency with other experiments but unused.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from qec_tabular.common import parse_args, write_results
from qec_tabular.data import npz_path, sample_dataset, save_dataset_npz
from qec_tabular.decoders import fit_predict_hgb, run_decoders
from qec_tabular.metrics import score_decoder
from qec_tabular.plots import plot_ler_vs_p, plot_learning_curve, plot_time_per_sample


def main():
    args = parse_args("Surface-code syndrome decoding as a tabular ML benchmark")
    t0 = time.perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.quick:
        d_values = [3]
        p_values = [0.001, 0.005]
        n_train, n_test = 5000, 2000
        lc_n_values = [200, 1000, 2500, 5000]
    else:
        d_values = [3, 5]
        p_values = [0.001, 0.003, 0.005, 0.01]
        n_train, n_test = 50_000, 20_000
        lc_n_values = [1000, 5000, 20_000, 50_000]
    lc_d, lc_p = 3, 0.005

    per_combo: dict[str, dict] = {}
    datasets: dict[tuple[int, float], dict] = {}

    for d in d_values:
        for p in p_values:
            print(f"=== d={d} p={p} (n_train={n_train}, n_test={n_test}) ===", flush=True)
            data = sample_dataset(d, p, n_train, n_test, seed=args.seed)
            save_dataset_npz(npz_path(out, d, p), data)
            datasets[(d, p)] = data

            decoder_out = run_decoders(
                data["circuit"], data["det_train"], data["obs_train"], data["det_test"], data["obs_test"],
                seed=args.seed,
            )
            decoders_metrics = {}
            for name, res in decoder_out.items():
                m = score_decoder(data["obs_test"], res["pred"], seed=args.seed)
                m["train_time_s"] = res["train_time_s"]
                m["decode_time_per_sample_s"] = res["decode_time_per_sample_s"]
                decoders_metrics[name] = m
                print(
                    f"  {name:10s} LER={m['ler']:.4f} [{m['ler_ci_lo']:.4f},{m['ler_ci_hi']:.4f}] "
                    f"bal_acc={m['balanced_accuracy']:.3f} mcc={m['mcc']:.3f} "
                    f"train={1000 * m['train_time_s']:.1f}ms decode/sample={1e6 * m['decode_time_per_sample_s']:.2f}us",
                    flush=True,
                )
            per_combo[f"d={d},p={p}"] = {
                "d": d,
                "p": p,
                "n_det": data["n_det"],
                "n_train": n_train,
                "n_test": n_test,
                "class_balance_train": float(data["obs_train"].mean()),
                "class_balance_test": float(data["obs_test"].mean()),
                "decoders": decoders_metrics,
            }

    # Learning curve: gradient boosting LER vs N_train at fixed (d, p), reusing that combo's
    # already-sampled test set and sub-sampling its training set (same physics throughout).
    print(f"=== learning curve: HGB at d={lc_d} p={lc_p} ===", flush=True)
    base = datasets[(lc_d, lc_p)]
    rng = np.random.default_rng(args.seed)
    lc = {"d": lc_d, "p": lc_p, "n_values": [], "ler": [], "ler_ci_lo": [], "ler_ci_hi": []}
    for n in lc_n_values:
        n_eff = min(n, len(base["obs_train"]))
        idx = rng.choice(len(base["obs_train"]), size=n_eff, replace=False)
        res = fit_predict_hgb(base["det_train"][idx], base["obs_train"][idx], base["det_test"], seed=args.seed)
        m = score_decoder(base["obs_test"], res["pred"], seed=args.seed)
        lc["n_values"].append(n_eff)
        lc["ler"].append(m["ler"])
        lc["ler_ci_lo"].append(m["ler_ci_lo"])
        lc["ler_ci_hi"].append(m["ler_ci_hi"])
        print(f"  N_train={n_eff:6d} LER={m['ler']:.4f} [{m['ler_ci_lo']:.4f},{m['ler_ci_hi']:.4f}]", flush=True)

    plot_ler_vs_p(per_combo, out / "ler_vs_p.png")
    plot_learning_curve(lc, out / "learning_curve.png")
    plot_time_per_sample(per_combo, out / "time_per_sample.png")

    write_results(
        out,
        config={
            "d_values": d_values,
            "p_values": p_values,
            "n_train": n_train,
            "n_test": n_test,
            "rounds": "d (rounds = distance)",
            "quick": args.quick,
            "knn_train_cap": 20_000,
            "mlp_hidden_layers": [128, 128],
            "hgb_max_iter": 200,
            "learning_curve": {"d": lc_d, "p": lc_p, "n_values": lc_n_values},
            "circuit_family": "surface_code:rotated_memory_z (Stim)",
            "note": "Stim used directly; qcore.Circuit IR has no detector/observable annotations (see README).",
        },
        metrics={"per_combo": per_combo, "learning_curve": lc},
        backend="stim-direct",
        seed=args.seed,
        t0=t0,
    )


if __name__ == "__main__":
    main()
