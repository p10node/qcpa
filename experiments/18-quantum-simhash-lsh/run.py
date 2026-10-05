"""Quantum-inspired SimHash: LSH from the signs of random Pauli expectations. See README.md.

`uv run python run.py [--quick] [--backend X] [--seed N] [--out results]`
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from qcore import get_backend

from qsimhash.common import parse_args, write_results
from qsimhash.feature_maps import FEATURE_MAPS, feature_map_configs, scale_to_angles
from qsimhash.hashing import (
    expvals_batched, paulis_to_hamiltonians, quantum_hash_matrix, random_pauli_strings,
)
from qsimhash.classical_lsh import charikar_bits, charikar_theory, rff_bits
from qsimhash.lsh import evaluate_index
from qsimhash.data import angle_pair, digits_dataset, mixture_of_gaussians, pca_to_n
from qsimhash.kernels import geometric_difference, implied_kernel_from_bits, kernel_alignment, target_kernels
from qsimhash.metrics import bit_balance, bit_correlation_matrix, collision_curve, local_slope, true_neighbor_sets
from qsimhash import plotting


# --------------------------------------------------------------------------------- Q1
def collision_hits_for_config(be, rng, n, map_name, reps, weight, gamma, theta_bins, pairs_per_bin):
    fmap = FEATURE_MAPS[map_name]
    hits_per_bin = []
    for theta in theta_bins:
        hits = np.zeros(pairs_per_bin, dtype=np.int8)
        for t in range(pairs_per_bin):
            u, y = angle_pair(n, float(theta), rng)
            au, ay = scale_to_angles(u, gamma), scale_to_angles(y, gamma)
            ps = random_pauli_strings(n, 1, weight, rng)
            Hs = paulis_to_hamiltonians(ps)
            vu = be.expvals(fmap(au, reps=reps), Hs)[0]
            vy = be.expvals(fmap(ay, reps=reps), Hs)[0]
            hits[t] = 1 if (vu >= 0.0) == (vy >= 0.0) else 0
        hits_per_bin.append(hits)
    return hits_per_bin


def run_locality_sensitivity(be, rng, n0, n_list, theta_bins, pairs_per_bin):
    map0, reps0, w0, gamma0 = "ry_cz", 1, 1, 1.0
    curves: dict[str, dict] = {"vary_n": {}, "vary_map": {}, "vary_weight": {}, "vary_gamma": {}}
    slopes: dict[str, dict] = {"vary_n": {}, "vary_map": {}, "vary_weight": {}, "vary_gamma": {}}
    lookup: dict[str, tuple] = {}

    for n in n_list:
        label = f"n={n}"
        hits = collision_hits_for_config(be, rng, n, map0, reps0, w0, gamma0, theta_bins, pairs_per_bin)
        c = collision_curve(theta_bins, hits)
        curves["vary_n"][label] = c
        slopes["vary_n"][label] = local_slope(theta_bins, c["p_mean"])
        lookup[("vary_n", label)] = (n, map0, reps0, w0, gamma0)

    for map_name, reps in feature_map_configs():
        label = f"{map_name} r={reps}"
        hits = collision_hits_for_config(be, rng, n0, map_name, reps, w0, gamma0, theta_bins, pairs_per_bin)
        c = collision_curve(theta_bins, hits)
        curves["vary_map"][label] = c
        slopes["vary_map"][label] = local_slope(theta_bins, c["p_mean"])
        lookup[("vary_map", label)] = (n0, map_name, reps, w0, gamma0)

    for w in (1, 2, 3):
        label = f"w={w}"
        hits = collision_hits_for_config(be, rng, n0, map0, reps0, w, gamma0, theta_bins, pairs_per_bin)
        c = collision_curve(theta_bins, hits)
        curves["vary_weight"][label] = c
        slopes["vary_weight"][label] = local_slope(theta_bins, c["p_mean"])
        lookup[("vary_weight", label)] = (n0, map0, reps0, w, gamma0)

    for gamma in (0.5, 1.0, 1.5):
        label = f"gamma={gamma}"
        hits = collision_hits_for_config(be, rng, n0, map0, reps0, w0, gamma, theta_bins, pairs_per_bin)
        c = collision_curve(theta_bins, hits)
        curves["vary_gamma"][label] = c
        slopes["vary_gamma"][label] = local_slope(theta_bins, c["p_mean"])
        lookup[("vary_gamma", label)] = (n0, map0, reps0, w0, gamma)

    # representative config for Q2/Q3: closest local slope (near theta=0) to Charikar's exact
    # slope of -1 (in p vs theta/pi), restricted to panels that share n0 (vary_map/weight/gamma).
    best_key, best_gap = None, math.inf
    for panel in ("vary_map", "vary_weight", "vary_gamma"):
        for label, s in slopes[panel].items():
            gap = abs(s - (-1.0))
            if gap < best_gap:
                best_gap, best_key = gap, (panel, label)
    rep_n, rep_map, rep_reps, rep_w, rep_gamma = lookup[best_key]
    representative = {
        "panel": best_key[0], "label": best_key[1], "n_qubits": rep_n, "feature_map": rep_map,
        "reps": rep_reps, "weight": rep_w, "gamma": rep_gamma, "slope": slopes[best_key[0]][best_key[1]],
    }
    return curves, slopes, representative


# --------------------------------------------------------------------------------- data prep
def prep_vectors(X_raw, n_qubits, seed):
    Xp, pca = pca_to_n(X_raw, n_qubits, seed=seed)
    Xs = StandardScaler().fit_transform(Xp)
    return Xs, pca


def angles_from_standardized(Xs, gamma, clip=3.0):
    Xc = np.clip(Xs / clip, -1.0, 1.0)
    return scale_to_angles(Xc, gamma)


# --------------------------------------------------------------------------------- Q2
def run_ann_benchmark(be, rng, seed, n_qubits, rep, K_list, L_list, n_queries, quick):
    pool_size = max(K_list) * max(L_list)
    pauli_pool = random_pauli_strings(n_qubits, pool_size, rep["weight"], rng)
    fmap = FEATURE_MAPS[rep["feature_map"]]

    if quick:
        Xm, _ = mixture_of_gaussians(1000, d=50, n_components=10, seed=seed)
        Xd, _ = digits_dataset(n_points=350, seed=seed)
    else:
        Xm, _ = mixture_of_gaussians(5000, d=50, n_components=12, seed=seed)
        Xd, _ = digits_dataset(n_points=None, seed=seed)
    datasets = {"gaussian_mixture": Xm, "digits": Xd}

    rows, diag = [], {}
    for name, Xraw in datasets.items():
        Xs, pca = prep_vectors(Xraw, n_qubits, seed)
        angles = angles_from_standardized(Xs, rep["gamma"])

        t0 = time.perf_counter()
        bits_q, _ = quantum_hash_matrix(be, fmap, angles, rep["reps"], pauli_pool)
        t_enc_q = time.perf_counter() - t0

        t0 = time.perf_counter()
        bits_c, _ = charikar_bits(Xs, pool_size, rng)
        t_enc_c = time.perf_counter() - t0

        t0 = time.perf_counter()
        bits_r, _ = rff_bits(Xs, pool_size, rng, gamma=1.0)
        t_enc_r = time.perf_counter() - t0

        N = len(Xs)
        nq = min(n_queries, N - 1)
        query_idx = rng.choice(N, size=nq, replace=False)
        true_sets = true_neighbor_sets(Xs, query_idx, k=10)

        for fam, bits, tenc in (("quantum", bits_q, t_enc_q), ("charikar", bits_c, t_enc_c), ("rff", bits_r, t_enc_r)):
            for K in K_list:
                for L in L_list:
                    res = evaluate_index(bits, K, L, query_idx, true_sets)
                    res.update({"family": fam, "dataset": name, "encode_time_s": tenc})
                    rows.append(res)

        nb = min(16, pool_size)
        diag[name] = {
            "n_points": N,
            "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "bit_balance_quantum": bit_balance(bits_q[:, :nb]).tolist(),
            "bit_corr_quantum": bit_correlation_matrix(bits_q[:, :nb]).tolist(),
            "bit_balance_charikar": bit_balance(bits_c[:, :nb]).tolist(),
            "bit_corr_charikar": bit_correlation_matrix(bits_c[:, :nb]).tolist(),
        }
    return rows, diag


# --------------------------------------------------------------------------------- Q3
def run_kernel_comparison(be, rng, seed, n_qubits, rep, quick):
    m = 100 if quick else 220
    pool = 192 if quick else 256
    pauli_pool = random_pauli_strings(n_qubits, pool, rep["weight"], rng)
    fmap = FEATURE_MAPS[rep["feature_map"]]

    Xm_full, _ = mixture_of_gaussians(max(m, 300), d=50, n_components=10, seed=seed)
    Xm = Xm_full[rng.choice(len(Xm_full), m, replace=False)]
    Xd_full, _ = digits_dataset(n_points=None, seed=seed)
    Xd = Xd_full[rng.choice(len(Xd_full), m, replace=False)]
    datasets = {"gaussian_mixture": Xm, "digits": Xd}

    rows = []
    for name, Xraw in datasets.items():
        Xs, _ = prep_vectors(Xraw, n_qubits, seed)
        angles = angles_from_standardized(Xs, rep["gamma"])
        bits_q, _ = quantum_hash_matrix(be, fmap, angles, rep["reps"], pauli_pool)
        bits_c, _ = charikar_bits(Xs, pool, rng)
        bits_r, _ = rff_bits(Xs, pool, rng, gamma=1.0)
        Kq, Kc, Kr = (implied_kernel_from_bits(b) for b in (bits_q, bits_c, bits_r))
        targets = target_kernels(Xs)
        for kname, K in (("quantum", Kq), ("charikar", Kc), ("rff", Kr)):
            rows.append({
                "dataset": name, "kernel": kname,
                "alignment_cosine": kernel_alignment(K, targets["cosine"]),
                "alignment_rbf": kernel_alignment(K, targets["rbf"]),
                "g_vs_rbf": geometric_difference(targets["rbf"], K),
            })
    return rows


# --------------------------------------------------------------------------------- Q4
def run_classical_simulability_check(be, rng, n=4, n_points=6):
    fmap = FEATURE_MAPS["ry_cz"]  # reps=0 -> literal product state
    xs = rng.uniform(0.05, math.pi - 0.05, size=(n_points, n))
    ps = random_pauli_strings(n, 8, 1, rng)
    Hs = paulis_to_hamiltonians(ps)
    max_err, checks = 0.0, 0
    for x in xs:
        v = be.expvals(fmap(x, reps=0), Hs)
        for val, s in zip(v, ps):
            q = next(i for i, ch in enumerate(s) if ch != "I")
            letter = s[q]
            closed = math.cos(x[q]) if letter == "Z" else (math.sin(x[q]) if letter == "X" else 0.0)
            max_err = max(max_err, abs(val - closed))
            checks += 1
    return {"max_abs_error_vs_closed_form": max_err, "n_checks": checks,
            "note": "weight-1 hash bit of a product-state RY map is sign(cos x_k) (Z), "
                    "sign(sin x_k) (X), or the constant +1 (Y, since <Y>=0 for a real-amplitude "
                    "RY state) -- a closed-form function of one classical feature, no simulation "
                    "needed (Huang et al. arXiv:2011.01938, projected features)."}


# --------------------------------------------------------------------------------- main
def main():
    args = parse_args("Quantum-inspired SimHash: LSH from signs of random Pauli expectations")
    t0 = time.perf_counter()
    backend_name = args.backend or "numpy"  # many small circuits: numpy avoids per-circuit
    be = get_backend(backend_name, seed=args.seed)  # transpilation overhead of e.g. aer (see README Setup)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    if args.quick:
        n0, n_list = 6, [6]
        bins, pairs_per_bin = 6, 25
        K_list, L_list, n_queries = [8, 16], [1, 4], 15
    else:
        n0, n_list = 8, [6, 8, 10, 12]
        bins, pairs_per_bin = 10, 200
        K_list, L_list, n_queries = [8, 16, 32], [1, 4, 16], 150

    theta_bins = np.linspace(0.0, math.pi, bins)

    print("Q1: locality-sensitivity sweep (collision probability vs angle)...", flush=True)
    curves, slopes, representative = run_locality_sensitivity(be, rng, n0, n_list, theta_bins, pairs_per_bin)
    print(f"  representative config for Q2/Q3: {representative}", flush=True)

    print("Q2: ANN benchmark (mixture-of-Gaussians, digits)...", flush=True)
    ann_rows, ann_diag = run_ann_benchmark(be, rng, args.seed, representative["n_qubits"], representative,
                                            K_list, L_list, n_queries, args.quick)

    print("Q3: implied-kernel comparison...", flush=True)
    kernel_rows = run_kernel_comparison(be, rng, args.seed, representative["n_qubits"], representative, args.quick)

    print("Q4: classical-simulability check (weight-1, product state)...", flush=True)
    q4 = run_classical_simulability_check(be, rng)

    print("plotting...", flush=True)
    plotting.plot_collision_curves(curves, out / "collision_probability.png")
    plotting.plot_recall_vs_candidates(ann_rows, out / "recall_vs_candidates.png")
    ds0 = "gaussian_mixture"
    plotting.plot_bit_correlation(np.array(ann_diag[ds0]["bit_corr_quantum"]),
                                   np.array(ann_diag[ds0]["bit_corr_charikar"]),
                                   out / "bit_correlation.png")
    plotting.plot_kernel_comparison(kernel_rows, out / "kernel_comparison.png")

    config = {
        "n0": n0, "n_list": n_list, "theta_bins": bins, "pairs_per_bin": pairs_per_bin,
        "K_list": K_list, "L_list": L_list, "n_queries": n_queries,
        "feature_maps": feature_map_configs(), "backend_name": backend_name,
    }
    metrics = {
        "collision_curves": curves,
        "collision_local_slopes": slopes,
        "charikar_theory_slope": -1.0,
        "representative_config": representative,
        "ann_benchmark": ann_rows,
        "ann_diagnostics": ann_diag,
        "kernel_comparison": kernel_rows,
        "q4_classical_simulability_check": q4,
    }
    write_results(out, config, metrics, be.name, args.seed, t0)
    print(f"done in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
