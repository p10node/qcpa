"""QEC decoders head to head: MWPM vs BP vs BP+OSD vs exact minimum-weight ILP. See README.

Usage: uv run python run.py [--quick] [--seed N] [--out results]

--backend is accepted for CLI-contract consistency but unused: the experiment needs Stim's
detector-error-model machinery and real decoders (PyMatching, ldpc, HiGHS), none of which qcore
provides (contract rule 3 exception, see README).
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from qec_decoders import plots
from qec_decoders.benchmark import (bp_iteration_ablation, bp_variant_study, circuit_point, circuit_sectors,
                                    code_capacity_point, css_distance_ilp, ilp_size_probe, instance_seed, Sector)
from qec_decoders.codes import css_code, sample_code_capacity
from qec_decoders.common import parse_args, write_results
from qec_decoders.decoders import DEFAULT_MAX_ITER, DEFAULT_OSD_ORDER, MS_SCALING
from qec_decoders.stats import crossing_bootstrap, crossing_point

P_CIRCUIT = [1e-3, 2e-3, 3e-3, 5e-3, 7e-3, 1e-2]
P_CAPACITY = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12]

COMMON = dict(target_failures=100, budget_s=300.0, random_shots=5_000, max_iter=DEFAULT_MAX_ITER, osd_order=DEFAULT_OSD_ORDER,
              ilp_time_limit=10.0)
FULL = {
    "surface": dict(ds=[3, 5, 7], ps=P_CIRCUIT, shots=20_000, cap_bp={3: 20_000, 5: 5_000, 7: 1_000},
                    ilp_ds=[3, 5], cap_ilp={3: 2_000, 5: 500}, time_n=300, time_t=2.0, time_ilp_n=50),
    "repetition": dict(ds=[3, 5, 7, 9], ps=P_CIRCUIT, shots=20_000, cap_bp={3: 20_000, 5: 20_000, 7: 20_000, 9: 20_000},
                       ilp_ds=[], cap_ilp=0, time_n=300, time_t=1.0, time_ilp_n=0),
    "bb": dict(codes=["bb72", "bb108", "bb144"], ps=P_CAPACITY, shots=20_000, cap_bp=20_000, ilp_codes=["bb72"],
               cap_ilp=2_000, time_n=300, time_t=1.0, time_ilp_n=50),
    "ablation": dict(iters=[10, 30, 50, 100], surface=(5, 5e-3, 1_000), bb=("bb144", 0.05, 2_000)),
    "ilp_probe": dict(surface=[(3, 20), (5, 20), (7, 10)], p_surface=5e-3, bb=[("bb72", 20), ("bb108", 20), ("bb144", 20)],
                      p_bb=0.05, time_limit=10.0),
    "distance": [("bb72", "all", 30.0), ("bb108", [0], 20.0), ("bb144", [0], 20.0)],
    "bp_variants": dict(surface=[(3, 1e-3, 20_000, True), (3, 5e-3, 20_000, False), (5, 3e-3, 3_000, False)],
                        bb=[("bb144", 0.05, 5_000)]),
}
QUICK = {
    "surface": dict(ds=[3, 5], ps=[3e-3, 1e-2], shots=2_000, cap_bp={3: 2_000, 5: 300}, ilp_ds=[3], cap_ilp=200,
                    time_n=30, time_t=0.2, time_ilp_n=5),
    "repetition": dict(ds=[3, 5], ps=[3e-3, 1e-2], shots=2_000, cap_bp={3: 2_000, 5: 2_000}, ilp_ds=[], cap_ilp=0,
                       time_n=30, time_t=0.2, time_ilp_n=0),
    "bb": dict(codes=["bb72", "bb144"], ps=[0.03, 0.08], shots=2_000, cap_bp=2_000, ilp_codes=["bb72"], cap_ilp=100,
               time_n=30, time_t=0.2, time_ilp_n=5),
    "ablation": dict(iters=[10, 50], surface=(3, 5e-3, 200), bb=("bb72", 0.05, 200)),
    "ilp_probe": dict(surface=[(3, 5), (5, 3)], p_surface=5e-3, bb=[("bb72", 5)], p_bb=0.05, time_limit=5.0),
    "distance": [("bb72", [0], 10.0)],
    "bp_variants": dict(surface=[(3, 1e-3, 2_000, True)], bb=[("bb72", 0.05, 300)]),
}
DEC_ORDER = ["mwpm", "mwpm_corr", "bposd_cs", "bposd0", "bp_ms", "bp_ps", "ilp", "none", "random"]


def point_cfg(fc: dict, size) -> dict:
    cap = fc["cap_bp"][size] if isinstance(fc["cap_bp"], dict) else fc["cap_bp"]
    cap_ilp = fc["cap_ilp"].get(size, 0) if isinstance(fc["cap_ilp"], dict) else fc["cap_ilp"]
    return {**COMMON, "shots": fc["shots"], "cap_bp": cap, "cap_ps": cap, "cap_ilp": cap_ilp,
            "time_n": fc["time_n"], "time_t": fc["time_t"], "time_ilp_n": fc["time_ilp_n"],
            "ilp_ds": fc.get("ilp_ds", []), "ilp_codes": fc.get("ilp_codes", [])}


def log_point(tag: str, r: dict) -> None:
    parts = []
    for d in DEC_ORDER:
        m = r["decoders"].get(d)
        if m is not None:
            parts.append(f"{d}={m['ler']:.2e}({m['failures']}/{m['shots']})")
    print(f"{tag:28s} " + " ".join(parts) + f"  [{r['point_wall_s']:.1f}s]", flush=True)


def thresholds(fam: dict, decoders: list[str], seed: int, pairs=None) -> dict:
    keys = list(fam)
    if pairs is None:
        pairs = list(zip(keys[:-1], keys[1:]))
    pairs = [(a, b) for a, b in pairs if a in fam and b in fam]
    out = {}
    for dec in decoders:
        for k1, k2 in pairs:
            ps = sorted(set(fam[k1]) & set(fam[k2]), key=float)
            m1 = [fam[k1][p]["decoders"].get(dec) for p in ps]
            m2 = [fam[k2][p]["decoders"].get(dec) for p in ps]
            if any(m is None for m in m1 + m2):
                continue
            pf = [float(p) for p in ps]
            pc, br, note = crossing_point(pf, [m["ler"] for m in m1], [m["ler"] for m in m2])
            bs = crossing_bootstrap(pf, [m["failures"] for m in m1], [m["shots"] for m in m1],
                                    [m["failures"] for m in m2], [m["shots"] for m in m2], reps=1000,
                                    seed=instance_seed(seed, dec, k1, k2))
            out[f"{dec}:{k1}->{k2}"] = {"decoder": dec, "small": k1, "large": k2, "p_cross": pc, "bracket": br,
                                        "note": note, "bootstrap": bs}
    return out


def make_outputs(M: dict, thr: dict, out: Path, quick: bool) -> None:
    """CSV table and all figures from the metrics dict (also used by --plots-only)."""
    rows = []
    for fam in ("surface", "repetition", "bb"):
        for size, pts in M[fam].items():
            for p, r in pts.items():
                for dec in DEC_ORDER:
                    m = r["decoders"].get(dec)
                    if m is None:
                        continue
                    tm = r["timing"].get(dec, {}).get("us_per_shot")
                    rows.append([fam, size, p, dec, m["shots"], m["failures"], f"{m['ler']:.6g}", f"{m['ci_lo']:.6g}",
                                 f"{m['ci_hi']:.6g}", f"{m['ler_seed_mean']:.6g}", f"{m['ler_seed_std']:.3g}",
                                 "" if tm is None else f"{tm:.4g}"])
    with open(out / "ler_table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "size", "p", "decoder", "shots", "failures", "ler", "ci_lo", "ci_hi", "ler_seed_mean",
                    "ler_seed_std", "us_per_shot"])
        w.writerows(rows)

    plots.plot_ler_vs_p(M["surface"], "Rotated surface code, circuit-level noise, rounds = d",
                        "physical error rate p", out / "ler_vs_p_surface.png")
    plots.plot_ler_vs_p(M["repetition"], "Repetition code, circuit-level noise, rounds = d",
                        "physical error rate p", out / "ler_vs_p_repetition.png")
    plots.plot_ler_vs_p(M["bb"], "Bivariate-bicycle codes, code capacity (independent X and Z flips)",
                        "physical error rate p (per qubit, per Pauli type)", out / "ler_vs_p_bb.png")
    p_rep_c = "0.005" if not quick else "0.003"
    p_rep_b = "0.05" if not quick else "0.03"
    trows = [(f"surface {k} p={p_rep_c}", v[p_rep_c]["timing"]) for k, v in M["surface"].items() if p_rep_c in v]
    trows += [(f"rep. {k} p={p_rep_c}", v[p_rep_c]["timing"]) for k, v in M["repetition"].items() if p_rep_c in v]
    trows += [(f"BB {k} p={p_rep_b}", v[p_rep_b]["timing"]) for k, v in M["bb"].items() if p_rep_b in v]
    plots.plot_time_per_shot(trows, out / "time_per_shot.png")

    def curves(fam, dec):
        cv = {}
        for size, pts in M[fam].items():
            ps = sorted(pts, key=float)
            ms = [pts[p]["decoders"][dec] for p in ps]
            cv[size] = ([float(p) for p in ps], [m["ler"] for m in ms], [m["ci_lo"] for m in ms], [m["ci_hi"] for m in ms])
        return cv

    def crossings(fam, dec):
        return [(f"{v['small']}/{v['large']}", v["p_cross"], v["bootstrap"]["ci_lo"], v["bootstrap"]["ci_hi"])
                for v in thr[fam].values() if v["decoder"] == dec]

    plots.plot_thresholds([
        {"title": "surface code, MWPM", "curves": curves("surface", "mwpm"), "crossings": crossings("surface", "mwpm"), "xlabel": "p"},
        {"title": "surface code, correlated MWPM", "curves": curves("surface", "mwpm_corr"), "crossings": crossings("surface", "mwpm_corr"), "xlabel": "p"},
        {"title": "surface code, BP+OSD-CS7", "curves": curves("surface", "bposd_cs"), "crossings": crossings("surface", "bposd_cs"), "xlabel": "p"},
        {"title": "BB codes, BP+OSD-CS7 (code capacity)", "curves": curves("bb", "bposd_cs"), "crossings": crossings("bb", "bposd_cs"), "xlabel": "p"},
    ], out / "threshold_crossing.png")

    gap_panels = []
    for fam, size, lab in (("surface", "d=3", "surface d=3, circuit-level DEM"),
                           ("surface", "d=5", "surface d=5, circuit-level DEM"),
                           ("bb", next(iter(M["bb"])), f"BB {next(iter(M['bb']))}, code capacity")):
        pts = M[fam].get(size, {})
        ps = [p for p in sorted(pts, key=float) if pts[p]["gap_to_ilp"]]
        if not ps:
            continue
        ser, labels = {}, {}
        for dec in ("bposd_cs", "bposd0"):
            ser[dec] = [pts[p]["gap_to_ilp"][dec]["frac_weight_above_optimum"] for p in ps]
            labels[dec] = plots.LABEL[dec] + ": heavier than optimum"
        if fam == "surface":
            ser["mwpm"] = [pts[p]["gap_to_ilp"]["mwpm"]["frac_prediction_differs"] for p in ps]
            labels["mwpm"] = "MWPM: predicted flip ≠ ILP's"
            ser["mwpm_corr"] = [pts[p]["gap_to_ilp"]["mwpm_corr"]["frac_prediction_differs"] for p in ps]
            labels["mwpm_corr"] = "corr. MWPM: predicted flip ≠ ILP's"
        gap_panels.append({"title": lab, "p": [float(p) for p in ps],
                           "series": ser, "labels": labels, "xlabel": "p"})
    if gap_panels:
        plots.plot_gap(gap_panels, out / "gap_to_ilp.png")


def main():
    args = parse_args("QEC decoder benchmark: MWPM vs BP vs BP+OSD vs exact ILP",
                      lambda ap: ap.add_argument("--plots-only", action="store_true",
                                                 help="regenerate CSV + figures from <out>/results.json"))
    t0 = time.perf_counter()
    if args.plots_only:
        payload = json.loads((Path(args.out) / "results.json").read_text())
        make_outputs(payload["metrics"], payload["metrics"]["thresholds"], Path(args.out), payload["config"]["quick"])
        return
    C = QUICK if args.quick else FULL
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    M: dict = {"surface": {}, "repetition": {}, "bb": {}}
    phase_wall = {}

    for family in ("surface", "repetition"):
        tf = time.perf_counter()
        fc = C[family]
        for d in fc["ds"]:
            M[family][f"d={d}"] = {}
            for p in fc["ps"]:
                r = circuit_point(family, d, p, point_cfg(fc, d), args.seed)
                M[family][f"d={d}"][str(p)] = r
                log_point(f"{family} d={d} p={p}", r)
        phase_wall[family] = round(time.perf_counter() - tf, 1)

    tf = time.perf_counter()
    fc = C["bb"]
    codes = {name: css_code(name) for name in fc["codes"]}
    for name, code in codes.items():
        key = f"[[{code.n},{code.k},{code.d_claimed}]]"
        M["bb"][key] = {}
        for p in fc["ps"]:
            r = code_capacity_point(code, p, point_cfg(fc, name), args.seed)
            M["bb"][key][str(p)] = r
            log_point(f"{name} p={p}", r)
    phase_wall["bb"] = round(time.perf_counter() - tf, 1)

    # thresholds / crossings
    thr = {"surface": thresholds(M["surface"], ["mwpm", "mwpm_corr", "bposd_cs", "bposd0", "bp_ms", "bp_ps"], args.seed),
           "repetition": thresholds(M["repetition"], ["mwpm", "mwpm_corr", "bposd_cs"], args.seed),
           "bb": thresholds(M["bb"], ["bposd_cs", "bposd0", "bp_ms", "bp_ps"], args.seed,
                            pairs=[("[[72,12,6]]", "[[144,12,12]]"), ("[[72,12,6]]", "[[108,8,10]]"),
                                   ("[[108,8,10]]", "[[144,12,12]]")])}
    for fam, t in thr.items():
        for k, v in t.items():
            print(f"crossing {fam} {k}: {v['p_cross']} {v['bracket']} ({v['note']}) boot={v['bootstrap']}", flush=True)

    # BP iteration-budget ablation (same shots, all iteration counts)
    tf = time.perf_counter()
    ab = C["ablation"]
    d_ab, p_ab, n_ab = ab["surface"]
    secs, _ = circuit_sectors("surface", d_ab, p_ab, n_ab, instance_seed(args.seed, "ablation", d_ab, p_ab))
    abl = {"surface": {"d": d_ab, "p": p_ab, "by_iter": bp_iteration_ablation(secs, ab["iters"], n_ab, DEFAULT_OSD_ORDER)}}
    name, p_bb, n_bb = ab["bb"]
    code = codes.get(name) or css_code(name)
    (sX, oX), (sZ, oZ) = sample_code_capacity(code, p_bb, n_bb, instance_seed(args.seed, "ablation", name, p_bb))
    pri = np.full(code.n, p_bb)
    secs = [Sector(code.HZ, code.LZ, pri, sX, oX), Sector(code.HX, code.LX, pri, sZ, oZ)]
    abl["bb"] = {"code": name, "p": p_bb, "by_iter": bp_iteration_ablation(secs, ab["iters"], n_bb, DEFAULT_OSD_ORDER)}
    phase_wall["ablation"] = round(time.perf_counter() - tf, 1)
    print("ablation", abl, flush=True)

    # BP flavour inside BP+OSD-CS (min-sum scaling, product-sum, serial schedule) on identical shots
    tf = time.perf_counter()
    bv = {}
    for d, p, n, ref in C["bp_variants"]["surface"]:
        secs, mws = circuit_sectors("surface", d, p, n, instance_seed(args.seed, "bp-variants", d, p))
        bv[f"surface d={d} p={p}"] = bp_variant_study(secs, n, mwpms=mws, ilp_ref=ref)
        print("bp variants", d, p, bv[f"surface d={d} p={p}"], flush=True)
    for name, p, n in C["bp_variants"]["bb"]:
        code = codes.get(name) or css_code(name)
        (sX, oX), (sZ, oZ) = sample_code_capacity(code, p, n, instance_seed(args.seed, "bp-variants", name, p))
        pri = np.full(code.n, p)
        secs = [Sector(code.HZ, code.LZ, pri, sX, oX), Sector(code.HX, code.LX, pri, sZ, oZ)]
        bv[f"{name} p={p}"] = bp_variant_study(secs, n)
        print("bp variants", name, p, bv[f"{name} p={p}"], flush=True)
    phase_wall["bp_variants"] = round(time.perf_counter() - tf, 1)

    # exact-solver size limit: ILP time per non-trivial syndrome vs instance size
    tf = time.perf_counter()
    pr = C["ilp_probe"]
    probe = {}
    for d, n_solves in pr["surface"]:
        secs, _ = circuit_sectors("surface", d, pr["p_surface"], 2_000, instance_seed(args.seed, "ilp-probe", d))
        probe[f"surface d={d} p={pr['p_surface']}"] = ilp_size_probe(secs, n_solves, pr["time_limit"])
        print("ilp probe", d, probe[f"surface d={d} p={pr['p_surface']}"], flush=True)
    for name, n_solves in pr["bb"]:
        code = codes.get(name) or css_code(name)
        (sX, oX), _ = sample_code_capacity(code, pr["p_bb"], 500, instance_seed(args.seed, "ilp-probe", name))
        secs = [Sector(code.HZ, code.LZ, np.full(code.n, pr["p_bb"]), sX, oX)]
        probe[f"{name} p={pr['p_bb']}"] = ilp_size_probe(secs, n_solves, pr["time_limit"])
        print("ilp probe", name, probe[f"{name} p={pr['p_bb']}"], flush=True)
    phase_wall["ilp_probe"] = round(time.perf_counter() - tf, 1)

    # code distance by ILP (checks the cited [[n,k,d]])
    tf = time.perf_counter()
    dist = {}
    for name, which, tl in C["distance"]:
        code = codes.get(name) or css_code(name)
        logicals = list(range(code.k)) if which == "all" else which
        dist[name] = css_distance_ilp(code, logicals, tl)
        print("distance", name, {k: v for k, v in dist[name].items() if k != "per_logical"}, flush=True)
    phase_wall["distance"] = round(time.perf_counter() - tf, 1)

    make_outputs(M, thr, out, args.quick)

    # compact per-point view without per-shot detail for the JSON
    write_results(
        out,
        config={"quick": args.quick, "families": {k: v for k, v in C.items()}, "common": COMMON,
                "bp": {"max_iter": DEFAULT_MAX_ITER, "ms_scaling_factor": MS_SCALING, "schedule": "parallel",
                       "osd_order": DEFAULT_OSD_ORDER, "osd_cs": "ldpc 2.x OSD_CS (weight-1 sweep over all non-pivot bits + weight-2 over the first `order`)"},
                "n_noise_seeds": 3, "shot_interleaving": "shot i belongs to noise seed i mod 3",
                "stopping_rule": "cheap decoders (none, random, MWPM) decode all `shots`; per-shot decoders stop at >= 100 failures of their best member, a deterministic shot cap, or the 300 s safety budget (stop reason recorded)",
                "circuit_noise": "after_clifford_depolarization = before_round_data_depolarization = before_measure_flip_probability = after_reset_flip_probability = p",
                "decoder_implementations": {"mwpm": "pymatching 2.4 (decomposed DEM)", "mwpm_corr": "pymatching 2.4 enable_correlations=True", "bp/osd": "ldpc 2.x (Roffe), pip-installed via uv",
                                            "ilp": "scipy.optimize.milp (HiGHS), mip_rel_gap = 0"}},
        metrics={"surface": M["surface"], "repetition": M["repetition"], "bb": M["bb"], "thresholds": thr,
                 "bp_iteration_ablation": abl, "bp_variants": bv, "ilp_size_probe": probe, "bb_distance_ilp": dist,
                 "phase_wall_s": phase_wall},
        backend="stim+pymatching+ldpc+highs (direct)",
        seed=args.seed,
        t0=t0,
    )


if __name__ == "__main__":
    main()
