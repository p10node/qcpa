"""Shor's algorithm end to end at N <= 35: compiled modular exponentiation, order finding vs theory,
random-outcome control, classical referees, and the logical-resource gap to RSA-2048. See README."""
from __future__ import annotations

import math
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from qcore import get_backend
from qcore.stats import bootstrap_ci

from shor_resources.arithmetic import block_count_model, modexp_count_model_mean, controlled_modmul, n_work_qubits, nbits, qft_gates, work_layout
from shor_resources.bitsim import count_gates
from shor_resources.classical import pollard_scaling, time_small
from shor_resources.common import parse_args, write_results
from shor_resources.numtheory import (classify_base, coprime_bases, distinct_odd_prime_factors, euler_phi,
                                      factor_from_candidate, gnfs_core_years, jordan_j2_ratio, mult_order,
                                      random_semiprime, cf_denominators)
from shor_resources.resources import (CLASSICAL_RECORDS, LITERATURE, audit_block_at_size, eval_poly, fit_poly,
                                      loglog_slope, modexp_counts, surface_code_model)
from shor_resources.shor import (block_check_on_backend, block_table, counting_marginal, qpe_distribution_from_tables,
                                 qpe_distribution_theory, semiclassical_exact, semiclassical_round_circuit, semiclassical_sample, shor_circuit,
                                 success_indicators, success_metrics)

LOG: list[str] = []
OUT: Path | None = None


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG.append(msg)
    if OUT is not None:
        (OUT / "run.log").write_text("\n".join(LOG) + "\n")


def bern_ci(ind: np.ndarray, rng: np.random.Generator, n_boot: int = 4000) -> dict:
    """CIs of a Bernoulli mean: Wilson score 95 % (used in the README; correct coverage when hits are rare) and
    the percentile bootstrap (resampling 0/1 indicators == binomial draws; degenerate [0, 0] at zero hits)."""
    S = len(ind)
    p = float(np.mean(ind))
    boots = rng.binomial(S, p, size=n_boot) / S
    z = 1.959964
    den = 1 + z * z / S
    cen = (p + z * z / (2 * S)) / den
    half = z * math.sqrt(p * (1 - p) / S + z * z / (4 * S * S)) / den
    return {"mean": p, "wilson": [max(0.0, cen - half), min(1.0, cen + half)],
            "bootstrap": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))], "n": S}


def inside(v: float, ci: list[float], tol: float = 1e-9) -> bool:
    return bool(ci[0] - tol <= v <= ci[1] + tol)


def randint_big(rng: np.random.Generator, lo: int, hi: int) -> int:
    """Uniform integer in [lo, hi) for arbitrarily large bounds (rejection sampling on random bytes)."""
    span = hi - lo
    nbytes = (span.bit_length() + 7) // 8 + 1
    lim = (256 ** nbytes // span) * span
    while True:
        v = int.from_bytes(rng.bytes(nbytes), "little")
        if v < lim:
            return lo + v % span


def full_circuit_gates(a: int, N: int, m: int) -> list:
    """Gate list of the full-QFT circuit in the counting format (params dropped)."""
    n = nbits(N)
    L = work_layout(n, m)
    g = [("h", j) for j in range(m)] + [("x", L.x[0])]
    for j in range(m):
        g += controlled_modmul(pow(a, 2 ** j, N), N, j, L)
    g += [(t[0], *t[2:]) for t in qft_gates(tuple(range(m)), inverse=True)]
    return g


def main():
    global OUT
    args = parse_args("Shor end to end at N <= 35 + resource gap to RSA-2048", lambda p: (
        p.add_argument("--shots", type=int, default=None, help="shots per (N, a) for the sampled arms"),
        p.add_argument("--Ns", type=int, nargs="+", default=None),
        p.add_argument("--resume", action="store_true", help="reuse gate-level backend results from <out>/partial.json")))
    t0 = time.perf_counter()
    OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
    be_name = args.backend or "aer"
    be = get_backend(be_name, seed=args.seed)
    Ns = args.Ns or ([15, 21] if args.quick else [15, 21, 33, 35])
    shots = args.shots or (200 if args.quick else 2000)
    # gate-level full-QFT circuits run on the backend: (N, a, m); qubits = m + 3n + 3
    full_runs = [(15, 7, 3), (21, 2, 2)] if args.quick else [(15, 7, 8), (15, 11, 6), (21, 2, 3), (21, 4, 3), (35, 2, 1)]
    full_runs = [t for t in full_runs if t[0] in Ns]
    audit_ns = [4, 5, 6, 7, 8, 10, 12, 16] if args.quick else [4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 24, 32, 40, 48]
    pollard_bits = [16, 24, 32, 40] if args.quick else [16, 24, 32, 40, 48, 56, 64, 72, 80]
    config = {"Ns": Ns, "shots": shots, "backend_gate_level": be_name, "full_qft_gate_level_runs": full_runs,
              "counting_widths": "m = 1 .. 2n+2", "post_processing": "Fraction(y, 2^m).limit_denominator(N-1); "
              "small-multiple completion k <= n; lcm of two runs", "audit_ns": audit_ns, "pollard_bits": pollard_bits,
              "construction": "VBE-structure controlled modular multiplier, Cuccaro adders, constants loaded into a scratch register; 3n+3 work qubits",
              "T_per_toffoli": [7, 4], "surface_code": {"p": 1e-3, "cycle_s": 1e-6, "t_toffoli_s": 10e-6, "target_failure": 0.1}}
    import json
    part_path = OUT / "partial.json"
    resumed = bool(args.resume and part_path.exists())
    cache = json.loads(part_path.read_text()) if resumed else {"block_checks": {}, "gate_level": {}}
    n_cached = len(cache["block_checks"]) + len(cache["gate_level"])

    def save_partial():
        part_path.write_text(json.dumps(cache))

    log(f"exp50 Shor resources | Ns={Ns} shots={shots} backend={be.name} quick={args.quick} seed={args.seed}")
    metrics: dict = {}

    # ------------------------------------------------------------------ A. compile + verify every controlled-U block
    tA = time.perf_counter()
    tables: dict[int, dict[int, np.ndarray]] = {}
    blocks = {}
    for N in Ns:
        n = nbits(N)
        consts = [1] + coprime_bases(N)
        tables[N] = {}
        rows = []
        for c in consts:
            b = block_table(c, N)
            cnt = count_gates(b["gates"], n_work_qubits(n) + 1)
            model = block_count_model(c, N)
            assert b["perm_matrix_equal"] and b["ok_ctrl"], (N, c)
            assert all(cnt[k] == model[k] for k in ("ccx", "cswap", "cx", "x")), (N, c, cnt, model)
            tables[N][c] = b["table"]
            rows.append({"c": c, "ok_bitlevel_vs_permutation_matrix": b["perm_matrix_equal"],
                         "dirty_outputs_x_ge_N": b["dirty_outputs_x_ge_N"], "inputs_x_ge_N": b["inputs_x_ge_N"],
                         **{k: cnt[k] for k in ("gates", "toffoli", "cx", "x", "cx_equivalent", "depth", "toffoli_depth")}})
        # gate-level check with phases on the backend
        if args.quick:
            chk = consts[:2]
        else:
            chk = consts if n <= 5 else [consts[0], consts[1], consts[-1]]
        be_checks = []
        for c in chk:
            key = f"{be.name}:{N}:{c}"
            if key not in cache["block_checks"]:
                tb = time.perf_counter()
                r = block_check_on_backend(be, c, N)
                r["sim_s"] = time.perf_counter() - tb
                cache["block_checks"][key] = r
                save_partial()
            be_checks.append(cache["block_checks"][key])
        blocks[N] = {"n": n, "qubits_block": n_work_qubits(n) + 1, "n_blocks": len(consts),
                     "all_blocks_equal_permutation_matrix": all(r["ok_bitlevel_vs_permutation_matrix"] for r in rows),
                     "toffoli_per_block_range": [min(r["toffoli"] for r in rows), max(r["toffoli"] for r in rows)],
                     "depth_per_block_range": [min(r["depth"] for r in rows), max(r["depth"] for r in rows)],
                     "backend_checks": be_checks,
                     "backend_max_abs_amp_err": max(r["max_abs_amp_err"] for r in be_checks), "per_constant": rows}
        log(f"[A] N={N} n={n}: {len(consts)} blocks of {n_work_qubits(n) + 1} qubits all equal the permutation matrix; "
            f"Toffoli/block {blocks[N]['toffoli_per_block_range']}, depth {blocks[N]['depth_per_block_range']}; "
            f"{be.name} check on {len(chk)} blocks: max|amp err| = {blocks[N]['backend_max_abs_amp_err']:.1e} "
            f"({sum(r['sim_s'] for r in be_checks):.1f} s)")
    metrics["blocks"] = blocks
    metrics["time_blocks_s"] = time.perf_counter() - tA

    # ------------------------------------------------------------------ B. full-QFT circuits at gate level on the backend
    tB = time.perf_counter()
    gate_level = []
    for (N, a, m) in full_runs:
        n = nbits(N)
        c = shor_circuit(a, N, m)
        key = f"{be.name}:{N}:{a}:{m}"
        if key not in cache["gate_level"]:
            tb = time.perf_counter()
            p = be.probabilities(c)
            cache["gate_level"][key] = {"sim_s": time.perf_counter() - tb, "P": counting_marginal(p, c.n_qubits, m).tolist()}
            save_partial()
        sim_s = cache["gate_level"][key]["sim_s"]
        Pg = np.array(cache["gate_level"][key]["P"])
        Pt = qpe_distribution_from_tables(a, N, m, tables[N])
        Pth = qpe_distribution_theory(mult_order(a, N), m)
        cnt = count_gates(full_circuit_gates(a, N, m), c.n_qubits)
        rng = np.random.default_rng([args.seed, N, a, m, 5])
        ys = rng.choice(2 ** m, size=shots, p=Pg / Pg.sum())
        emp = np.bincount(ys, minlength=2 ** m) / shots
        gate_level.append({"N": N, "a": a, "m": m, "qubits": c.n_qubits, "gates": len(c), "sim_s": sim_s,
                           "max_abs_gate_vs_table": float(np.max(np.abs(Pg - Pt))),
                           "max_abs_gate_vs_theory": float(np.max(np.abs(Pg - Pth))),
                           "tv_shots_vs_exact": float(0.5 * np.abs(emp - Pg).sum()), "shots": shots,
                           "counts": {k: cnt[k] for k in ("toffoli", "cx", "cx_equivalent", "depth", "toffoli_depth")},
                           "P_gate_level": Pg.tolist()})
        log(f"[B] gate-level full QFT N={N} a={a} m={m}: {c.n_qubits} qubits, {len(c)} gates, {be.name} {sim_s:.1f} s; "
            f"max|P_gate - P_table| = {gate_level[-1]['max_abs_gate_vs_table']:.1e}, "
            f"max|P_gate - P_theory| = {gate_level[-1]['max_abs_gate_vs_theory']:.1e}")
    metrics["gate_level_full_qft"] = gate_level
    metrics["time_gate_level_s"] = time.perf_counter() - tB

    # ------------------------------------------------------------------ C. order finding for every base, every width
    tC = time.perf_counter()
    order = {}
    for N in Ns:
        n = nbits(N)
        ms = list(range(1, 2 * n + 3))
        dcache = {m: cf_denominators(2 ** m, N) for m in ms}
        bases = coprime_bases(N)
        per_base = []
        max_dev_theory = 0.0
        max_tv_semi = 0.0
        for a in bases:
            cl = classify_base(a, N)
            r = cl["r"]
            sweep = []
            for m in ms:
                P = qpe_distribution_from_tables(a, N, m, tables[N])
                max_dev_theory = max(max_dev_theory, float(np.max(np.abs(P - qpe_distribution_theory(r, m)))))
                sm = success_metrics(P, dcache[m], a, N, r)
                um = success_metrics(np.full(2 ** m, 2.0 ** -m), dcache[m], a, N, r)
                sweep.append({"m": m, "quantum": sm, "uniform": um})
            m2 = 2 * n
            P2 = qpe_distribution_from_tables(a, N, m2, tables[N])
            S2 = semiclassical_exact(a, N, m2, tables[N])
            tv = float(0.5 * np.abs(S2 - P2).sum())
            max_tv_semi = max(max_tv_semi, tv)
            # sampled arms at m = 2n, seeded per (N, a)
            rq = np.random.default_rng([args.seed, N, a, 0])
            ru = np.random.default_rng([args.seed, N, a, 1])
            rb = np.random.default_rng([args.seed, N, a, 2])
            ys_q = semiclassical_sample(a, N, m2, tables[N], shots, rq)
            ys_u = ru.integers(0, 2 ** m2, size=shots)
            iq = success_indicators(ys_q, dcache[m2], a, N, r)
            iu = success_indicators(ys_u, dcache[m2], a, N, r)
            ex_q = success_metrics(P2, dcache[m2], a, N, r)
            ex_u = success_metrics(np.full(2 ** m2, 2.0 ** -m2), dcache[m2], a, N, r)
            sampled = {}
            for key in iq:
                cq, cu = bern_ci(iq[key], rb), bern_ci(iu[key], rb)
                sampled[key] = {"semiclassical": cq, "uniform": cu, "exact_quantum": ex_q[key], "exact_uniform": ex_u[key],
                                "exact_in_ci_quantum": inside(ex_q[key], cq["wilson"]), "exact_in_ci_uniform": inside(ex_u[key], cu["wilson"]),
                                "exact_in_bootstrap_ci_quantum": inside(ex_q[key], cq["bootstrap"]),
                                "exact_in_bootstrap_ci_uniform": inside(ex_u[key], cu["bootstrap"])}
            phi = euler_phi(r)
            per_base.append({"a": a, "r": r, "mode": cl["mode"], "good": cl["good"], "factors": cl["factors"],
                             "ideal_phi_r_over_r": phi / r, "textbook_bound": 4 / math.pi ** 2 * phi / r,
                             "ideal_two_run_lcm": jordan_j2_ratio(r), "tv_semiclassical_vs_full": tv,
                             "sweep": sweep, "sampled_m2n": sampled})
        # aggregate by order r (the outcome distribution depends on r and m only)
        by_r = {}
        for b in per_base:
            g = by_r.setdefault(b["r"], {"r": b["r"], "bases": [], "modes": {}})
            g["bases"].append(b["a"])
            g["modes"][b["mode"]] = g["modes"].get(b["mode"], 0) + 1
            if "at_m2n" not in g:
                s = b["sweep"][2 * n - 1]
                g["at_m2n"] = {"p_order_one_run": s["quantum"]["p_order_one_run"],
                               "p_order_lcm_two_runs": s["quantum"]["p_order_lcm_two_runs"],
                               "p_order_cf_plus_small_multiples": s["quantum"]["p_order_cf_plus_small_multiples"],
                               "uniform_p_order_one_run": s["uniform"]["p_order_one_run"],
                               "uniform_p_order_lcm_two_runs": s["uniform"]["p_order_lcm_two_runs"],
                               "ideal_phi_r_over_r": b["ideal_phi_r_over_r"], "textbook_bound": b["textbook_bound"],
                               "ideal_two_run_lcm": b["ideal_two_run_lcm"]}
        # base statistics and the factoring pipeline (a uniform in [2, N-1], one quantum run)
        n_all = N - 2
        n_gcd = n_all - len(bases)
        good = [b for b in per_base if b["good"]]
        k = distinct_odd_prime_factors(N)
        m2 = 2 * n
        pf_q = [b["sweep"][m2 - 1]["quantum"]["p_factor_one_run"] for b in per_base]
        pf_u = [b["sweep"][m2 - 1]["uniform"]["p_factor_one_run"] for b in per_base]
        po_q = [b["sweep"][m2 - 1]["quantum"]["p_order_one_run"] for b in per_base]
        po_u = [b["sweep"][m2 - 1]["uniform"]["p_order_one_run"] for b in per_base]
        pipeline = {"p_gcd_luck": n_gcd / n_all,
                    "p_factor_one_quantum_run": (n_gcd + sum(pf_q)) / n_all,
                    "p_factor_one_uniform_draw": (n_gcd + sum(pf_u)) / n_all,
                    "p_factor_one_quantum_run_coprime_bases_only": float(np.mean(pf_q)),
                    "p_factor_one_uniform_draw_coprime_bases_only": float(np.mean(pf_u)),
                    "p_factor_good_bases_quantum": float(np.mean([b["sweep"][m2 - 1]["quantum"]["p_factor_one_run"] for b in good])),
                    "p_factor_good_bases_uniform": float(np.mean([b["sweep"][m2 - 1]["uniform"]["p_factor_one_run"] for b in good])),
                    "p_factor_bad_bases_quantum": float(np.mean([b["sweep"][m2 - 1]["quantum"]["p_factor_one_run"] for b in per_base if not b["good"]])),
                    "p_factor_bad_bases_uniform": float(np.mean([b["sweep"][m2 - 1]["uniform"]["p_factor_one_run"] for b in per_base if not b["good"]])),
                    "mean_p_order_quantum": bootstrap_ci(po_q, seed=args.seed),
                    "mean_p_order_uniform": bootstrap_ci(po_u, seed=args.seed)}
        cover_q = [v["exact_in_ci_quantum"] for b in per_base for v in b["sampled_m2n"].values()]
        cover_u = [v["exact_in_ci_uniform"] for b in per_base for v in b["sampled_m2n"].values()]
        cover_bq = [v["exact_in_bootstrap_ci_quantum"] for b in per_base for v in b["sampled_m2n"].values()]
        cover_bu = [v["exact_in_bootstrap_ci_uniform"] for b in per_base for v in b["sampled_m2n"].values()]
        order[N] = {"n": n, "m_values": ms, "bases": len(bases), "distinct_odd_primes": k,
                    "good_bases": len(good), "odd_r": sum(b["mode"] == "odd_r" for b in per_base),
                    "minus_one": sum(b["mode"] == "a^(r/2)=-1" for b in per_base),
                    "good_fraction": len(good) / len(bases), "good_fraction_bound": 1 - 2 ** (1 - k),
                    "max_abs_table_vs_theory_all_m": max_dev_theory, "max_tv_semiclassical_vs_full_m2n": max_tv_semi,
                    "ci_coverage_quantum": float(np.mean(cover_q)), "ci_coverage_uniform": float(np.mean(cover_u)),
                    "bootstrap_ci_coverage_quantum": float(np.mean(cover_bq)), "bootstrap_ci_coverage_uniform": float(np.mean(cover_bu)),
                    "by_r": sorted(by_r.values(), key=lambda g: g["r"]), "pipeline": pipeline, "per_base": per_base}
        log(f"[C] N={N}: {len(bases)} bases, orders {sorted(by_r)}; good {len(good)}/{len(bases)} (bound {1 - 2 ** (1 - k):.2f}); "
            f"max|P_table - P_theory| over m = {max_dev_theory:.1e}; max TV(semiclassical, full) = {max_tv_semi:.1e}; "
            f"mean P(r | one run, m=2n) = {np.mean(po_q):.3f} vs uniform {np.mean(po_u):.3f}; "
            f"P(factor | one run) = {pipeline['p_factor_one_quantum_run']:.3f} vs uniform-y {pipeline['p_factor_one_uniform_draw']:.3f} "
            f"vs gcd luck {pipeline['p_gcd_luck']:.3f}; CI coverage {order[N]['ci_coverage_quantum']:.2f}/{order[N]['ci_coverage_uniform']:.2f}")
    metrics["order_finding"] = order
    metrics["time_order_finding_s"] = time.perf_counter() - tC

    # ------------------------------------------------------------------ D. how much does luck give as N grows?
    tD = time.perf_counter()
    luck = []
    luck_bits = [6, 8, 10, 12, 16] if args.quick else [6, 8, 10, 12, 16, 20, 24, 32, 48, 64]
    for bits in luck_bits:
        rng = np.random.default_rng([args.seed, bits, 3])
        S = 4000 if not args.quick else 1000
        hits_f, hits_v, gcd_hits, n_inst = [], [], [], 8
        for _ in range(n_inst):
            N = random_semiprime(bits, rng)
            Q = 1 << (2 * bits)
            for _ in range(S // n_inst):
                a = randint_big(rng, 2, N)
                if math.gcd(a, N) > 1:
                    gcd_hits.append(1.0); hits_f.append(1.0); hits_v.append(0.0)
                    continue
                gcd_hits.append(0.0)
                y = randint_big(rng, 0, Q)
                d = Fraction(y, Q).limit_denominator(N - 1).denominator
                hits_v.append(float(pow(a, d, N) == 1))
                hits_f.append(float(factor_from_candidate(a, N, d)))
        rb = np.random.default_rng([args.seed, bits, 4])
        luck.append({"bits": bits, "instances": n_inst, "draws": len(hits_f),
                     "p_factor_uniform_y": bern_ci(np.array(hits_f), rb), "p_verified_period_uniform_y": bern_ci(np.array(hits_v), rb),
                     "p_gcd_luck": bern_ci(np.array(gcd_hits), rb)})
        lf = luck[-1]["p_factor_uniform_y"]
        log(f"[D] {bits}-bit semiprimes: uniform-y luck P(factor) = {lf['mean']:.4f} [{lf['wilson'][0]:.4f}, {lf['wilson'][1]:.4f}], "
            f"P(a^d = 1) = {luck[-1]['p_verified_period_uniform_y']['mean']:.4f}, gcd luck {luck[-1]['p_gcd_luck']['mean']:.4f}")
    metrics["luck_vs_bits"] = luck
    metrics["time_luck_s"] = time.perf_counter() - tD

    # ------------------------------------------------------------------ E. classical referees
    tE = time.perf_counter()
    classical = {"small": [time_small(N, 2 if math.gcd(2, N) == 1 else 3, args.seed) for N in Ns],
                 "pollard_scaling": pollard_scaling(pollard_bits, args.seed, per_size=3 if args.quick else 5)}
    for row in classical["small"]:
        log(f"[E] N={row['N']}: trial division {row['trial_division_us']:.2f} us, Pollard-Brent {row['pollard_brent_us']:.2f} us, "
            f"brute-force order of {row['order_a']} ({row['order']}) {row['brute_force_order_us']:.2f} us")
    for row in classical["pollard_scaling"]:
        log(f"[E] Pollard-Brent {row['bits']}-bit semiprimes: median {row['median_s'] * 1e3:.2f} ms")
    gnfs = {f"{b}": gnfs_core_years(b) for b in (512, 768, 829, 862, 896, 1024, 2048, 3072)}
    classical["gnfs_core_years_from_rsa250"] = gnfs
    classical["records"] = CLASSICAL_RECORDS
    classical["rsa260_check"] = {"predicted_core_years": gnfs["862"],
                                 "authors_estimate_core_years": CLASSICAL_RECORDS["rsa260"]["core_years_estimate_by_authors"]}
    log(f"[E] GNFS L[1/3] from RSA-250 (829 bits, 2 700 core-years): RSA-260 {gnfs['862']:.0f} core-years "
        f"(authors' CPU-equivalent estimate 7 010), 1024 bits {gnfs['1024']:.2e}, 2048 bits {gnfs['2048']:.2e} core-years")
    metrics["classical"] = classical
    metrics["time_classical_s"] = time.perf_counter() - tE

    # ------------------------------------------------------------------ F. resources: counted, fitted, extrapolated
    tF = time.perf_counter()
    small_counts = {}
    for N in Ns:
        n = nbits(N)
        per_a = [modexp_counts(a, N) for a in coprime_bases(N)]
        gates = full_circuit_gates(2 if math.gcd(2, N) == 1 else coprime_bases(N)[0], N, 2 * n)
        fc = count_gates(gates, 2 * n + n_work_qubits(n))
        a_sc = 2 if math.gcd(2, N) == 1 else coprime_bases(N)[0]
        sc_ops: dict = {}
        for k in range(2 * n):                     # semiclassical rounds as qcore circuits (omega for y = 0)
            rc = semiclassical_round_circuit(pow(a_sc, 2 ** (2 * n - 1 - k), N), N, 0.0)
            for kk, vv in rc.count_ops().items():
                sc_ops[kk] = sc_ops.get(kk, 0) + vv
        small_counts_sc = {"ops": sc_ops, "toffoli": sc_ops.get("ccx", 0) + sc_ops.get("cswap", 0),
                           "mid_circuit_measurements": sc_ops.get("measure", 0), "resets": sc_ops.get("reset", 0),
                           "feed_forward_phase_gates": sc_ops.get("p", 0), "qubits": n_work_qubits(n) + 1}
        small_counts[N] = {"n": n, "semiclassical_a2": small_counts_sc, "toffoli_mean": float(np.mean([c["toffoli"] for c in per_a])),
                           "toffoli_range": [min(c["toffoli"] for c in per_a), max(c["toffoli"] for c in per_a)],
                           "cx_mean": float(np.mean([c["cx"] for c in per_a])),
                           "logical_qubits_semiclassical": n_work_qubits(n) + 1, "logical_qubits_full_qft": 2 * n + n_work_qubits(n),
                           "full_circuit_a2": {k: fc[k] for k in ("gates", "toffoli", "cx", "cx_equivalent", "t_count_7", "depth", "toffoli_depth")}}
        log(f"[F] N={N}: modexp (2n = {2 * n} blocks) Toffoli {small_counts[N]['toffoli_mean']:.0f} (mean over bases), "
            f"full circuit depth {fc['depth']}, Toffoli depth {fc['toffoli_depth']}, CX-equivalent {fc['cx_equivalent']}; "
            f"logical qubits {n_work_qubits(n) + 1} (semiclassical) / {2 * n + n_work_qubits(n)} (full QFT)")
    rng = np.random.default_rng([args.seed, 99])
    audits = [audit_block_at_size(n, rng) for n in audit_ns]
    assert all(r["model_matches_count"] and r["arithmetic_ok"] for r in audits)
    ns = np.array([r["n"] for r in audits], float)
    blk_tof = np.array([r["block"]["toffoli"] for r in audits], float)
    blk_depth = np.array([r["block"]["depth"] for r in audits], float)
    blk_tdepth = np.array([r["block"]["toffoli_depth"] for r in audits], float)
    blk_cx = np.array([r["block"]["cx"] for r in audits], float)
    # modexp totals for each audited N (all 2n blocks from the verified model; same base)
    mod_tof = np.array([modexp_counts(r["a"], r["N"])["toffoli"] for r in audits], float)
    mod_cx = np.array([modexp_counts(r["a"], r["N"])["cx"] for r in audits], float)
    fits = {"block_toffoli": fit_poly(ns, blk_tof, (2, 1)), "block_cx": fit_poly(ns, blk_cx, (2, 1)),
            "block_depth": fit_poly(ns, blk_depth, (2, 1)), "block_toffoli_depth": fit_poly(ns, blk_tdepth, (2, 1)),
            "modexp_toffoli": fit_poly(ns, mod_tof, (3, 2)), "modexp_cx": fit_poly(ns, mod_cx, (3, 2)),
            "slope_block_depth": loglog_slope(ns[ns >= 8], blk_depth[ns >= 8]),
            "slope_modexp_toffoli": loglog_slope(ns[ns >= 8], mod_tof[ns >= 8])}
    log(f"[F] audited blocks at n = {audit_ns}: model == counted and arithmetic verified on every one; "
        f"modexp Toffoli fit = {fits['modexp_toffoli']['coef'][0]:.2f} n^3 + {fits['modexp_toffoli']['coef'][1]:.2f} n^2 "
        f"(max rel. residual {fits['modexp_toffoli']['max_rel_residual']:.3f}); block depth = {fits['block_depth']['coef'][0]:.1f} n^2 + "
        f"{fits['block_depth']['coef'][1]:.1f} n; Toffoli depth/block = {fits['block_toffoli_depth']['coef'][0]:.1f} n^2 + {fits['block_toffoli_depth']['coef'][1]:.1f} n")

    def ours(n):
        tof = eval_poly(fits["modexp_toffoli"], n)
        tdepth = 2 * n * eval_poly(fits["block_toffoli_depth"], n)
        return {"n": n, "logical_qubits": 3 * n + 4, "logical_qubits_full_qft": 5 * n + 3, "toffoli": tof,
                "t_count_7": 7 * tof, "cx": eval_poly(fits["modexp_cx"], n),
                "depth": 2 * n * eval_poly(fits["block_depth"], n), "toffoli_depth": tdepth}

    sc = config["surface_code"]
    extrap = {}
    for nb in (512, 1024, 2048, 3072):
        o = ours(nb)
        o["closed_form_mean_popcount"] = modexp_count_model_mean(nb)
        o["surface_code"] = surface_code_model(o["logical_qubits"], o["toffoli_depth"], sc["p"], sc["t_toffoli_s"], sc["cycle_s"], sc["target_failure"])
        extrap[str(nb)] = o
    n = 2048
    ge = LITERATURE["gidney_ekera2019"]
    g25 = LITERATURE["gidney2025"]
    cfs = LITERATURE["cfs2025"]
    lit = {"gidney_ekera2019": {"logical_qubits": ge["logical_qubits"](n), "toffoli": ge["toffoli"](n),
                                "measurement_depth": ge["measurement_depth"](n), "physical_qubits": ge["physical_qubits_2048"],
                                "runtime_s": ge["runtime_hours_2048"] * 3600, "cite": ge["cite"]},
           "gidney2025": {"logical_qubits": g25["logical_qubits_2048"], "toffoli": g25["toffoli_2048"],
                          "physical_qubits": g25["physical_qubits_2048"], "runtime_s": g25["runtime_days_2048"] * 86400, "cite": g25["cite"]},
           "cfs2025": {"logical_qubits": cfs["logical_qubits_2048"], "toffoli": cfs["toffoli_per_run_2048"] * cfs["runs_2048"],
                       "toffoli_per_run": cfs["toffoli_per_run_2048"], "runs": cfs["runs_2048"], "cite": cfs["cite"]},
           "beauregard2003": {"logical_qubits": LITERATURE["beauregard2003"]["logical_qubits"](n), "cite": LITERATURE["beauregard2003"]["cite"]},
           "haner2017": {"logical_qubits": LITERATURE["haner2017"]["logical_qubits"](n), "cite": LITERATURE["haner2017"]["cite"]}}
    for key in ("gidney_ekera2019", "gidney2025"):
        L = lit[key]
        L["per_toffoli_wall_us"] = L["runtime_s"] / L["toffoli"] * 1e6
        L["physical_per_logical"] = L["physical_qubits"] / L["logical_qubits"]
        L["spacetime_qubit_s"] = L["physical_qubits"] * L["runtime_s"]
    # naive model applied to GE2019's logical counts as a calibration of the model (sequential Toffolis would be
    # far too slow for it: GE2019 parallelises; we feed its measurement depth x 1 us instead)
    lit["gidney_ekera2019"]["naive_model_physical_qubits"] = surface_code_model(
        lit["gidney_ekera2019"]["logical_qubits"], lit["gidney_ekera2019"]["runtime_s"] / sc["t_toffoli_s"], sc["p"],
        sc["t_toffoli_s"], sc["cycle_s"], sc["target_failure"])["physical_qubits_data_patches"]
    lit["gidney2025"]["naive_model_physical_qubits"] = surface_code_model(
        lit["gidney2025"]["logical_qubits"], lit["gidney2025"]["runtime_s"] / sc["t_toffoli_s"], sc["p"],
        sc["t_toffoli_s"], sc["cycle_s"], sc["target_failure"])["physical_qubits_data_patches"]

    # log10 decomposition of the gap from our largest simulated circuit to an RSA-2048 machine
    Nbig = max(Ns)
    toy = small_counts[Nbig]
    o = extrap["2048"]
    best_q = lit["gidney2025"]
    gap = {"from": f"N = {Nbig} compiled circuit (semiclassical, {toy['logical_qubits_semiclassical']} logical qubits, "
                   f"{toy['toffoli_mean']:.0f} Toffolis)",
           "qubits": {"size_scaling_ours": math.log10(o["logical_qubits"] / toy["logical_qubits_semiclassical"]),
                      "construction_ours_to_gidney2025": math.log10(best_q["logical_qubits"] / o["logical_qubits"]),
                      "error_correction_gidney2025": math.log10(best_q["physical_qubits"] / best_q["logical_qubits"]),
                      "total_to_gidney2025_physical": math.log10(best_q["physical_qubits"] / toy["logical_qubits_semiclassical"])},
           "toffolis": {"size_scaling_ours": math.log10(o["toffoli"] / toy["toffoli_mean"]),
                        "construction_ours_to_gidney2025": math.log10(best_q["toffoli"] / o["toffoli"]),
                        "construction_ours_to_gidney_ekera2019": math.log10(lit["gidney_ekera2019"]["toffoli"] / o["toffoli"])},
           "spacetime_ours_on_naive_model_vs_published": {
               "ours_qubit_s": o["surface_code"]["spacetime_qubit_s"],
               "ge2019_qubit_s": lit["gidney_ekera2019"]["spacetime_qubit_s"], "gidney2025_qubit_s": lit["gidney2025"]["spacetime_qubit_s"],
               "log10_ours_over_ge2019": math.log10(o["surface_code"]["spacetime_qubit_s"] / lit["gidney_ekera2019"]["spacetime_qubit_s"]),
               "log10_ours_over_gidney2025": math.log10(o["surface_code"]["spacetime_qubit_s"] / lit["gidney2025"]["spacetime_qubit_s"])}}
    # logical spacetime (qubits x Toffolis) of ours vs best, and the QEC multiplier on qubits
    gap["logical_volume_log10_ours_over_gidney2025"] = math.log10(o["logical_qubits"] * o["toffoli"] / (best_q["logical_qubits"] * best_q["toffoli"]))
    gap["logical_volume_log10_ours_over_ge2019"] = math.log10(o["logical_qubits"] * o["toffoli"] / (lit["gidney_ekera2019"]["logical_qubits"] * lit["gidney_ekera2019"]["toffoli"]))
    # crossover: quantum runtime (ours, naive model) vs GNFS on 1 core and on 10^6 cores
    cross = []
    md = ge["measurement_depth"]
    for nb in list(range(256, 2049, 32)):
        oq = ours(nb)
        sq = surface_code_model(oq["logical_qubits"], oq["toffoli_depth"], sc["p"], sc["t_toffoli_s"], sc["cycle_s"], sc["target_failure"])
        tc = gnfs_core_years(nb) * 365.25 * 86400
        cross.append({"bits": nb, "quantum_runtime_s": sq["runtime_s"], "quantum_physical_qubits": sq["physical_qubits_data_patches"],
                      "gnfs_1core_s": tc, "gnfs_1e6cores_s": tc / 1e6,
                      "ge2019_scaled_runtime_s": lit["gidney_ekera2019"]["runtime_s"] * md(nb) / md(2048)})
    def first_cross(key):
        for row in cross:
            if row["quantum_runtime_s"] < row[key]:
                return row["bits"]
        return None
    crossover = {"ours_vs_gnfs_1core_bits": first_cross("gnfs_1core_s"), "ours_vs_gnfs_1e6cores_bits": first_cross("gnfs_1e6cores_s"),
                 "curve": cross}
    metrics["resources"] = {"small_N": small_counts, "audits": audits, "fits": fits, "extrapolation_ours": extrap,
                            "literature_2048": lit, "gap_log10": gap, "crossover": crossover}
    metrics["time_resources_s"] = time.perf_counter() - tF
    log(f"[F] ours at 2048 bits: {o['logical_qubits']} logical qubits, {o['toffoli']:.2e} Toffolis, Toffoli depth {o['toffoli_depth']:.2e}; "
        f"naive surface code d = {o['surface_code']['code_distance']}, {o['surface_code']['physical_qubits_data_patches']:.2e} physical (data patches), "
        f"{o['surface_code']['runtime_days']:.0f} days | GE2019 {lit['gidney_ekera2019']['toffoli']:.2e} Toffolis, Gidney 2025 {best_q['toffoli']:.1e}")
    log(f"[F] gap (log10) qubits: size {gap['qubits']['size_scaling_ours']:.2f} + construction {gap['qubits']['construction_ours_to_gidney2025']:.2f} "
        f"+ QEC {gap['qubits']['error_correction_gidney2025']:.2f} = {gap['qubits']['total_to_gidney2025_physical']:.2f}; Toffolis: size "
        f"{gap['toffolis']['size_scaling_ours']:.2f}, construction to G25 {gap['toffolis']['construction_ours_to_gidney2025']:.2f} / to GE19 "
        f"{gap['toffolis']['construction_ours_to_gidney_ekera2019']:.2f}; crossover vs GNFS: 1 core {crossover['ours_vs_gnfs_1core_bits']} bits, "
        f"1e6 cores {crossover['ours_vs_gnfs_1e6cores_bits']} bits")

    # ------------------------------------------------------------------ figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(Ns), figsize=(4.2 * len(Ns), 3.6), squeeze=False)
    for ax, N in zip(axes[0], Ns):
        od = order[N]
        ms = od["m_values"]
        for key, lab, ls in (("p_order_one_run", "r from one run (CF)", "-"), ("p_order_lcm_two_runs", "lcm of two runs", "-"),
                             ("p_order_cf_plus_small_multiples", "CF + multiples k ≤ n", "-")):
            arr = np.array([[b["sweep"][i]["quantum"][key] for i in range(len(ms))] for b in od["per_base"]])
            l, = ax.plot(ms, arr.mean(0), ls, marker="o", ms=3, label=lab)
            ax.fill_between(ms, arr.min(0), arr.max(0), color=l.get_color(), alpha=.12)
            arr_u = np.array([[b["sweep"][i]["uniform"][key] for i in range(len(ms))] for b in od["per_base"]])
            ax.plot(ms, arr_u.mean(0), ":", color=l.get_color(), alpha=.8)
        bound = np.mean([b["textbook_bound"] for b in od["per_base"]])
        ax.axhline(bound, color="k", lw=.8, ls="--", label="mean (4/π²)φ(r)/r")
        ax.axvline(2 * od["n"], color="grey", lw=.6)
        ax.set_title(f"N = {N} ({od['bases']} bases)"); ax.set_xlabel("counting width m (qubits)"); ax.set_ylim(0, 1.02)
        ax.grid(alpha=.3)
    axes[0][0].set_ylabel("P(order recovered), mean over bases"); axes[0][0].legend(fontsize=6.5, loc="upper left")
    fig.suptitle("solid = Shor (exact, gate-level tables), dotted = uniform random outcomes, band = min..max over bases", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "success_vs_width.png", dpi=140); plt.close(fig)

    # distribution example: N = 21, a = 2 (r = 6) at m = 2n, gate-level tables vs closed form
    Nex = 21 if 21 in Ns else Ns[0]
    aex = 2
    mex = 2 * nbits(Nex)
    Pex = qpe_distribution_from_tables(aex, Nex, mex, tables[Nex])
    Tex = qpe_distribution_theory(mult_order(aex, Nex), mex)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    nzx = np.nonzero(Pex > 1e-6)[0]
    ax.vlines(nzx, 0, Pex[nzx], color="C0", lw=1.2, label=f"compiled circuit (gate-level tables), N={Nex}, a={aex}, m={mex}")
    ax.plot(nzx, Tex[nzx], "r.", ms=3, label="closed-form theory")
    Qx = 2 ** mex
    rx = mult_order(aex, Nex)
    ax.plot([s * Qx / rx for s in range(rx)], [0] * rx, "k^", ms=5, label="s·2^m/r")
    for gl in gate_level:
        if gl["N"] == Nex and gl["a"] == aex:
            ax.text(0.01, 0.9, f"gate-level {be.name} at m={gl['m']}: max dev {gl['max_abs_gate_vs_theory']:.0e}", transform=ax.transAxes, fontsize=7)
    ax.set_xlabel("measured y"); ax.set_ylabel("P(y)"); ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "qpe_distribution.png", dpi=140); plt.close(fig)

    # resources vs n + crossover
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    nn = np.logspace(np.log10(4), np.log10(3072), 100)
    ax.loglog(ns, mod_tof, "o", color="C0", label="ours: counted (verified model), audited n")
    ax.loglog(nn, [eval_poly(fits["modexp_toffoli"], v) for v in nn], "-", color="C0", alpha=.6,
              label=f"fit {fits['modexp_toffoli']['coef'][0]:.1f}n³ + {fits['modexp_toffoli']['coef'][1]:.1f}n²")
    ax.loglog([small_counts[N]["n"] for N in Ns], [small_counts[N]["toffoli_mean"] for N in Ns], "s", color="C3", label="simulated N ≤ 35")
    ax.loglog(nn, [ge["toffoli"](v) for v in nn], "--", color="C1", label="Gidney–Ekerå 2019 formula")
    ax.loglog([2048], [g25["toffoli_2048"]], "*", ms=12, color="C2", label="Gidney 2025 (2048)")
    ax.loglog([2048], [lit["cfs2025"]["toffoli"]], "^", ms=8, color="C4", label="Chevignard–Fouque–Schrottenloher (40 runs)")
    ax.set_xlabel("modulus bits n"); ax.set_ylabel("Toffoli gates per factoring run"); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7)
    ax = axes[1]
    bits = [r["bits"] for r in cross]
    yr = 365.25 * 86400
    ax.semilogy(bits, [r["gnfs_1core_s"] / yr for r in cross], "k-", label="GNFS L[1/3] from RSA-250, 1 core")
    ax.semilogy(bits, [r["gnfs_1e6cores_s"] / yr for r in cross], "k--", label="GNFS, 10⁶ cores")
    ax.semilogy(bits, [r["quantum_runtime_s"] / yr for r in cross], "C0-", label="ours, sequential Toffolis @ 10 µs")
    ax.semilogy(bits, [r["ge2019_scaled_runtime_s"] / yr for r in cross], "C1--", label="GE2019 8 h scaled by its measurement depth")
    ax.semilogy([2048], [g25["runtime_days_2048"] / 365.25], "*", ms=12, color="C2", label="Gidney 2025")
    ax.semilogy([829], [2700], "kx", ms=8, label="RSA-250 (2 700 core-years)")
    ax.set_xlabel("modulus bits n"); ax.set_ylabel("years"); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "resources_vs_bits.png", dpi=140); plt.close(fig)

    # luck vs N
    fig, ax = plt.subplots(figsize=(6, 3.6))
    lb = [r["bits"] for r in luck]
    for key, lab in (("p_factor_uniform_y", "uniform y → CF → gcd gives a factor"), ("p_verified_period_uniform_y", "uniform y → CF → a^d ≡ 1"),
                     ("p_gcd_luck", "random a shares a factor")):
        v = np.array([[r[key]["mean"], *r[key]["wilson"]] for r in luck])
        ax.errorbar(lb, v[:, 0], yerr=np.clip([v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], 0, None), marker="o", ms=3, capsize=2, label=lab)
    ax.set_yscale("symlog", linthresh=1e-3); ax.set_xlabel("semiprime bits"); ax.set_ylabel("probability per attempt")
    ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "luck_vs_bits.png", dpi=140); plt.close(fig)

    headline = {Nk: {"mean_p_order_one_run_m2n": order[Nk]["pipeline"]["mean_p_order_quantum"][0],
                     "mean_uniform_p_order_one_run_m2n": order[Nk]["pipeline"]["mean_p_order_uniform"][0],
                     "p_factor_one_quantum_run": order[Nk]["pipeline"]["p_factor_one_quantum_run"],
                     "p_factor_one_uniform_draw": order[Nk]["pipeline"]["p_factor_one_uniform_draw"],
                     "good_fraction": order[Nk]["good_fraction"]} for Nk in Ns}
    metrics["headline"] = headline
    log(f"done in {time.perf_counter() - t0:.1f} s")
    # trim the bulky per-constant / curve payloads that the README does not need from the printed metrics
    config["resumed_gate_level_from_partial"] = {"resumed": resumed, "cached_entries_reused": n_cached}
    write_results(args.out, config, metrics, be.name, args.seed, t0)
    (OUT / "run.log").write_text("\n".join(LOG) + "\n")
    if part_path.exists():
        part_path.unlink()


if __name__ == "__main__":
    main()
