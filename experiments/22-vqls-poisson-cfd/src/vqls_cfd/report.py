"""Pretty-print the tables of results/results.json.

    uv run python -m vqls_cfd.report [results/results.json]

Every number the README quotes comes from this dump; the file itself is written by run.py.
"""
import json
import sys
from pathlib import Path


def main(path="results/results.json"):
    d = json.loads(Path(path).read_text())
    m = d["metrics"]
    _dump(d, m)


def _dump(d, m):

    print("wall", d["wall_clock_s"], "backend", d["backend"], "seed", d["seed"], "platform", d["platform"])
    print("\n== operators ==")
    for r in m["operators"]["rows"]:
        print(f"N={r['N']:3d} {r['bc']:8s} q2d={r['qubits_2d']:2d} unk={r['unknowns_2d']:5d} "
              f"L1d={r['pauli_terms_1d']:3d} L2d={r['pauli_terms_2d']:3d} "
              f"kappa={r.get('kappa', float('nan')):9.2f} alpha={r.get('alpha_sum_abs_c', float('nan')):6.2f} "
              f"HTg={r.get('hadamard_tests_global', '-')} HTl={r.get('hadamard_tests_local', '-')} "
              f"anc={r.get('block_encoding_prepare_ancillas', '-')}")

    print("\n== single solve (best over restarts) ==")
    for name, e in m["single_solve"].items():
        print(f"-- {name}: n={e['qubits']} dim={e['unknowns']} terms={e['pauli_terms']} kappa={e['kappa']:.2f}")
        for L, dd in e["depths"].items():
            a = dd["ansatz"]
            for kind, c in dd["cost"].items():
                row = [f"L={L} P={a['n_params']:2d} dep={a['depth']:2d} cx={a['two_qubit_gates']:2d} {kind:6s}"]
                for o, v in c["optimisers"].items():
                    row.append(f"{o}: C={v['best_cost']:.1e} res={v['best_residual']:.1e} "
                               f"solerr={v['best_sol_err']:.1e} ok={v['runs_below_1e-4']}/{v['runs']} "
                               f"ce={v['cost_evals_best']} circ={v['circuit_evals_best']}")
                print("   " + " | ".join(row))
                ls = c["landscape"]
                print(f"      landscape: |g|opt={ls['grad_norm_opt']:.2e} |g|rand={ls['grad_norm_random_mean']:.2e} "
                      f"ratio={ls['grad_norm_ratio_opt_over_random']:.3f} varC={ls['cost_var_under_perturbation']:.2e} "
                      f"meanC={ls['cost_mean_under_perturbation']:.2e} | HT/eval={c['hadamard_tests_per_cost_eval']} "
                      f"HTbest={c['hadamard_tests_best_run']}")
                print(f"      nullweight={list(c['optimisers'].values())[0]['null_weight']:.4f} "
                      f"alpha={list(c['optimisers'].values())[0]['alpha']:.4f}")

    print("\n== structure control ==")
    for name, r in m["structure_control"].items():
        for lab, per in r.items():
            print(f"{name:20s} {lab:9s} " + "  ".join(
                f"L{L}: C={v['best_cost']:.2e} res={v['residual']:.2e}" for L, v in per.items()))

    print("\n== expressivity probe ==")
    for name, r in m.get("expressivity_probe", {}).items():
        print(f"{name:20s} n={r['qubits']} floor " + " ".join(
            f"L{L}: {v['best_cost']:.3e} (spread {v['spread']:.1e})" for L, v in r["cost_floor"].items()))
        print(f"{'':20s}   max|<psi|xhat>|^2 " + " ".join(
            f"L{L}: {v['max_overlap_sq']:.4f}" for L, v in r["overlap_cap"].items()))
        if r.get("control"):
            c2 = r["control"]
            print(f"{'':20s}   control L={c2['depth']}: reachable {c2['reachable_target_max_overlap_sq']:.6f} "
                  f"random {[round(x, 4) for x in c2['random_targets_max_overlap_sq']]} "
                  f"physical {c2['physical_target_max_overlap_sq']:.4f}")

    print("\n== gradient variance ==")
    for name, r in m["gradient_variance"].items():
        for L, s in r["scan"].items():
            print(f"{name:20s} n={r['qubits']} L={L}: global var={s['global']['var']:.3e} "
                  f"local var={s['local']['var']:.3e} (ratio {s['local']['var']/s['global']['var']:.2f})")

    print("\n== time loop ==")
    for g, arms in m["time_loop"].items():
        print(f"-- {g}")
        for lab, a in arms.items():
            for cut, r in a["at"].items():
                print(f"   {lab:20s} {cut:7s} div={r['div_l2']:.2e} err={r.get('err_l2', float('nan')):.4f} "
                      f"dev={r.get('dev_l2', float('nan')):.2e} res={r['solve_res']:.2e} "
                      f"ke={r['ke']:.4f} umax={r['umax']:.3f}")
            print(f"   {lab:20s} totals  matvecs={a['total_matvecs']} circ={a['total_circuit_evals']} "
                  f"cold1={a.get('cost_evals_cold_first_step', 0)} "
                  f"warm_med={a.get('cost_evals_warm_median', 0)} "
                  f"warm_max={a.get('cost_evals_warm_max', 0)} HT={a.get('total_hadamard_tests', '-')}")

    if m.get("cavity"):
        print("\n== cavity ==")
        for lab, a in m["cavity"].items():
            for cut, r in a["at"].items():
                print(f"   {lab:20s} {cut:7s} div={r['div_l2']:.2e} umax={r['umax']:.4f} ke={r['ke']:.5f} "
                      f"res={r['solve_res']:.2e}")
            print(f"   {lab:20s} totals matvecs={a['total_matvecs']} circ={a['total_circuit_evals']} "
              f"cost_evals={a['total_cost_evals']} cold1={a.get('cost_evals_cold_first_step', 0)} "
              f"warm_med={a.get('cost_evals_warm_median', 0)}")

    if m.get("shot_noise"):
        print("\n== shot noise ==")
        s = m["shot_noise"]
        print(f"  shots/test={s['shots_per_term']} depth={s['depth']} qubits={s['qubits']} terms={s['pauli_terms']}")
        for kind in ("global", "local"):
            v = s[kind]
            print(f"  {kind:6s} exact@opt={v['exact_cost_at_opt']:.2e} shot mean={v['shot_estimator_mean']:.3e} "
                  f"std={v['shot_estimator_std']:.3e} HT/eval={v['hadamard_tests_per_cost_eval']} "
                  f"shots/eval={v['shots_per_cost_eval']:,} | COBYLA-on-shots C={v['cobyla_shot_cost_exact']:.2e} "
                  f"res={v['cobyla_shot_residual']:.2e} totalshots={v['cobyla_shot_total_shots']:,} "
                  f"|| COBYLA-exact C={v['cobyla_exact_cost']:.2e} res={v['cobyla_exact_residual']:.2e}")
    print("\nkernel vs qcore:", m["ansatz_kernel_vs_qcore_max_abs_diff"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/results.json")
