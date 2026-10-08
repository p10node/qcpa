"""Console tables shared by run.py and the hardware script."""
from __future__ import annotations

import math


def _f(v, fmt=".3f", na="  –  "):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return na
    return format(v, fmt)


def print_report(job: dict, head: dict, skipped=(), tag: str = "") -> None:
    pre = f"[exp46{(' ' + tag) if tag else ''}]"
    if skipped:
        print(f"{pre} skipped (no shots): {', '.join(skipped)}")
    if job["A"]:
        print(f"{pre} A mirror circuits: success probability, polarisation γ, calibration prediction")
        print("    label                 n   d  cycles  P_succ [95% CI]          γ ± SE           F_cal / F_cal,proc")
        for lab, r in job["A"].items():
            lo, hi = r["p_success_ci95"]
            print(f"    {lab:20s} {r['n']:3d} {r['depth']:3d}  {r['cycles']:5d}  {r['p_success']:.3f} [{lo:.3f}, {hi:.3f}]   "
                  f"{r['gamma']:.4f} ± {r['gamma_se']:.4f}   {_f(r.get('F_pred_cal'))} / {_f(r.get('F_pred_cal_proc'))}")
    if job["B"]:
        print(f"{pre} B patch XEB: per-patch ratio XEB/ideal (size) and product")
        for lab, r in job["B"].items():
            pp = " ".join(f"{p['ratio']:.2f}({p['size']})" for p in r["patches"])
            pc = r.get("per_patch_F_pred_cal")
            pcs = "" if not pc else "  cal " + " ".join(f"{x:.2f}" for x in pc)
            print(f"    {lab:20s} product {_f(r['product_ratio'])} ± {_f(r['product_ratio_se'])}   [{pp}]{pcs}")
    if job["C"]:
        print(f"{pre} C Clifford core + k T: normalised XEB of the exact sparse distribution, marginals vs exact")
        print("    label                  k  support  F_xeb ± SE        λ_det   λ_T     |Δz|  (floor)  |Δz| scaled  F_cal")
        for lab, r in job["C"].items():
            m, se, fl = r["metrics"], r["se"], r["floor"]
            print(f"    {lab:22s} {r['k']:2d} {r['support']:6d}   {m['F_xeb']:.3f} ± {_f(se.get('F_xeb'))}   "
                  f"{m['lambda_det']:.3f}  {_f(m['lambda_T'])}  {m['marg_err']:.3f} ({fl['marg_err']:.3f})  "
                  f"{m['marg_err_scaled']:.3f}       {_f(r.get('F_pred_cal'))}")
    if job.get("B_same_patch_across_n"):
        print(f"{pre} B: the same patch circuit inside growing regions (spectator / crosstalk test; Pauli twin has none)")
        for key, d in job["B_same_patch_across_n"].items():
            cells = "  ".join(f"{sz} {v['ratio']:.3f}±{v['ratio_se']:.3f}" for sz, v in d.items() if isinstance(v, dict))
            print(f"    {key:16s} {cells}   z(small − large) {d['z_smallest_minus_largest']:+.1f}")
    for lab, r in job.get("X36", {}).items():
        e = r.get("exp36_same_circuit")
        s36 = f"; experiment 36 on the same circuit: {e['ratio']:.3f} ± {e['ratio_se']:.3f} (z = {r['z_vs_exp36']:+.1f})" if e else ""
        print(f"{pre} X36 anchor {lab}: XEB ratio {r['ratio']:.3f} ± {r['ratio_se']:.3f}{s36}")
    print(f"{pre} per-cycle fidelity vs n (A: success-probability fit over 2d cycles; B: patch-product fit over d; cal = digital error model; "
          f"36 = experiment 36's f scaled by CZ count)")
    print("    size    n   A: f ± SE          cal  calp    36     ε_CZ(lumped) |  B: f ± SE          cal  calp    36     ε_CZ(lumped)")
    for r in head["rows"]:
        print(f"    {r['size']:5s} {r['n']:4d}   {_f(r['A_f'], '.4f')} ± {_f(r['A_f_se'], '.4f')}  {_f(r['A_cal_f'])} {_f(r['A_calp_f'])}  "
              f"{_f(r['f36_for_A_circuit'])}  {_f(r['A_eps_lumped'], '.2e')}     |  {_f(r['B_f'], '.4f')} ± {_f(r['B_f_se'], '.4f')}  "
              f"{_f(r['B_cal_f'])} {_f(r['B_calp_f'])}  {_f(r['f36_for_B_circuit'])}  {_f(r['B_eps_lumped'], '.2e')}")
    print("    (cal = Π(1−e) with the reported errors, experiment 36's model; calp = the same with process infidelity"
          " 1.25 e per CZ / 1.5 e per 1q gate, the Pauli twin's no-error probability)")
    ex = head["extrapolation"]
    print(f"{pre} extrapolation to the chip-scale circuit (n = {head['chip_n']}, {head['chip_cz_per_cycle']:.1f} CZ per cycle, "
          f"depth {head['depth']}) from the sizes below the chip: gate-level fidelity F = (1 − ε)^(c·d)")
    for k in ("A", "B", "A+B"):
        e = ex.get(k)
        if not e:
            continue
        c = e["constant"]
        line = f"    from {k:4s}: ε = {c['eps']:.2e} ± {c['eps_se']:.1e} -> F = {c['F']:.3f} [{c['F_ci95'][0]:.3f}, {c['F_ci95'][1]:.3f}]"
        if e.get("linear_in_n"):
            l = e["linear_in_n"]
            line += f";  ε linear in n: {l['eps_at_chip']:.2e} -> F = {l['F']:.3f} [{l['F_ci95'][0]:.3f}, {l['F_ci95'][1]:.3f}]"
        print(line)
    for fam, d in (ex.get("direct_chip_measured") or {}).items():
        print(f"    measured directly at chip scale ({fam}): f = {d['f']:.4f} ± {d['f_se']:.4f} -> F = {d['F']:.3f} "
              f"[{d['F_ci95'][0]:.3f}, {d['F_ci95'][1]:.3f}]")
    e36 = ex["exp36_scaled"]
    print(f"    experiment 36's chain value (ε = {e36['eps']:.2e} per CZ, lumped): F = {e36['F']:.3f}")
    cd = ex.get("calibration_direct_chip")
    if cd:
        print(f"    calibration model of the chip-scale circuit itself: F = {cd['F_gates']:.3f} (reported errors) / "
              f"{cd['F_gates_proc']:.3f} (process infidelity)")
    dr = head.get("calibration_direct") or {}
    if dr:
        print("    calibration model, forward circuit U per region: " + "; ".join(
            f"{k} (n={v['n']}): f = {v.get('f_F_gates', float('nan')):.4f} / {v.get('f_F_gates_proc', float('nan')):.4f}" for k, v in dr.items()))
