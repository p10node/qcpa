"""Hamiltonian simulation at laptop scale (README §3–§5). Sections:
  A trotter        TFIM chain n = 8/12/16: Trotter error of orders 1 and 2 vs dt against exp(−iHT)|0⟩ (expm_multiply)
  B chain_quench   TFIM chain n = 16/20: entanglement growth S_half(t), the exact MPS lower bound χ_ε(t), observables
  C kicked_ising   heavy-hex 21 (two hexagons): per θ_h the exact statevector after every Floquet step, MPS(χ) fidelity
                   and observable error at the recorded steps, sparse Pauli dynamics (δ) term counts and error per
                   step, entanglement per step
  D noise          TFIM chain n = 8 on the density backend: Trotter error vs depolarising error vs steps k, ZNE, k*
  E utility        heavy-hex 21, θ_h ∈ {0.4, 0.8}: noisy simulated device (Pauli trajectories, optional ZNE) vs MPS vs
                   SPD error on ⟨Z_bulk⟩ at the recorded steps — the laptop-scale version of the utility argument
  F timing, headline, figures"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from qcore import Circuit, get_backend

from ising_dynamics.common import parse_args, write_results
from ising_dynamics.lattices import chain, heavy_hex
from ising_dynamics.circuits import tfim_step, kicked_ising_step, repeat, z_site
from ising_dynamics.exact import (tfim_sparse, psi0, evolve, observables, fidelity, schmidt_weights, entropy_bits,
                                  chi_eps)
from ising_dynamics.mps import MPSRunner
from ising_dynamics.spd import evolve_steps
from ising_dynamics.noisy import (FastDensityBackend, noise_model, fold_global, zne, zne_weights, trajectory_observables,
                                  trajectory_observables_multi)
from ising_dynamics.plots import make_figures


class Log:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "w")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n"); self.f.flush()


def tkey(theta: float) -> str:
    return f"{theta:.4f}"


def slope(x, y, last: int = 3) -> float:
    """Least-squares slope of log y vs log x over the `last` points (smallest dt)."""
    x = np.asarray(x, float)[-last:]; y = np.asarray(y, float)[-last:]
    ok = (x > 0) & (y > 0)
    if ok.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)[0])


# ======================================================================== A
def section_trotter(cfg, be, log):
    J, h, T = cfg["J"], cfg["h"], cfg["T"]
    out = {"T": T, "h_over_J": h / J, "per_n": {}}
    for n in cfg["trotter_n"]:
        lat = chain(n)
        t0 = time.perf_counter()
        psi_ex = evolve(tfim_sparse(lat, J, h), psi0(n), T)
        t_ex = time.perf_counter() - t0
        ex = observables(psi_ex, lat)
        rec = {"exact": ex, "t_exact_s": t_ex, "orders": {}, "slopes": {}}
        for order in cfg["orders"]:
            rows = []
            for k in cfg["trotter_k"]:
                dt = T / k
                circ = repeat(tfim_step(lat, J, h, dt, order), k)
                t1 = time.perf_counter()
                psi = be.statevector(circ)
                t_sv = time.perf_counter() - t1
                o = observables(psi, lat)
                rows.append({"k": k, "dt": dt, "err_z": abs(o["z_bulk"] - ex["z_bulk"]), "err_m": abs(o["m"] - ex["m"]),
                             "err_zz": abs(o["zz_bulk"] - ex["zz_bulk"]), "infidelity": max(0.0, 1.0 - fidelity(psi, psi_ex)),
                             "n_2q": circ.n_two_qubit_gates, "depth": circ.depth, "t_statevector_s": t_sv})
            rec["orders"][str(order)] = rows
            rec["slopes"][str(order)] = {"z": slope([r["dt"] for r in rows], [r["err_z"] for r in rows]),
                                         "infid": slope([r["dt"] for r in rows], [r["infidelity"] for r in rows])}
            log(f"[A] n={n} order={order} err_z(dt) = " + ", ".join(f"{r['dt']:.3g}:{r['err_z']:.2e}" for r in rows)
                + f"  slopes z {rec['slopes'][str(order)]['z']:.2f} infid {rec['slopes'][str(order)]['infid']:.2f}  (exact {t_ex:.2f}s)")
        out["per_n"][str(n)] = rec
    return out


# ======================================================================== B
def section_chain_quench(cfg, be, log):
    J, h, dt, Tmax = cfg["J"], cfg["h"], cfg["ent_dt"], cfg["ent_T"]
    steps = int(round(Tmax / dt))
    out = {}
    for n in cfg["ent_chain_n"]:
        lat = chain(n)
        step = tfim_step(lat, J, h, dt, 2)
        H = tfim_sparse(lat, J, h) if n <= cfg["exact_max_n"] else None
        circ = Circuit(n)
        rec = {"dt": dt, "order": 2, "t": [], "S_half": [], "chi_1e-2": [], "chi_1e-3": [], "z_bulk": [], "m": [], "zz_bulk": []}
        if H is not None:
            rec["exact_z_bulk"] = []; rec["trotter_err_z"] = []
            from scipy.sparse.linalg import expm_multiply
            t_e = time.perf_counter()
            exact_states = expm_multiply(-1j * H, psi0(n), start=0.0, stop=Tmax, num=steps + 1, endpoint=True)
            rec["t_exact_s"] = time.perf_counter() - t_e
        t0 = time.perf_counter()
        for s in range(1, steps + 1):
            circ.gates.extend(step.gates)
            psi = be.statevector(circ)
            lam = schmidt_weights(psi, n)
            o = observables(psi, lat)
            rec["t"].append(s * dt); rec["S_half"].append(entropy_bits(lam))
            rec["chi_1e-2"].append(chi_eps(lam, 1e-2)); rec["chi_1e-3"].append(chi_eps(lam, 1e-3))
            for kk in ("z_bulk", "m", "zz_bulk"):
                rec[kk].append(o[kk])
            if H is not None:
                ze = observables(exact_states[s], lat)["z_bulk"]
                rec["exact_z_bulk"].append(ze); rec["trotter_err_z"].append(abs(o["z_bulk"] - ze))
        rec["wall_s"] = time.perf_counter() - t0
        rec["t_chi_1e-3_exceeds_64"] = next((t for t, c in zip(rec["t"], rec["chi_1e-3"]) if c > 64), None)
        log(f"[B] chain n={n}: S_half(T={Tmax}) = {rec['S_half'][-1]:.2f} bits, chi_1e-3 = {rec['chi_1e-3'][-1]}, "
            f"chi_1e-3 > 64 first at t = {rec['t_chi_1e-3_exceeds_64']}, max Trotter err_z = "
            f"{max(rec['trotter_err_z']) if H is not None else float('nan'):.2e}  ({rec['wall_s']:.1f}s)")
        out[str(n)] = rec
    return out


# ======================================================================== C
def section_kicked_ising(cfg, be, log):
    lat = heavy_hex(*cfg["hh"])
    n, K, rs = lat.n, cfg["ki_steps"], cfg["record_steps"]
    out = {"lattice": {"name": lat.name, "n": n, "edges": len(lat.edges), "bulk": lat.bulk, "bulk_edge": list(lat.bulk_edge),
                       "bandwidth": lat.bandwidth, **lat.info},
           "thetas": cfg["thetas"], "steps": K, "record_steps": rs, "chis": cfg["chis"], "deltas": cfg["deltas"],
           "spd_max_terms": cfg["spd_max_terms"], "spd_time_limit_s": cfg["spd_time_limit"], "per_theta": {}}
    for th in cfg["thetas"]:
        step = kicked_ising_step(lat, th)
        circ = Circuit(n)
        ex = {"z_bulk": [], "m": [], "zz_bulk": []}
        S, chi3, psis = [], [], {}
        t_sv = 0.0
        for s in range(1, K + 1):
            circ.gates.extend(step.gates)
            t0 = time.perf_counter()
            psi = be.statevector(circ)
            t_sv = time.perf_counter() - t0
            o = observables(psi, lat)
            for kk in ex:
                ex[kk].append(o[kk])
            lam = schmidt_weights(psi, n)
            S.append(entropy_bits(lam)); chi3.append(chi_eps(lam, 1e-3))
            if s in rs:
                psis[s] = psi
        rec = {"theta": th, "exact": ex, "S_half": S, "chi_1e-3": chi3, "t_statevector_full_s": t_sv,
               "n_gates_full": len(circ.gates), "mps": {}, "spd": {}}
        # ---- MPS
        for chi in cfg["chis"]:
            r = MPSRunner(n, chi)
            m = {"F": {}, "err_z_bulk": {}, "err_m": {}, "err_zz_bulk": {}, "max_bond": {}, "t_sim_s": {}}
            for s in range(1, K + 1):
                r.apply(step)
                if s in rs:
                    v = r.dense()
                    o = observables(v, lat)
                    m["F"][str(s)] = fidelity(v, psis[s])
                    for kk in ("z_bulk", "m", "zz_bulk"):
                        m[f"err_{kk}"][str(s)] = abs(o[kk] - ex[kk][s - 1])
                    m["max_bond"][str(s)] = r.max_bond; m["t_sim_s"][str(s)] = r.t_sim
            m["F_est_final"] = r.fidelity_estimate
            rec["mps"][str(chi)] = m
        # ---- sparse Pauli dynamics on Z_bulk
        prev_ok = True
        for d in sorted(cfg["deltas"], reverse=True):
            if not prev_ok:
                rec["spd"][f"{d:g}"] = {"delta": d, "status": "skipped", "steps_done": 0, "reason": "larger delta already exceeded the budget"}
                continue
            res = evolve_steps(z_site(n, lat.bulk), step, K, d, cfg["spd_max_terms"], cfg["spd_time_limit"])
            res["err_z_bulk"] = [abs(v - e) for v, e in zip(res["values"], ex["z_bulk"])]
            rec["spd"][f"{d:g}"] = res
            prev_ok = res["status"] == "ok"
        fs = {chi: rec["mps"][str(chi)]["F"][str(K)] for chi in cfg["chis"]}
        sp = {d: (rec["spd"][f"{d:g}"]["status"], rec["spd"][f"{d:g}"].get("terms", [None])[-1] if rec["spd"][f"{d:g}"].get("terms") else None,
                  rec["spd"][f"{d:g}"]["err_z_bulk"][-1] if rec["spd"][f"{d:g}"].get("err_z_bulk") else None) for d in cfg["deltas"]}
        log(f"[C] θ={th:.3f}: S_half({K}) = {S[-1]:.2f}, chi_1e-3 = {chi3[-1]}, Z_bulk = {ex['z_bulk'][-1]:+.4f}; "
            f"MPS F@{K}: " + ", ".join(f"χ{c}:{f:.4f}" for c, f in fs.items()) + "; SPD: "
            + ", ".join(f"δ{d:g}:{st}/{t}/{(e if e is None else round(e, 4))}" for d, (st, t, e) in sp.items())
            + f"; SV {t_sv:.2f}s")
        out["per_theta"][tkey(th)] = rec
    # ---- summary: chi_99 and SPD at the last step
    chi99 = {str(s): {} for s in rs}
    for th in cfg["thetas"]:
        rec = out["per_theta"][tkey(th)]
        for s in rs:
            chi99[str(s)][tkey(th)] = next((chi for chi in cfg["chis"] if rec["mps"][str(chi)]["F"][str(s)] >= 0.99), None)
    out["summary"] = {"chi_99": chi99}
    return out, lat


# ======================================================================== D
def section_noise(cfg, log):
    J, h, T, n = cfg["J"], cfg["h"], cfg["T"], cfg["noise_n"]
    lat = chain(n)
    Zb = z_site(n, lat.bulk)
    exact = observables(evolve(tfim_sparse(lat, J, h), psi0(n), T), lat)["z_bulk"]
    scales = cfg["zne_scales"]
    out = {"n": n, "T": T, "exact_z_bulk": exact, "p1_list": cfg["noise_p1"], "k_list": cfg["noise_k"], "zne_scales": scales,
           "p2_rule": f"p2 = {cfg['p2_factor']:g} p1",
           "amplification": {m: float(np.abs(zne_weights(scales, m)).sum()) for m in ("linear", "richardson")}, "grid": {}}
    for p1 in cfg["noise_p1"]:
        bed = FastDensityBackend(noise=noise_model(p1, cfg["p2_factor"]))
        g = {}
        for k in cfg["noise_k"]:
            circ = repeat(tfim_step(lat, J, h, T / k, 2), k)
            vals = [bed.expval(fold_global(circ, s), Zb) for s in scales]
            row = {"raw": vals[0], "folded": dict(zip(map(str, scales), vals)),
                   "zne_linear": zne(vals, scales, "linear"), "zne_richardson": zne(vals, scales, "richardson"),
                   "n_gates": len(circ.gates), "n_2q": circ.n_two_qubit_gates,
                   "expected_events": p1 * (len(circ.gates) - circ.n_two_qubit_gates) + min(1.0, cfg["p2_factor"] * p1) * circ.n_two_qubit_gates}
            for key in ("raw", "zne_linear", "zne_richardson"):
                row[f"err_{key}"] = abs(row[key] - exact)
            g[str(k)] = row
        out["grid"][f"{p1:g}"] = g
        best = {key: min(cfg["noise_k"], key=lambda k: g[str(k)][f"err_{key}"]) for key in ("raw", "zne_linear", "zne_richardson")}
        out.setdefault("k_star", {})[f"{p1:g}"] = best
        out.setdefault("best_err", {})[f"{p1:g}"] = {key: g[str(best[key])][f"err_{key}"] for key in best}
        log(f"[D] p1={p1:g}: err_raw(k) = " + ", ".join(f"{k}:{g[str(k)]['err_raw']:.2e}" for k in cfg["noise_k"])
            + f" | k*={best['raw']} ; ZNE-R best {out['best_err'][f'{p1:g}']['zne_richardson']:.2e} at k={best['zne_richardson']}")
    return out


# ======================================================================== E
def section_utility(cfg, be, lat, ki, log, rng):
    out = {"lattice": lat.name, "n": lat.n, "n_traj": cfg["n_traj"], "p1_list": cfg["util_p1"], "p2_rule": f"p2 = {cfg['p2_factor']:g} p1",
           "per_theta": {}}
    rs = cfg["record_steps"]
    for th in cfg["util_thetas"]:
        rec_ki = ki["per_theta"][tkey(th)]
        step = kicked_ising_step(lat, th)
        rec = {"theta": th, "steps": rs, "exact": {str(s): {kk: rec_ki["exact"][kk][s - 1] for kk in rec_ki["exact"]} for s in rs},
               "noisy": {}, "zne": {}, "mps_err": {}, "spd_err": {}}
        for p1 in cfg["util_p1"]:
            p2 = min(1.0, cfg["p2_factor"] * p1)
            t0 = time.perf_counter()
            multi = trajectory_observables_multi(step, lat, rs, p1, p2, cfg["n_traj"], be, rng)
            wall = time.perf_counter() - t0
            for s in rs:
                tr = multi[str(s)]
                tr["wall_s_all_depths"] = wall
                for kk in ("z_bulk", "zz_bulk", "m"):
                    tr[f"err_{kk}"] = abs(tr[kk] - rec["exact"][str(s)][kk])
            rec["noisy"][f"{p1:g}"] = {str(s): multi[str(s)] for s in rs}
            log(f"[E] θ={th:.2f} p1={p1:g}: err_z_bulk(step) = " + ", ".join(
                f"{s}:{rec['noisy'][f'{p1:g}'][str(s)]['err_z_bulk']:.3f}±{rec['noisy'][f'{p1:g}'][str(s)]['se_z_bulk']:.3f}" for s in rs)
                + f"  ({wall:.0f}s for {cfg['n_traj']} trajectories)")
        zc = cfg["util_zne"]
        if zc and abs(zc["theta"] - th) < 1e-9 and zc["p1"] in cfg["util_p1"]:
            p1 = zc["p1"]; p2 = min(1.0, cfg["p2_factor"] * p1); sc = zc["scales"]
            w = zne_weights(sc, "richardson")
            rec["zne_p1"] = p1; rec["zne_scales"] = sc; rec["zne_steps"] = zc["steps"]; rec["zne_n_traj"] = zc["n_traj"]
            t0 = time.perf_counter()
            for s in zc["steps"]:
                circ = repeat(step, s)
                base = rec["noisy"][f"{p1:g}"][str(s)]
                vals = [base["z_bulk"]]; ses = [base["se_z_bulk"]]
                for scale in sc[1:]:
                    tr = trajectory_observables(fold_global(circ, scale), lat, p1, p2, zc["n_traj"], be, rng)
                    vals.append(tr["z_bulk"]); ses.append(tr["se_z_bulk"])
                est = float(w @ np.asarray(vals)); se = float(math.sqrt(float(np.sum((w * np.asarray(ses)) ** 2))))
                rec["zne"][str(s)] = {"z_bulk": est, "se_z_bulk": se, "err_z_bulk": abs(est - rec["exact"][str(s)]["z_bulk"]),
                                      "folded_values": vals, "folded_se": ses}
            log(f"[E] θ={th:.2f} ZNE p1={p1:g} scales {sc} ({zc['n_traj']} trajectories per folded point, {time.perf_counter() - t0:.0f}s): "
                + ", ".join(f"{s}:{rec['zne'][str(s)]['err_z_bulk']:.3f}±{rec['zne'][str(s)]['se_z_bulk']:.3f}" for s in zc["steps"]))
        for chi in cfg["util_chis"]:
            if str(chi) in rec_ki["mps"]:
                rec["mps_err"][str(chi)] = {str(s): rec_ki["mps"][str(chi)]["err_z_bulk"][str(s)] for s in rs}
        for d in cfg["util_deltas"]:
            sp = rec_ki["spd"].get(f"{d:g}")
            if sp and sp.get("err_z_bulk"):
                rec["spd_err"][f"{d:g}"] = {str(s): (sp["err_z_bulk"][s - 1] if s <= sp["steps_done"] else None) for s in rs}
        out["per_theta"][tkey(th)] = rec
    return out


# ======================================================================== F
def headline(m, cfg):
    tr = m["trotter"]; nmax = str(max(map(int, tr["per_n"])))
    ch = m["chain_quench"]; cn = str(max(map(int, ch)))
    ki = m["kicked_ising"]; K = ki["steps"]; nz = m["noise"]; ut = m["utility"]
    th_u = tkey(cfg["util_thetas"][-1]); ru = ut["per_theta"][th_u]
    last = str(cfg["record_steps"][-1])
    noisy_last = {p: ru["noisy"][p][last]["err_z_bulk"] for p in ru["noisy"]}
    mps_last = {chi: ru["mps_err"][chi][last] for chi in ru["mps_err"]}
    spd_last = {d: ru["spd_err"][d].get(last) for d in ru["spd_err"]}
    chi_ref = str(max(map(int, mps_last))) if mps_last else None
    beats = {p: (chi_ref is not None and noisy_last[p] < mps_last[chi_ref]) for p in noisy_last}
    spd_budget_theta = {d: [th for th in ki["thetas"] if ki["per_theta"][tkey(th)]["spd"][f"{d:g}"]["status"] not in ("ok",)]
                        for d in ki["deltas"]}
    return {
        "trotter_slopes_nmax": {"n": int(nmax), **tr["per_n"][nmax]["slopes"]},
        "chain_quench_nmax": {"n": int(cn), "S_half_final": ch[cn]["S_half"][-1], "chi_1e-3_final": ch[cn]["chi_1e-3"][-1],
                              "t_chi_1e-3_exceeds_64": ch[cn]["t_chi_1e-3_exceeds_64"]},
        "kicked_ising": {"n": ki["lattice"]["n"], "steps": K,
                         "chi_99_at_last_step": ki["summary"]["chi_99"][str(K)] if str(K) in ki["summary"]["chi_99"] else None,
                         "S_half_at_last_step": {tkey(th): ki["per_theta"][tkey(th)]["S_half"][-1] for th in ki["thetas"]},
                         "spd_budget_exceeded_thetas": spd_budget_theta},
        "noise": {"k_star_raw": {p: nz["k_star"][p]["raw"] for p in nz["k_star"]},
                  "k_star_zne_richardson": {p: nz["k_star"][p]["zne_richardson"] for p in nz["k_star"]},
                  "best_err_raw": {p: nz["best_err"][p]["raw"] for p in nz["best_err"]},
                  "best_err_zne_richardson": {p: nz["best_err"][p]["zne_richardson"] for p in nz["best_err"]},
                  "amplification_richardson": nz["amplification"]["richardson"]},
        "utility": {"theta": ru["theta"], "step": int(last), "noisy_err_z_bulk": noisy_last, "mps_err_z_bulk": mps_last,
                    "spd_err_z_bulk": spd_last, "noisy_beats_largest_mps": beats,
                    "zne_err_z_bulk": ru["zne"][last]["err_z_bulk"] if ru.get("zne") else None},
    }


def load_hardware_records(out: Path) -> list[dict]:
    """Finished device records (results/hardware/ibm_<backend>_<job>.json); pending/dry-run files are skipped."""
    recs = []
    for f in sorted((out / "hardware").glob("ibm_*.json")) if (out / "hardware").exists() else []:
        d = json.loads(f.read_text())
        if d.get("rows"):
            d["plot_label"] = d["backend"] + (" +DD" if d.get("dynamical_decoupling") else "")
            recs.append(d)
    return recs


def main():
    args = parse_args("Hamiltonian simulation at laptop scale: Trotter, entanglement, MPS, sparse Pauli dynamics, noisy device",
                      lambda p: (p.add_argument("--n-traj", type=int, default=None, help="Pauli trajectories per point (default 150 full / 40 quick)"),
                                 p.add_argument("--spd-time-limit", type=float, default=None, help="seconds per sparse-Pauli-dynamics run"),
                                 p.add_argument("--replot", action="store_true", help="redraw figures from <out>/results.json"),
                                 p.add_argument("--resume", action="store_true", help="reuse finished sections from <out>/partial.json")))
    t0 = time.perf_counter()
    out = Path(args.out)
    if args.replot:
        d = json.loads((out / "results.json").read_text())
        hw = load_hardware_records(out)
        print("figures:", make_figures(d["metrics"], out, hw), f"({len(hw)} hardware record(s) overlaid)")
        return
    log = Log(out / "run.log")
    be = get_backend(args.backend, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    q = args.quick
    cfg = {
        "J": 1.0, "h": 1.0, "T": 2.0, "orders": [1, 2],
        "trotter_n": [8] if q else [8, 12, 16], "trotter_k": [2, 4, 8, 16] if q else [2, 4, 8, 16, 32, 64],
        "ent_chain_n": [10] if q else [16, 20], "ent_dt": 0.1, "ent_T": 2.0 if q else 4.0, "exact_max_n": 16,
        "hh": (1, 1) if q else (1, 2),
        "thetas": [0.4, 0.8, math.pi / 2] if q else [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, math.pi / 2],
        "ki_steps": 8 if q else 20, "record_steps": [4, 8] if q else [5, 10, 20],
        "chis": [4, 16, 64] if q else [4, 8, 16, 32, 64, 128],
        "deltas": [1e-1, 1e-2] if q else [1e-1, 1e-2, 1e-3, 1e-4],
        "spd_max_terms": 200_000 if q else 1_000_000,
        "spd_time_limit": args.spd_time_limit or (10.0 if q else 60.0),
        "noise_n": 8, "noise_k": [2, 4, 8, 16] if q else [2, 4, 8, 16, 32],
        "noise_p1": [0.0, 1e-3, 1e-2] if q else [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
        "zne_scales": [1, 3, 5], "p2_factor": 10.0,
        "util_thetas": [0.8] if q else [0.4, 0.8], "util_p1": [1e-3] if q else [1e-4, 1e-3],
        "n_traj": args.n_traj or (40 if q else 60),
        "util_zne": {"theta": 0.8, "p1": 1e-3, "scales": [1, 3], "steps": [8] if q else [20], "n_traj": (args.n_traj or (40 if q else 40))},
        "util_chis": [16, 64], "util_deltas": [1e-2, 1e-3] if not q else [1e-1, 1e-2],
        "quick": q, "backend": be.name,
    }
    log(f"backend {be.name}, seed {args.seed}, quick={q}")
    partial = out / "partial.json"
    metrics = {}
    if args.resume and partial.exists():
        d = json.loads(partial.read_text())
        if d.get("config") == {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}:
            metrics = d["metrics"]
            log(f"resuming: sections {list(metrics)} loaded from {partial}")
        else:
            log("partial.json has a different config; starting from scratch")

    def checkpoint():
        partial.write_text(json.dumps({"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
                                       "metrics": metrics}, default=float))

    if "trotter" not in metrics:
        metrics["trotter"] = section_trotter(cfg, be, log); checkpoint()
    if "chain_quench" not in metrics:
        metrics["chain_quench"] = section_chain_quench(cfg, be, log); checkpoint()
    if "kicked_ising" not in metrics:
        metrics["kicked_ising"], _ = section_kicked_ising(cfg, be, log); checkpoint()
    lat = heavy_hex(*cfg["hh"])
    if "noise" not in metrics:
        metrics["noise"] = section_noise(cfg, log); checkpoint()
    if "utility" not in metrics:
        metrics["utility"] = section_utility(cfg, be, lat, metrics["kicked_ising"], log, rng); checkpoint()
    th_t = tkey(cfg["util_thetas"][-1]); rk = metrics["kicked_ising"]["per_theta"][th_t]
    chi_t = str(max(c for c in cfg["util_chis"] if str(c) in rk["mps"]))
    metrics["timing"] = {"theta": cfg["util_thetas"][-1], "steps": cfg["ki_steps"], "n": lat.n,
                         "statevector_s": rk["t_statevector_full_s"],
                         f"mps_chi{chi_t}_s": rk["mps"][chi_t]["t_sim_s"][str(cfg["ki_steps"])],
                         "spd": {d: {"status": rk["spd"][f"{d:g}"]["status"], "total_time_s": rk["spd"][f"{d:g}"].get("total_time_s"),
                                     "peak_terms": rk["spd"][f"{d:g}"].get("peak_terms")} for d in cfg["deltas"]},
                         "noisy_trajectory_point_s": metrics["utility"]["per_theta"][th_t]["noisy"][f"{cfg['util_p1'][-1]:g}"][str(cfg["record_steps"][-1])]["wall_s_all_depths"]}
    metrics["headline"] = headline(metrics, cfg)
    log("[F] headline " + json.dumps(metrics["headline"], default=float))
    hw = load_hardware_records(out)
    figs = make_figures(metrics, out, hw)
    log("figures: " + ", ".join(figs))
    cfg_json = {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}
    write_results(out, cfg_json, metrics, be.name, args.seed, t0)
    if partial.exists():
        partial.unlink()
    log(f"wall-clock {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
