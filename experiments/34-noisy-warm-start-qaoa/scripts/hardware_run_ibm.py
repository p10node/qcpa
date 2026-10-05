"""Experiment 34 on an IBM Quantum device: how much of warm-started QAOA's edge survives real noise (README §5–§6).

Instances: MaxCut on seeded random 3-regular graphs, n ∈ --n (default 8, 12, 16; --per-n per size; graph seeds and the
GW warm start exactly as problems.py, so reg3_n8_k are README §5's instances) and the 3×3 one-hot assignment QUBOs
(9 qubits; assign3x3_k as in README §5). p = 1 angles are optimised NOISELESSLY with the experiment's own optimiser
(COBYLA ≤ --maxiter from the linear ramp, qcore `aer` statevector) and recorded in every item's meta.

Three circuits per instance, all measured in Z and transpiled onto the same physical qubits (layout_group = instance):
  qaoa_p1     standard QAOA p = 1 from |+>
  wsqaoa_p1   warm-started QAOA p = 1 (GW-rounded / greedy warm start, eps = 0.1)
  ws_product  the warm start's product state alone (n RY gates, no entangling gate)
Uniform sampling is analytic (exact spectrum), no circuit. 3-regular graphs are not heavy-hex subgraphs, so SWAPs are
allowed by default (--allow-swaps is on); the harness marks routed circuits (swaps = None) and records the ISA two-qubit
count and depth; routing overhead = n_2q − 2·n_2q_logical (an unrouted RZZ costs 2 CZ).

analyse(): per circuit the approximation ratio ⟨r⟩ (= mean cut / MaxCut for MaxCut), P(opt), P(feas) (assignment), shot
s.e., the device's best sample; the same for the noiseless statevector of the same circuit and for uniform sampling;
P(opt)/P_U; the fraction of the noiseless excess over uniform that survives; per instance the P(opt) (and P(feas)) edge
of WS-QAOA over its own product state on the device vs noiseless, and an expected-error-count Λ_hw of every transpiled
circuit from the backend's reported gate errors, next to the README's simulated crossing numbers.

    uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --backend fake:fez            # dry run
    uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --backend fake:fez --submit   # local noisy
    uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait
    uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --backend ibm_fez --job <ID> \\
        --params results/hardware/exp34-wsqaoa_pending_<ID>.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from qcore import get_backend
from qcore import hwjob
from qcore.hwjob import Item, run_cli
from noisy_wsqaoa.problems import maxcut_problems, assignment_problems
from noisy_wsqaoa.qaoa import qaoa_circuit, product_state_circuit, optimize, transfer_init
from noisy_wsqaoa.classical import uniform_sampling_baseline
from noisy_wsqaoa.noise_eval import observables

ROOT = Path(__file__).resolve().parents[1]
NAME = "exp34-wsqaoa"
MAX_QUBITS = 16
ARMS = ("qaoa_p1", "wsqaoa_p1", "ws_product")
_PROBLEMS: dict = {}                     # instance name -> noise_eval.Problem (filled by build, used by analyse)

# README §5 (exact density-matrix simulation; depolarising p1 on 1q gates, p2 = 10·p1 on 2q gates; all-to-all, RZZ native,
# no routing; Λ = p1·(N1q + 10·N2q) = expected number of depolarising events in the circuit)
README_REF = {
    "source": "experiments/34-noisy-warm-start-qaoa/README.md §5.2-§5.4, §6 (simulation, not hardware)",
    "noiseless_p1_group_means": {
        "maxcut_n8": {"p_opt": {"ws_product": 0.441, "qaoa_p1": 0.262, "wsqaoa_p1": 0.803}, "ws_over_product": 1.82},
        "maxcut_n10": {"p_opt": {"ws_product": 0.350, "qaoa_p1": 0.051, "wsqaoa_p1": 0.762}, "ws_over_product": 2.18},
        "assign_3x3": {"p_opt": {"ws_product": 5.9e-5, "qaoa_p1": 0.028, "wsqaoa_p1": 3.0e-4},
                       "p_feas": {"ws_product": 0.388, "qaoa_p1": 0.110, "wsqaoa_p1": 0.783}}},
    "ws_edge_over_product_vanishes_at_p1": {
        "maxcut_p1_median": {"n6": 0.0057, "n8": 0.0062, "n10": 0.0059}, "maxcut_p2_median": {"n6": 0.0038, "n8": 0.0038, "n10": 0.0037},
        "assignment_p_feas_p1": 0.0046, "assignment_p_feas_p2": 0.0028,
        "lambda_at_crossing_p1": {"n6": 0.65, "n8": 0.94, "n10": 1.13, "assignment_p_feas": 1.04},
        "summary": "WS-QAOA's P(opt)/P(feas) falls to its own product state's at p1 ≈ 0.004-0.006 (p2 = 10·p1), "
                   "i.e. after Λ ≈ 0.65-1.4 expected depolarising events; readout error does not move it"},
    "half_excess_over_uniform_p1_ws_p1": {"n6": 0.0085, "n8": 0.0066, "n10": 0.0051, "lambda": "0.96-1.01"},
    "n10_ws_p1_at_p1_1e-3": {"wsqaoa_p_opt": 0.670, "product_p_opt": 0.349, "ws_over_product": 1.9},
    "mitigated_crossing_ws_p1": "readout inversion + Richardson ZNE: p1* ≈ 0.0103-0.0123 (not applied here: raw counts only)",
}


# ----------------------------------------------------------------------------- helpers
def _setup_fake(backend, seed: int) -> None:
    """Local rehearsal only. (1) Seed the Aer simulation behind the fake backend (the harness leaves it unseeded): every
    sampler.run call (the harness makes one per circuit) gets its own seed 34000 + 1000·seed + k, so the arms are sampled
    independently and reproducibly (the local runtime service drops seed_simulator == 0, hence the offset).
    (2) Simulate with Aer's matrix-product-state
    method: exact here (no truncation at ≤ 18 active qubits) and ≈ 1.5-2.5× faster than the statevector trajectories
    Aer's 'automatic' picks for these noisy circuits; the calibration-derived noise model is unchanged."""
    backend.set_options(method="matrix_product_state")
    make = hwjob.make_sampler

    def seeded(backend, shots, dd=False, twirl=False):
        s = make(backend, shots, dd, twirl)
        run, k = s.run, iter(range(10 ** 6))

        def run_seeded(pubs, *a, **kw):
            s.options.simulator.seed_simulator = 34_000 + 1000 * seed + next(k)
            return run(pubs, *a, **kw)
        s.run = run_seeded
        return s
    hwjob.make_sampler = seeded


def _readme_instance_refs() -> dict:
    """Per-instance noiseless p = 1 values from results/results.json (README run, seed 0): reg3_n8_*, assign3x3_*."""
    p = ROOT / "results" / "results.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    arm_of = {("product", 0): "ws_product", ("standard", 1): "qaoa_p1", ("warm", 1): "wsqaoa_p1"}
    out = {}
    for r in d.get("records", []):
        a = arm_of.get((r["arm"], r["p"]))
        if a and r["p1"] == 0 and r["readout"] == 0:
            out.setdefault(r["instance"], {})[a] = {k: r[f"{k}_raw"] for k in ("ratio", "p_opt", "p_feas") if f"{k}_raw" in r}
    for inst in d.get("instances", []):
        for a, k in (("qaoa_p1", "standard_p1"), ("wsqaoa_p1", "warm_p1")):
            if inst["name"] in out and k in inst.get("angles", {}):
                out[inst["name"]][a]["x"] = inst["angles"][k]["x"]
    return out


def _best_of_shots(prob: np.ndarray, r: np.ndarray, shots: int) -> float:
    """E[max r over `shots` iid draws from prob] = Σ_v v (F(v)^S − F(v⁻)^S) (exact; same formula as the uniform control)."""
    vals, inv = np.unique(np.round(r, 12), return_inverse=True)
    pv = np.bincount(inv, weights=prob, minlength=len(vals))
    F = np.clip(np.cumsum(pv) / pv.sum(), 0, 1)
    Fp = np.concatenate([[0.0], F[:-1]])
    return float(np.sum(vals * (F ** shots - Fp ** shots)))


def _counts_metrics(counts: dict, pb, r_vec: np.ndarray) -> dict:
    keys = list(counts)
    assert all(len(k) == pb.n for k in keys), "bitstring width != instance size"
    c = np.array([counts[k] for k in keys], float)
    S = c.sum()
    idx = np.array([int(k, 2) for k in keys])         # qubit-ordered s[q] = qubit q  <->  big-endian diagonal index
    r = r_vec[idx]
    m = float(c @ r / S)
    out = {"shots": int(S), "ratio": m, "ratio_se": math.sqrt(float(c @ (r - m) ** 2) / S / S),
           "best_ratio": float(r.max()), "distinct": len(keys)}
    po = float(c[pb.opt_mask[idx]].sum() / S)
    out.update(p_opt=po, p_opt_se=math.sqrt(po * (1 - po) / S), optimum_seen=bool(pb.opt_mask[idx].any()))
    if pb.feas_mask is not None:
        pf = float(c[pb.feas_mask[idx]].sum() / S)
        out.update(p_feas=pf, p_feas_se=math.sqrt(pf * (1 - pf) / S))
    return out


def _ideal_metrics(prob: np.ndarray, pb, r_vec: np.ndarray, shots: int) -> dict:
    o = observables(prob, pb)
    out = {"ratio": o["ratio"], "p_opt": o["p_opt"], "best_of_shots_ratio": _best_of_shots(prob, r_vec, shots),
           "p_any_optimal_in_shots": float(1 - (1 - o["p_opt"]) ** shots)}
    if "p_feas" in o:
        out["p_feas"] = o["p_feas"]
    return out


def _error_budget(isa, target) -> dict:
    """Σ reported gate errors of the transpiled circuit (EPG; rz is virtual) and the README-style depolarising count
    Λ_hw = Σ_2q (4/3)·e + Σ_1q 2·e (a depolarising channel of probability p has average infidelity p(d−1)/d).
    Idle decoherence / crosstalk are not in it, so Λ_hw is a lower bound on the circuit's error load."""
    e1 = e2 = em = 0.0
    for inst in isa.data:
        name = inst.operation.name
        if name in ("barrier", "delay") or name not in target.operation_names:
            continue
        qargs = tuple(isa.find_bit(q).index for q in inst.qubits)
        props = target[name].get(qargs)
        e = getattr(props, "error", None) or 0.0
        if name == "measure":
            em += e
        elif len(qargs) == 2:
            e2 += e
        else:
            e1 += e
    return {"sum_err_1q": e1, "sum_err_2q": e2, "sum_err_readout": em, "lambda_hw": (4 / 3) * e2 + 2 * e1}


def _edge(a: dict, b: dict, key: str) -> dict:
    d = a[key] - b[key]
    se = math.hypot(a.get(f"{key}_se", 0.0), b.get(f"{key}_se", 0.0))
    return {"diff": d, "se": se if se > 0 else None, "z": d / se if se > 0 else None,
            "ratio": a[key] / b[key] if b[key] > 0 else None}


# ----------------------------------------------------------------------------- build
def build(args) -> list[Item]:
    if args.hw_fake:
        _setup_fake(args.hw_backend, args.seed)
    too_big = [n for n in args.n if n > MAX_QUBITS]
    if too_big:
        raise SystemExit(f"n > {MAX_QUBITS} not allowed: {too_big}")
    problems = maxcut_problems(args.n, args.per_n, args.seed) + (assignment_problems(args.n_assign, args.seed) if args.n_assign else [])
    if any(pb.n > MAX_QUBITS for pb in problems):
        raise SystemExit("an instance exceeds 16 qubits")
    n_circ = len(ARMS) * len(problems)
    if n_circ > args.max_circuits or n_circ * args.shots > args.max_circuits * 4000:
        raise SystemExit(f"{n_circ} circuits × {args.shots} shots exceeds the budget of {args.max_circuits} × 4000")
    params = {}
    if args.params:                      # reuse warm starts + angles of a submitted job (GW/COBYLA re-run not needed)
        for it in json.loads(Path(args.params).read_text())["items"]:
            params.setdefault(it["meta"]["instance"], {})[it["meta"]["arm"]] = it["meta"]
    refs = _readme_instance_refs()
    be = get_backend("aer", seed=args.seed)
    items = []
    for pb in problems:
        _PROBLEMS[pb.name] = pb
        if params:
            pb.warm = np.array(params[pb.name]["wsqaoa_p1"]["warm"], float)
        uni = uniform_sampling_baseline(pb.energies, args.shots, pb.feas_mask)
        exact = {"emin": pb.emin, "emax": pb.emax, "n_optimal_bitstrings": int(pb.opt_mask.sum()), "uniform": uni}
        if pb.kind == "maxcut":
            exact.update(maxcut=pb.info["maxcut"], gw_cut=pb.info["gw_cut"], gw_optimal=pb.info["gw_optimal"],
                         greedy_local_search_ratio=pb.info["greedy_ratio"])
        else:
            exact.update(optimal_cost=pb.info["optimal_cost"], greedy_cost=pb.info["greedy_cost"],
                         greedy_optimal=pb.info["greedy_optimal"], n_feasible=pb.info["n_feasible"])
        base = {"instance": pb.name, "group": pb.group, "kind": pb.kind, "n": pb.n, "layout_group": pb.name,
                "warm": [float(v) for v in pb.warm], "warm_eps": 0.1,
                "warm_bits": "".join(str(int(v > 0.5)) for v in pb.warm)}
        log = []
        for arm in ARMS:
            meta = {**base, "arm": arm}
            if arm == "ws_product":
                circ = product_state_circuit(pb.warm)
                meta["p"] = 0
            else:
                wv = pb.warm if arm == "wsqaoa_p1" else None
                if params:
                    m0 = params[pb.name][arm]
                    x, E, nfev, src = np.array(m0["x"]), m0["energy_noiseless"], m0["nfev"], f"params:{args.params}"
                else:
                    x, E, nfev, _ = optimize(be, pb.H, 1, transfer_init(1), warm=wv, maxiter=args.maxiter, H_circ=pb.H_circ)
                    src = f"COBYLA rhobeg 0.3 ≤ {args.maxiter} evals from linear ramp, qcore aer (noiseless)"
                circ = qaoa_circuit(pb.H_circ, x[:1], x[1:], wv)
                meta.update(p=1, x=[float(v) for v in x], gamma=float(x[0]), beta=float(x[1]), energy_noiseless=float(E),
                            ratio_noiseless_opt=(pb.emax - float(E)) / (pb.emax - pb.emin), nfev=int(nfev), angles_source=src)
                ref_x = refs.get(pb.name, {}).get(arm, {}).get("x")
                if ref_x is not None:
                    meta["readme_x_max_abs_diff"] = float(np.max(np.abs(np.array(ref_x) - x)))
                log.append(f"{arm} r={meta['ratio_noiseless_opt']:.4f} γ={x[0]:.4f} β={x[1]:.4f} ({nfev} ev)")
            meta.update(n_gates_logical=len(circ.gates), n_2q_logical=circ.n_two_qubit_gates)
            ex = dict(exact)
            if pb.name in refs and arm in refs[pb.name]:
                ex["readme_results_json"] = {k: v for k, v in refs[pb.name][arm].items() if k != "x"}
            items.append(Item(label=f"{pb.name}/{arm}", circuit=circ, meta=meta, exact=ex))
        cls = (f"GW cut {pb.info['gw_cut']:.0f}/{pb.info['maxcut']:.0f}" if pb.kind == "maxcut"
               else f"greedy cost {pb.info['greedy_cost']:.0f} vs opt {pb.info['optimal_cost']:.0f}")
        print(f"  {pb.name:14s} n={pb.n:2d} {cls}; " + "; ".join(log))
    return items


# ----------------------------------------------------------------------------- analyse
def analyse(items: list[Item], args) -> dict:
    be = get_backend("aer", seed=args.seed)
    target = args.hw_backend.target
    rows, by = [], {}
    for it in items:
        pb = _PROBLEMS[it.meta["instance"]]
        r_vec = pb.ratio_vector()
        dev = _counts_metrics(it.counts, pb, r_vec)
        prob = np.abs(be.statevector(it.circuit)) ** 2
        ideal = _ideal_metrics(prob, pb, r_vec, it.shots)
        uni = it.exact["uniform"] if it.exact["uniform"]["best_of_shots_ratio"] is not None and args.shots == it.shots \
            else uniform_sampling_baseline(pb.energies, it.shots, pb.feas_mask)
        pu = uni["p_optimal"]
        row = {"label": it.label, "instance": pb.name, "group": pb.group, "arm": it.meta["arm"], "n": pb.n,
               "n_2q": it.n_2q, "n_2q_logical": it.meta["n_2q_logical"], "depth_2q": it.depth_2q, "routed": it.swaps is None,
               "routing_overhead_2q": it.n_2q - 2 * it.meta["n_2q_logical"], "device": dev, "noiseless": ideal,
               "uniform": {k: uni[k] for k in ("p_optimal", "mean_ratio", "best_of_shots_ratio", "p_any_optimal_in_shots", "p_feasible") if k in uni},
               "p_opt_over_uniform": {"device": dev["p_opt"] / pu, "noiseless": ideal["p_opt"] / pu},
               "retained_excess_over_uniform": {
                   "ratio": (dev["ratio"] - uni["mean_ratio"]) / (ideal["ratio"] - uni["mean_ratio"]),
                   "p_opt": (dev["p_opt"] - pu) / (ideal["p_opt"] - pu) if abs(ideal["p_opt"] - pu) > 1e-12 else None},
               "error_budget": _error_budget(it.isa, target)}
        if "p_feas" in dev:
            pf = uni["p_feasible"]
            row["retained_excess_over_uniform"]["p_feas"] = (dev["p_feas"] - pf) / (ideal["p_feas"] - pf)
        if "readme_results_json" in it.exact:
            ref = it.exact["readme_results_json"]
            row["noiseless_vs_readme_max_abs_diff"] = max(abs(ideal[k] - ref[k]) for k in ref)
        for k in ("ratio", "p_opt", "p_feas"):
            for src in ("device", "noiseless"):
                v = row[src].get(k)
                assert v is None or -1e-9 <= v <= 1 + 1e-9, f"{it.label} {src} {k} = {v} outside [0, 1]"
        rows.append(row)
        by[(pb.name, it.meta["arm"])] = row

    instances = {}
    for name, pb in _PROBLEMS.items():
        if (name, "wsqaoa_p1") not in by:
            continue
        ws, pr, st = by[(name, "wsqaoa_p1")], by[(name, "ws_product")], by[(name, "qaoa_p1")]
        keys = ["p_opt"] + (["p_feas"] if pb.feas_mask is not None else []) + ["ratio"]
        e = {"group": pb.group, "n": pb.n}
        for k in keys:
            dev_e, id_e = _edge(ws["device"], pr["device"], k), _edge(ws["noiseless"], pr["noiseless"], k)
            e[f"ws_minus_product_{k}"] = {"device": dev_e, "noiseless": id_e,
                                          "retained_fraction": dev_e["diff"] / id_e["diff"] if abs(id_e["diff"]) > 1e-12 else None}
            e[f"ws_minus_standard_{k}"] = {"device": _edge(ws["device"], st["device"], k),
                                           "noiseless": _edge(ws["noiseless"], st["noiseless"], k)}
        e["lambda_hw"] = {a: by[(name, a)]["error_budget"]["lambda_hw"] for a in ARMS}
        e["p_opt_over_uniform_device"] = {a: by[(name, a)]["p_opt_over_uniform"]["device"] for a in ARMS}
        instances[name] = e

    groups = {}
    for g in sorted({r["group"] for r in rows}, key=lambda s: (s.startswith("assign"), len(s), s)):
        G = {}
        for a in ARMS:
            rs = [r for r in rows if r["group"] == g and r["arm"] == a]
            G[a] = {f"{src}_{k}": float(np.mean([r[src][k] for r in rs])) for src in ("device", "noiseless")
                    for k in ("ratio", "p_opt", "p_feas") if k in rs[0][src]}
            G[a].update(uniform_p_opt=float(np.mean([r["uniform"]["p_optimal"] for r in rs])),
                        n_2q=float(np.mean([r["n_2q"] for r in rs])), n_2q_logical=float(np.mean([r["n_2q_logical"] for r in rs])),
                        lambda_hw=float(np.mean([r["error_budget"]["lambda_hw"] for r in rs])))
        ies = [v for v in instances.values() if v["group"] == g]
        key = "p_feas" if g.startswith("assign") else "p_opt"
        G["ws_minus_product_" + key] = {
            "device_mean": float(np.mean([v[f"ws_minus_product_{key}"]["device"]["diff"] for v in ies])),
            "noiseless_mean": float(np.mean([v[f"ws_minus_product_{key}"]["noiseless"]["diff"] for v in ies])),
            "instances_device_edge_gt_2se": sum((v[f"ws_minus_product_{key}"]["device"]["z"] or 0) > 2 for v in ies),
            "instances_device_edge_lt_minus_2se": sum((v[f"ws_minus_product_{key}"]["device"]["z"] or 0) < -2 for v in ies),
            "n_instances": len(ies)}
        groups[g] = G

    # ------- printed summary
    print(f"\n  {'circuit':30s} {'2q':>4s} {'log':>3s} {'Λhw':>5s} | {'ratio dev':>14s} {'ideal':>6s} | {'P(opt) dev':>15s} {'ideal':>6s} {'/P_U':>7s}"
          f" | {'P(feas) dev':>11s} {'ideal':>6s}")
    for r in rows:
        d, i = r["device"], r["noiseless"]
        pf = f"{d['p_feas']:.3f} {i['p_feas']:6.3f}" if "p_feas" in d else ""
        print(f"  {r['label']:30s} {r['n_2q']:4d} {r['n_2q_logical']:3d} {r['error_budget']['lambda_hw']:5.2f} | {d['ratio']:.3f}±{d['ratio_se']:.3f}  {i['ratio']:6.3f} | "
              f"{d['p_opt']:.4f}±{d['p_opt_se']:.4f} {i['p_opt']:6.3f} {r['p_opt_over_uniform']['device']:7.1f} | {pf}")
    print("\n  WS-QAOA minus its product state (device vs noiseless):")
    for name, v in instances.items():
        k = "p_feas" if "ws_minus_product_p_feas" in v else "p_opt"
        e = v[f"ws_minus_product_{k}"]
        print(f"  {name:14s} {k:6s} device {e['device']['diff']:+.4f} ± {e['device']['se']:.4f} (z {e['device']['z']:+.1f})"
              f"  noiseless {e['noiseless']['diff']:+.4f}  retained {e['retained_fraction'] if e['retained_fraction'] is None else round(e['retained_fraction'], 3)}"
              f"  Λ_hw(ws) {v['lambda_hw']['wsqaoa_p1']:.2f}")

    cmp = [r["noiseless_vs_readme_max_abs_diff"] for r in rows if "noiseless_vs_readme_max_abs_diff" in r]
    return {"config": {"n": args.n, "per_n": args.per_n, "n_assign": args.n_assign, "p": 1, "warm_eps": 0.1, "maxiter": args.maxiter,
                       "arms": list(ARMS), "shots": args.shots, "seed": args.seed, "angles": "optimised noiselessly (qcore aer)",
                       "repair": "none: experiment 34 has no repair routine (README §6 checklist item 3); P(feas) is raw"},
            "readme_reference": README_REF,
            "noiseless_vs_readme_results_json": {"circuits_compared": len(cmp), "max_abs_diff": max(cmp) if cmp else None},
            "groups": groups, "instances": instances, "circuits": rows,
            "how_to_read": {
                "ws_minus_product_p_opt.device": "P(opt) edge of WS-QAOA over its own warm-start product state on the device "
                                                 "(z = diff/s.e.); README: vanishes at p1 ≈ 0.004-0.006, Λ ≈ 0.65-1.4",
                "retained_fraction": "device edge / noiseless edge (1 = fully survives, ≤ 0 = gone)",
                "retained_excess_over_uniform": "(device − uniform) / (noiseless − uniform) per circuit",
                "routing_overhead_2q": "ISA two-qubit gates − 2 × logical RZZ (an unrouted RZZ is 2 CZ): what SWAP routing adds",
                "lambda_hw": "Σ (4/3)·EPG_2q + 2·EPG_1q of the transpiled circuit, comparable to the README's Λ (lower bound: no idle errors)",
                "p_opt_over_uniform": "per-shot P(opt) / uniform P(opt) (exact spectrum)"}}


def _extra(p) -> None:
    p.add_argument("--n", type=int, nargs="+", default=[8, 12, 16], help="MaxCut sizes (3-regular, ≤ 16)")
    p.add_argument("--per-n", type=int, default=2, help="MaxCut instances per size")
    p.add_argument("--n-assign", type=int, default=2, help="3×3 assignment instances (9 qubits each)")
    p.add_argument("--maxiter", type=int, default=100, help="COBYLA evaluations (noiseless angle optimisation)")
    p.add_argument("--max-circuits", type=int, default=24, help="budget: circuits (shots ≤ max-circuits × 4000 in total)")
    p.add_argument("--params", default=None, help="reuse warm starts + angles from a dry-run/pending record (use with --job)")
    p.set_defaults(allow_swaps=True, out=str(ROOT / "results" / "hardware"))


if __name__ == "__main__":
    run_cli(NAME, build, analyse, extra=_extra,
            description="Experiment 34 on IBM hardware: QAOA vs WS-QAOA vs the warm-start product state, p = 1 (qcore.hwjob)")
