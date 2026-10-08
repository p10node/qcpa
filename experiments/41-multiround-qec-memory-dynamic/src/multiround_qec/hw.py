"""build(args) / analyse(items, args) for qcore.hwjob — shared by scripts/hardware_run_ibm.py and run.py.

Plan. Repetition-code Z-memory on one line of 2 d_max − 1 physical qubits (device.choose_line), codes nested and
centred on it. Passive circuits (syndromes decoded afterwards = Pauli frame) at every (d, rounds) for |0…0⟩ and a few
for |1…1⟩; active circuits (real-time LUT correction with if_test after every round, feedforward.py) at small d,
each with its passive twin (same d, rounds, state) in the plan. Every circuit is the qiskit conversion of the noiseless
Stim circuit of decode.MemoryModel; the decoder works on that circuit's DEM.

Referee numbers (Item.exact, computed at build time from the backend's current calibration): Stim samples of the
calibration-noise model of exactly that circuit on exactly those qubits, decoded by the same decoders the device
data go through.
"""
from __future__ import annotations

import importlib.util
import json
import math
import zlib
from pathlib import Path

import numpy as np

from .convert import embed, stim_to_qiskit
from .decode import MemoryModel, counts_to_records, fit_uniform_p, flatness, per_round_rates
from .device import calibration_from_target, choose_line, delay_dt, line_summary
from .feedforward import emulate_active, make_feedforward, majority_fail, split_records, undo_active
from .stats import eps_interval, fit_eps, lambda_global, lambda_pair, newcombe_diff, profile_eps, rate
from .stimgen import CalibrationNoise, UniformNoise, detector_probabilities

NAME = "exp41-multiround-qec"
STATES = {0: "zero", 1: "one"}

DEFAULT = dict(ds=[3, 5, 7, 9, 11, 13], rounds=[1, 2, 4, 8], ones_ds=[3, 7, 13], ones_rounds=[4],
               active_ds=[3], active_states=[0, 1], active_rounds=[4])
FULL = dict(ds=[3, 5, 7, 9, 13, 17, 25], rounds=[1, 2, 4, 8, 16], ones_ds=[3, 7, 13, 25], ones_rounds=[4, 16],
            active_ds=[3, 5], active_states=[0, 1], active_rounds=[4, 8])

# Experiment 37, README §5.11 (job db1afrqvog1s73fhskag on ibm_fez, 2026-10-05): ONE round, final readout only.
EXP37_ONE_ROUND = {
    "job": "db1afrqvog1s73fhskag", "backend": "ibm_fez", "rounds": 1, "shots": 4000,
    "lambda_10us_idle": {"lambda": 4.0, "ci": [3.1, 5.3], "p_fit": 0.0278, "p_ci": [0.0257, 0.0305]},
    "one_tau0": {"ler": {"3": 1.0e-3, "5": 0.0, "7": 0.0, "9": 0.0, "11": 0.0, "13": 0.0}, "p_fit": 0.0050, "p_ci": [0.0030, 0.0083]},
    "zero_tau0": {"ler": {str(d): 0.0 for d in (3, 5, 7, 9, 11, 13)}, "p_fit_upper": 0.0038},
    "bad_qubit": "physical 69 (ancilla) flipped 10 % with |0…0⟩ and no idling (median ancilla 2.8 %)",
    "source": "experiments/37-qec-decoder-benchmark/README.md §5.11 (read-only)",
}


# ----------------------------------------------------------------------------------------------- CLI options
def add_options(p) -> None:
    p.add_argument("--full", action="store_true", help=f"the full plan {FULL} (≈ 140 QPU s)")
    p.add_argument("--ds", type=int, nargs="+", default=None, help=f"|0…0⟩ distances (default {DEFAULT['ds']})")
    p.add_argument("--rounds", type=int, nargs="+", default=None, help=f"|0…0⟩ rounds (default {DEFAULT['rounds']})")
    p.add_argument("--ones-ds", type=int, nargs="*", default=None)
    p.add_argument("--ones-rounds", type=int, nargs="*", default=None)
    p.add_argument("--active-ds", type=int, nargs="*", default=None, help="active-correction distances (LUT size 2^(d-1))")
    p.add_argument("--active-states", type=int, nargs="*", default=None)
    p.add_argument("--active-rounds", type=int, nargs="*", default=None)
    p.add_argument("--ff-style", choices=["tree", "flat"], default="flat",
                   help="feed-forward encoding: one if_test per register value (flat; the only form IBM QPUs accept — "
                        "'Nested conditionals are not allowed', job db3l1esvf2bc73ctclvg failed with error 1524 on the tree) "
                        "or nested if_test on syndrome bits (tree; fake backends only)")
    p.add_argument("--line", type=int, nargs="*", default=None, help="pin the physical line (default: chosen from calibration)")
    p.add_argument("--no-idle-delays", action="store_true", help="omit the explicit delays on idling qubits")
    p.add_argument("--stim-shots", type=int, default=20000, help="Stim shots per circuit for the referee predictions")
    p.add_argument("--fake-method", default="matrix_product_state", help="Aer method for fake-backend rehearsals")
    p.add_argument("--path-expansions", type=int, default=50_000)


def plan_from_args(args) -> list[tuple[str, int, int, int]]:
    base = FULL if getattr(args, "full", False) else DEFAULT
    g = lambda k: getattr(args, k) if getattr(args, k, None) is not None else base[k]  # noqa: E731
    specs = [("passive", d, R, 0) for d in g("ds") for R in g("rounds")]
    specs += [("passive", d, R, 1) for d in g("ones_ds") for R in g("ones_rounds")]
    act = [("active", d, R, s) for d in g("active_ds") for s in g("active_states") for R in g("active_rounds")]
    for _, d, R, s in act:                                     # every active circuit gets its passive twin
        if ("passive", d, R, s) not in specs:
            specs.append(("passive", d, R, s))
    specs += act
    out, seen = [], set()
    for s in specs:
        if s not in seen:
            seen.add(s)
            out.append(s)
    for _, d, R, _ in out:
        if d < 3 or d % 2 == 0 or R < 1:
            raise SystemExit("distances must be odd and ≥ 3, rounds ≥ 1")
    for k, d, _, _ in out:
        if k == "active" and d > 7:
            raise SystemExit("active correction is limited to d ≤ 7 (the if_test table has 2^(d-1) − 1 entries)")
    return out


def label_of(kind, d, R, state) -> str:
    return f"{kind[:3]}_d{d:02d}_r{R:02d}_{STATES[state]}"


def cost_factor(R: int) -> float:
    return max(1.0, R / 4)


# ----------------------------------------------------------------------------------------------- build
_MODELS: dict[tuple, MemoryModel] = {}


def model_of(d, R, state) -> MemoryModel:
    k = (d, R, state)
    if k not in _MODELS:
        _MODELS[k] = MemoryModel(d, R, state)
    return _MODELS[k]


def _pending_line(args) -> list[int] | None:
    """For --job: the line recorded at submission (the calibration, hence the chosen line, may have changed)."""
    if not getattr(args, "job", None):
        return None
    p = Path(args.out) / f"{NAME}_pending_{args.job}.json"
    if not p.exists():
        return None
    rec = json.loads(p.read_text())
    for it in rec.get("items", []):
        line = (it.get("meta") or {}).get("line")
        if line:
            return [int(q) for q in line]
    return None


def predict(m: MemoryModel, model, shots: int, seed: int, active: bool, twirled=None) -> dict:
    """Stim referee: sample the noisy model of this circuit, decode with the calibration-prior MWPM, majority vote and
    the greedy per-round LUT; for an active circuit the greedy emulation IS the device's direct readout. `twirled`:
    the same calibration with the state-independent idle twirl, reported for its MWPM LER only (a model check)."""
    rec = m.sample(model, shots, seed)
    mt = m.matcher(model)
    f_mw, f_mv, f_gr = m.mwpm_fail(rec, mt), m.majority_fail(rec), m.greedy_fail(rec)
    dp = detector_probabilities(m.dem(model))
    by_round = [float(dp[m.det_round == t].mean()) for t in range(m.rounds + 1)]
    out = {"stim_shots": shots, "mwpm_calib": rate(f_mw.sum(), shots), "majority": rate(f_mv.sum(), shots),
           "greedy_lut": rate(f_gr.sum(), shots), "detector_rate_by_round": by_round,
           "model": f"calibration, idle {model.idle_model}"}
    if active:
        out["active_direct"] = out["greedy_lut"]
    if twirled is not None:
        rt = m.sample(twirled, shots, seed + 1)
        out["twirled_idle_mwpm"] = rate(m.mwpm_fail(rt, m.matcher(twirled)).sum(), shots)
    return out


def build(args):
    from qcore.hwjob import Item
    be = args.hw_backend
    target = be.target
    cal = calibration_from_target(target, be.num_qubits, be)
    plan = plan_from_args(args)
    dmax = max(d for _, d, _, _ in plan)
    L = 2 * dmax - 1
    t_round = max(cal.t_meas.values()) + max(cal.t_reset.values()) + cal.t_cz * 2
    pinned = args.line or _pending_line(args)
    if getattr(args, "job", None) and not pinned:
        print(f"[{NAME}] WARNING: --job without the pending record or --line: the line is re-chosen from today's "
              "calibration and may differ from the submitted one (decoding is unaffected; the per-qubit map and the "
              "calibration prior would then refer to the wrong qubits). Pass --line from the submission record.")
    if pinned:
        if len(pinned) < L:
            raise SystemExit(f"--line has {len(pinned)} qubits, the plan needs {L}")
        line = list(pinned[:L])
        G = {tuple(sorted(e)) for e in be.coupling_map.get_edges()}
        if not all(tuple(sorted((line[i], line[i + 1]))) in G for i in range(L - 1)):
            raise SystemExit("--line is not a path of the backend coupling map")
        info = {"line": line, "pinned": True}
    else:
        info = choose_line(be, cal, L, [d for _, d, _, _ in plan], t_round, args.path_expansions)
    line = info["line"]
    n_mr = delay_dt(target, max(cal.t_meas[q] + cal.t_reset[q] for q in line))
    n_m = delay_dt(target, max(cal.t_meas[q] for q in line))
    delays = None if args.no_idle_delays else {"MR": n_mr, "M": n_m}
    args.exp41 = {"line_choice": info, "line_calibration": line_summary(cal, line), "plan": plan,
                  "idle_delay_dt": delays, "dt_s": target.dt, "calibration_source": cal.source,
                  "opt_level_requested": args.opt_level}
    # level 2/3 VF2Layout re-places a full-width circuit by its own error score (on fake:fez it moved d = 13 onto the
    # T1 outlier qubit 87); level 1 keeps the trivial layout, i.e. the line chosen here (checked below).
    if args.opt_level != 1:
        print(f"[{NAME}] opt level {args.opt_level} → 1: keeps the chosen line (VF2Layout at 2/3 re-places the circuits)")
        args.opt_level = 1
    print(f"[{NAME}] line of {L} qubits (outlier level {info.get('outlier_level', 'pinned')}): {line}")
    print(f"[{NAME}] idle delays {delays} (dt = {target.dt * 1e9:.2f} ns); {len(plan)} circuits")
    items = []
    for kind, d, R, s in plan:
        m = model_of(d, R, s)
        off = dmax - d
        phys = line[off:off + 2 * d - 1]
        ff = make_feedforward(d, list(range(0, 2 * d - 1, 2)), args.ff_style) if kind == "active" else None
        qc = stim_to_qiskit(m.circuit, idle_delay_dt=delays, feedforward=ff, name=label_of(kind, d, R, s))
        big = embed(qc, phys, be.num_qubits)
        noise = CalibrationNoise(cal, dict(enumerate(phys)), state=s)
        tw = CalibrationNoise(cal, dict(enumerate(phys)), state=s, idle_model="twirled")
        seed = zlib.crc32(f"{args.seed}|{kind}|{d}|{R}|{s}".encode()) & 0x7FFFFFFF
        ex = predict(m, noise, args.stim_shots, seed, kind == "active", twirled=tw)
        items.append(Item(label=label_of(kind, d, R, s), circuit=big, exact=ex,
                          meta={"kind": kind, "d": d, "rounds": R, "state": s, "phys": phys, "line": line,
                                "final_register": "final", "layout_group": "line", "cost_factor": cost_factor(R),
                                "ff_style": args.ff_style if kind == "active" else None,
                                "n_measurements": m.n_meas, "n_detectors": m.n_det}))
    _check_layout(items, be, args.seed)
    if args.hw_fake and getattr(args, "submit", False):
        configure_fake_rehearsal(be, line, args.fake_method, args.seed)
    return items


def _check_layout(items, be, seed) -> None:
    """Transpile the largest circuit at level 1 / no routing and verify its operations sit on the chosen qubits."""
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    ref = max(items, key=lambda it: it.circuit.size())
    isa = generate_preset_pass_manager(optimization_level=1, backend=be, seed_transpiler=seed, routing_method="none").run(ref.circuit)
    used = {isa.find_bit(q).index for inst in isa.data for q in inst.qubits if inst.operation.name != "barrier"}
    if not used <= set(ref.meta["phys"]):
        raise SystemExit(f"layout check failed: {ref.label} uses {sorted(used - set(ref.meta['phys']))} outside its qubits")


def configure_fake_rehearsal(be, line, method, seed) -> None:
    """Local noisy rehearsal on a fake backend (Aer through the runtime's local mode): the fake backend's own
    calibration noise model (depolarising + thermal relaxation on gates, readout error, T1/T2 relaxation on delays),
    pruned to the qubits of the line (Aer re-serialises the whole 156-qubit model for every circuit, ≈ 20 s each) and
    with T2 capped at 2 T1 (some fake calibrations violate it and Aer's relaxation pass refuses them). Method
    `matrix_product_state`: the noise has amplitude damping (not Clifford, so no stabilizer method) and the circuits
    hold product states plus one CX's worth of entanglement, so MPS is exact here and fast."""
    if importlib.util.find_spec("qiskit_aer") is None:
        raise SystemExit("the local noisy rehearsal needs qiskit-aer")
    from qiskit.circuit import Delay
    from qiskit_aer.noise import NoiseModel
    from qiskit_aer.noise.passes import RelaxationNoisePass
    if getattr(be, "sim", None) is None and hasattr(be, "_setup_sim"):
        be._setup_sim()
    nm = be.options.noise_model
    keep = set(line)
    try:
        new = NoiseModel(basis_gates=nm.basis_gates)
        for name, dd in nm._local_quantum_errors.items():
            for qs, err in dd.items():
                if set(qs) <= keep:
                    new.add_quantum_error(err, name, qs)
        for qs, err in nm._local_readout_errors.items():
            if set(qs) <= keep:
                new.add_readout_error(err, qs)
        for p in nm._custom_noise_passes:
            if isinstance(p, RelaxationNoisePass):
                t1 = [float(x) for x in p._t1s]
                t2 = [float(min(b, 2 * a)) for a, b in zip(p._t1s, p._t2s)]
                p1 = None if p._p1s is None else [float(x) for x in p._p1s]
                new._custom_noise_passes.append(RelaxationNoisePass(t1s=t1, t2s=t2, dt=p._dt, op_types=Delay,
                                                                    excited_state_populations=p1))
        be.set_options(noise_model=new)
        print(f"[{NAME}] fake rehearsal: noise model pruned to the {len(keep)} line qubits, T2 ≤ 2 T1, method {method}")
    except AttributeError as e:          # Aer internals moved: fall back to the full model (slow but correct)
        print(f"[{NAME}] fake rehearsal: could not prune the noise model ({e}); using the full one")
    be.set_options(method=method, seed_simulator=seed)
    # qiskit's BackendSamplerV2 (what the runtime's local mode runs) passes seed_simulator=None to backend.run unless
    # the sampler's own simulator seed is set, which qcore.hwjob.make_sampler does not do; None overrides the backend
    # option and every rehearsal would draw a fresh random seed. Inject a per-call seed (seed, seed+1, … — one call
    # per circuit in the harness) so the rehearsal record is reproducible.
    if not getattr(be, "_exp41_seeded", False):
        orig, counter = be.run, [0]

        def run(circuits, **opts):
            if opts.get("seed_simulator") is None:
                opts["seed_simulator"] = seed + counter[0]
                counter[0] += 1
            return orig(circuits, **opts)
        be.run = run
        be._exp41_seeded = True


# ----------------------------------------------------------------------------------------------- analyse
def _records(it) -> np.ndarray:
    if it.joint is None:
        raise ValueError(f"{it.label}: no joint counts (dynamic-circuit registers missing)")
    rec = counts_to_records(it.joint)
    if rec.shape[1] != it.meta["n_measurements"]:
        raise ValueError(f"{it.label}: joint record has {rec.shape[1]} bits, expected {it.meta['n_measurements']}")
    return rec


def _phys_used(it) -> list[int]:
    pq = it.physical_qubits or []
    return [pq[q] if q < len(pq) else q for q in it.meta["phys"]]


def analyse_item(it, cal, args) -> dict:
    kind, d, R, s = it.meta["kind"], it.meta["d"], it.meta["rounds"], it.meta["state"]
    m = model_of(d, R, s)
    rec_raw = _records(it)
    rec = undo_active(rec_raw, d, R) if kind == "active" else rec_raw          # passive-equivalent record
    n = rec.shape[0]
    det, obs = m.detectors(rec)
    phys = _phys_used(it)
    calm = CalibrationNoise(cal, dict(enumerate(phys)), state=s)
    up = fit_uniform_p([m], [det.sum(0)], [n], args_p_lo(args), args_p_hi(args))
    f_cal = m.mwpm_fail(rec, m.matcher(calm))
    f_uni = m.mwpm_fail(rec, m.matcher(UniformNoise(up["p"])))
    f_mv = m.majority_fail(rec)
    f_gr = m.greedy_fail(rec)
    out = {"kind": kind, "d": d, "rounds": R, "state": s, "shots": n, "physical_qubits": phys,
           "mwpm_calib": rate(f_cal.sum(), n), "mwpm_uniform": rate(f_uni.sum(), n), "uniform_p": up,
           "majority": rate(f_mv.sum(), n), "greedy_lut": rate(f_gr.sum(), n),
           "eps_per_round_mwpm_calib": eps_interval(int(f_cal.sum()), n, R)}
    if kind == "active":
        S, M = split_records(rec_raw, d, R)
        f_direct = majority_fail(M, s)
        out["active_direct"] = rate(f_direct.sum(), n)
        out["active_direct_equals_greedy_on_undone_record"] = bool(np.array_equal(f_direct, f_gr))
        out["corrections_fired_per_round"] = float((S.reshape(n, R, -1).any(-1)).mean())
    # detector statistics
    pr = per_round_rates(m, det)
    out["detector_rate_by_round"] = pr["by_round"]
    out["flatness"] = flatness(pr["by_round"], n, d - 1)
    S, M = split_records(rec, d, R)
    data_flip = (M ^ s).mean(0)
    grid = np.array(pr["by_ancilla_round"])
    anc_rate = grid[:, :R].mean(1)                       # syndrome layers only (the final layer involves the data)
    out["per_qubit"] = {"data": {str(phys[2 * i]): float(data_flip[i]) for i in range(d)},
                        "ancilla_detector_rate": {str(phys[2 * i + 1]): float(anc_rate[i]) for i in range(d - 1)},
                        "ancilla_first_round": {str(phys[2 * i + 1]): float(S[:, 0, i].mean()) for i in range(d - 1)}}
    # device vs Stim referee (calibration model on the same qubits)
    ex = it.exact or {}
    cmp = {}
    for key in ("mwpm_calib", "majority", "greedy_lut", "active_direct"):
        if key in ex and key in out:
            pp = max(ex[key]["rate"], 0.5 / ex[key]["n"])
            k = out[key]["k"]
            cmp[key] = {"device": out[key]["rate"], "stim": ex[key]["rate"], "ratio": out[key]["rate"] / pp,
                        "z": (k - n * pp) / math.sqrt(n * pp * (1 - pp))}
    out["vs_stim"] = cmp
    return out


def args_p_lo(args):
    return getattr(args, "p_min", 1e-4)


def args_p_hi(args):
    return getattr(args, "p_max", 0.2)


def _series(circ: dict, state: int, decoder: str) -> dict | None:
    rows = [c for c in circ.values() if c["kind"] == "passive" and c["state"] == state]
    ds = sorted({c["d"] for c in rows})
    if not ds:
        return None
    per_d = {}
    for d in ds:
        rr = sorted((c for c in rows if c["d"] == d), key=lambda c: c["rounds"])
        per_d[str(d)] = series_point([c["rounds"] for c in rr], [c[decoder]["k"] for c in rr], [c[decoder]["n"] for c in rr])
        per_d[str(d)]["ler"] = [c[decoder]["rate"] for c in rr]
    return series_lambdas(ds, per_d)


def series_point(Rs, ks, ns) -> dict:
    """ε per round at one d. Primary: A = 1, 1 − 2 LER(R) = (1 − 2ε)^R over every R measured (the brief's
    ε_R = (1 − (1 − 2 LER_R)^{1/R}) / 2, pooled by maximum likelihood; preparation and final readout are charged to the
    rounds). Secondary: A free (the slope in R alone; needs ≥ 2 round counts and enough failures — with few failures
    it can put everything into A and report ε → 0)."""
    f1 = fit_eps(Rs, ks, ns, fit_A=False)
    out = {"rounds": Rs, "failures": ks, "shots": ns, "eps": f1["eps"], "ci": f1["ci"],
           "upper_bound_only": f1["upper_bound_only"]}
    if len(set(Rs)) >= 2:
        fa = fit_eps(Rs, ks, ns, fit_A=True)
        out.update({"eps_Afree": fa["eps"], "ci_Afree": fa["ci"], "A": fa.get("A")})
    return out


def series_lambdas(ds, per_d) -> dict:
    """Λ_{d→d+2} (adjacent pairs) and the global Λ from log ε_d linear in d, profile-likelihood 95 % intervals; A = 1
    (primary) and A free."""
    have = sum(sum(v["failures"]) for v in per_d.values()) > 0
    P = {d: profile_eps(per_d[str(d)]["rounds"], per_d[str(d)]["failures"], per_d[str(d)]["shots"], False) for d in ds}
    pairs = {f"{a}->{b}": (lambda_pair(P[a], P[b], b - a) if sum(per_d[str(a)]["failures"]) else None)
             for a, b in zip(ds, ds[1:])}          # None: no failure at the smaller d, nothing to compare
    out = {"per_d": per_d, "lambda_pairs": pairs,
           "lambda_global": lambda_global(ds, [P[d] for d in ds]) if have else None}
    if all("eps_Afree" in per_d[str(d)] for d in ds) and have:
        PA = {d: profile_eps(per_d[str(d)]["rounds"], per_d[str(d)]["failures"], per_d[str(d)]["shots"], True) for d in ds}
        out["lambda_global_Afree"] = lambda_global(ds, [PA[d] for d in ds])
    return out


def analyse(items, args) -> dict:
    cal = calibration_from_target(args.hw_backend.target, args.hw_backend.num_qubits, args.hw_backend)
    circ = {it.label: analyse_item(it, cal, args) for it in items}
    out = {"config": {"plan": [list(p) for p in plan_from_args(args)], "decoders": {
        "mwpm_calib": "PyMatching on the DEM of the circuit with per-qubit calibration noise (CalibrationNoise)",
        "mwpm_uniform": "PyMatching on the DEM at the uniform p fitted to this circuit's detector counts",
        "majority": "majority vote of the final data bits only (ignores all syndromes) — baseline",
        "greedy_lut": "per-round min-weight lookup on the raw syndrome (what the active controller does), then majority"},
        "exp41": getattr(args, "exp41", None)}, "circuits": circ}
    # LER vs (d, R): ε per round, Λ
    series = {}
    for s in (0, 1):
        for dec in ("mwpm_calib", "mwpm_uniform", "majority"):
            sr = _series(circ, s, dec)
            if sr:
                series[f"{STATES[s]}_{dec}"] = sr
    out["series"] = series
    # joint uniform p per state
    jp = {}
    for s in (0, 1):
        sel = [it for it in items if it.meta["state"] == s and it.meta["kind"] == "passive"]
        if sel:
            ms, ks, ns = [], [], []
            for it in sel:
                m = model_of(it.meta["d"], it.meta["rounds"], s)
                det, _ = m.detectors(_records(it))
                ms.append(m)
                ks.append(det.sum(0))
                ns.append(det.shape[0])
            jp[STATES[s]] = fit_uniform_p(ms, ks, ns, args_p_lo(args), args_p_hi(args))
    out["uniform_p_joint"] = jp
    # active vs passive twin
    act = {}
    for lab, c in circ.items():
        if c["kind"] != "active":
            continue
        twin = circ.get(label_of("passive", c["d"], c["rounds"], c["state"]))
        a = {"active_direct": c["active_direct"], "active_mwpm_calib_after_undo": c["mwpm_calib"],
             "consistency_direct_equals_greedy_on_undone": c["active_direct_equals_greedy_on_undone_record"],
             "corrections_fired_per_round": c["corrections_fired_per_round"]}
        if twin:
            a.update({"twin": label_of("passive", c["d"], c["rounds"], c["state"]),
                      "twin_greedy_lut": twin["greedy_lut"], "twin_mwpm_calib": twin["mwpm_calib"], "twin_majority": twin["majority"],
                      "feedforward_cost": newcombe_diff(c["active_direct"]["k"], c["active_direct"]["n"],
                                                        twin["greedy_lut"]["k"], twin["greedy_lut"]["n"]),
                      "active_vs_mwpm": newcombe_diff(c["active_direct"]["k"], c["active_direct"]["n"],
                                                      twin["mwpm_calib"]["k"], twin["mwpm_calib"]["n"])})
        it = next(i for i in items if i.label == lab)
        a["stim_active_direct"] = (it.exact or {}).get("active_direct")
        a["t_ff_fit"] = fit_t_ff(it, cal, c, twin, args)
        act[lab] = a
    out["active"] = act
    # per-qubit map (every circuit, by family) and bad qubits: judged on the passive |0…0⟩ circuits (no T1 decay of
    # the data, so a high rate is a readout / gate / reset outlier, as in experiment 37's zero_tau0 family)
    flip = {}
    for c in circ.values():
        fam = f"{c['kind'][:3]}_{STATES[c['state']]}"
        for role, key in (("data", "data"), ("ancilla", "ancilla_detector_rate")):
            for q, v in c["per_qubit"][key].items():
                r = flip.setdefault(q, {"role": role, "by_family": {}})
                r["by_family"].setdefault(fam, []).append(v)
    fmap = {}
    for q, r in sorted(flip.items(), key=lambda x: int(x[0])):
        fmap[q] = {"role": r["role"], **{f: float(np.mean(v)) for f, v in r["by_family"].items()}}
    bad = []
    for role in ("data", "ancilla"):
        vals = {q: r.get("pas_zero") for q, r in fmap.items() if r["role"] == role and r.get("pas_zero") is not None}
        if vals:
            med = float(np.median(list(vals.values())))
            bad += [{"qubit": int(q), "role": role, "rate_pas_zero": v, "role_median": med}
                    for q, v in vals.items() if v > 2 * med and v - med > 0.01]
    out["flip_map"] = fmap
    out["flip_map_note"] = ("data: final-readout flip rate (bit ⊕ prepared value), mean over the family's circuits; "
                            "ancilla: detector firing rate over the syndrome rounds")
    out["bad_qubits"] = bad
    out["exp37_one_round"] = EXP37_ONE_ROUND
    out["checks"] = {
        "active_direct_equals_greedy_on_undone_record": all(a["consistency_direct_equals_greedy_on_undone"] for a in act.values()),
        "line_respected": all(_phys_used(it) == it.meta["phys"] for it in items),
        "records_match_stim_measurement_count": True}
    out["headline"] = headline(out)
    _print(out)
    return out


def fit_t_ff(it, cal, c, twin, args) -> dict | None:
    """Feed-forward latency as an extra idle window t_ff on the data after every round (calibration T1/T2 channel,
    biased idle model). Calibrated against the passive twin measured in the same job, so the model's baseline offset
    cancels: Δ_device = LER(active, direct) − LER(twin, greedy lookup in software) is matched to
    Δ_model(t_ff) = LER_model(t_ff) − LER_model(0); the interval comes from Newcombe's interval on Δ_device. In a |0…0⟩
    memory amplitude damping flips nothing, so Δ_model ≈ 0 and t_ff is not identifiable (reported as None)."""
    if twin is None:
        return None
    d, R, s = c["d"], c["rounds"], c["state"]
    m = model_of(d, R, s)
    phys = c["physical_qubits"]
    grid = [0.0, 0.25e-6, 0.5e-6, 1e-6, 2e-6, 4e-6, 8e-6, 16e-6]
    shots = max(getattr(args, "stim_shots", 20000), 20000)
    curve = []
    for t in grid:
        model = CalibrationNoise(cal, dict(enumerate(phys)), t_ff=t, state=s)
        rec = m.noisy(model, active_ff=True).compile_sampler(seed=zlib.crc32(f"tff|{d}|{R}|{s}".encode()) & 0x7FFFFFFF).sample(shots)
        curve.append(float(m.greedy_fail(rec.astype(np.uint8)).mean()))
    curve = np.array(curve)
    dcurve = np.maximum.accumulate(curve - curve[0])
    fc = newcombe_diff(c["active_direct"]["k"], c["active_direct"]["n"], twin["greedy_lut"]["k"], twin["greedy_lut"]["n"])
    identifiable = dcurve[-1] > 10 * math.sqrt(curve[0] * (1 - curve[0]) / shots) + 1e-4

    def inv(v):
        if v <= 0:
            return 0.0
        if v >= dcurve[-1]:
            return None
        return float(np.interp(v, dcurve, grid))
    out = {"t_ff_grid_s": grid, "stim_active_ler": curve.tolist(), "stim_shots": shots, "delta_device": fc,
           "identifiable": bool(identifiable)}
    if identifiable:
        out.update({"t_ff_s": inv(fc["diff"]), "ci_s": [inv(fc["ci"][0]), inv(fc["ci"][1])],
                    "note": "0 = no extra error over the passive twin; None = beyond 16 µs"})
    else:
        out.update({"t_ff_s": None, "ci_s": None,
                    "note": "not identifiable: the model's LER does not grow with t_ff for this state (|0…0⟩ does not decay)"})
    return out


def headline(m: dict) -> dict:
    h = {}
    for key, sr in m["series"].items():
        g = sr["lambda_global"]
        h[key] = {"eps_per_round": {d: [v["eps"], v["ci"]] for d, v in sr["per_d"].items()},
                  "lambda_global": None if g is None else [g["lambda"], g["ci"], g["text"], g["verdict"]]}
    for lab, a in m["active"].items():
        h[lab] = {"active_direct": a["active_direct"]["rate"], "twin_greedy": a.get("twin_greedy_lut", {}).get("rate"),
                  "twin_mwpm": a.get("twin_mwpm_calib", {}).get("rate"),
                  "feedforward_cost": a.get("feedforward_cost"), "t_ff_s": (a.get("t_ff_fit") or {}).get("t_ff_s")}
    return h


def _print(m: dict) -> None:
    print(f"\n{'label':22s} {'MWPM-cal':>18s} {'MWPM-uni':>9s} {'p_uni':>7s} {'majority':>9s} {'greedy':>9s} {'stim MWPM':>9s} {'z':>6s} {'det/round (first, mid, last)':>30s}")
    for lab, c in m["circuits"].items():
        v = c["vs_stim"].get("mwpm_calib", {})
        br = c["detector_rate_by_round"]
        print(f"{lab:22s} {c['mwpm_calib']['rate']:.2e} [{c['mwpm_calib']['ci'][1]:.1e}] {c['mwpm_uniform']['rate']:9.2e} "
              f"{c['uniform_p']['p']:7.4f} {c['majority']['rate']:9.2e} {c['greedy_lut']['rate']:9.2e} "
              f"{v.get('stim', float('nan')):9.2e} {v.get('z', float('nan')):6.1f} "
              f"{br[0]:.3f} {br[len(br) // 2]:.3f} {br[-1]:.3f}"
              + (f"  active direct {c['active_direct']['rate']:.2e}" if "active_direct" in c else ""))
    for k, sr in m["series"].items():
        g = sr["lambda_global"]
        eps = ", ".join(f"d={d}: {v['eps']:.2e}" if sum(v["failures"]) else f"d={d}: < {v['ci'][1]:.1e}"
                        for d, v in sr["per_d"].items())
        print(f"- {k}: ε/round {eps}" + (f"; {g['text']} ({g['verdict']})" if g else ""))
    for lab, a in m["active"].items():
        fc = a.get("feedforward_cost")
        print(f"- {lab}: direct {a['active_direct']['rate']:.3e} vs twin greedy {a.get('twin_greedy_lut', {}).get('rate', float('nan')):.3e}"
              f" (Δ {fc['diff']:+.2e} [{fc['ci'][0]:+.1e}, {fc['ci'][1]:+.1e}])" if fc else "")
    print(f"bad qubits {m['bad_qubits']}; checks {m['checks']}; uniform p joint "
          f"{ {k: round(v['p'], 5) for k, v in m['uniform_p_joint'].items()} }")
