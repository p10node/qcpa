"""build / analyse for qcore.hwjob (scripts/hardware_run_ibm.py) — also used by run.py, so the laptop referee, the
fake rehearsal and a device run go through the same circuits and the same analysis.

Plan (default, one SamplerV2 job, 2 000 shots):
  holographic: families {ghz_z, ghz_x, xi5_z, tfim4} × L ∈ {25, 50, 100, 200}   (16 dynamic circuits, 2–3 qubits)
  unitary:     xi5_z on a SWAP-free path, L ∈ {25, 50, 100}                       (3 circuits, L + 1 qubits)
  --full: + families {xi5_x, xi15_z, prod_z}, + L = 300, + unitary ghz_z.
meta["cost_factor"] = max(1, L/40) for the holographic circuits (L mid-circuit measure + reset ≈ L × 3.2 µs on Heron).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import analysis as A
from . import device as D
from . import mps as M
from . import noise as N
from . import states as S
from . import tfim as T
from .circuits import holographic_circuit, unitary_circuit

NAME = "exp42-holographic-mps"
DEFAULT_FAMILIES = ["ghz_z", "ghz_x", "xi5_z", "tfim4"]
FULL_EXTRA_FAMILIES = ["xi5_x", "xi15_z", "prod_z"]
DEFAULT_L = [25, 50, 100, 200]
FULL_EXTRA_L = [300]
DEFAULT_UNITARY = {"xi5_z": [25, 50, 100]}
FULL_EXTRA_UNITARY = {"ghz_z": [25, 50, 100]}
DEFAULT_SHOTS = 2000

_CTX: dict = {}          # device context of the last build (star, path, calibration, noise params)
_SPEC_CACHE: dict = {}


# ----------------------------------------------------------------------------- families
def family_spec(name: str, g: float = T.G_DEFAULT) -> S.StateSpec:
    key = (name, g)
    if key in _SPEC_CACHE:
        return _SPEC_CACHE[key]
    if name == "tfim4":
        sp = T.chi4_spec(g)
    else:
        base, mem = name.rsplit("_", 1)
        theta = {"ghz": 0.0, "prod": math.pi / 2}.get(base)
        if theta is None:
            if not base.startswith("xi"):
                raise ValueError(f"unknown family {name!r}")
            theta = S.theta_for_xi(float(base[2:]))
        sp = S.markov(theta, mem, name=name)
    sp.meta["label"] = name
    _SPEC_CACHE[key] = sp
    return sp


def add_options(p) -> None:
    p.add_argument("--full", action="store_true", help="bigger plan: + L = 300, + families xi5_x xi15_z prod_z, + unitary ghz_z")
    p.add_argument("--L", type=int, nargs="+", default=None, help="chain lengths of the holographic circuits")
    p.add_argument("--families", nargs="+", default=None,
                   help="holographic families: ghz_z ghz_x xi5_z xi5_x xi15_z prod_z tfim4 (xiN_m = Markov with ξ = N, memory m)")
    p.add_argument("--unitary-L", type=int, nargs="*", default=None, help="L of the unitary (no-reuse) xi5_z baseline; empty = none")
    p.add_argument("--star", type=int, nargs="+", default=None, help="pin the star: P B0 [B1] (physical qubits)")
    p.add_argument("--path", type=int, nargs="+", default=None, help="pin the unitary-baseline path (physical qubits)")
    p.add_argument("--g", type=float, default=T.G_DEFAULT, help="TFIM field of the χ = 4 state")
    p.add_argument("--fake-method", default="matrix_product_state", help="Aer method for fake-backend rehearsals")
    p.add_argument("--no-idle-delays", action="store_true", help="omit the explicit bond delays (not recommended)")
    p.add_argument("--fit-reset", action="store_true", help="also fit a reset error in the per-reuse noise model")


def plan_from_args(args) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    fams = list(args.families) if args.families else DEFAULT_FAMILIES + (FULL_EXTRA_FAMILIES if args.full else [])
    Ls = sorted(set(args.L)) if args.L else DEFAULT_L + (FULL_EXTRA_L if args.full else [])
    holo = [(f, L) for f in fams for L in Ls]
    if args.unitary_L is not None:
        uni = [("xi5_z", L) for L in sorted(set(args.unitary_L))]
    else:
        um = dict(DEFAULT_UNITARY)
        if args.full:
            um.update(FULL_EXTRA_UNITARY)
        uni = [(f, L) for f, Ls_ in um.items() for L in Ls_]
    return holo, uni


def cost_factor(L: int) -> float:
    return max(1.0, L / 40.0)


def label_of(kind: str, fam: str, L: int) -> str:
    return f"{'holo' if kind == 'holo' else 'unit'}_{fam}_L{L:03d}"


# ----------------------------------------------------------------------------- device context
def _pending(args) -> dict | None:
    if not getattr(args, "job", None):
        return None
    p = Path(args.out) / f"{NAME}_pending_{args.job}.json"
    if not p.exists():
        return None
    rec = json.loads(p.read_text())
    out = {}
    for it in rec.get("items", []):
        m = it.get("meta") or {}
        if m.get("star") and "star" not in out:
            out["star"] = m["star"]
        if m.get("path") and len(m["path"]) > len(out.get("path", [])):   # the longest baseline path (L = 100 → 101 qubits)
            out["path"] = m["path"]
    return out or None


def device_context(args, need_path: int) -> dict:
    be = args.hw_backend
    cal = D.calibration(be)
    G = D.coupling_graph(be)
    pend = _pending(args) or {}
    if getattr(args, "job", None) and not (args.star or pend.get("star")):
        print(f"[{NAME}] WARNING: --job without the pending record or --star: the star is re-chosen from today's "
              "calibration and may differ from the submitted one; pass --star/--path from the submission record")
    if args.star or pend.get("star"):
        st = [int(q) for q in (args.star or [pend["star"]["p"]] + pend["star"]["bonds"])]
        p, bonds = st[0], st[1:]
        for b in bonds:
            if not G.has_edge(p, b):
                raise SystemExit(f"--star: {b}-{p} is not a coupler of {be.name}")
        star = {"p": p, "bonds": bonds, "pinned": True}
    else:
        star = D.choose_star(be, cal, n_bonds=2, n2q=(2, 2), weights=(4.0, 1.0))
    if len(star["bonds"]) < 2:
        raise SystemExit("the χ = 4 state needs a star with two bond qubits (P B0 B1)")
    path = None
    if need_path:
        if args.path or pend.get("path"):
            path = [int(q) for q in (args.path or pend["path"])]
            if len(path) < need_path or not all(G.has_edge(path[i], path[i + 1]) for i in range(need_path - 1)):
                raise SystemExit(f"--path must be a path of ≥ {need_path} coupled qubits")
            pinfo = {"path": path[:need_path], "pinned": True}
        else:
            pinfo = D.choose_path(be, cal, need_path, avoid=set([star["p"]] + star["bonds"]))
            if pinfo["path"] is None:
                pinfo = D.choose_path(be, cal, need_path)
        path = pinfo["path"]
    else:
        pinfo = None
    t = be.target
    ti = D.t_idle(cal, star["p"])
    idle_dt = 0 if args.no_idle_delays else D.delay_dt(t, ti)
    ctx = {"cal": cal, "star": star, "path_info": pinfo, "path": path, "t_idle": ti, "idle_dt": idle_dt,
           "dt": float(t.dt), "backend": be.name, "fake": bool(args.hw_fake)}
    ctx["star_summary"] = D.star_summary(cal, star)
    return ctx


def calibration_noise(ctx: dict, spec: S.StateSpec, reset: bool = False) -> N.NoiseParams:
    """Calibration model (no free parameter) for a holographic family on the chosen star: per gate thermal
    relaxation over its duration + the depolarising remainder of its calibrated error (Aer's split), bond relaxation
    over the idle, readout of p (properties: asymmetric)."""
    cal, star = ctx["cal"], ctx["star"]
    p = star["p"]
    bonds = star["bonds"][:spec.k]
    loc = bonds + [p]                                   # local index -> physical qubit
    relax = {j: (cal["t1"][q], min(cal["t2"][q], 2 * cal["t1"][q])) for j, q in enumerate(loc)}
    t1q, t2q = cal["t_sx"], cal["t_2q_median"]
    p1 = {j: N.depol_param_given_relax(cal["sx"][q] or 0.0, [relax[j]], t1q) for j, q in enumerate(loc)}
    p2 = {}
    for g in spec.step:
        if len(g[1]) == 2:
            a, b = sorted(g[1])
            p2[(a, b)] = N.depol_param_given_relax(D.edge_error(cal, loc[a], loc[b]), [relax[a], relax[b]], t2q)
    t_idle = ctx["idle_dt"] * ctx["dt"]
    t1 = {j: cal["t1"][q] for j, q in enumerate(bonds)}
    t2 = {j: min(cal["t2"][q], 2 * cal["t1"][q]) for j, q in enumerate(bonds)}
    e01, e10 = D.readout_pair(cal, p, "properties")
    return N.NoiseParams(p1=p1, p2=p2, t_idle=t_idle, t1=t1, t2=t2, e01=e01, e10=e10,
                         reset_err=(0.5 * (e01 + e10) if reset else 0.0), gate_relax=relax, t_2q=t2q, t_1q=t1q)


def unitary_step_time(be, path: list[int], seed: int = 0) -> float:
    """Per-site duration of the unitary baseline from the transpiled ISA of two short chains (difference of the 12-
    and 4-site circuits, or shorter ones on a short path), so the idle delays track the device's own gate durations."""
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    sp = family_spec("xi5_z")
    durs = []
    n = len(path) - 1
    La, Lb = max(1, min(4, n // 3)), min(12, n)
    for L in (La, Lb):
        qc = unitary_circuit(sp, L, path[:L + 1], be.num_qubits)
        pm = generate_preset_pass_manager(optimization_level=1, backend=be, seed_transpiler=seed,
                                          initial_layout=list(range(be.num_qubits)), routing_method="none")
        isa = pm.run(qc)
        durs.append(float(isa.estimate_duration(be.target)))
    return max((durs[1] - durs[0]) / max(Lb - La, 1), 1e-8)


def unitary_noise_inputs(ctx: dict, L: int, idle_after: list[float]) -> dict:
    cal, path = ctx["cal"], ctx["path"]
    q = path[:L + 1]
    ro = [D.readout_pair(cal, x, "properties") for x in q[:L]]
    return {"p2_edges": [4 / 3 * D.edge_error(cal, q[i], q[i + 1]) for i in range(L)],
            "p1_q": [2 * (cal["sx"][x] or 0.0) for x in q], "idle_after": idle_after,
            "t1_q": [cal["t1"][x] for x in q[:L]], "e01_q": [r[0] for r in ro], "e10_q": [r[1] for r in ro]}


# ----------------------------------------------------------------------------- referee chains
def exact_chain(fam: str, L: int, g: float) -> M.Chain:
    return M.chain(family_spec(fam, g), L)


def model_chain(item_meta: dict, ctx: dict, variant: str = "cal") -> M.Chain:
    fam, L, kind = item_meta["family"], item_meta["L"], item_meta["kind"]
    sp = family_spec(fam, item_meta.get("g", T.G_DEFAULT))
    if kind == "holo":
        nz = calibration_noise(ctx, sp, reset=(variant == "cal_reset"))
        return M.Chain(N.instrument(sp, nz), N.init_rho(sp, nz), L)
    ui = unitary_noise_inputs(ctx, L, [x * ctx["dt"] for x in item_meta["idle_dt_per_site"]])
    Ks = N.path_instruments(sp, L, **ui)
    nz0 = N.NoiseParams(p1={0: ui["p1_q"][0]})
    return M.Chain(Ks, N.init_rho(sp, nz0), L)


def exact_summary(ch: M.Chain, rmax: int = 30) -> dict:
    z = ch.z()
    L = ch.L
    C = ch.cov_matrix()
    cb = A.cbar_from_cov(C, None, L // 2)
    r = np.arange(1, len(cb) + 1)
    f = A.fit_decay_exact(r, cb, rmax=min(rmax, len(cb)))
    return {"z_first": float(z[0]), "z_mid": float(z[L // 2]), "z_last": float(z[-1]),
            "cbar_r1": float(cb[0]), "cbar_r5": float(cb[4]) if len(cb) > 4 else None,
            "lambda_fit_r_le_30": f["lambda"] if f else None}


# ----------------------------------------------------------------------------- build
def build(args):
    from qcore.hwjob import Item
    be = args.hw_backend
    holo, uni = plan_from_args(args)
    need_path = (max(L for _, L in uni) + 1) if uni else 0
    ctx = device_context(args, need_path)
    _CTX.clear()
    _CTX.update(ctx)
    star = ctx["star"]
    g = args.g
    print(f"[{NAME}] star p = {star['p']}, bonds {star['bonds']} (outlier level {star.get('outlier_level', 'pinned')}); "
          f"bond idle per reuse {ctx['t_idle'] * 1e6:.2f} µs → delay {ctx['idle_dt']} dt")
    if need_path:
        print(f"[{NAME}] unitary-baseline path of {len(ctx['path'] or [])} qubits "
              f"(longest clean path {(ctx['path_info'] or {}).get('longest')}): {ctx['path']}")
    items = []
    for fam, L in holo:
        sp = family_spec(fam, g)
        phys = star["bonds"][:sp.k] + [star["p"]]
        qc = holographic_circuit(sp, L, phys, be.num_qubits, ctx["idle_dt"], name=label_of("holo", fam, L))
        ex = M.chain(sp, L)
        nz = calibration_noise(ctx, sp)
        pr = M.Chain(N.instrument(sp, nz), N.init_rho(sp, nz), L)
        meta = {"kind": "holo", "family": fam, "L": L, "chi": sp.chi, "g": g if fam == "tfim4" else None,
                "theta": sp.meta.get("theta"), "memory": sp.meta.get("memory"),
                "xi_exact": sp.meta.get("xi_exact"), "lambda_exact": sp.meta.get("lambda_exact"),
                "star": {"p": star["p"], "bonds": star["bonds"]}, "phys": phys,
                "final_register": "sites", "layout_group": "star", "cost_factor": cost_factor(L),
                "idle_dt": ctx["idle_dt"], "n_2q_per_site": sp.n_2q(), "noise_calibration": nz.public()}
        exact = {"xi": sp.meta.get("xi_exact"), "lambda": sp.meta.get("lambda_exact"), **exact_summary(ex)}
        exact["calibration_prediction"] = exact_summary(pr)
        items.append(Item(label_of("holo", fam, L), qc, meta=meta, exact=exact))
    if uni:
        t_step = unitary_step_time(be, ctx["path"], args.seed)
        ctx["unitary_step_s"] = t_step
        print(f"[{NAME}] unitary baseline: {t_step * 1e9:.0f} ns per site (ISA estimate); idle delays = 0.9 × remaining sites × that")
        for fam, L in uni:
            sp = family_spec(fam, g)
            path = ctx["path"][:L + 1]
            idle = [D.delay_dt(be.target, 0.9 * (L - 1 - i) * t_step) for i in range(L)]
            qc = unitary_circuit(sp, L, path, be.num_qubits, idle, name=label_of("unit", fam, L))
            meta = {"kind": "unit", "family": fam, "L": L, "chi": 2, "theta": sp.meta.get("theta"),
                    "memory": sp.meta.get("memory"), "xi_exact": sp.meta.get("xi_exact"),
                    "lambda_exact": sp.meta.get("lambda_exact"), "path": path, "final_register": "sites",
                    "layout_group": f"path{L}", "cost_factor": 1.0, "idle_dt_per_site": idle,
                    "unitary_step_ns": t_step * 1e9}
            ex = M.chain(sp, L)
            pr = model_chain(meta, ctx)
            exact = {"xi": sp.meta.get("xi_exact"), "lambda": sp.meta.get("lambda_exact"), **exact_summary(ex),
                     "calibration_prediction": exact_summary(pr)}
            items.append(Item(label_of("unit", fam, L), qc, meta=meta, exact=exact))
    args.exp42 = {"star": star, "star_summary": ctx["star_summary"], "path_info": ctx["path_info"],
                  "t_idle_s": ctx["t_idle"], "idle_dt": ctx["idle_dt"], "dt_s": ctx["dt"],
                  "unitary_step_s": ctx.get("unitary_step_s"), "plan": {"holo": holo, "unitary": uni},
                  "chi4": {k: v for k, v in T.load_or_optimise(g).items() if k != "params"}}
    if args.hw_fake and getattr(args, "submit", False):
        used = set([star["p"]] + star["bonds"]) | set(ctx["path"] or [])
        configure_fake_rehearsal(be, sorted(used), args.fake_method, args.seed)
    return items


def configure_fake_rehearsal(be, qubits, method: str, seed: int) -> None:
    """Local rehearsal on a fake backend: its own calibration noise model (depolarising + thermal relaxation on gates,
    asymmetric readout error, T1/T2 relaxation on `delay`) pruned to the qubits used (Aer re-serialises the whole
    156-qubit model per circuit otherwise) with T2 capped at 2 T1 (Aer refuses T2 > 2 T1 on delays). Method
    matrix_product_state: exact here (2–3 active qubits for the holographic circuits, a χ = 2 chain for the unitary
    baseline) and the only Aer method that holds the 101-qubit baseline."""
    from qiskit.circuit import Delay
    from qiskit_aer.noise import NoiseModel
    from qiskit_aer.noise.passes import RelaxationNoisePass
    if getattr(be, "sim", None) is None and hasattr(be, "_setup_sim"):
        be._setup_sim()
    nm = be.options.noise_model
    keep = set(qubits)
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
        print(f"[{NAME}] fake rehearsal: noise model pruned to {len(keep)} qubits, T2 ≤ 2 T1, method {method}")
    except AttributeError as e:
        print(f"[{NAME}] fake rehearsal: could not prune the noise model ({e}); using the full one")
    # one Aer thread: these circuits are tiny per shot, and multi-threaded parallel shots thrash on a loaded laptop
    # (measured: 100× slower at load 70 on 10 cores); statevector for the 2–3-qubit holographic circuits, the
    # requested method (MPS) for the wide unitary baseline — chosen per circuit by its number of active qubits.
    be.set_options(method=method, seed_simulator=seed, max_parallel_threads=1)
    if not getattr(be, "_exp42_method_wrap", False):
        orig = be.run

        def run(circuits, **opts):
            circs = circuits if isinstance(circuits, (list, tuple)) else [circuits]
            n_act = max(len({c.find_bit(q).index for inst in c.data if inst.operation.name != "barrier"
                             for q in inst.qubits}) for c in circs)
            if "method" not in opts:
                opts["method"] = "statevector" if n_act <= 12 else method
            return orig(circuits, **opts)
        be.run = run
        be._exp42_method_wrap = True


# ----------------------------------------------------------------------------- analyse
def _ctx_for_analysis(items, args) -> dict:
    if _CTX:
        return _CTX
    raise RuntimeError("analyse() needs the device context of build() (same process)")


def analyse(items, args) -> dict:
    ctx = _ctx_for_analysis(items, args)
    g = args.g
    per = {}
    summaries = {}
    for it in items:
        m = it.meta
        L = m["L"]
        bits = A.bits_from_counts(it.counts, L)
        ex = exact_chain(m["family"], L, g)
        mo = model_chain(m, ctx)
        s = A.summarise(bits, ex, mo, seed=args.seed)
        s["_bits"] = A.shuffle_rows(bits, args.seed + 1)
        summaries[it.label] = s
        per[it.label] = {"kind": m["kind"], "family": m["family"], "L": L, **A.compact(s)}
        if m["kind"] == "holo":
            per[it.label]["model_with_reset_error"] = variant_summary(ex, model_chain(m, ctx, "cal_reset"), s)
        else:                       # the unitary chain's bias comes from idle T1 of early sites, not a build-up
            per[it.label]["bias_buildup"] = None
    fits = fit_all(items, summaries, ctx, args)
    out = {"per_circuit": per, "noise_fit": fits, "headline": headline(items, per, fits, ctx),
           "star_summary": ctx["star_summary"], "path": ctx.get("path"),
           "arrays": {lab: {k: s[k] for k in ("z", "z_se", "z_exact", "z_model", "cbar", "cbar_se", "cbar_exact",
                                               "cbar_model", "fidelity_proxy") if k in s}
                      for lab, s in summaries.items()}}
    _print(out)
    return out


def variant_summary(ex: M.Chain, mo: M.Chain, s: dict) -> dict:
    """Expected decay ratio (same r range as the data fit) and 3-site TVD / fidelity of a model variant."""
    L = ex.L
    cbm = A.cbar_from_cov(mo.cov_matrix(), None, L // 2)
    cbe = np.asarray(s["cbar_exact"])
    r = np.arange(1, len(cbm) + 1)
    fd = s.get("fit_device")
    fm, fe = A.fit_decay_like(r, cbm, fd), A.fit_decay_like(r, cbe, fd)
    Pe, Pm = ex.window_marginals(3), mo.window_marginals(3)
    return {"decay_ratio": (fm["lambda"] / fe["lambda"]) if fm and fe else None,
            "tvd3_mean": float(A.tvd_rows(Pm, Pe).mean()), "fid3_mean": float(A.bhattacharyya_rows(Pm, Pe).mean()),
            "z_late_mean": float(np.mean(mo.z()[L // 2:]))}


# ----------------------------------------------------------------------------- noise-model fit
FIT_KEYS = ("gamma", "dephase", "depol", "e01", "e10")
N_FIT_BATCHES = 5


def _fit_base(ctx, sp) -> N.NoiseParams:
    nz = calibration_noise(ctx, sp)
    nz.t_idle = 0.0                              # idle relaxation is replaced by the free per-reuse channels
    return nz


def fit_noise(datasets: list[dict], ctx: dict, keys=FIT_KEYS, x0: dict | None = None, fixed: dict | None = None) -> dict:
    """Weighted least squares of the per-reuse noise model on ⟨Z_i⟩ and C̄(r) of several circuits.
    datasets: {"spec", "L", "z", "z_se", "cbar", "cbar_se"}."""
    from scipy.optimize import least_squares
    fixed = fixed or {}
    x0 = x0 or {}
    lo = np.zeros(len(keys))
    hi = np.array([0.5] * len(keys))
    start = np.array([min(max(x0.get(k, 0.01), 1e-5), 0.49) for k in keys])

    def params(x, sp):
        nz = _fit_base(ctx, sp)
        for k, v in zip(keys, x):
            setattr(nz, k, float(v))
        for k, v in fixed.items():
            setattr(nz, k, float(v))
        return nz

    def resid(x):
        out = []
        for d in datasets:
            sp = d["spec"]
            nz = params(x, sp)
            ch = M.Chain(N.instrument(sp, nz), N.init_rho(sp, nz), d["L"])
            z = ch.z()
            cb = A.cbar_from_cov(ch.cov_matrix(), len(d["cbar"]), d["L"] // 2)
            out.append((z - d["z"]) / d["z_se"])
            out.append((cb - d["cbar"]) / np.maximum(d["cbar_se"], 1e-4))
        return np.concatenate(out)

    res = least_squares(resid, start, bounds=(lo, hi), x_scale="jac", max_nfev=200)
    J = res.jac
    dof = max(1, len(res.fun) - len(keys))
    chi2 = float(np.sum(res.fun ** 2))
    try:
        cov = np.linalg.pinv(J.T @ J) * max(1.0, chi2 / dof)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(len(keys), np.nan)
    vals = {k: float(v) for k, v in zip(keys, res.x)}
    vals.update({k: float(v) for k, v in fixed.items()})
    g, dp, dep = vals.get("gamma", 0.0), vals.get("dephase", 0.0), vals.get("depol", 0.0)
    lam_z = (1 - g) * (1 - dep)
    lam_x = math.sqrt(1 - g) * (1 - 2 * dp) * (1 - dep)
    return {"params": vals, "se": {k: float(s) for k, s in zip(keys, se)}, "chi2_red": chi2 / dof, "n_data": len(res.fun),
            "eps_z_per_reuse": 1 - lam_z, "eps_x_per_reuse": 1 - lam_x, "nfev": int(res.nfev), "success": bool(res.success)}


def fit_all(items, summaries, ctx, args) -> dict:
    holo = [it for it in items if it.meta["kind"] == "holo"]
    if not holo:
        return {}
    sp0 = family_spec("xi5_z", args.g)
    cal_nz = calibration_noise(ctx, sp0)
    gam0, pf0 = N.thermal_params(cal_nz.t_idle, cal_nz.t1[0], cal_nz.t2[0])
    x0 = {"gamma": gam0, "dephase": pf0, "depol": 1e-3, "e01": cal_nz.e01, "e10": cal_nz.e10}

    def ds(it):
        s = summaries[it.label]
        return {"spec": family_spec(it.meta["family"], args.g), "L": it.meta["L"], "z": np.array(s["z"]),
                "z_se": np.array(s["z_se"]), "cbar": np.array(s["cbar"]), "cbar_se": np.array(s["cbar_se"])}

    chi2_items = [it for it in holo if it.meta["chi"] == 2]
    out = {"calibration_values": {"gamma_T1": gam0, "dephase_T2": pf0, "e01": cal_nz.e01, "e10": cal_nz.e10,
                                  "eps_z_T1": 1 - math.exp(-cal_nz.t_idle / cal_nz.t1[0]),
                                  "eps_x_T2": 1 - math.exp(-cal_nz.t_idle / cal_nz.t2[0]),
                                  "t_idle_us": cal_nz.t_idle * 1e6, "bond_t1_us": cal_nz.t1[0] * 1e6,
                                  "bond_t2_us": cal_nz.t2[0] * 1e6}}
    if chi2_items:
        # Z-memory Markov circuits are blind to bond dephasing (the bond idles in a Z eigenstate): without an X-memory
        # circuit in the set the dephasing is not identifiable and is held at its calibration value
        has_x = any(it.meta.get("memory") == "x" for it in chi2_items)
        keys = FIT_KEYS if has_x else tuple(k for k in FIT_KEYS if k != "dephase")
        f = fit_noise([ds(it) for it in chi2_items], ctx, keys, x0, fixed=None if has_x else {"dephase": pf0})
        f["dephase_identifiable"] = has_x
        f["circuits"] = [it.label for it in chi2_items]
        # honest uncertainty: the residuals are correlated along the chain, so the Jacobian SEs are far too small;
        # refit on K disjoint shot batches and take the spread (SE = std / √K)
        K = N_FIT_BATCHES
        bfits = []
        for j in range(K):
            dsj = []
            for it in chi2_items:
                b = np.array_split(summaries[it.label]["_bits"], K)[j]
                z, zse = A.z_stats(b)
                cb, cbse = A.cbar_stats(b, None, it.meta["L"] // 2, n_batch=10)
                dsj.append({"spec": family_spec(it.meta["family"], args.g), "L": it.meta["L"], "z": z, "z_se": zse,
                            "cbar": cb, "cbar_se": cbse})
            bfits.append(fit_noise(dsj, ctx, keys, f["params"], fixed=None if has_x else {"dephase": pf0}))
        f["se_batch"] = {k: float(np.std([b["params"][k] for b in bfits], ddof=1) / math.sqrt(K)) for k in f["params"]}
        for k in ("eps_z_per_reuse", "eps_x_per_reuse"):
            f[k + "_se_batch"] = float(np.std([b[k] for b in bfits], ddof=1) / math.sqrt(K))
        f["batch_fits"] = [b["params"] for b in bfits]
        out["chi2_joint"] = f
        if getattr(args, "fit_reset", False):
            f2 = fit_noise([ds(it) for it in chi2_items], ctx, keys + ("reset_err",), {**x0, "reset_err": 1e-3},
                           fixed=None if has_x else {"dephase": pf0})
            out["chi2_joint_with_reset"] = f2
        # transfer: predict the χ = 4 circuits with the χ = 2 fit (same channel on both bond qubits)
        tr = {}
        for it in [x for x in holo if x.meta["chi"] == 4]:
            sp = family_spec(it.meta["family"], args.g)
            nz = _fit_base(ctx, sp)
            for k, v in f["params"].items():
                setattr(nz, k, v)
            ch = M.Chain(N.instrument(sp, nz), N.init_rho(sp, nz), it.meta["L"])
            s = summaries[it.label]
            z, zse = np.array(s["z"]), np.array(s["z_se"])
            cb = A.cbar_from_cov(ch.cov_matrix(), len(s["cbar"]), it.meta["L"] // 2)
            r = np.arange(1, len(cb) + 1)
            fd = s.get("fit_device")
            fm = A.fit_decay_like(r, cb, fd)
            tr[it.label] = {"chi2_red_z": float(np.mean(((ch.z() - z) / zse) ** 2)),
                            "chi2_red_cbar": float(np.mean(((cb - np.array(s["cbar"])) / np.maximum(np.array(s["cbar_se"]), 1e-4)) ** 2)),
                            "lambda_pred_from_chi2_fit": fm["lambda"] if fm else None,
                            "lambda_device": fd["lambda"] if fd else None}
        out["chi4_transfer"] = tr
    chi4_items = [it for it in holo if it.meta["chi"] == 4]
    if chi4_items and chi2_items:
        fx = {k: out["chi2_joint"]["params"][k] for k in ("e01", "e10")}
        f4 = fit_noise([ds(it) for it in chi4_items], ctx, ("gamma", "dephase", "depol"), x0, fixed=fx)
        f4["circuits"] = [it.label for it in chi4_items]
        out["chi4_own"] = f4
    return out


# ----------------------------------------------------------------------------- headline
def _wmean(vals, ses):
    v = [(a, b) for a, b in zip(vals, ses) if a is not None and b is not None and b > 0 and math.isfinite(b)]
    if not v:
        return None, None
    w = np.array([1 / b ** 2 for _, b in v])
    x = np.array([a for a, _ in v])
    return float(np.sum(w * x) / np.sum(w)), float(1 / math.sqrt(np.sum(w)))


def headline(items, per, fits, ctx) -> dict:
    fams = {}
    for lab, p in per.items():
        key = f"{p['kind']}_{p['family']}"
        fams.setdefault(key, []).append((p["L"], lab, p))
    table = {}
    for key, rows in fams.items():
        rows.sort()
        lam_ratio = [(r[2].get("decay_ratio"), r[2].get("decay_ratio_se")) for r in rows]
        wm, wse = _wmean([a for a, _ in lam_ratio], [b for _, b in lam_ratio])
        table[key] = {
            "L": [r[0] for r in rows],
            "decay_ratio": [a for a, _ in lam_ratio], "decay_ratio_se": [b for _, b in lam_ratio],
            "error_per_reuse_wmean": (1 - wm) if wm is not None else None, "error_per_reuse_wmean_se": wse,
            "lambda_device": [(r[2].get("fit_device") or {}).get("lambda") for r in rows],
            "lambda_exact_same_r": [(r[2].get("fit_exact_same_r") or {}).get("lambda") for r in rows],
            "lambda_model_same_r": [(r[2].get("fit_model_same_r") or {}).get("lambda") for r in rows],
            "xi_device": [(r[2].get("fit_device") or {}).get("xi") for r in rows],
            "tvd3_mean": [r[2]["marg3"]["tvd_mean"] for r in rows],
            "tvd3_model": [r[2]["marg3"].get("tvd_model_expected_mean") for r in rows],
            "tvd3_model_sampled": [r[2]["marg3"].get("tvd_model_sampled_mean") for r in rows],
            "fid3_model_sampled": [r[2]["marg3"].get("fid_model_sampled_mean") for r in rows],
            "tvd3_ideal_sampler": [r[2]["marg3"]["tvd_ideal_sampler_mean"] for r in rows],
            "tvd3_product_marginals": [r[2]["marg3"]["tvd_product_marginals_mean"] for r in rows],
            "tvd3_uniform_sampler": [r[2]["marg3"]["tvd_uniform_sampler_mean"] for r in rows],
            "fid3_mean": [r[2]["marg3"]["fid_mean"] for r in rows],
            "fid3_model": [r[2]["marg3"].get("fid_model_expected_mean") for r in rows],
            "late_bias": [r[2]["mean_abs_bias_late"] for r in rows],
            "late_bias_model": [r[2].get("mean_abs_bias_late_model") for r in rows],
            "z_chi2_vs_model": [r[2].get("z_chi2_vs_model") for r in rows],
            "z_chi2_vs_exact": [r[2].get("z_chi2_vs_exact") for r in rows],
            "decay_ratio_model_reset": [(r[2].get("model_with_reset_error") or {}).get("decay_ratio") for r in rows],
            "tvd3_model_reset": [(r[2].get("model_with_reset_error") or {}).get("tvd3_mean") for r in rows],
            "decay_ratio_model": [((r[2].get("fit_model_same_r") or {}).get("lambda") or float("nan")) /
                                  ((r[2].get("fit_exact_same_r") or {}).get("lambda") or float("nan")) for r in rows],
            "late_slope_z": [(r[2].get("late_slope") or {}).get("z_score") for r in rows],
            "bias_rate_per_reuse": [(r[2].get("bias_buildup") or {}).get("rate_per_reuse") for r in rows],
            "bias_rate_se": [(r[2].get("bias_buildup") or {}).get("rate_se") for r in rows],
            "bias_delta_inf": [(r[2].get("bias_buildup") or {}).get("delta_inf") for r in rows],
            "bias_significant": [(r[2].get("bias_buildup") or {}).get("significant") for r in rows],
        }
    h = {"families": table}
    f = fits.get("chi2_joint") if fits else None
    if f:
        cv = fits["calibration_values"]
        h["error_per_reuse"] = {"fit_eps_z": f["eps_z_per_reuse"], "fit_eps_x": f["eps_x_per_reuse"],
                                "fit_eps_z_se": f.get("eps_z_per_reuse_se_batch"), "fit_eps_x_se": f.get("eps_x_per_reuse_se_batch"),
                                "calibration_eps_z_T1": cv["eps_z_T1"], "calibration_eps_x_T2": cv["eps_x_T2"],
                                "fit_readout_e01": f["params"]["e01"], "fit_readout_e10": f["params"]["e10"],
                                "calibration_readout_e01": cv["e01"], "calibration_readout_e10": cv["e10"],
                                "chi2_red": f["chi2_red"]}
    for key in ("holo_ghz_z", "holo_ghz_x"):
        if key in table:
            h[f"{key}_error_per_reuse_model_free"] = [table[key]["error_per_reuse_wmean"], table[key]["error_per_reuse_wmean_se"]]
    hu = {}
    for key, t in table.items():
        if key.startswith("unit_"):
            hk = "holo_" + key[5:]
            if hk in table:
                th = table[hk]
                hu[key[5:]] = {"L": t["L"], "tvd3_unitary": t["tvd3_mean"],
                               "tvd3_holographic": [th["tvd3_mean"][th["L"].index(L)] if L in th["L"] else None for L in t["L"]],
                               "decay_ratio_unitary": t["decay_ratio"],
                               "decay_ratio_holographic": [th["decay_ratio"][th["L"].index(L)] if L in th["L"] else None for L in t["L"]]}
    h["holographic_vs_unitary"] = hu
    return h


def _fmt(x, f="{:.4f}"):
    return "—" if x is None else (f.format(x) if isinstance(x, (int, float)) and math.isfinite(x) else str(x))


def _print(m: dict) -> None:
    h = m["headline"]
    print(f"[{NAME}] per family (decay ratio = λ_device/λ_exact on the same r range; 1 − ratio = error per reuse)")
    for key, t in h["families"].items():
        print(f"  {key}")
        for i, L in enumerate(t["L"]):
            print(f"    L={L:3d}  ratio {_fmt(t['decay_ratio'][i])} ± {_fmt(t['decay_ratio_se'][i])} (model {_fmt(t['decay_ratio_model'][i])})  ξ_dev {_fmt(t['xi_device'][i], '{:.2f}')}"
                  f"  TVD3 {_fmt(t['tvd3_mean'][i], '{:.3f}')} (model {_fmt(t['tvd3_model'][i], '{:.3f}')}, sampled {_fmt(t['tvd3_model_sampled'][i], '{:.3f}')}, ideal-sampler {_fmt(t['tvd3_ideal_sampler'][i], '{:.3f}')})"
                  f"  F3 {_fmt(t['fid3_mean'][i])}  late |bias| {_fmt(t['late_bias'][i], '{:.3f}')} (model {_fmt(t['late_bias_model'][i], '{:.3f}')})"
                  f"  χ²/site z vs model {_fmt(t['z_chi2_vs_model'][i], '{:.2f}')} vs exact {_fmt(t['z_chi2_vs_exact'][i], '{:.1f}')}  late slope z {_fmt(t['late_slope_z'][i], '{:+.1f}')}")
    e = h.get("error_per_reuse")
    if e:
        print(f"  noise fit (χ = 2 joint): ε_Z = {e['fit_eps_z']:.5f} ± {_fmt(e['fit_eps_z_se'], '{:.5f}')} (calibration T1: {e['calibration_eps_z_T1']:.5f}), "
              f"ε_X = {e['fit_eps_x']:.5f} ± {_fmt(e['fit_eps_x_se'], '{:.5f}')} (calibration T2: {e['calibration_eps_x_T2']:.5f}), readout e01 {e['fit_readout_e01']:.4f} "
              f"(cal {e['calibration_readout_e01']:.4f}), e10 {e['fit_readout_e10']:.4f} (cal {e['calibration_readout_e10']:.4f}), χ²_red {e['chi2_red']:.2f}")
        f = m["noise_fit"]["chi2_joint"]
        print("    fit params ± SE (shot-batch spread): " + ", ".join(f"{k} {v:.5f} ± {f.get('se_batch', {}).get(k, float('nan')):.5f}" for k, v in f["params"].items()))
    for lab, v in (m["noise_fit"].get("chi4_transfer") or {}).items():
        print(f"  χ=2 fit → {lab}: χ²/site z {v['chi2_red_z']:.2f}, C̄ {v['chi2_red_cbar']:.2f}; λ pred {_fmt(v['lambda_pred_from_chi2_fit'])} vs device {_fmt(v['lambda_device'])}")
