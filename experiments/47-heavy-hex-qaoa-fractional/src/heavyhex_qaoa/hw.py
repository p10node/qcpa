"""Shared by run.py (laptop referee) and scripts/hardware_run_ibm.py (device job): the circuit plan, the pinned
layouts, and the analysis of measured counts.

Plan: requested sizes n ∈ cfg.sizes (0 or ≥ the good graph = all usable qubits) → BFS-ball selections on the device
graph; instances (family, seed) → J; per instance and depth p the light-cone-optimal angles; the exp-01 transfer
control and the 3 × 3 angle grid around the p = 1 optimum at cfg.grid_n. Every circuit carries its exact energy
(light cones), the instance's exact ground energy (ILP) and the per-edge exact ⟨Z Z⟩.

Labels: "{family}{seed}_n{n:03d}_p{p}_{kind}_{cz|frac}" with kind ∈ {opt, x01 (exp-01 angles), gAbB (grid point
γ = A/10 · γ*, β = B/10 · β*)}.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

from . import classical as C
from . import graphs as Gm
from . import lightcone as L
from .circuits import qaoa_qiskit

ROOT = Path(__file__).resolve().parents[2]
EXP01_RESULTS = ROOT.parent / "01-qaoa-maxcut-scaling" / "results" / "results.json"
# experiment 01's angles optimised on its first (n = 6) 3-regular instance and transferred unchanged to every larger
# graph (its README §3, variant (i)); fallback copy of results.json → instances[0] (reg3_n6_0) → qaoa[p].angles_opt
EXP01_FALLBACK = {1: [0.5703746663990428, 0.3481745768244916],
                  2: [0.5023262789278433, 0.9167915976516274, 0.4784633161822476, 0.2859303924317873],
                  3: [0.4083539021675526, 0.8568517810839994, 1.0435687386861339, 0.5066959570457509,
                      0.34316290745006506, 0.16934406249996267]}
GRID = (0.5, 1.0, 1.5)


@dataclass
class Config:
    sizes: list = field(default_factory=lambda: [20, 50, 100])
    ps: list = field(default_factory=lambda: [1, 2])
    instances: list = field(default_factory=lambda: [("pmJ", 0)])
    grid_n: int | None = 50                    # 3 × 3 (γ, β) grid at this n, p = 1, first instance
    transfer: list = field(default_factory=lambda: [(50, 1)])   # (n, p) circuits with experiment 01's angles
    p3_sizes: list = field(default_factory=list)                 # p = 3 at these n (all instances)
    max_2q_error: float = 0.03
    max_readout_error: float = 0.08

    @classmethod
    def default(cls):
        return cls()

    @classmethod
    def full(cls):
        return cls(sizes=[20, 50, 100, 0], ps=[1, 2], instances=[("pmJ", 0), ("pmJ", 1), ("wJ", 0)], grid_n=50,
                   transfer=[(50, 1), (0, 1)], p3_sizes=[50])

    @classmethod
    def quick(cls):
        return cls(sizes=[20, 50], ps=[1], instances=[("pmJ", 0)], grid_n=50, transfer=[(50, 1)], p3_sizes=[])

    def to_dict(self):
        d = asdict(self)
        d["instances"] = [list(x) for x in self.instances]
        d["transfer"] = [list(x) for x in self.transfer]
        return d


def exp01_angles() -> dict:
    """{p: (gammas, betas)} from experiment 01's results.json (read-only), else the fallback copy."""
    src = "fallback copy"
    ang = {p: v for p, v in EXP01_FALLBACK.items()}
    try:
        R = json.loads(EXP01_RESULTS.read_text())
        inst = R["instances"][0]
        assert inst["graph"] == "reg3_n6_0"
        ang = {int(p): v["angles_opt"] for p, v in inst["qaoa"].items()}
        src = "experiments/01-qaoa-maxcut-scaling/results/results.json instances[0] (reg3_n6_0) angles_opt"
    except Exception:
        pass
    return {"source": src, "angles": {p: (list(map(float, v[:p])), list(map(float, v[p:]))) for p, v in ang.items()}}


@dataclass
class CircuitSpec:
    label: str
    base: str                 # label without the compilation suffix
    family: str
    seed: int
    n_req: int
    p: int
    kind: str
    gammas: list
    betas: list
    exact: dict


@dataclass
class Plan:
    cfg: Config
    backend: str
    cal_summary: dict
    good: dict
    selections: dict          # n_req -> Selection
    instances: dict           # (family, seed, n_req) -> dict(J, ground, ...)
    angles: dict              # (family, seed, n_req, p) -> dict
    specs: list
    exp01: dict
    timings: dict

    def selection_for(self, spec: CircuitSpec) -> Gm.Selection:
        return self.selections[spec.n_req]


def _src_maps(source: dict | None):
    """Selections / J / angles of a previous record (pending, dry run or finished), keyed for reuse."""
    sels, Js, angs = {}, {}, {}
    if not source:
        return sels, Js, angs
    for it in source.get("items", []):
        m = it.get("meta") or {}
        if "selection" not in m:
            continue
        sels.setdefault(int(m["n_req"]), Gm.Selection.from_dict(m["selection"]))
        Js.setdefault((m["family"], int(m["seed"]), int(m["n_req"])), np.asarray(m["J"], float))
        angs.setdefault(m["base"], (list(m["gammas"]), list(m["betas"])))
    return sels, Js, angs


def make_plan(backend, cfg: Config, source: dict | None = None, log=print, rzz_cal: dict | None = None) -> Plan:
    """rzz_cal: a calibration() of the fractional twin of `backend` (a real CZ-only backend reports no RZZ errors),
    so that both jobs drop the same RZZ couplers."""
    t0 = time.perf_counter()
    cal = Gm.calibration(backend)
    if rzz_cal is not None and rzz_cal.get("rzz") and not cal["rzz"]:
        cal["rzz"], cal["rzz_source"], cal["rzz_filled"] = dict(rzz_cal["rzz"]), "fractional twin", rzz_cal["rzz_filled"]
    gg = Gm.good_graph(backend, cal, cfg.max_2q_error, cfg.max_readout_error)
    src_sel, src_J, src_ang = _src_maps(source)
    sizes = sorted(set(cfg.sizes) | ({cfg.grid_n} if cfg.grid_n else set()) | {n for n, _ in cfg.transfer}
                   | set(cfg.p3_sizes))
    selections = {}
    for n in sizes:
        if n in src_sel:
            selections[n] = src_sel[n]
            selections[n].info = dict(selections[n].info, reused_from_record=True)
        else:
            selections[n] = Gm.select(gg, n, cal) if 0 < n < gg.G.number_of_nodes() else Gm.select_all(gg, cal)
    timings = {"selection_s": time.perf_counter() - t0}
    good = {"n_qubits": gg.G.number_of_nodes(), "n_edges": gg.G.number_of_edges(),
            "dropped_readout": gg.dropped_readout, "dropped_cz_cover": gg.dropped_cz_cover,
            "bad_cz_edges": [list(e) for e in gg.bad_cz_edges], "bad_rzz_edges": [list(e) for e in gg.bad_rzz_edges],
            "disconnected": gg.disconnected, "thresholds": gg.thresholds, "rzz_source": gg.rzz_source,
            "rzz_uncalibrated_filled_with_cz": len(cal["rzz_filled"])}
    cz = np.array(list(cal["cz"].values()))
    rz = np.array(list(cal["rzz"].values())) if cal["rzz"] else np.array([])
    cal_summary = {"cz_error_median": float(np.median(cz)), "rzz_error_median": float(np.median(rz)) if len(rz) else None,
                   "readout_error_median": float(np.median(list(cal["ro"].values()))),
                   "sx_error_median": float(np.median(list(cal["sx"].values()))) if cal["sx"] else None,
                   "rzz_source": cal["rzz_source"], "rzz_filled": [list(e) for e in cal["rzz_filled"]]}
    x01 = exp01_angles()

    # instances + ground states
    instances = {}
    t1 = time.perf_counter()
    for fam, seed in cfg.instances:
        for n in sizes:
            sel = selections[n]
            J = src_J.get((fam, seed, n))
            J = Gm.instance(sel, fam, seed) if J is None else J
            g = C.ground_ilp(sel.n, sel.edges, J)
            inst = {"J": J, "ground": g["energy"], "ground_time_s": g["time_s"], "ground_method": g["method"],
                    "ground_optimal": g.get("optimal"), "ground_bits": g.get("bits"), "sum_absJ": float(np.abs(J).sum())}
            if sel.n <= 22:
                b = C.ground_bruteforce(sel.n, sel.edges, J)
                inst.update(bruteforce=b["energy"], bruteforce_time_s=b["time_s"], degeneracy=b["degeneracy"])
            instances[(fam, seed, n)] = inst
    timings["ground_s"] = time.perf_counter() - t1

    # angles (light-cone exact optimisation) + specs
    t2 = time.perf_counter()
    angles = {}
    specs: list[CircuitSpec] = []

    def add(fam, seed, n, p, kind, gam, bet, cones=None):
        sel, inst = selections[n], instances[(fam, seed, n)]
        base = f"{fam}{seed}_n{sel.n:03d}_p{p}_{kind}"
        if base in src_ang:
            gam, bet = src_ang[base]
        if p == 1:
            zz = L.zz_p1(sel.n, sel.edges, inst["J"], gam[0], bet[0])
        else:
            cones = cones or L.LightCones(sel.n, sel.edges, inst["J"], p)
            zz = cones.zz(gam, bet)
        E = float(np.dot(inst["J"], zz))
        specs.append(CircuitSpec(base, base, fam, seed, n, p, kind, list(map(float, gam)), list(map(float, bet)),
                                 {"energy": E, "ground": inst["ground"], "ratio": E / inst["ground"],
                                  "zz": [float(v) for v in zz]}))

    for fam, seed in cfg.instances:
        for n in sizes:
            sel, inst = selections[n], instances[(fam, seed, n)]
            want_ps = set(cfg.ps if n in cfg.sizes else []) | ({3} if n in cfg.p3_sizes else set())
            if cfg.grid_n == n or any(m == n for m, _ in cfg.transfer):
                want_ps |= {1}
            prev = None
            for p in range(1, max(want_ps, default=0) + 1):
                ta = time.perf_counter()
                cones = None
                if p == 1:
                    a = L.optimise_p1(sel.n, sel.edges, inst["J"])
                    a["max_cone_qubits"] = None
                else:
                    cones = L.LightCones(sel.n, sel.edges, inst["J"], p)
                    a = L.optimise(sel.n, sel.edges, inst["J"], p, prev, cones=cones, seed=seed)
                a["time_s"] = time.perf_counter() - ta
                a["ratio"] = a["energy"] / inst["ground"]
                angles[(fam, seed, n, p)] = a
                prev = a
                if p in want_ps and (n in cfg.sizes or (p == 3 and n in cfg.p3_sizes)):
                    add(fam, seed, n, p, "opt", a["gammas"], a["betas"], cones)
                elif p == 1 and (n == cfg.grid_n or any(m == n for m, _ in cfg.transfer)):
                    add(fam, seed, n, p, "opt", a["gammas"], a["betas"], cones)
            first = (fam, seed) == tuple(cfg.instances[0])
            if first and cfg.grid_n == n:
                a = angles[(fam, seed, n, 1)]
                for fg in GRID:
                    for fb in GRID:
                        if fg == 1.0 and fb == 1.0:
                            continue
                        add(fam, seed, n, 1, f"g{int(fg * 10):02d}b{int(fb * 10):02d}", [a["gammas"][0] * fg],
                            [a["betas"][0] * fb])
            if first:
                for m, p in cfg.transfer:
                    if m == n:
                        gam, bet = x01["angles"][p]
                        add(fam, seed, n, p, "x01", gam, bet)
    timings["angles_s"] = time.perf_counter() - t2
    # de-duplicate (an n listed twice, e.g. 0 and an n ≥ the good graph)
    seen, uniq = set(), []
    for s in specs:
        if s.base not in seen:
            seen.add(s.base)
            uniq.append(s)
    timings["total_s"] = time.perf_counter() - t0
    if log:
        log(f"[plan] good graph {good['n_qubits']} qubits / {good['n_edges']} edges; sizes "
            f"{ {n: selections[n].n for n in sizes} }; {len(uniq)} circuits; {timings['total_s']:.1f} s")
    return Plan(cfg, backend.name, cal_summary, good, selections, instances, angles, uniq, x01, timings)


def items_for(plan: Plan, fractional: bool):
    """qcore.hwjob Items (logical n-qubit circuits) for one compilation."""
    from qcore.hwjob import Item
    comp = "frac" if fractional else "cz"
    out = []
    for s in plan.specs:
        sel = plan.selections[s.n_req]
        inst = plan.instances[(s.family, s.seed, s.n_req)]
        cols = Gm.edge_colouring(sel.n, sel.edges)
        qc = qaoa_qiskit(sel.n, sel.edges, inst["J"], s.gammas, s.betas, cols, name=s.base)
        meta = {"base": s.base, "compilation": comp, "family": s.family, "seed": s.seed, "n_req": s.n_req, "n": sel.n,
                "n_edges": len(sel.edges), "p": s.p, "kind": s.kind, "gammas": s.gammas, "betas": s.betas,
                "selection": sel.to_dict(), "J": [float(v) for v in inst["J"]], "edge_colours": max(cols) + 1,
                "pinned_layout": sel.phys}
        out.append(Item(f"{s.base}_{comp}", qc, meta=meta, exact=dict(s.exact)))
    return out


# ----------------------------------------------------------------------------- harness workarounds
_PINS: dict[str, list[int]] = {}


def pin_layouts(pins: dict[str, list[int]]) -> None:
    """Make qcore.hwjob transpile each labelled circuit (logical n-qubit circuits) onto the given physical qubits
    (logical i → pins[label][i]), so both compilations use identical qubits whatever VF2Layout would prefer at
    opt-level 2/3, and keep the TranspileLayout through `fold_rzz`, which drops it whenever it actually folds an angle
    (then `physical_qubits` of a --fractional item read 0..155 and an Estimator job would map observables wrongly —
    reported). Wraps `_run_pm` (initial layout by label) and `fold_rzz` (layout carried over), passing any further
    arguments through; idempotent."""
    import qcore.hwjob as H
    _PINS.update(pins)
    if getattr(H, "_exp47_pinned", False):
        return
    orig_run_pm, orig_fold = H._run_pm, H.fold_rzz

    def _run_pm(backend, qc, opt_level, seed, layout, allow_swaps, label, *a, **kw):
        pin = _PINS.get(label)
        return orig_run_pm(backend, qc, opt_level, seed, pin if pin is not None else layout, allow_swaps, label, *a, **kw)

    def fold_rzz(isa, *a, **kw):
        out = orig_fold(isa, *a, **kw)
        if getattr(out, "_layout", None) is None and getattr(isa, "_layout", None) is not None:
            out._layout = isa._layout
        return out

    H._run_pm, H.fold_rzz, H._exp47_pinned = _run_pm, fold_rzz, True


def check_pins(items) -> list[str]:
    bad = []
    for it in items:
        pin = it.meta.get("pinned_layout")
        if pin is not None and list(it.physical_qubits) != list(pin):
            bad.append(it.label)
    return bad


def install_rehearsal_sampler(backend, cal, seed: int, max_sv: int = 0, threads: int = 4):
    """Route the harness's fake-backend --submit through noise.MethodSampler (statevector ≤ max_sv active qubits,
    matrix_product_state above) with the RZZ-filled snapshot noise model."""
    import qcore.hwjob as H
    from .noise import MethodSampler, noise_model
    nm = noise_model(backend, cal)

    def make_sampler(be, shots, dd=False, twirl=False, *a, **kw):
        if dd or twirl:
            print("[exp47] note: --dd/--twirl have no effect in the local rehearsal")
        return MethodSampler(nm, shots, seed=seed, max_sv=max_sv, threads=threads)

    H.make_sampler = make_sampler
    return nm


# ----------------------------------------------------------------------------- ISA statistics + predictions
def cone_stats(isa, pairs) -> tuple[list[int], list[int]]:
    """(qubits, two-qubit gates) of the noisy reverse light cone of every pair in the ISA circuit."""
    from .noise import cone_circuit
    q, g = [], []
    for pa, pb in pairs:
        qc, S = cone_circuit(isa, pa, pb)
        q.append(len(S))
        g.append(sum(1 for inst in qc.data if inst.operation.num_qubits == 2))
    return q, g


def predict_item(it, nm, threads: int = 4, max_dm: int = 11, lam: float | None = None, sample_shots: int = 0,
                 seed: int = 0, sampler_max_sv: int = 0, lam_source: str = "the exact p = 1 predictions") -> dict:
    """Noise-model ⟨H⟩ of one transpiled item.
    * every noisy light cone ≤ max_dm qubits (all p = 1 circuits here): EXACT, light-cone density matrices;
    * otherwise (p ≥ 2: a CZ circuit's noisy cone reaches 16–24 qubits, because a gate that logically commutes with
      the observable still deposits its error on a shared qubit): if `lam` is given, the cone-gate-count
      extrapolation zz_e ≈ f_ro,e · zz_exact,e · (1 − λ)^N_e with λ fitted on the exact p = 1 predictions of the same
      compilation (`fit_lambda`); else, if sample_shots > 0, an unbiased estimate from noisy shots of the full circuit."""
    from .noise import MethodSampler, lightcone_zz, readout_matrix
    from qcore.hwjob import pub_counts
    sel = Gm.Selection.from_dict(it.meta["selection"])
    J = np.asarray(it.meta["J"], float)
    pairs = [(sel.phys[a], sel.phys[b]) for a, b in sel.edges]
    zz_ex = np.asarray(it.exact["zz"], float)
    cq, n2q = cone_stats(it.isa, pairs)
    ro = []
    for pa, pb in pairs:
        Ra, Rb = readout_matrix(nm, pa), readout_matrix(nm, pb)
        ro.append((Ra[0, 0] - Ra[0, 1] + Ra[1, 1] - Ra[1, 0]) / 2 * (Rb[0, 0] - Rb[0, 1] + Rb[1, 1] - Rb[1, 0]) / 2)
    ro = np.asarray(ro)
    t0 = time.perf_counter()
    if max(cq) <= max_dm:
        r = lightcone_zz(it.isa, pairs, nm, max_dm=max_dm, threads=threads)
        zz, se = r["zz"], float(math.sqrt(np.sum((J * r["se"]) ** 2)))
        method = "exact: light-cone density matrices"
    elif lam is not None:
        zz = ro * zz_ex * (1 - lam) ** np.asarray(n2q, float)
        se = 0.0
        method = f"extrapolated: f_ro·zz_exact·(1−λ)^N_cone, λ = {lam:.5f} fitted on {lam_source}"
    elif sample_shots > 0:
        smp = MethodSampler(nm, sample_shots, seed=seed, max_sv=sampler_max_sv, threads=threads, log=None)
        cnt = pub_counts(smp.run([it.isa]).result()[0])
        it._cal_counts = cnt
        bits, w = C.counts_to_arrays(cnt)
        st = C.sample_stats(C.energies(bits, sel.edges, J), w, float(it.exact["ground"]))
        z = 1.0 - 2.0 * bits
        e = np.asarray(sel.edges)
        zz = (w[:, None] * z[:, e[:, 0]] * z[:, e[:, 1]]).sum(0) / w.sum()
        se = st["se"]
        method = f"sampled: {smp.methods[-1]}, {sample_shots} noisy shots"
    else:
        return {"unavailable": f"noisy cones up to {max(cq)} qubits > {max_dm}; no λ and no sampling requested",
                "cone_qubits_max": int(max(cq)), "cone_2q": n2q, "readout_factor": [float(v) for v in ro]}
    E = float(np.dot(J, zz))
    w_ = np.abs(J * zz_ex)
    return {"energy": E, "energy_se": se, "retention": E / it.exact["energy"], "zz": [float(v) for v in zz],
            "method": method, "cone_qubits_max": int(max(cq)), "cone_qubits_mean": float(np.mean(cq)),
            "cone_2q_mean": float(np.average(n2q, weights=w_)) if w_.sum() > 0 else float(np.mean(n2q)),
            "cone_2q": n2q, "readout_factor": [float(v) for v in ro], "time_s": time.perf_counter() - t0}


def fit_lambda(preds: list[tuple[dict, dict]]) -> dict | None:
    """λ per two-qubit gate of the noisy cone from exact predictions: weighted LSQ of ln(zz_noisy / (f_ro zz_exact))
    = N_e ln(1 − λ) over every edge of every exact (p = 1) prediction; weights |zz_exact| (small-signal edges are
    noisy ratios). preds = [(prediction, item.exact)]. Returns λ, its residual spread and the number of edges."""
    xs, ys, ws = [], [], []
    for pr, ex in preds:
        if not pr or not str(pr.get("method", "")).startswith(("exact", "sampled")):
            continue
        zz, zx, f, N = (np.asarray(pr[k] if k != "zx" else ex["zz"], float) for k in ("zz", "zx", "readout_factor", "cone_2q"))
        ok = np.abs(zx) > 0.05
        y = zz[ok] / (f[ok] * zx[ok])
        ok2 = y > 0
        xs += list(N[ok][ok2])
        ys += list(np.log(y[ok2]))
        ws += list(np.abs(zx[ok])[ok2])
    if len(xs) < 3:
        return None
    x, y, w = (np.asarray(v, float) for v in (xs, ys, ws))
    slope = float(np.sum(w * x * y) / np.sum(w * x * x))
    res = y - slope * x
    return {"lambda": 1 - math.exp(slope), "n_edges": len(x), "residual_rms": float(math.sqrt(np.average(res ** 2, weights=w))),
            "model": "zz_noisy ≈ f_ro · zz_exact · (1 − λ)^N_cone (no intercept)"}


def predict_items(items, nm, threads: int = 4, log=print, cal_shots: int = 2000, seed: int = 0) -> dict:
    """Noise-model predictions for a list of transpiled items (sets it._pred; returns the λ fits by depth).
    1. every item whose noisy light cones fit in a density matrix (p = 1 here): exact;
    2. λ₁ fitted on those (`fit_lambda`);
    3. for each deeper p: the smallest such circuit with ≤ 26 qubits (n = 20) is SAMPLED from the noise model
       (`cal_shots` noisy MPS shots of the full circuit; its counts are kept in it._cal_counts) and λ_p is fitted on
       its edges; every other circuit of that depth is extrapolated with λ_p. The p = 1 λ is NOT used for p = 2: the
       noisy p = 2 cone holds ≈ 3× the gates of the p = 1 cone, but the errors of its outer gates reach the observable
       only partially, so (1 − λ₁)^N overstates the p = 2 error (fake:fez, n = 20, CZ: retention 0.850 predicted vs
       0.885 ± 0.005 sampled). Without an n ≤ 26 circuit at that depth the next-lower λ is used (stated in `method`)."""
    for it in items:
        it._pred = predict_item(it, nm, threads=threads)
    fits = {}
    f1 = fit_lambda([(it._pred, it.exact) for it in items])
    if f1:
        fits[1] = dict(f1, source="exact light-cone predictions, p = 1")
    deeper = sorted({it.meta["p"] for it in items if "unavailable" in it._pred})
    for p in deeper:
        group = [it for it in items if it.meta["p"] == p and "unavailable" in it._pred]
        small = [it for it in group if it.meta["n"] <= 26]
        if small and cal_shots > 0:
            ref = min(small, key=lambda it: (it.meta["kind"] != "opt", it.meta["n"], it.label))
            ref._pred = predict_item(ref, nm, threads=threads, sample_shots=cal_shots, seed=seed)
            f = fit_lambda([(ref._pred, ref.exact)])
            if f:
                fits[p] = dict(f, source=f"{cal_shots} noisy MPS shots of {ref.label}")
        if p not in fits and fits:
            q = max(k for k in fits if k < p) if any(k < p for k in fits) else min(fits)
            fits[p] = dict(fits[q], source=fits[q]["source"] + f" (no n ≤ 26 circuit at p = {p}; λ of p = {q})")
        for it in group:
            if "unavailable" in it._pred and p in fits:
                it._pred = predict_item(it, nm, threads=threads, lam=fits[p]["lambda"], lam_source=fits[p]["source"])
    if log:
        for p, f in fits.items():
            log(f"[predict] p = {p}: λ = {f['lambda']:.5f} per two-qubit gate of the noisy cone ({f['n_edges']} edges, "
                f"residual rms {f['residual_rms']:.4f}; {f['source']})")
    return {str(p): f for p, f in fits.items()}


def isa_summary(it) -> dict:
    ops = it.ops
    return {"label": it.label, "n_2q": it.n_2q, "rzz": ops.get("rzz", 0), "cz": ops.get("cz", 0), "depth_2q": it.depth_2q,
            "n_1q": int(sum(v for k, v in ops.items() if k in ("rz", "sx", "x", "rx"))), "x": ops.get("x", 0),
            "rx": ops.get("rx", 0), "sx": ops.get("sx", 0), "duration_us": None if it.duration_s is None else it.duration_s * 1e6,
            "swaps": it.swaps, "n_qubits": len(it.physical_qubits), "n_2q_logical": it.meta.get("n_2q_logical")}


# ----------------------------------------------------------------------------- analysis of counts
def analyse_counts(it, shots_seed: int = 0, ls: bool = True, uniform: bool = True) -> dict:
    """Device (or rehearsal) counts of one item vs its exact referee: energy ± SE, retention, ratio, best sample,
    P(ground) (Wilson), per-edge ⟨zz⟩, and the same after 1+2-flip local search from every shot; uniform control
    at the same shot count through the same decode."""
    sel = Gm.Selection.from_dict(it.meta["selection"])
    J = np.asarray(it.meta["J"], float)
    eg = float(it.exact["ground"])
    bits, w = C.counts_to_arrays(it.counts)
    E = C.energies(bits, sel.edges, J)
    st = C.sample_stats(E, w, eg)
    z = 1.0 - 2.0 * bits
    e = np.asarray(sel.edges)
    zz = (w[:, None] * z[:, e[:, 0]] * z[:, e[:, 1]]).sum(0) / w.sum()
    zz_ex = np.asarray(it.exact["zz"], float)
    out = {"shots": st["shots"], "energy": st["mean"], "energy_se": st["se"], "exact_energy": it.exact["energy"],
           "retention": st["mean"] / it.exact["energy"], "retention_se": st["se"] / abs(it.exact["energy"]),
           "ratio": st["ratio_mean"], "ratio_exact": it.exact["ratio"], "best": st["best"], "ratio_best": st["ratio_best"],
           "p_ground": st["p_ground"], "p_ground_ci95": st["p_ground_ci95"], "ground": eg,
           "zz": [float(v) for v in zz], "zz_retention_median": float(np.median(zz / np.where(np.abs(zz_ex) > 1e-9, zz_ex, np.nan)))
           if np.any(np.abs(zz_ex) > 1e-9) else None}
    if ls:
        full = np.repeat(bits, w, axis=0)
        r = C.local_search(full, sel.edges, J)
        s2 = C.sample_stats(r["energies"], None, eg)
        out["after_local_search"] = {"mean": s2["mean"], "best": s2["best"], "p_ground": s2["p_ground"],
                                     "p_ground_ci95": s2["p_ground_ci95"], "moves_per_shot": r["moves"] / len(full)}
    if uniform:
        ub = C.uniform_bits(sel.n, st["shots"], [shots_seed, sel.n, 47])
        Eu = C.energies(ub, sel.edges, J)
        su = C.sample_stats(Eu, None, eg)
        out["uniform"] = {"mean": su["mean"], "best": su["best"], "p_ground": su["p_ground"], "ratio_best": su["ratio_best"]}
        if ls:
            r = C.local_search(ub, sel.edges, J)
            s3 = C.sample_stats(r["energies"], None, eg)
            out["uniform_after_local_search"] = {"mean": s3["mean"], "best": s3["best"], "p_ground": s3["p_ground"],
                                                 "p_ground_ci95": s3["p_ground_ci95"]}
    return out


def retention_corrected(an: dict, pred: dict | None, J) -> dict | None:
    """Readout-corrected retention and the implied error per two-qubit gate of the cone:
    R_rc = Σ J zz_dev / f_ro  /  Σ J zz_exact,  λ = 1 − R_rc^(1 / N̄_2q,cone)."""
    if pred is None or "readout_factor" not in pred:
        return None
    J = np.asarray(J, float)
    f = np.asarray(pred["readout_factor"], float)
    zz = np.asarray(an["zz"], float)
    E_rc = float(np.dot(J, zz / f))
    R = E_rc / an["exact_energy"]
    N = pred["cone_2q_mean"]
    lam = 1 - R ** (1 / N) if R > 0 and N > 0 else None
    return {"retention_readout_corrected": R, "retention_readout_corrected_se": an["energy_se"] / abs(an["exact_energy"]) /
            float(np.mean(f)), "cone_2q_mean": N, "error_per_2q_gate_implied": lam}


def compare_records(rec_cz: dict, rec_frac: dict) -> dict:
    """Fractional vs CZ on identical logical circuits: per base label, the energy errors ΔE = E_exact − E_device of
    both compilations, their ratio η = ΔE_frac / ΔE_cz (η = 0.5: the error halved) with a delta-method SE, and the
    retention difference."""
    def per(rec):
        m = rec.get("metrics") or {}
        return {r["base"]: r for r in m.get("per_circuit", [])}
    A, B = per(rec_cz), per(rec_frac)
    rows = []
    for base in A:
        if base not in B:
            continue
        a, b = A[base], B[base]
        if "device" not in a or "device" not in b:
            continue
        Ex = a["exact_energy"]
        da, db = Ex - a["device"]["energy"], Ex - b["device"]["energy"]
        sa, sb = a["device"]["energy_se"], b["device"]["energy_se"]
        eta = db / da if abs(da) > 1e-12 else None
        eta_se = abs(eta) * math.sqrt((sa / da) ** 2 + (sb / db) ** 2) if eta is not None and abs(db) > 1e-12 else None
        row = {"base": base, "exact": Ex, "dE_cz": da, "dE_cz_se": sa, "dE_frac": db, "dE_frac_se": sb, "eta": eta,
               "eta_se": eta_se, "retention_cz": a["device"]["retention"], "retention_frac": b["device"]["retention"],
               "d_retention": b["device"]["retention"] - a["device"]["retention"],
               "d_retention_se": math.hypot(a["device"]["retention_se"], b["device"]["retention_se"]),
               "n_2q_cz": a["isa"]["n_2q"], "n_2q_frac": b["isa"]["n_2q"], "depth_2q_cz": a["isa"]["depth_2q"],
               "depth_2q_frac": b["isa"]["depth_2q"], "duration_us_cz": a["isa"]["duration_us"],
               "duration_us_frac": b["isa"]["duration_us"]}
        if a.get("prediction") and b.get("prediction"):
            pa, pb = Ex - a["prediction"]["energy"], Ex - b["prediction"]["energy"]
            row.update(pred_dE_cz=pa, pred_dE_frac=pb, pred_eta=pb / pa if abs(pa) > 1e-12 else None)
        rows.append(row)
    etas = [r["eta"] for r in rows if r["eta"] is not None and r["eta_se"]]
    agg = None
    if etas:
        w = np.array([1 / r["eta_se"] ** 2 for r in rows if r["eta"] is not None and r["eta_se"]])
        x = np.array(etas)
        agg = {"eta_weighted_mean": float(np.sum(w * x) / np.sum(w)), "eta_weighted_se": float(1 / math.sqrt(np.sum(w))),
               "eta_median": float(np.median(x)), "n": len(x)}
    return {"backend_cz": rec_cz.get("backend"), "backend_frac": rec_frac.get("backend"),
            "job_cz": rec_cz.get("job_id"), "job_frac": rec_frac.get("job_id"), "rows": rows, "aggregate": agg}
