"""Experiment 45 — sample-based Krylov quantum diagonalisation (SKQD) of XXZ and TFIM chains: the laptop side.

Builds exactly the Trotter circuits scripts/hardware_run_ibm.py submits (same families, n, dt, D), computes the referee
(ED / free fermions / sector Lanczos / DMRG), samples every classical arm at equal subspace size (exact ground state,
noiseless Trotter states, uniform in-sector, a depolarising + readout device model, CIPSI and local-move expansion),
folds in the fake:fez rehearsal record of the hardware script when it exists, and writes results/results.json,
figures and CSV tables.

    uv run python run.py --quick          # n = 12, two families, D = 4  (< 2 min) → results/quick/
    uv run python run.py                  # n = 12, 24, 48, six families, D = 4, dt sweep, D sweep, n = 24 Lanczos
    uv run python run.py --hardware results/hardware/exp45-krylov-qd_ibm_fez_<JOB>.json   # offline device analysis
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import qcore
from qcore import get_backend
from krylov_qd import plots
from krylov_qd.models import FAMILIES, FULL_FAMILIES, HARDWARE_DEFAULT_FAMILIES, U64
from krylov_qd.pipeline import analyse_family, reference, trotter_states
from krylov_qd.skqd import headline_at, wilson
from krylov_qd.subspace import subspace_energy
from krylov_qd.sweep import choose_dt, dt_sweep, trotter_error

ROOT = Path(__file__).resolve().parent
HW_NAME = "exp45-krylov-qd"
HW_DIR = ROOT / "results" / "hardware"
FALLBACK_NOISE = {"e2": 3.0e-3, "e_ro": 1.5e-2, "source": "assumed (no dry-run record found)"}
_LOG: list[str] = []


def log(msg: str) -> None:
    print(msg, flush=True)
    _LOG.append(msg)


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", default="aer", help="qcore statevector backend for the n <= 14 Trotter states")
    ap.add_argument("--out", default=None, help="default results/ (full) or results/quick/ (--quick, so it never "
                                                "overwrites the full run that the hardware script reads)")
    ap.add_argument("--n", type=int, nargs="+", default=None)
    ap.add_argument("--families", nargs="+", default=None, choices=sorted(FAMILIES))
    ap.add_argument("--D", type=int, default=4, help="time steps per family (circuits j = 0 … D)")
    ap.add_argument("--shots", type=int, default=4000, help="shots per circuit (as on the device)")
    ap.add_argument("--boot", type=int, default=None, help="replicates per arm (CI)")
    ap.add_argument("--size-cap", type=int, default=None)
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--no-lanczos24", action="store_true")
    ap.add_argument("--heavy-hex", type=int, default=None, help="heavy-hex patch size (full default 40, quick 0)")
    ap.add_argument("--replot", action="store_true", help="only redraw the figures from <out>/results.json")
    ap.add_argument("--hardware", default=None, metavar="RECORD",
                    help="offline analysis of a finished Sampler record of scripts/hardware_run_ibm.py (stored counts "
                         "only, no IBM access) -> results/hardware_analysis.json + figures with the device")
    ap.add_argument("--hw-boot", type=int, nargs=4, default=[40, 200, 100, 50], metavar=("FRESH", "DEVICE", "CAL", "GRID"),
                    help="--hardware replicates: fresh draws per simulated arm, device re-orderings and bootstrap "
                         "resamples, bootstrap-calibration resamples, device re-orderings on the K grid")
    a = ap.parse_args()
    a.out = a.out or str(ROOT / "results" / ("quick" if a.quick else ""))
    a.n = a.n or ([12] if a.quick else [12, 24, 48])
    a.families = a.families or (HARDWARE_DEFAULT_FAMILIES if a.quick else list(FAMILIES))
    a.boot = a.boot or (4 if a.quick else 8)
    a.size_cap = a.size_cap or (4096 if a.quick else 16384)
    a.heavy_hex = (0 if a.quick else 40) if a.heavy_hex is None else a.heavy_hex
    return a


# ---------------------------------------------------------------------- hardware-script records
def _fake_backend(name: str):
    from qiskit_ibm_runtime import fake_provider
    from qcore.hwjob import FAKES
    key = name.replace("fake_", "")
    return getattr(fake_provider, FAKES[key])() if key in FAKES else None


def noise_params() -> dict:
    """Noise-model parameters per chain length: medians of the CZ errors on the path edges and of the readout errors on
    the path qubits that the hardware dry run chose (exactly what the hardware analysis computes for that run).
    Falls back to the dry run's calibration medians, then to assumed values."""
    from krylov_qd.layout import path_noise
    p = HW_DIR / f"{HW_NAME}_dry_run.json"
    out = {"default": dict(FALLBACK_NOISE)}
    if not p.exists():
        return out
    R = json.loads(p.read_text())
    cal = R.get("calibration", {})
    if cal.get("two_qubit_error_median") and cal.get("readout_error_median"):
        out["default"] = {"e2": float(cal["two_qubit_error_median"]), "e_ro": float(cal["readout_error_median"]),
                          "source": f"{p.name}: calibration medians over all job qubits ({R['backend']})"}
    be = _fake_backend(R["backend"]) if R.get("fake") else None
    if be is None:
        return out
    for it in R["items"]:
        m = it["meta"]
        if m.get("graph", "chain") != "chain" or str(m["n"]) in out:
            continue
        path = m["path"]
        nz = path_noise(be, path, [(k, k + 1) for k in range(len(path) - 1)])
        nz["source"] = f"{p.name}: medians on the n = {m['n']} path ({R['backend']} target)"
        out[str(m["n"])] = nz
    out["_backend"] = be
    return out


def fake_pools() -> tuple[dict, dict]:
    """(family, n) → list of per-circuit shot arrays from the fake:fez rehearsal record (if any)."""
    recs = sorted(HW_DIR.glob(f"{HW_NAME}_fake_*_local.json"))
    if not recs:
        return {}, {}
    R = json.loads(recs[-1].read_text())
    pools: dict = {}
    for it in R["items"]:
        m = it["meta"]
        if not it.get("counts") or m.get("graph", "chain") != "chain":
            continue
        model = FAMILIES[m["family"]].model(m["n"])
        keys = list(it["counts"])
        x = np.repeat(model.from_strings(keys), [it["counts"][k] for k in keys])
        pools.setdefault((m["family"], m["n"]), {})[m["j"]] = x
    out = {k: [v[j] for j in sorted(v)] for k, v in pools.items()}
    return out, {"record": recs[-1].name, "backend": R["backend"], "shots": R["shots"], "seed": R["args"].get("seed")}


# ---------------------------------------------------------------------- stages
def stage_dt_sweep(a, backend) -> dict:
    dts = [0.05, 0.1, 0.2, 0.3] if a.quick else [0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6]
    K_of = {12: 128, 24: 2048, 48: 4096}
    out = {"dts": dts, "rule": "argmin full-pool (equal-shot) noiseless SKQD error s.t. n=12 Trotter infidelity(j=D)·n/12 <= 0.1",
           "per_family": {}, "mismatch": []}
    for fk in a.families:
        fam = FAMILIES[fk]
        t0 = time.perf_counter()
        te = [trotter_error(fam, 12, dt, a.D, backend)[0] for dt in dts]
        inf12 = {dt: t["max_infidelity"] for dt, t in zip(dts, te)}
        d = {"trotter_error_n12": {"dts": dts, "max_infidelity": [t["max_infidelity"] for t in te],
                                   "max_abs_energy_drift": [t["max_abs_energy_drift"] for t in te],
                                   "E_initial": te[0]["E_initial"]}, "per_n": {}, "chosen": {}, "default": {}}
        for n in a.n:
            E0, _, _ = reference(fam.model(n), ROOT / "results" / "cache", a.seed, log=lambda s: None)
            s = dt_sweep(fam, n, dts, a.D, a.shots, K_of.get(n, 2048), 2 if a.quick else 3, a.seed, E0,
                         backend=backend, with_trotter_error=False, log=lambda s: None)
            s["E0"] = E0
            d["per_n"][str(n)] = s
            ch = choose_dt(s, inf12, n)
            d["chosen"][str(n)] = ch
            d["default"][str(n)] = fam.dt_for(n)
            if ch is not None and abs(ch - fam.dt_for(n)) > 1e-12:
                out["mismatch"].append({"family": fk, "n": n, "sweep": ch, "hardware_default": fam.dt_for(n)})
        out["per_family"][fk] = d
        log(f"  dt sweep {fk}: n=12 Trotter infidelity " + " ".join(f"{dt:g}:{v:.2g}" for dt, v in inf12.items())
            + " | chosen " + str(d["chosen"]) + " | hardware default " + str(d["default"])
            + f" [{time.perf_counter() - t0:.0f} s]")
    return out


def stage_d_dependence(a, backend, refs) -> dict:
    Ds = [1, 2, 4, 8] if a.quick else [1, 2, 4, 8, 16]
    out = {}
    for fk in [f for f in a.families if f in HARDWARE_DEFAULT_FAMILIES]:
        fam = FAMILIES[fk]
        out[fk] = {}
        for n in a.n:
            t0 = time.perf_counter()
            model = fam.model(n)
            E0 = refs[(model.label)][0]
            states, _ = trotter_states(fam, model, max(Ds), backend)
            rng = np.random.default_rng([a.seed, n, 45])
            rec = {"D": Ds, "E0": E0, "err_median": [], "err_lo": [], "err_hi": [], "dim": []}
            for D in Ds:
                errs, dims = [], []
                for _ in range(3):
                    pool = np.concatenate([s.sample(a.shots, rng) for s in states[:D + 1]])
                    E, basis, _ = subspace_energy(model, pool, return_vec=True)
                    errs.append(E - E0); dims.append(basis.size)
                rec["err_median"].append(float(np.median(errs)))
                rec["err_lo"].append(float(min(errs))); rec["err_hi"].append(float(max(errs)))
                rec["dim"].append(int(np.median(dims)))
            out[fk][str(n)] = rec
            log(f"  D sweep {fk} n={n}: " + " ".join(f"D={D}: {e / abs(E0):.3g} (dim {d})"
                                                    for D, e, d in zip(Ds, rec["err_median"], rec["dim"]))
                + f" [{time.perf_counter() - t0:.0f} s]")
    return out


def stage_heavy_hex(a, backend, noise, cache, preds, fake_be=None) -> dict:
    from qiskit_ibm_runtime.fake_provider import FakeFez
    from krylov_qd.layout import find_patch, path_noise
    from krylov_qd.pipeline import reference as _ref
    be = fake_be or FakeFez()
    phys, edges, info = find_patch(be, a.heavy_hex)
    noise = path_noise(be, phys, edges)
    noise["source"] = f"medians on the {a.heavy_hex}-qubit patch ({be.name} target)"
    log(f"    noise model [hh{a.heavy_hex}]: e2 = {noise['e2']:.3e}, e_ro = {noise['e_ro']:.3e}")
    log(f"  patch on fake_fez: {info['n_edges']} edges, {info['cycles']} independent cycles, RCM bandwidth "
        f"{info['bandwidth_rcm']}, physical qubits {phys}")
    out = {"n": a.heavy_hex, "physical_qubits_fake_fez": phys, "edges": [list(e) for e in edges], "layout": info,
           "noise_model": noise, "families": {}}
    for fk in [f for f in a.families if f in HARDWARE_DEFAULT_FAMILIES]:
        t0 = time.perf_counter()
        fam = FAMILIES[fk]
        model = fam.model(a.heavy_hex, edges=edges, graph="hh")
        ref = _ref(model, cache, a.seed, log)
        res = analyse_family(fam, a.heavy_hex, D=a.D, shots=a.shots, B=a.boot, seed=a.seed, cache_dir=cache,
                             size_cap=a.size_cap, noise=noise, backend=backend, log=log, ref=ref, model=model)
        out["families"][fk] = {str(a.heavy_hex): trim(res)}
        preds.setdefault(fk, {})[f"hh{a.heavy_hex}"] = {
            "E0": res["E0"], "E0_method": res["referee"]["method"], "dt": fam.dt_for(a.heavy_hex), "D": a.D,
            "energy_trotter_noiseless": res["trotter"]["energy"], "n_cz_logical": res["trotter"]["n_cz_logical"],
            "edges": [list(e) for e in edges], "full_pool_err": {k: v["full_pool"]["err"] for k, v in res["arms"].items()}}
        log(f"    [{time.perf_counter() - t0:.0f} s]")
    return out


def per_circuit_sector(model, pools_j) -> list:
    return [{"in_sector": float(model.sector_ok(p).mean()), "ci": wilson(int(model.sector_ok(p).sum()), p.size)}
            for p in pools_j]


def trim(res: dict) -> dict:
    """Drop nothing heavy (the curves are small) but make keys JSON-safe."""
    return json.loads(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def with_device(fams: dict, out: Path) -> dict:
    """fams with a `device` arm added where results/hardware_analysis.json (run.py --hardware) has one: the device
    curve over re-orderings of its pool on the record's K grid and its full-pool ground-state weight. results.json
    itself is not changed."""
    p = out / "hardware_analysis.json"
    if not p.exists():
        return fams
    ext = json.loads(p.read_text())["extended"]
    fams = json.loads(json.dumps(fams))
    for key, e in ext.items():
        fk, n = e["family"], str(e["n"])
        if fk not in fams or n not in fams[fk]:
            continue
        gr = e["grid"]
        keep = [i for i, c in enumerate(gr["device"]) if c["median"] is not None]
        fams[fk][n]["arms"]["device"] = {
            "curve": {"sizes": [gr["sizes"][i] for i in keep], "median": [gr["device"][i]["median"] for i in keep],
                      "lo": [gr["device"][i]["lo"] for i in keep], "hi": [gr["device"][i]["hi"] for i in keep]},
            "quality": e["device_observed"]["quality"]}
    return fams


def replot(out: Path) -> None:
    m = json.loads((out / "results.json").read_text())["metrics"]
    fams = with_device(m["families"], out)
    plots.energy_vs_size(fams, out / "energy_vs_size.png")
    plots.quality_plot(fams, out / "sample_quality.png")
    if (out / "hardware_analysis.json").exists():
        plots.hardware_plot(json.loads((out / "hardware_analysis.json").read_text()), out / "hardware_ibm_fez.png")
    if m.get("dt_sweep"):
        plots.dt_sweep_plot(m["dt_sweep"], out / "dt_sweep.png")
    if m.get("d_dependence"):
        plots.d_dependence_plot(m["d_dependence"], out / "d_dependence.png")
    if m.get("heavy_hex"):
        plots.energy_vs_size(m["heavy_hex"]["families"], out / "energy_vs_size_heavy_hex.png",
                             title=f"Heavy-hex patch, {m['heavy_hex']['n']} qubits: subspace energy error vs size "
                                   "(referee: DMRG χ = 256, not exact)")


def hardware(a) -> None:
    """Offline analysis of a finished device record: re-check of its metrics, extended CIs, sector leakage, per-site
    excess, K-dependence; writes <out>/hardware_analysis.json and redraws the figures with the device."""
    from krylov_qd import hwanalysis as hw
    t0 = time.perf_counter()
    rp = Path(a.hardware)
    out = Path(a.out)
    R = hw.load(rp)
    if R.get("mode") != "sampler" or R.get("fake"):
        raise SystemExit(f"{rp}: expected a real-device Sampler record")
    P = hw.pending_for(rp)
    rj = out / "results.json"
    preds = json.loads(rj.read_text())["metrics"].get("hardware_predictions", {}) if rj.exists() else {}
    cache = ROOT / "results" / "cache"
    log(f"[exp45 --hardware] {rp.name}: job {R['job_id']} on {R['backend']}, {len(R['items'])} circuits x {R['shots']} "
        f"shots, {R.get('quantum_seconds')} QPU s; pending record: {'yes' if P else 'no'}")
    paths_sub = {str(it['meta']['n']): it['meta']['path'] for it in (P or R)['items']}
    paths_rec = {str(it['meta']['n']): it['meta']['path'] for it in R['items']}
    res = {"record": str(rp.relative_to(ROOT)) if rp.is_absolute() and ROOT in rp.parents else str(rp),
           "job_id": R["job_id"], "backend": R["backend"], "timestamp_fetch": R["timestamp"],
           "timestamp_submit": (P or {}).get("timestamp"), "quantum_seconds": R.get("quantum_seconds"),
           "estimated_qpu_s": R.get("estimated_qpu_s"), "usage_at_submit": (P or {}).get("usage_before"),
           "usage_after_fetch": R.get("usage_after"), "calibration_submit": (P or {}).get("calibration"),
           "calibration_fetch": R.get("calibration"), "paths_submitted": paths_sub, "paths_in_record": paths_rec,
           "paths_differ": {n: paths_sub[n] != paths_rec.get(n) for n in paths_sub},
           "headline_rows_record": R["metrics"]["headline_rows"], "hw_boot": a.hw_boot, "seed": a.seed}
    log("[1] re-check: the script's analyse() re-run on the stored counts")
    res["recheck"] = hw.recheck(R, cache, log=log)
    log("[2] readout from the j = 0 product states, sector leakage, per-site excess")
    res["readout_j0"] = hw.readout_from_j0(R)
    res["sector_leakage"] = hw.sector_leakage(R, P, preds, seed=a.seed)
    res["site_excess"] = hw.site_excess(R, P, seed=a.seed)
    log("[3] extended CIs (fresh draws, device re-orderings, stratified bootstrap) and K-dependence")
    B_fresh, B_dev, B_cal, B_grid = a.hw_boot
    res["extended"] = hw.extended(R, P, cache, B_fresh=B_fresh, B_dev=B_dev, B_cal=B_cal, B_grid=B_grid, seed=a.seed,
                                  log=log)
    res["wall_s"] = time.perf_counter() - t0
    (out / "hardware_analysis.json").write_text(json.dumps(res, indent=1, default=lambda o: o.tolist()
                                                           if hasattr(o, "tolist") else str(o)))
    if rj.exists():
        replot(out)
    log(f"[exp45 --hardware] done in {res['wall_s']:.0f} s -> {out / 'hardware_analysis.json'}")
    (out / "hardware_analysis.log").write_text("\n".join(_LOG) + "\n")


def main():
    a = parse()
    if a.hardware:
        return hardware(a)
    if a.replot:
        return replot(Path(a.out))
    t_start = time.perf_counter()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "results" / "cache"
    backend = get_backend(a.backend, seed=a.seed)
    noises = noise_params()
    fake_be = noises.pop("_backend", None)
    fpools, finfo = fake_pools()
    log(f"[exp45] quick={a.quick} n={a.n} families={a.families} D={a.D} shots/circuit={a.shots} B={a.boot} "
        f"size cap={a.size_cap}; fake rehearsal: {finfo or 'none'}")
    for k, v in noises.items():
        log(f"    noise model [{k}]: e2 = {v['e2']:.3e}, e_ro = {v['e_ro']:.3e} ({v['source']})")
    metrics: dict = {"noise_model": noises, "fake_rehearsal": finfo or None}

    # referees (shared by families with the same Hamiltonian)
    refs = {}
    log("[1] referees")
    for fk in a.families:
        for n in a.n:
            m = FAMILIES[fk].model(n)
            if m.label not in refs:
                refs[m.label] = reference(m, cache, a.seed, log)
    metrics["referee"] = {k: v[2] for k, v in refs.items()}
    if not a.quick and not a.no_lanczos24 and 24 in a.n:
        from krylov_qd.lanczos24 import xxz_sector_lanczos
        for lab, (E0, _, info) in list(refs.items()):
            if lab.startswith("xxz") and lab.endswith("chain24"):
                fam = next(FAMILIES[f] for f in a.families if FAMILIES[f].model(24).label == lab)
                El, li = xxz_sector_lanczos(fam.model(24))
                li["abs_diff_vs_dmrg"] = abs(El - E0)
                info["lanczos_check"] = {"E": El, **li}
                log(f"    sector Lanczos {lab}: E = {El:.10f}, |E − DMRG| = {abs(El - E0):.1e} "
                    f"(dim {li['dim']}, {li['time_s']:.0f} s)")

    if not a.no_sweep:
        log("[2] dt sweep (noiseless, equal shots)")
        metrics["dt_sweep"] = stage_dt_sweep(a, backend)
        plots.dt_sweep_plot(metrics["dt_sweep"], out / "dt_sweep.png")

    log("[3] arms at equal subspace size")
    fams: dict = {}
    preds: dict = {}
    for fk in a.families:
        fam = FAMILIES[fk]
        fams[fk] = {}
        for n in a.n:
            t0 = time.perf_counter()
            model = fam.model(n)
            noise = noises.get(str(n), noises["default"])
            log(f"  {fk} n={n} dt={fam.dt_for(n)} D={a.D}")
            extra = {}
            fp = fpools.get((fk, n))
            if fp is not None and len(fp) >= a.D + 1:
                extra["fake_fez"] = np.concatenate(fp[:a.D + 1])
            res = analyse_family(fam, n, D=a.D, shots=a.shots, B=a.boot, seed=a.seed, cache_dir=cache,
                                 size_cap=a.size_cap, noise=noise, extra_pools=extra, backend=backend, log=log,
                                 ref=refs[model.label])
            # per-circuit sector fractions: noise model (fresh draw, split by circuit) and the fake rehearsal
            from krylov_qd.pipeline import noise_model_draw, trotter_states as _ts
            states, tinfo = _ts(fam, model, a.D, backend)
            draw = noise_model_draw(model, states, a.shots, tinfo["n_cz_logical"], noise["e2"], noise["e_ro"])
            nm = draw(np.random.default_rng([a.seed, n, 7]))
            res["per_circuit"] = {"noise_model": per_circuit_sector(model, np.split(nm, a.D + 1))}
            if fp is not None:
                res["per_circuit"]["fake_fez"] = per_circuit_sector(model, fp[:a.D + 1])
            fams[fk][str(n)] = trim(res)
            preds.setdefault(fk, {})[str(n)] = {
                "E0": res["E0"], "E0_method": res["referee"]["method"], "dt": fam.dt_for(n), "D": a.D,
                "energy_trotter_noiseless": res["trotter"]["energy"], "n_cz_logical": res["trotter"]["n_cz_logical"],
                "noise_model_in_sector_per_circuit": [p["in_sector"] for p in res["per_circuit"]["noise_model"]],
                "full_pool_err": {k: v["full_pool"]["err"] for k, v in res["arms"].items()},
                "full_pool_dim": {k: v["full_pool"]["dim"] for k, v in res["arms"].items()},
                "classical_at_sizes": res["classical"]}
            log(f"    [{time.perf_counter() - t0:.0f} s]")
    metrics["families"] = fams
    metrics["hardware_predictions"] = preds

    log("[4] D dependence (noiseless Trotter arm)")
    metrics["d_dependence"] = stage_d_dependence(a, backend, refs)

    if a.heavy_hex:
        log(f"[3b] heavy-hex patch of {a.heavy_hex} qubits (fake_fez coupling map), DMRG referee (not exact)")
        metrics["heavy_hex"] = stage_heavy_hex(a, backend, noises["default"], cache, preds, fake_be)
        plots.energy_vs_size(metrics["heavy_hex"]["families"], out / "energy_vs_size_heavy_hex.png",
                             title=f"Heavy-hex patch, {a.heavy_hex} qubits: subspace energy error vs size (referee: DMRG χ = 256, not exact)")

    # headline table at each (family, n): every arm at the common size K_common (all sampled arms reach it)
    rows = []
    allf = {fk: dict(d) for fk, d in fams.items()}
    for fk, d in (metrics.get("heavy_hex") or {}).get("families", {}).items():
        allf.setdefault(fk, {}).update({f"hh{k}": v for k, v in d.items()})
    for fk, d in allf.items():
        for nk, res in d.items():
            E0 = res["E0"]
            Kh = res["K_common"]
            hd = headline_at(res, Kh)
            for arm, v in hd.items():
                q = res["arms"].get(arm, {}).get("quality", {})
                fpl = res["arms"].get(arm, {}).get("full_pool", {})
                rows.append({"family": fk, "n": nk, "arm": arm, "K": Kh, "rel_err_median": v["median"] / abs(E0)
                             if v["median"] is not None else None,
                             "rel_err_lo": (v.get("lo") / abs(E0)) if v.get("lo") is not None else None,
                             "rel_err_hi": (v.get("hi") / abs(E0)) if v.get("hi") is not None else None,
                             "in_sector": q.get("in_sector"), "distinct_in_sector": q.get("distinct_in_sector"),
                             "gs_weight_captured": q.get("gs_weight_captured"), "gs_xeb": q.get("gs_xeb"),
                             "full_pool_rel_err": fpl.get("rel_err"), "full_pool_dim": fpl.get("dim")})
    metrics["headline_table"] = rows
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with open(out / "energy_vs_size.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "n", "arm", "K", "err_median", "err_lo", "err_hi", "E0"])
        for fk, d in fams.items():
            for nk, res in d.items():
                for arm, r in res["arms"].items():
                    c = r["curve"]
                    for K, m, lo, hi in zip(c["sizes"], c["median"], c["lo"], c["hi"]):
                        w.writerow([fk, nk, arm, K, m, lo, hi, res["E0"]])
                for arm, c in res["classical"].items():
                    for K, e in zip(c["sizes"], c["err"]):
                        w.writerow([fk, nk, arm, K, e, e, e, res["E0"]])

    plots.energy_vs_size(with_device(fams, out), out / "energy_vs_size.png")
    plots.quality_plot(with_device(fams, out), out / "sample_quality.png")
    if metrics["d_dependence"]:
        plots.d_dependence_plot(metrics["d_dependence"], out / "d_dependence.png")
    metrics["wall_s"] = time.perf_counter() - t_start
    payload = {"seed": a.seed, "backend": a.backend, "qcore_version": qcore.__version__,
               "timestamp": datetime.now(timezone.utc).isoformat(),
               "config": {k: v for k, v in vars(a).items()}, "metrics": metrics}
    (out / "results.json").write_text(json.dumps(payload, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    (out / "run.log").write_text("\n".join(_LOG) + "\n")
    log(f"[exp45] done in {metrics['wall_s']:.0f} s → {out / 'results.json'}")


if __name__ == "__main__":
    main()
