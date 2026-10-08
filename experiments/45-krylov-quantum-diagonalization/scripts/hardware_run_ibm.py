"""Sample-based Krylov quantum diagonalisation (SKQD) on an IBM Heron device: experiment 45's Trotter circuits.

Circuits: for each family (Hamiltonian × initial state, `krylov_qd.models.FAMILIES`) and chain length n, the states
U(t_j)|ψ0⟩ = [second-order Trotter step(dt)]^j |ψ0⟩ for j = 0 … D, measured in the computational basis — no ancilla,
no controlled unitaries. Each n sits on its own SWAP-free path of the device (found from backend.target at build time,
outlier qubits/edges excluded; meta["layout_group"] = "path<n>", all time points and families of one n share it);
the circuits are handed in as device-wide QuantumCircuits, so the harness pins that layout.
Default (one job): families xxz_d1 (Heisenberg, Néel) and tfim_h1_z (critical TFIM, |0…0⟩) × n ∈ {12, 24, 48} × D + 1
= 5 time points = 30 circuits × 4 000 shots ≈ 42 QPU s. `--full`: four families (Δ = 1, 0.5; h = 1, 0.5) = 60 circuits
≈ 84 QPU s, plus `--heavy-hex 40` (a 40-qubit heavy-hex patch, 3-colour Trotter, xxz_d1 + tfim_h1_z, 10 circuits
≈ 14 QPU s) — ≈ 98 QPU s together.

Analysis (classical, krylov_qd.pipeline): the union of each (family, n)'s samples defines the subspace; H is projected
onto it (XXZ: Hamming-weight filter, raw and with SQD configuration recovery; TFIM: flip-symmetric states) and
diagonalised. Compared at EQUAL subspace size with: samples of the exact ground state (ED / DMRG MPS), samples of the
noiseless Trotter states (statevector n ≤ 14, MPS χ = 64 beyond), uniform in-sector samples, a depolarising + readout
model with this run's calibration medians, and the classical CIPSI / local-move expansions; referee E0 = ED (n = 12)
or DMRG (n = 24, 48; free fermions check the TFIM). Sample quality: fraction in the right sector per circuit (Wilson
CI), ground-state weight captured, ground-state XEB. Heavy-hex groups have no exact referee: E0 there is DMRG at χ = 256
on the RCM-ordered patch (quasi-1-D, truncation-error estimate recorded) — variational energies stay comparable anyway.

`--estimator`: the same states without measurement, observables = the Hamiltonian's Pauli terms (EstimatorV2; use
`--zne-factors 1 3 5`, ≈ 3× the cost); record name exp45-krylov-qd-est; analysis = ⟨H⟩ of every Trotter state vs the
noiseless value.

    uv run python scripts/hardware_run_ibm.py --backend fake:fez                         # dry run
    uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit --n 12         # local noisy rehearsal
    uv run python scripts/hardware_run_ibm.py --submit --no-wait                         # real device (needs key)
    uv run python scripts/hardware_run_ibm.py --job JOB_ID                               # analyse later (same options)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from qcore.hwjob import Item, run_cli
from krylov_qd.circuits import logical_cz_count, to_device, trotter_circuit
from krylov_qd.layout import find_patch, find_path, path_noise
from krylov_qd.models import FAMILIES, FULL_FAMILIES, HARDWARE_DEFAULT_FAMILIES, U64
from krylov_qd.skqd import headline_at, wilson

ROOT = Path(__file__).resolve().parents[1]
ESTIMATOR = "--estimator" in sys.argv
NAME = "exp45-krylov-qd-est" if ESTIMATOR else "exp45-krylov-qd"
CACHE = ROOT / "results" / "cache"
_GROUPS: dict = {}          # (family, n, graph) → {"model", "phys", "edges", "layout_info"}


def extra(ap):
    ap.add_argument("--families", nargs="+", default=None, choices=sorted(FAMILIES))
    ap.add_argument("--n", type=int, nargs="+", default=[12, 24, 48])
    ap.add_argument("--D", type=int, default=4, help="time steps (circuits j = 0 … D per family and n)")
    ap.add_argument("--full", action="store_true", help="four families + the 40-qubit heavy-hex variant")
    ap.add_argument("--heavy-hex", type=int, default=0, help="add a heavy-hex patch of this many qubits (0 = off)")
    ap.add_argument("--estimator", action="store_true", help="EstimatorV2 job: ⟨H⟩ of every Trotter state")
    ap.add_argument("--boot", type=int, default=8, help="replicates per arm in the analysis")
    ap.add_argument("--size-cap", type=int, default=16384)


def _predictions() -> dict:
    p = ROOT / "results" / "results.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text())["metrics"].get("hardware_predictions", {})


def _exact_for(fam, model, D, preds, graph) -> dict:
    """Referee numbers for the items: from run.py's results.json when dt and D match, else computed here."""
    pr = preds.get(fam.key, {}).get(str(model.n) if graph == "chain" else f"{graph}{model.n}")
    same_graph = graph == "chain" or (pr and sorted(map(tuple, pr.get("edges", []))) == sorted(model.edges))
    if pr and same_graph and abs(pr["dt"] - fam.dt_for(model.n)) < 1e-12 and pr["D"] >= D:
        return {"E0": pr["E0"], "E0_method": pr["E0_method"], "energy_noiseless": pr["energy_trotter_noiseless"][:D + 1],
                "source": "results/results.json"}
    from krylov_qd.pipeline import reference, trotter_states
    E0, _, info = reference(model, CACHE, 0, log=print)
    _, tinfo = trotter_states(fam, model, D)
    return {"E0": E0, "E0_method": info["method"], "energy_noiseless": tinfo["energy"], "source": "computed at build"}


def submitted_layouts(args) -> dict:
    """{(graph, n): physical qubits} of the pending record of --job, so a later fetch analyses the qubits that ran
    (the 2026-10-08 fetch re-found paths on a five-hour-older calibration and recorded qubits that never ran)."""
    jid = getattr(args, "job", None)
    if not jid:
        return {}
    p = Path(args.out) / f"{NAME}_pending_{jid}.json"
    if not p.exists():
        return {}
    out = {}
    for it in json.loads(p.read_text()).get("items", []):
        m = it.get("meta") or {}
        key = (m.get("graph"), m.get("n"))
        if m.get("path") and key not in out and None not in key:
            out[key] = [int(q) for q in m["path"]]
    return out


def build(args) -> list[Item]:
    be = args.hw_backend
    fams = args.families or (FULL_FAMILIES if args.full else HARDWARE_DEFAULT_FAMILIES)
    hh = args.heavy_hex or (40 if args.full else 0)
    preds = _predictions()
    pinned = submitted_layouts(args)
    if getattr(args, "job", None) and not pinned:
        print(f"[{NAME}] WARNING: --job without a pending record: paths are re-chosen from today's calibration")
    groups = []
    for n in sorted(set(args.n)):
        edges = [(i, i + 1) for i in range(n - 1)]
        if ("chain", n) in pinned:
            phys = pinned[("chain", n)]
            info = dict(path_noise(be, phys, edges), pinned=True)
            info["cz_errors"] = [info["e2"]]
        else:
            phys, info = find_path(be, n, seed=args.seed)
        groups.append(("chain", n, phys, edges, info))
    if hh:
        if ("hh", hh) in pinned:
            raise SystemExit("--job with a pinned heavy-hex patch is not supported yet; pass the same options and expect re-selection")
        phys, edges, info = find_patch(be, hh)
        groups.append(("hh", hh, phys, edges, info))
    items = []
    for graph, n, phys, edges, info in groups:
        print(f"[{NAME}] {graph} n = {n}: physical qubits {phys}"
              + (f" (median CZ error {np.median(info['cz_errors']):.2e})" if "cz_errors" in info else
                 f" ({info['n_edges']} edges, {info['cycles']} cycles, RCM bandwidth {info['bandwidth_rcm']})"))
        for fk in (fams if graph == "chain" else [f for f in HARDWARE_DEFAULT_FAMILIES]):
            fam = FAMILIES[fk]
            model = fam.model(n, edges=edges, graph=graph)
            _GROUPS[(fk, n, graph)] = {"model": model, "phys": phys, "edges": edges, "layout_info": info}
            ex = _exact_for(fam, model, args.D, preds, graph)
            for j in range(args.D + 1):
                c = trotter_circuit(model, fam.psi0, fam.dt_for(n), j)
                qc = to_device(c, phys, be.num_qubits, measure=not args.estimator)
                meta = {"family": fk, "n": n, "j": j, "dt": fam.dt_for(n), "D": args.D, "graph": graph,
                        "layout_group": f"{graph}{n}", "path": phys, "psi0": fam.psi0,
                        "n_cz_expected": logical_cz_count(c, fractional=args.fractional)}
                if graph == "hh":
                    meta["edges"] = [list(e) for e in edges]
                exact = {"E0": ex["E0"], "E0_method": ex["E0_method"], "energy_noiseless": ex["energy_noiseless"][j],
                         "in_sector_noiseless": 1.0, "source": ex["source"]}
                obs = None
                if args.estimator:
                    obs, coeffs = [], []
                    for cf, ps in model.pauli_terms():
                        full = ["I"] * be.num_qubits
                        for q, ch in enumerate(ps):
                            full[phys[q]] = ch
                        obs.append("".join(full)); coeffs.append(cf)
                    meta["coeffs"] = coeffs
                items.append(Item(f"{fk}_{graph}{n}_j{j}", qc, meta=meta, exact=exact, observables=obs))
    return items


# ----------------------------------------------------------------------------- analysis
def _analyse_estimator(items, args) -> dict:
    out = {}
    for it in items:
        c = np.array(it.meta["coeffs"])
        ev, sd = np.array(it.evs), np.array(it.stds)
        E, se = float(c @ ev), float(math.sqrt(np.sum((c * sd) ** 2)))
        out[it.label] = {"E": E, "se": se, "E_noiseless": it.exact["energy_noiseless"], "E0": it.exact["E0"],
                         "z_vs_noiseless": (E - it.exact["energy_noiseless"]) / se if se > 0 else None}
        print(f"  {it.label:28s} ⟨H⟩ = {E:9.4f} ± {se:.4f}   noiseless {it.exact['energy_noiseless']:9.4f}   E0 {it.exact['E0']:.4f}")
    return {"mode": "estimator", "per_circuit": out}


def analyse(items, args) -> dict:
    if args.estimator:
        return _analyse_estimator(items, args)
    from krylov_qd.pipeline import analyse_family, reference
    arm = "fake_fez" if args.hw_fake else "device"
    by: dict = {}
    for it in items:
        m = it.meta
        by.setdefault((m["family"], m["n"], m["graph"]), {})[m["j"]] = it
    results, rows = {}, []
    for (fk, n, graph), its in by.items():
        t0 = time.perf_counter()
        fam = FAMILIES[fk]
        g = _GROUPS.get((fk, n, graph))
        model = g["model"] if g else fam.model(n, edges=its[0].meta.get("edges"), graph=graph)
        js = sorted(its)
        pools = []
        for j in js:
            cnt = its[j].counts
            keys = list(cnt)
            pools.append(np.repeat(model.from_strings(keys), [cnt[k] for k in keys]))
        shots = its[js[0]].shots
        noise = path_noise(args.hw_backend, its[js[0]].meta["path"], model.edges)
        ref = reference(model, CACHE, args.seed)
        print(f"[{NAME}] {fk} {graph}{n}: {len(js)} circuits × {shots} shots; noise medians e2 {noise['e2']:.2e}, "
              f"readout {noise['e_ro']:.2e}")
        res = analyse_family(fam, n, D=max(js), shots=shots, B=args.boot, seed=args.seed, cache_dir=CACHE,
                             size_cap=args.size_cap, noise=noise, extra_pools={arm: np.concatenate(pools)},
                             ref=ref, model=model, log=print)
        per_j = []
        for j, p in zip(js, pools):
            ok = model.sector_ok(p)
            per_j.append({"j": j, "in_sector": float(ok.mean()), "in_sector_ci": wilson(int(ok.sum()), p.size),
                          "distinct": int(np.unique(p).size),
                          "n_2q_isa": its[j].n_2q, "energy_noiseless": its[j].exact["energy_noiseless"]})
        K_dev = res["arms"][arm]["quality"]["distinct_in_sector"]
        Kh = res["K_common"]                               # every sampled arm, the device included, reaches it
        head = headline_at(res, Kh)
        E0 = res["E0"]
        res["per_circuit_device"] = per_j
        res["headline"] = {"K": Kh, "K_device_distinct": K_dev, "rel_err": {
            a: (v["median"] / abs(E0) if v["median"] is not None else None) for a, v in head.items()},
            "device_full_pool_rel_err": res["arms"][arm]["full_pool"]["rel_err"],
            "referee": res["referee"]["method"], "exact_referee": graph == "chain"}
        results[f"{fk}_{graph}{n}"] = json.loads(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        dv = res["arms"][arm]
        print(f"  → {fk} {graph}{n}: {arm} in-sector {dv['quality']['in_sector']:.3f}, distinct {K_dev}, "
              f"full-pool ΔE/|E0| {dv['full_pool']['rel_err']:.4f}; at K = {Kh}: "
              + ", ".join(f"{a} {v:.4f}" for a, v in res["headline"]["rel_err"].items() if v is not None)
              + f" [{time.perf_counter() - t0:.0f} s]")
        rows.append({"group": f"{fk}_{graph}{n}", "K": Kh, **{a: v for a, v in res["headline"]["rel_err"].items()}})
    return {"mode": "sampler", "arm_name": arm, "headline_rows": rows, "groups": results}


if __name__ == "__main__":
    run_cli(NAME, build, analyse, extra=extra, default_shots=4000,
            description="SKQD of XXZ / TFIM chains on an IBM device (experiment 45, qcore.hwjob)")
