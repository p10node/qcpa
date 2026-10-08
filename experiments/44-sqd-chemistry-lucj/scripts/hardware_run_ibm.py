"""SQD with LUCJ circuits for N2 / 6-31G on an IBM Heron: 32-qubit (10e,16o) samples at two geometries + the
exactly-checkable 20-qubit (10e,10o) point, one SamplerV2 job (qcore.hwjob).

Circuits (`sqd_chemistry.circuits.build_device_circuit`, identical to run.py's): |HF> -> LUCJ (1 repetition; 2 with
--full) from the system's CCSD t1/t2, zig-zag interaction pattern, alpha-beta terms on the orbitals p = 0, 4, 8, (12)
that embed SWAP-free on the live coupling map; each alpha-beta term goes through a bridge ancilla with the exact parity
construction (4 CZ, ancilla returned to |0> and measured as an error flag). The circuit is handed in full-width on
explicit physical qubits (best calibration-weighted embedding), the harness pins that layout and refuses SWAPs.

Default job = 16o_eq, 16o_str, 10o_eq x 75 000 shots (harness shots are per circuit) ~ 79 QPU s;
--full = 2 LUCJ repetitions, all four systems (adds 10o_str) x 100 000 shots ~ 140 QPU s.

Analysis (classical, `sqd_chemistry.analysis.evaluate_samples`, same settings as run.py): fraction of samples in the
(5, 5) sector, ancilla flag rate, SQD (qiskit-addon-sqd configuration recovery + subspace diagonalisation) at the K grid
and a half-subset bootstrap at the headline K; the same SQD on a uniform-random sample set of the device's shot count
(the control the device must beat) and on the ancilla-clean shots; every energy against FCI (exact for all four systems,
16o from results/fci_reference.json) and CCSD(T); run.py's predictions for the same circuit label (device model, Aer
trajectories, classical CISD sampler, pyscf selected CI) from results/results.json.

    uv run python scripts/hardware_run_ibm.py --backend fake:fez                                  # dry run
    uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit --shots 64 --systems 10o_eq   # local rehearsal (Aer)
    uv run python scripts/hardware_run_ibm.py --submit --no-wait                                  # real device
    uv run python scripts/hardware_run_ibm.py --job JOB_ID                                        # analyse later
`--job` needs the same --systems/--full/--pairs-ab as the submission (labels carry the alpha-beta pairs; if the live
calibration changes which pairs embed, pass --pairs-ab with the submitted ones).
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
ROOT = Path(__file__).resolve().parents[1]

from qcore.hwjob import Item, run_cli  # noqa: E402
from sqd_chemistry import analysis as A  # noqa: E402
from sqd_chemistry import circuits as C  # noqa: E402
from sqd_chemistry import noise, sqd  # noqa: E402

NAME = "exp44-sqd-lucj"
DEFAULT_SHOTS = 75000
FULL_SHOTS = 100000           # IBM max_shots per circuit


def extra(ap):
    ap.add_argument("--systems", nargs="+", default=None, choices=list(C.SYSTEMS),
                    help=f"default {C.DEFAULT_SYSTEMS}; --full: {C.FULL_SYSTEMS}")
    ap.add_argument("--full", action="store_true", help="2 LUCJ repetitions, 4 systems, 100 000 shots (~140 QPU s)")
    ap.add_argument("--reps", type=int, default=None, help="LUCJ repetitions (default 1, --full 2)")
    ap.add_argument("--pairs-ab", type=int, nargs="*", default=None,
                    help="alpha-beta orbitals to use instead of the largest embeddable prefix of 0 4 8 12")
    ap.add_argument("--n-boot", type=int, default=4, help="half-subset bootstrap replicates in the analysis")
    ap.add_argument("--aer-method", default="statevector", choices=["statevector", "matrix_product_state"],
                    help="fake --submit only: Aer method (statevector is exact and fine for the 23-qubit 10o circuit)")
    ap.add_argument("--aer-chi", type=int, default=64,
                    help="fake --submit only: MPS bond cap (64 reproduces the noiseless 35-qubit circuit; 32 does not)")


def build(args) -> list[Item]:
    be = args.hw_backend
    if args.full and "--shots" not in sys.argv:
        args.shots = FULL_SHOTS
    reps = args.reps or (2 if args.full else 1)
    systems = args.systems or (C.FULL_SYSTEMS if args.full else C.DEFAULT_SYSTEMS)
    if args.hw_fake and args.submit:
        opts = {"method": args.aer_method}
        if args.aer_method == "matrix_product_state":
            opts["matrix_product_state_max_bond_dimension"] = args.aer_chi
        be.set_options(**opts)
        print(f"[{NAME}] local rehearsal: Aer {opts}, one noisy trajectory per shot: ~5 s/shot (statevector, 23 q) and "
              f"~4 min/shot (MPS chi 64, 35 q) on the shared laptop -> rehearse 10o_eq with a few dozen shots")
    pred = _predictions()
    submitted = _submitted_embeddings(args)
    items = []
    for key in systems:
        sysm = A.load_system(key, ROOT / "results")
        pairs = None if args.pairs_ab is None else [(p, p) for p in args.pairs_ab]
        emb = submitted.get((key, reps))
        dc = C.build_device_circuit(key, be, n_reps=reps, system=sysm, pairs_ab=pairs, embedding=emb)
        exact = {k: v for k, v in sysm.referees().items()}
        p = pred.get(dc.label)
        if p:
            exact["run_py_predictions"] = p
        items.append(Item(dc.label, dc.circuit, meta=dc.meta(), exact=exact))
        print(f"[{NAME}] {dc.label}: {2 * sysm.norb} data + {len(dc.pairs_ab)} ancilla qubits, "
              f"alpha {dc.embedding.alpha}, beta {dc.embedding.beta}, ancillas {dc.embedding.anc}")
    return items


def _submitted_embeddings(args) -> dict:
    """--job: the physical layouts of the submitted circuits, from the pending record, keyed by (system, reps). Without
    this the rebuild would re-search the layout on the CURRENT calibration, and the record's physical_qubits,
    calibration snapshot and calibration_model would describe qubits the job never ran on (the label check passes,
    because labels carry only the system and the alpha-beta pairs; the counts themselves are read by register and are
    unaffected). Found on job db3ll2svf2bc73ctdesg, collected 5 h after submission."""
    if not getattr(args, "job", None):
        return {}
    from sqd_chemistry.layout import Embedding
    for d in (Path(args.out), ROOT / "results" / "hardware"):
        p = d / f"{NAME}_pending_{args.job}.json"
        if p.exists():
            rec = json.loads(p.read_text())
            out = {(it["meta"]["system"], it["meta"]["n_reps"]): Embedding.from_public(it["meta"]["embedding"])
                   for it in rec["items"]}
            print(f"[{NAME}] --job: rebuilding on the submitted layouts from {p.name}")
            return out
    print(f"[{NAME}] --job: no pending record found; the layout is re-searched on the current calibration and the "
          f"record's physical qubits / calibration may not be the submitted ones")
    return {}


def _predictions() -> dict:
    """run.py's numbers per circuit label (results/results.json), if that file exists."""
    path = ROOT / "results" / "results.json"
    if not path.exists():
        return {}
    R = json.loads(path.read_text())
    out = {}
    for key, r in R["metrics"]["systems"].items():
        for reps in (1, 2):
            c = r.get(f"circuit_r{reps}")
            if not c:
                continue
            sfx = "" if reps == 1 else "_r2"
            arms = {}
            for arm in (f"lucj_ideal{sfx}", f"device_model{sfx}", "fake_fez_aer", "cisd", "uniform", "fci_oracle"):
                ev = r["arms"].get(arm)
                if not ev:
                    continue
                b = ev.get("bootstrap") or {}
                arms[arm] = {"right_sector": ev["sector"]["right_sector_fraction"], "K": b.get("K"),
                             "sqd_err_mha_mean": b.get("error_mha_mean"), "lo": b.get("error_mha_lo"),
                             "hi": b.get("error_mha_hi"), "dim_mean": b.get("dim_mean"),
                             "per_K_err_mha": {K: v.get("error_mha") for K, v in ev["per_K"].items()}}
            out[c["label"]] = {"source": "results/results.json", "seed": R["seed"], "backend": R["backend"],
                               "lucj_energy": c["lucj"]["energy"], "lucj_p_hf": c["lucj"]["p_hf"],
                               "F_gates_calibration": c["F_gates_calibration"], "n_2q_isa": c["n_2q_isa"],
                               "arms": arms, "selected_ci": r.get("selected_ci")}
    return out


def _anc_matrix(it) -> tuple[np.ndarray, np.ndarray] | None:
    """Ancilla bits per shot from the joint counts (orb bits first, then anc bits, each qubit-ordered)."""
    if not it.joint:
        return None
    n_orb = 2 * it.meta["norb"]
    keys = list(it.joint)
    reps = [it.joint[k] for k in keys]
    arr = np.frombuffer("".join(keys).encode(), dtype=np.uint8).reshape(len(keys), -1) == ord("1")
    return np.repeat(arr[:, :n_orb], reps, axis=0), np.repeat(arr[:, n_orb:], reps, axis=0)


def analyse(items, args) -> dict:
    out = {"n_boot": args.n_boot, "per_circuit": {}}
    for i, it in enumerate(items):
        t0 = time.perf_counter()
        key = it.meta["system"]
        sysm = A.load_system(key, ROOT / "results")
        j = _anc_matrix(it)
        if j is not None:
            bits, anc = j
        else:
            bits, anc = sqd.counts_to_bits(it.counts, sysm.norb), None
        seed = args.seed * 1000 + 44 + i
        dev = A.evaluate_samples(sysm, bits, seed=seed, n_boot=args.n_boot, anc=anc)
        rng = np.random.default_rng([args.seed, i, 4401])
        uni = A.evaluate_samples(sysm, sqd.uniform_bits(sysm.norb, len(bits), rng), seed=seed + 1, n_boot=args.n_boot)
        clean = None
        if anc is not None and anc.size and (~anc.any(1)).sum() > 0:
            clean = A.evaluate_samples(sysm, bits[~anc.any(1)], seed=seed + 2, n_boot=0,
                                       K_grid=[A.SQD_SETTINGS[sysm.space]["K_headline"]])
        try:
            cal = noise.calibration_fidelity(it.isa, args.hw_backend)
            ro = noise.readout_vector(cal, "orb", 2 * sysm.norb)
            cal_pub = {"F_gates": cal["F_gates"], "readout_error_median": float(np.median(ro)),
                       "readout_fidelity_product": float(np.prod(1 - ro))}
        except Exception as e:
            cal_pub = {"unavailable": repr(e)[:160]}
        bd, bu = dev.get("bootstrap") or {}, uni.get("bootstrap") or {}
        row = {"label": it.label, "system": key, "shots": int(len(bits)), "referees": sysm.referees(),
               "device": dev, "uniform_same_shots": uni, "ancilla_clean": clean, "calibration_model": cal_pub,
               "seconds": time.perf_counter() - t0}
        if bd.get("energy_mean") is not None and bu.get("energy_mean") is not None:
            row["device_minus_uniform_mha"] = (bd["energy_mean"] - bu["energy_mean"]) * 1000
            row["device_better_than_uniform"] = bool(bd["energy_hi"] < bu["energy_lo"])
        if bd.get("energy_mean") is not None:
            row["device_minus_ccsd_t_mha"] = (bd["energy_mean"] - sysm.e_ccsd_t) * 1000
        out["per_circuit"][it.label] = row
        s = dev["sector"]
        print(f"[{NAME}] {it.label}: {s['shots']} shots, right sector {s['right_sector_fraction']:.4f} "
              f"± {s['right_sector_se']:.4f}, ancilla flag {dev.get('ancilla_flag_rate')}")
        for nm, ev in (("device", dev), ("uniform", uni)):
            b = ev.get("bootstrap") or {}
            print(f"    {nm:8s} " + "  ".join(
                f"K{K}: {v['error_mha']:.2f} mHa (dim {v['dim']})" if v.get("error_mha") is not None else f"K{K}: failed"
                for K, v in ev["per_K"].items())
                + (f"  boot@K{b['K']}: {b['error_mha_mean']:.2f} [{b['error_mha_lo']:.2f}, {b['error_mha_hi']:.2f}]"
                   if b.get("error_mha_mean") is not None else ""))
        print(f"    CCSD(T) {(sysm.e_ccsd_t - sysm.e_fci) * 1000:.2f} mHa above FCI; "
              f"device - uniform {row.get('device_minus_uniform_mha')} mHa")
    return out


if __name__ == "__main__":
    run_cli(NAME, build, analyse, extra=extra, default_shots=DEFAULT_SHOTS,
            description="SQD with LUCJ circuits for N2 at 20/32 qubits on IBM hardware (qcore.hwjob)")
