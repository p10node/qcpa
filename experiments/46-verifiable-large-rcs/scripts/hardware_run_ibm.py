"""Experiment 46 on IBM hardware: random circuits at 20-156 qubits with three exactly verifiable sub-structures
(qcore.hwjob batch harness; see scripts/HARDWARE.md).

What runs (one SamplerV2 job; default = the "one job" config, ≈ 31 QPU s)
    The device graph is read at build time (coupling map + target): broken / outlier couplers (error > 5x median) are
    dropped, readout outliers are kept out of the small regions, the remaining heavy-hex graph is 3-edge-coloured and
    cut into nested connected patches of ≈ 20 qubits grown from its centre (verifiable_rcs.device). Regions n20 ⊂ n40
    ⊂ n80 (⊂ chip with --full) are unions of the first patches. Every circuit is written on explicit physical qubits
    (full-width circuit, classical bit i = region qubit i), so the embedding is SWAP-free by construction; the harness
    pins the trivial layout of full-width circuits and refuses to run if SWAPs were needed. Opt level defaults to 1
    here, like run.py (level 3 would only re-synthesise rz angles).
    A  mirror: Haar-SU(2) + CZ brickwork U over the three edge colours (experiment 36's generator conventions),
       barrier, random Pauli layer, barrier, Pauli-frame quasi-inverse Ũ: ideal output = one known bitstring at any n.
       n ∈ {20, 40, 80} x d ∈ {4, 8, 16}.
    B  patch XEB: the forward brickwork with every CZ between different patches removed; exact 2^m probabilities per
       patch (qcore aer statevector). n ∈ {20, 40, 80} x d ∈ {4, 8}. At n20 the patch is the whole circuit.
    C  Clifford core + sparse T: random-Clifford mirror with k T gates at random slots; exact sparse output
       distribution (≤ 2^k strings) by Pauli propagation (Stim). n ∈ {20, 40, 80} x (d, k) ∈ {(8, 0), (8, 8)}.
    X36 experiment 36's own chain20 d = 8 seed 0 circuit (laid out by the transpiler, as in 36): the same circuit as
       in 36's ibm_fez job db1a71jid5ic73eqs8og, a direct drift anchor.
    --full: + the chip-scale region, A d ∈ {2, 4, 8, 16} + a second seed at d = 8, B d ∈ {4, 8, 12},
       C (d, k) ∈ {4, 8} x {0, 4, 8}, X36 d ∈ {4, 8, 12}: ≈ 59 circuits ≈ 83 QPU s.

Analysis (analyse(); verifiable_rcs.analysis): per-circuit success probability, Proctor polarisation and per-qubit
success map (A); per-patch XEB ratio and product fidelity with a shot bootstrap (B); normalised XEB of the exact
sparse distribution, deterministic-qubit polarisation, T-affected marginals and edge ZZ vs exact and vs an ideal
sampler at the same shots (C); fits f per cycle per n; digital error model from the calibration of the qubits used;
experiment 36's f = 0.9626 scaled to each region; the chip-scale depth-8 extrapolation with a 95 % interval.

Local rehearsal: on a fake backend `--submit` runs verifiable_rcs.rehearsal.LocalPauliSampler (installed in place of
qcore.hwjob.make_sampler, fake backends only): the calibration's Pauli twin, simulated exactly per circuit
(stabilizer / Clifford+T trajectories / MPS / statevector, product circuits per patch); circuits beyond a per-circuit
time budget come back with zero shots and are reported as skipped.

    uv run python scripts/hardware_run_ibm.py --backend fake:fez                          # dry run (no key)
    uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit --shots 400     # local Pauli rehearsal
    QISKIT_IBM_TOKEN=... uv run python scripts/hardware_run_ibm.py --backend ibm_fez      # real dry run
    QISKIT_IBM_TOKEN=... uv run python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait
    QISKIT_IBM_TOKEN=... uv run python scripts/hardware_run_ibm.py --backend ibm_fez --job JOB_ID   # read-only
`--job` reloads the chip partition, calibration and circuit options from results/hardware/<NAME>_pending_<JOB>.json
(or --chip-json FILE), so the rebuilt circuits are the submitted ones even after the device recalibrates.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import qcore.hwjob as H  # noqa: E402
from qcore import get_backend  # noqa: E402
from qcore.hwjob import run_cli  # noqa: E402
from verifiable_rcs import jobs as J  # noqa: E402
from verifiable_rcs.analysis import analyse_job, headline  # noqa: E402
from verifiable_rcs.device import build_chip, chip_from_json, chip_to_json  # noqa: E402
from verifiable_rcs.jobs import NAME  # noqa: E402
from verifiable_rcs.predict import direct_forward_predictions  # noqa: E402
from verifiable_rcs.rehearsal import make_sampler_factory  # noqa: E402
from verifiable_rcs.report import print_report  # noqa: E402

_STATE: dict = {}


def extra(ap):
    ap.set_defaults(opt_level=1)          # same as run.py; the harness pins the trivial layout of full-width circuits anyway
    ap.add_argument("--full", action="store_true", help="chip-scale region + more depths/variants/seeds (≈ 83 QPU s)")
    ap.add_argument("--sizes", nargs="+", default=None, help="region sizes, e.g. 20 40 80 chip")
    ap.add_argument("--a-depths", type=int, nargs="+", default=None)
    ap.add_argument("--b-depths", type=int, nargs="+", default=None)
    ap.add_argument("--c-variants", nargs="+", default=None, help="depth:T-count pairs, e.g. 8:0 8:8")
    ap.add_argument("--circuit-seeds", type=int, nargs="+", default=None)
    ap.add_argument("--anchor-depths", type=int, nargs="*", default=None, help="experiment-36 chain20 anchors")
    ap.add_argument("--chip-json", default=None, help="pin the chip partition + calibration (a record with args.chip_info)")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--rehearsal-budget", type=float, default=120.0, help="fake backends: max seconds per circuit")


def config_from_args(args) -> J.JobConfig:
    cfg = J.full_config() if args.full else J.default_config()
    if args.sizes:
        cfg.sizes = [s if s == "chip" else int(s) for s in args.sizes]
    if args.a_depths:
        cfg.a_depths = args.a_depths
    if args.b_depths:
        cfg.b_depths = args.b_depths
    if args.c_variants:
        cfg.c_variants = [tuple(int(x) for x in v.split(":")) for v in args.c_variants]
    if args.circuit_seeds:
        cfg.seeds = args.circuit_seeds
    if args.anchor_depths is not None:
        cfg.anchor_depths = args.anchor_depths
    return cfg


def _pinned(args) -> tuple[dict | None, dict | None]:
    src = None
    if args.chip_json:
        src = Path(args.chip_json)
    elif args.job:
        p = Path(args.out) / f"{NAME}_pending_{args.job}.json"
        src = p if p.exists() else None
    if src is None:
        return None, None
    rec = json.loads(src.read_text())
    a = rec.get("args", rec)
    return a.get("chip_info"), a.get("job_config")


def build(args):
    be = args.hw_backend
    chip_info, job_cfg = _pinned(args)
    if chip_info:
        chip = chip_from_json(chip_info)
        print(f"[{NAME}] chip partition + calibration pinned from the submission record ({chip.backend_name})")
    else:
        chip = build_chip(be)
    if job_cfg:
        cfg = J.JobConfig(**{k: v for k, v in job_cfg.items()})
        cfg.c_variants = [tuple(v) for v in cfg.c_variants]
        cfg.a_extra = [tuple(v) for v in cfg.a_extra]
    else:
        cfg = config_from_args(args)
    if "chip" in cfg.sizes or any(isinstance(s, int) and s > chip.n_chip for s in cfg.sizes):
        print(f"[{NAME}] chip-scale region: {chip.n_chip} of {chip.n_device} qubits ({len(chip.patches)} patches)")
    specs = J.build_specs(chip, cfg, sv=get_backend("aer", seed=args.seed))
    items = J.to_items(specs, chip.n_device)
    args.chip_info = chip_to_json(chip)
    args.job_config = cfg.to_json()
    _STATE.update(chip=chip, cfg=cfg)
    s = chip.summary()
    print(f"[{NAME}] chip {chip.n_chip} qubits, {s['n_good_edges']} usable couplers (colours {s['colour_counts']}), "
          f"{len(s['dropped_edges'])} couplers dropped, {len(s['dropped_qubits'])} readout outliers kept out of the core; "
          f"patches {s['patch_sizes']}")
    if args.hw_fake and args.submit:
        H.make_sampler = make_sampler_factory(seed=args.seed, budget_s=args.rehearsal_budget)
        print(f"[{NAME}] fake backend: local Pauli-twin rehearsal (verifiable_rcs.rehearsal), "
              f"≤ {args.rehearsal_budget:.0f} s per circuit, over-budget circuits are skipped")
    return items


def analyse(items, args):
    chip, cfg = _STATE["chip"], _STATE["cfg"]
    job = analyse_job(items, chip.cal, min_patch=cfg.min_patch_for_product, n_boot=args.n_boot, seed=args.seed)
    c_chip = J.colour_cycle_cz(chip, chip.region(len(chip.patches)))
    regs = [(J.size_tag(s), J.region_of(chip, s)[0]) for s in cfg.sizes if s != "chip"] + [("chip", chip.region(len(chip.patches)))]
    try:
        direct = direct_forward_predictions(chip, args.hw_backend, regs, depths=(4, 8), seed=args.seed)
    except Exception as e:                                   # never lose a device run to a prediction
        direct = {"unavailable": repr(e)[:200]}
    head = headline(job, c_chip, chip.n_chip, depth=8, direct=direct if "unavailable" not in direct else None)
    skipped = [it.label for it in items if not it.counts]
    print_report(job, head, skipped=skipped)
    return {"headline": head, "skipped_labels": skipped, **job,
            "chip": {k: v for k, v in chip.summary().items() if k != "patches"}}


if __name__ == "__main__":
    run_cli(NAME, build, analyse, extra=extra, default_shots=4000,
            description="Experiment 46: verifiable RCS at 20-156 qubits (mirror / patch XEB / Clifford+T) on IBM hardware")
