"""build / analyse / CLI options of scripts/hardware_run_ibm.py (kept in the package so tests and run.py can use them).

The harness (qcore.hwjob.run_cli) does the rest: transpile with routing_method="none" (refuses SWAPs), QPU-second
estimate, dry-run / pending / final records, --job read-only re-analysis. Two things are specific to this experiment:
  * opt-level defaults to 1: at levels 2–3 the transpiler's VF2 layout maps a full-chip circuit onto a *different*
    automorphism of the coupling graph (checked on fake_fez), which would make a later --job rebuild ambiguous. Level 1
    keeps the trivial layout; qcore.hwjob (since 2026-10-08) also pins the trivial layout of full-width circuits at
    every level. The analysis handles both forms of the recorded physical_qubits;
  * with --job, the plan (qubits, colouring, witness patch, calibration snapshot, config, tag) is taken from the pending
    record of that job, so the analysis compares with the calibration of the submission day and the rebuilt circuits
    are the submitted ones, whatever the device's calibration is at collection time."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .analysis import analyse_day
from .circuits import CensusConfig, build_census, make_plan

NAME = "exp43-noise-census"
SECONDS_PER_4000 = 1.4


def extra(ap) -> None:
    ap.set_defaults(opt_level=1)
    ap.add_argument("--tag", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                    help="day label stored in the record args (default: today, UTC)")
    ap.add_argument("--full", action="store_true", help="bigger census: RB to m = 256 × 3, mirror to d = 64, 10 random "
                                                        "readout strings, 5 delays, two-quadrature Ramsey (59 circuits)")
    ap.add_argument("--rb-lengths", type=int, nargs="+", default=None)
    ap.add_argument("--rb-seqs", type=int, default=None)
    ap.add_argument("--mirror-depths", type=int, nargs="+", default=None)
    ap.add_argument("--mirror-all-depths", type=int, nargs="*", default=None)
    ap.add_argument("--readout-random", type=int, default=None)
    ap.add_argument("--taus-us", type=float, nargs="+", default=None)
    ap.add_argument("--ramsey-quad", action="store_true", help="add the second Ramsey quadrature (detuning-free |coherence|)")
    ap.add_argument("--no-witness", action="store_true")
    ap.add_argument("--circuit-seed", type=int, default=2026, help="seed of every random circuit (same set every day)")
    ap.add_argument("--max-cz-error", type=float, default=0.5, help="CZ edges at or above this calibrated error are left out")
    ap.add_argument("--twin-traj", type=int, default=8, help="fake backends: Pauli trajectories for the witness circuit")
    ap.add_argument("--n-boot", type=int, default=200, help="bootstrap replicas in the analysis")


def config_from_args(args) -> CensusConfig:
    cfg = CensusConfig.full() if getattr(args, "full", False) else CensusConfig()
    for k in ("rb_lengths", "rb_seqs", "mirror_depths", "mirror_all_depths", "readout_random", "taus_us"):
        v = getattr(args, k, None)
        if v is not None:
            setattr(cfg, k, v)
    if getattr(args, "ramsey_quad", False):
        cfg.ramsey_quad = True
    if getattr(args, "no_witness", False):
        cfg.witness = False
    cfg.circuit_seed = getattr(args, "circuit_seed", cfg.circuit_seed)
    cfg.max_cz_error = getattr(args, "max_cz_error", cfg.max_cz_error)
    return cfg


def pending_record(args) -> dict | None:
    if not getattr(args, "job", None):
        return None
    p = Path(args.out) / f"{NAME}_pending_{args.job}.json"
    return json.loads(p.read_text()) if p.exists() else None


def build(args):
    from qcore.hwjob import Item
    if args.hw_fake and (args.dd or args.twirl):
        raise SystemExit("--dd / --twirl are not modelled by the local twin (TwinSampler); drop them on fake backends")
    if args.opt_level != 1:
        print(f"[{NAME}] note: --opt-level {args.opt_level}: barriers keep every layer, the layout stays trivial only if the "
              "harness pins it for full-width circuits (qcore.hwjob ≥ 2026-10-08)")
    pend = pending_record(args)
    if pend is not None:
        plan = pend["items"][0]["meta"]["plan"]
        cfg = CensusConfig(**plan["config"])
        args.tag = pend.get("args", {}).get("tag", args.tag)
        print(f"[{NAME}] --job {args.job}: plan, config and tag ({args.tag}) taken from the pending record "
              f"(calibration of {plan['calibration'].get('last_update')})")
    else:
        if getattr(args, "job", None):
            print(f"[{NAME}] --job {args.job}: no pending record in {args.out}; rebuilding from today's calibration "
                  "(pass the same census options as at submission)")
        cfg = config_from_args(args)
        plan = make_plan(args.hw_backend, cfg)
    rows = build_census(plan, cfg)
    items = [Item(r["label"], r["circuit"], meta=r["meta"], exact=r["exact"]) for r in rows]
    items[0].meta["plan"] = plan
    n = len(items)
    est = SECONDS_PER_4000 * n * args.shots / 4000
    w = plan.get("witness") or {}
    print(f"[{NAME}] census of {len(plan['qubits'])} qubits / {len(plan['edges'])} CZ edges "
          f"(colours {[len(c) for c in plan['colours']]}, {len(plan['excluded_edges'])} edges excluded), "
          f"witness patch {w.get('phys')} (bulk {w.get('phys', [None] * 22)[w.get('bulk', 0)] if w else None}); "
          f"{n} circuits × {args.shots} shots ≈ {est:.1f} QPU s/day, ≈ {28 * est:.0f} QPU s per 28-day window "
          f"(Open Plan: 600 s); tag {args.tag}")
    if args.hw_fake and args.submit:
        import qcore.hwjob as H
        from .twin import TwinSampler

        def _twin_sampler(backend, shots, dd=False, twirl=False, seed=None, *_, **__):
            return TwinSampler(backend, shots, seed=args.seed if seed is None else int(seed), max_traj=args.twin_traj)
        H.make_sampler = _twin_sampler
        print(f"[{NAME}] local rehearsal on the {args.hw_backend.name} twin: exact product-state propagation (RB, "
              f"readout, T1/T2*), Stim + Pauli-twirled twin (mirror), {args.twin_traj} Pauli trajectories (witness)")
    return items


def analyse(items, args) -> dict:
    pub = [it.public() for it in items]
    twin_log = None
    if args.hw_fake:
        from .twin import LOG
        twin_log = {"witness": LOG.get("witness")}
    m = {"tag": args.tag, **analyse_day(pub, n_boot=args.n_boot, seed=args.seed, twin_log=twin_log)}
    if args.hw_fake:
        from .twin import LOG
        m["rehearsal"] = {"simulator": "TwinSampler (noise_census.twin)",
                          "twin_has_delay_relaxation": (LOG.get("_twin") or {}).get("delay_relaxation"),
                          "per_circuit": {k: {kk: vv for kk, vv in v.items() if kk != "traj_p1" or k == "witness"}
                                          for k, v in LOG.items() if not k.startswith("_")}}
    return m
