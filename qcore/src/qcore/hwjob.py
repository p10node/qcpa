"""qcore.hwjob — batch execution of experiment circuits on IBM Quantum hardware, or on a fake Heron backend for dry
runs and local noisy rehearsals. One Sampler job per experiment, perfect-layout checks, secret-free result records and
read-only re-analysis of finished jobs.

Credentials come from the environment only: QISKIT_IBM_TOKEN (IBM Cloud API key), optionally QISKIT_IBM_INSTANCE (CRN).
Nothing from the environment is ever written to a record (asserted before writing).

Typical experiment script (≈ 60 lines):

    from qcore.hwjob import Item, run_cli
    def build(args) -> list[Item]:        # circuits are qcore Circuits or qiskit QuantumCircuits with ONE classical register
        ...
    def analyse(items, args) -> dict:     # every item now has .counts (qubit-ordered bitstrings) and .shots
        ...
    if __name__ == "__main__":
        run_cli("exp34-wsqaoa", build, analyse, extra=lambda p: p.add_argument("--n", type=int, nargs="+", default=[8, 12]))

CLI:  --backend NAME | fake:fez | fake:marrakesh | fake:torino | fake:kingston   (default: least busy real device)
      --shots N  --opt-level {1,2,3}  --dd (XY4 dynamical decoupling)  --twirl (gate + measurement twirling)
      --submit [--no-wait]  --job ID  --allow-swaps  --out DIR  --seed N
Modes: dry run (default)  → transpile every circuit, refuse SWAPs unless --allow-swaps, estimate QPU seconds,
                              write <out>/<name>_dry_run.json
       --submit            → one job; waits and analyses unless --no-wait (then writes <out>/<name>_pending_<job>.json)
       --job ID            → fetch a finished job (read-only), analyse, write <out>/<name>_<backend>_<job>.json
       fake backends        → --submit runs the circuits locally through the fake backend's calibration-derived Aer
                              noise model (free; the record is labelled fake_*)
Items that share meta["layout_group"] are transpiled onto the physical qubits of the group's largest circuit, so a
series (depth sweep, ZNE folds) sits on the same qubits. build(args) receives the backend as args.hw_backend (and
args.hw_fake), so a script can read the coupling map and lay a circuit out on explicit physical qubits itself (then
hand in a QuantumCircuit of backend.num_qubits with one classical register; the transpiler keeps a trivial layout).

QPU-time rule of thumb (ibm_fez, 2026-10-04): ≈ 1.4 s per 4 000-shot circuit of ≤ 21 qubits and ≤ 1 320 CZ, 11 s for 8.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .backend import counts_reverse_keys
from .ir import Circuit

SECONDS_PER_4000_SHOT_CIRCUIT = 1.4
FAKES = {"fez": "FakeFez", "marrakesh": "FakeMarrakesh", "torino": "FakeTorino", "kingston": "FakeKingston"}


@dataclass
class Item:
    label: str
    circuit: Any                                  # qcore Circuit or qiskit QuantumCircuit (with final measurements)
    meta: dict = field(default_factory=dict)      # free-form; meta["layout_group"] groups items onto one layout
    exact: dict | None = None                     # reference numbers to compare against
    isa: Any = None
    ops: dict = field(default_factory=dict)
    n_2q: int = 0
    depth_2q: int = 0
    swaps: int | None = 0                       # 0 = perfect embedding, None = routed (SWAPs decomposed into CZ)
    physical_qubits: list[int] = field(default_factory=list)
    duration_s: float | None = None
    counts: dict | None = None
    shots: int = 0

    def public(self) -> dict:
        return {"label": self.label, "meta": self.meta, "exact": self.exact, "ops": self.ops, "n_2q": self.n_2q,
                "depth_2q": self.depth_2q, "swaps": self.swaps, "physical_qubits": self.physical_qubits,
                "duration_s": self.duration_s, "shots": self.shots, "counts": self.counts}


# ----------------------------------------------------------------------------- service / backends
def is_fake(name: str | None) -> bool:
    return bool(name) and name.startswith("fake:")


def get_service():
    from qiskit_ibm_runtime import QiskitRuntimeService
    token = os.environ.get("QISKIT_IBM_TOKEN")
    if not token:
        raise SystemExit("set QISKIT_IBM_TOKEN (IBM Cloud API key; optional QISKIT_IBM_INSTANCE=CRN), or use --backend fake:fez")
    return QiskitRuntimeService(channel="ibm_quantum_platform", token=token, instance=os.environ.get("QISKIT_IBM_INSTANCE", "auto"))


def get_backend(name: str | None, svc=None):
    if is_fake(name):
        from qiskit_ibm_runtime import fake_provider
        key = name.split(":", 1)[1]
        if key not in FAKES:
            raise SystemExit(f"unknown fake backend {name!r}; known: {sorted('fake:' + k for k in FAKES)}")
        return getattr(fake_provider, FAKES[key])()
    svc = svc or get_service()
    if not name:
        return svc.least_busy(operational=True, simulator=False)
    try:
        return svc.backend(name)
    except Exception as e:                       # offline device or a name outside this instance: say what exists
        avail = [(b.name, b.status().operational, b.status().pending_jobs) for b in svc.backends()]
        raise SystemExit(f"backend {name!r} not available ({type(e).__name__}); this instance currently lists {avail}")


def usage(svc) -> dict | None:
    try:
        return svc.usage()
    except Exception:
        return None


# ----------------------------------------------------------------------------- transpile
def to_qiskit_circuit(c):
    from qiskit import QuantumCircuit
    if isinstance(c, QuantumCircuit):
        return c
    if isinstance(c, Circuit):
        from .providers.aer import to_qiskit
        cc = c if c.measured_qubits else c.copy().measure_all()
        return to_qiskit(cc)
    raise TypeError(f"circuit must be a qcore Circuit or a qiskit QuantumCircuit, got {type(c)}")


def _pm(backend, opt_level, seed, layout=None, routing=None):
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    kw = dict(optimization_level=opt_level, backend=backend, seed_transpiler=seed)
    if layout is not None:
        kw["initial_layout"] = layout
    if routing is not None:
        kw["routing_method"] = routing
    return generate_preset_pass_manager(**kw)


def _run_pm(backend, qc, opt_level, seed, layout, allow_swaps, label):
    """Perfect embedding first (routing_method='none' raises when the layout needs SWAPs); routed fallback only if
    allowed. SWAPs cannot be counted after basis translation (they become CZ triples), so `swaps` is 0 for a perfect
    embedding and None ("routed") otherwise, with the ISA two-qubit count telling the overhead."""
    from qiskit.transpiler.exceptions import TranspilerError
    try:
        return _pm(backend, opt_level, seed, layout, "none").run(qc), 0
    except TranspilerError:
        if not allow_swaps:
            raise SystemExit(f"{label!r} has no SWAP-free embedding on {backend.name}; rerun with --allow-swaps if routing is intended")
        return _pm(backend, opt_level, seed, layout).run(qc), None


def transpile_items(items: list[Item], backend, opt_level: int = 3, seed: int = 0, allow_swaps: bool = False) -> None:
    twoq = {g for g in backend.target.operation_names
            if getattr(backend.target.operation_from_name(g), "num_qubits", 0) == 2}
    groups: dict[tuple, list[Item]] = {}
    for it in items:
        it._qc = to_qiskit_circuit(it.circuit)
        it.meta.setdefault("n_2q_logical", int(sum(1 for inst in it._qc.data if inst.operation.num_qubits == 2)))
        key = (it._qc.num_qubits, it.meta.get("layout_group"))
        groups.setdefault(key, []).append(it)
    for (nq, grp), members in groups.items():
        layout = None
        if grp is not None:
            ref = max(members, key=lambda it: it._qc.size())
            isa_ref, _ = _run_pm(backend, ref._qc, opt_level, seed, None, allow_swaps, ref.label)
            layout = list(isa_ref.layout.final_index_layout())
        for it in members:
            isa, swaps = _run_pm(backend, it._qc, opt_level, seed, layout, allow_swaps, it.label)
            ops = isa.count_ops()
            it.isa = isa
            it.ops = {k: int(v) for k, v in ops.items()}
            it.n_2q = int(sum(v for k, v in ops.items() if k in twoq))
            it.swaps = swaps
            it.depth_2q = int(isa.depth(lambda inst: inst.operation.num_qubits == 2))
            it.physical_qubits = list(isa.layout.final_index_layout()) if isa.layout is not None else list(range(isa.num_qubits))
            try:
                it.duration_s = float(isa.estimate_duration(backend.target))
            except Exception:
                it.duration_s = None


def estimate_qpu_seconds(items: list[Item], shots: int) -> float:
    return SECONDS_PER_4000_SHOT_CIRCUIT * len(items) * shots / 4000


def calibration_snapshot(backend, physical_qubits: list[int]) -> dict:
    try:
        props = backend.properties()
        qs = sorted(set(physical_qubits))
        ro = [props.readout_error(q) for q in qs]
        t1 = [props.t1(q) for q in qs]
        t2 = [props.t2(q) for q in qs]
        e2 = []
        for g in props.gates:
            if len(g.qubits) == 2 and all(q in qs for q in g.qubits):
                e = next((p.value for p in g.parameters if p.name == "gate_error"), None)
                if e is not None:
                    e2.append(e)
        return {"n_qubits": len(qs), "readout_error_median": float(np.median(ro)), "readout_error_max": float(max(ro)),
                "t1_median_us": float(np.median(t1) * 1e6), "t2_median_us": float(np.median(t2) * 1e6),
                "two_qubit_error_median": float(np.median(e2)) if e2 else None,
                "two_qubit_error_max": float(max(e2)) if e2 else None, "two_qubit_pairs": len(e2),
                "last_update": str(getattr(props, "last_update_date", ""))}
    except Exception as e:  # fake backends without properties, or older API
        return {"unavailable": repr(e)[:120]}


# ----------------------------------------------------------------------------- run / fetch / counts
def make_sampler(backend, shots: int, dd: bool = False, twirl: bool = False):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from qiskit_ibm_runtime import SamplerV2
        sampler = SamplerV2(mode=backend)
    sampler.options.default_shots = shots
    if dd:
        sampler.options.dynamical_decoupling.enable = True
        sampler.options.dynamical_decoupling.sequence_type = "XY4"
    if twirl:
        sampler.options.twirling.enable_gates = True
        sampler.options.twirling.enable_measure = True
    return sampler


def pub_counts(pub) -> dict:
    """Qubit-ordered counts (s[q] = qubit q) of the single classical register of a PUB result."""
    data = pub.data
    regs = [v for v in (data.values() if hasattr(data, "values") else vars(data).values()) if hasattr(v, "get_counts")]
    if len(regs) != 1:
        raise ValueError(f"expected exactly one classical register, found {len(regs)}")
    return counts_reverse_keys(regs[0].get_counts())


def job_quantum_seconds(job) -> float | None:
    for fn in ("usage",):
        try:
            v = getattr(job, fn)()
            if isinstance(v, (int, float)):
                return float(v)
        except Exception:
            pass
    try:
        return (job.metrics().get("usage") or {}).get("quantum_seconds")
    except Exception:
        return None


# ----------------------------------------------------------------------------- observables helpers
def z_expectations(counts: dict, n: int) -> np.ndarray:
    """⟨Z_q⟩ for every qubit from qubit-ordered counts."""
    shots = sum(counts.values())
    z = np.zeros(n)
    for s, c in counts.items():
        bits = np.frombuffer(s.encode(), dtype=np.uint8).astype(np.int64) - 48
        z += c * (1 - 2 * bits)
    return z / shots


def parity_expectation(counts: dict, qubits) -> float:
    shots = sum(counts.values())
    acc = 0
    for s, c in counts.items():
        par = sum(int(s[q]) for q in qubits) & 1
        acc += c * (1 - 2 * par)
    return acc / shots


def shot_se(value: float, shots: int) -> float:
    return math.sqrt(max(0.0, 1 - value ** 2) / shots)


# ----------------------------------------------------------------------------- record
def write_record(path: Path, payload: dict) -> Path:
    txt = json.dumps(payload, indent=1, default=str)
    for k in ("QISKIT_IBM_TOKEN", "QISKIT_IBM_INSTANCE"):
        v = os.environ.get(k)
        if v and v in txt:
            raise RuntimeError(f"refusing to write {path}: it contains the value of {k}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(txt)
    return path


# ----------------------------------------------------------------------------- CLI harness
def run_cli(name: str, build: Callable[[argparse.Namespace], list[Item]], analyse: Callable[[list[Item], argparse.Namespace], dict],
            extra: Callable[[argparse.ArgumentParser], None] | None = None, default_shots: int = 4000, description: str | None = None):
    ap = argparse.ArgumentParser(description=description or f"{name}: run on IBM Quantum hardware (qcore.hwjob)")
    ap.add_argument("--backend", default=None, help="device name, fake:fez|marrakesh|torino|kingston, or omit for least busy")
    ap.add_argument("--shots", type=int, default=default_shots)
    ap.add_argument("--opt-level", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dd", action="store_true", help="XY4 dynamical decoupling")
    ap.add_argument("--twirl", action="store_true", help="gate + measurement twirling")
    ap.add_argument("--allow-swaps", action="store_true")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--no-wait", action="store_true", help="with --submit: return after submission, analyse later with --job")
    ap.add_argument("--job", default=None, help="analyse a finished job (read-only)")
    ap.add_argument("--out", default="results/hardware")
    if extra:
        extra(ap)
    args = ap.parse_args()
    out = Path(args.out)
    fake = is_fake(args.backend)
    svc = None if fake else get_service()
    backend = get_backend(args.backend, svc)
    usage0 = usage(svc) if svc else None
    print(f"[{name}] backend {backend.name} ({backend.num_qubits} q)"
          + (f", pending {backend.status().pending_jobs}" if not fake else " (fake, local)")
          + (f", usage remaining {usage0.get('usage_remaining_seconds')} s" if usage0 else ""))

    args.hw_backend = backend                      # build() may inspect the coupling map / target
    args.hw_fake = fake
    items = build(args)
    if not items:
        raise SystemExit("build() returned no circuits")
    transpile_items(items, backend, args.opt_level, args.seed, args.allow_swaps)
    for it in items:
        print(f"  {it.label:40s} 2q {it.n_2q:5d} (logical {it.meta.get('n_2q_logical', '?')}, depth {it.depth_2q:4d}) {'perfect' if it.swaps == 0 else 'ROUTED '} "
              f"qubits {len(it.physical_qubits):3d} dur {it.duration_s if it.duration_s is None else f'{it.duration_s*1e6:.0f} µs'}")
    est = estimate_qpu_seconds(items, args.shots)
    allq = sorted({q for it in items for q in it.physical_qubits})
    cal = calibration_snapshot(backend, allq)
    print(f"[{name}] {len(items)} circuits × {args.shots} shots ≈ {est:.0f} QPU s; {len(allq)} distinct physical qubits; calibration {json.dumps(cal)[:200]}")
    record = {"name": name, "timestamp": datetime.now(timezone.utc).isoformat(), "backend": backend.name, "fake": fake,
              "shots": args.shots, "opt_level": args.opt_level, "dd": args.dd, "twirl": args.twirl,
              "args": {k: v for k, v in vars(args).items()}, "estimated_qpu_s": est, "calibration": cal,
              "usage_before": usage0, "items": [it.public() for it in items]}

    if not args.submit and not args.job:
        p = write_record(out / f"{name}_dry_run.json", record)
        print(f"[{name}] dry run written to {p}; add --submit to run")
        return record

    t0 = time.perf_counter()
    if args.job:
        job = svc.job(args.job) if svc else None
        if job is None:
            raise SystemExit("--job needs a real backend/service")
        pending = out / f"{name}_pending_{args.job}.json"
        if pending.exists():                      # the rebuilt circuits must be the ones that were submitted
            want = json.loads(pending.read_text()).get("labels")
            have = [it.label for it in items]
            if want and want != have:
                raise SystemExit(f"--job {args.job}: rebuilt circuit labels differ from the submitted ones; "
                                 f"pass the same options as at submission (submitted: {want[:4]}…, rebuilt: {have[:4]}…)")
        print(f"[{name}] job {job.job_id()} status {job.status()}")
        res = job.result()
    else:
        sampler = make_sampler(backend, args.shots, args.dd, args.twirl)
        if fake:
            # one local Aer run per circuit: a mixed batch (density-matrix-sized and statevector-sized circuits) returns
            # all-zero counts for the small ones in qiskit-aer 0.17 (found by experiment 16's rehearsal)
            res = [sampler.run([it.isa]).result()[0] for it in items]
            job = None
        else:
            job = sampler.run([it.isa for it in items])
            jid = job.job_id()
            print(f"[{name}] job {jid} submitted")
            if args.no_wait:
                record["job_id"] = jid
                record["labels"] = [it.label for it in items]
                p = write_record(out / f"{name}_pending_{jid}.json", record)
                print(f"[{name}] pending record {p}; analyse later with --job {jid}")
                return record
            res = job.result()
    wall = time.perf_counter() - t0
    for it, pub in zip(items, res):
        it.counts = pub_counts(pub)
        it.shots = sum(it.counts.values())
    metrics = analyse(items, args)
    jid = job.job_id() if job is not None else "local"
    record.update({"job_id": jid, "wall_s": wall, "quantum_seconds": job_quantum_seconds(job) if job is not None else 0.0,
                   "usage_after": usage(svc) if svc else None, "items": [it.public() for it in items], "metrics": metrics})
    p = write_record(out / f"{name}_{backend.name}_{jid}.json", record)
    print(f"[{name}] metrics {json.dumps(metrics, default=str)[:1500]}")
    print(f"[{name}] written {p}")
    return record
