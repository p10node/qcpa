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
      --fractional (RZZ(θ)/RX(θ) single-pulse gates; fake backends get rzz/rx patched into their target)
      --resilience {0,1,2}  --zne-factors 1 3 5  --pea   (Estimator path only, see below)
      --submit [--no-wait]  --job ID  --allow-swaps  --out DIR  --seed N

Dynamic circuits (mid-circuit measurement, reset, `if_test` feed-forward) are handed in as qiskit QuantumCircuits with
any number of classical registers; set meta["final_register"] to name the register that becomes `item.counts`, every
register's qubit-ordered counts land in `item.registers`, and `item.joint` holds the joint counts over all registers in
declaration order (s = register-1 bits + register-2 bits + …, each qubit-ordered), which is what a multi-round decoder
needs. meta["cost_factor"] (default 1) scales the QPU-second estimate for long circuits. IBM QPU limits (docs
"Execute dynamic circuits", learned the hard way by experiment 41, error 1524 on 2026-10-08): only `if_test` (no
for/while/switch), NESTED conditionals are not allowed, no reset or measurement inside a conditional block, the
if_test operand is ≤ 32 bits (a single bit of a wider register is fine), ≈ 300–2 400 broadcasts per job; the
Estimator does not take dynamic circuits. Fake backends accept all of it, so a fake rehearsal proves nothing here.

Estimator path: give every Item `observables=[...]` (Pauli strings in qcore order, s[q] = Pauli on qubit q); the job
then runs EstimatorV2 instead of SamplerV2, with --resilience (default 1 = TREX readout mitigation), --zne-factors
(ZNE by gate folding), --pea (probabilistic error amplification as the ZNE amplifier), --learn-layers N (layer-noise
learning budget for PEA) and --twirl. Results land in item.evs / item.stds (+ item.extra: per-noise-factor values when
ZNE ran). CAUTION (experiment 48): qiskit-ibm-runtime's local mode runs a plain BackendEstimatorV2 on fake backends and
only warns about resilience / ZNE / PEA / twirling options — a fake "mitigated" rehearsal is a raw run; only shots and
the seed are honoured locally. The QPU-second rule of thumb also ignores twirling randomisations and PEA's noise-learning
phase (≈ minutes per distinct layer set); treat Estimator estimates as lower bounds.
Modes: dry run (default)  → transpile every circuit, refuse SWAPs unless --allow-swaps, estimate QPU seconds,
                              write <out>/<name>_dry_run.json
       --submit            → one job; waits and analyses unless --no-wait (then writes <out>/<name>_pending_<job>.json)
       --job ID            → fetch a finished job (read-only), analyse, write <out>/<name>_<backend>_<job>.json;
                             the pending record is handed to build() as args.hw_pending and its per-circuit
                             physical_qubits pin the layout of logical circuits (device-width circuits laid out by
                             the script must reuse args.hw_pending themselves); a mismatch is printed and recorded
       fake backends        → --submit runs the circuits locally through the fake backend's calibration-derived Aer
                              noise model (free; the record is labelled fake_*)
Items that share meta["layout_group"] are transpiled onto the physical qubits of the group's largest circuit, so a
series (depth sweep, ZNE folds) sits on the same qubits. build(args) receives the backend as args.hw_backend (and
args.hw_fake), so a script can read the coupling map and lay a circuit out on explicit physical qubits itself (then
hand in a QuantumCircuit of backend.num_qubits; the harness pins the trivial layout at every optimisation level and
reports only the qubits the circuit touches as physical_qubits / in the calibration snapshot). Fake rehearsals are
seeded with --seed. The local Aer noise model of a fake backend covers all 156 qubits (≈ 20 s per circuit); prune it
in your script if a rehearsal is slow.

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
    observables: list[str] | None = None        # Estimator path: Pauli strings, qubit-ordered (s[q] = Pauli on qubit q)
    registers: dict | None = None               # dynamic circuits: {register name: qubit-ordered counts}
    joint: dict | None = None                   # dynamic circuits: joint counts over all registers (declaration order)
    evs: list | None = None                     # Estimator path: ⟨O⟩ per observable
    stds: list | None = None
    extra: dict | None = None                   # Estimator extras (evs per ZNE noise factor, …)

    @property
    def cost_factor(self) -> float:
        return float(self.meta.get("cost_factor", 1.0))

    def public(self) -> dict:
        d = {"label": self.label, "meta": self.meta, "exact": self.exact, "ops": self.ops, "n_2q": self.n_2q,
             "depth_2q": self.depth_2q, "swaps": self.swaps, "physical_qubits": self.physical_qubits,
             "duration_s": self.duration_s, "shots": self.shots, "counts": self.counts}
        for k in ("observables", "registers", "joint", "evs", "stds", "extra"):
            v = getattr(self, k)
            if v is not None:
                d[k] = v
        return d


# ----------------------------------------------------------------------------- service / backends
def is_fake(name: str | None) -> bool:
    return bool(name) and name.startswith("fake:")


def get_service():
    from qiskit_ibm_runtime import QiskitRuntimeService
    token = os.environ.get("QISKIT_IBM_TOKEN")
    if not token:
        raise SystemExit("set QISKIT_IBM_TOKEN (IBM Cloud API key; optional QISKIT_IBM_INSTANCE=CRN), or use --backend fake:fez")
    return QiskitRuntimeService(channel="ibm_quantum_platform", token=token, instance=os.environ.get("QISKIT_IBM_INSTANCE", "auto"))


def patch_fractional_target(backend) -> None:
    """Give a fake backend the fractional gates of a real Heron (rzz on every CZ edge, rx on every qubit) with the CZ /
    sx error and duration as stand-ins, so dry runs and local rehearsals of --fractional circuits are possible without
    a key. Real backends get the gates from the service (use_fractional_gates=True) and are left alone."""
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import RXGate, RZZGate
    from qiskit.transpiler import InstructionProperties
    t = backend.target
    if "rzz" in t.operation_names:
        return

    def props(src):
        return {k: InstructionProperties(duration=getattr(v, "duration", None), error=getattr(v, "error", None))
                for k, v in t[src].items()}
    th = Parameter("θ")
    t.add_instruction(RZZGate(th), props("cz"))
    t.add_instruction(RXGate(th), props("sx"))
    backend._qcpa_fractional_patched = True


def get_backend(name: str | None, svc=None, fractional: bool = False):
    if is_fake(name):
        from qiskit_ibm_runtime import fake_provider
        key = name.split(":", 1)[1]
        if key not in FAKES:
            raise SystemExit(f"unknown fake backend {name!r}; known: {sorted('fake:' + k for k in FAKES)}")
        be = getattr(fake_provider, FAKES[key])()
        if fractional:
            patch_fractional_target(be)
        return be
    svc = svc or get_service()
    if not name:
        return svc.least_busy(operational=True, simulator=False, use_fractional_gates=fractional)
    try:
        return svc.backend(name, use_fractional_gates=fractional)
    except Exception as e:                       # offline device or a name outside this instance: say what exists
        avail = [(b.name, b.status().operational, b.status().pending_jobs) for b in svc.backends()]
        raise SystemExit(f"backend {name!r} not available ({type(e).__name__}); this instance currently lists {avail}")


def has_fractional(backend) -> bool:
    return "rzz" in backend.target.operation_names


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


def count_ops_recursive(qc) -> dict:
    """Operation counts including the bodies of control-flow blocks (QuantumCircuit.count_ops stops at `if_else`)."""
    out: dict[str, int] = {}

    def walk(circ):
        for inst in circ.data:
            op = inst.operation
            out[op.name] = out.get(op.name, 0) + 1
            for b in getattr(op, "blocks", ()) or ():
                walk(b)
    walk(qc)
    return out


def count_2q_recursive(qc) -> int:
    n = 0

    def walk(circ):
        nonlocal n
        for inst in circ.data:
            op = inst.operation
            blocks = getattr(op, "blocks", ()) or ()
            if blocks:
                for b in blocks:
                    walk(b)
            elif op.num_qubits == 2:
                n += 1
    walk(qc)
    return n


def fold_rzz(isa):
    """Fold every rzz angle into the device range [0, π/2] (qiskit-ibm-runtime's FoldRzzAngle; the real IBM pass
    manager does this itself, a patched fake target does not)."""
    try:
        from qiskit.transpiler import PassManager
        from qiskit_ibm_runtime.transpiler.passes.basis.fold_rzz_angle import FoldRzzAngle
    except ImportError:
        return isa
    out = PassManager([FoldRzzAngle()]).run(isa)
    if out.layout is None and isa.layout is not None:      # a bare PassManager drops the TranspileLayout (exp 47)
        out._layout = isa.layout
    return out


def used_edges(qc) -> list[list[int]]:
    """Physical couplers touched by two-qubit gates (control-flow blocks included); ISA circuits index physical qubits."""
    edges: set[tuple[int, int]] = set()

    def walk(circ, qmap):
        for inst in circ.data:
            op = inst.operation
            qs = [qmap[circ.find_bit(q).index] for q in inst.qubits]
            blocks = getattr(op, "blocks", ()) or ()
            if blocks:
                for b in blocks:
                    walk(b, qs)
            elif op.num_qubits == 2 and op.name != "barrier":
                edges.add(tuple(sorted(qs)))
    walk(qc, list(range(qc.num_qubits)))
    return [list(e) for e in sorted(edges)]


def active_qubits(qc) -> list[int]:
    """Qubits touched by any instruction other than a barrier (control-flow blocks included)."""
    act: set[int] = set()

    def walk(circ, qmap):
        for inst in circ.data:
            op = inst.operation
            if op.name == "barrier":
                continue
            qs = [qmap[circ.find_bit(q).index] for q in inst.qubits]
            act.update(qs)
            for b in getattr(op, "blocks", ()) or ():
                walk(b, qs)
    walk(qc, list(range(qc.num_qubits)))
    return sorted(act)


def _run_pm(backend, qc, opt_level, seed, layout, allow_swaps, label, trivial_full_width: bool = True):
    """Perfect embedding first (routing_method='none' raises when the layout needs SWAPs); routed fallback only if
    allowed. SWAPs cannot be counted after basis translation (they become CZ triples), so `swaps` is 0 for a perfect
    embedding and None ("routed") otherwise, with the ISA two-qubit count telling the overhead. A circuit as wide as
    the device is taken as laid out on explicit physical qubits and keeps the trivial layout (VF2 at levels 2–3 would
    otherwise move it — experiment 41 found d = 13 relocated onto a 27 µs-T1 qubit); meta["trivial_layout"] = False opts out."""
    from qiskit.transpiler.exceptions import TranspilerError
    if layout is None and trivial_full_width and qc.num_qubits == backend.num_qubits:
        layout = list(range(qc.num_qubits))
    try:
        return _pm(backend, opt_level, seed, layout, "none").run(qc), 0
    except TranspilerError:
        if not allow_swaps:
            raise SystemExit(f"{label!r} has no SWAP-free embedding on {backend.name}; rerun with --allow-swaps if routing is intended")
        return _pm(backend, opt_level, seed, layout).run(qc), None


def transpile_items(items: list[Item], backend, opt_level: int = 3, seed: int = 0, allow_swaps: bool = False,
                    pinned: dict | None = None) -> None:
    """pinned: {label: physical qubits of the submission} (from the pending record on --job); a logical circuit whose
    width matches is placed on exactly those qubits, so a later fetch analyses the qubits that ran."""
    twoq = {g for g in backend.target.operation_names
            if getattr(backend.target.operation_from_name(g), "num_qubits", 0) == 2}
    groups: dict[tuple, list[Item]] = {}
    fractional = has_fractional(backend)
    pinned = pinned or {}
    for it in items:
        it._qc = to_qiskit_circuit(it.circuit)
        it.meta.setdefault("n_2q_logical", count_2q_recursive(it._qc))
        key = (it._qc.num_qubits, it.meta.get("layout_group"))
        groups.setdefault(key, []).append(it)
    for (nq, grp), members in groups.items():
        layout = None
        if grp is not None:
            ref = max(members, key=lambda it: it._qc.size())
            pin = pinned.get(ref.label)
            if pin and len(pin) == ref._qc.num_qubits < backend.num_qubits:
                layout = list(pin)
            else:
                isa_ref, _ = _run_pm(backend, ref._qc, opt_level, seed, None, allow_swaps, ref.label)
                layout = list(isa_ref.layout.final_index_layout())
        for it in members:
            lay = layout
            pin = pinned.get(it.label)
            if lay is None and pin and len(pin) == it._qc.num_qubits < backend.num_qubits:
                lay = list(pin)
            isa, swaps = _run_pm(backend, it._qc, opt_level, seed, lay, allow_swaps, it.label,
                                 trivial_full_width=bool(it.meta.get("trivial_layout", True)))
            if fractional and "rzz" in isa.count_ops():
                isa = fold_rzz(isa)
            ops = count_ops_recursive(isa)
            it.isa = isa
            it.ops = {k: int(v) for k, v in ops.items()}
            it.n_2q = int(sum(v for k, v in ops.items() if k in twoq))
            it.swaps = swaps
            it.depth_2q = int(isa.depth(lambda inst: inst.operation.num_qubits == 2 and not getattr(inst.operation, "blocks", None)))
            it.meta["edges_used"] = used_edges(isa)
            phys = list(isa.layout.final_index_layout()) if isa.layout is not None else list(range(isa.num_qubits))
            if len(phys) >= backend.num_qubits:            # full-width circuit: report the qubits it actually uses
                phys = active_qubits(isa)
            it.physical_qubits = phys
            try:
                it.duration_s = float(isa.estimate_duration(backend.target))
            except Exception:
                it.duration_s = None


def estimate_qpu_seconds(items: list[Item], shots: int, zne_factors=None) -> float:
    """Rule of thumb: 1.4 s per 4 000-shot circuit, × meta["cost_factor"] (long dynamic circuits), × the number of ZNE
    noise factors when the Estimator amplifies noise (each factor is a separate circuit execution)."""
    k = len(zne_factors) if zne_factors else 1
    return SECONDS_PER_4000_SHOT_CIRCUIT * sum(it.cost_factor for it in items) * shots / 4000 * k


def calibration_snapshot(backend, physical_qubits: list[int], edges: list | None = None, gates: set | None = None) -> dict:
    """Readout / T1 / T2 medians over `physical_qubits` and two-qubit errors over `edges` (the couplers the circuits
    actually use) or, if None, over every calibrated coupler inside the qubit set (which may include broken couplers
    no circuit touches — experiments 40 and 46 saw two_qubit_error_max = 1.0 that way)."""
    def _get(fn, q):
        try:
            v = fn(q)
            return None if v is None or not np.isfinite(v) else float(v)
        except Exception:                        # a qubit without that property (seen on ibm_fez 72, fake_kingston 146)
            return None

    try:
        props = backend.properties()
        qs = sorted(set(physical_qubits))
        ro = [v for v in (_get(props.readout_error, q) for q in qs) if v is not None]
        t1 = [v for v in (_get(props.t1, q) for q in qs) if v is not None]
        t2 = [v for v in (_get(props.t2, q) for q in qs) if v is not None]
        e2 = []
        want = {tuple(sorted(e)) for e in edges} if edges is not None else None
        names = set(gates) if gates else None        # e.g. {"cz"}: properties() also lists rzz placeholders with error 1.0 (exp 45)
        for g in props.gates:
            if len(g.qubits) == 2 and all(q in qs for q in g.qubits) and (want is None or tuple(sorted(g.qubits)) in want) \
                    and (names is None or g.gate in names):
                e = next((p.value for p in g.parameters if p.name == "gate_error"), None)
                if e is not None and np.isfinite(e):
                    e2.append(float(e))
        med = lambda v, k=1.0: float(np.median(v) * k) if v else None
        return {"n_qubits": len(qs), "readout_error_median": med(ro), "readout_error_max": float(max(ro)) if ro else None,
                "t1_median_us": med(t1, 1e6), "t2_median_us": med(t2, 1e6),
                "qubits_missing_t1_t2": len(qs) - min(len(t1), len(t2)),
                "two_qubit_error_median": med(e2), "two_qubit_error_max": float(max(e2)) if e2 else None,
                "two_qubit_pairs": len(e2), "last_update": str(getattr(props, "last_update_date", ""))}
    except Exception as e:  # fake backends without properties, or older API
        return {"unavailable": repr(e)[:120]}


# ----------------------------------------------------------------------------- run / fetch / counts
def _seed_local(prim, backend, seed) -> None:
    """Fake backends run through Aer: without an explicit seed_simulator the local Sampler/Estimator passes
    seed_simulator=None to backend.run and two rehearsals of the same circuits differ (found by experiment 41)."""
    if seed is not None and getattr(backend, "name", "").startswith("fake"):
        prim.options.simulator.seed_simulator = int(seed) + 1      # +1: local mode drops a zero seed (`if seed := …`)


def make_sampler(backend, shots: int, dd: bool = False, twirl: bool = False, seed: int | None = None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from qiskit_ibm_runtime import SamplerV2
        sampler = SamplerV2(mode=backend)
    sampler.options.default_shots = shots
    _seed_local(sampler, backend, seed)
    if dd:
        sampler.options.dynamical_decoupling.enable = True
        sampler.options.dynamical_decoupling.sequence_type = "XY4"
    if twirl:
        sampler.options.twirling.enable_gates = True
        sampler.options.twirling.enable_measure = True
    return sampler


def make_estimator(backend, shots: int, resilience: int = 1, zne_factors=None, pea: bool = False, twirl: bool = False,
                   seed: int | None = None, learn_layers: int | None = None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from qiskit_ibm_runtime import EstimatorV2
        est = EstimatorV2(mode=backend)
    est.options.default_shots = shots
    _seed_local(est, backend, seed)
    est.options.resilience_level = resilience
    if zne_factors:
        est.options.resilience.zne_mitigation = True
        est.options.resilience.zne.noise_factors = [float(f) for f in zne_factors]
        est.options.resilience.zne.extrapolator = ["exponential", "linear"]
        if pea:
            est.options.resilience.zne.amplifier = "pea"
    if learn_layers is not None:
        est.options.resilience.layer_noise_learning.max_layers_to_learn = int(learn_layers)
    if twirl:
        est.options.twirling.enable_gates = True
        est.options.twirling.enable_measure = True
    return est


def _data_items(data) -> list[tuple[str, Any]]:
    if hasattr(data, "items"):
        return list(data.items())
    if hasattr(data, "keys") and hasattr(data, "values"):
        return list(zip(data.keys(), data.values()))
    if hasattr(data, "values"):
        return [(f"reg{i}", v) for i, v in enumerate(data.values())]
    return list(vars(data).items())


def pub_registers(pub) -> dict[str, dict]:
    """{register name: qubit-ordered counts} for every classical register of a PUB result."""
    return {k: counts_reverse_keys(v.get_counts()) for k, v in _data_items(pub.data) if hasattr(v, "get_counts")}


def pub_joint_counts(pub) -> dict | None:
    """Joint counts over all classical registers in declaration order, each register qubit-ordered
    (s = reg1[0] reg1[1] … reg2[0] …). None when the data cannot be read per shot (needs BitArray.to_bool_array)."""
    cols = []
    for k, v in _data_items(pub.data):
        if hasattr(v, "to_bool_array"):
            cols.append(np.asarray(v.to_bool_array(order="little")).reshape(-1, v.num_bits).astype(np.uint8))
    if not cols:
        return None
    A = np.concatenate(cols, axis=1)
    keys, cnt = np.unique(A, axis=0, return_counts=True)
    return {"".join("1" if b else "0" for b in row): int(c) for row, c in zip(keys, cnt)}


def pub_counts(pub) -> dict:
    """Qubit-ordered counts (s[q] = qubit q) of the single classical register of a PUB result."""
    regs = pub_registers(pub)
    if len(regs) != 1:
        raise ValueError(f"expected exactly one classical register, found {len(regs)}")
    return next(iter(regs.values()))


def item_counts_from_pub(it: Item, pub) -> None:
    """Fill item.registers / item.joint / item.counts / item.shots from a Sampler PUB result."""
    regs = pub_registers(pub)
    it.registers = regs if len(regs) > 1 else None
    fin = it.meta.get("final_register")
    if fin is not None:
        if fin not in regs:
            raise KeyError(f"{it.label}: final_register {fin!r} not among {sorted(regs)}")
        it.counts = regs[fin]
    elif len(regs) == 1:
        it.counts = next(iter(regs.values()))
    else:
        raise ValueError(f"{it.label}: {len(regs)} classical registers {sorted(regs)}; set meta['final_register']")
    it.joint = pub_joint_counts(pub) if len(regs) > 1 else None
    it.shots = sum(it.counts.values())


def item_evs_from_pub(it: Item, pub) -> None:
    d = pub.data
    it.evs = [float(v) for v in np.atleast_1d(np.asarray(d.evs, dtype=float))]
    it.stds = [float(v) for v in np.atleast_1d(np.asarray(d.stds, dtype=float))]
    extra = {}
    for k, v in _data_items(d):
        if k in ("evs", "stds"):
            continue
        try:
            extra[k] = np.asarray(v, dtype=float).tolist()
        except Exception:
            pass
    it.extra = extra or None
    it.shots = int(getattr(pub.metadata, "get", lambda *a: 0)("shots", 0) or 0) if hasattr(pub, "metadata") else 0


def observables_to_qiskit(it: Item):
    """qcore-ordered Pauli strings (s[q] = Pauli on qubit q) → SparsePauliOp on the ISA circuit's physical qubits."""
    from qiskit.quantum_info import SparsePauliOp
    n = it._qc.num_qubits
    ops = []
    for s_ in it.observables:
        if len(s_) != n:
            raise ValueError(f"{it.label}: observable {s_!r} has {len(s_)} characters for a {n}-qubit circuit")
        op = SparsePauliOp(s_[::-1])
        ops.append(op.apply_layout(it.isa.layout) if it.isa.layout is not None else op)
    return ops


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
            extra: Callable[[argparse.ArgumentParser], None] | None = None, default_shots: int = 4000, description: str | None = None,
            local_sampler: Callable[[Any, int, argparse.Namespace], Any] | None = None):
    """local_sampler(backend, shots, args) -> primitive with .run(pubs).result(): used instead of the stock local
    SamplerV2/EstimatorV2 for fake-backend rehearsals (Aer's automatic method fails or crawls past ~30 noisy qubits;
    experiments 40, 43, 46, 47 each wrote an MPS / Pauli-twin sampler). build() may also set args.hw_local_sampler."""
    ap = argparse.ArgumentParser(description=description or f"{name}: run on IBM Quantum hardware (qcore.hwjob)")
    ap.add_argument("--backend", default=None, help="device name, fake:fez|marrakesh|torino|kingston, or omit for least busy")
    ap.add_argument("--shots", type=int, default=default_shots)
    ap.add_argument("--opt-level", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dd", action="store_true", help="XY4 dynamical decoupling")
    ap.add_argument("--twirl", action="store_true", help="gate + measurement twirling")
    ap.add_argument("--fractional", action="store_true", help="single-pulse RZZ(θ)/RX(θ) (Heron); fake targets are patched")
    ap.add_argument("--resilience", type=int, default=1, choices=[0, 1, 2], help="Estimator path: resilience level")
    ap.add_argument("--zne-factors", type=float, nargs="*", default=None, help="Estimator path: ZNE noise factors, e.g. 1 3 5")
    ap.add_argument("--pea", action="store_true", help="Estimator path: probabilistic error amplification as ZNE amplifier")
    ap.add_argument("--learn-layers", type=int, default=None, help="Estimator path: layer-noise-learning max_layers_to_learn (PEA)")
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
    backend = get_backend(args.backend, svc, fractional=args.fractional)
    if args.fractional and not has_fractional(backend):
        raise SystemExit(f"{backend.name} offers no fractional gates (rzz/rx)")
    if args.pea and not args.zne_factors:
        args.zne_factors = [1.0, 1.5, 2.0]
    usage0 = usage(svc) if svc else None
    print(f"[{name}] backend {backend.name} ({backend.num_qubits} q)"
          + (f", pending {backend.status().pending_jobs}" if not fake else " (fake, local)")
          + (f", usage remaining {usage0.get('usage_remaining_seconds')} s" if usage0 else ""))

    args.hw_backend = backend                      # build() may inspect the coupling map / target
    args.hw_fake = fake
    args.hw_pending = None                         # --job: the submission record, so build() can reuse its layouts
    pinned: dict[str, list[int]] = {}
    if args.job:
        pend_path = out / f"{name}_pending_{args.job}.json"
        if pend_path.exists():
            args.hw_pending = json.loads(pend_path.read_text())
            pinned = {it["label"]: it["physical_qubits"] for it in args.hw_pending.get("items", [])
                      if it.get("physical_qubits")}
        else:
            print(f"[{name}] WARNING: --job {args.job} without its pending record: layouts are re-chosen from today's "
                  f"calibration and may not be the qubits that ran (experiments 44, 45, 49 hit this on 2026-10-08)")
    items = build(args)
    if not items:
        raise SystemExit("build() returned no circuits")
    n_obs = sum(1 for it in items if it.observables)
    if n_obs not in (0, len(items)):
        raise SystemExit("either every Item carries observables (Estimator job) or none does (Sampler job)")
    mode = "estimator" if n_obs else "sampler"
    transpile_items(items, backend, args.opt_level, args.seed, args.allow_swaps, pinned=pinned)
    relayout = [it.label for it in items if it.label in pinned and sorted(it.physical_qubits) != sorted(pinned[it.label])]
    if relayout:
        print(f"[{name}] WARNING: {len(relayout)} circuit(s) sit on other physical qubits than at submission "
              f"(e.g. {relayout[0]!r}); a script that lays out device-width circuits itself must read args.hw_pending")
    for it in items:
        cf = f" ×{it.cost_factor:g}" if it.cost_factor != 1.0 else ""
        print(f"  {it.label:40s} 2q {it.n_2q:5d} (logical {it.meta.get('n_2q_logical', '?')}, depth {it.depth_2q:4d}) {'perfect' if it.swaps == 0 else 'ROUTED '} "
              f"qubits {len(it.physical_qubits):3d} dur {it.duration_s if it.duration_s is None else f'{it.duration_s*1e6:.0f} µs'}{cf}")
    est = estimate_qpu_seconds(items, args.shots, args.zne_factors if mode == "estimator" else None)
    allq = sorted({q for it in items for q in it.physical_qubits})
    alle = sorted({tuple(e) for it in items for e in it.meta.get("edges_used", [])})
    twoq_used = {k for it in items for k in it.ops if k in {g for g in backend.target.operation_names
                 if getattr(backend.target.operation_from_name(g), "num_qubits", 0) == 2}}
    cal = calibration_snapshot(backend, allq, alle or None, twoq_used or None)
    print(f"[{name}] {mode}: {len(items)} circuits × {args.shots} shots ≈ {est:.0f} QPU s; {len(allq)} distinct physical qubits; "
          f"calibration {json.dumps(cal)[:200]}")
    record = {"name": name, "timestamp": datetime.now(timezone.utc).isoformat(), "backend": backend.name, "fake": fake,
              "mode": mode, "fractional": bool(args.fractional and has_fractional(backend)),
              "shots": args.shots, "opt_level": args.opt_level, "dd": args.dd, "twirl": args.twirl,
              "resilience": args.resilience if mode == "estimator" else None,
              "zne_factors": args.zne_factors if mode == "estimator" else None, "pea": bool(args.pea),
              "args": {k: v for k, v in vars(args).items() if k != "hw_pending"}, "estimated_qpu_s": est, "calibration": cal,
              "relayout_vs_submission": relayout,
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
        if mode == "estimator":
            prim = make_estimator(backend, args.shots, args.resilience, args.zne_factors, args.pea, args.twirl, args.seed,
                                  args.learn_layers)
            pubs = [(it.isa, observables_to_qiskit(it)) for it in items]
        else:
            prim = make_sampler(backend, args.shots, args.dd, args.twirl, args.seed)
            pubs = [it.isa for it in items]
        if fake:
            hook = getattr(args, "hw_local_sampler", None) or local_sampler
            if hook is not None:
                prim = hook(backend, args.shots, args)
            # one local Aer run per circuit: a mixed batch (density-matrix-sized and statevector-sized circuits) returns
            # all-zero counts for the small ones in qiskit-aer 0.17 (found by experiment 16's rehearsal)
            res = [prim.run([pub]).result()[0] for pub in pubs]
            job = None
        else:
            job = prim.run(pubs)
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
        if mode == "estimator":
            item_evs_from_pub(it, pub)
            if not it.shots:
                it.shots = args.shots
        else:
            item_counts_from_pub(it, pub)
    metrics = analyse(items, args)
    jid = job.job_id() if job is not None else "local"
    record.update({"job_id": jid, "wall_s": wall, "quantum_seconds": job_quantum_seconds(job) if job is not None else 0.0,
                   "usage_after": usage(svc) if svc else None, "items": [it.public() for it in items], "metrics": metrics})
    p = write_record(out / f"{name}_{backend.name}_{jid}.json", record)
    print(f"[{name}] metrics {json.dumps(metrics, default=str)[:1500]}")
    print(f"[{name}] written {p}")
    return record
