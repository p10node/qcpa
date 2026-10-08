"""The circuits of the hardware job, built identically by scripts/hardware_run_ibm.py and run.py.

Layout: the longest SWAP-free path of the backend graph after dropping calibration outliers (path.py); for every size n
the best-scoring contiguous window of n qubits on that path; all protocols and bases of one size on that window
(meta["layout_group"] = f"n{n}"). Circuits are written on explicit physical qubits (backend-wide registers);
qcore.hwjob pins the trivial layout for such circuits (VF2Layout at levels 2–3 would otherwise move the chain to
qubits it scores better — SWAP-free too, but no longer the calibrated window the Stim model uses), and the analysis
reads the positions back through the ISA layout (positions_physical), so the model is always built on the real qubits.
"""
from __future__ import annotations

import time
import zlib
from dataclasses import dataclass, field

import numpy as np

from .circuits import PROTOCOLS, make_plan, stim_check_stabilizers, to_qiskit
from .path import (OutlierRule, best_window, coupling_graph, edge_errors, is_path, longest_path,
                   orient_for_measurement, qubit_calibration)

DEFAULT_SIZES = [8, 16, 32, 64, 100]
LENIENT = dict(edge_abs=0.05, edge_rel=10.0, ro_abs=0.10, ro_rel=10.0, t_rel=0.10)
SECONDS_PER_SHOT_BASE = 1.4 / 4000           # qcore.hwjob rule of thumb, ibm_fez 2026-10-04


@dataclass
class JobConfig:
    sizes: list[int] = field(default_factory=lambda: list(DEFAULT_SIZES))
    protocols: tuple[str, ...] = PROTOCOLS
    reuse: str = "reset"
    ladder: str = "centre"
    parity_sizes: list[int] = field(default_factory=list)       # parity oscillations (n ≤ 10), protocols A and B
    parity_protocols: tuple[str, ...] = ("unitary", "dynamic")
    readout_cal: bool = False                                     # |0…0⟩ and |1…1⟩ on the whole path
    extra_sizes: list[int] = field(default_factory=list)          # added only if the path allows (e.g. 128 in --full)
    outlier: dict = field(default_factory=lambda: dict(LENIENT))
    no_outliers: bool = False
    pinned_path: list[int] | None = None
    max_path: int | None = None
    path_budget: int = 20_000
    path_restarts: int = 4
    dyn_cost: float = 1.25


def select_path(backend, cfg: JobConfig) -> dict:
    t0 = time.perf_counter()
    G_full = coupling_graph(backend)
    rule = OutlierRule(**cfg.outlier)
    info = {"rule": dict(cfg.outlier), "no_outliers": cfg.no_outliers}
    if cfg.no_outliers:
        drop = {"dropped_qubits": [], "dropped_edges": []}
    else:
        drop = rule.apply(backend)
    info.update({k: v for k, v in drop.items()})
    G = coupling_graph(backend, drop["dropped_qubits"], drop["dropped_edges"])
    if cfg.pinned_path:
        path = list(cfg.pinned_path)
        if not is_path(G_full, path):
            raise SystemExit("--path is not a simple path of the backend coupling map")
        res = None
    else:
        res = longest_path(G, cfg.path_budget, cfg.path_restarts)
        path = res.path
    full_len = len(path)
    if cfg.max_path and cfg.max_path < len(path):
        s = (len(path) - cfg.max_path) // 2
        path = path[s:s + cfg.max_path]
    ee = edge_errors(backend)
    on_path = [ee.get((min(a, b), max(a, b))) for a, b in zip(path[:-1], path[1:])]
    info.update({"path": path, "path_len": len(path), "path_len_found": full_len, "pinned": bool(cfg.pinned_path),
                 "search_expansions": res.expansions if res else 0, "search_exhausted": res.exhausted if res else None,
                 "search_log": res.log if res else [], "search_s": round(time.perf_counter() - t0, 3),
                 "graph_nodes": G.number_of_nodes(), "graph_edges": G.number_of_edges(),
                 "path_edge_error_max": float(max(on_path)) if on_path else None,
                 "longest_path_full_graph_note": "the full graph (no outlier drop) admits longer paths that cross "
                                                 "broken couplers; see README §3.1"})
    return info


def qtag(qubits) -> str:
    """4-hex-digit tag of a qubit list, appended to labels: a re-analysis (--job) that rebuilt the circuits on other
    qubits (calibration changed → another path) then fails the harness's label check instead of silently using the
    wrong qubits for the model and the readout mitigation (pass --path from the pending record)."""
    return f"{zlib.crc32(','.join(map(str, qubits)).encode()) & 0xffff:04x}"


def sizes_for(cfg: JobConfig, L: int) -> list[int]:
    s = sorted({min(n, L) for n in cfg.sizes if n >= 4})
    s += [n for n in cfg.extra_sizes if n <= L and n not in s]
    return sorted(s)


def _items_class():
    from qcore.hwjob import Item
    return Item


def build_items(backend, cfg: JobConfig, check_exact: bool = True) -> tuple[list, dict]:
    """All Items of the job + a build-info dict (path, windows, plans)."""
    Item = _items_class()
    nq = backend.num_qubits
    pinfo = select_path(backend, cfg)
    path = pinfo["path"]
    L = len(path)
    if L < 4:
        raise SystemExit(f"path of {L} qubits is too short")
    ee = edge_errors(backend)
    qcal = qubit_calibration(backend)
    ro, t2 = qcal["readout"], qcal["t2"]
    sizes = sizes_for(cfg, L)

    def window(n):
        s, w = best_window(path, n, ee, ro, t2)
        meas = [o.qubits[0] for kind, ops in make_plan(n, "dynamic", reuse=cfg.reuse).layers if kind == "meas" for o in ops]
        w, flipped = orient_for_measurement(w, meas, ro)
        return s, w, flipped

    windows = {n: window(n) for n in sizes}
    items, plans = [], {}
    for n in sizes:
        start, win, _ = windows[n]
        for proto in cfg.protocols:
            plan = make_plan(n, proto, reuse=cfg.reuse, ladder=cfg.ladder)
            plans[f"{proto}_n{n}"] = plan.summary()
            if check_exact:
                for _ in range(3):
                    assert stim_check_stabilizers(plan)["ok"], f"{proto} n={n}: Stim exact check failed"
            cf = 1.0 if proto == "unitary" else cfg.dyn_cost
            for basis in ("Z", "X"):
                qc = to_qiskit(plan, win, nq, basis, name=f"{proto}_n{n}_{basis}")
                items.append(Item(f"{proto}_n{n:03d}_{basis}@{qtag(win)}", qc,
                                  meta={"final_register": "fin", "layout_group": f"n{n}", "kind": "ghz", "n": n,
                                        "protocol": proto, "basis": basis, "reuse": cfg.reuse, "ladder": cfg.ladder,
                                        "window": win, "window_start": start, "n_mid": plan.n_mid,
                                        "plan": plan.summary(), "cost_factor": cf},
                                  exact={"zz_each": 1.0, "x_all": 1.0, "p_z": 1.0, "F": 1.0, "F_TG": 1.0, "F_pop": 1.0}))
    for n0 in cfg.parity_sizes:
        n = min(n0, L)
        if n > 10:
            raise SystemExit("parity oscillations need n + 1 circuits per protocol; keep n ≤ 10")
        if n not in windows:
            windows[n] = window(n)
        start, win, _ = windows[n]
        phis = [j * np.pi / (n + 1) for j in range(n + 1)]
        for proto in cfg.parity_protocols:
            if proto == "deferred":
                raise SystemExit("the deferred frame cannot be applied to non-Pauli bases (X M(φ) X = M(−φ))")
            plan = make_plan(n, proto, reuse=cfg.reuse, ladder=cfg.ladder)
            cf = 1.0 if proto == "unitary" else cfg.dyn_cost
            for j, phi in enumerate(phis):
                qc = to_qiskit(plan, win, nq, phi, name=f"{proto}_n{n}_phi{j}")
                items.append(Item(f"{proto}_n{n:03d}_phi{j:02d}@{qtag(win)}", qc,
                                  meta={"final_register": "fin", "layout_group": f"n{n}", "kind": "parity", "n": n,
                                        "protocol": proto, "phi": phi, "j": j, "reuse": cfg.reuse,
                                        "ladder": cfg.ladder, "window": win, "window_start": start,
                                        "n_mid": plan.n_mid, "cost_factor": cf},
                                  exact={"parity": float(np.cos(n * phi))}))
    if cfg.readout_cal:
        from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
        for b in (0, 1):
            qc = QuantumCircuit(QuantumRegister(nq, "q"), ClassicalRegister(L, "fin"), name=f"readout{b}")
            if b:
                for q in path:
                    qc.x(q)
            qc.barrier(path)
            for i, q in enumerate(path):
                qc.measure(q, i)
            items.append(Item(f"readout_prep{b}_L{L:03d}@{qtag(path)}", qc,
                              meta={"final_register": "fin", "layout_group": "readout", "kind": "readout_cal",
                                    "prep": b, "n": L, "window": path, "cost_factor": 1.0},
                              exact={"p1_each": float(b)}))
    info = {**pinfo, "sizes": sizes, "window_rule": "min Σ e_cz + Σ e_readout + Σ 1.5 µs / T2 over contiguous windows; "
                                                    "oriented so the mid-circuit-measured qubits have the lower Σ e_readout",
            "windows": {str(n): {"start": s, "qubits": w, "reversed": f} for n, (s, w, f) in windows.items()},
            "plans": plans, "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(cfg).items()}}
    return items, info


def positions_physical(it) -> list[int]:
    """Physical qubit of each line position after transpilation. The circuits are backend-wide with the window's
    physical qubits as virtual indices; qcore.hwjob pins the trivial layout for such circuits (and reports only the
    touched qubits in item.physical_qubits), so this is the window itself — read through the ISA layout to be safe."""
    win = [int(v) for v in it.meta["window"]]
    isa = getattr(it, "isa", None)
    if isa is not None and getattr(isa, "layout", None) is not None:
        lay = isa.layout.final_index_layout()
        return [int(lay[v]) for v in win]
    return win


def counts_of(it) -> dict:
    """Joint counts (mid then fin) for dynamic circuits, the final register's counts otherwise."""
    return it.joint if it.joint else it.counts


# ----------------------------------------------------------------------------- local rehearsal sampler
class LocalMPSSampler:
    """Drop-in for qcore.hwjob.make_sampler on fake backends: Aer `matrix_product_state` with the fake backend's
    noise model (GHZ has bond dimension ≤ 2, so 100+ qubits are cheap), and — unless schedule=False — the ISA circuit
    scheduled ALAP with explicit delays (qiskit-ibm-runtime's dynamic-circuit scheduler), so that Aer's
    RelaxationNoisePass applies T1/T2 relaxation to idle qubits, including during mid-circuit measurement and reset.
    The automatic method fails above ~30 qubits with noise ("requires more memory than max_memory_mb"), and the
    unscheduled ISA circuit has no idle noise at all. Feed-forward latency is NOT modelled (the scheduler gives
    if_else no latency), so B ≈ C here by construction."""

    def __init__(self, backend, shots: int, seed: int = 0, schedule: bool = True, method: str = "matrix_product_state",
                 threads: int = 4):
        from qiskit.transpiler import PassManager
        from qiskit_aer import AerSimulator
        from qiskit_aer.primitives import SamplerV2 as AerSamplerV2
        self.backend = backend
        self.shots = shots
        self.seed = seed
        self.threads = threads                      # shot-parallel; kept small so a shared machine is not swamped
        self.k = 0
        self.nm = AerSimulator.from_backend(backend).options.noise_model
        self.method = method
        self._Sampler = AerSamplerV2
        self.pm = None
        if schedule:
            from qiskit_ibm_runtime.transpiler.passes.scheduling import ALAPScheduleAnalysis, PadDelay
            self.pm = PassManager([ALAPScheduleAnalysis(target=backend.target), PadDelay(target=backend.target)])

    def run(self, pubs):
        circs = [strip_idle_delays(self.pm.run(p)) if self.pm is not None else p for p in pubs]
        self.k += 1
        out = []
        for c in circs:
            t0 = time.perf_counter()
            how = "chain-ordered"
            try:
                cc = compact_chain_circuit(c, self.nm, self.pm is not None)
            except Exception as e:                       # never lose a rehearsal to the re-labelling
                cc, how = (c, self.nm), f"backend-wide ({type(e).__name__})"
            circ, nm = cc
            s = self._Sampler(default_shots=self.shots,
                              options={"backend_options": {"method": self.method, "noise_model": nm,
                                                           "seed_simulator": int(self.seed * 100_003 + self.k),
                                                           "max_parallel_threads": self.threads}})
            out.append(s.run([circ], shots=self.shots).result()[0])
            print(f"  [local MPS] {c.name}: {circ.num_qubits} qubits ({how}), {self.shots} shots, "
                  f"{time.perf_counter() - t0:.1f} s", flush=True)
        return _Done(out)


def _chain_order(qc) -> list[int]:
    """Active qubits of a backend-wide circuit ordered along its two-qubit interaction graph (a path for every circuit
    of this experiment); isolated qubits (readout calibration) follow in index order."""
    import networkx as nx
    from qcore.hwjob import active_qubits
    act = active_qubits(qc)
    G = nx.Graph()
    G.add_nodes_from(act)

    def walk(circ, qmap):
        for inst in circ.data:
            qs = [qmap[circ.find_bit(q).index] for q in inst.qubits]
            for b in getattr(inst.operation, "blocks", ()) or ():
                walk(b, qs)
            if len(qs) == 2 and not getattr(inst.operation, "blocks", None) and inst.operation.name != "barrier":
                G.add_edge(*qs)
    walk(qc, list(range(qc.num_qubits)))
    if any(d > 2 for _, d in G.degree()) or any(len(c) != G.subgraph(c).number_of_edges() + 1
                                              for c in nx.connected_components(G)):
        raise ValueError("interaction graph is not a union of paths")
    order = []
    for comp in sorted(nx.connected_components(G), key=min):
        ends = sorted(v for v in comp if G.degree(v) <= 1)
        order += list(nx.dfs_preorder_nodes(G.subgraph(comp), ends[0]))
    return order


def compact_chain_circuit(qc, nm, scheduled: bool):
    """Re-label a backend-wide circuit onto qubits 0 … k−1 in chain order, with the noise model re-labelled to match
    (gate and readout errors of the same physical qubits; T1/T2 relaxation on the scheduled delays re-indexed).
    Aer's MPS keeps qubits in index order, and the physical indices of a snake-shaped heavy-hex path interleave: the
    Bell pairs of the dynamic circuit then cross every MPS cut and the bond dimension grows as 2^(n/4) (a 64-qubit
    dynamic circuit took 15 min for 300 shots); in chain order every bond stays ≤ 2–4."""
    from qiskit import QuantumCircuit, QuantumRegister
    from qiskit.circuit import Delay
    from qiskit.transpiler import PassManager
    from qiskit_aer.noise import NoiseModel
    from qiskit_aer.noise.passes import RelaxationNoisePass
    order = _chain_order(qc)
    pos = {q: i for i, q in enumerate(order)}
    new = QuantumCircuit(QuantumRegister(len(order), "q"), *qc.cregs, name=qc.name, global_phase=qc.global_phase)
    for inst in qc.data:
        qs = [qc.find_bit(q).index for q in inst.qubits]
        if any(q not in pos for q in qs):
            if inst.operation.name in ("barrier", "delay"):
                continue
            raise ValueError(f"{inst.operation.name} on an inactive qubit")
        new.append(inst.operation, [new.qubits[pos[q]] for q in qs], inst.clbits)
    nm2 = NoiseModel(basis_gates=nm.basis_gates)
    for g, d in nm._local_quantum_errors.items():
        for qargs, err in d.items():
            if all(q in pos for q in qargs):
                nm2.add_quantum_error(err, g, [pos[q] for q in qargs], warnings=False)
    for qargs, err in nm._local_readout_errors.items():
        if all(q in pos for q in qargs):
            nm2.add_readout_error(err, [pos[q] for q in qargs], warnings=False)
    if scheduled:
        rp = next(p for p in nm._custom_noise_passes if isinstance(p, RelaxationNoisePass))
        idx = np.array(order)
        relax = RelaxationNoisePass(rp._t1s[idx].tolist(), rp._t2s[idx].tolist(), dt=rp._dt, op_types=Delay,
                                    excited_state_populations=rp._p1s[idx].tolist())
        new = PassManager([relax]).run(new)
    return new, nm2


class _Done:
    """A finished local job (the harness calls .result() on what run() returns)."""

    def __init__(self, res):
        self._res = res

    def result(self):
        return self._res


def strip_idle_delays(qc):
    """Remove the delays PadDelay put on qubits the circuit never uses (they would stop Aer from truncating the
    backend-wide register and make the MPS simulate all 156 qubits)."""
    used = set()

    def walk(circ, qmap):
        for inst in circ.data:
            op = inst.operation
            qs = [qmap[circ.find_bit(q).index] for q in inst.qubits]
            for b in getattr(op, "blocks", ()) or ():
                walk(b, qs)
            if op.name not in ("delay", "barrier"):
                used.update(qs)
    walk(qc, list(range(qc.num_qubits)))
    out = qc.copy_empty_like()
    for inst in qc.data:
        if inst.operation.name == "delay" and qc.find_bit(inst.qubits[0]).index not in used:
            continue
        out.append(inst)
    return out


def install_local_sampler(seed: int = 0, schedule: bool = True) -> None:
    """Route qcore.hwjob's fake-backend --submit through LocalMPSSampler (no file of qcore is modified)."""
    import qcore.hwjob as H

    def make_sampler(backend, shots, dd=False, twirl=False, seed_=None):
        if dd or twirl:
            raise SystemExit("--dd / --twirl are not modelled by the local MPS rehearsal; drop them for fake backends")
        return LocalMPSSampler(backend, shots, seed=seed if seed_ is None else seed_, schedule=schedule)

    H.make_sampler = make_sampler
