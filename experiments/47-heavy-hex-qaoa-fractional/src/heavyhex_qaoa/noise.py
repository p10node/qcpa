"""Noise-model predictions for the transpiled (ISA) circuits.

* `noise_model(backend, cal)`: the Aer noise model the harness's local rehearsal would use (fake backends: built from
  the BackendProperties snapshot, gate error + thermal relaxation + asymmetric readout), with every UNCALIBRATED RZZ
  coupler of the snapshot (reported error 1) given its CZ error instead — otherwise those couplers would be fully
  depolarising. Real backends: `NoiseModel.from_backend`.
* `lightcone_zz(isa, pairs, nm)`: the EXACT noise-model value of ⟨z_a z_b⟩ for every edge, from the reverse light cone
  of Z_a Z_b in the ISA circuit simulated as a density matrix (≤ max_dm qubits; Monte-Carlo statevector trajectories
  above that), readout confusion applied analytically. Gate-local channels outside the cone act trivially on the
  observable (trace preservation), so this equals the full-circuit noise-model value at any n. The noisy cone is
  larger than the logical one: an error deposited on a shared qubit by a gate that logically commutes with the
  observable still propagates.
* `MethodSampler`: a SamplerV2 stand-in for the harness's fake-backend rehearsal: per-circuit Aer method (statevector
  up to `max_sv` active qubits, else matrix_product_state without truncation, i.e. exact), the circuit compacted to
  its active qubits in reverse Cuthill–McKee order (`compact`) — 15× faster MPS than the physical row-major order —
  and a pruned noise model (Aer re-converts the full 156-qubit model on every run, ≈ 6 s). The harness's local
  Sampler uses Aer's automatic method, which cannot hold 50 noisy qubits.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np


_NM_CACHE: dict = {}


def noise_model(backend, cal: dict | None = None):
    # the fake builds its model from the BackendProperties snapshot, identical with or without the patched target
    key = (backend.name, type(backend).__name__, tuple(map(tuple, (cal or {}).get("rzz_filled", []))))
    if key not in _NM_CACHE:
        _NM_CACHE[key] = _noise_model(backend, cal)
    return _NM_CACHE[key]


def _noise_model(backend, cal: dict | None = None):
    from qiskit_aer.noise import NoiseModel
    fake = type(backend).__module__.startswith("qiskit_ibm_runtime.fake_provider")
    if fake:
        nm = backend._get_noise_model_from_backend_v2()
        filled = []
        le = nm._local_quantum_errors
        if cal is not None and cal.get("rzz_filled") and "rzz" in le and "cz" in le:
            for (a, b) in cal["rzz_filled"]:
                for k in ((a, b), (b, a)):
                    if k in le["cz"]:
                        le["rzz"][k] = copy.deepcopy(le["cz"][k])
                        filled.append(k)
        nm._qcpa_rzz_filled = filled
        return nm
    return NoiseModel.from_backend(backend)


def prune(nm, keep, remap: dict | None = None):
    """Copy of a noise model restricted to errors acting only on `keep` (exact for circuits on those qubits; the
    snapshot's delay-relaxation pass is dropped — the ISA circuits contain no delays). Aer re-converts the whole
    156-qubit model on every run (≈ 6 s), a pruned one costs ≈ 0.2 s."""
    from qiskit_aer.noise import NoiseModel
    keep = set(int(q) for q in keep)
    rm = (lambda qs: [remap[q] for q in qs]) if remap else list
    out = NoiseModel(basis_gates=nm.basis_gates)
    for g, d in nm._local_quantum_errors.items():
        for qs, err in d.items():
            if set(qs) <= keep:
                out.add_quantum_error(err, g, rm(qs), warnings=False)
    for qs, err in nm._local_readout_errors.items():
        if set(qs) <= keep:
            out.add_readout_error(err, rm(qs), warnings=False)
    return out


def compact(qc, nm):
    """Relabel the active qubits of a wide ISA circuit to 0..k-1 in reverse Cuthill–McKee order of its two-qubit
    interaction graph (a short MPS bandwidth; physical row-major numbering puts heavy-hex neighbours up to 15 sites
    apart), with the noise model re-keyed to match. Classical registers are kept, so the counts are unchanged."""
    import networkx as nx
    from qiskit import QuantumCircuit, QuantumRegister
    act = active_qubits(qc)
    g = nx.Graph()
    g.add_nodes_from(act)
    for inst in qc.data:
        if inst.operation.num_qubits == 2:
            g.add_edge(*(qc.find_bit(q).index for q in inst.qubits))
    order = list(nx.utils.reverse_cuthill_mckee_ordering(g))
    remap = {q: i for i, q in enumerate(order)}
    out = QuantumCircuit(QuantumRegister(len(order), "q"), *qc.cregs)
    for inst in qc.data:
        if inst.operation.name == "barrier":
            continue
        out.append(inst.operation, [remap[qc.find_bit(q).index] for q in inst.qubits],
                   [qc.find_bit(c).index for c in inst.clbits])
    return out, prune(nm, act, remap), max((abs(remap[a] - remap[b]) for a, b in g.edges), default=0)


def readout_matrix(nm, q: int) -> np.ndarray:
    """R[t, m] = P(measure m | true t) for qubit q (identity if the model has no readout error there)."""
    ro = nm._local_readout_errors.get((q,)) if hasattr(nm, "_local_readout_errors") else None
    if ro is None:
        ro = getattr(nm, "_default_readout_error", None)
    if ro is None:
        return np.eye(2)
    return np.asarray(ro.probabilities, float)


def active_qubits(qc) -> list[int]:
    s = set()
    for inst in qc.data:
        if inst.operation.name in ("barrier",):
            continue
        for q in inst.qubits:
            s.add(qc.find_bit(q).index)
    return sorted(s)


def cone_circuit(isa, pa: int, pb: int):
    """Reverse light cone of Z_pa Z_pb in an ISA circuit (physical indices), as a full-width circuit without
    measurements, plus the set of cone qubits."""
    from qiskit import QuantumCircuit
    data = [inst for inst in isa.data if inst.operation.name not in ("measure", "barrier")]
    S = {pa, pb}
    keep = []
    for inst in reversed(data):
        qs = [isa.find_bit(q).index for q in inst.qubits]
        if any(q in S for q in qs):
            keep.append((inst.operation, qs))
            if len(qs) == 2:
                S.update(qs)
    qc = QuantumCircuit(isa.num_qubits)
    for op, qs in reversed(keep):
        qc.append(op, qs)
    return qc, S


def lightcone_zz(isa, pairs, nm, max_dm: int = 10, traj_shots: int = 2000, seed: int = 0, threads: int = 4) -> dict:
    """Exact (density matrix) or trajectory-estimated noise-model ⟨z_a z_b⟩ per physical pair, readout included."""
    from qiskit_aer import AerSimulator
    t0 = time.perf_counter()
    dm, tr = [], []
    meta = []
    for (pa, pb) in pairs:
        qc, S = cone_circuit(isa, pa, pb)
        qc.save_probabilities([pa, pb], label="p")
        (dm if len(S) <= max_dm else tr).append((len(meta), qc))
        meta.append(len(S))
    probs = [None] * len(pairs)
    ses = [0.0] * len(pairs)
    nm_full, nm = nm, prune(nm, sorted(set().union(*[active_qubits(qc) for _, qc in dm + tr])))
    if dm:
        sim = AerSimulator(method="density_matrix", noise_model=nm, max_parallel_threads=threads)
        res = sim.run([qc for _, qc in dm]).result()
        for k, (i, qc) in enumerate(dm):
            probs[i] = np.asarray(res.data(k)["p"], float)
    if tr:
        sim = AerSimulator(method="statevector", noise_model=nm, seed_simulator=seed, max_parallel_threads=threads)
        res = sim.run([qc for _, qc in tr], shots=traj_shots).result()
        for k, (i, qc) in enumerate(tr):
            probs[i] = np.asarray(res.data(k)["p"], float)
            ses[i] = None                              # filled below from the trajectory spread bound
    zz = np.empty(len(pairs))
    for i, (pa, pb) in enumerate(pairs):
        P = probs[i].reshape(2, 2)                     # little-endian: index = b_pa + 2 b_pb  ->  P[b_pb, b_pa]
        Ra, Rb = readout_matrix(nm_full, pa), readout_matrix(nm_full, pb)
        Pm = Rb.T @ P @ Ra                             # Pm[m_b, m_a] = Σ R_b[t_b, m_b] P[t_b, t_a] R_a[t_a, m_a]
        zz[i] = Pm[0, 0] + Pm[1, 1] - Pm[0, 1] - Pm[1, 0]
        if ses[i] is None:
            ses[i] = 1.0 / math.sqrt(traj_shots)       # conservative trajectory SE bound on ⟨zz⟩
    return {"zz": zz, "se": np.asarray(ses, float), "cone_qubits": meta, "n_density_matrix": len(dm),
            "n_trajectory": len(tr), "time_s": time.perf_counter() - t0}


class MethodSampler:
    """SamplerV2 stand-in for local rehearsals: per-circuit Aer method (statevector ≤ max_sv active qubits, else MPS),
    with the given noise model. run([pub]) → a primitive job whose result()[0] is a SamplerPubResult."""

    def __init__(self, nm, shots: int, seed: int = 0, max_sv: int = 0, threads: int = 4, log=print):
        self.nm, self.shots, self.seed, self.max_sv, self.threads, self.log = nm, shots, seed, max_sv, threads, log
        self.methods: list[str] = []

    def run(self, pubs):
        from qiskit.primitives import BackendSamplerV2
        from qiskit_aer import AerSimulator
        pubs = list(pubs)
        qc = pubs[0] if not isinstance(pubs[0], tuple) else pubs[0][0]
        k = len(active_qubits(qc))
        method = "statevector" if k <= self.max_sv else "matrix_product_state"
        self.methods.append(method)
        qc2, nm2, bw = compact(qc, self.nm)
        sim = AerSimulator(method=method, noise_model=nm2, max_parallel_threads=self.threads)
        t0 = time.perf_counter()
        job = BackendSamplerV2(backend=sim, options={"default_shots": self.shots, "seed_simulator": self.seed}).run([qc2])
        res = job.result()
        if self.log:
            self.log(f"    local Aer {method} ({k} active qubits, MPS bandwidth {bw}): {time.perf_counter() - t0:.1f} s")
        return _Done(res)


class _Done:
    def __init__(self, res):
        self._res = res

    def result(self):
        return self._res
