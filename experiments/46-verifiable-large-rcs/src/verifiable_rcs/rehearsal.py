"""Local noisy rehearsal on a fake backend: a SamplerV2 stand-in that picks an exact simulation method per circuit.

qiskit-ibm-runtime's local mode runs a fake backend through `AerSimulator.from_backend` with the automatic method: it
tries a 2^44 statevector for a 44-qubit mirror and cannot use the stabilizer method on a Clifford circuit because the
fake noise model contains thermal relaxation. This sampler (installed by the hardware script in place of
`qcore.hwjob.make_sampler` ONLY on fake backends, and used directly by run.py) simulates the ISA circuit under the
calibration's Pauli digital twin:

  noise    depolarising after every sx / x (parameter 2e, i.e. average gate infidelity e) and after every cz (4e/3),
           e from `backend.target`; rz is virtual (no error); symmetric readout flips with the calibrated
           assignment error. No T1/T2 idling, crosstalk, leakage or readout asymmetry (README §6).
  split    the ISA circuit is cut into the connected components of its two-qubit interaction graph (a patch
           circuit is a product of independent patches; the noise is local, so sampling components independently
           and concatenating shot by shot is exact).
  methods  per component, all exact for this noise model:
           * Clifford (rz in multiples of π/2): Aer `stabilizer` with the noise model, shot by shot (or Stim with
             the identical Pauli channels, `stabilizer_engine="stim"`, used by run.py for the Clifford twins);
           * Clifford + T (rz in multiples of π/4, <= `max_t` odd ones): shared Pauli trajectories (below), each
             trajectory's sparse output distribution computed exactly by `layered.clifford_t_distribution` — works
             because a Pauli inserted into a mirror keeps its Clifford part a Pauli;
           * otherwise shared Pauli trajectories with Aer `matrix_product_state` when the exact-MPS bond bound of the
             (forward half of the) circuit is <= 2^`mps_log2chi`, else `statevector` up to `max_sv` qubits, else the
             circuit is SKIPPED (zero shots, reported) — the device job keeps it.
  shared trajectories  for every shot sample which noisy gate occurrences carry which Pauli, group the shots by
           error pattern, simulate each distinct pattern once noiselessly and draw its shots from that pure state;
           the error-free pattern (often half the shots) costs one simulation.
Results are qiskit SamplerPubResult objects, so `qcore.hwjob` reads them exactly like a device result.
"""
from __future__ import annotations

import math
import time

import networkx as nx
import numpy as np

SKIP = {"barrier", "delay", "id"}
_RZ_CLIFF = {0: [], 1: ["s"], 2: ["z"], 3: ["sdg"]}


class _OverBudget(Exception):
    pass


class _NotMirror(Exception):
    pass


class _Job:
    def __init__(self, res):
        self._res = res

    def result(self):
        return self._res

    def job_id(self):
        return "local"


def _bits_from_memory(mem) -> np.ndarray:
    return np.array([[ch == "1" for ch in s.replace(" ", "")[::-1]] for s in mem], dtype=bool)


class LocalPauliSampler:
    def __init__(self, backend, shots: int, seed: int = 0, max_sv: int = 22, mps_log2chi: int = 10, max_t: int = 12,
                 mps_truncation: float = 1e-10, verbose: bool = True, threads: int = 4, budget_s: float = 120.0,
                 stabilizer_engine: str = "aer"):
        from .device import read_calibration
        self.backend = backend
        self.cal = read_calibration(backend)
        self.shots = shots
        self.seed = seed
        self.max_sv = max_sv
        self.mps_log2chi = mps_log2chi
        self.max_t = max_t
        self.trunc = mps_truncation
        self.verbose = verbose
        self.threads = threads
        self.budget_s = budget_s                       # per circuit: skip if the trajectory estimate exceeds it
        self.engine = stabilizer_engine                # "aer" (Aer stabilizer method) or "stim" (same noise model)
        self.log: list[dict] = []
        self._k = 0

    def run(self, pubs, shots: int | None = None):
        return _Job([self.run_circuit(p[0] if isinstance(p, tuple) else p, shots or self.shots) for p in pubs])

    # ------------------------------------------------------------------ circuit -> components
    @staticmethod
    def _ops(isa):
        ops, meas = [], {}
        for inst in isa.data:
            name = inst.operation.name
            if name in SKIP:
                continue
            qs = tuple(isa.find_bit(q).index for q in inst.qubits)
            cs = tuple(isa.find_bit(c).index for c in inst.clbits)
            if name == "measure":
                meas[qs[0]] = cs[0]
            ops.append((name, qs, tuple(float(p) for p in inst.operation.params), cs))
        return ops, meas

    @staticmethod
    def _rz_kind(ops) -> tuple[bool, bool, int]:
        """(all Clifford, all Clifford+T, number of odd-π/4 rz)."""
        cliff, nt = True, 0
        for name, _, params, _ in ops:
            if name in ("sx", "x", "cz", "measure", "y", "z", "s", "sdg", "h"):
                continue
            if name != "rz":
                return False, False, 0
            m = params[0] / (math.pi / 4)
            if abs(m - round(m)) > 1e-9:
                return False, False, 0
            if int(round(m)) % 2:
                cliff = False
                nt += 1
        return cliff, True, nt

    def components(self, isa) -> list[dict]:
        ops, meas = self._ops(isa)
        G = nx.Graph()
        for name, qs, _, _ in ops:
            G.add_nodes_from(qs)
            if len(qs) == 2:
                G.add_edge(*qs)
        G.add_nodes_from(meas)
        out = []
        for comp in sorted(nx.connected_components(G), key=min):
            cops = [o for o in ops if o[1][0] in comp]
            cliff, ct, nt = self._rz_kind(cops)
            out.append({"qubits": set(comp), "ops": cops, "clifford": cliff, "clifford_t": ct and nt <= self.max_t,
                        "n_t": nt, "n": len(comp), "measured": {q: meas[q] for q in comp if q in meas}})
        return out

    def _compact(self, comp: dict):
        from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
        from .device import bfs_order
        H = nx.Graph()
        H.add_nodes_from(comp["qubits"])
        for _, qs, _, _ in comp["ops"]:
            if len(qs) == 2:
                H.add_edge(*qs)
        order = bfs_order(H, comp["qubits"])
        pos = {p: i for i, p in enumerate(order)}
        cl = sorted(comp["measured"].values())
        cpos = {c: i for i, c in enumerate(cl)}
        qc = QuantumCircuit(QuantumRegister(len(order), "q"), ClassicalRegister(max(1, len(cl)), "c"))
        for name, qs, params, cs in comp["ops"]:
            qq = [pos[q] for q in qs]
            if name == "measure":
                qc.measure(qq[0], cpos[cs[0]])
            elif name == "rz" and comp["clifford"]:
                for g in _RZ_CLIFF[int(round(params[0] / (math.pi / 2))) % 4]:
                    getattr(qc, g)(qq[0])
            else:
                getattr(qc, name)(*params, *qq)
        return qc, order, cl

    @staticmethod
    def log2chi_bound(qc, mirror_hint: bool) -> int:
        """Exact-MPS bond bound (log2) in the compact order: max over cuts of min(#CZ straddling, min(b, m-b)); for a
        mirror only the forward half counts (the second half disentangles)."""
        m = qc.num_qubits
        cz = [(qc.find_bit(i.qubits[0]).index, qc.find_bit(i.qubits[1]).index) for i in qc.data if i.operation.name == "cz"]
        if mirror_hint:
            cz = cz[: len(cz) // 2]
        best = 0
        for b in range(1, m):
            cross = sum(1 for a, c in cz if min(a, c) < b <= max(a, c))
            best = max(best, min(cross, min(b, m - b)))
        return best

    # ------------------------------------------------------------------ noise
    def _noise_model(self, order):
        from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
        cal = self.cal
        nm = NoiseModel(basis_gates=["sx", "x", "cz", "rz", "s", "sdg", "z", "id"])
        pos = {p: i for i, p in enumerate(order)}
        for i, p in enumerate(order):
            esx = cal["sx"].get(p, 0.0)
            ex = cal["x"].get(p, esx)
            if esx > 0:
                nm.add_quantum_error(depolarizing_error(min(2 * esx, 1.0), 1), "sx", [i])
            if ex > 0:
                nm.add_quantum_error(depolarizing_error(min(2 * ex, 1.0), 1), "x", [i])
            ro = cal["readout"].get(p, 0.0)
            if ro > 0:
                nm.add_readout_error(ReadoutError([[1 - ro, ro], [ro, 1 - ro]]), [i])
        for (a, b), e in cal["cz"].items():
            if a in pos and b in pos and e > 0:
                err = depolarizing_error(min(4 * e / 3, 1.0), 2)
                nm.add_quantum_error(err, "cz", [pos[a], pos[b]])
                nm.add_quantum_error(err, "cz", [pos[b], pos[a]])
        return nm

    def _patterns(self, qc, order, shots, rng):
        cal = self.cal
        noisy = []                                            # (instruction index, compact qubits, λ, k)
        for i, inst in enumerate(qc.data):
            name = inst.operation.name
            qs = [qc.find_bit(q).index for q in inst.qubits]
            if name in ("sx", "x"):
                e = cal[name].get(order[qs[0]], cal["sx"].get(order[qs[0]], 0.0))
                if e > 0:
                    noisy.append((i, qs, min(2 * e, 1.0), 1))
            elif name == "cz":
                a, b = sorted((order[qs[0]], order[qs[1]]))
                e = cal["cz"].get((a, b), 0.0)
                if e > 0:
                    noisy.append((i, qs, min(4 * e / 3, 1.0), 2))
        lam = np.array([x[2] for x in noisy])
        kk = np.array([x[3] for x in noisy])
        hit = rng.random((shots, len(noisy))) < lam[None, :]
        pidx = np.where(hit, rng.integers(0, 4 ** kk[None, :], size=(shots, len(noisy))), 0)
        groups: dict[bytes, list[int]] = {}
        for s in range(shots):
            nz = np.flatnonzero(pidx[s])
            key = np.stack([nz, pidx[s, nz]]).astype(np.int32).tobytes() if len(nz) else b""
            groups.setdefault(key, []).append(s)
        return noisy, groups

    @staticmethod
    def _insertions(noisy, key) -> list[tuple[int, int, str]]:
        """[(instruction index, compact qubit, 'x'|'y'|'z')] for an error pattern key."""
        if not key:
            return []
        v = np.frombuffer(key, dtype=np.int32).reshape(2, -1)
        out = []
        for g, pv in zip(v[0], v[1]):
            i, qs, _, k = noisy[int(g)]
            paulis = [int(pv) % 4] if k == 1 else [int(pv) % 4, int(pv) // 4]
            for q, pp in zip(qs, paulis):
                if pp:
                    out.append((i, q, "xyz"[pp - 1]))
        return out

    def _readout(self, arr, qc, order, rng):
        meas_phys = {}
        for inst in qc.data:
            if inst.operation.name == "measure":
                meas_phys[qc.find_bit(inst.clbits[0]).index] = order[qc.find_bit(inst.qubits[0]).index]
        for j in range(arr.shape[1]):
            ro = self.cal["readout"].get(meas_phys.get(j, -1), 0.0)
            if ro > 0:
                arr[:, j] ^= rng.random(arr.shape[0]) < ro
        return arr

    # ------------------------------------------------------------------ methods
    def _run_stim(self, qc, order, shots):
        """Same Pauli twin in Stim (much faster than Aer's shot-by-shot stabilizer at 100+ qubits): DEPOLARIZE1(1.5 e)
        after sx / x, DEPOLARIZE2(1.25 e) after cz (the non-identity parts of depolarising λ = 2e / 4e/3), X_ERROR(e_ro)
        before each measurement."""
        import stim
        cal = self.cal
        c = stim.Circuit()
        names = {"sx": "SQRT_X", "x": "X", "y": "Y", "z": "Z", "s": "S", "sdg": "S_DAG", "h": "H", "cz": "CZ"}
        mq = []
        for inst in qc.data:
            name = inst.operation.name
            qs = [qc.find_bit(q).index for q in inst.qubits]
            if name == "measure":
                mq.append((qc.find_bit(inst.clbits[0]).index, qs[0]))
                continue
            if name in SKIP:
                continue
            c.append(names[name], qs)
            if name in ("sx", "x"):
                e = cal[name].get(order[qs[0]], cal["sx"].get(order[qs[0]], 0.0))
                if e > 0:
                    c.append("DEPOLARIZE1", qs, min(1.5 * e, 0.75))
            elif name == "cz":
                e = cal["cz"].get(tuple(sorted((order[qs[0]], order[qs[1]]))), 0.0)
                if e > 0:
                    c.append("DEPOLARIZE2", qs, min(1.25 * e, 15 / 16))
        mq.sort()
        for _, q in mq:
            ro = cal["readout"].get(order[q], 0.0)
            if ro > 0:
                c.append("X_ERROR", [q], ro)
            c.append("M", [q])
        return c.compile_sampler(seed=self.seed + 7919 * self._k).sample(shots).astype(bool), None

    def _run_stabilizer(self, qc, order, shots):
        if self.engine == "stim":
            return self._run_stim(qc, order, shots)
        from qiskit_aer import AerSimulator
        sim = AerSimulator(method="stabilizer", noise_model=self._noise_model(order),
                           seed_simulator=self.seed + 7919 * self._k, max_parallel_threads=self.threads)
        return _bits_from_memory(sim.run(qc, shots=shots, memory=True).result().get_memory(0)), None

    def _run_aer_traj(self, qc, order, cl, shots, method, rng):
        from qiskit.circuit import CircuitInstruction
        from qiskit.circuit.library import XGate, YGate, ZGate
        from qiskit_aer import AerSimulator
        G = {"x": XGate(), "y": YGate(), "z": ZGate()}
        noisy, groups = self._patterns(qc, order, shots, rng)
        kw = ({"matrix_product_state_truncation_threshold": self.trunc} if method == "matrix_product_state"
              else {"precision": "single"})              # one shot per pure state: single precision is plenty
        sim = AerSimulator(method=method, seed_simulator=int(rng.integers(2 ** 31)), max_parallel_threads=self.threads, **kw)
        arr = np.zeros((shots, len(cl)), dtype=bool)
        t0 = time.perf_counter()                               # probe: one noiseless run -> cost estimate
        sim.run(qc, shots=1).result()
        t_one = time.perf_counter() - t0
        est = t_one * len(groups)
        if est > self.budget_s:
            raise _OverBudget(f"{len(groups)} trajectories x {t_one:.2f} s ≈ {est:.0f} s > budget {self.budget_s:.0f} s")
        single, multi = [], []
        for key, sh in groups.items():
            c2 = qc.copy()
            for i, q, p in sorted(self._insertions(noisy, key), key=lambda t: -t[0]):
                c2.data.insert(i + 1, CircuitInstruction(G[p], (c2.qubits[q],), ()))
            (single if len(sh) == 1 else multi).append((c2, sh))
        for c2, sh in multi:
            arr[sh] = _bits_from_memory(sim.run(c2, shots=len(sh), memory=True).result().get_memory(0))
        CH = 16
        for st in range(0, len(single), CH):
            chunk = single[st:st + CH]
            res = sim.run([c2 for c2, _ in chunk], shots=1, memory=True).result()
            for j, (_, sh) in enumerate(chunk):
                arr[sh[0]] = _bits_from_memory(res.get_memory(j))[0]
        return self._readout(arr, qc, order, rng), len(groups)

    def _run_clifford_t(self, qc, order, cl, shots, rng):
        from .layered import clifford_t_distribution
        base, measured = [], {}
        for i, inst in enumerate(qc.data):
            name = inst.operation.name
            qs = [qc.find_bit(q).index for q in inst.qubits]
            if name == "measure":
                measured[qc.find_bit(inst.clbits[0]).index] = qs[0]
                base.append([])
            elif name == "rz":
                m = int(round(inst.operation.params[0] / (math.pi / 4))) % 8
                base.append([("s", qs[0])] * (m // 2) + ([("t", qs[0])] if m % 2 else []))
            elif name == "cz":
                base.append([("cz", qs[0], qs[1])])
            else:
                base.append([(name, qs[0])])
        noisy, groups = self._patterns(qc, order, shots, rng)
        m = qc.num_qubits
        arr = np.zeros((shots, len(cl)), dtype=bool)
        qlist = list(range(m))
        t0 = time.perf_counter()
        try:                      # the transpiler may re-synthesise a merged Clifford+T run so that dropping its odd
            clifford_t_distribution([o for seq in base for o in seq], qlist)   # rz no longer leaves the mirror's Pauli
        except ValueError as e:
            raise _NotMirror(str(e))
        est = (time.perf_counter() - t0) * len(groups)
        if est > self.budget_s:
            raise _OverBudget(f"{len(groups)} Clifford+T trajectories ≈ {est:.0f} s > budget {self.budget_s:.0f} s")
        for key, sh in groups.items():
            ins: dict[int, list] = {}
            for i, q, p in self._insertions(noisy, key):
                ins.setdefault(i, []).append((p, q))
            ops = []
            for i, seq in enumerate(base):
                ops += seq
                ops += ins.get(i, [])
            dist = clifford_t_distribution(ops, qlist)
            keys = list(dist)
            pv = np.array([dist[k] for k in keys])
            draw = rng.choice(len(keys), size=len(sh), p=pv / pv.sum())
            for s, d in zip(sh, draw):
                bstr = keys[d]
                arr[s] = [bstr[measured[j]] == "1" for j in range(len(cl))]
        return self._readout(arr, qc, order, rng), len(groups)

    # ------------------------------------------------------------------ entry
    def run_circuit(self, isa, shots: int):
        from qiskit.primitives import BitArray, DataBin, SamplerPubResult
        t0 = time.perf_counter()
        n_cl = isa.num_clbits
        mirror = bool((isa.metadata or {}).get("exp46_mirror", False))
        rng = np.random.default_rng([self.seed, 46, self._k])
        bits = np.zeros((shots, n_cl), dtype=bool)
        info, skipped = [], None
        for c in self.components(isa):
            if not c["measured"]:
                continue
            qc, order, cl = self._compact(c)
            t1 = time.perf_counter()
            ntraj = None
            if c["clifford"]:
                method = "stabilizer"
                arr, _ = self._run_stabilizer(qc, order, shots)
            done = False
            if c["clifford"]:
                pass
            elif c["clifford_t"]:
                method = "clifford_t"
                try:
                    arr, ntraj = self._run_clifford_t(qc, order, cl, shots, rng)
                    done = True
                except _OverBudget as e:
                    skipped = f"{c['n']}-qubit {method}: {e}"
                    break
                except _NotMirror:
                    done = False                                 # fall back to MPS / statevector below
            if c["clifford"] or done:
                pass
            else:
                lc = self.log2chi_bound(qc, mirror)
                method = "matrix_product_state" if lc <= self.mps_log2chi else ("statevector" if c["n"] <= self.max_sv else None)
                if method is None:
                    skipped = f"{c['n']}-qubit non-Clifford component, exact-MPS bound 2^{lc} > 2^{self.mps_log2chi}"
                    break
                try:
                    arr, ntraj = self._run_aer_traj(qc, order, cl, shots, method, rng)
                except _OverBudget as e:
                    skipped = f"{c['n']}-qubit {method} trajectories: {e}"
                    break
            self._k += 1
            for j, cg in enumerate(cl):
                bits[:, cg] = arr[:, j]
            info.append({"n": c["n"], "method": method, "s": round(time.perf_counter() - t1, 2), "trajectories": ntraj})
        if skipped:
            bits = np.zeros((0, n_cl), dtype=bool)
        name = isa.cregs[0].name if isa.cregs else "c"
        rec = {"components": info, "wall_s": round(time.perf_counter() - t0, 2), "shots": int(bits.shape[0]),
               "skipped": skipped}
        self.log.append(rec)
        if self.verbose:
            if skipped:
                summ = "SKIPPED: " + skipped
            else:
                meth = {}
                for i in info:
                    meth.setdefault(i["method"], []).append(i["n"])
                summ = "; ".join(f"{k} {v if len(v) <= 4 else str(v[:4])[:-1] + ', …]'}" for k, v in meth.items())
            print(f"    rehearsal {getattr(isa, 'name', '')[:26]:26s} {rec['wall_s']:7.1f} s  {summ}", flush=True)
        return SamplerPubResult(DataBin(**{name: BitArray.from_bool_array(bits, order="little")}),
                                metadata={"shots": int(bits.shape[0]), "rehearsal": rec})


def make_sampler_factory(shots_override: int | None = None, **kw):
    """Replacement for qcore.hwjob.make_sampler on fake backends (dd/twirl are not modelled and are refused)."""
    def factory(backend, shots, dd=False, twirl=False, seed=None, *_, **__):
        if dd or twirl:
            raise SystemExit("the local Pauli rehearsal does not model --dd / --twirl; drop the flag for a fake backend")
        k = dict(kw)
        if seed is not None:
            k["seed"] = int(seed)
        return LocalPauliSampler(backend, shots_override or shots, **k)
    return factory
