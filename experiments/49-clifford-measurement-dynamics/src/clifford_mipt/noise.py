"""Circuit-level Pauli noise model from a calibration, applied to the circuit that actually runs (the ISA circuit
after transpilation), as a Stim circuit — used for the predictions, for the local fake-backend rehearsal sampler and
for the detector-error-model fit of the device data.

Noise classes (each can be switched off or scaled; the fit scales them independently):
  gate     DEPOLARIZE1(1.5·e_sx(q)) after every sx / x pulse (rz is virtual, error-free) and DEPOLARIZE2(1.25·e_cz(a,b))
           after every CZ. The factors convert the calibrated error per gate (RB average infidelity r) into Stim's
           total Pauli-error probability: r = 2p/3 (one qubit), r = 4p/5 (two qubits).
  idle     during every MID-CIRCUIT measurement layer each chain qubit that is not measured idles for
           t = t_meas + T_EXTRA (1.56 µs + 1.5 µs on fake:fez; T_EXTRA is an assumption for classical latency and
           resonator ring-down) and gets the Pauli twirl of amplitude + phase damping:
           p_x = p_y = (1 − e^{−t/T1})/4, p_z = (1 − e^{−t/T2})/2 − p_x (T2 capped at 2 T1). Idle time inside gate
           layers (chain ends without a CZ partner, ≤ 0.1 µs) is neglected. `delay` instructions, if any, get the
           same channel for their duration.
  readout  classical assignment flips of every recorded bit (mid-circuit and final): symmetric M(e_ro) in the DEM;
           the sampler applies the calibrated asymmetric flips P(1|0), P(0|1) to Stim's true outcomes instead
           (a flipped record leaves the post-measurement state alone, which is what an assignment error is).
Not modelled: leakage, measurement-induced state transitions (non-QND), crosstalk, coherent errors, readout-induced
dephasing beyond T2, drift. Those are what the device can add on top — the reason to run it.
"""
from __future__ import annotations

import math
import zlib

import numpy as np
import stim

from .device import T_EXTRA, Calibration

CLASSES = ("gate", "idle", "readout")
_SKIP = {"barrier", "id"}
_PULSES = {"sx", "sxdg", "x", "y", "h"}          # 1q gates that carry a calibrated error (h/y only in logical circuits)
_SQ = 1 / math.sqrt(2)
_M1 = {"sx": 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]), "sxdg": 0.5 * np.array([[1 - 1j, 1 + 1j], [1 + 1j, 1 - 1j]]),
       "x": np.array([[0, 1], [1, 0]], complex), "y": np.array([[0, -1j], [1j, 0]]), "z": np.diag([1, -1]).astype(complex),
       "h": _SQ * np.array([[1, 1], [1, -1]], complex), "s": np.diag([1, 1j]), "sdg": np.diag([1, -1j])}
_2Q = {"cz": "CZ", "cx": "CX"}
_CLIFF_CACHE: dict[tuple, str] = {}


def _rz(theta: float) -> np.ndarray:
    return np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])


_PAULI = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]).astype(complex)]


def _bloch(U: np.ndarray) -> np.ndarray:
    """SO(3) matrix of U: column j = Bloch vector of U σ_j U†."""
    return np.array([[0.5 * np.trace(_PAULI[i] @ U @ _PAULI[j] @ U.conj().T).real for j in range(3)] for i in range(3)])


def split_clifford(U: np.ndarray) -> tuple[np.ndarray, float]:
    """U = rz(φ)·C with C Clifford (up to phase). The transpiler's commutation passes move rz gates through CZs, so a
    single-qubit run between two CZs can be a Clifford followed by a non-Clifford Z rotation that the next run
    cancels; the residual rz(φ) commutes with CZ, with depolarising channels and with the (p_x = p_y) idle Pauli
    channel, so it is carried into the qubit's next run, and dropped in front of a Z measurement (exact)."""
    R = _bloch(U)
    nx, nz = R[:, 0], R[:, 2]
    if abs(abs(nz[2]) - 1) < 1e-6:
        phi = math.atan2(nx[1], nx[0])
    elif abs(nz[2]) < 1e-6:
        phi = math.atan2(nz[1], nz[0])
    else:
        raise ValueError(f"single-qubit run is not Clifford up to a Z rotation: {np.round(U, 4).tolist()}")
    phi = phi - (math.pi / 2) * round(phi / (math.pi / 2))          # smallest residual, |φ| ≤ π/4
    return _rz(-phi) @ U, phi


def _clifford_gates(U: np.ndarray) -> str:
    """Stim gate names (space separated, applied left to right) for a single-qubit Clifford unitary U (any phase)."""
    k = int(np.argmax(np.abs(U.ravel())))
    V = U * np.exp(-1j * np.angle(U.ravel()[k]))
    key = tuple(np.round(V.ravel(), 6))
    g = _CLIFF_CACHE.get(key)
    if g is None:
        try:
            tab = stim.Tableau.from_unitary_matrix(V, endian="little")
        except Exception as e:                                    # not a Clifford
            raise ValueError(f"single-qubit run is not Clifford: {np.round(V, 4).tolist()}") from e
        g = " ".join(inst.name for inst in tab.to_circuit("elimination") for _ in inst.targets_copy())
        _CLIFF_CACHE[key] = g
    return g


def joint_offsets(qc) -> dict[str, int]:
    off, k = {}, 0
    for r in qc.cregs:
        off[r.name] = k
        k += r.size
    return off


class StimModel:
    """A qiskit circuit (ISA or logical, Clifford) converted to Stim with the noise classes above.

    Attributes: circuit (stim.Circuit), rec_joint (Stim measurement k → joint position), rec_qubit (compact qubit of
    measurement k), qubits (physical qubit of compact index i), mid_blocks (list of measured physical-qubit sets),
    counts (per-class channel counts), base_rates (mean per-qubit Pauli-error probability per gate layer / per
    spectator per measurement layer / per readout)."""

    def __init__(self, qc, cal: Calibration | None, classes=CLASSES, scales: dict | None = None,
                 readout: str = "stim", t_extra: float = T_EXTRA, dt: float | None = None, tag: bool = False,
                 ro_const: dict | None = None):
        self.cal = cal
        sc = {c: 1.0 for c in CLASSES}
        sc.update(scales or {})
        classes = set(classes) if cal is not None else set()
        offs = joint_offsets(qc)
        data = list(qc.data)
        # active qubits (anything but barriers)
        act = sorted({qc.find_bit(q).index for inst in data if inst.operation.name not in _SKIP for q in inst.qubits})
        cmap = {p: i for i, p in enumerate(act)}
        self.qubits = act
        last_gate = max((k for k, inst in enumerate(data) if inst.operation.name not in _SKIP | {"measure", "delay"}),
                        default=-1)
        lines: list[str] = []
        rec_joint, rec_qubit = [], []
        blocks: list[list[int]] = []
        cur: list[int] = []
        cur_mid = False
        n_sx = n_cz = 0
        base = {"gate_sum": 0.0, "idle_sum": 0.0, "idle_n": 0, "ro_sum": 0.0, "ro_n": 0}
        pend_U: dict[int, np.ndarray] = {}       # per physical qubit: pending 1q run (merged unitary)
        pend_f: dict[int, float] = {}            # and its depolarising "fidelity" Π(1 − 4p/3)

        def emit(s_):
            lines.append(s_)

        ntag = [0]

        def tg(name: str) -> str:
            """Noise instruction name, with a unique tag when building DEMs for the fit: Stim then keeps errors of
            different instructions apart instead of merging equal-symptom ones (merged probabilities do not scale
            linearly with a noise scale λ; unmerged independent ones do)."""
            if not tag:
                return name
            ntag[0] += 1
            return f"{name}[n{ntag[0]}]"

        def flush_q(p, carry=True):
            U = pend_U.pop(p, None)
            f = pend_f.pop(p, 1.0)
            if U is not None:
                C, phi = split_clifford(U)
                g = _clifford_gates(C)
                for name in g.split():
                    if name != "I":
                        emit(f"{name} {cmap[p]}")
                if carry and abs(phi) > 1e-9:
                    pend_U[p] = _rz(phi)
            if f < 1.0:                              # DEPOLARIZE1 commutes with Cliffords: placing it after the run is exact
                emit(f"{tg('DEPOLARIZE1')}({min(0.75 * (1 - f), 0.75):.10g}) {cmap[p]}")

        def flush_block():
            nonlocal cur, cur_mid
            if cur and cur_mid:
                blocks.append(list(cur))
                if "idle" in classes:
                    t = max(cal.t_meas[p] for p in cur) + t_extra
                    for p in act:
                        if p not in cur:
                            flush_q(p)
                            base["idle_sum"] += cal.idle_error(p, t)
                            base["idle_n"] += 1
                            px, py, pz = (sc["idle"] * v for v in cal.idle_pauli(p, t))
                            if px + py + pz > 0:
                                emit(f"{tg('PAULI_CHANNEL_1')}({px:.10g},{py:.10g},{pz:.10g}) {cmap[p]}")
            cur, cur_mid = [], False

        for k, inst in enumerate(data):
            op = inst.operation
            name = op.name
            if name in _SKIP:
                continue
            qs = [qc.find_bit(q).index for q in inst.qubits]
            if name == "measure":
                p = qs[0]
                flush_q(p, carry=False)
                cb = inst.clbits[0]
                reg, idx = qc.find_bit(cb).registers[0]
                rec_joint.append(offs[reg.name] + idx)
                rec_qubit.append(cmap[p])
                if cal is not None:
                    base["ro_sum"] += cal.readout[p]
                    base["ro_n"] += 1
                e = 0.0
                if "readout" in classes and readout == "stim":
                    e = sc["readout"] * self._ro_prob(p, offs[reg.name] + idx, ro_const)
                emit(f"{tg('M')}({e:.10g}) {cmap[p]}" if e > 0 else f"M {cmap[p]}")
                cur.append(p)
                cur_mid = cur_mid or k < last_gate
                continue
            flush_block()
            if name == "rz" or name in _M1:
                p = qs[0]
                G = _rz(float(op.params[0])) if name == "rz" else _M1[name]
                pend_U[p] = G @ pend_U.get(p, np.eye(2, dtype=complex))
                if name in _PULSES:
                    n_sx += 1
                    if cal is not None:
                        base["gate_sum"] += 1.5 * cal.sx[p]
                    if "gate" in classes:
                        pend_f[p] = pend_f.get(p, 1.0) * (1 - 4 / 3 * min(1.5 * sc["gate"] * cal.sx[p], 0.75))
                continue
            if name == "delay":
                if "idle" in classes and dt is not None:
                    t = float(op.duration) * (dt if op.unit == "dt" else 1.0)
                    for p in qs:
                        flush_q(p)
                        px, py, pz = (sc["idle"] * v for v in cal.idle_pauli(p, t))
                        emit(f"{tg('PAULI_CHANNEL_1')}({px:.10g},{py:.10g},{pz:.10g}) {cmap[p]}")
                continue
            if name not in _2Q:
                raise ValueError(f"unsupported instruction {name!r} (Clifford circuits without control flow only)")
            for p in qs:
                flush_q(p)
            emit(f"{_2Q[name]} " + " ".join(str(cmap[p]) for p in qs))
            n_cz += 1
            if cal is not None:
                base["gate_sum"] += 2 * (12 / 15) * 1.25 * cal.edge_error(*qs)
            if "gate" in classes:
                e = 1.25 * sc["gate"] * cal.edge_error(*qs)
                if e > 0:
                    emit(f"{tg('DEPOLARIZE2')}({min(e, 15 / 16):.10g}) {cmap[qs[0]]} {cmap[qs[1]]}")
        flush_block()
        for p in list(pend_U):
            flush_q(p, carry=False)
        self.circuit = stim.Circuit("\n".join(lines))
        self.rec_joint = np.array(rec_joint, dtype=np.int64)
        self.rec_qubit = np.array(rec_qubit, dtype=np.int64)
        self.n_joint = sum(r.size for r in qc.cregs)
        assert sorted(rec_joint) == list(range(self.n_joint)), "every clbit must be written exactly once"
        self.joint_rec = np.argsort(self.rec_joint)          # joint position → Stim measurement index
        self.mid_blocks = blocks
        self.counts = {"pulses_1q": n_sx, "cz": n_cz, "mid_layers": len(blocks)}
        self.base = base                 # unscaled sums: Σ per-qubit Pauli-error prob. of gates / idles / readouts
        self.readout_mode = readout
        self.scales = sc
        self.classes = classes

    def _ro_prob(self, p: int, j: int, ro_const: dict | None) -> float:
        """Symmetric flip probability of record bit j (qubit p) for the DEM. With the calibrated asymmetry, a bit whose
        ideal value is a known constant v flips with P(1|0) or P(0|1); any other bit is a fair coin in the ideal
        circuit, so it flips with the average (P(1|0) + P(0|1))/2 (to first order also inside parities)."""
        cal = self.cal
        if not cal.ro10:
            return cal.readout[p]
        if ro_const and j in ro_const:
            return cal.ro10[p] if ro_const[j] == 0 else cal.ro01[p]
        return 0.5 * (cal.ro10[p] + cal.ro01[p])

    # ------------------------------------------------------------------ sampling
    def sample_joint(self, shots: int, seed: int) -> np.ndarray:
        """(shots, n_joint) uint8 records in joint order, with asymmetric classical readout flips if readout='asym'."""
        raw = self.circuit.compile_sampler(seed=seed).sample(shots).astype(np.uint8)
        if self.readout_mode == "asym" and self.cal is not None and "readout" in self.classes:
            rng = np.random.default_rng([seed, 4949])
            phys = np.array(self.qubits)[self.rec_qubit]
            r10 = np.array([(self.cal.ro10 or self.cal.readout)[p] for p in phys]) * self.scales["readout"]
            r01 = np.array([(self.cal.ro01 or self.cal.readout)[p] for p in phys]) * self.scales["readout"]
            U = rng.random(raw.shape)
            flip = np.where(raw == 1, U < r01[None, :], U < r10[None, :])
            raw = raw ^ flip.astype(np.uint8)
        return raw[:, self.joint_rec]

    # ------------------------------------------------------------------ detectors / DEM
    def with_detectors(self, supports: list[tuple[int, np.ndarray]]) -> stim.Circuit:
        """The noisy circuit plus one DETECTOR per (joint position j, support) = parity of j and its support."""
        c = self.circuit.copy()
        K = len(self.rec_joint)
        for j, sup in supports:
            ks = [int(self.joint_rec[j])] + [int(self.joint_rec[i]) for i in sup]
            c.append("DETECTOR", [stim.target_rec(k - K) for k in ks])
        return c

    def dem_mechanisms(self, supports) -> tuple[np.ndarray, list[list[int]]]:
        """Error mechanisms of this model restricted to the detectors: (probabilities, detector lists)."""
        c = self.with_detectors(supports)
        dem = c.detector_error_model(approximate_disjoint_errors=True, allow_gauge_detectors=False)
        ps, dets = [], []
        for inst in dem.flattened():
            if inst.type != "error":
                continue
            d = [t.val for t in inst.targets_copy() if t.is_relative_detector_id()]
            if d:
                ps.append(inst.args_copy()[0])
                dets.append(d)
        return np.array(ps, dtype=float), dets


def pub_from_joint(J: np.ndarray, qc, metadata: dict | None = None):
    """SamplerPubResult with one BitArray per classical register from joint records (shots, n_clbits) in register
    declaration order (bit i of a register = column offset + i) — what a device PUB result looks like to qcore.hwjob."""
    from qiskit.primitives import BitArray, DataBin, SamplerPubResult
    J = np.asarray(J).astype(bool)
    regs, k = {}, 0
    for r in qc.cregs:
        regs[r.name] = BitArray.from_bool_array(J[:, k:k + r.size], order="little")
        k += r.size
    return SamplerPubResult(DataBin(**regs), metadata=metadata or {})


def seed_for(label: str, seed: int) -> int:
    return (zlib.crc32(f"{seed}|{label}".encode()) & 0x7FFFFFFF)


# ----------------------------------------------------------------------------- local fake-backend sampler
class _Job:
    def __init__(self, res):
        self._res = res

    def result(self):
        return self._res

    def job_id(self):
        return "local"


class StimLocalSampler:
    """Drop-in for the harness's local SamplerV2 on fake backends: the ISA circuit → StimModel (all three noise
    classes, asymmetric readout) → Stim samples → one BitArray per classical register (a SamplerPubResult, read by
    qcore.hwjob exactly like a device result). Seeded per circuit from --seed and the circuit name."""

    def __init__(self, backend, shots: int, seed: int = 0, cal: Calibration | None = None, verbose: bool = True):
        from .device import calibration_from_backend
        self.backend = backend
        self.shots = shots
        self.seed = int(seed)
        self.cal = cal or calibration_from_backend(backend)
        self.verbose = verbose
        self.log: list[dict] = []

    def run_circuit(self, isa, shots: int | None = None):
        import time

        shots = shots or self.shots
        t0 = time.perf_counter()
        m = StimModel(isa, self.cal, readout="asym", dt=getattr(self.backend.target, "dt", None))
        J = m.sample_joint(shots, seed_for(isa.name, self.seed))
        rec = {"circuit": isa.name, "wall_s": round(time.perf_counter() - t0, 3), "stim_qubits": len(m.qubits),
               **m.counts}
        self.log.append(rec)
        if self.verbose:
            print(f"    stim rehearsal {isa.name:22s} {rec['wall_s']:6.2f} s  {len(m.qubits)} qubits, {m.counts}", flush=True)
        return pub_from_joint(J, isa, metadata={"shots": shots, "rehearsal": rec})

    def run(self, pubs):
        out = []
        for pub in pubs:
            isa = pub[0] if isinstance(pub, tuple) else pub
            out.append(self.run_circuit(isa))
        return _Job(out)


def local_sampler_factory(backend, shots, args):
    if getattr(args, "dd", False) or getattr(args, "twirl", False):
        raise SystemExit("the Stim rehearsal does not model --dd / --twirl; drop the flag on a fake backend")
    return StimLocalSampler(backend, shots, seed=getattr(args, "seed", 0))
