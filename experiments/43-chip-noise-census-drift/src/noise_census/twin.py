"""Local rehearsal of the census on a fake backend's digital twin, fast enough for 156-qubit circuits.

The twin is exactly the noise model qiskit-ibm-runtime's FakeBackendV2 runs (``_get_noise_model_from_backend_v2``:
per-gate depolarising + thermal relaxation tuned to the calibrated gate error and duration, asymmetric readout
P(1|0)/P(0|1), T1/T2 relaxation on `delay`). Plain noisy Aer cannot run most census circuits — 156 qubits, and the
21-qubit witness costs ≈ 5 s per shot — so `TwinSampler` (a drop-in for the harness's SamplerV2 on fake backends)
picks a method per circuit:

  product  no two-qubit gate (RB, readout, T1, T2*): every qubit is independent under the twin, so each qubit's
           2×2 density matrix is propagated exactly through the twin's Kraus channels (gate error after the gate,
           relaxation on delays), then shots are drawn per qubit. Exact for the twin; ≈ ms per circuit.
  stim     Clifford with CZ (mirror circuits): Stim with the Pauli-twirled approximation (PTA) of every twin gate
           error (χ-matrix diagonal of the same Kraus channel), readout flips applied classically. The PTA keeps every
           Pauli fidelity of the twin channel and drops its coherent / non-unital part (amplitude damping's drift
           towards |0⟩) — the standard approximation for randomly compiled Clifford circuits.
  traj     non-Clifford with CZ (the witness): PTA Pauli trajectories on a noiseless Aer statevector of the active
           qubits only (≈ 4 s per trajectory at 21 qubits), at most `max_traj` trajectories with shots/max_traj shots
           drawn from each (unbiased for every expectation value; the shots of one trajectory share its error
           pattern, so the analysis reports a trajectory-cluster standard error), readout flips applied classically.

Gate twirling / DD are not modelled (the harness options --twirl/--dd are refused on fake backends by the script)."""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import numpy as np

from .stimtools import is_clifford_circuit
from . import stimtools

PAULI_1 = {"I": np.eye(2, dtype=complex), "X": np.array([[0, 1], [1, 0]], dtype=complex),
           "Y": np.array([[0, -1j], [1j, 0]], dtype=complex), "Z": np.diag([1, -1]).astype(complex)}
PL = "IXYZ"
_SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])
_X = np.array([[0, 1], [1, 0]], dtype=complex)
LOG: dict[str, dict] = {}                     # label -> {method, seconds, …} of the last local run (for the record)


def twin_noise_model(backend):
    """The noise model FakeBackendV2.run uses (falls back to Aer's NoiseModel.from_backend)."""
    if hasattr(backend, "_get_noise_model_from_backend_v2"):
        return backend._get_noise_model_from_backend_v2()
    from qiskit_aer.noise import NoiseModel
    return NoiseModel.from_backend(backend)


def kraus_of(err) -> list[np.ndarray]:
    from qiskit.quantum_info import Kraus
    return [np.asarray(k) for k in Kraus(err.to_quantumchannel()).data]


def superop(kraus: list[np.ndarray]) -> np.ndarray:
    """Row-stacked superoperator: vec(K ρ K†) = (K ⊗ K*) vec(ρ)."""
    return sum(np.kron(k, k.conj()) for k in kraus)


def pta_1q(kraus) -> np.ndarray:
    """(p_I, p_X, p_Y, p_Z) of the Pauli twirl of a 1-qubit channel."""
    p = np.array([sum(abs(np.trace(PAULI_1[a].conj().T @ k)) ** 2 for k in kraus) / 4 for a in PL])
    return p / p.sum()


def pta_2q(kraus) -> np.ndarray:
    """16 probabilities p[(a, b)] (a on the first qarg = qiskit qubit 0, b on the second), index 4a + b."""
    p = np.zeros(16)
    for ia, a in enumerate(PL):
        for ib, b in enumerate(PL):
            P = np.kron(PAULI_1[b], PAULI_1[a])          # qiskit little-endian: qubit 0 is the right factor
            p[4 * ia + ib] = sum(abs(np.trace(P.conj().T @ k)) ** 2 for k in kraus) / 16
    return p / p.sum()


def draw_pauli(p: np.ndarray | None, rng) -> int:
    """Sample one Pauli index from a PTA distribution p (index 0 = identity): 0 with probability p[0], else k ≥ 1
    with probability p[k]."""
    if p is None:
        return 0
    u = rng.random()
    if u < p[0]:
        return 0
    c = np.cumsum(p)
    return int(min(np.searchsorted(c, u * c[-1], side="right"), len(p) - 1))


def _rz(theta: float) -> np.ndarray:
    return np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])


@dataclass
class _Res:
    results: list

    def result(self):
        return self.results


class TwinSampler:
    def __init__(self, backend, shots: int, seed: int = 0, max_traj: int = 8):
        self.backend = backend
        self.shots = shots
        self.seed = seed
        self.max_traj = max(1, int(max_traj))
        self.nm = twin_noise_model(backend)
        self.qerr = {g: dict(v) for g, v in self.nm._local_quantum_errors.items()}
        self.ro = {q[0]: np.asarray(e.probabilities) for q, e in self.nm._local_readout_errors.items()}
        from qiskit_aer.noise.passes import RelaxationNoisePass
        rp = next((x for x in getattr(self.nm, "_custom_noise_passes", []) if isinstance(x, RelaxationNoisePass)), None)
        # the twin's idle (delay) relaxation exactly as its RelaxationNoisePass applies it; None = the twin has none
        # (FakeKingston: one qubit without a T1 entry makes qiskit-ibm-runtime drop the pass for the whole chip)
        self.relax = None if rp is None else (np.asarray(rp._t1s, float), np.asarray(rp._t2s, float), np.asarray(rp._p1s, float))
        self._sup: dict = {}
        self._pta: dict = {}

    # --------------------------------------------------------------- channels
    def _gate_error(self, name, qs):
        d = self.qerr.get(name, {})
        if tuple(qs) in d:
            return d[tuple(qs)], False
        if len(qs) == 2 and tuple(reversed(qs)) in d:
            return d[tuple(reversed(qs))], True
        return None, False

    def _t1t2p(self, q):
        if self.relax is None:
            return math.inf, math.inf, 0.0
        t1, t2, p1 = (float(a[q]) for a in self.relax)
        if not math.isfinite(t1) or t1 <= 0:
            return math.inf, math.inf, 0.0
        return t1, min(t2 if math.isfinite(t2) and t2 > 0 else math.inf, 2 * t1), p1

    def _delay_seconds(self, op) -> float:
        dur, unit = float(op.duration), op.unit
        return dur * {"dt": self.backend.dt or 0.0, "s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "ps": 1e-12}[unit]

    def superop_1q(self, op, q) -> np.ndarray:
        nm = op.name
        if nm == "rz":
            key = ("rz", round(float(op.params[0]), 12))
            if key not in self._sup:
                u = _rz(float(op.params[0]))
                self._sup[key] = np.kron(u, u.conj())
            return self._sup[key]
        if nm == "delay":
            tau = self._delay_seconds(op)
            key = ("delay", q, tau)
            if key not in self._sup:
                from qiskit_aer.noise import thermal_relaxation_error
                t1, t2, p1 = self._t1t2p(q)
                self._sup[key] = (np.eye(4, dtype=complex) if not math.isfinite(t1) or tau <= 0
                                  else superop(kraus_of(thermal_relaxation_error(t1, t2, tau, p1))))
            return self._sup[key]
        key = (nm, q)
        if key not in self._sup:
            u = {"sx": _SX, "x": _X, "id": np.eye(2, dtype=complex)}[nm]
            s = np.kron(u, u.conj())
            err, _ = self._gate_error(nm, (q,))
            if err is not None:
                s = superop(kraus_of(err)) @ s
            self._sup[key] = s
        return self._sup[key]

    def pauli_probs(self, name, qs) -> np.ndarray | None:
        key = (name, tuple(qs))
        if key not in self._pta:
            err, rev = self._gate_error(name, qs)
            if err is None:
                self._pta[key] = None
            else:
                kr = kraus_of(err)
                if len(qs) == 1:
                    self._pta[key] = pta_1q(kr)
                else:
                    p = pta_2q(kr).reshape(4, 4)
                    self._pta[key] = (p.T if rev else p).reshape(-1)
        return self._pta[key]

    def stim_noise(self, name, qs):
        p = self.pauli_probs(name, qs)
        if p is None:
            return []
        if len(qs) == 1:
            return [("PAULI_CHANNEL_1", qs, tuple(p[1:]))]
        return [("PAULI_CHANNEL_2", qs, tuple(p[1:]))]

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _measures(qc) -> list[tuple[int, int]]:
        qi = {q: i for i, q in enumerate(qc.qubits)}
        ci = {c: i for i, c in enumerate(qc.clbits)}
        return [(qi[i.qubits[0]], ci[i.clbits[0]]) for i in qc.data if i.operation.name == "measure"]

    def _readout(self, bits: np.ndarray, meas, rng) -> np.ndarray:
        u = rng.random(bits.shape)
        out = bits.copy()
        for q, c in meas:
            P = self.ro.get(q)
            if P is None:
                continue
            col = bits[:, c].astype(bool)
            flip = np.where(col, u[:, c] < P[1, 0], u[:, c] < P[0, 1])
            out[:, c] = np.where(flip, 1 - bits[:, c], bits[:, c])
        return out

    # --------------------------------------------------------------- methods
    def run_product(self, qc, shots, rng) -> np.ndarray:
        qi = {q: i for i, q in enumerate(qc.qubits)}
        rho: dict[int, np.ndarray] = {}
        for inst in qc.data:
            nm = inst.operation.name
            if nm in ("barrier", "measure"):
                continue
            for q in (qi[x] for x in inst.qubits):
                v = rho.get(q)
                if v is None:
                    v = np.array([1, 0, 0, 0], dtype=complex)
                rho[q] = self.superop_1q(inst.operation, q) @ v
        meas = self._measures(qc)
        out = np.zeros((shots, qc.num_clbits), dtype=np.uint8)
        u = rng.random((shots, len(meas)))
        for j, (q, c) in enumerate(meas):
            v = rho.get(q, np.array([1, 0, 0, 0], dtype=complex))
            p1 = float(np.clip(v[3].real, 0, 1))
            P = self.ro.get(q, np.eye(2))
            p1m = p1 * P[1, 1] + (1 - p1) * P[0, 1]
            out[:, c] = (u[:, j] < p1m).astype(np.uint8)
        return out

    def run_stim(self, qc, shots, seed, rng) -> np.ndarray:
        bits = stimtools.sample(qc, shots, seed, noise=self.stim_noise)
        return self._readout(bits, self._measures(qc), rng)

    def run_traj(self, qc, shots, rng) -> np.ndarray:
        from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
        from qiskit_aer import AerSimulator
        qi = {q: i for i, q in enumerate(qc.qubits)}
        active = sorted({qi[q] for inst in qc.data if inst.operation.name != "barrier" for q in inst.qubits})
        if len(active) > 26:
            raise SystemExit(f"{qc.name}: {len(active)} active qubits; the twin trajectory method stops at 26")
        cidx = {q: i for i, q in enumerate(active)}
        meas = self._measures(qc)
        sim = AerSimulator(method="statevector")
        n_traj = min(self.max_traj, shots)
        k_traj = math.ceil(shots / n_traj)
        self.k_traj = k_traj
        out = np.zeros((n_traj * k_traj, qc.num_clbits), dtype=np.uint8)
        gates = [(inst.operation, tuple(qi[q] for q in inst.qubits)) for inst in qc.data
                 if inst.operation.name not in ("barrier", "measure")]
        probs = [self.pauli_probs(op.name, qs) if op.name != "rz" else None for op, qs in gates]
        for t in range(n_traj):
            c = QuantumCircuit(QuantumRegister(len(active), "q"), ClassicalRegister(qc.num_clbits, "c"))
            for (op, qs), p in zip(gates, probs):
                cq = [cidx[q] for q in qs]
                c.append(op, cq)
                k = draw_pauli(p, rng)
                if k == 0:
                    continue
                if len(qs) == 1:
                    labels = [(PL[k], cq[0])]
                else:
                    labels = [(PL[k // 4], cq[0]), (PL[k % 4], cq[1])]
                for lab, x in labels:
                    if lab != "I":
                        getattr(c, lab.lower())(x)
            for q, cl in meas:
                c.measure(cidx[q], cl)
            res = sim.run(c, shots=k_traj, memory=True, seed_simulator=int(rng.integers(2**31))).result()
            mem = res.get_memory()
            for j, s in enumerate(mem):
                out[t * k_traj + j] = np.frombuffer(s.replace(" ", "")[::-1].encode(), dtype=np.uint8) - 48
        out = self._readout(out, meas, rng)
        self.traj_p1 = out.reshape(n_traj, k_traj, -1).mean(1).tolist()       # per-trajectory P(1) per clbit
        return out[:shots]

    # --------------------------------------------------------------- sampler interface
    def run(self, pubs):
        import time
        from qiskit.primitives.containers import BitArray, DataBin, SamplerPubResult
        results = []
        for pub in pubs:
            qc = pub[0] if isinstance(pub, tuple) else pub
            seed = (self.seed * 1_000_003 + zlib.crc32(qc.name.encode())) % (2**31)
            rng = np.random.default_rng(seed)
            n2 = sum(1 for i in qc.data if i.operation.num_qubits == 2 and i.operation.name != "barrier")
            t0 = time.perf_counter()
            if n2 == 0:
                method, bits = "product", self.run_product(qc, self.shots, rng)
            elif is_clifford_circuit(qc):
                method, bits = "stim", self.run_stim(qc, self.shots, seed, rng)
            else:
                method, bits = "traj", self.run_traj(qc, self.shots, rng)
            LOG["_twin"] = {"delay_relaxation": self.relax is not None}
            LOG[qc.name] = {"method": method, "seconds": round(time.perf_counter() - t0, 3),
                            **({"trajectories": len(self.traj_p1), "shots_per_trajectory": self.k_traj,
                                "traj_p1": self.traj_p1} if method == "traj" else {})}
            creg = qc.cregs[0].name if qc.cregs else "c"
            ba = BitArray.from_bool_array(bits.astype(bool), order="little")
            results.append(SamplerPubResult(DataBin(**{creg: ba}), metadata={"twin_method": method}))
        return _Res(results)
