"""Stim side: the repetition-code memory circuit, noise insertion and detector-error-model helpers.

Design rule of the experiment: ONE noiseless Stim circuit per (d, rounds, state) is the source of truth. It is
(a) converted gate by gate to the dynamic qiskit circuit that runs on the device (convert.py), and (b) given noise
channels by `add_noise` to become the decoder's model. `add_noise` only inserts noise instructions, so
`add_noise(c, m).without_noise() == c` (tested): the device circuit and the decoder model are the same object.

The noiseless circuit is Stim's own `repetition_code:memory` generator (Gidney, Quantum 5, 497 (2021)), flattened,
with two additions that do not touch its detectors or observable:
  * state = 1: `X` on every data qubit right after the initial `R` (|1…1⟩ memory; the detectors are parities and stay
    deterministic, the observable's reference value becomes 1, which Stim's converters handle);
  * a `TICK` before the final data measurement, so the data idle through the last ancilla measurement + reset like
    in every other round (and the active-correction variant has a moment to apply the last correction in).
Qubits: data on even indices 0, 2, …, 2d − 2, ancillas on odd ones; each round is CX data→ancilla (left neighbour,
then right neighbour), MR on the ancillas; final M on the data. Detector coordinates (x, t): x = ancilla index,
t = round (t = rounds for the final data layer).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import stim

ANNOTATIONS = {"DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS", "QUBIT_COORDS"}
MEASURES = {"M", "MR"}
RESETS = {"R", "MR"}


# ----------------------------------------------------------------------------------------------- circuit
def memory_circuit(d: int, rounds: int, state: int = 0, tick_before_final: bool = True) -> stim.Circuit:
    """Noiseless repetition-code Z-memory (Stim generator, flattened) with the additions described above."""
    if d < 2 or rounds < 1:
        raise ValueError("need d >= 2 and rounds >= 1")
    gen = stim.Circuit.generated("repetition_code:memory", distance=d, rounds=rounds).flattened()
    data = list(range(0, 2 * d - 1, 2))
    out = stim.Circuit()
    first_r = True
    for inst in gen:
        if inst.name == "M" and tick_before_final:
            out.append("TICK")
        out.append(inst)
        if inst.name == "R" and first_r:
            first_r = False
            if state:
                out.append("X", data)
    return out


def data_qubits(d: int) -> list[int]:
    return list(range(0, 2 * d - 1, 2))


def anc_qubits(d: int) -> list[int]:
    return list(range(1, 2 * d - 1, 2))


def moments(c: stim.Circuit) -> list[list[stim.CircuitInstruction]]:
    """Split a flattened circuit at TICKs (the TICK itself is dropped)."""
    out, cur = [], []
    for inst in c.flattened():
        if inst.name == "TICK":
            out.append(cur)
            cur = []
        else:
            cur.append(inst)
    out.append(cur)
    return out


def qubit_targets(inst: stim.CircuitInstruction) -> list[int]:
    return [t.value for t in inst.targets_copy() if t.is_qubit_target]


def active_qubits(c: stim.Circuit) -> list[int]:
    s = set()
    for inst in c.flattened():
        if inst.name not in ANNOTATIONS and inst.name != "TICK":
            s.update(qubit_targets(inst))
    return sorted(s)


# ----------------------------------------------------------------------------------------------- noise models
class NoiseModel:
    """Interface: every method returns probabilities for ONE qubit / pair; 0 means no channel."""

    name = "none"

    def after_reset(self, q: int) -> float:
        return 0.0

    def before_measure(self, q: int) -> float:
        return 0.0

    def after_cx(self, c: int, t: int) -> tuple[float, float]:
        """(2-qubit depolarising p on the pair, 1-qubit depolarising p on the target for the CX's basis change)."""
        return 0.0, 0.0

    def after_1q(self, gate: str, q: int) -> float:
        return 0.0

    def idle(self, q: int, moment_kind: str, duration_s: float) -> tuple[float, float, float] | float:
        """(p_x, p_y, p_z) → PAULI_CHANNEL_1, or one float p → DEPOLARIZE1(p)."""
        return 0.0, 0.0, 0.0

    def moment_duration(self, kinds: set[str], qubits: list[int]) -> float:
        return 0.0

    def extra_idle_after_mr(self, q: int) -> tuple[float, float, float]:
        """Feed-forward latency window after a mid-circuit MR (active-correction circuits), on idle data."""
        return 0.0, 0.0, 0.0


@dataclass
class UniformNoise(NoiseModel):
    """Stim's `repetition_code:memory` noise at one p (after_clifford_depolarization = after_reset_flip_probability =
    before_measure_flip_probability = p), with the data depolarisation p applied while the data idle through each
    mid-circuit measurement (instead of Stim's 'before every round'; same count per data qubit, one round later).
    `idle_p` overrides that idle depolarisation (0 reproduces Stim's generator with before_round_data_depolarization=0)."""
    p: float
    idle_p: float | None = None
    ff_p: float = 0.0                 # extra X flip on data per active-correction latency window
    name: str = "uniform"

    def after_reset(self, q):
        return self.p

    def before_measure(self, q):
        return self.p

    def after_cx(self, c, t):
        return self.p, 0.0

    def after_1q(self, gate, q):
        return self.p

    def idle(self, q, moment_kind, duration_s):
        if moment_kind != "measure":
            return 0.0
        return self.p if self.idle_p is None else self.idle_p        # a float = DEPOLARIZE1(p)

    def extra_idle_after_mr(self, q):
        return self.ff_p, 0.0, 0.0


def pauli_twirl_idle(t: float, t1: float, t2: float) -> tuple[float, float, float]:
    """Pauli-twirled amplitude + phase damping for an idle of t seconds: p_x = p_y = (1 − e^{−t/T1})/4,
    p_z = (1 − e^{−t/T2})/2 − p_x (clipped at 0; T2 is capped at 2 T1)."""
    if t <= 0:
        return 0.0, 0.0, 0.0
    t2 = min(t2, 2 * t1)
    px = (1 - math.exp(-t / t1)) / 4
    pz = max(0.0, (1 - math.exp(-t / t2)) / 2 - px)
    return px, px, pz


@dataclass
class CalibrationNoise(NoiseModel):
    """Per-qubit circuit noise from a device calibration (backend.target), on Stim qubit indices mapped to physical
    qubits by `phys` (stim qubit → physical qubit).

      readout error                    → X_ERROR before M / MR. Biased model with the backend's asymmetric readout
                                         (prob_meas1_prep0 = e10, prob_meas0_prep1 = e01, from backend.properties()):
                                         ancillas (expected 0) and |0…0⟩ data e10, |1…1⟩ data e01; otherwise the
                                         target's average e_ro
      reset (and initialisation)       → X_ERROR(e10) after R / MR (no reset error is calibrated; the IBM reset is a
                                         measurement + conditional X, and the reset qubit is mostly |0⟩, so a 0 read
                                         as 1 — probability e10 — leaves it in |1⟩: e10 is the proxy)
      CX(c, t) = (1q) · CZ · (1q)      → DEPOLARIZE2(5/4 e_cz(c, t)) + DEPOLARIZE1(3/2 · 2 e_sx(t))
      X / H                            → DEPOLARIZE1(3/2 e_sx(q))
                                         (calibrated errors are average gate infidelities r; a depolarising channel
                                         with Pauli probability p has r = p d/(d+1), so p = 5r/4 (2q), 3r/2 (1q))
      idle qubit during a moment       → T1/T2 channel for the moment's duration (moment duration = longest
                                         operation: measure + reset for an MR moment, CZ + 2 sx for a CX one)
      feed-forward window (active)     → the same channel for `t_ff` seconds on the data after each MR

    Idle channel. idle_model="biased" (default, needs `state`): a data qubit of a |s…s⟩ memory sits in |s⟩ between
    errors, so amplitude damping is a bit flip with probability γ = 1 − e^{−t/T1} when s = 1 and none when s = 0
    (X_ERROR-like PAULI_CHANNEL_1(γ, 0, p_z)); ancillas and idle_model="twirled" use the state-independent Pauli
    twirl p_x = p_y = γ/4 (pauli_twirl_idle). The twirl halves the |1⟩ flip rate and invents |0⟩ flips; the fake:fez
    rehearsal (true amplitude damping) is off from the twirled model by 2× (|1…1⟩) and up to 10× (|0…0⟩).
    idle_model="twirled" also uses the symmetric average readout error everywhere (the "uninformed" calibration).
    """
    cal: "Calibration"
    phys: dict[int, int]
    t_ff: float = 0.0
    state: int | None = None
    idle_model: str = "biased"
    name: str = "calibration"

    def _idle_channel(self, q, t):
        p = self._q(q)
        px, py, pz = pauli_twirl_idle(t, self.cal.t1[p], self.cal.t2[p])
        if self.idle_model == "biased" and self.state is not None and q % 2 == 0:      # data qubits: even indices
            g = (1 - math.exp(-t / self.cal.t1[p])) if self.state == 1 and t > 0 else 0.0
            return g, 0.0, pz
        return px, py, pz

    def _q(self, q):
        return self.phys[q]

    def _biased(self) -> bool:
        return self.idle_model == "biased" and self.cal.ro10 is not None

    def after_reset(self, q):
        p = self._q(q)
        return self.cal.ro10[p] if self._biased() else self.cal.readout[p]

    def before_measure(self, q):
        p = self._q(q)
        if not self._biased():
            return self.cal.readout[p]
        if q % 2 == 1 or self.state != 1:          # ancillas, |0…0⟩ data
            return self.cal.ro10[p]
        return self.cal.ro01[p]

    def after_cx(self, c, t):
        a, b = self._q(c), self._q(t)
        return min(15 / 16, 1.25 * self.cal.edge_error(a, b)), min(0.75, 3 * self.cal.sx[b])

    def after_1q(self, gate, q):
        return min(0.75, 1.5 * self.cal.sx[self._q(q)])

    def moment_duration(self, kinds, qubits):
        ps = [self._q(q) for q in qubits]
        dur = 0.0
        if "MR" in kinds:
            dur = max(dur, max(self.cal.t_meas[p] + self.cal.t_reset[p] for p in ps))
        if "M" in kinds:
            dur = max(dur, max(self.cal.t_meas[p] for p in ps))
        if "R" in kinds:
            dur = max(dur, max(self.cal.t_reset[p] for p in ps))
        if "CX" in kinds:
            dur = max(dur, self.cal.t_cz + 2 * self.cal.t_sx)
        if "1q" in kinds:
            dur = max(dur, self.cal.t_sx)
        return dur

    def idle(self, q, moment_kind, duration_s):
        return self._idle_channel(q, duration_s)

    def extra_idle_after_mr(self, q):
        return self._idle_channel(q, self.t_ff)


@dataclass
class Calibration:
    """Per-physical-qubit numbers read from a qiskit Target (see device.calibration_from_target)."""
    readout: dict[int, float]
    sx: dict[int, float]
    t1: dict[int, float]
    t2: dict[int, float]
    t_meas: dict[int, float]
    t_reset: dict[int, float]
    cz: dict[tuple[int, int], float]
    t_cz: float
    t_sx: float
    ro10: dict[int, float] | None = None       # P(read 1 | prepared 0), when the backend reports it
    ro01: dict[int, float] | None = None       # P(read 0 | prepared 1)
    source: str = ""
    meta: dict = field(default_factory=dict)

    def edge_error(self, a: int, b: int) -> float:
        e = self.cz.get((a, b), self.cz.get((b, a)))
        if e is None:
            raise KeyError(f"no two-qubit gate calibrated on ({a}, {b})")
        return min(e, 15 / 16)


# ----------------------------------------------------------------------------------------------- noise insertion
def _emit_per_qubit(out: stim.Circuit, name: str, probs: dict[int, float]) -> None:
    by_p: dict[float, list[int]] = {}
    for q, p in probs.items():
        if p > 0:
            by_p.setdefault(float(p), []).append(q)
    for p, qs in by_p.items():
        out.append(name, qs, p)


def _emit_pauli1(out: stim.Circuit, chans: dict[int, tuple[float, float, float] | float]) -> None:
    by_p: dict[object, list[int]] = {}
    for q, ch in chans.items():
        key = float(ch) if isinstance(ch, (int, float)) else tuple(float(x) for x in ch)
        if (key if isinstance(key, float) else sum(key)) > 0:
            by_p.setdefault(key, []).append(q)
    for ch, qs in by_p.items():
        if isinstance(ch, float):
            out.append("DEPOLARIZE1", qs, ch)
        else:
            out.append("PAULI_CHANNEL_1", qs, list(ch))


def add_noise(c: stim.Circuit, model: NoiseModel, active_ff: bool = False) -> stim.Circuit:
    """Insert `model`'s noise channels into the noiseless circuit `c` (instructions and their order are kept, so the
    measurement record and every DETECTOR / OBSERVABLE are unchanged). active_ff=True adds the feed-forward latency
    window (`model.extra_idle_after_mr`) on the non-measured qubits of every moment that contains an MR."""
    act = active_qubits(c)
    out = stim.Circuit()
    ms = moments(c)
    for k, mom in enumerate(ms):
        kinds, touched = set(), set()
        for inst in mom:
            if inst.name in ANNOTATIONS:
                continue
            kinds.add("1q" if inst.name in ("X", "H") else inst.name)
            touched.update(qubit_targets(inst))
        for inst in mom:
            n = inst.name
            qs = qubit_targets(inst)
            if n in ANNOTATIONS:
                out.append(inst)
            elif n in MEASURES:
                _emit_per_qubit(out, "X_ERROR", {q: model.before_measure(q) for q in qs})
                out.append(inst)
                if n == "MR":
                    _emit_per_qubit(out, "X_ERROR", {q: model.after_reset(q) for q in qs})
            elif n == "R":
                out.append(inst)
                _emit_per_qubit(out, "X_ERROR", {q: model.after_reset(q) for q in qs})
            elif n in ("CX", "CNOT", "ZCX"):
                out.append(inst)
                for a, b in zip(qs[::2], qs[1::2]):
                    p2, p1 = model.after_cx(a, b)
                    if p2 > 0:
                        out.append("DEPOLARIZE2", [a, b], p2)
                    if p1 > 0:
                        out.append("DEPOLARIZE1", [b], p1)
            elif n in ("X", "H"):
                out.append(inst)
                _emit_per_qubit(out, "DEPOLARIZE1", {q: model.after_1q(n, q) for q in qs})
            else:
                raise ValueError(f"add_noise: unsupported instruction {n!r} (the circuit must be noiseless)")
        idle_q = [q for q in act if q not in touched]
        if kinds and idle_q:
            dur = model.moment_duration(kinds, sorted(touched))
            kind = "measure" if kinds & MEASURES else "gate"
            _emit_pauli1(out, {q: model.idle(q, kind, dur) for q in idle_q})
            if active_ff and "MR" in kinds:
                _emit_pauli1(out, {q: model.extra_idle_after_mr(q) for q in idle_q})
        if k < len(ms) - 1:
            out.append("TICK")
    return out


# ----------------------------------------------------------------------------------------------- DEM helpers
def detector_probabilities(dem: stim.DetectorErrorModel) -> np.ndarray:
    """Exact marginal firing probability of every detector under the DEM's independent mechanisms:
    P(D) = (1 − Π_{k ∋ D} (1 − 2 p_k)) / 2."""
    prod = np.ones(dem.num_detectors)
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                prod[t.val] *= 1 - 2 * p
    return (1 - prod) / 2


def detector_rounds(c: stim.Circuit) -> np.ndarray:
    """Round index t of every detector (from its coordinates)."""
    co = c.get_detector_coordinates()
    return np.array([int(round(co[i][1])) for i in range(c.num_detectors)])


def detector_ancilla(c: stim.Circuit) -> np.ndarray:
    """Ancilla (Stim qubit index) of every detector, from its x coordinate."""
    co = c.get_detector_coordinates()
    return np.array([int(round(co[i][0])) for i in range(c.num_detectors)])
