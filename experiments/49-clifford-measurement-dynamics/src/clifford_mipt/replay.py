"""Per-shot replay of a recorded measurement record in Stim, and its exact compiled (affine GF(2)) form.

Reference replay (`replay_tableau`). Walk the circuit in a stim.TableauSimulator. Before each mid-circuit measurement
peek ⟨Z_q⟩: if it is 0 the outcome is random under the ideal circuit and is FORCED to the recorded value
(`postselect_z`); if it is ±1 the outcome is determined by the earlier recorded outcomes, and a recorded value that
disagrees is an error event ("inconsistent mid-circuit outcome"; the simulator keeps the only possible value). After
the last layer, final qubit q is DETERMINISTIC when ⟨Z_q⟩ ≠ 0 (given the recorded mid-circuit outcomes) and its value
is fixed; the device's final bit is scored against it. The final readout is then also replayed sequentially (qubit 0,
1, …), which gives the conditional support of the whole final string (a final bit determined by the mid-circuit
outcomes AND the earlier final bits).

Why a compiled form exists. For Clifford gates and Pauli measurements the unsigned stabilizer group evolves
independently of the outcomes; only signs depend on them, linearly over GF(2). Hence (a) WHICH measurements are
random is a property of the circuit, and (b) every determined outcome is an affine function of the earlier random
ones: v_j = c_j ⊕ ⊕_i A[j, i] m_i. `compile_affine` reads c and A off R + 1 replays (all random outcomes 0, then
each one flipped alone); `evaluate` applies them to all shots at once with one matrix product. Tests check it
against `replay_tableau` shot by shot, including records with errors.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import stim

from .model import Spec, layer_unitary_stim


def _sim_layers(spec: Spec) -> list[stim.Circuit]:
    return [layer_unitary_stim(spec, t) for t in range(1, spec.T + 1)]


def replay_tableau(spec: Spec, record, layers: list[stim.Circuit] | None = None) -> dict:
    """Replay one joint record (length spec.M, joint order) through the ideal circuit. Returns per-position flags:
    random (forced), determined value, inconsistent; the pre-final deterministic mask/values; final-bit correctness."""
    rec = np.asarray(record, dtype=np.uint8)
    assert rec.shape == (spec.M,), (rec.shape, spec.M)
    layers = layers or _sim_layers(spec)
    sim = stim.TableauSimulator()
    sim.set_num_qubits(spec.n)
    M = spec.M
    random = np.zeros(M, bool)
    value = np.zeros(M, np.uint8)          # ideal value given the forced random outcomes (= rec where random)
    j = 0

    def meas(q):
        nonlocal j
        e = sim.peek_z(q)
        if e == 0:
            random[j] = True
            sim.postselect_z(q, desired_value=bool(rec[j]))
            value[j] = rec[j]
        else:
            value[j] = 1 if e < 0 else 0
        j += 1

    for t in range(1, spec.T + 1):
        sim.do(layers[t - 1])
        for q in spec.measured(t):
            meas(q)
    pz = np.array([sim.peek_z(q) for q in range(spec.n)])
    det_final = pz != 0
    det_value = (pz < 0).astype(np.uint8)
    for q in range(spec.n):
        meas(q)
    inconsistent = (~random) & (value != rec)
    fin = rec[spec.n_mid:]
    return {"random": random, "value": value, "inconsistent": inconsistent, "det_final": det_final,
            "det_value": det_value, "final_correct": np.where(det_final, fin == det_value, True)}


@dataclass
class Affine:
    """Compiled replay of one circuit (joint order, M = n_mid + n positions)."""
    n_mid: int
    n: int
    random: np.ndarray            # (M,) bool — random under the ideal circuit (sequential pass incl. the final readout)
    const: np.ndarray             # (M,) uint8 — value of determined positions when every random outcome is 0
    A: np.ndarray                 # (M, R) uint8 — dependence of each position on the R random outcomes (rows of random positions: unit)
    det_final: np.ndarray         # (n,) bool — final bit deterministic given the mid-circuit outcomes only
    layer: np.ndarray             # (M,) int — layer of each position (1 … T; 0 = final readout)
    qubit: np.ndarray             # (M,) int
    extra: dict = field(default_factory=dict)

    @property
    def M(self) -> int:
        return self.n_mid + self.n

    @property
    def rand_idx(self) -> np.ndarray:
        return np.flatnonzero(self.random)

    @property
    def det_idx(self) -> np.ndarray:
        return np.flatnonzero(~self.random)

    @property
    def mid_det_idx(self) -> np.ndarray:
        return np.flatnonzero(~self.random[: self.n_mid])

    @property
    def final_det_idx(self) -> np.ndarray:
        """Joint positions of the deterministic final bits (the headline)."""
        return self.n_mid + np.flatnonzero(self.det_final)

    def support(self, j: int) -> np.ndarray:
        """Joint positions of the random outcomes that determined position j depends on."""
        return self.rand_idx[np.flatnonzero(self.A[j])]

    def detector_supports(self, which: str = "headline") -> list[tuple[int, np.ndarray]]:
        """Detectors = parities that are deterministic in the ideal circuit: position j xor its support.
        'headline' = determined mid-circuit outcomes + deterministic final bits; 'all' adds the final bits that
        are determined only given earlier final bits."""
        if which == "all":
            js = self.det_idx
        else:
            js = np.concatenate([self.mid_det_idx, self.final_det_idx])
        return [(int(j), self.support(int(j))) for j in js]


def compile_affine(spec: Spec) -> Affine:
    layers = _sim_layers(spec)
    M = spec.M
    zero = np.zeros(M, np.uint8)
    base = replay_tableau(spec, zero, layers)
    rand = base["random"]
    ridx = np.flatnonzero(rand)
    A = np.zeros((M, len(ridx)), np.uint8)
    for k, r in enumerate(ridx):
        rec = zero.copy()
        rec[r] = 1
        out = replay_tableau(spec, rec, layers)
        assert (out["random"] == rand).all(), "random set changed with the forced outcomes"
        A[:, k] = out["value"] ^ base["value"]
    lay = np.array([t for t, _ in spec.joint_layout()], dtype=int)
    qub = np.array([q for _, q in spec.joint_layout()], dtype=int)
    const = np.where(rand, 0, base["value"]).astype(np.uint8)
    A[ridx, np.arange(len(ridx))] = 1                    # a random position "depends" on itself
    return Affine(n_mid=spec.n_mid, n=spec.n, random=rand, const=const, A=A, det_final=base["det_final"],
                  layer=lay, qubit=qub)


def predicted_values(aff: Affine, records: np.ndarray) -> np.ndarray:
    """(S, M) uint8: the ideal value of every position given each shot's random outcomes (= the record there)."""
    R = np.asarray(records, dtype=np.uint8)
    free = R[:, aff.rand_idx].astype(np.float64)
    if free.shape[1]:
        lin = (free @ aff.A.T.astype(np.float64)).astype(np.int64) & 1        # exact: integers < 2^53
    else:
        lin = np.zeros((R.shape[0], aff.M), np.int64)
    return (lin.astype(np.uint8) ^ aff.const)


def evaluate(aff: Affine, records: np.ndarray) -> dict:
    """Vectorised replay of all shots: inconsistency flags (S, M) (False at random positions) and final-bit
    correctness of the deterministic final bits (S, n_det)."""
    R = np.asarray(records, dtype=np.uint8)
    pred = predicted_values(aff, R)
    wrong = (pred != R) & (~aff.random)[None, :]
    return {"wrong": wrong, "final_det_wrong": wrong[:, aff.final_det_idx]}


def counts_to_records(counts: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """Distinct joint strings (U, M) uint8 and their counts (U,)."""
    keys = list(counts)
    if not keys:
        return np.zeros((0, 0), np.uint8), np.zeros(0, np.int64)
    L = len(keys[0])
    B = (np.frombuffer("".join(keys).encode(), dtype=np.uint8) - 48).reshape(len(keys), L).astype(np.uint8)
    return B, np.array([counts[k] for k in keys], dtype=np.int64)
