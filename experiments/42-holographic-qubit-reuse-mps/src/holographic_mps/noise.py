"""Per-reuse noise model of a holographic step, built gate by gate as a density-matrix superoperator on (bond + p),
then reduced to an *instrument* on the bond register (mps.Chain contracts it exactly for any L).

One step, in time order (matches circuits.py and the Aer fake-backend noise model):
  1. physical qubit p starts in |0⟩, or |1⟩ with probability `reset_err` (a failed reset of the previous step);
  2. the step gates; after every two-qubit gate thermal relaxation over its duration on both qubits and the
     two-qubit depolarising remainder of its calibrated error (qiskit-aer's split, ≈ 4/3 e_2q); every maximal run
     of 1q gates on a qubit is merged and charged n_sx × (relaxation over t_sx + depolarising ≈ 2 e_sx), n_sx ∈
     {0, 1, 2} the number of sx pulses Heron synthesis needs (rz is virtual);
  3. p measured in Z (true outcome s); the bond register idles for t_idle = t_meas + t_reset: thermal relaxation
     (T1, T2 per bond qubit) and then the phenomenological per-reuse channels of the fit model (amplitude damping
     `gamma`, phase flip `dephase`, depolarising `depol`) on every bond qubit;
  4. the recorded bit r = s flipped with P(1|0) = e01, P(0|1) = e10 (readout assignment error; it does not act on
     the state, exactly as in Aer and on IBM hardware).

Two parameterisations use this one code path:
  * calibration model (no free parameter): T1/T2/e_sx/e_2q/readout of the chosen physical qubits, reset_err = 0 (Aer's
    fake reset is perfect) or = readout error ("IBM reset = measure + conditional X" variant);
  * fit model: gate errors from calibration, idle relaxation replaced by free (gamma, dephase, depol) per reuse, free
    (e01, e10), optional free reset_err — fitted to ⟨Z_i⟩ and ⟨Z_i Z_j⟩ of the device / rehearsal (analysis.fit_noise).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace

import numpy as np

from .states import StateSpec, gate_matrix

PAULI = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex),
         np.array([[0, -1j], [1j, 0]], dtype=complex), np.diag([1, -1]).astype(complex)]
VIRTUAL_1Q = {"rz"}


@dataclass
class NoiseParams:
    p1: dict = field(default_factory=dict)        # local qubit -> 1q depolarising prob per sx pulse
    p2: dict = field(default_factory=dict)        # (a, b) sorted local pair -> 2q depolarising prob per 2q gate
    t_idle: float = 0.0                           # bond idle per step (s)
    t1: dict = field(default_factory=dict)        # bond local qubit -> T1 (s)
    t2: dict = field(default_factory=dict)        # bond local qubit -> T2 (s), capped at 2 T1
    gamma: float = 0.0                            # extra amplitude damping per reuse, per bond qubit
    dephase: float = 0.0                          # extra phase-flip probability per reuse, per bond qubit
    depol: float = 0.0                            # extra depolarising probability per reuse, per bond qubit
    e01: float = 0.0                              # P(read 1 | 0) of p
    e10: float = 0.0                              # P(read 0 | 1) of p
    reset_err: float = 0.0                        # P(p starts the step in |1⟩)
    gate_relax: dict = field(default_factory=dict)  # local qubit -> (T1, T2): thermal relaxation during gates
    t_2q: float = 0.0                             # two-qubit gate duration (s) for gate_relax
    t_1q: float = 0.0                             # duration of one sx pulse for gate_relax

    def public(self) -> dict:
        return {"p1": {str(k): v for k, v in self.p1.items()}, "p2": {f"{k[0]}-{k[1]}": v for k, v in self.p2.items()},
                "t_idle_us": self.t_idle * 1e6, "t1_us": {str(k): v * 1e6 for k, v in self.t1.items()},
                "t2_us": {str(k): v * 1e6 for k, v in self.t2.items()}, "gamma": self.gamma, "dephase": self.dephase,
                "depol": self.depol, "e01": self.e01, "e10": self.e10, "reset_err": self.reset_err}


# ----------------------------------------------------------------------------- superoperator helpers
def embed(Mx: np.ndarray, qs, n: int) -> np.ndarray:
    """Full 2^n × 2^n operator of the 2^m × 2^m matrix Mx on local qubits qs (big-endian)."""
    m = len(qs)
    T = np.eye(2 ** n, dtype=complex).reshape((2,) * n + (2 ** n,))
    Mt = Mx.reshape((2,) * (2 * m))
    T = np.tensordot(Mt, T, axes=(list(range(m, 2 * m)), list(qs)))
    T = np.moveaxis(T, list(range(m)), list(qs))
    return T.reshape(2 ** n, 2 ** n)


def sup_unitary(U: np.ndarray) -> np.ndarray:
    return np.kron(U, U.conj())


def sup_kraus(Ks) -> np.ndarray:
    return sum(np.kron(K, K.conj()) for K in Ks)


def sup_depolarising(p: float, qs, n: int) -> np.ndarray:
    D = 4 ** n
    if p <= 0:
        return np.eye(D, dtype=complex)
    m = len(qs)
    acc = np.zeros((D, D), dtype=complex)
    for P in itertools.product(PAULI, repeat=m):
        Pm = P[0]
        for x in P[1:]:
            Pm = np.kron(Pm, x)
        Pf = embed(Pm, qs, n)
        acc += sup_unitary(Pf)
    return (1 - p) * np.eye(D) + p * acc / 4 ** m


def kraus_amp_damp(g: float):
    return [np.array([[1, 0], [0, math.sqrt(1 - g)]], dtype=complex), np.array([[0, math.sqrt(g)], [0, 0]], dtype=complex)]


def kraus_phase_flip(p: float):
    return [math.sqrt(1 - p) * np.eye(2, dtype=complex), math.sqrt(p) * np.diag([1, -1]).astype(complex)]


def kraus_depol1(p: float):
    return [math.sqrt(1 - 3 * p / 4) * PAULI[0]] + [math.sqrt(p / 4) * P for P in PAULI[1:]]


def thermal_params(t: float, t1: float, t2: float) -> tuple[float, float]:
    """(amplitude-damping γ, extra phase-flip p) of thermal relaxation over t (T2 ≤ 2 T1, zero temperature)."""
    if t <= 0:
        return 0.0, 0.0
    t2 = min(t2, 2 * t1)
    g = 1 - math.exp(-t / t1)
    lam = math.exp(-t / t2) / math.exp(-t / (2 * t1))          # coherence decay beyond amplitude damping
    return g, max(0.0, (1 - lam) / 2)


def sup_1q_channel(Ks, q: int, n: int) -> np.ndarray:
    return sup_kraus([embed(K, (q,), n) for K in Ks])


def depol_param_given_relax(err: float, relax: list[tuple[float, float]], t: float) -> float:
    """Depolarising probability p such that relaxation (duration t, (T1, T2) per qubit) followed by m-qubit
    depolarising(p) has average gate infidelity `err` — the split qiskit-aer's device noise model uses
    (noise.device.models._device_depolarizing_error), so the calibration model matches the fake rehearsal."""
    m = len(relax)
    d = 2 ** m
    Fe = 1.0
    for t1, t2 in relax:
        g, pf = thermal_params(t, t1, t2)
        S1 = sup_1q_channel(kraus_phase_flip(pf), 0, 1) @ sup_1q_channel(kraus_amp_damp(g), 0, 1)
        Fe *= float(np.real(np.trace(S1))) / 4
    r_relax = 1 - (d * Fe + 1) / (d + 1)
    f_relax = 1 - r_relax
    err = min(err, d / (d + 1))
    if err <= r_relax:
        return 0.0
    return float(d * (err - r_relax) / (d * f_relax - 1))


# ----------------------------------------------------------------------------- instruments
def bond_idle_superop(k: int, nz: NoiseParams) -> np.ndarray:
    """Superoperator on the bond register (k qubits) for one reuse: thermal relaxation, then gamma/dephase/depol."""
    S = np.eye(4 ** k, dtype=complex)
    for q in range(k):
        chans = []
        if nz.t_idle > 0 and q in nz.t1:
            g, pf = thermal_params(nz.t_idle, nz.t1[q], nz.t2.get(q, 2 * nz.t1[q]))
            chans += [kraus_amp_damp(g), kraus_phase_flip(pf)]
        if nz.gamma > 0:
            chans.append(kraus_amp_damp(min(nz.gamma, 1.0)))
        if nz.dephase > 0:
            chans.append(kraus_phase_flip(min(nz.dephase, 1.0)))
        if nz.depol > 0:
            chans.append(kraus_depol1(min(nz.depol, 1.0)))
        for Ks in chans:
            S = sup_1q_channel(Ks, q, k) @ S
    return S


def n_sx(U: np.ndarray) -> int:
    """Physical sx pulses of a 1q unitary after Heron synthesis (rz virtual): 0 for a Z rotation, 1 when the polar
    angle is π/2 (H, √X), 1 for X (`x` gate, same error as sx), 2 otherwise (rz·sx·rz·sx·rz)."""
    a = abs(U[0, 0])
    if a > 1 - 1e-9:
        return 0
    if abs(a - math.sqrt(0.5)) < 1e-9 or a < 1e-9:
        return 1
    return 2


def step_superop(gates: list, n: int, nz: NoiseParams | None) -> np.ndarray:
    """Noisy superoperator of the gate list on n local qubits. Consecutive 1q gates on a qubit are merged (as the
    transpiler does) and charged n_sx(U) × (relaxation over t_1q + depolarising p1[q]) — p1 and t_1q are per sx."""
    S = np.eye(4 ** n, dtype=complex)
    pending: dict[int, np.ndarray] = {}

    def relax(qs, t):
        nonlocal S
        if nz is None or t <= 0:
            return
        for q in qs:
            if q in nz.gate_relax:
                g_, pf = thermal_params(t, *nz.gate_relax[q])
                S = sup_1q_channel(kraus_phase_flip(pf), q, n) @ sup_1q_channel(kraus_amp_damp(g_), q, n) @ S

    def flush(qs):
        nonlocal S
        for q in sorted(set(qs) & set(pending)):
            U = pending.pop(q)
            if nz is None:
                continue
            p = nz.p1.get(q, 0.0)
            for _ in range(n_sx(U)):
                relax((q,), nz.t_1q)
                if p > 0:
                    S = sup_kraus([embed(K, (q,), n) for K in kraus_depol1(p)]) @ S

    for g in gates:
        name, qs = g[0], tuple(g[1])
        if len(qs) == 2:
            flush(set(qs))
        G = gate_matrix(name, g[2] if len(g) > 2 else ())
        S = sup_unitary(embed(G, qs, n)) @ S
        if len(qs) == 1:
            pending[qs[0]] = G @ pending.get(qs[0], np.eye(2, dtype=complex))
        elif nz is not None:
            relax(qs, nz.t_2q)
            p = nz.p2.get(tuple(sorted(qs)), 0.0)
            if p > 0:
                S = sup_depolarising(p, qs, n) @ S
    flush(set(range(n)))
    return S


def instrument(spec: StateSpec, nz: NoiseParams | None = None, gates: list | None = None,
               confusion: np.ndarray | None = None) -> np.ndarray:
    """K[r] (r = recorded bit) as χ² × χ² superoperators on vec(ρ_bond). nz = None: ideal (equals
    mps.ideal_instrument). `confusion` (2 × 2, [recorded, true]) overrides nz's e01/e10 (site-dependent readout)."""
    k = spec.k
    n = k + 1
    chi = 2 ** k
    gates = spec.step if gates is None else gates
    S = step_superop(gates, n, nz)
    rp = (nz.reset_err if nz else 0.0)
    rho_p0 = np.diag([1 - rp, rp]).astype(complex)
    # embedding vec(ρ_B) -> vec(ρ_B ⊗ ρ_p0): (ρ_B ⊗ ρ_p)[(a,x),(b,y)] = ρ_B[a,b] ρ_p[x,y]
    D = 2 * chi
    Emb = np.zeros((D * D, chi * chi), dtype=complex)
    for a in range(chi):
        for b in range(chi):
            for x in range(2):
                for y in range(2):
                    Emb[(2 * a + x) * D + (2 * b + y), a * chi + b] = rho_p0[x, y]
    Proj = np.zeros((2, chi * chi, D * D), dtype=complex)
    for s in (0, 1):
        for a in range(chi):
            for b in range(chi):
                Proj[s, a * chi + b, (2 * a + s) * D + (2 * b + s)] = 1
    idle = bond_idle_superop(k, nz) if nz is not None else np.eye(chi * chi)
    Ks_true = np.stack([idle @ Proj[s] @ S @ Emb for s in (0, 1)])
    if confusion is None:
        e01, e10 = (nz.e01, nz.e10) if nz else (0.0, 0.0)
        confusion = np.array([[1 - e01, e10], [e01, 1 - e10]])
    return np.stack([confusion[r, 0] * Ks_true[0] + confusion[r, 1] * Ks_true[1] for r in (0, 1)])


def init_rho(spec: StateSpec, nz: NoiseParams | None = None) -> np.ndarray:
    """vec(ρ0) of the bond register after the (noisy) init program."""
    k = spec.k
    chi = 2 ** k
    v = np.zeros(chi * chi, dtype=complex)
    v[0] = 1
    if spec.init:
        v = step_superop(spec.init, k, nz) @ v
    return v


def with_params(base: NoiseParams, **kw) -> NoiseParams:
    return replace(base, **kw)


# ----------------------------------------------------------------------------- unitary (path) baseline
def path_instruments(spec: StateSpec, L: int, p2_edges: list[float], p1_q: list[float], idle_after: list[float],
                     t1_q: list[float], e01_q: list[float], e10_q: list[float]) -> list[np.ndarray]:
    """Per-site instruments of the no-reuse version on a path q_0 … q_L. Site i (0-based) runs the step gates and a
    SWAP on (q_i, q_{i+1}); the consolidated two-qubit block costs two CZ, modelled as the step's own two-qubit
    depolarising channel plus one more on the same pair (the SWAP itself is pure relabelling: the bond moves on to
    q_{i+1} and the emitted site stays on q_i, so the instrument keeps "bond = local 0, site = local 1"). The emitted
    qubit q_i then idles idle_after[i] seconds before the final measurement (amplitude damping with T1 = t1_q[i];
    dephasing is invisible in Z) and is read with (e01_q[i], e10_q[i]). p1_q has L + 1 entries (path qubits)."""
    gates = list(spec.step) + [("id2", (0, 1), ())]
    out = []
    for i in range(L):
        nz = NoiseParams(p1={0: p1_q[i], 1: p1_q[i + 1]}, p2={(0, 1): p2_edges[i]})
        g = 1 - math.exp(-idle_after[i] / t1_q[i]) if idle_after[i] > 0 else 0.0
        AD = np.array([[1, g], [0, 1 - g]])                       # [after, true]
        R = np.array([[1 - e01_q[i], e10_q[i]], [e01_q[i], 1 - e10_q[i]]])
        out.append(instrument(spec, nz, gates=gates, confusion=R @ AD))
    return out
