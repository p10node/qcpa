"""Kicked-Ising circuits and observables (qcore IR for the referees, qiskit device-width circuits for the hardware).

One Floquet step (Kim et al., Nature 618, 500 (2023); experiment 38 `ising_dynamics.circuits.kicked_ising_step`,
copied and changed only in the order of the commuting RZZ gates, which here follow the three edge colours so that the
two-qubit layer is three CZ layers deep):

    U_step(θ_h) = [Π_q RX_q(θ_h)] · [Π_{colour c} Π_{(i,j) ∈ c} RZZ_ij(−π/2)],   rzz(θ) = exp(−iθ/2 Z⊗Z), rx(θ) = exp(−iθ/2 X).

θ_h = π/2 makes the step Clifford (RZZ(−π/2) ∝ CZ·(S†⊗S†), RX(π/2) ∝ SX). Observables are Pauli strings in qcore
order (s[q] = Pauli on qubit q). On the device every logical qubit i sits on physical qubit lat.phys[i] and the circuit
is handed to qcore.hwjob as a device-width QuantumCircuit (the harness then pins the trivial layout), with observables
of device width (s[phys[i]] = Pauli on logical qubit i)."""
from __future__ import annotations

import math

from qcore import Circuit
from qcore.ir import Gate

from .lattices import Lattice

ZZ_ANGLE = -math.pi / 2
THETA_CLIFFORD = math.pi / 2


def is_clifford_theta(theta: float) -> bool:
    return abs((theta / (math.pi / 2)) - round(theta / (math.pi / 2))) < 1e-9


def kicked_ising_step(lat: Lattice, theta_h: float) -> Circuit:
    c = Circuit(lat.n, name=f"ki_{lat.name}")
    for col in lat.colours:
        for i, j in col:
            c.gates.append(Gate("rzz", (i, j), (ZZ_ANGLE,)))
    for q in range(lat.n):
        c.gates.append(Gate("rx", (q,), (float(theta_h),)))
    return c


def repeat(step: Circuit, k: int) -> Circuit:
    c = Circuit(step.n_qubits, name=f"{step.name}_k{k}")
    for _ in range(k):
        c.gates.extend(step.gates)
    return c


def ki_circuit(lat: Lattice, theta: float, k: int) -> Circuit:
    return repeat(kicked_ising_step(lat, theta), k)


def inverse_gate(g: Gate) -> Gate:
    if g.name in ("rzz", "rx", "rz", "ry"):
        return Gate(g.name, g.qubits, (-g.params[0],))
    if g.name in ("cz", "x", "z", "h"):
        return g
    raise ValueError(f"cannot invert {g.name}")


# ---------------------------------------------------------------------------------------------- observables
def z_string(n: int, support) -> str:
    s = ["I"] * n
    for q in support:
        s[q] = "Z"
    return "".join(s)


def support_of(s: str) -> list[int]:
    return [q for q, p in enumerate(s) if p != "I"]


def observable_set(lat: Lattice, stab: str | None = None) -> dict:
    """Logical observables of one circuit: every single Z (gives ⟨Z_b⟩ and M), the weight-10 path string and, when
    given, a Z-type stabilizer of the Clifford state (value ±1 at θ_h = π/2)."""
    names = [f"z{q}" for q in range(lat.n)] + ["w10"]
    strings = [z_string(lat.n, [q]) for q in range(lat.n)] + [z_string(lat.n, lat.path10)]
    if stab is not None:
        names.append("stab")
        strings.append(stab)
    return {"names": names, "strings": strings}


def to_device_string(lat: Lattice, s: str, width: int) -> str:
    out = ["I"] * width
    for i, p in enumerate(s):
        if p != "I":
            out[lat.phys[i]] = p
    return "".join(out)


# ---------------------------------------------------------------------------------------------- qiskit
def device_circuit(lat: Lattice, theta: float, k: int, width: int, fold: int = 1, measure: bool = False):
    """Device-width QuantumCircuit of k Floquet steps on lat.phys (no measurement for the Estimator). fold = 2m + 1
    gives the globally folded C (C†C)^m with barriers between segments (experiment 38's Sampler-side ZNE); measure=True
    adds a classical register 'c' of lat.n bits, clbit i = logical qubit i."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    if fold < 1 or fold % 2 == 0:
        raise ValueError("fold must be an odd positive integer")
    qr = QuantumRegister(width, "q")
    regs = [qr]
    if measure:
        cr = ClassicalRegister(lat.n, "c")
        regs.append(cr)
    qc = QuantumCircuit(*regs, name=f"{lat.name}_th{theta:.2f}_k{k}_f{fold}")
    body = ki_circuit(lat, theta, k).gates
    inv = [inverse_gate(g) for g in reversed(body)]
    P = lat.phys
    act = [qr[p] for p in P]

    def emit(gates):
        for g in gates:
            if g.name == "rzz":
                qc.rzz(g.params[0], qr[P[g.qubits[0]]], qr[P[g.qubits[1]]])
            elif g.name == "rx":
                qc.rx(g.params[0], qr[P[g.qubits[0]]])
            else:
                raise ValueError(g.name)
    emit(body)
    for _ in range((fold - 1) // 2):
        qc.barrier(act)
        emit(inv)
        qc.barrier(act)
        emit(body)
    if measure:
        qc.barrier(act)
        for i in range(lat.n):
            qc.measure(qr[P[i]], cr[i])
    return qc


def readout_cal_circuit(lat: Lattice, width: int, bit: int):
    """All lattice qubits prepared in |bit⟩ and measured (per-qubit readout flip rates for the Sampler arm)."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    qr, cr = QuantumRegister(width, "q"), ClassicalRegister(lat.n, "c")
    qc = QuantumCircuit(qr, cr, name=f"{lat.name}_ro{bit}")
    act = [qr[p] for p in lat.phys]
    if bit:
        for a in act:
            qc.x(a)
    qc.barrier(act)
    for i, a in enumerate(act):
        qc.measure(a, cr[i])
    return qc
