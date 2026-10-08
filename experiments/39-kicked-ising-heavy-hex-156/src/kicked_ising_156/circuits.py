"""The kicked-Ising Floquet circuit of Kim et al. (Nature 618, 500 (2023)) on a ChipGraph, in three forms.

Convention (identical to experiment 38's `circuits.kicked_ising_step`): rzz(φ) = exp(−iφ/2 Z⊗Z), rx(θ) = exp(−iθ/2 X);
one Floquet step U_F(θ_h) = [Π_q RX(θ_h)] · [Π_<ij> RZZ(−π/2)] — the RZZ layer first, written colour class by colour
class (three disjoint matchings, so the CZ-compiled layer is three CZ layers deep). θ_h = 0 leaves |0…0⟩ invariant and
θ_h = π/2 makes the step Clifford. Every circuit acts on |0…0⟩.

* qcore IR on the n logical qubits (`ki_circuit`) — the statevector / light-cone / sparse-Pauli / MPS referees;
* a qiskit circuit written directly on the device's physical qubits (`physical_circuit`), backend.num_qubits wide,
  ONE classical register "c" of n bits with bit i = logical qubit i, so the transpiler needs no routing and the
  harness's qubit-ordered counts are logical-qubit ordered; global folding C (C†C)^m with barriers between the
  segments so the compiler cannot cancel C†C (experiment 38's `folded_qiskit`);
* a Stim circuit for the Clifford angles (θ_h a multiple of π/2), optionally with a Pauli noise model.

Layers: a circuit is also described as a list of layers ("zz", φ) / ("x", θ) — the form the sparse Pauli dynamics
consumes; the inverse step is [("x", −θ), ("zz", +π/2)]."""
from __future__ import annotations

import math

from qcore import Circuit
from qcore.ir import Gate

from .device import ChipGraph

ZZ_ANGLE = -math.pi / 2


def step_layers(theta: float, zz: float = ZZ_ANGLE) -> list[tuple[str, float]]:
    return [("zz", zz), ("x", theta)]


def circuit_layers(theta: float, k: int, scale: int = 1, zz: float = ZZ_ANGLE) -> list[tuple[str, float]]:
    """C = step^k, folded to C (C†C)^m with scale = 2m + 1."""
    if scale < 1 or scale % 2 == 0:
        raise ValueError("scale must be an odd positive integer")
    fwd = step_layers(theta, zz) * k
    inv = [(kind, -ang) for kind, ang in reversed(fwd)]
    return fwd + (inv + fwd) * ((scale - 1) // 2)


def layers_to_circuit(cg: ChipGraph, layers, name: str = "ki") -> Circuit:
    c = Circuit(cg.n, name=name)
    for kind, ang in layers:
        if kind == "zz":
            for colour in cg.colours:
                for i, j in colour:
                    c.gates.append(Gate("rzz", (i, j), (float(ang),)))
        elif kind == "x":
            for q in range(cg.n):
                c.gates.append(Gate("rx", (q,), (float(ang),)))
        else:
            raise ValueError(kind)
    return c


def ki_circuit(cg: ChipGraph, theta: float, k: int, scale: int = 1) -> Circuit:
    return layers_to_circuit(cg, circuit_layers(theta, k, scale), f"ki_{cg.name}_th{theta:.3f}_k{k}_s{scale}")


# ---------------------------------------------------------------------- qiskit, on physical qubits
def physical_circuit(cg: ChipGraph, theta: float, k: int, scale: int = 1, n_device: int | None = None,
                     native_cz: bool = True):
    """native_cz: write RZZ(∓π/2) as its exact CZ form, RZZ(∓π/2) = e^{∓iπ/4} CZ · RZ(∓π/2) ⊗ RZ(∓π/2), so that every
    optimisation level compiles it to ONE CZ (at level 1 the transpiler turns a bare rzz(−π/2) into two CZ)."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    N = n_device or cg.n_device_qubits or (max(cg.phys) + 1)
    qr = QuantumRegister(N, "q")
    cr = ClassicalRegister(cg.n, "c")
    qc = QuantumCircuit(qr, cr, name=f"ki_th{theta:.3f}_k{k}_s{scale}")
    P = cg.phys

    def zz(phi, a, b):
        if native_cz:
            qc.cz(a, b)
            qc.rz(phi, a)
            qc.rz(phi, b)
        else:
            qc.rzz(phi, a, b)

    def body(sign: int):
        for _ in range(k):
            if sign > 0:
                for colour in cg.colours:
                    for i, j in colour:
                        zz(ZZ_ANGLE, P[i], P[j])
                for q in range(cg.n):
                    qc.rx(theta, P[q])
            else:
                for q in range(cg.n):
                    qc.rx(-theta, P[q])
                for colour in reversed(cg.colours):
                    for i, j in reversed(colour):
                        zz(-ZZ_ANGLE, P[i], P[j])

    body(+1)
    for _ in range((scale - 1) // 2):
        qc.barrier()
        body(-1)
        qc.barrier()
        body(+1)
    for q in range(cg.n):
        qc.measure(P[q], cr[q])
    return qc


# ---------------------------------------------------------------------- Stim (Clifford angles)
def _quarter_turns(angle: float) -> int:
    k = angle / (math.pi / 2)
    kr = round(k)
    if abs(k - kr) > 1e-9:
        raise ValueError(f"angle {angle} is not a multiple of π/2 (not Clifford)")
    return int(kr) % 4


_RX = {0: None, 1: "SQRT_X", 2: "X", 3: "SQRT_X_DAG"}
_RZZ = {0: None, 1: "SQRT_ZZ", 2: "ZZ", 3: "SQRT_ZZ_DAG"}           # rzz(π/2) = SQRT_ZZ, rzz(−π/2) = SQRT_ZZ_DAG


def is_clifford_angle(theta: float) -> bool:
    try:
        _quarter_turns(theta)
        return True
    except ValueError:
        return False


def stim_circuit(cg: ChipGraph, theta: float, k: int, scale: int = 1, noise=None, measure: bool = True):
    """Stim program for the (folded) circuit; `noise` = a `noise.PauliNoise` adds its channels (DEPOLARIZE2 after every
    RZZ, DEPOLARIZE1 after every RX, idle Pauli channels per CZ layer, X_ERROR before M)."""
    import stim
    lines = []
    for kind, ang in circuit_layers(theta, k, scale):
        if kind == "zz":
            g = _RZZ[_quarter_turns(ang)]
            for colour in cg.colours:
                if g is not None:
                    lines.append(g + " " + " ".join(f"{i} {j}" for i, j in colour))
                    if noise is not None:
                        lines.extend(noise.stim_after_zz_layer(colour))
                elif noise is not None:                    # identity layer still takes time on hardware? no: compiled away
                    pass
        else:
            g = _RX[_quarter_turns(ang)]
            if g is not None:
                lines.append(g + " " + " ".join(str(q) for q in range(cg.n)))
            if noise is not None:
                lines.extend(noise.stim_after_x_layer(ang))
    if measure:
        if noise is not None:
            lines.extend(noise.stim_before_measure())
        lines.append("M " + " ".join(str(q) for q in range(cg.n)))
    return stim.Circuit("\n".join(lines))
