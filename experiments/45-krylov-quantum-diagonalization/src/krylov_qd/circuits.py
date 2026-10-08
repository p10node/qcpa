"""Trotterised time evolution U(t_j)|ψ0⟩, t_j = j·dt, as qcore circuits (no ancilla, no controlled unitaries).

Gate conventions (qcore = qiskit): rxx(θ) = exp(−iθ/2 X⊗X), rzz(θ) = exp(−iθ/2 Z⊗Z), rx(θ) = exp(−iθ/2 X).
  XXZ bond   exp(−iτJ(XX + YY + ΔZZ)) = rxx(2Jτ) ryy(2Jτ) rzz(2JΔτ)   (the three commute; transpiles to 3 CZ)
  TFIM       exp(+iτJ ZZ) = rzz(−2Jτ) (2 CZ, or one fractional RZZ),  exp(+iτh X) = rx(−2hτ)
Second-order (Strang) step with commuting layers L_1 … L_k (XXZ: the k edge colours, k = 2 on a chain; TFIM: the X
layer and the ZZ layer): S(dt) = L_1(dt/2) … L_{k−1}(dt/2) L_k(dt) L_{k−1}(dt/2) … L_1(dt/2). Consecutive steps merge
their boundary half-layers (L_1(dt/2) L_1(dt/2) = L_1(dt) exactly), so j steps cost (j + 1) L_1 layers and j L_k layers.
Initial states: "neel" = X on the second colour class of the bipartition (|0101…⟩ on a chain, weight n/2), "zero" = |0…0⟩, "plus" = H on every qubit."""
from __future__ import annotations

import numpy as np

from qcore import Circuit

from .models import SpinModel, bipartition, edge_colouring, neel_config


def layers(model: SpinModel) -> list[list[tuple[str, tuple[int, ...], float]]]:
    """Commuting layers as lists of (kind, qubits, rate) with exp(−iτ·rate·P) per term kind."""
    if model.kind == "xxz":
        return [[("xxz", e, model.J) for e in col] for col in edge_colouring(model.n, model.edges)]
    zz = [("zz", e, model.J) for col in edge_colouring(model.n, model.edges) for e in col]   # colour-ordered: depth 2–3
    return [[("x", (q,), model.h) for q in range(model.n)], zz]


def _apply(c: Circuit, layer, tau: float, model: SpinModel) -> None:
    for kind, qs, rate in layer:
        if kind == "xxz":
            i, j = qs
            c.rxx(2 * rate * tau, i, j)
            c.ryy(2 * rate * tau, i, j)
            c.rzz(2 * rate * model.delta * tau, i, j)
        elif kind == "zz":
            c.rzz(-2 * rate * tau, *qs)
        else:
            c.rx(-2 * rate * tau, *qs)


def prepare(model: SpinModel, psi0: str) -> Circuit:
    c = Circuit(model.n, name=f"psi0_{psi0}")
    if psi0 == "neel":
        for q, col in enumerate(bipartition(model.n, model.edges)):
            if col:
                c.x(q)
    elif psi0 == "plus":
        for q in range(model.n):
            c.h(q)
    elif psi0 != "zero":
        raise ValueError(psi0)
    return c


def initial_config(model: SpinModel, psi0: str) -> int | None:
    """The single configuration of a product initial state in the Z basis (None for |+…+⟩)."""
    if psi0 == "neel":
        return neel_config(model)
    if psi0 == "zero":
        return 0
    return None


def step_sequence(k: int) -> list[tuple[int, float]]:
    if k == 1:
        return [(0, 1.0)]
    return [(i, 0.5) for i in range(k - 1)] + [(k - 1, 1.0)] + [(i, 0.5) for i in reversed(range(k - 1))]


def merged_sequence(k: int, steps: int) -> list[tuple[int, float]]:
    seq: list[tuple[int, float]] = []
    for _ in range(steps):
        for li, w in step_sequence(k):
            if seq and seq[-1][0] == li:
                seq[-1] = (li, seq[-1][1] + w)
            else:
                seq.append((li, w))
    return seq


def trotter_circuit(model: SpinModel, psi0: str, dt: float, steps: int, merge: bool = True) -> Circuit:
    """|ψ0⟩ then `steps` second-order Trotter steps of size dt (no measurement)."""
    L = layers(model)
    c = prepare(model, psi0)
    c.name = f"{model.label}_{psi0}_dt{dt:g}_j{steps}"
    seq = merged_sequence(len(L), steps) if merge else [s for _ in range(steps) for s in step_sequence(len(L))]
    for li, w in seq:
        _apply(c, L[li], w * dt, model)
    return c


def step_circuit(model: SpinModel, dt: float) -> Circuit:
    c = Circuit(model.n, name="step")
    L = layers(model)
    for li, w in step_sequence(len(L)):
        _apply(c, L[li], w * dt, model)
    return c


def logical_cz_count(c: Circuit, fractional: bool = False) -> int:
    """CZ count after synthesis: an XXZ bond (rxx, ryy, rzz on one pair) = 3 CZ; a lone rzz = 2 CZ (1 RZZ if fractional)."""
    ops = c.count_ops()
    nxx = ops.get("rxx", 0)
    return 3 * nxx + (ops.get("rzz", 0) - nxx) * (1 if fractional else 2)


# ---------------------------------------------------------------------- device embedding
_QK = {"rxx": "rxx", "ryy": "ryy", "rzz": "rzz", "rx": "rx", "x": "x", "h": "h", "ry": "ry", "rz": "rz"}


def to_device(c: Circuit, path: list[int], num_qubits: int, measure: bool = True, creg: str = "c"):
    """qiskit QuantumCircuit as wide as the device, logical qubit q on physical qubit path[q]; classical bit k = path[k]
    (so the harness's qubit-ordered counts have s[k] = chain site k)."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    if len(path) != c.n_qubits or len(set(path)) != len(path):
        raise ValueError("path must list one distinct physical qubit per logical qubit")
    qr = QuantumRegister(num_qubits, "q")
    if measure:
        cr = ClassicalRegister(c.n_qubits, creg)
        qc = QuantumCircuit(qr, cr, name=c.name)
    else:
        qc = QuantumCircuit(qr, name=c.name)
    for g in c.gates:
        if g.name == "measure":
            continue
        getattr(qc, _QK[g.name])(*g.params, *[path[q] for q in g.qubits])
    if measure:
        for k, p in enumerate(path):
            qc.measure(p, cr[k])
    return qc


# ---------------------------------------------------------------------- noiseless Trotter states
def trotter_states_sv(model: SpinModel, psi0: str, dt: float, D: int, backend) -> list:
    """Statevectors after j = 0 … D steps through a qcore backend (exactly the circuits the device runs)."""
    from .states import DenseState
    out = []
    for j in range(D + 1):
        psi = backend.statevector(trotter_circuit(model, psi0, dt, j))
        out.append(DenseState.from_statevector(psi, tol=1e-16))
    return out


def trotter_states_mps(model: SpinModel, psi0: str, dt: float, D: int, chi: int = 64, cutoff: float = 1e-10):
    """MPS (quimb CircuitMPS, max bond chi) after j = 0 … D steps; returns states and the per-step fidelity estimate
    (product of truncation fidelities, quimb's `fidelity_estimate`)."""
    import quimb.tensor as qtn
    from qcore.providers.quimb_tn import _NAMES

    from .states import MPSState
    circ = qtn.CircuitMPS(model.n, max_bond=chi, cutoff=cutoff)

    def apply(c: Circuit):
        for g in c.gates:
            circ.apply_gate(_NAMES[g.name], *g.params, *g.qubits)

    apply(prepare(model, psi0))
    states, fid, bonds = [MPSState.from_quimb(circ.psi)], [1.0], [int(circ.psi.max_bond())]
    st = step_circuit(model, dt)
    for _ in range(D):
        apply(st)
        states.append(MPSState.from_quimb(circ.psi))
        fid.append(float(circ.fidelity_estimate()))
        bonds.append(int(circ.psi.max_bond()))
    return states, {"chi": chi, "cutoff": cutoff, "fidelity_estimate": fid, "max_bond": bonds}
