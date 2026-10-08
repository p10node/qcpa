"""qiskit → Stim conversion for Clifford circuits, exact target bitstrings, and an optional per-gate noise hook.

Used twice: (1) the referee — Stim's tableau simulator gives the exact, deterministic outcome of every RB / mirror /
readout circuit (raises if an outcome is not deterministic); (2) the local twin rehearsal of the 156-qubit Clifford
circuits (twin.py), where the hook inserts the Pauli-twirled twin noise after each gate."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import stim

_ONE_Q = {"h": "H", "s": "S", "sdg": "S_DAG", "x": "X", "y": "Y", "z": "Z", "sx": "SQRT_X", "sxdg": "SQRT_X_DAG",
          "id": "I"}
_TWO_Q = {"cz": "CZ", "cx": "CX", "cy": "CY", "swap": "SWAP"}
_RZ = ["I", "S", "Z", "S_DAG"]
_SKIP = {"barrier", "delay"}


class NonClifford(ValueError):
    pass


def rz_name(theta: float) -> str:
    k = theta / (math.pi / 2)
    r = round(k)
    if abs(k - r) > 1e-6:
        raise NonClifford(f"rz({theta}) is not a Clifford")
    return _RZ[int(r) % 4]


def is_clifford_circuit(qc) -> bool:
    try:
        for inst in qc.data:
            nm = inst.operation.name
            if nm == "rz":
                rz_name(float(inst.operation.params[0]))
            elif nm not in _ONE_Q and nm not in _TWO_Q and nm not in _SKIP and nm != "measure":
                return False
        return True
    except NonClifford:
        return False


def to_stim(qc, noise: Callable[[str, tuple], list[tuple[str, tuple, tuple]]] | None = None,
            measure: bool = True) -> tuple[stim.Circuit, list[int]]:
    """Return (stim circuit, clbit index of every measurement record in order). Qubit index = qiskit qubit index.
    noise(name, qubits) → [(stim instruction, targets, args)] appended after the gate (rz is virtual: no hook)."""
    lines: list[str] = []
    rec_clbits: list[int] = []
    qi = {q: i for i, q in enumerate(qc.qubits)}
    ci = {c: i for i, c in enumerate(qc.clbits)}

    def add_noise(nm, qs):
        if noise is None:
            return
        for ins, targ, args in noise(nm, qs):
            a = "(" + ",".join(repr(float(x)) for x in args) + ")" if args else ""
            lines.append(f"{ins}{a} " + " ".join(map(str, targ)))

    for inst in qc.data:
        op = inst.operation
        nm = op.name
        qs = tuple(qi[q] for q in inst.qubits)
        if nm in _SKIP:
            if nm == "delay":
                add_noise(nm, qs)
            continue
        if nm == "measure":
            if measure:
                lines.append(f"M {qs[0]}")
                rec_clbits.append(ci[inst.clbits[0]])
            continue
        if nm == "rz":
            g = rz_name(float(op.params[0]))
            if g != "I":
                lines.append(f"{g} {qs[0]}")
            continue
        if nm in _ONE_Q:
            lines.append(f"{_ONE_Q[nm]} {qs[0]}")
            add_noise(nm, qs)
            continue
        if nm in _TWO_Q:
            lines.append(f"{_TWO_Q[nm]} {qs[0]} {qs[1]}")
            add_noise(nm, qs)
            continue
        raise NonClifford(f"gate {nm!r} not supported by the Stim conversion")
    return stim.Circuit("\n".join(lines)), rec_clbits


def exact_outcome(qc) -> str:
    """Deterministic ideal outcome of a Clifford circuit with terminal measurements, as a clbit-ordered string
    (s[k] = classical bit k). Raises if any measured bit is random."""
    body, _ = to_stim(qc, measure=False)
    sim = stim.TableauSimulator()
    sim.do_circuit(body)
    qi = {q: i for i, q in enumerate(qc.qubits)}
    ci = {c: i for i, c in enumerate(qc.clbits)}
    bits = ["?"] * qc.num_clbits
    for inst in qc.data:
        if inst.operation.name == "measure":
            z = sim.peek_z(qi[inst.qubits[0]])
            if z == 0:
                raise ValueError(f"measurement of qubit {qi[inst.qubits[0]]} is not deterministic")
            bits[ci[inst.clbits[0]]] = "0" if z > 0 else "1"
    return "".join(bits)


def sample(qc, shots: int, seed: int, noise=None) -> np.ndarray:
    """(shots, num_clbits) uint8 samples of a Clifford circuit through Stim (bits never measured stay 0)."""
    circ, rec = to_stim(qc, noise=noise)
    raw = circ.compile_sampler(seed=seed).sample(shots)
    out = np.zeros((shots, qc.num_clbits), dtype=np.uint8)
    out[:, rec] = raw
    return out
