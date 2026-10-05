"""Minimal gate-level IR shared by every provider adapter.

Design goals: tiny, serialisable, easy to convert. Not a full OpenQASM.
Gate names follow Qiskit conventions (lower-case). Parameters are floats (radians).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence
import json
import math

import numpy as np

# gate name -> (n_qubits, n_params)
GATE_SPEC: dict[str, tuple[int, int]] = {
    "id": (1, 0), "h": (1, 0), "x": (1, 0), "y": (1, 0), "z": (1, 0),
    "s": (1, 0), "sdg": (1, 0), "t": (1, 0), "tdg": (1, 0), "sx": (1, 0),
    "rx": (1, 1), "ry": (1, 1), "rz": (1, 1), "p": (1, 1), "u3": (1, 3),
    "cx": (2, 0), "cz": (2, 0), "cy": (2, 0), "swap": (2, 0),
    "crx": (2, 1), "cry": (2, 1), "crz": (2, 1), "cp": (2, 1),
    "rxx": (2, 1), "ryy": (2, 1), "rzz": (2, 1),
    "ccx": (3, 0), "cswap": (3, 0),
    "measure": (1, 0), "reset": (1, 0),
}
CLIFFORD_GATES = {"id", "h", "x", "y", "z", "s", "sdg", "sx", "cx", "cz", "cy", "swap", "measure", "reset"}


@dataclass(frozen=True, slots=True)
class Gate:
    name: str
    qubits: tuple[int, ...]
    params: tuple[float, ...] = ()

    def __post_init__(self):
        if self.name not in GATE_SPEC:
            raise ValueError(f"unknown gate {self.name!r}")
        nq, npar = GATE_SPEC[self.name]
        if len(self.qubits) != nq:
            raise ValueError(f"{self.name} expects {nq} qubits, got {self.qubits}")
        if len(self.params) != npar:
            raise ValueError(f"{self.name} expects {npar} params, got {self.params}")
        if len(set(self.qubits)) != len(self.qubits):
            raise ValueError(f"{self.name}: duplicate qubits {self.qubits}")

    @property
    def is_clifford(self) -> bool:
        if self.name in CLIFFORD_GATES:
            return True
        if self.name in ("rz", "p", "rx", "ry"):
            return math.isclose((self.params[0] / (math.pi / 2)) % 1, 0, abs_tol=1e-12) or \
                   math.isclose((self.params[0] / (math.pi / 2)) % 1, 1, abs_tol=1e-12)
        return False


class Circuit:
    """Ordered list of gates on `n_qubits` qubits. Fluent builder API."""

    def __init__(self, n_qubits: int, gates: Iterable[Gate] | None = None, name: str = "circuit"):
        if n_qubits <= 0:
            raise ValueError("n_qubits must be positive")
        self.n_qubits = int(n_qubits)
        self.gates: list[Gate] = list(gates or [])
        self.name = name

    # ------------------------------------------------------------ builder
    def add(self, name: str, *qubits: int, params: Sequence[float] = ()) -> "Circuit":
        for q in qubits:
            if not (0 <= q < self.n_qubits):
                raise IndexError(f"qubit {q} out of range for {self.n_qubits}-qubit circuit")
        self.gates.append(Gate(name, tuple(int(q) for q in qubits), tuple(float(p) for p in params)))
        return self

    def __getattr__(self, item: str):
        # dynamic gate methods: c.h(0), c.rx(theta, 0), c.cx(0,1) ...
        if item in GATE_SPEC:
            nq, npar = GATE_SPEC[item]

            def _g(*args):
                if len(args) != nq + npar:
                    raise TypeError(f"{item} takes {npar} param(s) then {nq} qubit(s)")
                params, qubits = args[:npar], args[npar:]
                return self.add(item, *qubits, params=params)
            return _g
        raise AttributeError(item)

    def measure_all(self) -> "Circuit":
        for q in range(self.n_qubits):
            self.add("measure", q)
        return self

    def barrier(self) -> "Circuit":  # no-op, kept for API parity
        return self

    def compose(self, other: "Circuit", qubits: Sequence[int] | None = None) -> "Circuit":
        qmap = list(range(other.n_qubits)) if qubits is None else list(qubits)
        for g in other.gates:
            self.add(g.name, *(qmap[q] for q in g.qubits), params=g.params)
        return self

    def copy(self) -> "Circuit":
        return Circuit(self.n_qubits, self.gates, self.name)

    # ------------------------------------------------------------ queries
    @property
    def measured_qubits(self) -> list[int]:
        return [g.qubits[0] for g in self.gates if g.name == "measure"]

    def without_measurements(self) -> "Circuit":
        return Circuit(self.n_qubits, (g for g in self.gates if g.name not in ("measure",)), self.name)

    @property
    def depth(self) -> int:
        layer = [0] * self.n_qubits
        for g in self.gates:
            if g.name == "measure":
                continue
            d = max(layer[q] for q in g.qubits) + 1
            for q in g.qubits:
                layer[q] = d
        return max(layer) if layer else 0

    @property
    def n_two_qubit_gates(self) -> int:
        return sum(1 for g in self.gates if len(g.qubits) >= 2)

    @property
    def is_clifford(self) -> bool:
        return all(g.is_clifford for g in self.gates)

    def count_ops(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for g in self.gates:
            out[g.name] = out.get(g.name, 0) + 1
        return out

    # ------------------------------------------------------------ serialisation
    def to_dict(self) -> dict:
        return {"n_qubits": self.n_qubits, "name": self.name,
                "gates": [[g.name, list(g.qubits), list(g.params)] for g in self.gates]}

    @classmethod
    def from_dict(cls, d: dict) -> "Circuit":
        return cls(d["n_qubits"], (Gate(n, tuple(q), tuple(p)) for n, q, p in d["gates"]), d.get("name", "circuit"))

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, s: str) -> "Circuit":
        return cls.from_dict(json.loads(s))

    def to_qasm2(self) -> str:
        """OpenQASM 2 export (subset). Useful as a last-resort interchange format."""
        lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{self.n_qubits}];"]
        nmeas = len(self.measured_qubits)
        if nmeas:
            lines.append(f"creg c[{nmeas}];")
        ci = 0
        for g in self.gates:
            if g.name == "measure":
                lines.append(f"measure q[{g.qubits[0]}] -> c[{ci}];"); ci += 1; continue
            if g.name == "reset":
                lines.append(f"reset q[{g.qubits[0]}];"); continue
            name = {"p": "u1", "cp": "cu1"}.get(g.name, g.name)
            par = f"({','.join(repr(p) for p in g.params)})" if g.params else ""
            lines.append(f"{name}{par} {','.join(f'q[{q}]' for q in g.qubits)};")
        return "\n".join(lines) + "\n"

    def __len__(self):
        return len(self.gates)

    def __repr__(self):
        return f"Circuit(n_qubits={self.n_qubits}, gates={len(self.gates)}, depth={self.depth})"


# ---------------------------------------------------------------- unitaries (for numpy backend + tests)
_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
_S = np.diag([1, 1j]).astype(complex)
_T = np.diag([1, np.exp(1j * math.pi / 4)]).astype(complex)
_SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex)


def _rot(P, th):
    return math.cos(th / 2) * np.eye(P.shape[0]) - 1j * math.sin(th / 2) * P


def _ctrl(U: np.ndarray, n_ctrl: int = 1) -> np.ndarray:
    k = U.shape[0]
    dim = (2 ** n_ctrl) * k
    M = np.eye(dim, dtype=complex)
    M[dim - k:, dim - k:] = U
    return M


def gate_matrix(g: Gate) -> np.ndarray:
    """Unitary of gate in big-endian order over g.qubits (first qubit = most significant)."""
    n, p = g.name, g.params
    if n == "id": return _I
    if n == "h": return _H
    if n == "x": return _X
    if n == "y": return _Y
    if n == "z": return _Z
    if n == "s": return _S
    if n == "sdg": return _S.conj().T
    if n == "t": return _T
    if n == "tdg": return _T.conj().T
    if n == "sx": return _SX
    if n == "rx": return _rot(_X, p[0])
    if n == "ry": return _rot(_Y, p[0])
    if n == "rz": return _rot(_Z, p[0])
    if n == "p": return np.diag([1, np.exp(1j * p[0])])
    if n == "u3":
        th, ph, la = p
        return np.array([[math.cos(th / 2), -np.exp(1j * la) * math.sin(th / 2)],
                         [np.exp(1j * ph) * math.sin(th / 2), np.exp(1j * (ph + la)) * math.cos(th / 2)]])
    if n == "cx": return _ctrl(_X)
    if n == "cy": return _ctrl(_Y)
    if n == "cz": return _ctrl(_Z)
    if n == "crx": return _ctrl(_rot(_X, p[0]))
    if n == "cry": return _ctrl(_rot(_Y, p[0]))
    if n == "crz": return _ctrl(_rot(_Z, p[0]))
    if n == "cp": return _ctrl(np.diag([1, np.exp(1j * p[0])]))
    if n == "swap": return np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    if n == "rxx": return _rot(np.kron(_X, _X), p[0])
    if n == "ryy": return _rot(np.kron(_Y, _Y), p[0])
    if n == "rzz": return _rot(np.kron(_Z, _Z), p[0])
    if n == "ccx": return _ctrl(_X, 2)
    if n == "cswap": return _ctrl(gate_matrix(Gate("swap", (0, 1))), 1)
    raise ValueError(f"no matrix for {n}")
