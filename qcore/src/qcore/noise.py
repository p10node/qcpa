"""Noise models for the density-matrix backend.

A NoiseModel maps a gate to a list of Kraus operators applied *after* it, plus optional
readout error. Everything is expressed in the same qubit convention as the IR: qubit 0 is the
most significant index of the density matrix (big-endian), matching `qcore.backend`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .ir import Gate

_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)


def depolarizing(p: float, n_qubits: int = 1) -> list[np.ndarray]:
    """Depolarising channel: with probability p the state is replaced by the maximally mixed one.
    For n qubits: rho -> (1-p) rho + p/4^n sum_P P rho P over all 4^n Pauli strings."""
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1]")
    paulis = [_I, _X, _Y, _Z]
    if n_qubits == 1:
        ops = paulis
    elif n_qubits == 2:
        ops = [np.kron(a, b) for a in paulis for b in paulis]
    else:
        raise ValueError("depolarizing supports 1 or 2 qubits")
    d4 = len(ops)
    out = [np.sqrt(1 - p * (d4 - 1) / d4) * ops[0]]
    out += [np.sqrt(p / d4) * o for o in ops[1:]]
    return out


def amplitude_damping(gamma: float) -> list[np.ndarray]:
    """T1 relaxation towards |0>."""
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")
    return [np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex),
            np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)]


def phase_damping(lam: float) -> list[np.ndarray]:
    """Pure dephasing (T2 without T1)."""
    if not 0 <= lam <= 1:
        raise ValueError("lam must be in [0, 1]")
    return [np.array([[1, 0], [0, np.sqrt(1 - lam)]], dtype=complex),
            np.array([[0, 0], [0, np.sqrt(lam)]], dtype=complex)]


def bit_flip(p: float) -> list[np.ndarray]:
    return [np.sqrt(1 - p) * _I, np.sqrt(p) * _X]


def phase_flip(p: float) -> list[np.ndarray]:
    return [np.sqrt(1 - p) * _I, np.sqrt(p) * _Z]


def thermal_relaxation(t1: float, t2: float, gate_time: float) -> list[np.ndarray]:
    """Combined T1/T2 channel for a gate of duration `gate_time` (same units as t1, t2).
    Requires t2 <= 2 t1. Composition of amplitude damping (gamma) and pure dephasing."""
    if t2 > 2 * t1:
        raise ValueError("t2 must be <= 2 t1")
    gamma = 1 - np.exp(-gate_time / t1) if t1 > 0 else 0.0
    # total dephasing exp(-t/T2) = sqrt(1-gamma) * sqrt(1-lam)
    e2 = np.exp(-gate_time / t2) if t2 > 0 else 0.0
    lam = 0.0 if gamma >= 1 else max(0.0, 1 - (e2 ** 2) / (1 - gamma))
    ad = amplitude_damping(gamma)
    pd = phase_damping(lam)
    return [b @ a for a in ad for b in pd]


def kraus_is_cptp(kraus: list[np.ndarray], atol: float = 1e-9) -> bool:
    d = kraus[0].shape[0]
    s = sum(k.conj().T @ k for k in kraus)
    return bool(np.allclose(s, np.eye(d), atol=atol))


@dataclass
class NoiseModel:
    """Per-gate Kraus channels.

    one_qubit / two_qubit: default channels applied after every 1- / 2-qubit gate.
    per_gate: {gate_name: kraus} overrides.
    readout: probability of flipping each measured bit (symmetric) or (p01, p10).
    """
    one_qubit: list[np.ndarray] | None = None
    two_qubit: list[np.ndarray] | None = None
    per_gate: dict[str, list[np.ndarray]] = field(default_factory=dict)
    readout: float | tuple[float, float] = 0.0

    def __post_init__(self):
        for k in [self.one_qubit, self.two_qubit, *self.per_gate.values()]:
            if k is not None and not kraus_is_cptp(k):
                raise ValueError("Kraus operators are not trace preserving")

    def channel_for(self, gate: Gate) -> list[np.ndarray] | None:
        if gate.name in self.per_gate:
            return self.per_gate[gate.name]
        if gate.name in ("measure", "reset", "id"):
            return None
        if len(gate.qubits) == 1:
            return self.one_qubit
        if len(gate.qubits) == 2:
            return self.two_qubit
        return None

    @property
    def readout_probs(self) -> tuple[float, float]:
        if isinstance(self.readout, tuple):
            return self.readout
        return (float(self.readout), float(self.readout))

    @classmethod
    def depolarizing_model(cls, p1: float, p2: float | None = None, readout: float = 0.0) -> "NoiseModel":
        """The usual quick model: depolarising after every gate, optional readout error."""
        p2 = p1 * 10 if p2 is None else p2
        return cls(one_qubit=depolarizing(p1, 1), two_qubit=depolarizing(p2, 2), readout=readout)

    @classmethod
    def thermal_model(cls, t1: float, t2: float, gate_time_1q: float, gate_time_2q: float,
                      readout: float = 0.0) -> "NoiseModel":
        k1 = thermal_relaxation(t1, t2, gate_time_1q)
        k2_single = thermal_relaxation(t1, t2, gate_time_2q)
        # apply the single-qubit channel to both qubits of a 2-qubit gate
        k2 = [np.kron(a, b) for a in k2_single for b in k2_single]
        return cls(one_qubit=k1, two_qubit=k2, readout=readout)
