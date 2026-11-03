"""Quasi-probability decompositions (QPD) of non-local channels into products of local operations.

Conventions follow qcore: rzz(θ) = exp(−iθ/2 Z⊗Z), rz(φ) = exp(−iφ/2 Z), qubit 0 = most significant.

Gate cut of RZZ(θ) (Mitarai & Fujii, New J. Phys. 23, 023021 (2021), arXiv:1909.07534). With c = cos(θ/2),
s = sin(θ/2) and U = c·I − i s·Z⊗Z,

    U ρ U† = c² ρ + s² (Z⊗Z) ρ (Z⊗Z) + i c s (ρ Z⊗Z − Z⊗Z ρ).

The commutator term factorises over the two qubits: on one qubit i(σZ − Zσ) = S₊(σ) − S₋(σ) with
S± = rz(±π/2) channels, on the other {Z, σ}/2 = P₀σP₀ − P₁σP₁ =: M(σ), a Z measurement whose outcome m multiplies
the estimate by (−1)^m. Summing the two orientations (L ⊗ M + M ⊗ L) gives

    term   coef    left   right
    0      c²      I      I
    1      s²      Z      Z
    2     +cs      S₊     M
    3     −cs      S₋     M
    4     +cs      M      S₊
    5     −cs      M      S₋

with γ = Σ|coef| = c² + s² + 4|cs| = 1 + 2|sin θ| (3 for the CZ-equivalent θ = ±π/2).

Wire cut of the identity channel (Peng, Harrow, Ozols & Wu, PRL 125, 150504 (2020), arXiv:1904.00102):
ρ = ½ Σ_{P ∈ {I,X,Y,Z}} Tr(Pρ) P, with Tr(Pρ) measured upstream (sign = eigenvalue) and P = Σ_± ±|±_P⟩⟨±_P|
prepared downstream: eight terms of weight ±½, γ = 4.

Each local operation is a small qcore sub-circuit (one qubit) followed by an optional Z measurement whose outcome
contributes a ±1 sign; `measure=True` ops in the right/upstream position are what make the QPD non-trivial."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from qcore import Circuit
from qcore.ir import Gate, gate_matrix


@dataclass(frozen=True)
class LocalOp:
    """A one-qubit local operation: unitary sub-circuit `circuit` (on qubit 0), then an optional Z measurement whose
    outcome m contributes (−1)^m to the estimate. For a measurement in another basis the basis change is part of
    `circuit`. `prepare=True` marks a preparation op of a wire cut (acts on a fresh |0⟩)."""
    name: str
    circuit: Circuit = field(default_factory=lambda: Circuit(1), compare=False)
    measure: bool = False
    prepare: bool = False

    def unitary(self) -> np.ndarray:
        U = np.eye(2, dtype=complex)
        for g in self.circuit.gates:
            U = gate_matrix(g) @ U
        return U

    def kraus(self) -> list[tuple[int, np.ndarray]]:
        """Signed Kraus operators: the op acts as Σ_j sign_j K_j σ K_j†."""
        U = self.unitary()
        if not self.measure:
            return [(1, U)]
        P0 = np.diag([1.0, 0.0]).astype(complex)
        P1 = np.diag([0.0, 1.0]).astype(complex)
        return [(1, P0 @ U), (-1, P1 @ U)]


@dataclass(frozen=True)
class Term:
    coef: float
    left: LocalOp
    right: LocalOp


@dataclass
class QPD:
    """A QPD of one cut: list of terms; distinct local ops per side are indexed for the fragment simulator."""
    name: str
    terms: list[Term]
    theta: float | None = None

    def __post_init__(self):
        self.left_ops: list[LocalOp] = []
        self.right_ops: list[LocalOp] = []
        for t in self.terms:
            if t.left not in self.left_ops:
                self.left_ops.append(t.left)
            if t.right not in self.right_ops:
                self.right_ops.append(t.right)
        self.lidx = np.array([self.left_ops.index(t.left) for t in self.terms])
        self.ridx = np.array([self.right_ops.index(t.right) for t in self.terms])
        self.coefs = np.array([t.coef for t in self.terms], float)

    @property
    def gamma(self) -> float:
        return float(np.abs(self.coefs).sum())

    @property
    def probs(self) -> np.ndarray:
        return np.abs(self.coefs) / self.gamma

    @property
    def signs(self) -> np.ndarray:
        return np.sign(self.coefs).astype(float)

    def coupling(self, absolute: bool = False) -> np.ndarray:
        """W[l, r] = Σ_terms coef [left op = l][right op = r] (or |coef| if absolute)."""
        W = np.zeros((len(self.left_ops), len(self.right_ops)))
        for t, l, r in zip(self.coefs, self.lidx, self.ridx):
            W[l, r] += abs(t) if absolute else t
        return W


# ------------------------------------------------------------------------------------------------ local ops
OP_I = LocalOp("I")
OP_Z = LocalOp("Z", Circuit(1).z(0))
OP_SP = LocalOp("S+", Circuit(1).rz(math.pi / 2, 0))
OP_SM = LocalOp("S-", Circuit(1).rz(-math.pi / 2, 0))
OP_M = LocalOp("M", Circuit(1), measure=True)


def rzz_qpd(theta: float) -> QPD:
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    terms = [Term(c * c, OP_I, OP_I), Term(s * s, OP_Z, OP_Z),
             Term(c * s, OP_SP, OP_M), Term(-c * s, OP_SM, OP_M),
             Term(c * s, OP_M, OP_SP), Term(-c * s, OP_M, OP_SM)]
    return QPD(f"rzz({theta:.4f})", terms, theta)


def gamma_rzz(theta: float) -> float:
    return 1.0 + 2.0 * abs(math.sin(theta))


# measurement (upstream) and preparation (downstream) ops of the identity wire cut
MEAS = {"I": LocalOp("mI"),                                            # no measurement: Tr(ρ) = 1
        "X": LocalOp("mX", Circuit(1).h(0), measure=True),
        "Y": LocalOp("mY", Circuit(1).sdg(0).h(0), measure=True),
        "Z": LocalOp("mZ", Circuit(1), measure=True)}
PREP = {"0": LocalOp("p0", Circuit(1), prepare=True),
        "1": LocalOp("p1", Circuit(1).x(0), prepare=True),
        "+": LocalOp("p+", Circuit(1).h(0), prepare=True),
        "-": LocalOp("p-", Circuit(1).x(0).h(0), prepare=True),
        "+i": LocalOp("p+i", Circuit(1).h(0).s(0), prepare=True),
        "-i": LocalOp("p-i", Circuit(1).x(0).h(0).s(0), prepare=True)}


def wire_qpd() -> QPD:
    """Identity channel from the upstream fragment (right, measures) to the downstream fragment (left, prepares).
    Terms are stored as (coef, left = preparation, right = measurement)."""
    t = [Term(0.5, PREP["0"], MEAS["I"]), Term(0.5, PREP["1"], MEAS["I"]),
         Term(0.5, PREP["+"], MEAS["X"]), Term(-0.5, PREP["-"], MEAS["X"]),
         Term(0.5, PREP["+i"], MEAS["Y"]), Term(-0.5, PREP["-i"], MEAS["Y"]),
         Term(0.5, PREP["0"], MEAS["Z"]), Term(-0.5, PREP["1"], MEAS["Z"])]
    return QPD("wire", t)


# ------------------------------------------------------------------------------------------------ channel algebra
PAULI = {"I": np.eye(2, dtype=complex), "X": np.array([[0, 1], [1, 0]], dtype=complex),
         "Y": np.array([[0, -1j], [1j, 0]], dtype=complex), "Z": np.diag([1.0, -1.0]).astype(complex)}


def apply_local(op: LocalOp, rho: np.ndarray, which: int) -> np.ndarray:
    """Apply a signed local op to qubit `which` (0 = most significant) of a 2-qubit density operator."""
    out = np.zeros_like(rho)
    for sgn, K in op.kraus():
        KK = np.kron(K, np.eye(2)) if which == 0 else np.kron(np.eye(2), K)
        out += sgn * KK @ rho @ KK.conj().T
    return out


def qpd_channel(q: QPD, rho: np.ndarray) -> np.ndarray:
    """Σ_t coef_t (L_t ⊗ R_t)(ρ) for a gate QPD on 2 qubits (left = qubit 0)."""
    out = np.zeros_like(rho)
    for t in q.terms:
        out += t.coef * apply_local(t.right, apply_local(t.left, rho, 0), 1)
    return out


def unitary_channel(U: np.ndarray, rho: np.ndarray) -> np.ndarray:
    return U @ rho @ U.conj().T


def rzz_unitary(theta: float) -> np.ndarray:
    return gate_matrix(Gate("rzz", (0, 1), (theta,)))


def choi(channel, d: int = 4) -> np.ndarray:
    """Choi matrix Σ_ij |i⟩⟨j| ⊗ Φ(|i⟩⟨j|)."""
    J = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            E = np.zeros((d, d), dtype=complex); E[i, j] = 1.0
            J += np.kron(E, channel(E))
    return J


def pauli_basis_inputs(nq: int = 2) -> list[tuple[str, np.ndarray]]:
    """The 4^nq Pauli operators (as inputs a linear map is determined by)."""
    import itertools
    out = []
    for lab in itertools.product("IXYZ", repeat=nq):
        M = np.array([[1.0]], dtype=complex)
        for c in lab:
            M = np.kron(M, PAULI[c])
        out.append(("".join(lab), M))
    return out


def wire_channel(rho1: np.ndarray) -> np.ndarray:
    """Σ_t coef_t prep_t · Tr(meas_t-signed ρ): the QPD of the 1-qubit identity channel."""
    out = np.zeros((2, 2), dtype=complex)
    for t in wire_qpd().terms:
        val = 0.0
        for sgn, K in t.right.kraus():
            val += sgn * np.trace(K @ rho1 @ K.conj().T)
        psi = t.left.unitary()[:, 0]
        out += t.coef * val * np.outer(psi, psi.conj())
    return out
