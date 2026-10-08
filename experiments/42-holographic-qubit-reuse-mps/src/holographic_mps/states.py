"""Sequential-circuit (holographic) MPS definitions.

A state is a *step program*: a list of gates on k bond qubits (local indices 0 … k−1) and one physical qubit (local
index k) that starts every step in |0⟩, plus an *init program* on the bond register (applied once). Site i of the
chain is produced by running the step program, measuring the physical qubit in Z (bit s_i) and resetting it; the bond
register is never measured. The MPS tensor is

    A^s = (⟨s|_p ⊗ 1_bond) U_step (|0⟩_p ⊗ 1_bond),    χ = 2^k,

so P(s_1 … s_L) = ‖A^{s_L} ⋯ A^{s_1} |ψ_0⟩‖² with |ψ_0⟩ = U_init |0…0⟩ and the bond traced out at the end. The same
gate lists build the qiskit circuits (circuits.py), the exact contraction (mps.py) and the gate-by-gate noise model
(noise.py), so the three cannot drift apart.

Families used here (Z-basis statistics only):

* ``markov(θ, memory)`` (χ = 2). Step: Ry_b(θ), CX(b → p) [+ H_b before and after for memory = "x"]. The CX copies the
  bond's Z value onto p, so the A^s are rank one and the Z-basis distribution is a two-state Markov chain with flip
  probability sin²(θ/2): ⟨Z_i Z_{i+r}⟩ = cos^r θ, ⟨Z_i⟩ = −sin θ cos^{i−1} θ, ξ(θ) = −1/ln|cos θ|. θ = 0 is the GHZ
  state (ξ = ∞; init H_b), θ = π/2 a product state (ξ = 0). The two *memory bases* give the same ideal distribution
  but park the bond in a different basis during the ≈ 3 µs measure + reset window: Z-memory (bond in |s⟩) is hit
  only by bit flips / T1, X-memory (bond in H|s⟩ = |±⟩) by dephasing (T2, measurement-induced dephasing) as well.
  So GHZ-Z vs GHZ-X separates relaxation from dephasing per reuse on the same qubits. The Z-basis distribution of
  this family is a classical Markov chain: it is trivially sampled classically and is used as a ruler, not a claim.
* ``tfim_chi4(params)`` (χ = 4). Two bond qubits on either side of the physical qubit (star b0 – p – b1); step =
  1q rotations + CZ(b0,p), CZ(b1,p), CZ(b0,p), CZ(b1,p) with general rotations in between, parameters optimised
  (tfim.py) for the infinite-chain energy density of H = −Σ Z_i Z_{i+1} − g Σ X_i at g = 1.2. Rank-2 tensors: the
  Z-basis statistics depend on the bond coherences, so this state is sensitive to every bond error.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

Gate = tuple  # (name, qubits tuple, params tuple)


@dataclass
class StateSpec:
    name: str
    k: int                                   # bond qubits; χ = 2^k; physical qubit has local index k
    step: list                               # gates of one step
    init: list = field(default_factory=list)  # gates on the bond register, once at the start
    meta: dict = field(default_factory=dict)

    @property
    def chi(self) -> int:
        return 2 ** self.k

    @property
    def n_local(self) -> int:
        return self.k + 1

    def n_2q(self) -> int:
        return sum(1 for g in self.step if len(g[1]) == 2)


# ----------------------------------------------------------------------------- gate matrices
def ry(t):
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(t):
    return np.array([[np.exp(-0.5j * t), 0], [0, np.exp(0.5j * t)]], dtype=complex)


def rx(t):
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
CX = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)   # control = first qubit
CZ = np.diag([1, 1, 1, -1]).astype(complex)
SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)


def gate_matrix(name: str, params=()) -> np.ndarray:
    if name == "h":
        return H
    if name == "x":
        return X
    if name == "ry":
        return ry(params[0])
    if name == "rz":
        return rz(params[0])
    if name == "rx":
        return rx(params[0])
    if name == "cx":
        return CX
    if name == "cz":
        return CZ
    if name == "swap":
        return SWAP
    if name == "id2":                       # bookkeeping: a two-qubit slot with identity action (noise model only)
        return np.eye(4, dtype=complex)
    raise ValueError(f"unknown gate {name!r}")


def apply_gate(psi: np.ndarray, n: int, g: Gate) -> np.ndarray:
    """Apply gate g to psi of shape (2,)*n + extra (big-endian: local qubit 0 is the most significant)."""
    name, qs, ps = g[0], tuple(g[1]), tuple(g[2]) if len(g) > 2 else ()
    U = gate_matrix(name, ps)
    m = len(qs)
    Ut = U.reshape((2,) * (2 * m))
    psi = np.tensordot(Ut, psi, axes=(list(range(m, 2 * m)), list(qs)))
    # tensordot puts the gate's output axes first; move them back to positions qs
    return np.moveaxis(psi, list(range(m)), list(qs))


def unitary_of(gates: list, n: int) -> np.ndarray:
    U = np.eye(2 ** n, dtype=complex).reshape((2,) * n + (2 ** n,))
    for g in gates:
        U = apply_gate(U, n, g)
    return U.reshape(2 ** n, 2 ** n)


def step_unitary(spec: StateSpec) -> np.ndarray:
    return unitary_of(spec.step, spec.n_local)


def tensors(spec: StateSpec) -> np.ndarray:
    """A[s] (χ × χ), s ∈ {0, 1}: physical qubit is the least significant local qubit."""
    U = step_unitary(spec)
    chi = spec.chi
    A = np.zeros((2, chi, chi), dtype=complex)
    for s in (0, 1):
        A[s] = U[np.arange(chi) * 2 + s][:, np.arange(chi) * 2]
    return A


def init_state(spec: StateSpec) -> np.ndarray:
    psi = np.zeros(spec.chi, dtype=complex)
    psi[0] = 1
    if spec.init:
        psi = unitary_of(spec.init, spec.k) @ psi
    return psi


# ----------------------------------------------------------------------------- families
def theta_for_xi(xi: float) -> float:
    """θ with ξ(θ) = −1/ln cos θ = xi (Markov family)."""
    if math.isinf(xi):
        return 0.0
    if xi <= 0:
        return math.pi / 2
    return math.acos(math.exp(-1.0 / xi))


def xi_markov(theta: float) -> float:
    c = abs(math.cos(theta))
    if c >= 1 - 1e-15:
        return math.inf
    if c <= 1e-15:
        return 0.0
    return -1.0 / math.log(c)


def markov(theta: float, memory: str = "z", name: str | None = None) -> StateSpec:
    """χ = 2 Markov / GHZ family (module docstring). memory ∈ {"z", "x"}: basis the bond idles in between steps."""
    if memory not in ("z", "x"):
        raise ValueError("memory must be 'z' or 'x'")
    core = [("ry", (0,), (theta,))] if theta != 0 else []
    core.append(("cx", (0, 1), ()))
    if memory == "z":
        step, init = core, [("h", (0,), ())]
    else:
        step, init = [("h", (0,), ())] + core + [("h", (0,), ())], []
    nm = name or f"markov_t{theta:.4f}_{memory}"
    return StateSpec(nm, 1, step, init, meta={"family": "markov", "theta": float(theta), "memory": memory,
                                              "xi_exact": xi_markov(theta), "lambda_exact": math.cos(theta)})


def markov_exact_z(theta: float, L: int) -> np.ndarray:
    """Closed form ⟨Z_i⟩ = −sin θ cos^{i−1} θ, i = 1 … L."""
    return -math.sin(theta) * np.cos(theta) ** np.arange(L)


# χ = 4 TFIM ansatz: CZ sequence on the star b0 – p – b1 (local b0 = 0, b1 = 1, p = 2)
CHI4_CZ_SEQUENCE = [(0, 2), (1, 2), (0, 2), (1, 2)]


def chi4_n_params(cz_seq=CHI4_CZ_SEQUENCE) -> int:
    # before the first CZ: (rz ry rz) on b0, b1, ry on p (p starts in |0⟩, its first rz is a phase)  -> 3+3+1
    # after every CZ: (rz ry rz) on both of its qubits -> 6 per CZ
    return 7 + 6 * len(cz_seq)


def tfim_chi4(params, cz_seq=CHI4_CZ_SEQUENCE, name: str = "tfim_chi4", meta: dict | None = None) -> StateSpec:
    p = list(map(float, params))
    if len(p) != chi4_n_params(cz_seq):
        raise ValueError(f"expected {chi4_n_params(cz_seq)} parameters, got {len(p)}")
    it = iter(p)
    g: list = []

    def u3(q):
        g.extend([("rz", (q,), (next(it),)), ("ry", (q,), (next(it),)), ("rz", (q,), (next(it),))])

    u3(0)
    u3(1)
    g.append(("ry", (2,), (next(it),)))
    for a, b in cz_seq:
        g.append(("cz", (a, b), ()))
        u3(a)
        u3(b)
    return StateSpec(name, 2, g, [], meta={"family": "tfim_chi4", **(meta or {})})


def unitary_path_step(spec: StateSpec) -> list:
    """Step program of the no-reuse version on a path: the same gates followed by SWAP(bond, p), so the bond moves
    onto the fresh qubit and the emitted site stays behind (χ = 2 only)."""
    if spec.k != 1:
        raise ValueError("the path (unitary) version is implemented for χ = 2 only")
    return list(spec.step) + [("swap", (0, 1), ())]
