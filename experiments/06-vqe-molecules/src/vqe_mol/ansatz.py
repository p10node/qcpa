"""Variational ansaetze on the qcore IR: hardware-efficient and UCCSD-inspired.

Two families:

* `hardware_efficient(n, layers)` -- `layers` blocks of RY+RZ on every qubit
  followed by a CX ladder, plus a final RY+RZ layer.  2*n*(layers+1) parameters.
  Every parameter enters as exp(-i theta P / 2) with P a single Pauli, so the
  two-term parameter-shift rule is exact (`shift_orders == 1`).

* `uccsd(n, n_electrons)` -- first-order-Trotter UCCSD from the Hartree-Fock
  determinant.  One parameter per spin-conserving single and double excitation,
  each realised as a product of commuting Pauli exponentials.  The generator of
  one parameter has eigenvalues {0, +1, -1}, so the energy is a trigonometric
  polynomial of degree 2 and needs the four-term shift rule
  (`shift_orders == 2`).

Jordan-Wigner excitation operators (verified term by term against
`openfermion.transforms.jordan_wigner` in `tests/test_encoding.py`):

    a_a^ a_i - a_i^ a_a = i/2 [ Y_i Z..Z X_a - X_i Z..Z Y_a ]

    a_b^ a_a^ a_j a_i - h.c. = i/8 sum_k s_k P_k   (the eight-term decomposition)

with Z strings on the qubits strictly between i and j and strictly between a
and b.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from qcore import Circuit

# X/Y pattern on (i, j, a, b) -> sign, for the eight-term double excitation.
DOUBLE_PATTERNS: tuple[tuple[str, int], ...] = (
    ("XXXY", +1), ("XXYX", +1), ("XYYY", +1), ("YXYY", +1),
    ("XYXX", -1), ("YXXX", -1), ("YYXY", -1), ("YYYX", -1),
)


# ----------------------------------------------------------------- primitives
def hf_circuit(n_qubits: int, n_electrons: int) -> Circuit:
    """Hartree-Fock determinant |1...1 0...0>: X on the occupied spin-orbitals."""
    c = Circuit(n_qubits, name="hf")
    for q in range(n_electrons):
        c.x(q)
    return c


def pauli_exp(circuit: Circuit, pauli_string: str, theta: float) -> Circuit:
    """Append exp(-i theta P) for a tensor-product Pauli P given as an IXYZ string.

    Basis change H (for X) or Sdg-H (for Y) maps P onto Z on its support, a CX
    ladder maps Z...Z onto Z of the last qubit, RZ(2 theta) = exp(-i theta Z)
    applies the phase, then everything is uncomputed.
    """
    support = [q for q, p in enumerate(pauli_string) if p != "I"]
    if not support:
        return circuit
    for q in support:
        if pauli_string[q] == "X":
            circuit.h(q)
        elif pauli_string[q] == "Y":
            circuit.sdg(q)
            circuit.h(q)
    for a, b in zip(support, support[1:]):
        circuit.cx(a, b)
    circuit.rz(2.0 * float(theta), support[-1])
    for a, b in reversed(list(zip(support, support[1:]))):
        circuit.cx(a, b)
    for q in support:
        if pauli_string[q] == "X":
            circuit.h(q)
        elif pauli_string[q] == "Y":
            circuit.h(q)
            circuit.s(q)
    return circuit


def _z_string(n_qubits: int, *pairs: tuple[int, int]) -> list[str]:
    paulis = ["I"] * n_qubits
    for p, q in pairs:
        for k in range(min(p, q) + 1, max(p, q)):
            paulis[k] = "Z"
    return paulis


def single_excitation_terms(i: int, a: int, n_qubits: int) -> list[tuple[float, str]]:
    """Pauli decomposition of (a_a^ a_i - a_i^ a_a) / i: [(coef, pauli_string), ...]."""
    out = []
    for pattern, coef in ((("Y", "X"), +0.5), (("X", "Y"), -0.5)):
        paulis = _z_string(n_qubits, (i, a))
        paulis[i], paulis[a] = pattern
        out.append((coef, "".join(paulis)))
    return out


def double_excitation_terms(i: int, j: int, a: int, b: int, n_qubits: int) -> list[tuple[float, str]]:
    """Pauli decomposition of (a_b^ a_a^ a_j a_i - h.c.) / i: eight terms of weight 1/8."""
    out = []
    for pattern, sign in DOUBLE_PATTERNS:
        paulis = _z_string(n_qubits, (i, j), (a, b))
        paulis[i], paulis[j], paulis[a], paulis[b] = pattern
        out.append((sign / 8.0, "".join(paulis)))
    return out


def apply_excitation(circuit: Circuit, terms: Sequence[tuple[float, str]], theta: float) -> Circuit:
    """exp(theta * G) with G = i * sum_k coef_k P_k (all P_k mutually commuting)."""
    for coef, paulis in terms:
        pauli_exp(circuit, paulis, -float(theta) * coef)
    return circuit


# -------------------------------------------------------------------- ansaetze
@dataclass
class Ansatz:
    """A parameterised circuit family plus everything run.py needs to report it."""

    name: str
    n_qubits: int
    n_params: int
    build: Callable[[np.ndarray], Circuit]
    shift_orders: np.ndarray        # per-parameter number of shift-rule frequencies
    n_electrons: int = 0
    meta: dict = field(default_factory=dict)

    def __call__(self, theta) -> Circuit:
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (self.n_params,):
            raise ValueError(f"{self.name} takes {self.n_params} parameters, got {theta.shape}")
        return self.build(theta)

    def random_init(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(-np.pi, np.pi, size=self.n_params)

    def zero_init(self) -> np.ndarray:
        return np.zeros(self.n_params)

    def stats(self) -> dict:
        """Parameter count, depth and CX count of a representative circuit."""
        c = self(np.full(self.n_params, 0.1))
        ops = c.count_ops()
        return {"ansatz": self.name, "n_qubits": self.n_qubits, "n_params": self.n_params,
                "depth": c.depth, "n_cx": ops.get("cx", 0), "n_gates": len(c), **self.meta}


def hardware_efficient(n_qubits: int, layers: int, n_electrons: int = 0) -> Ansatz:
    """HF preparation, then `layers` x (RY+RZ on all qubits, CX ladder), then RY+RZ.

    Note on the zero initialisation: theta = 0 makes every rotation the identity
    but the CX ladders still act, so the state is the HF determinant pushed
    through them -- another computational-basis state, not |HF>.  Only the UCCSD
    ansatz starts exactly at Hartree-Fock.
    """
    n_params = 2 * n_qubits * (layers + 1)

    def build(theta: np.ndarray) -> Circuit:
        c = hf_circuit(n_qubits, n_electrons)
        c.name = f"hea-L{layers}"
        k = 0
        for _ in range(layers):
            for q in range(n_qubits):
                c.ry(float(theta[k]), q); k += 1
                c.rz(float(theta[k]), q); k += 1
            for q in range(n_qubits - 1):
                c.cx(q, q + 1)
        for q in range(n_qubits):
            c.ry(float(theta[k]), q); k += 1
            c.rz(float(theta[k]), q); k += 1
        return c

    return Ansatz(f"HEA-L{layers}", n_qubits, n_params, build, np.ones(n_params, dtype=int),
                  n_electrons, {"layers": layers})


def excitation_lists(n_qubits: int, n_electrons: int) -> tuple[list[tuple[int, int]], list[tuple[int, int, int, int]]]:
    """Spin-conserving singles and doubles out of the HF determinant.

    openfermion interleaves spins, so spin-orbital q has spin q % 2 and an
    excitation conserves S_z iff the spins match term by term.
    """
    occupied = list(range(n_electrons))
    virtual = list(range(n_electrons, n_qubits))
    singles = [(i, a) for i in occupied for a in virtual if i % 2 == a % 2]
    doubles = []
    for x, i in enumerate(occupied):
        for j in occupied[x + 1:]:
            for y, a in enumerate(virtual):
                for b in virtual[y + 1:]:
                    if sorted((i % 2, j % 2)) == sorted((a % 2, b % 2)):
                        doubles.append((i, j, a, b))
    return singles, doubles


def uccsd(n_qubits: int, n_electrons: int) -> Ansatz:
    """Single-Trotter-step UCCSD from |HF>; theta = 0 reproduces the HF state exactly."""
    singles, doubles = excitation_lists(n_qubits, n_electrons)
    single_terms = [single_excitation_terms(i, a, n_qubits) for i, a in singles]
    double_terms = [double_excitation_terms(i, j, a, b, n_qubits) for i, j, a, b in doubles]
    n_params = len(singles) + len(doubles)

    def build(theta: np.ndarray) -> Circuit:
        c = hf_circuit(n_qubits, n_electrons)
        c.name = "uccsd"
        for t, terms in zip(theta, single_terms):
            apply_excitation(c, terms, t)
        for t, terms in zip(theta[len(singles):], double_terms):
            apply_excitation(c, terms, t)
        return c

    return Ansatz("UCCSD", n_qubits, n_params, build, np.full(n_params, 2, dtype=int), n_electrons,
                  {"n_singles": len(singles), "n_doubles": len(doubles),
                   "singles": singles, "doubles": doubles})


def make_ansatz(kind: str, n_qubits: int, n_electrons: int) -> Ansatz:
    if kind.lower().startswith("hea"):
        return hardware_efficient(n_qubits, int(kind.split("-L")[1]), n_electrons)
    if kind.lower() == "uccsd":
        return uccsd(n_qubits, n_electrons)
    raise ValueError(f"unknown ansatz {kind!r}")
