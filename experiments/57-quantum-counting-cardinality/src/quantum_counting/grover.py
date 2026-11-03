"""Grover operator, Grover-power circuits and the quantum-counting (QPE) circuit in qcore IR, plus
the exact two-dimensional (invariant-subspace) analytics used to extend query budgets.

Grover operator (standard sign): G = D O with O = I - 2 Pi_S (phase oracle) and D = 2|s><s| - I,
|s> = H^n |0>. On span{|bad>, |good>} G is a rotation by 2 theta, sin^2 theta = M / N, so

    P(good after G^k |s>) = sin^2((2k + 1) theta),   eigenvalues of G there: exp(+-2 i theta).

The IR diffusion H^n X^n MCZ X^n H^n equals -D; the sign is a global phase for uncontrolled use and is
fixed under control by a Z on the control qubit (controlled global phase), so the controlled
operator is exactly controlled-G.

Quantum counting (Brassard, Hoyer & Tapp 1998; Brassard, Hoyer, Mosca & Tapp 2002): QPE with t
counting qubits on G started from |s> = (e^{i theta}|psi+> + e^{-i theta}|psi->)/sqrt 2 returns k
with probability

    P(k) = 1/2 [ F_t(2^t w+ - k) + F_t(2^t w- - k) ],   w+ = theta/pi,  w- = 1 - theta/pi,
    F_t(d) = sin^2(pi d) / (4^t sin^2(pi d / 2^t))    (Fejer kernel, F_t(0) = 1),

and the estimate is M_hat = N sin^2(pi k / 2^t). These closed forms are *exact* for the circuits
built below (checked against aer statevectors in tests/ and at run time); run.py uses them to
reach t > 8 and Grover powers k >> 10 that a full statevector simulation would not need to repeat.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from qcore import Circuit

from .ir_ops import inverse_qft, mcz
from .oracles import Predicate


# ----------------------------------------------------------------------------- circuits
def apply_diffusion(c: Circuit, index, scratch, control: int | None = None) -> None:
    index = list(index)
    for q in index:
        c.h(q)
    for q in index:
        c.x(q)
    mcz(c, index + ([control] if control is not None else []), scratch)
    for q in index:
        c.x(q)
    for q in index:
        c.h(q)


def apply_grover(c: Circuit, pred: Predicate, index, scratch, control: int | None = None) -> None:
    """One application of G = D O (one oracle query). Controlled version is exactly controlled-G."""
    pred.apply_oracle(c, index, scratch, control)
    apply_diffusion(c, index, scratch, control)
    if control is not None:
        c.z(control)                     # IR diffusion is -D: undo the controlled global phase


@dataclass(frozen=True)
class GroverLayout:
    n: int
    index: tuple[int, ...]
    scratch: tuple[int, ...]
    n_qubits: int


def grover_layout(n: int) -> GroverLayout:
    """index qubits 0..n-1, then max(n - 3, 0) clean ancillas (largest uncontrolled MCZ: n qubits)."""
    s = max(n - 3, 0)
    return GroverLayout(n, tuple(range(n)), tuple(range(n, n + s)), n + s)


def grover_power_circuit(pred: Predicate, k: int) -> tuple[Circuit, GroverLayout]:
    """H^n then G^k on the index register (no measurement)."""
    lay = grover_layout(pred.n)
    c = Circuit(lay.n_qubits, name=f"grover_pow{k}")
    for q in lay.index:
        c.h(q)
    for _ in range(k):
        apply_grover(c, pred, lay.index, lay.scratch)
    return c, lay


def grover_operator_circuit(pred: Predicate, controlled: bool = False) -> Circuit:
    """Exactly one (controlled-)G, for gate accounting."""
    n = pred.n
    s = max(n - 2, 0) if controlled else max(n - 3, 0)
    nq = n + s + (1 if controlled else 0)
    c = Circuit(nq, name="cG" if controlled else "G")
    index = list(range(n))
    scratch = list(range(n, n + s))
    apply_grover(c, pred, index, scratch, control=(nq - 1) if controlled else None)
    return c


@dataclass(frozen=True)
class QPELayout:
    t: int
    n: int
    counting: tuple[int, ...]      # counting[0] = MSB of the readout k
    index: tuple[int, ...]
    scratch: tuple[int, ...]
    n_qubits: int


def qpe_layout(n: int, t: int) -> QPELayout:
    s = max(n - 2, 0)              # largest controlled MCZ acts on n + 1 qubits
    counting = tuple(range(t))
    index = tuple(range(t, t + n))
    scratch = tuple(range(t + n, t + n + s))
    return QPELayout(t, n, counting, index, scratch, t + n + s)


def qpe_counting_circuit(pred: Predicate, t: int) -> tuple[Circuit, QPELayout]:
    """Quantum counting circuit: H on counting + index, controlled-G^{2^j} from counting bit j
    (j = 0 is the least significant readout bit), inverse QFT. Uses 2^t - 1 controlled-G queries."""
    lay = qpe_layout(pred.n, t)
    c = Circuit(lay.n_qubits, name=f"qpe_count_t{t}")
    for q in lay.counting + lay.index:
        c.h(q)
    for j in range(t):
        ctrl = lay.counting[t - 1 - j]
        for _ in range(2 ** j):
            apply_grover(c, pred, lay.index, lay.scratch, control=ctrl)
    inverse_qft(c, lay.counting)
    return c, lay


def counting_register_distribution(probs: np.ndarray, lay: QPELayout) -> np.ndarray:
    """Marginal over the counting register (qubits 0..t-1, MSB first) of a full probability vector."""
    return probs.reshape(2 ** lay.t, -1).sum(axis=1)


def index_register_distribution(probs: np.ndarray, lay: GroverLayout) -> np.ndarray:
    return probs.reshape(2 ** lay.n, -1).sum(axis=1)


# ----------------------------------------------------------------------------- analytics
def grover_theta(M: int, N: int) -> float:
    return math.asin(math.sqrt(min(max(M / N, 0.0), 1.0)))


def p_good(k, M: int, N: int):
    """P(measured row satisfies the predicate) after G^k |s>."""
    th = grover_theta(M, N)
    return np.sin((2 * np.asarray(k) + 1) * th) ** 2


def fejer(d: np.ndarray, t: int) -> np.ndarray:
    T = 2 ** t
    d = np.asarray(d, dtype=float)
    den = np.sin(np.pi * d / T)
    out = np.empty_like(d)
    small = np.abs(den) < 1e-12
    out[small] = 1.0
    out[~small] = np.sin(np.pi * d[~small]) ** 2 / (T * T * den[~small] ** 2)
    return out


def qpe_distribution(t: int, M: int, N: int) -> np.ndarray:
    """Exact P(k), k = 0..2^t - 1, for the counting circuit above."""
    T = 2 ** t
    w = grover_theta(M, N) / math.pi
    k = np.arange(T)
    p = 0.5 * (fejer(T * w - k, t) + fejer(T * (1 - w) - k, t))
    return p / p.sum()


def mhat_from_k(k, t: int, N: int):
    return N * np.sin(np.pi * np.asarray(k) / 2 ** t) ** 2


def qpe_error_bound(t: int, M: int, N: int) -> float:
    """Brassard-Hoyer-Mosca-Tapp (2002) Thm 12 with k = 1: |M_hat - M| <= 2 pi sqrt(M (N - M)) / 2^t
    + pi^2 N / 4^t with probability >= 8 / pi^2."""
    T = 2 ** t
    return 2 * math.pi * math.sqrt(M * (N - M)) / T + math.pi ** 2 * N / T ** 2


def grover_restricted_unitary(pred: Predicate, backend) -> np.ndarray:
    """Matrix of the IR Grover circuit restricted to the index register with ancillas in |0>
    (columns from statevectors of |x>|0_anc>). Used for the eigenphase test (small n only)."""
    lay = grover_layout(pred.n)
    N = 2 ** pred.n
    S = 2 ** len(lay.scratch)
    U = np.zeros((N, N), dtype=complex)
    for x in range(N):
        c = Circuit(lay.n_qubits)
        for q in range(pred.n):
            if (x >> (pred.n - 1 - q)) & 1:
                c.x(q)
        apply_grover(c, pred, lay.index, lay.scratch)
        psi = backend.statevector(c).reshape(N, S)
        U[:, x] = psi[:, 0]
    return U
