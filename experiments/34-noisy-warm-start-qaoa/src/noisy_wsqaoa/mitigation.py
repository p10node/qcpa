"""Error mitigation on the qcore IR: zero-noise extrapolation by global unitary folding (Giurgica-Tiron et al.,
arXiv:2005.10921; Temme, Bravyi, Gambetta PRL 119, 180509 (2017); Li & Benjamin PRX 7, 021050 (2017)) and
readout-error inversion with a tensor-product confusion matrix."""
from __future__ import annotations
import math
import numpy as np

from qcore import Circuit
from qcore.ir import Gate

SELF_INVERSE = {"id", "h", "x", "y", "z", "cx", "cz", "cy", "swap", "ccx", "cswap"}
NEGATE_ANGLE = {"rx", "ry", "rz", "p", "crx", "cry", "crz", "cp", "rxx", "ryy", "rzz"}
DAGGER = {"s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t"}


def inverse_gate(g: Gate) -> Gate:
    """Exact inverse on the IR (up to a global phase only for sx, which has no dagger in the IR: sx = e^{i pi/4} RX(pi/2),
    so sx^dagger = RX(-pi/2) up to a phase that does not affect density matrices or probabilities)."""
    if g.name in SELF_INVERSE:
        return g
    if g.name in NEGATE_ANGLE:
        return Gate(g.name, g.qubits, (-g.params[0],))
    if g.name in DAGGER:
        return Gate(DAGGER[g.name], g.qubits)
    if g.name == "sx":
        return Gate("rx", g.qubits, (-math.pi / 2,))
    if g.name == "u3":
        th, ph, la = g.params
        return Gate("u3", g.qubits, (-th, -la, -ph))
    raise ValueError(f"cannot invert {g.name!r} (measure/reset are not unitary)")


def inverse_circuit(c: Circuit) -> Circuit:
    """C^dagger: gates in reverse order, each inverted. Measurements are not allowed."""
    return Circuit(c.n_qubits, [inverse_gate(g) for g in reversed(c.gates)], c.name + "_dg")


def fold_global(c: Circuit, scale: int) -> Circuit:
    """Global unitary folding C -> C (C^dagger C)^k with scale = 2k + 1 (odd integers 1, 3, 5, ...).
    Under a gate-local noise model the folded circuit has `scale` times as many noisy gates and the same ideal unitary."""
    if scale < 1 or scale % 2 == 0:
        raise ValueError("scale factor must be an odd positive integer")
    k = (scale - 1) // 2
    body, inv = list(c.without_measurements().gates), list(inverse_circuit(c.without_measurements()).gates)
    return Circuit(c.n_qubits, body + (inv + body) * k, f"{c.name}_fold{scale}")


def zne_weights(scales, method: str) -> np.ndarray:
    """Linear weights w with E(0) ~= sum_i w_i E(scale_i).
    'linear': least-squares straight line through all points, evaluated at 0.
    'richardson': the degree-(m-1) polynomial through the m points (Lagrange), evaluated at 0."""
    s = np.asarray(scales, float)
    if method == "richardson":
        return np.array([np.prod([(0 - sj) / (si - sj) for j, sj in enumerate(s) if j != i]) for i, si in enumerate(s)])
    if method == "linear":
        X = np.vstack([np.ones_like(s), s]).T
        return np.linalg.pinv(X)[0]                       # intercept row of the least-squares solution
    raise ValueError(method)


def zne(values, scales, method: str) -> float:
    return float(zne_weights(scales, method) @ np.asarray(values, float))


# ---------------------------------------------------------------- readout
def confusion_matrix(p01: float, p10: float) -> np.ndarray:
    """M[measured, true]: P(read 1 | true 0) = p01, P(read 0 | true 1) = p10."""
    return np.array([[1 - p01, p10], [p01, 1 - p10]])


def apply_per_qubit(prob: np.ndarray, M: np.ndarray, n: int) -> np.ndarray:
    """(M (x) M (x) ... (x) M) prob for a big-endian probability vector, without forming the 2^n x 2^n matrix."""
    t = np.asarray(prob, float).reshape([2] * n)
    for q in range(n):
        t = np.moveaxis(np.tensordot(M, t, axes=([1], [q])), 0, q)
    return t.reshape(-1)


def apply_readout(prob: np.ndarray, p01: float, p10: float, n: int) -> np.ndarray:
    return apply_per_qubit(prob, confusion_matrix(p01, p10), n)


def invert_readout(prob: np.ndarray, p01: float, p10: float, n: int, clip: bool = True) -> np.ndarray:
    """Apply (M^{-1})^{(x) n}; with clip=True negative quasi-probabilities are set to 0 and the result renormalised."""
    q = apply_per_qubit(prob, np.linalg.inv(confusion_matrix(p01, p10)), n)
    if clip:
        q = np.clip(q, 0, None); s = q.sum()
        q = q / s if s > 0 else q
    return q


def sample_distribution(prob: np.ndarray, shots: int, rng: np.random.Generator) -> np.ndarray:
    """Empirical distribution of `shots` draws from `prob` (same length vector)."""
    p = np.clip(prob, 0, None); p = p / p.sum()
    return rng.multinomial(shots, p) / shots
