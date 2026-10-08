"""The circuit family: random single-qubit Cliffords + CZ brickwork on a chain, Z measurements without reset.

Layer t = 1 … T (0-based ℓ = t − 1):
    1. a random single-qubit Clifford on every qubit (uniform over the 24, as an H/S word, see CLIFFORD_WORDS);
    2. CZ on the bonds (i, i+1) with i ≡ ℓ (mod 2) (open chain; `pbc=True` adds the bond (n−1, 0) on odd layers
       for even n — used only by the Stim context sweep, never on the device);
    3. a Z measurement of every qubit in the layer's measured set M_t (drawn once per circuit with probability p per
       qubit, fixed in the circuit — the device cannot draw at run time), outcome into classical register m{t}
       (bit i = i-th smallest qubit of M_t). No reset: the qubit continues from its post-measurement state.
After layer T every qubit is measured in Z into register `fin` (bit i = qubit i).

Common random numbers: for one (n, seed, realisation) the Clifford indices and the uniforms U[t, q] are drawn once on a
fixed T_DRAW × n grid; a circuit (p, T) takes the first T rows and measures where U < p. So the measured sets are
nested in p and the T series share their first layers — differences between points are differences in (p, T), not
in the random draw.

Joint record (the order of qcore.hwjob's item.joint): registers in declaration order m1 … mT (empty layers have no
register), then fin; each register qubit-ordered. Position j of the joint string ↔ spec.joint_layout()[j] = (t, q)
with t = 1 … T for mid-circuit outcomes and t = 0 for the final readout.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import stim

T_DRAW = 64          # rows of the common random-number grid (any T ≤ T_DRAW reuses the same draw)


# ----------------------------------------------------------------------------- the 24 single-qubit Cliffords
@lru_cache(maxsize=1)
def clifford_words() -> tuple[str, ...]:
    """The 24 single-qubit Cliffords (up to global phase) as shortest words over {H, S}, found by BFS in a fixed
    order (deterministic). Word "HS" means apply H, then S."""
    seen: dict[str, str] = {}
    frontier = [""]
    key = lambda w: str(stim.Tableau.from_circuit(stim.Circuit("\n".join(f"{g} 0" for g in w)) if w else stim.Circuit("I 0")))  # noqa: E731
    seen[key("")] = ""
    while frontier and len(seen) < 24:
        nxt = []
        for w in frontier:
            for g in "HS":
                w2 = w + g
                k = key(w2)
                if k not in seen:
                    seen[k] = w2
                    nxt.append(w2)
        frontier = nxt
    words = tuple(sorted(seen.values(), key=lambda w: (len(w), w)))
    assert len(words) == 24
    return words


CLIFFORD_WORDS = clifford_words()


# ----------------------------------------------------------------------------- spec
@dataclass(frozen=True, eq=False)
class Spec:
    n: int
    T: int
    p: float
    seed: int
    real: int
    cliff: np.ndarray        # (T, n) indices into CLIFFORD_WORDS
    meas: np.ndarray         # (T, n) bool: qubit measured after layer t
    pbc: bool = False

    @property
    def label(self) -> str:
        return f"n{self.n}_p{self.p:.2f}_T{self.T}_r{self.real}"

    def measured(self, t: int) -> list[int]:
        """Qubits measured after layer t (1-based)."""
        return [int(q) for q in np.flatnonzero(self.meas[t - 1])]

    def bonds(self, t: int) -> list[tuple[int, int]]:
        par = (t - 1) % 2
        b = [(i, i + 1) for i in range(par, self.n - 1, 2)]
        if self.pbc and self.n % 2 == 0 and par == 1 and self.n > 2:
            b.append((self.n - 1, 0))
        return b

    @property
    def n_mid(self) -> int:
        return int(self.meas.sum())

    @property
    def n_meas_layers(self) -> int:
        return int(self.meas.any(axis=1).sum())

    @property
    def n_cz(self) -> int:
        return sum(len(self.bonds(t)) for t in range(1, self.T + 1))

    def registers(self) -> list[tuple[str, list[int]]]:
        regs = [(f"m{t}", self.measured(t)) for t in range(1, self.T + 1) if self.meas[t - 1].any()]
        regs.append(("fin", list(range(self.n))))
        return regs

    def joint_layout(self) -> list[tuple[int, int]]:
        out = []
        for name, qs in self.registers():
            t = 0 if name == "fin" else int(name[1:])
            out += [(t, q) for q in qs]
        return out

    @property
    def M(self) -> int:
        return self.n_mid + self.n


def make_spec(n: int, p: float, T: int, seed: int = 0, real: int = 0, pbc: bool = False) -> Spec:
    if T > T_DRAW:
        rng = np.random.default_rng([seed, 49, n, real, T])        # beyond the shared grid: own draw
        cl, U = rng.integers(0, 24, size=(T, n)), rng.random((T, n))
    else:
        cl, U = _grid(n, seed, real)
    return Spec(n=n, T=T, p=float(p), seed=seed, real=real, cliff=cl[:T].copy(), meas=(U[:T] < p), pbc=pbc)


@lru_cache(maxsize=256)
def _grid(n: int, seed: int, real: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng([seed, 49, n, real])
    return rng.integers(0, 24, size=(T_DRAW, n)), rng.random((T_DRAW, n))


# ----------------------------------------------------------------------------- Stim
def _clifford_layer_lines(cliff_row: np.ndarray, qubits: list[int] | None = None) -> list[str]:
    qubits = list(range(len(cliff_row))) if qubits is None else qubits
    words = [CLIFFORD_WORDS[int(c)] for c in cliff_row]
    L = max((len(w) for w in words), default=0)
    lines = []
    for k in range(L):
        for g in "HS":
            tg = [qubits[i] for i, w in enumerate(words) if len(w) > k and w[k] == g]
            if tg:
                lines.append(f"{g} " + " ".join(map(str, tg)))
    return lines


def clifford_layer_stim(cliff_row: np.ndarray, qubits: list[int] | None = None) -> stim.Circuit:
    """One layer of single-qubit Cliffords, batched by word position (gates on different qubits commute)."""
    return stim.Circuit("\n".join(_clifford_layer_lines(cliff_row, qubits)))


def _layer_lines(spec: Spec, t: int) -> list[str]:
    lines = _clifford_layer_lines(spec.cliff[t - 1])
    b = spec.bonds(t)
    if b:
        lines.append("CZ " + " ".join(str(q) for e in b for q in e))
    return lines


def layer_unitary_stim(spec: Spec, t: int) -> stim.Circuit:
    return stim.Circuit("\n".join(_layer_lines(spec, t)))


def to_stim(spec: Spec, final: bool = True) -> stim.Circuit:
    """Noiseless Stim circuit; its measurement record is the joint record (same order). final=False omits the final
    readout (the monitored state after layer T). Built as one text and parsed once (concatenating per-layer circuits
    is quadratic in T)."""
    lines: list[str] = []
    for t in range(1, spec.T + 1):
        lines += _layer_lines(spec, t)
        ms = spec.measured(t)
        if ms:
            lines.append("M " + " ".join(map(str, ms)))
    if final:
        lines.append("M " + " ".join(map(str, range(spec.n))))
    return stim.Circuit("\n".join(lines))


# ----------------------------------------------------------------------------- qiskit
def to_qiskit(spec: Spec, phys: list[int] | None = None, num_qubits: int | None = None, barriers: bool = True):
    """Dynamic qiskit circuit. With `phys` the chain qubit i sits on physical qubit phys[i] of a `num_qubits`-wide
    circuit (laid out by hand; qcore.hwjob then pins the trivial layout). Barriers around every measurement layer keep
    the transpiler from dropping the CZ layer in front of a measurement or reordering across layers."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    phys = list(range(spec.n)) if phys is None else list(phys)
    nq = num_qubits or (max(phys) + 1)
    regs = {name: ClassicalRegister(len(qs), name) for name, qs in spec.registers()}
    qc = QuantumCircuit(QuantumRegister(nq, "q"), *regs.values(), name=spec.label)
    gate = {"H": qc.h, "S": qc.s}
    for t in range(1, spec.T + 1):
        for i, c in enumerate(spec.cliff[t - 1]):
            for g in CLIFFORD_WORDS[int(c)]:
                gate[g](phys[i])
        for a, b in spec.bonds(t):
            qc.cz(phys[a], phys[b])
        ms = spec.measured(t)
        if ms:
            if barriers:
                qc.barrier([phys[i] for i in range(spec.n)])
            for k, q in enumerate(ms):
                qc.measure(phys[q], regs[f"m{t}"][k])
            if barriers:
                qc.barrier([phys[i] for i in range(spec.n)])
    if barriers:
        qc.barrier([phys[i] for i in range(spec.n)])
    for i in range(spec.n):
        qc.measure(phys[i], regs["fin"][i])
    return qc
