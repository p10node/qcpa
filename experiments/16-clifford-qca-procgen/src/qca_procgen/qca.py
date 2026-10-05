"""Partitioned Clifford quantum cellular automata (QCA) on rings and tori.

A QCA here is a *partitioned* (Margolus) automaton:

    one time step = [layer of two-cell Clifford gates on the even pairs]
                    [layer of the same gate on the odd pairs]

in 1D, and row-even / row-odd / column-even / column-odd in 2D.  The update is
translation invariant (the same two-cell unitary everywhere), strictly local and
reversible, which is the standard definition of a partitioned QCA
(Schumacher & Werner, quant-ph/0405174; Farrelly, Quantum 4, 368 (2020)).

Because every gate is Clifford and the initial state is a product state, the
whole evolution stays in the stabilizer formalism and Stim samples it in
O(N * T) time (Gottesman-Knill).  This is a *classical* generator with
quantum-mechanical statistics, not a quantum speedup.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from qcore import Circuit

RULES: tuple[str, ...] = ("cz_h", "cx_s", "swap", "rand_clifford")

RULE_DOC = {
    "cz_h": "CZ(a,b) then H(a),H(b)  -- 'cluster-state-like', maximally entangling",
    "cx_s": "S(a),S(b) then CX(a,b)  -- CNOT automaton with a phase kick",
    "swap": "SWAP(a,b)               -- pure translation (control, no entanglement)",
    "rand_clifford": "random two-cell Clifford word, fixed per --rule-seed",
}

# single-cell Clifford generators (one IR gate each, "id" = skip)
_SQ_GATES = ("id", "h", "s", "sdg", "x", "sx")
_ENTANGLERS = ("cx", "xc", "cz", "swap")


@dataclass(frozen=True)
class CliffordWord:
    """A fixed two-cell Clifford gate: (C_a x C_b) . ENT . (C'_a x C'_b)."""
    pre_a: str
    pre_b: str
    ent: str
    post_a: str
    post_b: str

    def describe(self) -> str:
        return f"({self.pre_a}|{self.pre_b}) {self.ent} ({self.post_a}|{self.post_b})"


def random_clifford_word(rule_seed: int) -> CliffordWord:
    """Sample a two-cell Clifford *word* -- one single-cell Clifford generator on each
    cell, a random entangler, then one more generator each.  This is a uniform draw
    from a 6*6*4*6*6 = 5184-element word family, NOT uniform over the 11520 two-qubit
    Cliffords; it is fixed by `rule_seed` and reused for every pair and every step."""
    rng = np.random.default_rng(rule_seed)
    pick = lambda: _SQ_GATES[int(rng.integers(len(_SQ_GATES)))]
    return CliffordWord(pick(), pick(), _ENTANGLERS[int(rng.integers(len(_ENTANGLERS)))], pick(), pick())


def _apply_word(c: Circuit, w: CliffordWord, a: int, b: int) -> None:
    if w.pre_a != "id":
        c.add(w.pre_a, a)
    if w.pre_b != "id":
        c.add(w.pre_b, b)
    if w.ent == "cx":
        c.cx(a, b)
    elif w.ent == "xc":
        c.cx(b, a)
    elif w.ent == "cz":
        c.cz(a, b)
    else:
        c.swap(a, b)
    if w.post_a != "id":
        c.add(w.post_a, a)
    if w.post_b != "id":
        c.add(w.post_b, b)


def apply_pair(c: Circuit, rule: str, a: int, b: int, word: CliffordWord | None = None) -> None:
    """Apply the two-cell update of `rule` to cells (a, b)."""
    if rule == "cz_h":
        c.cz(a, b); c.h(a); c.h(b)
    elif rule == "cx_s":
        c.s(a); c.s(b); c.cx(a, b)
    elif rule == "swap":
        c.swap(a, b)
    elif rule == "rand_clifford":
        _apply_word(c, word or random_clifford_word(0), a, b)
    else:
        raise ValueError(f"unknown rule {rule!r}; known: {RULES}")


# ---------------------------------------------------------------- partitions
def pairs_1d(n: int, offset: int) -> list[tuple[int, int]]:
    """Margolus partition of a ring of n (even) cells. offset 0 -> (0,1)(2,3)...,
    offset 1 -> (1,2)(3,4)...(n-1,0)."""
    if n % 2:
        raise ValueError("n must be even for a Margolus partition of a ring")
    return [(i % n, (i + 1) % n) for i in range(offset, n + offset, 2)]


def pairs_2d(L: int, axis: int, offset: int) -> list[tuple[int, int]]:
    """Partition of an L x L torus; axis 0 pairs along rows, axis 1 along columns."""
    if L % 2:
        raise ValueError("L must be even")
    idx = lambda r, c: (r % L) * L + (c % L)
    out = []
    for k in range(L):
        for i in range(offset, L + offset, 2):
            if axis == 0:
                out.append((idx(k, i), idx(k, i + 1)))
            else:
                out.append((idx(i, k), idx(i + 1, k)))
    return out


# ---------------------------------------------------------------- seeds
def seed_bits(n: int, kind: str = "center", seed: int = 0, density: float = 0.25) -> np.ndarray:
    """Initial cell pattern: 1 = apply X to that cell."""
    b = np.zeros(n, dtype=np.uint8)
    if kind == "center":
        b[n // 2] = 1
    elif kind == "random":
        b[np.random.default_rng(seed).random(n) < density] = 1
    elif kind == "block":
        b[n // 4: n // 4 + max(1, n // 8)] = 1
    elif kind == "periodic":
        b[:: max(2, n // 16)] = 1
    elif kind == "empty":
        pass
    else:
        raise ValueError(f"unknown seed kind {kind!r}")
    return b


def h_pattern(n: int, density: float = 1.0, seed: int = 0) -> np.ndarray:
    """Which cells start in a |+-> superposition ("quantum content" of the seed).

    density = 0 -> computational-basis product state (the automaton is a classical
    reversible CA); density = 1 -> every cell in |+->.
    """
    if density >= 1.0:
        return np.ones(n, dtype=np.uint8)
    if density <= 0.0:
        return np.zeros(n, dtype=np.uint8)
    return (np.random.default_rng(seed + 90001).random(n) < density).astype(np.uint8)


# ---------------------------------------------------------------- circuits
def qca_body_1d(n: int, rule: str, steps: int, bits: np.ndarray, h_bits: np.ndarray | None = None,
                rule_seed: int = 0, t_layer: bool = False) -> Circuit:
    """Unmeasured 1D QCA circuit: state preparation + `steps` Margolus steps."""
    c = Circuit(n, name=f"qca1d-{rule}")
    for q in np.flatnonzero(bits):
        c.x(int(q))
    if h_bits is not None:
        for q in np.flatnonzero(h_bits):
            c.h(int(q))
    word = random_clifford_word(rule_seed) if rule == "rand_clifford" else None
    part = [pairs_1d(n, 0), pairs_1d(n, 1)]
    for _ in range(steps):
        for off in (0, 1):
            for a, b in part[off]:
                apply_pair(c, rule, a, b, word)
        if t_layer:                      # non-Clifford control (breaks Gottesman-Knill)
            for q in range(n):
                c.t(q)
    return c


def qca_body_2d(L: int, rule: str, steps: int, bits: np.ndarray, h_bits: np.ndarray | None = None,
                rule_seed: int = 0) -> Circuit:
    """Unmeasured 2D QCA circuit on an L x L torus (cell (r,c) -> qubit r*L+c)."""
    n = L * L
    c = Circuit(n, name=f"qca2d-{rule}")
    for q in np.flatnonzero(np.reshape(bits, -1)):
        c.x(int(q))
    if h_bits is not None:
        for q in np.flatnonzero(np.reshape(h_bits, -1)):
            c.h(int(q))
    word = random_clifford_word(rule_seed) if rule == "rand_clifford" else None
    part = [[pairs_2d(L, ax, off) for off in (0, 1)] for ax in (0, 1)]
    for _ in range(steps):
        for axis in (0, 1):
            for off in (0, 1):
                for a, b in part[axis][off]:
                    apply_pair(c, rule, a, b, word)
    return c


def with_measurement(body: Circuit, basis: str = "z") -> Circuit:
    """Append the measurement channel: Z basis, or X basis (H layer first)."""
    c = body.copy()
    if basis == "x":
        for q in range(c.n_qubits):
            c.h(q)
    elif basis != "z":
        raise ValueError("basis must be 'z' or 'x'")
    return c.measure_all()


def qca_circuit_1d(n, rule, steps, bits, h_bits=None, basis="z", rule_seed=0, t_layer=False) -> Circuit:
    return with_measurement(qca_body_1d(n, rule, steps, bits, h_bits, rule_seed, t_layer), basis)


def qca_circuit_2d(L, rule, steps, bits, h_bits=None, basis="z", rule_seed=0) -> Circuit:
    return with_measurement(qca_body_2d(L, rule, steps, bits, h_bits, rule_seed), basis)


# ---------------------------------------------------------------- sampling
def counts_to_field(counts: dict[str, int], n: int, shots: int) -> np.ndarray:
    """qcore counts (qubit-ordered bitstrings) -> (shots, n) uint8 array of cell values."""
    out = np.empty((shots, n), dtype=np.uint8)
    i = 0
    for k, v in counts.items():
        row = np.frombuffer(k.encode("ascii"), dtype=np.uint8) - ord("0")
        out[i:i + v] = row
        i += v
    if i != shots:
        raise RuntimeError(f"counts hold {i} shots, expected {shots}")
    return out


def sample_field(backend, circuit: Circuit, shots: int) -> np.ndarray:
    res = backend.run(circuit, shots=shots)
    return counts_to_field(res.counts, circuit.n_qubits, shots)


def spacetime_1d(backend, n: int, rule: str, steps: int, bits: np.ndarray,
                 h_bits: np.ndarray | None = None, basis: str = "z", rule_seed: int = 0) -> np.ndarray:
    """(steps+1, n) space-time diagram: row t is ONE shot of the QCA stopped after t steps.

    Rows are independent measurements of different circuits (measuring destroys the
    state, so a single trajectory is not available); this is the standard way to draw
    a quantum automaton's space-time diagram.
    """
    rows = []
    body = Circuit(n, name=f"qca1d-{rule}")
    for q in np.flatnonzero(bits):
        body.x(int(q))
    if h_bits is not None:
        for q in np.flatnonzero(h_bits):
            body.h(int(q))
    word = random_clifford_word(rule_seed) if rule == "rand_clifford" else None
    part = [pairs_1d(n, 0), pairs_1d(n, 1)]
    for t in range(steps + 1):
        if t:
            for off in (0, 1):
                for a, b in part[off]:
                    apply_pair(body, rule, a, b, word)
        rows.append(sample_field(backend, with_measurement(body, basis), 1)[0])
    return np.array(rows, dtype=np.uint8)


def exact_marginals(backend, body: Circuit, basis: str = "z") -> np.ndarray:
    """Exact per-cell P(outcome = 1) from a statevector backend (small n only)."""
    c = body.copy()
    if basis == "x":
        for q in range(c.n_qubits):
            c.h(q)
    p = backend.probabilities(c)
    n = c.n_qubits
    idx = np.arange(p.size)
    return np.array([p[((idx >> (n - 1 - q)) & 1) == 1].sum() for q in range(n)])


def swap_translation(bits: np.ndarray, steps: int) -> np.ndarray:
    """Closed form of the SWAP rule on a computational-basis seed.

    The Margolus partition splits the ring into two sublattices that move in
    opposite directions: a cell sitting on an even site is carried +2 sites per
    step, one on an odd site -2 sites per step.
    """
    b = np.asarray(bits)
    n = len(b)
    p = np.arange(n)
    out = np.empty(n, dtype=b.dtype)
    ev = p % 2 == 0
    out[ev] = b[(p[ev] - 2 * steps) % n]
    out[~ev] = b[(p[~ev] + 2 * steps) % n]
    return out
