"""The three verifiable circuit families on a heavy-hex region (experiment 36's conventions, see `circuits.py`).

A circuit is an op list (time order) over physical-qubit labels:
    ("u3", q, (theta, phi, lam)) | ("cz", a, b) | ("x"|"y"|"z"|"h"|"s"|"sdg"|"t", q) | ("barrier",)
exported to a full-width qiskit circuit (the device job), a compact qcore Circuit (statevector referee) or a Stim
circuit (Clifford referee). A cycle = one single-qubit layer on every region qubit + one CZ layer on the region edges
of colour (cycle mod 3) of the chip's 3-edge-colouring; depth d = d cycles + a final single-qubit layer (experiment 36).

A  mirror:  U (Haar SU(2) brickwork, d cycles) | barrier | random Pauli layer P | barrier | Ũ, the Pauli-frame
            quasi-inverse of U (Proctor et al., Nat. Phys. 18, 75 (2022)): the frame F starts at P, each inverse
            single-qubit gate is G̃ = F G† F, the CZ layers of U are replayed in reverse order and F is pushed through
            each of them (CZ maps Paulis to Paulis). Then Ũ P U = F_final, so the ideal output is the bitstring
            t_q = [F_final(q) ∈ {X, Y}] at any n, computed in O(n d). Ũ is not the literal inverse (its 1q gates differ
            from G† by Pauli conjugations), so the compiler cannot cancel it against U even without the barriers.
B  patch:   the same forward brickwork with every CZ whose ends lie in different 20-qubit patches removed; the output
            is the product of independent patch distributions, each exact from a 2^|patch| statevector.
C  Clifford core + sparse T: U_C (random single-qubit Cliffords + CZ brickwork) | barrier | P | barrier | U_C† with k
            T gates inserted after the single-qubit gate at k random (layer, qubit) slots. Without T the circuit is the
            Pauli U_C† P U_C (Stim: deterministic bitstring). With T: U = C_total · Π_j (cos(π/8) − i sin(π/8) Q_j) up to
            phase, Q_j = V_j† Z_{p_j} V_j (V_j = Clifford prefix before the j-th T), so the output distribution has at
            most 2^k bitstrings and is computed exactly by expanding the product (`clifford_t_distribution`).
            Why mirrored: a forward random Clifford brickwork has ⟨Z_q⟩ = 0 on almost every qubit (see
            `forward_clifford_nonzero_fraction`), so its marginals would check nothing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import stim

from .circuits import haar_su2_angles

# seed tags (third element of the numpy seed list), so the families never share random numbers
TAG = {"haar": 46_001, "pauli": 46_002, "cliff": 46_003, "tpos": 46_004, "patch": 46_005, "cliff_pauli": 46_006}

_I2 = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI_MAT = {"I": _I2, "X": _X, "Y": _Y, "Z": _Z}
BITS2P = {(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}
P2BITS = {v: k for k, v in BITS2P.items()}


# ----------------------------------------------------------------------------- single-qubit Cliffords
def _clifford_table() -> list[list[str]]:
    seqs = []
    for t in stim.Tableau.iter_all(1):
        seq = []
        for inst in t.to_circuit("elimination"):
            name = {"H": "h", "S": "s", "S_DAG": "sdg"}[inst.name]
            seq += [name] * len(inst.targets_copy())
        seqs.append(seq)
    return seqs


CLIFFORD_SEQS: list[list[str]] = _clifford_table()            # 24 sequences over {h, s}
_INV = {"h": "h", "s": "sdg", "sdg": "s"}


def clifford_inverse_seq(idx: int) -> list[str]:
    return [_INV[g] for g in reversed(CLIFFORD_SEQS[idx])]


def u3_matrix(th: float, ph: float, la: float) -> np.ndarray:
    return np.array([[math.cos(th / 2), -np.exp(1j * la) * math.sin(th / 2)],
                     [np.exp(1j * ph) * math.sin(th / 2), np.exp(1j * (ph + la)) * math.cos(th / 2)]])


def u3_angles(M: np.ndarray) -> tuple[float, float, float]:
    """(theta, phi, lam) with u3(theta, phi, lam) = M up to a global phase."""
    from qiskit.synthesis import OneQubitEulerDecomposer
    th, ph, la = OneQubitEulerDecomposer(basis="U3").angles(M)
    return float(th), float(ph), float(la)


# ----------------------------------------------------------------------------- forward brickwork
@dataclass
class Brickwork:
    qubits: list[int]                                 # physical labels, region order (= classical bit order)
    depth: int
    cz_layers: list[list[tuple[int, int]]]            # per cycle
    oneq: np.ndarray                                  # haar: (depth+1, n, 3) u3 angles; clifford: (depth+1, n) ints
    kind: str = "haar"
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.qubits)

    def n_cz(self) -> int:
        return sum(len(l) for l in self.cz_layers)

    def forward_ops(self) -> list[tuple]:
        ops = []
        for cyc in range(self.depth + 1):
            ops += self._layer_ops(cyc)
            if cyc < self.depth:
                ops += [("cz", a, b) for a, b in self.cz_layers[cyc]]
        return ops

    def _layer_ops(self, k: int, inverse: bool = False) -> list[tuple]:
        out = []
        for i, q in enumerate(self.qubits):
            if self.kind == "haar":
                th, ph, la = self.oneq[k, i]
                out.append(("u3", q, (float(-th), float(-la), float(-ph))) if inverse else ("u3", q, (float(th), float(ph), float(la))))
            else:
                seq = clifford_inverse_seq(int(self.oneq[k, i])) if inverse else CLIFFORD_SEQS[int(self.oneq[k, i])]
                out += [(g, q) for g in seq]
        return out


def cz_layers_for(qubits, edges, colour: dict, depth: int, allowed=None) -> list[list[tuple[int, int]]]:
    """CZ layer of cycle k = region edges of colour k mod 3 (optionally only edges in `allowed`)."""
    S = set(qubits)
    E = [e for e in edges if e[0] in S and e[1] in S and (allowed is None or e in allowed)]
    return [sorted(e for e in E if colour[e] == k % 3) for k in range(depth)]


def device_rng(seed: int, depth: int, tag: str, extra: int = 0) -> np.random.Generator:
    return np.random.default_rng([seed, depth, TAG[tag], extra])


def haar_brickwork(qubits, cz_layers, depth: int, seed: int, n_device: int, tag: str = "haar") -> Brickwork:
    """Angles are drawn for every device qubit (shape (depth+1, n_device, 3), experiment 36's Haar-SU(2) sampler) and
    then restricted to the region, so a region's circuit is the restriction of the chip-scale circuit with the same
    (seed, depth) and patch k carries the same gates in every region that contains it."""
    A = haar_su2_angles(device_rng(seed, depth, tag), (depth + 1, n_device))
    return Brickwork(list(qubits), depth, cz_layers, A[:, list(qubits), :], "haar", {"seed": seed, "tag": tag})


def clifford_brickwork(qubits, cz_layers, depth: int, seed: int, n_device: int) -> Brickwork:
    C = device_rng(seed, depth, "cliff").integers(0, 24, size=(depth + 1, n_device))
    return Brickwork(list(qubits), depth, cz_layers, C[:, list(qubits)], "clifford", {"seed": seed})


def random_pauli_layer(qubits, seed: int, depth: int, n_device: int, tag: str = "pauli") -> dict[int, str]:
    lab = device_rng(seed, depth, tag).integers(0, 4, size=n_device)
    return {q: "IXYZ"[int(lab[q])] for q in qubits}


# ----------------------------------------------------------------------------- A: mirror circuits
def push_cz(F: dict[int, tuple[int, int]], a: int, b: int) -> None:
    """Conjugate the Pauli frame by CZ_ab (labels only; the phase is global): z_a ^= x_b, z_b ^= x_a."""
    xa, za = F[a]
    xb, zb = F[b]
    F[a] = (xa, za ^ xb)
    F[b] = (xb, zb ^ xa)


def haar_mirror(bw: Brickwork, pauli: dict[int, str]) -> tuple[list[tuple], dict[int, int]]:
    """(ops, target bits by physical qubit) of the mirror circuit U | P | Ũ (see module docstring)."""
    assert bw.kind == "haar"
    ops = bw.forward_ops()
    ops.append(("barrier",))
    ops += [(pauli[q].lower(), q) for q in bw.qubits if pauli[q] != "I"]
    ops.append(("barrier",))
    F = {q: P2BITS[pauli[q]] for q in bw.qubits}
    for k in range(bw.depth, -1, -1):
        for i, q in enumerate(bw.qubits):
            G = u3_matrix(*bw.oneq[k, i])
            Fm = PAULI_MAT[BITS2P[F[q]]]
            ops.append(("u3", q, u3_angles(Fm @ G.conj().T @ Fm)))
        if k >= 1:
            for a, b in bw.cz_layers[k - 1]:
                ops.append(("cz", a, b))
                push_cz(F, a, b)
    return ops, {q: F[q][0] for q in bw.qubits}


# ----------------------------------------------------------------------------- C: Clifford core + sparse T
def t_slots(bw: Brickwork, seed: int, kmax: int = 8) -> list[tuple[int, int]]:
    """kmax distinct (slot, qubit) positions in a fixed random order; the first k are used for T-count k, so the
    k = 4 circuit's T gates are a subset of the k = 8 circuit's. Slots 0..d = forward layers, d+1..2d+1 = inverse."""
    n_slots = 2 * (bw.depth + 1)
    rng = device_rng(seed, bw.depth, "tpos", len(bw.qubits))
    allpos = [(s, q) for s in range(n_slots) for q in bw.qubits]
    order = rng.permutation(len(allpos))[:kmax]
    return [allpos[i] for i in order]


def clifford_t_mirror(bw: Brickwork, pauli: dict[int, str], tpos: list[tuple[int, int]]) -> list[tuple]:
    assert bw.kind == "clifford"
    T = set(tpos)
    d = bw.depth
    ops: list[tuple] = []
    for k in range(d + 1):
        ops += bw._layer_ops(k)
        ops += [("t", q) for q in bw.qubits if (k, q) in T]
        if k < d:
            ops += [("cz", a, b) for a, b in bw.cz_layers[k]]
    ops.append(("barrier",))
    ops += [(pauli[q].lower(), q) for q in bw.qubits if pauli[q] != "I"]
    ops.append(("barrier",))
    for j in range(d + 1):
        k = d - j
        ops += bw._layer_ops(k, inverse=True)
        ops += [("t", q) for q in bw.qubits if (d + 1 + j, q) in T]
        if k >= 1:
            ops += [("cz", a, b) for a, b in bw.cz_layers[k - 1]]
    return ops


_STIM = {"h": "H", "s": "S", "sdg": "S_DAG", "x": "X", "y": "Y", "z": "Z", "cz": "CZ", "sx": "SQRT_X", "sxdg": "SQRT_X_DAG"}


def to_stim(ops, qubits, skip_t: bool = True) -> stim.Circuit:
    pos = {q: i for i, q in enumerate(qubits)}
    c = stim.Circuit()
    for op in ops:
        g = op[0]
        if g == "barrier" or (g == "t" and skip_t):
            continue
        if g == "rz":
            k = op[2] / (math.pi / 2)
            if abs(k - round(k)) > 1e-9:
                raise ValueError("non-Clifford rz")
            for _ in range(int(round(k)) % 4):
                c.append("S", [pos[op[1]]])
            continue
        if g not in _STIM:
            raise ValueError(f"non-Clifford op {g!r}")
        c.append(_STIM[g], [pos[q] for q in op[1:]])
    return c


def clifford_t_distribution(ops, qubits) -> dict[str, float]:
    """Exact output distribution {bitstring (region order): probability} of a Clifford+T circuit whose Clifford part
    is a Pauli (the mirror core). Cost: k Pauli conjugations (Stim) + at most 2^k branch terms."""
    n = len(qubits)
    pos = {q: i for i, q in enumerate(qubits)}
    prefix = stim.Circuit()
    Qs = []
    for op in ops:
        g = op[0]
        if g == "barrier":
            continue
        if g == "t":
            z = stim.PauliString(n)
            z[pos[op[1]]] = "Z"
            Qs.append(z.before(prefix) if len(prefix) else z)
            continue
        prefix.append(_STIM[g], [pos[q] for q in op[1:]])
    tab = stim.Tableau.from_circuit(prefix) if len(prefix) else stim.Tableau(n)
    for q in range(n):                                   # the Clifford core must be a Pauli
        xo, zo = tab.x_output(q), tab.z_output(q)
        if not (str(xo)[1:] == "_" * q + "X" + "_" * (n - q - 1) and str(zo)[1:] == "_" * q + "Z" + "_" * (n - q - 1)):
            raise ValueError("Clifford part of the circuit is not a Pauli (not a mirror core)")
    sim = stim.TableauSimulator()
    sim.set_num_qubits(n)
    sim.do(prefix)
    x0 = np.array([sim.peek_z(q) == -1 for q in range(n)], dtype=np.uint8)
    c, s = math.cos(math.pi / 8), math.sin(math.pi / 8)
    terms: dict[str, tuple[stim.PauliString, complex]] = {"": (stim.PauliString(n), 1.0 + 0j)}
    for Q in Qs:
        new: dict[str, list] = {}
        for _, (P, co) in terms.items():
            for PP, cc in ((P, co * c), (Q * P, co * (-1j * s))):
                sign = PP.sign                           # +-1 or +-i; str(PP) starts with "+", "-", "+i" or "-i"
                bare = PP.copy()
                bare.sign = 1
                key = str(bare)
                if key in new:
                    new[key][1] += cc * sign
                else:
                    new[key] = [bare, cc * sign]
        terms = {k: (v[0], v[1]) for k, v in new.items() if abs(v[1]) > 1e-15}
    amp: dict[bytes, complex] = {}
    for key, (P, co) in terms.items():
        xs, zs = P.to_numpy()
        n_y = int(np.sum(xs & zs))
        y = (xs.astype(np.uint8) ^ x0).tobytes()
        amp[y] = amp.get(y, 0) + co * (1j ** n_y)
    out = {}
    for y, a in amp.items():
        p = abs(a) ** 2
        if p > 1e-14:
            out["".join("1" if b else "0" for b in np.frombuffer(y, dtype=np.uint8))] = p
    tot = sum(out.values())
    assert abs(tot - 1) < 1e-9, f"distribution not normalised ({tot})"
    return out


def distribution_marginals(dist: dict[str, float], n: int, pairs=()) -> tuple[np.ndarray, np.ndarray]:
    """(⟨Z_q⟩ for q in region order, ⟨Z_a Z_b⟩ for the given index pairs) of an exact distribution."""
    keys = list(dist)
    B = (np.frombuffer("".join(keys).encode(), dtype=np.uint8) - 48).reshape(len(keys), n).astype(float)
    p = np.array([dist[k] for k in keys])
    Z = 1 - 2 * B
    z = p @ Z
    zz = np.array([p @ (Z[:, a] * Z[:, b]) for a, b in pairs]) if len(pairs) else np.zeros(0)
    return z, zz


def forward_clifford_nonzero_fraction(bw: Brickwork, pairs=()) -> dict:
    """Control: fraction of qubits / pairs with a non-zero exact ⟨Z⟩ / ⟨ZZ⟩ after the FORWARD Clifford brickwork alone
    (what a non-mirrored 'Clifford core' would let the device be checked on)."""
    sc = to_stim(bw.forward_ops(), bw.qubits)
    sim = stim.TableauSimulator()
    sim.set_num_qubits(bw.n)
    sim.do(sc)
    z = [sim.peek_z(q) for q in range(bw.n)]
    nz_pairs = 0
    for a, b in pairs:
        ps = stim.PauliString(bw.n)
        ps[a] = "Z"
        ps[b] = "Z"
        nz_pairs += int(sim.peek_observable_expectation(ps) != 0)
    return {"frac_nonzero_z": float(np.mean(np.array(z) != 0)), "frac_nonzero_zz": nz_pairs / max(1, len(pairs)),
            "n_pairs": len(pairs)}


# ----------------------------------------------------------------------------- Clifford twin of A (prediction only)
def clifford_twin_ops(bw: Brickwork, pauli: dict[int, str], seed: int) -> tuple[list[tuple], str]:
    """Native-basis Clifford twin of the A mirror (run.py prediction, never submitted): the same CZ layers, the same
    Pauli layer, and on every qubit ONE random Clifford per maximal run of single-qubit layers (what the transpiler
    merges a run of Haar u3 into), written as rz(a)·sx·rz(b)·sx·rz(c), a, b, c ∈ {0, π/2, π, 3π/2} — the two sx
    pulses of a compiled Haar u3. Inverse half = literal inverse (sx† = rz(π)·sx·rz(π) up to phase). Under Pauli
    noise its success probability / polarisation is the stabilizer-simulable prediction of A's at any n (single-qubit
    Cliffords form a unitary 2-design, so single-error statistics match the Haar ensemble). Returns (ops, target)."""
    rng = np.random.default_rng([seed, bw.depth, 46_007, len(bw.qubits)])
    busy = [set(q for e in layer for q in e) for layer in bw.cz_layers]
    fwd: list[tuple] = []
    h = math.pi / 2
    for k in range(bw.depth + 1):
        for q in bw.qubits:
            if k == 0 or q in busy[k - 1]:
                a, b, c = (float(h * v) for v in rng.integers(0, 4, 3))
                fwd += [("rz", q, a), ("sx", q), ("rz", q, b), ("sx", q), ("rz", q, c)]
        if k < bw.depth:
            fwd += [("cz", a_, b_) for a_, b_ in bw.cz_layers[k]]
    inv: list[tuple] = []
    for op in reversed(fwd):
        if op[0] == "rz":
            inv.append(("rz", op[1], -op[2]))
        elif op[0] == "sx":
            inv += [("rz", op[1], math.pi), ("sx", op[1]), ("rz", op[1], math.pi)]
        else:
            inv.append(op)
    mid = []
    for q in bw.qubits:
        p = pauli[q]
        if p == "X":
            mid.append(("x", q))
        elif p == "Y":
            mid += [("rz", q, math.pi), ("x", q)]
        elif p == "Z":
            mid.append(("rz", q, math.pi))
    ops = fwd + [("barrier",)] + mid + [("barrier",)] + inv
    sc = to_stim(ops, bw.qubits)
    sim = stim.TableauSimulator()
    sim.set_num_qubits(bw.n)
    sim.do(sc)
    z = [sim.peek_z(i) for i in range(bw.n)]
    assert all(v != 0 for v in z), "twin is not a mirror"
    return ops, "".join("1" if v == -1 else "0" for v in z)


# ----------------------------------------------------------------------------- exporters
def to_qcore(ops, qubits, measure: bool = True):
    from qcore import Circuit
    pos = {q: i for i, q in enumerate(qubits)}
    c = Circuit(len(qubits))
    for op in ops:
        g = op[0]
        if g == "barrier":
            continue
        if g == "u3":
            c.u3(*op[2], pos[op[1]])
        elif g == "cz":
            c.cz(pos[op[1]], pos[op[2]])
        else:
            getattr(c, g)(pos[op[1]])
    if measure:
        c.measure_all()
    return c


def to_qiskit_full(ops, qubits, n_device: int, name: str, metadata: dict | None = None):
    """Full-width circuit on explicit physical qubits, one classical register 'c' with bit i = qubits[i]."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    qc = QuantumCircuit(QuantumRegister(n_device, "q"), ClassicalRegister(len(qubits), "c"), name=name,
                        metadata=dict(metadata or {}))
    for op in ops:
        g = op[0]
        if g == "barrier":
            qc.barrier(list(qubits))
        elif g == "u3":
            qc.u(*op[2], op[1])
        elif g == "rz":
            qc.rz(op[2], op[1])
        elif g == "cz":
            qc.cz(op[1], op[2])
        else:
            getattr(qc, g)(op[1])
    qc.barrier(list(qubits))                         # keep the last layer (diagonal gates before measurement)
    for i, q in enumerate(qubits):
        qc.measure(q, i)
    return qc


def count_ops(ops) -> dict:
    out: dict[str, int] = {}
    for op in ops:
        out[op[0]] = out.get(op[0], 0) + 1
    return out
