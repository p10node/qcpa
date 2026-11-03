"""Toffoli-level reversible modular arithmetic for Shor's algorithm (VBE structure, Cuccaro adders).

Every gate is self-inverse (x, cx, ccx, cswap, swap), so the inverse of a gate list is the reversed list.
Gate lists are plain tuples ``(name, *qubits)`` so the bit-level simulator and the counters can use them
directly; ``to_circuit`` turns them into a qcore ``Circuit``.

Registers (register value = sum_i bit_i 2^i, bit i <-> reg[i]):
    x    n qubits    the multiplicand / work register (starts at |1>)
    acc  n+1 qubits  accumulator; the top bit is the carry / sign of the (n+1)-bit two's complement value
    K    n qubits    scratch register into which classical constants are loaded with X / CX / CCX
    c0   1 qubit     carry-in ancilla of the Cuccaro adder
    flag 1 qubit     comparison flag of the modular adder
Total work + ancilla = 3n + 3 qubits; with one control qubit (semiclassical QPE) 3n + 4.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from qcore import Circuit

Gate = tuple  # (name, *qubits)


@dataclass(frozen=True)
class WorkLayout:
    n: int
    x: tuple[int, ...]
    acc: tuple[int, ...]
    K: tuple[int, ...]
    c0: int
    flag: int

    @property
    def qubits(self) -> list[int]:
        return [*self.x, *self.acc, *self.K, self.c0, self.flag]


def work_layout(n: int, offset: int) -> WorkLayout:
    x = tuple(range(offset, offset + n))
    acc = tuple(range(offset + n, offset + 2 * n + 1))
    K = tuple(range(offset + 2 * n + 1, offset + 3 * n + 1))
    return WorkLayout(n, x, acc, K, offset + 3 * n + 1, offset + 3 * n + 2)


def n_work_qubits(n: int) -> int:
    return 3 * n + 3


def nbits(N: int) -> int:
    return int(N).bit_length()


# --------------------------------------------------------------------------- Cuccaro ripple-carry adder
def _maj(g: list, c: int, b: int, a: int) -> None:
    g.append(("cx", a, b)); g.append(("cx", a, c)); g.append(("ccx", c, b, a))


def _uma(g: list, c: int, b: int, a: int) -> None:
    g.append(("ccx", c, b, a)); g.append(("cx", a, c)); g.append(("cx", c, b))


def cuccaro_add(a: tuple[int, ...], b: tuple[int, ...], c0: int, z: int) -> list[Gate]:
    """b <- a + b (mod 2^n), z ^= carry-out, a and c0 (= 0) restored. 2n CCX, 4n + 1 CX
    (Cuccaro, Draper, Kutin, Moulton 2004, MAJ / 2-CNOT UMA version)."""
    n = len(a)
    assert len(b) == n and n >= 1
    g: list[Gate] = []
    _maj(g, c0, b[0], a[0])
    for i in range(1, n):
        _maj(g, a[i - 1], b[i], a[i])
    g.append(("cx", a[n - 1], z))
    for i in range(n - 1, 0, -1):
        _uma(g, a[i - 1], b[i], a[i])
    _uma(g, c0, b[0], a[0])
    return g


def _load(value: int, ctrls: tuple[int, ...], K: tuple[int, ...]) -> list[Gate]:
    """K ^= value, conditioned on all ctrls (0, 1 or 2 controls -> X, CX, CCX)."""
    out: list[Gate] = []
    for j, q in enumerate(K):
        if (value >> j) & 1:
            if len(ctrls) == 0:
                out.append(("x", q))
            elif len(ctrls) == 1:
                out.append(("cx", ctrls[0], q))
            elif len(ctrls) == 2:
                out.append(("ccx", ctrls[0], ctrls[1], q))
            else:
                raise ValueError("at most two controls")
    if value >> len(K):
        raise ValueError(f"constant {value} does not fit in {len(K)} bits")
    return out


def add_const(value: int, ctrls: tuple[int, ...], L: WorkLayout) -> list[Gate]:
    """acc <- acc + value (mod 2^{n+1}) if all ctrls are 1, via load / Cuccaro / unload."""
    ld = _load(value, ctrls, L.K)
    return ld + cuccaro_add(L.K, L.acc[: L.n], L.c0, L.acc[L.n]) + ld


def sub_const(value: int, ctrls: tuple[int, ...], L: WorkLayout) -> list[Gate]:
    """acc <- acc - value (mod 2^{n+1}) if all ctrls are 1 (the reversed adder)."""
    ld = _load(value, ctrls, L.K)
    return ld + cuccaro_add(L.K, L.acc[: L.n], L.c0, L.acc[L.n])[::-1] + ld


def modadd_const(k: int, N: int, ctrls: tuple[int, ...], L: WorkLayout) -> list[Gate]:
    """acc <- (acc + k) mod N if all ctrls are 1, for 0 <= acc < N and 0 < k < N; flag returns to 0.
    Beauregard's 7-step modular adder (arXiv:quant-ph/0205095, Fig. 5) with ripple-carry adders."""
    top = L.acc[L.n]
    g: list[Gate] = []
    g += add_const(k, ctrls, L)                 # 1. acc + k
    g += sub_const(N, (), L)                    # 2. acc + k - N
    g.append(("cx", top, L.flag))               # 3. flag = [acc + k < N]
    g += add_const(N, (L.flag,), L)             # 4. + N back if negative
    g += sub_const(k, ctrls, L)                 # 5. - k: negative iff the result wrapped
    g += [("x", top), ("cx", top, L.flag), ("x", top)]   # 6. uncompute flag
    g += add_const(k, ctrls, L)                 # 7. + k
    return g


def cmult_const(a: int, N: int, ctrl: int, L: WorkLayout) -> list[Gate]:
    """acc <- (acc + a x) mod N if ctrl, by n doubly controlled modular additions of a 2^i mod N."""
    g: list[Gate] = []
    for i in range(L.n):
        g += modadd_const((a << i) % N, N, (ctrl, L.x[i]), L)
    return g


@lru_cache(maxsize=None)
def _cmult_template(a: int, N: int, n: int) -> tuple[Gate, ...]:
    """Controlled multiplier on the canonical layout (ctrl = 0, work offset 1), cached for remapping."""
    return tuple(cmult_const(a, N, 0, work_layout(n, 1)))


def controlled_modmul(a: int, N: int, ctrl: int, L: WorkLayout) -> list[Gate]:
    """Controlled in-place U_a: |c>|x>|0> -> |c>|a^c x mod N>|0> for x < N (VBE structure:
    CMULT(a), controlled swap x <-> acc, CMULT(a^-1)^dagger)."""
    a %= N
    ainv = pow(a, -1, N)
    n = L.n
    can = work_layout(n, 1)
    qmap = {0: ctrl}
    for q_can, q in zip(can.qubits, L.qubits):
        qmap[q_can] = q

    def remap(gs):
        return [(g[0], *(qmap[q] for q in g[1:])) for g in gs]

    fwd = remap(_cmult_template(a, N, n))
    inv = remap(_cmult_template(ainv, N, n))[::-1]
    sw = [("cswap", ctrl, L.x[j], L.acc[j]) for j in range(n)]
    return fwd + sw + inv


# --------------------------------------------------------------------------- QFT on a register (bit 0 = LSB)
def qft_gates(qubits: tuple[int, ...], inverse: bool = False) -> list[tuple]:
    """QFT |k> -> Q^-1/2 sum_y e^{+2 pi i k y / Q} |y> on the register value (qubits[i] = bit i),
    including the final bit-reversal swaps. Entries are (name, params, *qubits)."""
    import math
    m = len(qubits)
    g: list[tuple] = []
    for j in range(m - 1, -1, -1):
        g.append(("h", (), qubits[j]))
        for l in range(j - 1, -1, -1):
            g.append(("cp", (math.pi / 2 ** (j - l),), qubits[l], qubits[j]))
    for i in range(m // 2):
        g.append(("swap", (), qubits[i], qubits[m - 1 - i]))
    if inverse:
        g = [(nm, tuple(-p for p in par), *q) for nm, par, *q in reversed(g)]
    return g


def to_circuit(n_qubits: int, gates: list[Gate], circuit: Circuit | None = None) -> Circuit:
    c = circuit if circuit is not None else Circuit(n_qubits)
    for g in gates:
        c.add(g[0], *g[1:])
    return c


# --------------------------------------------------------------------------- closed-form count model
def popcount(v: int) -> int:
    return bin(v).count("1")


def block_count_model(a: int, N: int) -> dict:
    """Exact gate counts of controlled_modmul(a, N) (asserted against the built gate lists)."""
    n = nbits(N)
    ainv = pow(a % N, -1, N)
    pk = sum(popcount((a << i) % N) + popcount((ainv << i) % N) for i in range(n))
    pN = popcount(N)
    ccx = 2 * n * 10 * n + 6 * pk
    cx = 2 * n * (20 * n + 7 + 2 * pN)
    x = 2 * n * (2 * pN + 2)
    return {"ccx": ccx, "cswap": n, "cx": cx, "x": x, "toffoli": ccx + n}


def modexp_count_model_mean(n: int) -> dict:
    """Expected counts of the 2n-block modular exponentiation for an n-bit N with constants whose
    popcount averages n/2 (closed form used for extrapolation)."""
    per_block_tof = 20 * n * n + 6 * (2 * n) * (n / 2) + n      # = 26 n^2 + n
    per_block_cx = 2 * n * (20 * n + 7 + 2 * (n / 2))          # popcount(N) ~ n/2
    return {"toffoli": 2 * n * per_block_tof, "cx": 2 * n * per_block_cx,
            "logical_qubits_semiclassical": 3 * n + 4, "logical_qubits_full_qft": 5 * n + 3}
