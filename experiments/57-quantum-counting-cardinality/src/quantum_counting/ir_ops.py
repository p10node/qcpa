"""IR-level building blocks that qcore does not provide (contract rule 3, stated in README §3):

* ``mcx``  -- multi-controlled X via a Toffoli V-chain of clean ancillas (compute / uncompute;
  every ancilla is returned to |0>). Adapted from experiments/05-grover-dependency-sat
  (``oracle.mcx_ladder``), copied rather than imported to keep experiments independent.
* ``mcz``  -- phase flip of |1...1> on a qubit list (H . MCX . H on the last qubit).
* ``qft`` / ``inverse_qft`` -- textbook QFT (Nielsen & Chuang §5.1) on an MSB-first register.

qcore's IR stops at 3-qubit gates (ccx, cswap) and has no generic multi-controlled gate.
"""
from __future__ import annotations

import math
from typing import Sequence

from qcore import Circuit


def mcx(c: Circuit, controls: Sequence[int], target: int, scratch: Sequence[int]) -> None:
    """Flip ``target`` iff all ``controls`` are 1. Uses max(0, len(controls) - 2) clean ancillas
    from ``scratch`` (V-chain: 2(k-2) + 1 Toffolis for k >= 3 controls)."""
    controls = list(controls)
    k = len(controls)
    if k == 0:
        c.x(target)
    elif k == 1:
        c.cx(controls[0], target)
    elif k == 2:
        c.ccx(controls[0], controls[1], target)
    else:
        need = k - 2
        if len(scratch) < need:
            raise ValueError(f"mcx needs {need} scratch qubits, got {len(scratch)}")
        anc = list(scratch[:need])
        c.ccx(controls[0], controls[1], anc[0])
        for i in range(1, need):
            c.ccx(anc[i - 1], controls[i + 1], anc[i])
        c.ccx(anc[-1], controls[-1], target)
        for i in range(need - 1, 0, -1):
            c.ccx(anc[i - 1], controls[i + 1], anc[i])
        c.ccx(controls[0], controls[1], anc[0])


def mcz(c: Circuit, qubits: Sequence[int], scratch: Sequence[int]) -> None:
    """Multiply the amplitude of |1...1> on ``qubits`` by -1 (symmetric in the qubits)."""
    qubits = list(qubits)
    if len(qubits) == 0:
        raise ValueError("mcz on an empty qubit list")
    if len(qubits) == 1:
        c.z(qubits[0])
    elif len(qubits) == 2:
        c.cz(qubits[0], qubits[1])
    else:
        c.h(qubits[-1])
        mcx(c, qubits[:-1], qubits[-1], scratch)
        c.h(qubits[-1])


def mcz_toffolis(n_qubits: int) -> int:
    """Number of ccx gates ``mcz`` emits on ``n_qubits`` qubits (closed form, used in the cost model)."""
    k = n_qubits - 1                      # controls of the inner MCX
    if k <= 1:
        return 0
    if k == 2:
        return 1
    return 2 * (k - 2) + 1


def qft(c: Circuit, reg: Sequence[int], inverse: bool = False) -> None:
    """QFT |x> -> 2^{-t/2} sum_k exp(2 pi i x k / 2^t) |k> on ``reg`` (reg[0] = most significant bit).
    ``inverse=True`` emits the adjoint (gate order reversed, phases negated)."""
    reg = list(reg)
    t = len(reg)
    ops: list[tuple] = []
    for i in range(t):
        ops.append(("h", reg[i]))
        for j in range(i + 1, t):
            ops.append(("cp", 2 * math.pi / 2 ** (j - i + 1), reg[j], reg[i]))
    for i in range(t // 2):
        ops.append(("swap", reg[i], reg[t - 1 - i]))
    if inverse:
        ops = ops[::-1]
    for op in ops:
        if op[0] == "h":
            c.h(op[1])
        elif op[0] == "swap":
            c.swap(op[1], op[2])
        else:
            c.cp(-op[1] if inverse else op[1], op[2], op[3])


def inverse_qft(c: Circuit, reg: Sequence[int]) -> None:
    qft(c, reg, inverse=True)


def gate_report(c: Circuit) -> dict:
    """Gate census of a circuit. 'cx_equiv' counts each Toffoli as 6 CNOTs (standard exact
    decomposition) and every other 2-qubit gate as 1; 't_count' counts 7 T per Toffoli and treats
    cp(phi) on the QFT as non-Clifford rotations reported separately."""
    ops = c.count_ops()
    n_ccx = ops.get("ccx", 0)
    n_2q = sum(v for k, v in ops.items() if k in ("cx", "cz", "cy", "swap", "cp", "crx", "cry", "crz",
                                                    "rxx", "ryy", "rzz"))
    return {
        "n_qubits": c.n_qubits,
        "n_gates": len(c),
        "depth": c.depth,
        "n_ccx": n_ccx,
        "n_2q_native": n_2q,
        "cx_equiv": n_2q + 6 * n_ccx,
        "t_count": 7 * n_ccx,
        "count_ops": ops,
    }
