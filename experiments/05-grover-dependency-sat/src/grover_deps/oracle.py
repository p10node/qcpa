"""Phase oracle for a CNF instance + standard Grover diffusion operator, built on the qcore IR.

Ancilla-efficient construction (documented deviation from the most literal reading of the spec,
which allocates one ancilla per clause simultaneously: that "obvious" construction needs
n_vars + n_clauses + 1 + O(n_clauses) qubits and only fits n_vars<=6 in a 24-qubit budget here.
Instead we fold clause-satisfaction flags into a running AND accumulator one clause at a time,
reusing a single "flag" ancilla and recomputing folded clauses during uncomputation (more gates,
O(n_clauses) qubits total instead of O(2*n_clauses)) -- this reaches n_vars up to 10-11. See
README section 3/6 for the exact qubit-count formula and where it breaks down (n_vars=12).

All gates used to build/unbuild ancilla state (x, cx, ccx) are self-inverse, so "uncompute" is
implemented generically as: record the Gate objects appended during a forward computation, then
replay them in reverse order.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from qcore import Circuit
from qcore.ir import Gate

from .cnf import CNF


def mcx_ladder(c: Circuit, controls: Sequence[int], target: int, scratch: Sequence[int]) -> None:
    """Flip `target` iff AND(controls) is true. Uses max(0, len(controls)-2) qubits from
    `scratch` as borrowed ancilla (V-chain / ccx-ladder decomposition); scratch is restored to
    |0> by the time this call returns."""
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
            raise ValueError(f"mcx_ladder needs {need} scratch qubits, got {len(scratch)}")
        anc = list(scratch[:need])
        c.ccx(controls[0], controls[1], anc[0])
        for i in range(1, need):
            c.ccx(anc[i - 1], controls[i + 1], anc[i])
        c.ccx(anc[-1], controls[-1], target)
        for i in range(need - 1, 0, -1):
            c.ccx(anc[i - 1], controls[i + 1], anc[i])
        c.ccx(controls[0], controls[1], anc[0])


def _record(c: Circuit, fn, *args) -> list[Gate]:
    start = len(c.gates)
    fn(c, *args)
    return list(c.gates[start:])


def _uncompute(c: Circuit, gates: list[Gate]) -> None:
    for g in reversed(gates):
        c.add(g.name, *g.qubits, params=g.params)


def _clause_flag(c: Circuit, clause: list[int], flagreg: int, scratch: Sequence[int]) -> None:
    """flagreg (must start at |0>) -> 1 iff `clause` is satisfied by current variable-qubit
    values; variable qubits are left unchanged."""
    pos_vars = [abs(l) - 1 for l in clause if l > 0]
    controls = [abs(l) - 1 for l in clause]
    for v in pos_vars:
        c.x(v)
    mcx_ladder(c, controls, flagreg, scratch)
    for v in pos_vars:
        c.x(v)
    c.x(flagreg)  # violated -> satisfied


def mcz(c: Circuit, qubits: Sequence[int], scratch: Sequence[int]) -> None:
    """Flip the phase of |11...1> over `qubits` (multi-controlled Z via H-MCX-H)."""
    qubits = list(qubits)
    c.h(qubits[-1])
    mcx_ladder(c, qubits[:-1], qubits[-1], scratch)
    c.h(qubits[-1])


@dataclass(frozen=True)
class OracleLayout:
    n_vars: int
    n_acc: int              # accumulator qubits (0 if n_clauses <= 1)
    temp: int | None        # reused clause-flag qubit (None if n_clauses == 0)
    clause_scratch: tuple[int, ...]
    output: int
    pool_size: int          # total ancilla qubits before `output` (acc + temp + clause_scratch,
                             # padded up to what the diffusion mcz ladder needs)

    @property
    def acc(self) -> list[int]:
        return [self.n_vars + i for i in range(self.n_acc)]

    @property
    def total_qubits(self) -> int:
        return self.n_vars + self.pool_size + 1

    @property
    def diffusion_scratch(self) -> list[int]:
        return list(range(self.n_vars, self.n_vars + max(self.n_vars - 3, 0)))


def qubit_budget(cnf: CNF) -> OracleLayout:
    n, C = cnf.n_vars, cnf.n_clauses
    ladder_s = max((len(cl) - 2 for cl in cnf.clauses), default=0)
    ladder_s = max(ladder_s, 0)
    n_acc = max(C - 1, 0)
    oracle_pool = n_acc + (1 if C >= 1 else 0) + ladder_s
    pool_size = max(oracle_pool, max(n - 3, 0))
    temp = n + n_acc if C >= 1 else None
    clause_scratch = tuple(range(n + n_acc + 1, n + n_acc + 1 + ladder_s)) if C >= 1 else ()
    output = n + pool_size
    return OracleLayout(n, n_acc, temp, clause_scratch, output, pool_size)


def apply_oracle(c: Circuit, cnf: CNF, layout: OracleLayout) -> None:
    C = cnf.n_clauses
    if C == 0:
        return
    scratch = layout.clause_scratch
    if C == 1:
        rec = _record(c, _clause_flag, cnf.clauses[0], layout.temp, scratch)
        c.cx(layout.temp, layout.output)
        _uncompute(c, rec)
        return
    acc = layout.acc
    rec0 = _record(c, _clause_flag, cnf.clauses[0], acc[0], scratch)
    for j in range(1, C - 1):
        rec = _record(c, _clause_flag, cnf.clauses[j], layout.temp, scratch)
        c.ccx(acc[j - 1], layout.temp, acc[j])
        _uncompute(c, rec)
    rec_last = _record(c, _clause_flag, cnf.clauses[C - 1], layout.temp, scratch)
    c.ccx(acc[C - 2], layout.temp, layout.output)
    _uncompute(c, rec_last)
    for j in range(C - 2, 0, -1):
        rec = _record(c, _clause_flag, cnf.clauses[j], layout.temp, scratch)
        c.ccx(acc[j - 1], layout.temp, acc[j])   # self-inverse: zeroes acc[j] again
        _uncompute(c, rec)
    _uncompute(c, rec0)


def apply_diffusion(c: Circuit, layout: OracleLayout) -> None:
    vs = list(range(layout.n_vars))
    for q in vs:
        c.h(q)
    for q in vs:
        c.x(q)
    if len(vs) == 1:
        c.z(vs[0])
    else:
        mcz(c, vs, layout.diffusion_scratch)
    for q in vs:
        c.x(q)
    for q in vs:
        c.h(q)


def build_grover_circuit(cnf: CNF, iterations: int) -> tuple[Circuit, OracleLayout]:
    layout = qubit_budget(cnf)
    c = Circuit(layout.total_qubits, name="grover_deps")
    for q in range(layout.n_vars):
        c.h(q)
    c.x(layout.output)
    c.h(layout.output)
    for _ in range(iterations):
        apply_oracle(c, cnf, layout)
        apply_diffusion(c, layout)
    for q in range(layout.n_vars):
        c.add("measure", q)
    return c, layout
