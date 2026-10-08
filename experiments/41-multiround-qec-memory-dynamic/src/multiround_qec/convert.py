"""Stim → qiskit converter for the subset this experiment needs: H, X, CX, M, R, MR, TICK (+ DETECTOR / OBSERVABLE /
coordinate annotations, which only define the decoder and are skipped here).

Mapping
  * every M / MR instruction becomes its own ClassicalRegister, declared in record order and filled in target order,
    so the harness's `item.joint` string (registers in declaration order, each qubit-ordered) IS Stim's measurement
    record, bit for bit. MR registers are named round00, round01, …; the last M register is named "final" (the
    other M registers meas00, …).
  * MR q → measure(q) then reset(q);  R q → reset(q), except on a qubit nothing has touched yet (a fresh qubit is
    already |0⟩ at the start of a shot; `initial_reset=True` keeps those resets);  TICK → barrier on every active qubit.
  * idle_delay_dt: if given ({"MR": n_dt, "M": n_dt}), every qubit that idles in a moment containing a measurement
    gets an explicit delay of that length, so the scheduler, the fake backend's thermal-relaxation pass and the
    decoder's calibration model (which puts its idle channel in the same moment) all see the same idle window.
  * feedforward(qc, creg, targets): called right after each MR register is measured (active correction); whatever it
    appends (if_test blocks) sits between that measurement and the next barrier.
Inverted targets (!q), measurement-record feedback (CX rec[-1] q) and noise channels are refused.
"""
from __future__ import annotations

from typing import Callable

import stim
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from .stimgen import ANNOTATIONS, active_qubits, moments, qubit_targets

GATES_1Q = {"H": "h", "X": "x"}


def _check_targets(inst: stim.CircuitInstruction) -> list[int]:
    for t in inst.targets_copy():
        if not t.is_qubit_target or t.is_inverted_result_target:
            raise ValueError(f"unsupported target {t!r} in {inst}")
    return qubit_targets(inst)


def stim_to_qiskit(c: stim.Circuit, idle_delay_dt: dict[str, int] | None = None, initial_reset: bool = False,
                   feedforward: Callable | None = None, name: str | None = None) -> QuantumCircuit:
    flat = c.flattened()
    nq = flat.num_qubits
    meas = [inst for inst in flat if inst.name in ("M", "MR")]
    last_m = max((i for i, inst in enumerate(meas) if inst.name == "M"), default=None)
    regs, k_mr, k_m = [], 0, 0
    for i, inst in enumerate(meas):
        n = len(inst.targets_copy())
        if inst.name == "MR":
            regs.append(ClassicalRegister(n, f"round{k_mr:02d}"))
            k_mr += 1
        else:
            regs.append(ClassicalRegister(n, "final" if i == last_m else f"meas{k_m:02d}"))
            k_m += 1
    qc = QuantumCircuit(QuantumRegister(nq, "q"), *regs, name=name)
    act = active_qubits(flat)
    touched: set[int] = set()
    ri = 0
    ms = moments(flat)
    for k, mom in enumerate(ms):
        in_moment: set[int] = set()
        kinds: set[str] = set()
        for inst in mom:
            n = inst.name
            if n in ANNOTATIONS:
                continue
            if inst.gate_args_copy() and n in ("M", "MR", "R"):
                raise ValueError(f"noisy measurement/reset {inst} (convert the noiseless circuit)")
            qs = _check_targets(inst)
            kinds.add(n)
            in_moment.update(qs)
            if n in GATES_1Q:
                for q in qs:
                    getattr(qc, GATES_1Q[n])(q)
            elif n in ("CX", "CNOT", "ZCX"):
                for a, b in zip(qs[::2], qs[1::2]):
                    qc.cx(a, b)
            elif n == "R":
                for q in qs:
                    if initial_reset or q in touched:
                        qc.reset(q)
            elif n in ("M", "MR"):
                reg = regs[ri]
                ri += 1
                for j, q in enumerate(qs):
                    qc.measure(q, reg[j])
                if n == "MR":
                    for q in qs:
                        qc.reset(q)
                    if feedforward is not None:
                        feedforward(qc, reg, qs)
            else:
                raise ValueError(f"stim_to_qiskit: unsupported instruction {n!r}")
            touched.update(qs)
        if idle_delay_dt:
            dur = max((idle_delay_dt.get(x, 0) for x in kinds), default=0)
            idle = [q for q in act if q not in in_moment]
            if dur > 0 and idle and kinds & {"M", "MR"}:
                qc.delay(int(dur), idle, unit="dt")
        if k < len(ms) - 1:
            qc.barrier(act)
    return qc


def embed(qc: QuantumCircuit, phys: list[int], n_total: int, name: str | None = None) -> QuantumCircuit:
    """Place a logical circuit on explicit physical qubits of a backend.num_qubits-wide circuit (same registers)."""
    big = QuantumCircuit(QuantumRegister(n_total, "q"), *qc.cregs, name=name or qc.name)
    big.compose(qc, qubits=phys, clbits=list(range(qc.num_clbits)), inplace=True)
    return big
