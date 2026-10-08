"""qiskit circuits from the step programs of states.py.

Holographic (dynamic) circuit: the bond qubits and ONE physical qubit p; per site: step gates, measure p into
sites[i], reset p; while p is measured and reset the bond qubits get an explicit `delay` of (t_meas + t_reset) of p
rounded down to the target granularity. The delay does not lengthen the step on hardware (the bond idles that long
anyway), but (a) it is the only way the local Aer rehearsal applies T1/T2 to the bond during the measurement window
(Aer's fake noise model puts no error on idling qubits and none on `measure`), and (b) it stops the transpiler from
merging the H_b … H_b pair of the X-memory circuits across the measurement (which would silently turn X-memory into
Z-memory). One classical register `sites` of L bits; meta["final_register"] = "sites".

Unitary (no-reuse) baseline: path q_0 … q_L; site i runs the step gates on (bond = q_i, p = q_{i+1}) followed by
SWAP(q_i, q_{i+1}) (the bond moves on, the emitted site stays behind; the transpiler consolidates the block into two
CZ), and at the end every q_i (i < L) is measured into sites[i] after an explicit delay equal to a lower bound of its
idle time (so the Aer rehearsal sees the T1 decay of early sites that the device will have). q_L (final bond) is not
measured.
"""
from __future__ import annotations

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from .states import StateSpec


def _apply(qc: QuantumCircuit, g, qmap):
    name, qs = g[0], [qmap[q] for q in g[1]]
    ps = g[2] if len(g) > 2 else ()
    if name == "h":
        qc.h(qs[0])
    elif name == "x":
        qc.x(qs[0])
    elif name == "ry":
        qc.ry(ps[0], qs[0])
    elif name == "rz":
        qc.rz(ps[0], qs[0])
    elif name == "rx":
        qc.rx(ps[0], qs[0])
    elif name == "cx":
        qc.cx(qs[0], qs[1])
    elif name == "cz":
        qc.cz(qs[0], qs[1])
    elif name == "swap":
        qc.swap(qs[0], qs[1])
    else:
        raise ValueError(f"gate {name!r} has no qiskit mapping")


def holographic_circuit(spec: StateSpec, L: int, phys: list[int] | None = None, n_total: int | None = None,
                        idle_dt: int = 0, name: str | None = None, reset_last: bool = False) -> QuantumCircuit:
    """phys[j] = physical qubit of local qubit j (bond 0 … k−1, then p); default = local indices."""
    n_loc = spec.n_local
    phys = list(range(n_loc)) if phys is None else list(phys)
    n_total = max(phys) + 1 if n_total is None else n_total
    qr = QuantumRegister(n_total, "q")
    cr = ClassicalRegister(L, "sites")
    qc = QuantumCircuit(qr, cr, name=name or f"{spec.name}_L{L}")
    bonds = phys[:spec.k]
    p = phys[spec.k]
    for g in spec.init:
        _apply(qc, g, phys)
    for i in range(L):
        for g in spec.step:
            _apply(qc, g, phys)
        qc.measure(p, cr[i])
        if i < L - 1 or reset_last:
            qc.reset(p)
            if idle_dt > 0:
                for b in bonds:
                    qc.delay(idle_dt, b, unit="dt")
    return qc


def unitary_circuit(spec: StateSpec, L: int, path: list[int] | None = None, n_total: int | None = None,
                    idle_dt: list[int] | None = None, name: str | None = None) -> QuantumCircuit:
    """No-reuse version on a path of L + 1 qubits (χ = 2). idle_dt[i] = delay (dt) before measuring q_i."""
    if spec.k != 1:
        raise ValueError("unitary baseline implemented for χ = 2")
    path = list(range(L + 1)) if path is None else list(path)
    if len(path) < L + 1:
        raise ValueError(f"path has {len(path)} qubits, need {L + 1}")
    n_total = max(path) + 1 if n_total is None else n_total
    qr = QuantumRegister(n_total, "q")
    cr = ClassicalRegister(L, "sites")
    qc = QuantumCircuit(qr, cr, name=name or f"unitary_{spec.name}_L{L}")
    for g in spec.init:
        _apply(qc, g, [path[0]])
    for i in range(L):
        qmap = [path[i], path[i + 1]]
        for g in spec.step:
            _apply(qc, g, qmap)
        qc.swap(path[i], path[i + 1])
    for i in range(L):
        if idle_dt and idle_dt[i] > 0:
            qc.delay(idle_dt[i], path[i], unit="dt")
        qc.measure(path[i], cr[i])
    return qc
