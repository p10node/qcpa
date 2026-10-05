"""Generic IR-level building blocks that qcore does not provide:

* ``inverse(circuit)``      -- adjoint of a circuit (reverse order + negate/parameter-swap gates).
* ``mcx`` / ``mcry`` / ``mcz`` -- multi-controlled X / RY / Z via a Toffoli "V-chain" of borrowed,
  clean ancillas (compute-uncompute pattern). All ancillas are guaranteed to return to |0>.

These are written locally because qcore's IR (qcore/src/qcore/ir.py) only has 1/2/3-qubit gates
(h x y z s sdg t tdg sx rx ry rz p u3 cx cz cy swap crx cry crz cp rxx ryy rzz ccx cswap) and no
generic multi-controlled gate or `.inverse()` -- see docs/EXPERIMENT_CONTRACT.md rule 3 ("implement
locally in your src/, note it in README").
"""
from __future__ import annotations

from qcore import Circuit
from qcore.ir import Gate

_SELF_INVERSE = {"id", "h", "x", "y", "z", "cx", "cz", "cy", "swap", "ccx", "cswap"}
_SWAP_INVERSE = {"s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t"}
_NEGATE_PARAM = {"rx", "ry", "rz", "p", "crx", "cry", "crz", "cp", "rxx", "ryy", "rzz"}


def inverse(circuit: Circuit) -> Circuit:
    """Adjoint of `circuit` (no measurements allowed): reverse gate order, negate rotation
    angles, swap s<->sdg and t<->tdg. `sx` has no `sxdg` in the qcore IR -- unsupported (we never
    emit `sx` in this experiment, documented in README)."""
    if circuit.measured_qubits:
        raise ValueError("inverse: circuit must not contain measurements")
    inv = Circuit(circuit.n_qubits, name=f"{circuit.name}_dagger")
    for g in reversed(circuit.gates):
        if g.name in _SELF_INVERSE:
            inv.add(g.name, *g.qubits)
        elif g.name in _SWAP_INVERSE:
            inv.add(_SWAP_INVERSE[g.name], *g.qubits)
        elif g.name in _NEGATE_PARAM:
            inv.add(g.name, *g.qubits, params=(-g.params[0],))
        elif g.name == "u3":
            th, ph, la = g.params
            inv.add("u3", *g.qubits, params=(-th, -la, -ph))
        else:
            raise NotImplementedError(f"inverse: unsupported gate {g.name!r} (e.g. sx has no sxdg in qcore IR)")
    return inv


def _and_ladder(controls: list[int], flag: int, chain: list[int]) -> list[Gate]:
    """CCX sequence computing AND(controls) into `flag`, using `chain` (len(controls)-2) as
    scratch. Self-inverse under exact replay in reverse order (each ccx's controls are unchanged
    between its two applications, so replaying uncomputes it -- standard Toffoli V-chain)."""
    k = len(controls)
    gates: list[Gate] = []
    if k == 1:
        gates.append(Gate("cx", (controls[0], flag)))
    elif k == 2:
        gates.append(Gate("ccx", (controls[0], controls[1], flag)))
    else:
        gates.append(Gate("ccx", (controls[0], controls[1], chain[0])))
        for i in range(2, k - 1):
            gates.append(Gate("ccx", (controls[i], chain[i - 2], chain[i - 1])))
        gates.append(Gate("ccx", (controls[k - 1], chain[k - 3], flag)))
    return gates


def _emit(circuit: Circuit, gates: list[Gate]) -> None:
    for g in gates:
        circuit.add(g.name, *g.qubits, params=g.params)


def mcx(circuit: Circuit, controls: list[int], target: int, ancillas: list[int]) -> None:
    """Multi-controlled X. Needs len(controls)-2 clean ancillas (0 if len(controls)<=2)."""
    k = len(controls)
    if k == 0:
        circuit.x(target); return
    if k == 1:
        circuit.cx(controls[0], target); return
    if k == 2:
        circuit.ccx(controls[0], controls[1], target); return
    need = k - 2
    assert len(ancillas) >= need, f"mcx needs {need} ancillas, got {len(ancillas)}"
    chain = ancillas[:need]
    # build AND(controls[:-1]) into chain[-1], reusing chain[:-1] as its own scratch
    gates = _and_ladder(controls[:-1], chain[-1], chain[:-1])
    _emit(circuit, gates)
    circuit.ccx(controls[-1], chain[-1], target)
    _emit(circuit, list(reversed(gates)))


def mcry(circuit: Circuit, controls: list[int], target: int, theta: float, ancillas: list[int]) -> None:
    """Multi-controlled RY(theta). Needs len(controls)-1 clean ancillas (0 if len(controls)<=1)."""
    k = len(controls)
    if k == 0:
        circuit.ry(theta, target); return
    if k == 1:
        circuit.cry(theta, controls[0], target); return
    need = k - 1
    assert len(ancillas) >= need, f"mcry needs {need} ancillas, got {len(ancillas)}"
    chain, flag = ancillas[:need - 1], ancillas[need - 1]
    gates = _and_ladder(controls, flag, chain)
    _emit(circuit, gates)
    circuit.cry(theta, flag, target)
    _emit(circuit, list(reversed(gates)))


def mcz(circuit: Circuit, qubits: list[int], ancillas: list[int]) -> None:
    """Multi-controlled Z (phase flip iff all `qubits` are |1>). Needs len(qubits)-1 ancillas."""
    k = len(qubits)
    if k == 0:
        return
    if k == 1:
        circuit.z(qubits[0]); return
    need = k - 1
    assert len(ancillas) >= need, f"mcz needs {need} ancillas, got {len(ancillas)}"
    chain, flag = ancillas[:need - 1], ancillas[need - 1]
    gates = _and_ladder(qubits, flag, chain)
    _emit(circuit, gates)
    circuit.z(flag)
    _emit(circuit, list(reversed(gates)))


def zero_reflection(circuit: Circuit, qubits: list[int], ancillas: list[int]) -> None:
    """S_0 = I - 2|0..0><0..0| on `qubits` (a global sign flip is dropped, harmless for QAE)."""
    for q in qubits:
        circuit.x(q)
    mcz(circuit, qubits, ancillas)
    for q in qubits:
        circuit.x(q)


def max_ancillas_needed(n_controls: int) -> int:
    """Worst case over mcx/mcry/mcz for a register of `n_controls` control qubits."""
    return max(n_controls - 1, 0)
