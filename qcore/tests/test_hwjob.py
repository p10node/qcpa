"""qcore.hwjob: pure helpers always; transpile/layout grouping against a fake Heron backend when qiskit-ibm-runtime is installed."""
import os

import numpy as np
import pytest

from qcore import Circuit
from qcore.hwjob import (Item, z_expectations, parity_expectation, shot_se, pub_counts, write_record, estimate_qpu_seconds,
                         SECONDS_PER_4000_SHOT_CIRCUIT)


def test_z_and_parity_from_counts():
    counts = {"00": 500, "11": 500}                    # qubit-ordered keys
    z = z_expectations(counts, 2)
    assert np.allclose(z, [0.0, 0.0])
    assert parity_expectation(counts, [0, 1]) == 1.0
    counts = {"01": 1000}
    assert np.allclose(z_expectations(counts, 2), [1.0, -1.0])
    assert parity_expectation(counts, [0, 1]) == -1.0
    assert abs(shot_se(0.0, 4000) - 1 / 4000 ** 0.5) < 1e-12 and shot_se(1.0, 10) == 0.0


def test_pub_counts_reverses_keys_and_requires_one_register():
    class Reg:
        def __init__(self, d): self.d = d
        def get_counts(self): return self.d

    class Data:
        def __init__(self, **regs): self._r = regs
        def values(self): return self._r.values()

    class Pub:
        def __init__(self, data): self.data = data

    assert pub_counts(Pub(Data(c=Reg({"01": 3})))) == {"10": 3}       # qiskit little-endian "01" -> qubit 0 = 1
    assert pub_counts(Pub(Data(meas=Reg({"110": 1})))) == {"011": 1}
    with pytest.raises(ValueError):
        pub_counts(Pub(Data(a=Reg({}), b=Reg({}))))


def test_write_record_refuses_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("QISKIT_IBM_TOKEN", "sekrit-token-value")
    p = write_record(tmp_path / "ok.json", {"a": 1})
    assert p.exists()
    with pytest.raises(RuntimeError):
        write_record(tmp_path / "bad.json", {"token": "sekrit-token-value"})
    assert not (tmp_path / "bad.json").exists()


def test_estimate():
    items = [Item("a", Circuit(1).x(0)), Item("b", Circuit(1).x(0))]
    assert estimate_qpu_seconds(items, 8000) == pytest.approx(2 * 2 * SECONDS_PER_4000_SHOT_CIRCUIT)


def test_transpile_layout_group_on_fake_heron():
    pytest.importorskip("qiskit_ibm_runtime")
    from qcore.hwjob import get_backend, transpile_items
    be = get_backend("fake:fez")
    chain = [Item(f"chain{k}", Circuit(6).h(0).cx(0, 1).cx(1, 2).cx(2, 3).cx(3, 4).cx(4, 5), meta={"layout_group": "g"}) for k in range(2)]
    transpile_items(chain, be, opt_level=1)
    assert chain[0].physical_qubits == chain[1].physical_qubits and chain[0].swaps == 0 and chain[0].n_2q == 5
    tri = [Item("triangle", Circuit(3).cx(0, 1).cx(1, 2).cx(2, 0))]        # a 3-cycle is not a heavy-hex subgraph
    with pytest.raises(SystemExit):
        transpile_items(tri, be, opt_level=1)
    transpile_items(tri, be, opt_level=1, allow_swaps=True)
    assert tri[0].swaps is None and tri[0].n_2q > tri[0].meta["n_2q_logical"] == 3


# ----------------------------------------------------------------------------- 2026-10-08 extensions
def test_pub_registers_joint_and_final_register():
    class Reg:
        def __init__(self, rows):           # rows: per-shot bit lists, index i = clbit i of the register
            self.rows = rows
            self.num_bits = len(rows[0])
        def get_counts(self):
            from collections import Counter
            return dict(Counter("".join(map(str, r[::-1])) for r in self.rows))   # qiskit little-endian strings
        def to_bool_array(self, order="big"):
            A = np.array(self.rows, dtype=bool)
            return A if order == "little" else A[:, ::-1]

    class Data(dict):
        pass

    class Pub:
        def __init__(self, **regs): self.data = Data(**regs)

    from qcore.hwjob import pub_registers, pub_joint_counts, item_counts_from_pub
    pub = Pub(syn=Reg([[1], [0], [1]]), fin=Reg([[1, 0], [0, 0], [1, 1]]))
    regs = pub_registers(pub)
    assert regs == {"syn": {"1": 2, "0": 1}, "fin": {"10": 1, "00": 1, "11": 1}}      # qubit-ordered per register
    assert pub_joint_counts(pub) == {"110": 1, "000": 1, "111": 1}                      # syn bits then fin bits
    it = Item("x", Circuit(1).x(0), meta={"final_register": "fin"})
    item_counts_from_pub(it, pub)
    assert it.counts == regs["fin"] and it.registers == regs and it.joint["111"] == 1 and it.shots == 3
    bad = Item("y", Circuit(1).x(0))
    with pytest.raises(ValueError):
        item_counts_from_pub(bad, pub)
    single = Item("z", Circuit(1).x(0))
    item_counts_from_pub(single, Pub(c=Reg([[1], [1]])))
    assert single.counts == {"1": 2} and single.registers is None and single.joint is None


def test_cost_factor_in_estimate():
    items = [Item("a", Circuit(1).x(0), meta={"cost_factor": 3.0}), Item("b", Circuit(1).x(0))]
    assert estimate_qpu_seconds(items, 4000) == pytest.approx(4 * SECONDS_PER_4000_SHOT_CIRCUIT)
    assert estimate_qpu_seconds(items, 4000, zne_factors=[1, 3, 5]) == pytest.approx(12 * SECONDS_PER_4000_SHOT_CIRCUIT)


def test_dynamic_circuit_transpiles_and_counts_recursively():
    pytest.importorskip("qiskit_ibm_runtime")
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qcore.hwjob import get_backend, transpile_items
    q, a, c = QuantumRegister(3), ClassicalRegister(1, "syn"), ClassicalRegister(2, "fin")
    qc = QuantumCircuit(q, a, c)
    qc.h(0); qc.cx(0, 1); qc.measure(1, a[0])
    with qc.if_test((a[0], 1)):
        qc.cx(0, 2)
    qc.reset(1); qc.measure(0, c[0]); qc.measure(2, c[1])
    it = Item("dyn", qc, meta={"final_register": "fin"})
    transpile_items([it], get_backend("fake:fez"), opt_level=1)
    assert it.meta["n_2q_logical"] == 2 and it.n_2q == 2 and it.ops.get("if_else") == 1 and it.swaps == 0


def test_fractional_fake_target_folds_rzz():
    pytest.importorskip("qiskit_ibm_runtime")
    import math
    from qcore.hwjob import get_backend, has_fractional, transpile_items
    be = get_backend("fake:fez", fractional=True)
    assert has_fractional(be)
    it = Item("frac", Circuit(2).rzz(2.0, 0, 1).rx(0.4, 0).rzz(0.7, 0, 1).measure_all())
    transpile_items([it], be, opt_level=3)
    assert it.ops.get("rzz", 0) >= 1 and "cz" not in it.ops
    assert it.isa.layout is not None and len(it.physical_qubits) == 2          # folding must keep the TranspileLayout
    for inst in it.isa.data:
        if inst.operation.name == "rzz":
            assert -1e-9 <= float(inst.operation.params[0]) <= math.pi / 2 + 1e-9


def test_observables_to_qiskit_reverses_order():
    pytest.importorskip("qiskit_ibm_runtime")
    from qcore.hwjob import get_backend, transpile_items, observables_to_qiskit
    it = Item("obs", Circuit(2).x(0), observables=["ZI"])          # Z on qubit 0 (qcore order)
    transpile_items([it], get_backend("fake:fez"), opt_level=1)
    op = observables_to_qiskit(it)[0]
    phys0 = it.physical_qubits[0]
    lab = op.paulis[0].to_label()[::-1]                             # back to little-endian index = physical qubit
    assert lab[phys0] == "Z" and set(lab) <= {"I", "Z"} and lab.count("Z") == 1


def test_pinned_layout_places_logical_circuit_on_submitted_qubits():
    pytest.importorskip("qiskit_ibm_runtime")
    from qcore.hwjob import get_backend, transpile_items
    be = get_backend("fake:fez")
    chain = [Item("c", Circuit(4).h(0).cx(0, 1).cx(1, 2).cx(2, 3))]
    transpile_items(chain, be, opt_level=1)
    free = chain[0].physical_qubits
    cm = {tuple(sorted(e)) for e in be.coupling_map.get_edges()}
    # pick a different 4-path on the device graph and pin it
    import networkx as nx
    G = nx.Graph(list(cm))
    other = None
    for a in G.nodes:
        for b in G.neighbors(a):
            for c in G.neighbors(b):
                if c == a: continue
                for d in G.neighbors(c):
                    if d in (a, b): continue
                    cand = [a, b, c, d]
                    if sorted(cand) != sorted(free):
                        other = cand; break
                if other: break
            if other: break
        if other: break
    pinned = [Item("c", Circuit(4).h(0).cx(0, 1).cx(1, 2).cx(2, 3))]
    transpile_items(pinned, be, opt_level=1, pinned={"c": other})
    assert sorted(pinned[0].physical_qubits) == sorted(other) and pinned[0].swaps == 0
