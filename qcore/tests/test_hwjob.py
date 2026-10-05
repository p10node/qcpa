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
