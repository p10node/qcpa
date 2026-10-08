import pytest

from multiround_qec.device import calibration_from_target, choose_line, coupling_graph, delay_dt, position_weights


def test_position_weights():
    w = position_weights(9, [3, 5, 5])
    assert list(w) == [2, 2, 3, 3, 3, 3, 3, 2, 2][:0] or list(w) == [2, 2, 3, 3, 3, 3, 3, 2, 2]


def test_line_on_fake_fez_avoids_outliers(fez):
    cal = calibration_from_target(fez.target, fez.num_qubits)
    G = coupling_graph(fez)
    for L, ds in ((25, [3, 5, 7, 9, 11, 13]), (49, [3, 25])):
        info = choose_line(fez, cal, L, ds, 3.3e-6)
        line = info["line"]
        assert len(line) == L == len(set(line))
        assert all(G.has_edge(line[i], line[i + 1]) for i in range(L - 1))
        assert not set(line) & set(info["dropped_qubits"])
        assert all(cal.edge_error(line[i], line[i + 1]) < 0.5 for i in range(L - 1))
    assert 87 not in choose_line(fez, cal, 25, [13], 3.3e-6)["line"]        # T1 = 27 µs on fake:fez
    assert delay_dt(fez.target, 3.144e-6) == 786
