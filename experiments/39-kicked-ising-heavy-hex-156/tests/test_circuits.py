import math

import numpy as np
import pytest
import stim

from qcore import get_backend
from kicked_ising_156.circuits import circuit_layers, ki_circuit, physical_circuit, stim_circuit
from kicked_ising_156.device import heavy_hex_patch, subgraph


def _z(p, n, sup):
    idx = np.arange(p.size)
    par = np.zeros(p.size, dtype=np.int64)
    for q in sup:
        par ^= (idx >> (n - 1 - q)) & 1
    return float(p @ (1 - 2 * par))


def test_matches_experiment_38_value():
    """heavyhex21, θ_h = 0.8, 5 steps: experiment 38's exact ⟨Z_b⟩ = 0.46855338 (results.json, utility)."""
    cg = heavy_hex_patch(1, 2)
    psi = get_backend("aer", seed=0).statevector(ki_circuit(cg, 0.8, 5))
    assert cg.bulk == 7
    assert abs(_z(np.abs(psi) ** 2, cg.n, [cg.bulk]) - 0.46855338283910075) < 1e-9


def test_fold_is_identity_and_physical_matches_logical():
    from qiskit.quantum_info import Statevector
    cg = subgraph(heavy_hex_patch(1, 2), 8)
    sv = get_backend("aer", seed=0)
    p = np.abs(sv.statevector(ki_circuit(cg, 0.7, 3))) ** 2
    p3 = np.abs(sv.statevector(ki_circuit(cg, 0.7, 3, scale=3))) ** 2
    assert np.allclose(p, p3, atol=1e-10)
    qc = physical_circuit(cg, 0.7, 3, scale=3, n_device=max(cg.phys) + 1)
    qc.remove_final_measurements()
    probs = Statevector(qc).probabilities_dict()
    # map physical bitstrings (little-endian) to logical big-endian index
    n = cg.n
    q = np.zeros(2 ** n)
    for s, v in probs.items():
        bits = s[::-1]
        idx = int("".join(bits[cg.phys[i]] for i in range(n)), 2)
        q[idx] += v
    assert np.allclose(p, q, atol=1e-10)
    assert circuit_layers(0.7, 2, 3)[:4] == [("zz", -math.pi / 2), ("x", 0.7), ("zz", -math.pi / 2), ("x", 0.7)]


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_stim_matches_statevector_at_clifford_point(k):
    cg = heavy_hex_patch(1, 2)
    p = np.abs(get_backend("aer", seed=0).statevector(ki_circuit(cg, math.pi / 2, k))) ** 2
    sim = stim.TableauSimulator()
    sim.do(stim_circuit(cg, math.pi / 2, k, measure=False))
    for sup in ([cg.bulk], cg.path10, cg.cluster17, [0, 1], [2, 4, 6, 8, 10, 12]):
        ps = stim.PauliString("".join("Z" if q in sup else "_" for q in range(cg.n)))
        assert abs(sim.peek_observable_expectation(ps) - _z(p, cg.n, sup)) < 1e-9
