import numpy as np
import stim

from clifford_mipt.context import entropy, gf2_rank, stabilizer_matrix, state_metrics, transition_sweep
from clifford_mipt.model import make_spec


def test_entropy_known_states():
    sim = stim.TableauSimulator()
    sim.set_num_qubits(6)
    sim.h(0); sim.cx(0, 3); sim.h(1); sim.cx(1, 4)            # two Bell pairs across the cut, qubits 2, 5 product
    X, Z = stabilizer_matrix(sim, 6)
    assert entropy(X, Z, range(3)) == 2
    assert entropy(X, Z, [0]) == 1 and entropy(X, Z, [0, 3]) == 0 and entropy(X, Z, [2]) == 0
    sim = stim.TableauSimulator()
    sim.set_num_qubits(5)
    sim.h(0)
    for q in range(1, 5):
        sim.cx(0, q)                                          # GHZ: every bipartition has S = 1
    X, Z = stabilizer_matrix(sim, 5)
    assert all(entropy(X, Z, range(k)) == 1 for k in range(1, 5))
    assert gf2_rank(np.eye(4, dtype=bool)) == 4 and gf2_rank(np.ones((3, 3), bool)) == 1


def test_entropy_curve_sanity():
    """p = 1 measures every qubit every layer: product state, S = 0, every final bit deterministic. p = 0 deep
    circuits approach the Page value n/2 on a periodic chain; the steady-state S_half falls with p."""
    m = state_metrics(make_spec(16, 1.0, 8))
    assert m["S_half"] == 0 and m["det_fraction"] == 1.0
    sw = transition_sweep([16], [0.0, 0.1, 0.4], reals=4, t_factor=2)
    S = [r["S_half_mean"] for r in sw["rows"]]
    assert S[0] >= 6 and S[0] >= S[1] >= S[2] and S[2] <= 1
    I3 = [r["I3_mean"] for r in sw["rows"]]
    assert I3[0] < 0 and abs(I3[2]) < 0.5


def test_entropy_is_outcome_independent():
    s = make_spec(12, 0.3, 8)
    vals = {state_metrics(s, seed=k)["S_half"] for k in range(5)}
    assert len(vals) == 1
