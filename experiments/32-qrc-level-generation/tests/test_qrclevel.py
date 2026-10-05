import numpy as np
from qrclevel.levels import training_set, playable, generate_level, GROUND, GAP, WALL, HIGH, PIPE, K
from qrclevel.models import Markov, ReservoirGenerator, QuantumReservoir, EchoState, WFC, constrained_sample
from qrclevel.metrics import evaluate
from qrclevel.dm import DensityMatrix


def test_grammar_levels_are_playable_and_rules_fire():
    rng = np.random.default_rng(0)
    assert all(playable(l)[0] for l in training_set(50, rng, 30))
    assert not playable([GROUND, GAP, GAP, GAP, GAP, GROUND])[0]
    assert not playable([GROUND, GAP, WALL, GROUND])[0]
    assert not playable([GROUND, GAP, HIGH, GROUND])[0]
    assert playable([GROUND, GROUND, WALL, GROUND, GAP, GAP, GROUND])[0]
    assert not playable([GROUND, PIPE, WALL, GROUND])[0]


def test_markov_probs_and_constrained_sampling():
    rng = np.random.default_rng(1); train = training_set(60, rng, 30)
    m = Markov(2).fit(train)
    p = m.probs([GROUND, GROUND]); assert abs(p.sum() - 1) < 1e-9 and len(p) == K
    for _ in range(5):
        assert playable(constrained_sample(m, rng, 30))[0]


def test_quantum_reservoir_features_and_dm_consistency():
    qr = QuantumReservoir(depth=1, taps=2, seed=0)
    F = qr.run([0, 1, 2, 3]); assert F.shape == (4, 3 * K * 2) and np.all(np.abs(F) <= 1 + 1e-9)
    st = qr.init_state(); f1 = qr.step(st, 3); assert abs(st["dm"].purity()) <= 1 + 1e-9
    # reset + RY(pi) puts the input qubit in |1> before the reservoir unitary: <Z_c> of a fresh state without U would be -1
    dm = DensityMatrix.zero(K); dm.reset(2); dm.apply(qr.RY, (2,)); assert abs(dm.expval_pauli("IIZIIIII") + 1) < 1e-9


def test_generators_fit_and_evaluate():
    rng = np.random.default_rng(2); train = training_set(40, rng, 24)
    for model in (Markov(1), WFC(2), ReservoirGenerator(EchoState(taps=2))):
        model.fit(train); gen = [model.sample(rng, 24) for _ in range(5)]
        ev = evaluate(gen, train); assert 0 <= ev["playable"] <= 1 and 0 <= ev["novel_trigram_frac"] <= 1
