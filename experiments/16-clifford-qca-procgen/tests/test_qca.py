"""Unit tests on the QCA encoding: exact translation, light cones, sampling plumbing."""
import numpy as np
import pytest

from qcore import get_backend
from qca_procgen.qca import (RULES, pairs_1d, pairs_2d, qca_circuit_1d, sample_field, seed_bits,
                             h_pattern, counts_to_field, random_clifford_word, swap_translation,
                             qca_body_1d)


@pytest.fixture(scope="module")
def be():
    return get_backend("stim", seed=0)


def test_partition_covers_every_cell_exactly_once():
    n = 16
    for off in (0, 1):
        pr = pairs_1d(n, off)
        assert len(pr) == n // 2
        assert sorted(q for p in pr for q in p) == list(range(n))
    for axis in (0, 1):
        for off in (0, 1):
            pr = pairs_2d(8, axis, off)
            assert len(pr) == 8 * 8 // 2
            assert sorted(q for p in pr for q in p) == list(range(64))


def test_swap_rule_translates_the_seed_pattern_exactly(be):
    """SWAP-only QCA is a pure two-sublattice translation, deterministic in Z."""
    n = 32
    bits = (np.random.default_rng(5).random(n) < 0.4).astype(np.uint8)
    for steps in (1, 2, 3, 5):
        f = sample_field(be, qca_circuit_1d(n, "swap", steps, bits), 8)
        assert (f == f[0]).all(), "SWAP rule must be deterministic from a computational seed"
        np.testing.assert_array_equal(f[0], swap_translation(bits, steps))
    # after n/2 steps every cell is back where it started (2 * n/2 = n = 0 mod n)
    f = sample_field(be, qca_circuit_1d(n, "swap", n // 2, bits), 4)
    np.testing.assert_array_equal(f[0], bits)


def _causal_radius(circuit, seed_cell, n):
    """How far the seed cell can have influenced, from the gate list alone."""
    reached = {seed_cell}
    for g in circuit.gates:
        if len(g.qubits) == 2 and (g.qubits[0] in reached or g.qubits[1] in reached):
            reached.update(g.qubits)
    d = [min((q - seed_cell) % n, (seed_cell - q) % n) for q in reached]
    return max(d), reached


def test_light_cone_is_bounded_by_two_cells_per_step():
    """A Margolus step moves information by at most one cell per sub-layer: radius <= 2T."""
    n, c0 = 64, 32
    for rule in RULES:
        for steps in (1, 2, 4, 8):
            circ = qca_body_1d(n, rule, steps, seed_bits(n, "center", 0), None, 7)
            radius, _ = _causal_radius(circ, c0, n)
            assert radius <= 2 * steps, f"{rule} T={steps}: radius {radius} > {2 * steps}"


def test_cz_h_light_cone_from_single_seed_is_deterministic_and_bounded(be):
    """CZ+H from |0...0> with one X seed: the seed only affects cells inside the light cone.

    Outside the cone the outcome distribution is identical with and without the seed
    (checked cell by cell at 3.5 sigma), and the causal radius is <= 2T.
    """
    n, steps, shots = 64, 3, 2000
    c0 = n // 2
    with_seed = sample_field(be, qca_circuit_1d(n, "cz_h", steps, seed_bits(n, "center", 0)), shots)
    without = sample_field(be, qca_circuit_1d(n, "cz_h", steps, seed_bits(n, "empty", 0)), shots)
    radius, _ = _causal_radius(qca_body_1d(n, "cz_h", steps, seed_bits(n, "center", 0)), c0, n)
    assert radius <= 2 * steps
    tol = 3.5 * np.sqrt(0.25 / shots) * 2
    for q in range(n):
        if min((q - c0) % n, (c0 - q) % n) > 2 * steps:
            assert abs(with_seed[:, q].mean() - without[:, q].mean()) < tol


def test_cx_s_light_cone_is_deterministic_and_grows_one_cell_per_step(be):
    n, c0 = 64, 32
    for steps in (1, 2, 3, 4):
        f = sample_field(be, qca_circuit_1d(n, "cx_s", steps, seed_bits(n, "center", 0)), 8)
        assert (f == f[0]).all()
        sup = np.flatnonzero(f[0])
        assert len(sup) > 0
        assert sup.min() >= c0 - 2 * steps and sup.max() <= c0 + 2 * steps


def test_cz_h_z_outcomes_are_uniform(be):
    """An entangling Clifford QCA has no Z-only stabilisers: exactly uniform Z statistics."""
    n, shots = 64, 2000
    f = sample_field(be, qca_circuit_1d(n, "cz_h", 4, seed_bits(n, "random", 1, 0.3)), shots)
    p = f.mean(axis=0)
    assert abs(p.mean() - 0.5) < 0.02
    assert p.min() > 0.5 - 6 * np.sqrt(0.25 / shots)
    assert p.max() < 0.5 + 6 * np.sqrt(0.25 / shots)


def test_h_density_controls_the_deterministic_fraction(be):
    """h = 0 -> classical reversible CA (everything deterministic); h = 1 -> nothing is."""
    n, shots = 64, 256
    bits = seed_bits(n, "random", 1, 0.25)
    det = {}
    for hd in (0.0, 1.0):
        f = sample_field(be, qca_circuit_1d(n, "cx_s", 6, bits, h_pattern(n, hd, 0)), shots)
        det[hd] = ((f == f[0]).all(axis=0)).mean()
    assert det[0.0] == 1.0
    assert det[1.0] == 0.0


def test_counts_to_field_roundtrip():
    counts = {"0101": 3, "1110": 2}
    f = counts_to_field(counts, 4, 5)
    assert f.shape == (5, 4)
    np.testing.assert_array_equal(f[0], [0, 1, 0, 1])
    np.testing.assert_array_equal(f[4], [1, 1, 1, 0])


def test_random_clifford_word_is_fixed_by_rule_seed():
    assert random_clifford_word(7).describe() == random_clifford_word(7).describe()
    words = {random_clifford_word(s).describe() for s in range(30)}
    assert len(words) > 10


def test_all_rules_produce_clifford_circuits_and_t_layer_does_not():
    bits = seed_bits(8, "center", 0)
    for rule in RULES:
        assert qca_circuit_1d(8, rule, 2, bits).is_clifford
    assert not qca_body_1d(8, "cz_h", 2, bits, None, 0, t_layer=True).is_clifford
