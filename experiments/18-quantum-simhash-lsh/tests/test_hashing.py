import math

import numpy as np
from qcore import get_backend
from qcore.backend import expval_statevector

from qsimhash.feature_maps import ry_cz_feature_map, scale_to_angles, zz_feature_map
from qsimhash.hashing import (
    expvals_batched, paulis_to_hamiltonians, quantum_hash_matrix, random_pauli_strings, sign_bits,
)
from qsimhash.classical_lsh import charikar_bits, charikar_theory
from qsimhash.data import angle_pair
from qsimhash.metrics import collision_curve, local_slope
from qcore.stats import bootstrap_ci


def test_quantum_hash_deterministic_and_equal_on_identical_inputs():
    be = get_backend("numpy")
    rng = np.random.default_rng(0)
    x = rng.uniform(0, math.pi, size=6)
    ps = random_pauli_strings(6, 10, 2, rng)
    Hs = paulis_to_hamiltonians(ps)
    c1 = ry_cz_feature_map(x, reps=1)
    c2 = ry_cz_feature_map(x.copy(), reps=1)
    v1 = expvals_batched(be, c1, Hs)
    v2 = expvals_batched(be, c2, Hs)
    assert np.array_equal(v1, v2)
    assert np.array_equal(sign_bits(v1), sign_bits(v2))


def test_expvals_sign_hash_equals_statevector_directly():
    be = get_backend("numpy")
    rng = np.random.default_rng(1)
    x = rng.uniform(0, math.pi, size=5)
    ps = random_pauli_strings(5, 8, 2, rng)
    Hs = paulis_to_hamiltonians(ps)
    c = zz_feature_map(x, reps=2)
    v_batched = expvals_batched(be, c, Hs, batch_size=3)  # forces multiple chunks
    psi = be.statevector(c)
    v_direct = np.array([np.real(expval_statevector(psi, H)) for H in Hs])
    np.testing.assert_allclose(v_batched, v_direct, atol=1e-10)
    assert np.array_equal(sign_bits(v_batched), sign_bits(v_direct))


def test_product_state_k_bit_collision_equals_single_bit_collision_power_k():
    """For a literal product state (ry_cz reps=0) and i.i.d. per-qubit coordinate pairs, the
    K per-qubit weight-1 collision events are statistically independent, so
    P[K-bit hash collides] ~= P[single-bit collision]^K (Monte Carlo, generous tolerance)."""
    be = get_backend("numpy")
    rng = np.random.default_rng(2)
    n, K, M, gamma = 5, 3, 4000, 1.0
    qubits = list(range(K))
    letters = ["Z"] * K  # fixed hash function: Z on qubits 0..K-1
    ps = []
    for q in qubits:
        s = ["I"] * n; s[q] = "Z"; ps.append("".join(s))
    Hs = paulis_to_hamiltonians(ps)

    theta = 0.6
    both_collide = np.zeros(M, dtype=bool)
    per_bit_collide = np.zeros((M, K), dtype=bool)
    for m in range(M):
        # i.i.d. per-coordinate correlated pairs: x_i ~ U(-1,1), y_i = cos(theta) x_i + sin(theta) z_i
        x = rng.uniform(-1, 1, size=n)
        z = rng.uniform(-1, 1, size=n)
        y = np.clip(math.cos(theta) * x + math.sin(theta) * z, -1, 1)
        ax, ay = scale_to_angles(x, gamma), scale_to_angles(y, gamma)
        vx = expvals_batched(be, ry_cz_feature_map(ax, reps=0), Hs)
        vy = expvals_batched(be, ry_cz_feature_map(ay, reps=0), Hs)
        bx, by = sign_bits(vx), sign_bits(vy)
        per_bit_collide[m] = bx == by
        both_collide[m] = bool(np.all(bx == by))

    p_k_empirical = both_collide.mean()
    p_single = per_bit_collide.mean(axis=0)  # per-qubit empirical single-bit collision prob
    p_product = float(np.prod(p_single))
    assert abs(p_k_empirical - p_product) < 0.03, (p_k_empirical, p_product, p_single)


def test_charikar_hash_reproduces_1_minus_theta_over_pi():
    rng = np.random.default_rng(3)
    d, n_hashes, trials_per_theta = 6, 1, 400
    thetas = np.linspace(0.2, math.pi - 0.2, 5)
    hits = []
    for theta in thetas:
        hit = np.zeros(trials_per_theta, dtype=np.int8)
        for t in range(trials_per_theta):
            u, y = angle_pair(d, float(theta), rng)
            R = rng.normal(size=(d, 1))
            bu = (u @ R >= 0)[0]
            by = (y @ R >= 0)[0]
            hit[t] = 1 if bu == by else 0
        hits.append(hit)
    curve = collision_curve(thetas, hits)
    theory = charikar_theory(thetas)
    for th_val, mean, lo, hi in zip(curve["theta"], curve["p_mean"], curve["p_lo"], curve["p_hi"]):
        t = 1 - th_val / math.pi
        assert lo - 0.05 <= t <= hi + 0.05, (th_val, t, lo, hi)
