"""Unit checks on the pieces: Pauli algebra of the sparse-Pauli-dynamics representation against dense matrices,
Heisenberg evolution against the statevector, Clifford points, Trotter orders against expm, MPS at full bond
dimension, heavy-hex construction, the fast density backend against qcore's stock one, Pauli trajectories against
the exact channel, ZNE weights and the Schmidt helpers."""
import math

import numpy as np
import pytest
from qcore import Circuit, get_backend, Hamiltonian

from ising_dynamics.lattices import chain, heavy_hex
from ising_dynamics.circuits import tfim_step, kicked_ising_step, repeat, z_site, zz_pair, magnetisation
from ising_dynamics.exact import tfim_sparse, psi0, evolve, observables, fidelity, schmidt_weights, entropy_bits, chi_eps
from ising_dynamics.mps import MPSRunner
from ising_dynamics.spd import PauliSum, w_matrix, to_matrix, heisenberg, evolve_steps, conjugate
from ising_dynamics.noisy import (FastDensityBackend, noise_model, fold_global, zne_weights, zne, trajectory_observables,
                                  trajectory_observables_multi)
from qcore.ir import Gate

NUMPY = get_backend("numpy")


def _dense_expval(psi, M):
    return float(np.real(np.vdot(psi, M @ psi)))


def test_pauli_product_sign_matches_dense():
    rng = np.random.default_rng(0)
    n = 3
    for _ in range(50):
        x1, z1, x2, z2 = (int(v) for v in rng.integers(0, 2 ** n, 4))
        lhs = w_matrix(n, x1, z1) @ w_matrix(n, x2, z2)
        sign = (-1) ** bin(z1 & x2).count("1")
        rhs = sign * w_matrix(n, x1 ^ x2, z1 ^ z2)
        assert np.allclose(lhs, rhs)


def test_from_hamiltonian_matches_dense():
    H = Hamiltonian([(0.7, "XYZ"), (-0.2, "ZZI"), (0.5, "IYY")])
    ps = PauliSum.from_hamiltonian(H)
    assert np.allclose(to_matrix(ps), H.to_matrix())


def test_single_gate_conjugation():
    # rx(θ)† Z rx(θ) = cos θ Z + sin θ Y  -> on |0>: cos θ
    ps = PauliSum.from_hamiltonian(z_site(1, 0))
    th = 0.37
    out, _ = conjugate(ps, Gate("rx", (0,), (th,)), 0.0)
    assert len(out) == 2
    assert abs(out.expectation_zero() - math.cos(th)) < 1e-12
    Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1.0, -1.0])
    assert np.allclose(to_matrix(out), math.cos(th) * Z + math.sin(th) * Y)


def test_heisenberg_matches_statevector_random_circuit():
    rng = np.random.default_rng(1)
    n = 5
    c = Circuit(n)
    for _ in range(40):
        kind = rng.integers(0, 4)
        if kind == 0:
            c.rx(float(rng.normal()), int(rng.integers(n)))
        elif kind == 1:
            c.rz(float(rng.normal()), int(rng.integers(n)))
        elif kind == 2:
            c.ry(float(rng.normal()), int(rng.integers(n)))
        else:
            i, j = rng.choice(n, 2, replace=False)
            c.rzz(float(rng.normal()), int(i), int(j))
    psi = NUMPY.statevector(c)
    for obs in (z_site(n, 2), zz_pair(n, 0, 3), magnetisation(n), Hamiltonian([(1.0, "IXYZI")])):
        exact = _dense_expval(psi, obs.to_matrix())
        assert abs(heisenberg(obs, c).expectation_zero() - exact) < 1e-10


def test_evolve_steps_time_series_matches_statevector():
    lat = chain(6)
    step = kicked_ising_step(lat, 0.7)
    res = evolve_steps(z_site(lat.n, lat.bulk), step, 5, delta=0.0)
    assert res["status"] == "ok" and res["steps_done"] == 5
    for k, v in enumerate(res["values"], start=1):
        psi = NUMPY.statevector(repeat(step, k))
        assert abs(v - observables(psi, lat)["z_bulk"]) < 1e-10


def test_clifford_point_is_a_single_term():
    lat = chain(6)
    step = kicked_ising_step(lat, math.pi / 2)
    res = evolve_steps(z_site(lat.n, lat.bulk), step, 6, delta=0.0)
    assert all(t == 1 for t in res["terms"])
    for k, v in enumerate(res["values"], start=1):
        psi = NUMPY.statevector(repeat(step, k))
        assert abs(v - observables(psi, lat)["z_bulk"]) < 1e-10


def test_truncation_bounded_error():
    lat = chain(6)
    step = kicked_ising_step(lat, 0.5)
    exact = evolve_steps(z_site(lat.n, lat.bulk), step, 4, delta=0.0)["values"]
    rough = evolve_steps(z_site(lat.n, lat.bulk), step, 4, delta=1e-2)
    fine = evolve_steps(z_site(lat.n, lat.bulk), step, 4, delta=1e-4)
    assert max(abs(a - b) for a, b in zip(fine["values"], exact)) <= max(abs(a - b) for a, b in zip(rough["values"], exact)) + 1e-12
    assert fine["terms"][-1] >= rough["terms"][-1]


def test_trotter_orders_against_expm():
    lat = chain(6); J = h = 1.0; T = 1.0
    psi_ex = evolve(tfim_sparse(lat, J, h), psi0(lat.n), T)
    err = {}
    for order in (1, 2):
        for k in (10, 20):
            psi = NUMPY.statevector(repeat(tfim_step(lat, J, h, T / k, order), k))
            err[(order, k)] = 1.0 - fidelity(psi, psi_ex)
    assert err[(2, 10)] < err[(1, 10)]
    assert err[(1, 20)] < err[(1, 10)] and err[(2, 20)] < err[(2, 10)]
    assert err[(2, 20)] / err[(2, 10)] < 0.2            # ~ dt^4 for the infidelity of a 2nd-order splitting
    assert err[(1, 20)] / err[(1, 10)] < 0.5             # ~ dt^2


def test_exact_ising_reference_is_physical():
    lat = chain(4)
    psi = evolve(tfim_sparse(lat, 1.0, 1.0), psi0(4), 0.3)
    assert abs(np.vdot(psi, psi).real - 1) < 1e-10
    o = observables(psi, lat)
    assert -1 <= o["z_bulk"] <= 1 and -1 <= o["m"] <= 1 and -1 <= o["zz_bulk"] <= 1
    assert o["z_bulk"] < 1.0                             # the field has started to tilt the spins


def test_heavy_hex_shape():
    for (m, k), n_expected in (((1, 1), 12), ((1, 2), 21)):
        lat = heavy_hex(m, k)
        g = lat.graph()
        assert lat.n == n_expected
        assert set(dict(g.degree()).values()) <= {2, 3}
        deg3 = sum(1 for _, d in g.degree() if d == 3)
        assert deg3 == (0 if (m, k) == (1, 1) else 2)      # shared-edge endpoints are the only degree-3 sites
        assert sum(1 for _, d in g.degree() if d == 2) >= lat.info["n_edge_qubits"]
        assert g.degree(lat.bulk) == max(d for _, d in g.degree()) and lat.bulk_edge in [tuple(sorted(e)) for e in g.edges()]
        assert lat.bandwidth <= 8


def test_mps_full_bond_dimension_is_exact_and_truncation_is_not():
    lat = heavy_hex(1, 1)
    step = kicked_ising_step(lat, 0.8)
    be = get_backend("aer")
    psi = be.statevector(repeat(step, 4))
    r = MPSRunner(lat.n, 64)
    for _ in range(4):
        r.apply(step)
    assert fidelity(r.dense(), psi) > 1 - 1e-8
    r2 = MPSRunner(lat.n, 2)
    for _ in range(4):
        r2.apply(step)
    assert fidelity(r2.dense(), psi) < 0.999


def test_fast_density_matches_stock_backend():
    lat = chain(4)
    circ = repeat(tfim_step(lat, 1.0, 0.8, 0.2, 2), 3)
    nm = noise_model(0.02)
    fast = FastDensityBackend(noise=nm).density_matrix(circ)
    stock = get_backend("density", noise=nm).density_matrix(circ)
    assert np.allclose(fast, stock, atol=1e-12)
    assert abs(FastDensityBackend(noise=None).expval(circ, z_site(4, 2)) - observables(NUMPY.statevector(circ), lat)["z_bulk"]) < 1e-10


def test_trajectories_reproduce_depolarising_channel():
    lat = chain(2)
    c = Circuit(2).x(1)                                   # bulk = 1; after x, <Z_1> = -1; depolarising p: -(1 - p)
    rng = np.random.default_rng(3)
    tr = trajectory_observables(c, lat, p1=0.3, p2=0.0, n_traj=4000, be=NUMPY, rng=rng)
    assert abs(tr["z_bulk"] + 0.7) < 4 * max(tr["se_z_bulk"], 1e-3)
    tr0 = trajectory_observables(c, lat, p1=0.0, p2=0.0, n_traj=3, be=NUMPY, rng=rng)
    assert tr0["z_bulk"] == -1.0 and tr0["se_z_bulk"] == 0.0


def test_folding_preserves_unitary_and_zne_weights():
    lat = chain(4)
    circ = repeat(tfim_step(lat, 1.0, 1.0, 0.3, 1), 2)
    for s in (3, 5):
        f = fold_global(circ, s)
        assert len(f.gates) == s * len(circ.gates)
        assert fidelity(NUMPY.statevector(f), NUMPY.statevector(circ)) > 1 - 1e-10
    assert np.allclose(zne_weights([1, 3, 5], "richardson"), [15 / 8, -5 / 4, 3 / 8])
    assert abs(zne([1.0 + 2 * 1, 1.0 + 2 * 3, 1.0 + 2 * 5], [1, 3, 5], "linear") - 1.0) < 1e-12


def test_schmidt_helpers():
    prod = np.zeros(4, complex); prod[0] = 1
    lam = schmidt_weights(prod, 2)
    assert entropy_bits(lam) < 1e-12 and chi_eps(lam, 1e-3) == 1
    bell = np.zeros(4, complex); bell[0] = bell[3] = 1 / math.sqrt(2)
    lam = schmidt_weights(bell, 2)
    assert abs(entropy_bits(lam) - 1) < 1e-12 and chi_eps(lam, 1e-3) == 2


def test_multi_depth_trajectories_match_single_depth_estimator():
    lat = chain(4)
    step = kicked_ising_step(lat, 0.6)
    aer = get_backend("aer")
    # p = 0: both estimators equal the exact statevector at every depth
    m0 = trajectory_observables_multi(step, lat, [2, 4], 0.0, 0.0, 2, aer, np.random.default_rng(0))
    for d in (2, 4):
        ex = observables(NUMPY.statevector(repeat(step, d)), lat)
        assert abs(m0[str(d)]["z_bulk"] - ex["z_bulk"]) < 1e-10 and abs(m0[str(d)]["m"] - ex["m"]) < 1e-10
    # p > 0: the trajectory mean agrees with the exact density matrix within its standard error
    p1 = 0.05
    exact = FastDensityBackend(noise=noise_model(p1)).expval(repeat(step, 3), z_site(4, lat.bulk))
    m = trajectory_observables_multi(step, lat, [3], p1, 10 * p1, 1500, aer, np.random.default_rng(1))["3"]
    assert abs(m["z_bulk"] - exact) < 4 * m["se_z_bulk"] + 1e-3
