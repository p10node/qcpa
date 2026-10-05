import numpy as np

from qcore import Circuit, Hamiltonian, get_backend

from hp_fold import qaoa_diag as qd
from hp_fold.hp import build_landscape
from hp_fold.qaoa import qaoa_circuit          # copied from experiment 01, used here only as a reference


def test_zero_angles_give_uniform_distribution():
    L = build_landscape("HPHPPH")
    for p in (1, 2, 3):
        psi = qd.qaoa_state(L.E_pen, L.n, [0.0] * p, [0.0] * p)
        probs = np.abs(psi) ** 2
        assert abs(probs.sum() - 1) < 1e-12
        assert np.abs(probs - 1.0 / L.M).max() < 1e-14
        # and the expectation is then the mean of the diagonal
        assert abs(qd.expectation(psi, L.E_pen) - L.E_pen.mean()) < 1e-10


def test_initial_state_and_mixer_match_qcore_backend():
    be = get_backend("numpy", seed=0)
    n, beta = 5, 0.37
    c = Circuit(n)
    for q in range(n):
        c.h(q)
    for q in range(n):
        c.rx(2 * beta, q)
    ref = be.statevector(c)
    ours = qd.apply_mixer(qd.initial_state(n), beta, n)
    assert np.abs(ref - ours).max() < 1e-12


def test_diagonal_qaoa_matches_circuit_qaoa_on_a_2_local_hamiltonian():
    """qaoa.py (experiment 01) only supports <= 2-local diagonal terms; on such a Hamiltonian
    it must agree with the elementwise-phase implementation. Sign convention: qaoa.py applies
    exp(-i gamma C) with C = -H, i.e. exp(+i gamma H), so gamma -> -gamma."""
    be = get_backend("numpy", seed=0)
    n, p = 5, 2
    rng = np.random.default_rng(0)
    H = Hamiltonian.ising(n, {i: float(rng.normal()) for i in range(n)},
                          {(i, j): float(rng.normal()) for i in range(n) for j in range(i + 1, n)})
    E = H.diagonal()
    g, b = [0.31, 0.47], [0.22, 0.13]
    ref = be.statevector(qaoa_circuit(H, [-x for x in g], b))
    ours = qd.qaoa_state(E, n, g, b)
    assert np.abs(ref - ours).max() < 1e-10
    assert abs(be.expval(qaoa_circuit(H, [-x for x in g], b), H) - qd.expectation(ours, E)) < 1e-10


def test_qaoa_lowers_the_objective_and_metrics_are_consistent():
    L = build_landscape("HPHPPH")
    E_contacts = -L.contacts_all.astype(float)
    x, fval, nfev = qd.optimize(L.E_free, L.n, 1, maxiter=60)
    assert fval < L.E_free.mean()
    psi = qd.qaoa_state(L.E_free, L.n, x[:1], x[1:])
    m = qd.sample_metrics(np.abs(psi) ** 2, L.feasible, L.optimal, E_contacts, L.E_min)
    assert 0 <= m["p_optimal"] <= m["p_feasible"] <= 1
    assert 0 <= m["approx_ratio_feasible"] <= 1


def test_grid_search_reproduces_pointwise_expectation():
    L = build_landscape("HHHH")
    gp = qd.grid_p1(L.E_pen, L.n, 8, feasible=L.feasible, optimal=L.optimal,
                    E_contacts=-L.contacts_all.astype(float))
    f = qd.energy_fn(L.E_pen, L.n, 1)
    for i in (0, 3, 7):
        for j in (1, 5):
            assert abs(gp["Z"][i, j] - f([gp["gammas"][i], gp["betas"][j]])) < 1e-10
    assert (gp["PO"] <= gp["PF"] + 1e-12).all()
