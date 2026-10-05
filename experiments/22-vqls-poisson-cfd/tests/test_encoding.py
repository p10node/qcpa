import numpy as np
import pytest

from qcore import get_backend, Hamiltonian

from vqls_cfd.poisson import (PoissonOperator, pauli_decompose, lcu_to_matrix, pauli_matrix,
                              laplacian_1d_periodic, laplacian_1d_neumann, shift_matrix,
                              block_encoding_cost)
from vqls_cfd.flow import (TaylorGreen, LidDrivenCavity, run_loop, predictor, divergence_of,
                           gradient_of, step)
from vqls_cfd.classical import solve_direct, solve_cg, solve_multigrid
from vqls_cfd.vqls import (VQLSProblem, ansatz_state, ansatz_circuit, ansatz_stats, n_params,
                           householder_prepare, solve_lbfgs, ShotCost)


# ---------------------------------------------------------------- LCU decomposition
@pytest.mark.parametrize("N,bc", [(4, "periodic"), (8, "periodic"), (4, "neumann"), (8, "neumann")])
def test_lcu_reproduces_dense_matrix(N, bc):
    op = PoissonOperator(N, bc)
    np.testing.assert_allclose(lcu_to_matrix(op.lcu), op.A, atol=1e-12)
    # every string must have an even number of Ys (A is real symmetric)
    for _, s in op.lcu:
        assert s.count("Y") % 2 == 0
    assert op.n_terms == 2 * op.n_terms_1d - 1


def test_periodic_laplacian_is_2I_minus_S_minus_Sdag():
    for N in (4, 8, 16):
        S = shift_matrix(N)
        np.testing.assert_allclose(laplacian_1d_periodic(N), 2 * np.eye(N) - S - S.T, atol=1e-13)
    # the documented small decompositions
    assert set(pauli_decompose(laplacian_1d_periodic(4))) == {(2.0, "II"), (-1.0, "IX"), (-1.0, "XX")}


def test_pauli_decomposition_roundtrip_on_random_symmetric_matrix():
    rng = np.random.default_rng(0)
    M = rng.normal(size=(16, 16))
    M = M + M.T
    terms = pauli_decompose(M)
    np.testing.assert_allclose(lcu_to_matrix(terms), M, atol=1e-12)


def test_lcu_strings_match_qcore_hamiltonian_convention():
    """qcore indexes Pauli strings by qubit (paulis[q]) on big-endian statevectors."""
    op = PoissonOperator(4, "periodic")
    H = Hamiltonian([(c, s) for c, s in op.lcu])
    np.testing.assert_allclose(H.to_matrix().real, op.A, atol=1e-12)


def test_block_encoding_accounting_is_declared_not_implemented():
    info = block_encoding_cost(PoissonOperator(8, "periodic"))
    assert info["block_encoding_implemented"] is False
    assert info["block_encoding_select_controlled_paulis"] == info["lcu_terms"]


# ---------------------------------------------------------------- projection / divergence
@pytest.mark.parametrize("N", [4, 8])
def test_exact_projection_gives_zero_discrete_divergence_periodic(N):
    case, op = TaylorGreen(N), PoissonOperator(N, "periodic")
    rows, _, _ = run_loop(case, op, lambda o, b, s: solve_direct(o, b), 5)
    for r in rows:
        assert r["div_l2"] < 1e-13, r
    assert rows[-1]["err_l2"] < 0.02       # staggered Taylor-Green stays close to the analytic field


def test_exact_projection_gives_zero_divergence_cavity_neumann():
    case, op = LidDrivenCavity(8), PoissonOperator(8, "neumann")
    rows, _, _ = run_loop(case, op, lambda o, b, s: solve_direct(o, b), 8)
    assert rows[-1]["div_l2"] < 1e-13
    assert rows[-1]["umax"] <= 1.01


def test_div_grad_equals_minus_laplacian_over_h2():
    for case, op in ((TaylorGreen(8), PoissonOperator(8, "periodic")),
                     (LidDrivenCavity(8), PoissonOperator(8, "neumann"))):
        rng = np.random.default_rng(1)
        p = rng.normal(size=(case.N, case.N))
        gx, gy = gradient_of(case, p)
        dg = divergence_of(case, gx, gy)
        np.testing.assert_allclose(-(case.h ** 2) * dg.reshape(-1), op.A @ p.reshape(-1), atol=1e-10)


def test_classical_solvers_agree_with_direct():
    op = PoissonOperator(8, "periodic")
    rng = np.random.default_rng(2)
    b = rng.normal(size=op.dim)
    b -= b.mean()
    xd, _ = solve_direct(op, b)
    assert op.residual(xd, b) < 1e-12
    for fn, tol in ((solve_cg, 1e-8), (solve_multigrid, 1e-8)):
        x, info = fn(op, b, tol=tol)
        assert np.linalg.norm(x - xd) / np.linalg.norm(xd) < 1e-5, info


# ---------------------------------------------------------------- ansatz
@pytest.mark.parametrize("n,L", [(4, 2), (6, 3)])
def test_ansatz_kernel_matches_qcore_backend(n, L):
    rng = np.random.default_rng(3)
    th = rng.uniform(-np.pi, np.pi, n_params(n, L))
    psi = get_backend("numpy").statevector(ansatz_circuit(th, n, L))
    np.testing.assert_allclose(np.abs(psi.imag).max(), 0.0, atol=1e-14)
    np.testing.assert_allclose(ansatz_state(th, n, L), psi.real, atol=1e-12)
    st = ansatz_stats(n, L)
    assert st["n_params"] == n * (L + 1) and st["two_qubit_gates"] == L * n


def test_state_preparation_oracle_loads_b():
    rng = np.random.default_rng(4)
    b = rng.normal(size=16)
    U = householder_prepare(b)
    np.testing.assert_allclose(U @ U.T, np.eye(16), atol=1e-12)
    np.testing.assert_allclose(U[:, 0], b / np.linalg.norm(b), atol=1e-12)


# ---------------------------------------------------------------- VQLS cost
def _problem(N=4):
    case, op = TaylorGreen(N), PoissonOperator(N, "periodic")
    u, v = case.initial()
    us, vs = predictor(case, u, v)
    b = -(case.h ** 2) * divergence_of(case, us, vs) / case.dt
    b = (b - b.mean()).reshape(-1)
    return case, op, b, VQLSProblem(op.A, b, op.lcu, op.n_qubits)


def test_both_costs_vanish_on_the_exact_solution_state():
    _, op, b, pb = _problem(4)
    x, _ = solve_direct(op, b)
    psi = x / np.linalg.norm(x)
    cg, cl, den = pb.costs(psi)
    assert cg < 1e-20 and cl < 1e-20
    # and the recovered scale reproduces the solution
    xr, alpha = pb.recover(psi)
    np.testing.assert_allclose(xr, x, atol=1e-10)
    np.testing.assert_allclose(alpha, np.linalg.norm(x), atol=1e-10)


def test_costs_are_nonnegative_and_obey_the_local_global_bounds():
    """Bravo-Prieto et al.: C_G >= C_L >= C_G / n."""
    _, op, b, pb = _problem(4)
    rng = np.random.default_rng(5)
    n = op.n_qubits
    for _ in range(20):
        psi = rng.normal(size=op.dim)
        psi /= np.linalg.norm(psi)
        cg, cl, _ = pb.costs(psi)
        assert cg >= -1e-12 and cl >= -1e-12
        assert cl <= cg + 1e-9
        assert cl >= cg / n - 1e-9


def test_cost_is_invariant_under_adding_the_nullspace_constant():
    """A is singular on constants and the projection step ignores p -> p + c, so the residual
    of the recovered solution must not change when the constant mode is added."""
    _, op, b, pb = _problem(4)
    x, _ = solve_direct(op, b)
    for c in (0.0, 0.5, 5.0):
        y = x + c
        psi = y / np.linalg.norm(y)
        xr, _ = pb.recover(psi)
        assert np.linalg.norm(op.A @ xr - b) / np.linalg.norm(b) < 1e-10


@pytest.mark.parametrize("kind", ["global", "local"])
def test_parameter_shift_gradient_matches_finite_differences(kind):
    _, op, b, pb = _problem(4)
    rng = np.random.default_rng(6)
    n, L = op.n_qubits, 2
    th = rng.uniform(-np.pi, np.pi, n_params(n, L))
    g, c = pb.grad(th, L, kind)
    np.testing.assert_allclose(c, pb.cost(th, L, kind), atol=1e-12)
    eps = 1e-5
    fd = np.zeros_like(th)
    for k in range(len(th)):
        tp, tm = th.copy(), th.copy()
        tp[k] += eps
        tm[k] -= eps
        fd[k] = (pb.cost(tp, L, kind) - pb.cost(tm, L, kind)) / (2 * eps)
    np.testing.assert_allclose(g, fd, atol=1e-6, rtol=1e-4)


def test_vqls_solves_the_4_qubit_step_and_recovers_the_norm():
    _, op, b, pb = _problem(4)
    x_ref, _ = solve_direct(op, b)
    rng = np.random.default_rng(7)
    r = solve_lbfgs(pb, 2, rng.uniform(-np.pi, np.pi, n_params(4, 2)), x_ref,
                    kind="global", maxiter=400)
    assert r.cost < 1e-8
    assert r.residual < 1e-3 and r.sol_err < 1e-3


def test_shot_estimator_is_unbiased_for_the_cost():
    _, op, b, pb = _problem(4)
    rng = np.random.default_rng(8)
    th = rng.uniform(-np.pi, np.pi, n_params(4, 2))
    sc = ShotCost(pb, 2, 20000, rng)
    draws = np.array([sc(th, "global") for _ in range(25)])
    assert abs(draws.mean() - pb.cost(th, 2, "global")) < 5 * draws.std() / np.sqrt(len(draws)) + 0.02
    assert sc.n_tests == 25 * sc.tests_per_global
