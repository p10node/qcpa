import numpy as np
from qcore import get_backend, Hamiltonian
from qcore.optim import parameter_shift_grad
from qfl_attack.vqc import VQCClient
from qfl_attack.baselines import LogisticClient, MLPClient
from qfl_attack.attack import invert, match_and_score, jacobian_identifiability
from qfl_attack.data import digits_pca


def test_sim_matches_qcore_and_parameter_shift():
    be = get_backend("numpy"); X, y = digits_pca(4)
    for L, r in ((1, 1), (2, 1), (1, 2)):
        cl = VQCClient(4, L, r, seed=1); x = X[3]
        H = Hamiltonian([(1.0, "ZIII")])
        assert abs(cl.f(x[None, :])[0] - be.expval(cl.qcore_circuit(x), H)) < 1e-10
        # gradient of <Z0> w.r.t. theta via qcore parameter shift == adjoint simulator
        def f_theta(th):
            return be.expval(cl.qcore_circuit(x, th), H)
        ps = parameter_shift_grad(f_theta)(cl.theta)
        from qfl_attack.sim import expval_and_grad
        _, G = expval_and_grad(cl.anz, cl.anz.angles(x[None, :], cl.theta))
        Gt = np.zeros(cl.anz.n_theta); np.add.at(Gt, cl.anz.t_idx, G[0, cl.anz.t_slot])
        assert np.allclose(Gt, ps, atol=1e-8)


def test_linear_client_b1_is_exactly_invertible():
    X, y = digits_pca(4); lc = LogisticClient(4)
    g = lc.batch_grad(X[:1], y[:1])
    assert np.allclose(lc.invert_single(g), X[0], atol=1e-9)
    xh, yh, obj, _ = invert(lc, lc.theta, g, 1, 4, restarts=2, maxiter=100)
    sc = match_and_score(X[:1], y[:1], xh, yh)
    assert sc["mse"] < 1e-6 and sc["label_acc"] == 1.0


def test_jacobian_rank_is_light_cone_limited():
    # L = 1 with Z_0 readout: only x_0 enters the gradient -> rank 1
    X, y = digits_pca(6); cl = VQCClient(6, 1, 1, seed=0)
    ident = jacobian_identifiability(cl, cl.theta, X[:1], y[:1])
    assert ident["rank"] == 1
    cl2 = VQCClient(6, 2, 1, seed=0)
    assert jacobian_identifiability(cl2, cl2.theta, X[:1], y[:1])["rank"] >= 3


def test_mlp_attack_recovers_single_example():
    X, y = digits_pca(4); ml = MLPClient(4, 16, seed=0)
    g = ml.batch_grad(X[:1], y[:1])
    xh, yh, obj, _ = invert(ml, ml.theta, g, 1, 4, restarts=3, maxiter=150)
    assert match_and_score(X[:1], y[:1], xh, yh)["mse"] < 1e-3
