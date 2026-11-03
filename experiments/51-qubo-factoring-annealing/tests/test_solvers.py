"""Solver, referee and QAOA plumbing tests."""
import numpy as np
import pytest

from qubo_factoring.data import Semiprime, semiprimes
from qubo_factoring.encoding import build
from qubo_factoring.audit import audit
from qubo_factoring import solvers, classical, bench, qaoa


def test_sa_neal_matches_qcore_solve_sa():
    enc = build(Semiprime(2419, 41, 59), lam=1.0)
    e_q, x_q = enc.qubo.solve_sa(num_reads=64, seed=3, num_sweeps=256)
    r = solvers.sa_neal(enc.qubo, 64, 256, 3)
    E = solvers.qubo_energies(enc.qubo.Q, enc.qubo.offset, r["samples"])
    assert E.min() == pytest.approx(e_q)
    assert r["evals_per_sample"] == 256 * enc.n_vars


def test_local_search_success_equals_exact_basin():
    """RR-LS (steepest descent, lowest-index ties) succeeds per restart with the exact basin fraction."""
    enc = build(Semiprime(851, 23, 37), lam=1.0)
    a = audit(enc, 20, proxy=False)
    r = solvers.rr_local_search(enc.qubo, 20000, 0)
    p = enc.success(r["samples"]).mean()
    se = np.sqrt(a["basin_factor"] * (1 - a["basin_factor"]) / 20000)
    assert abs(p - a["basin_factor"]) < 5 * se
    E = solvers.qubo_energies(enc.qubo.Q, enc.qubo.offset, r["samples"])
    assert np.isclose(E == 0, True).mean() == pytest.approx(a["basin_ground"], abs=5 * se + 1e-3)


def test_uniform_control_exact_probability():
    enc = build(Semiprime(3763, 53, 71), lam=1.0)
    u = bench.uniform_arm(enc, 1 << 15, 11)
    assert u["p_exact"] == pytest.approx(1 / 2 ** u["live_pq_bits"])
    assert abs(u["p"] - u["p_exact"]) < 5 * np.sqrt(u["p_exact"] / (1 << 15))


def test_classical_referees():
    for n in (12, 20, 28):
        for sp in semiprimes(n, 2, 0):
            assert classical.trial_division(sp.N)[0] == sp.p
            assert classical.pollard_brent(sp.N, 1)[0] in (sp.p, sp.q)
            assert classical.fermat(sp.N)[0] in (sp.p, sp.q)
    m = classical.milp_factor(Semiprime(10573, 97, 109), 20.0)
    assert m["solved"]


def test_dsb_sqa_run_and_decode():
    enc = build(Semiprime(377, 13, 29), lam=1.0)
    d = solvers.dsb(enc.qubo, 32, 128, 0)
    s = solvers.sqa(enc.qubo, 8, 4, 0.01, 32, 0)
    for r in (d, s):
        assert r["samples"].shape[1] == enc.n_vars and set(np.unique(r["samples"])) <= {0, 1}
    assert enc.success(s["samples"]).any() or enc.success(d["samples"]).any()


def test_qaoa_cost_diagonal_is_the_qubo():
    enc = build(Semiprime(247, 13, 19), lam=1.0)
    H, scale = qaoa.cost_hamiltonian(enc.qubo)
    D = H.diagonal() * scale
    n = enc.n_vars
    for b in range(1 << n):
        x = np.array([(b >> (n - 1 - q)) & 1 for q in range(n)])
        assert D[b] == pytest.approx(enc.qubo.energy(x))
    assert qaoa.success_mask_bigendian(enc).mean() == pytest.approx(1 / 8)
