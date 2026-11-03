"""Unit tests of the factoring encodings against brute force."""
import itertools
import numpy as np
import pytest

from qubo_factoring.data import Semiprime, semiprimes, primes_below, candidates
from qubo_factoring.encoding import build, column_system, fix_known_bits, peval, psubst
from qubo_factoring.audit import all_energies, audit, direct_landscape
from qubo_factoring import bench

SMALL = [Semiprime(209, 11, 19), Semiprime(247, 13, 19), Semiprime(377, 13, 29), Semiprime(851, 23, 37),
         Semiprime(1003, 17, 59), Semiprime(2419, 41, 59), Semiprime(323, 17, 19)]
VARIANTS = ["table", "table+elim", "block2+elim", "direct+elim", "direct", "table+elim+sym"]


def test_generator_balanced_semiprimes():
    P = set(primes_below(1 << 12).tolist())
    for n in range(8, 22):
        a = semiprimes(n, 5, 0)
        assert a == semiprimes(n, 5, 0)                       # deterministic
        assert semiprimes(n, 8, 0)[:len(a)] == a              # prefix property
        for sp in a:
            assert sp.p < sp.q and sp.p in P and sp.q in P and sp.N.bit_length() == n
            assert abs(sp.bp - sp.bq) <= 1
    assert [s.N for s in candidates(8)] == [143, 187, 209, 221, 247, 253]


def test_all_energies_matches_qubo_energy():
    rng = np.random.default_rng(1)
    for n in (1, 3, 7, 10):
        Q = np.triu(rng.integers(-6, 7, (n, n)).astype(float))
        E = all_energies(Q, 2.5)
        for s in rng.integers(0, 1 << n, 50):
            x = np.array([(s >> i) & 1 for i in range(n)])
            assert E[s] == pytest.approx(x @ Q @ x + 2.5)


@pytest.mark.parametrize("sp", SMALL, ids=lambda s: str(s.N))
def test_ground_states_are_exactly_the_factorisations(sp):
    """Every variant: H >= 0, the planted factorisation has H = 0, and the zero-energy states are exactly the
    factor assignments (1, or 2 with the p <-> q swap; 1 with symmetry breaking)."""
    for v in VARIANTS:
        kw = bench.VARIANTS[v]
        if kw.get("sym_break") and sp.bp != sp.bq:
            continue
        enc = build(sp, lam=1.0, **kw)
        if enc.n_vars > 20:
            continue
        assert enc.qubo.energy(enc.planted()) == pytest.approx(0.0)
        if enc.n_vars == 0:
            continue
        E = all_energies(enc.qubo.Q, enc.qubo.offset)
        assert E.min() == pytest.approx(0.0)
        a = audit(enc, 20, basin=False, proxy=False)
        assert a["ground_all_factor"] and a["planted_is_ground"]
        expected = 1 if (kw.get("sym_break") or sp.bp != sp.bq) else 2
        if v == "block2+elim":
            # boundary carries keep the column carry bits, so one factorisation can have several carry patterns
            assert a["n_ground"] >= expected and a["n_ground"] % expected == 0, (v, a["n_ground"])
        else:
            assert a["n_ground"] == expected, (v, a["n_ground"])
        assert a["gap"] is None or a["gap"] >= 1 - 1e-9     # integer coefficients, lam = 1 (None: every state is ground)


def test_qcore_bruteforce_agrees_on_tiny_instance():
    enc = build(Semiprime(247, 13, 19), lam=1.0)
    e, x = enc.qubo.bruteforce()
    assert e == pytest.approx(0.0) and enc.success(x)[0]


def test_preprocessing_is_sound_on_larger_instances():
    """Substitutions and every block equation hold on the planted factorisation (n up to 30 bits)."""
    for n in range(10, 31, 2):
        for sp in semiprimes(n, 3, 7):
            for v in ("table+elim", "block2+elim", "direct+elim"):
                enc = build(sp, lam=1.0, **bench.VARIANTS[v])
                val = enc.full_values(sp.p, sp.q)
                S = enc.system
                for var, (c0, s, y) in S.subst.items():
                    if var in val and (s == 0 or y in val):
                        assert val[var] == c0 + (s * val[y] if s else 0), (sp.N, S.names[var])
                x = enc.planted()
                assert enc.qubo.energy(x) == 0.0 and enc.success(x)[0]


def test_direct_form_is_N_minus_pq_squared():
    """Direct form = ((N - p q) / 2)^2: p, q odd make N - p q even and the block gcd (2) is divided out."""
    sp = Semiprime(2419, 41, 59)
    enc = build(sp, lam=1.0, **bench.VARIANTS["direct"])
    rng = np.random.default_rng(0)
    for _ in range(40):
        p = int(rng.integers(1 << (sp.bp - 1), 1 << sp.bp)) | 1 | (1 << (sp.bp - 1))
        q = int(rng.integers(1 << (sp.bq - 1), 1 << sp.bq)) | 1 | (1 << (sp.bq - 1))
        x = enc.assignment_for(p, q)                          # aux = products: Rosenberg terms vanish
        assert enc.qubo.energy(x) == pytest.approx(((sp.N - p * q) // 2) ** 2)


def test_rosenberg_penalty_and_column_identity():
    sp = Semiprime(851, 23, 37)
    S = column_system(sp); fix_known_bits(S)
    # sum_j 2^j E_j = p q - N for arbitrary p, q once carries are set by long multiplication
    enc = build(sp, elim=False, block=1, lam=1.0)
    for p, q in [(23, 37), (17, 53), (31, 33)]:
        val = enc.full_values(p, q)
        tot = sum((1 << j) * peval(poly, val) for j, poly in enc.system.cols.items())
        assert tot == p * q - sp.N
    for u, v, w in itertools.product([0, 1], repeat=3):
        R = 3 * w + u * v - 2 * u * w - 2 * v * w
        assert R >= 0 and (R == 0) == (w == u * v)


def test_quartic_landscape_and_variable_counts():
    sp = Semiprime(1003, 17, 59)
    d = direct_landscape(sp)
    assert d["n_ground"] == 1 and d["uniform_ground"] == pytest.approx(1 / 2 ** d["free"])
    full = build(sp, elim=False, block=1)
    red = build(sp, elim=True, block=1)
    assert red.n_vars <= full.n_vars and red.info["free_pq"] <= full.info["free_pq"]
    dr = build(sp, elim=True, block=None)
    assert dr.info["n_carry"] == 0 and dr.info["qubo_range"] >= red.info["qubo_range"]
