"""Correctness of the CNF encoding, the tensor-network contraction and the classical
baselines. Everything here is checked against exhaustive enumeration, so a passing run
means the counts reported in README Section 5 are exact, not plausible."""
from __future__ import annotations

import math
import random

import pytest

from tn_count.baselines import brute_force_count, brute_force_marginal, dpll_count
from tn_count.feature_models import (CNF, FeatureModel, TEXTBOOK_MODELS, read_dimacs,
                                     write_dimacs)
from tn_count.tn import count, find_path, marginal

OPT_TIME = 0.05          # tiny cotengra budget: these networks are trivial, keep tests < 60 s


def random_3cnf(n_vars: int, ratio: float, rng: random.Random) -> CNF:
    """Uniform random 3-CNF with `round(ratio * n_vars)` clauses over distinct variables."""
    clauses = []
    for _ in range(round(ratio * n_vars)):
        vs = rng.sample(range(1, n_vars + 1), 3)
        clauses.append(tuple(v if rng.random() < 0.5 else -v for v in vs))
    names = [f"v{i + 1}" for i in range(n_vars)]
    return CNF(n_vars=n_vars, clauses=clauses, var_names=names,
               name_to_var={nm: i + 1 for i, nm in enumerate(names)})


def _suite() -> list[CNF]:
    """20 random 3-CNFs with 6-12 variables, straddling the satisfiability threshold
    (clause/variable ratio 3.0-5.5) so that both satisfiable and UNSAT formulas occur."""
    rng = random.Random(12345)
    return [random_3cnf(rng.randint(6, 12), rng.choice([3.0, 3.5, 4.26, 5.0, 5.5]), rng)
            for _ in range(20)]


SUITE = _suite()


def test_tn_count_matches_brute_force():
    counts = []
    for cnf in SUITE:
        path = find_path(cnf, OPT_TIME)
        res = count(cnf, path)
        expected = brute_force_count(cnf)
        assert res.count_int == expected, (cnf.n_vars, len(cnf.clauses), res.count, expected)
        if expected == 0:
            assert res.is_unsat and res.log10_count == float("-inf")
        counts.append(expected)
    assert any(c == 0 for c in counts), "suite should contain UNSAT formulas"
    assert any(c > 0 for c in counts), "suite should contain satisfiable formulas"


def test_tn_marginal_matches_brute_force():
    checked = 0
    for cnf in SUITE:
        if brute_force_count(cnf) == 0:
            continue                      # marginals undefined for UNSAT formulas
        path = find_path(cnf, OPT_TIME)
        denom = count(cnf, path)
        for v in range(1, cnf.n_vars + 1):
            assert marginal(cnf, v, path, denom)[0] == pytest.approx(brute_force_marginal(cnf, v), abs=1e-9)
            checked += 1
    assert checked > 0


def test_dpll_count_matches_brute_force():
    for cnf in SUITE:
        assert dpll_count(cnf).count == brute_force_count(cnf)


# expected counts verified against exhaustive enumeration and the DPLL counter
EXPECTED_TEXTBOOK = {"mobile_phone": 56, "eshop": 1540, "gpl": 1416}


@pytest.mark.parametrize("name", sorted(TEXTBOOK_MODELS))
def test_textbook_model_counts(name):
    fm = TEXTBOOK_MODELS[name]()
    cnf = fm.to_cnf()
    expected = EXPECTED_TEXTBOOK[name]
    assert brute_force_count(cnf) == expected
    assert dpll_count(cnf).count == expected
    res = count(cnf, find_path(cnf, OPT_TIME))
    assert res.count_int == expected
    assert res.log10_count == pytest.approx(math.log10(expected), abs=1e-9)


def test_mobile_phone_marginals_match_brute_force():
    cnf = TEXTBOOK_MODELS["mobile_phone"]().to_cnf()
    path = find_path(cnf, OPT_TIME)
    denom = count(cnf, path)
    for v in range(1, cnf.n_vars + 1):
        assert marginal(cnf, v, path, denom)[0] == pytest.approx(brute_force_marginal(cnf, v), abs=1e-12)
    # the root and every mandatory feature are in every product
    assert marginal(cnf, cnf.var("MobilePhone"), path, denom)[0] == pytest.approx(1.0)
    assert marginal(cnf, cnf.var("Screen"), path, denom)[0] == pytest.approx(1.0)


def test_optional_only_model_counts_8():
    """Root with three optional children: the root is mandatory, each optional feature is
    a free bit, so there are exactly 2**3 = 8 valid products."""
    fm = FeatureModel("optional_only", "Root")
    for c in ("A", "B", "C"):
        fm.optional_child("Root", c)
    cnf = fm.to_cnf()
    assert cnf.n_vars == 4
    assert brute_force_count(cnf) == 8
    assert dpll_count(cnf).count == 8
    assert count(cnf, find_path(cnf, OPT_TIME)).count_int == 8


def test_dimacs_round_trip(tmp_path):
    cnf = TEXTBOOK_MODELS["gpl"]().to_cnf()
    p = tmp_path / "gpl.cnf"
    write_dimacs(cnf, p)
    back = read_dimacs(p)
    assert back.n_vars == cnf.n_vars
    assert back.clauses == cnf.clauses
    assert len(back.var_names) == cnf.n_vars
    assert brute_force_count(back) == brute_force_count(cnf)


def test_unsat_model_counts_zero():
    """A feature model whose cross-tree constraints contradict a mandatory relation has
    no valid product at all; the contraction must return an exact 0, not a NaN."""
    fm = FeatureModel("contradictory", "R")
    fm.mandatory_child("R", "A")
    fm.mandatory_child("R", "B")
    fm.excludes_("A", "B")
    cnf = fm.to_cnf()
    assert brute_force_count(cnf) == 0
    assert dpll_count(cnf).count == 0
    res = count(cnf, find_path(cnf, OPT_TIME))
    assert res.count_int == 0 and res.is_unsat
