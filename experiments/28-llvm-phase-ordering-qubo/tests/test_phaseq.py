import itertools
import numpy as np
import pytest
from phaseq.llvm import count_instructions, llvm_available, Evaluator, compile_all, PROGRAMS
from phaseq.surrogate import fit, predict, argmin_surrogate, r2, perm_features, spearman
from phaseq.qubo_model import build_qubo, decode, perm_to_x
from phaseq.search import random_search, genetic, hill_climb

IR = """; ModuleID = 't'
define i32 @f(i32 %x) {
entry:
  %y = mul i32 %x, 8
  %z = sdiv i32 %y, 4
  br label %exit

exit:                                             ; preds = %entry
  ret i32 %z
}

attributes #0 = { noinline }
"""


def test_count_instructions_skips_labels_comments_and_attributes():
    assert count_instructions(IR) == 4


def _synthetic(k, rng):
    theta = np.concatenate([[10.0], rng.normal(size=k * (k - 1) // 2)])
    return theta, {p: float(perm_features(p, k, "precedence") @ theta) for p in itertools.permutations(range(k))}


def test_precedence_surrogate_exact_and_qubo_matches():
    rng = np.random.default_rng(0); k = 5
    theta, table = _synthetic(k, rng)
    th = fit(table, k, "precedence")
    assert abs(r2(th, table, k, "precedence") - 1.0) < 1e-9
    q, meta = build_qubo(th, k, "precedence")
    for p in itertools.permutations(range(k)):
        assert abs(q.energy(perm_to_x(p, k)) - table[p]) < 1e-7
    pm = argmin_surrogate(th, k, "precedence")
    assert abs(table[pm] - min(table.values())) < 1e-9
    # infeasible assignments cost more than any permutation
    x = perm_to_x(pm, k); x[0] = 1 - x[0]
    assert q.energy(x) > max(table.values())


def test_decode_valid_and_repair():
    k = 4
    for p in itertools.permutations(range(k)):
        perm, ok = decode(perm_to_x(p, k), k); assert ok and perm == p
    x = np.zeros(16); x[0] = 1; x[4] = 1          # two passes claim slot 0
    perm, ok = decode(x, k)
    assert not ok and sorted(perm) == list(range(k))


def test_search_baselines_respect_budget_and_find_optimum_with_full_budget():
    rng = np.random.default_rng(1); k = 4
    theta, table = _synthetic(k, rng)
    cost = lambda p: table[p]
    opt = min(table.values())
    p, v, n = random_search(cost, k, 24, rng); assert n == 24 and abs(v - opt) < 1e-9
    p, v, n = genetic(cost, k, 24, rng); assert n <= 24 + 8
    p, v, n = hill_climb(cost, k, (0, 1, 2, 3), 50); assert n <= 50 and v <= table[(0, 1, 2, 3)]


@pytest.mark.skipif(not llvm_available(), reason="LLVM opt not installed")
def test_llvm_pipeline_costs_and_cache():
    names = compile_all(); assert "dot" in names
    ev = Evaluator(use_cache=True)
    c0 = ev.cost("dot", ("instcombine<no-verify-fixpoint>", "gvn"))
    calls = ev.calls
    assert ev.cost("dot", ("instcombine<no-verify-fixpoint>", "gvn")) == c0 and ev.calls == calls   # memoised
    assert ev.baseline("dot") > c0                                                                 # passes remove instructions
