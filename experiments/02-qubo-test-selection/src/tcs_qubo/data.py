"""Synthetic + hand-crafted regression-test-selection instances.

Every instance is a set of tests i=1..N, each with a runtime cost c_i, a flakiness
probability f_i in [0,1], and a set of requirements (statements/branches/features)
it covers, S_i subset of R. Feasibility (every requirement covered by >= 1 test) is
guaranteed by construction -- see `generate_instance`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

FLAKY_THRESHOLD = 0.3  # a test with flakiness > this is counted as "flaky" for reporting


@dataclass(frozen=True)
class TestCase:
    name: str
    cost: float               # runtime, arbitrary units (~seconds)
    flakiness: float          # P(spurious fail) in [0, 1]
    covers: frozenset[int]    # requirement indices this test exercises

    @property
    def is_flaky(self) -> bool:
        return self.flakiness > FLAKY_THRESHOLD


@dataclass(frozen=True)
class Instance:
    name: str
    tests: list[TestCase]
    n_requirements: int
    meta: dict = field(default_factory=dict)

    @property
    def n_tests(self) -> int:
        return len(self.tests)

    @property
    def n_flaky(self) -> int:
        return sum(1 for t in self.tests if t.is_flaky)


def coverage_matrix(instance: Instance) -> np.ndarray:
    """Shape (n_requirements, n_tests); A[r, i] = 1 iff test i covers requirement r."""
    n, r = instance.n_tests, instance.n_requirements
    A = np.zeros((r, n))
    for i, t in enumerate(instance.tests):
        for req in t.covers:
            A[req, i] = 1.0
    return A


def generate_instance(n_tests: int, seed: int, r_ratio: float = 1.5,
                       min_cov: int = 2, max_cov: int = 5,
                       forced_flaky_frac: float = 0.15) -> Instance:
    """Seeded synthetic instance.

    * n_requirements ~= r_ratio * n_tests.
    * each test covers Uniform{min_cov..max_cov} distinct requirements.
    * every requirement is covered by >= 1 test (uncovered ones are patched onto a
      random test after the initial random draw, which keeps the instance always
      solvable while leaving the coverage matrix otherwise unbiased).
    * costs ~ Lognormal(0, 0.6) (median cost 1.0, heavy right tail like real test
      suites where a few integration tests dominate wall-clock time).
    * flakiness ~ Beta(1, 8) (mean ~0.11, most tests near-deterministic), with a
      forced_flaky_frac fraction of tests overridden to f in (0.3, 1.0] so the
      instance always contains a non-trivial flaky-test population.
    """
    rng = np.random.default_rng(seed)
    n_req = max(n_tests, round(r_ratio * n_tests))

    covers_list: list[set[int]] = []
    for _ in range(n_tests):
        k = int(rng.integers(min_cov, max_cov + 1))
        covers_list.append(set(int(v) for v in rng.choice(n_req, size=k, replace=False)))

    covered_by = [[] for _ in range(n_req)]
    for i, cs in enumerate(covers_list):
        for r in cs:
            covered_by[r].append(i)
    uncovered = [r for r in range(n_req) if not covered_by[r]]
    for r in uncovered:
        i = int(rng.integers(0, n_tests))
        covers_list[i].add(r)
        covered_by[r].append(i)

    costs = rng.lognormal(mean=0.0, sigma=0.6, size=n_tests)
    flaky = rng.beta(1.0, 8.0, size=n_tests)
    n_forced = max(1, round(forced_flaky_frac * n_tests))
    forced_idx = rng.choice(n_tests, size=n_forced, replace=False)
    for i in forced_idx:
        flaky[i] = 0.3 + float(rng.beta(1.0, 8.0)) * 0.7  # push into (0.3, 1.0]

    tests = [TestCase(name=f"test_{i:02d}", cost=float(costs[i]), flakiness=float(flaky[i]),
                       covers=frozenset(covers_list[i])) for i in range(n_tests)]
    return Instance(name=f"synthetic_n{n_tests}_seed{seed}", tests=tests, n_requirements=n_req,
                     meta={"seed": seed, "n_tests": n_tests, "n_requirements": n_req,
                           "forced_flaky_idx": sorted(int(i) for i in forced_idx)})


def defects4j_style_instance() -> Instance:
    """A hand-crafted 10-test instance modelled on a Defects4J-style module (Just et al.,
    "Defects4J: A Database of Existing Faults to Enable Controlled Testing Studies for Java
    Programs", ISSTA 2014) -- specifically the shape of the `commons-math` Fraction class test
    suite: a mix of cheap arithmetic unit tests and a few slower tests known in the flaky-test
    literature to be sensitive to floating-point rounding, locale, or timezone (see Luo et al.,
    FSE 2014, "An Empirical Analysis of Flaky Tests"; Lam et al., arXiv:1906.10390, iDFlakies).

    Requirements 0-14 stand in for the statements/branches of the module under test; no single
    test covers all of them, so full coverage always requires combining several tests.
    """
    rows = [
        ("testAdditionOverflow", 0.08, 0.02, {0, 1}),
        ("testSubtraction", 0.07, 0.01, {1, 2}),
        ("testMultiplicationOverflow", 0.09, 0.02, {2, 3}),
        ("testDivideByZero", 0.06, 0.01, {3, 4}),
        ("testReducedForm", 0.12, 0.05, {4, 5, 6}),
        ("testDoubleValueForLargeNumeratorAndDenominator", 0.35, 0.42, {6, 7, 8}),  # FP-precision flake
        ("testCompareTo", 0.10, 0.03, {7, 8, 9}),
        ("testEqualsAndHashCode", 0.11, 0.04, {9, 10}),
        ("testConstructorRoundingEdgeCases", 0.40, 0.55, {10, 11, 12}),  # rounding-mode flake
        ("testToStringLocaleDependent", 0.15, 0.60, {12, 13, 14}),       # locale/timezone flake
    ]
    tests = [TestCase(name=n, cost=c, flakiness=f, covers=frozenset(cov)) for n, c, f, cov in rows]
    return Instance(name="defects4j_style_fraction", tests=tests, n_requirements=15,
                     meta={"source": "hand-crafted, modelled on commons-math Fraction (Defects4J)"})
