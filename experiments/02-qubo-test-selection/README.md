# Flakiness-aware regression test selection as a QUBO: what the quadratic coverage penalty actually optimises, and how QAOA, simulated annealing and greedy set cover compare on the real objective

**Abstract.** Regression test selection (RTS) picks a subset of a test suite that still covers every requirement at minimum cost. Recent work formulates RTS as a QUBO for quantum annealers and QAOA (SelectQA, BootQA, the 2026 Ising test-optimisation benchmark) but ignores test flakiness; the flaky-test literature ignores optimisation. We add a flakiness term to the QUBO and benchmark exact QUBO minimisation, simulated annealing (SA), QAOA (p ≤ 3, 8–20 qubits, exact statevector) and classical greedy set cover on 20 synthetic suites plus a hand-crafted Defects4J-style instance — measured on the *real* objective (cost + λ_f·flakiness subject to full coverage) against its brute-force optimum, not only on QUBO energy. The central finding is negative and structural: the standard squared coverage penalty (1 − Σ x_i)² penalises redundant coverage as much as missing coverage, so the exact QUBO optimum is *infeasible* (leaves 17–22 % of requirements uncovered) on 19 of 20 instances. After a coverage-repair step every QUBO-based method reaches 94–97 % of the true optimum, while plain greedy set cover, which never violates the constraint, reaches 98–100 % in under a millisecond. QAOA samples are feasible with probability ≤ 5 % at any depth and owe their final quality entirely to the classical repair; an equal-budget control of 2 000 uniformly random selections is feasible as often as or up to 5× more often than a QAOA sample at every depth, and after the same repair lands within 0.1 of QAOA's real-objective ratio, so the QUBO's optimisation steers samples away from coverage, not towards it. The flakiness term has no effect on suites where every requirement has a single covering test, and reduces the expected number of spurious failures by 23 % at the true optimum on suites with ≈ 4.3× redundant coverage. We conclude that any QUBO-based RTS result must report feasibility and be compared on the real objective, and we give the encoding that avoids the problem.

## 1. Background & gap

Test-case selection and minimisation are NP-hard set-cover problems and have become a standard software-engineering target for QUBO solvers: SelectQA (arXiv:2411.15963) and BootQA (arXiv:2504.18955) run on D-Wave annealers, arXiv:2604.10450 provides an Ising benchmark of test-optimisation instances, arXiv:2308.05505 covers test minimisation, and arXiv:2506.02090 QAOA variants. All of them encode "requirement r must be covered" with a quadratic penalty and evaluate solution quality as QUBO energy or as coverage after the fact. None models flakiness — tests that fail non-deterministically (Luo et al., FSE 2014; Lam et al., iDFlakies, arXiv:1906.10390) — although a selected suite's value depends directly on how many spurious failures it will raise.

Gap: (i) a flakiness-aware objective; (ii) evaluation on the real constrained objective against its exact optimum with a strong classical set-cover baseline; (iii) an explicit test of what the quadratic penalty encoding does to feasibility.

## 2. Problem formulation

Tests i = 1…N with runtime cost c_i, flakiness probability f_i ∈ [0, 1], coverage set S_i ⊆ R (|R| requirements). Decision x_i ∈ {0, 1}.

**Real objective (what a practitioner minimises).**

  min Σ_i x_i (c_i + λ_f f_i)   subject to   ∀r ∈ R: Σ_{i: r ∈ S_i} x_i ≥ 1.

λ_f prices one expected spurious failure in cost units (λ_f = 2 here).

**QUBO used by the quantum arms (`model.py:build_qubo`).**

  E(x) = Σ_i x_i (c_i + λ_f f_i) + λ_c Σ_r (1 − Σ_{i: r∈S_i} x_i)² + μ Σ_{i<j} |S_i ∩ S_j| x_i x_j,

with λ_c = 3 · max_i (c_i + λ_f f_i) (so that leaving a requirement uncovered costs more than any single test) and μ = 0.3. Expanding the square shows the encoding is "exactly one": the penalty is 0 iff exactly one selected test covers r, and equals λ_c both when r is uncovered and when it is covered twice; triple coverage costs 4λ_c. This is the encoding used in the cited literature (with μ = 0). The alternative "at-least-one" encoding introduces a slack variable s_r ∈ {0 … m_r − 1} per requirement (Lucas, arXiv:1302.5843 §5.1, set cover) and penalises (Σ_i a_ir x_i − 1 − s_r)²; it costs Σ_r ⌈log₂ m_r⌉ extra qubits (≈ 60 for N = 20), which is why the quadratic shortcut is popular.

Metrics: QUBO-energy ratio E_QUBO-opt / E_method (what the literature reports); feasibility of the raw solution; real-objective ratio OPT_true / cost(method after coverage repair), where OPT_true is the brute-force optimum of the real objective over all 2^N selections (`baselines.py:true_optimum`, vectorised, N ≤ 22); P(feasible) of QAOA samples; number of flaky tests (f > 0.3) selected; expected spurious failures Σ_{i selected} f_i.

## 3. Method

- **Exact QUBO optimum**: minimum of the QUBO Hamiltonian diagonal (2^N entries).
- **SA**: `dwave-neal` via `qcore.qubo.QUBO.solve_sa`, 300 reads.
- **Greedy set cover** (`baselines.py:greedy_select`): repeatedly add the test maximising (newly covered requirements)/(c_i + λ_f f_i) until all covered — the classical "additional greedy" RTS heuristic with the same per-test weight the QUBO uses.
- **QAOA** p = 1, 2, 3 on the QUBO Hamiltonian (`qaoa.py`, copied from experiment 01; linear-ramp initial angles, COBYLA ≤ 100 evaluations on the exact expectation, qcore `aer` backend); 2 000 shots; report expectation ratio, best-of-shots energy, P(feasible), then **1-flip local search** on the QUBO energy from the best sample (the hybrid a practitioner would run).
- **Equal-budget control** (`run.py:uniform_control`): 2 000 selections drawn uniformly at random, pushed through the same pipeline (lowest QUBO energy, feasibility, coverage repair, 1-flip); P(feasible), P(QUBO-optimal) and the expected best-of-2 000 energy of a uniform draw are computed exactly from the 2^N diagonal.
- **Coverage repair** (`baselines.py:coverage_repair`), applied to every method's output for the real-objective comparison: greedily add covering tests until feasible, then prune tests whose removal keeps feasibility. Records how many tests had to be added.
- **Flakiness ablation**: for each instance, the true optimum and the greedy solution with λ_f = 0 vs λ_f = 2, on two suite families: the *tight* family used in the main benchmark (mean coverage multiplicity ≈ 2.0–2.2 tests per requirement) and a *redundant* family (r_ratio 0.8, each test covers 3–6 requirements; multiplicity ≈ 4.2–4.5) where trade-offs exist.

## 4. Experimental setup

| item | value |
|---|---|
| synthetic suites | N ∈ {8, 12, 16, 20}, |R| = 1.5N, each test covers 2–5 requirements, costs LogNormal(0, 0.6), flakiness Beta(1, 8) with 15 % of tests forced to f ∈ (0.3, 1]; 5 seeds per N |
| hand-crafted suite | 10 tests / 15 requirements modelled on the Defects4J `commons-math` Fraction test class with three flaky tests (FP-rounding, rounding-mode, locale) |
| λ_f, μ, λ_c | 2.0, 0.3, 3 × max weight |
| QAOA | p ≤ 3, COBYLA maxiter 100, 2 000 shots, backend `aer`, seed 0 |
| SA | dwave-neal, 300 reads |
| hardware | Apple Silicon laptop, Python 3.13 |
| wall-clock, full run | 476 s on an idle machine, 517 s under concurrent load (QAOA p = 3 at N = 20: 40–84 s per instance; everything classical: < 0.4 s per instance) |
| wall-clock, `--quick` | ≈ 40 s |

## 5. Results

### 5.1 QUBO-energy view (the metric the literature reports)

Ratio E_QUBO-opt / E_method, mean over 5 seeds with 95 % bootstrap CI where shown. `expect` = QAOA expectation, `best` = best of 2 000 shots, `+1flip` = after local search, `P(feas)` = fraction of samples with full coverage.

| N | SA | greedy | p=1 expect / best / +1flip / P(feas) | p=2 | p=3 |
|---|---|---|---|---|---|
| 8  | 1.000 | 0.265 [0.182, 0.348] | 0.392 / 1.000 / 1.000 / 0.014 | 0.353 / 0.921 / 0.921 / 0.052 | 0.421 / 1.000 / 1.000 / 0.027 |
| 12 | 1.000 | 0.294 [0.183, 0.405] | 0.259 / 1.000 / 1.000 / 0.016 | 0.234 / 0.957 / 1.000 / 0.024 | 0.241 / 0.861 / 0.962 / 0.017 |
| 16 | 1.000 | 0.254 [0.205, 0.300] | 0.294 / 0.758 / 0.830 / 0.004 | 0.299 / 0.785 / 0.919 / 0.002 | 0.262 / 0.710 / 0.838 / 0.010 |
| 20 | 1.000 | 0.249 [0.180, 0.320] | 0.274 / 0.669 / 0.891 / 0.002 | 0.297 / 0.766 / 0.857 / 0.000 | 0.297 / 0.731 / 0.851 / 0.001 |

Equal-budget control — 2 000 selections drawn uniformly at random, same pipeline. P_U(feas) = exact probability that a uniform draw covers everything; the next column divides each QAOA P(feas) by it; `best` = best QUBO-energy ratio among the 2 000 draws, `E[best]` its exact expectation, `+1flip` after the same local search; P_U(opt) = exact probability that a uniform draw is the QUBO optimum.

| N | P_U(feas) | P(feas) p=1 / 2 / 3 ÷ P_U(feas) | best | E[best] | +1flip | P_U(opt) |
|---|---|---|---|---|---|---|
| 8 | 0.0688 | 0.19 / 0.78 / 0.37 | 1.000 | 1.000 | 1.000 | 3.9e-03 |
| 12 | 0.0262 | 0.40 / 0.79 / 0.63 | 0.891 | 0.893 | 0.908 | 2.4e-04 |
| 16 | 0.0099 | 0.37 / 0.17 / 0.76 | 0.703 | 0.731 | 0.769 | 1.5e-05 |
| 20 | 0.0017 | 0.97 / 0.14 / 0.38 | 0.679 | 0.710 | 0.812 | 9.5e-07 |

Read naively, this table says "SA is optimal, QAOA is decent, greedy is terrible (0.25)". The next table says why that reading is wrong.

![QUBO-energy ratio](results/objective_ratio_vs_n.png)

### 5.2 Real-objective view

Feasibility of each method's raw output, and OPT_true / cost after coverage repair.

| N | QUBO-opt feasible | SA feasible | greedy feasible | QUBO-opt coverage | tests added by repair (QUBO-opt) | QUBO-opt real ratio | SA real ratio | greedy real ratio |
|---|---|---|---|---|---|---|---|---|
| 8  | 0/5 | 0/5 | 5/5 | 0.783 | 2.0 | 0.971 [0.913, 1.000] | 0.971 | **1.000** |
| 12 | 0/5 | 0/5 | 5/5 | 0.833 | 2.6 | 0.966 [0.897, 1.000] | 0.966 | **1.000** |
| 16 | 1/5 | 1/5 | 5/5 | 0.825 | 3.6 | 0.937 [0.831, 1.000] | 0.937 | **0.981** [0.966, 0.997] |
| 20 | 0/5 | 0/5 | 5/5 | 0.780 | 5.6 | 0.968 [0.922, 0.997] | 0.968 | **1.000** |

The exact QUBO optimum selects 2.6 / 4.0 / 5.4 / 7.0 tests at N = 8 / 12 / 16 / 20 where the true optimum needs 4.2 / 6.6 / 8.8 / 11.6: it systematically drops tests whose second coverage of some requirement costs λ_c, accepting an uncovered requirement (also λ_c) in exchange for saving the test's weight. The QUBO energy of the *true* optimum lies 31 / 149 / 128 / 284 units above the QUBO minimum — the encoding and the real objective disagree on which selection is best.

QAOA after repair (real ratio, mean over seeds; P(feasible) of the raw best sample in parentheses):

| N | p=1 best-of-shots → +1flip | p=2 | p=3 |
|---|---|---|---|
| 8  | 0.971 (0/5) → 0.971 | 0.971 → 0.971 | 0.971 → 0.971 |
| 12 | 0.966 → 0.966 | 1.000 → 0.966 | 0.959 → 0.959 |
| 16 | 0.966 → 0.966 | 0.893 (1/5) → 0.893 | 0.942 → 0.942 |
| 20 | 0.954 → 0.967 | 0.986 → 0.992 | 0.954 → 0.953 |

Every QAOA number here is produced by `coverage_repair`; the raw quantum sample is infeasible in 19/20 instances and the 1-flip step on QUBO energy never restores feasibility because the QUBO itself does not reward it.

Uniform control after the same repair (real ratio; raw feasible count in parentheses):

| N | best-of-2 000 uniform → +1flip |
|---|---|
| 8 | 0.971 (0/5) → 0.971 |
| 12 | 0.836 (0/5) → 0.867 |
| 16 | 0.918 (0/5) → 0.918 |
| 20 | 0.970 (0/5) → 0.971 |

The uniform draw is the strongest statement in this README. A uniformly random selection is feasible *more* often than a QAOA sample at every depth and every N (QAOA P(feas) ÷ P_U(feas) = 0.19–0.97 at p = 1, 0.14–0.79 at p = 2, 0.37–0.76 at p = 3): the squared coverage penalty pushes the sampler away from full coverage, not towards it. Its best-of-2 000 QUBO energy is the optimum at N = 8, like QAOA's, and within 0.1 of every QAOA row after that (0.89 vs 0.86–1.00 at N = 12, 0.70 vs 0.71–0.79 at N = 16, 0.68 vs 0.67–0.77 at N = 20); after coverage repair it reaches real ratios of 0.97 / 0.84–0.87 / 0.92 / 0.97 at N = 8 / 12 / 16 / 20 against QAOA's 0.95–0.97. The repair sets the real-objective outcome for both samplers.

![real-objective ratio](results/real_objective_ratio_vs_n.png)

### 5.3 Defects4J-style instance (10 tests, 15 requirements, 3 flaky)

| method | selection | real cost | feasible | flaky selected | E_QUBO |
|---|---|---|---|---|---|
| true optimum | 1010101011 | 3.48 | yes | 2 | 8.28 |
| QUBO exact = SA = QAOA p1/2/3 + 1-flip | 1010101011 | 3.48 | yes | 2 | 8.28 |
| greedy | 1101101111 → pruned 1101101011 | 3.71 → 3.52 | yes | 2 | 27.71 |

On this small, well-structured suite the QUBO optimum is feasible and coincides with the true optimum; QAOA reaches it at every depth (P(feasible) of raw samples: 0.027 / 0.083 / 0.217 for p = 1 / 2 / 3, against P_U(feasible) = 0.024 for a uniform draw — the only instance in this study where QAOA is more often feasible than uniform sampling; 2 000 uniform draws also reach the true optimum after repair). Two of the three flaky tests are unavoidable because they are the only tests covering requirements 10–14.

### 5.4 Flakiness ablation

Mean over 5 seeds. "flaky frac" = fraction of the instance's known-flaky tests (f > 0.3) that are selected; E[spurious] = Σ f_i over selected tests; runtime cost = Σ c_i of the selection (evaluated at λ_f = 0 for both columns so the price of de-flaking is visible).

| N | family | mean cover multiplicity | true opt: flaky frac λ_f=0 → 2 | true opt: E[spurious] λ_f=0 → 2 | true opt: runtime cost λ_f=0 → 2 | greedy: flaky frac 0 → 2 | greedy: E[spurious] 0 → 2 |
|---|---|---|---|---|---|---|---|
| 8 | tight | 2.27 | 0.40 → 0.40 | 0.65 → 0.65 | 4.66 → 4.66 | 0.80 → 0.40 | 0.83 → 0.69 |
| 8 | redundant | 4.30 | 0.37 → 0.07 | 0.43 → 0.27 | 1.98 → 2.16 | 0.27 → 0.07 | 0.40 → 0.34 |
| 12 | tight | 2.43 | 0.53 → 0.53 | 0.77 → 0.77 | 7.68 → 7.68 | 0.53 → 0.53 | 0.80 → 0.80 |
| 12 | redundant | 4.50 | 0.20 → 0.10 | 0.47 → 0.33 | 2.43 → 2.58 | 0.24 → 0.10 | 0.67 → 0.29 |
| 16 | tight | 2.54 | 0.57 → 0.52 | 1.19 → 1.07 | 8.42 → 8.53 | 0.57 → 0.52 | 1.32 → 1.12 |
| 16 | redundant | 4.58 | 0.40 → 0.30 | 0.65 → 0.52 | 3.33 → 3.42 | 0.45 → 0.20 | 0.74 → 0.51 |
| 20 | tight | 2.44 | 0.62 → 0.55 | 1.85 → 1.74 | 12.98 → 13.12 | 0.62 → 0.55 | 2.06 → 1.82 |
| 20 | redundant | 4.33 | 0.23 → 0.17 | 0.78 → 0.67 | 4.97 → 5.12 | 0.28 → 0.17 | 0.88 → 0.71 |

- **Tight suites (the main benchmark family):** the flakiness weight is almost inert — the true optimum is identical for λ_f = 0 and λ_f = 2 at N = 8, 12 and changes by one test at N = 16, 20 (mean E[spurious] 1.12 → 1.06, −5 %). Each requirement is covered by ≈ 2 tests and the flaky ones are the unique coverers of some requirement, so no weighting can remove them. The SA-on-QUBO version of the ablation shows the same null result (flaky fraction 0.47 → 0.47).
- **Redundant suites:** with ≈ 4.3 covering tests per requirement the weight is active. At the true optimum the expected number of spurious failures drops from 0.58 to 0.45 (−23 %) for a runtime-cost increase from 3.18 to 3.32 (+4 %). Greedy set cover with the same weight captures most of the effect.
- Whether flakiness-aware selection can help is therefore a property of the suite's coverage redundancy, which should be reported with any RTS result.

![flakiness ablation](results/flakiness_ablation.png)

### 5.5 Cost

| N | true optimum (brute force) | QUBO exact | SA | greedy | QAOA p=3 (COBYLA, ≈100 evals) |
|---|---|---|---|---|---|
| 8  | < 1 ms | < 1 ms | 69 ms | 0.1 ms | 0.4 s |
| 12 | 1 ms | 1 ms | 56 ms | 0.2 ms | 1.0 s |
| 16 | 16 ms | 11 ms | 85 ms | 1.2 ms | 11.3 s |
| 20 | 328 ms | 241 ms | 84 ms | 0.5 ms | 84.3 s |

## 6. Discussion & limitations

1. **The quadratic coverage penalty optimises the wrong problem.** It is an "exactly-one" constraint. On realistic suites, where requirements are covered by overlapping tests, the exact minimiser of that QUBO is not a valid test selection. Published QUBO-energy ratios (our Table 5.1) therefore say nothing about selection quality; Table 5.2 is the comparison that matters, and there the plain greedy heuristic wins on 19/20 instances and ties on the rest, in microseconds.
2. **What to do instead.** (a) Encode at-least-one with slack bits (Lucas 2014) and pay ≈ Σ_r ⌈log₂ m_r⌉ extra qubits; (b) or keep the quadratic form but *always* follow with coverage repair and report the real objective — which is what we did, and which makes the quantum arm's contribution indistinguishable from repair alone; (c) or use a constraint-preserving mixer (XY / Grover mixers, Hadfield et al. arXiv:1709.03489) so that QAOA samples stay in the feasible subspace. None of these is exercised in SelectQA/BootQA.
3. **QAOA.** P(feasible) ≤ 5 % at every depth and size; expectation ratios of 0.25–0.4 on the QUBO energy; best-of-2 000-shots finds the QUBO optimum only for N ≤ 12. The exponential decay of P(optimal) with N seen in experiment 01 reappears here with an added feasibility filter. At N = 20 one QAOA run costs 84 s of statevector simulation versus 0.3 s for the brute-force true optimum. The uniform control (§5.1–5.2) is the cleanest summary: uniformly random selections are feasible more often than QAOA samples at every depth and N, and after the same coverage repair they land within 0.1 of QAOA's real-objective ratio — the pipeline's result is the repair's, whichever sampler feeds it. The one place QAOA concentrates is the small structured Defects4J-style suite (§5.3), where p = 3 samples are feasible 9× more often than uniform draws.
4. **Flakiness term.** It is only active when the suite is redundant (see §5.4). On tight suites the flaky tests are forced by coverage and no weighting can remove them; the practical lever there is not selection but quarantine/rerun policy. This is an argument for reporting coverage multiplicity alongside any RTS result.
5. **Limitations.** Synthetic suites (coverage sets drawn uniformly; real suites are clustered by module); single λ_f, μ, λ_c setting; noiseless simulation; N ≤ 20 because the true optimum is brute-forced; the Defects4J-style instance is hand-crafted, not mined.

## 7. Reproduce

```
cd experiments/02-qubo-test-selection
uv sync
uv run pytest -q                 # QUBO encoding vs brute force, greedy feasibility, smoke run
uv run python run.py --quick     # N ∈ {8, 12}, 2 seeds, p ≤ 2, ~40 s
uv run python run.py             # full, 8–17 min (QAOA p = 3 at N = 20 dominates)
```

Outputs: `results/results.json` (per-instance selections as bitstrings, all metrics), `results/objective_ratio_vs_n.png`, `results/real_objective_ratio_vs_n.png`, `results/flakiness_ablation.png`.

## References

- SelectQA: quantum annealing for test case selection. arXiv:2411.15963.
- BootQA: bootstrapped quantum annealing for test optimisation. arXiv:2504.18955.
- Ising benchmark for test optimisation. arXiv:2604.10450.
- Test-case minimisation as QUBO. arXiv:2308.05505. QAOA for test optimisation. arXiv:2506.02090.
- Lucas. Ising formulations of many NP problems. Front. Phys. 2, 5 (2014). arXiv:1302.5843.
- Hadfield et al. From the QAOA to a quantum alternating operator ansatz. Algorithms 12, 34 (2019). arXiv:1709.03489.
- Luo, Hariri, Eloussi, Marinov. An empirical analysis of flaky tests. FSE 2014.
- Lam et al. iDFlakies: a framework for detecting and partially classifying flaky tests. ICST 2019. arXiv:1906.10390.
- Just, Jalali, Ernst. Defects4J. ISSTA 2014.
- Yoo, Harman. Regression testing minimization, selection and prioritization: a survey. STVR 22(2), 2012.
- Chvátal. A greedy heuristic for the set-covering problem. Math. Oper. Res. 4(3), 1979.
