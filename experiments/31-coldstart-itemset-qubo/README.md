# Cold-start seed-item selection as a QUBO: the second-order inclusion–exclusion surrogate of maximum coverage, and extreme-value estimation of what a sampler is converging to

**Abstract.** When a recommender has no history for a new user it shows a seed set of k items and learns from the reactions; a good seed set is one that most users would react to at all — maximum coverage of user tastes — with diversity as the usual second wish. Maximum coverage is monotone submodular: greedy is (1 − 1/e)-optimal and, in practice, optimal; the QUBO papers behind this catalog entry (docs/03 #22; arXiv:2410.15272, arXiv:2507.03229) instead optimise a quadratic objective — item audience sizes minus pairwise audience overlaps under a cardinality penalty — which we identify as the second-order truncation of the inclusion–exclusion expansion of coverage, and propose extreme-value statistics to budget sampler shots. On synthetic MovieLens-shaped implicit feedback (2 000 users, 16–200 candidate items, 8 taste clusters, Zipf popularity) we compare greedy, popularity, swap local search and an exact max-coverage ILP with the surrogate QUBO solved by simulated annealing, discrete simulated bifurcation and QAOA (16 qubits), audit the surrogate against the true coverage exhaustively or on random and near-optimal subsets, and test Dannenbring's and Golden–Alt's estimators of the QUBO optimum from independent SB restarts against the exact QUBO minimum. Greedy and a swap local search are optimal on 12 of 12 instances (the ILP confirms in ≤ 0.13 s) and popularity alone reaches 0.97–0.99 of optimal coverage. The QUBO surrogate ranks random subsets almost perfectly (Spearman ≈ 1.00, a popularity effect) but among near-optimal subsets its rank correlation falls to 0.82 at 100 items and 0.50 at 200, and its own argmax covers only 0.81–0.89 of what greedy covers; SA and simulated bifurcation on it reach 0.69–0.85 at 40–200 items (0.97–0.99 at 16), with 2–22 % of SB trajectories satisfying the cardinality constraint. Extreme-value estimation from the valid restarts is not usable at this sample size: at 16 items the sample minimum already is the exact QUBO optimum on 2 of 3 instances, and at 40–200 items Dannenbring's estimate lands up to 0.22 below or 0.18 above the best energy found by 1 000 extra reads. QAOA at 16 qubits returns the greedy warm start.

## 1. Background & gap

Seed-set / questionnaire selection for cold-start users has been cast as maximum coverage or diversity maximisation since Rashid et al. (2002) and the active-learning surveys of Elahi, Ricci & Rubens (2016); the greedy algorithm carries Nemhauser, Wolsey & Fisher's (1978) 1 − 1/e guarantee. arXiv:2410.15272 (QUBO for item-set selection with coverage and diversity terms) and arXiv:2507.03229 (shot budgeting with extreme-value theory for quantum samplers) are the quantum-side references: neither compares against greedy on the true coverage objective, and neither says what the quadratic objective measures. Extreme-value estimation of a global optimum from restarts is classical (Golden & Alt 1979; Dannenbring 1977) and has been revived for sampler benchmarking; here it is tested where the true optimum is known.

## 2. Problem formulation

**Data** (`model.py`). U users, I items, C = 8 taste clusters; item popularity Zipf(1.0); each user has a primary cluster (affinity 1) and a secondary one (0.35), other clusters 0.05; relevance R_ui ~ Bernoulli(popularity × affinity) scaled to density 5 %. Sizes (I, k) ∈ {(16, 4), (40, 5), (100, 10), (200, 10)}, three seeds each, U = 2 000.

**Objective.** cov(S) = |{u : ∃ i ∈ S, R_ui = 1}| / U, maximise over |S| = k. Diversity (mean pairwise 1 − Jaccard of audiences) is reported, not optimised.

**QUBO** (`qubo_model.py`). With a_i = |A_i|/U and o_ij = |A_i ∩ A_j|/U, E(x) = −Σ_i a_i x_i + Σ_{i<j} o_ij x_i x_j + A(Σ_i x_i − k)², A = max a_i + 1. On feasible sets, −E = Σ|A_i| − Σ|A_i ∩ A_j| = the inclusion–exclusion expansion of |∪A_i| truncated after second order — a lower bound on coverage that over-penalises items shared by three or more audiences.

**Baselines.** Greedy (Nemhauser); popularity top-k; random k-set; first-improvement swap local search on cov (500 swaps from greedy); exact ILP (y_u ≤ Σ_i R_ui x_i, Σ x = k; HiGHS). Enumeration at I = 16 checks the ILP.

**Samplers.** SA (dwave-neal, 100 reads); discrete simulated bifurcation (Goto 2021; 500 trajectories × 1 000 steps, local fields via an ancilla spin; the same implementation as experiment 27); QAOA at I = 16 (p ≤ 2, COBYLA ≤ 60, 2 000 shots, |+⟩ vs greedy warm start). Samples are reported raw (cardinality valid?) and after a cardinality repair that drops/adds items by coverage gain.

**Audit.** All C(I, k) subsets (I = 16) or 2 000 random subsets plus up to 2 000 subsets within one or two swaps of the best subset seen: Spearman(surrogate, coverage) on both sets, the surrogate's argmax's true coverage / OPT, and (I = 16) the global 2^I QUBO argmin's cardinality and coverage.

**Extreme-value estimation** (`solvers.py:evt_estimate`). From the QUBO energies of the cardinality-valid SB trajectories: the sample minimum; Dannenbring's estimate â = (v₍₁₎v₍m₎ − v₍₂₎²)/(v₍₁₎ + v₍m₎ − 2v₍₂₎); a maximum-likelihood three-parameter Weibull location (Golden & Alt); the hit rate of the sample minimum and the number of samples for a 99 % chance of seeing it again. Reference: the exact QUBO minimum (2^I diagonal, I = 16) or the best of 1 000 extra SA reads.

## 3. Method

Per instance: exact optimum, baselines, SA and SB on the QUBO (raw and repaired), audit, EVT, QAOA where applicable; means and bootstrap CIs over seeds. Ratio = coverage / OPT.

## 4. Experimental setup

| item | value |
|---|---|
| instances | (I, k) ∈ {(16, 4), (40, 5), (100, 10), (200, 10)} × 3 seeds, U = 2 000, density ≈ 4–5 % |
| QUBO | I qubits; A = max a_i + 1; SA 100 reads; SB 500 × 1 000; QAOA p ≤ 2 at 16 qubits |
| exact | HiGHS max-coverage ILP (2 000 + I variables) |
| seed / backend | 0 / aer |
| hardware | Apple Silicon laptop, Python 3.13; `--quick` ≈ 12 s, full run 77 s |

## 5. Results

All numbers from `results/results.json` (seed 0; full run 77 s). Ratio = coverage / OPT (ILP); means and bootstrap 95 % CIs over 3 seeds; "opt" = fraction of instances at the optimum.

### 5.1 Coverage against the exact optimum

| (I, k) | OPT coverage | greedy | popularity | local search | SA-QUBO (repaired) | SB-QUBO (repaired) | random | ILP time |
|---|---|---|---|---|---|---|---|---|
| (16, 4) | 0.401 | 1.000, opt 3/3 | 0.974 [0.94, 1.00], 1/3 | 1.000, 3/3 | 0.971 [0.95, 1.00], 1/3 | 0.994 [0.98, 1.00], 2/3 | 0.46 | 0.02 s |
| (40, 5) | 0.680 | 1.000, 3/3 | 0.988 [0.96, 1.00], 2/3 | 1.000, 3/3 | 0.785 [0.77, 0.80], 0/3 | 0.850 [0.74, 0.91], 0/3 | 0.20 | 0.03 s |
| (100, 10) | 0.937 | 1.000, 3/3 | 0.973 [0.97, 0.98], 0/3 | 1.000, 3/3 | 0.785 [0.76, 0.82], 0/3 | 0.764 [0.74, 0.78], 0/3 | 0.40 | 0.07 s |
| (200, 10) | 0.983 | 1.000, 3/3 | 0.983 [0.98, 0.99], 0/3 | 1.000, 3/3 | 0.829 [0.81, 0.86], 0/3 | 0.694 [0.59, 0.81], 0/3 | 0.28 | 0.13 s |

Times: greedy ≤ 3 ms, local search ≤ 14 ms, SA 85–1 060 ms, SB 84–730 ms. The best SA / SB sample was cardinality-valid on every instance (raw = repaired), but only 22 % (I = 16) to 2 % (I ≥ 40) of the 500 SB trajectories end on a k-set, and 1 % / 0 % on an optimal one. Diversity of the returned sets: OPT 0.89–0.97; the QUBO sets are *more* diverse (0.95–0.98) because the truncated objective over-penalises overlap and selects unpopular, disjoint items — which is what costs them coverage.

### 5.2 What the surrogate measures (audit)

| (I, k) | subsets audited | Spearman(surrogate, coverage), random subsets | same, within 1–2 swaps of the best | surrogate argmax / OPT | argmax over the near-optimal neighbourhood / OPT | global 2^I QUBO argmin |
|---|---|---|---|---|---|---|
| (16, 4) | all 1 820 | 1.000 | 0.999 | 1.000 (3/3 optimal) | 1.000 | k-set and optimal on 3/3 |
| (40, 5) | 2 000 + 2 000 | 1.000 | 0.999 | 0.893 (0/3) | 0.976 | — |
| (100, 10) | 2 000 + 2 000 | 0.999 | 0.821 (0.72–0.92) | 0.835 (0/3) | 0.885 | — |
| (200, 10) | 2 000 + 2 000 | 0.999 | 0.504 (−0.13–0.83) | 0.805 (0/3) | 0.864 | — |

On random subsets both objectives are dominated by the popularity sum and agree perfectly; where the decision is made — among subsets one or two swaps from the optimum — the second-order truncation loses its ordering as k grows, because a user liked by three or more selected items is subtracted three times and never added back. The surrogate's own argmax is a worse seed set than popularity alone at I ≥ 40.

### 5.3 Extreme-value estimation of the QUBO optimum from restarts

| (I, k) | valid restarts m (of 500) | reference minimum | sample min − ref | Dannenbring − ref | Weibull loc − ref | P(hit sample min) | samples for 99 % |
|---|---|---|---|---|---|---|---|
| (16, 4) | 103–115 | exact (2^16 diagonal) | 0.000 / 0.000 / 0.011 | same as sample min | same as sample min | 0.02–0.03 | 156–262 |
| (40, 5) | 8–15 | best of 1 000 SA reads | 0.000 / 0.004 / 0.135 | −0.068 / −0.225 / −0.049 | = sample min | 0.07–0.13 | 34–67 |
| (100, 10) | 18–21 | best of 1 000 SA reads | 0.044 / 0.018 / 0.051 | +0.043 / −0.010 / +0.039 | = sample min | 0.05–0.06 | 81–94 |
| (200, 10) | 9–10 | best of 1 000 SA reads | 0.183 / 0.028 / 0.093 | +0.183 / −0.030 / −0.097 | = sample min | 0.10–0.11 | 39–44 |

(energies in coverage units; the QUBO range over valid trajectories is 0.30–0.60.) With an exact reference (I = 16) the estimators are trivially right because the sample minimum already is the optimum. With 8–21 valid restarts the Dannenbring estimate is on the wrong side of the best-known value in both directions — it predicts improvements of up to 0.22 that 1 000 further reads did not find, and on other instances it certifies a sample minimum that is 0.18 above the best known — and the maximum-likelihood Weibull location collapses onto the sample minimum. The hit-rate estimate of "samples needed" (35–260) is the only quantity in this table that would guide a shot budget, and it is a binomial estimate, not an extreme-value one.

### 5.4 QAOA at 16 qubits (I = 16, k = 4; 3 instances)

| | p = 1 |+⟩ | p = 1 warm (greedy) | p = 2 |+⟩ | p = 2 warm |
|---|---|---|---|---|
| ratio of best sample (repaired) | 0.890 | 1.000 | 0.901 | 1.000 |
| P(sample is a k-set) | 0.03 | 0.57 | 0.11 | 0.76 |
| P(sample optimal) | 0.00 | 0.32 | 0.00 | 0.43 |

Figures: `results/coverage_ratio.png`, `results/surrogate_vs_coverage.png`, `results/evt_estimates.png`.

## 6. Discussion & limitations

1. **Greedy is the answer and the ILP is the proof**: 1 − 1/e is a worst-case bound; on long-tailed, clustered relevance the greedy set is exactly optimal and costs milliseconds, and popularity is within 3 %.
2. **The QUBO is a truncated inclusion–exclusion.** Naming it shows why it fails as k grows: the missing third-order terms are exactly the multiply-covered users that a good seed set accumulates. Its "diversity" is a symptom, not a feature. Any diversity term one adds on top compounds the same bias.
3. **Extreme-value shot budgeting needs the thing it is supposed to save.** The estimators are informative only with many valid restarts, and a cardinality-constrained QUBO gives 2–4 % valid trajectories; at 16 items, where the reference is exact, the sampler's minimum is already the optimum and nothing needs estimating.
4. **Limitations.** Synthetic relevance with a fixed cluster model (real MovieLens has a rating threshold and more heterogeneous users), one QUBO penalty setting (A = max audience + 1; a larger A raises the valid fraction and lowers energy resolution), default SA/SB parameters, three seeds. The EVT reference above I = 16 is itself a heuristic minimum.

## 7. Reproduce

```
cd experiments/31-coldstart-itemset-qubo
uv sync
uv run pytest -q             # 4 tests, < 1 s
uv run python run.py --quick    # ≈ 12 s
uv run python run.py            # ≈ 80 s
```

## References

- Nemhauser, G. L., Wolsey, L. A., Fisher, M. L. "An analysis of approximations for maximizing submodular set functions", Math. Prog. 14 (1978).
- Rashid, A. M. et al. "Getting to know you: learning new user preferences in recommender systems", IUI 2002; Elahi, M., Ricci, F., Rubens, N. "A survey of active learning in collaborative filtering recommender systems", Comput. Sci. Rev. 20 (2016).
- Harper, F. M., Konstan, J. A. "The MovieLens datasets: history and context", ACM TiiS 5(4), 2015.
- Dannenbring, D. G. "Procedures for estimating optimal solution values for large combinatorial problems", Management Science 23(12), 1977; Golden, B. L., Alt, F. B. "Interval estimation of a global optimum for large combinatorial problems", Naval Res. Logist. Q. 26 (1979).
- arXiv:2410.15272 (QUBO item-set selection); arXiv:2507.03229 (extreme-value shot budgeting for quantum samplers).
- Goto, H. et al. "High-performance combinatorial optimization based on classical mechanics", Sci. Adv. 7 (2021).
- Experiments 02 and 27 of this repository (coverage constraints in QUBOs; SB on set cover).
