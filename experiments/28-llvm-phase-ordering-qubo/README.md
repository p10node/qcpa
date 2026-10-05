# Compiler phase ordering as a permutation QUBO: what a quadratic surrogate of LLVM's pass interactions can and cannot see, measured against exhaustive `opt` runs

**Abstract.** Phase ordering — choosing the order in which an optimising compiler runs its passes — is the compiler problem most often proposed for QUBO/annealing and RL treatment, and the catalog entry behind this experiment (docs/03 #1) asked for a one-hot permutation QUBO warm-started from the -O2 order. A QUBO can only express pairwise features of an order, so the real question is whether a quadratic surrogate of the true (black-box) cost has a minimiser worth anything. We take 12 small C kernels, six LLVM 23 function passes whose order matters (instcombine, gvn, simplifycfg, loop-rotate, licm, early-cse), and run every one of the 720 orders through `opt` (IR instruction count after `mem2reg` + the order; 19 ms per run, all evaluations cached in `programs/`). We fit two surrogates — pairwise precedence ("a before b", the QUBO's natural feature) and slot position — on the full table and on budgets of 20–360 evaluations, take their exact argmin (by enumeration, and by simulated annealing on the 36-qubit one-hot QUBO), and compare with random search, a genetic algorithm, hill climbing from the default order, the default -O2-relative order itself, and QAOA (p ≤ 2) on the 16-qubit four-pass sub-problem. Order matters, but not much and not per program: the worst of 720 orders is 1.20× the best (max 1.32), 15 % of orders are optimal on average (3–228 of 720), the -O2-relative default order is 0.88 of optimal and never optimal, and adjacent-swap hill climbing from it never leaves it. The precedence surrogate explains only R² = 0.69 of the landscape (Spearman 0.82) yet its exact argmin is optimal on 12 of 12 programs and the 36-qubit one-hot QUBO reproduces it by simulated annealing every time — argmin quality is not fit quality. But at equal budget it buys nothing: random search reaches 0.991 with 20 evaluations and 0.998 with 60, the GA 1.000 with 120, the surrogate 0.979 / 0.993 / 0.997. A single consensus order (instcombine, gvn, licm, loop-rotate, simplifycfg, early-cse) is optimal on 10 of 12 programs and within 1.6 % on held-out ones, 11 % better than the default. QAOA on the 16-qubit four-pass sub-problem returns a permutation in 1 % of samples from |+⟩ and 56–72 % when warm-started from the default order.

## 1. Background & gap

Phase ordering has a long classical literature (Cooper, Schielke & Subramanian, LCTES 1999 genetic search; Kulkarni et al. 2004 exhaustive enumeration showing that most orders are equivalent; Ashouri et al. 2018 survey) and a recent RL one (CompilerGym, arXiv:2109.08267, whose `IrInstructionCount` metric we use; MLGO; arXiv:2608.00189). QuTuner (arXiv:2607.04586) tunes the passes *of quantum compilers* with classical search; nobody has flipped it around and put a classical compiler's phase-ordering problem on a QUBO, although permutation QUBOs for ordering problems (TSP, job sequencing) are standard (Lucas 2014) and experiment 03 of this repository showed for join ordering that the encoding's ability to represent the objective decides everything.

The gap this experiment fills is not "a quantum solver for phase ordering" but the missing measurement: over the real cost landscape of real passes, (i) how much does order matter, (ii) how well can any quadratic (pairwise) model of it be, (iii) what is its argmin worth, and (iv) what does a budget-matched black-box search get instead.

## 2. Problem formulation

**Instance.** A program P (LLVM IR from `clang -O0 -Xclang -disable-O0-optnone`), a set of k passes, and the cost f_P(π) = number of IR instructions after running `mem2reg` followed by the passes in order π (Homebrew LLVM 23.1.1 `opt -passes=...`; `instcombine<no-verify-fixpoint>` because LLVM 23's instcombine aborts on non-fixpoint by default; `loop-mssa(licm)` and `loop(loop-rotate)` for the loop passes). Minimise f_P over the k! orders.

**Passes.** k = 6: instcombine, gvn, simplifycfg, loop-rotate, licm, early-cse — chosen from 25 candidate passes as the set with the widest order sensitivity on these kernels (three candidate sets were enumerated; sets with sccp/reassociate or jump-threading/dse gave spreads of 1.00–1.23). Default order = their relative order in LLVM's O2 function-simplification pipeline: early-cse, simplifycfg, instcombine, loop-rotate, licm, gvn. The four-pass sub-problem for QAOA uses instcombine, gvn, simplifycfg, licm (24 orders, 16 qubits).

**Surrogates** (`surrogate.py`). Precedence: f̂(π) = c + Σ_{a<b} θ_ab [π(a) < π(b)], 16 parameters at k = 6, least squares. Position: f̂(π) = c + Σ_{p,s} θ_ps [π(p) = s], 37 parameters (rank-deficient, minimum-norm solution). Fitted on the full table (the best either model can do) and on training sets of B − 1 random orders plus the default order.

**QUBO** (`qubo_model.py`). One-hot x_{p,s} (k² qubits). [a before b] = Σ_{s<s'} x_{a,s} x_{b,s'} is quadratic, so the precedence surrogate maps exactly onto Q; the position surrogate is linear. Row and column one-hot constraints with penalty A = Σ|θ| + 1. Decoding takes the argmax per pass, with a greedy repair for non-permutations.

**Baselines** (`search.py`). Random search over distinct orders; a GA (population 8, order crossover, swap mutation, seeded with the default order); first-improvement hill climbing over adjacent swaps from the default order; all charged per real evaluation, with the same budget B as the surrogate's training set.

## 3. Method

For each program: the exhaustive table (OPT, worst, number of optimal orders, default order's ratio, the full -O2 pipeline's count for reference); full-table surrogates (R² and Spearman over all 720 orders, argmin's true cost); SA (100 reads) on the precedence QUBO vs the surrogate's exact argmin; for B ∈ {20, 60, 120, 360} and 3 seeds: random / GA / hill / precedence / position (ratio OPT / true cost of the returned order, and the surrogate's out-of-sample R²); QAOA on the 4-pass sub-problem, p ∈ {1, 2}, |+⟩ vs warm start from the default order (0.9 / 0.1), 2 000 shots: P(sample is a permutation), P(sample optimal), best sample's ratio. Cross-program: the single order maximising the mean ratio over all programs (consensus), its leave-one-out version, against the default order.

## 4. Experimental setup

| item | value |
|---|---|
| programs | 12 C kernels in `programs/` (dot, matmul, prefix, histogram, bubble, strops, fib, statemachine, stencil, checksum, bsearch, gcd_lcm), 29–49 IR instructions at O0 |
| passes / orders | k = 6, 720 orders per program; k = 4 sub-problem, 24 orders |
| cost | IR instruction count after `mem2reg` + order (LLVM 23.1.1); 19 ms per `opt` call; cached in `programs/cache_*.json` (the run reproduces without LLVM from the cache) |
| budgets | B ∈ {20, 60, 120, 360} evaluations × 3 seeds |
| QUBO / QAOA | 36-qubit precedence QUBO, SA 100 reads; 16-qubit sub-problem, QAOA p ≤ 2, COBYLA ≤ 60, 2 000 shots, `aer` |
| seed / backend | 0 / aer |
| hardware | Apple Silicon laptop, Python 3.13; `--quick` (k = 5, 4 programs) ≈ 32 s, full run 365 s (8 656 `opt` calls, 14 s per exhaustive table) |

## 5. Results

All numbers from `results/results.json` (seed 0, full run 365 s). Ratio = OPT / instruction count of the returned order (1 = optimal); means over the 12 programs.

### 5.1 How much order matters (720 orders × 12 programs)

| program | O0 | OPT | worst | worst / OPT | optimal orders | default O2-relative order | full -O2 pipeline / OPT |
|---|---|---|---|---|---|---|---|
| bsearch | 49 | 38 | 47 | 1.24 | 100 | 0.884 | 2.6 |
| bubble | 36 | 25 | 32 | 1.28 | 80 | 0.781 | 5.5 |
| checksum | 30 | 21 | 25 | 1.19 | 228 | 0.913 | 1.0 |
| dot | 29 | 19 | 22 | 1.16 | 60 | 0.905 | 3.5 |
| fib | 35 | 26 | 31 | 1.19 | 228 | 0.929 | 1.2 |
| gcd_lcm | 36 | 23 | 30 | 1.30 | 48 | 0.852 | 1.0 |
| histogram | 47 | 40 | 42 | 1.05 | 120 | 0.952 | 1.0 |
| matmul | 48 | 37 | 49 | 1.32 | 132 | 0.804 | 0.97 |
| prefix | 29 | 13 | 16 | 1.23 | 48 | 0.867 | 5.6 |
| statemachine | 42 | 25 | 30 | 1.20 | 3 | 0.862 | 3.0 |
| stencil | 47 | 30 | 35 | 1.17 | 80 | 0.909 | 7.5 |
| strops | 45 | 33 | 36 | 1.09 | 210 | 0.943 | 3.2 |
| **mean** | | | | **1.20** | **15.5 %** | **0.883 (optimal 0/12)** | **3.0** |

The full -O2 pipeline column is a metric caveat, not a result: -O2 unrolls and vectorises, which *raises* the instruction count (stencil 226 vs 30); instruction count is only a valid objective for orders of the same scalar pass set, as in CompilerGym's phase-ordering environment.

### 5.2 Can a quadratic model see the landscape? (full-table fits)

| surrogate | parameters | R² over all 720 orders (mean / min) | Spearman | argmin's true ratio [CI] | argmin optimal |
|---|---|---|---|---|---|
| precedence (pairwise "a before b") | 16 | 0.69 / 0.54 | 0.82 | 1.000 [1.000, 1.000] | 12 / 12 |
| position (pass × slot) | 37 | 0.77 / 0.40 | 0.87 | 0.990 [0.976, 1.000] | 10 / 12 |

Pairwise precedence features explain 54–89 % of the variance — pass interactions are genuinely higher-order (e.g. "licm helps only if loop-rotate ran before it *and* instcombine after") — yet the model is right where it matters: the top of its ranking coincides with the optimum on every program. Simulated annealing on the 36-qubit one-hot QUBO of the precedence surrogate returned a valid permutation on 12/12 programs, equal to the surrogate's enumerated argmin on 12/12, in 0.03 s.

### 5.3 Equal-budget comparison (B real evaluations; 3 seeds; the surrogate is fitted on B − 1 random orders + the default)

| B | random search | GA (seeded with default) | hill climbing (adjacent swaps from default) | precedence surrogate argmin | position surrogate argmin | precedence out-of-sample R² |
|---|---|---|---|---|---|---|
| 20 | 0.991 (optimal 75 %) | 0.993 (67 %) | 0.887 (0 %) | 0.979 (58 %) | 0.938 (0 %) | −0.21 |
| 60 | 0.998 (92 %) | 0.998 (92 %) | 0.887 (0 %) | 0.993 (83 %) | 0.985 (58 %) | 0.56 |
| 120 | 0.999 (92 %) | 1.000 (100 %) | 0.887 (0 %) | 0.997 (92 %) | 0.989 (67 %) | 0.66 |
| 360 | 0.998 (92 %) | 1.000 (100 %) | 0.887 (0 %) | 0.995 (83 %) | 0.990 (83 %) | 0.68 |

With 15 % of orders optimal, 20 random draws hit one with probability ≈ 1 − 0.85²⁰ = 0.96 on an average program; the surrogate's argmin is never better than the best order already in its training set (best-seen ratio 0.997 at B = 20, 1.000 from B = 120). Hill climbing over adjacent swaps from the O2-relative order is stuck on 11/12 programs: the default order is a local optimum of the adjacent-swap neighbourhood.

### 5.4 One order for all programs

| order | mean ratio | optimal on |
|---|---|---|
| default (early-cse, simplifycfg, instcombine, loop-rotate, licm, gvn) | 0.883 | 0 / 12 |
| consensus over all 12 programs (instcombine, gvn, licm, loop-rotate, simplifycfg, early-cse) | 0.992 | 10 / 12 |
| leave-one-out consensus (fitted on the other 11) | 0.984 | 8 / 12 |

### 5.5 QAOA on the four-pass sub-problem (16 qubits, 24 orders; 48 % of orders optimal)

| | p = 1, |+⟩ | p = 1, warm (default) | p = 2, |+⟩ | p = 2, warm |
|---|---|---|---|---|
| P(sample is a permutation) | 0.013 | 0.559 | 0.062 | 0.723 |
| P(sample optimal) | 0.006 | 0.369 | 0.046 | 0.475 |
| best sample's ratio after repair | 0.985 | 0.992 | 0.996 | 0.994 |

The default order is already 0.978 on the sub-problem and optimal on 8/12 programs; the warm start returns it, the uniform start returns almost no valid permutation at 16 qubits (as in experiments 03 and 26).

Figures: `results/order_sensitivity.png`, `results/cost_distribution.png`, `results/ratio_vs_budget.png`.

## 6. Discussion & limitations

1. **The landscape is flat and degenerate.** A 20 % spread with 15 % of orders optimal means random search is a strong baseline and the per-program optimum is rarely worth its 720 compilations: one fixed order gets within 1 % of it. This matches Kulkarni et al.'s exhaustive enumeration two decades ago and is the reason RL phase-ordering papers report small gains.
2. **Argmin quality ≠ fit quality.** The pairwise surrogate misses 30 % of the variance and still locates the optimum on every program when fitted on the full table; the QUBO route (SA on 36 qubits) is exact on the surrogate. This is the one structural point in favour of a pairwise model: the ordering constraints that decide the optimum (instcombine before gvn, loop-rotate before licm) *are* pairwise.
3. **But the surrogate has to be trained on evaluations, and the evaluations already contain the answer.** At every budget the surrogate's argmin is no better than the best order it was trained on; random search and a GA at the same budget are equal or better. A QUBO solver is the wrong tool for a black-box objective that costs 19 ms per query and has 720 points.
4. **The default is a local optimum.** The O2-relative order is 12 % off and adjacent-swap hill climbing cannot leave it on 11/12 programs — a small, concrete fact about pass-pipeline tuning: any local search should use non-adjacent moves or restarts.
5. **Limitations.** Twelve small kernels (13–40 instructions after optimisation), one pass set of six, one cost metric (IR instruction count; not runtime, not code size at the object level), a single LLVM version; the pass set was chosen for order sensitivity, which biases the spread upward relative to arbitrary pass sets. The cost tables are cached in `programs/`, so the run reproduces without LLVM, but new pass sets or programs need `opt` (Homebrew LLVM 23; `QCPA_LLVM_BIN` overrides the path).

## 7. Reproduce

```
cd experiments/28-llvm-phase-ordering-qubo
uv sync
uv run pytest -q              # 5 tests (one needs opt), ≈ 15 s
uv run python run.py --quick     # k = 5, 4 programs, ≈ 32 s from cache
uv run python run.py             # k = 6, 12 programs, ≈ 6 min (cached tables) / + 3 min of opt calls uncached
```

`programs/*.c` are the kernels, `programs/*.ll` their `clang -O0 -Xclang -disable-O0-optnone` IR, `programs/cache_*.json` every evaluated pipeline's instruction count.

## References

- Cooper, K. D., Schielke, P. J., Subramanian, D. "Optimizing for reduced code space using genetic algorithms", LCTES 1999.
- Kulkarni, P. A. et al. "Exhaustive optimization phase order space exploration", CGO 2006.
- Ashouri, A. H. et al. "A survey on compiler autotuning using machine learning", ACM CSUR 51(5), 2018.
- Cummins, C. et al. "CompilerGym: robust, performant compiler optimization environments for AI research", arXiv:2109.08267 (IrInstructionCount).
- arXiv:2607.04586 (QuTuner: tuning quantum-compiler passes); arXiv:2608.00189; arXiv:2112.11354.
- Lucas, A. "Ising formulations of many NP problems", Front. Phys. 2 (2014) (permutation encodings).
- Egger, D. J., Mareček, J., Woerner, S. "Warm-starting quantum optimization", Quantum 5, 479 (2021).
- LLVM 23 `PassBuilderPipelines.cpp` (function simplification pipeline order).
- Experiments 03 and 26 of this repository (proxy objectives; warm-started QAOA on one-hot permutations).
