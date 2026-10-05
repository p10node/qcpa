# Join ordering as a QUBO: the encoding decides everything — adjacency vs. prefix-log QUBOs, QAOA with uniform and warm-start initial states, against dynamic programming, GEQO-style genetic search and greedy, under cardinality-estimation error

**Abstract.** Query optimisers choose a join order to minimise the total size of intermediate results (C_out). Several recent papers cast left-deep join ordering as a QUBO for annealers and QAOA. We benchmark two QUBO encodings — the TSP-like *adjacency* proxy that penalises consecutive pairs, and a *prefix-log* encoding that represents Σ_k log|prefix_k| exactly as a quadratic form — on 45 seeded chain/star/cycle queries with 4–6 relations plus a hand-written IMDB-style 6-way join, against Selinger-style dynamic programming (exact), a GEQO-style genetic algorithm, smallest-intermediate-first greedy and simulated annealing, all evaluated on the true C_out after mapping any infeasible bit-vector to its nearest permutation. Ranking all n! permutations under both proxies shows why the encoding matters: the adjacency QUBO's energy has Spearman ρ = 0.35–0.44 with log C_out and its minimiser is the optimal plan on 7–20 % of instances (mean C_out ratio 0.52–0.74), whereas the prefix-log QUBO reaches ρ = 0.90–0.97 and is optimal on 60–93 % (ratio 0.96–0.99). QAOA at 16 qubits (n = 4) samples a valid permutation with probability ≤ 0.4 % from the uniform initial state and reaches the optimum only when warm-started from the greedy plan (C_out ratio 0.99, P(feasible) 0.19–0.25) — i.e. An equal-budget control — 2 000 random bit-vectors through the same repair, or as many random permutations as there are permutations — matches or beats every uniform-init QAOA row, and the random-permutation search (0.97–1.00) is level with the warm-started rows at zero circuit cost. it returns the plan it was given. Under log-normal cardinality noise σ = 1, every method including exact DP loses 10–14 % of plan quality, and the GA (0.90) and prefix-log SA (0.88) are statistically indistinguishable from DP (0.88). DP takes 0.2 ms at n = 6; nothing here motivates a quantum device, but the prefix-log encoding is the one to use if one insists.

## 1. Background & gap

Join ordering is the central NP-hard problem of query optimisation; for left-deep trees and cost functions that depend only on the set of joined relations, Selinger's dynamic programming over subsets is exact in O(2^n n) (Selinger et al. SIGMOD 1979; Moerkotte & Neumann VLDB 2006 for the C_out model and DP variants), and PostgreSQL falls back to a genetic algorithm (GEQO) above ~12 relations.

Quantum formulations exist for annealers and QAOA: Schönberger, Scherzinger, Mauerer, "Ready to leap (by co-design)? Join order optimisation on quantum hardware" (SIGMOD 2023) and "Quantum-inspired digital annealing for join ordering" (VLDB 2024); Nayak et al., "Constructing optimal bushy join trees by solving QUBO problems on quantum hardware and simulators" (BiDEDE 2023 / 2024); Winker et al., "Quantum machine learning for join order optimization using variational quantum circuits" (2023); arXiv:2606.16247 (QUBO join ordering), arXiv:2608.20683 (structured initial states for QAOA join ordering), arXiv:2509.08817, and the survey question of arXiv:2601.12123, "Is quantum computing ready for real-time database optimisation?". Two things are consistently missing: (i) a measurement of how well the *quadratic proxy* each encoding minimises tracks the real cost across the whole permutation space, with the exact optimum as reference; (ii) robustness to cardinality-estimation error, the dominant real-world failure mode of query optimisers (Leis et al., "How good are query optimizers, really?", VLDB 2015), which affects DP as much as any heuristic.

## 2. Problem formulation

Relations R_1 … R_n with cardinalities |R_i|; join predicates on edges (i, j) of the query graph with selectivity f_ij (PK–FK-like: |R_i ⋈ R_j| = f_ij |R_i| |R_j| ≈ U(0.5, 5)·max(|R_i|, |R_j|)); joining relations without a predicate is a cross product. For a left-deep order π,

  size(S) = Π_{i∈S} |R_i| · Π_{(i,j)∈E, i,j∈S} f_ij,   C_out(π) = Σ_{k=2}^{n} size({π_1 … π_k}).

**One-hot encoding.** x_{r,p} = 1 iff relation r is at position p (n² binary variables). Constraints Σ_p x_{r,p} = 1 ∀r and Σ_r x_{r,p} = 1 ∀p are genuine equalities, so the squared penalty A[Σ_r (1 − Σ_p x_{r,p})² + Σ_p (1 − Σ_r x_{r,p})²] is the correct form (contrast experiment 02, where a squared penalty was used for an *inequality* and broke feasibility).

**Adjacency proxy** (`variant="adjacency"`): E_adj(x) = Σ_p Σ_{r≠s} w(r, s) x_{r,p} x_{s,p+1}, w(r, s) = log(1 + |R_r ⋈ R_s|). This is the "join ordering as TSP" formulation. Penalty A = 2 max w.

**Prefix-log encoding** (`variant="prefix_log"`): with y_{r,k} = Σ_{p≤k} x_{r,p} (linear in x),

  log size(prefix_k) = Σ_r log|R_r| · y_{r,k} + Σ_{(i,j)∈E} log f_ij · y_{i,k} y_{j,k},

so E_pre(x) = Σ_{k=2}^{n} log size(prefix_k) is quadratic in x and *exact* for the surrogate objective Σ_k log size_k (the geometric mean of intermediate sizes instead of their sum). Penalty A = 1.5 × the largest possible swing of E_pre. Prefix-membership variables of this kind appear in Schönberger et al. and Nayak et al.

Both proxies differ from C_out; §5.2 measures by how much.

## 3. Method

- **DP** (`classical.py:dp_left_deep`): exact left-deep optimum; cross-checked against brute force over n! orders on every instance.
- **Greedy**: start from the smallest relation, append the relation minimising the next intermediate size.
- **GA** (GEQO-style): population 50, 30 generations, order crossover, swap mutation 0.2, elitism 20 %.
- **SA**: `dwave-neal` via `qcore.qubo.QUBO.solve_sa`, 200 reads, on each QUBO; if the result is not a permutation it is repaired.
- **QAOA** (n = 4 → 16 qubits; `qaoa.py` from experiment 01, qcore `aer`): p ∈ {1, 2}; initial state either |+⟩^16 (uniform) or the warm start of Egger et al. built from the greedy plan's one-hot vector with c = 0.9/0.1 (the WS-QAOA form of the "structured initial state" of arXiv:2608.20683); COBYLA ≤ 80 evaluations on the exact expectation; 2 000 shots; P(feasible) = fraction of samples that decode to a permutation; the lowest-energy sample is decoded, or repaired if infeasible.
- **Repair** (`qubo_model.py:repair`): nearest permutation by maximum-weight assignment (Hungarian) on the n×n one-hot matrix.
- **Equal-budget controls** (`run.py:uniform_sampling_control`, `random_permutation_search`): 2 000 uniformly random bit-vectors decoded and repaired exactly like the QAOA samples, and the best of min(2 000, n!) uniformly random permutations.
- **Approximation audit**: for every instance, all n! permutations are scored under C_out and under both QUBO energies (penalty term is zero on permutations); we report Spearman ρ(E, log C_out), whether argmin E is the DP optimum, and its C_out ratio.
- **Noise**: cardinalities multiplied by exp(N(0, σ²)), selectivities by exp(N(0, σ²/4)), σ ∈ {0, 0.5, 1}; every method (including DP) optimises on the noisy view; plan quality is C_out(DP on truth) / C_out(plan) on the true costs.

## 4. Experimental setup

| item | value |
|---|---|
| queries | chain, star, cycle × n ∈ {4, 5, 6} × seeds 0–4 = 45; cardinalities log-uniform 10³–10⁶ |
| hand-written | 6-relation IMDB-style join (title, movie_info, movie_keyword, keyword, cast_info, name), star on title plus two PK–FK chains; cardinalities are illustrative post-filter estimates |
| qubits | n² = 16 (QAOA), 25, 36 (SA only) |
| QAOA | p ≤ 2, COBYLA ≤ 80 evaluations, 2 000 shots, backend `aer`, seed 0 |
| SA / GA | 200 reads / pop 50 × 30 gens |
| noise σ | 0, 0.5, 1.0 (log-normal) |
| hardware | Apple Silicon laptop, Python 3.13 |
| wall-clock, full run | 291 s |
| wall-clock, `--quick` | ≈ 60 s |

## 5. Results

### 5.1 Plan quality on exact cardinalities (C_out ratio DP / method, mean over 15 instances per n, 95 % bootstrap CI)

| n | greedy | GA | SA, adjacency QUBO | SA, prefix-log QUBO | QAOA p=1 uniform | QAOA p=1 warm | QAOA p=2 warm |
|---|---|---|---|---|---|---|---|
| 4 | 0.990 [0.976, 1.000] | **1.000** | 0.733 [0.581, 0.876] | 0.987 [0.960, 1.000] | 0.603 [0.439, 0.765] (prefix-log) / 0.309 (adjacency) | 0.990 [0.976, 1.000] | 0.991 [0.977, 1.000] |
| 5 | 0.893 [0.797, 0.969] | **0.978** [0.933, 1.000] | 0.522 [0.303, 0.739] | 0.955 [0.895, 0.991] | – | – | – |
| 6 | 0.845 [0.716, 0.958] | **0.998** [0.995, 1.000] | 0.511 [0.280, 0.738] | 0.961 [0.925, 0.989] | – | – | – |

SA returned a valid permutation without repair on 100 % of instances for both encodings (the equality penalties work); the quality gap between the two SA rows is therefore entirely the encoding's approximation error, not infeasibility.

![C_out ratio vs n](results/cost_ratio_vs_n.png)

### 5.2 How well does each QUBO track C_out? (all n! permutations scored)

| n | adjacency: ρ(E, log C_out) | adjacency: argmin E is optimal | adjacency: C_out ratio of argmin | prefix-log: ρ | prefix-log: argmin optimal | prefix-log: ratio of argmin |
|---|---|---|---|---|---|---|
| 4 | 0.44 | 20 % | 0.738 | **0.97** | **93 %** | **0.987** |
| 5 | 0.39 | 13 % | 0.684 | 0.93 | 60 % | 0.955 |
| 6 | 0.35 | 7 % | 0.521 | 0.90 | 60 % | 0.966 |

At n = 4 the global minimum of both QUBOs over all 2^16 bit-vectors is a valid permutation on 15/15 instances. The adjacency proxy is worst on star queries (ρ = 0.11–0.30): every join goes through the hub, so pairwise adjacency carries almost no information about prefix sizes, and its minimiser frequently starts with a cross product (IMDB-style query: SA finds the adjacency minimum exactly, decodes to the order [mi, k, mk, t, ci, n], whose C_out is 3 × 10³ times the optimum — ratio 0.000).

![QUBO energy vs C_out](results/qubo_vs_cout_scatter.png)

### 5.3 QAOA at 16 qubits (n = 4, 15 instances)

| encoding | init | p | C_out ratio | P(sample is a permutation) | best sample feasible | COBYLA evals | time / instance |
|---|---|---|---|---|---|---|---|
| adjacency | uniform | 1 | 0.309 [0.118, 0.535] | 0.004 | 87 % | 31 | 1.1 s |
| adjacency | warm | 1 | 0.939 [0.830, 1.000] | 0.219 | 100 % | 58 | 1.4 s |
| adjacency | uniform | 2 | 0.444 [0.239, 0.643] | 0.001 | 47 % | 53 | 1.9 s |
| adjacency | warm | 2 | 0.945 [0.850, 1.000] | 0.215 | 100 % | 77 | 2.4 s |
| prefix-log | uniform | 1 | 0.603 [0.439, 0.765] | 0.001 | 67 % | 28 | 1.0 s |
| prefix-log | warm | 1 | **0.990** [0.976, 1.000] | 0.188 | 100 % | 33 | 0.9 s |
| prefix-log | uniform | 2 | 0.435 [0.233, 0.645] | 0.000 | 33 % | 39 | 1.6 s |
| prefix-log | warm | 2 | **0.991** [0.977, 1.000] | 0.247 | 100 % | 45 | 1.5 s |
| adjacency | *2 000 random bit-vectors, same pick + repair* | – | 0.293 [0.105, 0.494] | 0.0003 (24 / 65 536 = 0.0004 exact) | 53% | 0 | 0.01 s |
| prefix-log | *2 000 random bit-vectors, same pick + repair* | – | 0.402 [0.197, 0.630] | 0.0003 (0.0004 exact) | 53% | 0 | 0.01 s |
| – | *best of 24 random permutations (as many draws as n!, with replacement; the shot budget spent in the feasible space)* | – | 0.966 [0.917, 1.000] | 1 by construction | 100 % | 0 | – |

From the uniform initial state, only 1–4 samples in 1 000 are valid permutations (24 of 65 536 bit-vectors are), and the lowest-energy sample often is not one; the plan then comes from the Hungarian repair of a near-random vector. From the greedy warm start, 19–25 % of samples are permutations and the returned plan equals the greedy plan's quality (0.990 for greedy alone at n = 4). Depth p = 2 does not change either picture.

The equal-budget controls (last three rows) make the QAOA rows legible. Two thousand uniformly random bit-vectors, pushed through the same lowest-energy pick and Hungarian repair, give C_out ratio 0.29 on the adjacency QUBO and 0.40 on prefix-log — the uniform-init QAOA rows (0.31–0.60) are at or below what the repair alone extracts from random vectors, and a permutation appears among the 2 000 random vectors on only 8 of 15 instances (expected 0.73 hits per instance from the 24 / 65 536 count). The same budget spent on random *permutations* — as many draws with replacement as there are permutations, 24 at n = 4 and 120 / 720 at n = 5 / 6 — reaches 0.966 at n = 4 and 0.998 at n = 5 and 6: above every uniform-init QAOA row and level with the warm-started ones (0.94–0.99), at zero circuit cost, because a 2 000-shot budget is already of the order of n! at every size where QAOA is simulable. The warm-started rows beat random bits only because they carry the greedy plan.

### 5.4 Cardinality-estimation noise (true C_out ratio of the plan chosen on noisy estimates; 45 instances, QAOA rows n = 4 only)

| σ | DP | GA | greedy | SA prefix-log | SA adjacency | QAOA p=1 warm (prefix-log) | QAOA p=1 uniform |
|---|---|---|---|---|---|---|---|
| 0.0 | **1.000** | 0.992 [0.976, 1.000] | 0.909 [0.848, 0.958] | 0.968 [0.943, 0.986] | 0.589 [0.470, 0.704] | 0.990 [0.976, 1.000] | 0.603 [0.439, 0.765] |
| 0.5 | 0.956 [0.918, 0.986] | 0.948 [0.907, 0.980] | 0.887 [0.826, 0.942] | 0.956 [0.927, 0.981] | 0.520 [0.387, 0.650] | 0.937 [0.858, 1.000] | 0.387 [0.192, 0.598] |
| 1.0 | 0.881 [0.806, 0.943] | 0.897 [0.832, 0.950] | 0.865 [0.781, 0.935] | 0.880 [0.808, 0.939] | 0.619 [0.496, 0.743] | 0.900 [0.772, 0.992] | 0.596 [0.373, 0.799] |

![regret vs noise](results/regret_vs_noise.png)

### 5.5 IMDB-style 6-way join

DP, greedy, GA and prefix-log SA all return the optimum [k, mk, t, ci, n, mi] (start from the 2 000-row filtered keyword table, walk the PK–FK chain, join the large cast_info last but one). Adjacency SA returns [mi, k, mk, t, ci, n] with C_out ratio 0.000 (opens with an 800 000 × 2 000 cross product). At σ = 1 all classical methods and prefix-log SA pick the same suboptimal plan (ratio 0.66–0.68).

### 5.6 Cost

| n | DP | greedy | GA | SA adjacency | SA prefix-log | QAOA p=2 warm |
|---|---|---|---|---|---|---|
| 4 | < 0.1 ms | < 0.1 ms | 21 ms | 52 ms | 32 ms | 1.5 s |
| 5 | 0.1 ms | < 0.1 ms | 28 ms | 64 ms | 52 ms | – |
| 6 | 0.2 ms | 0.1 ms | 31 ms | 97 ms | 71 ms | – |

## 6. Discussion & limitations

1. **The QUBO's approximation error dominates everything else.** The adjacency (TSP-like) encoding, simple enough for hardware, correlates so weakly with C_out (ρ ≈ 0.4, collapsing to 0.1–0.3 on star queries) that *solving it exactly* gives plans 25–50 % worse than optimal and catastrophically bad on star-shaped joins. The prefix-log encoding, which is quadratic-exact for Σ log size_k, is 2–3× more expensive in couplings but recovers 96–99 % of optimal on the same instances. Papers reporting annealer/QAOA join-ordering results should report this audit; it costs n! cost evaluations and separates "the solver failed" from "the model is wrong".
2. **QAOA on one-hot permutation QUBOs needs a warm start to be feasible at all**, and once warm-started it returns the warm start's plan. This is the same conclusion as experiment 01 (WS-QAOA inherits its quality from the classical seed) and matches arXiv:2608.20683's motivation for structured initial states; a constraint-preserving mixer over permutations (Hadfield et al. arXiv:1709.03489) is the principled alternative and was not exercised here. The controls in §5.3 sharpen the point: without the warm start QAOA does no better than random bit-vectors through the same repair, and the shot budget spent on random permutations (0.97–1.00) is level with warm-started QAOA at n ≤ 6.
3. **Noise levels the field.** With σ = 1 (a factor-e error on every cardinality, mild by the standards of Leis et al. 2015), exact DP loses 12 % of plan quality and is statistically tied with the GA and prefix-log SA. Improving the *optimiser* below the estimator's noise floor buys nothing; this applies to quantum optimisers as much as classical ones.
4. **Scale.** DP is exact in 0.2 ms at n = 6 and remains practical to n ≈ 12–15; the one-hot QUBO needs n² qubits (144–225), beyond any near-term device for problems DP already solves. The regime where DP fails (n > 20, bushy trees, non-decomposable cost functions) needs n² ≥ 400 qubits with dense couplings.
5. **Limitations.** Left-deep plans only; C_out cost model without physical operators; synthetic PK–FK selectivities and one hand-written IMDB-style query rather than the real JOB benchmark; QAOA only at n = 4 (16 qubits) with a modest COBYLA budget; single seed for the stochastic solvers per instance; noise model is i.i.d. log-normal, whereas real estimation errors are correlated and grow with the number of joins.

## 7. Reproduce

```
cd experiments/03-join-ordering-qubo
uv sync
uv run pytest -q                 # DP == brute force, one-hot round trip, penalty zero on permutations, prefix-log == sum log sizes, repair, smoke
uv run python run.py --quick     # n = 4, chain + star, 2 seeds, p = 1, ~1 min
uv run python run.py             # full, ~4.5 min
```

Outputs: `results/results.json` (per-instance orders, QUBO audits, QAOA samples statistics, noise regrets), `results/cost_ratio_vs_n.png`, `results/regret_vs_noise.png`, `results/qubo_vs_cout_scatter.png`.

## References

- Selinger et al. Access path selection in a relational database management system. SIGMOD 1979.
- Moerkotte, Neumann. Analysis of two existing and one new dynamic programming algorithm for the generation of optimal bushy join trees without cross products. VLDB 2006.
- Leis et al. How good are query optimizers, really? PVLDB 9(3), 2015.
- Schönberger, Scherzinger, Mauerer. Ready to leap (by co-design)? Join order optimisation on quantum hardware. SIGMOD 2023.
- Schönberger, Franz, Scherzinger, Mauerer. Quantum-inspired digital annealing for join ordering. PVLDB 17(3), 2024.
- Nayak et al. Constructing optimal bushy join trees by solving QUBO problems on quantum hardware and simulators. BiDEDE 2023.
- Winker et al. Quantum machine learning for join order optimization using variational quantum circuits. BiDEDE 2023.
- QUBO join ordering arXiv:2606.16247; structured-init QAOA arXiv:2608.20683; arXiv:2509.08817; arXiv:2601.12123.
- Egger, Mareček, Woerner. Warm-starting quantum optimization. Quantum 5, 479 (2021). arXiv:2009.10095.
- Hadfield et al. From the QAOA to a quantum alternating operator ansatz. Algorithms 12, 34 (2019). arXiv:1709.03489.
- Lucas. Ising formulations of many NP problems. Front. Phys. 2, 5 (2014). arXiv:1302.5843.
