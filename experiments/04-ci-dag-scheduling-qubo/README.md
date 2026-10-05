# Scheduling CI/CD job DAGs on heterogeneous runners as a time-indexed QUBO: what the encoding costs, where the horizon hides the answer, and how far HEFT already is from optimal

**Abstract.** A CI pipeline is a DAG of jobs with `needs:` edges, each job runnable on several runner types at different speeds and per-minute prices; the scheduler's job is R|prec|C_max on unrelated parallel machines. Quantum-annealing and QAOA formulations of this problem exist for HPC workflows and job shops (time-indexed one-hot QUBOs), but nobody has asked what they cost on CI-shaped instances or what a CI server's own FIFO dispatch and the standard list scheduler (HEFT) already achieve. We build 16 pipeline instances from eight workflow archetypes (3–11 jobs, 2–5 runners, GitHub-hosted runner prices) and 20 random layered DAGs (Topcuoglu generator, 8–16 jobs, 3 runners), solve each exactly with a continuous-time MILP, and compare FIFO-by-label, HEFT, a simulated-annealing list-scheduling search, and two time-indexed QUBO encodings (sum of sink completions; an explicit one-hot makespan variable) at slot lengths 1/2/5 min and horizons T = HEFT and T = 1.3·HEFT, solved by simulated annealing and — at ≤ 20 qubits — QAOA (p ≤ 2, uniform and HEFT-warm-started), with an exhaustive audit of the QUBO's minimisers. HEFT is optimal on 94 % of the pipelines (ratio 0.999) and within 7 % on the random DAGs (0.933; the gap correlates with layer width per machine, ρ = −0.66), the list-scheduling search reaches 1.000 / 0.970, and the exact MILP takes 0.01–4 s; FIFO-by-label, what a CI server does, is 35–41 % above optimal. The time-indexed QUBO is exact at 1-minute slots but its own discretisation costs 6 % at 2-minute and 22 % at 5-minute slots before any solver runs; with the tight horizon 61–90 % of the variables are pruned because HEFT already sits at the bound, and with a loose horizon simulated annealing reaches 0.96–0.97 on pipelines and 0.85–0.89 on random DAGs after a repair step that is itself a list scheduler. The makespan-variable encoding beats the sink-completion proxy on multi-sink DAGs by 2–4 points; QAOA (≤ 20 qubits) samples a feasible schedule 0–33 % of the time from |+⟩ and 16–97 % when warm-started from HEFT, returning HEFT's schedule. A 20-job pipeline at 1-minute resolution needs 1 600–3 300 qubits after pruning, a 50-job one 9 900–16 600 with 4.6–12 million couplings.

## 1. Background & gap

Scheduling a job DAG on heterogeneous machines is the classic HEFT setting (Topcuoglu, Hariri & Wu, IEEE TPDS 2002): NP-hard, list scheduling with an upward-rank priority and earliest-finish-time insertion is the default heuristic, and exact solutions come from MILP or CP models. CI/CD services implement none of this: each job carries a fixed `runs-on` label chosen by the developer, jobs enter a FIFO queue when their `needs:` complete, and any idle runner with that label takes the head of the queue (GitHub Actions docs; Decan, Mens, Mazrae & Golzadeh, SANER 2022, survey workflow shapes: most workflows have 1–3 jobs, with `needs:` fan-out for matrices and a serial deploy tail). Runner minutes are billed per started minute at type-dependent prices (Linux 2-core 0.008 USD/min, 8-core 0.032, macOS 0.08, GPU 0.07 in 2025).

Quantum formulations: Venturelli, Marchand & Rojo (arXiv:1506.08479) gave the time-indexed job-shop QUBO with start-time windows and penalty terms for machine overlap and precedence; arXiv:2605.25350 maps HPC workflows onto heterogeneous nodes with the same construction (this catalog's entry #5, `docs/03`); arXiv:2401.16381 and later work benchmark QAOA on such scheduling QUBOs at ≤ 30 qubits. None of them (i) uses CI-shaped instances with fixed runner labels and prices, (ii) measures what the time discretisation costs against the continuous-time optimum, (iii) notices that the horizon T needed to bound the qubit count is itself a classical solution, or (iv) reports FIFO-by-label and HEFT as the baselines a CI server would actually be replacing.

## 2. Problem formulation

**Instance.** Jobs j = 1…J with precedence edges (a → b: b starts after a finishes); machines m = 1…M each of a runner type r(m); durations d_{j,m} in integer minutes (∞ if the job cannot run on that type — no Docker on macOS runners, GPU jobs only on GPU runners); price c_r per minute. CCR = 0: artifacts always pass through the artifact store, so there is no machine-locality communication term. A schedule assigns each job a machine and a start time; it is valid if precedence holds, compatible machines are used, and no machine runs two jobs at once. Objective: makespan C_max, optionally + λ·cost with cost = Σ_j d_{j,m_j} c_{r(m_j)} (λ in minutes per USD).

**Instances** (`instances.py`). (a) Eight pipeline archetypes — chain3, diamond4, fanout5, lib-matrix (lint → build → 3-version test matrix → publish), web-app (staging + production deploy tail, 9 jobs), cross-platform (macOS build/test arm), ml-pipeline (GPU train/eval), monorepo (3 services → integration → 3 images → deploy, 11 jobs) — with 13 job classes (base minutes × per-runner speed factor × lognormal jitter σ = 0.25, rounded up), two duration seeds each; runner pools of 2, 3 or 5 machines. (b) Topcuoglu random layered DAGs with CCR = 0, β = 1 (durations U[w/2, 3w/2] across two Linux runner types), shape α ∈ {1, 2} (α = 2 is wide: ≈ 2√J jobs per layer), 3 machines.

**Time-indexed QUBO** (`qubo_model.py`). Slot length s ∈ {1, 2, 5} min; d'_{j,m} = ⌈d_{j,m}/s⌉; horizon T slots. Variables x_{j,m,t} = 1 iff job j starts on m at slot t, with t restricted to the window [ES_j, T − d'_{j,m} − tail_j] (longest paths of minimum durations before and after j; Venturelli's pruning). Energy

E = obj + A Σ_j (1 − Σ_{m,t} x_{j,m,t})² + B Σ_m Σ_{j<k} Σ_{overlapping t,t'} x_{j,m,t} x_{k,m,t'} + C Σ_{a→b} Σ_{m,m'} Σ_{t' < t + d'_{a,m}} x_{a,m,t} x_{b,m',t'}

with two objective encodings: **sink** — obj = Σ_{j ∈ sinks} Σ (t + d'_{j,m}) x_{j,m,t}, which equals the makespan iff the DAG has a single sink (all pipeline archetypes do; the random DAGs do not); **makespan** — one-hot indicator y_τ, τ ∈ [LB, T], obj = Σ τ y_τ, plus C Σ x_{j,m,t} y_τ [t + d'_{j,m} > τ], exact for any DAG at the price of T − LB + 1 extra qubits. Cost enters as λ Σ d'_{j,m} c_r x_{j,m,t}. All penalty weights equal (objective range) + 1, so every infeasible assignment costs more than any feasible one; the audit below checks this. Horizon T = the HEFT makespan on the slotted instance (tight: the QUBO can only tie HEFT) or ⌈1.3 × HEFT⌉ (loose).

## 3. Method

- **FIFO-by-label** (`schedule.py:fifo_default`): every job on its cheapest compatible runner type (the developer default); ready jobs queue in order of ready time; a runner that frees up takes the first queued job with its label; online, no insertion, no runner choice. This is the CI server.
- **HEFT** (`heft`): upward rank with mean durations, insertion-based earliest-finish-time machine choice; the cost-aware variant minimises EFT + λ·cost per job.
- **Local search** (`local_search`): simulated annealing over (priority keys, machine per job), decoded by insertion list scheduling, started from HEFT; 1 000 iterations × 4 restarts. The classical metaheuristic control on the real objective.
- **Exact** (`exact.py:milp_continuous`): continuous-time disjunctive MILP (start times, assignment binaries, one order binary per unordered pair that can share a machine, big-M = HEFT makespan), HiGHS via `scipy.optimize.milp`, 120 s limit. `milp_discrete`: the time-indexed model with exactly the QUBO's variables — the best any QUBO solver can do at that slot length and horizon.
- **SA on the QUBO**: dwave-neal, 100 reads (30 above 300 variables), 1 000 sweeps; raw sample decoded (one-hot? valid?) and reported both as-is and after **repair** = insertion list scheduling with the decoded start times as priorities and the decoded machines kept. Skipped above 1 500 variables or 250 000 quadratic terms (counts still reported).
- **QAOA** (`qaoa.py`, qcore `aer`): configurations with ≤ 20 qubits, p ∈ {1, 2}, COBYLA ≤ 60 iterations, 2 000 shots, |+⟩ start or warm start from the HEFT schedule (amplitudes 0.9/0.1, Egger et al. 2021); P(feasible) over samples, lowest-energy sample repaired.
- **Audit** (`qubo_model.py:audit`): for ≤ 22 qubits the full 2ⁿ diagonal (is the global argmin one-hot, feasible, optimal?); for ≤ 3 × 10⁵ one-hot points the product of windows (number of feasible schedules, degeneracy of the optimum, Spearman ρ between energy and true objective, energy = objective?).
- **Scaling**: FIFO/HEFT/local-search times at J = 50–400; QUBO variable and quadratic-term counts (pruned and unpruned) at J = 20, 30, 50 for both slot lengths and horizons.
- All ratios are OPT / method on the true-minute objective (1 = optimal); a slotted schedule is re-evaluated with the real durations (starts at slot boundaries stay feasible because d ≤ d'·s).

## 4. Experimental setup

| item | value |
|---|---|
| instances | 16 pipelines (8 archetypes × 2 duration seeds, J = 3–11, M = 2–5) + 20 Topcuoglu DAGs (J = 8–16, α ∈ {1, 2}, β = 1, M = 3) |
| QUBO configurations | slot ∈ {1, 2, 5} min × T ∈ {HEFT, 1.3·HEFT} × {sink, makespan} encodings, λ = 0; one configuration (slot 1, loose, makespan) at λ = 20 min/USD |
| solvers | HiGHS MILP (continuous and time-indexed), dwave-neal SA, QAOA on `aer` (≤ 20 qubits, p ≤ 2) |
| classical | FIFO-by-label, HEFT, SA list-scheduling search (1 000 × 4) |
| seed / backend | 0 / aer |
| hardware | Apple Silicon laptop, Python 3.13; `--quick` ≈ 55 s, full run 1 339 s |

## 5. Results

All numbers are from `results/results.json` (seed 0, backend aer, full run 1 339 s). Ratios are OPT / method on true-minute makespan (1 = optimal); CIs are bootstrap 95 %.

### 5.1 Classical schedulers against the exact optimum (λ = 0)

| instances | FIFO-by-label | HEFT | list-scheduling SA | exact MILP |
|---|---|---|---|---|
| 16 pipelines, J = 3–11 | 0.651 [0.576, 0.730], optimal 6 %, worst 0.43, 0.16 ms | 0.999 [0.996, 1.000], optimal 94 %, worst 0.98, 0.13 ms | 1.000, optimal 100 %, 181 ms | 0.01 s mean, 0.1 s max; LB gap 6.3 % |
| 20 random DAGs, J = 8–16, α ∈ {1, 2}, M = 3 | 0.590 [0.562, 0.618], optimal 0 %, worst 0.51, 0.37 ms | 0.933 [0.907, 0.959], optimal 25 %, worst 0.77, 0.22 ms | 0.970 [0.955, 0.983], optimal 35 %, worst 0.87, 351 ms | 0.78 s mean, 4.2 s max; LB gap 18 % |

HEFT's only pipeline miss is `ml-pipeline` (0.977: the GPU chain leaves a 1-minute slack it fills greedily). On random DAGs the HEFT gap tracks contention: Spearman ρ = −0.66 between layer width / M and the HEFT ratio; the worst case (0.774) is a 5-wide layer on 3 machines. FIFO's loss is the fixed cheapest label (no 8-core runner is ever used) plus queue order.

### 5.1a Seed variance of the stochastic solvers (paired reruns, same instances)

`run.py --solver-seed k --out results/solver_seed<k>` reruns the whole harness with the instance RNG fixed and only the solver RNGs (list-scheduling SA, SA on the QUBO, QAOA sampling) reseeded; `scripts/seed_variance.py` pairs the runs entry by entry and writes `results/seed_variance.json`. Seeds 0, 1, 2; ratios are OPT / method on true-minute makespan; the paired CI is a 95 % bootstrap over the per-entry differences (seed k − seed 0).

| quantity | paired entries | mean per seed | paired diff vs seed 0 | entries identical to seed 0 | by kind: mean ± across-seed s.d. of the mean |
|---|---|---|---|---|---|
| list-scheduling SA, ratio | 72 | 0.9900 / 0.9920 / 0.9921 | seed 1: +0.0020 [-0.0019, +0.0060], seed 2: +0.0021 [-0.0020, +0.0062] | 74 % / 76 % | pipeline: 1.001 ± 0.0000 (max per-instance |Δ| 0.000); random: 0.981 ± 0.0022 (max per-instance |Δ| 0.074) |
| QUBO SA, ratio after repair | 461 | 0.8735 / 0.8747 / 0.8715 | seed 1: +0.0012 [-0.0040, +0.0065], seed 2: -0.0020 [-0.0064, +0.0027] | 56 % / 53 % | pipeline: 0.898 ± 0.0001 (max per-instance |Δ| 0.197); random: 0.853 ± 0.0030 (max per-instance |Δ| 0.273) |
| QUBO SA, raw ratio | 461 | 0.8069 / 0.8129 / 0.8047 | seed 1: +0.0059 [-0.0071, +0.0204], seed 2: -0.0022 [-0.0125, +0.0080] | 54 % / 56 % | pipeline: 0.860 ± 0.0049 (max per-instance |Δ| 1.000); random: 0.763 ± 0.0038 (max per-instance |Δ| 1.000) |
| QAOA, ratio after repair | 196 | 0.8706 / 0.8711 / 0.8732 | seed 1: +0.0005 [-0.0056, +0.0068], seed 2: +0.0026 [-0.0020, +0.0076] | 93 % / 95 % | pipeline: 0.871 ± 0.0014 (max per-instance |Δ| 0.229) |
| QAOA, P(feasible) | 196 | 0.4003 / 0.4019 / 0.4008 | seed 1: +0.0016 [+0.0007, +0.0025], seed 2: +0.0005 [-0.0008, +0.0018] | 10 % / 12 % | pipeline: 0.400 ± 0.0008 (max per-instance |Δ| 0.033) |

The seed changes the list-scheduling SA's mean ratio by at most 0.0021 and the QUBO SA's by at most 0.0020; the only paired CIs that exclude zero are QAOA P(feasible) vs seed 1 (+0.0016) — shifts at the third decimal. The across-seed standard deviation of the per-kind means is one to two orders of magnitude below the differences between methods in §5.1, so the single-seed tables above stand; the CIs there remain CIs over instances.

Scaling (Topcuoglu DAGs, M = 5): HEFT 1.6 / 4.7 / 16 / 60 ms at J = 50 / 100 / 200 / 400 with makespans 64 / 147 / 300 / 634, matched exactly by the SA search at 0.4 / 1.4 / 5.1 / 20.7 s; FIFO 1.75–1.95× longer.

### 5.2 The time-indexed QUBO: what the encoding costs before any solver runs

`disc` = exact optimum of the slotted problem re-evaluated in true minutes (HiGHS on the QUBO's own variables, always optimal, ≤ 1.1 s). `pruned` = fraction of J·M·T variables removed by the windows.

| slot | horizon | pipelines: qubits (pruned) | disc ratio | SA-QUBO repaired ratio [CI] | SA raw valid / optimal | random DAGs: qubits (pruned) | disc ratio | SA repaired (sink / makespan) |
|---|---|---|---|---|---|---|---|---|
| 1 min | T = HEFT | 67 / 863 (0.90) | 1.000 | 0.996 [0.988, 1.000] | 88 % / 88 % | 458 / 1 253 (0.63) | 1.000 | 0.947 / 0.939 |
| 1 min | 1.3·HEFT | 304 / 1 136 (0.70) | 1.000 | 0.972 [0.952, 0.990] | 100 % / 38 % | 856 / 1 642 (0.47), 2 skipped | 1.000 | 0.852 / 0.890 |
| 2 min | T = HEFT | 46 / 467 (0.86) | 0.940 | 0.940 | 100 % / 100 % | 252 / 654 (0.61) | 0.952 | 0.918 / 0.933 |
| 2 min | 1.3·HEFT | 180 / 618 (0.66) | 0.940 | 0.916 [0.889, 0.943] | 100 % / 50 % | 469 / 866 (0.45) | 0.949 | 0.835 / 0.845 |
| 5 min | T = HEFT | 36 / 226 (0.79) | 0.781 | 0.781 | 100 % / 100 % | 146 / 314 (0.53) | 0.833 | 0.798 / 0.796 |
| 5 min | 1.3·HEFT | 107 / 305 (0.58) | 0.781 | 0.771 [0.736, 0.809] | 100 % / 75 % | 257 / 423 (0.38) | 0.828 | 0.695 / 0.727 |

(makespan encoding for the pipeline columns; the sink encoding is identical there because every pipeline has one sink.) Three things are visible. (i) **Discretisation loss**: rounding durations up to 2- and 5-minute slots costs 6 % and 22 % of makespan on pipelines (5 % and 17 % on random DAGs) in the *exact* optimum of the slotted problem — the ceiling for any QUBO solver. (ii) **The horizon is the answer**: with T = HEFT the windows leave 4–36 variables on pipelines and SA's raw sample is already optimal on 88–100 % of them; nothing was solved that HEFT had not. (iii) **A loose horizon exposes the solver**: at 1.3·HEFT SA's raw samples are valid but optimal on 0–50 %, and its repaired quality (0.97 pipelines, 0.85–0.89 random) comes from the repair — an insertion list scheduler seeded with the sample's priorities — not from the sample (raw ratios 0.75–0.92).

Audits (≤ 22 qubits full diagonal, 5–7 pipeline configurations per slot; ≤ 3 × 10⁵ one-hot points, 4–14): the global minimiser is feasible and optimal in 100 % of cases, energy = objective on every feasible one-hot assignment, Spearman 1.0. The penalty weights are right; the encoding is exact at its slot length. Degeneracy: with the tight horizon the mean number of optimal schedules among feasible assignments is 711–1 263 (every feasible assignment is optimal), with the loose horizon 2–6 of 40–1 000.

### 5.3 Sink-completion proxy vs makespan variable

On the 20 random DAGs (3–7 sinks each) the makespan encoding is better than the sink-sum proxy in 5 of 6 configurations: 0.890 vs 0.852 (1 min, loose), 0.933 vs 0.918 (2 min, tight), 0.845 vs 0.835, 0.727 vs 0.695 (5 min, loose); it costs T − LB + 1 extra qubits (8–18 here) and one extra dense block of couplings.

### 5.4 QAOA (49 configurations with ≤ 20 qubits, all pipelines)

| configuration (qubits) | p = 1, |+⟩ | p = 1, warm (HEFT) | p = 2, |+⟩ | p = 2, warm |
|---|---|---|---|---|
| 1 min, T = HEFT, makespan (7.0) | 0.958 / 0.33 | 1.000 / 0.77 | 1.000 / 0.37 | 1.000 / 0.82 |
| 2 min, T = HEFT, sink (11.1) | 0.934 / 0.15 | 0.934 / 0.62 | 0.934 / 0.22 | 0.934 / 0.71 |
| 2 min, 1.3·HEFT, sink (15.3) | 0.849 / 0.002 | 0.944 / 0.30 | 0.944 / 0.002 | 0.944 / 0.27 |
| 2 min, 1.3·HEFT, makespan (17.0) | 0.802 / 0.000 | 0.917 / 0.16 | 0.851 / 0.000 | 0.917 / 0.29 |
| 5 min, T = HEFT, makespan (10.3) | 0.768 / 0.22 | 0.793 / 0.66 | 0.793 / 0.32 | 0.793 / 0.79 |
| 5 min, 1.3·HEFT, makespan (14.3) | 0.712 / 0.009 | 0.764 / 0.23 | 0.663 / 0.014 | 0.764 / 0.58 |

Entries: OPT / makespan after repair, P(sample feasible). From |+⟩ the feasible fraction collapses from 0.3–0.6 at 4–7 qubits to ≤ 0.02 at 14–20; warm-starting from HEFT keeps it at 0.16–0.97 and the returned schedule is the warm start's (its ratio equals the discretisation ceiling of the configuration: 1.000, 0.940, 0.781 — compare §5.2). p = 2 does not change the picture.

### 5.5 Cost-aware objective (λ = 20 min / USD)

| instances | exact objective (makespan, cost) | FIFO | HEFT + λ·cost | list-scheduling SA | SA-QUBO (1 min, 1.3·HEFT) |
|---|---|---|---|---|---|
| pipelines | 44.0 (24.9 min, 0.96 USD) | 0.812 | 0.994, optimal 75 % (24.9 min, 0.98 USD) | 1.003 (24.9 min, 0.95 USD) | 0.952, raw valid 100 %, optimal 31 % |
| random DAGs | 59.2 (33.3 min, 1.29 USD) | 0.834 | 0.944, optimal 10 % | 0.992 | 0.937 (3 skipped) |

Pricing runner minutes moves the optimum from 1.45 to 0.96 USD per pipeline run at +0.7 min of makespan; the cost term is a linear addition to every method here (a ratio above 1 for the SA search means it found the same objective as the MILP within its 120 s limit). FIFO's cheapest-label rule is the most cost-efficient by construction (0.75 USD) and 35–41 % slower.

### 5.6 Qubit counts for realistic pipelines (makespan encoding, M = 5)

| J | slot 1 min, T = HEFT | slot 1 min, 1.3·HEFT | slot 5 min, T = HEFT | slot 5 min, 1.3·HEFT |
|---|---|---|---|---|
| 20 | 1 614 / 5 400, 2.5 × 10⁵ couplings | 3 319 / 7 100, 9.6 × 10⁵ | 434 / 1 300, 1.6 × 10⁴ | 838 / 1 700, 5.6 × 10⁴ |
| 30 | 2 150 / 7 800, 3.4 × 10⁵ | 4 536 / 10 200, 1.3 × 10⁶ | 683 / 1 950, 2.8 × 10⁴ | 1 287 / 2 550, 9.3 × 10⁴ |
| 50 | 9 868 / 22 500, 4.6 × 10⁶ | 16 645 / 29 250, 1.2 × 10⁷ | 2 312 / 5 250, 2.3 × 10⁵ | 4 069 / 7 000, 6.7 × 10⁵ |

(pruned / unpruned qubits.) The 5-minute slots that keep a 50-job pipeline under 5 000 qubits cost 17–22 % of makespan (§5.2).

Figures: `results/ratio_vs_J.png`, `results/qubits_vs_J.png`, `results/discretisation_loss.png`, `results/qaoa_feasibility.png`.

## 6. Discussion & limitations

1. **The baseline a CI server would replace is FIFO-by-label, and HEFT already closes 90–100 % of that gap** in 0.1–0.2 ms with no runner-choice input from the developer; the exact MILP closes the rest in ≤ 4 s at these sizes. A CI vendor that wanted the 35–41 % makespan reduction could ship HEFT today; it is not a quantum result, and it is where the value is.
2. **Two costs of the QUBO are paid before any solver runs.** Time discretisation makes the exact slotted optimum 6–22 % worse than the continuous one at slot lengths that keep the qubit count sane; and the horizon needed to bound T is a HEFT run, whose tightness prunes 61–90 % of the variables and leaves an instance whose every feasible assignment is optimal. A QUBO benchmark that reports success with T = a heuristic's makespan is reporting the heuristic.
3. **Repair is a scheduler.** The decoded samples are valid at a loose horizon but rarely optimal; the reported SA-QUBO quality (0.97 / 0.85–0.89) is produced by insertion list scheduling over the sample's priorities. Any QUBO-scheduling result that repairs infeasible samples should report the raw sample's quality, as done here (0.75–0.92).
4. **Encoding choices are measurable.** The makespan-variable encoding is worth its T − LB + 1 qubits on multi-sink DAGs (+2–4 points); on single-sink pipelines the sink proxy is exact and cheaper. The audit finds no penalty-weight problem: equality one-hot constraints with penalty = objective range + 1 are sound (unlike experiment 02's inequality encoding).
5. **Warm-started QAOA returns its warm start.** Feasibility from |+⟩ vanishes above ~10 qubits; from HEFT it is 0.2–0.9 and the best sample is HEFT's schedule at the slot's discretisation ceiling. This repeats experiments 01, 03 and 26.
6. **Limitations.** Synthetic instances (archetype pipelines with lognormal durations, Topcuoglu DAGs); no communication costs (defensible for CI artifact stores, not for HPC); runner pools of ≤ 5 machines; the main tables use one solver seed (their CIs are over instances), but the paired reruns in §5.1a show the seed moves the stochastic solvers' mean ratios by ≤ 0.01; the MILP's 120 s limit was never binding at λ = 0 and produced one ratio of 1.003 at λ = 20 where the SA search beat the time-limited MILP by 0.3 %. Real CI traces (GitHub Actions run logs) would fix the duration distributions and the runner mix but not the structural conclusions.

## 7. Reproduce

```
cd experiments/04-ci-dag-scheduling-qubo
uv sync
uv run pytest -q             # 6 tests, < 2 s
uv run python run.py --quick    # 10 instances, ≈ 55 s
uv run python run.py            # 36 instances + scaling, ≈ 22 min
uv run python run.py --solver-seed 1 --out results/solver_seed1   # paired rerun, solver RNGs only (§5.1a)
uv run python run.py --solver-seed 2 --out results/solver_seed2
uv run python scripts/seed_variance.py                            # → results/seed_variance.json
```

Outputs `results/results.json` (aggregates under `metrics.per_kind`, per-instance rows under `instances`), four PNGs and `results/run.log`.

## References

- Topcuoglu, H., Hariri, S., Wu, M.-Y. "Performance-effective and low-complexity task scheduling for heterogeneous computing", IEEE TPDS 13(3), 2002 (HEFT, random DAG generator).
- Venturelli, D., Marchand, D. J. J., Rojo, G. "Quantum annealing implementation of job-shop scheduling", arXiv:1506.08479.
- arXiv:2605.25350 (workflow mapping onto heterogeneous HPC nodes as QUBO); arXiv:2401.16381 (QAOA for scheduling QUBOs).
- Decan, A., Mens, T., Mazrae, P. R., Golzadeh, M. "On the use of GitHub Actions in software development repositories", SANER 2022.
- GitHub Docs, "About billing for GitHub Actions" (per-minute runner prices, 2025).
- Egger, D. J., Mareček, J., Woerner, S. "Warm-starting quantum optimization", Quantum 5, 479 (2021).
- Huangfu, Q., Hall, J. A. J. "Parallelizing the dual revised simplex method" (HiGHS), Math. Prog. Comp. 10 (2018).
- Experiments 02, 03, 26 of this repository (QUBO feasibility audits, proxy objectives, warm-started QAOA).
