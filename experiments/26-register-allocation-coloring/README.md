# Register allocation as graph colouring on real interference graphs: one-hot QAOA, simulated annealing and a qudit-inspired mean-field search against Chaitin–Briggs, DSATUR and an exact solver, with spill cost as the real objective

**Abstract.** Quantum and quantum-inspired graph-colouring papers benchmark on DIMACS or random graphs and stop at "is it k-colourable"; a compiler asks a different question — which variables to spill, at minimum weighted cost, so that the rest fits in k registers — on interference graphs whose structure is anything but random. We build 45 interference graphs by backward liveness analysis over CPython bytecode of hand-written functions (6–24 locals; spill weight = uses × (1 + loop depth)), plus size-matched chordal (interval) and G(n, m) controls, and compare an exact branch-and-bound over spill sets, Chaitin–Briggs optimistic colouring, DSATUR with greedy spilling, simulated annealing on a one-hot QUBO with a spill choice, a qudit-inspired mean-field annealer over (k+1)-level product states, and QAOA (p ≤ 2, ≤ 20 qubits) on the same QUBO. Every real interference graph is chordal (clique number 7.5 on average, density 0.78) and needs spills at k ≤ 4; the exact solver takes 0.1–0.5 ms. Chaitin–Briggs reaches 97–99 % of the optimal spill cost (optimal on 71–89 % of graphs), the mean-field annealer 97–99 %, SA on the QUBO 89–99 % and 6–17× slower, DSATUR-with-naive-spilling 49–65 %. The equality-constrained QUBO passes the feasibility audit that experiment 02's inequality encoding failed (one-hot argmin optimal and global argmin feasible on 100 % of audited graphs), so its weakness is purely the solver. QAOA samples a valid allocation 1–2 % of the time from |+⟩ and 24–63 % when warm-started from DSATUR, returning the warm start's quality; an equal-budget control of 2 000 uniformly random bitstrings through the same decode-and-repair pipeline is level with the QAOA arms on two of the three QAOA instances, so at this size the repair, not the sampler, sets the result. On 30–240-node controls Chaitin–Briggs is within 0–3 % of the best method at ≤ 20 ms; nothing here needs, or would benefit from, a quantum device.

## 1. Background & gap

Register allocation by graph colouring (Chaitin et al. 1981; Chaitin 1982) with optimistic colouring and spill-cost heuristics (Briggs, Cooper, Torczon, TOPLAS 1994) is the textbook back-end problem. For SSA-form programs the interference graph is chordal, so k-colourability is polynomial and the hard part is only the spill choice (Hack & Goos 2006; Bouchez, Darte, Rastello 2007). DSATUR (Brélaz 1979) is the standard colouring heuristic.

Quantum graph colouring: one-hot QUBOs for QAOA and annealers (arXiv:1912.03700, arXiv:2009.07314, arXiv:2406.00792, arXiv:2608.08694) and "qudit-inspired" local search that treats each vertex as a (k)-level system (arXiv:2605.03524). All evaluate on DIMACS/random graphs with χ(G) as the target; none uses compiler interference graphs, none includes spilling, and none reports what the chordality of real graphs does to the comparison. The catalog entry (docs/03 #2) flagged exactly this gap.

## 2. Problem formulation

**Interference graph** (`interference.py`). For a function, `dis.get_instructions` gives the bytecode; super-instructions are expanded to def/use micro-ops on locals; a CFG over instruction indices follows fall-through and jump targets; backward liveness runs to a fixpoint; two locals interfere if both are live at some program point or one is defined while the other is live-out (Chaitin's rule); parameters form a clique. Spill weight w_v = [v is a parameter] + Σ_{reference sites} (1 + loop depth). 45 functions (sorting, parsing, numerics, graph algorithms, systems code), 6–24 locals.

**Objective.** Given k registers, choose a spill set S ⊆ V minimising Σ_{v∈S} w_v subject to G − S being properly k-colourable; output the colouring. Ratio = OPT / method (1 = optimal; 1 by convention when both are 0).

**QUBO** (`qubo_model.py`). x_{v,c} for c ∈ {0…k−1} ∪ {spill}: E = Σ_v w_v x_{v,spill} + A Σ_v (1 − Σ_c x_{v,c})² + B Σ_{(u,v)∈E} Σ_{c<k} x_{u,c} x_{v,c}, with B = Σw + 1 (a conflict is never cheaper than spilling everything) and A = 2B. "Exactly one choice per variable" is a genuine equality, so the squared penalty is the right form here — unlike the at-least-one coverage constraint of experiment 02. n(k+1) qubits.

## 3. Method

- **Exact** (`solvers.py:exact_spill`): branch and bound; nodes in decreasing-degree order, each coloured or spilled, first node's colour fixed, prune on spilled weight ≥ incumbent (Chaitin–Briggs solution as the initial incumbent); node budget 2 × 10⁶ (never hit: `exact_frac` = 1.00 everywhere).
- **Chaitin–Briggs**: simplify nodes of degree < k; when stuck, mark the node minimising w/degree as a potential spill and remove it; select colours in reverse order, spilling only if no colour is free (optimistic).
- **DSATUR + naive spill**: DSATUR order with k colours; a node with no free colour is spilled (the simplest rule; it never reconsiders a cheaper neighbour — documented weakness).
- **SA on the QUBO**: dwave-neal, 100 reads; decode one-hot; repair (invalid → spill; conflicting edge → spill cheaper endpoint; then re-insert spilled nodes heaviest-first where a colour is free).
- **Qudit-inspired mean-field annealing**: each variable a probability vector over k+1 choices (simplex enforces one-hot, no A penalty); E(p) = Σ_v w_v p_v[spill] + B Σ_edges Σ_c p_u[c] p_v[c]; p_v ← softmax(−β ∂E/∂p_v) with β ramped 0.05 → 8 over 300 steps, 8 restarts; argmax decode + repair. This is the classical product-state ("qudit") relaxation behind the cited qudit-inspired solvers; O(steps·(n+m)·(k+1)).
- **QAOA**: p ∈ {1, 2} on the QUBO Hamiltonian (`qaoa.py` from experiment 01, qcore `aer`), uniform |+⟩ or warm start from DSATUR (c = 0.9/0.1), COBYLA ≤ 80, 2 000 shots; P(feasible) = fraction of samples decoding to a valid allocation; lowest-energy sample repaired.
- **Audit** (`qubo_model.py:audit`): for graphs with (k+1)^n ≤ 3 × 10⁵ assignments, enumerate the one-hot subspace and check the QUBO argmin against the true optimum; for n(k+1) ≤ 20 also the global argmin over all bitstrings.
- **Controls**: interval graphs (chordal, SSA-like) and G(n, m) with matched (n, m); larger controls n ∈ {30, 60, 120, 240} for the scalable methods (exact at n = 30).

## 4. Experimental setup

| item | value |
|---|---|
| real graphs | 45 bytecode interference graphs, n = 6–24, k ∈ {2, 3, 4} |
| controls | 10 chordal + 10 random at the real sizes; 4 + 4 large (30–240 nodes, k = 3) |
| QUBO | B = Σw + 1, A = 2B; qubits n(k+1) |
| QAOA | ≤ 20 qubits (n = 6, k = 2 only: 3 instances), p ≤ 2, COBYLA ≤ 80, 2 000 shots, warm start from DSATUR |
| SA / mean-field | 100 reads / 300 steps × 8 restarts |
| backend / seed | aer / 0 |
| hardware | Apple Silicon laptop, Python 3.13 |
| wall-clock, full run | 56 s under concurrent load (55 s idle) |
| wall-clock, `--quick` | ≈ 15 s |

## 5. Results

### 5.1 What real interference graphs look like (n ≈ 10, first k)

| family | mean degree | max degree | clique number | chordal | density | isolated |
|---|---|---|---|---|---|---|
| bytecode (45) | 7.1 | 8.9 | 7.5 | 100 % | 0.78 | 0.5 % |
| interval control (10) | 2.6 | 4.5 | 4.0 | 100 % | 0.26 | 8 % |
| G(n, m) control (10) | 2.6 | 4.5 | 2.8 | 20 % | 0.26 | 12 % |

CPython keeps parameters and loop-carried locals live for most of a function, so the bytecode graphs are dense cliques-with-fringes: every one needs spills at k = 2 and 3, and 44/45 at k = 4 (mean 6.0 / 4.7 / 3.6 spilled variables).

![graph statistics](results/graph_statistics.png)

### 5.2 Spill-cost ratio OPT / method (bytecode graphs; mean over 45, 95 % bootstrap CI; "optimal" = fraction of graphs solved exactly)

| k | exact time | Chaitin–Briggs | DSATUR + spill | mean-field (qudit-inspired) | SA on QUBO (+repair) |
|---|---|---|---|---|---|
| 2 | 0.1 ms | 0.986 [0.976, 0.994], optimal 76 % | 0.648 [0.607, 0.689], 0 % | 0.989 [0.981, 0.995], 78 % | **0.992** [0.985, 0.997], 82 % |
| 3 | 0.2 ms | 0.968 [0.949, 0.985], 71 % | 0.553 [0.511, 0.595], 0 % | **0.970** [0.952, 0.986], 73 % | 0.957 [0.928, 0.979], 69 % |
| 4 | 0.5 ms | **0.983** [0.966, 0.996], 89 % | 0.492 [0.438, 0.549], 2 % | 0.972 [0.948, 0.992], 87 % | 0.887 [0.835, 0.927], 36 % |

Times per graph: Chaitin–Briggs 0.1 ms, DSATUR < 0.1 ms, mean-field 14 ms, SA 36–63 ms. The SA row's raw (pre-repair) solutions were valid on 100 % of graphs; the mean-field argmax needed repair on 100 % (its product-state decode leaves a few conflicts that the repair fixes at small cost).

![spill ratio vs n](results/spill_ratio_vs_n.png)

Controls (10 each): on chordal intervals Chaitin–Briggs 0.98–1.00, mean-field 0.95–1.00, SA 0.71–0.87, DSATUR 0.59–0.87; on G(n, m) at k ≥ 3 no spills are needed and all methods except SA (0.40–0.70) find a colouring on ≥ 70 % of graphs (Chaitin–Briggs spilled needlessly on 3/10 at k = 3 — its potential-spill heuristic commits early on sparse graphs).

### 5.3 QUBO audit

| family, k | graphs audited | one-hot argmin = true optimum | global argmin (all 2^{n(k+1)}) feasible |
|---|---|---|---|
| bytecode, k = 2 | 9 | 100 % | 100 % (n(k+1) ≤ 20) |
| bytecode, k = 3 / 4 | 9 / 3 | 100 % / 100 % | (> 20 qubits) |
| chordal, random, k = 2 | 3 / 3 | 100 % | 100 % |

With equality penalties the QUBO is a faithful encoding; the gaps in §5.2 are the annealer's, not the model's.

### 5.4 QAOA (n = 6, k = 2 → 18 qubits; 3 instances)

| init | p | P(sample is a valid allocation) | cost ratio after repair |
|---|---|---|---|
| uniform | 1 | 0.013 (bytecode) / 0.019 / 0.000 | 0.77 / 1.00 / 1.00 |
| *2 000 uniform random bitstrings, same lowest-energy pick and repair* | – | 0.000 / 0.001 / 0.001 measured; ((k+1)/2^{k+1})^n = (3/8)^6 = 0.003 analytic | 0.82 / 1.00 / 0.00 |
| warm (DSATUR) | 1 | 0.244 / 0.249 / 0.288 | 0.77 / 1.00 / 1.00 |
| uniform | 2 | 0.018 / 0.002 / 0.101 | 0.92 / 0.00 / 0.00 |
| warm (DSATUR) | 2 | **0.629** / 0.190 / 0.357 | 0.85 / 1.00 / 1.00 |

(Three instances listed as bytecode / chordal / random.) The warm start raises feasibility 20–60× and the returned allocation is the warm start's; from |+⟩ the lowest-energy sample of 2 000 is a valid allocation only after repair. The equal-budget control — 2 000 bitstrings drawn uniformly at random, pushed through the same lowest-energy pick, decode and repair — produces a valid allocation in 0 / 2 / 2 of 2 000 samples on the three instances (the analytic 0.3 % predicts 5.6) and, after repair, cost ratios 0.82 / 1.00 / 0.00: level with the QAOA arms on the bytecode instance (0.77–0.92) and the chordal one (1.00), and a failure on the random graph exactly where uniform-init QAOA at p = 2 also fails (its optimum spills nothing, so any spilled node gives ratio 0). The repair (spill invalid nodes, re-insert heaviest first wherever a colour is free) is itself a colouring heuristic that solves these 6-node graphs from almost any starting point; what QAOA adds over random bits is P(valid) — 5–200× with a warm start — and at this size that shows up in the repaired cost only on the one instance whose optimum is a proper colouring. These three-instance rows are also seed-sensitive: under two other solver seeds (§5.6) the mean ratio over the 15 QAOA-and-control entries drops from 0.74 to 0.60, because two of the three instances have optimum 0 (no spill needed), so a single spilled node in the lowest-energy sample flips the ratio from 1.00 to 0.00. Read the table as three anecdotes with P(valid) as the stable quantity (its seed effect is ≤ 0.006).

![QAOA feasibility](results/qaoa_feasibility.png)

### 5.5 Larger controls (k = 3; exact at n = 30)

| n | family | exact | Chaitin–Briggs | mean-field | SA on QUBO | DSATUR |
|---|---|---|---|---|---|---|
| 30 | chordal | 28 | **28** (0.3 ms) | 43 (19 ms) | 73 (75 ms) | 81 |
| 30 | random | 21 | 27 | 33 | 78 | 49 |
| 60 | chordal | – | 208 | **203** (28 ms) | 244 (182 ms) | 248 |
| 120 | chordal | – | **524** (5 ms) | 553 (43 ms) | 604 (0.47 s) | 654 |
| 240 | chordal | – | **1128** (19 ms) | 1218 (88 ms) | – (> 700 qubits) | 1340 |
| 240 | random | – | **1024** | 1065 | – | 1236 |

![time vs n](results/time_vs_n_big.png)

### 5.6 Seed variance of the stochastic solvers (paired reruns, same graphs)

`run.py --solver-seed k --out results/solver_seed<k>` reruns the harness with the graph RNG fixed and only the solver RNGs (mean-field annealer, SA on the QUBO, QAOA sampling, random-bit control) reseeded; `scripts/seed_variance.py` pairs the runs entry by entry (45 bytecode + control graphs × k, plus the large controls' ratio-to-best) and writes `results/seed_variance.json`. Seeds 0, 1, 2; the paired CI is a 95 % bootstrap over per-entry differences (seed k − seed 0).

| quantity | paired entries | mean per seed | paired diff vs seed 0 | entries identical to seed 0 | by kind: mean ± across-seed s.d. of the mean |
|---|---|---|---|---|---|
| mean-field, ratio | 203 | 0.9636 / 0.9642 / 0.9632 | seed 1: +0.0005 [-0.0024, +0.0038], seed 2: -0.0005 [-0.0045, +0.0035] | 95 % / 93 % | bytecode: 0.976 ± 0.0010; chordal: 0.965 ± 0.0026; random: 0.912 ± 0.0013 |
| SA-QUBO, ratio after repair | 201 | 0.8589 / 0.8666 / 0.8608 | seed 1: +0.0077 [-0.0159, +0.0319], seed 2: +0.0019 [-0.0228, +0.0249] | 52 % / 59 % | bytecode: 0.945 ± 0.0047; chordal: 0.786 ± 0.0221; random: 0.579 ± 0.0224 |
| SA-QUBO, raw one-hot valid | 195 | 1.0000 / 1.0000 / 1.0000 | seed 1: +0.0000 [+0.0000, +0.0000], seed 2: +0.0000 [+0.0000, +0.0000] | 100 % / 100 % | bytecode: 1.000 ± 0.0000; chordal: 1.000 ± 0.0000; random: 1.000 ± 0.0000 |
| QAOA (+ random-bit control), ratio | 15 | 0.7418 / 0.6061 / 0.6034 | seed 1: -0.1356 [-0.3275, +0.0182], seed 2: -0.1384 [-0.3333, +0.0114] | 60 % / 67 % | bytecode: 0.825 ± 0.0076; chordal: 0.800 ± 0.2309; random: 0.600 ± 0.0000 |
| QAOA (+ control), P(valid) | 15 | 0.1409 / 0.1436 / 0.1466 | seed 1: +0.0027 [-0.0005, +0.0055], seed 2: +0.0057 [+0.0006, +0.0114] | 7 % / 7 % | bytecode: 0.181 ± 0.0017; chordal: 0.092 ± 0.0021; random: 0.149 ± 0.0063 |

The solver seed moves the mean-field and SA-QUBO mean ratios by at most 0.0077; the only paired CIs that exclude zero are QAOA P(valid) vs seed 2 (+0.0057). The ranking in §5.2 (Chaitin–Briggs ≈ mean-field > SA-QUBO) is unchanged under every seed; the CIs in §5.2 remain CIs over graphs. The exception is the 15-entry QAOA row: its mean swings by −0.14 across seeds (CI barely includes 0), for the reason given in §5.4 — the zero-optimum instances make the repaired ratio a coin flip — while P(valid) is stable to 0.006.

## 6. Discussion & limitations

1. **Chordality settles the colouring part.** All 45 real graphs are chordal (as SSA theory predicts, and as CPython's long live ranges make even more extreme), so χ = ω and a perfect-elimination order colours them optimally in linear time; the only decision is the spill set, a weighted vertex-deletion problem on which Chaitin–Briggs' cost/degree heuristic is already within 1–3 % of the exact branch and bound that itself runs in ≤ 0.5 ms.
2. **The QUBO is fine; the quantum(-inspired) samplers are the weak link.** Unlike experiment 02, the one-hot encoding with equality penalties has the right minimiser on every audited instance. SA on it is competitive at k = 2 (best method, 0.992) but degrades with k (0.887 at k = 4: more qubits per variable, more penalty structure) and is 100–600× slower than Chaitin–Briggs. The qudit-inspired mean-field search is the strongest quantum-inspired arm (97–99 %), essentially a continuous relaxation plus repair — a classical algorithm.
3. **QAOA at 18 qubits behaves as in experiments 02, 03 and 19**: without a warm start almost no sample is a valid allocation; with one it returns the seed. The random-bitstring control (§5.4) shows the other half of the picture: 2 000 random bitstrings through the same repair are level with QAOA on two of the three instances (0.82 / 1.00 vs 0.77–1.00), so any QAOA-vs-heuristic comparison that ends in a repair step is measuring the repair unless P(valid) is reported alongside. Real functions need n(k+1) = 27–100 qubits.
4. **DSATUR's poor showing is the spill rule, not DSATUR**: spilling the node that gets stuck (instead of the cheapest conflicting one) is what an unmodified colouring heuristic does when forced to spill; it is included as the naive baseline a "colouring-only" quantum solver would inherit.
5. **Limitations.** Python bytecode liveness (no SSA construction, no live-range splitting, no coalescing, no calling-convention constraints); spill weight is a proxy; the main tables use one solver seed (CIs over graphs), with paired reruns in §5.6 showing seed effects ≤ 0.008 on the mean ratios; QAOA on 3 instances only; the mean-field solver's β schedule was not tuned; the G(n, m) controls at k ≥ 3 are trivially colourable and mostly test whether a method spills needlessly.

## 7. Reproduce

```
cd experiments/26-register-allocation-coloring
uv sync
uv run pytest -q                 # liveness edges, chordal χ = ω, QUBO penalty/objective, repair, Chaitin-Briggs, exact vs audit
uv run python run.py --quick     # 10 functions, k ∈ {2, 3}, ~15 s
uv run python run.py             # 45 functions + controls, k ∈ {2, 3, 4}, QAOA, large controls; ~1 min
uv run python run.py --solver-seed 1 --out results/solver_seed1   # paired rerun, solver RNGs only (§5.6)
uv run python run.py --solver-seed 2 --out results/solver_seed2
uv run python scripts/seed_variance.py                            # → results/seed_variance.json
```

Outputs: `results/results.json`, `results/spill_ratio_vs_n.png`, `results/graph_statistics.png`, `results/qaoa_feasibility.png`, `results/time_vs_n_big.png`.

## References

- Chaitin et al. Register allocation via coloring. Computer Languages 6 (1981); Chaitin. Register allocation & spilling via graph coloring. SIGPLAN 1982.
- Briggs, Cooper, Torczon. Improvements to graph coloring register allocation. TOPLAS 16(3), 1994.
- Hack, Goos. Optimal register allocation for SSA-form programs in polynomial time. IPL 98(4), 2006.
- Bouchez, Darte, Rastello. On the complexity of register coalescing / spill everywhere. CGO 2007.
- Brélaz. New methods to color the vertices of a graph. CACM 22(4), 1979.
- Quantum / quantum-inspired colouring: arXiv:1912.03700, arXiv:2009.07314, arXiv:2406.00792, arXiv:2608.08694, arXiv:2605.03524 (qudit-inspired).
- Lucas. Ising formulations of many NP problems. Front. Phys. 2, 5 (2014). arXiv:1302.5843.
- Peterson, Anderson. A mean field theory learning algorithm for neural networks. Complex Systems 1 (1987).
