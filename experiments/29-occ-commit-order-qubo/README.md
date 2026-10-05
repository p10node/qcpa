# Optimistic-concurrency commit ordering as a QUBO: a linear-ordering proxy, an exact feedback-vertex-set encoding, and what FIFO, a greedy heuristic and strict 2PL already do on YCSB-style batches

**Abstract.** Under optimistic concurrency control (OCC) a batch of concurrent transactions validates in some commit order, and a transaction aborts if an earlier-committed one wrote something it read; the order is a free choice the database rarely makes. The catalog entry behind this experiment (docs/03 #9, flagged as "emerging" by arXiv:2601.12123) proposed an iterative QUBO for it. We formalise the choice — minimum aborts = minimum feedback vertex set of the write→read conflict digraph — build YCSB-style batches (Zipfian items, read-modify-write) at four contention levels and sizes 6–32, and compare FIFO, a writers-last heuristic, the classic greedy FVS heuristic, and exact enumeration (n ≤ 16) with two n²-qubit QUBO encodings solved by simulated annealing and (at 16 qubits) QAOA: the linear-ordering QUBO that counts violated edges — a proxy — and Lucas's FVS encoding, which is exact. A strict-2PL simulation with wait-die is the comparator that avoids validation aborts by waiting, and an iterative re-validation loop measures the work saved. FIFO aborts 43–85 % of hot batches against 20–60 % at the optimum; greedy FVS is within 0.2–0.6 aborts of optimal (optimal on 60–100 % of batches) in microseconds; the FVS QUBO reaches the optimum on 100 % of batches up to 144 qubits while the proxy encoding does so on 20–100 % (its edge count correlates with aborts at Spearman 0.50–0.95, minimum 0.31); iterating to full commitment costs FIFO 1.7–6.2 executions per transaction against 1.2–3.1 with the optimal order; 2PL dies 0.07–10 times per batch with 1–293 wait ticks. QAOA needs the greedy warm start to sample a valid order (P = 0.002–0.10 uniform, 0.41–0.91 warm). The QUBO route works because the FVS encoding is exact — and is unnecessary because a two-line greedy heuristic is almost as good.

## 1. Background & gap

OCC (Kung & Robinson 1981) runs transactions without locks and validates at commit; backward validation aborts T_j if any transaction that committed during T_j's execution wrote an item T_j read. Modern main-memory engines (Silo, TicToc, Cicada) validate in arrival or timestamp order and re-execute aborted transactions; batching validation and choosing the order is a known lever (Ding, Kot & Gehrke's "Improving optimistic concurrency control through transaction batching and operation reordering", VLDB 2018, reorder to reduce aborts with a greedy policy). Two-phase locking avoids validation aborts by blocking; wait-die (Rosenkrantz, Stearns & Lewis 1978) makes it deadlock-free. arXiv:2601.12123 lists commit-order optimisation among emerging quantum-annealing targets for databases and arXiv:2602.14699 discusses QUBO formulations of ordering problems; no one has written down what the objective is, what a permutation QUBO counts, or what the classical baselines achieve.

## 2. Problem formulation

**Batch.** n transactions T_i = (R_i, W_i) over K items; items Zipfian (θ) as in YCSB; each transaction touches 4–8 items and writes each touched item with probability 0.3 (0.6 in the write-heavy workload), so W_i ⊆ R_i. Workloads: hot (K = 50, θ = 0.99), warm (200, 0.99), cool (1 000, 0.6), write-heavy (200, 0.99, write probability 0.6).

**Objective.** Commit order π; process in order with committed write set C: T_j aborts iff R_j ∩ C ≠ ∅, else C ← C ∪ W_j. aborts(π) = number of aborted transactions. Aborted transactions never write, so they invalidate no one. Conflict digraph G: i → j iff W_i ∩ R_j ≠ ∅. A set S commits abort-free iff G[S] is acyclic (commit S in reverse topological order); hence min_π aborts(π) = |minimum feedback vertex set of G|, NP-hard, enumerated exactly here for n ≤ 16 (largest acyclic subset by decreasing size).

**QUBO encodings** (`qubo_model.py`, n² qubits x_{v,p} = "v at position p").
- linear-ordering (proxy): E = Σ_{i→j} Σ_{p<q} x_{i,p} x_{j,q} + A·(row and column one-hot penalties). Counts *edges* violated by the order, not transactions aborted, and ignores that an aborted writer invalidates no one.
- FVS (exact; Lucas 2014 §8.3): x_{v,p} = 1 iff v is kept and placed at p; E = −Σ x + A(Σ_p Σ_{u<v} x_{u,p} x_{v,p} + Σ_v Σ_{p<q} x_{v,p} x_{v,q}) + B Σ_{i→j} Σ_{p<q} x_{i,p} x_{j,q}, A = B = 2. Minimiser = a maximum acyclic set in a valid order; energy = −(n − aborts).

**Baselines.** FIFO (arrival order); writers-last (fewest writes first); greedy FVS (repeatedly delete the vertex with the largest in·out degree until acyclic, commit the rest in reverse topological order, deleted ones last); exact. Strict 2PL with wait-die: one item request per tick in random order, shared/exclusive locks held to commit, younger requesters die and restart after a 1–3 tick backoff with their original timestamp. Iterative OCC: aborted transactions form the next batch under the same policy until all commit; executions per transaction is the work.

## 3. Method

Per batch: exact aborts (n ≤ 16), the three policies, 2PL (dies, waits, makespan), rounds and executions for FIFO / greedy / exact; SA (dwave-neal, 100 reads) on both encodings for n ≤ 12 (36–144 qubits), decoded (greedy repair of non-permutations; kept sets pruned to acyclic); an exhaustive audit over all n! orders for n ≤ 8: Spearman between edge violations and aborts, and whether the proxy's argmin minimises aborts. QAOA (p ≤ 2, COBYLA ≤ 60, 2 000 shots, `aer`) on n = 4 batches (16 qubits), uniform or warm-started from the greedy FVS order. 5 seeds per (workload, n); 2 QAOA batches per workload.

## 4. Experimental setup

| item | value |
|---|---|
| batches | 4 workloads × n ∈ {6, 8, 12, 16} (exact) + {24, 32} (heuristics) × 5 seeds = 120 |
| QUBO | n ≤ 12: 36 / 64 / 144 qubits, SA 100 reads; n = 4: 16 qubits, QAOA p ≤ 2 |
| 2PL | wait-die, random access order, backoff 1–3 ticks, ≤ 20 000 ticks |
| seed / backend | 0 / aer |
| hardware | Apple Silicon laptop, Python 3.13; `--quick` ≈ 14 s, full run 121 s |

## 5. Results

Abort rate = aborts / n, mean over 5 batches; "+x" = excess aborts over the exact optimum; "opt" = fraction of batches where the policy is optimal.

### 5.1 Policies against the exact minimum

| workload | n | edges | exact | FIFO | writers-last | greedy FVS | 2PL dies / waits / ticks |
|---|---|---|---|---|---|---|---|
| hot | 6 | 9 | 0.200 | 0.433 (+1.4, opt 0.2) | 0.367 (+1.0) | 0.233 (+0.2, opt 0.8) | 0.8 / 9 / 21 |
| hot | 8 | 26 | 0.375 | 0.725 (+2.8, opt 0) | 0.500 (+1.0) | 0.375 (+0.0, opt 1.0) | 1.7 / 19 / 32 |
| hot | 12 | 66 | 0.500 (0.05 s) | 0.767 (+3.2) | 0.633 (+1.6) | 0.517 (+0.2, opt 0.8) | 2.9 / 49 / 48 |
| hot | 16 | 105 | 0.450 (0.8 s) | 0.750 (+4.8) | 0.675 (+3.6) | 0.475 (+0.4, opt 0.6) | 4.2 / 44 / 62 |
| hot | 32 | 491 | — | 0.850 | 0.775 | 0.644 | 10.0 / 293 / 149 |
| warm | 16 | 63 | 0.263 | 0.600 (+5.4) | 0.500 (+3.8) | 0.287 (+0.4, opt 0.6) | 1.8 / 26 / 37 |
| cool | 16 | 9 | 0.062 | 0.200 (+2.2) | 0.138 (+1.2) | 0.062 (+0.0, opt 1.0) | 0.3 / 4 / 18 |
| write-heavy | 16 | 130 | 0.588 (1.7 s) | 0.800 (+3.4) | 0.688 (+1.6) | 0.613 (+0.4, opt 0.6) | 4.1 / 53 / 62 |

FIFO aborts 2–5 transactions per batch more than necessary at n = 16; greedy FVS is within 0.4 of optimal in 5–60 µs. 2PL never aborts for validation but dies (deadlock prevention) 0.3–10 times per batch and spends 4–293 ticks waiting; its makespan (18–149 ticks for 16–32 transactions of 4–8 items) is the price of blocking.

### 5.2 Iterative re-validation (rounds until every transaction commits / executions per transaction)

| workload, n | FIFO | greedy FVS | exact |
|---|---|---|---|
| hot, 8 | 4.0 / 2.38 | 3.2 / 1.60 | 3.2 / 1.60 |
| hot, 16 | 5.8 / 2.81 | 5.4 / 2.09 | 5.2 / 1.94 |
| hot, 32 | 14.0 / 6.16 | 14.0 / 4.31 | — |
| warm, 16 | 5.2 / 2.54 | 4.4 / 1.65 | 4.2 / 1.60 |
| write-heavy, 16 | 8.8 / 4.04 | 8.4 / 3.21 | 8.2 / 3.11 |

Ordering saves 25–35 % of the re-executions at n = 16 and 30 % at n = 32 relative to FIFO; greedy captures almost all of it.

### 5.3 QUBO encodings (SA, 100 reads)

| n (qubits) | linear-ordering proxy: abort rate, optimal batches | FVS exact: abort rate, optimal batches | audit (all n! orders): Spearman(edge violations, aborts) mean (min), proxy argmin optimal |
|---|---|---|---|
| hot 6 (36) | 0.200, 5/5 | 0.200, 5/5 | 0.73 (0.63), 5/5 |
| hot 8 (64) | 0.450, 3/5 | 0.375, 5/5 | 0.57 (0.31), 5/5 |
| hot 12 (144) | 0.583, 2/5 | 0.500, 5/5 | — |
| warm 12 (144) | 0.400, 1/5 | 0.333, 5/5 | — |
| write-heavy 8 (64) | 0.500, 4/5 | 0.450, 5/5 | 0.50 (0.47), 5/5 |
| write-heavy 12 (144) | 0.633, 4/5 | 0.600, 5/5 | — |
| cool 6–12 | optimal | optimal | 0.95–1.00 |

The FVS encoding's SA minimiser was a valid assignment with energy −(n − OPT) on every batch: the encoding is exact and 144 qubits are still easy for SA. The proxy's edge count is only moderately correlated with aborts (down to ρ = 0.31), and although its exhaustive argmin happens to be optimal on every audited batch of n ≤ 8, SA on it returns orders with 0.2–1.8 excess aborts at n = 8–12 — the landscape it optimises has the wrong minima away from the global one.

### 5.4 QAOA, n = 4 (16 qubits, 6 batches with ≥ 1 conflict)

| encoding | p = 1 |+⟩: P(valid), P(optimal) | p = 1 warm | p = 2 |+⟩ | p = 2 warm |
|---|---|---|---|---|
| linear-ordering | 0.002, 0.001 (optimal 4/6) | 0.41, 0.41 (6/6) | 0.03, 0.02 (6/6) | 0.65, 0.65 (5/6) |
| FVS | 0.10, 0.07 (6/6) | 0.77, 0.70 (6/6) | 0.78, 0.42 (6/6) | 0.91, 0.84 (6/6) |

The FVS encoding is friendlier to QAOA (its "at most one" constraints leave the all-zero state feasible), but valid samples from |+⟩ are rare in both; the warm start is the greedy order and the returned order is the warm start.

Figures: `results/abort_rate_vs_n.png`, `results/iterative_rounds.png`, `results/proxy_correlation.png`.

## 6. Discussion & limitations

1. **The objective is a feedback vertex set, and the greedy FVS heuristic is the answer at batch scale.** It is within 0.4 aborts of optimal, exact on 60–100 % of batches, and costs microseconds; exact enumeration costs ≤ 2 s at n = 16. An engine that reorders validation (as VLDB 2018 batching does) has no room for a sampler here.
2. **Encoding decides correctness, as in experiments 03 and 04.** The natural permutation QUBO counts violated edges, which is not the number of aborts and ignores that aborted writers are harmless; the FVS encoding at the same n² qubits is exact. Both cost n² qubits, i.e. 1 024 at n = 32 — above the size where SA still finds the exact optimum here (144).
3. **2PL is a different trade, not a worse one.** With wait-die it never aborts at validation but dies to prevent deadlock and blocks; comparing abort counts across OCC and 2PL is only meaningful with a throughput model (ticks here), which favours OCC-with-reordering on read-mostly batches and blocking on write-heavy ones.
4. **Limitations.** Synthetic YCSB-style batches (no real transaction traces), batch validation only (no interleaving of execution and validation), uniform transaction cost, one 2PL access-order model, five seeds. The iterative loop re-executes with the same read/write sets; in a real engine re-execution changes them.

## 7. Reproduce

```
cd experiments/29-occ-commit-order-qubo
uv sync
uv run pytest -q             # 5 tests, < 1 s
uv run python run.py --quick    # ≈ 14 s
uv run python run.py            # ≈ 2 min
```

## References

- Kung, H. T., Robinson, J. T. "On optimistic methods for concurrency control", ACM TODS 6(2), 1981.
- Ding, B., Kot, L., Gehrke, J. "Improving optimistic concurrency control through transaction batching and operation reordering", PVLDB 12(2), 2018.
- Rosenkrantz, D. J., Stearns, R. E., Lewis, P. M. "System level concurrency control for distributed database systems", ACM TODS 3(2), 1978 (wait-die).
- Cooper, B. F. et al. "Benchmarking cloud serving systems with YCSB", SoCC 2010 (Zipfian workloads).
- Lucas, A. "Ising formulations of many NP problems", Front. Phys. 2 (2014) §8.3 (feedback vertex set).
- arXiv:2601.12123; arXiv:2602.14699.
- Experiments 03, 04, 28 of this repository (proxy objectives of permutation QUBOs; warm-started QAOA).
