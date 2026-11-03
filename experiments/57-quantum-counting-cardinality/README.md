# Quantum counting for cardinality and selectivity estimation: Grover-operator phase estimation against HyperLogLog and sampling at equal query budgets

**Abstract.** We estimate the number M of rows that satisfy a predicate in tables of N = 4 096 and 16 384 rows with three quantum estimators — Brassard–Høyer–Tapp counting (phase estimation on the Grover operator), MLAE and IQAE — whose circuits are built gate by gate in qcore IR and match the exact theory on Aer to 10⁻¹⁴ up to 22 qubits, and we compare them at exactly counted, equal predicate-evaluation budgets with sampling with and without replacement, an exact scan, a white-box index count and a from-scratch HyperLogLog. The query scaling is reproduced: pooled median-error slopes −0.97 to −1.14 for the quantum arms against −0.50 for sampling with replacement (bootstrap CIs disjoint), and at N = 16 384 MLAE reaches 10 % median error with 1.6–12.5× fewer queries than sampling without replacement for 6 × 10⁻⁵ ≤ M/N ≤ 1/4, beating it at every one of its budgets from 96–1 184 queries up to N. The advantage is narrower than the slopes suggest: the textbook single-readout QPE estimator's RMS error decays only as Q^−0.46…−0.52 (exact Fejér-kernel tails; 2–29× worse than sampling at equal Q = 16 383) until a median of five readouts restores Q^−1, MLAE's RMS slope is −0.61 to −0.68 because of likelihood mode hops, and from Q = N on the exact scan is error-free. Each query is a controlled-Grover circuit (474 CX-equivalent gates for the hash predicate at N = 16 384), so one 10 % estimate at M/N < ½ costs 2.8 × 10⁴–2.5 × 10⁶ CX gates and beats a 1.07 ms numpy scan of the whole table only at gate times below 0.4–38 ns, while an oracle for arbitrary table data costs M·(2n − 5) Toffolis — 1.9 × 10⁵ per query at M = N/2. Main finding: the quadratic query advantage is real at laptop scale but confined to black-box predicates, budgets 10² < Q < N and median-type error; in gates, data loading and memory the scan, an index (exact in ≤ 15 evaluations) and HyperLogLog (3 % error in 6 kbit, one pass) win.

## 1. Background & gap

**Quantum counting.** Brassard, Høyer & Tapp (arXiv:quant-ph/9805082) and Brassard, Høyer, Mosca & Tapp (arXiv:quant-ph/0005055, Thm 12) estimate the number M of marked items among N by phase estimation on the Grover operator: with t counting qubits (2^t − 1 controlled-Grover queries) the estimate satisfies |M̂ − M| ≤ 2π√(M(N − M))/2^t + π²N/4^t with probability ≥ 8/π². A relative error ε therefore costs Θ(√(N/M)/ε) queries, against Θ((N/M)/ε²) predicate evaluations for uniform sampling; Nayak & Wu (STOC 1999) showed the quantum query bound is optimal. Aaronson & Rall (arXiv:1908.10846) gave a QFT-free approximate-counting algorithm with the same complexity; the amplitude-estimation variants without phase estimation — MLAE (Suzuki et al., arXiv:1904.10246) and IQAE (Grinko, Gacon, Zoufal & Woerner, arXiv:1912.05559) — apply directly, because counting is amplitude estimation with a = M/N and A = H^⊗n.

**The classical problem it would replace.** In a database M/N is the *selectivity* of a predicate and M the *cardinality* of its result; query optimisers estimate both constantly. The standard tools are sampling (Lipton, Naughton & Schneider, SIGMOD 1990, adaptive sampling for selectivity), histograms and indexes on structured predicates, learned estimators (e.g. Kipf et al., CIDR 2019), and, for COUNT(DISTINCT) over a stream, probabilistic sketches — Flajolet–Martin (JCSS 1985), HyperLogLog (Flajolet, Fusy, Gandouet & Meunier, AofA 2007; relative standard error 1.04/√m with m registers) and its engineering successor HLL++ (Heule, Nunkesser & Hall, EDBT 2013). Ertl (2017) derived an estimator that removes HLL's small- and large-range bias analytically.

**Gap.** Query-complexity statements about quantum counting are asymptotic and stated in oracle calls. We did not find a single place that puts the textbook QPE estimator, the two ancilla-free estimators, sampling with and without replacement, an exact scan, a white-box index count and HyperLogLog side by side *at equal, exactly counted predicate-evaluation budgets*, with fitted error slopes and bootstrap CIs, the measured budget window in which the quantum arm wins, the circuit each quantum query actually is, and the data-loading cost of an oracle for arbitrary table contents. That is what this experiment does, at N = 4 096 and 16 384 rows.

## 2. Problem formulation

**Table and predicate.** Rows x ∈ {0, …, N − 1}, N = 2^n; a predicate f: {0,…,N−1} → {0,1} marks S = f⁻¹(1), |S| = M (planted, so the exact answer is known; a full scan re-checks it). Estimate M (equivalently the selectivity M/N) with relative error |M̂ − M|/M, using Q evaluations of f — classical calls f(x) or quantum calls to the phase oracle O|x⟩ = (−1)^{f(x)}|x⟩. Three predicate families (`src/quantum_counting/oracles.py`):

| family   | predicate                                                     | marked rows                                                | phase oracle                                                           |
|----------|---------------------------------------------------------------|------------------------------------------------------------|------------------------------------------------------------------------|
| `range`  | x < c                                                         | {0, …, c − 1}, M = c                                       | integer comparator: popcount(c) disjoint prefix patterns, one MCZ each |
| `hash`   | F(x) < c, F a keyed 3-round Feistel permutation of the n bits | c rows scattered pseudo-randomly, M = c (F is a bijection) | F in place (Toffoli + CNOT, no ancilla), comparator, F⁻¹               |
| `lookup` | x ∈ S for an arbitrary planted S                              | any M-subset, given as data                                | one n-qubit MCZ per marked row: Θ(M·n) Toffolis                        |

**Grover operator.** G = D·O, D = 2|s⟩⟨s| − I, |s⟩ = H^⊗n|0⟩. With sin²θ = M/N, G acts on span{|bad⟩, |good⟩} as a rotation by 2θ, so P(good after G^k|s⟩) = sin²((2k + 1)θ) and G has eigenvalues e^{±2iθ} there (±1 on the complement).

**QPE counting.** t counting qubits, controlled-G^{2^j} from bit j, inverse QFT. Since |s⟩ = (e^{iθ}|ψ₊⟩ + e^{−iθ}|ψ₋⟩)/√2, the readout k has the exact distribution

P(k) = ½[F_t(2^t ω₊ − k) + F_t(2^t ω₋ − k)],  ω₊ = θ/π, ω₋ = 1 − θ/π,  F_t(d) = sin²(πd) / (4^t sin²(πd/2^t)),

and M̂ = N sin²(πk/2^t). The estimate is exact iff 2^tθ/π is an integer — at M = 0 and M/N = ½ (θ = π/4) for t ≥ 2; elsewhere it carries the Fejér-kernel discretisation error, whose 1/d² tails are the subject of §5.2.

**Budgets.** QPE with t qubits: Q = 2^t − 1 (controlled-G counted as one query); median of r readouts: r(2^t − 1). MLAE / IQAE: a shot at Grover power k costs k + 1 (k oracle calls plus one predicate evaluation to classify the measured row — there is no flag qubit with a phase oracle). Sampling: Q rows, one evaluation each. Exact scan: Q = N. HyperLogLog: one pass, Q = N, memory 6m bits.

## 3. Method

**Circuits (qcore IR).** Index qubit 0 is the most significant bit of the row id, so the big-endian statevector index of |x⟩ is x. Multi-controlled Z gates are H·MCX·H with a Toffoli V-chain over clean ancillas (copied from experiment 05; qcore's IR stops at 3-qubit gates). The diffusion is H^⊗n X^⊗n MCZ X^⊗n H^⊗n = −D; the sign is a global phase for uncontrolled use, and under control it is removed by a Z on the control qubit, so the counting circuit applies exactly controlled-G. Only the central MCZ of each oracle pattern and of the diffusion carries the control (the basis-change layers cancel when the control is |0⟩). The inverse QFT is the textbook one (Nielsen & Chuang §5.1) on an MSB-first register. Qubits: uncontrolled Grover circuits use n + (n − 3); the counting circuit uses t + n + (n − 2) — 22 at n = t = 8.

**What is simulated and what is closed-form (contract rule 3).** Every circuit family is executed on the qcore `aer` backend and checked against theory (§5.0): the oracles flip exactly the planted rows, P(good) after G^k equals sin²((2k + 1)θ), the restricted Grover matrix has eigenphases ±2θ, and the full counting circuit's readout distribution equals the Fejér-kernel formula of §2 to 10⁻¹⁴ (up to 22 qubits, 46 k gates). A 4 000-shot `backend.run` of a counting circuit matches it within multinomial noise. The scaling study then needs t up to 16 and Grover powers up to k = 2 048 at N = 16 384 — circuits of 10⁵–10⁷ gates on 25–42 qubits that would only re-confirm an identity — so it draws readouts from the *exact* closed forms: k ~ P(k) for QPE, hits ~ Binomial(shots, sin²((2k + 1)θ)) for MLAE and IQAE. This is the documented use of the two-dimensional invariant subspace; no estimator ever sees θ.

**Quantum estimators.**

- *QPE counting, one readout* (`qpe1`): t = 1 … n + 2, Q = 2^t − 1, M̂ = N sin²(πk/2^t).
- *QPE counting, median of 5* (`qpe5`): five independent readouts at the same t, median M̂, Q = 5(2^t − 1). The median-of-repetitions boost is the one Brassard et al. use to raise the 8/π² success probability.
- *MLAE* (`mlae`): Suzuki et al.'s schedule k ∈ {0, 1, 2, 4, …, 2^J}, 32 shots per power, J = 0 … 10 (N = 4 096) or 11 (N = 16 384); joint maximum likelihood over θ. The likelihood has period π/(2k + 1), so instead of a 10⁵-point grid the maximiser is tracked by a beam search (3 candidates, window ± max(8 Fisher σ, one period) per added power); a test checks it reaches the likelihood of a 10⁵-point global grid.
- *IQAE* (`iqae`): Grinko et al.'s algorithm with exp09's documented deviations (Clopper–Pearson rounds, greedy largest admissible k, 64 shots/round, k ≤ 2^15), stopped on a *relative* half-width ε = r·M/N, r ∈ {0.5, 0.2, 0.1, 0.05, 0.02, 0.01} — experiment 09 showed the absolute-ε rule is the small-amplitude trap.

**Classical referees.**

- *Sampling with replacement* (`samp_wr`): M̂ = N·Binomial(Q, M/N)/Q.
- *Sampling without replacement* (`samp_wor`), the strongest sampler: M̂ = N·Hypergeometric(N, M, Q)/Q, exact at Q = N. Evaluated at *exactly* every quantum budget; for IQAE, whose budget varies per run, each run gets a paired classical run at its own Q.
- *Exact scan*: Q = N, error 0 (re-run on the hash table every instance).
- *White-box count*: when the predicate's structure is known the count is free — binary search on the `range` table is exact in ⌈log₂(N + 1)⌉ evaluations, and for `hash`, F being a bijection gives M = c with zero evaluations.
- *HyperLogLog* (`src/quantum_counting/hll.py`, from scratch): 64-bit splitmix hash, m = 2^p registers (p = 4 … 12, m = 16 … 4 096, 6 bits each), three estimators on the same registers: raw (α_m m²/Σ2^{−M_j}), FFGM's small-range linear-counting correction (E ≤ 5m/2), and Ertl's improved estimator. With a 64-bit hash the 32-bit large-range correction is unnecessary (HLL++); HLL++'s empirical bias tables are not reproduced. Evaluated on a 2 × 10⁵-element stream with 10⁵ distinct keys (duplicate-insensitivity), on a cardinality grid 1 … 10⁵, and on the marked-row stream of each N = 16 384 table.

**Controls (structure removed, same post-processing, seeded per instance).** Uniformly random QPE readouts k ~ U{0, …, 2^t − 1} through the same M̂ map (single and median of 5); M̂ ~ U[0, N] through the same error metric; MLAE fed fair-coin hits at every power.

**Metrics and statistics.** Relative error |M̂ − M|/M; per budget point the median and the RMS over R repetitions (R = 400 QPE / sampling / IQAE, 200 MLAE) with 1 000-resample percentile-bootstrap CIs. Log–log slopes are fitted where the median error is in (0, 0.25) (and Q ≤ N/4 for sampling without replacement, before the finite-population correction bends it), per instance and pooled over all M < N/2 after dividing by the common prefactor √((N − M)/M); slope CIs come from 300 bootstrap replicates of every point. A *win* at a budget needs disjoint 95 % CIs on the two medians and the winner's median < 0.5 (two estimators that both still return ≈ 0 tie). Q_ε is the smallest evaluated budget from which the median stays ≤ ε at every larger evaluated budget. Every random stream is seeded from (`--seed`, arm, n, M, budget) via `numpy.random.SeedSequence`.

**Costs.** Every oracle, G and controlled-G is built and counted (`ir_ops.gate_report`): Toffolis, native 2-qubit gates, CX-equivalent (6 CX per Toffoli), T-count (7 per Toffoli), depth. Counting circuits beyond t = 8 are costed as (2^t − 1)·cost(controlled-G) + cost(QFT⁻¹) + 2 Hadamard layers; that formula is checked against an explicit build at n = 12, t = 8. The classical predicate is timed as a vectorised numpy full-table evaluation.

## 4. Experimental setup

| item                  | value                                                                                                                                                |
|-----------------------|------------------------------------------------------------------------------------------------------------------------------------------------------|
| backend               | qcore `aer` (Qiskit Aer), noiseless statevector; `backend.run` for the shot check                                                                    |
| seed                  | 0 (`--seed`); every stream from `SeedSequence([seed, crc32(arm), n, M, budget])`                                                                     |
| tables                | N = 4 096 (n = 12), M ∈ {1, 4, 16, 64, 256, 1 024, 2 048}; N = 16 384 (n = 14), M ∈ {1, 4, 16, 64, 256, 1 024, 4 096, 8 192}                         |
| circuit checks        | oracles n = 8 (15 instances); Grover powers n = 10, k ≤ 4; eigenphases n = 4–5; QPE n = t = 6, 7, 8 (16–22 qubits); 4 000 shots at n = t = 6         |
| QPE                   | t = 1 … n + 2 (Q ≤ 65 535), 1 readout and median of 5, 400 repetitions per point                                                                     |
| MLAE                  | 32 shots per power, k ≤ 1 024 (N = 4 096) / 2 048 (N = 16 384), 200 repetitions                                                                      |
| IQAE                  | relative ε ∈ {0.5 … 0.01}, 64 shots/round, α = 0.05, 400 repetitions                                                                                 |
| sampling              | with / without replacement at every quantum budget (400 repetitions) and on an 80-point log grid Q ∈ [1, 4N]                                         |
| QPE bias / tails      | exact distributions, N = 4 096, t ∈ {6, 8, 10, 12} (bias) and t = 4 … 14 over three bands of 32 consecutive M (tails)                                |
| HyperLogLog           | m = 16 … 4 096; 200 streams of 10⁵ distinct keys (2 × 10⁵ items); 200 salts per cardinality on D = 1 … 10⁵; 200 salts per table stream               |
| statistics            | 1 000-resample bootstrap CIs per point, 300 for slopes                                                                                               |
| hardware              | Apple Silicon laptop, Python 3.13.5, qcore 0.1.0, under heavy CPU contention from sibling runs (load average ≈ 100)                                  |
| wall-clock, full run  | **226 s** (`results/results.json`; 117 s of it is the 22-qubit QPE statevector); an earlier run of the same configuration took 371 s under more load |
| wall-clock, `--quick` | **6.0 s** (N = 256, smaller grids; clean shell)                                                                                                      |

Only the timing-dependent numbers (simulation seconds, wall-clock, ns per row, break-even gate times) change between reruns; everything else is bit-identical for a given seed.

## 5. Results

All numbers below are copied from `results/results.json` (`metrics`, per-point curves under `curves`); `results/run.log` is the console log of the same run.

### 5.0 The circuits do what the theory says

| check                                       | size                                    | result                                                                     |
|---------------------------------------------|-----------------------------------------|----------------------------------------------------------------------------|
| phase oracles flip exactly the planted rows | range / hash / lookup, n = 8, 15 tables | 0 mismatched rows, ancillas returned to 0                                  |
| P(good) after G^k = sin²((2k + 1)θ)         | n = 10 (17 qubits), k ≤ 4, 3 families   | max deviation 1.3 × 10⁻¹⁵                                                  |
| eigenphases of the restricted G are ±2θ     | n = 4, 5                                | max error 1.2 × 10⁻¹⁵                                                      |
| QPE readout = Fejér closed form             | see table below                         | total-variation distance ≤ 3.0 × 10⁻¹⁴                                     |
| 4 000 shots of `backend.run` (fresh seed)   | n = t = 6, hash, M = 13                 | TV 0.029 vs multinomial-noise reference 0.027 (95 % 0.035); median M̂ 14.2 |

| n | t | oracle | M  | qubits | gates  | gates on ≥ 2 qubits | controlled-G queries | TV(circuit, closed form) | sim s |
|---|---|--------|----|--------|--------|---------------------|----------------------|--------------------------|-------|
| 6 | 6 | range  | 13 | 16     | 5 013  | 1 656               | 63                   | 8.9e-15                  | 0.5   |
| 6 | 6 | hash   | 13 | 16     | 7 785  | 3 924               | 63                   | 8.7e-15                  | 1.5   |
| 6 | 6 | lookup | 13 | 16     | 13 581 | 7 956               | 63                   | 3.0e-14                  | 1.6   |
| 7 | 7 | hash   | 9  | 19     | 16 555 | 8 533               | 127                  | 8.9e-15                  | 11.9  |
| 8 | 8 | hash   | 11 | 22     | 45 701 | 23 492              | 255                  | 1.2e-14                  | 116.6 |

The 22-qubit row is the deepest counting circuit that was simulated; everything in §5.1–5.4 uses the closed forms these rows validate.

### 5.1 Error versus queries: the 1/Q vs 1/√Q separation

![error vs queries](results/error_vs_queries.png)

Median relative error at N = 4 096 for four selectivities; dash-dot line: Q = N, where the exact scan (and sampling without replacement) becomes error-free. Grey: the structure-removing controls.

Pooled log–log slopes (all M < N/2, errors divided by √((N − M)/M), fit window: median in (0, 0.25); 95 % bootstrap CIs):

| N      | arm                       | median slope | 95 % CI          | R²    | points | RMS slope | 95 % CI          |
|--------|---------------------------|--------------|------------------|-------|--------|-----------|------------------|
| 4 096  | QPE, 1 readout            | −1.056       | [−1.059, −1.056] | 0.812 | 46     | −0.915    | [−1.021, −0.861] |
| 4 096  | QPE, median of 5          | −1.058       | [−1.059, −1.058] | 0.815 | 46     | −1.064    | [−1.070, −1.056] |
| 4 096  | MLAE                      | −0.972       | [−0.991, −0.961] | 0.987 | 56     | −0.681    | [−0.727, −0.662] |
| 4 096  | IQAE                      | −1.069       | [−1.084, −1.055] | 0.997 | 36     | −0.788    | [−0.966, −0.762] |
| 4 096  | sampling with replacement | −0.495       | [−0.510, −0.488] | 0.980 | 114    | −0.501    | [−0.504, −0.497] |
| 4 096  | sampling w/o replacement  | −0.572       | [−0.582, −0.508] | 0.938 | 31     | −0.533    | [−0.546, −0.518] |
| 16 384 | QPE, 1 readout            | −1.138       | [−1.142, −1.136] | 0.813 | 64     | −1.204    | [−1.257, −1.139] |
| 16 384 | QPE, median of 5          | −1.140       | [−1.141, −1.140] | 0.817 | 64     | −1.145    | [−1.149, −1.141] |
| 16 384 | MLAE                      | −0.980       | [−0.992, −0.969] | 0.993 | 69     | −0.608    | [−0.653, −0.597] |
| 16 384 | IQAE                      | −1.054       | [−1.067, −1.044] | 0.997 | 42     | −0.857    | [−0.962, −0.842] |
| 16 384 | sampling with replacement | −0.502       | [−0.508, −0.495] | 0.994 | 147    | −0.498    | [−0.500, −0.495] |
| 16 384 | sampling w/o replacement  | −0.539       | [−0.551, −0.504] | 0.960 | 52     | −0.529    | [−0.537, −0.522] |

- Median error: every quantum arm is at −1 (−0.97 … −1.14), every sampler at −½ (−0.50; −0.54 to −0.57 without replacement, where the finite-population factor √(1 − Q/N) steepens the curve). The CIs never overlap across the two groups.
- The QPE median slopes are steeper than −1 and their CIs are artificially narrow: the median readout is a deterministic function of the grid point nearest 2^tθ/π, so resampling repetitions barely moves it, and individual instances are lucky or unlucky with that lattice (per-instance median slopes −0.46 to −2.01, `metrics.slopes_per_instance`). MLAE (−0.94 to −1.02 per instance) and IQAE (−0.98 to −1.18) are the clean measurements.
- RMS error tells a different story for three of the four quantum arms; §5.2 explains it with exact numbers.

### 5.2 Heavy tails: the textbook estimator is Heisenberg-limited only in the median

![median vs rms](results/median_vs_rms.png)

Left and centre: sampled median and RMS at N = 4 096, M = 16. Right: *exact* RMS (no sampling) from the closed-form readout distribution, averaged over 32 consecutive M to average out the lattice luck.

| band of M (N = 4 096) | RMS slope, 1 readout | RMS slope, median of 5 | median slope, 1 readout | RMS at t = 14, 1 readout (Q = 16 383) | sampling RMS at the same Q | RMS at t = 14, median of 5 (Q = 81 915) | sampling RMS at that Q |
|-----------------------|----------------------|------------------------|-------------------------|---------------------------------------|----------------------------|-----------------------------------------|------------------------|
| 1 … 32                | −0.459               | −1.107                 | −0.996                  | 4.506                                 | 0.155                      | 0.004                                   | 0.069                  |
| 16 … 47               | −0.521               | −1.047                 | −1.024                  | 0.584                                 | 0.092                      | 0.002                                   | 0.041                  |
| 256 … 287             | −0.508               | −1.007                 | −1.013                  | 0.059                                 | 0.029                      | 4.93e-04                                | 0.013                  |

(Slopes fitted for t ≥ 8; "sampling" is the exact RMS √((N − M)/(MQ)) of sampling with replacement.) The single-readout QPE estimate has Fejér-kernel tails P(|k − 2^tω| ≥ d) ∝ 1/d, so its mean squared error is dominated by rare far-off readouts and its RMS falls only as Q^−½ — with a prefactor ∝ N/M rather than √(N/M), which makes it 2–29× *worse* than plain sampling at equal Q in the table above. Taking the median of five readouts cuts the tail probability to ∝ 1/d³ and restores the RMS slope to −1.0…−1.1 at five times the queries; from Q ≈ 315–1 275 on (band-dependent) the median-of-5 RMS is below sampling's. MLAE has the analogous problem through the likelihood: with 32 shots per power its maximum-likelihood estimate occasionally locks onto the neighbouring period of a mid-schedule power, so its RMS slope is −0.61 to −0.68 although its median slope is −0.97 to −0.98; the beam-search maximiser reaches the global-grid likelihood in the tests, so the outliers belong to the MLE, not to the search. IQAE's intervals stay honest — CI coverage 0.975–1.00 at a nominal 0.95 (`metrics.iqae_coverage`) — but its rare misses give an RMS slope of −0.79 to −0.86. The *sampled* single-readout RMS slopes of §5.1 (−0.92, −1.20) are not evidence against the exact −0.46…−0.52: with 400 repetitions per point the far-tail readouts that carry the mean squared error are often not drawn at all, and whether they exist at a given t depends on the lattice offset of that one M — which is why the band-averaged closed form is the measurement.

### 5.3 Equal-budget crossover

![crossover](results/crossover.png)

Queries needed to reach a 10 % median relative error (smallest evaluated budget from which the median stays ≤ 0.1; "> max" = not reached in the evaluated range), against the theory scales √(N/M)/ε and 0.45(N − M)/(Mε²)/(1 + …/N) for sampling without replacement:

| N      | M     | M/N      | QPE 1 readout | QPE median of 5 | MLAE  | IQAE  | sampling w/o repl. | sampling with repl. | √(N/M)/ε | theory w/o repl. | MLAE gain over w/o repl. |
|--------|-------|----------|---------------|-----------------|-------|-------|--------------------|---------------------|----------|------------------|--------------------------|
| 4 096  | 1     | 2.44e-04 | 1 023         | 5 115           | 4 320 | 5 243 | 3 752              | > max               | 640      | 4 008            | 0.87×                    |
| 4 096  | 4     | 9.77e-04 | 511           | 2 555           | 2 240 | 1 734 | 3 752              | > max               | 320      | 3 765            | 1.7×                     |
| 4 096  | 16    | 3.91e-03 | 255           | 1 275           | 640   | 1 461 | 3 318              | 11 334              | 160      | 3 027            | 5.2×                     |
| 4 096  | 64    | 1.56e-02 | 127           | 635             | 352   | 475   | 2 030              | 3 318               | 80       | 1 686            | 5.8×                     |
| 4 096  | 256   | 6.25e-02 | 63            | 315             | 192   | 327   | 672                | 672                 | 40       | 585              | 3.5×                     |
| 4 096  | 1 024 | 0.25     | 63            | 315             | 96    | 128   | 136                | 136                 | 20       | 132              | 1.4×                     |
| 4 096  | 2 048 | 0.5      | 3             | 15              | 96    | 64    | 65                 | 51                  | 14       | 45               | 0.68×                    |
| 16 384 | 1     | 6.10e-05 | 2 047         | 10 235          | 4 320 | 6 871 | 16 099             | > max               | 1 280    | 16 032           | 3.7×                     |
| 16 384 | 4     | 2.44e-04 | 1 023         | 5 115           | 4 320 | 5 464 | 16 099             | > max               | 640      | 15 059           | 3.7×                     |
| 16 384 | 16    | 9.77e-04 | 511           | 2 555           | 1 184 | 1 767 | 12 158             | 37 377              | 320      | 12 118           | 10.3×                    |
| 16 384 | 64    | 3.91e-03 | 255           | 1 275           | 640   | 1 403 | 7 979              | 12 158              | 160      | 6 792            | 12.5×                    |
| 16 384 | 256   | 1.56e-02 | 127           | 635             | 352   | 473   | 2 595              | 3 437               | 80       | 2 439            | 7.4×                     |
| 16 384 | 1 024 | 6.25e-02 | 63            | 315             | 192   | 301   | 844                | 844                 | 40       | 655              | 4.4×                     |
| 16 384 | 4 096 | 0.25     | 63            | 315             | 96    | 426   | 157                | 157                 | 20       | 135              | 1.6×                     |
| 16 384 | 8 192 | 0.5      | 3             | 15              | 96    | 64    | 44                 | 44                  | 14       | 45               | 0.46×                    |

At ε = 0.01 the picture shifts towards the scan: sampling without replacement needs 2 595–4 242 (N = 4 096) and 3 955–18 525 (N = 16 384) evaluations — essentially a full scan for M/N ≤ 1/64 — while MLAE needs 8 448–65 888 for M ≤ 16 (more than N in every case, so the scan wins) and 640–4 320 for M ≥ 256 (e.g. 2 240 vs 13 990 at N = 16 384, M = 1 024).

**Win windows** (median error, disjoint 95 % CIs, winner's median < 0.5; full lists in `metrics.crossover.*.arms.*.win_Q`):

- MLAE beats sampling without replacement at *every* one of its budgets from Q_lo to the last budget below N — Q_lo = 96–640 (N = 4 096) and 96–1 184 (N = 16 384), smaller for larger M/N — and never loses below N (`n_lose_below_N` = 0 in all 15 tables).
- QPE median of 5 wins from 315–2 555 queries (15 at M/N = ½) up to 2 555 / 10 235, but loses at 1–4 budgets below N for M/N ≥ 1/16, where sampling's √(N/M) prefactor is small.
- IQAE wins on 1–6 of its 6 budgets and loses once below N (N = 16 384, M = 4 096); for M = 1 at N = 4 096 it never wins (its 10 % budget, 5 243, already exceeds N).
- Every quantum arm loses at every budget ≥ N: the scan is exact.
- Q_lo scales as the theory says: for M/N ≤ 1/256 MLAE's first winning budget is 9–12 √(N/M) (1 184 at N = 16 384, M = 1), while sampling needs Q ≈ N/M before it returns anything but 0; the window [Q_lo, N] exists because N/M ≫ √(N/M), and it widens with N.

### 5.4 Controls and the white-box referee

| table                 | random M̂ ~ U[0, N]: median rel. error | random QPE phase, median of 5: best median over t | MLAE on coin flips: best median | QPE median of 5: best median |
|-----------------------|----------------------------------------|---------------------------------------------------|---------------------------------|------------------------------|
| N = 4 096, M = 1      | 2 045.9                                | 1.000                                             | 2 046.5                         | 0.013                        |
| N = 4 096, M = 16     | 132.5                                  | 1.000                                             | 126.9                           | 9.91e-04                     |
| N = 4 096, M = 1 024  | 0.949                                  | 0.902                                             | 1.000                           | 2.21e-04                     |
| N = 4 096, M = 2 048  | 0.480                                  | 2.2e-16                                           | 4.64e-05                        | 2.2e-16                      |
| N = 16 384, M = 1     | 7 331.0                                | 7 613.4                                           | 8 173.4                         | 2.91e-04                     |
| N = 16 384, M = 64    | 112.4                                  | 1.000                                             | 126.9                           | 5.40e-04                     |
| N = 16 384, M = 4 096 | 0.949                                  | 0.924                                             | 0.998                           | 5.54e-05                     |
| N = 16 384, M = 8 192 | 0.495                                  | 2.2e-16                                           | 2.58e-05                        | 2.2e-16                      |

With the Grover structure removed, the same post-processing never gets below a median relative error of 0.90 in any of the 13 tables with M/N < ½ (`metrics.controls`; "1.000" means it returns 0). At exactly M/N = ½ both controls are "exact" by symmetry — the median of a uniform phase maps to N/2, and fair coins at every power are the likelihood's fixed point θ = π/4 — which is the one selectivity where the quantum counting estimate is also exact, so it is not evidence for anything. White-box referee: binary search on the `range` table returned the exact M in 12–13 evaluations (N = 4 096) and 14–15 (N = 16 384) in all 15 tables; for the `hash` table, knowing that F is a bijection gives M = c with none. The full scan of the hash table re-confirmed every planted M.

### 5.5 QPE bias near M/N = 0 and ½

![qpe bias](results/qpe_bias.png)

Exact expectations of the single-readout estimate (N = 4 096):

| t  | E[M̂] at M = 1 | median M̂ at M = 1 | E[M̂]/M − 1 at M = 4 | at M = 16 | at M = 64 | bias at M = N/2 | max abs(bias), M ∈ [N/2 − 64, N/2] | min P(within BHMT bound) |
|----|----------------|--------------------|----------------------|-----------|-----------|-----------------|------------------------------------|--------------------------|
| 6  | 45.388         | 0.000              | 13.578               | 2.037     | 0.983     | 0               | 32.6 rows                          | 0.856                    |
| 8  | 9.915          | 0.617              | 3.942                | 0.053     | 0.063     | 0               | 8.2 rows                           | 0.811                    |
| 10 | 1.298          | 0.964              | 0.279                | 0.207     | 0.019     | 0               | 2.0 rows                           | 0.811                    |
| 12 | 1.837          | 0.964              | 0.132                | 0.062     | 0.013     | 0               | 0.5 rows                           | 0.811                    |

Near M/N = 0 the *mean* is badly biased upwards — E[M̂] = 45.4 at M = 1, t = 6 — because M̂ ≥ 0 and a tail readout maps to M̂ ~ N/2; the bias is not monotone in t (1.30 at t = 10, 1.84 at t = 12) because it depends on where 2^tθ/π falls between grid points. The median stays below M (0 → 0.62 → 0.96). At M/N = ½ the estimate is exact for every t ≥ 2; just below it the absolute bias shrinks with t from 32.6 to 0.5 rows (≤ 1.7 % → 0.03 % of M) and changes sign for t ≥ 8, because sin² has its inflection at π/4. The BHMT guarantee P(|M̂ − M| ≤ 2π√(M(N − M))/2^t + π²N/4^t) ≥ 8/π² = 0.811 holds everywhere and is tight (min 0.8106 over all t and M).

### 5.6 HyperLogLog: the streaming problem at memory no quantum arm has

![hll](results/hll.png)

Error versus memory on 200 streams of 10⁵ distinct keys with every key repeated about twice:

| m     | memory (bits) | 1.04/√m | rel. RMSE raw           | rel. RMSE FFGM          | rel. RMSE Ertl          | bias FFGM | bias Ertl [95 % CI]       |
|-------|---------------|---------|-------------------------|-------------------------|-------------------------|-----------|---------------------------|
| 16    | 96            | 0.2600  | 0.2484 [0.2228, 0.2744] | 0.2484 [0.2224, 0.2771] | 0.2671 [0.2368, 0.3015] | −0.0305   | +0.0392 [0.0012, 0.0783]  |
| 64    | 384           | 0.1300  | 0.1288 [0.1165, 0.1412] | 0.1288 [0.1169, 0.1419] | 0.1331 [0.1202, 0.1464] | +0.0069   | +0.0244 [0.0070, 0.0415]  |
| 256   | 1 536         | 0.0650  | 0.0635 [0.0567, 0.0701] | 0.0635 [0.0570, 0.0706] | 0.0641 [0.0578, 0.0709] | +0.0034   | +0.0077 [−0.0008, 0.0168] |
| 1 024 | 6 144         | 0.0325  | 0.0299 [0.0270, 0.0330] | 0.0299 [0.0269, 0.0327] | 0.0300 [0.0272, 0.0330] | +0.0016   | +0.0027 [−0.0015, 0.0070] |
| 4 096 | 24 576        | 0.0163  | 0.0154 [0.0139, 0.0169] | 0.0154 [0.0139, 0.0169] | 0.0154 [0.0139, 0.0169] | +0.0002   | +0.0005 [−0.0017, 0.0026] |

- The relative RMSE is within 12 % of 1.04/√m at every m = 16 … 4 096 (theory inside the Ertl CI at 8 of the 9 m; at m = 2 048 the measured 0.0204 [0.0186, 0.0222] is below the theory 0.0230); duplicates do not change the registers (tested).
- Bias versus cardinality at m = 1 024 (`metrics.hll.bias_vs_cardinality`): the raw estimator is useless for D ≪ m (relative bias +737 at D = 1, +0.33 at D = 1 000), FFGM's linear-counting switch leaves its known bump at the switch point (+0.019 [0.014, 0.023] at D = 2 560 = 2.5m, +0.011 at D = 3 000), and Ertl's estimator stays within ±0.005 at every D from 1 to 10⁵. Ertl's estimator does carry a small large-range bias at small m (+2.4 % at m = 64, +3.9 % at m = 16, CIs exclude 0), where FFGM's α_m constants are better.
- On the marked-row stream of each N = 16 384 table (one pass, N predicate evaluations), m = 1 024 registers (6 kbit) give 1.8–3.2 % relative RMSE for M = 16 … 8 192 at 8.7 ns per inserted item.

The quantum arms solve a different problem: they need the predicate (or the data) *inside a circuit*. For COUNT(*) over a stream an exact counter of ⌈log₂(N + 1)⌉ bits already wins; for COUNT(DISTINCT) HyperLogLog needs 6m bits and one pass, while quantum counting would first have to load the stream into a lookup oracle (§5.7) — which already costs a full pass and Θ(M·n) gates per query.

### 5.7 What a query costs

![gate costs](results/gate_costs.png)

Phase oracles (Toffolis uncontrolled / CX-equivalent controlled; CX-equivalent = native 2-qubit gates + 6 per Toffoli), against the information content log₂ C(N, M) of an arbitrary M-subset:

| n  | M     | log₂ C(N, M) bits | range       | hash        | lookup (arbitrary data) |
|----|-------|-------------------|-------------|-------------|-------------------------|
| 12 | 1     | 12                | 19 / 126    | 55 / 378    | 19 / 126                |
| 12 | 64    | 471               | 7 / 54      | 43 / 306    | 1 216 / 8 064           |
| 12 | 1 024 | 3 317             | 0 / 6       | 36 / 258    | 19 456 / 129 024        |
| 12 | 2 047 | 4 090             | 100 / 726   | 136 / 978   | 38 893 / 257 922        |
| 14 | 1     | 14                | 23 / 150    | 65 / 444    | 23 / 150                |
| 14 | 64    | 600               | 11 / 78     | 53 / 372    | 1 472 / 9 600           |
| 14 | 1 024 | 5 520             | 3 / 30      | 45 / 324    | 23 552 / 153 600        |
| 14 | 4 096 | 13 285            | 0 / 6       | 42 / 300    | 94 208 / 614 400        |
| 14 | 8 191 | 16 377            | 144 / 1 014 | 186 / 1 308 | 188 393 / 1 228 650     |
| 14 | 8 192 | 16 377            | 0 / 1       | 42 / 295    | 188 416 / 1 228 800     |

(The range comparator costs ∝ n·popcount(c): powers of two are a single prefix pattern, M = N/2 − 1 is the worst case.) The lookup oracle is exactly M·(2n − 5) Toffolis — linear in the table contents, as any oracle for an arbitrary planted set must be up to log factors, since it has to encode log₂ C(N, M) bits.

Grover operators and the deepest counting circuits:

| circuit                                | n  | qubits | gates      | depth (Toffoli = 1) | CX-equivalent | T-count    |
|----------------------------------------|----|--------|------------|---------------------|---------------|------------|
| G, hash oracle, M = N/16               | 14 | 25     | 208        | 80                  | 450           | —          |
| controlled-G, hash oracle              | 14 | 25     | 213        | 82                  | 474           | 504        |
| controlled-G, range oracle             | 14 | 25     | 99         | 36                  | 180           | 210        |
| controlled-G, lookup oracle, M = 1 024 | 14 | 25     | 31 166     | 25 633              | 153 750       | 179 375    |
| QPE t = 8, hash, built and counted     | 12 | 30     | 45 195     | 19 642              | 104 072       | 110 670    |
| QPE t = 14 (deepest used, N = 4 096)   | 12 | 36     | 2 899 929  | ≤ 1 261 520         | 6 684 362     | 7 110 222  |
| QPE t = 16 (deepest used, N = 16 384)  | 14 | 42     | 13 959 129 | ≤ 5 373 903         | 31 063 718    | 33 029 640 |
| MLAE G^2048 (deepest single circuit)   | 14 | 25     | —          | ≤ 163 840           | 921 600       | —          |

The formula used for t > 8 reproduces the explicit t = 8 build exactly (gates, Toffolis, CX-equivalent). The qubit counts include the n − 2 V-chain ancillas; only the t = n = 8 circuit (22 qubits) was simulated.

Cost of one estimate with 10 % median error at N = 16 384 (hash oracle; the numpy scan of all 16 384 rows takes 1.07 ms, 65.6 ns per row), and the gate / layer time below which the quantum estimate would finish before the scan:

| M     | arm            | queries | CX-equivalent (hash) | CX-equivalent (lookup) | sampling w/o repl. evaluations | break-even gate time | break-even layer time |
|-------|----------------|---------|----------------------|------------------------|--------------------------------|----------------------|-----------------------|
| 1     | QPE, 1 readout | 2 047   | 1.22e+06             | 6.14e+05               | 16 099                         | 0.88 ns              | 5.3 ns                |
| 1     | MLAE           | 4 320   | 2.46e+06             | 1.19e+06               | 16 099                         | 0.44 ns              | 2.6 ns                |
| 64    | QPE, 1 readout | 255     | 1.33e+05             | 2.49e+06               | 7 979                          | 8.1 ns               | 48 ns                 |
| 64    | MLAE           | 640     | 3.19e+05             | 5.74e+06               | 7 979                          | 3.4 ns               | 20 ns                 |
| 1 024 | QPE, 1 readout | 63      | 29 862               | 9.69e+06               | 844                            | 36 ns                | 208 ns                |
| 1 024 | MLAE           | 192     | 86 400               | 2.72e+07               | 844                            | 12 ns                | 70 ns                 |
| 4 096 | QPE, 1 readout | 63      | 28 350               | 3.87e+07               | 157                            | 38 ns                | 227 ns                |
| 4 096 | MLAE           | 96      | 41 568               | 5.43e+07               | 157                            | 26 ns                | 153 ns                |

(Gate time = serial execution of every CX-equivalent gate; layer time = the generous bound that every layer of the uncompiled circuit, a Toffoli counted as one layer, runs in parallel. Rows for M = 4, 16, 256 and N = 4 096 are in `metrics.costs.per_estimate`: break-even gate times 0.13–11 ns at N = 4 096.) The single-readout QPE column is the cheapest by the median criterion but carries the RMS tails of §5.2.

## 6. Discussion & limitations

**What the data supports.** The query-complexity separation is real and measured cleanly: −1 against −½ in the median, with non-overlapping CIs, for three different quantum estimators at two table sizes, and a measured win window in which MLAE needs 1.6–12.5× fewer predicate calls than the best uniform sampler for 10 % error at N = 16 384. The window starts at Q ≈ 9–12 √(N/M) (for M/N ≤ 1/256) and ends at Q = N, so it widens as N/M grows; this is the textbook statement made quantitative at a size where every circuit was checked gate by gate.

**What it does not support.**

- *Black-box only.* Quantum counting's advantage is over algorithms that may only *call* the predicate. Every predicate that has a small oracle has structure, and a classical algorithm that reads the structure wins outright: the range predicate is counted exactly by binary search in ≤ 15 evaluations; the hash predicate's count follows from F being a bijection with zero. This is the database setting — optimisers count range predicates with indexes and histograms, not with samples.
- *Median, not mean squared error.* The textbook estimator's RMS decays as Q^−½ with a worse prefactor than sampling (2–29× at equal Q in §5.2); the 1/Q RMS needs the median-of-repetitions boost (5× the queries). MLAE's RMS is limited by mode hops at 32 shots per power. Any comparison quoted in RMSE must say which estimator and which boost it used.
- *Q ≥ N.* At or above N predicate calls the scan is exact. For 1 % error at M/N ≤ 1/4 096 every quantum arm needs more than N queries (24 542–327 675 against N = 4 096 / 16 384), so the scan is cheaper even in queries; at M/N ≈ 10⁻³ the best quantum arm (IQAE, 13 657 queries at N = 16 384) saves 17 % against it.
- *Gates.* A query is not a predicate call. One controlled-Grover step on the hash predicate is 474 CX-equivalent gates (504 T) on 25 qubits; one 10 % estimate costs 2.8 × 10⁴–2.5 × 10⁶ CX-equivalent gates and would beat a 1 ms numpy scan of the table only at serial gate times below 0.4–38 ns (layer times below 2.6–227 ns) — before error correction, which multiplies the time per logical gate by orders of magnitude. A compiled scan at ~1 ns/row (instead of numpy's 65 ns) would move every break-even time down by another ≈ 65×.
- *Data loading.* For a predicate that is data rather than a formula — `row ∈ S` for an arbitrary table — the oracle is a lookup circuit of M·(2n − 5) Toffolis per query (1.9 × 10⁵ at M = N/2, n = 14), and building it reads the data once, which is exactly the classical scan's work. QROM / unary-iteration constructions (Babbush et al., Phys. Rev. X 2018) reduce the constant, not the linear dependence on the table size, which is forced by the log₂ C(N, M) information content. Aaronson's "read the fine print" caveat (Nature Physics 2015) applies verbatim.
- *Streaming and memory.* HyperLogLog answers COUNT(DISTINCT) to 3 % with 6 kbit in one pass at 9 ns per item. Quantum counting has no streaming mode: it needs the whole predicate coherently addressable on every query.

**Other limitations.** Noiseless simulation only (a one-off check outside run.py against a 10⁶-point global likelihood grid at k = 512 found the same MLAE outliers as the beam search); no compilation to a device basis or connectivity (CX-equivalent counts are lower bounds). The scaling study samples from closed forms validated at up to 22 qubits rather than executing 30–42-qubit circuits. IQAE uses exp09's simplifications (Clopper–Pearson, greedy k); MLAE uses a beam-search maximiser (checked against global grids); neither is a reproduction of published constants — the slopes are the claim. HLL++'s empirical bias tables and sparse mode are not reproduced; Ertl's estimator stands in for the bias-corrected arm and has a measurable small-m bias. The predicates are synthetic (range, a keyed Feistel permutation, a random planted set); real selectivity estimation has correlated multi-column predicates and joins, where the oracle cost would be larger, not smaller. Classical timings are vectorised numpy under heavy CPU contention.

**Checklist (docs/04 §5).** 1 strongest baselines: sampling without replacement, exact scan, white-box index count, HLL with three estimators, swept over m = 16–4 096 ✓; 2 proxy audit: not applicable (the estimators target M directly) –; 3 feasibility / raw vs repaired: no repair step –; 4 inherited classical input: none (no warm start; the white-box count is reported separately) –; 5 unreduced input: the full table is scanned and counted ✓; 6 simulability: everything simulated (≤ 22 qubits, closed forms beyond) and stated ✓; 7 seeds, bootstrap CIs, structure-removing controls (random phase, random M̂, coin-flip MLAE) ✓; 8 equal budgets: every quantum budget matched by both samplers, IQAE paired per run, uniform-random controls at equal budget ✓; 9 structural claims: none –; 10 classical solver time and exact-size limit: exact scan time measured (0.27 / 1.07 ms) and exact at any N ✓.

## 7. Reproduce

```
cd experiments/57-quantum-counting-cardinality
uv sync
uv run pytest -q                 # 38 tests, ~9 s: oracles, Grover eigenphases, QFT, QPE vs closed form, MLAE vs global grid, IQAE, HLL, smoke
uv run python run.py --quick     # N = 256, ~6 s
uv run python run.py             # full study, ~4-6 min (the 22-qubit QPE check is 1-3 min of it)
```

Options: `--backend {aer,numpy,...}` (default: best available, `aer`), `--seed N`, `--out DIR`.

Outputs in `results/`: `results.json` (config; `metrics` with verification, pooled and per-instance slopes, crossover, controls, QPE bias and tails, HLL, timing, costs; `curves` with every per-budget point of every arm), `run.log`, and the six figures `error_vs_queries.png`, `median_vs_rms.png`, `crossover.png`, `qpe_bias.png`, `hll.png`, `gate_costs.png`.

Code map: `oracles.py` (predicates, Feistel hash, comparator / lookup phase oracles), `grover.py` (G, controlled-G, counting circuit, closed forms), `ir_ops.py` (V-chain MCX / MCZ, QFT, gate census), `estimators.py` (QPE, MLAE beam search, IQAE, samplers, controls, bootstrap), `hll.py`, `classical.py` (scan, binary search, timing), `resources.py`, `study.py` (one function per README section), `figures.py`.

## References

- Brassard, Høyer, Tapp. *Quantum counting.* ICALP 1998, LNCS 1443. arXiv:quant-ph/9805082.
- Brassard, Høyer, Mosca, Tapp. *Quantum amplitude amplification and estimation.* Contemporary Mathematics 305 (2002). arXiv:quant-ph/0005055.
- Aaronson, Rall. *Quantum approximate counting, simplified.* SOSA 2020. arXiv:1908.10846.
- Suzuki, Uno, Raymond, Tanaka, Onodera, Yamamoto. *Amplitude estimation without phase estimation.* Quantum Inf. Process. 19, 75 (2020). arXiv:1904.10246.
- Grinko, Gacon, Zoufal, Woerner. *Iterative quantum amplitude estimation.* npj Quantum Information 7, 52 (2021). arXiv:1912.05559.
- Grover. *A fast quantum mechanical algorithm for database search.* STOC 1996. arXiv:quant-ph/9605043.
- Nayak, Wu. *The quantum query complexity of approximating the median and related statistics.* STOC 1999.
- Flajolet, Martin. *Probabilistic counting algorithms for data base applications.* J. Comput. Syst. Sci. 31 (1985).
- Flajolet, Fusy, Gandouet, Meunier. *HyperLogLog: the analysis of a near-optimal cardinality estimation algorithm.* AofA 2007, DMTCS Proceedings.
- Heule, Nunkesser, Hall. *HyperLogLog in practice: algorithmic engineering of a state of the art cardinality estimation algorithm.* EDBT 2013.
- Ertl. *New cardinality estimation algorithms for HyperLogLog sketches.* Preprint, 2017.
- Lipton, Naughton, Schneider. *Practical selectivity estimation through adaptive sampling.* SIGMOD 1990.
- Kipf, Kipf, Radke, Leis, Boncz, Kemper. *Learned cardinalities: estimating correlated joins with deep learning.* CIDR 2019.
- Babbush, Gidney, Berry, Wiebe, McClean, Paler, Fowler, Neven. *Encoding electronic spectra in quantum circuits with linear T complexity.* Phys. Rev. X 8, 041015 (2018).
- Aaronson. *Read the fine print.* Nature Physics 11, 291 (2015).
- Nielsen, Chuang. *Quantum Computation and Quantum Information.* Cambridge University Press (2000), §5.1–5.3, §6.3.
- Experiment 09 of this repository (IQAE / MLAE estimators, small-amplitude bias) and experiment 05 (Grover oracle construction in qcore IR).
