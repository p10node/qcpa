# Gaussian boson sampling for densest-k-subgraph at n ≤ 16: exact hafnian sampling against first-moment-matched classical samplers, local search and the exact optimum

**Abstract.** A lossless pure-state Gaussian boson sampler (GBS) programmed with a graph's adjacency matrix emits a k-vertex set S with probability ∝ Haf(A_S)², the squared number of perfect matchings of G[S], and has been proposed as a dense-subgraph sampler. We compute that distribution exactly — with our own hafnian (a subset DP over all 2ⁿ principal submatrices and the Björklund–Gupt–Quesada power-trace formula, both tested against matching enumeration), plus the threshold-detector variant — on 50 graphs with n = 10–16, k = 4–8 (planted blocks and cliques, Erdős–Rényi, ten named graphs and an adversarial family whose densest sets have no perfect matching), and compare it at equal sample budgets with uniform, degree-biased and first-moment-matched classical samplers, greedy peeling, vertex-swap local search and the exact optimum (enumeration and HiGHS ILP). Even at the rate-optimal squeezing ⟨N⟩ = k only 2.8 % [2.1, 3.7] of device shots land in the usable k-photon collision-free sector, and the exact law the device would sample costs 9.2 ms per graph to compute classically at n = 16. One GBS sample reaches 0.694 [0.675, 0.714] of the optimal density against 0.470 for a uniform k-subset; a maximum-entropy sampler with exactly GBS's single-vertex marginals reproduces 0.60 [0.53, 0.66] of that gain, and an O(n³) sampler weighted by the device's own mean photon numbers 0.79 [0.71, 0.87] (about all of it on planted graphs, none on vertex-transitive graphs, where GBS's gain is purely higher-order). Greedy peeling alone is optimal on 78 % of the instances, local search started from it is ahead of GBS at every budget S ≤ 100 (paired difference -0.274 [-0.294, -0.254] at S = 1, -0.011 [-0.021, -0.002] at S = 100) and never behind, and GBS never samples the optimum of the matchless family: at this scale the classical samplers explain most of GBS's advantage over uniform and the classical heuristics beat it outright.

## 1. Background & gap

Gaussian boson sampling (GBS) sends squeezed vacuum through a linear interferometer and counts photons; the
probability of a photon pattern is a squared hafnian of a submatrix of the state's kernel (Hamilton et al. 2017,
arXiv:1612.01199; Kruse et al., Phys. Rev. A 100, 032326 (2019)). Because the hafnian of a 0/1 adjacency matrix
counts perfect matchings, a device programmed with a graph samples vertex subsets S with probability ∝ Haf(A_S)²
(Brádler, Dallaire-Demers, Rebentrost, Su & Weedbrook 2018, arXiv:1712.06729). Arrazola & Bromley (2018,
arXiv:1803.10730) observed that subgraphs with many perfect matchings tend to be dense and proposed GBS as the
proposal distribution of random search and simulated annealing for densest-k-subgraph; Bromley et al. (2020,
arXiv:1912.07634) packaged the dense-subgraph, max-clique and graph-similarity applications with greedy resizing of
the samples, and a time-bin GBS experiment ran the dense-subgraph application on hardware (Sempere-Llagostera,
Patel, Walmsley & Kolthammer, Phys. Rev. X 12, 031045 (2022)). The sampling-advantage experiments (Zhong et al.,
Science 370, 1460 (2020); Madsen et al., Nature 606, 75 (2022), "Borealis") are at ≥ 100 modes; their
classical-simulation critiques exploit photon loss and low-order correlations (Villalonga et al. 2021,
arXiv:2109.11525; Oh, Liu, Alexeev, Fefferman & Jiang 2024, arXiv:2306.03709), and quantum-inspired classical
samplers have been proposed for the graph applications themselves (Oh, Fefferman, Jiang & Quesada, PRX Quantum
(2024); cited from memory, not checked offline). Classically, densest-k-subgraph is NP-hard and hard to approximate
(Feige, Peleg & Kortsarz, Algorithmica 29 (2001)); greedy peeling of minimum-degree vertices (Asahiro, Iwama, Tamaki
& Tokuyama, J. Algorithms 34 (2000)), vertex-swap local search and an exact ILP are the standard tools.

The gap this folder fills is the *control*, not the sampler. The published comparisons put GBS-seeded search against
*uniform* random search. GBS samples are biased towards high-degree vertices, and the obvious question — how much of
the gain over uniform would any sampler with the same single-vertex marginals get — needs the exact GBS distribution,
which is only available at small n. Here every distribution is computed exactly (all C(n, k) subsets at n ≤ 16), so
GBS, a maximum-entropy sampler with exactly GBS's first moments, cheap degree-based samplers, greedy peeling,
local search at equal evaluations and the exact optimum are compared without sampling noise; we also report how much
of the device's probability mass falls outside the k-photon collision-free sector and what the exact distribution
costs to compute (the hafnian is written from scratch; no thewalrus / strawberryfields).

## 2. Problem formulation

**Task.** Graph G = (V, E), |V| = n, adjacency Adj. Densest-k-subgraph: maximise e(S) = |E(G[S])| over |S| = k;
density d(S) = e(S) / C(k, 2). OPT = max e(S), found by enumeration of all C(n, k) k-subsets and checked by a HiGHS ILP.

**GBS encoding** (`gbs.py`). A pure, displacement-free, lossless n-mode Gaussian state with kernel B = c·Adj. Takagi–
Autonne: Adj = U diag(s) Uᵀ with s_j = |λ_j(Adj)| (eigenvectors of the real symmetric Adj, columns with negative
eigenvalue multiplied by i); the device is n single-mode squeezers with tanh r_j = c·s_j followed by the
interferometer U, valid for c < 1/s_max. Mean photon number ⟨N⟩ = Σ_j sinh² r_j = Σ_j (c s_j)² / (1 − (c s_j)²); c is
set by bisection so that ⟨N⟩ = k (default) or ⟨N⟩ ∈ {¼, ½, 1, 2, 4}·k (sweep).

**Output probabilities, photon-number-resolving (PNR) detectors.** For a pattern n = (n_1, …, n_n),

  P(n) = |Haf(B_n)|² / (∏_i n_i!) / √det Q,  √det Q = ∏_j cosh r_j = ∏_j (1 − c² s_j²)^(−1/2),

with Q = σ + I/2 in the (a, a†) basis (vacuum σ = I/2) and B_n the matrix with row/column i repeated n_i times. For a
collision-free pattern, i.e. a vertex set S,

  P(S) = c^|S| · Haf(Adj_S)² · ∏_j √(1 − c² s_j²),  Haf(Adj_S) = number of perfect matchings of G[S].

The vacuum normalisation is exact (no truncation); the total over all 2ⁿ collision-free patterns is ≤ 1, and the
total over the k-photon collision-free sector is ≤ P(N = k), the exact photon-number law obtained independently as the
convolution of the n single-mode squeezed-vacuum laws P_j(2l) = (2l)!/(2^l l!)² · t_j^{2l} · √(1 − t_j²) (the
interferometer conserves N). The sampler used for the task is the conditional law

  P(S | N = k, no collision) = Haf(Adj_S)² / Σ_{|T| = k} Haf(Adj_T)²,

which does not depend on c (both numerator and normaliser scale as c^k). Two consequences used below: the rate of
usable events P_cf,k(c) = c^k Z_k ∏_j √(1 − c² s_j²) satisfies d log P_cf,k / d log c = k − ⟨N⟩, so it is maximised
exactly at ⟨N⟩ = k; and the collision share of the N = k sector, 1 − P_cf,k / P(N = k), is also c-independent (every
pattern with N = k scales as c^k). Pure-state GBS without displacement emits only even N, so k must be even.

**Threshold detectors** (optional arm). P(click set = S) = Σ_{Z ⊆ S} (−1)^{|S|−|Z|} P(vacuum on V ∖ Z), with
P(vacuum on T) = 1/√det Q_T of the reduced state (the Torontonian of Quesada, Arrazola & Killoran, Phys. Rev. A 98,
062322 (2018)); all 2ⁿ click probabilities come from 2ⁿ determinants and one fast Möbius transform. Unlike the PNR
sector, the k-click law depends on c, because multi-photon events in a mode still produce one click.

**Hafnian** (`hafnian.py`, three independent implementations): explicit enumeration of the (n − 1)!! perfect
matchings (test reference); a subset dynamic programme Haf(A_S) = Σ_{j ∈ S, j > i} A_ij Haf(A_{S∖{i,j}}), i = min S,
which returns the hafnians of *all* 2ⁿ principal submatrices in O(n 2ⁿ) — the engine of the exact GBS distribution;
and the Björklund–Gupt–Quesada power-trace formula Haf(A) = Σ_{Z ⊆ [m]} (−1)^{m−|Z|} [η^m] det(I − η (AX)_Z)^{−1/2},
X = [[0, I], [I, 0]], O(n³ 2^{n/2}) for one matrix, used for the cost-vs-n curve.

## 3. Method

**Samplers over k-subsets, all as exact distributions** (`samplers.py`).

| arm               | law                                                                                                          | classical cost                   |
|-------------------|--------------------------------------------------------------------------------------------------------------|----------------------------------|
| uniform           | 1 / C(n, k)                                                                                                  | O(k) per sample                  |
| degree            | successive sampling without replacement, P(next = v) ∝ deg(v)                                                | O(nk) per sample                 |
| device ⟨n_i⟩      | successive sampling ∝ ⟨n_i⟩ = Σ_j abs(U_ij)² sinh² r_j, the GBS state's own mean photon numbers              | O(n³) once, then O(nk)           |
| succ. GBS marg.   | successive sampling ∝ π_v = P_GBS(v ∈ S), the exact single-vertex marginals of the GBS k-law                 | needs the GBS law                |
| max-ent GBS marg. | conditional-Poisson (maximum-entropy fixed-size) law P(S) ∝ ∏_{v∈S} w_v with w fitted so that P(v ∈ S) = π_v | needs the GBS law                |
| GBS PNR           | Haf(Adj_S)² / Z_k (k photons, no collision)                                                                  | exponential (this is the device) |
| GBS threshold     | P(click set = S) restricted to exactly k clicks, at ⟨N⟩ = k                                                  | exponential (this is the device) |

The max-ent arm is the structure-removing control: it reproduces every first moment of GBS exactly (fit error
≤ 10⁻¹¹) and nothing else. Successive sampling ∝ π_v is the recipe "draw vertices proportional to the GBS marginals";
it does not reproduce the marginals exactly (it flattens them) and is reported for completeness. The exact laws of
the successive samplers come from a subset DP, P(T) = Σ_{v∈T} P(T∖v) w_v / (W − w(T∖v)), cross-checked by Monte Carlo
in the tests.

**Heuristics and exact solvers.** Greedy peeling (delete a minimum-degree vertex until k remain; Asahiro et al.);
first-improvement vertex-swap local search (LS) with random restarts, counting every examined swap as one density
evaluation and restarting after a full scan without improvement — from uniform random starts, from GBS samples
(the GBS-seeded hybrid) and from the greedy answer; enumeration of all k-subsets; HiGHS ILP (`scipy.optimize.milp`):
max Σ y_uv s.t. y_uv ≤ x_u, y_uv ≤ x_v, Σ x = k, plus the valid degree cuts Σ_{e∋u} y_e ≤ (k − 1) x_u.

**Threshold + shrink.** Click sets with ≥ k clicks are shrunk to k by greedy peeling inside the sample (the resizing
post-processing of Arrazola & Bromley / Bromley et al.); the control is a uniform random vertex set *of the same size
distribution* pushed through the same shrink, so the shrink's own contribution is visible (docs/04 §2 item 8).

**Metrics.** For a law p over k-subsets: E[best density after S draws] / OPT, computed exactly as
Σ_l l·(F(l)^S − F(l⁻)^S) with F the CDF of e(S) under p, for S = 1 … 10 000; P(a single sample is optimal); the
effective density-weighting exponent β, the maximum-likelihood fit of p_β(S) ∝ d(S)^β (uniform base measure over
k-subsets with ≥ 1 edge) to p, i.e. the β with E_{p_β}[log d] = E_p[log d]; and the fraction of GBS's gain over uniform
that a control X reproduces, F_X = Σ_inst (M_X − M_unif) / Σ_inst (M_GBS − M_unif), for M = mean density of one sample,
best-of-10 density and log₁₀ P(opt). LS is run 30 times per instance (anytime best-so-far curves). An emulated device
draws S ≤ 10 000 samples from the exact GBS law (30 seeded repetitions) to check the exact formula. *Per device shot*:
only a fraction q = P_cf,k of PNR shots (q = P(exactly k clicks) for threshold) yields a usable k-set, so
P(best ≤ l after S shots) = (1 − q + q F(l))^S.

## 4. Experimental setup

| item              | value                                                                                                                                                                                                                                                                             |
|-------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| instances         | 50 graphs in six families (`graphs.py`): planted-block (8; G(16, 0.25) + 8 random vertices joined with p = 0.75; k = 8), planted-clique (8; G(14, 0.30) + a 6-clique; k = 6), er16 (8; G(16, 0.30); k = 8), er12 (8; G(12, 0.50); k = 4), named (10, below), matchless (8, below) |
| named graphs      | Petersen (10, k = 6), Frucht (12, 6), Chvátal (12, 6), icosahedron (12, 6), truncated tetrahedron (12, 6), Krackhardt kite (10, 4), Heawood (14, 6, bipartite), Möbius–Kantor (16, 8, bipartite), 4-cube Q4 (16, 8, bipartite), Florentine families (15, 6)                       |
| matchless         | complete split graph K_2 ∨ (6 independent leaves) beside a 3-cube with G(8, 0.06) chords, random relabelling, k = 6: every densest 6-set is both hubs + four leaves and has no perfect matching (asserted in the tests)                                                           |
| enumeration       | all C(n, k) = 210–12 870 k-subsets per instance; all 2ⁿ ≤ 65 536 vertex sets for the PNR and threshold laws                                                                                                                                                                       |
| GBS               | lossless pure state, B = c·Adj, ⟨N⟩ = k (c·s_max = 0.86–0.94); PNR k-photon collision-free law and threshold exactly-k-click law; sweep ⟨N⟩/k ∈ {0.25, 0.5, 1, 2, 4}                                                                                                              |
| budgets           | S ∈ {1, 3, 10, 30, 100, 300, 1 000, 3 000, 10 000} samples = density evaluations; per device shot for the GBS arms                                                                                                                                                                |
| repetitions / CIs | exact laws need none; emulated device and every local search: 30 seeded repetitions per instance; CIs are 95 % bootstrap intervals over instances (`qcore.stats.bootstrap_ci`, 2 000 resamples; ratio-of-sums CIs resample instances)                                             |
| exact solvers     | enumeration (all instances) and HiGHS ILP with degree cuts (60 s limit); solver scan on G(n, 0.3), k = 8, n = 16–96                                                                                                                                                               |
| seeds             | `--seed 0`; every graph, emulated device and local search draws from its own RNG `default_rng([seed, crc32(name / role)])` (docs/04 §2 item 11)                                                                                                                                   |
| backend           | `qcore.get_backend()` → `aer` is recorded but unused: qcore has no continuous-variable backend, so the GBS laws are NumPy (contract rule 3 exception)                                                                                                                             |
| hardware          | Apple Silicon laptop, Python 3.13, several other experiments running concurrently (timings are under load); `--quick` 23 s, full run 465 s                                                                                                                                        |

## 5. Results

All numbers are copied from `results/results.json` (seed 0, full run 465 s) by `uv run python -m gbs_subgraph.report`. "Ratio" is density / optimal density; brackets are 95 % bootstrap CIs over the instances of a family; every sampler number is an exact expectation over its enumerated law unless it says "LS" (local search, 30 runs per instance). The emulated device (30 × 10 000 seeded draws per instance and arm) agrees with the closed-form best-of-S: over 1195 (instance, arm, S) cells the z-score has mean -0.06 and s.d. 1.04, 99 % of cells within 3 standard errors.

### 5.1 The exact optimum and the classical heuristics

| family         | n              | k     | inst. | k-subsets  | OPT edges | # optimal sets | greedy / OPT         | greedy optimal | ILP = enum. | ILP max s | enum. max ms |
|----------------|----------------|-------|-------|------------|-----------|----------------|----------------------|----------------|-------------|-----------|--------------|
| planted-block  | 16             | 8     | 8     | 12 870     | 22.9      | 1.4            | 1.000                | 1.00           | yes         | 0.07      | 5.6          |
| planted-clique | 14             | 6     | 8     | 3 003      | 15.0      | 1.0            | 1.000                | 1.00           | yes         | 0.01      | 0.3          |
| er16           | 16             | 8     | 8     | 12 870     | 16.1      | 8.8            | 0.975 [0.925, 1.000] | 0.88           | yes         | 0.22      | 1.0          |
| er12           | 12             | 4     | 8     | 495        | 6.0       | 7.5            | 1.000                | 1.00           | yes         | 0.07      | 0.1          |
| named          | 10,12,14,15,16 | 4,6,8 | 10    | 210–12 870 | 7.8       | 17.4           | 0.973 [0.936, 1.000] | 0.80           | yes         | 0.11      | 0.6          |
| matchless      | 16             | 6     | 8     | 8 008      | 9.0       | 15.0           | 0.861 [0.819, 0.889] | 0.00           | yes         | 0.04      | 0.7          |
| all            | 10,12,14,15,16 | 4,6,8 | 50    | 210–12 870 | 12.6      | 8.9            | 0.968 [0.951, 0.984] | 0.78           | yes         | 0.22      | 5.6          |

Enumeration and the ILP agree on all 50 instances. Greedy peeling (one deterministic answer, ≈ 71 µs) is optimal on 78 % of them — every planted, planted-clique and er12 instance, 7 of 8 er16, 8 of 10 named graphs — and on none of the matchless graphs, where it stops at 7–8 of 9 edges.

### 5.2 One sample: density, P(optimal) and the density exponent

Mean density of one sample / optimum:

| family         | uniform              | degree               | device ⟨n_i⟩         | succ. GBS marg.      | max-ent GBS marg.    | GBS PNR              | GBS threshold        |
|----------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|
| planted-block  | 0.449 [0.432, 0.467] | 0.633 [0.612, 0.655] | 0.739 [0.717, 0.758] | 0.626 [0.608, 0.645] | 0.680 [0.657, 0.704] | 0.715 [0.692, 0.738] | 0.802 [0.784, 0.819] |
| planted-clique | 0.378 [0.352, 0.401] | 0.529 [0.506, 0.553] | 0.647 [0.625, 0.668] | 0.535 [0.513, 0.557] | 0.581 [0.555, 0.608] | 0.634 [0.611, 0.658] | 0.731 [0.715, 0.749] |
| er16           | 0.516 [0.493, 0.542] | 0.642 [0.614, 0.671] | 0.723 [0.699, 0.747] | 0.624 [0.590, 0.659] | 0.658 [0.625, 0.692] | 0.725 [0.695, 0.756] | 0.809 [0.785, 0.833] |
| er12           | 0.489 [0.470, 0.509] | 0.580 [0.547, 0.616] | 0.619 [0.581, 0.659] | 0.589 [0.552, 0.629] | 0.606 [0.566, 0.648] | 0.716 [0.686, 0.748] | 0.731 [0.703, 0.761] |
| named          | 0.600 [0.526, 0.676] | 0.631 [0.588, 0.686] | 0.644 [0.607, 0.694] | 0.627 [0.582, 0.684] | 0.633 [0.592, 0.687] | 0.758 [0.717, 0.806] | 0.805 [0.773, 0.845] |
| matchless      | 0.358 [0.352, 0.361] | 0.454 [0.449, 0.458] | 0.513 [0.505, 0.522] | 0.440 [0.432, 0.445] | 0.459 [0.452, 0.464] | 0.601 [0.596, 0.606] | 0.711 [0.708, 0.713] |
| all            | 0.470 [0.444, 0.500] | 0.580 [0.558, 0.603] | 0.647 [0.625, 0.670] | 0.576 [0.552, 0.599] | 0.604 [0.580, 0.627] | 0.694 [0.675, 0.714] | 0.767 [0.752, 0.782] |

P(one sample is optimal) relative to a uniform k-subset (per-instance ratio, family mean):

| family         | degree | device ⟨n_i⟩ | succ. GBS marg. | max-ent GBS marg. | GBS PNR | GBS threshold |
|----------------|--------|--------------|-----------------|-------------------|---------|---------------|
| planted-block  | 49.5   | 312.2        | 42.6            | 110.9             | 238.0   | 901.0         |
| planted-clique | 21.8   | 128.6        | 23.8            | 49.8              | 140.4   | 412.1         |
| er16           | 10.5   | 52.4         | 7.9             | 14.2              | 68.4    | 253.9         |
| er12           | 2.4    | 3.6          | 2.7             | 3.1               | 8.9     | 10.4          |
| named          | 1.7    | 2.1          | 1.5             | 1.7               | 17.1    | 27.8          |
| matchless      | 0.9    | 6.7          | 0.4             | 0.4               | 0.0     | 136.3         |
| all            | 13.9   | 81.0         | 12.7            | 28.9              | 76.3    | 279.7         |

Effective density exponent β (maximum-likelihood fit of P(S) ∝ density^β to the exact law; uniform is β = 0 by construction):

| family         | degree            | device ⟨n_i⟩        | succ. GBS marg.   | max-ent GBS marg. | GBS PNR           | GBS threshold        |
|----------------|-------------------|---------------------|-------------------|-------------------|-------------------|----------------------|
| planted-block  | 5.62 [5.07, 6.20] | 10.31 [9.82, 10.78] | 5.37 [4.90, 5.88] | 7.59 [7.00, 8.19] | 9.14 [8.60, 9.74] | 13.96 [13.42, 14.54] |
| planted-clique | 3.16 [2.79, 3.52] | 6.30 [5.89, 6.75]   | 3.32 [3.04, 3.57] | 4.52 [4.08, 4.95] | 5.95 [5.56, 6.39] | 8.84 [8.42, 9.31]    |
| er16           | 4.04 [3.59, 4.51] | 7.34 [6.85, 7.80]   | 3.47 [2.76, 4.18] | 4.77 [4.03, 5.51] | 7.69 [6.95, 8.44] | 12.25 [11.97, 12.55] |
| er12           | 1.07 [0.86, 1.30] | 1.65 [1.36, 1.99]   | 1.20 [0.94, 1.48] | 1.45 [1.14, 1.80] | 3.77 [3.55, 4.02] | 4.18 [4.00, 4.38]    |
| named          | 0.36 [0.00, 0.85] | 0.55 [0.00, 1.33]   | 0.29 [0.00, 0.72] | 0.38 [0.00, 0.91] | 5.45 [4.12, 6.88] | 7.79 [6.48, 9.10]    |
| matchless      | 1.45 [1.43, 1.47] | 2.53 [2.35, 2.75]   | 1.20 [1.16, 1.24] | 1.57 [1.53, 1.60] | 4.59 [4.50, 4.68] | 6.47 [6.45, 6.48]    |
| all            | 2.53 [2.00, 3.05] | 4.61 [3.63, 5.56]   | 2.39 [1.88, 2.89] | 3.26 [2.55, 3.96] | 6.07 [5.46, 6.67] | 8.87 [7.90, 9.84]    |

GBS PNR adds 0.224 [0.207, 0.240] of the optimal density over uniform per sample (pooled, paired CI) and raises P(optimal) 76× on average; the threshold-detector law at the same squeezing adds a further 0.072 [0.061, 0.083]. GBS weights density with β ≈ 6.1 (pooled); its own first moments alone, as a maximum-entropy sampler, give β ≈ 3.3. On the matchless family P_GBS(optimal) is exactly 0 (the "0.0" column).

### 5.3 How much of GBS's gain the first moments explain

Fraction F_X = Σ(M_X − M_unif) / Σ(M_GBS − M_unif) of GBS PNR's gain over uniform reproduced by control X, for M = mean density of one sample ("mean"), expected best density of 10 samples ("best-of-10") and log₁₀ P(optimal) ("log P(opt)", matchless excluded because P_GBS(opt) = 0); the last two columns are the paired per-instance differences in one-sample mean ratio.

| family         | max-ent: mean     | max-ent: best-of-10 | max-ent: log P(opt) | succ. GBS marg.: mean | device ⟨n_i⟩: mean | degree: mean       | GBS − max-ent (mean ratio) | GBS − ⟨n_i⟩ (mean ratio) |
|----------------|-------------------|---------------------|---------------------|-----------------------|--------------------|--------------------|----------------------------|--------------------------|
| planted-block  | 0.87 [0.85, 0.89] | 0.85 [0.80, 0.89]   | 0.84 [0.78, 0.89]   | 0.67 [0.63, 0.70]     | 1.09 [1.06, 1.12]  | 0.69 [0.65, 0.73]  | 0.034 [0.032, 0.037]       | -0.024 [-0.030, -0.018]  |
| planted-clique | 0.79 [0.75, 0.83] | 0.75 [0.70, 0.80]   | 0.77 [0.72, 0.82]   | 0.61 [0.58, 0.64]     | 1.05 [0.99, 1.10]  | 0.59 [0.53, 0.64]  | 0.053 [0.049, 0.056]       | -0.013 [-0.028, 0.001]   |
| er16           | 0.68 [0.63, 0.72] | 0.68 [0.61, 0.73]   | 0.62 [0.57, 0.68]   | 0.52 [0.45, 0.58]     | 0.99 [0.91, 1.09]  | 0.60 [0.57, 0.63]  | 0.067 [0.058, 0.076]       | 0.002 [-0.018, 0.019]    |
| er12           | 0.52 [0.43, 0.60] | 0.55 [0.45, 0.66]   | 0.51 [0.43, 0.61]   | 0.44 [0.37, 0.51]     | 0.57 [0.50, 0.64]  | 0.40 [0.34, 0.46]  | 0.110 [0.099, 0.120]       | 0.097 [0.089, 0.105]     |
| named          | 0.21 [0.00, 0.39] | 0.23 [0.00, 0.42]   | 0.12 [0.00, 0.27]   | 0.17 [0.00, 0.32]     | 0.28 [0.00, 0.52]  | 0.20 [-0.00, 0.37] | 0.125 [0.105, 0.146]       | 0.114 [0.089, 0.139]     |
| matchless      | 0.42 [0.41, 0.42] | 0.26 [0.21, 0.32]   | —                   | 0.34 [0.33, 0.35]     | 0.64 [0.59, 0.70]  | 0.40 [0.39, 0.40]  | 0.142 [0.140, 0.145]       | 0.088 [0.074, 0.100]     |
| all            | 0.60 [0.53, 0.66] | 0.61 [0.54, 0.67]   | 0.63 [0.55, 0.70]   | 0.47 [0.42, 0.52]     | 0.79 [0.71, 0.87]  | 0.49 [0.44, 0.54]  | 0.090 [0.079, 0.101]       | 0.047 [0.030, 0.063]     |

The maximum-entropy control, which matches every single-vertex marginal of the GBS law to 10⁻¹¹ and nothing else, reproduces 0.60 [0.53, 0.66] of the gain pooled — 0.87 [0.85, 0.89] on planted blocks, 0.68 [0.63, 0.72] on er16, 0.21 [0.00, 0.39] on the named graphs. Successive sampling ∝ the same marginals reproduces less (0.47 [0.42, 0.52]) because it flattens them (its realised marginals miss the targets by up to 0.13). The O(n³) device-⟨n_i⟩ sampler is not marginal-matched — its weights are concentrated on the leading Takagi mode — and is the strongest cheap sampler: 0.79 [0.71, 0.87] of the gain pooled, ≥ 1 on planted blocks and cliques (it is *denser* than GBS there, paired difference -0.024 [-0.030, -0.018] on planted-block), tied on er16, 0.28 [0.00, 0.52] on the named graphs.

### 5.4 Equal budgets: samplers against local search

Expected best ratio after S samples or density evaluations, all 50 instances (`results/best_of_S.png` has the six families):

| S     | uniform              | max-ent              | device ⟨n_i⟩         | GBS PNR              | GBS PNR per shot     | GBS threshold        | LS random start      | LS GBS start         | LS greedy start      |
|-------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|
| 1     | 0.470 [0.444, 0.500] | 0.604 [0.580, 0.627] | 0.647 [0.625, 0.670] | 0.694 [0.675, 0.714] | 0.020 [0.014, 0.025] | 0.767 [0.752, 0.782] | 0.463 [0.435, 0.494] | 0.697 [0.675, 0.718] | 0.968 [0.951, 0.984] |
| 3     | 0.598 [0.572, 0.626] | 0.725 [0.701, 0.750] | 0.774 [0.753, 0.794] | 0.808 [0.790, 0.828] | 0.056 [0.041, 0.072] | 0.887 [0.878, 0.897] | 0.561 [0.533, 0.591] | 0.728 [0.707, 0.750] | 0.968 [0.951, 0.984] |
| 10    | 0.706 [0.681, 0.732] | 0.820 [0.796, 0.844] | 0.868 [0.851, 0.886] | 0.893 [0.874, 0.912] | 0.159 [0.121, 0.201] | 0.965 [0.957, 0.972] | 0.727 [0.701, 0.755] | 0.810 [0.788, 0.831] | 0.968 [0.951, 0.984] |
| 30    | 0.786 [0.763, 0.809] | 0.883 [0.861, 0.905] | 0.926 [0.912, 0.941] | 0.946 [0.930, 0.962] | 0.338 [0.273, 0.405] | 0.993 [0.990, 0.996] | 0.883 [0.868, 0.899] | 0.908 [0.893, 0.922] | 0.968 [0.951, 0.984] |
| 100   | 0.856 [0.837, 0.876] | 0.934 [0.915, 0.953] | 0.970 [0.959, 0.980] | 0.973 [0.956, 0.987] | 0.577 [0.506, 0.648] | 1.000 [0.999, 1.000] | 0.980 [0.972, 0.986] | 0.981 [0.974, 0.988] | 0.984 [0.974, 0.992] |
| 300   | 0.907 [0.891, 0.925] | 0.963 [0.946, 0.978] | 0.990 [0.983, 0.996] | 0.977 [0.961, 0.991] | 0.764 [0.716, 0.813] | 1.000                | 0.998 [0.996, 0.999] | 0.997 [0.996, 0.999] | 0.997 [0.995, 0.999] |
| 1000  | 0.952 [0.939, 0.965] | 0.984 [0.976, 0.992] | 0.997 [0.992, 1.000] | 0.978 [0.962, 0.991] | 0.896 [0.874, 0.920] | 1.000                | 1.000                | 1.000                | 1.000                |
| 3000  | 0.977 [0.970, 0.985] | 0.997 [0.995, 0.999] | 0.999 [0.998, 1.000] | 0.978 [0.962, 0.991] | 0.946 [0.929, 0.961] | 1.000                | 1.000                | 1.000                | 1.000                |
| 10000 | 0.994 [0.990, 0.997] | 1.000                | 1.000                | 0.978 [0.962, 0.991] | 0.967 [0.951, 0.981] | 1.000                | 1.000                | 1.000                | 1.000                |

Paired differences over all 50 instances (GBS PNR minus the column arm, best ratio at equal S):

| S     | GBS − LS random start   | GBS − LS greedy start   | GBS − device ⟨n_i⟩      |
|-------|-------------------------|-------------------------|-------------------------|
| 1     | 0.231 [0.212, 0.248]    | -0.274 [-0.294, -0.254] | 0.047 [0.030, 0.063]    |
| 3     | 0.247 [0.228, 0.266]    | -0.160 [-0.175, -0.143] | 0.035 [0.021, 0.049]    |
| 10    | 0.166 [0.147, 0.184]    | -0.075 [-0.087, -0.062] | 0.025 [0.012, 0.038]    |
| 30    | 0.063 [0.049, 0.078]    | -0.022 [-0.032, -0.010] | 0.020 [0.008, 0.032]    |
| 100   | -0.007 [-0.017, 0.003]  | -0.011 [-0.021, -0.002] | 0.003 [-0.012, 0.017]   |
| 300   | -0.020 [-0.036, -0.007] | -0.020 [-0.035, -0.007] | -0.013 [-0.030, 0.002]  |
| 1000  | -0.022 [-0.038, -0.009] | -0.022 [-0.038, -0.009] | -0.019 [-0.036, -0.005] |
| 3000  | -0.022 [-0.038, -0.009] | -0.022 [-0.038, -0.009] | -0.022 [-0.038, -0.008] |
| 10000 | -0.022 [-0.038, -0.009] | -0.022 [-0.038, -0.009] | -0.022 [-0.038, -0.009] |

Per family:

| family         | GBS − LS random, S=10 | GBS − LS random, S=100  | GBS − LS greedy, S=1    | GBS − LS greedy, S=10   | GBS − LS greedy, S=100  |
|----------------|-----------------------|-------------------------|-------------------------|-------------------------|-------------------------|
| planted-block  | 0.224 [0.209, 0.241]  | 0.004 [-0.001, 0.010]   | -0.285 [-0.308, -0.262] | -0.092 [-0.111, -0.076] | -0.007 [-0.010, -0.004] |
| planted-clique | 0.255 [0.230, 0.282]  | -0.000 [-0.002, 0.001]  | -0.366 [-0.389, -0.342] | -0.107 [-0.123, -0.091] | -0.003 [-0.005, -0.001] |
| er16           | 0.169 [0.152, 0.184]  | 0.009 [0.002, 0.016]    | -0.250 [-0.293, -0.204] | -0.065 [-0.101, -0.023] | -0.000 [-0.018, 0.022]  |
| er12           | 0.127 [0.110, 0.148]  | 0.006 [0.001, 0.012]    | -0.284 [-0.314, -0.252] | -0.056 [-0.077, -0.033] | -0.000                  |
| named          | 0.090 [0.054, 0.131]  | 0.015 [-0.001, 0.034]   | -0.216 [-0.266, -0.157] | -0.039 [-0.072, -0.005] | 0.006 [-0.006, 0.025]   |
| matchless      | 0.149 [0.124, 0.175]  | -0.080 [-0.099, -0.064] | -0.260 [-0.285, -0.224] | -0.100 [-0.120, -0.080] | -0.069 [-0.088, -0.053] |
| all            | 0.166 [0.147, 0.184]  | -0.007 [-0.017, 0.003]  | -0.274 [-0.294, -0.254] | -0.075 [-0.087, -0.062] | -0.011 [-0.021, -0.002] |

P(the optimum is found within S samples / evaluations), all instances:

| S     | uniform           | max-ent           | device ⟨n_i⟩      | GBS PNR           | GBS threshold     | LS random         | LS GBS start      | LS greedy start   |
|-------|-------------------|-------------------|-------------------|-------------------|-------------------|-------------------|-------------------|-------------------|
| 1     | 0.01 [0.00, 0.02] | 0.02 [0.01, 0.04] | 0.04 [0.02, 0.05] | 0.06 [0.04, 0.09] | 0.15 [0.12, 0.19] | 0.01 [0.00, 0.02] | 0.06 [0.04, 0.09] | 0.78 [0.66, 0.88] |
| 3     | 0.03 [0.01, 0.06] | 0.06 [0.03, 0.09] | 0.10 [0.07, 0.13] | 0.15 [0.11, 0.20] | 0.36 [0.30, 0.41] | 0.02 [0.01, 0.05] | 0.08 [0.05, 0.12] | 0.78 [0.66, 0.88] |
| 10    | 0.06 [0.03, 0.10] | 0.15 [0.10, 0.21] | 0.25 [0.20, 0.31] | 0.34 [0.27, 0.42] | 0.70 [0.64, 0.76] | 0.11 [0.07, 0.16] | 0.19 [0.14, 0.25] | 0.78 [0.66, 0.88] |
| 30    | 0.12 [0.07, 0.17] | 0.30 [0.23, 0.38] | 0.49 [0.42, 0.57] | 0.58 [0.49, 0.67] | 0.93 [0.89, 0.95] | 0.36 [0.29, 0.43] | 0.44 [0.38, 0.52] | 0.78 [0.66, 0.88] |
| 100   | 0.25 [0.17, 0.34] | 0.55 [0.46, 0.64] | 0.78 [0.72, 0.85] | 0.78 [0.67, 0.88] | 1.00 [0.99, 1.00] | 0.84 [0.79, 0.89] | 0.85 [0.80, 0.90] | 0.88 [0.81, 0.94] |
| 300   | 0.41 [0.31, 0.52] | 0.75 [0.66, 0.84] | 0.93 [0.88, 0.97] | 0.83 [0.72, 0.93] | 1.00              | 0.98 [0.97, 0.99] | 0.98 [0.96, 0.99] | 0.98 [0.96, 0.99] |
| 1000  | 0.59 [0.49, 0.70] | 0.89 [0.83, 0.94] | 0.98 [0.95, 1.00] | 0.84 [0.72, 0.94] | 1.00              | 1.00              | 1.00              | 1.00              |
| 3000  | 0.76 [0.67, 0.84] | 0.97 [0.96, 0.99] | 1.00 [0.99, 1.00] | 0.84 [0.72, 0.94] | 1.00              | 1.00              | 1.00              | 1.00              |
| 10000 | 0.91 [0.86, 0.95] | 1.00              | 1.00              | 0.84 [0.72, 0.94] | 1.00              | 1.00              | 1.00              | 1.00              |

![best of S](results/best_of_S.png)

Below about 30 evaluations GBS samples beat local search from random starts (+0.166 [0.147, 0.184] at S = 10), because a climb needs tens of swap evaluations before it reaches dense sets; from S = 100 on local search ties or wins, and from S = 300 on it is ahead (-0.022 [-0.038, -0.009] at S = 1 000), mostly because GBS's best-of-S saturates below 1 on the matchless family (0.861, exactly the best set that has a perfect matching). Local search started from the greedy answer is ahead of GBS at every S ≤ 100 with CIs that exclude 0 (-0.274 [-0.294, -0.254] at S = 1, -0.075 [-0.087, -0.062] at S = 10, -0.011 [-0.021, -0.002] at S = 100) and is never behind. Seeding the restarts with GBS samples helps local search only while S ≤ 30 ("LS GBS start" vs "LS random start"). Counted per device shot rather than per usable sample, GBS PNR needs ~107 shots per usable sample and reaches 0.896 after 1 000 shots, below uniform's 0.952 after 1 000 classical draws (pooled; it stays below uniform at every S in the table).

### 5.5 Is Haf² a proxy for density? (proxy audit)

| family         | Spearman(Haf², edges), all k-sets | same, ≤ 1 swap from an optimum | argmax Haf² / OPT    | k-sets with no perfect matching | optimal sets with none |
|----------------|-----------------------------------|--------------------------------|----------------------|---------------------------------|------------------------|
| planted-block  | 0.61 [0.58, 0.65]                 | 0.88 [0.85, 0.92]              | 1.000                | 0.58 [0.46, 0.70]               | 0.00                   |
| planted-clique | 0.61 [0.57, 0.66]                 | 1.00                           | 1.000                | 0.60 [0.52, 0.68]               | 0.00                   |
| er16           | 0.58 [0.51, 0.64]                 | 0.75 [0.66, 0.83]              | 1.000                | 0.64 [0.55, 0.73]               | 0.01 [0.00, 0.04]      |
| er12           | 0.80 [0.77, 0.83]                 | 1.00                           | 1.000                | 0.46 [0.43, 0.48]               | 0.00                   |
| named          | 0.54 [0.46, 0.62]                 | 0.70 [0.60, 0.80]              | 0.971 [0.929, 1.000] | 0.59 [0.44, 0.73]               | 0.00                   |
| matchless      | 0.33 [0.32, 0.34]                 | —                              | 0.847 [0.806, 0.889] | 0.91 [0.91, 0.92]               | 1.00                   |
| all            | 0.58 [0.53, 0.62]                 | 0.86 [0.81, 0.90]              | 0.970 [0.950, 0.986] | 0.63 [0.57, 0.69]               | 0.16 [0.06, 0.28]      |

Haf(A_S)² ranks k-sets by edge count with Spearman 0.58 [0.53, 0.62] over all k-sets and 0.86 [0.81, 0.90] among the sets one swap away from an optimum, so near the optimum it orders better than globally — the opposite of the proxy failure in docs/04 §2 item 3 (matchless excluded: Haf = 0 all around its optima). The single most probable GBS set is optimal on every planted, clique and Erdős–Rényi instance, at 0.971 on the named graphs, and at 0.847 on the matchless graphs, whose optimal sets all have Haf = 0. Across all instances 63 % of k-subsets have no perfect matching and are never emitted.

### 5.6 Named graphs: where only higher-order structure is left

| graph             | n  | k | edges | OPT | # opt | uniform | degree | max-ent | GBS PNR | GBS thr. | P_GBS(opt)/P_unif | greedy |
|-------------------|----|---|-------|-----|-------|---------|--------|---------|---------|----------|-------------------|--------|
| petersen          | 10 | 6 | 15    | 6   | 70    | 0.833   | 0.833  | 0.833   | 0.924   | 0.956    | 1.8               | 1.000  |
| frucht            | 12 | 6 | 18    | 7   | 8     | 0.584   | 0.584  | 0.585   | 0.694   | 0.769    | 6.4               | 0.857  |
| chvatal           | 12 | 6 | 24    | 8   | 2     | 0.682   | 0.682  | 0.682   | 0.813   | 0.820    | 11.7              | 0.875  |
| icosahedron       | 12 | 6 | 30    | 10  | 12    | 0.682   | 0.682  | 0.682   | 0.771   | 0.817    | 8.3               | 1.000  |
| trunc-tetrahedron | 12 | 6 | 18    | 7   | 6     | 0.584   | 0.584  | 0.584   | 0.676   | 0.766    | 2.7               | 1.000  |
| krackhardt-kite   | 10 | 4 | 18    | 6   | 2     | 0.400   | 0.538  | 0.563   | 0.669   | 0.723    | 14.8              | 1.000  |
| heawood           | 14 | 6 | 21    | 6   | 28    | 0.577   | 0.577  | 0.577   | 0.780   | 0.821    | 17.2              | 1.000  |
| moebius-kantor    | 16 | 8 | 24    | 9   | 16    | 0.622   | 0.622  | 0.622   | 0.776   | 0.816    | 33.5              | 1.000  |
| hypercube-Q4      | 16 | 8 | 32    | 12  | 8     | 0.622   | 0.622  | 0.622   | 0.757   | 0.776    | 50.2              | 1.000  |
| florentine        | 15 | 6 | 20    | 7   | 22    | 0.408   | 0.585  | 0.578   | 0.717   | 0.789    | 24.8              | 1.000  |

Eight of the ten named graphs are regular (all but the Krackhardt kite and the Florentine network); on the six vertex-transitive ones every GBS marginal is k/n, so the degree, ⟨n_i⟩ and max-ent controls coincide with uniform (and nearly so on Frucht and Chvátal), and all of GBS's gain on these eight graphs is higher-order (e.g. Heawood 0.577 → 0.780, Möbius–Kantor 0.622 → 0.776) — the only family where the hafnian does something no first-moment sampler does. Greedy peeling is optimal on 8 of the 10 anyway.

### 5.7 The device: where the probability mass goes, collisions, squeezing and threshold detectors

At the default squeezing (⟨N⟩ = k):

| family         | c·s_max | P(N = k)             | P(collision-free, N = k) | collision share of N = k | mass outside the usable sector | shots per usable sample |
|----------------|---------|----------------------|--------------------------|--------------------------|--------------------------------|-------------------------|
| planted-block  | 0.94    | 0.067 [0.066, 0.068] | 0.0035 [0.0030, 0.0041]  | 0.95 [0.94, 0.96]        | 0.996 [0.996, 0.997]           | 303 [254, 368]          |
| planted-clique | 0.92    | 0.092 [0.090, 0.094] | 0.0181 [0.0161, 0.0200]  | 0.80 [0.79, 0.82]        | 0.982 [0.980, 0.984]           | 57 [50, 64]             |
| er16           | 0.93    | 0.082 [0.077, 0.087] | 0.0050 [0.0047, 0.0054]  | 0.94 [0.93, 0.94]        | 0.995 [0.995, 0.995]           | 201 [186, 216]          |
| er12           | 0.87    | 0.145 [0.140, 0.149] | 0.0859 [0.0835, 0.0882]  | 0.41 [0.40, 0.41]        | 0.914 [0.912, 0.916]           | 12 [11, 12]             |
| named          | 0.86    | 0.133 [0.123, 0.143] | 0.0273 [0.0190, 0.0400]  | 0.80 [0.72, 0.85]        | 0.973 [0.960, 0.981]           | 49 [34, 65]             |
| matchless      | 0.87    | 0.133 [0.132, 0.134] | 0.0310 [0.0302, 0.0318]  | 0.77 [0.76, 0.77]        | 0.969 [0.968, 0.970]           | 32 [32, 33]             |
| all            | 0.90    | 0.110 [0.101, 0.118] | 0.0284 [0.0208, 0.0369]  | 0.78 [0.72, 0.83]        | 0.972 [0.963, 0.979]           | 107 [77, 139]           |

Sweep of the squeezing scale, all instances:

| ⟨N⟩ / k | c·s_max | P(N = k)             | P(cf, N = k)            | collision share | shots / usable | PNR k-law TV vs ⟨N⟩ = k | P(k clicks)          | P(≥ k clicks)        | k clicks: mean ratio | ≥ k + shrink         | uniform + shrink     |
|---------|---------|----------------------|-------------------------|-----------------|----------------|-------------------------|----------------------|----------------------|----------------------|----------------------|----------------------|
| 0.25    | 0.66    | 0.042 [0.037, 0.046] | 0.0120 [0.0082, 0.0163] | 0.778           | 295            | 0.000                   | 0.019 [0.015, 0.023] | 0.030 [0.024, 0.036] | 0.732 [0.714, 0.750] | 0.771 [0.753, 0.789] | 0.531 [0.504, 0.561] |
| 0.5     | 0.80    | 0.087 [0.081, 0.094] | 0.0232 [0.0168, 0.0304] | 0.778           | 131            | 0.000                   | 0.051 [0.045, 0.057] | 0.109 [0.098, 0.120] | 0.749 [0.733, 0.766] | 0.812 [0.796, 0.829] | 0.573 [0.545, 0.603] |
| 1.0     | 0.90    | 0.110 [0.101, 0.118] | 0.0284 [0.0208, 0.0369] | 0.778           | 107            | 0.000                   | 0.084 [0.078, 0.090] | 0.272 [0.259, 0.286] | 0.767 [0.752, 0.782] | 0.859 [0.845, 0.873] | 0.630 [0.601, 0.659] |
| 2.0     | 0.95    | 0.095 [0.088, 0.102] | 0.0249 [0.0180, 0.0325] | 0.778           | 121            | 0.000                   | 0.089 [0.084, 0.095] | 0.464 [0.448, 0.479] | 0.779 [0.766, 0.793] | 0.900 [0.890, 0.911] | 0.691 [0.661, 0.721] |
| 4.0     | 0.98    | 0.071 [0.066, 0.076] | 0.0189 [0.0136, 0.0248] | 0.778           | 158            | 0.000                   | 0.074 [0.070, 0.079] | 0.621 [0.604, 0.638] | 0.786 [0.773, 0.800] | 0.930 [0.921, 0.939] | 0.746 [0.717, 0.775] |

![sensitivity](results/sensitivity.png)

The usable fraction peaks at ⟨N⟩ = k as derived in §2 (pooled 2.8 % [2.1, 3.7] of shots), and the collision share of the N = k sector is the same 0.778 at every c (as derived) — 94–95 % on the planted blocks and on er16 — so it cannot be tuned away: it is a property of the graph (a doubly occupied mode pairs with two of its neighbours, so every path u–v–w through a high-degree vertex contributes to the N = k sector, while a collision-free k-set needs a perfect matching). The PNR k-photon law itself is identical at every c (total-variation distance 0.000 from the default). Threshold detectors turn some of those collision events into usable k-click events and their law improves with squeezing:

| family         | P(k clicks)          | k clicks: mean ratio | threshold − PNR      | ≥ k clicks needing shrink | mean clicks given ≥ k | ≥ k + shrink         | uniform same size + shrink | difference           | P(opt) shrunk | P(opt) uniform + shrink |
|----------------|----------------------|----------------------|----------------------|---------------------------|-----------------------|----------------------|----------------------------|----------------------|---------------|-------------------------|
| planted-block  | 0.057 [0.056, 0.058] | 0.802 [0.784, 0.819] | 0.087 [0.079, 0.095] | 0.74 [0.73, 0.75]         | 9.9                   | 0.901 [0.889, 0.912] | 0.606 [0.586, 0.628]       | 0.295 [0.269, 0.318] | 4.1e-01       | 2.2e-02                 |
| planted-clique | 0.077 [0.073, 0.081] | 0.731 [0.715, 0.749] | 0.097 [0.076, 0.117] | 0.71 [0.69, 0.73]         | 7.7                   | 0.855 [0.844, 0.867] | 0.534 [0.494, 0.568]       | 0.321 [0.284, 0.364] | 4.4e-01       | 2.7e-02                 |
| er16           | 0.059 [0.056, 0.061] | 0.809 [0.785, 0.833] | 0.084 [0.062, 0.109] | 0.73 [0.71, 0.76]         | 9.9                   | 0.894 [0.873, 0.913] | 0.674 [0.639, 0.713]       | 0.220 [0.188, 0.254] | 3.6e-01       | 5.2e-02                 |
| er12           | 0.116 [0.113, 0.120] | 0.731 [0.703, 0.761] | 0.015 [0.012, 0.019] | 0.67 [0.66, 0.68]         | 5.9                   | 0.853 [0.827, 0.879] | 0.695 [0.672, 0.718]       | 0.158 [0.144, 0.173] | 4.4e-01       | 2.0e-01                 |
| named          | 0.092 [0.083, 0.102] | 0.805 [0.773, 0.845] | 0.048 [0.032, 0.063] | 0.67 [0.64, 0.69]         | 7.8                   | 0.879 [0.856, 0.908] | 0.751 [0.686, 0.817]       | 0.128 [0.083, 0.178] | 4.1e-01       | 2.2e-01                 |
| matchless      | 0.101 [0.100, 0.101] | 0.711 [0.708, 0.713] | 0.109 [0.103, 0.117] | 0.65 [0.65, 0.66]         | 7.5                   | 0.769 [0.764, 0.773] | 0.489 [0.481, 0.495]       | 0.280 [0.271, 0.291] | 3.0e-01       | 4.4e-02                 |
| all            | 0.084 [0.078, 0.090] | 0.767 [0.752, 0.782] | 0.072 [0.061, 0.083] | 0.70 [0.68, 0.71]         | 8.1                   | 0.859 [0.845, 0.873] | 0.630 [0.601, 0.659]       | 0.230 [0.205, 0.253] | 3.9e-01       | 9.9e-02                 |

Exactly-k-click threshold samples are denser than PNR samples (0.072 [0.061, 0.083] pooled) and find the matchless optimum (P(opt) ≈ 0.23–0.30 per sample), because a hub carrying two photons clicks once. With ≥ k clicks shrunk greedily to k (Arrazola–Bromley / Bromley et al. resizing), the ratio is 0.859; the same shrink applied to uniform random vertex sets of the same size distribution reaches 0.630 (from 0.470 unshrunk), so of the 0.389 total improvement over a uniform k-set, 0.160 is the classical shrink and 0.230 is the GBS sample — and the uniform+shrink control itself rises from 0.531 to 0.746 between ⟨N⟩ = k/4 and 4k (sweep table) because larger click sets make the shrink closer to plain greedy peeling.

### 5.8 Wall-clock

Hafnian and GBS-distribution cost [s] vs number of modes n (power-trace and subset DP on G(n, 0.5), matching enumeration on K_n, PNR and threshold laws on G(n, 0.3); one run each, best of 3 for the power-trace up to n = 24):

| n  | one Haf, matching enumeration | one Haf, power-trace | all 2^n principal Haf (subset DP) | all PNR collision-free P(S) | all 2^n click P(S) |
|----|-------------------------------|----------------------|-----------------------------------|-----------------------------|--------------------|
| 4  | 0.0000                        | 0.0001               | —                                 | —                           | —                  |
| 6  | 0.0000                        | 0.0002               | —                                 | —                           | —                  |
| 8  | 0.0001                        | 0.0003               | 0.0003                            | 0.0004                      | 0.0008             |
| 10 | 0.0014                        | 0.0006               | 0.0005                            | 0.0006                      | 0.0017             |
| 12 | 0.0170                        | 0.0015               | 0.0008                            | 0.0025                      | 0.0074             |
| 14 | 0.3454                        | 0.0047               | 0.0017                            | 0.0020                      | 0.0352             |
| 16 | —                             | 0.0083               | 0.0052                            | 0.0130                      | 0.2735             |
| 18 | —                             | 0.0197               | 0.0210                            | 0.0352                      | 1.46               |
| 20 | —                             | 0.0602               | 0.1277                            | —                           | —                  |
| 22 | —                             | 0.1614               | 0.5252                            | —                           | —                  |
| 24 | —                             | 0.2938               | —                                 | —                           | —                  |
| 26 | —                             | 0.9874               | —                                 | —                           | —                  |
| 28 | —                             | 2.24                 | —                                 | —                           | —                  |

Exact densest-8-subgraph on one G(n, 0.3) per n:

| n  | C(n, 8)         | ILP edges | ILP status           | ILP s | enum. s | greedy edges | greedy ms | LS 10k edges | LS 10k s |
|----|-----------------|-----------|----------------------|-------|---------|--------------|-----------|--------------|----------|
| 16 | 12 870          | 14        | optimal              | 0.13  | 0.01    | 14           | 0.09      | 14           | 0.01     |
| 20 | 125 970         | 17        | optimal              | 0.28  | 0.07    | 17           | 0.14      | 17           | 0.01     |
| 24 | 735 471         | 18        | optimal              | 1.34  | 0.55    | 18           | 0.10      | 18           | 0.01     |
| 28 | 3 108 105       | 21        | optimal              | 4.90  | 3.23    | 20           | 0.11      | 21           | 0.01     |
| 32 | 10 518 300      | 22        | optimal              | 8.25  | —       | 20           | 0.60      | 22           | 0.01     |
| 40 | 76 904 685      | 21        | optimal              | 29.55 | —       | 21           | 0.28      | 21           | 0.01     |
| 48 | 377 348 994     | 23        | optimal              | 44.31 | —       | 21           | 0.38      | 23           | 0.01     |
| 64 | 4 426 165 368   | 24        | time limit, bound 27 | 60.06 | —       | 23           | 1.06      | 23           | 0.01     |
| 80 | 28 987 537 150  | 23        | time limit, bound 28 | 60.02 | —       | 22           | 0.43      | 25           | 0.01     |
| 96 | 132 601 016 340 | 25        | time limit, bound 28 | 60.03 | —       | 24           | 1.32      | 25           | 0.01     |

![timing](results/timing.png)

The single power-trace hafnian grows by ×2.4 per two modes (2^{n/2}·n³) and takes 2.24 s at n = 28; the subset DP produces all 2ⁿ principal hafnians — i.e. the whole collision-free PNR law — in 0.0052 s at n = 16 and 0.53 s at n = 22; all 2ⁿ threshold click probabilities need 2ⁿ determinants (0.27 s at n = 16, 1.46 s at n = 18). Per instance the PNR law costs 5.4 ms on average over n = 10–16 (9.2 ms at n = 16), the threshold law 105 ms (183 ms at n = 16), a table lookup per GBS sample 0.13 µs, one degree-proportional sample (pure Python loop) 49 µs, one local-search evaluation 1.3 µs and greedy peeling 71 µs. Enumeration of all k-subsets, which already *is* the exact densest-k-subgraph solver, costs ≤ 5.6 ms at n = 16. The ILP proves optimality up to n = 48 (44 s); at n ≥ 64 it stops at the 60 s limit with dual bounds of 27–28 edges (28 = C(8, 2) is trivial) against incumbents of 23–25, while local search from the greedy start reaches 23 (ILP 24), 25 (ILP 23), 25 (ILP 25) edges at n = 64, 80, 96 in ≤ 0.01 s.

## 6. Discussion & limitations

1. **GBS is a better-than-uniform dense-subgraph sampler, and most of the reason is first-order.** A single PNR sample is 0.224 [0.207, 0.240] denser than a uniform k-set and β ≈ 6.1. A sampler that knows only GBS's single-vertex marginals gets 0.60 [0.53, 0.66] of that, and a sampler that knows only the device's mean photon numbers — computable in O(n³) from the same Takagi decomposition the device needs to be programmed at all — gets 0.79 [0.71, 0.87]; on planted blocks and cliques it is denser than GBS itself. What first moments cannot reproduce is the regular-graph case (the eight regular named graphs, where every first-moment control equals uniform), where the hafnian's preference for sets with many perfect matchings is the only signal: that is the one place the quantum distribution carries information a cheap sampler lacks, and it is also where greedy peeling is already optimal on 8 of 10 graphs.
2. **At equal evaluations local search is the referee, and greedy peeling is most of it.** Greedy peeling (one answer, ~0.1 ms) is optimal on 78 % of the instances; local search from it is ahead of GBS at every S ≤ 100 and never behind; from random starts it loses to GBS only while the budget is too small for one climb (S ≤ 30). Using GBS samples as local-search seeds (the hybrid of Arrazola & Bromley and Bromley et al.) gains nothing beyond S ≈ 30. No arm beats "greedy, then local search" at any budget in this study.
3. **The hafnian has a blind spot.** Pure-state PNR GBS can only emit sets with a perfect matching (and only even k). On the matchless family every densest 6-set is a star-like hub-and-leaves set with Haf = 0, so GBS's best-of-10 000 stays at 0.861 while uniform sampling reaches 1.000; 63 % of all k-subsets in the study are unreachable. Threshold detectors remove the blind spot (a doubly occupied hub clicks once) and are uniformly denser than PNR — at the price of a law that depends on the squeezing.
4. **The device wastes almost everything, structurally.** At the rate-optimal ⟨N⟩ = k only 2.8 % [2.1, 3.7] of shots are usable k-photon collision-free events (1 in 107 shots on average, 1 in 303 on the planted blocks); the collision share of the N = k sector is a property of the graph and is identical at every squeezing. Per device shot, pooled over all instances, GBS stays below classical uniform sampling at every budget in the table (S ≤ 10 000). At a 1 MHz shot rate a usable sample would cost ~107 µs — the same order as the pure-Python degree sampler (≈ 49 µs) and slower than an LS evaluation (1.3 µs).
5. **Repair is a solver here too** (docs/04 §2 item 8). Shrinking ≥ k-click samples greedily is the standard post-processing; it lifts uniform random sets from 0.470 to 0.630, i.e. 41 % of the threshold+shrink pipeline's gain over uniform is the classical shrink, and the share grows with squeezing because a larger click set leaves more of the work to greedy peeling.
6. **Simulability and scale.** Everything here is an exact classical computation: the whole PNR law costs 9.2 ms at n = 16 and 0.53 s at n = 22, and the enumeration that produces it already solves densest-k-subgraph exactly. At device scale (n ≳ 100 modes) the law is out of reach of exact emulation (the power-trace hafnian alone grows ×2.4 per two modes), but the classical side does not need it: greedy peeling and local search run in milliseconds at any n here, and the ILP proves optimality up to n = 48. A scaling claim would need GBS samples to beat greedy + local search, or at least the ⟨n_i⟩ sampler, at a size where those are not optimal — nothing at n ≤ 16 points that way: the ⟨n_i⟩ sampler's share is largest on the graphs with the most planted structure, which is the case dense-subgraph search is for.
7. **Limitations.** Lossless, perfectly indistinguishable pure state; real devices are mixed (the probability of S becomes the hafnian of a lossy 2n × 2n kernel instead of |Haf(B_S)|²), which flattens the law towards its low-order marginals — exactly the regime the classical-simulation papers exploit — so these GBS numbers are an upper bound for hardware. One encoding (B = c·Adj; no diagonal weighting or variational GBS); threshold detectors at one squeezing except in the sweep; n ≤ 16 and small synthetic families (the named graphs are one instance each); β depends on the chosen model family (the OLS variant in results.json is tail-dominated); local search is a plain first-improvement swap search without tuning; the ILP scan uses one G(n, 0.3) graph per n.

## 7. Reproduce

```
cd experiments/55-gbs-dense-subgraph
uv sync
uv run pytest -q                      # 34 tests, ≈ 25 s (includes the --quick smoke run)
uv run python run.py --quick          # ≈ 23 s
uv run python run.py                  # ≈ 8 min under load (465 s measured)
uv run python -m gbs_subgraph.report results/results.json   # re-renders the §5 tables
```

## References

- Hamilton, C. S., Kruse, R., Sansoni, L., Barkhofen, S., Silberhorn, C., Jex, I. "Gaussian boson sampling", Phys. Rev. Lett. 119, 170501 (2017), arXiv:1612.01199.
- Kruse, R., Hamilton, C. S., Sansoni, L., Barkhofen, S., Silberhorn, C., Jex, I. "Detailed study of Gaussian boson sampling", Phys. Rev. A 100, 032326 (2019).
- Brádler, K., Dallaire-Demers, P.-L., Rebentrost, P., Su, D., Weedbrook, C. "Gaussian boson sampling for perfect matchings of arbitrary graphs", Phys. Rev. A 98, 032310 (2018), arXiv:1712.06729.
- Arrazola, J. M., Bromley, T. R. "Using Gaussian boson sampling to find dense subgraphs", Phys. Rev. Lett. 121, 030503 (2018), arXiv:1803.10730.
- Bromley, T. R. et al. "Applications of near-term photonic quantum computers: software and algorithms", Quantum Sci. Technol. 5, 034010 (2020), arXiv:1912.07634.
- Sempere-Llagostera, S., Patel, R. B., Walmsley, I. A., Kolthammer, W. S. "Experimentally finding dense subgraphs using a time-bin encoded Gaussian boson sampling device", Phys. Rev. X 12, 031045 (2022).
- Quesada, N., Arrazola, J. M., Killoran, N. "Gaussian boson sampling using threshold detectors", Phys. Rev. A 98, 062322 (2018).
- Björklund, A., Gupt, B., Quesada, N. "A faster hafnian formula for complex matrices and its benchmarking on a supercomputer", ACM J. Exp. Algorithmics 24 (2019).
- Zhong, H.-S. et al. "Quantum computational advantage using photons", Science 370, 1460 (2020).
- Madsen, L. S. et al. "Quantum computational advantage with a programmable photonic processor", Nature 606, 75 (2022).
- Villalonga, B. et al. "Efficient approximation of experimental Gaussian boson sampling", arXiv:2109.11525 (2021).
- Oh, C., Liu, M., Alexeev, Y., Fefferman, B., Jiang, L. "Classical algorithm for simulating experimental Gaussian boson sampling", Nature Physics (2024), arXiv:2306.03709.
- Oh, C., Fefferman, B., Jiang, L., Quesada, N. "Quantum-inspired classical algorithm for graph problems by Gaussian boson sampling", PRX Quantum (2024) — cited from memory.
- Asahiro, Y., Iwama, K., Tamaki, H., Tokuyama, T. "Greedily finding a dense subgraph", J. Algorithms 34, 203–221 (2000).
- Feige, U., Peleg, D., Kortsarz, G. "The dense k-subgraph problem", Algorithmica 29, 410–421 (2001).
- Chen, X.-H., Dempster, A. P., Liu, J. S. "Weighted finite population sampling to maximize entropy", Biometrika 81, 457–469 (1994) (conditional-Poisson sampling).
- Padgett, J. F., Ansell, C. K. "Robust action and the rise of the Medici, 1400–1434", Am. J. Sociol. 98, 1259–1319 (1993) (Florentine marriage network, as shipped with networkx).
- Huangfu, Q., Hall, J. A. J. "Parallelizing the dual revised simplex method", Math. Prog. Comp. 10, 119–142 (2018) (HiGHS).
