# Quantum Betti-number estimation for cycle detection in software dependency graphs: the Lloyd–Garnerone–Zanardi algorithm on the simplex register at ≤ 10 vertices, versus Ripser-style classical computation

**Abstract.** Quantum topological data analysis (TDA) is always demonstrated on synthetic point clouds, where the Betti numbers have no operational meaning. Software dependency graphs do have one: β₀ of the clique complex is the number of disconnected packages and β₁ counts the independent circular dependencies that *no single module mediates* (cycles not filled by triangles). We build the clique complex, the boundary operators and the combinatorial Laplacians Δ_k of 17 graphs (8 hand-written or seeded dependency graphs with 6–10 modules, 9 validation graphs with textbook Betti numbers), construct the Lloyd–Garnerone–Zanardi Dirac operator B = ∂ + ∂ᵀ as a dense 2ⁿ × 2ⁿ matrix on the n-qubit simplex register, verify that its weight-(k+1) block reproduces Δ_k exactly and that its off-weight blocks are identically zero (max entry 0.0), and run the LGZ estimator as a gate-level quantum phase estimation on the joint 2^m × 2ⁿ statevector (up to 131 072 amplitudes) for m ∈ {3, 5, 7} ancillas and S ∈ {64, 256, 1024} runs. Three results. (1) The estimator's accuracy is governed by the spectral gap, not by S: at m = 3 the mean |β̂₁ − β₁| stops improving at 0.229 because 41 % of the instances have λ_min(Δ₁) below the phase resolution Λ/2³, and the measured floor equals the analytic QPE leakage to 10⁻⁹; λ_min ranges over [0.359, 5.0] here and needs m = 1–5 ancillas (mean 3.06) *just to resolve*, before any accuracy budget. (2) At m ≥ 5 the error is pure shot noise and the estimate is of β_k/n_k, not β_k, so the median S for a ±0.5 interval on β₁ is 62 and the worst instance needs 999 runs — 130 048 controlled-e^{iΔt} applications at m = 7, S = 1024, for a mean error of 0.054. (3) The dequantised competitor — a Jackson-damped Chebyshev step filter of degree 4–32 with Hutchinson trace estimation, the classical form of NISQ-TDA — reaches a *lower* error (0.041) with 6× fewer operator applications (21 685 matvecs), and exact integer rank computation returns the Betti numbers with zero error in 0.086 ms per graph. The engineering finding is independent of the quantum question: β₁ equals the classical cycle-basis size on only 1 of 8 dependency graphs (Pearson r = 0.816), because on average 2.6 independent cycles per graph are filled by triangles, and a degree-preserving rewiring control leaves 7 of 8 β₁ values inside the null range.

## 1. Background & gap

Lloyd, Garnerone and Zanardi (LGZ, Nat. Commun. 7, 10138 (2016), [arXiv:1408.3106](https://arxiv.org/abs/1408.3106)) gave an algorithm that estimates Betti numbers of a simplicial complex on n points using an n-qubit "simplex register", Grover-style preparation of the uniform mixture over k-simplices, and quantum phase estimation of the combinatorial Laplacian; they claimed an exponential speedup over classical persistent-homology software. The claim has been narrowed ever since. Gyurik, Cade and Dunjko ([arXiv:2005.02607](https://arxiv.org/abs/2005.02607)) showed the algorithm estimates the *normalised* Betti number β_k/n_k to additive error and identified DQC1-hardness as the right complexity statement; Hayakawa ([arXiv:2111.00433](https://arxiv.org/abs/2111.00433)) and Berry et al. ([arXiv:2209.13581](https://arxiv.org/abs/2209.13581)) improved the clique-finding and the block-encoding; McArdle, Gilyén and Berta ([arXiv:2209.12887](https://arxiv.org/abs/2209.12887)) removed the need for the full 2ⁿ register; Akhalwaya et al. ([arXiv:2209.09371](https://arxiv.org/abs/2209.09371), NISQ-TDA) replaced QPE by a stochastic rank estimator; Schmidhuber and Lloyd ([arXiv:2209.14286](https://arxiv.org/abs/2209.14286)) established that the speedup survives only in a regime of clique-dense complexes with a good spectral gap; and the classical estimator of [arXiv:2211.09618](https://arxiv.org/abs/2211.09618) dequantised the NISQ-TDA primitive outright. Recent hybrid work ([arXiv:2508.01516](https://arxiv.org/abs/2508.01516), [arXiv:2506.01432](https://arxiv.org/abs/2506.01432), [arXiv:2508.19943](https://arxiv.org/abs/2508.19943), [arXiv:2509.22372](https://arxiv.org/abs/2509.22372)) continues in the same direction.

Every one of these papers is demonstrated on random or synthetic point clouds, where a Betti number is an end in itself. Software dependency graphs — module import graphs, package graphs, service call graphs — are the opposite: their 1-cycles are *the* object software engineering cares about (Martin's Acyclic Dependencies Principle; `pylint`'s cyclic-import, `madge`, `import-linter`, `go list` all report them), and their clique complexes carry an interpretation that the usual cycle-counting tools do not give. A 3-module circular import `a → b → c → a` is a *triangle*: in the clique complex it is filled, and it contributes nothing to β₁. What survives in β₁ is exactly the circular dependency of length ≥ 4 with no chord — a cycle that no single module mediates, the kind that cannot be broken by extracting one shared module. Nobody has computed Betti numbers of dependency graphs at all, quantum or classical. This experiment does both, and asks what the quantum arm would cost.

## 2. Problem formulation

**Clique (flag) complex** (`complex.py`). For an undirected graph G on vertices 0 … n−1, the k-simplices are the (k+1)-cliques; `nx.enumerate_all_cliques` enumerates them all (≤ 2ⁿ − 1 = 1023 at n = 10). The boundary operator is

    ∂_k [v₀ … v_k] = Σ_i (−1)^i [v₀ … v̂_i … v_k],    ∂_k : C_k → C_{k−1},

a dense (n_{k−1} × n_k) integer matrix, with ∂₀ the zero map (unreduced homology, so β₀ = number of connected components). The combinatorial (Hodge) Laplacian on C_k is

    Δ_k = ∂_kᵀ ∂_k + ∂_{k+1} ∂_{k+1}ᵀ,    β_k = dim ker Δ_k    (Eckmann 1944),

and the ground truth is computed by exact integer rank, β_k = n_k − rank ∂_k − rank ∂_{k+1}. Both routes (`method="rank"`, `method="kernel"`) are computed and asserted equal in the tests, as is the Euler identity Σ_k (−1)^k n_k = Σ_k (−1)^k β_k over the *whole* complex (all 17 graphs).

**Why undirected.** The clique complex is defined for an undirected graph. Directed flag complexes (Lütgehetmann et al., [arXiv:1906.10458](https://arxiv.org/abs/1906.10458)) keep the direction but change the boundary operator; they are out of scope. We therefore take the underlying undirected graph and keep the digraph only to report the classical directed diagnostics (strongly connected components, mutual imports). §6 quantifies what this discards.

**LGZ simplex register** (`lgz.py`). n qubits for n vertices; the basis state |x⟩ of Hamming weight k+1 is the k-simplex whose vertices are the positions of the 1s (qubit 0 = most significant bit, qcore's convention). The boundary acts as

    ∂ |x⟩ = Σ_i (−1)^{rank(v_i, x)} |x \ {v_i}⟩,

restricted by a projector P onto bitstrings that are cliques of G (in LGZ this is a Grover-style membership test; here the columns are simply enumerated). The Dirac operator is B = P(∂ + ∂ᵀ)P, a real symmetric 2ⁿ × 2ⁿ matrix, and B² = ∂∂ᵀ + ∂ᵀ∂ is block-diagonal in Hamming weight with the weight-(k+1) block equal to Δ_k. Hence β_k = number of zero eigenvalues of B² on the weight-(k+1) sector, which is what LGZ estimates.

**Phase convention.** With Λ = n + 1 and t = 2π/Λ, the unitary U = e^{iΔ_k t} gives an eigenvalue λ the phase φ = λ/Λ ∈ [0, 1). Λ = n + 1 is a rigorous a-priori bound: every eigenvalue of a combinatorial Laplacian on n vertices is ≤ n (Duval–Reiner), asserted for all instances in the tests. An exact zero eigenvalue then reads phase 0 with probability 1, so with the maximally mixed input ρ_k over the n_k simplices,

    E[fraction of runs reading 0] = β_k/n_k + (1/n_k) Σ_{λ≠0} Fejér(2^m λ/Λ),   Fejér(z) = sin²(πz)/(2^m sin(πz/2^m))²,

and the required resolution is 2^{−m} ≤ λ_min/Λ, i.e. m_req = ⌈log₂(Λ/λ_min)⌉.

## 3. Method

- **Classical exact arm** (`classical.py`): enumerate the complex, build ∂_k, take integer ranks, time both separately (5 repeats). Cross-checks: β₀ vs `nx.number_connected_components`, the Euler identity, ∂_{k−1}∂_k = 0, Δ_k symmetric PSD.
- **LGZ / QPE arm** (`lgz.py`): the textbook QPE circuit, simulated gate by gate on the joint (2^m × 2ⁿ) statevector — Hadamard layer on the m ancillas, then m controlled-U^{2^j} (ancilla a controls U^{2^{m−1−a}}), then the inverse QFT applied as its own gate sequence (swaps, controlled phases, Hadamards; validated against the inverse-DFT matrix in the tests), then the ancilla measurement. The S runs of the algorithm are simulated by drawing a uniformly random k-simplex basis state (one sample of ρ_k) and a Bernoulli outcome from that state's exact P(phase = 0); 20 independent repeats of the whole S-run experiment give the bootstrap CI.
  - **Deviation from the qcore backend API** (same as experiment 19 §3): e^{iΔt} is not a Pauli sum, so it is applied as a *dense matrix* on the register — no Trotterisation, no block-encoding, no Grover membership test. Everything else is gate-level. qcore's backend is used only for a consistency check of the QPE input state (X gates preparing a simplex on the register + Hadamards on the ancillas), which agrees with the numpy construction to 1.67 × 10⁻¹⁶ on `aer`.
  - **Simulation shortcut** (exact, asserted in tests): since B² is block-diagonal in Hamming weight and P keeps the state inside the complex, propagating the weight-(k+1) block is identical to propagating the full 2ⁿ register. The full-register run is performed once per run on the largest dependency graph and compared: max |ΔP| = 9.7 × 10⁻¹⁵ over 131 072 amplitudes.
- **Stochastic rank arm** (`stochastic.py`): β_k = Tr f(Δ_k) with f the indicator of the eigenvalue 0, approximated by a Jackson-damped Chebyshev expansion of the step at λ_min/2 (degree chosen as the smallest power of two on a grid whose *deterministic* filter trace is within 0.1 of β_k) and Hutchinson's estimator with S Rademacher probes. This is the primitive NISQ-TDA evaluates on a quantum circuit ([arXiv:2209.09371](https://arxiv.org/abs/2209.09371)) in the classical form of [arXiv:2211.09618](https://arxiv.org/abs/2211.09618). Cost: S·degree matrix–vector products.
- **Engineering baselines** (`classical.py:cycle_diagnostics`): cycle-basis size (= circuit rank m − n + c), non-trivial strongly connected components of the digraph, mutual imports, triangle count.
- **Structure-removing control** (docs/04 §5 item 7): 30 degree-preserving double-edge-swap rewirings and 30 G(n, m) draws per dependency graph; β₁ of each control complex.

## 4. Experimental setup

| item | value |
|---|---|
| graphs | 17: 8 dependency (n = 6–10), 9 validation (n = 4–8) |
| dependency graphs | Django-app layout, `a→b→c→a` circular import + a 4-module cycle, microservice call graph, two split packages, 4 seeded layered DAGs with injected back-edges (n = 6, 8, 10, 10) |
| validation graphs | C₄, C₅, C₆, K₄, K₅, bowtie (two triangles sharing a vertex), wheel W₇, octahedron, two disjoint C₄ |
| k | 0, 1, 2 |
| register | n qubits (2ⁿ ≤ 1024); ancillas m ∈ {3, 5, 7} → joint state up to 131 072 amplitudes |
| Λ, t | n + 1, 2π/Λ |
| S | 64, 256, 1024, with 20 independent repeats each (bootstrap CI, 2000 resamples) |
| Chebyshev filter | threshold λ_min/2, degree = smallest power of two on {4 … 2048} with deterministic bias ≤ 0.1 |
| controls | 30 rewirings + 30 G(n, m) per dependency graph |
| backend | numpy statevector (this file); qcore `aer` for the input-state consistency check |
| seed | 0 (`--seed`) |
| hardware | Apple Silicon laptop, Python 3.13.5, macOS arm64 |
| wall-clock, full run | 11.3 s |
| wall-clock, `--quick` (10 graphs, n ≤ 7, m ≤ 5, S ≤ 256, 10 repeats) | 3.8 s |

## 5. Results

All numbers below are from `results/results.json`.

### 5.1 Exact Betti numbers and what they mean for a dependency graph

Every validation graph reproduces its documented Betti numbers (9/9) and the Euler identity Σ(−1)^k n_k = Σ(−1)^k β_k holds on all 17 complexes.

| graph | n | E | (n₀, n₁, n₂) | (β₀, β₁, β₂) | cycle basis | non-trivial SCC | mutual imports | triangles | λ_min(Δ₁) | m_req | rewired β₁ (mean ± sd) | z |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dep_django_app | 7 | 9 | 7, 9, 2 | 1, 1, 0 | 3 | 1 | 0 | 2 | 0.847 | 4 | 1.23 ± 0.82 | −0.29 |
| dep_circular_import | 7 | 8 | 7, 8, 1 | 1, 1, 0 | 2 | 2 | 0 | 1 | 0.359 | 5 | 1.43 ± 0.57 | −0.76 |
| dep_microservices | 8 | 9 | 8, 9, 0 | 1, 2, 0 | 2 | 1 | 1 | 0 | 0.586 | 4 | 1.00 ± 0.45 | +2.20 |
| dep_split_packages | 6 | 6 | 6, 6, 2 | 2, 0, 0 | 2 | 2 | 1 | 2 | 3.000 | 2 | 0.83 ± 0.38 | −2.20 |
| dep_layered_n6_s0 | 6 | 8 | 6, 8, 3 | 1, 0, 0 | 3 | 1 | 0 | 3 | 0.885 | 3 | 0.00 ± 0.00 | — |
| dep_layered_n8_s0 | 8 | 13 | 8, 13, 4 | 1, 2, 0 | 6 | 0 | 0 | 4 | 0.957 | 4 | 0.60 ± 0.67 | +2.08 |
| dep_layered_n10_s0 | 10 | 18 | 10, 18, 4 | 1, 5, 0 | 9 | 1 | 0 | 4 | 1.271 | 4 | 2.13 ± 0.97 | +2.95 |
| dep_layered_n10_s1 | 10 | 16 | 10, 16, 5 | 1, 2, 0 | 7 | 0 | 0 | 5 | 0.899 | 4 | 0.90 ± 0.99 | +1.11 |

The interpretation is visible in the table and in `results/dependency_graph_gallery.png`:

- **β₁ is not the number of circular dependencies.** It equals the cycle-basis size on 1 of 8 dependency graphs (12.5 %); the Pearson correlation is r = 0.816 and on average **2.625 independent cycles per graph are filled by triangles**. `dep_layered_n6_s0` has a cycle basis of 3 and β₁ = 0: every circular dependency there is a 3-module cycle, i.e. a triangle, which a single mediating module can break. `dep_circular_import` contains the textbook `a → b → c → a` *and* a 4-module cycle; β₁ = 1 counts only the second.
- **β₀ is the number of independently deployable packages.** `dep_split_packages` has β₀ = 2, which `nx.number_connected_components` also gives; β₀ adds nothing over existing tooling and is reported only as a correctness check.
- **β₂ = 0 on every dependency graph** — a 2-dimensional void would need 8+ mutually-almost-complete modules and does not occur at these sizes. The octahedron validation graph (β₂ = 1) shows the machinery detects one when it exists.
- **Direction is discarded.** 4 of 8 dependency graphs have a non-trivial strongly connected component and 2 have a mutual import; neither is visible in any β_k.

### 5.2 The LGZ / QPE arm

`results/beta1_error_vs_samples.png`. Mean |β̂₁ − β₁| over the 17 graphs, 20 repeats each:

| m | m resolves λ_min on | S = 64 | S = 256 | S = 1024 | bias at S → ∞ (mean / max) | controlled-U at S = 1024 |
|---|---|---|---|---|---|---|
| 3 | 58.8 % of instances | 0.331 | 0.256 | 0.229 | 0.221 / 0.683 | 7 168 |
| 5 | 100 % | 0.224 | 0.113 | 0.054 | 0.0137 / 0.0486 | 31 744 |
| 7 | 100 % | 0.240 | 0.100 | 0.054 | 0.0009 / 0.0019 | 130 048 |

Three facts:

1. **m = 3 does not converge.** Its error flattens at 0.229 ≈ its bias 0.221: on 41 % of the instances λ_min < Λ/2³, non-zero eigenvalues leak into the phase-0 bin, and no number of samples removes it. Panel (b) of the figure confirms the leakage formula against the simulated circuit on every (graph, k, m) point — they lie on y = x, agreeing to < 10⁻⁹ (asserted in the tests).
2. **m = 5 and m = 7 are indistinguishable at S = 1024** (both 0.054): once the gap is resolved, the error is pure shot noise on a Bernoulli fraction, so the 4× extra controlled-U applications that m = 7 costs buy nothing. The additional bits matter only when λ_min/Λ is smaller than the ones seen here (worst case 0.359/8 = 0.045, m_req = 5).
3. **The estimate is of β_k/n_k.** The 95 % interval on β_k has half-width ≈ 1.96 n_k √(p(1−p)/S), so reaching ±0.5 on β₁ needs a median of 62 runs and up to 999 on the worst instance (`dep_layered_n10_s0`, n₁ = 18, β₁ = 5). At m = 7 that worst instance costs 999 × 127 = 126 873 controlled-e^{iΔt} applications, each of which a real device would have to synthesise from a block-encoding of Δ₁.

β₀ behaves the same way (m = 3: 0.178 at S = 1024, bias 0.164, resolves 64.7 % of instances; m = 7: 0.061 at S = 1024).

**Spectral gap** (`results/spectral_gap_and_ancillas.png`). λ_min(Δ₁) ∈ [0.359, 5.0], mean 1.658; m_req = ⌈log₂(Λ/λ_min)⌉ ∈ [1, 5], mean 3.06. There is no visible growth of m_req with n over 4 ≤ n ≤ 10 — the gap is set by the local structure (a long chordless cycle gives a small gap: C₆ has λ_min = 1.0, a filled triangle joined to a chordless 4-cycle in `dep_circular_import` gives 0.359) rather than by size. This is the quantity Schmidhuber–Lloyd and Gyurik et al. identify as the crux, and at these sizes it is already the binding constraint: 1 of 17 instances needs m = 5 before accuracy is even discussed, and 6 of 17 need m = 4.

**Register construction.** On the largest dependency graph (n = 10, 2ⁿ = 1024, m = 7, 131 072 joint amplitudes) the dense Dirac operator takes 23.6 ms to build, its restriction to the weight-2 sector equals Δ₁ exactly, its off-weight blocks are identically zero, and the full-register QPE agrees with the weight-block QPE to 9.7 × 10⁻¹⁵ — while costing 1060.6 ms against 4.7 ms.

### 5.3 The classical competitors

| method | error on β₁ (mean over 17 graphs) | operator applications | wall-clock |
|---|---|---|---|
| exact integer rank | **0** | — | **0.086 ms** per graph (complex build 0.034 ms) |
| Chebyshev step filter + Hutchinson, S = 64 | 0.096 | 1 355 matvecs | 0.27 ms |
| Chebyshev step filter + Hutchinson, S = 256 | 0.061 | 5 421 matvecs | 0.36 ms |
| Chebyshev step filter + Hutchinson, S = 1024 | **0.041** | 21 685 matvecs | 0.68 ms |
| LGZ / QPE, m = 7, S = 1024 | 0.054 | 130 048 controlled-U | 2.2 ms (weight block) / 1061 ms (full register) |

The stochastic estimator needs Chebyshev degrees of 4–32 (mean 21.2) to place the step inside the gap, against 2^m = 128 controlled-unitary applications per QPE run; its residual bias is 0.029 on average, an order of magnitude above QPE's 0.0009 at m = 7 but well below QPE's shot noise at S = 1024. At equal S it is more accurate than the quantum arm with 6× fewer operator applications, because a Hutchinson probe is a *full* random vector while a QPE run is one basis state. Exact rank ends the comparison: it is error-free and 3× faster than even the cheapest stochastic run. (Wall-clock figures are single-run laptop timings and vary by roughly a factor of two between runs; the accuracy figures are seeded and reproduce exactly.)

## 6. Discussion & limitations

Going through the checklist in `docs/04-cross-experiment-findings.md` §5:

1. **Strongest classical baseline.** An exact one exists at this size and is used: integer rank of the boundary matrices, 0.086 ms per graph, zero error. Ripser/GUDHI are not needed (and not depended on) — the clique complex of a 10-vertex graph has at most 1023 simplices. We also run the *dequantised* version of the quantum arm's own primitive, which beats it. There is no regime in this experiment where the quantum arm is preferable.
2. **Proxy vs. real objective.** β₁ is a proxy for "circular dependencies", and a lossy one: r = 0.816 with the cycle-basis size, equal on 1 of 8 graphs, with 2.6 cycles per graph filled by triangles. Whether the triangulated ones *should* be discounted is an engineering judgement (they are the cycles a single mediating module can break) that this experiment states rather than validates — no human labelling of "which circular dependency actually hurt" exists here. The honest claim is that β₁ is a *different*, sharper statistic than the cycle count, not a better one.
3. **Exact optimum / feasibility.** There is no optimisation here; the analogue is the estimator's S → ∞ limit, which is β_k + leakage. We report the leakage exactly and show it matches the analytic Fejér sum, so nothing is hidden in the sampling.
4. **Inherited classical input.** This is the sharpest caveat. Sizing the QPE requires λ_min, and λ_min was obtained by exact classical diagonalisation of the same Δ_k whose kernel we are estimating — the quantity that makes the classical computation trivial is the quantity the quantum arm needs as a promise. The Chebyshev filter needs the same promise for its threshold. A deployment would have to supply a gap lower bound from structure, and no such bound is known for clique complexes of dependency graphs.
5. **Lossy pre-processing.** The clique complex is undirected, so the direction of every import is discarded before any β is computed: 4 of 8 dependency graphs have a non-trivial SCC and 2 have a mutual import, and none of that appears in (β₀, β₁, β₂). A directed flag complex ([arXiv:1906.10458](https://arxiv.org/abs/1906.10458)) would keep it at the cost of a different boundary operator.
6. **Classical simulability.** Total. n ≤ 10 means a 1024-dimensional register; the entire "quantum" procedure is 1.06 s of numpy at the largest instance and 2.2 ms when the Hamming-weight block structure is exploited. Every statement here is about the *algorithm's resource profile*, not about quantum hardware. The one place the exponential register would matter — n ≈ 10³ modules, where 2ⁿ is unreachable classically — is also where the clique complex has astronomically many simplices and where the McArdle–Gilyén–Berta formulation ([arXiv:2209.12887](https://arxiv.org/abs/2209.12887)) removes the 2ⁿ register anyway.
7. **Seeds, CIs, structure-removing control.** Everything is seeded; 20 independent repeats of each S-run experiment with a 2000-resample bootstrap CI. The control rewires each dependency graph 30 times preserving the degree sequence: **7 of 8 β₁ values fall inside the rewired null range** (mean |z| = 1.65 over the 7 with a non-degenerate control distribution), the exception being the densest layered DAG (β₁ = 5 vs 2.13 ± 0.97, z = +2.95). At n ≤ 10, β₁ is therefore largely a function of edge density and degree sequence rather than of anything specific to how the modules were written — which is an argument for testing the statistic on real repositories with hundreds of modules before claiming it measures architecture.

**Where the quantum advantage claim stands.** The LGZ procedure estimates β_k/n_k to additive error ε in O(1/ε²) runs, each costing O(Λ/λ_min) controlled-unitary applications. Both factors are visible here: the 1/ε² shows up as the m = 5 / m = 7 curves collapsing onto shot noise, and the Λ/λ_min shows up as the m = 3 plateau. Neither is a statement about n. The regime where the algorithm could win — n_k exponentially large, β_k/n_k not exponentially small, gap Ω(1) — is precisely the regime Schmidhuber and Lloyd ([arXiv:2209.14286](https://arxiv.org/abs/2209.14286)) show is hard to hit, and the same regime the classical estimator of [arXiv:2211.09618](https://arxiv.org/abs/2211.09618) also handles, as the Chebyshev arm here does at 6× lower cost. Dependency graphs are the wrong shape for it in a second way: they are sparse (E/n = 1.0–1.8 here), their clique complexes are low-dimensional (β₂ = 0 everywhere, top dimension ≤ 2 on all dependency graphs), and n_k is polynomial, so the mixed state over k-simplices can simply be enumerated.

**What is worth keeping.** The formulation, not the algorithm: β₁ of the clique complex is a computable, one-line-to-add statistic that a dependency linter does not currently report, it is cheap (0.086 ms mean over these graphs; the clique complex is the only super-linear step and is what limits scaling), and it discounts exactly the circular dependencies that a single mediating module can break. The natural follow-up is to compute it on real import graphs of hundreds of modules with a sparse rank algorithm and to check the rewiring control again at that size.

## 7. Reproduce

```
cd experiments/21-quantum-betti-dependency-cycles
uv sync
uv run pytest -q                 # 35 tests, < 5 s
uv run python run.py --quick     # 3.8 s
uv run python run.py             # 11.3 s -> results/results.json + 3 figures
```

Options: `--backend {numpy,aer,...}` (used for the input-state consistency check), `--seed`, `--ancillas 3,5,7`, `--samples 64,256,1024`, `--repeats`, `--controls`, `--kmax`, `--out`.

## References

- S. Lloyd, S. Garnerone, P. Zanardi. *Quantum algorithms for topological and geometric analysis of data.* Nat. Commun. 7, 10138 (2016). [arXiv:1408.3106](https://arxiv.org/abs/1408.3106)
- C. Gyurik, C. Cade, V. Dunjko. *Towards quantum advantage via topological data analysis.* [arXiv:2005.02607](https://arxiv.org/abs/2005.02607)
- R. Hayakawa. *Quantum algorithm for persistent Betti numbers and topological data analysis.* [arXiv:2111.00433](https://arxiv.org/abs/2111.00433)
- S. McArdle, A. Gilyén, M. Berta. *A streamlined quantum algorithm for topological data analysis with exponentially fewer qubits.* [arXiv:2209.12887](https://arxiv.org/abs/2209.12887)
- D. W. Berry, Y. Su, C. Gyurik, R. King, J. Basso, A. Del Toro Barba, A. Rajput, N. Wiebe, V. Dunjko, R. Babbush. *Quantifying quantum advantage in topological data analysis.* [arXiv:2209.13581](https://arxiv.org/abs/2209.13581)
- I. Y. Akhalwaya et al. *Towards quantum advantage on noisy quantum computers* (NISQ-TDA). [arXiv:2209.09371](https://arxiv.org/abs/2209.09371)
- A. Schmidhuber, S. Lloyd. *Complexity-theoretic limitations on quantum algorithms for topological data analysis.* [arXiv:2209.14286](https://arxiv.org/abs/2209.14286)
- *A simple classical algorithm for estimating Betti numbers* (dequantisation of the NISQ-TDA primitive). [arXiv:2211.09618](https://arxiv.org/abs/2211.09618)
- Hybrid / recent quantum-TDA: [arXiv:2506.01432](https://arxiv.org/abs/2506.01432), [arXiv:2508.01516](https://arxiv.org/abs/2508.01516), [arXiv:2508.19943](https://arxiv.org/abs/2508.19943), [arXiv:2509.22372](https://arxiv.org/abs/2509.22372)
- B. Eckmann. *Harmonische Funktionen und Randwertaufgaben in einem Komplex.* Comment. Math. Helv. 17, 240 (1944). (β_k = dim ker Δ_k)
- D. Horak, J. Jost. *Spectra of combinatorial Laplace operators on simplicial complexes.* Adv. Math. 244, 303 (2013).
- A. M. Duval, V. Reiner. *Shifted simplicial complexes are Laplacian integral.* Trans. AMS 354, 4313 (2002). (λ_max(Δ_k) ≤ n)
- D. Lütgehetmann, D. Govc, J. P. Smith, R. Levi. *Computing persistent homology of directed flag complexes.* [arXiv:1906.10458](https://arxiv.org/abs/1906.10458)
- U. Bauer. *Ripser: efficient computation of Vietoris–Rips persistence barcodes.* [arXiv:1908.02518](https://arxiv.org/abs/1908.02518)
- R. C. Martin. *Design Principles and Design Patterns* (2000) — the Acyclic Dependencies Principle.
