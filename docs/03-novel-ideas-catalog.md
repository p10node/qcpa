# Under-explored quantum / quantum-inspired application ideas (laptop-simulable, paper-sized)

Research date: 2026-09-21. Sources: arXiv quant-ph / cs.ET / cs.LG / cs.SE / cs.DB (2025–2026), unitaryHACK 2026, QHack 2026, IBM/Qiskit hackathons 2026, Q2B 2025/2026, Quantum Game Jam, PennyLane/Xanadu blogs.

## Status (2026-09-24): 31 / 31 implemented; four follow-ups (32–35 below) added 2026-09-25 as experiments 34–37, a fifth (36 below) on 2026-10-04 as experiment 38; eleven hardware-only proposals (37–47 below) catalogued 2026-10-07 and built as experiments 39–49 on 2026-10-08 (QPU runs pending); laptop-scale follow-ups (48–55 below) added 2026-11-03 as experiments 50–57

| #  | Idea                                        | Experiment | One-line outcome                                                                                                                            |
|----|---------------------------------------------|------------|---------------------------------------------------------------------------------------------------------------------------------------------|
| 1  | compiler phase ordering as permutation QUBO | 28         | pairwise surrogate argmin optimal 12/12 but random search at 20 evaluations is 0.991; one consensus order within 1 % of per-program optimum |
| 2  | register allocation colouring               | 26         | real graphs chordal; Chaitin–Briggs within 1–3 % of exact at ≤ 0.5 ms; equality QUBO faithful, samplers 100–600× slower                     |
| 3  | fuzz corpus minimisation                    | 27         | set-cover reductions solve half the corpora; afl-cmin 1.3× on count, 4 % on bytes; nothing to fair-sample                                   |
| 4  | flakiness-aware test selection              | 02         | squared coverage penalty infeasible on 19/20 suites; greedy wins after repair                                                               |
| 5  | CI/CD DAG scheduling                        | 04         | HEFT optimal on 94 % of pipelines; discretisation costs 6–22 %; horizon from HEFT prunes 61–90 %                                            |
| 6  | code-clone quantum-walk kernels             | 20         | classical kernels AUC 1.00; quantum walk 0.97, 10–500× slower                                                                               |
| 7  | Grover on dependency SAT                    | 05         | 1.5–3.3× DPLL's clause evaluations; 739 logical qubits for 200 variables                                                                    |
| 8  | join ordering QUBO                          | 03         | the encoding decides everything (ρ 0.4 → 0.97); DP exact in 0.2 ms                                                                          |
| 9  | transaction commit ordering                 | 29         | objective = feedback vertex set; greedy within 0.4 aborts; FVS encoding exact, linear-ordering proxy not                                    |
| 10 | Wi-Fi channel assignment                    | 30         | spectrum QUBO exact; SA on it 0.5–0.8 vs local search 0.97–1.0                                                                              |
| 11 | Szegedy PageRank                            | 15         | lifts automorphism ties; 62× slower, less stable                                                                                            |
| 12 | projected quantum kernel anomaly detection  | 07         | kNN on raw features AUC 1.00; median-RBF artefact found                                                                                     |
| 13 | Grover hash resources                       | 10         | 2⁸⁰ T gates for a 128-bit target under depth caps                                                                                           |
| 14 | quantum-inspired SimHash                    | 18         | worse-conditioned SimHash, 10³–10⁴× slower                                                                                                  |
| 15 | QRC level generation                        | 32         | Markov-2 beats the 8-qubit reservoir; reservoir novelty is illegal transitions                                                              |
| 16 | Clifford QCA textures                       | 16         | a different object (quantised masks), not a better noise                                                                                    |
| 17 | Born machine rhythms                        | 17         | MMD² win survives 3 seeds, NLL win does not                                                                                                 |
| 18 | DisCoCat on commit messages                 | 33         | TF-IDF 0.749; best reader 0.664 = 3-d linear control; cups alone uses order                                                                 |
| 19 | DD sequence alignment                       | 25         | decision diagrams validate 79-qubit oracles in ms; N ≤ 16 so √N is irrelevant                                                               |
| 20 | penalty-free HP folding QAOA                | 19         | penalty-free minimiser correct where λ = 2 is wrong; QAOA P(opt) ≤ 1.5 %                                                                    |
| 21 | QRC on telemetry                            | 08         | tie with equal-size random features; AR(10) best                                                                                            |
| 22 | cold-start item-set QUBO                    | 31         | greedy optimal 12/12; QUBO = truncated inclusion–exclusion; EVT estimates unusable with few valid restarts                                  |
| 23 | QFL gradient inversion                      | 24         | privacy = Jacobian rank min(d, 2L−1) + non-convexity; full-rank B = 1 inverted exactly                                                      |
| 24 | MPO weight compression                      | 13         | beats SVD after healing at tight budgets; random-MPO control at chance                                                                      |
| 25 | simulated bifurcation communities           | 14         | = brute force at k = 2; Louvain wins at k > 2                                                                                               |
| 26 | TN #SAT product lines                       | 12         | exact on low-treewidth models; DPLL faster                                                                                                  |
| 27 | MPS log anomaly detection                   | 23         | GMM 0.894 vs best MPS 0.826; χ > 2 adds nothing                                                                                             |
| 28 | bias-corrected IQAE CVaR                    | 09         | quadratic scaling confirmed; MC 2–5× more accurate at equal budget                                                                          |
| 29 | VQLS Poisson in a CFD loop                  | 22         | no error accumulation; Θ(N) Pauli terms; fails on a random RHS                                                                              |
| 30 | quantum Betti numbers for cycles            | 21         | QPE floor = spectral gap; Chebyshev filter better at 6× fewer ops                                                                           |
| 31 | QEC decoding as tabular benchmark           | 11         | MWPM 9–65× better; ML never sees the threshold                                                                                              |

### Added after the catalog (2026-09-25)

Follow-ups that the cross-experiment synthesis (docs/04 §6) asked for rather than new application targets (36 added 2026-10-04).

| #  | Idea                                                                                                                                                                                                                         | Experiment | One-line outcome                                                                                                                                                                                                                                           |
|----|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 32 | noise budget for warm-started QAOA (docs/04 §6 item 1 without hardware)                                                                                                                                                      | 34         | WS-QAOA's edge over its own warm start vanishes after ≈ 1 depolarising event per circuit (p1 ≈ 0.004–0.006); ZNE + readout inversion move the crossing 1.6–2.2× but do not improve samples                                                                 |
| 33 | simulated quantum annealing (PIMC) as the missing "quantum annealing" arm on the penalty landscapes of 26/27/30                                                                                                              | 35         | SQA = SA after repair (+0.018 [−0.040, +0.073]); loses to its temperature-annealed control and to local search on the objective; fixed T cannot resolve set-cover's small coefficients                                                                     |
| 34 | random-circuit sampling / linear XEB at laptop scale: TN-vs-statevector crossover, MPS χ vs depth, XEB spoofability                                                                                                          | 36         | TNs win in FLOPs at depth ≤ 12–16 but lose in wall-clock up to n = 24; shallow circuits are spoofed outright (XEB 7–66, patch sampler beats the noiseless device); at depth 12 on the grid the noisy device beats a χ = 64 MPS only below p1 ≈ 1.2·10⁻³    |
| 35 | real QEC decoders against each other (MWPM, correlated MWPM, BP, BP+OSD, exact ILP) on surface, repetition and bivariate-bicycle codes                                                                                       | 37         | correlated MWPM = BP+OSD-CS on the surface code at 690–2 900× lower cost; BP alone has no threshold; BP+OSD-CS is the only usable decoder on the BB codes; the exact ILP wins only at low p at 10⁴–10⁵× the cost                                           |
| 36 | Hamiltonian simulation at exactly-checkable size: Trotter error vs exp(−iHT), entanglement vs MPS cost, the kicked-Ising utility circuit on a heavy-hex patch against MPS, sparse Pauli dynamics and a noisy device with ZNE | 38         | first-order Trotter is O(dt²) in Z observables (time-reversal symmetry); k* ≈ 1 expected error event; at 21 qubits / 20 kicks / θ_h = 0.8 the p2 = 10⁻² device (0.13) beats MPS χ = 64 (0.16) but loses to SPD (0.03, 30 ms); p2 = 10⁻³ edges SPD by 1.5 σ |

### Hardware-only experiments (proposed 2026-10-07, built 2026-10-08, all ran on `ibm_fez`)

Ideas where the QPU is the only way to get the number (beyond simulation, physical noise, feed-forward at 100+ qubits, or
real wall-clock), each with a classical referee. Budgets, platform limits, harness prerequisites and the suggested order
are in `docs/05` §5.

| #  | Idea                                                                                                                  | Experiment    | Why only hardware                            | Classical referee                                                              |
|----|-----------------------------------------------------------------------------------------------------------------------|---------------|----------------------------------------------|--------------------------------------------------------------------------------|
| 37 | kicked-Ising on the full 156-qubit heavy-hex (20 steps, θ_h sweep, weight-1/10/17 observables)                        | 39 (built and run 2026-10-08) | 156 non-Clifford qubits past MPS reach       | Clifford angles via Stim, light-cone-exact shallow depths, 38's SPD/MPS bounds |
| 38 | long-range entanglement (GHZ / W / toric code) in constant depth with measurement + feed-forward, n ≤ 156             | 40 (built and run 2026-10-08) | real feed-forward latency at 100+ qubits     | stabiliser states exact in Stim                                                |
| 39 | multi-round QEC memory: repetition d ≤ 25 × 25 rounds, heavy-hex surface code d = 3, Pauli-frame vs active correction | 41 (built and run 2026-10-08) | thousands of mid-circuit measurements/resets | Stim + PyMatching, Λ per round                                                 |
| 40 | holographic / qubit-reuse MPS circuits: L = 200 TFIM on 10–20 physical qubits                                         | 42 (built and run 2026-10-08) | reset-error accumulation                     | 1D DMRG                                                                        |
| 41 | chip noise census + 28-day drift (simultaneous RB, layer fidelity, correlated readout, one job a day)                 | 43 (built and run 2026-10-08) | device statistics; how wrong is `fake:fez`   | IBM calibration snapshot                                                       |
| 42 | sample-based quantum diagonalisation chemistry at 32–52 qubits (LUCJ, N₂ / small Fe–S)                                | 44 (built and run 2026-10-08) | 52-qubit LUCJ not simulable                  | SHCI / DMRG / CCSD(T)                                                          |
| 43 | Krylov quantum diagonalisation of TFIM / Heisenberg ground energy at 50–100 qubits                                    | 45 (built and run 2026-10-08) | 100 qubits + ancilla control                 | DMRG, small-2D MPS                                                             |
| 44 | random-circuit sampling at 50–156 qubits with verifiable sub-structure (mirror, patch XEB, Clifford core)             | 46 (built and run 2026-10-08) | full XEB uncomputable                        | extrapolation from 36's per-cycle fidelity                                     |
| 45 | QAOA on the native heavy-hex graph at 20–144 qubits, fractional RZZ vs CZ decomposition | 47 (built and run 2026-10-08) | the energy error per gate of single-pulse RZZ vs CZ is a device property (energies are light-cone exact at p ≤ 3; only the full distribution is hard) | light-cone exact p ≤ 3, HiGHS exact |
| 46 | error-mitigation showdown at scale: PEA vs ZNE vs TREX vs raw at 50–100 qubits                                        | 48 (built and run 2026-10-08) | PEA overhead only measurable on real noise   | Clifford points + SPD                                                          |
| 47 | measurement-induced dynamics on a Clifford chain, thousands of mid-circuit measurements                               | 49 (built and run 2026-10-08) | measurement back-action and reset error      | Stim exact; no advantage claim                                                 |

### Added 2026-11-03: laptop-scale follow-ups (experiments 50+)

Eight application families the catalog had not touched (factoring both ways, quantum compilers, QML as Fourier
series, circuit knitting, photonic sampling, dequantised algorithms, quantum counting), each laptop-simulable with an
exact or strong classical referee. Built by subagents under the contract; verdicts are copied from each README's abstract.

| #   | Idea                                                                                                                   | Experiment | One-line outcome                                                                                                                                                                         |
|-----|------------------------------------------------------------------------------------------------------------------------|------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 48  | Shor end to end at N ≤ 35: compiled modular exponentiation, period-finding success vs theory, resource gap to RSA-2048 | 50         | exact agreement with theory; P(order) 13–30× the random-outcome null but the factoring rate is equal at N = 21 / 33; textbook 52n³ Toffolis, 170× Gidney–Ekerå at 2 048 bits             |
| 49  | integer factoring as a multiplication-table QUBO: the annealing-factoring claims audited                               | 51         | exact but golf-course QUBO; SA per read = uniform guess at 10^2.8× the evaluations, 2^1.12n vs trial division's 2^0.51n; the record integers are Fermat-trivial                          |
| 50  | qubit mapping and routing as a one-hot quadratic-assignment QUBO vs SABRE vs exact                                     | 52         | SABRE wins by 5 SWAPs at 1/400 the time; the layout-cost proxy is weakly aligned (ρ 0.44 near the optimum); the exact proxy optimum routes worse; the tuned-λ QUBO optimum is infeasible |
| 51  | data re-uploading QNNs as truncated Fourier series: the equal-spectrum classical control                               | 53         | spectrum ≤ light-cone count ≤ nL; 0–100 % of the model's own Fourier space is reachable; equal-spectrum ridge ≥ QNN except on QNN-teacher labels, where a QNN-prior kernel ties          |
| 52  | gate and wire cutting at laptop scale: measured sampling overhead vs the quasi-probability bound                       | 54         | the cut estimator is exact and unbiased with variance at the γ^{2k} bound; a 10⁶-shot budget stops at 2–3 CZ cuts; the un-cut 24-qubit circuit and a χ = 2^k MPS win                     |
| 53  | Gaussian boson sampling for densest-k-subgraph at n ≤ 16: exact hafnian sampling vs degree-biased classical samplers   | 55         | GBS beats uniform (0.69 vs 0.47 of the optimal density) but first-moment controls explain 60–79 % of it; greedy + local search are never behind; the exact law costs 9 ms at n = 16      |
| 54  | dequantised recommendation: Tang's ℓ²-sampling algorithm vs truncated and randomised SVD at practical sizes            | 56         | rSVD matches exact SVD; Tang's top-10 is 0.04–0.44 lower at r = 1 000; the single-user latency crossover is at 9.2 × 10³–1.5 × 10⁵ users, but each served user is 570–2 300× costlier    |
| 55  | quantum counting for cardinality / selectivity estimation vs HyperLogLog and sampling at equal query budgets           | 57         | median slopes −1 vs −½ confirmed; MLAE saves 1.6–12.5× queries below Q = N, but gates (10⁴–10⁶ CX per estimate), data loading and HyperLogLog favour classical                           |

## Landscape notes (saturated vs. open)

- **Saturated:** generic QAOA-MaxCut on random graphs, QSVM on Iris/MNIST, QNLP sentiment on English toy sets, option pricing w/ IQAE on 3 qubits. Rigorous 2026 benchmarks show QSVM never beats RBF significantly on tabular data (arXiv:2604.18837, 970 experiments) → avoid "quantum beats classical" claims; pick *structural* angles (fair sampling, diversity, interpretability, resource estimation, new problem encodings).
- **Open:** SE pipeline problems (phase ordering, register allocation, fuzz-corpus minimization, dependency SAT), DB internals beyond join order, quantum-inspired solvers (simulated bifurcation, tensor-network counting) applied to SE/security artifacts, games/PCG, QEC as a classical-ML benchmark.
- **Hackathon signal:** unitaryHACK 2026 (141 bounties) almost entirely tooling; Berlin Quantum Hackathon 2026 = QML for BCI + crew scheduling; Q2B 2025 SV showcased rail scheduling + Q4Bio. Application-side novelty thin → room for small demos.

## Ideas

Legend: ✅ = implemented in `experiments/` (see index in root README). Experiments 01 (QAOA MaxCut) and 06 (VQE) are foundational benchmarks not listed here.

### 1. Compiler phase-ordering as warm-started QAOA over permutation QUBO ✅ (`experiments/28-llvm-phase-ordering-qubo`, LLVM 23 `opt` on C kernels)

- Encode "which of k LLVM passes goes in slot j" as one-hot QUBO (k×s qubits), cost from lookup table; warm-start from -O2 order. Fair-sample near-optimal orders.
- Gap: QuTuner (2607.04586) tunes passes *of quantum compilers*; nobody flipped it to classical compilers.
- Primitive: warm-start QAOA, QUBO. Sim: 5×4 = 20 qubits, p=1–3.
- Baseline: CompilerGym random search, GA. Refs: 2607.04586, 2608.00189, 2112.11354.

### 2. Register allocation on real LLVM interference graphs via qudit-inspired coloring ✅ (`experiments/26-register-allocation-coloring`, CPython bytecode instead of LLVM)

- Dump interference graphs from LLVM, solve k-coloring w/ qudit local annealing; compare spill counts vs. LLVM greedy.
- Gap: quantum coloring papers use DIMACS/random; compiler interference graphs are chordal for SSA.
- Primitive: qudit-inspired optimization, QAOA one-hot k-coloring. Sim: 6×4 = 24 qubits.
- Baseline: Chaitin–Briggs, DSATUR. Refs: 2406.00792, 2608.08694, 2605.03524, 1912.03700.

### 3. Fuzzing seed-corpus minimization (afl-cmin) as QUBO set cover + simulated bifurcation ✅ (`experiments/27-fuzz-corpus-minimization`)

- Coverage bitmaps → weighted set cover QUBO; SB for 10k seeds, QAOA for toy corpora; fair sampling gives many equally small corpora → pick most diverse.
- Gap: test-case minimization QUBO exists (2308.05505) but not targeting fuzzers.
- Primitive: QUBO, SB, QAOA fair sampling. Sim: 16–24 seeds.
- Baseline: afl-cmin greedy, RandSet (2602.22729). Refs: 2308.05505, 2604.01050, 2402.02585.

### 4. Flakiness-aware regression test selection with QAOA ✅ (`experiments/02-qubo-test-selection`)

- QUBO with linear = P(flaky)×cost, quadratic = coverage overlap; constraint coverage ≥ threshold. Extends SelectQA/BootQA.
- Gap: quantum TCS papers ignore flakiness; flaky-test papers ignore optimization.
- Primitive: QAOA / SA. Sim: 20–25 tests.
- Baseline: Additional Greedy, DIV-GA. Refs: 2411.15963, 2504.18955, 2604.10450, 2506.02090.

### 5. CI/CD DAG scheduling on heterogeneous runners via QUBO ✅ (`experiments/04-ci-dag-scheduling-qubo`)

- Map job DAG onto runner types/time slots (makespan + cost); reuse HPC workflow-mapping QUBO.
- Gap: ISC paper targets HPC; CI pipelines untouched.
- Primitive: QUBO, QAOA. Sim: 4×3×2 = 24 qubits.
- Baseline: CP-SAT, HEFT. Refs: 2605.25350, 2401.16381.

### 6. Code-clone detection with continuous-time quantum-walk graph kernels on ASTs ✅ (`experiments/20-quantum-walk-code-clones`)

- CTQW kernel of AST/PDG pairs → SVM; compare with QUBO subgraph isomorphism.
- Gap: quantum-walk kernels never tried on code graphs.
- Primitive: quantum walk kernel (classical sim). Baseline: SourcererCC, WL kernel. Refs: 2605.09486, 2408.08534, 2604.15273.

### 7. Package dependency resolution: Grover-adaptive search on PubGrub SAT ✅ (`experiments/05-grover-dependency-sat`)

- Version-selection SAT from tiny npm/pip conflict graphs → Grover oracle; success prob + T-count.
- Gap: SAQC (2609.05737) has no SE application; dependency SAT is natural.
- Primitive: Grover / amplitude amplification. Sim: 8–12 vars.
- Baseline: PubGrub, MiniSat. Refs: 2609.05737, 2602.08418, 2402.02585.

### 8. Join ordering with cardinality-corrected QUBO on JOB benchmark ✅ (`experiments/03-join-ordering-qubo`)

- Structured-init QAOA (2608.20683) + cardinality estimator error; plan quality vs. DP on 4–6 relation queries.
- Gap: existing work uses synthetic selectivities.
- Primitive: QAOA structured init, QUBO. Sim: 20–25 qubits.
- Baseline: Selinger DP, GEQO. Refs: 2606.16247, 2608.20683, 2509.08817, 2601.12123.

### 9. Transaction serialization-order optimization as iterative QUBO ✅ (`experiments/29-occ-commit-order-qubo`)

- Minimize OCC conflicts by commit order. Gap: flagged emerging in 2601.12123, no demo.
- Sim: 8×3 = 24 qubits. Baseline: FIFO, 2PL. Refs: 2601.12123, 2602.14699.

### 10. Wi-Fi channel assignment via quantum-inspired wavelength-assignment heuristics ✅ (`experiments/30-wifi-channel-assignment-qubo`)

- Port RSA QUBO from optical networks to 2.4/5 GHz channel assignment on AP interference graphs.
- Sim: 6×3 = 18 qubits. Baseline: DSATUR, ILP. Refs: 2211.00317.

### 11. Szegedy quantum PageRank on real graphs with SQWLib ✅ (`experiments/15-quantum-walk-pagerank`)

- O(edges) Szegedy simulator → quantum PageRank on 10k-node graphs; rank stability, hub suppression.
- Gap: stuck at ~100 nodes pre-2026; SQWLib (2606.14226) removes ceiling.
- Baseline: power-iteration PR. Refs: 2606.14226, 2510.00325, 2607.22818.

### 12. Projected quantum kernel one-class SVM on syscall n-grams ✅ (`experiments/07-quantum-kernel-anomaly`)

- Process events → n-grams → 6–8 qubit projected kernel → OC-SVM; kernel eigen-spectrum analysis.
- Gap: kernel spectrum diagnostics never applied to security data.
- Baseline: Isolation Forest, RBF OC-SVM. Refs: 2510.21837, 2511.21932, 2604.18837, 2409.04406.

### 13. Grover resource estimation for toy hash collision ✅ (`experiments/10-grover-hash-resources`)

- Reversible oracle for shrunken xorshift; Grover preimage; T-gates/depth; extrapolate to 256-bit.
- Gap: PQ papers cite "Grover halves bits" without circuit-level numbers on toy hashes.
- Sim: 16–24 qubits. Refs: 2603.28728, 2508.17296.

### 14. Quantum-inspired SimHash: sign bits of random-Pauli feature maps ✅ (`experiments/18-quantum-simhash-lsh`)

- LSH family h(x)=sign(⟨ψ(x)|P_i|ψ(x)⟩); collision probability vs. angular distance; ANN recall.
- Gap: 2602.19259 is theory; no empirical family. Baseline: Charikar LSH, FAISS.

### 15. Level generation with quantum reservoir computing + constraint check ✅ (`experiments/32-qrc-level-generation`)

- 6–8 qubit reservoir driven by tile sequence → next-tile logits; WFC filter; diversity/playability.
- Gap: 2508.09683 only paper; MiTale commercial interest. Baseline: WFC, Markov.

### 16. Clifford quantum cellular automata as texture/terrain generators ✅ (`experiments/16-clifford-qca-procgen`)

- Partitioned Clifford QCA on 1000+ cells via stabilizer sim; outcomes → heightmaps; entropy & autocorrelation.
- Gap: PCG never used QCA. Baseline: rule 30/110, Perlin. Refs: Quantum 4:368, 1803.02176.

### 17. Spectral Born machine for chord-progression / drum-pattern generation ✅ (`experiments/17-born-machine-rhythm`)

- 12-bit pitch-class sets or 16-step drum grids; classically-trainable spectral Born machine; music-theory metrics.
- Sim: 12–16 qubits. Refs: 2607.06675, 2603.14576, 2602.17281.

### 18. DisCoCat QNLP on commit messages ✅ (`experiments/33-discocat-commit-messages`, parser-free readers, real conventional commits)

- lambeq parse → hybrid QNN for bugfix/feature/refactor. Gap: QNLP on SE text never done.
- Baseline: TF-IDF+LR, DistilBERT. Refs: 2609.10089, 2607.16765, 2110.04236.

### 19. Decision-diagram-simulated quantum sequence alignment for barcode demultiplexing ✅ (`experiments/25-dd-sequence-alignment`)

- MAFFT-inspired shift alignment on DDs; barcodes ≤ 16 bp. Refs: 2602.23848, 2506.22775.

### 20. Penalty-free QAOA for 2D HP lattice protein folding ✅ (`experiments/19-hp-protein-folding-qaoa`)

- Turn encoding (2 bits/turn), N=6–9; counterdiabatic terms. Sim: 10–16 qubits. Refs: 2606.02104, 2604.26861.

### 21. Quantum reservoir anomaly detection on DevOps telemetry ✅ (`experiments/08-quantum-reservoir-timeseries`)

- 4–6 qubit gate-based QRC with time-delay readout for CPU/latency series; residual anomalies; simulability audit.
- Gap: QRC papers use Lorenz/ENSO; ops telemetry never. Baseline: ESN, ARIMA. Refs: 2510.13634, 2602.21544, 2509.06873.

### 22. QUBO item-set selection for cold-start recommendations ✅ (`experiments/31-coldstart-itemset-qubo`)

- Pick k seed items maximizing coverage/diversity; EVT shot budgeting. Refs: 2410.15272, 2507.03229.

### 23. Gradient-inversion attacks on quantum federated learning clients ✅ (`experiments/24-qfl-gradient-inversion`)

- FedAvg with VQC clients; gradient-inversion reconstruction; test "inherent privacy" claim. Refs: 2602.16623, 2309.13002.

### 24. MPO compression of NN weights: layer ablation ✅ (`experiments/13-mpo-weight-compression`)

- Replace weight matrices with MPOs via sequential SVD (CompactifAI recipe); ablate layers; compare to SVD/pruning.
- Gap: CompactifAI closed; no reproducible small-scale study. Refs: 2401.14109, 2510.21844.

### 25. Simulated bifurcation vs. QAOA vs. Louvain for community detection ✅ (`experiments/14-simulated-bifurcation-community`)

- Modularity QUBO; SB/SBQA, QAOA (≤ 20 nodes), classical.
- Gap: quantum-inspired samplers rarely benchmarked on modularity. Refs: 2509.03864, 2604.01050, 2508.17655.

### 26. Tensor-network #SAT for counting software product-line configurations ✅ (`experiments/12-tn-sat-counting`)

- Feature models → CNF → tensor network contraction; count configs & marginals.
- Gap: TN counting papers use random CNF; SPL counting is a real need. Baseline: sharpSAT, BDD. Refs: 2205.03718, 2008.06888.

### 27. SMT-AD (MPS anomaly detection) on log-derived tabular features ✅ (`experiments/23-mps-anomaly-logs`)

- 2026 MPS anomaly detector on HDFS/BGL log features; entanglement entropy per feature. Refs: 2604.06265, 2412.15826.

### 28. Bias-corrected Bayesian IQAE for tail risk (CVaR) ✅ (`experiments/09-amplitude-estimation-cvar`)

- Loss distribution → CVaR via IQAE; quantify small-amplitude bias and correct.
- Gap: bias noted (2311.16560), no CVaR-focused study. Refs: 2507.23074, 2311.16560, 2509.09432.

### 29. Block-encoded VQLS for pressure-Poisson in a toy CFD loop ✅ (`experiments/22-vqls-poisson-cfd`)

- 8×8 lid-driven cavity; VQLS pressure step each iteration; error accumulation. Refs: 2608.19655, 2607.12688.

### 30. Hybrid quantum Betti-number estimation for cycle detection in dependency graphs ✅ (`experiments/21-quantum-betti-dependency-cycles`)

- Module dependency graph as clique complex; β1 on ≤ 8-vertex subgraphs; vs Ripser. Refs: 2508.01516, 2506.01432.

### 31. QEC syndrome decoding as an AutoML/tabular benchmark ✅ (`experiments/11-qec-decoding-benchmark`)

- Stim surface-code datasets (d=3,5) as tabular ML benchmark; AutoML vs. PyMatching.
- Gap: no one frames QEC decoding as generic ML benchmark. Refs: 2609.04557, 2605.12046, 2606.27119.

## Cross-cutting recommendations

- Frame each paper as "structural benefit" (fair sampling, diversity, interpretability, resource counts), not raw speed; rigorous baselines per 2403.07059 / 2604.18837.
- Reuse open datasets: BigCloneBench, Defects4J, JOB, BETH, SPLOT, ODDS, Stim.
- Quantum-inspired (SB, TN, MPS, Szegedy sim) scales to real data; keep gate-model demos ≤ 24 qubits for statevector on 16 GB RAM (24 q = 256 MB complex64; 28 q = 4 GB).
- QHack 2026 runs Oct 16–23; ideas 1, 3, 15, 17, 21 fit PennyLane quickly.

## Sources (selected)

2411.15963 · 2504.18955 · 2604.10450 · 2607.04586 · 2609.05737 · 2606.16247 · 2608.20683 · 2601.12123 · 2606.14226 · 2510.21837 · 2604.18837 · 2602.19259 · 2508.09683 · 2607.06675 · 2607.16765 · 2602.23848 · 2606.02104 · 2510.13634 · 2602.16623 · 2510.21844 · 2604.01050 · 2509.03864 · 2604.06265 · 2507.23074 · 2608.19655 · 2508.01516 · 2609.04557 · 2605.25350 · unitaryhack.dev · qhack.ai · q2b.qcware.com
