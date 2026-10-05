# Simulated quantum annealing on penalty QUBOs: does a transverse-field sampler rescue one-hot and slack encodings?

**Abstract.** Experiments 04, 26, 27 and 30 of this repository found that samplers run on one-hot or slack-penalty QUBOs (simulated annealing, simulated bifurcation) lose to a local search on the real objective, and the "quantum annealing" arm was only ever approximated by classical SA. Here we add the classical algorithm that mimics a D-Wave-style anneal: path-integral Monte Carlo simulated quantum annealing (SQA; Santoro et al. 2002, Heim et al. 2015), written from scratch in numpy (P ∈ {8, 32} Trotter slices, Γ annealed linearly from 3 to 10⁻³ at fixed T, local and global Metropolis moves). We ran it on the three penalty families behind those failures — one-hot assignment (16–64 qubits), set cover with Lucas slack bits (54–166 qubits) and one-hot linear ordering (25–49 qubits) — plus a MaxCut control without penalties. Every sampler got the same number of single-variable proposals per sample, a uniform sampler went through the same repair, and the exact optimum of every instance was known. Averaged over the 27 penalty instances, even the best of six SQA configurations (P = 32, T = 0.01, picked after the fact) is level with SA after repair (+0.018 [−0.040, +0.073] vs dwave-neal). It loses to its own control, the same 32 chains annealed classically without the imaginary-time coupling (−0.032 [−0.076, −0.003]). It also loses to random-restart local search on the real objective at equal wall-clock (−0.038 [−0.082, −0.006]; RR-LS is optimal on 36/36 instances). On the penalty landscape itself SQA is worse than SA (QUBO-energy ratio −0.196 [−0.329, −0.065]). Almost all of that deficit comes from the slack set-cover encoding, where the objective is 1/48–1/160 of the largest coefficient and falls below any fixed SQA temperature. With the prescribed T ∈ {0.05, 0.2}, SQA never beats SA, and at T = 0.2 it is significantly worse on every family.

## 1. Background & gap

Quantum annealing (QA) is usually benchmarked through its classical shadows. Path-integral SQA simulates the transverse-field Ising model in imaginary time (Santoro, Martoňák, Tosatti & Car, Science 295, 2427 (2002), arXiv:cond-mat/0205280; Martoňák et al., PRB 66, 094203 (2002)). It tracks D-Wave's success probabilities on spin glasses (Rønnow et al., Science 345, 420 (2014), arXiv:1401.2910; Denchev et al., PRX 6, 031015 (2016), arXiv:1512.02206), and its scaling against SA was studied by Heim, Rønnow, Isakov & Troyer (Science 348, 215 (2015), arXiv:1411.5693). There are constructed instances where SQA is exponentially faster than SA (Crosson & Harrow, FOCS 2016, arXiv:1601.03030). The instance class itself decides whether any speedup is detectable (Katzgraber, Hamze & Andrist, PRX 4, 021008 (2014), arXiv:1401.1546), and the classical reference must be a tuned SA (Isakov, Zintchenko, Rønnow & Troyer, CPC 192, 265 (2015), arXiv:1401.1084).

**Gap.** All of these benchmarks use native Ising spin glasses with O(1) couplings. Applications instead produce constrained problems encoded with penalties (Lucas, Front. Phys. 2, 5 (2014), arXiv:1302.5843; Glover et al., arXiv:1811.11538). In such QUBOs the largest coefficient is a penalty, so after the annealer-style normalisation the real objective sits at a small fraction of the energy scale. In this repository, SA on such QUBOs lost to local search on the real objective in experiments 30 (one-hot channel assignment, 0.52–0.80 vs 0.97–1.02), 26 (register colouring), 04 (time-indexed scheduling) and 27 (set cover). The quantum-annealing arm in those experiments was SA. We found no study that puts a transverse-field sampler on one-hot and slack-penalty application QUBOs at equal budget, with raw-vs-repaired quality, a uniform-sampling null, a decoupled-replica control, local search on the real objective, and exact optima.

## 2. Problem formulation

**Transverse-field Ising model and SQA.** A QUBO E(x) = xᵀQx + c becomes an Ising model E(s) = Σ_{i<j} J_ij s_i s_j + Σ_i h_i s_i + c′ with x = (1 − s)/2. It is then divided by the QUBO's largest |coefficient|, max(|a_i|, |b_ij|) of Σ a_i x_i + Σ_{i<j} b_ij x_i x_j, so that T and Γ are in those units as the specification asks. Quantum annealing evolves H(t) = E(σᶻ) − Γ(t) Σ_i σˣ_i. The Suzuki–Trotter decomposition with P slices at temperature T gives the classical weight exp(−H_P / (PT)), where

  H_P = Σ_{k=1..P} E(s^k) − J⊥ Σ_k Σ_i s_i^k s_i^{k+1}  (periodic in k),  J⊥ = −(PT/2) ln tanh(Γ / (PT)).

J⊥ is ferromagnetic and diverges as Γ → 0, which freezes the slices together. A local move flips s_i^k with ΔH = 2 s_i^k (J⊥ (s_i^{k−1} + s_i^{k+1}) − f_i^k), where f_i^k = h_i + Σ_j J_ij s_j^k. A global move flips spin i in every slice with ΔH = Σ_k (−2 s_i^k f_i^k), since the slice coupling does not change. Moves are accepted by Metropolis at temperature PT. At P = 1 the slice term is a constant, so the rule is classical Metropolis at temperature T for any Γ (tested; §3).

**Instance families** (`src/sqa_qubo/data.py`, synthetic, seeded per instance by a hash of the instance key):

| family | real problem | encoding | penalty weight | qubits | feasible ⇔ | repair |
|---|---|---|---|---|---|---|
| (a) assignment | n × n integer costs C_ia ~ U{1..20}, min Σ C_{i,π(i)} | x_{i,a}; row and column one-hot penalties | λ = max C + 1 (20–21) | n² = 16, 36, 64 | permutation matrix | Hungarian on the one-hot matrix (nearest permutation, random tie-break, costs never used) |
| (b) set cover | random coverage matrix (each element ≥ 2 coverers), min number of sets | Lucas at-least-one with binary slack: λ Σ_e (Σ_{i∋e} x_i − 1 − Σ_b 2^b y_{e,b})², ⌈log₂ m_e⌉ slack bits | λ = 2 (max weight + 1) | 20×15 → 54–59, 40×25 → 91–97, 60×40 → 159–166 | x part is a cover | greedy completion + redundant-set removal (experiment 27's repair) |
| (c) linear ordering | tournaments with a hidden order, 35 % of arcs reversed; min backward arcs (feedback arc set) | x_{v,p}; Σ_{(u,v)} Σ_{p>q} x_{u,p} x_{v,q} + row/column one-hot penalties | λ = max degree + 1 = n | n² = 25, 36, 49 | permutation matrix | Hungarian on the one-hot matrix |
| (d) MaxCut control | random 3-regular graphs | −cut (qcore `QUBO.from_maxcut`) | none | n = 16, 32, 64 | always | none |

On every family the QUBO energy of an encoded feasible solution equals its real objective (MaxCut: −cut; unit test). The QUBO ground-state energy therefore equals OPT, which the enumeration audit in §5.1 confirms. Linear-ordering instances are redrawn until OPT ≥ 1 and fewer than half of all orders are optimal. The first generator we tried (independent arcs with probability 0.35) produced instances where 2-cycles made every order optimal, so it was replaced.

**Energy scales after normalisation.** Largest |QUBO coefficient|: 40–42 for assignment (the 2λ pair coefficient), so one unit of cost is 0.024 and cost entries are 0.02–0.5. For set cover it is 48 or 160, set by the top slack bit's linear coefficient λ(2^b)² + 2λ·2^b, so one set is **0.006–0.021**. For linear ordering it is 10–14 (2λ), so one backward arc is 0.07–0.10. For MaxCut it is 3 (the degree), and one edge is well above T.

## 3. Method

**SQA (`src/sqa_qubo/sqa.py`).** R = 32 independent reads × P slices are updated together, so the state is S ∈ {±1}^{P×R×N}. The interaction graph (J_ij ≠ 0) is greedily coloured. Spins in one colour class are mutually uncoupled and are proposed together, which is equivalent to proposing them one after another. Classes are visited in a random order each Monte Carlo step, and adjacent slices always work on different classes, so no two simultaneously updated spins are coupled within a slice or along imaginary time. Local fields f = h + Js are never recomputed. After each micro-step they are updated from the flipped spins' couplings only: an O(degree) `np.add.at` scatter per accepted flip on sparse graphs (MaxCut), or one batched dense matmul on the dense penalty graphs. Unit tests check that the two paths give identical trajectories.

- Γ(t) is linear from Γ₀ = 3 to Γ₁ = 10⁻³ over the Monte Carlo steps, and T is fixed.
- We ran a grid of P ∈ {8, 32} × T ∈ {0.01, 0.05, 0.2}. T = 0.01 is an addition to the specified {0.05, 0.2}; §5.4 explains why it was needed.
- A global-move variant (P = 32, T = 0.05) does one local and one global sweep per step, at half the steps.
- Each read returns its lowest-QUBO-energy slice.

Tests check that:

- at P = 1 the kernel is SA at constant T, trajectory for trajectory (any Γ);
- its stationary distribution at P = 1 is Boltzmann (total-variation distance < 0.05);
- the Metropolis threshold equals min(1, e^{−ΔE/T});
- J⊥ → −(PT/2) ln(Γ/PT) as Γ → 0;
- at Γ → 0 frozen slices stay aligned under local moves;
- on random 3-variable QUBOs SQA finds the brute-force minimum.

**Other samplers (same QUBO):**

- **SA-neal**: dwave-neal with its default β range and schedule. We call neal directly on exactly the BQM that qcore's `QUBO.solve_sa` builds, because `solve_sa` returns only the best read; a test checks that the two agree.
- **SA-numpy**: the SQA kernel with the slice coupling removed and a geometric T schedule using neal's default range, run as one chain per read.
- **SA-numpy ×P**: P independent chains per read at B/P sweeps each, returning the best chain. This is SQA's **decoupled control**: same chains, same sweeps, same best-of-P readout, but a classical temperature anneal instead of a Γ anneal.
- **dSB**: discrete simulated bifurcation (Goto et al., Sci. Adv. 5, eaav2372 (2019); Sci. Adv. 7, eabe7953 (2021)), 64 trajectories, with local fields carried by an ancilla spin (copied from experiments 14/27).
- **uniform**: R uniform bitstrings per instance, seeded by a hash of the instance name, through the same repair.

**Baselines on the real objective, in the feasible space:**

- greedy: cheapest free cell / Chvátal / out-minus-in-degree order / majority-opposite side;
- LS from greedy, using only feasibility-preserving moves: 2-swaps of the assignment; dropping redundant sets or replacing two sets by one; insertion moves in the order; single flips for MaxCut;
- RR-LS: random feasible starts plus LS, repeated until the instance's median SQA wall-clock is used up;
- exact solvers: Hungarian for assignment; brute force over n! orders for ordering; HiGHS MILP (`scipy.optimize.milp`, 30 s limit) for set cover; MaxCut by brute force over 2^{n−1} states for n ≤ 22 and HiGHS MILP above.

**Equal-budget rule.** Every QUBO sampler gets B = 4 096 sweep-equivalents per returned sample, i.e. B·N single-variable proposals (Metropolis) or local-field evaluations (dSB). Concretely:

- SQA with P slices runs B/P Monte Carlo steps: 512 at P = 8 and 128 at P = 32 (half that with global moves);
- SA-neal and SA-numpy run B sweeps per read;
- dSB runs B·32/64 = 2 048 steps of 64 trajectories;
- all samplers return 32 samples (dSB returns 64);
- uniform draws the same 32 samples;
- RR-LS gets equal wall-clock instead of equal evaluations.

We report wall-clock for everything.

**Metrics per instance:**

- P(feasible raw);
- the ratio OPT/objective (MaxCut: cut/OPT, so 1 = optimal) for the best raw-feasible sample, and for the best repaired sample;
- the mean repaired ratio over samples;
- the QUBO-energy ratio E_OPT/E_min, the penalty-landscape view as in experiment 30.

Means have bootstrap 95 % CIs over instances (`qcore.stats.bootstrap_ci`). Paired SQA-minus-comparator differences are taken per instance, with CIs and win/loss/tie counts. The **audit** enumerates all 2ⁿ states of every ≤ 20-qubit instance: assignment n = 4 and MaxCut n = 16 from the benchmark, plus set cover 8 × 5 (17–19 qubits) and ordering n = 4 (16 qubits), because those families' benchmark sizes exceed 20 qubits.

## 4. Experimental setup

| item | value |
|---|---|
| instances | 4 families × 3 sizes × 3 seeds = 36 (27 penalty + 9 MaxCut); audit: 12 instances ≤ 20 qubits |
| sizes (qubits) | assignment 16 / 36 / 64; set cover 56 / 94 / 161 (mean); ordering 25 / 36 / 49; MaxCut 16 / 32 / 64 |
| budget | B = 4 096 sweep-equivalents × 32 reads per instance and sampler; budget sweep ×0.25 / ×1 / ×4 on the 12 middle-size instances |
| SQA grid | P ∈ {8, 32} × T ∈ {0.01, 0.05, 0.2}; + global moves (P = 32, T = 0.05); Γ 3 → 10⁻³ linear |
| backend | `numpy` via `qcore.get_backend` (contract only: no circuits are simulated; SQA is our own numpy code, neal via dimod) |
| seed | 0 (instance seeds 0, 1, 2; solver seeds hashed from instance name) |
| hardware | Apple Silicon laptop, Python 3.13, load average ≈ 39 from concurrent experiments |
| wall-clock | `--quick` 14 s; full run **504 s**; tests (16) ≈ 15 s |

## 5. Results

All numbers are from `results/results.json`. The headline SQA configuration is P = 32, T = 0.01, the grid point with the best mean repaired ratio over the 27 penalty instances. It was **chosen after the fact on the same instances**, which favours SQA.

### 5.1 Encoding audit (all 2ⁿ states, ≤ 20 qubits)

On 12/12 audit instances (3 per family; 16, 17–19, 16 and 16 qubits), every QUBO ground state is feasible and optimal, the ground energy equals OPT, and zero penalty implies feasibility. Feasible states make up 0.037 % of the 2¹⁶ states for assignment and ordering, 60 % for set cover (x part only) and 100 % for MaxCut. The encodings are exact. Any shortfall below is the sampler's, not the proxy's (docs/04 checklist item 2).

### 5.2 Main comparison (mean [95 % CI] over 9 instances per family; best of 32 samples)

OPT / objective **after repair**:

| solver | assignment | set cover | ordering | MaxCut |
|---|---|---|---|---|
| SQA (P = 32, T = 0.01) | 1.000 [1.00, 1.00] | 0.964 [0.93, 1.00] | 0.922 [0.81, 1.00] | 1.000 |
| SA, 32 decoupled chains (control) | 1.000 [1.00, 1.00] | 0.981 [0.95, 1.00] | 1.000 [1.00, 1.00] | 1.000 |
| SA-neal | 0.959 [0.90, 1.00] | 0.974 [0.94, 1.00] | 0.900 [0.78, 1.00] | 1.000 |
| SA-numpy (1 chain) | 0.979 [0.95, 1.00] | 0.974 [0.94, 1.00] | 0.867 [0.72, 1.00] | 1.000 |
| dSB (64 traj.) | 0.966 [0.92, 1.00] | 0.981 [0.95, 1.00] | 0.830 [0.67, 0.96] | 1.000 |
| uniform + repair | 0.735 [0.62, 0.86] | 0.921 [0.86, 0.98] | 0.583 [0.45, 0.73] | 0.721 [0.68, 0.76] |
| greedy (real objective) | 0.871 [0.82, 0.92] | 0.940 [0.89, 0.98] | 0.563 [0.52, 0.62] | 0.918 [0.89, 0.94] |
| LS from greedy | 0.986 [0.97, 1.00] | 0.940 [0.89, 0.98] | **1.000** | 0.953 [0.94, 0.97] |
| RR-LS, equal wall-clock | **1.000** | **1.000** | **1.000** | **1.000** |
| exact | Hungarian ≤ 12 µs | HiGHS ≤ 0.02 s | n! ≤ 3.1 ms | ≤ 2.3 ms (n = 16), HiGHS ≤ 0.93 s (n = 64) |

The best-of-32 repaired ratio saturates at 1.0 on the small sizes. The spread shows at the largest size of each penalty family (mean of 3):

- **assignment n = 8**: SQA 1.000, SA-neal 0.878, SA-numpy 0.936, dSB 0.897, uniform 0.532, LS 0.972.
- **set cover 60 × 40**: SQA 0.891, SA-neal 0.921, dSB 0.944, greedy / LS 0.921, uniform 0.800.
- **ordering n = 7**: SQA 0.767, SA-neal 0.867, SA-numpy 0.600, dSB 0.711, greedy 0.524, LS 1.000.

RR-LS is optimal on all 36 instances, with 0.15–3.1 s budgets and 487–20 994 restarts. Insertion LS from the greedy order solves every ordering instance in ≤ 6 ms. All exact solvers finish in under 1 s at every size, so none reaches its limit here.

### 5.3 Raw samples and the penalty-landscape view

| solver | P(feasible raw) a / sc / o | raw ratio (feasible only) a / sc / o | QUBO-energy ratio a / sc / o | mean repaired ratio per sample a / sc / o |
|---|---|---|---|---|
| SQA (P = 32, T = 0.01) | 1.00 / **0.51** / 1.00 | 1.000 / **0.513** / 0.922 | 1.000 / **0.216** / 0.922 | 0.905 / 0.786 / 0.673 |
| SA, 32 decoupled chains | 1.00 / 0.91 / 1.00 | 1.000 / 0.785 / 1.000 | 1.000 / 0.785 / 1.000 | 0.931 / 0.841 / 0.805 |
| SA-neal | 1.00 / 0.97 / 1.00 | 0.959 / 0.866 / 0.900 | 0.959 / 0.866 / 0.900 | 0.760 / 0.836 / 0.449 |
| SA-numpy | 0.99 / 0.95 / 1.00 | 0.979 / 0.861 / 0.867 | 0.979 / 0.861 / 0.867 | 0.750 / 0.824 / 0.433 |
| dSB | 0.72 / 0.75 / 0.56 | 0.946 / 0.624 / 0.752 | 0.946 / 0.560 / 0.752 | 0.690 / 0.812 / 0.377 |
| uniform | 0.00 / 0.20 / 0.00 | — / 0.427 / — | 0.116 / 0.055 / 0.019 | 0.533 / 0.758 / 0.310 |

(a = assignment, sc = set cover, o = ordering. Set-cover CIs: SQA P(feasible) [0.39, 0.63], energy ratio [0.16, 0.29]; SA-neal [0.93, 0.99], [0.79, 0.94].)

On set cover, SQA's raw samples are covers only half the time. Those that are covers carry about twice the optimal number of sets (raw ratio 0.51), and the slack bits are unsettled (energy ratio 0.22). The greedy repair then does most of the work: uniform + repair already reaches 0.921. On one-hot assignment and ordering, SQA's raw samples are feasible (P = 1.00) and as good as SA's. The "mean per sample" column favours SQA and SA ×32, because their samples are already the best of P slices or chains.

### 5.4 Does SQA beat SA? Paired differences on the 27 penalty instances (SQA − comparator, bootstrap 95 % CI, wins/losses/ties)

| comparison | Δ ratio after repair | Δ QUBO-energy ratio |
|---|---|---|
| SQA (P32, T0.01) − SA-neal | +0.018 [−0.040, +0.073], 4/2/21 | **−0.196 [−0.329, −0.065]**, 4/10/13 |
| SQA (P32, T0.01) − SA-numpy (1 chain) | +0.022 [+0.001, +0.047], 5/1/21 | −0.189 [−0.315, −0.069], 5/9/13 |
| SQA (P32, T0.01) − SA ×32 decoupled control | **−0.032 [−0.076, −0.003]**, 0/4/23 | **−0.216 [−0.318, −0.118]**, 0/11/16 |
| SQA (P32, T0.01) − dSB | +0.036 [+0.002, +0.077], 5/2/20 | −0.040 [−0.136, +0.050], 8/9/10 |
| SQA (P32, T0.01) − uniform + repair | +0.216 [+0.140, +0.292], 18/0/9 | +0.649 [+0.512, +0.783], 27/0/0 |
| SQA (P32, T0.01) − LS from greedy (ms) | −0.013 [−0.061, +0.022], 4/3/20 | |
| SQA (P32, T0.01) − RR-LS (equal wall-clock) | **−0.038 [−0.082, −0.006]**, 0/5/22 | |
| SQA (P8, T0.05) − SA-neal (best specified config) | +0.010 [−0.031, +0.051], 5/4/18 | −0.189 [−0.310, −0.073], 4/11/12 |
| SQA (P32, T0.05) − SA-neal | −0.037 [−0.099, +0.028], 2/9/16 | −0.288 [−0.415, −0.163], 1/17/9 |
| SQA (P8, T0.2) − SA-neal | −0.096 [−0.154, −0.047], 0/14/13 | −0.355 [−0.469, −0.238], 0/21/6 |
| SQA (P32, T0.2) − SA-neal | −0.120 [−0.194, −0.058], 0/14/13 | −0.501 [−0.599, −0.395], 0/24/3 |
| SQA (P32, T0.05, +global) − SA-neal | −0.062 [−0.126, −0.007], 2/7/18 | −0.328 [−0.444, −0.206], 1/19/7 |

The two positive intervals that exclude 0 (vs single-chain SA-numpy and vs dSB) belong to a configuration chosen as the best of six on the same instances. Against the matched decoupled control, which has the same chains, sweeps and best-of-P readout, the sign reverses. Per family, the headline's gain over SA-neal is on assignment (+0.041 [0.000, +0.103], 2/0/7, all at n = 8), where the decoupled control also scores 1.000. The effect comes from running 32 short parallel anneals, not from the transverse field. On MaxCut every sampler is optimal on 9/9 instances (Δ = 0); T = 0.2 costs SQA −0.035 to −0.087 even there.

### 5.5 SQA sensitivity to P, T and global moves (mean over 9 instances: repaired ratio / energy ratio / P(feasible raw) / fraction of reads whose P slices agree at the end)

| config | assignment | set cover | ordering | MaxCut |
|---|---|---|---|---|
| P = 8, T = 0.01 | 0.943 / 0.936 / 0.93 / 0.22 | 0.964 / 0.390 / 0.53 / 0.13 | 0.978 / 0.978 / 0.97 / 0.16 | 1.000 / 1.000 / 1.00 / 0.28 |
| P = 8, T = 0.05 | 0.997 / 0.997 / 0.98 / 0.95 | 0.960 / 0.253 / 0.52 / 0.26 | 0.907 / 0.907 / 1.00 / 0.97 | 1.000 / 1.000 / 1.00 / 0.97 |
| P = 8, T = 0.2 | 0.903 / 0.848 / 0.41 / 0.97 | 0.910 / 0.134 / 0.46 / 0.37 | 0.733 / 0.678 / 0.40 / 0.98 | 0.965 / 0.965 / 1.00 / 0.96 |
| P = 32, T = 0.01 | 1.000 / 1.000 / 1.00 / 0.11 | 0.964 / 0.216 / 0.51 / 0.03 | 0.922 / 0.922 / 1.00 / 0.07 | 1.000 / 1.000 / 1.00 / 0.10 |
| P = 32, T = 0.05 | 0.945 / 0.876 / 0.57 / 0.09 | 0.930 / 0.156 / 0.48 / 0.03 | 0.848 / 0.830 / 0.59 / 0.09 | 0.978 / 0.978 / 1.00 / 0.06 |
| P = 32, T = 0.2 | 0.860 / 0.640 / 0.14 / 0.15 | 0.922 / 0.126 / 0.44 / 0.04 | 0.691 / 0.457 / 0.15 / 0.19 | 0.913 / 0.913 / 1.00 / 0.09 |
| P = 32, T = 0.05, + global | 0.902 / 0.848 / 0.51 / 0.08 | 0.970 / 0.156 / 0.48 / 0.03 | 0.774 / 0.737 / 0.53 / 0.07 | 0.977 / 0.977 / 1.00 / 0.05 |
| SA ×8 decoupled | 0.997 / 0.997 / 1.00 | 0.971 / 0.813 / 0.93 | 0.944 / 0.944 / 1.00 | 1.000 / 1.000 / 1.00 |
| SA ×32 decoupled | 1.000 / 1.000 / 1.00 | 0.981 / 0.785 / 0.91 | 1.000 / 1.000 / 1.00 | 1.000 / 1.000 / 1.00 |

Three patterns stand out:

- **T matters most.** T = 0.2 is the worst setting everywhere. On the one-hot families the prescribed T = 0.05 is adequate at P = 8, but at P = 32 it leaves P(feasible) at 0.57–0.59. That is why the colder T = 0.01 was added.
- **Slices do not re-merge at P = 32.** Only 3–11 % of P = 32 reads end with all slices equal. With 128 Monte Carlo steps, imaginary-time domain walls do not annihilate, so the readout is effectively the best of 32 partly coupled chains, and the decoupled control does that better. At P = 8, T = 0.05, 95–97 % of reads collapse to one configuration on the one-hot and MaxCut families, which is the behaviour of a real anneal. That configuration is level with SA (§5.4).
- **Global moves do not help** (0.882 vs 0.908 pooled at equal budget).

On set cover no SQA configuration gets the energy ratio above 0.39 or P(feasible) above 0.53. SA gets 0.79–0.87 and 0.91–0.97.

### 5.6 Budget sweep (12 middle-size instances; SQA P = 32, T = 0.01 vs SA-neal vs SA ×32; mean repaired ratio / energy ratio)

| family | budget | SQA | SA-neal | SA ×32 |
|---|---|---|---|---|
| set cover 40 × 25 | ×0.25 / ×1 / ×4 | 1.000 / 0.176 → 1.000 / 0.211 → 0.967 / 0.264 | 0.967 / 0.776 → 0.967 / 0.856 → 1.000 / 0.926 | 1.000 / 0.667 → 1.000 / 0.830 → 1.000 / 0.925 |
| ordering n = 6 | ×0.25 / ×1 / ×4 | 0.889 → 1.000 → 1.000 | 0.889 → 0.889 → 0.889 | 1.000 → 1.000 → 1.000 |
| assignment n = 6, MaxCut n = 32 | all | 1.000 | 1.000 | 1.000 |

A 16× budget range moves SQA's set-cover energy ratio from 0.18 to 0.26. SA's rises from 0.78 to 0.93 over the same range. SQA's gap is a temperature floor, not a shortage of sweeps. SQA's 4× budget costs 7.4 s per solve on set cover 40 × 25, against 0.85 s for neal.

### 5.7 Wall-clock per solve (mean per size, smallest → largest)

- **SQA (P = 32, T = 0.01)**: 0.15–0.71 s (assignment), 0.76–2.98 s (set cover), 0.75–0.97 s (ordering), 0.22–1.05 s (MaxCut).
- **SA-neal (compiled C)**: 0.02–0.44 s.
- **dSB**: 0.04–0.31 s.
- **SA-numpy**: 0.31–3.27 s.
- **LS from greedy**: 0.04–6 ms.
- **Exact solvers**: 12 µs (Hungarian) to 0.93 s (HiGHS, MaxCut n = 64).

Figures:

- `results/ratio_after_repair.png`: repaired ratio per family and solver.
- `results/p_feasible_raw.png`: P(feasible raw) per solver.
- `results/energy_ratio.png`: penalty-landscape view.
- `results/sqa_sensitivity.png`: repaired and energy ratio vs T for P = 8 and 32, with SA-neal and RR-LS reference lines.
- `results/budget_sweep.png`: the budget sweep.

## 6. Discussion & limitations

1. **Answer to the question.** No. At equal proposal budget, a transverse-field sampler does not change the picture from experiments 30/26/04/27. After repair SQA is level with SA. It is worse than SA on the penalty landscape itself, and worse than the same chains annealed classically. Like SA, it is beaten by a local search that moves only between feasible solutions of the real objective: RR-LS is optimal on 36/36 instances, and a single LS from greedy reaches 0.94–1.00 in milliseconds. This is the expected "SQA ≈ SA, both below local search" outcome, and in the controlled comparison it is slightly worse than that.
2. **Why: the penalty sets the energy scale.** A fixed-temperature anneal can only resolve objective differences above T. After normalisation by the largest coefficient, one set of the slack set-cover QUBO is worth 0.006–0.021 in the units where T ∈ {0.01, 0.05, 0.2}. SQA therefore cannot tell a cover with a few extra sets from the optimum: its raw covers carry about 2 × OPT sets (raw ratio 0.51) and half its samples violate the cover (P(feasible) 0.51). The neal-style SA schedule cools to 1 % acceptance of the smallest coefficient, T_cold = 0.0014–0.009 on set cover, which is below every SQA temperature. On assignment the same rule stops at T_cold = 0.11, hotter than SQA's T ≤ 0.05, and there SQA is competitive. D-Wave hardware has the same problem: auto-scaling to the largest coefficient plus a fixed physical temperature. On the one-hot families, where one unit of the objective is 0.02–0.1 of the scale, SQA at T ≤ 0.05 is level with SA.
3. **SQA is a classical algorithm.** Nothing here runs on quantum hardware. Discrete-time path-integral Monte Carlo is a model of an idealised, closed-system, thermalised annealer; it is not a D-Wave emulator (no noise, no control error, no freeze-out schedule). Its known advantages over SA come from tunnelling through tall, thin barriers (Crosson & Harrow; Denchev et al.). Penalty landscapes offer broad, flat-bottomed barriers instead, which is where SQA's advantage is least expected. At P = 32 with 128 Monte Carlo steps the slices never re-merge (3–11 %). The equal-budget rule charges SQA P proposals per sweep, as Heim et al. do, and gives it few steps at large P. A continuous-time SQA, a longer anneal (the ×4 point did not help on set cover) or a Γ₀ tuned per family could change individual numbers.
4. **Parameters were not exhaustively tuned.** SQA had six (P, T) points plus one global-move variant. The headline is the best of those on the same instances, so it is optimistic for SQA. T = 0.01 lies outside the specified grid. On the other side, SA used neal's default schedule and dSB the default c₀ and Δt, so neither was tuned either. Penalty weights are the "max cost + 1" rules; a smaller λ could help every sampler. The first slack-bit coefficient scale (48 vs 160) is set by the instance.
5. **Equal budget.** The QUBO samplers are matched on single-variable proposals or field evaluations per returned sample (B·N). RR-LS is matched on wall-clock to the median SQA run. In numpy, SQA's wall-clock is comparable to SA-numpy's and 5–12× neal's (compiled C), so a wall-clock match would favour neal further. The uniform sampler draws the same 32 samples per instance, seeded per instance, through the same repair. It is not matched on evaluations, which would favour it.
6. **Raw vs repaired, and the repair as a baseline (docs/04 checklist items 3 and 8).** The set-cover repair is a greedy set cover, so uniform + repair already scores 0.921 and greedy alone 0.940. Set-cover numbers after repair say more about the repair than about the sampler; the raw ratio and the energy ratio are the sampler's own. The Hungarian repair never looks at costs.
7. **Ceiling effects.** The best of 32 repaired samples is optimal on most small instances for every non-uniform method. The discriminating quantities are the per-sample mean, the raw and energy ratios, and the largest size of each family. Our instances are small (≤ 166 qubits, n ≤ 8 for the one-hot families) because every sampler is pure numpy. Exact solvers take ≤ 1 s at every size here: Hungarian is polynomial, ordering is n! ≤ 5 040, and HiGHS solved set cover ≤ 60 × 40 in ≤ 0.02 s and MaxCut n = 64 in ≤ 0.93 s (checklist item 10).
8. **docs/04 checklist.**
   - Items 1, 7 and 8: strongest baselines, exact optima, the decoupled-replica structure-removing control, bootstrap CIs over 9–27 instances, a uniform null at equal samples.
   - Item 2: proxy audit by enumeration; energy equals objective on feasible states (test).
   - Item 3: raw and repaired quality reported separately.
   - Items 4 and 5: no warm starts, horizons or lossy pre-processing were inherited.
   - Item 6: everything is classical and simulable by construction.
   - Item 9: feasibility is checked on every sample.
   - Not covered: instance seeds were not reshuffled for a second replication (only 3 seeds per size), and a GA at equal evaluations was not run.

## 7. Reproduce

```
cd experiments/35-simulated-quantum-annealing-qubo
uv sync
uv run pytest -q                  # 16 tests, ≈ 15 s (incl. a --quick smoke run)
uv run python run.py --quick      # ≈ 14 s
uv run python run.py              # ≈ 8.5 min on a loaded laptop (504 s)
uv run python run.py --replot     # redraw figures from results/results.json
```

## References

- Santoro, G. E., Martoňák, R., Tosatti, E., Car, R. "Theory of quantum annealing of an Ising spin glass", Science 295, 2427 (2002), arXiv:cond-mat/0205280.
- Martoňák, R., Santoro, G. E., Tosatti, E. "Quantum annealing by the path-integral Monte Carlo method: the two-dimensional random Ising model", PRB 66, 094203 (2002).
- Heim, B., Rønnow, T. F., Isakov, S. V., Troyer, M. "Quantum versus classical annealing of Ising spin glasses", Science 348, 215 (2015), arXiv:1411.5693.
- Rønnow, T. F. et al. "Defining and detecting quantum speedup", Science 345, 420 (2014), arXiv:1401.2910.
- Katzgraber, H. G., Hamze, F., Andrist, R. S. "Glassy chimeras could be blind to quantum speedup: designing better benchmarks for quantum annealing machines", PRX 4, 021008 (2014), arXiv:1401.1546.
- Isakov, S. V., Zintchenko, I. N., Rønnow, T. F., Troyer, M. "Optimised simulated annealing for Ising spin glasses", Comput. Phys. Commun. 192, 265 (2015), arXiv:1401.1084.
- Lucas, A. "Ising formulations of many NP problems", Front. Phys. 2, 5 (2014), arXiv:1302.5843.
- Goto, H., Tatsumura, K., Dixon, A. R. "Combinatorial optimization by simulating adiabatic bifurcations in nonlinear Hamiltonian systems", Sci. Adv. 5, eaav2372 (2019).
- Goto, H. et al. "High-performance combinatorial optimization based on classical mechanics", Sci. Adv. 7, eabe7953 (2021).
- Crosson, E., Harrow, A. W. "Simulated quantum annealing can be exponentially faster than classical simulated annealing", FOCS 2016, arXiv:1601.03030.
- Denchev, V. S. et al. "What is the computational value of finite-range tunneling?", PRX 6, 031015 (2016), arXiv:1512.02206.
- Glover, F., Kochenberger, G., Du, Y. "A tutorial on formulating and using QUBO models", arXiv:1811.11538.
- Huangfu, Q., Hall, J. A. J. "Parallelizing the dual revised simplex method" (HiGHS), Math. Prog. Comp. 10, 119 (2018).
- Experiments 04, 14, 26, 27 and 30 of this repository (penalty-QUBO findings; SB and slack set-cover code copied from 14/27).
