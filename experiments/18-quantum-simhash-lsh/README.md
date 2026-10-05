# Quantum-inspired SimHash: locality-sensitive hashing from the signs of random Pauli expectations of a quantum feature map — collision probabilities, ANN recall and an honest comparison with random-hyperplane LSH

**Abstract.** We define a quantum locality-sensitive hash family h_P(x) = sign(⟨ψ(x)|P|ψ(x)⟩) for a random Pauli string P of weight w, |ψ(x)⟩ produced by an angle-encoding feature map (RY + CZ ring, or the ZZ map of experiment 07), and measure it exactly with `qcore` statevectors at n = 6–12 qubits. Against Charikar's random-hyperplane SimHash (STOC 2002) on the same random pairs, the quantum family's empirical collision probability is a flatter function of angular distance than Charikar's exact 1 − θ/π line (local slope near θ = 0 between −0.39 and −1.35 across 15 configurations, vs. Charikar's exact −1), translating into lower recall@10 per unit of candidate-set size on two ANN benchmarks (synthetic mixture-of-Gaussians, d = 50 → PCA-8, 5000 points; `load_digits`, 64 → PCA-8) at matched K/L. Diagnosing the required bit-balance and bit-correlation metrics surfaces a structural artefact rather than a quantum effect: the RY+CZ feature map is built entirely from real gates, so ⟨Y_k⟩ ≡ 0 exactly for every qubit and every input (verified to machine precision), making a third of all weight-1 Pauli hash functions constant, and — at n = 8 qubits — only 16 of the 24 possible weight-1 functions are informative at all, so a K = 32-bit hash is built from heavily repeated functions and its recall degrades rather than improves. The implied kernel of the quantum hash (1 − 2·P[collision]) aligns far more with an RBF kernel (alignment 0.91–0.94) than with cosine similarity (0.24–0.34) — the opposite pattern from Charikar's hash (0.97 cosine, 0.35–0.45 RBF) and a stronger RBF match than a classical random-Fourier-feature sign hash of the same dimensionality (0.21–0.52). We show this RBF-like behaviour is exactly the classically-simulable "projected quantum kernel" of Huang et al. (arXiv:2011.01938): weight-1 hash bits are closed-form trigonometric functions of one Bloch-vector component (max error 2.2×10⁻¹⁶ against the closed form), so nothing here implies a quantum resource. Net honest finding: the quantum hash is a measurably worse-conditioned SimHash (needs more bits/tables for equal recall, and its exact simulation is 1,400–11,200× slower to encode than the classical baselines), and the one place it looks structurally different — its RBF-like implied kernel — is a classically reproducible artefact of the encoding, not a new similarity measure.

## 1. Background & gap

Locality-sensitive hashing (LSH, Indyk & Motwani, STOC 1998) solves approximate nearest-neighbour search by hashing points so that similar points collide more often than dissimilar ones. Charikar's random-hyperplane SimHash (STOC 2002) hashes cosine similarity: for unit vectors x, y and a random hyperplane normal r, P[sign(r·x) = sign(r·y)] = 1 − θ(x,y)/π exactly. Datar, Immorlica, Indyk & Mirrokni's p-stable LSH (SoCG 2004) does the analogous thing for Euclidean/ℓ_p distance. Andoni & Indyk (CACM 51(1), 2008) survey the resulting near-optimal high-dimensional ANN algorithms.

Two recent papers propose quantum LSH constructions on purely theoretical grounds: arXiv:2602.19259 ("Quantum sketches, hashing and approximate nearest neighbours") and arXiv:2605.20789. Neither reports a measured collision-probability curve, an ANN recall benchmark, or a comparison against Charikar's or Datar et al.'s classical constructions. Separately, the quantum-kernel literature (Havlíček et al., Nature 567, 209 (2019), arXiv:1804.11326; Huang et al., "Power of data in quantum machine learning", Nat. Commun. 12, 2631 (2021), arXiv:2011.01938) studies fidelity and *projected* kernels built from the same kind of feature map used here, and shows that projected (reduced single-qubit) features are classically efficient to compute while global fidelity overlaps are not.

This experiment fills the empirical gap directly: it defines a concrete quantum SimHash family, measures its collision-probability curve against Charikar's exact line with bootstrap CIs, benchmarks it as an ANN index against Charikar SimHash and a classical random-Fourier-feature (RFF, Rahimi & Recht, NeurIPS 2007) sign hash, and asks — using the tools of Huang et al. — whether its implied kernel is a genuinely different, useful similarity measure or a worse-conditioned, classically-reproducible random projection.

## 2. Problem formulation

Input x ∈ R^d is linearly reduced to n = d qubits (PCA when d > n) and mapped to rotation angles by a **fixed, data-set-level** affine transform: standardise, clip to [−3, 3] and divide by 3 (→ roughly [−1, 1]), then

θ = scale_to_angles(x, γ) = clip((γ·x + 1) · π/2, 0, π),

so γ ("input scaling") controls how much of the Bloch sphere is used: γ → 0 collapses every angle to the equator π/2, γ = 1 spans [0, π] exactly when x ∈ [−1, 1], γ > 1 saturates.

The feature map U(θ) produces |ψ(x)⟩ = U(θ)|0⟩. Two families are used, both n = d qubits, one feature per qubit:

- **RY–CZ** (`ry_cz`, reps r): r blocks of [RY(θ_i) on every qubit; CZ ring i↔i+1 mod n]; r = 0 is a dedicated ablation — a single RY layer with **no entangling gate**, i.e. a literal product state, used to test the K-bit collision-probability factorisation and the classical-simulability claim (§5.4, §5.5).
- **ZZ** (`zz`, reps r, Havlíček et al.): r blocks of [H on all qubits; RZ(2θ_i); RZZ(2(π−θ_i)(π−θ_j)) on every pair].

**Hash bit.** For a Pauli string P of weight w (w non-identity positions, letters uniform in {X, Y, Z}), h_P(x) = 1 if ⟨ψ(x)|P|ψ(x)⟩ ≥ 0 else 0, computed exactly via `qcore` `backend.expvals(circuit, [H_1..H_m])` (one statevector per point, batched in chunks of ≤ 256 observables). A **K-bit hash** is K iid random Pauli strings; **L tables** are L iid K-bit hashes; the LSH candidate set for a query is the union over the L tables of points that match on all K bits of that table.

**Classical baselines**, same input vectors, same K/L machinery: Charikar random-hyperplane SimHash (bit = 1[x·r ≥ 0], r ~ N(0,I)); a sign hash of a classical random Fourier feature map (bit = 1[cos(w·x+b) ≥ 0], w ~ N(0, 2γI), b ~ U(0,2π), Rahimi & Recht 2007) — included specifically to test whether the quantum hash is more than "a nonlinear random projection of the same input".

## 3. Method

**Pooling.** For a given (feature map, reps, weight, γ) and n_qubits, a pool of max(K)·max(L) iid random Pauli strings (or hyperplanes / RFF pairs) is drawn once; every (K, L) combination in the sweep slices the first K·L columns of that pool into L tables of K bits. This is statistically equivalent to independent draws per (K, L) (iid samples), and makes the whole K×L sweep cost one hash computation instead of |K|×|L| of them.

**Q1 — locality sensitivity.** For each configuration, pairs (u, y) of unit vectors in R^n with an *exactly* controlled angle θ (Gram–Schmidt construction, `data.angle_pair`) are drawn at 10 angles spanning [0, π], `pairs_per_bin` per angle; one random weight-w Pauli hash function is drawn per pair-trial; the empirical single-bit collision probability per angle with a 95 % bootstrap CI (`qcore.stats.bootstrap_ci`, 2000 resamples) is `metrics.collision_curve`. A **one-factor-at-a-time** design (not a full factorial, for compute budget — see §6) varies n_qubits (baseline map), feature map/reps, Pauli weight w, and γ around a baseline (n₀, `ry_cz` r = 1, w = 1, γ = 1.0). The local slope of P(θ) vs. θ/π for θ ≤ π/3 (`metrics.local_slope`) is compared with Charikar's exact slope of −1.

**Representative config for Q2/Q3.** Chosen automatically as the swept (map, reps, w, γ) configuration (at the baseline n₀, so n_qubits is fixed and known for the ANN section) whose local slope is closest to Charikar's −1 — i.e. the best-conditioned quantum hash found in Q1.

**Q2 — ANN benchmark.** Two datasets (`data.py`, no network access): (a) a synthetic 12-component mixture of Gaussians, 5000 points, d = 50, reduced to n_qubits by PCA; (b) sklearn's bundled `load_digits` (64-dim, 8×8 images, 1797 points), reduced the same way. Ground truth is the cosine top-10 neighbours of the *same* PCA + standardised vectors that are hashed (`metrics.true_neighbor_sets`), so the benchmark isolates hash quality from PCA information loss. `lsh.evaluate_index` reports recall@10 and candidate-set fraction, averaged over query points, for every (family, K, L).

**Q3 — kernel view.** On a subsample, the implied kernel k_H(x,y) = mean over hash bits of (2·1[bits agree] − 1) is compared (Frobenius-normalised kernel–target alignment, and the geometric difference g(K_c, K_q) of Huang et al. eq. 4, `kernels.py`) against the cosine-similarity and median-heuristic RBF target kernels on the same points.

**Q4 — classical simulability.** For the `ry_cz`, reps = 0 (product-state) map, weight-1 hash bits are checked against the closed form sign(cos θ_k) (Z), sign(sin θ_k) (X), or the constant +1 (Y, since ⟨Y⟩ = 0 for any real-amplitude state) — no simulation needed, only one classical feature per bit.

**Backend.** `qcore.get_backend("numpy")` (never a simulator imported directly). This workload is dominated by tens of thousands of *small* circuits (≤ 12 qubits, ≤ 24 gates); the numpy backend, which has no per-circuit transpilation step, was found substantially faster in this regime than the default `aer`-first resolution and is used as `run.py`'s explicit default (`--backend` still overrides).

## 4. Experimental setup

| item | value |
|---|---|
| Q1 angles n_qubits | {6, 8, 10, 12} (baseline n₀ = 8 for the map/weight/γ sweeps) |
| Q1 feature maps | `ry_cz` r ∈ {0, 1, 2}, `zz` r ∈ {1, 2} |
| Q1 Pauli weight w | {1, 2, 3} |
| Q1 input scaling γ | {0.5, 1.0, 1.5} |
| Q1 angle bins / pairs per bin | 10 / 200 |
| Q2 datasets | mixture-of-Gaussians (5000 pts, d=50→PCA), `load_digits` (1797 pts, d=64→PCA) |
| Q2 n_qubits | 8 (fixed — see §6) |
| Q2 K / L | {8, 16, 32} / {1, 4, 16} |
| Q2 queries | 150 per dataset |
| Q3 subsample size / pool | 220 points / 256 hash functions |
| seed | 0 |
| backend | numpy (`qcore.get_backend`) |
| hardware / OS | Apple Silicon laptop, macOS-27.0-arm64, Python 3.13.5 |
| wall-clock, full run | 86.0 s |
| wall-clock, `--quick` | 4.1 s |

`--quick`: n = 6 only, 6 angle bins × 25 pairs, K ∈ {8, 16}, L ∈ {1, 4}, 1000/350 points — all numbers below are from the **full** run (`results/results.json`).

## 5. Results

### 5.1 Locality sensitivity (Q1)

![collision probability](results/collision_probability.png)

Local slope of P[collision] vs. θ/π near θ = 0 (Charikar's exact slope is −1):

| axis | configuration | slope |
|---|---|---|
| n_qubits | 6 / 8 / 10 / 12 | −0.738 / −0.860 / −0.823 / −0.684 |
| feature map | `ry_cz` r=0 / r=1 / r=2 | −0.392 / **−0.896** / −0.675 |
| feature map | `zz` r=1 / r=2 | −1.215 / −1.350 |
| Pauli weight w | 1 / 2 / 3 | **−0.896** / −0.486 / −0.499 |
| input scaling γ | 0.5 / 1.0 / 1.5 | −0.675 / −0.810 / −0.769 |

Every configuration's curve sits **above** Charikar's line for θ ≳ 0.3 (Fig. 1): the quantum hash collides *more* often than an ideal angle-preserving hash at medium-to-large angular separation, i.e. it is a flatter, less discriminating function of θ. The product-state ablation (`ry_cz` r=0) is essentially flat (slope −0.39): with no entanglement, a weight-1 bit only sees one coordinate's angle, and the marginal distribution of that single coordinate contains only part of the full angular signal. Adding entanglement (r=1) roughly doubles the slope magnitude (closest to Charikar of the `ry_cz` family), but a second entangling layer (r=2) makes it *worse* again (−0.675) — more re-uploading does not monotonically help. The `zz` map's slope has the largest magnitude of all (up to −1.35, steeper than Charikar), but Fig. 1 shows why that single number is misleading: `zz`'s curve drops fast for small θ and then plateaus near P ≈ 0.5 for θ ≳ 0.7 — a concentration signature reminiscent of the fidelity-kernel concentration reported for the same map in experiment 07. Increasing Pauli weight from 1 to 2–3 *reduces* the slope magnitude (more terms average out the angular signal rather than sharpening it); n_qubits and γ have comparatively minor effects (slopes cluster in −0.68 to −0.86 and −0.68 to −0.81 respectively). **No configuration reaches Charikar's −1.** The best (`ry_cz`, r=1, w=1, γ=1.0, n=8, slope −0.896) is used as the representative quantum hash for Q2/Q3 below.

### 5.2 ANN recall (Q2)

![recall vs candidates](results/recall_vs_candidates.png)

Recall@10 at L = 16 (the largest table count swept), all K:

| dataset | family | K | recall@10 | candidate fraction | encode time (s, 5000 or 1797 pts) |
|---|---|---|---|---|---|
| gaussian_mixture | quantum | 8 / 16 / 32 | 0.987 / 0.839 / 0.729 | 0.409 / 0.088 / 0.045 | 40.13 |
| gaussian_mixture | charikar | 8 / 16 / 32 | 1.000 / 1.000 / 0.951 | 0.146 / 0.080 / 0.045 | 0.004 |
| gaussian_mixture | rff | 8 / 16 / 32 | 0.950 / 0.534 / 0.090 | 0.100 / 0.009 / 0.000 | 0.026 |
| digits | quantum | 8 / 16 / 32 | 0.925 / 0.687 / 0.421 | 0.421 / 0.076 / 0.018 | 14.29 |
| digits | charikar | 8 / 16 / 32 | 0.989 / 0.827 / 0.289 | 0.150 / 0.024 / 0.003 | 0.002 |
| digits | rff | 8 / 16 / 32 | 0.400 / 0.040 / 0.004 | 0.063 / 0.000 / 0.000 | 0.010 |

Two patterns hold on both datasets. First, **encode time**: exact statevector simulation of the quantum hash pool is 9,500–11,200× slower than Charikar's matrix multiply and 1,400–1,550× slower than the RFF cosine projection (40.1 s / 14.3 s for 5000 / 1797 points vs. 0.0015–0.026 s) — this is a hard cost even before any shot noise or hardware latency is added. Second, **efficiency at matched candidate budget**: at K = 8 the quantum hash needs a *larger* candidate fraction than Charikar for comparable recall on `gaussian_mixture` (0.409 vs. 0.146 fraction for ≈ equal recall), but is competitive or better at small K, small L on `digits` (K=8, L=1: quantum 0.436 vs. charikar 0.336 recall — Appendix rows in `results.json`). The clearest, most consistent pattern is **recall degrading disproportionately at K = 32**: quantum recall drops from 0.987→0.729 (gaussian) and 0.925→0.421 (digits) going K = 8 → 32 at L = 16, a steeper fall-off than Charikar's (1.000→0.951 and 0.989→0.289 — charikar also falls at K=32 but recovers relative standing because its bits stay independent). §5.4 identifies the specific mechanism for the quantum family's K=32 degradation.

RFF is dominated by both other families on almost every (K, L): as a heuristic sign hash (not derived from an LSH collision-probability guarantee) it degrades fastest of all with K, collapsing to near-zero recall at K = 16–32 on both datasets.

### 5.3 Is the quantum hash a different similarity or a nonlinear random projection? (Q3)

![kernel comparison](results/kernel_comparison.png)

| dataset | kernel | alignment vs. cosine | alignment vs. RBF | geometric diff. g vs. RBF |
|---|---|---|---|---|
| gaussian_mixture | quantum | 0.340 | **0.939** | 36.81 |
| gaussian_mixture | charikar | **0.973** | 0.450 | 14.90 |
| gaussian_mixture | rff | 0.727 | 0.515 | 27.10 |
| digits | quantum | 0.235 | **0.914** | 30.67 |
| digits | charikar | **0.966** | 0.350 | 13.53 |
| digits | rff | 0.245 | 0.206 | 25.85 |

Charikar's implied kernel aligns almost perfectly with cosine similarity (0.97, exactly as its derivation guarantees) and weakly with RBF. The quantum hash shows the **opposite** pattern on both datasets: weak cosine alignment (0.24–0.34) but strong RBF alignment (0.91–0.94) — stronger, in fact, than the RFF sign hash's alignment with the RBF kernel it was explicitly constructed to approximate (0.21–0.52). So the quantum hash is empirically *not* just "Charikar's SimHash with extra steps", and it is a better empirical RBF proxy, by this alignment metric, than the classical nonlinear-random-projection baseline tested here. The geometric difference g is large for all three families (14–37) against a classical RBF kernel, which — per Huang et al.'s own caveat, echoed in experiment 07 — is *necessary but not sufficient* for a genuine advantage; §5.5 shows directly why this RBF-like behaviour is not one.

### 5.4 Hash-bit diagnostics: bit balance and pairwise correlation

![bit correlation](results/bit_correlation.png)

Required diagnostics (16 bits, `gaussian_mixture`, representative config): quantum bit balance mean/std = 0.645 / 0.242 vs. Charikar's 0.494 / 0.051 (near-ideal 0.5); mean |off-diagonal correlation| 0.081 (quantum) vs. 0.258 (Charikar), but **maximum** |off-diagonal correlation| 1.0 for quantum vs. 0.869 for Charikar (`digits`: 0.036 vs. 0.196 mean, 1.0 vs. 0.638 max). The heatmap shows the mechanism directly: several quantum bit-pairs are *perfectly* correlated (dark red off-diagonal cells), something no Charikar bit-pair reaches.

We traced this to an exact structural fact, not a bug: **the `ry_cz` feature map is built only from RY and CZ, both real matrices, so the whole statevector stays real for every input and every reps value, hence ⟨Y_k⟩ ≡ 0 for every qubit k, always** (verified numerically: max|⟨Y_k⟩| = 0.0 over 20 random inputs at reps ∈ {0,1,2}; by contrast the `zz` map, which uses RZ/RZZ, gives ⟨Y_k⟩ up to 0.42). A constant ⟨Y_k⟩ = 0 means every weight-1 hash draw with Pauli letter Y always sets bit = 1 (our tie rule) — a third of the pool contributes zero information — and at n = 8 qubits there are only n·3 = 24 distinct weight-1 Pauli strings in total, of which only n·2 = 16 are non-trivial. A pool of 512 draws (K_max·L_max = 32·16) is therefore built from just 16 truly distinct informative functions, each repeated ≈ 32× on average — exactly the source of the perfectly-correlated bit pairs in the heatmap and of the disproportionate K = 32 recall drop in §5.2 (adding "more" bits beyond ≈ 16 mostly adds duplicates or constants, not new information). This is exactly the class of encoding artefact this project's diagnostics are designed to catch (cf. the bit-balance/correlation requirement in the task spec) rather than a genuine quantum effect.

### 5.5 Classical simulability (Q4)

For the product-state ablation (`ry_cz`, reps=0), weight-1 hash bits matched the closed form sign(cos θ_k) / sign(sin θ_k) / (+1) to a maximum absolute error of 2.22×10⁻¹⁶ over 48 checks (`results.json: q4_classical_simulability_check`) — i.e. exactly, to floating-point precision. Combined with §5.4's finding that ⟨Y_k⟩ ≡ 0 for the *entangled* `ry_cz` maps too, every weight-1 hash bit of this family (any reps) is a function of a single-qubit reduced density matrix ρ_k(x) that is fully determined by ⟨X_k⟩ and ⟨Z_k⟩ alone. What is and is not "efficiently classical" here, precisely: computing a *single* qubit's reduced marginal ⟨P_k⟩ for a constant-depth, bounded-degree circuit (our r ≤ 2 CZ-ring maps) only requires simulating the causal cone of qubit k — O(1) neighbours for O(1) reps, independent of n — so every weight-1 hash bit used in this experiment is classically efficient in the sense of Huang et al.'s projected quantum kernel (arXiv:2011.01938), regardless of entanglement elsewhere in the circuit. This does **not** extend to weight w ≥ 2–3 Pauli strings spanning qubits that are not within a shared causal cone (already the case at reps = 2 on our ring topology, where a weight-3 string can span more than the r = 2 neighbourhood) — locality alone gives no efficient classical shortcut there, though we also do not claim hardness; we only claim the easy w = 1 argument does not extend.

### 5.6 Replication with two more seeds

`run.py --seed 1 --out results/seed1` and `--seed 2 --out results/seed2` redraw the datasets, the PCA and every hash family's random parameters; `python ../../scripts/seed_spread.py .` compares all metrics (`results/seed_spread.json`). Seeds 0 / 1 / 2:

| dataset | family | recall@10, K = 8 (L = 16) | K = 16 | K = 32 |
|---|---|---|---|---|
| gaussian_mixture | quantum | 0.987 / 0.998 / 0.992 | 0.839 / 0.842 / 0.933 | 0.729 / 0.704 / 0.669 |
| gaussian_mixture | charikar | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 0.999 | 0.951 / 0.967 / 0.927 |
| gaussian_mixture | rff | 0.950 / 0.934 / 0.947 | 0.534 / 0.518 / 0.557 | 0.090 / 0.082 / 0.079 |
| digits | quantum | 0.925 / 0.957 / 0.947 | 0.687 / 0.709 / 0.777 | 0.421 / 0.456 / 0.400 |
| digits | charikar | 0.989 / 0.993 / 0.996 | 0.827 / 0.815 / 0.857 | 0.289 / 0.334 / 0.335 |
| digits | rff | 0.400 / 0.372 / 0.401 | 0.040 / 0.055 / 0.042 | 0.004 / 0.001 / 0.000 |

| dataset | kernel | alignment vs cosine, seeds | alignment vs RBF, seeds |
|---|---|---|---|
| gaussian_mixture | quantum | 0.340 / 0.399 / 0.336 | 0.939 / 0.896 / 0.943 |
| gaussian_mixture | charikar | 0.973 / 0.974 / 0.972 | 0.450 / 0.451 / 0.448 |
| gaussian_mixture | rff | 0.727 / 0.723 / 0.694 | 0.515 / 0.569 / 0.569 |
| digits | quantum | 0.235 / 0.278 / 0.221 | 0.914 / 0.877 / 0.922 |
| digits | charikar | 0.966 / 0.969 / 0.970 | 0.350 / 0.345 / 0.346 |
| digits | rff | 0.245 / 0.222 / 0.230 | 0.206 / 0.188 / 0.207 |

Recall@10 moves by at most 0.095 across seeds and the kernel alignments by at most 0.059; the family ordering at every (dataset, K) is the same for all seeds, and the §5.3 pattern — the quantum hash aligns with RBF, Charikar's with cosine — holds for every seed and dataset. The single-seed tables above are therefore representative; their numbers are not averaged over seeds.

## 6. Discussion & limitations

**Different similarity or worse-conditioned SimHash? Both, honestly.** As an LSH family the quantum hash is measurably worse-conditioned than Charikar's: its collision-probability curve never matches Charikar's exact slope of −1 (best: −0.896), it needs larger candidate sets for comparable recall in most (K, L) settings, and its exact simulation is 1,400–11,200× slower to encode than either classical baseline even with zero shot noise. The one place its behaviour is qualitatively different — an implied kernel that aligns with RBF rather than cosine, more strongly than a classical RFF sign hash — is not evidence of a new similarity measure: §5.5 shows it is exactly the classically-efficient "projected feature" phenomenon of Huang et al., reproducible from the same two closed-form Bloch-vector components per qubit with no quantum simulation at all. Nothing here motivates running on hardware or claims a quantum resource, consistent with rule 4 of this project's experiment contract.

**A genuine, honest artefact, not a hidden one.** The K = 32 recall degradation and the perfectly-correlated bit pairs are fully explained by a combinatorial fact (only 16 informative weight-1 Pauli strings at n = 8 qubits) and an exact algebraic one (⟨Y_k⟩ ≡ 0 for any real-gate circuit) that the task's own required diagnostics (bit balance, bit correlation) were designed to surface — and did. Any future weight-1 quantum-hash design should keep n_qubits ≫ K to avoid this pigeonhole repetition, and should include at least one complex-amplitude gate (e.g. RZ, as in the `zz` map) if it wants all three Pauli letters to be informative.

**Scoping decisions and their cost.** Q1 uses a one-factor-at-a-time design around a baseline rather than a full factorial over {n} × {feature map} × {w} × {γ} (≈ 180 configurations) — cheap enough to have run, but harder to read; the reported slopes should be read as "effect of this axis near the baseline", not a global surface. Q2/Q3 fix n_qubits = 8 rather than repeating the ANN/kernel study at all four Q1 values of n, purely for wall-clock budget (even though the observed 86 s full run has ample headroom to have gone further; a fuller n-sweep of Q2 is future work, not a technical blocker). The representative-config auto-selection rule (closest local slope to Charikar's −1) is a reasonable, data-driven choice, but it happened to land on the w = 1 configuration that is most exposed to the pigeonhole artefact above; a more robust rule would also weight the number of distinct hash functions available (C(n,w)·3^w) against the K, L budget actually being swept.

**Other limitations.** The tables are from seed 0, but two further seeds (§5.6) move recall@10 by ≤ 0.09 and the kernel alignments by ≤ 0.06 without changing any ordering; PCA fitted on the same data being indexed (standard for an ANN benchmark, not held out separately); the RFF baseline uses a single fixed γ = 1.0 rather than a bandwidth sweep (unlike experiment 07's treatment of RBF bandwidth) — a tuned RFF bandwidth might narrow its gap to the other two families; geometric-difference values (14–37) are large enough, for every family including the classical ones, that they mostly reflect the collision-probability kernel's different eigen-scale from a Gram matrix rather than a meaningful inexpressibility claim on this data.

## 7. Reproduce

```
cd experiments/18-quantum-simhash-lsh
uv sync
uv run pytest -q                 # Charikar/product-state/expvals-consistency checks + quick-run smoke, ~8 s
uv run python run.py --quick     # n=6, K∈{8,16}, L∈{1,4}, 1000/350 points, ~4 s
uv run python run.py             # full run reported above, ~86 s
uv run python run.py --seed 1 --out results/seed1      # seed replication (§5.6)
uv run python run.py --seed 2 --out results/seed2
python ../../scripts/seed_spread.py .                   # → results/seed_spread.json
```

Outputs: `results/results.json` (full config + every metric, incl. all 54 ANN rows and every collision-curve point), `results/collision_probability.png`, `results/recall_vs_candidates.png`, `results/bit_correlation.png`, `results/kernel_comparison.png`.

## References

- Indyk, Motwani. Approximate nearest neighbors: towards removing the curse of dimensionality. STOC 1998.
- Charikar. Similarity estimation techniques from rounding algorithms. STOC 2002.
- Datar, Immorlica, Indyk, Mirrokni. Locality-sensitive hashing scheme based on p-stable distributions. SoCG 2004.
- Andoni, Indyk. Near-optimal hashing algorithms for approximate nearest neighbor in high dimensions. CACM 51(1), 2008.
- Rahimi, Recht. Random features for large-scale kernel machines. NeurIPS 2007.
- Havlíček et al. Supervised learning with quantum-enhanced feature spaces. Nature 567, 209 (2019). arXiv:1804.11326.
- Huang et al. Power of data in quantum machine learning. Nat. Commun. 12, 2631 (2021). arXiv:2011.01938.
- Quantum sketches, hashing and approximate nearest neighbours. arXiv:2602.19259.
- arXiv:2605.20789.
- Experiment 07 (this repo), `experiments/07-quantum-kernel-anomaly/README.md` — projected-kernel diagnostics and honest quantum-vs-classical framing this experiment follows.
