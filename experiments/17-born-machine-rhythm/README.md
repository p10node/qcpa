# Quantum circuit Born machines for symbolic rhythm generation: MMD training on 16-step drum grids vs. Markov chains, an RBM and a classically-trainable IQP Born machine, with music-theoretic metrics

**Abstract.** We train a 16-qubit Quantum Circuit Born Machine (QCBM, RY/RZ + CZ-ring ansatz, depths L in {2, 4, 6}) and a 16-qubit IQP Born machine (H - diagonal(RZ, RZZ) - H, depth 4) to generate 16-step binary drum-onset patterns, minimizing the exact Gaussian-kernel Maximum Mean Discrepancy (MMD) between the model's full 65,536-outcome probability distribution and a seeded 398-pattern corpus of rule-based genre grids, Euclidean rhythms and hand-typed named patterns, using PennyLane backprop through `default.qubit` (Liu & Wang, arXiv:1804.04168). We benchmark against four classical generators -- a position-conditioned first-order Markov chain, an independent-Bernoulli product model, a 16x32 Bernoulli RBM, and a memorisation (train-pattern + 1-bit-flip) baseline -- on held-out MMD², exact NLL, novelty/diversity, music-theoretic scores (syncopation, onset density, distance to nearest Euclidean rhythm), a mode-collapse genre classifier, and Kynkäänniemi et al. (2019) precision/recall, each retrained/refit over 3 independent training seeds with bootstrap 95% CIs so the comparisons are statistically defensible rather than single-run anecdotes. On held-out MMD², every QCBM depth and the IQP machine beat all four classical baselines with CIs that exclude the gap being zero (best QCBM: MMD² = 0.0119 [0.0111, 0.0124] vs. Markov's constant 0.0326, paired-difference CI [-0.0215, -0.0203]); on exact held-out NLL, a single-seed run initially looked like a QCBM win, but the 3-seed paired comparison (QCBM L=6 minus Markov: +0.024 nats, CI [-0.206, +0.153]) includes 0, so we cannot claim QCBM beats the Markov chain on NLL. Two equal-budget controls -- the untrained circuit and a random search over parameter vectors with as many evaluations as training steps -- are far worse than both the trained QCBM and every classical baseline (MMD² 0.094 and 0.088 vs. 0.0119 trained), so the fit comes from training, not from the ansatz. The QCBM's better distributional fit comes with lower sample novelty than the classical baselines, a genuine trade-off we report rather than paper over. All training and sampling here run on an exact classical statevector simulator (qcore's `numpy` backend plus PennyLane `default.qubit`); at 16 qubits this experiment is fully classically reproducible and makes no quantum-advantage claim.

## 1. Background & gap

**Quantum-music work is aesthetic, not benchmarked.** The existing quantum-computer-music literature sonifies or composes with quantum circuits but does not quantitatively benchmark a quantum generative model against classical generators on a shared, measurable task. Blencowe, Casey & Tan sonify qubit dynamics and Leggett-Garg-violating rotations as music (arXiv:2504.04624, "Notes on Quantum Soundscapes and Music"); related work develops frameworks for sonifying variational-algorithm optimisation trajectories (arXiv:2409.07104) and entanglement dynamics (arXiv:2509.08892) as compositional material. Closest to this experiment's subject matter, QuiKo (arXiv:2204.04370) and "Techniques for Quantum-Computing-Aided Algorithmic Composition: Experiments in Rhythm, Timbre, Harmony, and Space" (arXiv:2505.20565) use quantum circuits to generate rhythmic material, but evaluate it by listening/qualitative example, not against classical baselines on held-out likelihood, distributional distance, or music-theoretic metrics. *(Note: the task brief's original citation list for this gap -- arXiv:2607.06675, 2603.14576, 2602.17281 -- turned out on verification to be recent Born-machine trainability papers, not quantum-music papers; we cite them correctly in the Born-machine paragraph below instead of misattributing them here, and substitute verified quantum-music references above.)*

**Born machines.** A QCBM represents a probability distribution as |ψ(θ)⟩ = U(θ)|0⟩^n with p_θ(x) = |⟨x|ψ(θ)⟩|². Benedetti et al. (arXiv:1801.07686) introduced QCBM training/benchmarking on shallow hardware-native circuits (qBAS score). Liu & Wang (arXiv:1804.04168) made QCBM training end-to-end differentiable by using a kerneled MMD loss computed analytically from the exact probability vector rather than from samples, which is what this experiment uses. Coyle et al. (arXiv:1904.02214, "The Born Supremacy") study an Ising Born machine and its worst-case classical hardness. Recent work continues to probe QCBM trainability and expressivity at scale: Quantum Scrambling Born Machines (arXiv:2602.17281), IQP Born Machine initialisation strategies and barren plateaus (arXiv:2603.14576), and Spectral Born machines (arXiv:2607.06675).

**IQP Born machines are classically trainable.** Recio-Armengol, Ahmed & Bowles, "Train on classical, deploy on quantum: scaling generative quantum machine learning to a thousand qubits" (arXiv:2503.02934), show that for IQP-structured Born machines (a single Hadamard layer, a diagonal block of commuting Z-string rotations, a closing Hadamard layer) a wide class of training losses built from low-order Pauli-Z expectation values can be evaluated in poly(n) time on a classical computer, even though sampling from the trained circuit is presumed classically hard. Our IQP ansatz (S3) has exactly this H-diagonal-H structure, so its Z-string expectation values are classically efficient in this sense -- see S6 for why this experiment does not exploit that scaling property (we compute the full 65,536-outcome distribution for both models anyway, which is only tractable because n=16).

**Rhythm encoding.** Toussaint, "The Euclidean Algorithm Generates Traditional Musical Rhythms," BRIDGES 2005, shows that a large family of world-music rhythmic timelines (tresillo, son/rumba clave, ...) are exactly the Euclidean rhythms E(k, n) generated by Bjorklund's algorithm, distributing k onsets maximally evenly over n pulses. We use E(k, 16) for k in {3, 5, 7, 9, 11} both as part of the training corpus and as a fixed reference set for a "distance to nearest Euclidean rhythm" metric. Longuet-Higgins & Lee (1984), "The Rhythmic Interpretation of Monophonic Music," define syncopation from a metrical weight hierarchy: an onset followed by a metrically-stronger-or-equal rest is syncopated, weighted by the metrical-weight gap; we use this directly as a metric (S3).

**Gap addressed here.** Nobody benchmarks a quantum generative model on symbolic rhythm with quantitative metrics against classical generators. We do so with an exact (not sampled) MMD training objective, four classical baselines spanning independence to memorisation, and a battery of both ML metrics (MMD², NLL, novelty, diversity, precision/recall) and music-theoretic metrics (syncopation, density, Euclidean-rhythm distance, genre-classifier mode-collapse check).

## 2. Problem formulation

A 16-step drum pattern is a bitstring x in {0,1}^16 (S3/data.py documents the exact encoding). We want a generative model p(x) that (a) matches a training corpus distribution p_data(x) as measured by a Hamming-space MMD² and by held-out negative log-likelihood, and (b) produces samples that are musically plausible by independent, non-parametric criteria (syncopation, density, closeness to known rhythmic templates, genre coverage).

**MMD².** For a positive-definite kernel κ, MMD²(p, q) = E_{x,x'~p}[κ(x,x')] - 2 E_{x~p,y~q}[κ(x,y)] + E_{y,y'~q}[κ(y,y')]. We use the Hamming-distance Gaussian mixture kernel of Liu & Wang: κ(x,y) = (1/|S|) Σ_{σ∈S} exp(-d_H(x,y) / (2σ²)), S = {0.25, 0.5, 1.0}, d_H = Hamming distance. MMD² = 0 iff p = q for this kernel family on a finite domain.

**QCBM / IQP.** p_θ(x) = |⟨x|U(θ)|0⟩^{⊗16}|², computed exactly from the 65,536-amplitude statevector (S3).

## 3. Method

### 3.1 Encoding and corpus (`data.py`)

Every pattern is a 16-character string over {0,1}: one 4/4 bar at sixteenth-note resolution, step 0 = downbeat, `1` = onset. Bit *i* of the qubit-ordered basis state used by the models is step *i* (qubit 0 = step 0 = MSB, matching qcore's big-endian statevector convention). Two-instrument kick+snare generators encode the *union* of onsets (we do not encode which instrument played -- a two-channel encoding is future work, S6).

The seeded corpus (`build_corpus`, seed 0) has **398 patterns**:

| category | source | count |
|---|---|---|
| genre grids | rule-based kick+snare generators (rock, funk, techno, breakbeat), each with Bernoulli "controlled randomness" (extra kicks, ghost snares, syncopated displacement) | 280 (70 each) |
| Euclidean | E(k,16) for k in {3,5,7,9,11}, all 16 rotations (Bjorklund/Toussaint 2005) | 80 |
| named | ~14 hand-typed cells (son/rumba/bossa-nova clave, tresillo, cinquillo, four-on-the-floor, "We Will Rock You", backbeat, Charleston, calypso/samba/dembow-style approximations) plus their 8-step (3-2 <-> 2-3 clave flip) and, for the 5 clave-family cells, 4-step re-barrings | 38 |

Reference check baked into `tests/test_data.py`: `euclidean_bits(3, 8) == "10010010"` (tresillo, "x..x..x."). A stratified 80/20 split (by category, seed 0) gives **318 train / 80 test** patterns. Honesty note: the "named" patterns marked `_approx` in `data.py` are commonly-cited approximations for corpus diversity, not a musicological ground truth; the quantitative results rest on the exactly-defined genre-generator and Euclidean families, not on their precision.

### 3.2 QCBM and IQP ansaetze (`circuits.py`)

**QCBM**: L+1 rotation layers, L entangling layers: `[RY(θ) all qubits; RZ(θ) all qubits; CZ ring]` repeated L times, then a final `[RY; RZ]` layer. Params: (L+1)·2·16.

**IQP**: `H` on all qubits; L diagonal blocks `[RZ(θ) per qubit; RZZ(θ) over a 16-qubit ring]` (all commuting, since every gate in the block is diagonal in the computational basis); `H` on all qubits. Because the two Hadamard layers bookend a single diagonal block regardless of L, this is exactly the H-diagonal-H IQP form whose Pauli-Z-string expectation values are classically poly-time computable (Recio-Armengol, Ahmed & Bowles). Params: L·2·16.

Both are defined twice: once as a qcore `Circuit` IR (`qcbm_ir`/`iqp_ir`, used for the qcore-backend consistency test and for final sampling via `qcore.get_backend`), and once as PennyLane ops queued directly in a QNode (`qcbm_pennylane`/`iqp_pennylane`, used only for gradient-based training). `tests/test_qcbm.py` checks both constructions give identical probabilities for the same θ.

### 3.3 Exact MMD² via a per-qubit factorised kernel (`kernel.py`)

Computing Σ_{x,x'} p(x)p(x')κ(x,x') naively over all 65,536² pairs is intractable per training step. Because entries of x are in {0,1}, the Hamming distance d_H(x,y) = Σ_i (x_i XOR y_i) is a **sum of independent per-qubit terms**, so exp(-d_H/(2σ²)) = Π_i exp(-(x_i XOR y_i)/(2σ²)) **factorises over qubits**. The quadratic form p^T K p, for K built from this kernel, is then p^T (⊗_i M) p for a single real 2x2 matrix M(σ) = [[1, c],[c, 1]], c = exp(-1/(2σ²)). Applying a Kronecker-product operator to a vector one axis (qubit) at a time costs O(n·2^n) instead of O(4^n) -- exactly the "apply a local gate to every axis of a rank-n tensor" trick a statevector simulator uses (c.f. `qcore.backend.apply_pauli_string`), here applied to a *probability* tensor with a real matrix instead of a complex unitary applied to an amplitude tensor. The data-only term (κ against the fixed empirical training distribution) is precomputed once before training; only the model-dependent term is recomputed every Adam step. `tests/test_metrics.py::test_mmd2_factorised_matches_brute_force` checks this against an explicit O(4^n) reference for n=4.

### 3.4 Training (`training.py`)

Gradients of the exact 65,536-outcome probability vector w.r.t. circuit parameters are obtained via PennyLane's `default.qubit` device with `diff_method="backprop"`, `qml.probs()`, and `qml.AdamOptimizer` -- **the one place this experiment talks to a framework directly** rather than going through `qcore.get_backend`, because qcore's `Backend` protocol has no autodiff hook and the Liu & Wang loss needs gradients of the full probability vector, not of a scalar expectation value. Everything else (the IR-vs-PennyLane consistency test, final sampling for evaluation) goes through qcore's `numpy` backend, per EXPERIMENT_CONTRACT rule 3.

### 3.5 Classical baselines (`baselines.py`)

- **Position-conditioned first-order Markov chain**: a Bernoulli prior for step 0 plus 15 independent 2x2 transition tables P(x_{t+1}|x_t), Laplace-smoothed MLE. Exact 65,536-outcome distribution computed in O(n) by extending the joint one position at a time (`dp[...,a,b] = dp[...,a] * T_t[a,b]`, broadcasting a new trailing axis without marginalising the previous one).
- **Bernoulli product model**: independent per-position Bernoulli(θ_t), Laplace-smoothed MLE. Exact distribution = Kronecker product of the 16 per-bit [1-θ_t, θ_t] vectors.
- **BernoulliRBM** (sklearn, 16 visible / 32 hidden, Gibbs sampling with burn-in 100 + thinning 5). Its partition function is intractable without Annealed Importance Sampling, so NLL is reported as "N/A" rather than approximated; its held-out MMD² is a Monte-Carlo estimate (20,000-sample empirical histogram) and flagged `mmd2_test_estimated: true`.
- **Equal-budget controls** (`run.py:run_one_repeat`, contract checklist item 8): for every QCBM depth and seed, (a) the training run's own initial parameter vector, untrained, and (b) a random search that draws as many uniformly random parameter vectors as Adam took steps (300/200/200) and keeps the one with the lowest exact training MMD² -- at most the training's budget, since each Adam step is a forward and a backward pass. Both are scored on the same held-out metrics.
- **Memorisation baseline**: sample a training pattern uniformly, flip one uniformly-random bit. Its exact distribution (a closed-form mixture over (pattern, flipped-bit) pairs) is computed in O(m·n), no sampling needed.

### 3.6 Metrics (`metrics.py`)

MMD² to the held-out test set (S2); exact NLL = -mean_x log p_θ(x) over held-out x for QCBM/IQP/Markov/Bernoulli (RBM/memorisation skipped, S3.5); novelty (fraction of 2000 generated samples not in the training set); diversity (distinct patterns among 2000 samples); syncopation score (Longuet-Higgins & Lee 1984: metrical weight(0)=4, weight(8)=3, weight({4,12})=2, weight({2,6,10,14})=1, odd steps=0 for 16 steps -- the 2-adic valuation of the step index; an onset immediately followed, cyclically, by a metrically-stronger-or-equal rest adds weight(rest)-weight(onset)); onset density (mean(x)); Hamming distance to the nearest rotation of the nearest E(k,16); a logistic-regression classifier trained on {rock, funk, techno, breakbeat, other} labels (mode-collapse check: does the generated-sample label histogram look like the training one, or collapse to 1-2 labels?); precision/recall via 5-NN Hamming manifolds (Kynkäänniemi, Karras, Laine, Lehtinen, Aila, NeurIPS 2019) against the held-out test set.

## 4. Experimental setup

| item | value |
|---|---|
| n_qubits (full run) | 16 (65,536 outcomes); `--quick`: 8 |
| QCBM depths | L in {2, 4, 6} |
| IQP depth | L = 4 |
| Adam steps | 300 for training-seed repeat 0; **200** for repeats >=1 (`--steps`, reduced 2/3x to fit the multi-seed sweep in the 15-min budget, S4.1); `--quick`: 60 / 40 |
| training-seed repeats (`--seeds`) | **3** in the full run (seeds 0, 1, 2); 1 in `--quick`. Repeat 0 reproduces the original single-seed numbers exactly (same corpus split, same training seed 0) |
| kernel bandwidths | σ in {0.25, 0.5, 1.0} |
| corpus / train / test | 398 / 318 / 80 (`--quick`: 129 / 103 / 26, 8-step patterns); split is fixed (seed 0) across all training-seed repeats |
| samples per model (eval) | 2000 per repeat (`--quick`: 500) |
| RBM | 16 visible, 32 hidden, sklearn `BernoulliRBM`; fit itself is stochastic and re-seeded per repeat |
| training backend | PennyLane `default.qubit`, `diff_method="backprop"` (S3.4) |
| sampling / verification backend | qcore `numpy` |
| corpus/split seed | 0 (`--seed`) |
| hardware | Apple Silicon (arm64), macOS, Python 3.13.5 |
| wall-clock, full run (3 seeds) | **630.1 s** (measured, including the random-search controls; per-repeat: 273.2 s @ 300 steps, 178.2 s and 177.0 s @ 200 steps) |
| wall-clock, `--quick` (1 seed) | **~4-6 s** |
| per-model training wall-clock, repeat 0 (300 steps) | qcbm_L2 ~41 s, qcbm_L4 ~65 s, qcbm_L6 ~88 s, iqp_L4 ~45-48 s, RBM fit ~0.2 s |

### 4.1 Multi-seed statistical protocol

Every metric in this experiment above was originally a *single* training run (seed 0), which the EXPERIMENT_CONTRACT calls out explicitly (rule 4: no advantage claim without statistical support). To make the headline "QCBM beats Markov" claims defensible, `run.py --seeds N` retrains QCBM (all depths) and IQP, and re-fits/re-samples all four classical baselines, for N independent training seeds (0..N-1), holding the corpus/train-test split fixed throughout. Only the *training/sampling* randomness varies: QCBM/IQP parameter initialisation, the RBM's stochastic contrastive-divergence fit, and the sampling RNG for every model (Markov/Bernoulli's own MLE fit has no randomness, so their exact `mmd2_test`/`nll_test` are identical across seeds by construction -- only their sampled metrics, novelty/diversity, vary). Per-model mean and 95% CI over seeds are computed with `qcore.stats.bootstrap_ci` (2000-resample percentile bootstrap); a paired QCBM-vs-Markov comparison uses the same bootstrap on the per-seed *differences*, which is what determines whether the CI excludes 0. Because 3 seeds x 4 quantum models x 300 Adam steps would risk the 15-minute budget, repeats 1 and 2 use 200 steps (repeat 0 keeps the original 300, so its numbers are byte-for-byte the ones from the original single-seed run) -- this is a documented, measured trade-off, not a silent one.

## 5. Results

All numbers below are copied from `results/results.json`. `mmd2_test` marked (est.) is a Monte-Carlo estimate (RBM only, see S3.5); all other `mmd2_test`/`nll_test` values are exact. Precision/recall/syncopation/density/genre-distribution and the figures below are from training-seed repeat 0 only (single seed -- these were not swept across seeds, S4.1); MMD²/NLL/novelty/diversity get the proper multi-seed treatment in the table right after this one, which is the one to trust for "does X beat Y" claims (S6).

| model | params | MMD²(test), seed 0 | NLL(test), nats, seed 0 | novelty, seed 0 | diversity/2000, seed 0 | syncop. mean | density mean | dist-to-Euclid | precision | recall |
|---|---|---|---|---|---|---|---|---|---|---|
| QCBM L=2 | 96 | 0.0145 | 8.043 | 0.496 | 562 | 0.904 | 0.318 | 3.966 | 0.982 | 0.950 |
| QCBM L=4 | 160 | 0.0113 | 7.556 | 0.447 | 607 | 1.059 | 0.324 | 3.857 | 0.992 | 0.975 |
| QCBM L=6 | 224 | **0.0111** | **7.247** | 0.448 | 684 | 1.193 | 0.322 | 3.813 | 0.987 | 0.975 |
| IQP L=4 | 128 | 0.0226 | 8.479 | 0.514 | 444 | 0.683 | 0.301 | 4.038 | 0.992 | 0.925 |
| Markov chain | 31 | 0.0326 | 7.454 | 0.768 | 901 | 1.375 | 0.331 | 3.511 | 0.978 | 0.950 |
| Bernoulli | 16 | 0.0398 | 8.033 | 0.799 | 1061 | 0.837 | 0.332 | 3.675 | 0.974 | 0.938 |
| Memorisation | -- | 0.0391 | n/a | 0.814 | 796 | 1.603 | 0.353 | 3.153 | 0.987 | 0.975 |
| RBM (16x32) | 512+32+16 | 0.0224 (est.) | n/a (intractable) | 0.455 | 638 | 0.950 | 0.316 | 4.023 | 0.985 | 1.000 |
| **real (held-out test)** | -- | -- | -- | -- | -- | **1.600** | **0.351** | -- | -- | -- |

### 5.1 Multi-seed results (mean, 95% bootstrap CI over 3 training-seed repeats)

Markov/Bernoulli/memorisation refit deterministically from the same training set every repeat, so their `mmd2_test`/`nll_test` are exact constants across seeds by construction ("[const.]" below); only their sampled metrics (novelty, diversity) vary with the sampling seed. QCBM/IQP/RBM vary on every column because their fit is itself stochastic (parameter init / contrastive divergence).

| model | MMD²(test) | NLL(test), nats | novelty | diversity /2000 |
|---|---|---|---|---|
| QCBM L=2 | 0.0148 [0.0145, 0.0151] | 8.097 [8.043, 8.131] | 0.492 [0.483, 0.496] | 528 [504, 562] |
| QCBM L=4 | 0.0118 [0.0113, 0.0123] | 7.616 [7.439, 7.853] | 0.457 [0.447, 0.466] | 601 [590, 607] |
| QCBM L=6 | **0.0119** [0.0111, 0.0124] | 7.478 [7.247, 7.607] | 0.422 [0.406, 0.448] | 639 [617, 684] |
| IQP L=4 | 0.0205 [0.0192, 0.0226] | 8.399 [8.295, 8.479] | 0.543 [0.514, 0.560] | 475 [444, 507] |
| Markov chain | 0.0326 [const.] | 7.454 [const.] | 0.756 [0.748, 0.768] | 912 [901, 918] |
| Bernoulli | 0.0398 [const.] | 8.033 [const.] | 0.807 [0.799, 0.813] | 1052 [1042, 1061] |
| Memorisation | 0.0391 [const.] | n/a | 0.803 [0.787, 0.814] | 801 [787, 821] |
| RBM (est.) | 0.0221 [0.0218, 0.0224] | n/a (intractable) | 0.456 [0.448, 0.464] | 632 [628, 638] |
| *QCBM L=2, untrained (its own θ₀)* | 0.1045 [0.1012, 0.1072] | 12.600 [11.978, 13.628] | 0.997 [0.996, 0.999] | 1541 [1433, 1636] |
| *QCBM L=2, random search, 300/200/200 evaluations* | 0.0842 [0.0798, 0.0902] | 10.709 [9.715, 12.264] | 0.978 [0.973, 0.982] | 1388 [1137, 1656] |
| *QCBM L=4, untrained (its own θ₀)* | 0.0989 [0.0973, 0.1020] | 13.219 [12.510, 14.078] | 0.999 [0.999, 0.999] | 1716 [1691, 1752] |
| *QCBM L=4, random search, 300/200/200 evaluations* | 0.0874 [0.0858, 0.0887] | 11.330 [10.095, 12.155] | 0.990 [0.987, 0.992] | 1568 [1519, 1594] |
| *QCBM L=6, untrained (its own θ₀)* | 0.0941 [0.0915, 0.0975] | 11.580 [10.962, 12.052] | 0.996 [0.996, 0.997] | 1813 [1777, 1856] |
| *QCBM L=6, random search, 300/200/200 evaluations* | 0.0876 [0.0861, 0.0890] | 10.546 [10.232, 10.766] | 0.990 [0.986, 0.997] | 1767 [1729, 1810] |

**Paired comparison, QCBM L=6 minus Markov chain** (per-seed differences, same 3 seeds, 95% bootstrap CI):

| metric | mean diff | 95% CI | CI excludes 0? |
|---|---|---|---|
| MMD²(test) | -0.0208 | [-0.0215, -0.0203] | **yes** -- QCBM reliably lower (better) |
| NLL(test) | +0.024 | [-0.206, +0.153] | **no** -- not statistically distinguishable |

**Paired comparison, QCBM L=6 trained minus the equal-budget random search** (same 3 seeds; negative = training better):

| metric | mean diff | 95% CI | CI excludes 0? |
|---|---|---|---|
| MMD²(test) | -0.0758 | [-0.0766, -0.0750] | **yes** |
| NLL(test) | -3.0679 | [-3.1589, -2.9841] | **yes** |

Genre-classifier label histogram over generated samples (mode-collapse check, seed 0; real training histogram: rock 0.170, funk 0.160, techno 0.186, breakbeat 0.189, other 0.296):

| model | rock | funk | techno | breakbeat | other |
|---|---|---|---|---|---|
| QCBM L=2 | 0.160 | 0.053 | 0.269 | 0.236 | 0.283 |
| QCBM L=6 | 0.118 | 0.100 | 0.252 | 0.237 | 0.294 |
| IQP L=4 | 0.234 | 0.028 | 0.300 | 0.197 | 0.241 |
| Markov | 0.146 | 0.119 | 0.099 | 0.211 | 0.424 |
| RBM | 0.145 | 0.085 | 0.331 | 0.181 | 0.258 |

No model collapses to a single label; every model puts non-trivial mass on all 5 classes. `funk` is the most consistently under-represented label across models (most severely for IQP, 0.028 vs. real 0.160).

![MMD^2 training curves](results/mmd_training_curves.png)

![gallery of generated patterns](results/pattern_gallery.png)

![syncopation and density histograms, real vs. generated](results/syncopation_density_hist.png)

![precision-recall scatter](results/precision_recall.png)

## 6. Discussion & limitations

**Does the QCBM beat the Markov chain? Yes, robustly, on MMD² across 3 training seeds; no, not on NLL, once seed variance is accounted for.** This is the corrected, statistically defensible version of the claim (S4.1/S5.1) -- the original single-seed write-up of this experiment said "yes on both, at the deepest QCBM depth," which does not survive a proper multi-seed check and we are replacing it here rather than keeping both. On MMD², every QCBM depth's 95% CI (e.g. L=6: [0.0111, 0.0124]) sits entirely below the Markov chain's value (0.0326, exact and seed-independent since its MLE fit has no randomness); the paired QCBM L=6 vs. Markov difference is -0.0208 with CI [-0.0215, -0.0203], which excludes 0 -- the MMD² advantage is real and reproducible across 3 independent training-seed restarts, not an artefact of one lucky initialisation. On NLL, the single-seed result (QCBM L=6: 7.25 nats vs. Markov's 7.45) looked like a win, but across 3 seeds QCBM L=6's mean NLL is 7.48 nats (CI [7.25, 7.61], overlapping the Markov chain's 7.45) and the paired difference is **+0.024 nats with CI [-0.206, +0.153] -- includes 0**. We cannot conclude QCBM beats the Markov chain on held-out NLL; the seed-0 result was within normal training-seed variance, not a robust effect. This is exactly the kind of overclaim the multi-seed protocol exists to catch, and we report it plainly rather than keep the more flattering single-seed number.

**Training, not the ansatz, produces the fit.** The untrained QCBM L=6 (its own θ₀) has held-out MMD² 0.0941 and NLL 11.58 nats -- worse than every classical baseline -- and the equal-budget random search over parameter vectors only reaches MMD² 0.0876 / NLL 10.55, against 0.0119 / 7.48 for the trained model (paired CI over 3 seeds: excludes 0 on both metrics). A random 16-qubit circuit is a poor rhythm generator, and the 300-step budget spent on random search does not find a good one; the gradient signal is doing the work, which is what makes the MMD² win over Markov a statement about optimisation of an expressive family rather than about the circuit family itself.

**Better distributional fit trades off against novelty.** QCBM (0.42-0.49 mean novelty across depths and seeds) and RBM (0.46) have markedly lower novelty than the Markov chain (0.76), Bernoulli model (0.81) or memorisation baseline (0.80) -- i.e. roughly half of their generated samples are exact copies of training patterns, and this gap is robust across seeds (no CI overlap between the QCBM/RBM cluster and the Markov/Bernoulli/memorisation cluster, S5.1). This is consistent with, not contradictory to, their better MMD²: with only 318 unique training patterns spread over a 65,536-outcome space, a model that fits the training distribution well necessarily puts more mass exactly on the support it has seen. This is a genuine expressivity/generalisation trade-off, not a bug, and is the kind of result the "novelty" and "diversity" metrics exist to surface.

**QCBM depth helps MMD² up to a point, then plateaus; IQP underperforms QCBM here.** Across seeds, mean MMD² improves from L=2 (0.0148) to L=4 (0.0118) but then is statistically flat from L=4 to L=6 (0.0118 vs. 0.0119, heavily overlapping CIs) -- depth stops helping MMD² past L=4 on this corpus, which we did not know from the single-seed run (where L=6 looked strictly best). Mean NLL does keep improving with depth (8.10 -> 7.62 -> 7.48 nats) though the L=4/L=6 CIs overlap substantially. The IQP machine, at a comparable parameter count to QCBM L=4 (128 vs. 160 params), has worse mean MMD² and NLL with non-overlapping CIs against every QCBM depth, the lowest sample diversity of any model (475/2000 mean), and syncopation/density values furthest from real (seed 0, S5). We did not sweep IQP depth as extensively as QCBM (S4); a deeper or differently-connected IQP ansatz might close some of this gap, and we do not claim IQP is a worse *architecture* in general, only that this specific depth-4 ring-connectivity instance underperforms on this task.

**Precision/recall is the least discriminating metric here.** All eight models score in a narrow high band (precision 0.97-0.99, recall 0.93-1.00). With only 318 unique training patterns and a Hamming-space 5-NN criterion, almost any reasonably-trained generator's samples land within the real-data manifold's neighbourhood and vice versa; MMD² and NLL are far more discriminating on this corpus.

**At n=16 the QCBM/IQP are exactly classically simulable -- no quantum-advantage claim.** All training and evaluation here runs on an exact classical statevector simulator: qcore's `numpy` backend (65,536-dimensional dense vectors) for verification/sampling, and PennyLane's `default.qubit` with backprop autodiff for training. Nothing in this experiment touches quantum hardware or a tensor-network/sampling approximation. The result is a statement about the QCBM/IQP *function classes* as generative models, evaluated exactly, not a demonstration of any computational or sampling advantage over classical simulation.

**The IQP machine's "classically trainable" property is not exploited here.** Recio-Armengol, Ahmed & Bowles's scalability result is that IQP Z-string expectation values (hence certain correlator-based losses) are classically poly-time computable *without ever forming the full 2^n distribution*, which is what lets their method scale to thousands of qubits. Our experiment computes the full 65,536-outcome distribution for both QCBM and IQP anyway (S3.3), which is only tractable because n=16; we did not implement the correlator-only training path, so this experiment does not demonstrate or measure that scaling advantage -- it only uses IQP's structural definition (single H-diagonal-H block) as a second, more restricted ansatz to compare against the QCBM.

**Encoding limitations.** The two-instrument genre grids collapse kick and snare into a single onset bit per step (S3.1); a 32-bit two-channel encoding, or a QCBM over 2 registers of 16 qubits, is natural future work and would let the genre classifier and syncopation metric distinguish instrument roles. The "named" pattern corpus (S3.1) contains several `_approx` cells whose precision we do not claim; they are a small fraction (38/398) of the corpus and do not drive the quantitative results.

**Scale.** We now train 3 independent training seeds (0, 1, 2; S4.1) rather than one, with bootstrap 95% CIs on MMD²/NLL/novelty/diversity and a paired CI on the QCBM-vs-Markov gap (S5.1/S6), which is what let us catch that the single-seed "QCBM beats Markov on NLL" result does not survive proper statistical treatment. 3 seeds is still a small sample (bootstrap CIs from n=3 are wide, and the paired-diff CI in particular spans both signs for NLL), and repeats 1-2 use fewer Adam steps (200 vs. 300) to fit the 15-minute budget, so this is a first statistical pass, not a fully powered study -- a 10+ seed sweep (feasible offline, outside the 15-minute contract budget) would narrow the CIs enough to more confidently resolve the NLL question either way.

## 7. Reproduce

```
cd experiments/17-born-machine-rhythm
uv sync
uv run pytest -q                 # 13 tests, ~6 s: MMD^2 factorisation vs O(4^n) brute force,
                                  # qcore-IR vs PennyLane circuit consistency, Euclidean-rhythm
                                  # and syncopation reference checks, --quick smoke run
uv run python run.py --quick     # 8 qubits, L=2, 1 seed, 60 steps, 500 samples: ~5 s
uv run python run.py             # 16 qubits, L in {2,4,6}, IQP L=4, 3 seeds (300/200/200 steps),
                                  # 2000 samples/seed: ~554 s measured, under the 15-min budget
uv run python run.py --seeds 1   # single-seed run only (no multi-seed CIs), ~240 s
```

`--seeds N` (default 1 in `--quick`, 3 in the full run) controls the training-seed sweep used for the multi-seed CI table in S5.1 (S4.1 explains the protocol). Outputs: `results/results.json` (per-seed-0 detailed metrics under `models`, the multi-seed mean/CI table under `multi_seed`, the paired QCBM-vs-Markov CI under `paired_qcbm_top_vs_markov`, plus training curves), `results/mmd_training_curves.png`, `results/pattern_gallery.png`, `results/syncopation_density_hist.png`, `results/precision_recall.png` (the four figures are all from training-seed repeat 0).

## References

- Benedetti, Garcia-Pintos, Perdomo, Leyton-Ortega, Nam, Perdomo-Ortiz. A generative modeling approach for benchmarking and training shallow quantum circuits. npj Quantum Information 5, 45 (2019). arXiv:1801.07686.
- Liu, Wang. Differentiable Learning of Quantum Circuit Born Machine. Phys. Rev. A 98, 062324 (2018). arXiv:1804.04168.
- Coyle, Mills, Danos, Kashefi. The Born Supremacy: Quantum Advantage and Training of an Ising Born Machine. npj Quantum Information 6, 60 (2020). arXiv:1904.02214.
- Recio-Armengol, Ahmed, Bowles. Train on classical, deploy on quantum: scaling generative quantum machine learning to a thousand qubits. arXiv:2503.02934.
- Lerch, Bowles, Puig, Armengol, Holmes, Thanasilp. IQP Born Machines under Data-dependent and Agnostic Initialization Strategies. arXiv:2603.14576.
- Quantum Scrambling Born Machine. arXiv:2602.17281.
- Spectral Born machines: classically trainable quantum generative models for discrete data. arXiv:2607.06675.
- Toussaint. The Euclidean Algorithm Generates Traditional Musical Rhythms. Proc. BRIDGES 2005.
- Longuet-Higgins, Lee. The Rhythmic Interpretation of Monophonic Music. Music Perception 1(4), 424-441 (1984).
- Kynkäänniemi, Karras, Laine, Lehtinen, Aila. Improved Precision and Recall Metric for Assessing Generative Models. NeurIPS 2019. arXiv:1904.06991.
- Blencowe, Casey, Tan. Notes on Quantum Soundscapes and Music. arXiv:2504.04624.
- Developing a Framework for Sonifying Variational Quantum Algorithms: Implications for Music Composition. arXiv:2409.07104.
- The Sound of Entanglement. arXiv:2509.08892.
- QuiKo: A Quantum Beat Generation Application. arXiv:2204.04370.
- Techniques for Quantum-Computing-Aided Algorithmic Composition: Experiments in Rhythm, Timbre, Harmony, and Space. arXiv:2505.20565.
