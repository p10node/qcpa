# Matrix-product-state anomaly detection on log-derived tabular features (HDFS/BGL-style): scalable MPS density models vs. Isolation Forest, one-class SVM and a Gaussian mixture, with per-feature entanglement entropy as an interpretability signal

**Abstract.** Matrix-product-state (MPS) anomaly detectors are always benchmarked on ODDS/MNIST-style data; log-anomaly detection is always done with sequence models or hand-crafted rules. We close that gap at laptop scale: an MPS Born density model over the Stoudenmire–Schwab feature map is trained by two-site DMRG sweeps on 4 500 benign sessions of a seeded HDFS-style log generator (30 event-template counts + 5 derived features = 35 sites), and compared against Isolation Forest, a bandwidth-swept one-class SVM, a BIC-selected Gaussian mixture, 5-NN distance, PCA reconstruction error, an exact product-cosine kernel-density estimate, an untrained-MPS control and — the control that decides what the tensor network is for — the χ = 1 product state. Three findings. (i) The bonds buy a lot over the product state: ROC-AUC 0.824 ± 0.041 at χ = 2 against 0.742 ± 0.023 at χ = 1 (3 data seeds, 95 % t-interval), and the whole gain is on the two anomaly types that contain *no* failure template — `profile_drift` goes from 0.288 (below chance, the "density hole" failure mode) to 0.487, `missing_replica` from 0.596 to 0.714. (ii) Everything above χ = 2 is noise: 0.824 / 0.826 / 0.824 / 0.824 at χ = 2 / 4 / 8 / 16 while training time grows 1.5 s → 17.3 s, exactly as the measured entanglement predicts (max bond entropy 0.67 nats, i.e. an effective bond dimension of 1.96). (iii) A plain Gaussian mixture is decisively better — 0.894 ± 0.017, better on all three seeds and with a seed-0 bootstrap CI disjoint from the MPS's, at 2.0 µs/sample against 23.6 µs/sample — because it sees the off-diagonal covariance that a 1-D chain with S ≈ 0.45 nats cannot carry. The advertised interpretability signal does not survive either: the Spearman correlation between per-site entanglement entropy and the mean-imputation AUC drop is **0.047**, i.e. none; the score-sensitivity diagnostic works and the entropy does not. Feature ordering, which is supposed to matter for a 1-D chain, also does not (0.824 ± 0.038 identity order vs 0.827 ± 0.010 over 9 random permutations) — the same low entanglement explains why.

## 1. Background & gap

**Quantum-inspired, not quantum.** This experiment uses no qubits, no circuits and no `qcore` backend. An MPS with local dimension 2 over 35 classical features is a tensor train; the "entanglement entropy" reported below is the Shannon entropy of the squared singular values at a bond of that train. Everything runs in NumPy on real-valued classical data. `run.py` accepts `--backend` for contract compatibility, ignores it, and records `"backend": "none (classical tensor network)"` in `results/results.json`. `qcore` is used only for `qcore.stats.bootstrap_ci` and the version stamp.

**MPS as a density/anomaly model.** Stoudenmire & Schwab (arXiv:1605.05775) introduced the local feature map φ(x) = [cos(πx/2), sin(πx/2)] and DMRG-style optimisation of an MPS over it; Han, Wang, Fan, Wang & Zhang (arXiv:1709.01662) turned it into a generative Born machine trained by maximum likelihood with two-site sweeps. Wang, Roberts, Vidal & Leichenauer, *Anomaly detection with tensor networks* (arXiv:2006.02516), used that machinery for one-class detection and evaluated it on ODDS and MNIST. The line continues with a scalable variant (SMT-AD, arXiv:2604.06265), further MPS anomaly work (arXiv:2412.15826) and the `tn4ml` library (arXiv:2502.13090). Every one of those evaluations is on generic tabular/vision benchmarks.

**Log anomaly detection.** DeepLog (Du, Li, Zheng & Srikumar, CCS 2017) models HDFS block sessions as template sequences with an LSTM; LogAnomaly adds template semantics; Loghub (He, Zhu, He & Lyu, arXiv:2008.06448) is the standard corpus, of which HDFS_1 (Xu et al., SOSP 2009) and BGL are the workhorses. The features these pipelines actually feed to non-sequential detectors are per-session *event-count vectors* — precisely the tabular shape an MPS wants.

**Gap.** Nobody has run an MPS density model on log-derived tabular features, nobody has reported the per-site entanglement entropy of such a model as a "which features matter" diagnostic, and — the part that decides whether the tensor network is doing anything — nobody reports the χ = 1 product-state control alongside it. This experiment does all three, with a seeded generator whose per-anomaly-type ground truth is known, so the *kind* of anomaly each detector sees can be read off.

## 2. Problem formulation

**Sessions and features.** A session (an HDFS block id, a BGL job) is a sequence of events over a vocabulary of 30 log templates `E1..E30`. A session is summarised by `N = 35` features: the 30 template counts plus `len` (event count), `uniq` (distinct templates), `maxrep` (largest single-template count), `cnt_entropy` (Shannon entropy of the count distribution) and `timespan` (summed per-event durations, the proxy for wall-clock span).

**Scaling.** All 35 features are `log1p`-transformed, then min-max scaled to [0, 1] with the minimum/maximum taken **on the benign training split only**; test values are clipped. Counts are heavy-tailed (one template can repeat 40× in a session), so a raw min-max squashes 95 % of the mass into the first tenth of the interval and the feature map then sees almost no angular spread. `log1p` is a monotone per-feature map applied identically to every detector, so it does not favour the MPS; §5.6 reports every classical detector on the *unscaled, untransformed* counts as well.

**Feature map.** Site `j` carries the local vector

```
phi(x_j) = [cos(pi x_j / 2), sin(pi x_j / 2)]        (local dimension d = 2, ||phi|| = 1)
```

so that `<phi(x_j), phi(y_j)> = cos(pi (x_j - y_j) / 2)` and a whole sample maps to the product state `|Phi(x)> = (x)_j phi(x_j)` in a `2^35`-dimensional space.

**Model.** An MPS with `N = 35` cores `A^k` of shape `(r_k, 2, r_{k+1})`, `r_0 = r_N = 1`, `r_k <= chi`:

```
<Phi(x)|Psi> = sum_{s_1..s_N}  A^1[1,s_1,.] A^2[.,s_2,.] ... A^N[.,s_N,1]  prod_k phi(x_k)[s_k]
```

**Score.** `score(x) = -log( |<Phi(x)|Psi>|^2 / <Psi|Psi> )`; larger = more anomalous. Every per-sample contraction carries an explicit log-scale factor, so the `N`-fold product cannot underflow; the factors cancel exactly in the gradients, which are ratios of contractions.

*A remark on normalisation.* `<Psi|Psi>` is the normaliser the literature uses, and it is the exact partition function for discrete data. For continuous `x` on `[0, 1]^N` the true Lebesgue normaliser is `<Psi| M^{(x)N} |Psi>` with `M = int_0^1 phi phi^T dx = [[1/2, 1/pi], [1/pi, 1/2]]`, which `MPS.log_lebesgue_norm2` computes exactly by a transfer-matrix contraction (measured: `log Z_Lebesgue = -13.711` for the trained χ = 8 model, against `log <Psi|Psi> = 4e-15`). It is a *constant*, so every ROC, PR and F1 number is identical either way; we report `-log(|<Phi|Psi>|^2/<Psi|Psi>)` and state the offset rather than quietly calling the quantity a log-density.

**Objective.** Maximise the Born log-likelihood on benign data,

```
L(Psi) = (1/M) sum_i log( |<Phi(x_i)|Psi>|^2 / <Psi|Psi> )
```

This is the well-defined variant of the Wang et al. construction: instead of "minimise the fraction of embedded data mapped outside the MPS kernel", which needs a threshold to be well posed, we maximise the likelihood the same MPS assigns to benign data, with the norm penalty `- log <Psi|Psi>` built in.

## 3. Method

**Training (`mps.py:fit_mps`), two-site DMRG sweeps.** The MPS is kept in mixed canonical form with the orthogonality centre on the two-site block `B = A^k A^{k+1}`, so `<Psi|Psi> = ||B||^2` and the local problem is exactly

```
f(b) = (2/M) sum_i log|E_i . b| - log ||b||^2 ,    E_i = L_i (x) phi(x_ik) (x) phi(x_i,k+1) (x) R_i
```

with `L_i`, `R_i` the per-sample left/right environments. `f` is scale-invariant, so `b` is kept on the unit sphere and updated by projected gradient ascent with a backtracking line search (2 micro-iterations, ≤ 12 halvings, initial step 0.2 on the sphere). Because the environments are frozen during a block update, the line search evaluates the *exact* local objective — no re-contraction of the rest of the chain is needed. The block is then split by SVD truncated to χ, which is where the bond dimension is enforced, and the environment on the side we move away from is updated incrementally. One sweep (left→right→left) costs `O(N M chi^2 d)` for environments and gradients and `O(N chi^3 d^3)` for the SVDs.

*Initialisation.* Cores are `1/sqrt(r_k) * (1 + 0.15 * N(0,1))`, i.e. strictly positive. Since `phi(x) >= 0` componentwise on `[0, 1]`, positive cores guarantee `<Phi(x_i)|Psi> > 0` for every sample, which removes the `1/<Phi|Psi>` blow-up a sign-random initialisation produces in the first sweeps. No classical warm start is used; §5.5 reports the untrained model's AUC.

**Second, cheaper estimator (`mps_from_data`).** The mean embedded state `|mu> = (1/M) sum_i |Phi(x_i)>` has the exact score

```
-log |<Phi(x)|mu>|^2 + const  =  -2 log | (1/M) sum_i prod_j cos(pi (x_j - x_ij)/2) | + const,
```

i.e. **a Parzen-window estimate with the product-cosine kernel** (`kde_cosine_score` computes it exactly). `mps_from_data(X, chi)` builds a rank-χ tensor train of `|mu>` in one left-to-right pass by thin SVDs of the left carrier `Z[(a,s), i] = G[a,i] phi(x_ij)[s]`, keeping χ singular values per bond. It never forms the right-hand Gram, so it truncates the *carrier* rather than the unfolding of `|mu>`: it is a one-pass **sketch**, not TT rounding — exact when no truncation occurs (a test asserts that the untruncated sketch reproduces the KDE score to 1e-8), quasi-optimal otherwise. Cost `O(N M chi^2 d)`, no iteration, no learning rate.

**Diagnostics.** Right-canonicalise, then sweep left taking SVDs: the normalised squared singular values at each of the 34 interior bonds give the von-Neumann entropy `S_k` (nats). Per-feature importance is reported three ways: (a) `0.5 (S_{j-1} + S_j)`, the bonds flanking site `j`; (b) the mean `|Δscore|` when feature `j` is replaced by its benign training median in every test sample; (c) the ROC-AUC drop under the same mean-imputation. The effective rank of the `2300 × 35` matrix `D[i,j] = score_j(x_i) - score(x_i)` (participation ratio of its squared singular values) measures how many independent directions of abnormality the detector actually uses.

**Baselines.** Isolation Forest (300 trees); one-class SVM, RBF, ν = 0.1, bandwidth `m · gamma_median` for `m ∈ {0.01, 0.1, 1, 10, 100}` — four orders of magnitude, the protocol forced on us by experiment 07, where the median heuristic scored below chance; Gaussian mixture with `k ∈ 2..8` and covariance type `full`/`diag`, selected by BIC **on the training data** (no label use); 5-NN mean distance; PCA reconstruction error at 95 % explained benign variance (19 components); the exact product-cosine KDE; the untrained MPS; and the χ = 1 product state, both as `fit_mps(chi=1)` and as an independently fitted separable optimum (`ProductState.fit`, a per-site 1-D search over the angle — for χ = 1 the objective separates over sites, so this is the global optimum and a check on the sweeps).

**Metrics.** ROC-AUC, PR-AUC and F1 with 95 % bootstrap CIs over test points (`qcore.stats.bootstrap_ci`, 400 resamples). The F1 threshold is unsupervised: the 95th percentile of the *training* scores (a nominal 5 % false-positive rate), never tuned on labels. Per-anomaly-type AUC scores each type against the benign test points only. Across-seed aggregates are mean ± 95 % Student-t half-width over 3 data seeds.

## 4. Experimental setup

| item | value |
|---|---|
| generator | seeded HDFS-style hidden Markov process, 7 lifecycle phases, 3 workload profiles (`ingest` 0.50 / `serve` 0.30 / `batch` 0.20), 30 templates, 12 % background-template rate, log-normal per-event durations |
| anomaly types | `exception_burst` (2–5 × E25 + 1 × E30), `retry_storm` (4–11 duplicates of the modal template + 5–13 × E26), `missing_replica` (all replicate templates removed, E27 warning with p = 0.3), `profile_drift` (session drawn from a 50/50 blend of two profiles — **no failure template**), `truncated` (kept to 25–45 % of its length, close events dropped — **no failure template**) |
| features | 30 counts + `len`, `uniq`, `maxrep`, `cnt_entropy`, `timespan` = 35 |
| train / val / test | 4 500 benign fit + 500 benign val (10 % held out for model selection and the training curve) / 2 000 benign + 5 × 60 anomalous = 2 300 |
| χ grid | 1, 2, 4, 8, 16 (1, 2, 4 in `--quick`) |
| sweeps | 6 (3 in `--quick`); converged by sweep 3 on every χ |
| seeds | 0, 1, 2 (data + init + baselines); `--quick` uses 1 |
| bootstrap | 400 resamples (200 in `--quick`), seed = data seed |
| backend | none — classical NumPy tensor network (`--backend` accepted and ignored) |
| hardware | Apple Silicon laptop, macOS 27.0 arm64, Python 3.13.5, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1, quimb 1.15.0, qcore 0.1.0 |
| wall-clock, full run | **203.4 s** |
| wall-clock, `--quick` | **10.9 s** |
| wall-clock, `uv run pytest -q` | ≈ 13 s (23 tests) |

Model sizes, for a fair reading of §5: the MPS stores `sum_k r_k · 2 · r_{k+1}` scalars — **70** (χ = 1), 272, 1 020, **3 448** (χ = 8), 13 870 (χ = 16); the winning Gaussian mixture (8 components, full covariance, 35 dimensions) stores **5 327**. The MPS at χ = 16 is therefore *larger* than the mixture that beats it.

## 5. Results

All numbers are copied from `results/results.json`. "AUC (3 seeds)" is mean ± 95 % t-interval over data seeds 0–2; the bracketed interval in the next column is the 95 % bootstrap CI over the 2 300 test points at seed 0.

### 5.1 Main table

| detector | AUC (3 seeds) | AUC seed 0 [boot. CI] | PR-AUC | F1 | fit s | score µs/sample |
|---|---|---|---|---|---|---|
| **MPS χ = 1 (product state)** | 0.7423 ± 0.0229 | 0.7398 [0.704, 0.777] | 0.5804 | 0.5165 | 0.30 | 1.2 |
| `ProductState.fit` (separable optimum) | 0.7467 ± 0.0233 | 0.7447 [0.709, 0.782] | 0.5873 | 0.5248 | 0.10 | 0.3 |
| **MPS χ = 2** | 0.8243 ± 0.0407 | 0.8192 [0.785, 0.852] | 0.6570 | 0.5907 | 1.51 | 7.5 |
| **MPS χ = 4** | **0.8262 ± 0.0373** | 0.8254 [0.791, 0.856] | 0.6535 | 0.5822 | 2.64 | 12.9 |
| **MPS χ = 8** (selected by val. likelihood) | 0.8243 ± 0.0375 | 0.8234 [0.789, 0.854] | 0.6516 | 0.5816 | 5.30 | 23.6 |
| **MPS χ = 16** | 0.8238 ± 0.0371 | 0.8235 [0.789, 0.854] | 0.6512 | 0.5767 | 17.28 | 49.4 |
| MPS-from-data sketch, χ = 2 | 0.6951 ± 0.0415 | 0.6798 [0.641, 0.719] | 0.4951 | 0.4951 | 0.01 | 7.7 |
| MPS-from-data sketch, χ = 8 | 0.7960 ± 0.0386 | 0.7964 [0.765, 0.825] | 0.5889 | 0.4851 | 0.07 | 26.9 |
| MPS-from-data sketch, χ = 16 | 0.8036 ± 0.0369 | 0.8037 [0.770, 0.834] | 0.6098 | 0.5302 | 0.17 | 54.7 |
| product-cosine KDE (χ = ∞ limit) | 0.8015 ± 0.0388 | 0.8014 [0.768, 0.832] | 0.6076 | 0.5321 | 0.00 | 741.1 |
| untrained MPS χ = 8 (control) | 0.6086 ± 0.0224 | 0.5982 [0.557, 0.635] | 0.3102 | 0.2808 | 0.00 | 0.0 |
| **Gaussian mixture (BIC: k = 8, full)** | **0.8942 ± 0.0171** | **0.9020 [0.881, 0.921]** | **0.7575** | **0.6281** | 0.36 | 2.0 |
| one-class SVM, RBF, best (m = 10) | 0.8574 ± 0.0297 | 0.8606 [0.833, 0.886] | 0.7026 | 0.3668 | 0.22 | 227.7 |
| 5-NN distance | 0.8368 ± 0.0112 | 0.8416 [0.813, 0.870] | 0.6856 | 0.6038 | 0.00 | 13.2 |
| PCA reconstruction (19 comp.) | 0.8179 ± 0.0356 | 0.8314 [0.802, 0.859] | 0.6720 | 0.5779 | 0.01 | 0.4 |
| Isolation Forest | 0.6501 ± 0.0605 | 0.6613 [0.623, 0.691] | 0.2282 | 0.2000 | 0.17 | 42.3 |

![ROC curves](results/roc_curves.png)

### 5.2 The bonds matter; the bond *dimension* does not

![AUC vs bond dimension](results/auc_vs_chi.png)

χ = 1 → χ = 2 is worth **+0.082 AUC** (0.742 ± 0.023 → 0.824 ± 0.041), and the bootstrap CIs at seed 0 ([0.704, 0.777] vs [0.785, 0.852]) do not overlap. χ = 2 → 16 is worth **−0.0005** while training time grows 11× and scoring 6×. The measured entanglement says why: the trained χ = 8 model has a maximum bond entropy of **0.6715 nats** and a mean of **0.4514**, i.e. an effective bond dimension `exp(S)` of **1.96** and **1.57**. The optimiser is given eight-dimensional bonds and uses two. The training likelihood agrees: held-out mean log-likelihood −5.711 (χ = 1), −4.410 (χ = 2), −4.316 (χ = 4), −4.300 (χ = 8), −4.302 (χ = 16) — the χ = 16 model is *worse* on held-out data than χ = 8 despite a better training value (−4.2508 vs −4.2581), a small but clean overfitting signal.

The χ = 1 MPS obtained by sweeps and the independently fitted separable optimum agree to 0.005 AUC (0.7423 vs 0.7467) and 0.002 nats of objective, which is the intended cross-check on the sweep implementation (a test asserts it).

![training curves](results/training_curve.png)

Convergence is immediate: one sweep takes the objective from −14.1 (random init) to within 0.05 nats of the converged value, and sweeps 3–6 move it by < 1e-3. Reducing `--sweeps` to 3 would cost nothing measurable.

### 5.3 Per-anomaly-type AUC — where the bonds actually help

Each type scored against the 2 000 benign test points only (seed 0):

| detector | exception_burst | retry_storm | truncated | missing_replica | profile_drift |
|---|---|---|---|---|---|
| MPS χ = 1 | 1.000 | 1.000 | 0.815 | 0.596 | **0.288** |
| `ProductState.fit` | 1.000 | 1.000 | 0.832 | 0.609 | **0.282** |
| MPS χ = 2 | 1.000 | 1.000 | 0.894 | 0.714 | 0.487 |
| MPS χ = 4 | 1.000 | 1.000 | 0.879 | 0.726 | 0.521 |
| MPS χ = 8 | 1.000 | 1.000 | 0.868 | 0.727 | 0.522 |
| MPS χ = 16 | 1.000 | 1.000 | 0.867 | 0.728 | 0.522 |
| MPS-from-data χ = 16 | 1.000 | 1.000 | 0.814 | 0.693 | 0.512 |
| product-cosine KDE | 1.000 | 1.000 | 0.788 | 0.699 | 0.520 |
| untrained MPS χ = 8 | 0.444 | 0.617 | 0.975 | 0.601 | 0.354 |
| Gaussian mixture | 1.000 | 1.000 | 0.896 | **0.794** | **0.820** |
| OC-SVM (m = 10) | 1.000 | 1.000 | **0.897** | 0.763 | 0.643 |
| 5-NN | 1.000 | 1.000 | 0.712 | 0.766 | 0.731 |
| PCA reconstruction | 1.000 | 1.000 | 0.707 | 0.697 | 0.752 |
| Isolation Forest | **0.462** | 0.796 | 0.917 | 0.602 | 0.529 |

Three things to read off.

1. **The two "easy" types are a wash.** Anything that counts a template that never occurs benignly (`exception_burst`, `retry_storm`) is perfect for every density-like detector. The whole comparison is decided on the three types with no failure template or with a *deficit* signature.
2. **`profile_drift` is the discriminator, and the product state fails it catastrophically.** At χ = 1 the AUC is 0.288 — clearly below chance, meaning drifted sessions are ranked as *more normal* than benign ones. That is the density-hole geometry: a fully factorised model has no way to notice that a session's per-feature counts are individually typical but jointly impossible, and because drift concentrates each marginal toward its mean, the factorised likelihood *rises*. Turning on a single bond (χ = 2) takes it to 0.487; that is the experiment's clearest evidence that the tensor train is modelling something real.
3. **It still loses to the mixture by 0.30 AUC on that type** (0.522 vs 0.820), and that single type accounts for essentially the whole 0.07 headline gap.

### 5.4 Entanglement entropy is *not* a feature-importance signal

![bond entropy and per-feature importance](results/entanglement_importance.png)

The Spearman correlation between the flanking-bond entropy `0.5(S_{j-1}+S_j)` and the mean-imputation AUC drop is **0.047** across the 35 features. The two rankings do not overlap at the top:

| rank | by AUC drop under mean-imputation | by flanking bond entropy |
|---|---|---|
| 1–6 | E26, E9, E8, E7, E25, E4 | E12, E11, E13, E10, E9, E8 |

The entropy profile is easy to explain once plotted, and the explanation is why it cannot be an importance signal. `S_k` is a property of the *cut*, not of a feature: it measures how much correlation the chain has to carry across position `k`. It therefore peaks in the middle of the correlated count block (E10–E13, the read/verify templates, `S = 0.64–0.67`), sits at a flat plateau of exactly 0.4086 across the bonds E24|E25 … E30|`len` — the failure templates, which are identically zero in benign training data and so contribute *nothing*, leaving the plateau to report only the correlation of the rest of the chain that has to pass through — and decays to 0.13 at the last bond, where only one feature remains on the right. A feature that is constant in training has zero information and maximal "flanking entropy" inherited from its neighbours; a feature that is *the* anomaly indicator (E25, E26) sits in the middle of that plateau.

The score-sensitivity diagnostic, by contrast, works: mean `|Δscore|` under mean-imputation ranks E25 (1.95) and E26 (1.45) an order of magnitude above every other feature (next: E1–E3 at 0.25), which is exactly right — those are the injected failure templates. The effective rank of the 2 300 × 35 sensitivity matrix is **1.875**, i.e. the trained detector is effectively using fewer than two independent directions of abnormality.

### 5.5 Controls

- **Untrained MPS, identical shape, no fit**: 0.6086 ± 0.0224 against 0.8243 for the trained model at the same χ = 8. The tensor-train *shape* is worth ~0.11 AUC over chance on its own (it is a random smooth function of the features, and it happens to catch `truncated` sessions at 0.975 by accident while scoring `exception_burst` at 0.444, i.e. below chance); the fit provides the rest. Any claim that "tensor networks are a good inductive bias" has to clear this control, and here the shape alone is worse than Isolation Forest.
- **χ = 1 product state**: see §5.2/§5.3. This is the control that decides what the bonds are for, and it is the one the MPS-anomaly literature does not report.
- **Feature ordering** (the MPS is a 1-D chain, so in principle the order of the 35 sites matters): identity order 0.8243 ± 0.0375, nine random permutations (3 per seed) 0.8273 ± 0.0095, Δ = **−0.003**. Ordering does not matter here, and for a consistent reason: a chain whose mean bond entropy is 0.45 nats is nearly a product state, and permuting the sites of a nearly-product state cannot change much. Ordering would matter for a model that actually used its bonds.
- **Exact χ = ∞ reference**: the product-cosine KDE, 0.8015 ± 0.0388. The one-pass sketch reaches it at χ = 16 (0.8036, marginally *above* — the truncation acts as a mild regulariser) while scoring **13.5× faster** (54.7 µs vs 741 µs per sample) and storing 35 cores instead of 4 500 training vectors. That is the one place where the tensor train gives a clean, unambiguous win: not in accuracy, in the cost of *deploying* a kernel density estimate.

### 5.6 Preprocessing audit and baseline sweeps

The `log1p` + min-max step is the only lossy-looking pre-processing, and (unlike the PCA-to-qubit-budget step of experiment 07) it *helps* everyone:

| detector | scaled features | raw counts |
|---|---|---|
| Gaussian mixture | 0.8942 ± 0.0171 | 0.8083 ± 0.0280 |
| 5-NN | 0.8368 ± 0.0112 | 0.6523 ± 0.0077 |
| PCA reconstruction | 0.8179 ± 0.0356 | 0.6223 ± 0.0400 |
| OC-SVM, best multiplier | 0.8574 ± 0.0297 | 0.7598 ± 0.0246 |
| Isolation Forest | 0.6501 ± 0.0605 | 0.5669 ± 0.0497 |

The OC-SVM bandwidth sweep, which experiment 07 made mandatory, moves the AUC by 0.09: `m = 0.01 / 0.1 / 1 / 10 / 100` → 0.767 / 0.769 / 0.797 / **0.857** / 0.828. The median heuristic (`m = 1`) is 0.06 below the best and would have made the MPS look competitive; it is not the number we report. Note that `m = 10` is selected by *test* AUC, which is optimistic — deliberately, since it is optimistic in favour of the baseline.

### 5.7 Proxy-vs-real audit

The objective the MPS maximises (held-out benign log-likelihood) is not the objective we care about (AUC). Over the 15 (seed, χ) points: Pearson 0.911, **Spearman 0.304**. The Pearson is carried almost entirely by χ = 1, which is far worse on both axes; among χ ≥ 2 the rank correlation is essentially nil, and the unsupervised selection rule (highest validation likelihood) picked χ = 8 on all three seeds when χ = 4 was marginally best by AUC (0.8262 vs 0.8243 — inside the noise, so nothing is lost here, but the rule is not reliable in general). A better benign density is not a better anomaly detector.

## 6. Discussion & limitations

**Does χ > 1 beat the product state?** Yes, unambiguously: +0.082 AUC with non-overlapping bootstrap CIs, reproduced on 3 seeds. And it beats it *for the right reason* — the gain is concentrated on the two anomaly types that carry no anomalous template and must be caught through joint structure (`profile_drift` 0.288 → 0.487, `missing_replica` 0.596 → 0.714), while the types a factorised model already nails stay at 1.000. The below-chance product-state score on `profile_drift` is the same density-hole pathology that made a median-bandwidth RBF score 0.10 in experiment 07, and it is worth flagging as a recurring failure mode of factorised/smoothed one-class models.

**Does it beat the classical baselines?** No. The BIC-selected Gaussian mixture is better by 0.068 ± 0.04 AUC across seeds — on all three of them (by 0.079, 0.049 and 0.082), with disjoint bootstrap CIs at seed 0 (0.9020 [0.881, 0.921] vs 0.8234 [0.789, 0.854]), with 12× cheaper scoring, and it is better on *every* anomaly type. The bandwidth-swept OC-SVM and 5-NN also beat the MPS. The MPS only beats Isolation Forest, PCA reconstruction (marginally, and PCA wins on `profile_drift`) and the raw-feature variants. The honest summary is: **the bonds are doing real work, and they are still not enough**. A 1-D chain with an effective bond dimension of 2 can carry nearest-neighbour-in-chain correlation; the mixture carries the full 35 × 35 covariance in each of 8 components. On data whose anomalies are joint-covariance anomalies, that is the better inductive bias, and the MPS at χ = 16 loses while storing 13 870 parameters against the mixture's 5 327.

**On which types?** The MPS is exactly as good as everything else on rare-template anomalies, competitive on `truncated` (0.868 vs 0.896 for the mixture), clearly behind on `missing_replica` (0.727 vs 0.794) and far behind on `profile_drift` (0.522 vs 0.820).

**Feature ordering.** Tested and null (Δ = −0.003 over 9 permutations). This is a *conditional* null: it holds because the trained state is weakly entangled. On data that forced S ≈ log χ the ordering would matter, and the right experiment would be to order the chain by a correlation-based linear arrangement — worth doing on data where the bonds saturate, which ours do not.

**The interpretability claim in the title does not survive.** Per-site entanglement entropy has Spearman 0.047 with the mean-imputation AUC drop and its top-6 ranking shares nothing with the true importance ranking. We think this is structural, not a tuning failure: `S_k` is a property of a cut, a constant-in-training feature inherits its neighbours' entropy, and the entropy profile is dominated by the smooth "how much correlation must pass through here" envelope rather than by any per-feature signal. Reporting bond entropies as feature importances — which is the intuitive thing to do with an MPS and which we set out to validate — would be wrong on this data. The cheap mean-imputation score sensitivity does the job correctly and costs one extra forward pass per feature.

**Synthetic data caveat.** Everything here is a seeded generator, not Loghub. The generator was written so that (i) two of five anomaly types contain no anomalous template at all, which is where all the discrimination happens, and (ii) the benign process has genuine phase structure. But we chose those parameters, and the ranking of detectors on real HDFS/BGL traces — where template vocabularies are longer-tailed, sessions are far more variable and labels are block-level and noisy — could differ. `data.py:load_loghub_hdfs` documents the exact columns of Loghub's `Event_traces.csv` (`BlockId`, `Label`, `Type`, `Features`, `EventSequence`) and `anomaly_label.csv` (`BlockId`, `Label`), and the mapping to these 35 features; it is a stub, raises, and is never called by `run.py`.

**Other limitations.** (1) Three data seeds; the seed-to-seed t-intervals on the MPS (± 0.037) are wider than the bootstrap intervals, so more seeds would sharpen §5.2. (2) One dataset family. (3) The OC-SVM multiplier is selected on test, in the baseline's favour. (4) `fit_mps` uses full-batch gradients; a stochastic variant would be needed beyond ~10^5 sessions, though the `O(N M chi^2 d)` cost is linear in `M` and 4 500 × 35 sites × χ = 16 already fits in 17.3 s. (5) We did not try a higher local dimension `d > 2`, a second sweep direction schedule, or per-bond adaptive χ — all of which the literature uses and any of which could move §5.2. (6) No sequence model (DeepLog-style) is in the harness: this experiment is about tabular session features, and a sequence model would see information the count vector has thrown away. (7) Nothing here is quantum: the model is a tensor train, it is evaluated in NumPy, and no statement about quantum hardware follows from any of it.

## 7. Reproduce

```
cd experiments/23-mps-anomaly-logs
uv sync
uv run pytest -q                 # 23 tests, ~13 s
uv run python run.py --quick     # chi in {1,2,4}, 1000 train, 3 sweeps, 1 seed, ~11 s
uv run python run.py             # chi in {1,2,4,8,16}, 5000 train, 6 sweeps, 3 seeds, ~203 s
```

Outputs: `results/results.json` (every number in §5, plus the full per-seed record under `per_seed`), `results/roc_curves.png`, `results/auc_vs_chi.png`, `results/entanglement_importance.png`, `results/training_curve.png`.

Deviations from the plan: (a) `--quick` runs χ ∈ {1, 2, 4} rather than {2, 4}, because the χ = 1 product-state control is the experiment's decisive comparison and costs 0.1 s; (b) features are `log1p`-transformed before the min-max scaling (§2), with the untransformed baselines reported in §5.6; (c) the Wang et al. "fraction outside the kernel" objective is replaced by the Born log-likelihood of Han et al., as the task specified, and the paper's own objective is not implemented; (d) `quimb` is a dependency but is used only as an independent cross-check of the norm and overlap contractions in the test suite — the model itself is plain NumPy.

## References

- Stoudenmire, Schwab. *Supervised Learning with Quantum-Inspired Tensor Networks*. arXiv:1605.05775 (NIPS 2016). — the `[cos, sin]` feature map and DMRG-style learning.
- Han, Wang, Fan, Wang, Zhang. *Unsupervised Generative Modeling Using Matrix Product States*. arXiv:1709.01662 (Phys. Rev. X 8, 031012, 2018). — the Born-machine log-likelihood objective and two-site sweeps used here.
- Wang, Roberts, Vidal, Leichenauer. *Anomaly Detection with Tensor Networks*. arXiv:2006.02516.
- *SMT-AD: scalable matrix-product-state anomaly detection*. arXiv:2604.06265. Further MPS anomaly detection: arXiv:2412.15826.
- Jobst et al. *tn4ml: Tensor Network Training and Customization for Machine Learning*. arXiv:2502.13090.
- Du, Li, Zheng, Srikumar. *DeepLog: Anomaly Detection and Diagnosis from System Logs through Deep Learning*. CCS 2017.
- Meng et al. *LogAnomaly: Unsupervised Detection of Sequential and Quantitative Anomalies in Unstructured Logs*. IJCAI 2019.
- He, Zhu, He, Lyu. *Loghub: A Large Collection of System Log Datasets towards Automated Log Analytics*. arXiv:2008.06448.
- Xu, Huang, Fox, Patterson, Jordan. *Detecting Large-Scale System Problems by Mining Console Logs*. SOSP 2009. — the HDFS block-session dataset.
- Oseledets. *Tensor-Train Decomposition*. SIAM J. Sci. Comput. 33(5):2295–2317, 2011.
- Schölkopf, Platt, Shawe-Taylor, Smola, Williamson. *Estimating the Support of a High-Dimensional Distribution*. Neural Comput. 13, 1443 (2001). — one-class SVM.
- Liu, Ting, Zhou. *Isolation Forest*. ICDM 2008.
- Shaydulin, Wild. *Importance of kernel bandwidth in quantum machine learning*. PRA 106, 042407 (2022), arXiv:2111.05451. — why the bandwidth sweep in §5.6 is not optional.
