# Matrix-product-operator compression of neural-network weights: a reproducible small-scale study of the CompactifAI recipe with layer-wise ablation against SVD, pruning and quantisation

**Abstract.** CompactifAI (arXiv:2401.14109) replaces the weight matrices of large language models with matrix-product operators (MPOs, i.e. tensor trains) and reports up to ~95 % compression after a short "healing" retraining pass, but the code and the layer-wise ablations are closed. We reimplement the recipe from scratch in NumPy at a scale where every number is reproducible on a laptop: TT-SVD compression of the weight matrices of two MLPs trained on `sklearn.load_digits` (64→512→256→10 and 64→1024→1024→10, test accuracy 0.981 ± 0.006 and 0.980 ± 0.004 over 5 seeds), with exact gradients through the cores so that the compressed layers are healed in factorised form. We compare MPO against truncated SVD at an *identical* parameter budget, magnitude pruning at the same budget, uniform int8/int4 quantisation, and a random-MPO control, over bond dimensions χ ∈ {2,…,64}, and we ablate each layer separately. Three findings. (i) Without healing, MPO is the *worst* structured method at equal parameters (0.759 ± 0.085 vs 0.921 ± 0.016 for SVD and 0.969 ± 0.011 for pruning at ratio 0.109) — TT-SVD is only quasi-optimal, plain SVD is Eckart–Young optimal. (ii) After 5 epochs of healing the ordering inverts against SVD, decisively (0.821 ± 0.029 vs 0.174 ± 0.027 at ratio 0.0092), but magnitude pruning remains at least as good everywhere except the most extreme budget (ratio 7.7e-4, where MPO gives 0.317 ± 0.117 vs 0.127 ± 0.015). (iii) Training-free int4 quantisation matches the uncompressed model (0.979 ± 0.005) at a 0.125 bit ratio, beating every structured method that has not been retrained; MPO only reaches that accuracy after healing, and its contraction costs 12× more inference FLOPs than the dense matmul it replaced. The random-MPO control stays at chance for every χ, confirming that all of the signal comes from the SVD and none from the tensor-train shape.

## 1. Background & gap

**Quantum-inspired, not quantum.** This experiment uses no qubits, no circuits and no `qcore` backend. The only thing borrowed from quantum computing is the *tensor-network toolchain*: the matrix-product-operator form used to represent operators in quantum many-body physics, and the sequential-SVD (TT-SVD) algorithm used to build it. Everything runs in NumPy on real-valued classical weight matrices. `run.py` still accepts `--backend` for contract compatibility but ignores it, and records `"backend": "none (classical tensor network)"` in `results/results.json`.

**What exists.** Tensorising neural-network weights is an old idea. Novikov, Podoprikhin, Osokin and Vetrov ("Tensorizing Neural Networks", arXiv:1509.06569) replace fully connected layers with tensor-train matrices and report large compression of the dense layers of VGG-style networks. Gao, Zhao, Zhang, Chen, Xie and Zhang ("Compressing deep neural networks by matrix product operators", arXiv:1904.06194) formulate the same object in physics notation as an MPO and apply it to MLPs and CNNs. Both build on Oseledets' tensor-train decomposition (SIAM J. Sci. Comput. 33(5):2295–2317, 2011), which gives the sequential-SVD construction and its quasi-optimality bound.

The idea was recently revived at LLM scale. Multiverse Computing's **CompactifAI** (Tomut et al., arXiv:2401.14109) replaces the self-attention and MLP weight matrices of LLaMA-class models with MPOs and then "heals" the network with a short retraining pass; follow-up reports claim up to ~95 % compression with small accuracy loss (arXiv:2510.21844, arXiv:2602.01613, arXiv:2604.14287). None of it is reproducible: the code, the per-layer bond-dimension schedule and the layer-wise ablations are closed. The headline number is also not directly comparable to the baselines practitioners actually use, because the classical tensorisation literature predates modern post-training quantisation — GPTQ (Frantar, Ashkboos, Hoefler, Alistarh, arXiv:2210.17323) routinely reaches 4 bits per weight (8× storage reduction) with negligible perplexity loss — and predates the pruning results of Han, Pool, Tran and Dally (arXiv:1506.02626), which reach 90 % sparsity on classic vision nets.

**Gap.** Nobody has published a small, fully reproducible study that (i) ablates *which* layers tolerate a low bond dimension and (ii) compares MPO against plain truncated SVD **at an equal parameter budget**, against magnitude pruning at the same budget, and against int8/int4 quantisation, with and without healing, with confidence intervals over training seeds. That is what this experiment does, at a scale where every number can be regenerated in a few minutes. The aim is not to beat CompactifAI; it is to establish what the recipe does and does not buy where the whole pipeline is auditable, and to state honestly which conclusions plausibly transfer to LLM scale.

## 2. Formulation

**MPO / TT form of a weight matrix.** Let `W ∈ R^(m×n)` act as `y = W x`. Factorise the output and input indices,

```
m = m_1 · m_2 · … · m_d        n = n_1 · n_2 · … · n_d
```

(zero-padding `W` when `m` or `n` does not factorise exactly; here every factor is a power of two, see `factorise_pow2`). Reinterpret `W` as a 2d-index tensor and write it as a matrix product of `d` four-index cores `A^k ∈ R^(r_k × m_k × n_k × r_{k+1})`, with `r_0 = r_d = 1`:

```
W[(m_1…m_d),(n_1…n_d)] = Σ_{r_1…r_{d-1}}  A^1[1,m_1,n_1,r_1] · A^2[r_1,m_2,n_2,r_2] · … · A^d[r_{d-1},m_d,n_d,1]
```

This is exactly the MPO form of an operator on a 1-D quantum chain of `d` "sites" with local output dimension `m_k` and local input dimension `n_k`; `r_k` is the bond (entanglement) dimension across the cut between sites `k` and `k+1`, capped at χ.

**Parameter count.** The MPO stores

```
P_MPO = Σ_{k=1}^{d} r_k · m_k · n_k · r_{k+1}   ≤   d · χ² · max_k(m_k n_k)   =   O(d · χ² · m_i · n_i)
```

scalars, against `P_dense = m·n = Π_k m_k n_k`. The saving is exponential in `d` *provided* χ stays bounded: the dense cost is a product of `d` local dimensions, the MPO cost is a sum of `d` terms. This is the same argument that makes MPOs useful for low-entanglement quantum states, and the same caveat applies — `r_k ≤ min(Π_{j≤k} m_j n_j, Π_{j>k} m_j n_j)`, so at large χ the MPO can be *larger* than the matrix it replaces. We observe exactly that for the 1024×10 output layer (ratio 1.031 at χ = 32).

**Compression ratio.** `ratio = P_compressed / P_dense`, summed over the weight matrices that were compressed; biases are never compressed and are excluded from both numerator and denominator. Because quantisation changes the *width* of a stored number rather than how many are stored, we report both `ratio` (effective parameters at 32-bit-equivalent storage, `m·n·b/32` for `b`-bit quantisation) and `bit_ratio = stored_bits / (32·m·n)`. For pruning, `bit_ratio` includes a CSR-style `⌈log2 n⌉`-bit column index per surviving weight, while `ratio` counts values only — which flatters pruning, and is stated as such.

**Inference FLOPs.** Dense: `2mn` multiply-adds per input vector. Contracting the MPO with an input one core at a time (`mpo_matvec`) costs

```
F_MPO = Σ_{k=1}^{d}  2 · (Π_{j<k} m_j) · r_k · n_k · (Π_{j>k} n_j) · m_k · r_{k+1}
```

which reduces to `2mn` for `d = 1` (asserted in the tests). Fewer parameters therefore does **not** imply fewer FLOPs: the partially contracted intermediate carries every not-yet-contracted input leg *and* every already-produced output leg, so the contraction cost grows with χ² while the tensor it multiplies stays full size.

## 3. Method

**Model (`mlp.py`).** NumPy MLP, ReLU, softmax cross-entropy, Adam (lr 1e-3, batch 64, weight decay 1e-4), all randomness seeded. Two architectures:

- `small`: 64 → 512 → 256 → 10, 166 400 weight scalars
- `wide`: 64 → 1024 → 1024 → 10, 1 124 352 weight scalars — deliberately over-parameterised for this dataset, so one layer really does contain redundancy

**Compression (`mpo.py`, `compress.py`).** `matrix_to_mpo(W, in_dims, out_dims, chi)` performs TT-SVD: reshape to the interleaved tensor `(m_1,n_1,…,m_d,n_d)`, then sweep left to right taking a thin SVD of the current unfolding and keeping at most χ singular values. `mpo_to_matrix` contracts back; `mpo_svd_truncation_error` reports `‖W − Ŵ‖_F / ‖W‖_F`. `MPOLinear` evaluates `y = Wx` by contracting the cores with the input directly, never forming `W`; the tests assert it equals `Ŵ x` to 1e-9 for every shape and every χ, including χ = ∞, where the factorisation is exact to machine precision.

Index factorisations are balanced powers of two, `d = 3` for `small` and `d = 4` for `wide`: 512 → (8,8,8), 256 → (4,8,8), 64 → (4,4,4) at `d = 3`; 1024 → (4,4,8,8), 64 → (2,2,4,4) at `d = 4`. The 10-unit output is padded to 16 → (2,2,4) or (2,2,2,2).

**Baselines, at matched parameter budget.** For each layer and each χ, the MPO parameter count `P_MPO` is the budget:

| method | construction | budget rule |
|---|---|---|
| `svd` | `W ≈ A B`, `A ∈ R^(m×r)`, `B ∈ R^(r×n)` from the truncated SVD (Eckart–Young optimal at rank `r`) | largest `r` with `r(m+n) ≤ P_MPO` |
| `prune` | keep the `k` weights of largest magnitude, zero the rest (Han et al.) | `k = P_MPO` |
| `int8` / `int4` | uniform symmetric per-tensor absmax, `s = max abs(W) / (2^{b-1}−1)` and `Ŵ = clip(round(W/s))·s` | not budget-matched; all `mn` values kept, at `b` bits |
| `random_mpo` | Gaussian cores with exactly the MPO's shapes, rescaled to `‖W‖_F` | same shapes, same `P_MPO` |

`random_mpo` is the control that isolates what the SVD contributes: if a tensor train of that shape were intrinsically expressive, random cores would do something.

**Healing.** After compression the network is retrained for 5 epochs (Adam, lr 5e-4) **with the compressed layer kept in factorised form — the MPO cores are the trainable parameters**; nothing is frozen and no layer is left dense as a substitute. Gradients are exact: the reconstructed matrix is multilinear in the cores, so

```
∂L/∂A^k = contract( ∂L/∂W , L_k , R_k )
```

with `L_k` the contraction of cores `1…k−1` and `R_k` that of cores `k+1…d` (`mpo_core_grads`), verified against finite differences both at the core level and end-to-end through the network loss. The forward pass reconstructs the dense matrix from the cores rather than contracting the cores with each minibatch — mathematically identical (asserted in the tests) and cheaper at these sizes. SVD factors, the pruning mask (gradients are masked, so pruned weights stay zero) and the quantised layers (straight-through estimator, Bengio et al. 2013) are healed the same way.

**Ablation.** Each layer in isolation, MPO at χ ∈ {2,4,8,16,32}, other layers left dense; and all layers together over the χ grid of the main curve.

**Metrics.** Test accuracy (mean and 95 % Student-t interval over 5 training seeds; each seed re-splits the data and re-initialises the network), compression ratio, bit ratio, relative Frobenius error of the reconstructed weight, FLOP ratio, and wall-clock of the compression step itself.

## 4. Experimental setup

| item | value |
|---|---|
| dataset | `sklearn.datasets.load_digits` (1797 × 8×8 greyscale digits, 10 classes; Alpaydin & Kaynak, UCI), pixels /16, per-feature standardisation fitted on train |
| split | 75 / 25 stratified, re-drawn per seed → 1347 train / 450 test |
| seeds | 0–4 (full), 0–1 (`--quick`); seed controls split, init and batch order |
| training | Adam lr 1e-3, batch 64, weight decay 1e-4, 30 epochs (15 in `--quick`) |
| healing | Adam lr 5e-4, 5 epochs (3 in `--quick`) |
| χ grid | {2,4,8,16,32,64} for the method/healing curves, {2,4,8,16,32} for the per-layer ablation ({4,16} in `--quick`) |
| backend | none — classical NumPy tensor network (`--backend` accepted and ignored) |
| hardware | Apple Silicon laptop, macOS 27.0 arm64, Python 3.13.5, NumPy 2.5.3, qcore 0.1.0 |
| wall-clock, full run | 207 s (measured while three other experiments in this repo were saturating the CPU; an idle machine is faster) |
| wall-clock, `--quick` | ≈ 4 s |
| wall-clock, `uv run pytest -q` | ≈ 5 s (28 tests) |

Baseline (uncompressed) accuracy, mean ± 95 % CI over 5 seeds:

| model | dims | weight scalars | dense FLOPs / sample | test accuracy |
|---|---|---|---|---|
| `small` | 64-512-256-10 | 166 400 | 332 800 | 0.9813 ± 0.0064 |
| `wide` | 64-1024-1024-10 | 1 124 352 | 2 248 704 | 0.9796 ± 0.0041 |

## 5. Results

All numbers below are copied from `results/results.json` (5 seeds, `wide` MLP, **all three weight layers compressed simultaneously**). `ratio` = compressed/dense parameters, `bit ratio` = compressed/dense stored bits, `FLOPs` = MPO-contraction FLOPs / dense FLOPs, `rel err` = worst per-layer `‖W − Ŵ‖_F/‖W‖_F`.

| method | χ | params | ratio | bit ratio | FLOPs | rel err | accuracy | accuracy after healing | compress s |
|---|---|---|---|---|---|---|---|---|---|
| mpo | 2  | 864     | 0.00077 | 0.00077 | 0.09  | 1.000 | 0.098 ± 0.005 | **0.317 ± 0.117** | 0.06 |
| mpo | 4  | 2 880   | 0.00256 | 0.00256 | 0.30  | 0.999 | 0.110 ± 0.032 | 0.511 ± 0.116 | 0.07 |
| mpo | 8  | 10 368  | 0.00922 | 0.00922 | 1.07  | 0.996 | 0.138 ± 0.022 | 0.821 ± 0.029 | 0.13 |
| mpo | 16 | 36 992  | 0.0329  | 0.0329  | 3.81  | 0.984 | 0.226 ± 0.068 | 0.949 ± 0.023 | 0.24 |
| mpo | 32 | 122 496 | 0.1089  | 0.1089  | 12.20 | 0.947 | 0.759 ± 0.085 | **0.980 ± 0.005** | 0.20 |
| mpo | 64 | 374 400 | 0.3330  | 0.3330  | 39.13 | 0.815 | 0.971 ± 0.009 | 0.971 ± 0.007 | 0.23 |
| svd | 2  | 4 170   | 0.00371 | 0.00371 | 0.004 | 0.997 | 0.139 ± 0.037 | 0.165 ± 0.031 | 0.44 |
| svd | 4  | 4 170   | 0.00371 | 0.00371 | 0.004 | 0.997 | 0.139 ± 0.037 | 0.165 ± 0.031 | 0.45 |
| svd | 8  | 7 306   | 0.0065  | 0.0065  | 0.007 | 0.994 | 0.139 ± 0.035 | 0.174 ± 0.027 | 0.45 |
| svd | 16 | 35 442  | 0.0315  | 0.0315  | 0.032 | 0.976 | 0.359 ± 0.080 | 0.815 ± 0.071 | 0.45 |
| svd | 32 | 122 020 | 0.1085  | 0.1085  | 0.109 | 0.927 | **0.921 ± 0.016** | 0.972 ± 0.006 | 0.45 |
| svd | 64 | 362 596 | 0.3225  | 0.3225  | 0.322 | 0.765 | 0.976 ± 0.003 | 0.979 ± 0.004 | 0.39 |
| prune | 2  | 864     | 0.00077 | 0.0010 | 0.001 | 0.996 | 0.092 ± 0.005 | 0.127 ± 0.015 | 0.01 |
| prune | 4  | 2 880   | 0.00256 | 0.0033 | 0.003 | 0.990 | 0.140 ± 0.055 | 0.486 ± 0.101 | 0.01 |
| prune | 8  | 10 368  | 0.00922 | 0.0118 | 0.009 | 0.972 | 0.425 ± 0.089 | **0.887 ± 0.012** | 0.02 |
| prune | 16 | 36 992  | 0.0329  | 0.0421 | 0.033 | 0.919 | 0.904 ± 0.039 | 0.962 ± 0.013 | 0.01 |
| prune | 32 | 122 176 | 0.1087  | 0.1386 | 0.109 | 0.792 | **0.969 ± 0.011** | 0.977 ± 0.007 | 0.01 |
| prune | 64 | 358 656 | 0.3190  | 0.4114 | 0.319 | 0.488 | 0.980 ± 0.004 | 0.980 ± 0.005 | 0.02 |
| random_mpo | 2–64 | = mpo | = mpo | = mpo | = mpo | ≈ 1.42 | 0.078–0.110 | (not healed) | 0.05–0.28 |
| int8 | – | 281 088 | 0.2500 | 0.2500 | 1.00 | 0.013 | **0.980 ± 0.004** | – | 0.0003 |
| int4 | – | 140 544 | 0.1250 | 0.1250 | 1.00 | 0.227 | **0.979 ± 0.005** | – | 0.0003 |

![accuracy vs compression ratio](results/accuracy_vs_compression.png)

**5.1 Without healing, MPO is the worst structured method at equal parameters.** At ratio ≈ 0.109 the ordering is pruning 0.969 ± 0.011 > SVD 0.921 ± 0.016 > MPO 0.759 ± 0.085, with non-overlapping intervals. This is expected and is worth stating plainly: truncated SVD is the Eckart–Young optimal rank-`r` approximation of the matrix, whereas TT-SVD is only quasi-optimal (its error is bounded by √(d−1) times the best TT error) and it optimises a *reshaped* tensor whose modes have no reason to align with the structure of a trained weight matrix. The relative Frobenius errors confirm it: 0.947 for MPO at χ = 32 against 0.927 for SVD and 0.792 for pruning at the same budget.

**5.2 Healing inverts the MPO/SVD ordering, decisively.** Five epochs of retraining with the cores as trainable parameters gives, at ratio ≈ 0.0092, MPO 0.821 ± 0.029 against SVD 0.174 ± 0.027; at ratio ≈ 0.033, MPO 0.949 ± 0.023 against SVD 0.815 ± 0.071; at ratio ≈ 0.109, MPO 0.980 ± 0.005 against SVD 0.972 ± 0.006 (here the intervals overlap). SVD's problem is that a rank-`r` factorisation at these budgets forces `r` to 1–3 for the 1024×1024 layer, and a rank-1 bottleneck cannot be healed — the gradient cannot increase the rank. The MPO at the same budget keeps `d−1 = 3` independent bonds and therefore a much richer trainable subspace at the same parameter count. This is the strongest pro-MPO result in the study, and it is a statement about *trainability of the factorised format*, not about approximation quality.

**5.3 MPO does not beat magnitude pruning, except at the extreme.** After healing, pruning is at least as accurate as MPO at every budget from 0.0026 to 0.33 and significantly better at 0.0092 (0.887 ± 0.012 vs 0.821 ± 0.029). Only at the most extreme budget, ratio 7.7e-4 (864 parameters for the whole network), does MPO win: 0.317 ± 0.117 vs 0.127 ± 0.015. Note also that pruning's `ratio` ignores the index overhead; its `bit_ratio` is ~1.27× larger, which closes part of the gap in favour of MPO.

**5.4 Training-free int4 beats everything that has not been retrained.** Per-tensor absmax int4 gives 0.979 ± 0.005 at a bit ratio of 0.125 — statistically indistinguishable from the uncompressed 0.9796 ± 0.0041 — with a compression cost of 0.3 ms and no retraining. No structured method reaches that accuracy without healing below ratio 0.33. After healing, MPO at χ = 32 matches it (0.980 ± 0.005) at a slightly smaller bit ratio (0.109), so the honest comparison is: *MPO + 5 epochs of retraining ≈ int4 + nothing, at the same storage, and at 12× the inference FLOPs*. Quantisation and factorisation are also composable in principle (CompactifAI quantises the cores); we did not test that composition.

**5.5 The random-MPO control stays at chance.** Gaussian cores with identical shapes and matched Frobenius norm give 0.078–0.110 accuracy at every χ (10-class chance = 0.10) and relative error ≈ 1.42 ≈ √2, the value expected for two uncorrelated matrices of equal norm. The tensor-train *shape* carries no information; everything comes from the SVD. Any claim that "tensor networks are a good inductive bias for weights" has to survive this control.

**5.6 Parameter compression is not FLOP compression.** The measured MPO contraction cost crosses the dense cost at χ = 8 (1.07×) and reaches 12.2× at χ = 32 and 39× at χ = 64, while SVD and pruning reduce FLOPs in proportion to parameters (0.11× and 0.11× at ratio 0.109). At χ = 32 the MPO stores 9× fewer numbers and needs 12× more arithmetic. The `wide` model's per-layer bonds at χ = 32 are (16,32,32) for the 1024×1024 layer, and the contraction intermediate carries all four uncontracted legs — this is the `χ²` term in `F_MPO`, not an implementation artefact.

**5.7 Per-layer ablation: bond dimension should not be uniform.**

![per-layer ablation heatmap](results/ablation_heatmap.png)

Compressing one layer at a time with MPO (other layers dense), `wide` model, 5 seeds — accuracy (and that layer's own compression ratio in brackets):

| layer | shape | χ=2 | χ=4 | χ=8 | χ=16 | χ=32 |
|---|---|---|---|---|---|---|
| L1 | 64×1024 | 0.166 (0.004) | 0.324 (0.012) | 0.652 (0.044) | 0.864 (0.149) | 0.970 (0.548) |
| L2 | 1024×1024 | 0.148 (0.0004) | 0.162 (0.002) | 0.297 (0.005) | 0.620 (0.021) | 0.897 (0.073) |
| L3 | 1024×10 | 0.455 (0.014) | 0.718 (0.047) | 0.860 (0.169) | 0.908 (0.531) | 0.963 (1.031) |

and for `small` (64-512-256-10):

| layer | shape | χ=2 | χ=4 | χ=8 | χ=16 | χ=32 |
|---|---|---|---|---|---|---|
| L1 | 64×512 | 0.192 (0.008) | 0.388 (0.023) | 0.660 (0.078) | 0.894 (0.281) | 0.981 (1.062) |
| L2 | 512×256 | 0.171 (0.003) | 0.289 (0.011) | 0.607 (0.037) | 0.857 (0.137) | 0.968 (0.523) |
| L3 | 256×10 | 0.544 (0.056) | 0.737 (0.163) | 0.928 (0.525) | 0.968 (1.025) | 0.981 (2.025) |

Two effects pull in opposite directions, and both are invisible if only a uniform χ is reported:

- **Accuracy tolerance.** The narrow layers touching the 10-class output tolerate the lowest χ (L3 loses only 0.072 accuracy at χ = 16), the big square hidden layer tolerates it worst (L2 loses 0.360 at χ = 16 and 0.832 at χ = 2). Its relative Frobenius error is ≈ 1.000 at χ = 2, i.e. the MPO retains essentially nothing of a 1024×1024 trained weight matrix at bond dimension 2.
- **Compression actually obtained.** Only the big square layer yields real compression at usable χ (ratio 0.021 at χ = 16, 0.073 at χ = 32). For L3, MPO *inflates* the layer: ratio 0.531 at χ = 16 and 1.031 at χ = 32 — more parameters than the dense matrix. For `small`'s L1 at χ = 32 the MPO is exact (rel err 0.000) and 6 % larger than the dense matrix.

So the layer that is easiest to compress in accuracy terms is the one where MPO buys nothing, and the layer where MPO buys everything is the one that tolerates low χ worst. A per-layer χ schedule (which CompactifAI has and does not publish) is not an optimisation detail here; it is the whole game.

**5.8 Healing does the work, not the approximation.**

![healing before/after](results/healing_vs_chi.png)

At χ = 16, all layers compressed, the reconstruction keeps almost nothing of the original weights (worst-layer relative Frobenius error 0.984) and the un-healed accuracy is 0.226 ± 0.068 — yet 5 epochs of healing reach 0.949 ± 0.023, within 0.03 of the uncompressed model. Healing costs 1.7–3.4 s here, i.e. 0.3–0.5× the 6.4 s of training the dense model from scratch. The compressed format is therefore acting as a *constrained architecture that is retrained*, not as an approximation of the original network. At χ = 64 healing is neutral-to-slightly-harmful for MPO (0.971 ± 0.009 → 0.971 ± 0.007; three of the five seeds lost a little accuracy), which is consistent: there is nothing left to recover.

## 6. Discussion & limitations

**Does MPO beat SVD at equal parameters?** Not as an approximation — it is strictly worse, as theory predicts. But as a *trainable* factorisation it is much better, and the margin grows as the budget shrinks (0.821 vs 0.174 at ratio 0.0092). The mechanism is concrete and probably general: a rank-`r` SVD at a tight budget collapses to `r ≤ 3`, and rank is a hard constraint that gradient descent cannot escape; an MPO at the same budget distributes the same parameters over `d−1` bonds and spans a much larger manifold. This is the part of the CompactifAI story that we can confirm at this scale.

**Does healing recover?** Yes, and it is doing nearly all of the work below ratio 0.1. That reframes what "95 % compression" means: it is not "the MPO approximates the model well", it is "an MPO-shaped model of that size can be retrained to the same accuracy". Any published compression number that includes a healing pass should be read as an architecture-search result with a warm start, and should be compared against training a same-sized dense model from scratch — a baseline we did not run and which nobody in this literature seems to run either. (At this scale it would be easy to add and would probably be competitive; we flag it as the most useful missing control.)

**Does MPO beat the practical baselines?** No. Training-free int4 matches the uncompressed model at a 0.125 bit ratio, and magnitude pruning after healing is at least as good as MPO almost everywhere. MPO's one clear win is at budgets so extreme (ratio < 1e-3) that no rank-1 SVD and no sparse mask can even be constructed — structurally, `P_MPO` can go below `min(r(m+n))`, and the accuracy it retains there (0.317 vs 0.127 for pruning) is not noise.

**What would change at LLM scale?** Three things plausibly favour MPO, and one does not. (a) LLM weight matrices are far larger (4096², 11008×4096), so `d` can be 4–6 and the `O(d χ² m_i n_i)` term is a much smaller fraction of `m·n`; our 1024×1024 layer is near the small end where the constant dominates. (b) Transformer weights are empirically closer to full-rank than these MLP weights, which hurts SVD more than MPO. (c) LLM decoding is memory-bandwidth-bound, so the 12× FLOP penalty we measure may not translate into a 12× latency penalty — but that needs measuring, not assuming, and for prefill it very likely does bite. Against all that: the healing budget is the dominant cost and scales with the model, and modern quantisation (GPTQ and successors, not our per-tensor absmax) is a far stronger baseline than the one we could afford to implement here.

**Limitations, explicitly.** (1) One tiny dataset (1797 samples, 450 test), so a 0.01 accuracy difference is ~4 test images; the CIs reflect seed variance only, not dataset variance. (2) MLPs only — no attention, no convolution, no layer norm. (3) Uniform χ across layers in the main curve; §5.7 shows a tuned schedule would change the numbers, so our MPO curve is a lower bound on what MPO can do. (4) Our quantisation baseline is per-tensor absmax, the weakest reasonable choice; GPTQ or per-channel scaling would be stronger still, making §5.4 conservative in the *opposite* direction to our MPO results. (5) Pruning's `ratio` counts values only; `bit_ratio` is the fairer column. (6) We never compose methods (quantised MPO cores, pruned-then-healed-then-quantised), which is what production pipelines do. (7) Healing uses the full training set; a data-free or distillation-only healing pass, which is the realistic LLM setting, would be harder. (8) "Quantum-inspired" here means only the tensor-network toolchain — TT-SVD and MPO contraction. No quantum resource is used or simulated, and nothing here supports a claim about quantum advantage.

## 7. Reproduce

```
cd experiments/13-mpo-weight-compression
uv sync
uv run pytest -q                       # 28 tests, ~5 s
uv run python run.py --quick           # small MLP, chi in {4,16}, 2 seeds, ~4 s
uv run python run.py                   # both MLPs, chi in {2..64}, 5 seeds, ~207 s
```

Outputs: `results/results.json` (every number in section 5, plus the full per-seed record under `per_seed`), `results/accuracy_vs_compression.png`, `results/ablation_heatmap.png`, `results/healing_vs_chi.png`, `results/run.log`.

Deviation from the original plan: the χ grid for the method-comparison and healing curves was extended to include 64. With all three layers compressed, {2,…,32} alone lies entirely below the un-healed accuracy cliff for the `wide` model, so the curve would have had no upper anchor. The per-layer ablation keeps the original {2,4,8,16,32}.

## References

- Tomut et al., *CompactifAI: Extreme Compression of Large Language Models using Quantum-Inspired Tensor Networks*, arXiv:2401.14109.
- CompactifAI follow-ups: arXiv:2510.21844, arXiv:2602.01613, arXiv:2604.14287.
- Novikov, Podoprikhin, Osokin, Vetrov, *Tensorizing Neural Networks*, arXiv:1509.06569 (NeurIPS 2015).
- Gao, Zhao, Zhang, Chen, Xie, Zhang, *Compressing deep neural networks by matrix product operators*, arXiv:1904.06194 (Phys. Rev. Research 2, 023300, 2020).
- Oseledets, *Tensor-Train Decomposition*, SIAM J. Sci. Comput. 33(5):2295–2317, 2011.
- Frantar, Ashkboos, Hoefler, Alistarh, *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*, arXiv:2210.17323.
- Han, Pool, Tran, Dally, *Learning both Weights and Connections for Efficient Neural Networks*, arXiv:1506.02626.
- Bengio, Léonard, Courville, *Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation*, arXiv:1308.3432 (straight-through estimator).
- Alpaydin, Kaynak, *Optical Recognition of Handwritten Digits*, UCI Machine Learning Repository — the dataset behind `sklearn.datasets.load_digits`.
