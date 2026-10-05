# Gradient-inversion attacks on quantum federated learning clients: does a variational quantum classifier leak its training data through the gradients it uploads?

**Abstract.** Quantum federated learning papers argue that a variational quantum classifier (VQC) client is "inherently private" because the server sees only gradients of a quantum model. We test that claim the way the classical privacy literature tests it: an honest-but-curious server that knows the architecture and parameters runs a gradient-inversion attack (DLG and cosine-matching, L-BFGS with random restarts, all finite-difference probes batched into one adjoint pass) on the gradient a client uploads, and we measure reconstruction error against the same attack on logistic-regression and MLP clients with identical data (sklearn digits, PCA to d ∈ {4, 6, 8} features, even-vs-odd), batch sizes B ∈ {1, 4, 16}, shot noise, Gaussian DP noise and FedAvg local steps. The answer is not about quantumness. (1) Identifiability is set by the readout light cone: with ⟨Z₀⟩ readout and a CZ ring, the Jacobian ∂g/∂x of a single-example gradient has rank min(d, 2L − 1) — rank 1 at depth L = 1 for every d, so the attack cannot recover x₁ … x_{d−1} no matter how it is run — and full rank at L = 4 for d ≤ 6. (2) Once full-rank, a single example is reconstructed exactly (MSE 0.000 on [0, 1]-scaled features at d = 4, 6; 0.003 at d = 8 where rank is 7/8), exactly as for the linear and MLP clients; data re-uploading restores full rank at L = 2. (3) At B ≥ 4 the VQC gradient is full-rank (16/16, 24/24) yet the attack fails (MSE 0.05–0.08, success 0 %) while the MLP client at d = 6, B = 4 is inverted to MSE 0.0003: the VQC's protection at larger batches is the non-convexity of the periodic attack objective, not a shortage of information. (4) At full rank the VQC B = 1 attack succeeds in about half the trials under exact gradients and 1 000-shot gradients, and is destroyed only by 100 shots combined with σ = 0.1 DP noise; the MLP B = 1 attack survives σ = 0.1 (MSE 0.0007). "Inherent privacy" therefore reduces to two classical statements — shallow circuits with local readout are under-determined, and small-batch VQC inversion is a hard non-convex problem — both of which a designer can quantify with the Jacobian rank and a restart budget before promising anything.

## 1. Background & gap

Gradient inversion is the canonical privacy attack on federated learning: Zhu, Liu, Han ("Deep leakage from gradients", NeurIPS 2019, arXiv:1906.08935) recover training images from a single uploaded gradient by matching gradients; Zhao et al. (iDLG, arXiv:2001.02610) recover the label analytically; Geiping et al. ("Inverting gradients", NeurIPS 2020, arXiv:2003.14053) use a cosine objective and total variation to invert at batch sizes up to 100. Quantum federated learning (arXiv:2309.13002; arXiv:2510.06228; arXiv:2511.07471; arXiv:2310.06973; scalable VQC clients arXiv:2602.16623) states or implies that the quantum client protects the data because the mapping from inputs to gradients is a quantum circuit. No paper runs the attack.

Gap: an implementation of DLG/cosine inversion against a VQC client, with the identifiability of x from ∂L/∂θ made explicit (Jacobian rank), and the same protocol on classical clients so that "quantum" and "small model" are not confused.

## 2. Problem formulation

**Client.** Features x ∈ [0, π]^d (PCA of 8×8 digits, per-feature min–max to angles), label y ∈ {0, 1} (even/odd digit). VQC (`vqc.py`, `sim.py`): r repetitions of [RY(x_i) on qubit i; L layers of RY(θ)RZ(θ) on every qubit + CZ ring]; logit = 3·⟨Z₀⟩; logistic loss. n_θ = 2·d·L·r parameters. FedSGD upload g = (1/B) Σ_i ∇_θ L(x_i, y_i; θ); FedAvg upload Δθ after E local steps of lr = 0.1.

**Attack** (`attack.py`). Unknowns x̂ ∈ [0, π]^{B×d} and label logits ν̂ ∈ R^B; objective ‖g(x̂, σ(ν̂); θ) − g‖² (DLG) or 1 − cos(g(x̂), g) (Geiping); L-BFGS-B, R = 4 restarts (2 at B = 16), ≤ 150 iterations (100 at B = 16). The attacker's gradient of the objective is obtained by finite differences over the B·d + B unknowns, all probes evaluated in *one* batched adjoint pass of the simulator (M = B·(B·d + B + 1) circuits). Reconstructed rows are Hungarian-matched to true rows (batch order is not identifiable). Success ⇔ MSE < 0.01 on [0, 1]-scaled features.

**Identifiability.** J = ∂g/∂x at the true point (n_θ × B·d); rank with tolerance and condition number. rank < B·d ⇒ the attack is ill-posed regardless of optimiser.

**Classical clients** (`baselines.py`): logistic regression (g = [(p − y)x, (p − y)]; B = 1 inverts in closed form as x = g_w / g_b) and a 16-unit tanh MLP with hand-written backprop, attacked with the identical machinery.

## 3. Method

Grid: d ∈ {4, 6, 8} × L ∈ {1, 2, 4} × B ∈ {1, 4, 16}, 2 random batches per cell, DLG and cosine objectives (DLG only at B = 16); re-uploading r = 2 at d = 6, L = 2; classical clients on the same batches. Noise phase at d = 6, L = 4 (full rank): parameter-shift gradients with S ∈ {∞, 1 000, 100} shots per expectation (exact binomial noise on every measured expectation), Gaussian DP noise σ ∈ {0, 0.01, 0.1} on the upload; FedAvg with E ∈ {1, 5} (the attacker linearises the delta as −lr·E·g). The batched adjoint simulator is checked against the qcore `aer` backend on the canonical IR circuit (|Δ⟨Z₀⟩| = 2 × 10⁻¹⁶) and its θ-gradient against qcore's parameter-shift rule (tests).

## 4. Experimental setup

| item | value |
|---|---|
| data | sklearn digits, PCA-d, angles in [0, π], labels even/odd |
| VQC | d qubits, RY encoding, L ∈ {1, 2, 4}, r ∈ {1, 2}, CZ ring, ⟨Z₀⟩; n_θ = 8 … 64 |
| attack | DLG / cosine, L-BFGS-B, R = 4 (2), maxiter 150 (100), FD probes batched |
| batches | 2 per cell; success threshold MSE < 0.01 |
| noise | shots {∞, 1 000, 100}; DP σ {0, 0.01, 0.1}; FedAvg E {1, 5} |
| backend | numpy adjoint simulator (aer for the consistency check) |
| hardware | Apple Silicon laptop, Python 3.13 |
| wall-clock, full run | 926 s (15.4 min; the d = 8, L = 4, B = 16 attacks take 157 s each) |
| wall-clock, `--quick` | ≈ 20 s |

## 5. Results

### 5.1 Identifiability: Jacobian rank of ∂g/∂x (B = 1, trial 0)

| d | L = 1 | L = 2 | L = 4 | rule |
|---|---|---|---|---|
| 4 | 1 / 4 | 3 / 4 | 4 / 4 | rank = min(d, 2L − 1) |
| 6 | 1 / 6 | 3 / 6 | 6 / 6 | |
| 8 | 1 / 8 | 3 / 8 | 7 / 8 | |

The CZ ring is diagonal, so the last entangling layer never affects ⟨Z₀⟩: after L layers the readout depends on the 2(L − 1) + 1 = 2L − 1 qubits within distance L − 1 of qubit 0. Everything outside that light cone is invisible in the gradient. Re-uploading (r = 2) at L = 2, d = 6 lifts the rank from 3/6 to 6/6. For B > 1 the unknowns grow as B·d while equations stay at n_θ: at d = 4, L = 4 the rank is 16/16 at B = 4 but 20/64 at B = 16.

![Jacobian rank](results/jacobian_rank.png)

### 5.2 Reconstruction (MSE on [0, 1]-scaled features, mean of 2 batches with 95 % bootstrap CI; success = MSE < 0.01)

VQC, DLG objective, exact gradients:

| d | L | B = 1 | B = 4 | B = 16 |
|---|---|---|---|---|
| 4 | 1 | 0.057 (rank 1) | 0.068 | 0.047 |
| 4 | 2 | 0.081, success 50 % (rank 3) | 0.047 | 0.040 |
| 4 | 4 | **0.000, success 100 %** | 0.049 (rank 16/16) | 0.035 |
| 6 | 1 | 0.082 (rank 1) | 0.084 | 0.055 |
| 6 | 2 | 0.080 (rank 3) | 0.097 | 0.052 |
| 6 | 4 | **0.000, success 100 %** | 0.079 (rank 24/24) | 0.048 |
| 8 | 1 | 0.181 (rank 1) | 0.079 | 0.059 |
| 8 | 2 | 0.163 (rank 3) | 0.107 | 0.071 |
| 8 | 4 | **0.003, success 100 %** (rank 7/8) | 0.063 (rank 25/32) | 0.060 |
| 6, r = 2 | 2 | 0.008, success 50 % (rank 6/6) | 0.054 | 0.060 |

The cosine objective is never better than DLG here (e.g. d = 6, L = 4, B = 1: 0.009 vs 0.000). Label recovery is 100 % at B = 1 in every full-rank cell.

Classical clients, same batches:

| client | d | B = 1 | B = 4 | B = 16 |
|---|---|---|---|---|
| logistic (closed form at B = 1: MSE 0.0) | 4 / 6 / 8 | 0.000 / 0.000 / 0.000 | 0.053 / 0.062 / 0.076 (rank 5–9 of 16–32) | 0.044 / 0.057 / 0.064 |
| MLP (16 hidden) | 4 / 6 / 8 | 0.000 / 0.000 / 0.000 | **0.016 / 0.0003 / 0.023** (full rank) | 0.021 / 0.018 / 0.042 (rank 64/64, 96/96, 126–128/128) |

![success vs batch](results/success_vs_batch.png)  ![gallery](results/reconstruction_gallery.png)

### 5.3 Noise and FedAvg at full rank (d = 6, L = 4 for the VQC; MLP d = 6)

| upload | VQC B = 1 | VQC B = 4 | MLP B = 1 | MLP B = 4 |
|---|---|---|---|---|
| exact gradient | 0.087 [0.000, 0.174], success 50 % | 0.069 | **0.000**, 100 % | 0.002, 100 % |
| 1 000 shots / expectation | 0.089, 50 % | 0.100 | – | – |
| 100 shots / expectation | 0.100, 0 % | 0.105 | – | – |
| exact + DP σ = 0.01 | 0.090, 50 % | 0.098 | 0.000, 100 % | 0.015, 50 % |
| exact + DP σ = 0.1 | 0.132, 0 % | 0.094 | **0.0007, 100 %** | 0.055, 0 % |
| 100 shots + σ = 0.1 | 0.245 | 0.111 | – | – |
| FedAvg E = 1 | 0.099, 50 % | 0.064 | 0.000, 100 % | 0.012, 50 % |
| FedAvg E = 5 (linearised attacker) | 0.086, 50 % | 0.079 | 0.004, 100 % | 0.039, 0 % |

The two "50 %" cells are one batch inverted to MSE ≈ 0 and one stuck in a local minimum with the same restart budget — the same VQC that gave 100 % on the two grid batches. 1 000-shot gradients change nothing; 100 shots alone remove the successes; DP noise σ = 0.1 (about 10 % of the gradient norm here) protects the VQC but not the MLP.

![MSE vs noise](results/mse_vs_noise.png)

## 6. Discussion & limitations

1. **The "quantum privacy" claim decomposes into two classical facts.** (a) With a local readout and shallow depth the gradient is a function of a few input features only (rank min(d, 2L − 1)); this is under-determination, and any classical model with a bottleneck of the same width would show it. (b) At full rank and B = 1 the VQC is inverted exactly, like every other model; at B ≥ 4 it is not, although the Jacobian is full-rank — the periodic, multi-modal attack landscape defeats L-BFGS with 4 restarts. That is "security through optimisation hardness", which the classical literature has shown to erode with better attackers (priors, more restarts, analytic label recovery); we make no claim that it holds beyond this attack budget.
2. **Depth and re-uploading — the things that make a VQC expressive — are the things that make it invertible.** Practitioners who add layers or data re-uploading for accuracy are increasing the Jacobian rank; the rank is computable at design time from ∂g/∂x and should be reported alongside accuracy.
3. **Shot noise is a weak defence, DP noise is the real one.** 1 000 shots per expectation (a typical hardware budget) leaves the attack where exact gradients leave it; 100 shots is an order of magnitude below realistic budgets. Gaussian noise of 10 % of the gradient norm blocks the VQC attack at B = 1 but not the MLP attack, because the MLP gradient has 129 entries against the VQC's 48 — the classical model is *more* over-determined and therefore more robust to noise, the opposite of the intuition behind the privacy claim.
4. **Limitations.** Two batches per cell (CIs are wide; the 50 % cells are one success and one failure); one attack family (gradient matching with FD gradients), no priors or total-variation terms; small models (d ≤ 8, n_θ ≤ 64); PCA-digit features are near-Gaussian, which is easy for L-BFGS; the FedAvg attacker uses a linearised delta; no hardware noise beyond shot and Gaussian noise; the label is recovered by optimisation rather than iDLG's analytic rule (which needs a linear last layer the VQC lacks).

## 7. Reproduce

```
cd experiments/24-qfl-gradient-inversion
uv sync
uv run pytest -q                 # simulator == qcore, parameter shift == adjoint, closed-form logistic inversion, light-cone rank, MLP attack, smoke
uv run python run.py --quick     # d = 4, L = 1, ~20 s
uv run python run.py             # full grid + noise + FedAvg, ~15 min
```

Outputs: `results/results.json` (all rows with ranks, MSEs, timings), `results/success_vs_batch.png`, `results/mse_vs_noise.png`, `results/jacobian_rank.png`, `results/reconstruction_gallery.png`.

## References

- Zhu, Liu, Han. Deep leakage from gradients. NeurIPS 2019. arXiv:1906.08935.
- Zhao, Mopuri, Bilen. iDLG: improved deep leakage from gradients. arXiv:2001.02610.
- Geiping, Bauermeister, Dröge, Moeller. Inverting gradients — how easy is it to break privacy in federated learning? NeurIPS 2020. arXiv:2003.14053.
- Quantum federated learning: arXiv:2309.13002, arXiv:2510.06228, arXiv:2511.07471, arXiv:2310.06973; FC-VQC arXiv:2602.16623.
- Pérez-Salinas et al. Data re-uploading for a universal quantum classifier. Quantum 4, 226 (2020). arXiv:1907.02085.
- Schuld, Bergholm, Gogolin, Izaac, Killoran. Evaluating analytic gradients on quantum hardware. PRA 99, 032331 (2019). arXiv:1811.11184.
- Abadi et al. Deep learning with differential privacy. CCS 2016.
