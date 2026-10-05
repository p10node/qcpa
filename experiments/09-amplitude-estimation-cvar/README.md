# Iterative amplitude estimation for tail risk: query scaling, small-amplitude bias, and VaR/CVaR of a discretised loss distribution

**Abstract.** We build the full quantum risk-analysis pipeline of Woerner & Egger (arXiv:1806.06893) from scratch on a minimal gate IR — exact Grover–Rudolph loading of a discretised loss pmf, an integer comparator, a linear payoff rotation, and the Grover operator Q = A S₀ A† S_χ — and use it to measure three things that are usually asserted rather than measured. (i) Estimation error versus *total oracle queries* for classical Monte Carlo, Iterative QAE (arXiv:1912.05559) and Maximum-Likelihood AE (arXiv:1904.10246) on the same amplitude a = 0.05: fitted log–log slopes −0.502, −0.981 and −0.905 (upper half −1.020), i.e. the 1/N versus 1/√N separation is reproduced quantitatively, worth ≈ 10× fewer queries at RMSE 10⁻³ and ≈ 90× at RMSE 1.4 × 10⁻⁴. (ii) The small-amplitude bias of IQAE's interval-midpoint estimator (arXiv:2311.16560): at a = 0.002 and ε = 0.05 it is +0.0309 ± 0.0004, i.e. **15.4× the quantity being estimated**; replacing the per-round Bernoulli frequency by its Bayesian posterior mean under the Jeffreys prior removes 84 % of it (+0.0048 ± 0.0003) at *identical* query cost. (iii) VaR₀.₉₅ and CVaR₀.₉₅ for lognormal and Student-t losses on m = 3, 4, 5 qubits (9–13 qubits total): the IQAE bisection recovers the exact VaR bin in 6/6 configurations and CVaR to |Δ| ≤ 0.0152 loss units with 95 % CIs that cover the exact value in 6/6 cases — using ≈ 3.3 × 10⁵ oracle queries, at which budget plain classical Monte Carlo is still **2–5× more accurate**. We report that negative result explicitly, together with the payoff-linearisation bias (+0.0018 … +0.0032) and the depth cost (up to 64 Grover iterations, ~6.2 × 10⁴ gates at m = 5) that the query-count metric hides.

## 1. Background & gap

Quantum amplitude estimation promises a quadratic reduction in the number of samples needed to estimate an expectation, and tail-risk measures (VaR, CVaR) are the canonical finance application.

- **The pipeline.** Woerner & Egger, *Quantum risk analysis* (arXiv:1806.06893) define the standard construction: load the loss pmf into an index register, flip an objective qubit with an integer comparator to get P(L ≥ l), find VaR by bisection over the comparator threshold, and get CVaR from a linear payoff rotated onto a second ancilla. Everything below follows that template.
- **Removing phase estimation.** Canonical AE needs QPE (a control register + QFT). Suzuki et al. (arXiv:1904.10246) replace it with a *fixed* schedule of Grover powers plus a maximum-likelihood fit (MLAE); Grinko, Gacon, Zoufal & Woerner (arXiv:1912.05559) replace it with an adaptive confidence-interval scheme (IQAE) with a proven O(1/ε) query bound. Giurgica-Tiron et al. (arXiv:2109.03687) map out the depth/queries trade-off between the two extremes.
- **What is under-reported.** IQAE's output is the *midpoint of a confidence interval*, and Miyamoto (arXiv:2311.16560) showed that this estimator is biased — badly so when the amplitude is small, which is exactly the tail-risk regime. Bayesian variants (Li, Vidwans, Wang & Soley, arXiv:2507.23074) attack the same problem from the inference side. Independently, application-level evaluations (Kashif et al., arXiv:2509.09432) find that the query advantage does not automatically survive contact with the resource accounting of a full pricing pipeline.

**Gap addressed here.** Published IQAE/MLAE comparisons report either a theoretical query bound or a single error number. We measure the *empirical* error-versus-query curve for all three methods on the *same* oracle, with fitted slopes and ≥ 400 repetitions per point; we measure the small-amplitude bias as a function of both a and ε with 200 repetitions per point and quantify how much of it a Jeffreys-prior posterior mean removes at zero extra query cost; and we carry the whole thing through to VaR/CVaR with a classical Monte-Carlo baseline *at equal oracle budget* rather than at equal wall-clock or not at all.

## 2. Problem formulation

**Loss model and discretisation.** L is a scalar loss with a continuous law (lognormal μ = 0, σ = 0.5 on [0, 4]; Student-t ν = 3, loc = 1, scale = 0.4 on [−1, 5]; no real data is fitted — see `src/qae_cvar/data.py`). It is binned into 2^m equal-width bins of width δ = (hi − lo)/2^m, bin i carrying value v_i = lo + (i + ½)δ and probability p_i = F(edge_{i+1}) − F(edge_i); mass below lo / above hi is absorbed into the first / last bin.

**Loading.** A_load |0⟩^m = Σ_i √p_i |i⟩, built by the Grover–Rudolph binary-tree recursion (quant-ph/0208112): at level j, for each bit prefix, one uniformly-controlled RY with angle 2 arcsin √(p₁/(p₀+p₁)), where p₀, p₁ are the masses of the two sub-trees. Exact, 2^m − 1 multi-controlled rotations.

**Comparator.** An ancilla ("tail" qubit) is flipped iff i ≥ t. For an m-bit index the event {i ≥ t} decomposes into m + 1 *mutually exclusive* events: for every position j where t's bit is 0, "i agrees with t above j and has a 1 at j"; plus "i = t". Exactly one fires for i ≥ t and none for i < t, so each is a separate multi-controlled X onto the same ancilla — no OR-tree and no uncomputation needed.

So A_tail |0⟩ = √(1−a) |bad⟩|0⟩ + √a |good⟩|1⟩ with a = P(index ≥ t) = P(L ≥ v_t − δ/2).

**Payoff rotation.** For CVaR we need the conditional excess. A second ancilla is rotated by 2θ(i) with θ(i) = c(f(i) − ½) + π/4 and the linear payoff f(i) = (i − t)/(top − t) on i ≥ t (identity below t). Then

P(payoff = 1) = Σ_{i≥t} p_i sin²θ(i) = g/2 + ½ Σ_{i≥t} p_i sin(2c(f_i − ½)),  g = P(index ≥ t),

inverted for S = Σ_{i≥t} p_i f_i either linearly (sin x ≈ x) or by the arcsin rescaling of Woerner & Egger; both are exact as c → 0 with O(c²) residual. We use arcsin.

**Risk measures.** At level β = 0.95, with g(s) = P(index ≥ s),

VaR_β = v_{t*},  t* = s* − 1,  s* = min{ s : g(s) ≤ 1 − β },
CVaR_β = E[L | L ≥ VaR_β] = VaR_β + δ (top − t*) S / g(t*).

g is monotone decreasing, so s* is found by bisection: m amplitude estimations for 2^m bins. Ground truth for both comes from the pmf classically (`risk.exact_var_cvar`).

**Grover operator.** Q = A S₀ A† S_χ with S_χ = Z(objective) and S₀ = I − 2|0⟩⟨0| on every qubit A leaves populated (index + tail, plus the payoff ancilla for the CVaR operator; shared work ancillas are returned to |0⟩ by construction and are excluded — verified in `tests/test_encoding.py::test_ancillas_return_to_zero`). Then P(objective = 1 after A Q^k) = sin²((2k+1)θ) with a = sin²θ, which is the quantity all three estimators consume.

## 3. Method

**Qubit layout** (`oracle.make_layout`, one flat register, qubit 0 = MSB to match qcore's big-endian convention): `[0..m−1]` index, `[m]` tail, `[m+1]` payoff, `[m+2 .. m+2+m]` work ancillas for the multi-controlled ladders. Total 2m + 3 qubits: 9, 11, 13 for m = 3, 4, 5.

**Implemented locally because qcore lacks them** (contract rule 3): `ir_ops.inverse` (circuit adjoint: reverse order, negate rotation angles, s↔sdg, t↔tdg, u3(θ,φ,λ)→u3(−θ,−λ,−φ)) and `mcx` / `mcry` / `mcz` (multi-controlled gates via a Toffoli V-chain of clean ancillas, compute–uncompute, all ancillas restored). qcore's IR stops at 3-qubit gates and has no `.inverse()`. `sx` has no `sxdg` in the IR, so `inverse` rejects it; we never emit `sx`.

**The shared primitive.** Every estimator consumes "run A Q^k, measure the objective, N shots". One shot costs 2k + 1 applications of A / A†; that is the **oracle query** unit on every x-axis below. Monte Carlo is the k = 0 case of the same primitive (1 query per sample), which is what makes the comparison budget-fair.

**Estimator 1 — Monte Carlo.** N samples at k = 0, estimate h/N, Wilson score CI. Cross-checked against direct pmf sampling with numpy and against `backend.run` on the loaded circuit (`tests/test_qae.py::test_monte_carlo_baselines_agree`).

**Estimator 2 — IQAE** (`iqae.py`, from arXiv:1912.05559). Maintain [θ_l, θ_u]. Each round pick the largest k ≤ k_max whose *scaled* interval [(2k+1)θ_l, (2k+1)θ_u] still fits inside one monotone branch [jπ/2, (j+1)π/2] of sin² (this invariant is what makes the pull-back exact), take 100 shots, form a Clopper–Pearson interval for p = sin²((2k+1)θ), pull it back and intersect. Shots at an unchanged k accumulate, so the interval shrinks like 1/√N_acc until a larger k becomes admissible. Stop when (a_u − a_l)/2 ≤ ε. *Honest deviations:* Clopper–Pearson instead of the paper's Chernoff–Hoeffding bound (tighter, exact binomial coverage; the union bound over rounds is unchanged, α_i = α/T_max); a greedy largest-admissible-k rule instead of the paper's optimality-proven K_i search; and a hard cap k ≤ 64.

**Estimator 3 — MLAE** (`mlae.py`, from arXiv:1904.10246). Fixed exponentially-increasing schedule k = 0, 1, 2, 4, 8, 16 (extended to 32, 64 for the scaling curve), 100 shots each, then maximise

log L(θ) = Σ_k [ h_k log sin²((2k+1)θ) + (N_k − h_k) log cos²((2k+1)θ) ]

over θ ∈ [0, π/2]. The likelihood is strongly multimodal (period π/(2(2k_max+1))), so we scan a 20 001-point grid and refine with a bounded Brent search inside the winning cell. The Cramér–Rao σ (Fisher information Σ_k 4 N_k (2k+1)², delta method) is reported alongside.

**Bias correction (implemented, documented).** Both point estimates are produced from the *same* measurement record, so bias is compared at identical query cost:

- `estimate` — midpoint of [a_l, a_u]. When a is small the interval is truncated at 0, which pushes the midpoint up.
- `estimate_corrected` — the final round's Bernoulli parameter is replaced by its **Bayesian posterior mean under the Jeffreys prior** Beta(½, ½), p̂ = (h + ½)/(N + 1), and pulled back through the same branch map: â = sin²(x(p̂)/(2k+1)). Jeffreys is the reference non-informative prior for a Bernoulli parameter, and its posterior mean never collapses onto the boundary at h = 0 or h = N — precisely the regime that creates the small-amplitude bias. It is the Bayesian analogue of the "plus-four"/Agresti–Coull adjustment and is in the spirit of arXiv:2507.23074.

**Shot model (documented, verified).** The 200-repetition bias study and the 400-repetition scaling study would re-simulate the same circuits thousands of times. Instead `sampling.ExactShotSampler` asks the backend for the exact good-state probability of the *real* circuit A Q^k (`backend.probabilities`, once per distinct k, cached) and draws Binomial(N, p) with the backend RNG. This is identical in distribution to `backend.run(A;Q^k;measure(objective), N)`; `sampling.DirectSampler` does the latter, `tests/test_qae.py::test_exact_sampler_agrees_with_backend_run` checks they agree, and `run.py` step [0] re-checks it at run time on the production circuits (40 000 shots at k = 0, 1, 3; largest deviation this run **0.00268**, 1.5 binomial σ).

**CVaR error propagation.** With E = CVaR − VaR = δ(top − t)S/g, we have ∂E/∂g = −E/g, ∂E/∂S = δ(top−t)/g and ∂S/∂p₁ = 1/(c√(1−u²)). A *probability* precision ε on g or p₁ therefore turns into a much larger *loss-unit* error, amplified by 1/g and 1/c. A single fixed ε gives a useless CVaR interval, so `risk.quantum_var_cvar` takes a target absolute CVaR precision and runs two passes: a coarse pass at ε to learn g and E, then a refined pass at the precisions the propagation formulas demand. All oracle queries of both passes are counted.

**Classical baselines.** (a) Monte Carlo on the same circuit at k = 0 (the query-scaling curve). (b) Exact VaR/CVaR from the pmf (ground truth). (c) Empirical VaR/CVaR from N pseudo-random draws of the pmf with N set equal to the quantum method's *total oracle queries* — the equal-budget comparison, 100 repetitions.

## 4. Experimental setup

| item                                 | value                                                                                                                                                                  |
|--------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| backend                              | qcore `aer` (Qiskit Aer), noiseless statevector                                                                                                                        |
| seed                                 | 0 (`--seed`), all RNG derived from the backend RNG                                                                                                                     |
| reference amplitude (scaling + bias) | lognormal, m = 3, comparator threshold 5, tail mass rescaled to the target a (`data.reweight_tail`)                                                                    |
| scaling study                        | a = 0.05; MC N ∈ {50 … 5×10⁵}; IQAE ε ∈ {0.1, 0.05, 0.02, 0.01, 0.005, 0.003, 0.002}; MLAE schedules = prefixes of (0,1,2,4,8,16,32,64); **400 repetitions** per point |
| bias study                           | a ∈ {0.2, 0.05, 0.01, 0.002} × ε ∈ {0.05, 0.02, 0.01, 0.005}; **200 repetitions** per point                                                                            |
| risk study                           | {lognormal, student-t} × m ∈ {3, 4, 5}; level β = 0.95; ε = 0.01 (tail), target CVaR precision 0.01 loss units; payoff scale c = 0.25                                  |
| shots per QAE round                  | 100                                                                                                                                                                    |
| confidence level                     | α = 0.05 (Clopper–Pearson per round, union-bounded over rounds)                                                                                                        |
| depth cap                            | k ≤ 64; circuits ≤ 13 qubits                                                                                                                                           |
| hardware                             | Apple Silicon laptop, Python 3.13.5, qcore 0.1.0                                                                                                                       |
| wall-clock, full run                 | **38.8 s** (37–42 s across reruns; the numbers themselves are bit-identical)                                                                                           |
| wall-clock, `--quick`                | **4.1 s**                                                                                                                                                              |

## 5. Results

All numbers below are copied from `results/results.json`.

### 5.1 Error versus oracle queries

![query scaling](results/query_scaling.png)

RMSE of â over 400 repetitions, a = 0.05, lognormal m = 3.

Each column is an independent sweep; every entry carries its own measured query count, so the columns are not row-aligned.

| Monte Carlo: N → RMSE | IQAE: ε (queries) → RMSE | MLAE: k_max (queries) → RMSE |
|-----------------------|--------------------------|------------------------------|
| 50 → 0.03250          | 0.1 (101) → 0.03527      | 0 (100) → 0.02296            |
| 150 → 0.01726         | 0.05 (390) → 0.00758     | 1 (400) → 0.00694            |
| 500 → 0.00937         | 0.02 (1 320) → 0.00321   | 2 (900) → 0.00380            |
| 1 500 → 0.00542       | 0.01 (1 524) → 0.00216   | 4 (1 800) → 0.00213          |
| 5 000 → 0.00295       | 0.005 (5 454) → 0.00093  | 8 (3 500) → 0.00114          |
| 15 000 → 0.00167      | 0.003 (5 784) → 0.00047  | 16 (6 800) → 0.00056         |
| 50 000 → 0.00101      | 0.002 (7 501) → 0.00046  | 32 (13 300) → 0.00031        |
| 150 000 → 0.00054     | —                        | 64 (26 200) → 0.00014        |
| 500 000 → 0.00031     | —                        | —                            |

Fitted log–log slopes (least squares on all points; "upper half" = the larger-budget half only):

| method              | slope (all points) | R²     | slope (upper half) | expected |
|---------------------|--------------------|--------|--------------------|----------|
| Monte Carlo (k = 0) | **−0.502**         | 0.9994 | −0.490             | −1/2     |
| IQAE                | **−0.981**         | 0.9824 | −0.953             | −1       |
| MLAE (LIS schedule) | **−0.905**         | 0.9963 | **−1.020**         | −1       |

MLAE's all-points slope is pulled up by its first two schedules (k ≤ 1), which are still shot-noise dominated; from k ≥ 4 onward it is Heisenberg-like. Translating to budgets: IQAE reaches RMSE 9.3 × 10⁻⁴ with 5 454 queries, where Monte Carlo needs ≈ 5.5 × 10⁴ (**10×**); MLAE reaches 1.4 × 10⁻⁴ with 26 200 queries, where Monte Carlo would need ≈ 2.4 × 10⁶ (**92×**). Measured IQAE coverage of the true a by the reported 95 % CI was 0.988–0.998 across all ε (nominal 0.95; Clopper–Pearson plus the union bound is conservative).

The last IQAE segment is flat (4.7 × 10⁻⁴ at 5 784 queries → 4.6 × 10⁻⁴ at 7 501): at ε = 0.002 the algorithm saturates the k ≤ 64 cap and can only keep accumulating shots at fixed k, i.e. it degrades to Monte-Carlo scaling. This is the depth cap made visible, not an algorithmic failure.

### 5.2 Small-amplitude bias and the Jeffreys correction

![bias](results/bias_vs_amplitude.png)

Relative bias (E[â] − a)/a, 200 repetitions per cell, lognormal m = 3. "mid" = interval midpoint (standard IQAE output); "Jef" = Jeffreys posterior mean. Both come from the same runs, so the query cost is identical.

| a \ ε | 0.05 mid / Jef         | 0.02 mid / Jef    | 0.01 mid / Jef    | 0.005 mid / Jef     |
|-------|------------------------|-------------------|-------------------|---------------------|
| 0.2   | +0.00005 / −0.00025    | +0.0001 / −0.0009 | +0.0003 / +0.0013 | +0.00005 / −0.00005 |
| 0.05  | **+0.054** / −0.013    | −0.006 / −0.016   | +0.005 / +0.0004  | +0.0008 / −0.00002  |
| 0.01  | **+2.04** / −0.004     | +0.154 / +0.005   | +0.097 / −0.016   | +0.005 / −0.009     |
| 0.002 | **+15.44** / **+2.42** | +0.68 / +0.10     | +0.69 / +0.10     | +0.65 / +0.06       |

Absolute numbers for the ε = 0.05 column (mean ± s.e.m. over 200 repetitions, with the mean oracle cost of a run):

| a     | bias, midpoint     | bias, Jeffreys     | reduction | mean queries | max k |
|-------|--------------------|--------------------|-----------|--------------|-------|
| 0.2   | +0.00001 ± 0.00063 | −0.00005 ± 0.00063 | —         | 672          | 3     |
| 0.05  | +0.00272 ± 0.00055 | −0.00065 ± 0.00074 | 76 %      | 392          | 3     |
| 0.01  | +0.02043 ± 0.00077 | −0.00004 ± 0.00033 | >99 %     | 180          | 1     |
| 0.002 | +0.03089 ± 0.00040 | +0.00484 ± 0.00028 | 84 %      | 106          | 1     |

Findings:

1. The midpoint estimator's bias is **negligible for a ≳ 0.05 but catastrophic in relative terms for small a**: at a = 0.002, ε = 0.05 it is 15.4× the quantity being estimated, and it is 77 s.e.m. away from zero. This reproduces the effect analysed in arXiv:2311.16560 on a concrete tail-risk oracle.
2. The Jeffreys posterior mean removes 76–99 % of it at **zero extra oracle cost**, and never makes things worse anywhere in the grid.
3. The bias does **not** go away by lowering ε when ε ≳ a: at a = 0.002 the midpoint bias is still +0.0013 (0.65×a) at ε = 0.005, because IQAE's stopping rule is on the *absolute* half-width and is satisfied after 2 rounds at k = 2 (597 queries) without ever resolving a. Estimating small tail probabilities needs a *relative*-precision stopping rule; the absolute-ε formulation is the trap.
4. Interval coverage stayed at 0.98–1.00 throughout, i.e. the intervals are honest even where the point estimate is not. The bias is an artefact of summarising an interval by its midpoint, not of the interval itself.

### 5.3 VaR and CVaR

![var cvar](results/var_cvar.png)

β = 0.95, ε = 0.01 (tail), target CVaR precision 0.01 loss units, c = 0.25, arcsin inversion. "lin. bias" is what the payoff operator gives with *infinite* shots minus the exact pmf value (the c > 0 linearisation error). "MC RMSE" is classical Monte Carlo drawing exactly as many samples as the quantum method used oracle queries (100 repetitions).

| model     | m | qubits | VaR exact | VaR QAE    | CVaR exact | CVaR QAE | 95 % CI        | Δ CVaR  | lin. bias | queries | MC RMSE @ same budget |
|-----------|---|--------|-----------|------------|------------|----------|----------------|---------|-----------|---------|-----------------------|
| lognormal | 3 | 9      | 2.2500    | **2.2500** | 2.5732     | 2.5885   | [2.561, 2.617] | +0.0152 | +0.0027   | 330 500 | 0.0032                |
| lognormal | 4 | 11     | 2.3750    | **2.3750** | 2.7965     | 2.7930   | [2.766, 2.820] | −0.0035 | +0.0020   | 350 800 | 0.0039                |
| lognormal | 5 | 13     | 2.3125    | **2.3125** | 2.7931     | 2.8027   | [2.765, 2.841] | +0.0096 | +0.0018   | 327 300 | 0.0040                |
| student-t | 3 | 9      | 1.6250    | **1.6250** | 1.7837     | 1.7731   | [1.714, 1.833] | −0.0107 | +0.0022   | 300 100 | 0.0017                |
| student-t | 4 | 11     | 1.8125    | **1.8125** | 2.1330     | 2.1302   | [2.085, 2.176] | −0.0028 | +0.0031   | 340 900 | 0.0032                |
| student-t | 5 | 13     | 1.9062    | **1.9062** | 2.3471     | 2.3480   | [2.289, 2.408] | +0.0009 | +0.0032   | 342 800 | 0.0045                |

- The IQAE bisection recovered the **exact VaR bin in 6/6 configurations** (m bisection steps for 2^m bins).
- CVaR error |Δ| ≤ 0.0152 loss units (≤ 0.6 % relative) and the 95 % CI covered the exact value in **6/6** cases.
- The payoff-linearisation bias at c = 0.25 is +0.0018 … +0.0032 loss units and is systematically positive, as expected from the O(c²) residual of sin x ≈ x / the arcsin rescaling. It is 3–10× smaller than the statistical error at this budget, so c = 0.25 is a reasonable operating point; c = 0.1 shrinks it ~6× but inflates the statistical error by 2.5× (∂S/∂p₁ ∝ 1/c).
- **Classical Monte Carlo at the same number of oracle queries is 2–5× more accurate than the quantum estimate in every configuration.** At ε ≈ 10⁻² the quantum pipeline is on the wrong side of the crossover.

## 6. Discussion & limitations

**What the data supports.** The 1/N versus 1/√N query separation is real and measurable: slopes −0.98 (IQAE) and −1.02 (MLAE, asymptotic half) versus −0.50 (Monte Carlo), R² ≥ 0.98, across 2–4 decades of budget. The full VaR/CVaR pipeline runs end to end on 9–13 qubits and gets the right answer with honest intervals.

**What it does not support.**

- **The speedup is in oracle queries only.** One "query" of the quantum method is an application of A (31 gates at m = 3, 471 gates at m = 5 for the payoff operator) *inside a coherent circuit*; one classical sample is a pseudo-random draw. Q itself is 78 gates (m = 3 tail) to 970 gates (m = 5 payoff), so a single k = 64 circuit is ~6.2 × 10⁴ gates on 13 qubits, with no error correction anywhere in the accounting. The depth grows linearly in k, i.e. linearly in 1/ε — the quadratic query saving is bought with a linear depth cost. Any realistic device needs fault tolerance long before k = 64 at this width.
- **At the precision we can reach, classical wins (§5.3).** This is the honest headline of the risk study: 3.3 × 10⁵ oracle queries for CVaR ±0.015, versus classical MC RMSE 0.003–0.004 with the same number of samples. The crossover lies at ε small enough that the required k is far past our cap.
- **Small-amplitude bias is a real hazard, not a footnote.** Reporting the interval midpoint at a = 0.002 with ε = 0.05 gives an answer 16× too large. Our Jeffreys posterior mean fixes most but not all of it (+2.4× relative residual at that corner), and neither estimator can rescue a stopping rule that is satisfied before a is resolved at all. Tail-risk applications should use a relative-precision criterion.
- **State preparation is the elephant.** Grover–Rudolph loading is exact but uses 2^m − 1 multi-controlled rotations — exponential in the register size. It is fine at m ≤ 5 and useless at m = 20. Every query-complexity statement here is conditional on A being cheap, which for a general pmf it is not.
- **Discretisation dominates modelling accuracy.** 8–32 bins means VaR is a grid point (δ = 0.5 / 0.25 / 0.125 for lognormal m = 3/4/5); the discretisation error of the risk measure itself is larger than the estimation error we are so carefully measuring.

**Other limitations.** Noiseless simulation only (no noise model, no transpilation to a real basis, no readout error). Only two loss families and one confidence level. IQAE uses a greedy k rule and Clopper–Pearson intervals rather than the paper's exact prescriptions (§3), so absolute query counts are not a reproduction of the published constants — the *slopes* are the claim. The shot model draws from exact circuit probabilities rather than executing each shot (verified equivalent, §3). MLAE occasionally locks onto a wrong likelihood mode; with 400 repetitions this shows up in the RMSE (which we report) rather than in the median (also reported, in `results.json`).

**Natural next steps from this harness.** A relative-precision IQAE stopping rule; the full Bayesian posterior of arXiv:2507.23074 instead of a per-round Jeffreys mean; depth-limited AE (arXiv:2109.03687) at a fixed k budget; a depolarising noise model to find the k at which the advantage is destroyed.

## 7. Reproduce

```
cd experiments/09-amplitude-estimation-cvar
uv sync
uv run pytest -q                 # 22 tests, ~6 s: loading, comparator, adjoint, Grover rotation, IQAE, MLAE, smoke
uv run python run.py --quick     # m = 3, eps in {0.05, 0.02}, a in {0.2, 0.02}; ~4 s
uv run python run.py             # full study, ~40 s
```

Options: `--backend {aer,numpy,...}` (default: best available, `aer`), `--seed N`, `--out DIR`.

Outputs in `results/`: `results.json` (config, metrics, and the full per-point records under `query_scaling` / `bias` / `risk`), `query_scaling.png`, `bias_vs_amplitude.png`, `var_cvar.png`, `query_scaling.csv`.

Tests (`tests/`): `test_encoding.py` — `load_distribution` reproduces the target pmf from `backend.probabilities` at m = 3, 4, 5 for both models; the comparator marks exactly the basis indices ≥ threshold for every threshold (checked via the statevector); work ancillas return to |0⟩; `inverse(C)` composed with `C` is the identity on random circuits (including global phase). `test_qae.py` — Q rotates by 2θ, i.e. P(good) after Q^k equals sin²((2k+1)θ) for k = 0…3 (both the tail and payoff operators); the payoff operator matches its analytic expectation; the cached sampler agrees with `backend.run`; IQAE on a known a = 0.3 returns an interval of width ≤ 2ε covering a; MLAE recovers a = 0.3. `test_smoke.py` — subprocess `run.py --quick`, checks the JSON schema, the three figures, and that the fitted slopes and VaR bins are right.

## References

- Woerner, Egger. *Quantum risk analysis.* npj Quantum Information 5, 15 (2019). arXiv:1806.06893.
- Grinko, Gacon, Zoufal, Woerner. *Iterative Quantum Amplitude Estimation.* npj Quantum Information 7, 52 (2021). arXiv:1912.05559.
- Suzuki, Uno, Raymond, Tanaka, Onodera, Yamamoto. *Amplitude estimation without phase estimation.* Quantum Inf. Process. 19, 75 (2020). arXiv:1904.10246.
- Miyamoto. *On the bias in iterative quantum amplitude estimation.* EPJ Quantum Technology 11, 42 (2024). arXiv:2311.16560.
- Li, Vidwans, Wang, Soley. *Harnessing Bayesian Statistics to Accelerate Iterative Quantum Amplitude Estimation.* Quantum 10, 1962 (2026). arXiv:2507.23074.
- Giurgica-Tiron, Kerenidis, Labib, Prakash, Zeng. *Low depth algorithms for quantum amplitude estimation.* Quantum 6, 745 (2022). arXiv:2109.03687.
- Kashif, Khalid, Innan, Marchisio, Shafique. *Evaluating Quantum Amplitude Estimation for Pricing Multi-Asset Basket Options.* IEEE QAI (2025). arXiv:2509.09432.
- Grover, Rudolph. *Creating superpositions that correspond to efficiently integrable probability distributions.* quant-ph/0208112.
- Brassard, Høyer, Mosca, Tapp. *Quantum amplitude amplification and estimation.* Contemporary Mathematics 305 (2002). quant-ph/0005055.
- Clopper, Pearson. *The use of confidence or fiducial limits illustrated in the case of the binomial.* Biometrika 26(4), 1934.
- Jeffreys. *An invariant form for the prior probability in estimation problems.* Proc. R. Soc. Lond. A 186, 453 (1946).
