# Gate cutting at laptop scale: measured sampling overhead against the quasi-probability bound

**Abstract.** Circuit cutting runs a circuit that is too wide for one device as sub-circuits whose outcomes are
recombined with signed quasi-probability weights. The sampling cost is Γ² = Π_j γ_j² for k cut gates, with
γ = 1 + 2|sin θ| per RZZ(θ) (3 for a CZ). We implement the Mitarai–Fujii six-term gate decomposition and the
eight-term wire decomposition ourselves on the qcore IR; both reproduce their channels exactly (Choi-matrix error 0
in float64). We cut 16–24-qubit kicked-Ising chains with k = 1…6 cut gates (cut angle π/2 down to π/16) and 24-qubit
p = 1 QAOA graphs joined by 1–4 separator edges. Every point gets 24 repetitions of 2 000 shots, scored against the
exact statevector, an exact χ = 2^k MPS, the un-cut circuit at equal shots and three controls that remove the sign
bookkeeping. The estimator is unbiased: the exact term sum matches the statevector to 1.3 × 10⁻¹², and the 282 bias
z-scores have mean −0.09 and SD 1.03. Its per-shot variance on Z strings equals Γ² − ⟨O⟩² to ≤ 0.84 %, with a
fitted exponent of 2 ln γ (+0.4–2.5 %), and dropping the signs biases M by up to 619. A 10⁶-shot budget at standard
error 0.02 therefore buys 2 CZ-strength cuts, or 3 if every sub-experiment is run instead of sampled (2–13× cheaper
per shot); it also buys 5 cuts at θ = π/8 and all 4 QAOA separator edges. Main finding: the γ^{2k} bound is the
measured cost. At every point it allows, the un-cut 24-qubit circuit reaches the same error with 11–2 247 shots,
and the exact classical answer costs ≤ 8.1 s (statevector) or ≤ 0.48 s (MPS).

## 1. Background & gap

Circuit cutting (circuit knitting) runs a circuit that is too wide for one device as many narrower
sub-experiments and recombines their outcomes with signed weights. Peng, Harrow, Ozols & Wu cut *wires* by
writing the identity channel as a quasi-probability mixture of measure-and-prepare channels (PRL 125, 150504 (2020),
arXiv:1904.00102). Mitarai & Fujii cut *gates*: a two-qubit rotation becomes a signed mixture of single-qubit
rotations and single-qubit measurements, and the estimate is unbiased at a sampling cost of O(9^k/ε²) for k
CZ-class gates (New J. Phys. 23, 023021 (2021), arXiv:1909.07534; the general two-qubit bound is in
Quantum 5, 388 (2021), arXiv:2006.11174). The extent γ of the decomposition is the cost parameter. Piveteau & Sutter
showed that classical communication between the fragments lowers the overhead of n cut CNOTs from O(9^n) to O(4^n)
(IEEE Trans. Inf. Theory (2024), arXiv:2205.00016). Brenner, Piveteau & Sutter derived the optimal wire-cutting
overhead, base 16 per wire without communication and 4 with it (IEEE Trans. Inf. Theory 71, 7742 (2025),
arXiv:2302.03366). Harada, Wada & Yamamoto reach that optimum for parallel wires without ancillas (PRX Quantum 5,
040308 (2024), arXiv:2303.07340). Lowe et al. replace the Pauli measure-and-prepare basis with random measurements
(about 4^k/ε² for k wires) and bound QAOA's cost by the size of a vertex separator of the problem graph (Quantum 7,
934 (2023), arXiv:2207.14734). In software, IBM's `qiskit-addon-cutting` (formerly the Circuit Knitting Toolbox)
generates the sub-experiments. On hardware, Carrera Vazquez et al. joined two 127-qubit processors over a
real-time classical link into a 142-qubit virtual device (Nature 636, 75 (2024)).

The γ-cost is a bound on the number of shots for a worst-case bounded observable. The published reports state γ and
show an estimate. They rarely show, side by side and at sizes where every number can be checked exactly:

- the *measured* estimator variance against γ^{2k}, per observable and per shot-allocation rule;
- the error of the **un-cut** circuit sampled with the same total number of shots (the device that could run it);
- what happens when the classical sign bookkeeping, the part that makes the estimator unbiased, is removed;
- the classical method that exploits the same structure. Few cut gates across a chain also mean a small Schmidt
  rank, so an MPS with χ = 2^k is exact.

This folder implements the decompositions from scratch on the qcore IR (not with `qiskit-addon-cutting`) and
measures all four at 16–24 qubits, where the exact statevector of the whole circuit is the referee.

## 2. Problem formulation

**Gate QPD.** With qcore's convention RZZ(θ) = exp(−iθ/2 Z⊗Z) = c·I − i s·Z⊗Z, c = cos θ/2, s = sin θ/2,

  U ρ U† = c² ρ + s² (Z⊗Z) ρ (Z⊗Z) + i c s (ρ Z⊗Z − Z⊗Z ρ).

The commutator term factorises. On one qubit, i(σZ − Zσ) = S₊(σ) − S₋(σ), where S± is the RZ(±π/2) channel. On
the other, ½{Z, σ} = P₀σP₀ − P₁σP₁ =: M(σ), a Z measurement whose outcome m multiplies the estimate by (−1)^m.
Adding both orientations gives six product terms (coefficient · left op ⊗ right op):

| t | coefficient | left | right |
|---|-------------|------|-------|
| 0 | c²          | I    | I     |
| 1 | s²          | Z    | Z     |
| 2 | +cs         | S₊   | M     |
| 3 | −cs         | S₋   | M     |
| 4 | +cs         | M    | S₊    |
| 5 | −cs         | M    | S₋    |

γ(θ) = Σ\|c_t\| = 1 + 2\|sin θ\| (3 for θ = ±π/2). A CZ is e^{iπ/4}(RZ(π/2)⊗RZ(π/2))·RZZ(−π/2), so the same QPD
with two local RZs cuts it. **Wire QPD** (8 terms, γ = 4): ρ = ½ Σ_{P∈{I,X,Y,Z}} Tr(Pρ) P. Tr(Pρ) is measured
upstream in the P basis, with the eigenvalue as the sign, and P = Σ± ±\|±_P⟩⟨±_P\| is prepared downstream.

**Estimator.** For k cut gates (Γ = Π_j γ_j) and an observable O = const + Σ_i w_i f_L,i ⊗ f_R,i (f = Z strings on
one fragment), one *draw* picks term t_j with probability \|c_{t_j}\|/γ_j for every cut. It runs each fragment S
times and returns

  X = const + Γ · σ · Σ_i w_i ā_L,i ā_R,i,  ā = (1/S) Σ_shots s·f(x),  σ = Π_j sign c_{t_j},

where s is the product of (−1)^m over the fragment's drawn measurements. E[X] = ⟨O⟩ exactly. For a single Z string
and S = 1 every draw is ±Γ, so **Var X = Γ² − ⟨O⟩²** exactly. For S > 1 shots per draw, the pairing of S left
with S right shots gives

  Var_S = Γ² Σ_t p_t (μ_L² + (1 − μ_L²)/S)(μ_R² + (1 − μ_R²)/S) − ⟨O⟩²,

where μ = ⟨s·f⟩ is the signed mean of the drawn sub-experiment. The shots needed for a standard error ε are
N(ε) = Var/ε², and the un-cut circuit needs (1 − ⟨O⟩²)/ε². The γ-bound says ≤ Γ²/ε² for any observable with
\|O\| ≤ 1. Here ε = 0.02, and the budget is 10⁶ shots.

**Circuits.** (i) Kicked-Ising chain, the brickwork of experiment 38 (after Kim et al., Nature 618, 500 (2023)),
on n ∈ {16, 20, 24} open-chain qubits: an RX(θ_h) layer, then k × [RZZ(−π/2) on every edge, RX(θ_h) on every
qubit], θ_h ∈ {0.4, 0.8}. The bipartition is {0…n/2−1} \| {n/2…n−1}, so each Floquet step has exactly one cut gate,
the middle edge (a, b) = (n/2−1, n/2). Experiment 38 starts with the RZZ layer, which acts on \|0…0⟩ as a global
phase. A final RZZ layer would commute with Z readout. Both orderings would make one cut gate idle while it still
costs γ in the sampler, so we prepend the RX layer and all k cut gates act. A variant replaces the cut edge's angle
by θ_cut ∈ {−π/4, −π/8, −π/16} (γ = 2.41, 1.77, 1.39) to show γ's dependence. That variant is a different circuit,
with a weaker coupling across the cut. (ii) QAOA p = 1 for MaxCut on two random 3-regular 12-vertex halves joined by
1–4 separator edges with distinct endpoints (nested). The angles (γ, β) maximise the analytic p = 1 expectation
(Wang, Hadfield, Jiang & Rieffel, PRA 97, 022304 (2018)). Each separator edge is one RZZ(−γ) cut.

**Observables.** ⟨Z_0⟩ (far end, left), ⟨Z_a⟩ and ⟨Z_b⟩ (the cut qubits, one per side), the cross-cut ⟨Z_a Z_b⟩ and
the magnetisation M = (1/n) Σ ⟨Z_i⟩ for the chain. The QAOA observables are the cut fraction ⟨C⟩/\|E\| =
½ − (1/2\|E\|) Σ_(uv) ⟨Z_u Z_v⟩ (the constant is added exactly, not estimated), ⟨Z_a Z_b⟩ on the first separator edge
and ⟨Z_a⟩.

## 3. Method

| arm               | what it is                                                                                                                                                                                                                                           | where    |
|-------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------|
| exact referee     | qcore `aer` statevector of the whole n-qubit circuit (≤ 24 qubits), observables from its probability vector                                                                                                                                          | all      |
| QPD (`qpd.py`)    | own six-term RZZ / CZ gate cut and eight-term wire cut; each local op is a one-qubit qcore sub-circuit plus an optional Z measurement contributing a ±1 sign; terms stored as (coefficient, left op, right op)                                       | §5.1     |
| exact term sum    | own numpy branch-tree simulator over all 5^k sub-experiments per fragment (a measurement splits a branch into P₀ / P₁ with signs ±; prefixes shared), then the k-fold contraction Σ L·(⊗_j W_j)·R. Separates decomposition error from sampling error | §5.1–5.2 |
| QPD sampler       | R = 24 repetitions × N = 2 000 draws, S = 1 shot per draw and fragment; shots are Born samples of each drawn sub-experiment's exact distribution (cached per sub-experiment)                                                                         | §5.2–5.4 |
| Aer device route  | the same draws, every sub-experiment built as a qcore circuit (mid-circuit Z measurement deferred onto an ancilla via CX) and run with `get_backend("aer").run`, one seed per sub-experiment                                                         | §5.8     |
| equal-shot un-cut | the whole circuit sampled on Aer with the same R × N shots: the stand-in for a device that is wide enough                                                                                                                                            | §5.3     |
| sign controls     | the same drawn terms and shots with (a) the measurement signs dropped, (b) all signs dropped, (c) the signs replaced by uniform random ±1; exact expectations from the term sum, sampled biases with CIs                                             | §5.3     |
| shot allocation   | S ∈ {1, 4, 16, 64} shots per draw at 8 192 total shots per repetition, and "run every sub-experiment 4 times" (deterministic weights, 2·5^k circuits), all against exact theory                                                                      | §5.5     |
| wire cut          | k = 1 chain cut through the wire of qubit b (measured upstream in I/X/Y/Z, re-prepared downstream) instead of through the gate                                                                                                                       | §5.7     |
| MPS               | quimb `CircuitMPS` with χ = 2^k (exact for k RZZ layers on a chain) and χ = 2^{k−1}; qcore has no MPS backend                                                                                                                                        | §5.9     |

Metrics: per-draw variance (mean of the 24 block variances, bootstrap 95 % CI over blocks) against Γ² − ⟨O⟩² and
the exact M formula; the slope of ln Var against k (theory 2 ln γ); the shots for SE 0.02; bias = mean error of the
24 repetition estimates against the exact referee (bootstrap 95 % CI) and RMSE; the measured overhead Var_cut /
Var_un-cut per shot; the exact bias of each sign control; wall-clock of every classical route. Statistics use
`qcore.stats.bootstrap_ci` (2 000 resamples).

## 4. Experimental setup

- **Hardware / software.** One Apple Silicon laptop (macOS-27.0.1-arm64, Python 3.13.5, qcore 0.1.0 `aer`
  backend, quimb `CircuitMPS`), shared with other experiments' jobs during the run. Full run 632.6 s (10.5 min);
  `--quick` ≈ 15 s. The full run was executed twice, the second time after adding the exhaustive-variance theory.
  Every sampled number was identical (all streams are seeded); only the wall-clocks moved under load.
- **B. Chain (§5.2–5.4, §5.9).** n ∈ {16, 20, 24}, θ_h ∈ {0.4, 0.8}, k = 1…6 cut gates at θ_cut = −π/2 (γ = 3). At
  n = 24, θ_h = 0.8 there are also θ_cut ∈ {−π/4, −π/8, −π/16}. Every point gets R = 24 repetitions × N = 2 000
  draws, one shot per draw and fragment (48 000 draws), and an un-cut control of 48 000 Aer shots of the whole
  circuit split into the same 24 blocks. Fragments have 8, 10 or 12 qubits and 5^k sub-experiments each. The MPS
  referee runs at n = 24 with χ ∈ {2^(k−1), 2^k} and cutoff 10⁻¹².
- **C. Allocation (§5.5).** n = 24, θ_h = 0.8, k = 1…6. Sampled terms with S ∈ {1, 4, 16, 64} shots per draw at
  8 192 shots per repetition (8 192/S draws). "Every sub-experiment" runs each of the 5^k fragments per side 4 times
  (20 … 62 500 shots per repetition). Both use R = 24, and the exact variance of both is computed from the term
  moments.
- **D. QAOA (§5.6).** Two random 3-regular 12-vertex halves (graph seed 0) joined by 1, 2, 3, 4 nested separator
  edges (37–40 edges, n = 24, fragments 12 + 12). Angles are from the analytic p = 1 formula; R × N as in B. The
  exact MaxCut comes from numpy enumeration of all 2²⁴ assignments.
- **E. Wire cut (§5.7).** n = 24, k = 1, θ_h ∈ {0.4, 0.8}, gate cut and wire cut with the same R × N.
- **F. Aer device (§5.8).** n = 24, θ_h = 0.8, k = 1…4. The same 48 000 drawn terms as the tree sampler, with every
  drawn sub-experiment run as its own seeded qcore Aer job (5 … 625 circuits per side, ≤ 16 qubits with the
  deferred-measurement ancillas).
- **Seeds.** `--seed 0`. Every point derives its own streams (term draws, left and right shots, the random-sign
  control, the un-cut device seed and shuffles) from CRC32(seed, point, role), so no two points or sides share a
  stream.
- **Own simulation code (qcore lacks it).** The branch-tree fragment simulator (`fragments.py`), because qcore
  cannot continue a simulation from an intermediate state or branch on a signed mid-circuit outcome. It is checked
  against qcore numpy statevectors of the deferred-measurement circuit for every sub-experiment of a 3-qubit
  fragment (tests) and against Aer runs at 24 qubits (§5.8). The MPS uses quimb directly, since qcore has no MPS
  backend.

## 5. Results

### 5.1 The decompositions are exact, and so is the term sum

| θ       | γ = Σ\|c_t\| | 1 + 2\|sin θ\| | max \|ΔChoi\| | max \|Δ\| on 16 Paulis |
|---------|--------------|----------------|---------------|------------------------|
| -1.5708 | 3.0000       | 3.0000         | 0             | 0                      |
| +1.5708 | 3.0000       | 3.0000         | 0             | 0                      |
| -0.7854 | 2.4142       | 2.4142         | 0             | 0                      |
| -0.3927 | 1.7654       | 1.7654         | 0             | 0                      |
| -0.1963 | 1.3902       | 1.3902         | 0             | 0                      |
| +0.3000 | 1.5910       | 1.5910         | 0             | 0                      |
| +1.1000 | 2.7824       | 2.7824         | 0             | 0                      |
| +2.5000 | 2.1969       | 2.1969         | 0             | 0                      |

- The six-term RZZ QPD reproduces the RZZ channel's Choi matrix with error 0 (float64) at every angle. Its extent
  is 1 + 2|sin θ| to four digits, and dropping either the measurement signs or the coefficient signs breaks it by
  > 0.1 (tests). The eight-term wire QPD reproduces the identity channel to 4.4 × 10⁻¹⁶ with γ = 4.
- At circuit level, the exact sum over all 6^k terms (2·5^k fragment simulations and one contraction) matches the
  24-qubit Aer statevector to ≤ 1.3 × 10⁻¹² over all 282 point-observables. The largest residuals (10⁻¹² at
  θ_h = 0.4, k ≤ 3) belong to the referee, not to the decomposition. There the term sum and the χ = 2^k MPS agree
  with each other to ≤ 3 × 10⁻¹⁵ while both differ from Aer by 10⁻¹². Decomposition error and sampling error are
  therefore cleanly separated, and everything below is sampling.

### 5.2 Variance against k: the bound is the cost for Z strings

Chain n = 24, θ_cut = −π/2 (γ = 3). The columns give the per-shot variance
of the cut estimator (one draw = one shot of each fragment, 95 % CI over the 24 repetition blocks), the exact
theory, the per-shot variance of the un-cut circuit, and their ratio (the measured overhead); the ⟨Z11Z12⟩ and M
columns are the exact values. θ_h = 0.8:

| k | Γ²         | ⟨Z11Z12⟩ | var/shot   | 95% CI                   | Γ² − ⟨O⟩²  | un-cut var | ratio      | M      | var/shot M | theory M   | un-cut var M | ratio M    |
|---|------------|----------|------------|--------------------------|------------|------------|------------|--------|------------|------------|--------------|------------|
| 1 | 9.000      | 0.7352   | 8.491      | [8.453, 8.529]           | 8.459      | 0.459      | 18.5       | 0.7144 | 4.168      | 4.169      | 0.0395       | 105        |
| 2 | 81.0       | 0.7425   | 80.4       | [80.3, 80.5]             | 80.4       | 0.446      | 180        | 0.6406 | 34.2       | 34.2       | 0.0679       | 504        |
| 3 | 729        | 0.6803   | 729        | [728, 729]               | 729        | 0.546      | 1 336      | 0.5618 | 253        | 254        | 0.0923       | 2 744      |
| 4 | 6 561      | 0.6748   | 6 560      | [6 558, 6 562]           | 6 561      | 0.545      | 12 046     | 0.5123 | 2 014      | 2 032      | 0.1170       | 17 212     |
| 5 | 59 049     | 0.7057   | 59 048     | [59 030, 59 062]         | 59 049     | 0.499      | 1.18 × 10⁵ | 0.4793 | 17 044     | 16 918     | 0.1466       | 1.16 × 10⁵ |
| 6 | 5.31 × 10⁵ | 0.7102   | 5.31 × 10⁵ | [5.31 × 10⁵, 5.32 × 10⁵] | 5.31 × 10⁵ | 0.510      | 1.04 × 10⁶ | 0.4374 | 1.33 × 10⁵ | 1.35 × 10⁵ | 0.1672       | 7.97 × 10⁵ |

θ_h = 0.4:

| k | Γ²         | ⟨Z11Z12⟩ | var/shot   | 95% CI                   | Γ² − ⟨O⟩²  | un-cut var | ratio      | M      | var/shot M | theory M   | un-cut var M | ratio M    |
|---|------------|----------|------------|--------------------------|------------|------------|------------|--------|------------|------------|--------------|------------|
| 1 | 9.000      | 0.9770   | 8.073      | [8.025, 8.125]           | 8.045      | 0.044      | 185        | 0.9663 | 7.338      | 7.332      | 0.0046       | 1 584      |
| 2 | 81.0       | 0.8874   | 80.2       | [80.1, 80.3]             | 80.2       | 0.215      | 373        | 0.9189 | 66.6       | 66.5       | 0.0104       | 6 376      |
| 3 | 729        | 0.9333   | 728        | [728, 729]               | 728        | 0.127      | 5 738      | 0.9356 | 620        | 620        | 0.0128       | 48 403     |
| 4 | 6 561      | 0.9244   | 6 560      | [6 557, 6 562]           | 6 560      | 0.143      | 45 927     | 0.9139 | 5 283      | 5 283      | 0.0191       | 2.77 × 10⁵ |
| 5 | 59 049     | 0.9107   | 59 052     | [59 040, 59 061]         | 59 048     | 0.172      | 3.43 × 10⁵ | 0.8947 | 45 463     | 45 362     | 0.0254       | 1.79 × 10⁶ |
| 6 | 5.31 × 10⁵ | 0.9307   | 5.32 × 10⁵ | [5.31 × 10⁵, 5.32 × 10⁵] | 5.31 × 10⁵ | 0.134      | 3.97 × 10⁶ | 0.8938 | 4.03 × 10⁵ | 4.02 × 10⁵ | 0.0319       | 1.27 × 10⁷ |

![variance vs k](results/variance_vs_k.png)

Fitted slope of ln Var against k (k = 1…6; the theory for Γ² alone is 2 ln γ):

| n  | θ_h | θ_cut   | γ     | 2 ln γ | slope ZZ | slope Z_a | slope Z_0 | slope M | γ_eff (M) |
|----|-----|---------|-------|--------|----------|-----------|-----------|---------|-----------|
| 16 | 0.4 | -1.5708 | 3.000 | 2.197  | 2.213    | 2.213     | 2.209     | 2.176   | 2.968     |
| 16 | 0.8 | -1.5708 | 3.000 | 2.197  | 2.206    | 2.207     | 2.201     | 2.082   | 2.832     |
| 20 | 0.4 | -1.5708 | 3.000 | 2.197  | 2.214    | 2.214     | 2.210     | 2.178   | 2.971     |
| 20 | 0.8 | -1.5708 | 3.000 | 2.197  | 2.206    | 2.206     | 2.202     | 2.079   | 2.828     |
| 24 | 0.4 | -1.5708 | 3.000 | 2.197  | 2.214    | 2.214     | 2.210     | 2.180   | 2.974     |
| 24 | 0.8 | -1.5708 | 3.000 | 2.197  | 2.206    | 2.206     | 2.202     | 2.073   | 2.820     |
| 24 | 0.8 | -0.7854 | 2.414 | 1.763  | 1.774    | 1.775     | 1.770     | 1.657   | 2.290     |
| 24 | 0.8 | -0.3927 | 1.765 | 1.137  | 1.150    | 1.159     | 1.153     | 1.081   | 1.717     |
| 24 | 0.8 | -0.1963 | 1.390 | 0.659  | 0.675    | 0.694     | 0.687     | 0.675   | 1.401     |

- For every Z string (Z_0, Z_a, Z_b, Z_aZ_b) the measured variance equals Γ² − ⟨O⟩² to ≤ 0.84 % at all 216
  point-observables (median 0.02 %), because every draw returns ±Γ. The block-bootstrap CIs are so narrow that 198
  of 216 cover the theory. The fitted slope for ⟨Z_aZ_b⟩ is 2 ln γ + 0.4–2.5 % (+0.2–5.3 % over all Z strings). The
  excess comes from the −⟨O⟩² term, which matters only at small k and weak cuts: γ_eff = 3.01 for γ = 3 and 1.40
  for γ = 1.39.
- The magnetisation is cheaper per shot than the bound. At θ_h = 0.8 its variance falls from 0.46 Γ² (k = 1) to
  0.25 Γ² (k = 6), so its effective γ is 2.82 rather than 3. M averages 24 sites, and the fragments' second moment
  of Σz shrinks as the state scrambles. In the near-frozen regime (θ_h = 0.4, M ≈ 0.9) it stays at 0.76–0.85 Γ²
  and γ_eff = 2.97. The exact M formula matches the measurement to ≤ 1.2 %.
- Relative to the un-cut circuit the overhead is **larger** than Γ² whenever the observable is nearly deterministic.
  At θ_h = 0.4, k = 1 the measured overhead is 185 for ⟨Z_aZ_b⟩ = 0.977 (20.6 Γ²) and 1 584 for M (176 Γ²). The
  un-cut device's variance 1 − ⟨O⟩² is small there, but the cut estimator still returns ±Γ. Γ² compares the worst
  cases (Γ² against 1), not the actual variances.
- n does not matter: the n = 16, 20, 24 fits agree to 0.001 for Z strings. The overhead is set by the cut, not by
  the fragment size.

### 5.3 Bias, the equal-shot un-cut control, and the sign controls

Bias = mean error of the 24 repetition estimates (2 000 shots each) against the exact referee, with a bootstrap
95 % CI; RMSE over repetitions; the un-cut circuit gets the same 2 000 shots per repetition. θ_h = 0.8:

| n  | k | bias ZZ | 95% CI           | RMSE cut | RMSE un-cut | bias M       | 95% CI           | RMSE cut | RMSE un-cut |
|----|---|---------|------------------|----------|-------------|--------------|------------------|----------|-------------|
| 16 | 1 | -0.013  | [-0.036, 0.008]  | 0.057    | 0.0151      | -0.023       | [-0.042, -0.005] | 0.052    | 0.0062      |
| 16 | 2 | -0.078  | [-0.169, 0.017]  | 0.251    | 0.0146      | 0.016        | [-0.037, 0.071]  | 0.132    | 0.0077      |
| 16 | 3 | -0.013  | [-0.253, 0.219]  | 0.596    | 0.0153      | 0.014        | [-0.118, 0.151]  | 0.324    | 0.0083      |
| 16 | 4 | 0.031   | [-0.584, 0.638]  | 1.515    | 0.0154      | 0.022        | [-0.320, 0.408]  | 0.906    | 0.0095      |
| 16 | 5 | 0.611   | [-1.637, 2.808]  | 5.549    | 0.0152      | -0.547       | [-1.819, 0.837]  | 3.336    | 0.0095      |
| 16 | 6 | 5.061   | [-2.442, 12.0]   | 18.4     | 0.0154      | -0.420       | [-3.753, 2.865]  | 8.262    | 0.0119      |
| 20 | 1 | -0.032  | [-0.050, -0.013] | 0.058    | 0.0146      | -5.77 × 10⁻⁴ | [-0.016, 0.014]  | 0.039    | 0.0046      |
| 20 | 2 | 0.033   | [-0.030, 0.096]  | 0.159    | 0.0107      | -0.011       | [-0.071, 0.051]  | 0.155    | 0.0066      |
| 20 | 3 | 0.036   | [-0.164, 0.237]  | 0.502    | 0.0143      | 0.046        | [-0.072, 0.158]  | 0.288    | 0.0079      |
| 20 | 4 | -0.226  | [-1.097, 0.618]  | 2.117    | 0.0153      | 0.277        | [-0.113, 0.649]  | 0.980    | 0.0094      |
| 20 | 5 | 0.671   | [-1.810, 3.051]  | 6.138    | 0.0166      | -0.169       | [-1.032, 0.734]  | 2.268    | 0.0101      |
| 20 | 6 | -0.437  | [-6.544, 5.943]  | 15.6     | 0.0196      | -0.293       | [-3.054, 2.508]  | 6.995    | 0.0090      |
| 24 | 1 | -0.022  | [-0.048, 0.003]  | 0.069    | 0.0141      | -0.007       | [-0.027, 0.011]  | 0.048    | 0.0043      |
| 24 | 2 | 0.032   | [-0.041, 0.105]  | 0.186    | 0.0143      | -0.026       | [-0.068, 0.017]  | 0.114    | 0.0060      |
| 24 | 3 | -0.138  | [-0.374, 0.104]  | 0.610    | 0.0161      | 0.068        | [-0.076, 0.200]  | 0.350    | 0.0055      |
| 24 | 4 | 0.344   | [-0.324, 1.050]  | 1.731    | 0.0233      | 0.284        | [-0.060, 0.623]  | 0.902    | 0.0080      |
| 24 | 5 | -0.878  | [-3.217, 1.310]  | 5.597    | 0.0165      | -0.499       | [-1.778, 0.739]  | 3.265    | 0.0087      |
| 24 | 6 | -3.991  | [-12.1, 3.269]   | 19.8     | 0.0184      | -0.860       | [-4.711, 2.858]  | 9.519    | 0.0114      |

θ_h = 0.4:

| n  | k | bias ZZ | 95% CI           | RMSE cut | RMSE un-cut | bias M | 95% CI           | RMSE cut | RMSE un-cut |
|----|---|---------|------------------|----------|-------------|--------|------------------|----------|-------------|
| 16 | 1 | -0.031  | [-0.056, -0.005] | 0.072    | 0.0070      | -0.028 | [-0.049, -0.007] | 0.061    | 0.0019      |
| 16 | 2 | -0.042  | [-0.116, 0.031]  | 0.194    | 0.0117      | -0.018 | [-0.081, 0.048]  | 0.161    | 0.0028      |
| 16 | 3 | 0.092   | [-0.048, 0.232]  | 0.351    | 0.0086      | 0.052  | [-0.138, 0.247]  | 0.480    | 0.0024      |
| 16 | 4 | -0.212  | [-0.847, 0.419]  | 1.600    | 0.0115      | 0.437  | [-0.004, 0.883]  | 1.213    | 0.0043      |
| 16 | 5 | -1.964  | [-3.777, -0.131] | 4.865    | 0.0099      | 0.361  | [-1.727, 2.128]  | 4.981    | 0.0045      |
| 16 | 6 | -2.875  | [-9.315, 3.170]  | 15.8     | 0.0075      | 1.222  | [-3.598, 6.222]  | 12.4     | 0.0043      |
| 20 | 1 | -0.011  | [-0.038, 0.016]  | 0.068    | 0.0052      | -0.017 | [-0.042, 0.006]  | 0.064    | 0.0017      |
| 20 | 2 | -0.015  | [-0.092, 0.065]  | 0.195    | 0.0118      | -0.009 | [-0.077, 0.058]  | 0.171    | 0.0026      |
| 20 | 3 | -0.022  | [-0.234, 0.200]  | 0.523    | 0.0065      | -0.051 | [-0.285, 0.204]  | 0.609    | 0.0029      |
| 20 | 4 | 0.085   | [-0.688, 0.827]  | 1.930    | 0.0074      | -0.239 | [-0.836, 0.318]  | 1.432    | 0.0032      |
| 20 | 5 | -0.890  | [-3.209, 1.135]  | 5.494    | 0.0099      | -0.098 | [-2.249, 2.020]  | 5.272    | 0.0044      |
| 20 | 6 | -6.246  | [-13.2, 1.530]   | 19.7     | 0.0068      | 1.401  | [-3.709, 6.263]  | 12.3     | 0.0037      |
| 24 | 1 | -0.014  | [-0.042, 0.011]  | 0.067    | 0.0048      | 0.001  | [-0.018, 0.020]  | 0.049    | 0.0010      |
| 24 | 2 | 0.006   | [-0.067, 0.082]  | 0.186    | 0.0100      | -0.004 | [-0.070, 0.064]  | 0.165    | 0.0021      |
| 24 | 3 | -0.166  | [-0.439, 0.060]  | 0.654    | 0.0088      | -0.156 | [-0.396, 0.103]  | 0.652    | 0.0024      |
| 24 | 4 | 0.520   | [-0.070, 1.155]  | 1.621    | 0.0087      | 0.083  | [-0.513, 0.653]  | 1.420    | 0.0025      |
| 24 | 5 | 1.216   | [-0.719, 3.028]  | 4.825    | 0.0104      | 0.492  | [-1.462, 2.321]  | 4.695    | 0.0045      |
| 24 | 6 | -5.031  | [-9.861, 0.345]  | 13.7     | 0.0073      | 1.730  | [-4.107, 7.568]  | 14.9     | 0.0031      |

- No bias is detectable at any point. 264 of 282 CIs (chain and QAOA, all observables) cover 0. The 282 z-scores
  bias/SE have mean −0.09 and SD 1.03, and 6.7 % exceed 1.96 (percentile bootstrap with 24 blocks covers slightly
  less than 95 %). The misses cluster because the five observables of one point share their draws. The exact term
  sum (§5.1) is the stronger statement: the bias is 0 to 10⁻¹².
- At equal shots the un-cut circuit is 3.8–14× more accurate at k = 1 (RMSE 0.057–0.072 vs 0.005–0.015) and
  800–2 900× at k = 6 (RMSE 13.7–19.8 vs 0.007–0.020). The cut RMSE follows Γ/√N (dashed line in
  `bias_and_controls.png`).

Exact bias of the controls (from the term sum), n = 24. The controls are: the measurement-outcome signs dropped; all
signs dropped (coefficients and outcomes); the signs replaced by uniform random ±1. The last two columns are the
random-sign control's sampled bias.

θ_h = 0.8:

| k | ⟨Z11Z12⟩ | no meas. sign | no signs | random sign | M      | no meas. sign | no signs | random sign | random sign ZZ sampled | 95% CI           |
|---|----------|---------------|----------|-------------|--------|---------------|----------|-------------|------------------------|------------------|
| 1 | 0.7352   | -0.152        | -0.028   | -0.735      | 0.7144 | 0.009         | 1.366    | -0.714      | -0.753                 | [-0.779, -0.725] |
| 2 | 0.7425   | -0.078        | 0.415    | -0.742      | 0.6406 | 0.009         | 4.791    | -0.641      | -0.680                 | [-0.758, -0.606] |
| 3 | 0.6803   | -0.092        | 1.193    | -0.680      | 0.5618 | 0.017         | 13.4     | -0.562      | -0.652                 | [-0.849, -0.451] |
| 4 | 0.6748   | -0.129        | 2.326    | -0.675      | 0.5123 | 0.030         | 36.6     | -0.512      | -1.306                 | [-1.978, -0.634] |
| 5 | 0.7057   | -0.151        | 4.110    | -0.706      | 0.4793 | 0.042         | 100      | -0.479      | 0.965                  | [-2.063, 4.023]  |
| 6 | 0.7102   | -0.157        | 7.033    | -0.710      | 0.4374 | 0.055         | 265      | -0.437      | -1.287                 | [-9.549, 6.250]  |

θ_h = 0.4:

| k | ⟨Z11Z12⟩ | no meas. sign | no signs | random sign | M      | no meas. sign | no signs | random sign | random sign ZZ sampled | 95% CI           |
|---|----------|---------------|----------|-------------|--------|---------------|----------|-------------|------------------------|------------------|
| 1 | 0.9770   | -0.020        | 1.182    | -0.977      | 0.9663 | 9.19 × 10⁻⁴   | 1.900    | -0.966      | -0.990                 | [-1.015, -0.963] |
| 2 | 0.8874   | -0.003        | 4.627    | -0.887      | 0.9189 | 1.88 × 10⁻⁴   | 7.231    | -0.919      | -0.805                 | [-0.905, -0.709] |
| 3 | 0.9333   | -0.047        | 13.2     | -0.933      | 0.9356 | 0.003         | 23.8     | -0.936      | -0.788                 | [-0.976, -0.594] |
| 4 | 0.9244   | -0.014        | 35.1     | -0.924      | 0.9139 | 0.002         | 70.9     | -0.914      | -0.941                 | [-1.519, -0.377] |
| 5 | 0.9107   | -0.044        | 91.0     | -0.911      | 0.8947 | 0.004         | 208      | -0.895      | -1.943                 | [-3.675, -0.192] |
| 6 | 0.9307   | -0.030        | 234      | -0.931      | 0.8938 | 0.005         | 619      | -0.894      | -3.513                 | [-8.313, 1.349]  |

![bias and controls](results/bias_and_controls.png)

- **Random signs** make the estimator collapse to 0 exactly: bias = −⟨O⟩ (−0.71 for ⟨Z_aZ_b⟩ at θ_h = 0.8). The
  sampled bias covers −⟨O⟩ within its CI at every k, and the CI exceeds ±1 from k = 5 on.
- **Dropping all signs** turns the quasi-probability mixture into a positive mixture of channels and multiplies it
  by Γ. The bias grows roughly like Γ: 1.4 → 265 for M at θ_h = 0.8 and 1.9 → 619 at θ_h = 0.4.
- **Dropping only the measurement signs** is the dangerous bug. Its bias (0.003–0.157 for ⟨Z_aZ_b⟩, ≤ 0.055 for M)
  is below the standard error of one 2 000-shot estimate for every k ≥ 2 (SE ≥ 0.2). From k = 3 it is also below the
  SE of all 48 000 shots pooled (0.12 at k = 3), so a sampled run cannot see it. Only the exact term sum exposes it.

### 5.4 The shot budget: where cutting stops

Shots needed for SE 0.02 (= measured per-shot variance / 0.02²) on ⟨Z_aZ_b⟩, n = 24. k_max is the largest k within
10⁶ shots, measured for ⟨Z_aZ_b⟩ and M; "bound" is ⌊ln(10⁶ · 0.02²) / (2 ln γ)⌋, the largest k with
Γ² ≤ 10⁶ · 0.02².

| θ_h | θ_cut   | γ     | k=1    | k=2        | k=3        | k=4        | k=5        | k=6        | k_max ZZ | k_max M | bound |
|-----|---------|-------|--------|------------|------------|------------|------------|------------|----------|---------|-------|
| 0.4 | -1.5708 | 3.000 | 20 181 | 2.01 × 10⁵ | 1.82 × 10⁶ | 1.64 × 10⁷ | 1.48 × 10⁸ | 1.33 × 10⁹ | 2        | 2       | 2     |
| 0.8 | -1.5708 | 3.000 | 21 227 | 2.01 × 10⁵ | 1.82 × 10⁶ | 1.64 × 10⁷ | 1.48 × 10⁸ | 1.33 × 10⁹ | 2        | 3       | 2     |
| 0.8 | -0.7854 | 2.414 | 13 665 | 83 419     | 4.93 × 10⁵ | 2.88 × 10⁶ | 1.68 × 10⁷ | 9.80 × 10⁷ | 3        | 4       | 3     |
| 0.8 | -0.3927 | 1.765 | 7 335  | 23 000     | 74 399     | 2.35 × 10⁵ | 7.34 × 10⁵ | 2.29 × 10⁶ | 5        | 6       | 5     |
| 0.8 | -0.1963 | 1.390 | 4 551  | 8 430      | 17 036     | 33 919     | 66 443     | 1.30 × 10⁵ | 6        | 6       | 9     |

The same for M, plus the un-cut circuit's shots for ⟨Z_aZ_b⟩ at k = 1:

| θ_h | θ_cut   | M k=1  | M k=2      | M k=3      | M k=4      | M k=5      | M k=6      | un-cut ZZ k=1 |
|-----|---------|--------|------------|------------|------------|------------|------------|---------------|
| 0.4 | -1.5708 | 18 344 | 1.66 × 10⁵ | 1.55 × 10⁶ | 1.32 × 10⁷ | 1.14 × 10⁸ | 1.01 × 10⁹ | 109           |
| 0.8 | -1.5708 | 10 421 | 85 506     | 6.33 × 10⁵ | 5.04 × 10⁶ | 4.26 × 10⁷ | 3.33 × 10⁸ | 1 147         |
| 0.8 | -0.7854 | 6 358  | 35 592     | 1.73 × 10⁵ | 9.12 × 10⁵ | 4.96 × 10⁶ | 2.57 × 10⁷ | 1 647         |
| 0.8 | -0.3927 | 2 828  | 9 506      | 26 607     | 77 444     | 2.30 × 10⁵ | 6.52 × 10⁵ | 2 048         |
| 0.8 | -0.1963 | 1 306  | 3 153      | 5 974      | 11 532     | 22 071     | 40 051     | 2 222         |

![shots vs k](results/shots_vs_k.png)

- CZ-strength cuts (γ = 3) exceed 10⁶ shots at **k = 3** (1.82 × 10⁶ for ⟨Z_aZ_b⟩). The un-cut circuit pins the
  same quantity down with 317 (θ_h = 0.4) or 1 364 (θ_h = 0.8) shots. The ⟨Z_aZ_b⟩ shot count at k = 6 is
  1.33 × 10⁹.
- Weaker cuts buy more: k_max = 3 at θ = π/4, 5 at π/8, and ≥ 6 at π/16 (the bound says 9; the sweep stops at 6).
  The measured k_max equals the bound in every case the sweep reaches. For M, whose variance is below Γ², it is one
  cut higher at θ_h = 0.8 and equal at θ_h = 0.4.

### 5.5 Shot allocation: sampling terms vs running every sub-experiment

Per-shot variance (variance of one repetition's estimate × its total shots) of ⟨Z_aZ_b⟩, n = 24, θ_h = 0.8, with the
exact theory in parentheses. "All sub-exp." runs each of the 5^k fragments per side 4 times and combines them with
the exact weights. Its shots for SE 0.02 are from the theory variance, with a floor of one full set of
sub-experiments.

| k | Γ²         | S=1 (theory)            | S=4 (theory)            | S=16 (theory)           | S=64 (theory)           | all sub-exp. (theory) | 95% CI           | shots/rep | shots SE .02 all | M S=1      | M all sub-exp. |
|---|------------|-------------------------|-------------------------|-------------------------|-------------------------|-----------------------|------------------|-----------|------------------|------------|----------------|
| 1 | 9.000      | 8.472 (8.459)           | 7.747 (7.732)           | 15.3 (15.3)             | 49.0 (48.1)             | 3.913 (3.879)         | [1.833, 5.801]   | 20        | 9 698            | 4.171      | 0.100          |
| 2 | 81.0       | 80.4 (80.4)             | 75.6 (76.3)             | 163 (168)               | 549 (562)               | 22.0 (24.2)           | [9.370, 35.2]    | 100       | 60 493           | 34.2       | 2.576          |
| 3 | 729        | 729 (729)               | 559 (560)               | 1 048 (1 047)           | 3 259 (3 282)           | 209 (140)             | [85.1, 363]      | 500       | 3.50 × 10⁵       | 254        | 25.9           |
| 4 | 6 561      | 6 561 (6 561)           | 4 273 (4 258)           | 6 812 (6 788)           | 19 478 (19 842)         | 993 (891)             | [477, 1 582]     | 2500      | 2.23 × 10⁶       | 2 028      | 273            |
| 5 | 59 049     | 59 047 (59 049)         | 33 061 (33 080)         | 45 242 (44 906)         | 1.21 × 10⁵ (1.21 × 10⁵) | 4 227 (5 980)         | [2 470, 5 786]   | 12500     | 1.50 × 10⁷       | 16 864     | 1 043          |
| 6 | 5.31 × 10⁵ | 5.31 × 10⁵ (5.31 × 10⁵) | 2.63 × 10⁵ (2.63 × 10⁵) | 3.03 × 10⁵ (3.04 × 10⁵) | 7.52 × 10⁵ (7.50 × 10⁵) | 45 634 (42 142)       | [22 637, 72 751] | 62500     | 1.05 × 10⁸       | 1.35 × 10⁵ | 10 168         |

![allocation](results/allocation.png)

- More shots per sampled draw help only a little. S = 4 lowers the per-shot variance by 1.05–2.02× (2.02× at
  k = 6), because each draw pairs 4 left with 4 right shots. S ≥ 16 is worse than S = 1 at k ≤ 4, since the
  term-sampling variance takes over. Theory and measurement agree to ≤ 3 % (the theory sits just outside the
  narrow block CI at k = 2 for S = 4 and S = 16).
- Running **every** sub-experiment removes the term-sampling variance and lets the opposite-sign pairs
  (S₊ − S₋)·M cancel deterministically. The per-shot variance is 2.2× (k = 1) to 12.6× (k = 6, theory) below the
  sampled estimator's, i.e. 0.08–0.43 Γ², and 7–42× below it for M (measured). The γ² "bound" is a worst-case
  statement about the single-shot Monte-Carlo estimator, not a floor for a given observable. The price is 2·5^k
  distinct circuits (31 250 at k = 6) and at least 5^k shots per side per estimate. The budget gain is one cut:
  ⟨Z_aZ_b⟩ to k = 3 (3.5 × 10⁵ shots), M to k = 4 (6.8 × 10⁵). Two of the twelve exhaustive bias CIs exclude 0,
  both at k = 5 and from the same shots (⟨Z_aZ_b⟩ +0.30 [0.07, 0.53], M −0.12 [−0.24, −0.02]). The estimator is
  a sum of products of independent unbiased means, and a 10-seed check at n = 8 gave mean z = 0.3. The exhaustive
  theory variance lies inside the measured CI except at k = 5 (5 980 vs [2 470, 5 786]); 24 repetitions estimate a
  variance only to about ±30 %.

### 5.6 QAOA across a small edge separator

p = 1 QAOA on two 3-regular 12-vertex halves plus 1–4 separator edges (n = 24). Each separator edge is an
RZZ(−γ_QAOA) cut with γ = 1 + 2|sin γ_QAOA|. "ratio" is ⟨C⟩/C_max with C_max from enumeration; the last column is
the shots for SE 0.02 on the first separator edge's ⟨Z_aZ_b⟩.

| sep | \|E\| | γ_QAOA | β     | γ/cut | Γ²    | cut fraction | ratio | decomp. err  | bias         | 95% CI                 | var/shot | un-cut var | shots SE .02 | un-cut shots | shots ZZ_sep |
|-----|-------|--------|-------|-------|-------|--------------|-------|--------------|--------------|------------------------|----------|------------|--------------|--------------|--------------|
| 1   | 37    | 0.596  | 0.382 | 2.122 | 4.503 | 0.6806       | 0.787 | 1.67 × 10⁻¹⁵ | -2.77 × 10⁻⁴ | [-0.0030, 0.0028]      | 0.120    | 0.0046     | 300          | 11.6         | 10 981       |
| 2   | 38    | 0.586  | 0.382 | 2.105 | 19.6  | 0.6775       | 0.780 | 9.99 × 10⁻¹⁶ | 0.0072       | [4.79 × 10⁻⁴, 0.0132]  | 0.549    | 0.0046     | 1 371        | 11.4         | 48 809       |
| 3   | 39    | 0.576  | 0.382 | 2.090 | 83.2  | 0.6746       | 0.774 | 1.78 × 10⁻¹⁵ | 0.0131       | [-5.77 × 10⁻⁴, 0.0253] | 2.101    | 0.0046     | 5 252        | 11.5         | 2.08 × 10⁵   |
| 4   | 40    | 0.569  | 0.383 | 2.078 | 347   | 0.6724       | 0.768 | 4.44 × 10⁻¹⁶ | 0.0099       | [-0.0132, 0.0340]      | 7.857    | 0.0045     | 19 642       | 11.2         | 8.68 × 10⁵   |

- The optimal QAOA angle is small (γ_QAOA ≈ 0.57–0.60), so a separator edge costs γ ≈ 2.1 instead of 3. All four
  separator sizes fit the 10⁶-shot budget for the cut fraction (300 → 19 642 shots) and for the separator ⟨ZZ⟩
  (1.1 × 10⁴ → 8.7 × 10⁵). The decomposition error is ≤ 1.8 × 10⁻¹⁵. The cut-fraction bias CI excludes 0 once
  (2 separators, +0.0072 [0.0005, 0.0132]); that point's term sum is exact.
- The un-cut circuit needs 11–12 shots for the same SE on the cut fraction. The measured overhead (26 → 1 751) is
  5–6× Γ² (1.1× Γ² for the separator ⟨Z_aZ_b⟩). The un-cut cut fraction averages 37–40 edges per shot, while each
  cut draw is still scaled by ±Γ.
  ⟨Z_a⟩ is 0 by the Z₂ symmetry of MaxCut QAOA, so every sign control is unbiased on it (a reminder that a control
  needs an observable it can fail on).
- The QAOA itself reaches ratio 0.77–0.79, while the exact MaxCut (32–35) takes 1.6–1.9 s of numpy enumeration at
  24 qubits. Cutting changes where the circuit runs, not how good the algorithm is.

### 5.7 Cutting the wire instead of the gate (k = 1)

Qubit b is measured in the I/X/Y/Z basis in the right fragment and re-prepared in the left one (8 terms, γ = 4). The
left fragment grows to 13 qubits, with 6 preparation and 4 measurement sub-experiments.

| θ_h | obs    | exact  | gate var | theory | wire var | theory | wire/gate | wire bias   | 95% CI          | decomp. err  |
|-----|--------|--------|----------|--------|----------|--------|-----------|-------------|-----------------|--------------|
| 0.4 | Z11    | 0.9770 | 8.076    | 8.045  | 15.1     | 15.0   | 1.864     | -0.002      | [-0.030, 0.024] | 5.33 × 10⁻¹⁵ |
| 0.4 | Z12    | 0.9770 | 8.041    | 8.045  | 15.1     | 15.0   | 1.877     | -0.025      | [-0.065, 0.016] | 1.85 × 10⁻¹⁴ |
| 0.4 | Z11Z12 | 0.9770 | 8.034    | 8.045  | 15.1     | 15.0   | 1.878     | -0.021      | [-0.060, 0.015] | 2.22 × 10⁻¹⁵ |
| 0.4 | M      | 0.9663 | 7.344    | 7.332  | 12.7     | 12.7   | 1.732     | 8.08 × 10⁻⁴ | [-0.018, 0.020] | 1.32 × 10⁻¹² |
| 0.8 | Z11    | 0.7352 | 8.487    | 8.459  | 15.5     | 15.5   | 1.824     | -0.013      | [-0.042, 0.017] | 1.03 × 10⁻¹⁴ |
| 0.8 | Z12    | 0.7352 | 8.433    | 8.459  | 15.4     | 15.5   | 1.831     | 0.016       | [-0.017, 0.051] | 2.22 × 10⁻¹⁵ |
| 0.8 | Z11Z12 | 0.7352 | 8.460    | 8.459  | 15.5     | 15.5   | 1.827     | -0.002      | [-0.042, 0.039] | 4.88 × 10⁻¹⁵ |
| 0.8 | M      | 0.7144 | 4.149    | 4.169  | 7.387    | 7.379  | 1.781     | -0.016      | [-0.036, 0.004] | 4.54 × 10⁻¹³ |

- The wire cut is exact (≤ 1.3 × 10⁻¹²) and unbiased, and its per-shot variance is 16 − ⟨O⟩² for Z strings, as
  predicted. It costs 1.82–1.88× the gate cut on the same separator (theory (16 − ⟨O⟩²)/(9 − ⟨O⟩²)) and 1.73–1.78×
  on M. At k > 1 the comparison only gets worse for the wire. Qubit b interacts with both sides in every Floquet
  step, so each further step needs two more wire cuts (16× in γ) where a gate cut needs one (3×).

### 5.8 The Aer device route reproduces the tree sampler

Same 48 000 drawn terms at n = 24, θ_h = 0.8. Every drawn sub-experiment runs as its own seeded qcore Aer job: 5, 25,
125 and 625 circuits per side at k = 1–4, of 13–16 qubits including the deferred-measurement ancillas. z(diff) is the
difference of the two mean errors in units of its standard error.

| k | obs    | exact  | bias tree | bias Aer | z(diff) | var tree | var Aer | ratio |
|---|--------|--------|-----------|----------|---------|----------|---------|-------|
| 1 | Z11    | 0.7352 | -0.029    | 0.002    | 1.47    | 8.502    | 8.453   | 0.994 |
| 1 | Z11Z12 | 0.7352 | -0.004    | 0.004    | 0.43    | 8.466    | 8.453   | 0.998 |
| 1 | M      | 0.7144 | -0.010    | -0.009   | 0.02    | 4.180    | 4.173   | 0.998 |
| 2 | Z11    | 0.6478 | -0.028    | -0.029   | -0.01   | 80.6     | 80.6    | 1.000 |
| 2 | Z11Z12 | 0.7425 | -0.007    | 0.002    | 0.16    | 80.5     | 80.5    | 1.000 |
| 2 | M      | 0.6406 | 0.015     | -0.011   | -0.86   | 34.1     | 34.1    | 0.999 |
| 3 | Z11    | 0.5490 | 0.087     | -0.124   | -1.34   | 729      | 729     | 1.000 |
| 3 | Z11Z12 | 0.6803 | -0.090    | 0.229    | 1.59    | 729      | 728     | 0.999 |
| 3 | M      | 0.5618 | 0.102     | 0.064    | -0.43   | 253      | 253     | 0.999 |
| 4 | Z11    | 0.4848 | 0.129     | 0.167    | 0.08    | 6 562    | 6 561   | 1.000 |
| 4 | Z11Z12 | 0.6748 | 0.530     | 0.004    | -1.01   | 6 560    | 6 560   | 1.000 |
| 4 | M      | 0.5123 | 0.613     | 0.332    | -0.94   | 2 045    | 2 038   | 0.997 |

- |z| ≤ 1.59 and variance ratios 0.994–1.000: the cached exact-distribution sampler used in §5.2–5.7 is
  statistically the same device as running every fragment on Aer. The Aer route took 0.18 / 0.31 / 3.3 / 9.6 s at
  k = 1–4, against 0.04–0.41 s for the tree sampler, and at k = 6 it would need 31 250 circuits.

### 5.9 Wall-clock and the classical referees at the same cut

Chain n = 24. The statevector is Aer's for the full 24-qubit circuit. The exact term
sum is the tree over 2·5^k fragments plus the contraction. "Sampler" is the tree with 48 000 draws of shots. The MPS
error is the maximum over the five observables. θ_h = 0.8:

| k | statevector (s) | un-cut shots (s) | exact term sum (s) | sampler (s) | contraction (s) | MPS χ=2^k (s) | MPS err      | max bond | χ=2^(k−1) | MPS err     |
|---|-----------------|------------------|--------------------|-------------|-----------------|---------------|--------------|----------|-----------|-------------|
| 1 | 2.372           | 1.604            | 0.003              | 0.025       | 2.52 × 10⁻⁴     | 0.096         | 4.51 × 10⁻¹³ | 2        | 1         | 0.223       |
| 2 | 2.869           | 2.873            | 0.014              | 0.074       | 0.0033          | 0.184         | 3.11 × 10⁻¹⁵ | 4        | 2         | 0.087       |
| 3 | 4.232           | 3.226            | 0.094              | 0.230       | 4.12 × 10⁻⁴     | 0.154         | 3.89 × 10⁻¹⁵ | 8        | 4         | 0.010       |
| 4 | 4.063           | 3.499            | 0.525              | 0.633       | 7.45 × 10⁻⁴     | 0.124         | 1.22 × 10⁻¹⁴ | 16       | 8         | 4.02 × 10⁻⁴ |
| 5 | 6.328           | 6.825            | 3.344              | 3.929       | 0.0030          | 0.478         | 9.33 × 10⁻¹⁵ | 32       | 16        | 4.19 × 10⁻⁵ |
| 6 | 7.722           | 5.343            | 13.8               | 16.9        | 0.0147          | 0.376         | 3.72 × 10⁻¹¹ | 53       | 32        | 8.02 × 10⁻⁷ |

θ_h = 0.4:

| k | statevector (s) | un-cut shots (s) | exact term sum (s) | sampler (s) | contraction (s) | MPS χ=2^k (s) | MPS err      | max bond | χ=2^(k−1) | MPS err      |
|---|-----------------|------------------|--------------------|-------------|-----------------|---------------|--------------|----------|-----------|--------------|
| 1 | 1.492           | 0.889            | 0.002              | 0.021       | 1.88 × 10⁻⁴     | 0.081         | 1.32 × 10⁻¹² | 2        | 1         | 0.022        |
| 2 | 1.738           | 1.531            | 0.016              | 0.043       | 5.34 × 10⁻⁴     | 0.083         | 2.94 × 10⁻¹³ | 4        | 2         | 9.58 × 10⁻⁴  |
| 3 | 2.353           | 2.539            | 0.069              | 0.161       | 3.58 × 10⁻⁴     | 0.084         | 9.43 × 10⁻¹³ | 8        | 4         | 1.13 × 10⁻⁵  |
| 4 | 5.210           | 3.178            | 0.365              | 0.466       | 8.52 × 10⁻⁴     | 0.184         | 2.20 × 10⁻¹² | 11       | 8         | 1.10 × 10⁻⁹  |
| 5 | 4.777           | 2.958            | 2.005              | 2.115       | 0.0023          | 0.178         | 4.41 × 10⁻¹¹ | 12       | 16        | 4.41 × 10⁻¹¹ |
| 6 | 4.087           | 9.516            | 12.6               | 17.9        | 0.0186          | 0.459         | 8.14 × 10⁻¹¹ | 15       | 32        | 8.14 × 10⁻¹¹ |

![wall-clock](results/wallclock.png)

- The un-cut 24-qubit statevector takes 1.5–8.1 s on this loaded laptop, and 48 000 un-cut shots take 0.9–9.5 s.
  The exact term sum is cheaper up to k = 5 (2.0–3.3 s) and dearer at k = 6 (12.6–13.8 s). As a classical
  simulator, cutting is a 2·5^k fragment enumeration.
- An MPS with χ = 2^k is exact (error ≤ 8 × 10⁻¹¹) in ≤ 0.48 s at every k. Every chain bond is crossed by one RZZ per
  Floquet step, and RZZ has operator Schmidt rank 2. The bond dimension actually used is 53 (θ_h = 0.8) and 15
  (θ_h = 0.4) at k = 6, and halving χ costs 0.22 → 8 × 10⁻⁷ in error. The structure that makes cutting affordable,
  few gates across a bipartition, is the structure that bounds the entanglement across it by k bits.

### 5.10 Checklist (`docs/04` §5) before the discussion

| #  | item                              | status in this experiment                                                                                                                                                                                                       |
|----|-----------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1  | strongest baseline + exact        | exact Aer statevector of the whole circuit at every point; exact χ = 2^k MPS; the un-cut circuit at equal shots; the exact term sum separates decomposition from sampling error                                                 |
| 2  | proxy vs real objective           | the proxy here is the cost model: γ^{2k} is audited against the measured variance per observable and per allocation rule (exact for Z strings, 0.25–0.85 Γ² for M, 0.08–0.43 Γ² for enumeration, 1.2–176 Γ² relative to un-cut) |
| 3  | feasibility / raw vs repaired     | not applicable (no repair step); the raw estimator and three sign-removed variants are reported separately                                                                                                                      |
| 4  | inherited classical input         | the QAOA angles come from the analytic p = 1 formula and the MaxCut optimum from enumeration, both reported; the cut location is chosen by hand (middle edge, planted separator)                                                |
| 5  | unreduced input                   | the cut is the qubit-budget reduction; the unreduced circuit is run at every point (statevector and equal shots)                                                                                                                |
| 6  | simulability stated               | everything is ≤ 24 qubits with 8–13-qubit fragments; the χ = 2^k MPS is exact; nothing here is classically hard                                                                                                                 |
| 7  | seeds, CIs, structure control     | 24 repetition blocks per point, bootstrap CIs on variance and bias, z-score summary; sign-removal and random-sign controls remove the QPD structure; one global seed (streams per point)                                        |
| 8  | equal budget vs random            | un-cut control at equal total shots; random-sign control at equal draws; allocation rules compared at equal total shots                                                                                                         |
| 9  | legality behind structural claims | not applicable (no novelty or diversity claim)                                                                                                                                                                                  |
| 10 | classical time and size limit     | statevector 1.5–8.1 s at 24 qubits; exact term sum 0.002–13.8 s (2·5^k fragments); MPS ≤ 0.48 s; MaxCut enumeration 1.6–1.9 s at 2²⁴                                                                                            |

## 6. Discussion & limitations

**What holds.** The quasi-probability machinery is exact, and the sampled estimator behaves as the textbook says.
The decomposition error is float rounding. The bias is consistent with 0 at all 282 point-observables. For a
single Z string at one shot per draw, the per-shot variance is Γ² − ⟨O⟩², so γ^{2k} is not a pessimistic bound
but the cost itself. The exponent per cut is 2 ln γ, from γ = 3 (CZ) down to 1.39 (θ = π/16). Three things move the
measured cost away from Γ²:

- the observable: averaged quantities such as M cost 0.25–0.85 Γ²;
- the comparison: relative to the un-cut circuit, a nearly deterministic observable costs up to 176 Γ², because the
  un-cut variance 1 − ⟨O⟩² is small while the cut draws stay ±Γ;
- the allocation: running every sub-experiment costs 0.08–0.43 Γ², at the price of 2·5^k circuits.

**Where cutting stops.** At SE 0.02 and 10⁶ shots: 2 CZ-strength cuts (3 with full enumeration), 3 at θ = π/4, 5
at π/8, and 4 QAOA separator edges, because the optimal p = 1 angle makes each edge cost γ ≈ 2.1. These match the
literature's "a handful of cuts" and the bound ⌊ln(budget · ε²)/(2 ln γ)⌋. Classical communication would lower the
base (O(4^n) instead of O(9^n) for n CNOTs, Piveteau & Sutter); we did not implement LOCC or joint decompositions.

**The 2026 reality at this size.** Every circuit here has 24 qubits. The un-cut statevector takes seconds and an
exact MPS takes a fraction of a second. The structure that keeps cutting affordable (k ≤ 3–5 gates across the
bipartition) also caps the Schmidt rank across it at 2^k. A χ = 2^k MPS is therefore exact on the chain, and in
general the cut bipartition carries at most k bits of entanglement. The case where cutting could matter is the one
this laptop cannot test: fragments that are themselves classically hard (two 100+-qubit halves) joined by a few
gates. There the γ^{2k} shot cost measured here is the price, and the MPS argument applies only across the cut, not
inside the fragments. Our 8–13-qubit fragments are trivially simulable, so nothing here is evidence for or against
that regime.

**Testing lesson.** Dropping only the measurement-outcome signs, a one-line bug, biases ⟨Z_aZ_b⟩ by up to 0.16. A
sampled run cannot see it, because the bias is below its own SE for k ≥ 2. A cutting implementation should be tested
against an exact term sum (or a Choi-matrix check, which catches it at > 0.1), not against sampled estimates. Also,
experiment 38's step ordering (RZZ layer first) would have made one cut gate per circuit idle while it still cost γ.
Pruning gates outside the light cone of the observable is the cheapest overhead reduction there is.

**Limitations.**

- Noiseless fragments. On hardware the fragments' own errors are also amplified by Γ, and error mitigation would
  multiply the shot cost further.
- One circuit family per section, one QAOA graph seed, Z-basis observables only.
- Enumeration uses uniform shots per sub-experiment, not shots ∝ weight. Circuit-switching time on a device is not
  modelled, though it is what makes 31 250 distinct circuits expensive in practice.
- The bulk sampler draws Born samples from cached exact fragment distributions. It is checked against per-fragment
  Aer runs only for k ≤ 4.
- No LOCC, no joint multi-gate or parallel wire decompositions (Harada et al.), and no randomised-measurement wire
  cuts (Lowe et al.).

## 7. Reproduce

```
cd experiments/54-circuit-cutting-overhead
uv sync
uv run pytest -q                 # 24 tests, 15–35 s: Choi / Pauli-basis exactness of the RZZ, CZ and wire QPDs (and
                                 # that removing either sign breaks it), signed-dephasing op, exact term sum =
                                 # statevector (chain k = 1–3, a CZ/RZZ mixed circuit, QAOA two-block graph, wire cut),
                                 # unbiased sampler with Var = Γ² − ⟨O⟩², branch tree = deferred-measurement circuits
                                 # for every sub-experiment, Aer route = tree, S-shot and exhaustive variance
                                 # formulas, analytic p = 1 QAOA = statevector, --quick smoke run
uv run python run.py --quick     # n = 8/12, k ≤ 3, 20 × 500 draws: ≈ 15 s
uv run python run.py             # full run (README numbers)
uv run python run.py --replot    # redraw the figures from results/results.json
```

Options: `--backend {aer,numpy,…}` (referee and stand-in device), `--seed N`, `--out DIR`.

Outputs: `results/results.json` (config, every point's records, headline), `results/run.log`,
`results/variance_vs_k.png`, `results/shots_vs_k.png`, `results/bias_and_controls.png`, `results/allocation.png`,
`results/wallclock.png`.

## References

- T. Peng, A. W. Harrow, M. Ozols, X. Wu, "Simulating large quantum circuits on a small quantum computer", Phys. Rev. Lett. 125, 150504 (2020), arXiv:1904.00102.
- K. Mitarai, K. Fujii, "Constructing a virtual two-qubit gate by sampling single-qubit operations", New J. Phys. 23, 023021 (2021), arXiv:1909.07534.
- K. Mitarai, K. Fujii, "Overhead for simulating a non-local channel with local channels by quasiprobability sampling", Quantum 5, 388 (2021), arXiv:2006.11174.
- C. Piveteau, D. Sutter, "Circuit knitting with classical communication", IEEE Trans. Inf. Theory (2024), arXiv:2205.00016.
- L. Brenner, C. Piveteau, D. Sutter, "Optimal wire cutting with classical communication", IEEE Trans. Inf. Theory 71, 7742 (2025), arXiv:2302.03366.
- H. Harada, K. Wada, N. Yamamoto, "Doubly optimal parallel wire cutting without ancilla qubits", PRX Quantum 5, 040308 (2024), arXiv:2303.07340.
- A. Lowe, M. Medvidović, A. Hayes, L. J. O'Riordan, T. R. Bromley, J. M. Arrazola, N. Killoran, "Fast quantum circuit cutting with randomized measurements", Quantum 7, 934 (2023), arXiv:2207.14734.
- A. Carrera Vazquez, C. Tornow, D. Ristè, S. Woerner, M. Takita, D. J. Egger, "Combining quantum processors with real-time classical communication", Nature 636, 75 (2024).
- `qiskit-addon-cutting` (Qiskit addon, formerly the Circuit Knitting Toolbox), IBM Quantum, 2023–2025 — cited as the reference implementation of the same idea; not used here.
- Y. Kim et al., "Evidence for the utility of quantum computing before fault tolerance", Nature 618, 500 (2023).
- Z. Wang, S. Hadfield, Z. Jiang, E. G. Rieffel, "Quantum approximate optimization algorithm for MaxCut: a fermionic view", Phys. Rev. A 97, 022304 (2018).
- Y. Zhou, E. M. Stoudenmire, X. Waintal, "What limits the simulation of quantum computers?", Phys. Rev. X 10, 041038 (2020).
- J. Gray, "quimb: a python library for quantum information and many-body calculations", J. Open Source Softw. 3, 819 (2018).
- M. A. Nielsen, I. L. Chuang, *Quantum Computation and Quantum Information* (Cambridge, 2000), §4.4 (deferred measurement).
