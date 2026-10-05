# How much of warm-started QAOA survives noise? Depolarising + readout noise, zero-noise extrapolation and readout inversion at 6–10 qubits

**Abstract.** We ask how much of warm-started QAOA's simulated P(optimal) / P(feasible) survives noise. Standard and warm-started QAOA (WS-QAOA, Egger et al.) at depth p = 1, 2 are optimised noiselessly on 9 random 3-regular MaxCut graphs (n = 6, 8, 10; Goemans–Williamson warm start, ε = 0.1) and 3 one-hot 3×3 assignment QUBOs (9 qubits; greedy warm start), then evaluated exactly with qcore's density-matrix backend under depolarising noise p1 = 10⁻³…10⁻¹ (p2 = 10·p1) and 0 / 2 % readout error, with zero-noise extrapolation (ZNE) by unitary folding and readout-error inversion. Noiselessly, WS-QAOA's P(opt) is 1.5–2.5× that of its own warm-start product state (0.762 vs 0.350 at n = 10, p = 1). That advantage is gone at p1 ≈ 0.006 (p = 1) and ≈ 0.004 (p = 2), and the excess over uniform sampling has halved at about the same point. For every size, depth and problem this happens once the circuit has absorbed about one expected depolarising event, Λ = p1·(N₁q + 10·N₂q) ≈ 0.65–1.4. The product state, with only n one-qubit gates, barely degrades. Readout inversion plus Richardson ZNE raises the tolerable p1 by 1.6–2.2× and recovers 82–94 % of the lost expectation ratio at p1 = 3·10⁻³ (n = 10), but only 2–14 % at 3·10⁻². It estimates expectation values; it does not make the device return more optimal samples. Re-optimising the angles under noise changes nothing (ΔP(opt) ≤ 7·10⁻⁴). The classical warm start is the reference that matters: GW is optimal on 9/9 MaxCut instances (P(opt) = 1 with no circuit). On the assignment problem, where greedy is sub-optimal on 3/3, WS-QAOA inherits the wrong answer: its P(opt) is 0.1× uniform noiselessly and never exceeds 1.2× uniform at any noise level.

## 1. Background & gap

Warm-started QAOA (WS-QAOA; Egger, Mareček, Woerner, Quantum 5, 479 (2021), arXiv:2009.10095) starts from the product state ⊗ᵢ RY(θᵢ)|0⟩ of a classical solution (θᵢ = 2 arcsin √cᵢ) and uses a mixer whose ground state is that product state. In this repo, every warm-started arm (experiments 01, 03, 26, 29) was simulated **noiselessly**, and every time the result was the same: the circuit returns the warm start, plus a few per cent. `docs/04-cross-experiment-findings.md` §6 lists as the first open item: *measure how much of the simulated P(feasible) / P(optimal) survives noise.*

What is known. Under local noise, QAOA's expectation decays roughly like the product of per-gate fidelities, i.e. exponentially in (number of gates × error rate) (Marshall et al., arXiv:2002.11682; Xue et al., arXiv:1909.02196); gradients vanish at the same rate (noise-induced barren plateaus, Wang et al., Nat. Commun. 12, 6961 (2021)). Zero-noise extrapolation (ZNE; Temme, Bravyi, Gambetta, PRL 119, 180509 (2017); Li & Benjamin, PRX 7, 021050 (2017); demonstrated on hardware with stretched pulses by Kandala et al., Nature 567, 491 (2019)), in its digital form by unitary folding (Giurgica-Tiron et al., arXiv:2005.10921), together with readout-error inversion through a calibrated tensor-product confusion matrix (Bravyi et al., PRA 103, 042605 (2021)), is the standard mitigation stack for expectation values on today's hardware.

The gap this experiment fills is narrow and specific to warm starts. A warm-started circuit has a free, much cheaper competitor: **the warm start's own product state** (n single-qubit rotations, no entangling gate), which already carries almost all of the noiseless quality. The question is not whether noise hurts QAOA (it does), but *at what gate error the QAOA layers stop adding anything over the product state they start from, and over uniform sampling*, and whether mitigation moves that point. We answer it in exact density-matrix simulation for 12 instances, 2 QAOA variants, 2 depths, 6 gate-error rates and 2 readout-error rates.

## 2. Problem formulation

**MaxCut** (unweighted, random 3-regular graphs, n ∈ {6, 8, 10}). qcore `Hamiltonian.maxcut`: H = Σ_(i,j)∈E ½ ZᵢZⱼ − |E|/2, cut C(x) = −⟨x|H|x⟩, MaxCut = −E_min.

**Assignment** (3 items × 3 slots, 9 qubits, integer costs c_is ∈ {1, …, 9}). Variable x_is = 1 if item i takes slot s (index 3i + s):

E(x) = Σ_is c_is x_is + λ Σ_i (1 − Σ_s x_is)² + λ Σ_s (1 − Σ_i x_is)²,  λ = max c.

The row term is qcore's `QUBO.one_hot_assignment(cost, λ)`; the column term is added with `QUBO.add_penalty`, because the row term alone does not force a permutation (each item would take its cheapest slot independently). **Feasible** = the bitstring is a permutation matrix (6 of 512). The exact QUBO minimiser was checked by brute force over all 512 bitstrings on every instance (§5.1).

**Quality metrics.** For a distribution p over bitstrings: expectation ratio r = (E_max − Σₓ p(x)E(x)) / (E_max − E_min) (for MaxCut E_max = 0, so r = ⟨C⟩/MaxCut); P(opt) = Σ_{x: E(x) = E_min} p(x); P(feas) = Σ_{x feasible} p(x); purity Tr ρ² of the final state (before readout).

**Noise model.** qcore `NoiseModel.depolarizing_model(p1, p2, readout)`: after every 1-qubit gate the channel ρ → (1 − p1)ρ + p1 Tr_q(ρ) ⊗ I/2, after every 2-qubit gate the 2-qubit version with p2 (ρ → (1 − p2)ρ + p2 Tr_{ab}(ρ) ⊗ I/4). **We set p2 = 10·p1** throughout, with p1 ∈ {0, 10⁻³, 3·10⁻³, 10⁻², 3·10⁻², 10⁻¹}; the top point p1 = 0.1 means p2 = 1, i.e. every 2-qubit gate fully depolarises its pair (a sanity endpoint: the output is then exactly uniform). Readout: symmetric bit flip with probability q ∈ {0, 0.02} per measured qubit, applied analytically to the exact outcome distribution as (M ⊗ … ⊗ M) p with M = [[1 − q, q], [q, 1 − q]] (this is what qcore's density backend does by sampling in `run()`; the test suite checks the two agree).

## 3. Method

**Circuits** (copied from `experiments/01-qaoa-maxcut-scaling/src/qaoa_maxcut/qaoa.py`). Standard QAOA: H^⊗n, then p layers of the cost unitary (RZZ per ZZ term, RZ per Z term) and the mixer RX(2β). WS-QAOA: RY(θᵢ) initial state and mixer RY(θᵢ) RZ(2β) RY(−θᵢ) per qubit. For the assignment QUBO the cost layer uses H / max|coef| (a rescaling of γ only) so that the linear-ramp initial angles are on a sensible scale.

**Warm starts.** MaxCut: the Goemans–Williamson rounded cut (SDP via cvxpy/SCS, 50 hyperplane roundings) with ε = 0.1, cᵢ = 0.9 if xᵢ = 1 else 0.1 — as in exp01; the convex-QP warm start is degenerate for unweighted MaxCut (c = ½·1 by the global bit-flip symmetry, docs/04 §2 item 1) and is not used. Assignment: the greedy assignment (items in order, each takes its cheapest free slot), cᵢ = 0.9 / 0.1 on its one-hot vector (the exp26 pattern).

**Protocol: optimise noiselessly, evaluate under noise.** Angles are optimised once per instance and arm on the noiseless statevector (qcore `aer`, COBYLA, ≤ 100 function evaluations, rhobeg 0.3, from the linear-ramp init of exp01). The fixed circuit is then evaluated under every noise level with qcore's `density` backend (exact mixed-state evolution; no sampling except where stated). This is the "transfer noiseless angles to the device" protocol; a separate check (§5.7) re-optimises the angles under noise.

**References evaluated under the same noise.**
- *Warm-start product state* — the WS-QAOA initial state with no QAOA layer: n RY gates, each followed by the 1-qubit channel, plus readout. This is "the warm start alone" as a quantum state.
- *Uniform sampling* — P(opt) = #optimal / 2ⁿ exactly, and an equal-shot control of 2 000 uniformly random bitstrings drawn with a per-instance seed (docs/04 §5 item 8). Uniform sampling is classical and unaffected by gate noise; a symmetric readout flip leaves it uniform.
- *The classical warm start itself* — a deterministic bitstring. If GW (greedy) is optimal, it has P(opt) = 1 with no quantum resource at all.
- *Exact optimum* from the full diagonal (2¹⁰ entries), greedy 1-flip local search (MaxCut), enumeration of all 3! assignments.

**Mitigation.**
1. *ZNE by global unitary folding.* C → C (C†C)^k, scale factors λ ∈ {1, 3, 5} (k = 0, 1, 2). C† is built on the qcore IR by reversing the gate list and inverting each gate (rotations: negate the angle; s ↔ sdg, t ↔ tdg; self-inverse gates unchanged; u3(θ, φ, λ) → u3(−θ, −λ, −φ)); `tests/test_mitigation.py` checks C†C = I for every IR gate type and that folded circuits have the same ideal unitary and exactly λ× the gates. The noiseless value is extrapolated from E(1), E(3), E(5) with (a) a least-squares line, weights (13/12, 4/12, −5/12), and (b) Richardson (quadratic through the three points), weights (15/8, −5/4, 3/8). We extrapolate the expectation ratio and — since P(opt) and P(feas) are expectations of projectors — those too (clipped to [0, 1]). Shot noise: with S shots per scale factor the standard error is √(Σ wᵢ² Varᵢ / S); Σ wᵢ² = 5.22 for Richardson (2.3× the single-circuit standard error) and 1.46 for the line; we report it at S = 2 000.
2. *Readout-error inversion.* p ← (M⁻¹)^⊗n p. On exact distributions this is exact (it is applied before ZNE); on a 2 000-shot empirical distribution we clip negative quasi-probabilities to 0 and renormalise (reported as "RI, 2 000 shots").
"Mitigated P(opt)" below = readout inversion followed by Richardson ZNE, on exact expectations. It is an *estimate of the noiseless circuit's* P(opt); it does not produce more optimal samples (§6).

**Crossing points.** For each instance, arm and depth: (a) the smallest p1 at which the arm's P(opt) falls to the product state's P(opt) under the same noise; (b) the smallest p1 at which it falls to the uniform value; (b′) since every circuit only reaches the uniform value at complete depolarisation (p2 = 1), also the p1 at which its excess over uniform, P(opt) − P_U, has halved. Crossings are interpolated linearly in log₁₀ p1 between grid points (linearly in p1 on the [0, 10⁻³] segment). We also report the expected number of depolarising events at the crossing, p1·(N₁q + 10·N₂q): if the crossing is set by the circuit's total error budget, this is roughly constant across sizes and depths.

**Noise-aware re-optimisation check.** n = 8, p = 1, both arms, 3 instances, p1 = 10⁻² (p2 = 0.1), readout 0: COBYLA (≤ 100 evaluations) on the *noisy* density-matrix expectation, started from the noiseless optimum and from the linear ramp.

**Simulator.** qcore's `density` backend (`DensityMatrixBackend`) applies each gate and each of the 16 Kraus operators of a 2-qubit depolarising channel by a generic tensordot (≈ 0.25 s per noisy 2-qubit gate at 10 qubits in a development timing on this laptop). The sweep needs ≈ 10⁵ noisy gate applications, so `src/noisy_wsqaoa/density_fast.py` subclasses it (qcore unchanged) and computes the same quantities faster: diagonal gates as an elementwise phase, 1-qubit gates as a 2×2 slice combination, and qcore's depolarising Kraus set (detected by comparing operators) as ρ → (1 − p)ρ + p Tr_S ρ ⊗ I/2^k, which is algebraically identical to the Pauli Kraus sum. Any other gate or channel falls back to qcore's own kernels. Tests compare it to the stock backend on random circuits with and without noise (≤ 10⁻¹² in every density-matrix entry) and run.py re-checks one folded circuit per run against the stock backend (§5.9). `--density-impl qcore` runs the whole sweep on the stock backend.

## 4. Experimental setup

| item | value |
|---|---|
| MaxCut instances | random 3-regular graphs (networkx, graph seed 1000·seed + 10n + k as in exp01), n ∈ {6, 8, 10}, 3 per n. Isomorphism classes: **1** at n = 6 (all three are the triangular prism; there are only two cubic graphs on 6 vertices), 2 at n = 8, 3 at n = 10 |
| assignment instances | 3 cost matrices 3×3, integer costs 1–9 (rng seeded by (seed, crc32(name))), λ = max cost ∈ {7, 8, 8}, 9 qubits |
| arms | QAOA from \|+⟩ and WS-QAOA, p ∈ {1, 2}; warm-start product state (no QAOA layer); uniform sampling |
| gate counts (N₁q / N₂q) | MaxCut n = 10: product 10 / 0, QAOA p=1 20 / 15, p=2 30 / 30, WS-QAOA p=1 40 / 15, p=2 70 / 30; assignment: product 9 / 0, QAOA 27 / 18 and 45 / 36, WS-QAOA 45 / 18 and 81 / 36 (RZZ counted as one 2-qubit gate, all-to-all connectivity, no routing) |
| angle optimisation | noiseless, qcore `aer` statevector, COBYLA ≤ 100 evaluations from the linear ramp (13 of the 24 p = 2 instance–arm runs stopped at the 100-evaluation cap; no p = 1 run did) |
| noise sweep | p1 ∈ {0, 10⁻³, 3·10⁻³, 10⁻², 3·10⁻², 10⁻¹}, p2 = 10·p1, readout q ∈ {0, 0.02} |
| evaluation | qcore `density` backend (exact-equivalent fast subclass, §3), exact outcome distributions; 2 000 shots per (instance, arm, p, noise) for the finite-shot estimates, seeded per instance / arm / p / noise level |
| mitigation | ZNE: global folding, scale factors 1, 3, 5, linear and Richardson extrapolation; readout inversion with the known tensor-product confusion matrix |
| equal-budget control | 2 000 uniform bitstrings per instance, seeded per instance (crc32 of the instance name) |
| statistics | bootstrap 95 % CI over the 3 instances per group (`qcore.stats.bootstrap_ci`, 2 000 resamples) — with 3 instances (and 1–3 isomorphism classes) these intervals only describe instance spread |
| seed | `--seed 0`; all RNGs derived from it |
| hardware | Apple Silicon laptop, macOS 27 arm64, Python 3.13.5; the full run shared the machine with three other experiments (load average 60–125) |
| wall-clock | full run **498 s**; `--quick` ≈ 12 s; `pytest` (16 tests incl. a `--quick` run) 16–18 s |

## 5. Results

All numbers are means over the 3 instances per group (bootstrap 95 % CI in brackets where shown), copied from `results/results.json` (`metrics.groups.<group>.curves`, `.crossings`, `.uniform`, `.classical`; `metrics.reopt`; `metrics.density_crosscheck`). "Product state" = the warm start's product state under the same noise; P_U = uniform-sampling P(opt).

### 5.1 Instances, exact optima and classical references

| group | exact optimum | classical warm start | its quality | #optimal bitstrings | P_U (exact) | P̂_U, 2 000 uniform draws | best-of-2 000 uniform, E[ratio] | P(≥ 1 optimum in 2 000 uniform draws) |
|---|---|---|---|---|---|---|---|---|
| MaxCut n = 6 | 7, 7, 7 | GW rounding | optimal on 3/3 | 6, 6, 6 | 0.0938 | 0.0928 [0.0905, 0.0955] | 1.000 | 1.000 |
| MaxCut n = 8 | 10, 10, 10 | GW rounding | optimal on 3/3 | 6, 8, 6 | 0.0260 | 0.0290 [0.0250, 0.0320] | 1.000 | 1.000 |
| MaxCut n = 10 | 13, 13, 13 | GW rounding | optimal on 3/3 | 2, 4, 2 | 0.0026 | 0.0027 [0.0000, 0.0040] | 0.999 | 0.987 |
| Assignment 3×3 | cost 9, 10, 7 | greedy | sub-optimal on 3/3: cost 10, 13, 9 (opt/greedy 0.816 [0.769, 0.900]) | 2, 1, 1 | 0.0026 (P(feas) 0.0117) | 0.0035 [0.0015, 0.0060] (P(feas) 0.013) | 1.000 | 0.987 |

Greedy 1-flip local search is also optimal on 9/9 MaxCut instances. GW takes 3–5 ms per instance (0.62 s for the first call, which includes cvxpy start-up) and the exact optimum from the diagonal ≤ 0.5 ms. The assignment optimum is an enumeration of 3! = 6 permutations. **QUBO audit (checklist item 2–3):** on all 3 assignment instances the brute-force minimiser of the penalised QUBO over all 512 bitstrings is a feasible, cost-optimal permutation; the lowest infeasible energy lies 8, 8 and 12 above the optimum.

### 5.2 Noiseless starting point (p1 = 0, readout 0)

| problem | arm | ratio | P(opt) | P(opt) / P_U | P(opt) / product | P(feas) |
|---|---|---|---|---|---|---|
| MaxCut n = 6 | product state | 0.871 | 0.545 | 5.8 | 1.00 | — |
| MaxCut n = 6 | QAOA p=1 | 0.848 | 0.401 | 4.3 | 0.74 | — |
| MaxCut n = 6 | QAOA p=2 | 0.943 | 0.721 | 7.7 | 1.32 | — |
| MaxCut n = 6 | WS-QAOA p=1 | 0.965 | 0.819 | 8.7 | 1.50 | — |
| MaxCut n = 6 | WS-QAOA p=2 | 0.982 | 0.900 | 9.6 | 1.65 | — |
| MaxCut n = 8 | product state | 0.856 | 0.441 | 17.3 | 1.00 | — |
| MaxCut n = 8 | QAOA p=1 | 0.820 [0.815, 0.831] | 0.262 [0.232, 0.322] | 10.0 | 0.59 | — |
| MaxCut n = 8 | QAOA p=2 | 0.907 [0.899, 0.925] | 0.427 [0.380, 0.522] | 16.4 | 0.97 | — |
| MaxCut n = 8 | WS-QAOA p=1 | 0.969 [0.969, 0.970] | 0.803 [0.802, 0.804] | 31.4 | 1.82 | — |
| MaxCut n = 8 | WS-QAOA p=2 | 0.985 [0.985, 0.986] | 0.867 [0.866, 0.868] | 33.9 | 1.96 | — |
| MaxCut n = 10 | product state | 0.848 [0.848, 0.848] | 0.350 [0.349, 0.353] | 149.1 | 1.00 | — |
| MaxCut n = 10 | QAOA p=1 | 0.772 [0.765, 0.775] | 0.051 [0.036, 0.079] | 19.3 | 0.15 | — |
| MaxCut n = 10 | QAOA p=2 | 0.849 [0.836, 0.860] | 0.165 [0.131, 0.224] | 65.2 | 0.47 | — |
| MaxCut n = 10 | WS-QAOA p=1 | 0.969 [0.969, 0.970] | 0.762 [0.756, 0.772] | 324.1 | 2.18 | — |
| MaxCut n = 10 | WS-QAOA p=2 | 0.988 [0.988, 0.988] | 0.862 [0.861, 0.863] | 368.1 | 2.46 | — |
| Assignment 3×3 | product state | 0.923 [0.920, 0.927] | 5.9·10⁻⁵ | 0.02 | 1.00 | 0.388 |
| Assignment 3×3 | QAOA p=1 | 0.902 [0.892, 0.909] | 0.028 [0.020, 0.040] | 10.8 | 466 | 0.110 [0.109, 0.111] |
| Assignment 3×3 | QAOA p=2 | 0.923 [0.912, 0.931] | 0.051 [0.035, 0.072] | 19.9 | 859 | 0.179 [0.172, 0.187] |
| Assignment 3×3 | WS-QAOA p=1 | 0.973 [0.969, 0.977] | 3.0·10⁻⁴ | 0.13 | 5.1 | 0.783 [0.772, 0.795] |
| Assignment 3×3 | WS-QAOA p=2 | 0.984 [0.979, 0.988] | 1.8·10⁻⁴ | 0.08 | 3.1 | 0.887 [0.874, 0.900] |

n = 6 has zero-width intervals because its three instances are isomorphic. The MaxCut noiseless values reproduce exp01 (e.g. WS-QAOA n = 6: 0.965 / 0.982). The density-matrix value at p1 = 0 equals the statevector value to 10⁻⁶ on every circuit (asserted in `run.py`).

### 5.3 P(optimal) and P(feasible) under gate noise (readout 0, fixed noiseless angles)

![P(opt) vs noise](results/p_opt_vs_noise.png)

| problem | arm | p1 = 0 | 0.001 | 0.003 | 0.01 | 0.03 | 0.1 |
|---|---|---|---|---|---|---|---|
| MaxCut n = 6 | product state | 0.545 | 0.543 | 0.541 | 0.532 | 0.506 | 0.427 |
| MaxCut n = 6 | QAOA p=1 | 0.401 | 0.384 | 0.352 | 0.265 | 0.144 | 0.094 |
| MaxCut n = 6 | QAOA p=2 | 0.721 | 0.647 | 0.524 | 0.274 | 0.109 | 0.094 |
| MaxCut n = 6 | WS-QAOA p=1 | 0.819 | 0.765 | 0.667 | 0.422 | 0.156 | 0.094 |
| MaxCut n = 6 | WS-QAOA p=2 | 0.900 | 0.785 | 0.603 | 0.271 | 0.103 | 0.094 |
| MaxCut n = 6 | uniform | 0.094 | 0.094 | 0.094 | 0.094 | 0.094 | 0.094 |
| MaxCut n = 8 | product state | 0.441 | 0.440 | 0.437 | 0.427 | 0.399 | 0.315 |
| MaxCut n = 8 | QAOA p=1 | 0.262 | 0.245 | 0.215 | 0.139 | 0.052 | 0.026 |
| MaxCut n = 8 | QAOA p=2 | 0.427 | 0.372 | 0.285 | 0.122 | 0.033 | 0.026 |
| MaxCut n = 8 | WS-QAOA p=1 | 0.803 | 0.729 | 0.603 | 0.315 | 0.067 | 0.026 |
| MaxCut n = 8 | WS-QAOA p=2 | 0.867 | 0.719 | 0.498 | 0.158 | 0.031 | 0.026 |
| MaxCut n = 8 | uniform | 0.026 | 0.026 | 0.026 | 0.026 | 0.026 | 0.026 |
| MaxCut n = 10 | product state | 0.350 | 0.349 | 0.346 | 0.335 | 0.306 | 0.223 |
| MaxCut n = 10 | QAOA p=1 | 0.051 | 0.047 | 0.040 | 0.023 | 0.007 | 0.003 |
| MaxCut n = 10 | QAOA p=2 | 0.165 | 0.134 | 0.090 | 0.026 | 0.004 | 0.003 |
| MaxCut n = 10 | WS-QAOA p=1 | 0.762 | 0.670 | 0.518 | 0.211 | 0.019 | 0.003 |
| MaxCut n = 10 | WS-QAOA p=2 | 0.862 | 0.669 | 0.405 | 0.077 | 0.004 | 0.003 |
| MaxCut n = 10 | uniform | 0.003 | 0.003 | 0.003 | 0.003 | 0.003 | 0.003 |
| Assignment, P(opt) | product state | 5.9·10⁻⁵ | 6.0·10⁻⁵ | 6.2·10⁻⁵ | 6.8·10⁻⁵ | 8.7·10⁻⁵ | 1.8·10⁻⁴ |
| Assignment, P(opt) | QAOA p=1 | 0.028 | 0.025 | 0.021 | 0.012 | 0.004 | 0.003 |
| Assignment, P(opt) | QAOA p=2 | 0.051 | 0.042 | 0.028 | 0.009 | 0.003 | 0.003 |
| Assignment, P(opt) | WS-QAOA p=1 | 3.0·10⁻⁴ | 4.4·10⁻⁴ | 7.6·10⁻⁴ | 0.002 | 0.003 | 0.003 |
| Assignment, P(opt) | WS-QAOA p=2 | 1.8·10⁻⁴ | 4.8·10⁻⁴ | 0.001 | 0.003 | 0.003 | 0.003 |
| Assignment, P(opt) | uniform | 0.003 | 0.003 | 0.003 | 0.003 | 0.003 | 0.003 |
| Assignment, P(feas) | product state | 0.388 | 0.386 | 0.383 | 0.372 | 0.344 | 0.258 |
| Assignment, P(feas) | QAOA p=1 | 0.110 | 0.101 | 0.085 | 0.050 | 0.019 | 0.012 |
| Assignment, P(feas) | QAOA p=2 | 0.179 | 0.147 | 0.102 | 0.037 | 0.013 | 0.012 |
| Assignment, P(feas) | WS-QAOA p=1 | 0.783 | 0.671 | 0.494 | 0.175 | 0.022 | 0.012 |
| Assignment, P(feas) | WS-QAOA p=2 | 0.887 | 0.654 | 0.360 | 0.060 | 0.013 | 0.012 |
| Assignment, P(feas) | uniform | 0.012 | 0.012 | 0.012 | 0.012 | 0.012 | 0.012 |

Headline with CIs (MaxCut n = 10, WS-QAOA p = 1): P(opt) = 0.762 [0.756, 0.772] noiseless, 0.670 [0.664, 0.681] at p1 = 10⁻³, 0.518 [0.511, 0.530] at 3·10⁻³, 0.211 [0.205, 0.222] at 10⁻², 0.019 [0.017, 0.023] at 3·10⁻², against a product state at 0.349 → 0.306 over the same range. Sampled with 2 000 shots (readout 0) WS-QAOA p = 1 gives 0.762 / 0.668 / 0.524 / 0.204 / 0.021 / 0.003, next to 0.0027 for 2 000 uniform draws.

### 5.4 Where the advantage disappears

p1* = noise level at which the arm's P(opt) (or P(feas)) falls to the product state's value under the same noise. p1½ = noise level at which its excess over uniform, P − P_U, has halved. Medians over the 3 instances with [min–max], readout 0. Λ = p1·(N₁q + 10·N₂q) is the expected number of depolarising events in the circuit at that p1 (median). "Mitigated" = readout inversion + Richardson ZNE applied to both the arm and the product state.

| problem | arm | metric | p1* raw (Λ) | p1* mitigated (Λ) | p1½ vs uniform, raw (Λ) | p1½ vs uniform, mitigated (Λ) |
|---|---|---|---|---|---|---|
| MaxCut n = 6 | QAOA p=1 | P(opt) | below product at p1 = 0 | below at p1 = 0 | 0.0117 [0.0117–0.0118] (1.20) | 0.0196 [0.0196–0.0197] (2.00) |
| MaxCut n = 6 | QAOA p=2 | P(opt) | 0.0026 (0.51) | 0.0054 (1.07) | 0.0053 (1.04) | 0.0099 [0.0099–0.0100] (1.97) |
| MaxCut n = 6 | WS-QAOA p=1 | P(opt) | 0.0057 [0.0057–0.0058] (0.65) | 0.0123 [0.0121–0.0123] (1.40) | 0.0085 [0.0083–0.0085] (0.97) | 0.0155 [0.0153–0.0156] (1.77) |
| MaxCut n = 6 | WS-QAOA p=2 | P(opt) | 0.0038 (0.84) | 0.0067 [0.0066–0.0067] (1.49) | 0.0044 (0.98) | 0.0077 [0.0076–0.0078] (1.72) |
| MaxCut n = 8 | QAOA p=1 | P(opt) | below at p1 = 0 | below at p1 = 0 | 0.0093 [0.0092–0.0095] (1.27) | 0.0165 [0.0163–0.0167] (2.24) |
| MaxCut n = 8 | QAOA p=2 | P(opt) | below at p1 = 0 on 2/3; 0.0012 on 1/3 (0.31) | below at p1 = 0 on 2/3; 0.0035 on 1/3 (0.93) | 0.0046 [0.0045–0.0046] (1.22) | 0.0082 [0.0080–0.0082] (2.17) |
| MaxCut n = 8 | WS-QAOA p=1 | P(opt) | 0.0062 [0.0061–0.0062] (0.94) | 0.0119 [0.0119–0.0120] (1.82) | 0.0066 [0.0065–0.0066] (1.01) | 0.0129 [0.0127–0.0129] (1.96) |
| MaxCut n = 8 | WS-QAOA p=2 | P(opt) | 0.0038 (1.11) | 0.0063 (1.87) | 0.0036 (1.07) | 0.0063 [0.0062–0.0063] (1.85) |
| MaxCut n = 10 | QAOA p=1 | P(opt) | below at p1 = 0 | below at p1 = 0 | 0.0076 (1.30) | 0.0144 (2.45) |
| MaxCut n = 10 | QAOA p=2 | P(opt) | below at p1 = 0 | below at p1 = 0 | 0.0034 [0.0033–0.0035] (1.11) | 0.0058 [0.0057–0.0061] (1.93) |
| MaxCut n = 10 | WS-QAOA p=1 | P(opt) | 0.0059 [0.0059–0.0063] (1.13) | 0.0103 [0.0103–0.0110] (1.96) | 0.0051 [0.0051–0.0052] (0.96) | 0.0093 [0.0093–0.0098] (1.77) |
| MaxCut n = 10 | WS-QAOA p=2 | P(opt) | 0.0037 [0.0037–0.0038] (1.38) | 0.0060 [0.0060–0.0062] (2.22) | 0.0026 [0.0026–0.0028] (0.98) | 0.0049 [0.0049–0.0051] (1.82) |
| Assignment | QAOA p=1 | P(opt) | never (stays above product) | never | 0.0068 [0.0067–0.0068] (1.40) | 0.0130 [0.0129–0.0131] (2.70) |
| Assignment | QAOA p=2 | P(opt) | never | never | 0.0033 [0.0032–0.0034] (1.33) | 0.0058 [0.0057–0.0059] (2.33) |
| Assignment | WS-QAOA p=1 | P(opt) | never | never | n/a: below uniform at p1 = 0 | n/a |
| Assignment | WS-QAOA p=2 | P(opt) | never | never on 2/3; 0.0013 on 1/3 | n/a: below uniform at p1 = 0 | n/a |
| Assignment | QAOA p=1 | P(feas) | below product at p1 = 0 | below at p1 = 0 | 0.0069 [0.0068–0.0069] (1.42) | 0.0132 [0.0131–0.0133] (2.74) |
| Assignment | QAOA p=2 | P(feas) | below at p1 = 0 | below at p1 = 0 | 0.0034 [0.0034–0.0035] (1.39) | 0.0060 [0.0059–0.0060] (2.42) |
| Assignment | WS-QAOA p=1 | P(feas) | 0.0046 [0.0045–0.0047] (1.04) | 0.0077 [0.0076–0.0078] (1.73) | 0.0043 (0.97) | 0.0075 (1.68) |
| Assignment | WS-QAOA p=2 | P(feas) | 0.0028 [0.0027–0.0028] (1.21) | 0.0049 [0.0049–0.0050] (2.17) | 0.0021 [0.0021–0.0022] (0.95) | 0.0042 (1.86) |

Crossing of the uniform value itself: every circuit arm reaches P_U only at p1 = 0.1, where p2 = 1 depolarises every pair completely and the output is exactly uniform. Below that, depolarising noise pulls P(opt) towards P_U from above but never past it. The exception is WS-QAOA on the assignment problem, which starts below uniform and is pulled *up* to it. The product state never reaches uniform in the sweep (MaxCut n = 10 at p1 = 0.1: 0.223 vs 0.003).

With readout 0.02 the raw crossings p1* are unchanged to the second digit (median 0.0057 / 0.0038 at n = 6, 0.0061 / 0.0037 at n = 8, 0.0059 / 0.0037 at n = 10 for WS-QAOA p = 1 / 2; 0.0046 / 0.0027 for assignment P(feas)): symmetric readout error multiplies the P(opt) of every concentrated distribution by roughly (1 − q)ⁿ and so does not change which one is larger.

### 5.5 Expectation ratio and ZNE

![ratio and ZNE](results/ratio_zne_vs_noise.png)

Cells: raw / linear ZNE / Richardson ZNE (readout 0; with readout 0.02 the exact inversion is applied first, so the ZNE values are identical — `ratio_zne_*_ri` in the JSON). Last column: shot-noise standard error of the Richardson estimate with 2 000 shots per scale factor at p1 = 0.01.

| problem | arm | noiseless | p1 = 0.001 | p1 = 0.003 | p1 = 0.01 | p1 = 0.03 | s.e. (Richardson, p1 = 0.01) |
|---|---|---|---|---|---|---|---|
| MaxCut n = 6 | product state | 0.871 | 0.871 / 0.871 / 0.871 | 0.870 / 0.871 / 0.871 | 0.867 / 0.871 / 0.871 | 0.858 / 0.869 / 0.871 | 0.009 |
| MaxCut n = 6 | WS-QAOA p=1 | 0.965 | 0.948 / 0.962 / 0.965 | 0.915 / 0.945 / 0.962 | 0.824 / 0.851 / 0.916 | 0.692 / 0.696 / 0.733 | 0.010 |
| MaxCut n = 6 | WS-QAOA p=2 | 0.982 | 0.947 / 0.972 / 0.982 | 0.888 / 0.922 / 0.967 | 0.754 / 0.767 / 0.835 | 0.652 / 0.653 / 0.661 | 0.011 |
| MaxCut n = 8 | product state | 0.856 | 0.855 / 0.856 / 0.856 | 0.854 / 0.856 / 0.856 | 0.851 / 0.856 / 0.856 | 0.841 / 0.853 / 0.856 | 0.009 |
| MaxCut n = 8 | WS-QAOA p=1 | 0.969 | 0.949 / 0.966 / 0.969 | 0.911 / 0.945 / 0.966 | 0.805 / 0.835 / 0.911 | 0.653 / 0.658 / 0.698 | 0.009 |
| MaxCut n = 8 | WS-QAOA p=2 | 0.985 | 0.945 / 0.973 / 0.984 | 0.876 / 0.915 / 0.967 | 0.724 / 0.738 / 0.814 | 0.610 / 0.611 / 0.619 | 0.009 |
| MaxCut n = 10 | product state | 0.848 | 0.847 / 0.848 / 0.848 | 0.846 / 0.848 / 0.848 | 0.842 / 0.847 / 0.848 | 0.832 / 0.845 / 0.848 | 0.008 |
| MaxCut n = 10 | QAOA p=1 | 0.772 | 0.764 / 0.771 / 0.772 | 0.749 / 0.764 / 0.771 | 0.704 / 0.722 / 0.755 | 0.624 / 0.629 / 0.661 | 0.007 |
| MaxCut n = 10 | QAOA p=2 | 0.849 | 0.826 / 0.843 / 0.849 | 0.785 / 0.813 / 0.841 | 0.687 / 0.701 / 0.760 | 0.591 / 0.592 / 0.604 | 0.008 |
| MaxCut n = 10 | WS-QAOA p=1 | 0.969 | 0.947 / 0.965 / 0.969 | 0.907 / 0.943 / 0.965 | 0.794 / 0.825 / 0.907 | 0.633 / 0.638 / 0.680 | 0.008 |
| MaxCut n = 10 | WS-QAOA p=2 | 0.988 | 0.944 / 0.975 / 0.987 | 0.870 / 0.911 / 0.967 | 0.706 / 0.721 / 0.802 | 0.587 / 0.588 / 0.596 | 0.008 |
| Assignment | product state | 0.923 | 0.922 / 0.923 / 0.923 | 0.922 / 0.923 / 0.923 | 0.920 / 0.922 / 0.923 | 0.915 / 0.921 / 0.922 | 0.004 |
| Assignment | QAOA p=2 | 0.923 | 0.911 / 0.922 / 0.923 | 0.887 / 0.908 / 0.923 | 0.821 / 0.832 / 0.879 | 0.746 / 0.746 / 0.755 | 0.007 |
| Assignment | WS-QAOA p=1 | 0.973 | 0.960 / 0.971 / 0.973 | 0.936 / 0.957 / 0.970 | 0.870 / 0.890 / 0.936 | 0.775 / 0.779 / 0.808 | 0.006 |
| Assignment | WS-QAOA p=2 | 0.984 | 0.957 / 0.975 / 0.983 | 0.912 / 0.937 / 0.969 | 0.818 / 0.827 / 0.876 | 0.743 / 0.744 / 0.751 | 0.007 |

Uniform sampling's expectation ratio is 0.643 / 0.600 / 0.577 (n = 6 / 8 / 10) and 0.735 (assignment). Richardson beats the straight line everywhere. For n = 10, the fraction of the noise-induced loss it recovers, (ZNE − raw)/(noiseless − raw), is 94 % (p = 1) and 82 % (p = 2) at p1 = 3·10⁻³, 65 % / 34 % at 10⁻² and 14 % / 2 % at 3·10⁻².

### 5.6 Readout error and its inversion

![mitigation](results/p_opt_mitigation.png)

Cells: gate noise only (readout 0) / raw with readout 0.02 (exact) / raw, 2 000 shots / readout-inverted, 2 000 shots (clip + renormalise) / inverted + Richardson ZNE (exact). The last column is the Richardson shot-noise s.e. at p1 = 0.01 (2 000 shots per scale factor).

| problem | arm | metric | p1 = 0 | p1 = 0.001 | p1 = 0.01 | s.e. |
|---|---|---|---|---|---|---|
| MaxCut n = 6 | product state | P(opt) | 0.545 / 0.494 / 0.514 / 0.567 / 0.545 | 0.543 / 0.493 / 0.504 / 0.555 / 0.545 | 0.532 / 0.482 / 0.482 / 0.531 / 0.545 | 0.026 |
| MaxCut n = 6 | WS-QAOA p=1 | P(opt) | 0.819 / 0.732 / 0.728 / 0.811 / 0.819 | 0.765 / 0.684 / 0.686 / 0.765 / 0.818 | 0.422 / 0.386 / 0.395 / 0.432 / 0.620 | 0.023 |
| MaxCut n = 10 | product state | P(opt) | 0.350 / 0.293 / 0.296 / 0.347 / 0.350 | 0.349 / 0.292 / 0.290 / 0.339 / 0.350 | 0.335 / 0.281 / 0.288 / 0.336 / 0.350 | 0.023 |
| MaxCut n = 10 | WS-QAOA p=1 | P(opt) | 0.762 / 0.626 / 0.627 / 0.746 / 0.762 | 0.670 / 0.551 / 0.546 / 0.649 / 0.758 | 0.211 / 0.177 / 0.181 / 0.209 / 0.366 | 0.017 |
| MaxCut n = 10 | WS-QAOA p=2 | P(opt) | 0.862 / 0.707 / 0.705 / 0.841 / 0.862 | 0.669 / 0.551 / 0.556 / 0.662 / 0.840 | 0.077 / 0.066 / 0.072 / 0.081 / 0.140 | 0.011 |
| MaxCut n = 10 | QAOA p=2 | P(opt) | 0.165 / 0.138 / 0.137 / 0.155 / 0.165 | 0.134 / 0.113 / 0.111 / 0.125 / 0.162 | 0.026 / 0.022 / 0.023 / 0.025 / 0.044 | 0.006 |
| Assignment | product state | P(feas) | 0.388 / 0.330 / 0.332 / 0.384 / 0.388 | 0.386 / 0.329 / 0.333 / 0.386 / 0.388 | 0.372 / 0.317 / 0.319 / 0.369 / 0.388 | — |
| Assignment | WS-QAOA p=1 | P(feas) | 0.783 / 0.655 / 0.652 / 0.767 / 0.783 | 0.671 / 0.563 / 0.560 / 0.659 / 0.777 | 0.175 / 0.151 / 0.150 / 0.171 / 0.301 | — |
| Assignment | WS-QAOA p=2 | P(feas) | 0.887 / 0.741 / 0.733 / 0.867 / 0.887 | 0.654 / 0.549 / 0.550 / 0.645 / 0.850 | 0.060 / 0.054 / 0.054 / 0.060 / 0.100 | — |

A 2 % readout error costs a concentrated 10-qubit distribution ≈ 18 % of its P(opt) (0.762 → 0.626). Inversion from 2 000 shots brings it back to within the shot noise (0.746), and it does so for the product state as well (0.293 → 0.347 vs 0.350). Inversion cannot touch gate noise: at p1 = 10⁻² the inverted estimate is 0.209, the gate-noise-only value. Adding ZNE turns it into 0.366, still less than half of the noiseless 0.762. For the assignment product state, P(opt) ≈ 6·10⁻⁵ is below the 1/2 000 resolution of 2 000 shots (JSON only).

### 5.7 Noise-aware re-optimisation (n = 8, p = 1, p1 = 10⁻², readout 0)

| arm | noisy ratio, fixed noiseless angles | re-optimised from those angles | re-optimised from linear ramp | noisy P(opt), fixed | re-optimised | ΔP(opt) | angle shift ‖Δx‖ |
|---|---|---|---|---|---|---|---|
| QAOA | 0.7417 [0.7388, 0.7476] | 0.7417 | 0.7417 | 0.1394 [0.1239, 0.1696] | 0.1396 | 2.2·10⁻⁴ [−8.9·10⁻⁶, 3.4·10⁻⁴] | 0.0024 rad |
| WS-QAOA | 0.8048 [0.8032, 0.8060] | 0.8049 | 0.8049 | 0.3146 [0.3139, 0.3151] | 0.3151 | 5.0·10⁻⁴ [1.1·10⁻⁴, 7.3·10⁻⁴] | 0.0109 rad |

Re-optimising under noise moves the angles by ≤ 0.013 rad and changes the noisy ratio by ≤ 5·10⁻⁵ and P(opt) by ≤ 7·10⁻⁴. Both starting points converge to the same noisy optimum. Under this noise model the noiseless angles are already the noisy optimum.

### 5.8 Purity of the final state

![purity](results/purity_vs_noise.png)

| problem | arm | p1 = 0.001 | 0.003 | 0.01 | 0.03 | 0.1 |
|---|---|---|---|---|---|---|
| MaxCut n = 10 | product state | 0.990 | 0.970 | 0.905 | 0.741 | 0.369 |
| MaxCut n = 10 | QAOA p=1 | 0.766 | 0.450 | 0.074 | 0.002 | 9.8·10⁻⁴ |
| MaxCut n = 10 | WS-QAOA p=1 | 0.766 | 0.452 | 0.078 | 0.003 | 9.8·10⁻⁴ |
| MaxCut n = 10 | QAOA p=2 | 0.586 | 0.205 | 0.009 | 0.001 | 9.8·10⁻⁴ |
| MaxCut n = 10 | WS-QAOA p=2 | 0.597 | 0.221 | 0.012 | 0.001 | 9.8·10⁻⁴ |
| Assignment | product state | 0.991 | 0.973 | 0.914 | 0.763 | 0.407 |
| Assignment | WS-QAOA p=1 | 0.729 | 0.392 | 0.053 | 0.003 | 0.002 |
| Assignment | WS-QAOA p=2 | 0.541 | 0.169 | 0.008 | 0.002 | 0.002 |

Purity is set by the number of 2-qubit gates, not by the mixer. Standard and warm-started circuits of equal depth have nearly the same purity (within 0.02 everywhere; identical N₂q, and the WS mixer's extra 1-qubit gates carry 10× less error). At p1 = 0.1 every circuit arm reaches 1/2ⁿ (9.8·10⁻⁴ at n = 10).

### 5.9 Simulator cross-check

On one folded circuit per run (WS-QAOA p = 1 on `reg3_n6_0`, scale 3, 99 gates, p1 = 10⁻²) the fast subclass and qcore's stock `density` backend agree to max |Δρ_ij| = 2.8·10⁻¹⁶. The subclass took 0.0078 s against 0.071 s for the stock backend (9.2×); the gap widens with n because the stock backend applies 16 Kraus conjugations per noisy 2-qubit gate.

### 5.10 Hardware: `ibm_fez`, 2026-10-05 (job `db1a6sqvog1s73fhs8mg`)

The question of §5.4 on a real device: the same instance generator and the same noiselessly optimised p = 1 angles as the
simulation, 24 circuits × 4 000 shots in one Sampler job (27 QPU seconds), raw counts, no mitigation
(`scripts/hardware_run_ibm.py`; record `results/hardware/exp34-wsqaoa_ibm_fez_db1a6sqvog1s73fhs8mg.json`). 3-regular graphs are not
heavy-hex sub-graphs, so every QAOA circuit is *routed*: 60–151 CZ for 12–24 logical RZZ (routing overhead 39–106 CZ);
the warm-start product state needs no two-qubit gate. Calibration on the 21 physical qubits used: median CZ error
2.2e-03 (max 1.0e-02), median readout error 0.7 % (max 5.9 %). Λ_hw = Σ(4/3)e₂q + 2e₁q over
the transpiled circuit (no idle or readout terms), comparable to the README's Λ. Device / noiseless values; the last
column is the WS-QAOA edge over its own warm-start product state in P(opt) (P(feas) for the assignment QUBO).

| group | CZ (logical RZZ) | Λ_hw | ratio QAOA | ratio WS-QAOA | ratio product | P(opt) QAOA | P(opt) WS-QAOA | P(opt) product | WS − product edge, device / noiseless (retained) |
|---|---|---|---|---|---|---|---|---|---|
| MaxCut n = 8 | 68 (12) | 0.27 | 0.782 / 0.823 | 0.889 / 0.969 | 0.849 / 0.856 | 0.204 / 0.277 | 0.542 / 0.803 | 0.426 / 0.441 | **+0.117** / +0.362 (32%) |
| MaxCut n = 12 | 110 (18) | 0.56 | 0.741 / 0.785 | 0.875 / 0.969 | 0.843 / 0.849 | 0.021 / 0.035 | 0.349 / 0.710 | 0.264 / 0.282 | **+0.085** / +0.428 (20%) |
| MaxCut n = 16 | 146 (24) | 0.72 | 0.714 / 0.766 | 0.849 / 0.972 | 0.827 / 0.841 | 0.004 / 0.010 | 0.227 / 0.695 | 0.150 / 0.186 | **+0.077** / +0.508 (15%) |
| assignment 3×3 (9 q) | 90 (18) | 0.39 | 0.888 / 0.908 | 0.931 / 0.973 | 0.920 / 0.923 | 0.08 / 0.11 | 0.45 / 0.78 | 0.37 / 0.39 | **+0.082** / +0.389 (21%) |

| instance | n | Λ_hw (WS) | edge on device | edge noiseless | retained | P(opt)/P_uniform on device: WS / product / QAOA |
|---|---|---|---|---|---|---|
| reg3_n8_0 | 8 | 0.27 | +0.129 ± 0.011 (z = 12) | +0.361 | 36% | 24 / 18 / 7 |
| reg3_n8_1 | 8 | 0.27 | +0.105 ± 0.011 (z = 9) | +0.363 | 29% | 17 / 14 / 8 |
| reg3_n12_0 | 12 | 0.47 | +0.137 ± 0.010 (z = 13) | +0.461 | 30% | 822 / 542 / 30 |
| reg3_n12_1 | 12 | 0.65 | +0.034 ± 0.010 (z = 3) | +0.395 | 9% | 203 / 180 / 19 |
| reg3_n16_0 | 16 | 0.74 | +0.077 ± 0.009 (z = 9) | +0.548 | 14% | 3617 / 2355 / 102 |
| reg3_n16_1 | 16 | 0.71 | +0.077 ± 0.009 (z = 9) | +0.469 | 16% | 7668 / 5136 / 74 |
| assign3x3_0 | 9 | 0.39 | +0.075 ± 0.011 (z = 7) | +0.394 | 19% | 0 / 0 / 7 |
| assign3x3_1 | 9 | 0.39 | +0.089 ± 0.011 (z = 8) | +0.384 | 23% | 0 / 0 / 7 |

- **The edge survives, at 9–36 % of its noiseless size.** On every MaxCut instance WS-QAOA still beats its own warm-start
  product state on P(optimal) (z = 3–13), but the device keeps only 9%–36% of the noiseless edge, and the retained
  fraction falls with Λ_hw: 36% at Λ = 0.27 (n = 8) to 14% at Λ = 0.74 (n = 16). The simulation's crossing
  (edge → 0) was Λ ≈ 0.94–1.13 (§5.4, p1* ≈ 0.0062); the device at Λ_hw ≈ 0.7 is already down to 15 %, i.e. the real noise per Λ is
  heavier than the depolarising model's (idle errors during routing, readout and crosstalk are not in Λ_hw).
- **The ratio tells the same story more gently.** WS-QAOA's device ratio is 0.85–0.89 against 0.97 noiseless; the product
  state loses almost nothing (0.83–0.85 vs 0.84–0.86: it has no two-qubit gates); standard QAOA p = 1 drops to 0.71–0.78.
  Ranking by ratio on the device: WS-QAOA > product > QAOA, as noiseless — but the WS-QAOA-over-product gap in ratio is
  0.02–0.04 for a circuit that costs 60–150 CZ, and GW alone is optimal on 6/6 instances (§5.1).
- **Assignment QUBO:** P(feasible) of WS-QAOA falls 0.78 → 0.45 on the device while the product state keeps 0.37
  (noiseless 0.39); the feasibility edge retains 21%. P(opt) ≈ 0 in every arm, as in simulation (the greedy warm start is
  sub-optimal, §5.2).
- **Uniform control:** every circuit still beats uniform sampling by 7–7 700× in P(opt) (last column), because at n = 16
  uniform has P(opt) = 10⁻⁵; the honest comparison is against the product state, which beats uniform by the same orders of
  magnitude without a quantum circuit.
- **What is and is not shown.** One job, two instances per size (means, not confidence intervals), raw readout, fixed
  noiseless angles (no noise-aware re-optimisation, cf. §5.7). The direction of §6 stands on hardware: the quantum circuit's
  contribution beyond its classical warm start is real but small and shrinks with depth, and the warm start does the work.

### Observations

1. **Noiselessly, WS-QAOA does add something on top of its own product state, but only on MaxCut, where the warm start is already optimal.** P(opt) 0.762 vs 0.350 at n = 10, p = 1 (2.2×; 2.5× at p = 2), because the circuit sharpens a distribution that is 90 % aligned with the known optimum. The deterministic GW cut has P(opt) = 1.
2. **That margin survives up to p1 ≈ 0.006 (p = 1) / 0.004 (p = 2), i.e. p2 ≈ 0.06 / 0.04.** At a hardware-like p1 = 10⁻³ (p2 = 10⁻²) WS-QAOA keeps 1.9× the product state's P(opt) at n = 10 (0.670 vs 0.349) and 285× uniform. Standard QAOA from |+⟩ starts *below* the GW product state on MaxCut everywhere except n = 6, p = 2 (e.g. 0.051 vs 0.350 at n = 10, p = 1), so it has no margin to lose.
3. **One expected error event is the budget.** Across n = 6–10, p = 1–2 and both problems, WS-QAOA's P(opt)/P(feas) falls to its product state's at Λ = 0.65–1.38 expected depolarising events per circuit. Its excess over uniform halves at Λ = 0.95–1.07 (standard QAOA 1.04–1.42). Λ at p1* grows with n (0.65 → 0.94 → 1.13 at p = 1) because the noiseless ratio P_WS/P_product grows (1.50 → 1.82 → 2.18). The product state has Λ = n·p1 ≤ 0.1 at p1 ≤ 10⁻², which is why it is flat.
4. **Mitigation moves the crossing by 1.6–2.2× in p1 (Λ ≈ 1.4–2.2).** It recovers most of the lost expectation ratio at p1 ≤ 3·10⁻³ and little at 3·10⁻², where the ×3 and ×5 folded circuits are already close to the maximally mixed state. Richardson's shot noise with 2 000 shots per scale factor (s.e. at p1 = 10⁻² of 0.004–0.011 in ratio and up to 0.026 in P(opt), 2.3× the unmitigated s.e.) is not negligible. The correction at p1 = 10⁻³ (0.947 → 0.969 at n = 10, p = 1) is only about 4 s.e. (0.005 at that p1).
5. **On the assignment QUBO the warm start is sub-optimal, and WS-QAOA inherits that.** P(feas) is high (0.78 / 0.89 noiseless, 2–2.3× the product state), but P(opt) is 0.1× uniform. Noise only *raises* its P(opt), towards uniform. Standard QAOA finds the optimum 11–20× more often than uniform (P(opt) 0.028 / 0.051) but is feasible only 11–18 % of the time. That advantage over uniform halves at p1 = 0.0068 / 0.0033.
6. **Re-optimising under noise does nothing** (§5.7), consistent with depolarising noise acting approximately as an angle-independent contraction towards the maximally mixed state.

## 6. Discussion & limitations

**No quantum advantage is claimed or observed.** Everything here is an exact classical simulation of ≤ 10 qubits. On every MaxCut instance the classical warm start (GW, 3–5 ms) is itself optimal and returns the optimum with probability 1, with no circuit. The assignment instances are solved by enumerating 6 permutations. The experiment answers a narrower engineering question: *if* one runs the warm-started circuits of experiments 01/03/26/29 on noisy hardware, what is left of the simulated P(opt) / P(feas)?

**Answer, in the terms of the brief.**
- (b) *Versus the warm start's own product state.* WS-QAOA's P(opt) (MaxCut) and P(feas) (assignment) advantage disappears at p1 ≈ 0.0046–0.0062 for p = 1 and 0.0028–0.0038 for p = 2 (p2 = 10·p1 ≈ 0.03–0.06). In every case that is when the circuit has absorbed Λ ≈ 0.65–1.4 expected depolarising events. Readout error (2 %) does not move this point.
- (a) *Versus uniform sampling.* The advantage never strictly disappears before complete depolarisation (p2 = 1), because depolarising noise only pulls the distribution towards uniform. It halves at Λ ≈ 1 (p1½ = 0.0051–0.0085 for p = 1, 0.0021–0.0044 for p = 2). By p1 = 0.03 (p2 = 0.3) it is down to 1.1–8× uniform.
- *Mitigation.* Readout inversion removes the readout error, to within shot noise. Readout inversion + Richardson ZNE moves the product-state crossing to p1 ≈ 0.0077–0.0123 (p = 1) and 0.0049–0.0067 (p = 2), a factor 1.6–2.2 in tolerable error rate.
- *Where the warm start alone is as good as the mitigated circuit:* MaxCut at p1 ≳ 0.010–0.012 (p = 1) and ≳ 0.006–0.007 (p = 2); assignment feasibility at p1 ≳ 0.0077 (p = 1) and ≳ 0.0049 (p = 2). For MaxCut the classical warm start output directly is better than every quantum arm at every noise level.

**Why one error event.** For gate-local depolarising noise the output is approximately F·ρ_ideal + (1 − F)·(a scrambled state), with fidelity F ≈ e^{−cΛ} (Marshall et al.; Xue et al.). The product state is almost noiseless (Λ = n·p1), so WS-QAOA loses to it roughly when F ≈ P_product/P_WS, i.e. at Λ* ≈ ln(P_WS/P_product)/c. The numbers fit this with c ≈ 0.6–0.7: Λ*/ln(P_WS/P_product) = 0.65/ln 1.50 = 1.6, 0.94/ln 1.82 = 1.6 and 1.13/ln 2.18 = 1.45 for p = 1 at n = 6, 8, 10. This is also why Λ* grows slowly with n: the product state's P(opt) falls with n faster than WS-QAOA's. The rule is empirical over n = 6–10 and p ≤ 2, without routing and with RZZ counted as one gate. For an unrouted p = 1 circuit on a 3-regular graph the two-qubit part, (3n/2)·p2, dominates Λ. A budget of about one event is then spent at n ≈ 70 for p2 = 10⁻², and routing (≥ 2 CNOTs per RZZ plus SWAPs) makes that much smaller. Nothing beyond n = 10 was tested.

**What mitigation does and does not buy.**
- ZNE and readout inversion produce *estimates of expectation values* of the noiseless circuit: ⟨C⟩, or ⟨Π_opt⟩ = P(opt). They are the right tool for training angles or reporting what the ideal circuit would do. They do not change what the device samples. The chance that one shot returns the optimum is the *raw* P(opt), and for an optimiser that is what matters. "Mitigated P(opt) = 0.366" at n = 10, p1 = 10⁻² describes a circuit you cannot sample from; the device still returns the optimum 17.7 % of the time (0.177 with 2 % readout).
- The ZNE here is a best case. Folding amplifies the noise exactly λ-fold because the simulated noise is gate-local, Markovian, depolarising and identical for C and C†. On hardware, coherent errors, crosstalk, drift and compiler cancellation of C·C† all break that assumption. The shot-noise cost is real already here: Σw² = 5.22 for Richardson on (1, 3, 5), i.e. 2.3× the standard error at 3× the shots.
- Readout inversion uses the exact, symmetric, uncorrelated confusion matrix. Hardware needs calibration shots and has correlated readout errors. With clip-and-renormalise on 2 000 shots, the estimate was within 0.022 of the gate-noise-only value in every row of §5.6. It is biased low on the most concentrated distributions (0.746 vs 0.762, 0.841 vs 0.862), because clipping negative quasi-probabilities and renormalising moves mass off the peak.

**Re-optimisation.** Under depolarising noise the noisy cost landscape is, to good approximation, a contracted copy of the noiseless one. Its optimiser is therefore the same, and the gradients are smaller (Wang et al.'s noise-induced barren plateau). We observed exactly that: angle shifts ≤ 0.013 rad, ΔP(opt) ≤ 7·10⁻⁴. Non-unital noise (T1), coherent over-rotation or crosstalk could make noise-aware training matter; qcore's `NoiseModel.thermal_model` would be the next check.

**The warm start's own quality is the reference.**
- *MaxCut:* the GW cut is optimal on 9/9 instances. WS-QAOA's "advantage over the product state" is an advantage over a deliberately blurred (ε = 0.1) copy of an already-solved instance. Noise only erodes that sharpening.
- *Assignment:* greedy is sub-optimal on 3/3 (cost ratio 0.77–0.90). WS-QAOA keeps the solution feasible (P(feas) 0.78–0.89) but stays on the wrong permutation (P(opt) 0.1× uniform), exactly the "returns the warm start" pattern of docs/04. Noise helps it reach the optimum only by randomising it toward uniform.

**Checklist (docs/04 §5).**
1. Strongest baseline, exact optimum: exact optimum from the diagonal / enumeration; GW and greedy local search both exact on 9/9 MaxCut.
2. Proxy vs real objective: the assignment QUBO minimiser was audited to be the optimal permutation on 3/3, with penalty gap ≥ 8.
3. Feasibility and raw vs repaired: P(feas) reported raw; no repair step anywhere.
4. Inherited inputs: warm-start quality (GW optimal 9/9, greedy sub-optimal 3/3) and the product state under the same noise are reported next to every arm.
5. Lossy pre-processing: none.
6. Simulability: ≤ 10 qubits, exact density matrices.
7. Seeds and CIs: 3 instances per group, bootstrap CIs, all RNGs derived from `--seed`. At n = 6 all three instances are isomorphic and at n = 8 only two classes exist, so the effective sample is 1 + 2 + 3 graphs; CIs are over tiny samples.
8. Equal budget: 2 000-shot circuit estimates next to 2 000 uniform draws seeded per instance. P(≥ 1 optimum in 2 000 uniform draws) is 0.987–1.000, so best-of-shots cannot distinguish any arm at this size (the exp01 finding); per-shot P(opt) is the reported metric.
9. Structural claims: none.
10. Classical time: GW 3–5 ms per instance, exact diagonal ≤ 0.5 ms, enumeration of 3! permutations.

**Limitations.**
- One noise family: depolarising with a fixed ratio p2 = 10·p1 and symmetric readout. No T1/T2 asymmetry, leakage, crosstalk, coherent errors or drift.
- All-to-all connectivity with RZZ as a single native gate (no SWAP routing, no CNOT decomposition); hardware Λ would be ≥ 2× larger for the same circuit.
- Sizes: n ≤ 10, since qcore's density backend stops at 11 qubits. Only 3 instances per group, with degenerate isomorphism classes at n = 6/8.
- The p1 = 0.1 endpoint is a sanity point (p2 = 1), not a physical regime.
- Angles were optimised noiselessly with COBYLA capped at 100 evaluations; 13 of the 24 p = 2 runs hit the cap, so p = 2 noiseless values may be slightly below their optimum. This does not affect the noise comparison, which uses the same fixed circuit at every noise level.
- Expectations and probabilities are exact (infinite shots) except for the explicitly finite-shot readout-inversion estimates. ZNE's shot noise is reported as a standard error, not simulated.

**Next steps.** Run the same fixed circuits on the `ibm` backend at n = 16–20 (the docs/04 §6 item), where routing roughly doubles N₂q. Repeat the sweep with `NoiseModel.thermal_model` (non-unital). Add probabilistic error cancellation as a third mitigation arm.

## 7. Reproduce

```
cd experiments/34-noisy-warm-start-qaoa
uv sync
uv run pytest -q                 # 16 tests: circuit inverse, folding, ZNE weights and zero-noise limit, readout inversion,
                                 # fast-vs-stock density backend, one-hot feasibility decoder + QUBO audit, --quick smoke run
uv run python run.py --quick     # n = 6, 8 + one assignment instance, p = 1, 4 noise levels
uv run python run.py             # full sweep (tables above)
uv run python run.py --density-impl qcore   # same sweep on qcore's stock density backend (much slower)
uv run python run.py --replot    # only redraw the figures from results/results.json
QISKIT_IBM_TOKEN=<key> uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py            # dry run (or --backend fake:fez)
QISKIT_IBM_TOKEN=<key> uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --submit --no-wait   # §5.10 job; --job ID --params <pending.json> analyses it
```

Outputs: `results/results.json` (config, per-group aggregates with bootstrap CIs, crossings, re-optimisation check, the fast-vs-stock cross-check; per-instance records for every (arm, p, p1, readout) including the three folded values), `results/p_opt_vs_noise.png`, `results/ratio_zne_vs_noise.png`, `results/purity_vs_noise.png`, `results/p_opt_mitigation.png`, `results/run.log`.

## References

- Egger, Mareček, Woerner. Warm-starting quantum optimization. Quantum 5, 479 (2021). arXiv:2009.10095.
- Temme, Bravyi, Gambetta. Error mitigation for short-depth quantum circuits. PRL 119, 180509 (2017).
- Li, Benjamin. Efficient variational quantum simulator incorporating active error minimization. PRX 7, 021050 (2017).
- Giurgica-Tiron, Hindy, LaRose, Mari, Zeng. Digital zero noise extrapolation for quantum error mitigation. arXiv:2005.10921.
- Kandala et al. Error mitigation extends the computational reach of a noisy quantum processor. Nature 567, 491 (2019).
- Bravyi, Sheldon, Kandala, McKay, Gambetta. Mitigating measurement errors in multiqubit experiments. PRA 103, 042605 (2021). arXiv:2006.14044.
- Wang et al. Noise-induced barren plateaus in variational quantum algorithms. Nat. Commun. 12, 6961 (2021).
- Marshall, Wudarski, Hadfield, Hogg. Characterizing local noise in QAOA circuits. arXiv:2002.11682.
- Xue et al. Effects of quantum noise on quantum approximate optimization algorithm. arXiv:1909.02196.
- Farhi, Goldstone, Gutmann. A Quantum Approximate Optimization Algorithm. arXiv:1411.4028.
- Goemans, Williamson. Improved approximation algorithms for maximum cut and satisfiability problems using semidefinite programming. JACM 42(6), 1115 (1995).
- This repo: `experiments/01-qaoa-maxcut-scaling` (circuits, GW warm start, uniform control), `experiments/26-register-allocation-coloring` (one-hot QUBO + warm start pattern), `docs/04-cross-experiment-findings.md` (§5 checklist, §6 next steps).
