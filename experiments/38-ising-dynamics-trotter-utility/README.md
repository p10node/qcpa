# Hamiltonian simulation on a laptop: Trotter error, entanglement growth, and the classical methods that answered IBM's utility experiment, at n ≤ 21

**Abstract.** Hamiltonian simulation is the application family with a live advantage claim (IBM's 127-qubit kicked-Ising "utility" experiment) and the family this repository had not touched. We measure, at sizes where the exact statevector is the referee, everything that claim rests on: the Trotter error of first- and second-order product formulas against exp(−iHT) on transverse-field Ising chains (n ≤ 16), the entanglement growth that sets the MPS cost (n ≤ 20), and on a 21-qubit heavy-hex patch the kicked-Ising circuit itself for θ_h ∈ [0.2, π/2] and 20 Floquet steps against an MPS (χ ≤ 128), our own sparse Pauli dynamics (δ ≥ 10⁻⁴, ≤ 10⁶ terms) and a depolarising "device" (exact density matrices at n = 8, Pauli trajectories at n = 21, ZNE by folding). Findings: (i) the first-order formula's error on Z-basis observables scales as dt² — the same as second order and 2× smaller at equal two-qubit count — because the two O(dt) half-step tilts vanish by time-reversal symmetry, while its infidelity scales as dt² vs dt⁴ as theory says; (ii) a noisy device's optimal Trotter step count is set by ≈ 1 expected error event (k* = 32 → 4 as p1 goes 0 → 10⁻²), and Richardson ZNE helps only in that regime; (iii) after 20 kicks at θ_h = 0.8 the half-cut entropy is 5.5 bits, χ₉₉ > 128, and SPD needs 10⁶ terms at δ = 10⁻⁴ — yet 643 terms (30 ms) give ⟨Z_b⟩ to 0.03, better than a simulated device with p2 = 10⁻² (0.13 ± 0.02, ZNE 0.08 ± 0.03) and better than any MPS up to χ = 128 (0.08, 15 s); a device with p2 = 10⁻³ reaches 0.017 ± 0.009, a 1.5-σ edge over the cheapest approximation; (iv) in the near-frozen regime (θ_h = 0.4) a single error flips a stored spin and the device is 10× worse than at θ_h = 0.8 while the classical methods are exact to 10⁻³. (v) One real job on IBM's `ibm_fez` (11 QPU seconds) lands between the two simulated noise levels: on ⟨Z_b⟩ after 20 kicks the raw error is 0.037 ± 0.015 (ZNE 0.016 ± 0.024), level with SPD, but the magnetisation decays at the calibrated CZ error rate (≈ 2–3 × 10⁻³ of signal per CZ) and is level with MPS χ = 64 — the single-site number is the flattering one. The exact statevector costs 2 s at 21 qubits; the approximations matter only because they scale, and the table says which one scales with what error.

## 1. Background & gap

Hamiltonian simulation is the application family with the most credible near-term advantage claim. IBM's "utility"
experiment (Kim et al., Nature 618, 500 (2023)) ran the kicked transverse-field Ising model — one Floquet step is a
layer of RZZ(−π/2) on every edge of the 127-qubit heavy-hex lattice followed by RX(θ_h) on every qubit — for up to
20 steps and reported single-site and weight-10/17 observables after zero-noise extrapolation, in a regime where the
exact statevector (2¹²⁷) is out of reach. Within weeks the numbers were reproduced classically: belief-propagation
tensor networks on the heavy-hex graph (Tindall, Fishman, Stoudenmire & Sels, PRX Quantum 5, 010308 (2024),
arXiv:2306.14887), sparse Pauli dynamics in the Heisenberg picture (Begušić & Chan, arXiv:2306.16372; Begušić, Gray
& Chan, Sci. Adv. 10, eadk4321 (2024), arXiv:2308.05077), projected entangled pair operators (Liao et al.,
arXiv:2308.03082), Pauli-path surrogates (Rudolph et al., arXiv:2308.09109), and Google's effective-quantum-volume
analysis (Kechedzhi et al., arXiv:2306.15970), with Anand, Temme, Kandala & Zaletel (arXiv:2306.17839) benchmarking
ZNE itself beyond the verifiable regime. The 2025–2026 position (IBM's advantage tracker with Algorithmiq and
Flatiron; the Fraunhofer re-assessment cited in `docs/01`) is that a dynamics claim stands only if the *best*
classical approximation (tensor network, Pauli propagation, Clifford perturbation) cannot match the device's error
at the same depth.

What is almost never shown is the complete picture at a size where everything can be checked exactly: the Trotter
error of the digital circuit against continuous-time evolution, the entanglement that sets the MPS cost, the number
of Pauli terms that sets the sparse-Pauli-dynamics cost, and the error of a noisy device with the *same* noise
channel on the *same* circuit — all as functions of depth and of θ_h, on the same heavy-hex patch. This repository
had no Hamiltonian-simulation experiment at all (`docs/04` §6 listed it as the main gap); 36 and 37 cover the two
other quantum-native benchmarks (random-circuit sampling, QEC). This folder closes the gap at 8–21 qubits, where the
exact statevector is the referee, and states what transfers to 127 qubits and what does not.

## 2. Problem formulation

**TFIM quench.** H = −J Σ_⟨ij⟩ Z_i Z_j − h Σ_i X_i on an open chain, J = h = 1 (the critical ratio), initial state
|0…0⟩ (all spins up in Z), evolved to time T. The exact reference is exp(−iHT)|0…0⟩ from
`scipy.sparse.linalg.expm_multiply` on the sparse Hamiltonian (n ≤ 16; 2¹⁶ × 2¹⁶ with 1.1 × 10⁶ non-zeros). Digital
evolution uses product formulas with step dt = T/k:

- first order U₁(dt) = [Π_i RX(−2h dt)] · [Π_⟨ij⟩ RZZ(−2J dt)] (ZZ layer first), global error O(dt) in operator norm;
- second order U₂(dt) = X(dt/2) · ZZ(dt) · X(dt/2) (Strang), global error O(dt²).

Because the first RZZ layer acts on an eigenstate of ΣZZ and U₁ᵏ = X(dt/2) U₂ᵏ X(−dt/2), the two formulas differ
only by a half X-step at either end of the evolution; whether that shows up in a Z-basis observable is one of the
questions measured here (Heyl, Hauke & Zoller, Sci. Adv. 5, eaau8342 (2019) showed that local observables are far
more robust to Trotter error than the state is).

**Kicked Ising (the utility circuit).** One Floquet step is U_F(θ_h) = [Π_i RX(θ_h)] · [Π_⟨ij⟩ RZZ(−π/2)] on the
heavy-hex graph: networkx `hexagonal_lattice_graph(1, 2)` with a qubit on every vertex and on every edge (21 qubits,
22 edges; degrees 2 and 3), qubits numbered in reverse Cuthill–McKee order so that qubit q is MPS site q and the
longest edge spans 5 sites. θ_h = 0 leaves |0…0⟩ invariant, θ_h = π/2 makes the step Clifford; the hard regime is in
between. There is no Trotter error by definition — the circuit *is* the model — so here the exact reference is the
statevector of the circuit (Aer, 2²¹ amplitudes).

**Observables.** ⟨Z_b⟩ on a bulk vertex qubit b (degree 3, minimum eccentricity), ⟨Z_b Z_c⟩ on one of its edges,
the magnetisation M = (1/n) Σ⟨Z_i⟩, the half-cut von Neumann entropy S_half (bits) at the middle MPS cut, and from
the same Schmidt spectrum the exact lower bound χ_ε = min{r : Σ_{i≤r} λ_i ≥ 1 − ε} on the bond dimension any MPS
needs at that cut to reach fidelity ≥ 1 − ε (Eckart–Young).

**Sparse Pauli dynamics (SPD).** The observable is propagated in the Heisenberg picture, O ← G†OG for the gates in
reverse order, as a sparse sum Σ c_W W(x, z) with W(x, z) = Π_q X_q^{x_q} Z_q^{z_q}. For a rotation G = exp(−iθ/2 P)
and a string W that anticommutes with P, G†WG = cos θ W − i sin θ W P; commuting strings are unchanged.
Coefficients with |c| < δ are dropped after every gate. On |0…0⟩ only x = 0 strings contribute, each +1. The
Clifford angle θ = ±π/2 is a relabelling with no growth, so the RZZ(−π/2) layers are free and only the RX(θ_h)
layers branch, with weight sin θ_h on the new term. Since every Floquet step is the same unitary, k conjugations by
one step give the observable after k steps, and one run yields the whole time series.

**Noise model and mitigation.** Depolarising noise after every gate, p1 after one-qubit gates and p2 = 10 p1 after
two-qubit gates (qcore's `depolarizing(p, k)`: ρ → (1 − p)ρ + p I/2ᵏ), no readout error (the quantities are
expectation values). Exact density matrices at n = 8; at n = 21 Pauli trajectories (a non-identity Pauli inserted
after a gate with probability p(1 − 4⁻ᵏ), uniform over the 4ᵏ − 1 choices, 150 trajectories per point, standard
errors reported). Zero-noise extrapolation by global unitary folding C → C(C†C)ᵏ at scales {1, 3, 5} with linear
and Richardson weights (density runs) and {1, 3} (trajectory runs).

**The laptop-scale utility comparison.** At fixed θ_h and depth, compare |Δ⟨Z_b⟩| of (i) the noisy device at
p1 ∈ {10⁻⁴, 10⁻³, 3·10⁻³}, (ii) an MPS at χ ∈ {16, 64}, (iii) SPD at δ ∈ {10⁻², 10⁻³}, all against the exact
statevector. The device "has utility" at that point only if (i) < min(ii, iii); the sizes are chosen so that (ii) and
(iii) are genuinely approximate (χ = 64 ≪ 2¹⁰, the middle-cut maximum at n = 21).

## 3. Method

| arm | what it is | where |
|---|---|---|
| `exact` | `expm_multiply` continuous-time state (chain, n ≤ 16); Aer statevector of the circuit (chain n ≤ 20, heavy-hex 21) | §5.1–5.3 |
| `trotter1`, `trotter2` | product-formula circuits on the qcore IR, k = 2…64 steps for T = 2 | §5.1 |
| `mps(χ)` | quimb `CircuitMPS`, max bond χ ∈ {4, 8, 16, 32, 64, 128}, cutoff 10⁻¹², fidelity and observables at steps 5, 10, 20 from one incremental run per χ | §5.3, §5.5 |
| `spd(δ)` | own vectorised numpy Heisenberg propagation (uint64 masks, `np.bitwise_count`, merge by `np.unique`), δ ∈ {10⁻¹, 10⁻², 10⁻³, 10⁻⁴}, budget 10⁶ terms or 60 s per run; once a δ exceeds the budget the smaller ones are skipped | §5.3, §5.5 |
| `density(p1)` | exact noisy evolution at n = 8 (subclass of qcore's density backend with experiment 34's kernels; equality with the stock backend asserted in tests) | §5.4 |
| `trajectories(p1)` | Pauli-trajectory Monte Carlo on Aer at n = 21, 150 trajectories, standard error over trajectories | §5.5 |
| `zne` | Richardson / linear extrapolation over folded circuits | §5.4, §5.5 |
| controls | p1 = 0 (Trotter error alone); θ_h = π/2 (Clifford: every method exact); the χ_ε lower bound (what any MPS must pay); the collapse flag of SPD (a δ at which every coefficient is dropped returns 0, which is an answer only by accident) | §5.2–5.5 |

Metrics: |Δ⟨Z_b⟩|, |ΔM|, |Δ⟨Z_bZ_c⟩| and 1 − F against the exact reference; fitted log–log slopes of the Trotter error
over the three smallest dt; S_half and χ_ε per step; MPS fidelity per χ and χ₉₉ = smallest χ with F ≥ 0.99; SPD term
count, peak term count, discarded squared weight and wall-clock per step; the noisy error per Trotter step count k,
its minimiser k*, and the ZNE shot-noise amplification Σ|w|; wall-clock of every arm for the 20-step 21-qubit circuit.
All values are exact expectation values (no shot noise) except the trajectory means, which carry standard errors.

## 4. Experimental setup

- **Hardware / software.** One Apple Silicon laptop (macOS-27.0.1-arm64-arm-64bit-Mach-O, Python 3.13.5), shared with other work during the run; qcore `aer` statevector backend (seed 0), quimb 1.15 `CircuitMPS`, scipy 1.18 `expm_multiply`, own numpy sparse Pauli dynamics and density kernels. Full run 22.6 min; `--quick` ≈ 15 s.
- **A. Trotter error (§5.1).** Chain n ∈ {8, 12, 16}, J = h = 1, T = 2, k ∈ {2, 4, 8, 16, 32, 64} steps (dt = 1 … 1/32), orders 1 and 2; reference exp(−iHT)|0⟩ (`expm_multiply`, 0.53 s at n = 16); slopes fitted on the three smallest dt.
- **B. Chain quench (§5.2).** n ∈ {16, 20}, second-order Trotter dt = 0.1 to T = 4 (40 steps); S_half, χ_ε (ε = 10⁻², 10⁻³), ⟨Z_mid⟩, M after every step; continuous-time reference at every step for n = 16 (one `expm_multiply` time grid, 2.0 s).
- **C. Kicked Ising (§5.3).** Heavy-hex patch `heavyhex21` (21 qubits = 10 vertex + 11 edge qubits, 22 edges, MPS bandwidth 3), bulk qubit 7, bulk edge (5, 7); θ_h ∈ {0.20, 0.40, 0.60, 0.80, 1.00, 1.20, π/2}, 20 Floquet steps (860 gates), exact statevector after every step; MPS χ ∈ {4, 8, 16, 32, 64, 128} recorded at steps [5, 10, 20]; SPD δ ∈ {0.1, 0.01, 0.001, 0.0001} on ⟨Z_b⟩ with a budget of 1,000,000 terms or 60 s per run.
- **D. Noise budget (§5.4).** Chain n = 8, T = 2, second order, k ∈ {2, 4, 8, 16, 32}, p1 ∈ {0, 0.0001, 0.0003, 0.001, 0.003, 0.01} with p2 = 10 p1, exact density matrices, ZNE over folding scales [1, 3, 5] (Richardson amplification Σ|w| = 3.50, linear 1.83).
- **E. Utility comparison (§5.5).** Same 21-qubit patch, θ_h ∈ {0.4, 0.8}, p1 ∈ {0.0001, 0.001} (p2 = 10 p1), 60 Pauli trajectories per (θ_h, p1) with the statevector snapshotted after steps [5, 10, 20] (one Aer run per trajectory; mid-circuit `save_statevector` is the one feature used outside the qcore IR), standard errors over trajectories; ZNE at θ_h = 0.8, p1 = 0.001, step 20, scales [1, 3], 40 trajectories for the folded circuit.
- **Seeds.** Everything except E is deterministic (exact linear algebra). E uses one trajectory seed; its uncertainty is the reported standard error, not a seed spread.

## 5. Results

### 5.1 Trotter error against exp(−iHT): the first-order formula is second order in the observable

Chain n = 16, J = h = 1, T = 2; exact ⟨Z_mid⟩ = 0.0965, M = 0.0580, ⟨Z_mid Z_mid+1⟩ = 0.5056. Both orders use the same number of RZZ gates per step; the second-order circuit has twice the RX layers.

| k | dt | RZZ gates | \|Δ⟨Z_mid⟩\| o1 | o2 | \|ΔM\| o1 | o2 | 1 − F o1 | o2 |
|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 30 | 0.052 | 0.535 | 0.137 | 0.397 | 1 | 1 |
| 4 | 0.5 | 60 | 0.053 | 0.149 | 0.026 | 0.105 | 0.89 | 0.446 |
| 8 | 0.25 | 120 | 0.014 | 0.03 | 0.006 | 0.02 | 0.256 | 0.035 |
| 16 | 0.125 | 240 | 0.003 | 0.007 | 0.002 | 0.005 | 0.056 | 0.002 |
| 32 | 0.0625 | 480 | 8.5e-4 | 0.002 | 4.0e-4 | 0.001 | 0.013 | 1.4e-4 |
| 64 | 0.03125 | 960 | 2.1e-4 | 4.3e-4 | 1.0e-4 | 2.8e-4 | 0.003 | 8.5e-6 |
| fitted slope (3 smallest dt) | | | **2.00** | **2.02** | | | **2.09** | **4.00** |

- The *state* behaves as the textbook says: infidelity ∝ dt^2.1 for the first-order formula and ∝ dt^4.0 for the second-order one (0.003 vs 8.5e-6 at k = 64).
- The *observable* does not: ⟨Z_mid⟩ and M converge as dt² for **both** formulas, and the first-order formula's error is 2.0× (Z) and 2.8× (M) *smaller* than the second-order one at equal dt, i.e. at equal two-qubit gate count. The reason is exact: U₁ᵏ = X(dt/2) U₂ᵏ X(−dt/2), so the first-order state is the second-order evolution of a product state tilted by h dt/2, read out through a second tilt. Both tilts are O(dt), but H, |0…0⟩ and Z are real, so the time-evolved state is real in the Z basis, ⟨Y⟩ = 0 and the first-order term of each tilt vanishes (the same time-reversal symmetry that makes ⟨Z(t)⟩ even in t); what is left is the cos(h dt) ≈ 1 − (h dt)²/2 of the readout tilt plus the second-order Trotter error with a different prefactor. This is the quantitative version of Heyl, Hauke & Zoller's observation that local observables are protected against Trotter error far better than the state is.
- n = 12 and n = 16 give identical errors to three digits at every dt (n = 8 differs in the third digit: exact ⟨Z_mid⟩ 0.0854 vs 0.0965): at T = 2 the Lieb–Robinson cone of the middle site has not reached the boundary of a 12-site chain, so the bulk numbers measured at n = 16 are the thermodynamic-limit numbers for this T. Cost of the reference: 0.00 s (n = 8), 0.02 s (12), 0.53 s (16); the k = 64 circuit statevector: 0.16 s.

### 5.2 Entanglement growth on the chain: what any MPS must pay

Second-order Trotter, dt = 0.1, n = 20 (n = 16 agrees to 0.02 bits at every step; the continuous-time reference and the Trotter error are from n = 16).

| t | S_half (bits) | χ_ε, ε = 10⁻² | χ_ε, ε = 10⁻³ | ⟨Z_mid⟩ Trotter | ⟨Z_mid⟩ exact | \|Δ\| | M |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.10 | 2 | 2 | 0.6646 | 0.6575 | 0.007 | 0.6560 |
| 1 | 0.59 | 2 | 2 | 0.3511 | 0.3433 | 0.008 | 0.3090 |
| 1.5 | 1.03 | 3 | 4 | 0.1875 | 0.1813 | 0.006 | 0.1400 |
| 2 | 1.48 | 4 | 6 | 0.1009 | 0.0965 | 0.004 | 0.0689 |
| 2.5 | 1.94 | 7 | 8 | 0.0538 | 0.0509 | 0.003 | 0.0311 |
| 3 | 2.39 | 9 | 14 | 0.0288 | 0.0269 | 0.002 | 0.0116 |
| 3.5 | 2.85 | 13 | 19 | 0.0154 | 0.0141 | 0.001 | 0.0061 |
| 4 | 3.30 | 20 | 29 | 0.0082 | 0.0066 | 7.2e-4 | 0.0027 |

- After the initial quadratic onset S_half grows linearly, 0.90 bits per unit time (Calabrese–Cardy), and the exact lower bound on the bond dimension doubles roughly every 0.7 time units: χ_{10⁻³} = 2, 6, 14, 29 at t = 1, 2, 3, 4. Extrapolating the last two doublings, χ_{10⁻³} passes 64 at t ≈ 5 and 1 000 at t ≈ 9 — on a 20-site chain, at which point the statevector (2²⁰) is cheaper than the MPS. No finite-size saturation is visible yet (n = 16 vs 20).
- The Trotter error of dt = 0.1 is at most 8.4e-03 (at t ≈ 1) and shrinks with the observable; by t = 4 ⟨Z_mid⟩ has relaxed to 0.0066 and the magnetisation to 0.0014.
- Cost: 40 statevectors at n = 20 took 74 s under load (≈ 1.9 s each); the 41-point continuous-time reference at n = 16 took 2.0 s in one `expm_multiply` call.

### 5.3 The kicked-Ising circuit on 21 heavy-hex qubits: exact, MPS and sparse Pauli dynamics versus θ_h

Exact statevector after every step (860 gates for 20 steps, 0.7–1.8 s). χ₉₉ = smallest χ ≤ 128 with F ≥ 0.99. SPD columns are for ⟨Z_b⟩ after 20 steps.

| θ_h | ⟨Z_b⟩ @20 | S_half @5 / 10 / 20 | χ_{10⁻³} @20 | χ₉₉ @5 / 10 / 20 | MPS F @20, χ = 64 / 128 | \|Δ⟨Z_b⟩\| @20, χ = 64 / 128 | SPD peak terms, δ = 10⁻³ | SPD \|Δ⟨Z_b⟩\| @20, δ = 10⁻³ | SPD peak terms, δ = 10⁻⁴ |
|---|---|---|---|---|---|---|---|---|---|
| 0.2 | +0.9793 | 0.04 / 0.14 / 0.21 | 5 | 4 / 4 / 8 | 1.000 / 1.000 | 5.2e-8 / 2.2e-8 | 187 | 1.8e-4 | 2,170 |
| 0.4 | +0.9015 | 0.39 / 0.70 / 0.79 | 23 | 8 / 16 / 32 | 1.000 / 1.000 | 5.5e-4 / 7.2e-5 | 1,617 | 0.006 | 42,955 |
| 0.6 | +0.7040 | 1.24 / 1.73 / 1.85 | 150 | 16 / 64 / 128 | 0.974 / 0.992 | 0.023 / 0.007 | 5,883 | 0.019 | 306,367 |
| 0.8 | +0.2481 | 2.62 / 4.02 / 5.48 | 661 | 64 / >128 / >128 | 0.637 / 0.784 | 0.163 / 0.084 | 25,593 | 0.044 | 1,026,901 (budget at step 9) |
| 1.0 | +0.0007 | 4.27 / 6.81 / 8.56 | 967 | 128 / >128 / >128 | 0.099 / 0.203 | 0.143 / 0.062 | 57,942 | 0.014 | 1,019,159 (budget at step 7) |
| 1.2 | +0.0011 | 6.08 / 8.56 / 9.47 | 1010 | >128 / >128 / >128 | 0.002 / 0.010 | 0.047 / 0.011 | 84,749 | 0.001 | 1,068,721 (budget at step 7) |
| π/2 | -0.0000 | 8.00 / 2.00 / 2.00 | 4 | >128 / >128 / >128 | 0.000 / 0.000 | 3.8e-8 / 9.6e-4 | 1 | 1.3e-15 | 1 |

- **Entanglement decides the MPS.** S_half after 20 kicks rises from 0.21 bits at θ_h = 0.2 to 9.47 of the maximal 10 bits at θ_h = 1.2; χ₉₉ after 20 steps is 8, 32, 128 for θ_h = 0.2, 0.4, 0.6 and beyond 128 from θ_h = 0.8 on, where even χ = 128 (15 s) has F = 0.78 and misses ⟨Z_b⟩ by 0.084. At θ_h = 0.8 the fidelity of χ = 64 falls 0.999 → 0.887 → 0.637 over steps 5 → 10 → 20. The Clifford point θ_h = π/2 is the extreme case: S_half oscillates 8 → 2 → 2 bits and every truncated MPS has F ≈ 0, yet ⟨Z_b⟩ = 0 exactly is reproduced by all of them.
- **Sparse Pauli dynamics pays in terms, not in entanglement.** The RZZ(−π/2) layers are Clifford and free; only the RX(θ_h) layers branch, with weight sin θ_h. Peak term counts at δ = 10⁻³ grow 187 → 1,617 → 5,883 → 25,593 → 57,942 → 84,749 for θ_h = 0.2 … 1.2, and δ = 10⁻⁴ exceeds the 10⁶-term budget by step 9, 7, 7 at θ_h = 0.8, 1.0, 1.2. Yet the *error* on ⟨Z_b⟩ at δ = 10⁻³ stays at 0.044 (θ_h = 0.8) and 0.014 (1.0) in 0.4 s, and δ = 10⁻² with 643 terms is as good (0.031) — the truncation errors are not monotone in δ, so a δ-convergence check is mandatory before trusting one δ.
- **The observable can be right while the state is wrong.** For θ_h ≥ 1.0 the exact ⟨Z_b⟩ relaxes to 0.0007 (0.0011 at 1.2) and SPD *collapses*: every coefficient falls below δ (δ = 10⁻² at step 17 for θ_h = 1.0, δ = 10⁻³ at step 18 for 1.2) and the estimator returns exactly 0, which is numerically "right" to 10⁻³ for the wrong reason; likewise an MPS with F < 0.01 has \|Δ⟨Z_b⟩\| = 0.047 at θ_h = 1.2 but misses the magnetisation by 0.13. The `collapsed_at_step` flag and the fidelity are reported for that reason; a single-site observable in the scrambled regime is not a benchmark of anything.
- **Discarded weight is a poor error proxy.** The cumulative squared weight dropped by δ = 10⁻³ at θ_h = 0.8 is 0.74 of the observable's unit norm, while the error is 0.044: most dropped strings would have ended with X or Y support and contributed nothing on |0…0⟩. The exact comparison, not the diagnostic, is what certifies an SPD number — and the exact comparison exists only at these sizes.

### 5.4 Noise budget: how many Trotter steps a noisy device should take

Chain n = 8, T = 2, second order; exact continuous-time ⟨Z_mid⟩ = 0.0854. Cells: \|Δ⟨Z_mid⟩\| of the raw noisy expectation value (expected number of depolarising events in the circuit in brackets). k* = step count with the smallest error.

| p1 (p2 = 10 p1) | k = 2 | k = 4 | k = 8 | k = 16 | k = 32 | k* raw | best raw | k* ZNE-R | best ZNE-R |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.524 (0.0) | 0.149 (0.0) | 0.029 (0.0) | 0.007 (0.0) | 0.002 (0.0) | 32 | 0.002 | 32 | 0.002 |
| 0.0001 | 0.522 (0.0) | 0.145 (0.0) | 0.026 (0.1) | 5.9e-4 (0.1) | 0.01 (0.3) | 16 | 5.9e-4 | 32 | 0.001 |
| 0.0003 | 0.517 (0.1) | 0.138 (0.1) | 0.018 (0.2) | 0.011 (0.4) | 0.029 (0.8) | 16 | 0.011 | 16 | 0.005 |
| 0.001 | 0.499 (0.2) | 0.114 (0.3) | 0.004 (0.7) | 0.04 (1.4) | 0.066 (2.8) | 8 | 0.004 | 16 | 0.015 |
| 0.003 | 0.454 (0.5) | 0.058 (1.0) | 0.046 (2.1) | 0.076 (4.1) | 0.086 (8.3) | 8 | 0.046 | 8 | 0.018 |
| 0.01 | 0.328 (1.7) | 0.041 (3.4) | 0.084 (6.9) | 0.086 (13.8) | 0.085 (27.5) | 4 | 0.041 | 4 | 0.006 |

- With p1 = 0 the error is pure Trotter error and falls monotonically (0.524 → 0.002). With noise, every curve turns around: k* drops from 32 to 16 (p1 = 10⁻⁴, 3·10⁻⁴), 8 (10⁻³, 3·10⁻³) and 4 (10⁻²). The turning point sits near **one expected error event**: at p1 = 10⁻³ the k = 8 circuit expects 0.69 events and errs by 0.004; k = 32 expects 2.8 and errs by 0.066, worse than k = 4. Beyond ≈ 3 events the signal is gone and the error saturates at \|⟨Z_mid⟩\| = 0.085 itself (p1 = 10⁻², k ≥ 8).
- Two of the best raw cells are *below* the noiseless Trotter error at the same k (p1 = 10⁻⁴, k = 16: 5.9e-4 vs 0.007; p1 = 10⁻³, k = 8: 0.004 vs 0.029). That is a cancellation — the Trotter bias is positive (raw +0.1149 vs exact 0.0854) and depolarising shrinks the value toward 0 — not an improvement; it would flip sign for an observable with the opposite bias.
- Richardson ZNE over scales [1, 3, 5] (amplification 3.5× on shot noise, not applicable here since the values are exact) removes most of the noise error while ≤ 1 event is expected: p1 = 10⁻⁴ gets back to the Trotter curve at every k (best 0.001 at k = 32 vs noiseless 0.002), p1 = 3·10⁻⁴ to 0.005. At p1 = 10⁻³ the mitigated best (0.015, k = 16) is *worse* than the raw cancellation at k = 8, and at p1 ≥ 3·10⁻³ the extrapolation is from circuits with 2–28 events, where the single good cell (p1 = 10⁻², k = 4: 0.006) is luck — the linear weights give 0.037 at the same point.

### 5.5 The laptop-scale utility comparison: noisy device vs MPS vs sparse Pauli dynamics at 21 qubits

\|Δ⟨Z_b⟩\| against the exact statevector; device = 60 Pauli trajectories (± standard error); ZNE = Richardson over scales [1, 3] with 40 trajectories for the folded circuit. MPS and SPD errors are the exact-arithmetic numbers from §5.3 (figure `utility_plot.png`; the plot floors at 10⁻⁵).

| θ_h | step | ⟨Z_b⟩ exact | device p1 = 10⁻⁴ | device p1 = 10⁻³ | ZNE, p1 = 10⁻³ | MPS χ = 16 | MPS χ = 64 | SPD δ = 10⁻² | SPD δ = 10⁻³ |
|---|---|---|---|---|---|---|---|---|---|
| 0.4 | 5 | +0.9185 | 0.000 ± 0.000 | 0.343 ± 0.089 | – | 5.7e-5 | 6.4e-10 | 9.0e-5 | 9.0e-5 |
| 0.4 | 10 | +0.9083 | 0.000 ± 0.000 | 0.381 ± 0.089 | – | 0.002 | 9.1e-6 | 0.005 | 0.002 |
| 0.4 | 20 | +0.9015 | 0.004 ± 0.003 | 0.557 ± 0.097 | – | 0.014 | 5.5e-4 | 0.011 | 0.006 |
| 0.8 | 5 | +0.4686 | 0.004 ± 0.004 | 0.050 ± 0.019 | – | 0.041 | 5.7e-4 | 0.006 | 0.005 |
| 0.8 | 10 | +0.3899 | 0.015 ± 0.009 | 0.111 ± 0.022 | – | 0.2 | 0.052 | 0.022 | 0.028 |
| 0.8 | 20 | +0.2481 | 0.017 ± 0.009 | 0.133 ± 0.017 | 0.081 ± 0.025 | 0.382 | 0.163 | 0.031 | 0.044 |

- **θ_h = 0.8, 20 steps — the headline cell.** A device with p2 = 10⁻² misses ⟨Z_b⟩ = 0.248 by 0.133 ± 0.017 (its raw value 0.115 has lost half the signal to ≈ 7 Pauli events per run). That is *better than an MPS at χ = 64* (0.163, F = 0.64) — the Zhou–Stoudenmire–Waintal comparison IBM's experiment was framed against — but **worse than sparse Pauli dynamics by 3–4×** (0.031 with 643 terms in 26 ms; 0.044 with 25,593 terms in 0.4 s), and the exact answer costs 1.8 s. ZNE brings the device to 0.081 ± 0.025 (the scale-3 circuit retains ⟨Z_b⟩ = 0.010, almost no signal, so the extrapolation is steep), still behind SPD. Only a device with p2 = 10⁻³ (0.017 ± 0.009) edges every classical *approximation* tested, and the margin over SPD δ = 10⁻² (0.031) is 1.6 standard errors — not a result, a hint of where the crossing would be.
- **θ_h = 0.4 — the frozen regime is the device's worst case in absolute error.** The spins barely move (⟨Z_b⟩ ≈ 0.90–0.92), the classical methods are essentially exact (MPS χ = 64: 5.5e-4; SPD: 0.006), and a single X or Y error inside the bulk qubit's light cone flips a nearly frozen spin by ≈ 1.8 and stays: at p1 = 10⁻³ the device errs by 0.34 ± 0.09 already after 5 steps and 0.56 after 20 (bimodal trajectories, hence the large standard error), ten times worse than at θ_h = 0.8 where the scrambling dynamics dilute an error instead of storing it. At p1 = 10⁻⁴ the device reaches 0.004 ± 0.003 after 20 steps, level with SPD and below MPS χ = 16 — but nobody needs a quantum computer for ⟨Z_b⟩ = 0.90 ± 0.01 when χ = 64 gives it to 5·10⁻⁴.
- **Depth is the device's enemy and the classical methods' too, at different rates.** From step 5 to 20 at θ_h = 0.8 the device's error at p1 = 10⁻³ grows 0.050 → 0.133 (2.6×), the MPS χ = 64 error 5.7e-4 → 0.163 (280×), SPD δ = 10⁻³ 0.005 → 0.044 (9×). The MPS is the arm that loses the race with depth here; SPD's error grows slower than the device's.

### 5.6 Wall-clock, 21 qubits, θ_h = 0.8, 20 Floquet steps

| arm | result | time |
|---|---|---|
| exact statevector (Aer) | exact | 1.8 s |
| MPS χ = 64 (quimb) | \|Δ⟨Z_b⟩\| = 0.163, F = 0.64 | 3.8 s |
| MPS χ = 128 | 0.084, F = 0.78 | 15.4 s |
| SPD δ = 10⁻² | 0.031 (643 terms) | 26 ms |
| SPD δ = 10⁻³ | 0.044 (25,593 terms) | 0.4 s |
| SPD δ = 10⁻⁴ | budget of 10⁶ terms hit at step 9 | 3.4 s |
| noisy device, 60 trajectories × 3 depths (simulated) | 0.133 ± 0.017 | 85 s |

At 21 qubits the exact statevector is the cheapest *and* the only exact arm; the approximations only matter because they are the ones that scale to 127 qubits, and this table says which of them scales with what error.

### 5.7 Checklist (`docs/04` §5) before the discussion

1. *Strongest classical method.* Exact: `expm_multiply` for the continuous-time quench, the statevector for the circuits, at every size used. Approximate: MPS to χ = 128 and SPD to δ = 10⁻⁴ / 10⁶ terms, i.e. both families that answered the utility paper, each with its cost reported; belief-propagation TNs and PEPO were not implemented (§6).
2. *Proxy vs real objective.* The single-site ⟨Z_b⟩ is a proxy for "simulating the dynamics"; §5.3 shows methods with F ≈ 0 or a collapsed Pauli sum reproducing it, so fidelity, the magnetisation and the collapse flag are reported next to it.
3. *Feasibility.* Not applicable (no encoding).
4. *Inherited inputs.* The heavy-hex numbering (RCM) is a classical pre-processing step that fixes the MPS bandwidth at 3; a worse ordering would make every MPS number worse. The exact reference is available only because n ≤ 21.
5. *Lossy pre-processing.* None.
6. *Simulability.* Everything is classically simulable by construction (n ≤ 21); the simulated "device" has a known noise model and the one real device run (§5.8) is compared against the same exact state. The claims are about error-vs-cost curves; the hardware numbers are one job's.
7. *Seeds, CIs, structure-removing control.* Sections A–D are exact; E carries standard errors over 60 trajectories (one seed). Controls: p1 = 0 (Trotter error alone), θ_h = π/2 (Clifford, every method exact), θ_h = 0.2 (near-trivial dynamics).
8. *Equal budget.* The device, MPS and SPD are compared at stated costs (§5.6) rather than an equalised one; SPD at 30 ms already beats the p2 = 10⁻² device.
9. *Structural claims.* The dt² scaling of the first-order formula is derived (§5.1) and measured at three sizes; the frozen-vs-scrambled error asymmetry (§5.5) is measured at two θ_h only.
10. *Classical exact-size limit.* Statevector n ≤ 29 on this laptop (experiment 36); `expm_multiply` n ≤ 16 here (n = 20 would need a matrix-free operator); MPS χ = 128 at 21 qubits 15 s; SPD 10⁶ terms ≈ 1 GB of masks and coefficients.

### 5.8 One real run: `ibm_fez`, 2026-10-04

Job `db1408jid5ic73eqjq2g` on `ibm_fez` (Heron r2, 156 qubits), submitted by the repository owner from the Open Plan: the eight circuits of
`scripts/hardware_run_ibm.py` (θ_h ∈ {0.4, 0.8} × {5, 10, 20} steps + the scale-3 folded 20-step circuit per θ_h), 4,000 shots each,
one `SamplerV2` job, **no** dynamical decoupling, twirling or readout mitigation (the raw device, like the simulated one). Cost: **11 QPU
seconds** of the 600 s monthly allowance (600 → 589), 714 s wall of which ≈ 700 s queue. Layout: a perfect embedding on physical qubits
[145, 146, 144, 147, 143, 137, 136, 127, 123, 128, 126, 124, 129, 125, 118, 117, 109, 105, 108, 106, 107] (0 SWAPs; one CZ per RZZ(−π/2): 110, 220, 440 CZ, two-qubit depth
24, 39, 69; folded 1,320 CZ). Calibration at run time on the 88 CZ pairs and 21 qubits of the patch:
median CZ error 2.4e-03 (max 1.0e-02), median readout error 0.8 % (max 5.7 %), T1 130 µs, T2 91 µs.
Standard errors are shot noise (√((1 − ⟨Z⟩²)/4 000)); exact values are the statevector of §5.3; "sim" = the simulated device of §5.5 at
p2 = 10⁻³ / 10⁻²; MPS = χ = 64 from §5.3. Full counts, calibration and job metadata: `results/hardware/ibm_ibm_fez_db1408jid5ic73eqjq2g.json`.

| θ_h | step | CZ | ⟨Z_b⟩ exact | ⟨Z_b⟩ ibm_fez | \|Δ⟨Z_b⟩\| | M device vs exact (\|Δ\|) | ⟨Z_bZ_c⟩ device vs exact (\|Δ\|) | sim \|Δ⟨Z_b⟩\| p2 = 10⁻³ / 10⁻² | MPS χ = 64 \|Δ⟨Z_b⟩\| / \|ΔM\| |
|---|---|---|---|---|---|---|---|---|---|
| 0.4 | 5 | 110 | +0.918 | +0.768 ± 0.010 | **0.150** | +0.798 vs +0.909 (0.111) | +0.721 vs +0.874 (0.153) | 0.000 / 0.343 | 0.000 / 0.000 |
| 0.4 | 10 | 220 | +0.908 | +0.753 ± 0.010 | **0.155** | +0.655 vs +0.865 (0.211) | +0.687 vs +0.877 (0.190) | 0.000 / 0.381 | 0.000 / 0.000 |
| 0.4 | 20 | 440 | +0.901 | +0.683 ± 0.012 | **0.218** | +0.423 vs +0.830 (0.406) | +0.625 vs +0.878 (0.252) | 0.004 / 0.557 | 0.001 / 0.001 |
| 0.8 | 5 | 110 | +0.469 | +0.420 ± 0.014 | **0.049** | +0.384 vs +0.459 (0.075) | +0.370 vs +0.466 (0.096) | 0.004 / 0.050 | 0.001 / 0.001 |
| 0.8 | 10 | 220 | +0.390 | +0.290 ± 0.015 | **0.100** | +0.213 vs +0.318 (0.104) | +0.337 vs +0.468 (0.131) | 0.015 / 0.111 | 0.052 / 0.047 |
| 0.8 | 20 | 440 | +0.248 | +0.211 ± 0.015 | **0.037** | +0.090 vs +0.240 (0.150) | +0.233 vs +0.391 (0.159) | 0.017 / 0.133 | 0.163 / 0.146 |

Two-point ZNE at step 20 (scales 1, 3; folded circuit values ⟨Z_b⟩ = +0.105 at θ_h = 0.8, +0.474 at 0.4):
θ_h = 0.8 → **+0.264 ± 0.024** (exact +0.248, \|Δ\| = 0.016); θ_h = 0.4 → +0.788 ± 0.019 (exact +0.901, \|Δ\| = 0.113).

- **The device lands where the calibration said it would.** At θ_h = 0.8 the raw ⟨Z_b⟩ error is 0.049 and 0.100 after 5 and 10 steps, on top of the p2 = 10⁻² simulation (0.050, 0.111) rather than the p2 = 10⁻³ one — an effective error ≈ 4× the median calibrated CZ error, which is what the max-error edges (10⁻²), one-qubit gates and 0.8–5.7 % readout add up to. The magnetisation, averaged over all 21 qubits, decays as M_device/M_exact = 0.84, 0.67, 0.37 at 5, 10, 20 steps, i.e. exp(−γk) with γ = 0.036, 0.040, 0.049 per step = 1.6e-03, 1.8e-03, 2.2e-03 per CZ — within a factor 1.4 of the calibrated median CZ error (2.4e-03). That single number, ≈ 2–3 × 10⁻³ of signal lost per CZ, is the hardware fact this experiment was after.
- **The 20-step ⟨Z_b⟩ cell is a favourable qubit, exactly the artefact §5.3 warned about.** The raw error 0.037 ± 0.015 is *smaller* than at 10 steps (0.100) and retains 85% of the exact value while the magnetisation retains 37% and the bulk-edge correlator 59%. Read on ⟨Z_b⟩ alone the device "ties" sparse Pauli dynamics (0.031 / 0.044) and beats every MPS (0.084 at χ = 128); read on M it is level with χ = 64 (0.146) and twice as bad as χ = 128 (0.072); read on ⟨Z_bZ_c⟩ it is worse than both (0.110, 0.066). The ordering of §5.5 therefore depends on the observable, and a single-site number on one good qubit is the most flattering choice available.
- **ZNE works as advertised in the regime of §5.4 and no further.** Folding triples the CZ count to 1,320 and the folded ⟨Z_b⟩ keeps 43% of the exact value, so the two-point extrapolation still has signal to work with: +0.264 ± 0.024 is within one standard error of the exact +0.248, matching the simulated p2 = 10⁻³ device (0.017) and beating SPD on this observable at 1 σ. The same extrapolation on M would start from +0.090 and +0.027 (exact +0.240) and give +0.121: half of the signal is still missing after mitigation.
- **The frozen regime is the device's worst case, as predicted.** At θ_h = 0.4 (exact ⟨Z_b⟩ ≈ 0.90–0.92) the raw errors are 0.15, 0.15, 0.22 on ⟨Z_b⟩ and 0.11, 0.21, 0.41 on M — two orders of magnitude above MPS χ = 64 (5.5e-04) and SPD (0.006); ZNE recovers only to 0.11. The real device sits between the two simulated noise levels here too (p2 = 10⁻³: 0.004; p2 = 10⁻²: 0.56).
- **What this run does and does not establish.** One job, one calibration, no mitigation beyond folding, shot noise 0.01–0.016; the simulated depolarising device bracketed every real number, so the §5.4–§5.5 machinery is a usable predictor for this class of circuit. Nothing here is a utility claim — the exact answer costs 1.8 s — but the device-side numbers now exist and the hardware comparison the repository lacked (`docs/04` §6) has been made, for 11 QPU seconds.


**Two more jobs (2026-10-05, 11 QPU seconds each).** The same eight circuits with XY4 dynamical decoupling on `ibm_fez`
(job `db1a6o3id5ic73eqs89g`) and raw on `ibm_marrakesh` (job `db1ag83id5ic73eqsku0`; median CZ error 2.4e-03, readout 1.1 % on its patch,
physical qubits 7–35). Columns: \|Δ⟨Z_b⟩\| and the magnetisation retention M_device/M_exact.

| θ_h | step | fez raw (04 Oct) | M ret. | fez + XY4 DD | M ret. | marrakesh raw | M ret. |
|---|---|---|---|---|---|---|---|
| 0.4 | 5 | 0.150 ± 0.010 | 0.88 | 0.209 ± 0.011 | 0.82 | 0.091 ± 0.009 | 0.87 |
| 0.4 | 10 | 0.155 ± 0.010 | 0.76 | 0.225 ± 0.012 | 0.67 | 0.123 ± 0.010 | 0.75 |
| 0.4 | 20 | 0.218 ± 0.012 | 0.51 | 0.302 ± 0.013 | 0.46 | 0.210 ± 0.011 | 0.51 |
| 0.8 | 5 | 0.049 ± 0.014 | 0.84 | 0.083 ± 0.015 | 0.67 | 0.067 ± 0.014 | 0.81 |
| 0.8 | 10 | 0.100 ± 0.015 | 0.67 | 0.133 ± 0.015 | 0.48 | 0.105 ± 0.015 | 0.62 |
| 0.8 | 20 | 0.037 ± 0.015 | 0.37 | 0.086 ± 0.016 | 0.39 | 0.055 ± 0.016 | 0.43 |

ZNE (scales 1, 3) at step 20, θ_h = 0.8: fez raw 0.016 ± 0.024, fez DD 0.046 ± 0.025, marrakesh 0.008 ± 0.025.

- **Dynamical decoupling hurts here.** Every cell is worse with XY4 than raw (⟨Z_b⟩ error 0.08–0.30 vs 0.04–0.22; magnetisation
  retention at θ_h = 0.8 after 5 steps 0.67 vs 0.84): the circuit has no idle gaps — every qubit is busy in every layer — so the
  inserted X/Y pulses add one-qubit error without anything to decouple. DD is a tool for sparse circuits, not for a dense
  Floquet brickwork; the two runs are also a day apart (readout 1.0 % vs 0.8 %, T2 85 vs 91 µs), so part of the gap is drift.
- **A second device reproduces the first.** `ibm_marrakesh` tracks `ibm_fez` within 1–2 standard errors at θ_h = 0.8
  (0.067/0.105/0.055 vs 0.049/0.100/0.037; magnetisation retention 0.81/0.62/0.43 vs 0.84/0.67/0.37) and is better at θ_h = 0.4
  (0.09/0.12/0.21 vs 0.15/0.15/0.22). Its ZNE value at step 20, +0.256 ± 0.025, is the closest any device number here gets to the exact
  +0.248. The "favourable qubit" reading of the 20-step cell holds on both devices: ⟨Z_b⟩ retains 78–85 % while M retains 37–43 %.

## 6. Discussion & limitations

- **What transfers to 127 qubits and what does not.** The *shapes* transfer: entanglement growth with θ_h and depth (hence MPS cost), Pauli-term growth with sin θ_h (hence SPD cost), and the device error growing with expected events. The *verdict* does not: at 21 qubits an exact statevector costs 2 s, so no approximation is needed. The laptop version of the utility argument is the cell (θ_h = 0.8, step 20) in §5.5, and there the ordering is device p2 = 10⁻³ (0.017 ± 0.009) < SPD (0.03, 30 ms) < ZNE'd device p2 = 10⁻² (0.08 ± 0.03) ≈ MPS χ = 128 (0.08, 15 s) < device p2 = 10⁻² (0.13 ± 0.02) < MPS χ = 64 (0.16) < MPS χ = 16 (0.38). Framed against MPS the device "wins"; framed against sparse Pauli dynamics it does not — which is exactly how the 2023 exchange went, now with every number checked against the exact state.
- **Trotter error is the cheapest problem.** With h dt = 1/16 the digital error on ⟨Z⟩ is 10⁻³ and the first-order formula, half the one-qubit depth of the second-order one, is twice as accurate per two-qubit gate for Z-basis observables of a real Hamiltonian from a real product state (§5.1). The expensive problem is noise: the optimal number of steps for a fixed T is set by ≈ 1 expected error event (§5.4), so a device with p2 = 10⁻² cannot afford more than ~100 two-qubit gates in the light cone of the observable, whatever the Trotter order.
- **ZNE is an estimator, not a cure.** Richardson over three scales recovers the noiseless curve while ≤ 1 event is expected and extrapolates noise when more are (§5.4); at 21 qubits the two-point version halves the device's error at 1.5× the standard error (§5.5). Nothing here used probabilistic error amplification or pulse stretching, which is what the utility paper did; the folding model is a lower bound on what a calibrated device can do.
- **Limitations.** Simulated noise is depolarising only (no coherent errors, crosstalk, T1/T2 or readout), yet it bracketed the one real run (§5.8); that run is a single job at one calibration with raw readout; one trajectory seed; 60 trajectories (standard errors 0.01–0.1); 21 qubits is two hexagons, and the bulk qubit's light cone wraps the patch after ≈ 4 steps, so the 20-step numbers include boundary effects a 127-qubit device would not have at the same step; MPS with the RCM snake only (no belief-propagation TN, PEPS/PEPO or heavy-hex tree tensor network, which are the methods that actually reproduced the 127-qubit numbers); SPD without the Clifford-perturbation or "LOWESA" surrogates; ZNE at 21 qubits only at one (θ_h, p1, step). The continuous-time reference stops at n = 16 (sparse matrix); a matrix-free operator would extend it. One laptop under load: times are indicative.
- **Next.** The hardware run happened (§5.8, 11 QPU seconds); the follow-ups are a second job with XY4 dynamical decoupling and measurement twirling (`--dd`), the magnetisation and a weight-10 string as the observables ZNE is applied to, and a repeat on `ibm_marrakesh` to see whether the favourable-qubit effect is layout-specific. On the classical side: a belief-propagation TN arm on the heavy-hex graph (Tindall et al.) at 21 qubits to see whether it beats SPD where the exact answer is known; the magnetisation and a weight-10 string as observables; SPD with per-step adaptive δ.

## 7. Reproduce

```
cd experiments/38-ising-dynamics-trotter-utility
uv sync
uv run pytest -q                 # 17 tests, ≈ 15 s: Pauli algebra vs dense matrices, Heisenberg = statevector,
                                 # Clifford point = 1 term, Trotter orders vs expm, MPS exact at full χ, heavy-hex
                                 # shape, fast density = stock density, trajectories = depolarising channel,
                                 # folding/ZNE weights, Schmidt helpers, multi-depth trajectories = density, --quick smoke run
uv run python run.py --quick     # 12-qubit patch, 8 steps, 40 trajectories per point (the smoke test passes --n-traj 8): ≈ 15 s
uv run python run.py --resume    # continue a full run from <out>/partial.json after an interruption (sections are checkpointed)
uv run python run.py             # full run: ≈ 23 min on a loaded laptop (A+B ≈ 2 min, C ≈ 8 min, D < 1 min, E ≈ 12 min of which the folded ZNE circuits are 6)
uv run python run.py --replot    # redraw the figures from results/results.json
```

Options: `--backend {aer,numpy,qulacs,…}` (statevector arm), `--n-traj N`, `--spd-time-limit S`, `--seed`.

Hardware: `scripts/hardware_run_ibm.py` runs the θ_h ∈ {0.4, 0.8} × {5, 10, 20}-step circuits plus a folded copy for ZNE
on an IBM device in one Sampler job (credentials from `QISKIT_IBM_TOKEN`; see `docs/05` §3). Dry-run on `ibm_fez`,
2026-10-04: perfect layout on physical qubits 105–147, 0 SWAPs, 1 CZ per RZZ(−π/2) (440 CZ, two-qubit depth 69 for
20 steps; 1 320 CZ folded), median two-qubit error 2.4 × 10⁻³ and readout error 0.8 % on the patch
(`results/hardware/dry_run.json`). Submitted by the owner on 2026-10-04 as job `db1408jid5ic73eqjq2g` and on 2026-10-05 with `--dd` and on `ibm_marrakesh` (§5.8); `--job <id>` re-analyses a
finished job read-only, `--dd` enables XY4 dynamical decoupling, `--replot` overlays every finished `results/hardware/ibm_*.json` on `utility_plot.png` (three device records now).

Outputs: `results/results.json` (config, every section's records, headline), `results/run.log`,
`results/trotter_error.png`, `results/entanglement_growth.png`, `results/classical_cost_vs_theta.png`,
`results/noise_vs_trotter.png`, `results/utility_plot.png`.

## References

- Y. Kim et al., "Evidence for the utility of quantum computing before fault tolerance", Nature 618, 500–505 (2023).
- J. Tindall, M. Fishman, E. M. Stoudenmire, D. Sels, "Efficient tensor network simulation of IBM's Eagle kicked Ising experiment", PRX Quantum 5, 010308 (2024), arXiv:2306.14887.
- T. Begušić, G. K.-L. Chan, "Fast classical simulation of evidence for the utility of quantum computing before fault tolerance", arXiv:2306.16372 (2023).
- T. Begušić, J. Gray, G. K.-L. Chan, "Fast and converged classical simulations of evidence for the utility of quantum computation", Sci. Adv. 10, eadk4321 (2024), arXiv:2308.05077.
- K. Kechedzhi et al., "Effective quantum volume, fidelity and computational cost of noisy quantum processing experiments", Future Gener. Comput. Syst. 153, 431 (2024), arXiv:2306.15970.
- S. Anand, K. Temme, A. Kandala, M. Zaletel, "Classical benchmarking of zero noise extrapolation beyond the exactly-verifiable regime", arXiv:2306.17839 (2023).
- H.-J. Liao et al., "Simulation of IBM's kicked Ising experiment with projected entangled pair operator", arXiv:2308.03082 (2023).
- M. S. Rudolph et al., "Classical surrogate simulation of quantum systems with LOWESA", arXiv:2308.09109 (2023).
- S. Patra et al., "Efficient tensor network simulation of IBM's largest quantum processors", Phys. Rev. Research 6, 013326 (2024), arXiv:2309.15642.
- Y. Zhou, E. M. Stoudenmire, X. Waintal, "What limits the simulation of quantum computers?", PRX 10, 041038 (2020).
- A. M. Childs, Y. Su, M. C. Tran, N. Wiebe, S. Zhu, "Theory of Trotter error with commutator scaling", PRX 11, 011020 (2021).
- M. Heyl, P. Hauke, P. Zoller, "Quantum localization bounds Trotter errors in digital quantum simulation", Sci. Adv. 5, eaau8342 (2019).
- P. Calabrese, J. Cardy, "Evolution of entanglement entropy in one-dimensional systems", J. Stat. Mech. (2005) P04010.
- E. H. Lieb, D. W. Robinson, "The finite group velocity of quantum spin systems", Commun. Math. Phys. 28, 251 (1972).
- K. Temme, S. Bravyi, J. M. Gambetta, "Error mitigation for short-depth quantum circuits", PRL 119, 180509 (2017); T. Giurgica-Tiron et al., "Digital zero noise extrapolation for quantum error mitigation", arXiv:2005.10921 (2020).
- J. Gray, "quimb: a python library for quantum information and many-body calculations", J. Open Source Softw. 3, 819 (2018).
