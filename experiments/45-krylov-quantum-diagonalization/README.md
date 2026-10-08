# Sample-based Krylov quantum diagonalisation of spin chains at 12–48 qubits: equal-size controls, a noise model and an `ibm_fez` run

**Abstract.** Sample-based Krylov quantum diagonalisation (SKQD) prepares Trotterised time-evolved states U(t_j)|ψ0⟩,
samples them in the computational basis, and diagonalises H classically in the span of the sampled configurations. The
circuits need no ancilla and no controlled unitaries. We set it up for the open Heisenberg/XXZ chain (U(1) sector
filter, Néel start) and the transverse-field Ising chain (Z2 flip-symmetric subspace, |0…0⟩ or |+…+⟩ start) at n = 12,
24 and 48. The referee is exact: ED, sector Lanczos, free fermions and DMRG agree to 10⁻¹⁰. We compare every sample
source at equal subspace size, since each subspace energy is a variational upper bound: exact ground-state samples (an
ideal device), noiseless Trotter samples, a depolarising + readout device model, the `fake:fez` rehearsal through the
hardware harness, and uniform in-sector samples. Two classical subspace builders that sample nothing are included:
CIPSI-style selected CI and local-move expansion. At n = 48 and equal size (K ≈ 2.6·10³ for the Heisenberg chain,
8.1·10³ for the critical TFIM), samples of the exact ground state leave 46 % / 16 % relative error, noiseless Trotter
samples 26 % / 9.9 %, the noisy-device model 27 % / 11 %, and CIPSI, with no samples at all, 20 % / 7.9 %; DMRG gives
the exact answer in 2 s. The fake:fez rehearsal at n = 12 agrees with the model's sector fraction within 0.05 per
circuit. A device run can therefore measure sample quality under noise; on these 1-D chains it cannot show an
advantage. On `ibm_fez` (2026-10-08, 30 circuits, 33 QPU s, §5.9) the device samples reach 0.291 (XXZ) and 0.106 (TFIM)
at n = 48 and equal size, against 0.268 / 0.099 for noiseless Trotter samples, 0.274 / 0.110 for the noise model and
0.207 / 0.079 for CIPSI (95 % intervals ≤ ±0.004). The TFIM samples are within 0.008 of noiseless and better than the
model. The XXZ samples leave the Néel sector faster than the calibration predicts: 0.089 of the shots stay in sector at
j = 4 against 0.23 predicted, an effective 5.5 × 10⁻³ per CZ concentrated on a few qubits. CIPSI matches the device's
best XXZ subspace (2 336 configurations) with 94.

## 1. Background & gap

Quantum Krylov methods build the subspace span{U(t_j)|ψ0⟩} on the device. The Hadamard-test variant (Yoshioka et al.,
Nat. Commun. 16, 5014 (2025), arXiv:2407.14431) measures overlaps ⟨ψ0|U(t_k − t_j)|ψ0⟩ and ⟨ψ0|H U|ψ0⟩. It needs
controlled time evolution, and the generalised eigenproblem it solves is ill-conditioned under shot noise (Epperly,
Lin & Nakatsukasa, arXiv:2110.07492). SKQD (Yu, Robledo-Moreno et al., arXiv:2501.09702 (2025)) uses only
computational-basis samples of the Krylov states. Their union defines a configuration subspace, as in sample-based
quantum diagonalisation (SQD: Robledo-Moreno et al., arXiv:2405.05068; QSCI: Kanno et al., arXiv:2302.11320). H is
diagonalised classically there. The result is variational and immune to the conditioning problem. Its guarantee rests
on the ground state being concentrated on few configurations that the Krylov states visit.

Reinholdt et al. (arXiv:2501.07231) showed for molecules that sampling, even from the exact ground state, is an
inefficient way to pick configurations compared with classical selected CI. Nobody has published the equal-size test
for SKQD on spin chains: (i) the ideal sampler, (ii) the noiseless circuits, (iii) the noisy device, (iv) uniform
sampling and (v) a classical selected-CI subspace, all at the same number of configurations, at sizes where the exact
answer is known (1-D, DMRG-exact to 10⁻¹⁰). That test is what this experiment builds. It also measures how noise
changes sample quality (sector fraction, ground-state weight captured) from 12 to 48 qubits, and it ships the job that
measures the same numbers on a Heron device.

## 2. Problem formulation

Chain of n qubits, open boundaries, Pauli normalisation, J = 1. Configuration x ∈ {0,1}ⁿ (qubit q = bit q of the
qcore-ordered string):

- **XXZ:** H = Σᵢ (XᵢXᵢ₊₁ + YᵢYᵢ₊₁ + Δ ZᵢZᵢ₊₁), Δ ∈ {1, 0.5}. H conserves the Hamming weight, and the ground state
  (n even) lies in the weight-n/2 sector, of dimension C(n, n/2) = 924 / 2.7·10⁶ / 3.2·10¹³ for n = 12 / 24 / 48. The
  initial state is Néel |0101…⟩. Symmetry filter: keep samples of weight n/2.
- **TFIM:** H = −Σᵢ ZᵢZᵢ₊₁ − h Σᵢ Xᵢ, h ∈ {1 (critical), 0.5}. P = ΠXᵢ commutes with H, and the ground state has
  P = +1, so ψ(x) = ψ(x̄). P is not diagonal in the Z basis, so no bitstring can be rejected. Instead every sample is
  mapped to its orbit representative min(x, x̄), and H is diagonalised on the flip-symmetric states
  (|x⟩ + |x̄⟩)/√2, whose dimension is 2ⁿ⁻¹. Initial states: |0…0⟩ (`tfim_h*_z`) and |+…+⟩ (`tfim_h*_x`).

**SKQD energy.** For a set S of distinct filtered/canonical configurations, H_S[a, b] = ⟨x_a|H|x_b⟩. Each row has
O(n) non-zeros, found by binary search, so assembly costs O(|S| n log|S|). E_S = λ_min(H_S) satisfies E_S ≥ E0 for
every S (Rayleigh–Ritz), with equality when S ⊇ supp(ψ0).

**Metrics:**

- **Energy error.** ΔE_K = E_{S_K} − E0, and the relative error ΔE_K/|E0|. S_K is the first K distinct configurations
  of a random ordering of an arm's shots, so arms are compared at equal K.
- **Sector fraction** (XXZ), with a Wilson CI.
- **Ground-state weight captured**, W(S) = Σ_{x∈S} |⟨x|ψ0⟩|².
- **Ground-state XEB**, E_shots[p0(x)] / Σ_x p0(x)². It is 1 for the ideal sampler and about 0 for uniform. Values
  above 1 mean samples piled onto the dominant configurations.

## 3. Method

**Circuits** (`krylov_qd.circuits`). The states are U(t_j)|ψ0⟩ ≈ S(dt)^j|ψ0⟩, j = 0 … D (D = 4: 5 circuits per family
and n). S is a second-order Strang step over commuting layers:

- XXZ: even and odd bonds (heavy-hex: three edge colours). One bond is exp(−iτ(XX + YY + ΔZZ)) = rxx·ryy·rzz,
  which synthesises to 3 CZ.
- TFIM: the X layer and the colour-ordered ZZ layer. One rzz costs 2 CZ, or one fractional RZZ.
- Consecutive half-layers merge, so j steps cost (j + 1)·L₁ + j·L₂ layers.
- Tested: second-order convergence against exact evolution at n = 6 (infidelity ratio > 10 when dt halves), and
  merged = unmerged to 10⁻¹².

**Time step.** The time step dt is chosen per family and n by a sweep (§5.1). dt is also the Krylov spacing, since
there is one Trotter step per Krylov step. Among the dt whose n = 12 Trotter infidelity at j = D, scaled by n/12,
stays ≤ 0.1, we take the one with the lowest noiseless SKQD energy at equal shot budget (4 000 shots × 5 circuits).
That rules out dt so large that the circuit stops approximating U(t) and only scrambles. At n = 12, scrambling wins
because uniform sampling covers the whole 924-state sector.

**Referees** (`krylov_qd.exact`):

- ED by sector Lanczos at n = 12.
- Free fermions for the TFIM at every n: E0 = −Σ σ_k(B), with B bidiagonal (h on the diagonal, J above it).
- quimb DMRG2 (χ ≤ 128, real MPO) at n = 24 and 48. At n = 24 a chunked sector Lanczos (dim 2.7·10⁶, 12 s) checks
  the XXZ, and free fermions check the TFIM.
- Heavy-hex patch: DMRG χ = 256 on an exact graph MPO (finite-state automaton, tested against ED on a ring with a
  chord). This one is not exact; §5.6 gives its error.

**Arms** (sources of configurations, 4 000 shots × 5 circuits = 20 000 shots each, `krylov_qd.skqd`):

1. `gs_exact`: samples of |ψ0|², the ideal device. ED vector at n = 12. At n ≥ 24 the DMRG MPS, compressed to
   χ = 64 for sampling, with exact batched right-canonical sampling.
2. `trotter_noiseless`: samples of the same circuits without noise. qcore `aer` statevector at n = 12. At n = 24 and
   48, quimb `CircuitMPS` with χ = 64; the truncation fidelity estimate is 1.000 at the chosen dt (0.98 only at dt ≥
   0.4).
3. `uniform_sector`: uniform in the right sector, the structure-removing control.
4. `noise_model`: each shot of circuit j is the noiseless sample with probability (1 − e₂)^{#CZ_j}, otherwise a
   uniform bitstring, then every bit flips with probability e_ro. e₂ and e_ro are the medians on each n's path from
   the hardware dry run, the same numbers the hardware analysis uses. On fake:fez: 3.1·10⁻³ / 5.5·10⁻³ (n = 12),
   3.1·10⁻³ / 5.0·10⁻³ (24), 3.5·10⁻³ / 7.1·10⁻³ (48) and 3.2·10⁻³ / 6.7·10⁻³ (heavy-hex patch). The model has no 1q,
   idle or crosstalk error, so it flatters the device.
5. `fake_fez`: the hardware script's local noisy rehearsal through `qcore.hwjob`, at n = 12 only (§5.5).
6. `+rec`: XXZ arms after SQD configuration recovery (Robledo-Moreno et al.). A wrong-weight sample gets |k − n/2|
   bits flipped, chosen with probability ∝ |b_q − ⟨n_q⟩| + 0.01. This is a heuristic repair and is reported
   separately.

**Classical subspaces** (no samples, `krylov_qd.heuristic`):

- `cipsi`: iterative selected CI from the Néel pair or |0…0⟩, scoring outside neighbours by the Epstein–Nesbet PT2
  weight |⟨e|H|ψ⟩|²/|E − H_ee| and doubling the set each round.
- `bfs`: local-move shells, i.e. the support of {ψ, Hψ, H²ψ, …}, with the last shell truncated at random.
- `oracle_topK` (n = 12): the K configurations with the largest |ψ0|².

**Confidence intervals.** 8 replicates per arm. Classical arms are re-drawn; fixed pools (fake, device) are
re-ordered. Curves give the median with the 2.5–97.5 % band. The common size K_common is 95 % of the smallest
distinct count over the sampled arms, so every replicate of every sampled arm reaches it.

## 4. Experimental setup

- Sizes n ∈ {12, 24, 48}. Six families: `xxz_d1`, `xxz_d0.5`, `tfim_h1_z`, `tfim_h0.5_z`, `tfim_h1_x`,
  `tfim_h0.5_x`. Plus a 40-qubit heavy-hex patch of fake_fez (41 edges, 2 hexagons, RCM bandwidth 6) for `xxz_d1` and
  `tfim_h1_z`.
- D = 4 (D sweep 1–16 for the hardware families). 4 000 shots per circuit. Seed 0 everywhere.
- Backends: qcore `aer` statevector; quimb 1.15 for DMRG and MPS. qcore has no MPS backend or DMRG, so quimb is
  imported directly.
- `fake:fez` (Heron r2, calibration 2025-02-26) through `qcore.hwjob` for the dry runs and the rehearsal.
- `ibm_fez` (Heron r2) for the device run, 2026-10-08 (§5.9).
- Wall clock on a shared 10-core M-series laptop at load 30–60: `--quick` 16 s; full run 347 s (6 min); pytest
  34 tests in about 18 s; fake rehearsal (n = 12, 10 circuits × 4 000 shots) about 4 min; `run.py --hardware` (offline
  device analysis) about 12 min at load 40.

## 5. Results

Every number in §5.1–5.8 comes from `results/results.json` (full run, seed 0). The figures and `results/summary.csv` /
`results/energy_vs_size.csv` come from the same file; the device curves and bars in `energy_vs_size.png` and
`sample_quality.png` are added from `results/hardware_analysis.json`. §5.9 comes from the device record and
`results/hardware_analysis.json`. Relative errors are (E − E0)/|E0|.

### 5.1 Referee and time step

**Referee** (`metrics.referee`). The referees agree with each other to 10⁻¹⁰ wherever two exist:

- XXZ n = 24: DMRG χ = 128 vs chunked sector Lanczos (dim 2 704 156, 12 s): |ΔE| = 1.9·10⁻¹⁰ (Δ = 1) and 2.1·10⁻¹⁰
  (Δ = 0.5).
- TFIM n = 24 and 48: DMRG vs free fermions: 6·10⁻¹¹ to 2·10⁻¹⁰. The exception is h = 0.5, n = 24, at 4.5·10⁻⁸: DMRG
  lands in the quasi-degenerate symmetry-broken pair, whose splitting is about hⁿ. TFIM E0 is therefore always the
  free-fermion value.
- Each DMRG takes 0.1–2 s. The DMRG states used for sampling are compressed to χ = 64 with fidelity
  1 − 2.5·10⁻⁹ (XXZ n = 48).

| model | n = 12 (ED) | n = 24 | n = 48 |
|---|---|---|---|
| XXZ Δ = 1 | −20.568363 | −41.815143 (DMRG = Lanczos) | −84.343825 (DMRG, trunc. 3·10⁻¹⁰) |
| XXZ Δ = 0.5 | −17.352593 | −35.329848 (DMRG = Lanczos) | −71.317351 (DMRG, trunc. 2·10⁻¹⁰) |
| TFIM h = 1 | −14.925971 | −30.199712 (free fermions) | −60.754817 (free fermions) |
| TFIM h = 0.5 | −11.892045 | −24.654395 (free fermions) | −50.179461 (free fermions) |

**Time step** (`metrics.dt_sweep`, `results/dt_sweep.png`). The noiseless SKQD error at equal shots depends on dt in
opposite ways at n = 12 and n = 48:

- **n = 12:** larger dt spreads the samples over the small sector and wins. At dt = 0.6 XXZ reaches 4.5·10⁻⁴, but
  there the n = 12 Trotter infidelity is 1.0: the circuit only scrambles, and uniform sampling does as well.
- **n = 24 and 48:** small dt wins. The samples stay near the Néel or |0…0⟩ configuration, where the ground state's
  connected weight sits.

The rule in §3 picks, per n = 12 / 24 / 48:

- xxz_d1: dt = 0.2 / 0.05 / 0.05
- xxz_d0.5: dt = 0.3 / 0.05 / 0.05
- tfim_h1_z: dt = 0.2 / 0.15 / 0.1
- tfim_h0.5_z: dt = 0.3 / 0.2 / 0.2

All of these match the coded hardware defaults. For the two |+…+⟩ families the sweep differs from the defaults at
n = 12 (0.025 / 0.05 vs 0.1) and n = 48 for h = 1 (0.3 vs 0.2). Those dt values are within 0.004 in relative error of
each other (ties within noise), and these families are not in the hardware job.

At the chosen dt the n = 12 Trotter infidelity at j = 4 is ≤ 0.062 (≤ 0.022 for the two hardware families), and the
MPS truncation fidelity of the Trotter states at n = 24 and 48 is 1.000. The energy drift max_j |⟨H⟩_j − ⟨H⟩_0| at n =
12 is 0.20 (XXZ dt = 0.2) and 0.34 (TFIM dt = 0.2). These are Trotter errors of the states, not of the subspace
energy, which stays variational.

### 5.2 Equal subspace size: the headline

Table: relative error at K_common, the largest size every sampled arm reaches. Brackets give the 2.5–97.5 % band over
8 replicates. The classical columns are deterministic. `results/energy_vs_size.png` has the full curves.

| family | n | K | gs_exact | trotter_noiseless | noise_model | noise_model+rec | fake_fez | uniform_sector | cipsi | bfs | oracle_topK |
|---|---|---|---|---|---|---|---|---|---|---|---|
| xxz_d1 | 12 | 445 | 0.00303 [0.00285, 0.00361] | 0.0293 [0.0246, 0.0342] | 0.0381 [0.0341, 0.0427] | 0.0656 [0.0519, 0.077] | 0.0318 [0.0273, 0.0392] | 0.273 [0.204, 0.339] | 0.00668 | 0.00636 | 0.00161 |
| xxz_d1 | 24 | 2528 | 0.202 [0.196, 0.214] | 0.117 [0.115, 0.117] | 0.138 [0.137, 0.139] | 0.179 [0.177, 0.182] | — | 0.641 [0.554, 0.641] | 0.0857 | 0.116 | — |
| xxz_d1 | 48 | 2649 | 0.457 [0.423, 0.461] | 0.263 [0.262, 0.265] | 0.272 [0.272, 0.273] | 0.297 [0.294, 0.303] | — | 0.704 [0.637, 0.727] | 0.202 | 0.215 | — |
| xxz_d1 | hh40 | 1576 | 0.211 [0.205, 0.215] | 0.191 [0.189, 0.196] | 0.191 [0.188, 0.192] | 0.231 [0.227, 0.24] | — | 0.731 [0.691, 0.77] | 0.131 | 0.138 | — |
| xxz_d0.5 | 12 | 528 | 0.00322 [0.00287, 0.00376] | 0.0678 [0.0518, 0.097] | 0.0816 [0.0644, 0.0897] | 0.116 [0.088, 0.139] | — | 0.279 [0.256, 0.314] | 0.00414 | 0.00523 | 0.00181 |
| xxz_d0.5 | 24 | 2589 | 0.405 [0.388, 0.424] | 0.211 [0.209, 0.212] | 0.244 [0.242, 0.245] | 0.306 [0.301, 0.311] | — | 0.77 [0.731, 0.788] | 0.163 | 0.208 | — |
| xxz_d0.5 | 48 | 2665 | 0.713 [0.699, 0.713] | 0.436 [0.435, 0.439] | 0.449 [0.449, 0.451] | 0.483 [0.481, 0.489] | — | 0.825 [0.785, 0.839] | 0.356 | 0.373 | — |
| tfim_h1_z | 12 | 1275 | 0.0151 [0.0146, 0.0161] | 0.0179 [0.017, 0.019] | 0.026 [0.0256, 0.028] | — | 0.0188 [0.0181, 0.0191] | 0.126 [0.104, 0.192] | 0.0109 | 0.0214 | 0.00943 |
| tfim_h1_z | 24 | 6269 | 0.0738 [0.0721, 0.0742] | 0.0567 [0.0563, 0.0574] | 0.0658 [0.0654, 0.0665] | — | — | 0.47 [0.437, 0.503] | 0.0369 | 0.0424 | — |
| tfim_h1_z | 48 | 8139 | 0.16 [0.154, 0.168] | 0.0993 [0.0982, 0.1] | 0.114 [0.113, 0.115] | — | — | 0.589 [0.556, 0.616] | 0.0787 | 0.0835 | — |
| tfim_h1_z | hh40 | 6631 | 0.0889 [0.088, 0.0895] | 0.0767 [0.0764, 0.0771] | 0.0923 [0.0909, 0.0944] | — | — | 0.598 [0.49, 0.598] | 0.0553 | 0.0636 | — |
| tfim_h0.5_z | 12 | 183 | 0.00172 [0.00148, 0.00173] | 0.00277 [0.00244, 0.00302] | 0.00706 [0.00547, 0.0079] | — | — | 0.241 [0.195, 0.394] | 0.0011 | 0.00188 | 0.00122 |
| tfim_h0.5_z | 24 | 617 | 0.00447 [0.00418, 0.00465] | 0.00611 [0.00568, 0.00642] | 0.0127 [0.0121, 0.0138] | — | — | 0.473 [0.325, 0.473] | 0.00336 | 0.00419 | — |
| tfim_h0.5_z | 48 | 2451 | 0.00958 [0.00942, 0.00976] | 0.0135 [0.0134, 0.0138] | 0.0193 [0.0192, 0.0195] | — | — | 0.542 [0.462, 0.575] | 0.00727 | 0.00788 | — |
| tfim_h1_x | 12 | 1367 | 0.0127 [0.0121, 0.0133] | 0.0417 [0.0328, 0.0461] | 0.0446 [0.0418, 0.066] | — | — | 0.115 [0.0992, 0.155] | 0.00887 | 0.0205 | 0.00786 |
| tfim_h1_x | 24 | 12479 | 0.0597 [0.0593, 0.0606] | 0.146 [0.132, 0.162] | 0.164 [0.155, 0.179] | — | — | 0.437 [0.381, 0.492] | 0.0304 | 0.032 | — |
| tfim_h1_x | 48 | 18822 | 0.139 [0.134, 0.142] | 0.274 [0.259, 0.292] | 0.292 [0.292, 0.325] | — | — | 0.556 [0.556, 0.616] | 0.0648 | 0.0649 | — |
| tfim_h0.5_x | 12 | 183 | 0.00172 [0.00148, 0.00173] | 0.0672 [0.0514, 0.196] | 0.203 [0.056, 0.242] | — | — | 0.241 [0.195, 0.394] | 0.0011 | 0.00188 | 0.00122 |
| tfim_h0.5_x | 24 | 617 | 0.00447 [0.00418, 0.00465] | 0.219 [0.148, 0.229] | 0.229 [0.146, 0.296] | — | — | 0.473 [0.325, 0.473] | 0.00336 | 0.00419 | — |
| tfim_h0.5_x | 48 | 2451 | 0.00958 [0.00942, 0.00976] | 0.263 [0.23, 0.296] | 0.303 [0.263, 0.335] | — | — | 0.542 [0.462, 0.575] | 0.00727 | 0.00788 | — |

How to read it:

1. **n = 12 is classically trivial.** The XXZ sector has 924 states and the TFIM symmetric space 2 048. Uniform
   sampling with 20 000 shots covers them, and every structured arm's full pool lands within 0.3 % (XXZ) or 1.6 %
   (TFIM h = 1) of E0 (§5.3). At equal K the oracle top-K is best, followed by the ideal sampler and CIPSI; CIPSI
   wins for the TFIM.
2. **From n = 24 on, CIPSI is the best subspace at equal size in every family.** At n = 48 it reaches 20 % (XXZ Δ = 1)
   and 7.9 % (critical TFIM), against 26 % / 9.9 % for the noiseless Trotter samples and 46 % / 16 % for samples of
   the exact ground state. Local-move expansion is close behind (0.215 and 0.084 at n = 48). Neither builder uses a
   sample.
3. **For the Néel and |0…0⟩ starts, noiseless Trotter samples beat ideal ground-state samples at n ≥ 24.** The ground
   state's distribution is broad. At n = 48, 19 985 of its 20 000 shots are distinct, and they capture W = 0.2 % (XXZ)
   of its weight, and two random high-probability strings are rarely connected by H. Short-time Trotter states pile
   their shots on the reference configuration and its few-move neighbours (ground-state XEB 145–428). Those
   configurations are connected, and connectivity is what a subspace energy needs. For the |+…+⟩ start the order
   flips: the samples are spread like uniform ones, and the ideal sampler wins by 2× (h = 1) to 27× (h = 0.5, n = 48).
4. **The device model costs 1–4 percentage points at equal K** (XXZ n = 48: 0.263 → 0.272; TFIM h = 1: 0.099 → 0.114),
   because noise spends shots rather than corrupting the kept configurations. At equal *shots* it costs more (§5.3).
5. **Configuration recovery makes equal-K energies worse** (0.272 → 0.297 at XXZ n = 48). By symmetry every site has
   ⟨n_q⟩ = 1/2 in the XXZ ground state, so the occupation-guided flips are random flips. Recovery helps only by adding
   configurations (full pool 0.271 → 0.268).

### 5.3 Equal shot budget and sample quality

Each arm's full pool is 20 000 shots, with all distinct in-sector configurations kept. W is the ground-state weight
inside the subspace; XEB_gs is the ground-state cross-entropy ratio (§2). `results/sample_quality.png` plots W.

| family | n | arm | in sector | distinct | W | XEB_gs | full-pool ΔE/abs(E0) |
|---|---|---|---|---|---|---|---|
| xxz_d1 | 12 | gs_exact | 1 | 469 | 0.997 | 0.987 | 0.00228 |
| xxz_d1 | 12 | trotter_noiseless | 1 | 709 | 0.998 | 1.1 | 0.00146 |
| xxz_d1 | 12 | noise_model | 0.787 | 833 | 0.997 | 0.962 | 0.00187 |
| xxz_d1 | 12 | noise_model+rec | 1 | 922 | 1 | 0.991 | 1.3e-09 |
| xxz_d1 | 12 | fake_fez | 0.76 | 716 | 0.996 | 0.951 | 0.00304 |
| xxz_d1 | 12 | fake_fez+rec | 1 | 891 | 1 | 1 | 9.0e-05 |
| xxz_d1 | 12 | uniform_sector | 1 | 924 | 1 | 0.0629 | 1.0e-15 |
| xxz_d1 | 24 | gs_exact | 1 | 11198 | 0.589 | 0.993 | 0.112 |
| xxz_d1 | 24 | trotter_noiseless | 1 | 2964 | 0.164 | 11.1 | 0.111 |
| xxz_d1 | 24 | noise_model | 0.62 | 2662 | 0.121 | 7.77 | 0.137 |
| xxz_d1 | 24 | noise_model+rec | 1 | 9223 | 0.127 | 8.21 | 0.135 |
| xxz_d1 | 24 | uniform_sector | 1 | 19937 | 0.00769 | 0.00141 | 0.546 |
| xxz_d1 | 48 | gs_exact | 1 | 19985 | 0.00174 | 1.12 | 0.38 |
| xxz_d1 | 48 | trotter_noiseless | 1 | 8845 | 0.0032 | 312 | 0.221 |
| xxz_d1 | 48 | noise_model | 0.366 | 2789 | 0.0014 | 159 | 0.271 |
| xxz_d1 | 48 | noise_model+rec | 1 | 14139 | 0.00149 | 190 | 0.268 |
| xxz_d1 | 48 | uniform_sector | 1 | 20000 | 6.4e-11 | 3.8e-08 | 0.632 |
| xxz_d1 | hh40 | gs_exact | 0.99 | 14779 | 0.333 | 0.999 | 0.127 |
| xxz_d1 | hh40 | trotter_noiseless | 1 | 7588 | 0.258 | 15.3 | 0.136 |
| xxz_d1 | hh40 | noise_model | 0.339 | 1659 | 0.143 | 8.33 | 0.191 |
| xxz_d1 | hh40 | noise_model+rec | 1 | 13680 | 0.15 | 9.55 | 0.188 |
| xxz_d1 | hh40 | uniform_sector | 1 | 20000 | 2.5e-07 | 3.1e-08 | 0.686 |
| xxz_d0.5 | 12 | gs_exact | 1 | 556 | 0.997 | 0.997 | 0.00205 |
| xxz_d0.5 | 12 | trotter_noiseless | 1 | 853 | 0.997 | 0.936 | 0.00215 |
| xxz_d0.5 | 12 | noise_model | 0.786 | 889 | 0.999 | 0.833 | 9.8e-04 |
| xxz_d0.5 | 12 | noise_model+rec | 1 | 923 | 1 | 0.872 | 1.3e-11 |
| xxz_d0.5 | 12 | uniform_sector | 1 | 924 | 1 | 0.117 | 1.2e-15 |
| xxz_d0.5 | 24 | gs_exact | 1 | 14778 | 0.404 | 1.01 | 0.216 |
| xxz_d0.5 | 24 | trotter_noiseless | 1 | 3099 | 0.1 | 12.4 | 0.199 |
| xxz_d0.5 | 24 | noise_model | 0.62 | 2726 | 0.0676 | 8.58 | 0.242 |
| xxz_d0.5 | 24 | noise_model+rec | 1 | 9298 | 0.0726 | 9.03 | 0.239 |
| xxz_d0.5 | 24 | uniform_sector | 1 | 19937 | 0.00764 | 0.00682 | 0.731 |
| xxz_d0.5 | 48 | gs_exact | 1 | 20000 | 4.5e-05 | 1.01 | 0.699 |
| xxz_d0.5 | 48 | trotter_noiseless | 1 | 8970 | 3.1e-04 | 428 | 0.38 |
| xxz_d0.5 | 48 | noise_model | 0.366 | 2806 | 1.1e-04 | 213 | 0.448 |
| xxz_d0.5 | 48 | noise_model+rec | 1 | 14168 | 1.2e-04 | 253 | 0.443 |
| xxz_d0.5 | 48 | uniform_sector | 1 | 20000 | 2.0e-10 | 4.5e-06 | 0.783 |
| tfim_h1_z | 12 | gs_exact | 1 | 1439 | 0.982 | 0.996 | 0.0113 |
| tfim_h1_z | 12 | trotter_noiseless | 1 | 1343 | 0.971 | 2.51 | 0.0154 |
| tfim_h1_z | 12 | noise_model | 1 | 1837 | 0.992 | 2.23 | 0.00636 |
| tfim_h1_z | 12 | fake_fez | 1 | 1436 | 0.972 | 2.32 | 0.0145 |
| tfim_h1_z | 12 | uniform_sector | 1 | 2047 | 1 | 0.022 | 2.6e-04 |
| tfim_h1_z | 24 | gs_exact | 1 | 13136 | 0.443 | 1.03 | 0.0586 |
| tfim_h1_z | 24 | trotter_noiseless | 1 | 6599 | 0.282 | 9.83 | 0.0556 |
| tfim_h1_z | 24 | noise_model | 1 | 9199 | 0.253 | 8.07 | 0.0605 |
| tfim_h1_z | 24 | uniform_sector | 1 | 19980 | 0.0021 | 1.0e-04 | 0.437 |
| tfim_h1_z | 48 | gs_exact | 1 | 19813 | 0.016 | 0.89 | 0.138 |
| tfim_h1_z | 48 | trotter_noiseless | 1 | 8568 | 0.022 | 145 | 0.0984 |
| tfim_h1_z | 48 | noise_model | 1 | 12325 | 0.0188 | 88.9 | 0.106 |
| tfim_h1_z | 48 | uniform_sector | 1 | 20000 | 7.0e-11 | 9.0e-10 | 0.556 |
| tfim_h1_z | hh40 | gs_exact | 1 | 14994 | 0.322 | 0.975 | 0.0735 |
| tfim_h1_z | hh40 | trotter_noiseless | 1 | 6981 | 0.248 | 13.2 | 0.0758 |
| tfim_h1_z | hh40 | noise_model | 1 | 11061 | 0.214 | 8.79 | 0.0832 |
| tfim_h1_z | hh40 | uniform_sector | 1 | 20000 | 3.4e-09 | 2.9e-10 | 0.484 |
| tfim_h0.5_z | 12 | gs_exact | 1 | 193 | 0.997 | 0.996 | 0.00141 |
| tfim_h0.5_z | 12 | trotter_noiseless | 1 | 349 | 0.998 | 0.922 | 0.00105 |
| tfim_h0.5_z | 12 | noise_model | 1 | 1564 | 1 | 0.784 | 3.2e-04 |
| tfim_h0.5_z | 12 | uniform_sector | 1 | 2047 | 1 | 0.00105 | 1.1e-05 |
| tfim_h0.5_z | 24 | gs_exact | 1 | 650 | 0.982 | 0.997 | 0.00419 |
| tfim_h0.5_z | 24 | trotter_noiseless | 1 | 1556 | 0.986 | 0.94 | 0.00318 |
| tfim_h0.5_z | 24 | noise_model | 1 | 5989 | 0.984 | 0.707 | 0.00357 |
| tfim_h0.5_z | 24 | uniform_sector | 1 | 19980 | 1.1e-04 | 1.5e-08 | 0.31 |
| tfim_h0.5_z | 48 | gs_exact | 1 | 2580 | 0.915 | 0.994 | 0.00933 |
| tfim_h0.5_z | 48 | trotter_noiseless | 1 | 5535 | 0.917 | 1.02 | 0.00881 |
| tfim_h0.5_z | 48 | noise_model | 1 | 11389 | 0.888 | 0.588 | 0.0115 |
| tfim_h0.5_z | 48 | uniform_sector | 1 | 20000 | 6.0e-15 | 1.8e-18 | 0.462 |

Highlights:

- **Fraction in sector (XXZ, noise model).** 0.787 / 0.620 / 0.366 at n = 12 / 24 / 48. Per circuit at n = 48 it
  falls from 0.73 (j = 0, readout only) to 0.19 (j = 4, 636 CZ).
- **Distinct in-sector configurations at n = 48.** 2 789 under noise, against 8 845 noiseless. Noise mostly costs
  shots.
- **Full-pool error at n = 48.** 0.271 vs 0.221 (XXZ) and 0.106 vs 0.098 (TFIM).
- **TFIM h = 0.5.** The ground state is concentrated (W ≥ 0.88 at n = 48 for every structured arm), and SKQD is
  accurate to about 1 % with any structured sampler. Uniform sampling still fails (46 %).
- **Uniform sampling** is the structure-removing control. It never captures more than 10⁻² of the ground-state weight
  beyond n = 12.

### 5.4 Krylov dimension D

`metrics.d_dependence`, `results/d_dependence.png`: noiseless Trotter arm, 4 000 shots per circuit, all distinct
configurations, median of 3 draws.

| family | n | D = 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| xxz_d1 | 12 | 0.042 | 0.014 | 2.1·10⁻³ | 6·10⁻⁵ | 3·10⁻⁶ |
| xxz_d1 | 24 | 0.230 | 0.157 | 0.110 | 0.091 | 0.085 |
| xxz_d1 | 48 | 0.281 | 0.235 | 0.221 | 0.221 | 0.220 |
| tfim_h1_z | 12 | 0.065 | 0.038 | 0.016 | 6.7·10⁻³ | 3.1·10⁻³ |
| tfim_h1_z | 24 | 0.092 | 0.068 | 0.056 | 0.052 | 0.049 |
| tfim_h1_z | 48 | 0.130 | 0.107 | 0.098 | 0.097 | 0.097 |

At n = 48 the error stops improving at D ≈ 4, while the subspace grows to 57 000 configurations at D = 16. The extra
circuits add configurations that do not lower the energy. Going beyond D = 4 buys nothing at this dt, which supports
the 5-circuit default.

### 5.5 fake:fez rehearsal through the harness (n = 12) vs the device model

`results/hardware/exp45-krylov-qd_fake_fez_local.json`: 10 circuits × 4 000 shots, Aer with the fake backend's noise
model, seed 0, about 4 min. Its samples are the `fake_fez` arm of run.py.

| quantity | fake:fez | noise model | noiseless |
|---|---|---|---|
| XXZ in-sector per circuit j = 0…4 | 0.927 0.824 0.732 0.682 0.635 | 0.933 0.831 0.782 0.714 0.680 | 1 |
| XXZ distinct in-sector / full-pool rel. error | 716 / 3.0·10⁻³ | 833 / 1.9·10⁻³ | 709 / 1.5·10⁻³ |
| XXZ rel. error at K = 445 | 0.032 [0.027, 0.039] | 0.038 [0.034, 0.043] | 0.029 [0.025, 0.034] |
| TFIM distinct / full-pool rel. error | 1 436 / 0.0145 | 1 837 / 0.0064 | 1 343 / 0.0154 |
| TFIM rel. error at K = 1 275 | 0.0188 [0.0181, 0.0191] | 0.026 [0.026, 0.028] | 0.0179 [0.017, 0.019] |

The depolarising + readout model uses the same path medians as the harness analysis. It is within 0.05 of the
harness's sector fraction at every j, and on the optimistic side from j = 2 on (0.78 vs 0.73 at j = 2), because it has
no 1q, idle or T1 error. Its n = 24 and 48 sector fractions should therefore be read as upper bounds against fake:fez.
It also produces more distinct configurations than the local Aer noise (1 837 vs 1 436 for the TFIM): a global
depolarising error replaces a sample with a uniform string, whereas local noise leaves it near the ideal one.

At n = 12 noise costs little at equal K (0.032 vs 0.029 for XXZ, 0.019 vs 0.018 for the TFIM). The extra
configurations a noisy circuit visits are about as good as any in a sector this small.

The harness's fake rehearsal is not reproducible from `--seed`: two runs gave a pooled sector fraction of 0.756 and
0.760 (HARDWARE.md). The numbers here use the committed record.

### 5.6 Heavy-hex patch (40 qubits, `--full` only)

`metrics.heavy_hex`, `results/energy_vs_size_heavy_hex.png`. The patch is a BFS ball on fake_fez: 40 qubits,
41 edges, 2 hexagons, RCM bandwidth 6. The Trotter step uses three colours. The referee is DMRG χ = 256 on the exact
graph MPO, and it is not exact:

- **TFIM h = 1:** E0 = −52.28368, truncation estimate 8·10⁻⁶.
- **XXZ:** E0 = −66.8694, estimate 0.06 (0.09 %). This is enough to rank arms whose errors are ≥ 5 %. The XXZ ground
  multiplet is a Lieb triplet: the colour classes are unbalanced, so a field −0.02 ΣZ selects the member in the Néel
  sector. 99 % of the χ = 64 samples land in that sector.

At K_common the patch gives the same ordering as the chain, CIPSI < Trotter ≲ ground-state samples ≪ uniform:

- XXZ: 0.131 < 0.191 ≈ 0.191 (noise model) < 0.211 ≪ 0.731.
- TFIM: 0.055 < 0.077 < 0.089 ≪ 0.60.

The patch is quasi-one-dimensional, which is why DMRG still converges.

### 5.7 Estimator path (optional second job)

`results/hardware/exp45-krylov-qd-est_dry_run.json`: the same 30 states without measurement, with 3(n − 1) or 2n − 1
Pauli observables each. With `--zne-factors 1 3 5` the job is ≈ 126 QPU s.

The rehearsal (`exp45-krylov-qd-est_fake_fez_local.json`, n = 12) runs in local testing mode, which ignores
resilience and ZNE, so its numbers are unmitigated:

- **XXZ:** ⟨H⟩ = −10.77 ± 0.08 at j = 0 (noiseless −11.00; readout only) and −8.73 ± 0.09 at j = 4 (noiseless
  −10.83).
- **TFIM:** −10.22 ± 0.07 at j = 4 (noiseless −11.23).

On the device the job measures how far ZNE moves these energies back. It certifies the mitigation path only: the
energy of a Trotter state is not the ground-state energy. SKQD needs no expectation values, which is its point.

### 5.8 Checklist (`docs/04` §5)

1. **Strongest baseline.** CIPSI selected CI and local-move expansion at equal K, plus the exact referee (ED,
   Lanczos, free fermions, DMRG, all agreeing to 10⁻¹⁰), plus DMRG at 0.1–2 s per point. CIPSI wins from n = 24 on.
2. **Proxy vs real objective.** None: the objective is the energy itself, and every arm's number is a variational
   upper bound computed exactly in its subspace.
3. **Raw vs repaired.** XXZ sector fraction and raw energies are reported separately from `+rec`, the SQD
   configuration recovery. Recovery is a heuristic, and it hurts at equal K (§5.2).
4. **Inherited input.** The Trotter arm inherits the Néel / |0…0⟩ reference, and so do CIPSI and local moves; that
   reference alone gives 44 % / 23 % error (j = 0 subspace, K = 1). dt was tuned on the referee. That is not possible
   when no referee exists (§6).
5. **Lossy pre-processing.** None. TFIM symmetrisation is exact: the P = +1 sector holds the ground state.
6. **Simulability.** Every device circuit here is simulable: statevector at n = 12, MPS with fidelity 1.000 at
   n = 24 and 48, and DMRG on the heavy-hex patch.
7. **Seeds, CIs, structure-removing control.** Seed 0 everywhere; 8 replicates, with sampling CIs for re-drawn arms
   and subsampling CIs for fixed pools; Wilson CIs on sector fractions. Uniform in-sector sampling is the
   structure-removing control.
8. **Equal budget.** Equal subspace size (§5.2) and equal shots, 20 000 per arm (§5.3).
9. **Legality.** Every subspace is filtered to the right symmetry sector before diagonalisation.
10. **Exact-solver limits.** ED / Lanczos to n = 24 (12 s at dim 2.7·10⁶). DMRG is exact to 10⁻¹⁰ for 1-D chains of
    any length here (≤ 2 s at n = 48). Free fermions are exact for the TFIM chain at any n.

### 5.9 Hardware run (`ibm_fez`, job `db3ll7imb58s73880ej0`, 2026-10-08, 33 QPU s)

**The run.** The default job ran on `ibm_fez` on 2026-10-08: 30 circuits × 4 000 shots (XXZ Δ = 1 from the Néel state
and the critical TFIM from |0…0⟩; n = 12, 24, 48; j = 0 … 4), 33 QPU s billed against an estimate of 42 s. It used opt
level 3, no dynamical decoupling, twirling or mitigation. All 30 circuits are SWAP-free, with the dry run's ISA CZ
counts (table in `scripts/HARDWARE.md`). The job was submitted at 08:55 UTC and fetched at 14:02 UTC.

- **Record.** `results/hardware/exp45-krylov-qd_ibm_fez_db3ll7imb58s73880ej0.json`.
- **Derived numbers.** `results/hardware_analysis.json`, written offline by
  `run.py --hardware <record>` from the stored counts (≈ 12 min at load 40; no key needed).
- **Figure.** `results/hardware_ibm_fez.png`. The device curves are also drawn into `results/energy_vs_size.png` and
  `results/sample_quality.png`.

Things to know before the numbers:

- **Paths that ran** (pending record, submission-time calibration):
  - n = 12: 97 107 106 105 117 125 124 123 136 143 142 141.
  - n = 24 and n = 48 share their first 19 sites (141 … 89). There are 50 qubits in all; the lists are in
    `scripts/HARDWARE.md`.
- **A record artefact.** `--job` rebuilds the circuits from the calibration at fetch time.
  - The record's `items[*].meta.path`, `physical_qubits` and `calibration` therefore describe paths that did not run;
    all three differ from the submitted ones.
  - The counts are indexed by chain site, so no energy, sector fraction or sample-quality number is affected.
  - What is affected is the noise model. Its medians (CZ 2.3–2.6 × 10⁻³, readout 0.71–0.84 %) were read on the wrong
    qubits, 5 h later.
  - The column `noise model (subm.)` re-runs the model with the submission-time medians over the 50 qubits that ran:
    CZ 2.73 × 10⁻³, readout 0.83 %. It moves the model's equal-K error by ≤ 0.003 and its sector fraction by
    ≤ 0.043, and it changes no verdict below.
- **Re-check.** `run.py --hardware` re-runs the script's `analyse()` on the stored counts. It reproduces all 2 826
  arm numbers of the record's `metrics.groups` (every device, `+rec` and simulated-arm quality, full-pool and curve
  value) to ≤ 10⁻¹¹, and 320 of the 322 classical references to ≤ 10⁻¹³. The two exceptions are off the headline and
  change from re-run to re-run:
  - the oracle top-K at K = 64–128 for XXZ n = 12, by 5 × 10⁻⁴ to 4.5 × 10⁻³ in energy (ties between degenerate
    |ψ0|² break with the Lanczos start vector);
  - CIPSI at K = 11 527 for TFIM n = 48, by 3.5 × 10⁻⁵ (eigensolver tolerance).
- **Confidence intervals** (95 % percentile intervals throughout).
  - At K_common (the record's headline size), the device pool is re-ordered 200 times. This is a subset CI. When the
    device has the fewest configurations of all arms (XXZ at n = 24 and 48), K_common uses 95 % of them, and this CI
    is narrow by construction.
  - Every simulated arm is re-drawn 40 times.
  - K_boot is a smaller common size that every replicate reaches. There the device's shots are bootstrapped:
    200 resamples of 4 000 shots per circuit, with replacement. That makes the device CI a sampling CI, comparable
    with the re-drawn arms'.
  - The bootstrap is checked on one fixed draw of the noiseless and model arms, against 40 fresh draws of the same arm:
    its energy spread at K_boot is 0.60–1.14× the true one (median 0.9), and its median shifts by ≤ 0.002.
  - Differences use all pairs of independent replicates.
  - The record's own 8-replicate medians (`headline_rows`, the numbers printed at collection) all fall inside the
    intervals below.

**Equal subspace size: the headline.** Relative energy error (E_K − E0)/|E0| at K = K_common.

| model | n | K | **device** | noiseless Trotter | noise model | noise model (subm.) | ideal gs samples | uniform | CIPSI | local moves | device + rec (record, B = 8) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| XXZ Δ = 1 | 12 | 445 | **0.0315 [0.0238, 0.0398]** | 0.0297 [0.0233, 0.0387] | 0.0377 [0.0280, 0.0463] | 0.0382 [0.0285, 0.0506] | 0.00302 [0.00269, 0.00375] | 0.249 [0.181, 0.327] | 0.00668 | 0.00636 | 0.0564 [0.0493, 0.0639] |
| TFIM h = 1 | 12 | 1 275 | **0.0213 [0.0204, 0.0224]** | 0.0180 [0.0171, 0.0191] | 0.0248 [0.0234, 0.0265] | 0.0254 [0.0238, 0.0269] | 0.0150 [0.0143, 0.0159] | 0.144 [0.097, 0.214] | 0.0109 | 0.0214 | – |
| XXZ Δ = 1 | 24 | 2 116 | **0.151 [0.150, 0.152]** | 0.124 [0.122, 0.126] | 0.139 [0.137, 0.141] | 0.142 [0.140, 0.145] | 0.215 [0.202, 0.229] | 0.593 [0.546, 0.642] | 0.0905 | 0.125 | 0.177 [0.173, 0.179] |
| TFIM h = 1 | 24 | 6 269 | **0.0589 [0.0584, 0.0593]** | 0.0568 [0.0561, 0.0577] | 0.0636 [0.0629, 0.0643] | 0.0647 [0.0640, 0.0656] | 0.0735 [0.0711, 0.0751] | 0.437 [0.369, 0.503] | 0.0369 | 0.0424 | – |
| XXZ Δ = 1 | 48 | 2 219 | **0.291 [0.290, 0.292]** | 0.268 [0.266, 0.270] | 0.274 [0.272, 0.276] | 0.275 [0.272, 0.277] | 0.452 [0.420, 0.490] | 0.727 [0.656, 0.751] | 0.207 | 0.216 | 0.307 [0.305, 0.311] |
| TFIM h = 1 | 48 | 8 139 | **0.106 [0.105, 0.106]** | 0.0988 [0.0979, 0.0998] | 0.110 [0.108, 0.112] | 0.110 [0.109, 0.111] | 0.157 [0.150, 0.165] | 0.589 [0.489, 0.621] | 0.0787 | 0.0835 | – |

**Verdicts with CIs.** Differences are in the same units. A positive number means the device is worse. "CIPSI-equal
K" is the CIPSI subspace size that matches the device's error at K_common.

| model | n | device − noiseless, K_common (subset CI) | device − noiseless, K_boot (bootstrap CI) | device − noise model, K_common | device − noise model, K_boot | device − CIPSI, K_common | device / CIPSI | CIPSI-equal K |
|---|---|---|---|---|---|---|---|---|
| XXZ | 12 | +0.0018 [−0.0102, +0.0126] | +0.0018 [−0.0111, +0.0157] (K = 422) | −0.0061 [−0.0187, +0.0067] | −0.0058 [−0.0196, +0.0089] | +0.0248 [0.0171, 0.0331] | 4.7 | 206 of 445 |
| TFIM | 12 | +0.0032 [0.0018, 0.0047] | +0.0034 [0.0012, 0.0057] (K = 1 051) | −0.0036 [−0.0055, −0.0016] | −0.0029 [−0.0055, −0.0006] | +0.0104 [0.0095, 0.0115] | 1.96 | 815 of 1 275 |
| XXZ | 24 | +0.0269 [0.0247, 0.0289] | +0.0276 [0.0235, 0.0319] (K = 1 402) | +0.0118 [0.0092, 0.0140] | +0.0132 [0.0079, 0.0185] | +0.0604 [0.0594, 0.0618] | 1.67 | 351 of 2 116 |
| TFIM | 24 | +0.0020 [0.0010, 0.0029] | +0.0021 [0.0008, 0.0036] (K = 4 193) | −0.0047 [−0.0056, −0.0038] | −0.0043 [−0.0059, −0.0025] | +0.0220 [0.0215, 0.0225] | 1.60 | 1 054 of 6 269 |
| XXZ | 48 | +0.0227 [0.0205, 0.0253] | +0.0185 [0.0147, 0.0232] (K = 1 377) | +0.0166 [0.0143, 0.0190] | +0.0144 [0.0107, 0.0189] | +0.0835 [0.0831, 0.0848] | 1.40 | 92 of 2 219 |
| TFIM | 48 | +0.0068 [0.0055, 0.0080] | +0.0060 [0.0045, 0.0075] (K = 5 318) | −0.0044 [−0.0062, −0.0027] | −0.0046 [−0.0067, −0.0027] | +0.0269 [0.0261, 0.0276] | 1.34 | 817 of 8 139 |

- **Device ≈ noiseless Trotter samples?**
  - **XXZ n = 12: yes.** The difference is +0.002, with intervals [−0.010, +0.013] (K_common) and [−0.011, +0.016]
    (K_boot).
  - **TFIM: almost.** The device is worse by +0.002 to +0.007, and every CI excludes zero. That is 18 % (n = 12), 3.5 %
    (n = 24) and 6.9 % (n = 48) of the noiseless error.
  - **XXZ n = 24 and 48: no.** The device is worse by +0.027 [0.025, 0.029] and +0.023 [0.021, 0.025], i.e. 22 % and
    8.5 % of the noiseless error. The bootstrap at K_boot agrees.
- **Device vs the noise model.** It is the opposite for the two families.
  - **XXZ n = 24 and 48:** the device is *worse* than the model, by +0.012 and +0.017.
  - **TFIM, every n:** the device is *better* than the model, by 0.003–0.005 (CIs exclude zero).
  - **XXZ n = 12:** the two are indistinguishable.
  - The model's global depolarising error replaces a shot with a uniform string. For the TFIM every such string is a
    legal, distinct and useless configuration. The device's local errors leave shots near the ideal ones instead.
- **CIPSI still wins? Yes, at every (family, n).** Every device − CIPSI interval excludes zero by a wide margin (lower
  ends 0.0095–0.083), and the device / CIPSI ratio is 1.3–4.7.
  - At n = 48, CIPSI reaches the device's K_common error with **92 configurations instead of 2 219** for XXZ (24×
    fewer) and 817 instead of 8 139 for the TFIM (10×).
  - It reaches the device's full pool (2 336 / 11 527 distinct) with 94 / 988 configurations.

**XXZ sector fraction per circuit.** The device (95 % Wilson) is compared with the depolarising + readout model in
closed form (`hwanalysis.sector_fraction_model`, equal to `noise_model_draw` in expectation and tested against it):

- with the record's medians;
- with the submission-time medians;
- run.py's pre-registered prediction at `fake:fez` path medians (`results.json → hardware_predictions`);
- the same model with the error per CZ fitted to the device (last column).

| n | j | CZ (ISA) | device [95 %] | model, record medians | model, submission medians | run.py prediction (`fake:fez`) | model, fitted e per CZ |
|---|---|---|---|---|---|---|---|
| 12 | 0 | 0 | 0.907 [0.897, 0.915] | 0.920 | 0.907 | 0.933 | 0.907 |
| 12 | 1 | 45 | 0.756 [0.743, 0.769] | 0.838 | 0.818 | 0.831 | 0.773 |
| 12 | 2 | 78 | 0.699 [0.684, 0.713] | 0.791 | 0.767 | 0.782 | 0.693 |
| 12 | 3 | 111 | 0.618 [0.603, 0.633] | 0.747 | 0.721 | 0.714 | 0.624 |
| 12 | 4 | 144 | 0.577 [0.562, 0.592] | 0.706 | 0.678 | 0.680 | 0.565 |
| 24 | 0 | 0 | 0.809 [0.796, 0.821] | 0.825 | 0.827 | 0.882 | 0.809 |
| 24 | 1 | 93 | 0.537 [0.522, 0.553] | 0.684 | 0.661 | 0.688 | 0.555 |
| 24 | 2 | 162 | 0.453 [0.438, 0.468] | 0.608 | 0.575 | 0.592 | 0.434 |
| 24 | 3 | 231 | 0.362 [0.348, 0.378] | 0.544 | 0.504 | 0.513 | 0.350 |
| 24 | 4 | 300 | 0.275 [0.261, 0.289] | 0.488 | 0.445 | 0.419 | 0.292 |
| 48 | 0 | 0 | 0.602 [0.586, 0.617] | 0.706 | 0.698 | 0.728 | 0.602 |
| 48 | 1 | 189 | 0.324 [0.309, 0.338] | 0.456 | 0.440 | 0.405 | 0.287 |
| 48 | 2 | 330 | 0.200 [0.188, 0.212] | 0.352 | 0.336 | 0.297 | 0.194 |
| 48 | 3 | 471 | 0.129 [0.119, 0.140] | 0.279 | 0.265 | 0.224 | 0.151 |
| 48 | 4 | 612 | 0.089 [0.080, 0.098] | 0.229 | 0.217 | 0.191 | 0.131 |

Pooled over the five circuits, the device is in sector for 0.711 [0.705, 0.718], 0.487 [0.480, 0.494] and 0.269
[0.263, 0.275] of its shots at n = 12 / 24 / 48. The model gives 0.80 / 0.63 / 0.40 with the record's medians.

- **Readout (j = 0).**
  - At n = 12 the readout-only point matches the submission medians exactly (0.907 vs 0.907).
  - At n = 48 it is 0.602 against 0.698. The 48-qubit path has readout outliers that a median hides. The product
    states measure them directly (`readout_j0`):
    - Néel P(1 → 0): median 1.0 %;
    - P(0 → 1): median 0.64 %, mean 1.3 %, and 5.0 % on site 24 (qubit 65), from the Néel circuit.
  - A symmetric readout error of 0.83 / 0.93 / 1.23 % reproduces the j = 0 fractions at n = 12 / 24 / 48.
- **Gates.** With the j = 0 point as the readout term, the error per (ISA) CZ that the model needs is:

  | n | fitted e per CZ [95 %, parametric bootstrap] | χ² (3 dof) |
  |---|---|---|
  | 12 | 4.8 [4.6, 5.0] × 10⁻³ | 10 |
  | 24 | 5.3 [5.1, 5.5] × 10⁻³ | 19 |
  | 48 | 5.5 [5.3, 5.7] × 10⁻³ | 106 |

  That is 1.8–2.3× the calibration's CZ medians (2.3–2.7 × 10⁻³), and the model's shape is wrong at n = 48.
- **The leakage is neither uniform nor symmetric.**
  - At n = 48, j = 4 the device sits *below* the uniform-string floor: 0.089 against C(48, 24)/2⁴⁸ = 0.115.
  - Its mean Hamming weight is 26.61 ± 0.03 instead of 24. 84 % of the shots are heavier than n/2, against 7 %
    lighter.
  - Six of the 48 sites carry 74 % of the excess excitation P(1)_device − P(1)_noiseless (figure, panel b):
    qubit 49 +0.61, 143 +0.40, 3 +0.34, 5 +0.21, 109 +0.20 and 25 +0.19.
  - The excess grows with the gates; at j = 0 every site is within 0.05.
  - Qubit 143 is on all three paths and is excited in each: +0.31 (TFIM n = 12), +0.18 (XXZ n = 24), +0.40
    (XXZ n = 48) at j = 4. Qubits 91 and 109 repeat between the n = 24 and n = 48 circuits.
  - This is localised excitation on a few qubits or couplers, of the kind leakage or a drifted coupler produces. The
    calibration medians and a global depolarising model cannot express it.
  - At n = 12 the weight drifts slightly *down* instead (5.94 ± 0.01 vs 6), the T1 direction.

**Equal shots and sample quality** (20 000 shots each).

- Device intervals are the observed value ± 1.96 bootstrap SD. The bootstrap's SD is 0.57–0.85× the true one for
  distinct counts and 0.59–1.34× for full-pool energies (checked as above), so the device's distinct-count interval is
  too narrow by up to 1.75×.
- The other arms show the median [2.5, 97.5 %] of 40 draws.
- The TFIM is in sector by construction (flip-symmetrised), so it has no sector column.

| model | n | arm | in sector | distinct in sector | W | XEB_gs | full-pool rel. error |
|---|---|---|---|---|---|---|---|
| XXZ | 12 | **device** | 0.711 [0.705, 0.718] | 730 ± 12 | 0.998 [0.994, 1] | 0.912 [0.901, 0.922] | 0.0011 [0, 0.0032] (clipped at 0) |
| | | noiseless | 1 | 704 [693, 713] | 0.996 [0.993, 0.997] | 1.10 [1.10, 1.11] | 0.0025 [0.0016, 0.0040] |
| | | noise model | 0.800 [0.795, 0.804] | 815 [800, 834] | 0.997 [0.993, 0.999] | 0.958 [0.950, 0.966] | 0.0021 [0.0008, 0.0038] |
| | | ideal gs | 1 | 462 [450, 476] | 0.996 [0.996, 0.997] | 1.00 [0.99, 1.01] | 0.0024 [0.0020, 0.0028] |
| TFIM | 12 | **device** | – | 1 491 ± 25 | 0.971 [0.964, 0.979] | 2.12 [2.10, 2.15] | 0.0151 [0.0138, 0.0163] |
| | | noiseless | – | 1 343 [1 316, 1 367] | 0.968 [0.964, 0.971] | 2.51 [2.49, 2.53] | 0.0162 [0.0152, 0.0171] |
| | | noise model | – | 1 772 [1 748, 1 792] | 0.986 [0.984, 0.988] | 2.22 [2.20, 2.24] | 0.0095 [0.0084, 0.0106] |
| XXZ | 24 | **device** | 0.487 [0.480, 0.494] | 2 228 ± 41 | 0.110 [0.107, 0.113] | 6.00 [5.91, 6.10] | 0.149 [0.146, 0.153] |
| | | noiseless | 1 | 2 945 [2 909, 3 028] | 0.164 [0.159, 0.167] | 11.2 [11.1, 11.2] | 0.111 [0.109, 0.112] |
| | | noise model | 0.630 [0.625, 0.637] | 2 664 [2 615, 2 748] | 0.129 [0.126, 0.133] | 7.54 [7.46, 7.62] | 0.132 [0.131, 0.134] |
| | | ideal gs | 1 | 11 250 [11 201, 11 350] | 0.589 [0.586, 0.592] | 1.02 [0.98, 1.04] | 0.112 [0.110, 0.114] |
| TFIM | 24 | **device** | – | 7 514 ± 63 | 0.274 [0.270, 0.278] | 7.53 [7.43, 7.64] | 0.0563 [0.0555, 0.0570] |
| | | noiseless | – | 6 552 [6 481, 6 616] | 0.279 [0.274, 0.285] | 9.87 [9.80, 9.93] | 0.0561 [0.0556, 0.0571] |
| | | noise model | – | 8 747 [8 626, 8 829] | 0.261 [0.257, 0.266] | 7.72 [7.60, 7.82] | 0.0593 [0.0589, 0.0602] |
| XXZ | 48 | **device** | 0.269 [0.263, 0.275] | 2 336 ± 46 | 9.4 [9.1, 9.8] × 10⁻⁴ | 107 [104, 110] | 0.290 [0.287, 0.293] |
| | | noiseless | 1 | 8 846 [8 772, 8 898] | 3.2 [3.1, 3.2] × 10⁻³ | 311 [309, 314] | 0.221 [0.219, 0.222] |
| | | noise model | 0.404 [0.399, 0.409] | 3 244 [3 140, 3 315] | 1.6 [1.5, 1.7] × 10⁻³ | 164 [161, 166] | 0.264 [0.261, 0.266] |
| | | ideal gs | 1 | 19 984 [19 978, 19 989] | 1.6 [1.5, 1.8] × 10⁻³ | 1.05 [0.91, 1.23] | 0.383 [0.370, 0.409] |
| TFIM | 48 | **device** | – | 11 527 ± 64 | 0.0231 [0.0228, 0.0235] | 75.1 [73.6, 76.7] | 0.0999 [0.0990, 0.101] |
| | | noiseless | – | 8 597 [8 490, 8 644] | 0.0221 [0.0218, 0.0224] | 144 [143, 146] | 0.0978 [0.0970, 0.0986] |
| | | noise model | – | 11 837 [11 754, 11 953] | 0.0198 [0.0190, 0.0202] | 88.4 [87.1, 90.5] | 0.103 [0.102, 0.104] |
| | | ideal gs | – | 19 792 [19 760, 19 815] | 0.0166 [0.0160, 0.0174] | 0.96 [0.80, 1.21] | 0.135 [0.131, 0.139] |

- **XXZ at n = 48: noise costs configurations.**
  - The device keeps 2 336 distinct in-sector configurations, 26 % of the noiseless 8 846 and 72 % of the model's
    3 244.
  - Its XEB_gs falls to 107 (noiseless 311, model 164), and it captures W = 9.4 × 10⁻⁴ of the ground-state weight
    (noiseless 3.2 × 10⁻³).
  - At equal shots it ends at 0.290 vs 0.221 noiseless.
- **TFIM: noise adds configurations, and they are as good as the noiseless ones.**
  - At n = 48 the device has 11 527 distinct configurations against 8 597, and the equal-shot error is 0.0999 vs
    0.0978.
  - At n = 24 the two are equal within the CIs (0.0563 vs 0.0561).
- **n = 12 is trivial, as predicted (§5.2).** The device's full pool lands within 0.11 % (XXZ) and 1.5 % (TFIM) of
  E0.

**K-dependence at n = 48.** Relative error vs subspace size. The device is the median over 50 re-orderings of its pool
(subset CI); the last device entry is its full pool with the bootstrap CI. The noiseless arm uses 40 fresh draws.
CIPSI is deterministic.

| K | XXZ device | XXZ noiseless | XXZ CIPSI | device / CIPSI | TFIM device | TFIM noiseless | TFIM CIPSI | device / CIPSI |
|---|---|---|---|---|---|---|---|---|
| 16 | 0.425 [0.413, 0.443] | 0.418 [0.404, 0.433] | 0.373 | 1.14 | 0.217 [0.210, 0.274] | 0.216 [0.207, 0.223] | 0.186 | 1.17 |
| 64 | 0.400 [0.385, 0.424] | 0.379 [0.368, 0.402] | 0.300 | 1.34 | 0.194 [0.187, 0.205] | 0.191 [0.182, 0.207] | 0.139 | 1.40 |
| 256 | 0.354 [0.340, 0.367] | 0.321 [0.312, 0.336] | 0.273 | 1.29 | 0.161 [0.156, 0.174] | 0.154 [0.148, 0.160] | 0.126 | 1.28 |
| 1 024 | 0.303 [0.299, 0.310] | 0.285 [0.283, 0.287] | 0.220 | 1.38 | 0.135 [0.133, 0.138] | 0.132 [0.131, 0.133] | 0.0987 | 1.37 |
| 2 048 | 0.291 [0.291, 0.294] | 0.270 [0.267, 0.272] | 0.209 | 1.40 | 0.127 [0.126, 0.129] | 0.124 [0.123, 0.125] | 0.0907 | 1.40 |
| 2 336 (XXZ device full pool) | 0.290 [0.287, 0.293] | 0.266 [0.265, 0.269] | 0.206 | 1.41 | – | – | – | – |
| 4 096 | – | 0.248 [0.246, 0.250] | 0.195 | – | 0.117 [0.117, 0.118] | 0.112 [0.111, 0.113] | 0.0843 | 1.39 |
| 8 192 | – | 0.223 [0.222, 0.225] | 0.181 | – | 0.106 [0.105, 0.106] | 0.0987 [0.0977, 0.0997] | 0.0786 | 1.34 |
| 11 527 (TFIM device full pool) | – | – | – | – | 0.0999 [0.0990, 0.101] | – | 0.0742 | 1.35 |

- **The gap to CIPSI opens over the first decade of K and then holds.** The device / CIPSI ratio goes from 1.14–1.17
  at K = 16 to 1.28–1.41 from K = 64 on, for both models.
- **Neither curve is catching up.** From K = 1 024 to the device's full pool, the device gains 4 % (XXZ, to K = 2 336)
  and 26 % (TFIM, to K = 11 527). CIPSI gains 6 % and 25 % over the same range.
- **Where noise shows.** At K ≤ 64 the device and the noiseless samples agree within their CIs. For XXZ a gap of
  0.02–0.03 is resolved from K ≈ 256 on; for the TFIM the gap stays ≤ 0.007.
- **The XXZ device stops at K = 2 336,** because it has no more distinct in-sector configurations. The noiseless
  circuits reach 8 846, and CIPSI any K.

**Reading.**

1. **The device samples are nearly noiseless-quality for the TFIM and measurably worse for the XXZ chain.**
   - **Within 0.002–0.007 of noiseless Trotter samples at equal K** for the critical TFIM, and better than the
     depolarising + readout model at every n.
   - **0.019–0.028 worse than noiseless** for XXZ at n = 24 and 48, and 0.012–0.017 worse than the model.
   - The difference is sector leakage. XXZ discards every wrong-weight shot, and at j = 4 the device keeps 0.82 /
     0.56 / 0.39 of the in-sector shots the calibration model predicts at n = 12 / 24 / 48 (0.089 vs 0.229 at
     n = 48).
2. **The model fails in both directions.**
   - It is too optimistic about leakage: an effective 5 × 10⁻³ per CZ against 2.6 × 10⁻³ calibrated, concentrated
     on a handful of qubits.
   - It is too pessimistic about what the noise does to the TFIM subspace: a global depolarising error injects
     uniform junk, while the device's errors stay local.
   - The `fake:fez` rehearsal at n = 12 sat between the two. Its sector fraction was 0.93 → 0.64, the device's 0.91 →
     0.58. Its equal-K energy, 0.032, matches the device's 0.0315.
3. **CIPSI still wins everywhere, and by more than noise costs.**
   - At n = 48 the device is 1.34–1.40× the CIPSI error at equal K.
   - Its best subspace, the full pool of 2 336 (XXZ) or 11 527 (TFIM) configurations, is matched by 94 or 988 CIPSI
     configurations.
   - The noiseless circuits lose to CIPSI too (§5.2), so removing the noise would not change the ordering. DMRG gives
     E0 exactly in 2 s.
4. **What the run certifies.** Every energy is a variational upper bound computed from the device's own bitstrings,
   so none of it rests on trusting the device. It measures sample quality under real noise at 48 qubits; it does not
   show an advantage.

## 6. Discussion & limitations

**What the device can and cannot certify.** Every SKQD energy is a variational upper bound computed exactly on a laptop
from the device's bitstrings. A device result is therefore checkable without trusting the device: a lower number is a
better subspace. But on the chains used here the referee is exact. DMRG takes seconds and is converged to 10⁻¹⁰, and the
classical selected-CI subspace is better than any sampled one at equal size from n = 24 on. Even the ideal device,
sampling the exact ground state, loses to CIPSI by 2× at n = 48. A hardware run here therefore measures **sample
quality under noise**: the sector fraction per circuit, the distinct configurations per shot, and the energy at equal K
against the noiseless and modelled arms. It cannot show an advantage, and no number in this experiment claims one.
The `ibm_fez` run (§5.9) measured exactly that, and CIPSI beat the device's subspace at every size by 1.3–4.7× in
energy error; at n = 48 a CIPSI subspace 25× (XXZ) or 12× (TFIM) smaller matches the device's full pool.
The 1-D points are classically exact at every size used. The heavy-hex patch is DMRG-converged to 0.09 % (XXZ) or
10⁻⁷ (TFIM), so it is classically tractable too.

**Why sampling loses here.** The XXZ and critical TFIM ground states are not concentrated: W from 20 000 ideal samples
falls from 0.59 at n = 24 to 0.002 at n = 48 (XXZ). A subspace energy needs configurations that H connects, not merely
probable ones. Selected CI builds exactly that, and short-time Trotter states supply it by accident: they stay near the
reference, which is why they beat the ideal sampler. The concentrated case, TFIM h = 0.5, is where SKQD is accurate
(about 1 % at n = 48 for every structured sampler), and it is also the case where CIPSI is better still (0.73 %).
Reinholdt et al. (arXiv:2501.07231) found the same for QSCI in chemistry.

**The time step was tuned on the referee.** The dt that minimises the noiseless error was found with the exact answer
in hand, and it differs by 4× between n = 12 and n = 48. Without a referee, at the sizes where one would want SKQD, dt
has to be chosen by a proxy such as the variational energy itself. Lower is better, so that is legitimate, but it costs
device shots per dt. The D sweep shows that beyond D ≈ 4 the extra circuits do not help at n = 48.

**Noise.** The depolarising + readout model has no 1q, idle, crosstalk or leakage error. It is within 0.05 of
fake:fez's sector fraction at n = 12, on the optimistic side, and it overstates the configuration diversity. On
`ibm_fez` the amount is measured (§5.9), and it differs by family:

- **XXZ: the model is too optimistic.** At j = 4 the device keeps 0.82 / 0.56 / 0.39 of the in-sector shots the model
  predicts (n = 12 / 24 / 48). That is an effective 4.8–5.5 × 10⁻³ per CZ, against calibration medians of
  2.3–2.7 × 10⁻³. Most of the excess sits on a few qubits (49, 143, 3), which get excited rather than depolarised.
- **TFIM: the model is too pessimistic** about the energy, because the device's errors stay local while the model
  injects uniform strings.

A calibration-median depolarising model is therefore not a reliable predictor of SKQD sample quality in either
direction. The j = 0 product states and the per-site P(1) are cheap diagnostics that are.
Configuration recovery does not help a half-filled spin chain: all occupations are 1/2 by symmetry, so it degrades to
random flips.

**Where this could become interesting.** Only where the referee stops being exact and the ground state is
concentrated:

- 2-D heavy-hex patches at 100+ qubits, where DMRG's χ grows exponentially with the width. The 40-qubit patch here is
  still a quasi-1-D strip with RCM bandwidth 6.
- Impurity-like or weakly correlated models in which a few configurations dominate.

Even there, the comparison to make is the one in §5.2: device samples against CIPSI and local-move subspaces at equal
size, with the variational energy as the score.

**Limitations.**

- One seed.
- D = 4 with one Trotter step per Krylov step.
- Shots fixed at 4 000 per circuit.
- The fake rehearsal covers n = 12 only. Aer's per-shot noisy trajectories at 24+ qubits are too slow on a shared CPU,
  and the harness picks Aer's method itself.
- The TFIM Z2 is handled by symmetrisation, not by a bitstring filter: P = ΠX is not diagonal in the Z basis.
- The ground-state sampler at n ≥ 24 uses the DMRG MPS compressed to χ = 64 (fidelity 1 − 3·10⁻⁹).
- One device job on one day, on one path per n.
- The final record's path and calibration metadata describe the fetch-time rebuild, not the qubits that ran. The noise
  model on the qubits that ran is therefore available only with the submission snapshot's all-qubit medians (§5.9).

## 7. Reproduce

```bash
cd experiments/45-krylov-quantum-diagonalization
uv sync
uv run pytest -q                                   # 34 tests, ≈ 18 s
uv run python run.py --quick                       # n = 12, two families, ≈ 16 s → results/quick/
uv run python run.py                               # full: 6 families × n ∈ {12, 24, 48} + heavy-hex 40, ≈ 6 min at load 40–60
uv run python run.py --replot                      # redraw figures from results/results.json
uv run python scripts/hardware_run_ibm.py --backend fake:fez                  # dry run (no key needed)
uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit --n 12  # local noisy rehearsal, ≈ 4 min
uv run python run.py --hardware results/hardware/exp45-krylov-qd_ibm_fez_db3ll7imb58s73880ej0.json   # offline device analysis (stored counts, no key)
```

`scripts/HARDWARE.md` documents the hardware job. Code map:

- `src/krylov_qd/models.py`: Hamiltonians, matrix elements, families and dt.
- `subspace.py`: projected H, recovery.
- `exact.py`: ED, free fermions, DMRG, graph MPO.
- `lanczos24.py`: chunked sector Lanczos.
- `circuits.py`: Trotter circuits, device embedding, noiseless states.
- `states.py`: dense and MPS samplers.
- `heuristic.py`: CIPSI, local moves.
- `skqd.py`: arms at equal K.
- `pipeline.py`: one (family, n).
- `sweep.py`: dt.
- `layout.py`: device paths and patches.
- `hwanalysis.py`: offline analysis of a device record (re-check, CIs, sector leakage, per-site excess).
- `plots.py`.

## References

- K. Yu, J. Robledo-Moreno et al., *Quantum-centric algorithm for sample-based Krylov diagonalization*,
  arXiv:2501.09702 (2025). - N. Yoshioka et al., *Krylov diagonalization of large many-body Hamiltonians on a quantum
  processor*, Nat. Commun. 16, 5014 (2025), arXiv:2407.14431. - J. Robledo-Moreno et al., *Chemistry beyond exact
  solutions on a quantum-centric supercomputer*, arXiv:2405.05068 (SQD, configuration recovery).
- K. Kanno et al., *Quantum-selected configuration interaction*, arXiv:2302.11320. - M. Reinholdt et al., *Critical
  limitations in quantum-selected configuration interaction methods*, arXiv:2501.07231 (2025). - E. N. Epperly, L.
  Lin, Y. Nakatsukasa, *A theory of quantum subspace diagonalization*, SIAM J. Matrix Anal. Appl. 43, 1263 (2022),
  arXiv:2110.07492.
- B. Huron, J. P. Malrieu, P. Rancurel, J. Chem. Phys. 58, 5745 (1973) (CIPSI).
- P. Pfeuty, Ann. Phys. 57, 79 (1970) (TFIM free-fermion solution).
- S. R. White, Phys. Rev. Lett. 69, 2863 (1992) (DMRG); J. Gray, *quimb*, J. Open Source Softw. 3, 819 (2018).
- E. H. Lieb, Phys. Rev. Lett. 62, 1201 (1989) (ground-state spin on bipartite lattices).
