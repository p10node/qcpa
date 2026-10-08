# Holographic qubit-reuse sampling of 200-site matrix-product states on two and three Heron qubits: an exact-referee ruler for mid-circuit measure + reset error

**Abstract.** A matrix-product state (MPS) of L sites and bond dimension χ can be sampled with log₂χ + 1 qubits. One
physical qubit is reused L times through mid-circuit measurement and reset, and the bond register stays coherent in
between (sequential / "holographic" circuits; Schön et al. 2005, Foss-Feig et al. 2021). We build L ∈ {25, 50, 100,
200} chains of four exactly known states as 2–3-qubit dynamic circuits for IBM Heron:

- GHZ with the bond idling in the Z basis (GHZ-Z);
- GHZ with the bond idling in the X basis (GHZ-X; same ideal distribution as GHZ-Z);
- a χ = 2 Markov state with correlation length ξ = 5;
- a χ = 4 sequential-circuit approximation of the transverse-field Ising ground state at g = 1.2, with energy density
  within 3·10⁻⁶ of exact.

We also build the ξ = 5 state on L + 1 real qubits of a SWAP-free path, as a no-reuse baseline. Every number has an
exact referee: the MPS of the circuit contracted in numpy for any L, and a calibration noise model contracted the same
way. On the local `fake:fez` rehearsal (Aer with the device's calibration noise), the GHZ memory loses
1.66 ± 0.03 % per reuse (Z basis) and 1.57 ± 0.03 % (X basis). The calibration model predicts 1.67 % and 1.56 %.
A per-reuse noise fit gives bond damping ε_Z = 1.17 ± 0.04 % (T1 of the bond qubit gives 1.22 %) and coherence loss
ε_X = 1.04 ± 0.03 % (T2 gives 1.03 %). For ξ = 5 the error saturates: 3-site TVD 0.042–0.046 at every L up to 200,
and no growth of the per-reuse error along the chain. The 101-qubit unitary version is worse at equal L (TVD 0.18 vs
0.046 at L = 100), because its early sites wait up to 42 µs for the final readout.

On `ibm_fez` (job `db3l1jsvf2bc73ctcm60`, 23 QPU s, star 142–143–144; §5.9) the Z memory loses 2.34 ± 0.05 % per
reuse, close to the calibration model's 2.18 %. The X memory loses 9.50 ± 0.15 % per reuse, five times the model
(1.81 %); the fitted coherence loss ε_X = 9.35 ± 0.20 % is six times the T2 value (1.49 %). The excess is
equivalent to a 0.40 rad Z rotation of the bond qubit per measure + reset of its neighbour. The χ = 4 state shows that this excess is
mostly coherent, a phase rather than decoherence: its correlations decay *slower* than exact (decay ratio 1.07–1.08,
model 0.98). A bond phase of that size reproduces this (1.04–1.05 with no free parameter, 1.07 with the second bond's
phase fitted), and no stochastic channel does (0.93–0.95). The first readout of the reused qubit is as calibrated.
Later sites carry one-site record errors after a 1, from a reset that leaves the qubit in |1⟩ ≈ 3–4 % of the time,
and they grow along the chain. The ξ = 5 state keeps a 3-site TVD of 0.075–0.088 at every L ≤ 200
(model 0.062–0.064), while GHZ-Z grows from 0.18 to 0.40. The reused pair beats the 26–101-qubit path at equal L
(0.077–0.088 against 0.143–0.224). Every number is checked against an exact referee. The device characterises its own
measure-and-reset errors; nothing here is classically hard, and nothing says anything about advantage.

## 1. Background & gap

*Sequential and holographic circuits.* Every MPS with open boundaries can be generated sequentially, one site per
step, by a unitary acting on a χ-dimensional ancilla and a fresh site (Schön, Solano, Verstraete, Cirac, Wolf,
PRL 95, 110503 (2005), quant-ph/0501096). Foss-Feig et al. (PRR 3, 033002 (2021), arXiv:2005.03023) turned this into
an algorithm with an explicit hardware advantage in *qubit count*. A chain of any length, or an infinite one, is
simulated with the bond register plus one measured-and-reset qubit. They argue that errors in local observables do
not accumulate beyond the correlation length, because the transfer channel is contracting. Barratt et al. (npj QI 7,
79 (2021), arXiv:2003.12087) proposed the parallel version.

Demonstrations so far ran mostly on trapped ions (Quantinuum), where mid-circuit measurement has low crosstalk:

- holographic preparation of infinite MPS and measurement of their entanglement (Foss-Feig et al., PRL 128, 150504
  (2022), arXiv:2104.11235);
- holographic dynamics (Chertkov et al., Nat. Phys. 18, 1074 (2022), arXiv:2105.09324);
- general qubit-reuse compilation (DeCross et al., PRX 13, 041057 (2023), arXiv:2210.08039).

Smith et al. (PRR 4, L022020 (2022), arXiv:1910.05351) prepared sequential-circuit MPS on IBM devices, without reuse.

*Mid-circuit measurement on superconducting qubits.* Reading out one transmon dephases and Stark-shifts its
neighbours, and reset is a measurement plus a conditional flip, so it inherits the readout error (Rudinger et al.,
PRApplied 17, 014014 (2022), arXiv:2103.03008; Govia et al., NJP 25, 123016 (2023), arXiv:2207.04836).

*Gap addressed here.* We are not aware of an open, exactly refereed measurement of how fast a *long* reuse chain
(L = 200, 199 resets of one qubit) of a Heron device loses a stored correlation per reuse. Such a measurement would
separate relaxation from dephasing of the memory, and would check whether the error saturates for finite ξ as the
holographic argument says. This folder builds that measurement, rehearses it on the device's calibration model, and
reports one device run on `ibm_fez` (§5.9). This experiment extends 13 (MPO compression) and 23 (MPS models) of this
repo to hardware.

## 2. Problem formulation

**Sequential MPS.** The bond register has k qubits (χ = 2ᵏ) and the physical qubit p starts every step in |0⟩. With
U_step the step unitary,

  A^s = (⟨s|_p ⊗ 1) U_step (|0⟩_p ⊗ 1),  P(s₁ … s_L) = ‖A^{s_L} ⋯ A^{s₁} |ψ₀⟩‖²,

with the bond traced out at the end. Σ_s A^{s†}A^s = 1, so the trailing sites contract to the identity and every
marginal is local in the transfer channel E(ρ) = Σ_s A^s ρ A^{s†}:

  ⟨Z_i⟩ = tr E_Z E^{i−1}(ρ₀),  ⟨Z_i Z_{i+r}⟩ = tr E_Z E^{r−1} E_Z E^{i−1}(ρ₀),  E_Z = E₀ − E₁,

and P(x_i … x_{i+m−1}) is the same product with E_{x}. The bulk correlation length is ξ = −1/ln|λ*|, where λ* is the
largest-modulus eigenvalue of E (≠ 1) whose spectral projector couples to Z_i Z_{i+r}.

**States** (`src/holographic_mps/states.py`, `tfim.py`):

| family | χ | step (bond b, physical p) | init | Z-basis statistics | ξ |
|---|---|---|---|---|---|
| `markov(θ, z)` | 2 | Ry_b(θ), CX(b→p) | H_b | two-state Markov chain, flip prob. sin²(θ/2): ⟨Z_iZ_{i+r}⟩ = cosʳθ, ⟨Z_i⟩ = −sinθ cos^{i−1}θ | −1/ln cos θ |
| `markov(θ, x)` | 2 | H_b, Ry_b(θ), CX(b→p), H_b | — | identical to `markov(θ, z)` | same |
| `tfim4` | 4 | rotations + CZ(b0,p) CZ(b1,p) CZ(b0,p) CZ(b1,p), 31 parameters | — | rank-2 tensors, coherence-sensitive | 3.96 |

θ = 0 is GHZ (ξ = ∞), θ = 0.6116 gives ξ = 5 (`xi5`), and θ = π/2 is a product state (`prod`, ξ = 0).

The two memory bases are the controlled comparison of this experiment. Their ideal distributions are identical, but
during the ≈ 3.1 µs in which p is measured and reset, the Z-memory bond sits in |s⟩ and the X-memory bond in |±⟩.
Z-memory is therefore hit only by population errors (T1, bit flips). X-memory is hit by every coherence error: T2,
measurement-induced dephasing, Stark shifts. For GHZ, C(r) of the device decays only through noise, so λ_device is the
per-reuse survival of the memory.

The χ = 4 state is a "holoVQE" state. Its parameters minimise the infinite-chain energy density of
H = −Σ Z_iZ_{i+1} − g Σ X_i at g = 1.2, computed from the fixed point of E (12 seeded L-BFGS restarts, cached in
`src/holographic_mps/chi4_params.json` so that every run and `--job` re-analysis rebuilds bit-identical circuits). The
device measures Z only. The state is exact as a χ = 4 MPS, and its relation to the TFIM is documented in §5.2.

**Noise model** (`noise.py`). One reuse is modelled as an *instrument* on the bond register: p is initialised (with
reset error ε_r), then the gates run. Each 2q gate gets thermal relaxation over its duration plus the depolarising
remainder of its calibrated error (qiskit-aer's split). Each run of 1q gates is charged its number of sx pulses. Then
p is measured, the bond idles t_idle with thermal relaxation (T1, T2), and the recorded bit is flipped with
(P(1|0), P(0|1)). The same Chain code contracts the ideal instrument and the noisy one. The *calibration model* has no
free parameter. The *fit model* replaces the idle relaxation by free per-reuse amplitude damping γ, phase flip φ and
depolarising d on every bond qubit, with free readout, and optionally a free reset error. It reports
ε_Z = 1 − (1−γ)(1−d) and ε_X = 1 − √(1−γ)(1−2φ)(1−d).

## 3. Method

**Circuits** (`circuits.py`). The holographic circuit has one classical register `sites` of L bits
(`meta["final_register"]`). Per site it runs the step gates, measures p into sites[i] and resets p. During the
measure + reset the bond qubits carry an explicit `delay(t_meas + t_reset)`, rounded down to the target granularity.
The delay changes nothing on hardware (the bond idles that long anyway). It is the only way the Aer rehearsal applies
T1/T2 to the idle bond, because Aer's fake noise model puts no error on `measure` and none on idling qubits. It also
stops the optimiser from merging H_b … H_b across the measurement, which would silently turn X-memory into Z-memory
(test `test_transpiled_x_memory_keeps_its_basis_on_fake_heron`).

The unitary baseline runs the step gates and a SWAP on (q_i, q_{i+1}) of a path, so the bond moves on and the site
stays behind. The transpiler consolidates each block into 2 CZ. All sites are measured at the end, each after a delay
of 0.9 × (sites still to come) × the ISA per-site time, a lower bound of its real idle.

**Layout** (`device.py`, built from `backend.coupling_map`/`target` at build time). Outliers are dropped first. The
star (p; b0, b1) is chosen to minimise L·e_ro(p) + Σ_b t_idle(1/T1 + 1/T2) + n_2q·e_2q. The path is the lowest-error
window of the longest clean path, with outlier thresholds relaxed only as far as needed. Circuits are handed in at
device width; the harness pins the trivial layout and refuses SWAPs.

**Referees and predictions.** Each circuit gets:

1. the exact MPS (any L, numpy);
2. closed forms for the Markov family;
3. brute-force statevector checks at L ≤ 10;
4. the calibration model;
5. the calibration model with a reset error equal to p's mean readout error (IBM reset = measure + conditional X).

**Metrics** (`analysis.py`; shared by `run.py` and the hardware script; all with shot-noise CIs):

- ⟨Z_i⟩ ± SE, and the anchor-averaged connected correlation C̄(r) (anchors i < L/2, SE by 20 shot batches).
- The decay λ of C̄(r) from a weighted log-linear fit on the leading points above 3 SE. The exact and model curves are
  fitted on the *same points with the same weights*, so λ_device/λ_exact is the error per reuse even for the
  multi-mode χ = 4 correlator. Its SE is the larger of the fit SE and the spread of refits on 5 disjoint shot
  batches. The C̄(r) of one shot set are correlated across r, and the batch spread is up to 7× the fit SE.
- Windowed decay along the chain (4 windows).
- Bias build-up: ⟨Z_i⟩ − exact fitted to δ_∞(1 − μ^i), with the rate 1 − μ per reuse.
- Late-chain slope of ⟨Z_i⟩ − model, with batch-mean SE (stationarity test).
- χ² per site of ⟨Z_i⟩ against the exact and against the model.
- TVD and Bhattacharyya fidelity F of every 2- and 3-site window marginal. The per-site fidelity proxy is F of the
  3-site window.

**Controls at the same shot count:** an exact (ideal) sampler (the TVD floor), a uniform sampler, the product of exact
single-site marginals (removes the correlations), and the calibration model sampled at the same shots.

**Noise fit.** Weighted least squares of the fit model on all ⟨Z_i⟩ and C̄(r) of the 12 χ = 2 circuits jointly. The
residuals are correlated along the chain, so the parameter SEs come from refits on 5 disjoint shot batches, not from
the Jacobian. The fit is then transferred to χ = 4 with no free parameter, and also refitted on χ = 4 alone.

## 4. Experimental setup

| item | value |
|---|---|
| holographic | {ghz_z, ghz_x, xi5_z, tfim4} × L ∈ {25, 50, 100, 200}, 2 000 shots |
| unitary baseline | xi5_z, L ∈ {25, 50, 100} on 26 / 51 / 101 path qubits |
| backend | `fake:fez` (Heron r2, 156 q) through `qcore.hwjob` transpile (opt 3, trivial layout, no routing) + SamplerV2 local mode |
| rehearsal simulator | the fake backend's Aer noise model pruned to the 104 used qubits, T2 ≤ 2T1, one Aer thread; statevector for ≤ 12 active qubits, matrix_product_state for the path |
| seeds | 0 everywhere (transpiler, Aer, samplers, fit batches); holoVQE optimisation seed 0 |
| noiseless check | Aer statevector/density matrix, L = 8, 20 000 shots |
| TFIM reference | exact diagonalisation L = 20 (open), infinite-chain e₀(g) by quadrature |
| hardware run | `ibm_fez`, job `db3l1jsvf2bc73ctcm60` (2026-10-08, 23 QPU s): star p = 143, bonds 142 / 144; 101-qubit path; same 19 circuits × 2 000 shots (§5.9) |
| wall-clock | `run.py --quick` 48 s at load 14 (65–87 s at load 70–90); `run.py` (default plan) 752 s at load 60–78 (rehearsal 699 s, of which 454 s is the 101-qubit MPS circuit; 586–700 s in earlier runs at lower load); hardware dry run 3.5 s; harness fake rehearsal 729 s; `pytest` 31 tests in 22 s. 10-core laptop shared with other jobs (load average 25–90 during these runs) |

One Aer thread matters. With Aer's default parallel shots the same 4 000-shot holographic circuit took 16–23 s at
load 70, against 0.15 s single-threaded.

## 5. Results

§5.1–5.8 are copied from `results/results.json` (`run.py`, default plan). The hardware script's own rehearsal record
(`results/hardware/exp42-holographic-mps_fake_fez_local.json`) reproduces them with the same seeds. §5.9 is the
`ibm_fez` run. The figures of §5.5–5.7 show both: the device points on top, the fake:fez rehearsal faint.

### 5.1 Exact referees

| family | χ | CZ/site | ξ (transfer matrix) | ξ (closed form) | λ fitted on exact bulk C(r), r = 5–25 | bulk ⟨Z_iZ_{i+1}⟩ | brute-force TVD (L = 8; χ = 4: L = 6) |
|---|---|---|---|---|---|---|---|
| ghz_z, ghz_x | 2 | 1 | ∞ | ∞ | — | 1 | ≤ 6·10⁻¹⁶ |
| xi5_z, xi5_x | 2 | 1 | 5.000 | 5.000 | 0.81873 (= e^{−1/5}) | 0.8187 | ≤ 3·10⁻¹⁶ |
| xi15_z | 2 | 1 | 15.000 | 15.000 | 0.93551 | 0.9355 | 6·10⁻¹⁷ |
| prod_z | 2 | 1 | 0 | 0 | — | 0 | 8·10⁻¹⁷ |
| tfim4 | 4 | 4 | 3.958 | — | 0.77646 (transfer: 0.77675) | 0.4685 | 5·10⁻¹⁶ |

The contraction reproduces the closed forms to ≤ 2·10⁻¹⁴. The whole referee (covariance matrix and all 3-site
marginals) of a χ = 4, L = 300 chain takes 0.015 s; nothing here is expensive classically.

### 5.2 The χ = 4 state against the TFIM (g = 1.2)

| quantity | χ = 4 sequential MPS | exact |
|---|---|---|
| energy density | −1.4196150 | −1.4196193 (free fermions; rel. error 3.0·10⁻⁶) |
| ⟨X⟩, ⟨Z⟩ (bulk) | 0.7926, −2.8·10⁻⁵ (Z₂ symmetry kept) | —, 0 |
| ⟨Z₀Z_r⟩, r = 1…5 | 0.4685, 0.3072, 0.2186, 0.1628, 0.1239 | ED L = 20 centre: 0.4676, 0.3060, 0.2179, 0.1614, 0.1223 |
| correlation length | 3.96 sites | asymptotic 1/ln g = 5.48 (⟨ZZ⟩ ~ r^{−1/2} g^{−r}) |

For context, the best χ = 4 truncation of the exact L = 20 ground state discards at most 1.5·10⁻⁶ of weight per cut
(Σ 1.3·10⁻⁵, ‖ψ − ψ₄‖² ≤ 2.6·10⁻⁵). χ = 2 discards up to 3.8·10⁻⁴ per cut. So g = 1.2 is χ = 4-representable, and
the 4-CZ sequential ansatz reaches it. The device measures the MPS, not the TFIM. The TFIM numbers only say what this
MPS is.

### 5.3 Circuits on fake:fez (dry run) and budget

Star p = 2, b0 = 1, b1 = 3 (outlier level 0). Readout of p is 0.49 % (P(1|0) 0.15 %, P(0|1) 0.83 %). Bond T1 is
256 / 220 µs and T2 303 / 216 µs; CZ error is 0.38 % / 0.30 %. One reuse takes 3.27 µs (measure 1.56 + reset 1.58 µs
+ gates), so the bond loses 1.22 % of its population and 1.03 % of its coherence per reuse (bond 1).

| circuits | CZ | depth | SWAPs | qubits | duration |
|---|---|---|---|---|---|
| holo χ = 2, L = 25 / 50 / 100 / 200 | L | L | 0 | 2 | 80 / 162 / 326 / 654 µs |
| holo χ = 4, L = 25 / 50 / 100 / 200 | 4L | 4L | 0 | 3 | 91 / 184 / 370 / 742 µs |
| unitary, L = 25 / 50 / 100 | 2L | 2L | 0 | L + 1 | 12 / 22 / 42 µs |

The 101-qubit path needed outlier level 2. At level 0 the longest clean path is 32 qubits; at level 2 only 2 qubits
and 8 couplers are dropped. **QPU estimate: 19 circuits × 2 000 shots, Σ cost factor 42 → 29 QPU s** (`--full`:
41 circuits, 89 QPU s). The cost factor max(1, L/40) is about 2× the duration-based estimate for L = 200.

### 5.4 Noiseless check: the circuits sample the exact distribution

Aer, L = 8, 20 000 shots, TVD of the full 2⁸ distribution to the exact one, against an exact sampler at the same
shots:

| | ghz_z | ghz_x | xi5_z | xi5_x | tfim4 |
|---|---|---|---|---|---|
| holographic | 0.001 / 0.001 | 0.001 / 0.001 | 0.018 / 0.016 | 0.018 / 0.016 | 0.034 / 0.032 |
| unitary (path) | 0.003 / 0.001 | 0.003 / 0.001 | 0.017 / 0.016 | 0.017 / 0.016 | — |

Every circuit is at the sampling floor. The reset semantics the model assumes (measurement collapses the bond, reset
returns p to |0⟩ without touching the bond) are tested directly. The instrument model reproduces Aer's delay
relaxation and readout error within shot noise for GHZ-Z, GHZ-X and the χ = 4 state (`tests/test_aer.py`).

### 5.5 Fake:fez rehearsal: decay, drift and marginals

The decay ratio is λ/λ_exact on the same r points (1 − ratio = error per reuse). The model is the calibration model
(no free parameter). "Sampled" is the model drawn at 2 000 shots; "floor" is the exact sampler at 2 000 shots.

| circuit | L | decay ratio | model | TVD3 | model (sampled) | floor | F3 | late \|bias\| (model) | χ²/site ⟨Z⟩ vs model / vs exact | late slope z |
|---|---|---|---|---|---|---|---|---|---|---|
| holo_ghz_z | 25 | 0.9831 ± 0.0005 | 0.9833 | 0.079 | 0.087 (0.092) | 0.004 | 0.9620 | 0.179 (0.199) | 0.75 / 40.2 | -0.9 |
| holo_ghz_z | 50 | 0.9839 ± 0.0008 | 0.9833 | 0.128 | 0.137 (0.157) | 0.008 | 0.9524 | 0.321 (0.347) | 1.16 / 139.5 | +0.3 |
| holo_ghz_z | 100 | 0.9833 ± 0.0009 | 0.9833 | 0.199 | 0.207 (0.214) | 0.008 | 0.9255 | 0.513 (0.529) | 1.05 / 443.5 | +1.0 |
| holo_ghz_z | 200 | 0.9834 ± 0.0007 | 0.9833 | 0.272 | 0.278 (0.277) | 0.011 | 0.8865 | 0.665 (0.678) | 0.94 / 1031.6 | +0.3 |
| holo_ghz_x | 25 | 0.9845 ± 0.0009 | 0.9844 | 0.036 | 0.033 (0.034) | 0.004 | 0.9638 | 0.027 (0.014) | 0.64 / 1.7 | +1.2 |
| holo_ghz_x | 50 | 0.9838 ± 0.0009 | 0.9844 | 0.038 | 0.033 (0.044) | 0.008 | 0.9641 | 0.040 (0.019) | 0.83 / 2.5 | -1.3 |
| holo_ghz_x | 100 | 0.9841 ± 0.0007 | 0.9844 | 0.039 | 0.033 (0.038) | 0.008 | 0.9637 | 0.032 (0.025) | 0.74 / 2.5 | -0.9 |
| holo_ghz_x | 200 | 0.9844 ± 0.0003 | 0.9844 | 0.042 | 0.033 (0.040) | 0.011 | 0.9645 | 0.052 (0.031) | 1.03 / 4.2 | +0.6 |
| holo_xi5_z | 25 | 0.9775 ± 0.0080 | 0.9825 | 0.042 | 0.046 (0.046) | 0.026 | 0.9962 | 0.044 (0.063) | 0.98 / 5.4 | +0.7 |
| holo_xi5_z | 50 | 0.9925 ± 0.0034 | 0.9825 | 0.042 | 0.045 (0.045) | 0.017 | 0.9960 | 0.047 (0.060) | 1.03 / 5.2 | +0.8 |
| holo_xi5_z | 100 | 0.9836 ± 0.0040 | 0.9825 | 0.046 | 0.044 (0.048) | 0.021 | 0.9959 | 0.070 (0.060) | 1.10 / 8.0 | +1.0 |
| holo_xi5_z | 200 | 0.9836 ± 0.0025 | 0.9825 | 0.043 | 0.044 (0.045) | 0.019 | 0.9962 | 0.053 (0.060) | 1.02 / 7.2 | -0.3 |
| holo_tfim4 | 25 | 0.9844 ± 0.0216 | 0.9797 | 0.031 | 0.023 (0.031) | 0.026 | 0.9984 | 0.016 (0.020) | 0.94 / 1.4 | -0.6 |
| holo_tfim4 | 50 | 0.9996 ± 0.0135 | 0.9821 | 0.029 | 0.021 (0.028) | 0.020 | 0.9985 | 0.028 (0.022) | 1.25 / 2.0 | -2.7 |
| holo_tfim4 | 100 | 0.9893 ± 0.0117 | 0.9833 | 0.029 | 0.021 (0.031) | 0.023 | 0.9986 | 0.021 (0.022) | 0.99 / 1.6 | +0.7 |
| holo_tfim4 | 200 | 0.9913 ± 0.0125 | 0.9841 | 0.030 | 0.021 (0.031) | 0.022 | 0.9985 | 0.025 (0.022) | 0.98 / 1.8 | -1.0 |
| unit_xi5_z | 25 | 0.9871 ± 0.0100 | 0.9867 | 0.097 | 0.091 (0.089) | 0.026 | 0.9734 | 0.025 (0.027) | 1.12 / 13.2 | -0.7 |
| unit_xi5_z | 50 | 0.9940 ± 0.0058 | 0.9878 | 0.131 | 0.122 (0.120) | 0.017 | 0.9552 | 0.030 (0.044) | 0.86 / 19.7 | +1.8 |
| unit_xi5_z | 100 | 0.9763 ± 0.0038 | 0.9886 | 0.179 | 0.174 (0.175) | 0.021 | 0.9227 | 0.093 (0.083) | 1.15 / 61.7 | +0.1 |

![⟨Z_i⟩ along the 200-site chains](results/z_drift.png)
![C̄(r)](results/correlation_decay.png)

Reading the table:

- **GHZ-Z** is the memory under population errors. The correlation survives 0.9834 ± 0.0007 per reuse at L = 200,
  against 0.9833 predicted. The bias builds up towards |0⟩ at 1.53 ± 0.14 % per reuse (fit of ⟨Z_i⟩ at L = 200), the
  same per-reuse error seen in a different statistic. It reaches |⟨Z⟩| = 0.67 by the end of the chain, so TVD3 grows
  with L (0.08 → 0.27). Here errors *do* accumulate, because GHZ has ξ = ∞ and nothing forgets them.
- **GHZ-X** is the memory under coherence errors. It decays 0.9844 per reuse (model 0.9844) and carries almost no
  bias.
- **ξ = 5** is the holographic claim. TVD3 is 0.042, 0.042, 0.046, 0.043 at L = 25, 50, 100, 200 (model sampled
  0.046, 0.045, 0.048, 0.045, floor 0.017–0.026), and the bias saturates within a few sites at δ_∞ = 0.056 ± 0.006. The error is bounded by
  the correlation length, not by L.
- **χ = 4** reaches TVD3 0.029–0.031 against a floor of 0.020–0.026, with decay ratio 0.98–1.00 ± 0.012–0.022 (model
  0.98). ⟨Z_i⟩ is within χ² ≈ 1 of the model at every L.
- The windowed decay along the L = 200 chains is flat: GHZ-Z 0.9835, 0.9825, 0.9851, 0.9840 (± 0.0002–0.0006) and
  ξ = 5: 0.984, 0.988, 0.981, 0.984 (± 0.002). The late-chain slope of ⟨Z_i⟩ − model is within |z| ≤ 1.2 for every
  L = 200 circuit. The fake backend's noise is stationary by construction, and the analysis finds no accumulation
  beyond it, which is the null result a device run is tested against.

### 5.6 Implied error per reuse against the calibration

| quantity | rehearsal | calibration (bond qubit 1, t_idle = 3.14 µs) |
|---|---|---|
| model-free GHZ-Z loss per reuse (incl. gates) | 1.664 ± 0.034 % | 1.67 % (calibration model) |
| model-free GHZ-X loss per reuse (incl. gates) | 1.572 ± 0.027 % | 1.56 % (calibration model) |
| fit ε_Z (bond population, idle only) | 1.172 ± 0.044 % | 1 − e^{−t/T1} = 1.220 % |
| fit ε_X (bond coherence, idle only) | 1.043 ± 0.034 % | 1 − e^{−t/T2} = 1.032 % |
| fit γ / φ / d | 1.160 ± 0.047 % / 0.226 ± 0.023 % / 0.012 ± 0.010 % | 1.220 % / 0.211 % / 0 |
| fit readout P(1\|0), P(0\|1) | 0.08 ± 0.20 %, 1.14 ± 0.23 % | 0.15 %, 0.83 % |
| fit reset error (`--fit-reset`) | 0.0000 ± 0.0001 | 0 (Aer's reset is ideal) |
| χ = 4 own fit γ (both bonds) | 1.34 ± 0.06 % | T1 damping of bonds 1 / 3: 1.22 / 1.42 % (mean 1.32 %) |

The joint χ = 2 fit has χ²_red 0.63 over 1 689 statistics. With no free parameter, it predicts the χ = 4 circuits at
χ² per site 1.00 / 1.33 / 0.99 / 1.03 (⟨Z_i⟩) and 0.67 / 1.12 / 0.55 / 1.27 (C̄), and gives λ 0.706–0.719 against
the data's 0.709–0.732.

So the rehearsal recovers the calibration's T1, T2 and readout from 2-qubit reuse chains, to within 1–2 SE. This is
the closure test the device run needs. On hardware, any excess of ε_X over 1 − e^{−t/T2} is coherence loss that the
calibration does not report (measurement-induced dephasing of the neighbour of a measured qubit), and a non-zero
`reset_err` is the reset error. On `ibm_fez` the first is 6× and turns out to be mostly a coherent phase; the second
depends on the previous outcome (§5.9).

### 5.7 Reuse against real qubits at equal L (ξ = 5)

| L | holographic TVD3 / F3 (2 qubits) | unitary TVD3 / F3 (L + 1 qubits) | unitary model TVD3 | decay ratio holo / unitary |
|---|---|---|---|---|
| 25 | 0.042 / 0.9962 | 0.097 / 0.9734 | 0.091 | 0.978 / 0.987 |
| 50 | 0.042 / 0.9960 | 0.131 / 0.9552 | 0.122 | 0.993 / 0.994 |
| 100 | 0.046 / 0.9959 | 0.179 / 0.9227 | 0.174 | 0.984 / 0.976 |

![3-site window fidelity along the chain](results/holographic_vs_unitary.png)

On this calibration, the reused pair beats the laid-out chain at every L by 2–4× in TVD3. There are two causes:

1. *Readout.* Every site of the holographic chain is read by one good qubit (0.49 %). The path has 101 different
   readouts, up to 7.7 %, because the strict outlier filter leaves only 32 qubits in a line.
2. *Waiting.* In the unitary chain, early sites idle up to 42 µs before the final measurement. The L = 100 chain's
   first half has TVD3 0.23 against 0.13 for the second half, the opposite of the holographic profile.

The per-site correlation decay is similar (model 0.983 holographic, 0.987–0.989 unitary). The one 3σ departure
in this experiment is here: the unitary L = 100 chain decays 0.976 ± 0.004 against its model's 0.989. Its model is the
simplest in the folder (depolarising per CZ, no relaxation during gates), while its ⟨Z_i⟩ (χ² 1.15) and TVD3 (0.179 vs
0.175 sampled) agree. The reuse's 3.1 µs idle
costs the bond about 1.2 % per site, and the path's two CZ about 0.8 %. The large TVD gap therefore comes from readout
and waiting, not from the bond.

![decay ratio against L](results/decay_ratio_vs_L.png)
![χ = 4 state vs ED](results/tfim_chi4.png)

### 5.8 What the `--full` plan adds

`--full` adds L = 300 to every family, plus:

- `xi5_x`, which separates dephasing at finite ξ;
- `xi15_z`, a longer memory;
- `prod_z`, where only readout should be visible;
- `unit_ghz_z`, the GHZ ladder without reuse.

That is 41 circuits, 89 QPU s, all SWAP-free on fake:fez (dry run checked with
`scripts/hardware_run_ibm.py --backend fake:fez --full`; that record is not committed). The local rehearsal of
`--full` was not run in this session (≈ 25 min of Aer on a shared CPU).

### 5.9 Hardware run (`ibm_fez`, job `db3l1jsvf2bc73ctcm60`, 2026-10-08, 23 QPU s)

The default plan ran unchanged: 19 circuits × 2 000 shots in one SamplerV2 job, opt-level 3, no DD, no twirling,
submitted 08:14 UTC and fetched read-only with `--job` at 14:18 UTC; 23 QPU s against the 29.4 s estimate
(`scripts/HARDWARE.md`, "Outcome"). Star p = 143 (reused and measured), b0 = 142 (bond of every family), b1 = 144 (second
bond of χ = 4); the unitary baseline ran on a 101-qubit path at outlier level 2. One reuse idles the bond for
836 dt = 3.344 µs (measure 1.66 + reset 1.684 µs); the ISA durations are 3.45 µs per site for χ = 2 and 3.85 µs for
χ = 4 (690 / 770 µs at L = 200). Calibration of the star: T1 = 208 / 168 / 110 µs, T2 = 35 / 224 / 155 µs
(p / b0 / b1), CZ error 0.24 % / 0.27 %. Per reuse b0 should lose 1.97 % of its population (T1) and 1.49 % of its
coherence (T2). The readout of p was P(1|0) / P(0|1) = 0.07 % / 0.71 % in the submission snapshot and 1.15 % / 1.17 %
in the fetch-time cycle that the record's calibration model uses (T1, T2 and gate errors are identical in both).

Sources: every number below is a field of `results/hardware/exp42-holographic-mps_ibm_fez_db3l1jsvf2bc73ctcm60.json`
(`metrics.headline`, `metrics.per_circuit`, `metrics.noise_fit`), except those marked ‡, which come from the offline
re-analysis of the stored counts, `…_db3l1jsvf2bc73ctcm60_reanalysis.json` (`scripts/reanalyse_hardware.py`; no IBM
access). The re-analysis first rebuilds the calibration context from the record and reproduces every holographic
statistic of the record bit for bit (max deviation 0).

**Per circuit.** Decay ratio = λ_device/λ_exact on the same r points (1 − ratio = error per reuse), ± the larger of
the fit SE and the spread of 5 shot batches. "Model" is the calibration model of that day's star (no free parameter).
ξ_dev = −1/ln λ_device (delta-method SE); the exact ξ on the same r points is ∞ (GHZ), 5.00 (ξ = 5) and 3.25 (χ = 4;
3.96 from the transfer matrix). TVD3, F3 and the late-chain |bias| (mean |⟨Z_i⟩ − exact| over i > L/2) ± SE from
200 shot-bootstrap resamples ‡. "Floor" is the exact sampler at 2 000 shots.

| circuit | L | decay ratio | model | ξ_dev | TVD3 | model (sampled) | floor | F3 (model) | late \|bias\| (model) | χ²/site ⟨Z⟩ vs model / exact | late slope z |
|---|---|---|---|---|---|---|---|---|---|---|---|
| holo_ghz_z | 25 | 0.9754 ± 0.0019 | 0.9782 | 40.22 ± 3.15 | 0.176 ± 0.009 | 0.127 (0.133) | 0.004 | 0.9116 ± 0.0033 (0.9336) | 0.373 ± 0.018 (0.293) | 14.49 / 211.4 | -0.6 |
| holo_ghz_z | 50 | 0.9761 ± 0.0008 | 0.9782 | 41.27 ± 1.42 | 0.216 ± 0.008 | 0.199 (0.209) | 0.008 | 0.8891 ± 0.0038 (0.9088) | 0.519 ± 0.018 (0.496) | 1.08 / 454.9 | +2.2 |
| holo_ghz_z | 100 | 0.9769 ± 0.0011 | 0.9782 | 42.86 ± 2.16 | 0.307 ± 0.006 | 0.287 (0.293) | 0.008 | 0.8332 ± 0.0045 (0.8539) | 0.742 ± 0.012 (0.715) | 2.77 / 1552.4 | -0.4 |
| holo_ghz_z | 200 | 0.9771 ± 0.0007 | 0.9782 | 43.20 ± 1.38 | 0.396 ± 0.004 | 0.366 (0.375) | 0.011 | 0.7383 ± 0.0047 (0.7793) | 0.910 ± 0.005 (0.857) | 24.59 / 6045.6 | -2.5 |
| holo_ghz_x | 25 | 0.9057 ± 0.0042 | 0.9819 | 10.10 ± 0.47 | 0.146 ± 0.003 | 0.053 (0.054) | 0.004 | 0.8509 ± 0.0030 (0.9467) | 0.120 ± 0.017 (0.009) | 17.75 / 20.4 | +1.9 |
| holo_ghz_x | 50 | 0.9069 ± 0.0041 | 0.9819 | 10.24 ± 0.47 | 0.152 ± 0.003 | 0.053 (0.054) | 0.008 | 0.8440 ± 0.0024 (0.9467) | 0.126 ± 0.015 (0.015) | 25.66 / 30.9 | +0.3 |
| holo_ghz_x | 100 | 0.9043 ± 0.0021 | 0.9819 | 9.94 ± 0.23 | 0.152 ± 0.002 | 0.053 (0.056) | 0.008 | 0.8437 ± 0.0018 (0.9466) | 0.141 ± 0.013 (0.022) | 27.09 / 35.5 | +1.3 |
| holo_ghz_x | 200 | 0.9048 ± 0.0037 | 0.9819 | 10.00 ± 0.40 | 0.156 ± 0.002 | 0.053 (0.054) | 0.011 | 0.8409 ± 0.0015 (0.9466) | 0.125 ± 0.009 (0.027) | 23.89 / 34.5 | -0.0 |
| holo_xi5_z | 25 | 0.9665 ± 0.0121 | 0.9770 | 4.27 ± 0.23 | 0.088 ± 0.006 | 0.064 (0.064) | 0.026 | 0.9850 ± 0.0011 (0.9928) | 0.101 ± 0.015 (0.086) | 1.79 / 21.0 | +1.9 |
| holo_xi5_z | 50 | 0.9841 ± 0.0079 | 0.9770 | 4.63 ± 0.17 | 0.077 ± 0.004 | 0.063 (0.057) | 0.017 | 0.9872 ± 0.0007 (0.9929) | 0.069 ± 0.012 (0.082) | 0.99 / 14.6 | +0.3 |
| holo_xi5_z | 100 | 0.9627 ± 0.0044 | 0.9770 | 4.20 ± 0.08 | 0.077 ± 0.002 | 0.062 (0.064) | 0.021 | 0.9866 ± 0.0005 (0.9929) | 0.073 ± 0.008 (0.082) | 0.71 / 14.4 | +0.8 |
| holo_xi5_z | 200 | 0.9784 ± 0.0038 | 0.9770 | 4.51 ± 0.08 | 0.075 ± 0.002 | 0.062 (0.062) | 0.019 | 0.9871 ± 0.0003 (0.9929) | 0.077 ± 0.006 (0.082) | 1.07 / 13.6 | +0.0 |
| holo_tfim4 | 25 | 1.0777 ± 0.0076 | 0.9801 | 4.32 ± 0.13 | 0.072 ± 0.003 | 0.034 (0.041) | 0.026 | 0.9934 ± 0.0006 (0.9982) | 0.012 ± 0.005 (0.049) | 2.69 / 0.9 | -0.0 |
| holo_tfim4 | 50 | 1.0707 ± 0.0043 | 0.9820 | 4.17 ± 0.07 | 0.071 ± 0.002 | 0.036 (0.039) | 0.020 | 0.9937 ± 0.0004 (0.9981) | 0.024 ± 0.005 (0.052) | 4.51 / 1.4 | +1.7 |
| holo_tfim4 | 100 | 1.0686 ± 0.0051 | 0.9830 | 4.25 ± 0.09 | 0.071 ± 0.002 | 0.037 (0.044) | 0.023 | 0.9937 ± 0.0003 (0.9980) | 0.023 ± 0.005 (0.052) | 3.62 / 2.1 | +2.2 |
| holo_tfim4 | 200 | 1.0814 ± 0.0057 | 0.9838 | 4.34 ± 0.10 | 0.070 ± 0.001 | 0.037 (0.043) | 0.022 | 0.9937 ± 0.0002 (0.9980) | 0.033 ± 0.004 (0.052) | 2.13 / 2.4 | +1.4 |
| unit_xi5_z | 25 | 0.9776 ± 0.0137 | 0.9964 | 4.49 ± 0.28 | 0.143 ± 0.003 | 0.124 (0.124) | 0.026 | 0.9532 ± 0.0016 (0.9570) | 0.045 ± 0.010 (0.031) | 14.09 / 35.7 | +1.1 |
| unit_xi5_z | 50 | 0.9513 ± 0.0047 | 0.9814 | 4.00 ± 0.08 | 0.167 ± 0.002 | 0.142 (0.140) | 0.017 | 0.9338 ± 0.0012 (0.9466) | 0.072 ± 0.009 (0.046) | 12.66 / 52.9 | -0.5 |
| unit_xi5_z | 100 | 0.9669 ± 0.0100 | 0.9875 | 4.28 ± 0.19 | 0.224 ± 0.001 | 0.189 (0.189) | 0.021 | 0.8866 ± 0.0010 (0.9120) | 0.122 ± 0.007 (0.088) | 26.31 / 121.6 | -2.0 |

![⟨Z_i⟩ along the 200-site chains, device and rehearsal](results/z_drift.png)
![C̄(r): device (all L), rehearsal (L = 200), exact, models](results/correlation_decay.png)

**Per-reuse error against the calibration and against the rehearsal.** SEs from refits on 5 disjoint shot batches;
"calibration" is bond b0 = 142 over the 3.344 µs measure + reset (`metrics.noise_fit.calibration_values`); the
fake:fez columns are §5.6 (a different star, p = 2 / b0 = 1, same analysis).

| quantity | ibm_fez fit | ibm_fez calibration | fake:fez fit | fake:fez calibration |
|---|---|---|---|---|
| model-free GHZ-Z loss per reuse (decay, incl. gates) | 2.338 ± 0.047 % | 2.18 % (calibration model) | 1.664 ± 0.034 % | 1.67 % |
| model-free GHZ-X loss per reuse (decay, incl. gates) | **9.50 ± 0.15 %** | 1.81 % (calibration model) | 1.572 ± 0.027 % | 1.56 % |
| fit ε_Z (bond population, idle) | 2.098 ± 0.043 % | 1 − e^{−t/T1} = 1.969 % | 1.172 ± 0.044 % | 1.220 % |
| fit ε_X (bond coherence, idle) | **9.35 ± 0.20 %** | 1 − e^{−t/T2} = 1.485 % | 1.043 ± 0.034 % | 1.032 % |
| fit γ / φ / d | 2.098 ± 0.043 % / 4.19 ± 0.11 % / 0.000 ± 0.000 % | 1.969 % / 0.250 % / 0 | 1.160 / 0.226 / 0.012 % | 1.220 / 0.211 % / 0 |
| fit readout P(1\|0) | 0.00 ± 0.04 % | 1.15 % (fetch) / 0.07 % (submission) | 0.08 ± 0.20 % | 0.15 % |
| fit readout P(0\|1) | **4.99 ± 0.16 %** | 1.17 % (fetch) / 0.71 % (submission) | 1.14 ± 0.23 % | 0.83 % |
| χ²_red of the joint χ = 2 fit (1 689 statistics) | 5.45 | — | 0.63 | — |
| χ = 4 own fit γ (readout fixed) | 1.94 ± 0.51 % (χ²_red 51) | T1 damping of 142 / 144: 1.97 / 3.00 % | 1.34 ± 0.06 % | 1.22 / 1.42 % |
| χ = 2 fit → χ = 4, λ predicted vs device | 0.685 / 0.686 / 0.692 / 0.687 vs 0.794 / 0.787 / 0.791 / 0.794 | — | 0.706–0.719 vs 0.709–0.732 | — |

**(1) The X memory: a coherent phase on the bond, about 0.40 rad per reuse.** The two memories run on the same qubit
pair (142, 143), with identical ideal distributions and gate counts. The Z memory follows the calibration: GHZ-Z loses
2.34 ± 0.05 % per reuse, against 2.18 % (model), and the fit ε_Z = 2.10 ± 0.04 % is 1.07× the T1 value. That is a
small excess of 0.16 ± 0.05 % per reuse (3.3 SE). The X memory does not: 9.50 ± 0.15 % per reuse, flat in L
(0.9057, 0.9069, 0.9043, 0.9048 ± 0.002–0.004) and along the chain (L = 200 windows 0.9055 / 0.9054 / 0.8999 /
0.9054 ± 0.001). The GHZ-X correlation is left with a device correlation length ξ_dev ≈ 10. Relative to the calibration
model, the bond's X-basis correlation is multiplied by R_X = 0.9217 ± 0.0016 per reuse ‡. In the units one would use for
it:

| X-memory excess, expressed as | value ‡ |
|---|---|
| factor on the bond's X correlation per reuse, R_X = λ_device/λ_model | 0.9217 ± 0.0016 |
| stochastic phase flip per reuse, (1 − R_X)/2 | 3.92 ± 0.08 % |
| … per measurement (site readout + the reset's readout), (1 − √R_X)/2 | 2.00 ± 0.04 % |
| equivalent T_φ over the 3.344 µs window | 41.0 ± 0.9 µs (qubit 142: T2 224 µs, T1 168 µs) |
| coherent Z rotation per reuse, arccos R_X | 0.398 ± 0.004 rad |
| equivalent frequency offset over the window | 19.0 ± 0.2 kHz |
| for comparison, the Z memory: excess population loss per reuse, 1 − R_Z | 0.16 ± 0.05 % |

The calibration's T2 (224 µs on qubit 142) is a Hahn-echo number for an idle qubit. Here the bond sits with no echo for
3.344 µs next to a qubit that is measured, then measured again and conditionally flipped by the reset. During that
window it behaves as if T_φ were 41 µs. GHZ chains cannot tell whether this is decoherence or a deterministic phase:
the next step projects the bond, so a coherent Z rotation φ becomes a flip with probability sin²(φ/2), and the
correlation factor is cos φ either way. The χ = 4 state can tell. Its tensors are rank 2, so its Z statistics depend
on the bond coherences, and the two readings make opposite predictions:

| per-reuse channel added to the calibration model (‡) | free | decay ratio, L = 25 / 50 / 100 / 200 | χ²/site ⟨Z⟩ | χ²/site C̄ |
|---|---|---|---|---|
| none (the calibration model) | 0 | 0.980 / 0.982 / 0.983 / 0.984 | 2.1–4.5 | 89–153 |
| the record's χ = 2 fit transferred (γ 2.1 %, stochastic phase flip 4.2 %, P(0\|1) 5 %) | 0 | 0.930 / 0.933 / 0.935 / 0.935 | 4.2–6.8 | 164–264 |
| failed reset after a 1 + static readout (HMM model R of (2)) | 0 | 0.940 / 0.943 / 0.944 / 0.945 | 1.3–1.9 | 102–177 |
| the GHZ-X excess as a stochastic phase flip (3.92 %) on both bonds | 0 | 0.932 / 0.935 / 0.937 / 0.937 | 1.8–4.2 | 145–239 |
| Rz(+0.398) on bond 142 | 0 | 0.727 / 0.726 / 0.724 / 0.725 | 1.7–4.1 | 244–392 |
| **Rz(−0.398) on bond 142** | 0 | **1.045 / 1.048 / 1.048 / 1.052** | 2.7–5.5 | 27–58 |
| **Rz(−0.398) on 142 + Rz(φ₁₄₄) on 144, φ₁₄₄ = 0.274 ± 0.016 rad** | 1 | **1.070 / 1.073 / 1.068 / 1.076** | 2.7–5.5 | **0.3–2.4** |
| Rz on both bonds, both fitted: (−0.224 ± 0.024, +0.523 ± 0.038) rad | 2 | 1.076 / 1.078 / 1.074 / 1.081 | 2.4–5.1 | 0.4–3.3 |
| device | — | 1.078 / 1.071 / 1.069 / 1.081 (± 0.004–0.008) | — | — |

(φ₁₄₄ SE from 5 shot batches; the 2-phase SEs are Jacobian SEs.)

Every stochastic channel tried pushes the χ = 4 decay ratio *down*: the record's χ = 2 fit transferred, the GHZ-X excess
as dephasing, the failed reset of (2), and the calibration model itself. A Z rotation of the bond pushes it *up*, if it
has the right sign. With the GHZ-X angle on bond 142 and nothing fitted, it gives 1.04–1.05. With bond 144's phase
fitted (one parameter; no χ = 2 circuit sees that qubit), it gives 1.07, and the C̄(r) χ²/site falls from 89–153 to
0.3–2.4. The tfim4 data alone fix mainly a combination of the two phases. A free two-phase fit has two minima:
(−0.22, +0.52) rad at χ²_red 2.55, and (−0.40, +0.27) at 2.77, which is the GHZ-X angle on bond 142. The ⟨Z_i⟩
χ²/site stays at 2.4–5.5 in all of them, so the phase is not the whole story there.

Why the ratio exceeds 1 (‡ `chi4_spectrum`): a decay ratio above 1 does not mean that correlations grow along the
chain (the windowed ratios are flat at 1.06–1.09, and C̄(r) falls monotonically). It means C̄(r) decays more slowly
in r than the exact one. With the fitted phases, the slowest mode of the transfer channel moves from 0.777 (ideal;
0.758 with the calibration noise) to 0.795. The two faster modes (0.608 and 0.473) merge into a complex pair of
modulus 0.584 that carries little weight. C̄(r+1)/C̄(r) becomes 0.77–0.80 from r = 1 (exact 0.66 → 0.78), as on
the device (0.78–0.81), and C̄(1) rises to 0.53 (exact 0.46, device 0.50–0.55). A coherent phase changes *which*
correlations the bond carries rather than damping them; a contracting stochastic channel can only damp.

A joint fit of GHZ-X and tfim4 (8 circuits) allows a phase per bond plus an outcome-dependent part, a failed reset and
a static readout. It reaches χ²_red 1.24 on ⟨Z_i⟩ and C̄ (per circuit 0.3–2.3 and 0.4–2.8), against 498 for the
calibration model on the same data ‡. On bond 142 it gives Rz(−0.370 ± 0.002) per reuse, plus Rz(−0.064 ± 0.002) more
when p was measured in 1. On bond 144 it gives Rz(+0.33 ± 0.19) plus (+0.17 ± 0.12). These are Jacobian SEs, which are
optimistic for correlated residuals. The readout/reset split of this fit (ρ₁ 0.3 %, P(0|1) 2.4 %) is not identifiable
from ⟨Z_i⟩ and C̄ alone; (2) uses the full strings.

That outcome dependence is what the GHZ-X *late bias* needs. An unconditional phase or symmetric dephasing leaves
⟨Z_i⟩ = 0, yet the device's GHZ-X drifts to +0.12–0.14 (model 0.009–0.027). The HMM transitions of the bond (‡, model
R, table below) are asymmetric: |+⟩ → |−⟩ (site 0 → 1) 4.49–4.81 % and |−⟩ → |+⟩ 5.68–5.88 % per reuse, against 1.00 /
1.05 % in the calibration model. The stationary bias of such a chain, (c − a)/(a + c), is 0.10 for the bond at
L = 200. The record errors of (2) add about +0.03, approximately 2[ρ₁ P(1)(1 − 2c) + e10 P(1) − e01 P(0)], for 0.13
against the observed 0.120–0.141. The joint fit reproduces it directly (+0.116 to +0.138). So the kick is slightly
larger when p was measured in |1⟩. A residual ZZ coupling to p while it sits in |1⟩ until the conditional X, or a
photon-number-dependent Stark shift, would do that; the data do not single out a mechanism. An unconditional
component of this size (≈ 19 kHz over the window) is what a measurement-induced Stark shift of a neighbouring
transmon, or a stale frame frequency of qubit 142, would produce. Both are coherent, and so in principle cancelled by
a virtual Rz per reuse. That correction is a prediction for a next run, not a result.

**(2) Readout and reset of p ‡.** The per-reuse fit has only a static readout to absorb one-site errors of the record.
It puts them all into P(0|1) = 4.99 ± 0.16 %, four times the calibration (P(1|0) goes to 0). The strings say this is
mostly the reset, and that it degrades with repetition:

- *Site 1.* Before the first reset, the ⟨Z_1⟩ of the 12 χ = 2 circuits give P(0|1) = 0.6 ± 0.9 % and
  P(1|0) = 0.2 ± 1.4 %. That is as calibrated, and 5.1 SE below 5 %.
- *Hidden-Markov fits* of the full strings. The hidden state is the true site value, whose transitions are persistent
  bond flips; the emissions are one-site errors of the record. Per-circuit transitions are free, P(s₁) is fixed by the
  referee, and SEs are from the Fisher information.

  | model (+ 24 per-circuit transition rates) | Δ log L vs P0 | ΔAIC vs best | readout P(1\|0) / P(0\|1) | site-1 P(0\|1) | failed reset after a true 1 / 0 |
  |---|---|---|---|---|---|
  | P0: readout, the same at every site | 0 | 256 | 0.44 ± 0.01 % / 4.00 ± 0.03 % | (same) | — |
  | P1: readout, site 1 separate | 93.2 | 74 | 0.44 ± 0.01 % / 4.04 ± 0.03 % | 1.38 ± 0.16 % | — |
  | R: static readout + failed reset | 116.9 | 26 | 0.38 ± 0.26 % / **1.13 ± 0.14 %** | (same) | **2.95 ± 0.14 %** / 0.07 ± 0.27 % |
  | RP: both | 132.0 | 0 | 0.45 ± 0.01 % / 0 (at bound) | 1.32 ± 0.15 % | 4.05 ± 0.03 % / 0 (at bound) |

  The bond transitions per reuse (model R; the other models agree within 0.1 %) are: GHZ-Z 0 → 1 0.22–0.32 %,
  1 → 0 2.57–3.40 % (calibration model 0.16 / 2.28 %); GHZ-X 4.49–4.81 % / 5.68–5.88 % (calibration 1.00 / 1.05 %);
  ξ = 5 9.49–9.64 % / 10.56–10.92 % (ideal 9.06 / 9.06 %).

  The models in which the one-site error depends on the *previous* true value (R, RP) beat every model in which it
  depends only on the current one. R beats P1 by 23.7 in log-likelihood at the same parameter count, and P0 by 116.9.
  RP is best by AIC, and it moves all of the bulk P(0|1) into the reset (ρ₁ = 4.05 %). In R, the static readout comes
  out at the calibration value (P(0|1) = 1.13 ± 0.14 % against 1.17 %), plus a reset that fails after a true 1 and
  leaves p in |1⟩. A failed reset flips the next site's record and, in these Markov circuits, leaves the bond alone.
  ρ₁ = 3–4 % is what the reset's own measurement would give with P(0|1) ≈ 3–4 %, reading p right after the site
  measurement.
- *Along the chain* the one-site glitch rate grows (isolated 1 0 1 among 1 · 1; GHZ-Z L = 200: from
  2.80 ± 0.29 % at sites 2–5 to 5.53 ± 0.44 % at sites 101–199). The measure + reset cycle of p therefore degrades over 200
  repetitions. Heating of p or of its resonator, or leakage that the conditional-X reset does not undo, would do this;
  the counts cannot separate them. Every model above assumes a stationary rate, so they describe the average.

| one-site glitch rate ‡ (shot bootstrap) | sites 2–5 | sites 6–20 | sites 21–50 | sites 51–100 | sites 101–199 |
|---|---|---|---|---|---|
| GHZ-Z, L = 200: 1 0 1 among 1 · 1 | 2.80 ± 0.29 % | 3.16 ± 0.20 % | 3.57 ± 0.17 % | 4.41 ± 0.26 % | 5.53 ± 0.44 % |
| GHZ-Z, L = 200: 0 1 0 among 0 · 0 | 0.80 ± 0.16 % | 0.75 ± 0.07 % | 0.79 ± 0.05 % | 0.67 ± 0.03 % | 0.60 ± 0.02 % |
| GHZ-X, L = 200: 1 0 1 among 1 · 1 | 2.96 ± 0.30 % | 4.46 ± 0.28 % | 4.41 ± 0.20 % | 5.04 ± 0.20 % | 4.67 ± 0.13 % |
| GHZ-X, L = 200: 0 1 0 among 0 · 0 | 1.13 ± 0.22 % | 1.70 ± 0.18 % | 1.74 ± 0.13 % | 1.98 ± 0.10 % | 1.84 ± 0.07 % |

(In GHZ-X a true flip and flip-back adds a·c ≈ 0.3 %; in GHZ-Z < 0.01 %.)

The `--fit-reset` variant of the per-reuse fit (a reset error that does not depend on the previous outcome, i.e. a
symmetric record flip) gives reset_err = 0.0000 ± 0.0004, e10 = 4.99 ± 0.10 %, χ²_red 5.46 ‡. It cannot represent an
error that follows a 1 only.

**(3) The ξ bound holds on the device.** ξ = 5: TVD3 is 0.088 / 0.077 / 0.077 / 0.075 (± 0.002–0.006) at
L = 25 / 50 / 100 / 200, flat in L, against the model's 0.064–0.062 (sampled 0.057–0.064) and the exact-sampler floor
0.017–0.026. ξ_dev = 4.27 / 4.63 / 4.20 / 4.51 (± 0.08–0.23), against 5.00 exact and 4.48 for the model. The bias
saturates at δ_∞ = 0.079–0.083 ± 0.005–0.008 (L ≥ 50; model late bias 0.082). The device error is 1.2–1.4× the
model's TVD3, but it is bounded by ξ and not by L. GHZ-Z, the ξ = ∞ control, accumulates: TVD3 grows 0.176 → 0.216 → 0.307 →
0.396 (model 0.127 → 0.366) as the bias builds up at 2.40 ± 0.06 % per reuse (L = 200) towards |0⟩. The GHZ-X TVD3 is
flat (0.146–0.156). The dephasing has given that chain a finite ξ_dev ≈ 10, so its error saturates too, at three times
the model. χ = 4: TVD3 0.070–0.072 at every L, twice the model's 0.034–0.037, flat in L.

**(4) Reuse against real qubits at equal L (ξ = 5).**

| L | holographic TVD3 / F3 (2 qubits) | model TVD3 (sampled) | unitary TVD3 / F3 (L + 1 qubits) | model TVD3 (sampled) | decay ratio holo / unitary (models) |
|---|---|---|---|---|---|
| 25 | 0.088 ± 0.006 / 0.9850 ± 0.0011 | 0.064 (0.064) | 0.143 ± 0.003 / 0.9532 ± 0.0016 | 0.124 (0.124) | 0.967 ± 0.012 / 0.978 ± 0.014 (0.977 / 0.996) |
| 50 | 0.077 ± 0.004 / 0.9872 ± 0.0007 | 0.063 (0.057) | 0.167 ± 0.002 / 0.9338 ± 0.0012 | 0.142 (0.140) | 0.984 ± 0.008 / 0.951 ± 0.005 (0.977 / 0.981) |
| 100 | 0.077 ± 0.002 / 0.9866 ± 0.0005 | 0.062 (0.064) | 0.224 ± 0.001 / 0.8866 ± 0.0010 | 0.189 (0.189) | 0.963 ± 0.004 / 0.967 ± 0.010 (0.977 / 0.987) |

![3-site window fidelity: holographic vs unitary, device and rehearsal](results/holographic_vs_unitary.png)

The twin's ranking holds by a larger margin: holographic TVD3 is 1.6 / 2.2 / 2.9× below the unitary chain's
(rehearsal 2.3 / 3.1 / 3.9× at a lower absolute level). The unitary chain is also 1.15–1.2× above its own calibration
model (χ²/site of ⟨Z_i⟩ 13–26). Its early sites, which wait longest for the final readout, are worst (L = 100: TVD3
0.264 in the first half against 0.183 in the second). Its decay ratio is not better than the reused pair's
(0.95–0.98 against 0.96–0.98): the per-site correlation loss is similar. The gap is readout of 101 different qubits and
idling, as predicted. The holographic chain pays its 9 % X-memory phase in none of these ξ = 5 circuits, because Z memory
is phase-blind.

![decay ratio against L, device and rehearsal](results/decay_ratio_vs_L.png)

**Pre-registered checks** (the list this section held before the run):

| # | check | prediction (rehearsal / model) | ibm_fez |
|---|---|---|---|
| 1 | GHZ-Z decay ratio vs model | agree within 1 SE | 0.9754–0.9771 ± 0.0007–0.0019 vs 0.9782: 1.1–2.6 SE below; model-free excess 0.16 ± 0.05 %/reuse |
| 2 | GHZ-X ratio, fit ε_X vs 1 − e^{−t/T2} | agree (no measurement-induced term in the twin) | **0.905 vs 0.982; ε_X 9.35 ± 0.20 % vs 1.49 %** — coherent bond phase, (1) |
| 3 | reset error | 0 on the fake | ρ₁ = 2.95 ± 0.14 % (R) / 4.05 ± 0.03 % (RP) after a 1 (HMM ‡); symmetric `reset_err` 0.0000 ± 0.0004 ‡ |
| 4 | late slope / windows | flat, \|z\| ≲ 2 | \|z\| ≤ 2.5 everywhere; GHZ-X and ξ = 5 windows flat; GHZ-Z L = 200 windows 0.9760 → 0.9721 (± 0.0004–0.002); one-site glitches grow along the chain, (2) |
| 5 | ξ = 5 TVD3 flat in L | 0.042–0.046 | 0.088 → 0.075, flat (1.7–2.1× the rehearsal, 1.2–1.4× the device model) |
| 6 | χ = 2 fit → χ = 4 | χ²/site ≈ 1 | fails: χ²/site ⟨Z⟩ 4.2–6.8, C̄ 164–264, λ 0.69 vs 0.79; own fit χ²_red 51 |
| 7 | holographic vs unitary ranking | 2–4× better TVD3 | 1.6–2.9× better |

**(5) What is refereed and what the device certifies.** Every comparison above is against an exact referee: the MPS
of the circuit contracted in numpy, the calibration noise model contracted the same way, or a classical HMM of the same
strings. The device certifies nothing beyond its own error budget. That budget is a measure + reset cycle on qubit 143
that costs its neighbour 142 a ≈ 0.40 rad phase (plus 1.07× T1 on population), a reset that leaves p in |1⟩ 3–4 % of the time after a 1, increasingly along the
chain, and a first readout as calibrated. Nothing here is classically hard: the
whole referee of a χ = 4, L = 300 chain takes 0.015 s. There is no advantage claim of any kind.

## 6. Discussion & limitations

*What is exactly checkable.* Everything. The Z-basis distribution of the χ = 2 Markov family is a classical two-state
Markov chain, and every χ ≤ 4 MPS is sampled exactly by the 16×16 contraction used as referee (0.015 s for L = 300).
The device cannot produce a number nobody can check, and it cannot show any advantage: this is a *ruler*, not a
demonstration of quantum computation (docs/04 §2, artefact 12). Its value is that the ideal answer is known to 10⁻¹⁵
at L = 200, so every deviation is device error, attributable per reuse.

*What only the device can tell.* The fake backend's noise model has no reset error (its reset is ideal plus T1),
no measurement-induced dephasing or Stark shift on the neighbours of a measured qubit, no leakage, no readout-resonator
heating over 200 measurements, and no drift. The rehearsal therefore *closes by construction*: the model recovers
the calibration within 1–2 SE (§5.6), which validates the analysis chain and not the device.

*What the device said (§5.9).* The headline is the X memory. On `ibm_fez` the bond qubit 142 keeps its Z-basis
memory as the calibration predicts (2.34 ± 0.05 % lost per reuse, model 2.18 %; fit ε_Z 2.10 ± 0.04 % against
1 − e^{−t/T1} = 1.97 %), but loses 9.50 ± 0.15 % of its X-basis memory per reuse, against 1.81 % (model) and
1 − e^{−t/T2} = 1.49 % (fit ε_X 9.35 ± 0.20 %, 6.3× the T2 value). The calibration's T2 is a Hahn-echo number of an
idle qubit; the bond here sits for 3.34 µs next to a qubit that is measured and reset, with no echo. The excess is
equivalent to a phase flip of 3.92 ± 0.08 % per reuse (2.00 ± 0.04 % per measurement, counting the reset's own
readout), to T_φ = 41 µs, or to a coherent Z rotation of 0.398 ± 0.004 rad per reuse (≈ 19 kHz over the window).
The GHZ chains cannot tell these apart, because every step projects the bond; the χ = 4 state can, and says
*coherent*: its correlations decay more slowly than exact (decay ratio 1.07–1.08), which a stochastic channel of that
size cannot produce (0.93–0.95) and a Z rotation of that size on bond 142 does (1.04–1.05 with no free parameter;
1.07 and a C̄(r) χ²/site of 0.3–2.4 with the second bond's phase fitted). A phase is calibratable: a virtual Rz per
reuse would remove most of the X-memory error. That correction is a prediction of this run, not a result. The
readout of p is as calibrated at the first measurement. After that, the record picks up one-site errors that follow a 1
at the previous site, ρ₁ = 3–4 %, consistent with a reset that leaves p in |1⟩, and that rate grows along the chain
(2.8 → 5.5 % in GHZ-Z). The per-reuse fit had folded these into a 5 % "readout" error. The ξ-bound holds on the
device, and reuse beats the laid-out chain at every L, by more than the twin predicted.

*Honesty checklist (docs/04 §5).*

1. Strongest classical method: the exact contraction, which is also the referee.
2. Proxy objective: none. The χ = 4 holoVQE energy is a proxy for the TFIM ground state, documented at 3·10⁻⁶; the
   device is scored against the MPS itself.
3. No repair step.
4. The χ = 4 parameters are a classical input; their quality is reported (§5.2).
5. No lossy preprocessing.
6. Simulable at every size (stated above).
7. Seeds and CIs on every number. Structure-removing controls are the product-of-marginals sampler (TVD3 0.55–0.75
   vs the rehearsal's 0.03–0.27) and the uniform sampler, plus the exact-sampler floor at equal shots.
8. Not an optimiser, so no equal-budget search applies.
9. The "bounded error" claim is checked against the GHZ control, where the error does accumulate.
10. Classical time 0.015 s at L = 300; the exact solver never stops being exact.

*Limitations.*

- The per-reuse model is Markovian and site-independent. Correlated readout of consecutive sites, or leakage that
  survives reset, would bias the fit; the windowed and slope diagnostics are there to catch it. On `ibm_fez` it is
  biased this way. The one-site record error follows the previous outcome and grows along the chain (§5.9 (2)), and
  the fit's 5 % "readout" is that error averaged; χ²_red is 5.45.
- The decay ratio of χ = 4 (two fast modes) is estimated from ~10 points and has ±0.012–0.022 SE at 2 000 shots in the
  rehearsal (±0.004–0.008 on the device, whose correlations are larger). The χ = 2 GHZ ratios are tighter (20–70× in the
  rehearsal, 1–10× on the device), so the per-reuse numbers should be read from them.
- The fit SEs (5 shot batches) are themselves uncertain by ~35 %.
- The unitary baseline's idle delays are a lower bound (0.9 × the ISA time), so the rehearsal slightly underestimates
  its T1 cost. The real device schedules its own idle.
- The χ = 4 ansatz costs 4 CZ per site (800 CZ at L = 200). Cheaper 2- and 3-CZ staircases were tried while this
  folder was built: their energy optimum broke the Z₂ symmetry and missed e₀ by percents. They are not part of
  `run.py`, so no number is quoted for them.
- Z-basis measurement only: the energy of the χ = 4 state would need X-basis readout of p (one `H` before the measure,
  one more circuit per L). We left it out of the default budget.
- The hardware result is one run on one star, in one calibration cycle, with no repeat. The record's calibration model
  uses the fetch-time cycle; the submission snapshot differs only in the readout of p (0.07 / 0.71 % against
  1.15 / 1.17 %), and the HMM's static readout (1.13 ± 0.14 % P(0|1)) sides with the fetch values.
- The "coherent phase" reading is phenomenological: an Rz per reuse on each bond, plus an outcome-dependent part,
  fitted to GHZ-X and tfim4. It does not say whether a measurement-induced Stark shift, a residual ZZ coupling to p or a
  stale frame frequency of the bond produces the phase. Bond 144's phase is constrained by tfim4 alone (two minima),
  and the joint-fit SEs are Jacobian SEs. Its test is the compensated run proposed in `scripts/HARDWARE.md`.
- The HMMs are classical two-state models. They are exact for the χ = 2 Markov circuits only if every error either
  flips the bond's memory value or flips the record. Their SEs are Fisher SEs, and they assume stationary rates, which
  the glitch profile contradicts mildly. The model ranking (R, RP ≫ P1 > P0) is the robust part.

## 7. Reproduce

```
cd experiments/42-holographic-qubit-reuse-mps
uv sync
uv run pytest -q                     # 31 tests, ≈ 25 s
uv run python run.py --quick         # L ≤ 50, < 2 min
uv run python run.py                 # default hardware plan rehearsed, ≈ 10 min on a loaded laptop
uv run python scripts/hardware_run_ibm.py --backend fake:fez [--submit --fit-reset]
uv run python scripts/reanalyse_hardware.py       # offline re-analysis of the ibm_fez record + figures (no key; 808 s at load 40–130)
```

`--reoptimise` re-runs the χ = 4 holoVQE optimisation (12 restarts, ≈ 50 s) and rewrites `chi4_params.json`. Do not do
this between a submission and its `--job` re-analysis.

## References

- C. Schön, E. Solano, F. Verstraete, J. I. Cirac, M. M. Wolf, *Sequential generation of entangled multiqubit states*,
  PRL 95, 110503 (2005), quant-ph/0501096.
- M. Foss-Feig, D. Hayes, J. M. Dreiling, C. Figgatt, J. P. Gaebler, S. A. Moses, J. M. Pino, A. C. Potter,
  *Holographic quantum algorithms for simulating correlated spin systems*, PRR 3, 033002 (2021), arXiv:2005.03023.
- M. Foss-Feig et al., *Entanglement from tensor networks on a trapped-ion quantum computer*, PRL 128, 150504 (2022),
  arXiv:2104.11235.
- F. Barratt, J. Dborin, M. Bal, V. Stojevic, F. Pollmann, A. G. Green, *Parallel quantum simulation of large systems
  on small NISQ computers*, npj Quantum Inf. 7, 79 (2021), arXiv:2003.12087.
- E. Chertkov et al., *Holographic dynamics simulations with a trapped-ion quantum computer*, Nat. Phys. 18, 1074
  (2022), arXiv:2105.09324.
- M. DeCross, E. Chertkov, M. Kohagen, M. Foss-Feig, *Qubit-reuse compilation with mid-circuit measurement and reset*,
  PRX 13, 041057 (2023), arXiv:2210.08039.
- A. Smith, B. Jobst, A. G. Green, F. Pollmann, *Crossing a topological phase transition with a quantum computer*,
  PRR 4, L022020 (2022), arXiv:1910.05351.
- K. Rudinger et al., *Characterizing mid-circuit measurements on a superconducting qubit using gate set tomography*,
  PR Applied 17, 014014 (2022), arXiv:2103.03008.
- L. C. G. Govia et al., *A randomized benchmarking suite for mid-circuit measurements*, NJP 25, 123016 (2023),
  arXiv:2207.04836.
- P. Pfeuty, *The one-dimensional Ising model with a transverse field*, Ann. Phys. 57, 79 (1970).
- F. Verstraete, J. I. Cirac, *Matrix product states represent ground states faithfully*, PRB 73, 094423 (2006),
  cond-mat/0505140.
