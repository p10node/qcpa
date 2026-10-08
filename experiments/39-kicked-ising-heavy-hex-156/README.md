# The 2023 utility circuit on a whole 156-qubit Heron: kicked Ising on every usable qubit, with a classical referee attached to every hardware point

**Abstract.** We build the full-chip version of experiment 38's utility circuit (Kim et al., Nature 618, 500 (2023)). It is
the kicked Ising Floquet step RZZ(−π/2) on every coupler (three CZ layers) followed by RX(θ_h) on every qubit, run on all
usable qubits of a 156-qubit Heron r2. On `fake_fez` that is 151 qubits and 164 couplers after the broken and outlier
couplers are dropped. The device graph is read from the backend at build time. Before any job runs, every hardware point
gets a classical referee, and each referee is tagged with its class:

- **exact**: Stim at the Clifford point, a light-cone statevector, or a converged light-cone MPS;
- **bounded**: sparse Pauli dynamics extended to 156-qubit masks and an MPS with χ ≤ 128 agree within 0.05;
- **unreferenced**: everything else.

Each point also gets a prediction from a calibration-derived Pauli noise model, which is carried exactly through the
noisy sparse Pauli dynamics at 151 qubits.

Findings:

1. The default 12-circuit job (≈ 17 QPU s) is 22 exact, 3 bounded and 23 unreferenced (circuit, observable) pairs. The
   deep, non-Clifford θ_h = 0.8 points are all unreferenced. MPS χ = 128 already misses the light-cone-exact ⟨Z_b⟩ by
   0.14 at k = 5 and has fidelity 4 × 10⁻⁶ at k = 20. Sparse Pauli dynamics is within 0.002 of exact up to k = 6 but drifts
   by 0.036 with δ at k = 20. The two methods disagree by 0.42 there.
2. At the Clifford point θ_h = π/2, ⟨Z_b⟩, M and the weight-10/17 Z strings are **exactly 0 at every k**. A depolarised
   device also gives 0, so they certify nothing. The real checks are the 14 plaquette Z stabilisers (one per independent cycle of the graph). They are
   exactly +1, and the model predicts 0.30 at k = 10 and 0.11 at k = 20.
3. The fake backend's own Aer noise retains more signal than the Pauli model, with effective noise scale λ ≈ 0.6–0.85. An
   ablation pins this on T1 relaxation toward |0…0⟩. With depolarising-only Aer noise, λ = 0.97–1.16.

One real job has run since (§5.9: `ibm_fez`, 2026-10-08, 15 QPU s, on the live 154-qubit graph). At every exactly
refereed point the unfolded ⟨Z_b⟩ lands within 1.6 shot SE of its referee. The plaquettes read 0.383 ± 0.005 and
0.189 ± 0.005 against the live calibration model's 0.428 and 0.224 (λ = 1.13 and 1.11). The magnetisation keeps 95–98 %
of its exact value where the model predicted 86–90 % (λ = 0.14–0.44). In the utility cell the device reads
0.316 ± 0.015, between SPD (0.18–0.21) and MPS (0.64–0.70). No exact value exists there, so no win can be claimed.

## 1. Background & gap

IBM's "utility" experiment (Kim et al., Nature 618, 500 (2023)) ran the kicked transverse-field Ising model on the
127-qubit heavy-hex Eagle: one Floquet step is RZZ(−π/2) on every coupler, three CZ layers deep, then RX(θ_h) on every
qubit; up to 20 steps; single-site, weight-10 and weight-17 observables after zero-noise extrapolation, in a regime where
the statevector is out of reach. Within weeks the numbers were reproduced classically — belief-propagation tensor
networks on the heavy-hex graph (Tindall et al., arXiv:2306.14887), sparse Pauli dynamics (Begušić & Chan,
arXiv:2306.16372; Begušić, Gray & Chan, arXiv:2308.05077), PEPO (Liao et al., arXiv:2308.03082), Pauli-path surrogates
(Rudolph et al., arXiv:2308.09109), effective-quantum-volume arguments (Kechedzhi et al., arXiv:2306.15970) — and Anand,
Temme, Kandala & Zaletel (arXiv:2306.17839) benchmarked ZNE beyond the verifiable regime.

Experiment 38 of this repository did the laptop-scale version: a 21-qubit heavy-hex patch where the exact statevector
referees everything, one real job on `ibm_fez` (§5.8 there: ⟨Z_b⟩ after 20 kicks within 0.037 of exact, the
magnetisation retaining 37 %) and two follow-up jobs. What it could not do is the thing the 2023 argument was about:
the *whole chip*, where no statevector exists. The Open Plan gives every user a 156-qubit Heron r2 (`ibm_fez`,
`ibm_marrakesh`, `ibm_kingston`), so the full-chip circuit is now ~17 QPU seconds away. What is missing — and what this
folder builds — is (i) the full-chip circuit on the live device graph (bad couplers removed, layout recorded), and
(ii) **a classical referee attached to every hardware point before the job runs**, with an explicit statement of which
points are exactly checkable, which are only bracketed by two approximate methods, and which nobody can check
(`docs/05` §5 row 39; `docs/04` §2: a number nobody can check certifies nothing).

## 2. Problem formulation

**Device graph.** Read from the backend at build time (`device.chip_graph`): the coupling map and the calibration in
`backend.target`. A coupler is dropped when its CZ error exceeds max(0.025, 6 × the median coupler error) — IBM marks
broken couplers with error 1.0 — and a qubit when its readout error exceeds max(0.25, 10 × the median); the largest
connected component is kept. Readout error alone is not a reason to drop a qubit (it scales ⟨Z_q⟩ by 1 − 2e and is
reported). The kept qubits are numbered in reverse Cuthill–McKee order (logical qubit i = MPS site i) and logical qubit
i runs on physical qubit `phys[i]`; the graph (qubits, couplers, colouring, what was dropped and why, the calibration of
every kept qubit/coupler) is stored in the hardware record and in `results.json`.

**Circuit.** One Floquet step U_F(θ_h) = [Π_q RX(θ_h)] · [Π_⟨ij⟩ RZZ(−π/2)], with rzz(φ) = exp(−iφ/2 Z⊗Z) and
rx(θ) = exp(−iθ/2 X) — experiment 38's `kicked_ising_step` convention (the 21-qubit value ⟨Z_b⟩ = 0.46855 at θ_h = 0.8,
k = 5 is reproduced to 10⁻⁹ in `tests/test_circuits.py`). The RZZ layer is written colour class by colour class: heavy-hex
is bipartite with maximum degree 3, so König's theorem gives a proper 3-edge-colouring (built by alternating-path
recolouring, `device.edge_colouring`) and the layer compiles to three CZ layers (one CZ per RZZ(−π/2) plus virtual RZ).
Initial state |0…0⟩, k Floquet steps, Z-basis measurement of every kept qubit. The ZNE copy is the global fold
C (C†C) (scale 3) with barriers between the segments so the compiler cannot cancel C†C.

**Observables** (all from the same Z-basis counts): ⟨Z_b⟩ on the bulk qubit b (degree 3, minimum eccentricity), the
magnetisation M = (1/n) Σ_q ⟨Z_q⟩, ⟨Z_P⟩ for the weight-10 string on a 10-qubit simple path through b, and ⟨Z_C⟩ for
the weight-17 string on the 17-qubit BFS cluster around b. Kim et al.'s weight-10 and weight-17 operators were mixed
X/Y/Z Paulis chosen to be stabilisers at θ_h = π/2; ours are Z strings of the same weights, because the job measures
in the Z basis only (one Sampler job, no basis rotations). Shot SEs: √((1 − v²)/S) for a ±1 observable, and the standard
deviation of the per-shot magnetisation over √S for M (correlations included).

**Light-cone theorem used for the exact referee.** For a Z-type observable with support S₀ after k steps, only the
qubits within graph distance k − 1 of S₀ matter: going backwards, each RZZ layer widens the support by one coupler and
RX layers do not; the *first* RZZ layer acts on |0…0⟩, an eigenstate, so it contributes a global phase; and because the
graph is bipartite every coupler with both ends inside a ball touches its interior. Simulating the sub-circuit induced on
ball(S₀, k − 1) is therefore exact (`lightcone.py`; verified against the full statevector and against an enlarged cone in
`tests/test_lightcone_obs_mps.py`). For M every qubit needs its own cone; cones are packed greedily into ≤ 22-qubit
statevector simulations.

**The Clifford point.** At θ_h = π/2 the step is Clifford and Stim gives every expectation value exactly at any n. On the
fake_fez graph every one of the four observables above is *exactly 0* at every k (§5.2), and so is the expectation of
any Z string outside the state's Z-type stabiliser group. A fully depolarised device also gives 0, so agreement there
certifies nothing. The genuine Clifford check is the Z-type stabiliser group itself: `observables.z_stabilisers` row-
reduces Stim's canonical stabilisers to their X-free subgroup and weight-reduces its generators. On the fake_fez graph
at k ∈ {2, 10, 20} (the even hardware steps) the subgroup has dimension 15 = (number of independent cycles of the graph, 14) + 1: one
generator per cycle (8 hexagons → weight 6, 6 twenty-qubit rings where a coupler was dropped → weight 10, every support
inside its ring, every sign +1) plus one ~99-qubit global string. These 14 "plaquettes" are the Clifford checks, exact
value +1, measured from the same Z-basis counts. At k = 5 the subgroup is trivial and the Z-basis output is exactly
uniform (a bias control); at k = 15 it has dimension 4 and no generator of weight ≤ 12.

**Sparse Pauli dynamics at 156 qubits.** Experiment 38's Heisenberg-picture propagation with truncation δ, extended from
one uint64 mask per string to ⌈n/64⌉ words (`spd.py`). RZZ(±π/2) layers are Clifford relabellings applied a colour class
at a time with bit operations; RX(θ) branches only strings with Z/Y on the qubit and only those are merged (64-bit row
hash, every hash group verified against its representative, exact fallback). A term budget (2 × 10⁶) and a time limit
stop a run with status `max_terms`/`time_limit`, and `collapsed_at_step` flags the step at which every coefficient fell
below δ (the estimate is then exactly 0, right only by accident). One Heisenberg run gives the whole time series.

**MPS.** quimb `CircuitMPS` on the RCM order (fake_fez: bandwidth 10, up to 10 couplers cross a cut), χ ∈ {32, 128},
cutoff 10⁻¹⁰, one incremental run per θ_h recording every hardware step and the light-cone ladder; ⟨Z_q⟩ for all q and the
Z strings by one environment sweep each; quimb's truncation-fidelity estimate F is reported with every value. A
**light-cone MPS** (the induced sub-circuit of a cone too big for a statevector, χ = 256) is counted as exact when its
error bound 2√(1 − F) ≤ 0.01 (about 0.6 shot SE).

**Calibration Pauli model ("fake device" at any n).** DEPOLARIZE2(5/4 e_CZ) after every RZZ (average gate infidelity
e_CZ), DEPOLARIZE1(3/2 n_√X e_√X) after every RX, the Pauli twirl of T1/T2 decay on the idle qubits of each CZ layer, a
symmetric readout flip (P(1|0) + P(0|1))/2 plus the asymmetric offset for single-qubit observables — all from the fake
backend's calibration of the kept qubits (`noise.py`). Pauli channels propagate exactly through SPD (each string's
coefficient is damped by 1 − 4p/3, 1 − 16p/15 or 1 − 2(p_a + p_b)), so the model's expectation value is computed at
151 qubits for every θ_h, k and fold; it matches noisy Stim sampling at the Clifford point and an exact density matrix
at n = 6 (`tests/test_spd.py`). Not modelled: coherent errors, ZZ crosstalk, leakage, drift.

## 3. Method

| arm | what it is | role | where |
|---|---|---|---|
| `stim` | Stim tableau of the θ_h ∈ {0, π/2} circuits at the full chip: exact ⟨Z-string⟩ ∈ {0, ±1} and the Z-stabiliser checks | **exact** referee | `observables.stim_exact`, `z_stabilisers` |
| `lightcone` | statevector (qcore `aer`) of the induced sub-circuit on ball(S₀, k − 1), ≤ 22 qubits; all-site packing for M | **exact** referee | `lightcone.exact_values` |
| `lightcone-MPS` | the same induced sub-circuit (≤ 64 qubits) as a χ = 256 MPS; exact if 2√(1 − F) ≤ 0.01 | **exact** referee (bounded error) | `lightcone.mps_values` |
| `spd(δ)` | sparse Pauli dynamics at 151 qubits, δ ∈ {10⁻², 3·10⁻³, 10⁻³, 3·10⁻⁴} (⟨Z_b⟩), {10⁻², 3·10⁻³} (M), {10⁻², 10⁻³} (strings); ≤ 2 × 10⁶ terms, ≤ 150 s per run | approximate referee | `spd.evolve_series` |
| `mps(χ)` | quimb MPS on the RCM order, χ = 32 (every θ_h) and χ = 128 (θ_h ∈ {0.4, 0.8}, the default job's), ≤ 45 min per run | approximate referee | `mps.run_mps` |
| `model` | the calibration Pauli model through the noisy SPD, every circuit incl. folds | prediction for the device | `referee.noisy_predictions` |
| `fake-stim` | the same Pauli model sampled by Stim at 4 000 shots (Clifford circuits, full chip) | rehearsal with shot noise | `rehearsal.stim_sampled` |
| `fake-aer` | the light cone ball(b, k) of the real circuit on the same physical qubits through the **fake backend's own Aer noise model** (thermal relaxation, asymmetric readout), 2 000 shots, k ∈ {2, 5}, θ_h ∈ {0.4, 0.8} | validates the Pauli model on ⟨Z_b⟩ | `rehearsal.aer_lightcone` |
| `harness` | `scripts/hardware_run_ibm.py --backend fake:fez --sublattice 10 --submit`: the hardware script end to end on a 10-qubit sub-graph through `qcore.hwjob` (Aer cannot run 151 noisy qubits) | rehearsal of the device pipeline | `results/hardware/*_fake_fez_local.json` |
| `ablation` | the 10-qubit sub-graph through `NoiseModel.from_backend` with and without thermal relaxation (density matrices) | explains the model's bias | `rehearsal.aer_noise_ablation` |
| `exp38` | experiment 38's 21-qubit exact values, simulated device and three hardware jobs (read-only) | baseline the full chip extends | `baseline.py` |

**Referee classes** (per circuit and observable; a folded circuit inherits the class of its unfolded circuit, being the
same unitary):

1. **exact** — Stim (θ_h ∈ {0, π/2}), the light-cone statevector, or a converged light-cone MPS. These certify the device.
2. **bounded** — no exact referee, but SPD (smallest completed δ, not collapsed) and the MPS (largest χ that reached the
   step) both give a value and agree: uncertainty = max(|SPD − MPS|, SPD δ-spread) ≤ 0.05 (≈ 3 shot SEs). The referee
   value is the SPD one.
3. **unreferenced** — everything else: a referee missing (budget, SPD collapse) or SPD and MPS disagreeing by more than
   0.05. The numbers are still reported; they cannot check the device.

The track record of the approximate referees is measured on the **light-cone ladder**: exact ⟨Z_b⟩ for k = 1…6 (cones
of 1–19 qubits) against every SPD δ and MPS χ.

**Device metrics** (`analysis.analyse_records`, run at `--job` time): every observable ± shot SE, its referee class, value
and uncertainty, |device − referee| and z = (device − referee)/√(SE² + unc²), the calibration-model prediction and the
z-score against it; the Clifford checks (mean sign-corrected plaquette, exact 1) and the uniform control at k = 5 (mean
and max |⟨Z_q⟩|, which must be 0); two-point ZNE (1.5 E₁ − 0.5 E₃) per folded pair; an effective noise scale
λ = ln(retention_device)/ln(retention_model) over the exactly refereed points (λ = 1: the calibration model is right;
experiment 38's patch suggests λ ≈ 1–4); and experiment 38's patch numbers side by side.

## 4. Experimental setup

- **Device graph.** We use `fake_fez`, the calibration-derived twin of `ibm_fez`; its calibration is dated 2025-02-26.
  - The outlier rule drops 11 couplers: 7 broken couplers with error 1.0 (27–28, 31–32, 32–33, 68–69, 80–81, 106–107,
    139–155) and 4 at 2.8–5.0 % (63–64, 71–72, 72–73, 153–154).
  - No qubit fails the readout rule; the maximum readout error is 10.6 %.
  - 5 qubits fall off the largest component: 32, 72, 80, 154 and 155.
  - What is kept: **151 qubits, 164 couplers**, degrees 1/2/3 on 13/99/39 qubits, colour classes 63/61/40, RCM bandwidth 10,
    diameter 33. The bulk qubit b is logical 82, physical 65.
  - Kept-graph calibration: median CZ error 3.8 × 10⁻³, median readout error 0.76 %, T1 145 µs, T2 86 µs.
  - The graph and its signature `c70821` are in `results.json["metrics"]["graph"]` and in every hardware record.
- **Hardware plans.**
  - Default: θ_h ∈ {0.4, 0.8, π/2} × k ∈ {5, 10, 20} + scale-3 folds of θ_h = 0.8, 12 circuits.
  - `--full`: θ_h ∈ {0.2, 0.4, 0.6, 0.8, 1.0, 1.2, π/2} × k ∈ {2, 5, 10, 15, 20} + scale-3 folds of every non-Clifford
    θ_h + a θ_h = 0 control, 66 circuits.
  - 4 000 shots per circuit; optimisation level 1; trivial layout pinned by `qcore.hwjob`.
  - **run.py computes referees and predictions for all 66 circuits** (the default plan is a subset).
- **Referee settings.**
  - Light-cone statevector: ≤ 22 qubits.
  - Light-cone MPS: χ = 256, cones ≤ 64 qubits, exact if 2√(1 − F) ≤ 0.01.
  - SPD: δ ∈ {10⁻², 3·10⁻³, 10⁻³, 3·10⁻⁴} for ⟨Z_b⟩, {10⁻², 3·10⁻³} for M, {10⁻², 10⁻³} for the strings; budget 2 × 10⁶
    terms or 150 s per run.
  - MPS: χ = 32 for every θ_h, χ = 128 for θ_h ∈ {0.4, 0.8}, ≤ 45 min per run.
  - Calibration-model predictions: noisy SPD at δ = 10⁻³ (⟨Z_b⟩, strings) and 3·10⁻³ (M).
- **Rehearsals.**
  - Stim samples every Clifford circuit at 4 000 shots (seed = k).
  - Aer runs the light cone ball(b, k) through the fake backend's noise model: 6 qubits as a density matrix at k = 2,
    19 qubits as statevector trajectories at k = 5, 2 000 shots, θ_h ∈ {0.4, 0.8}.
  - Noise-model ablation: the 10-qubit sub-graph around b through `NoiseModel.from_backend` with and without thermal
    relaxation, 4 000 shots, density matrices.
  - Harness rehearsal: `--sublattice 10 --submit`.
- **Software and hardware.** One Apple-silicon laptop, shared with 5–8 other experiment builds during the run (load
  average 10–150). Python 3.13, qiskit 2.5.2, qiskit-aer 0.17.2, qiskit-ibm-runtime 0.50.0, stim 1.16, quimb 1.15.
- **Wall-clock.**
  - Full `run.py`: **7 414 s (2.1 h)**, checkpointed per θ_h. That splits into referees 3 947 s (of which light-cone MPS
    ≈ 45 min, mostly the non-converging 64-qubit ⟨Z_b⟩ cones at k = 10), MPS 2 290 s (χ = 128: 968 s and 986 s), noisy
    predictions 455 s, and Aer rehearsal 718 s.
  - `--quick`: 21 s. `pytest`: 29 tests in 15–45 s depending on load.
  - Dry run: ≈ 10 s with the referee cache. Harness rehearsal: 2 min 50 s.
- **Seeds and uncertainties.** Referees are deterministic. Rehearsals are seeded (`--seed 0`). Every device or rehearsal
  number carries a shot SE: √((1 − v²)/S), or the per-shot standard deviation over √S for M.

## 5. Results

All numbers in §5.1–5.8 come from `results/results.json`, written by the full `run.py` on the fake_fez graph. §5.9's come
from the real job's record. Figures are in `results/`.

### 5.1 The device graph and its light cones

![chip](results/chip_graph.png)

Backward light cone of each observable after k Floquet steps. The cone is ball(S₀, k − 1); "site max" is the largest
single-qubit cone, which bounds the cost of an exact M.

| k | ⟨Z_b⟩ | site max (M) | weight-10 path | weight-17 cluster |
|---|---|---|---|---|
| 1 | 1 | 1 | 10 | 17 |
| 2 | 4 | 4 | 17 | 23 |
| 3 | 6 | 7 | 23 | 31 |
| 4 | 10 | 13 | 32 | 41 |
| 5 | 13 | 19 | 43 | 56 |
| 6 | 19 | 30 | 60 | 71 |
| 7 | 25 | 39 | 73 | 85 |
| 10 | 64 | 74 | 115 | 128 |
| 15 | 133 | 135 | 150 | 151 |
| 20 | 151 | 151 | 151 | 151 |

- **Up to k = 5, ⟨Z_b⟩ and M are statevector-exact on the full chip.** Their cones are ≤ 19 qubits, simulated as packed
  ≤ 22-qubit statevectors, about 2 minutes per θ_h. ⟨Z_b⟩ stays exact to k = 6.
- **The weight-10 and weight-17 strings at k = 5** have 43- and 56-qubit cones. They are exact through the light-cone
  MPS where it converges: all θ_h ≤ 0.4, the weight-10 string at θ_h ≤ 0.8 (error bound ≤ 0.005), and ⟨Z_b⟩ at k = 10
  for θ_h = 0.2 (64-qubit cone, bound 2 × 10⁻⁴).
- **From k = 10 the cones cover half the chip; from k = 15 essentially all of it.** That is where the 2023 argument lives.
- **The full chip changes the physics against experiment 38's 21-qubit patch (§5.7).** At θ_h = 0.8, k = 5 the exact
  ⟨Z_b⟩ is 0.563 on the chip and 0.469 on the patch. The patch's bulk-qubit cone hits its boundary after about 4 steps.

### 5.2 The Clifford point: the named observables are exactly zero; the plaquettes are the check

Stim gives the θ_h = π/2 circuits exactly, at 0.3 s for all five k. ⟨Z_b⟩, M, the weight-10 string and the weight-17
string are **exactly 0 at every k ∈ {2, 5, 10, 15, 20}**. A device that has lost all signal also returns 0, so these 12
default-job numbers (4 observables × 3 circuits) cannot distinguish a perfect device from a dead one. The Stim-sampled
calibration model returns them as 0 within 1.6 SE. The checks with content are the Z-type stabilisers:

| k (θ_h = π/2) | Z-stabiliser dimension | checks (weight) | model (noisy SPD) | Stim sample of the model, 4 000 shots | exact |
|---|---|---|---|---|---|
| 2 | 15 | 14 (8 × 6, 6 × 10) | 0.715 | 0.716 ± 0.003 | 1 |
| 5 | **0**: output exactly uniform | – | – | – | – |
| 10 | 15 | 14 (8 × 6, 6 × 10) | 0.298 | 0.296 ± 0.004 | 1 |
| 15 | 4 | none of weight ≤ 12 | – | – | – |
| 20 | 15 | 14 (8 × 6, 6 × 10) | 0.109 | 0.106 ± 0.004 | 1 |

![clifford](results/clifford_checks.png)

- **The plaquettes are a scalable fidelity witness.** There is one per independent cycle of the graph, each exactly +1,
  read from the same counts as everything else. Stim checks them at any size.
- **The model predicts a mean plaquette of 0.30 at k = 10 and 0.11 at k = 20.** That is 9 and 25 shot SEs above zero at
  4 000 shots. A device at λ ≈ 2 (twice the model's log-loss) would still show 0.09 and 0.012 ± 0.004.
- **The noisy SPD and the Stim sample of the same Pauli model agree to 1 SE.** This cross-checks the noisy-SPD machinery
  at 151 qubits.
- **The k = 5 circuit is a bias control.** Every Z-basis marginal is exactly uniform, so the mean ⟨Z_q⟩ measures readout
  asymmetry and T1. The model's readout offset predicts M = +0.008 and ⟨Z_b⟩ = +0.018.

### 5.3 The referees' track record on the exact light-cone ladder

The error on the exact ⟨Z_b⟩ for k = 1…6 (cones of 1–19 qubits), for every SPD δ and MPS χ:

| θ_h | SPD δ = 10⁻²: max err | 3·10⁻³ | 10⁻³ | 3·10⁻⁴ | MPS χ = 32 err @ k = 4 / 5 / 6 | MPS χ = 128 err @ k = 4 / 5 / 6 |
|---|---|---|---|---|---|---|
| 0.2 | 0.0057 | 0.0029 | 0.0004 | 0.0003 | 0.0000 / 0.0000 / 0.0000 | – |
| 0.4 | 0.0104 | 0.0034 | 0.0018 | 0.0012 | 0.003 / 0.003 / 0.004 | 0.0002 / 0.0004 / 0.0008 |
| 0.6 | 0.034 | 0.023 | 0.0087 | 0.0045 | 0.044 / 0.048 / 0.063 | – |
| 0.8 | 0.057 | 0.028 | 0.0145 | 0.0018 | 0.122 / 0.194 / 0.238 | 0.063 / 0.142 / 0.175 |
| 1.0 | 0.029 | 0.020 | 0.012 | 0.0044 | 0.145 / 0.385 / 0.379 | – |
| 1.2 | 0.020 | 0.0069 | 0.0034 | 0.0019 | 0.094 / 0.361 / 0.296 | – |

![ladder](results/referee_ladder.png)

**MPS at 151 qubits fails early.** In the RCM order of the device graph (bandwidth 10) up to 10 couplers cross a cut. Every
Clifford RZZ layer can therefore add up to 10 ebits, and at θ_h = 0.8 even χ = 128 has truncation fidelity 0.37 after
4 steps and 3.8 × 10⁻⁶ after 20.
- Its ⟨Z_b⟩ is already off by 0.14 at k = 5, which is 9 shot SEs.
- Truncation freezes it near the early-time value: it reads 0.64 at k = 20, where SPD reads 0.22.
- At θ_h ≤ 0.4 the dynamics stays nearly product-like and χ = 128 keeps F = 0.89 to k = 20.

**SPD at δ = 3·10⁻⁴ is within 0.0045 of exact everywhere on the ladder**, at seconds per run (θ_h = 0.8: 2.5 × 10⁵ peak
terms, 16 s). But the ladder ends at k = 6, and nothing exact checks SPD beyond it on this graph.

### 5.4 Deep points: what the two approximate referees say

Value of the smallest completed SPD δ (with the next δ in brackets) against MPS at the largest χ:

| θ_h | k | ⟨Z_b⟩: SPD (next δ) | MPS (χ) | class | M: SPD (next δ) | MPS (χ) | class |
|---|---|---|---|---|---|---|---|
| 0.4 | 10 | 0.899 (0.892) | 0.907 (128) | bounded ± 0.008 | 0.875 (0.855) | 0.887 (128) | bounded ± 0.020 |
| 0.4 | 20 | 0.927 (0.908) | 0.929 (128) | bounded ± 0.019 | 0.855 (0.784) | 0.898 (128) | unreferenced (0.071) |
| 0.6 | 20 | 0.615 (0.652) | 0.800 (32) | unreferenced (0.19) | 0.633 (0.550) | 0.841 (32) | unreferenced (0.21) |
| 0.8 | 10 | 0.314 (0.306) | 0.591 (128) | unreferenced (0.28) | 0.370 (0.330) | 0.594 (128) | unreferenced (0.22) |
| 0.8 | 20 | **0.220 (0.184)** | **0.643 (128)** | **unreferenced (0.42)** | 0.197 (0.137) | 0.663 (128) | unreferenced (0.47) |
| 1.0 | 20 | 0.011 (0.008) | 0.572 (32) | unreferenced (0.56) | 0.015 (0.013) | 0.567 (32) | unreferenced (0.55) |
| 0.2 | 20 | 0.980 (0.971) | 0.982 (32) | bounded ± 0.009 | 0.958 (0.932) | 0.977 (32) | bounded ± 0.026 |

![zb](results/zbulk_vs_k.png)

![m](results/magnetisation_vs_k.png)

The two string observables have their own figures, `results/z10_vs_k.png` and `results/z17_vs_k.png`.

Over all 66 computed circuits there are 264 (circuit, observable) pairs: 110 exact, 22 bounded, 132 unreferenced. Two
patterns stand out:

- **Most unreferenced pairs at θ_h ≥ 0.6 are cases where MPS fails and SPD probably does not.** At θ_h = 1.0 the exact
  21-qubit patch of experiment 38 thermalises to ⟨Z_b⟩ ≈ 0.001, as SPD says, not 0.57.
- **The weight-10 and weight-17 strings are unreferenced beyond k = 5 at every θ_h.** SPD collapses on them because their
  Heisenberg images spread over many tiny coefficients. Even before it collapses it can be far off: at θ_h = 0.2, k = 5,
  SPD (δ = 10⁻³) gives the weight-17 string as 0.50 against the exact light-cone-MPS 0.734 (`z17_vs_k.png`).

The class rule is deliberately literal: a single unchecked method is not a referee.

### 5.5 Predictions table for the default hardware job (12 circuits × 4 observables)

Column guide:

- **referee**: the referee value with its uncertainty.
- **SPD / MPS**: the approximate referees, shown where the point is not exact.
- **model**: the calibration Pauli model's prediction for this exact circuit (fold included). A dash means the noisy SPD
  is not trustworthy at that point, i.e. collapsed, or its noiseless twin at the same δ is more than 0.05 off the referee.
- **fake**: rehearsal values, from Stim on the full chip for θ_h = π/2 and from Aer on the light cone for ⟨Z_b⟩ at
  k = 5.

The full table, including the 54 `--full` circuits, is `results/predictions.csv`.

| circuit | ⟨Z_b⟩: class, referee | model / fake | M: class, referee | model / fake | w10: class, referee | w17: class, referee |
|---|---|---|---|---|---|---|
| θ_h 0.4, k 5 | exact 0.927 (cone 13) | 0.791 / Aer 0.787 ± 0.014 | exact 0.904 (cone ≤ 19) | 0.799 | exact 0.501 (LC-MPS 43 q) | exact 0.292 (LC-MPS 56 q) |
| θ_h 0.4, k 10 | bounded 0.899 ± 0.008 | 0.697 | bounded 0.875 ± 0.020 | 0.666 | unref. (SPD 0.552, MPS 0.603) | unref. (MPS 0.352) |
| θ_h 0.4, k 20 | bounded 0.927 ± 0.019 | 0.570 | unref. (SPD 0.855, MPS 0.898) | 0.484 | unref. (0.399 / 0.543) | unref. (MPS 0.392) |
| θ_h 0.8, k 5 | exact 0.563 (cone 13) | 0.472 / Aer 0.462 ± 0.020 | exact 0.459 | 0.388 | exact 0.031 ± 0.005 (LC-MPS) | unref. (MPS 0.008) |
| θ_h 0.8, k 10 | unref. (SPD 0.314, MPS 0.591) | 0.259 | unref. (0.370 / 0.594) | 0.270 | unref. (MPS −0.002) | unref. (MPS 0.002) |
| θ_h 0.8, k 20 | unref. (SPD 0.220, MPS 0.643) | 0.094 | unref. (0.197 / 0.663) | 0.106 | unref. (MPS 0.126) | unref. (MPS 0.046) |
| θ_h 0.8, k 5, fold 3 | exact 0.563 | 0.368 | exact 0.459 | 0.289 | exact 0.031 | unref. |
| θ_h 0.8, k 10, fold 3 | unref. (as k 10) | 0.147 | unref. | 0.086 | unref. | unref. |
| θ_h 0.8, k 20, fold 3 | unref. (as k 20) | – (collapsed) | unref. | 0.016 | unref. | unref. |
| θ_h π/2, k 5 | exact 0 (Stim) | 0.018 / Stim −0.006 ± 0.016 | exact 0 | 0.008 / −0.001 ± 0.001 | exact 0 | exact 0 |
| θ_h π/2, k 10 | exact 0 | 0.018 / −0.025 ± 0.016 | exact 0 | 0.008 / 0.002 ± 0.001 | exact 0 | exact 0 |
| θ_h π/2, k 20 | exact 0 | 0.018 / 0.018 ± 0.016 | exact 0 | 0.008 / −0.001 ± 0.001 | exact 0 | exact 0 |

The model's prediction for the weight-10 and weight-17 strings is withheld at every non-Clifford point. There the noisy
SPD at δ = 10⁻³ either collapsed or its noiseless version missed the exact light-cone-MPS value: 0.43 against 0.50, and
0.00 against 0.29 at θ_h = 0.4, k = 5. High-weight strings are where SPD is weakest.

**Two-point ZNE under the model.** At θ_h = 0.8, (raw, folded) → 1.5 E₁ − 0.5 E₃ gives:

| k | ⟨Z_b⟩: raw → folded → ZNE | referee | M: raw → folded → ZNE | referee |
|---|---|---|---|---|
| 5 | 0.472 → 0.368 → 0.524 | exact 0.563 | 0.388 → 0.289 → 0.437 | exact 0.459 |
| 10 | 0.259 → 0.147 → 0.315 | SPD 0.314 | 0.270 → 0.086 → 0.362 | SPD 0.370 |
| 20 | 0.094 → 0.018 → 0.132 | SPD 0.220 | 0.106 → 0.016 → 0.151 | SPD 0.197 |

At k = 20 the folded circuit (9 840 CZ) keeps under 10 % of the signal, so the linear extrapolation undershoots. That is
experiment 38 §5.4's "≈ 1 expected error event" limit, now at 151 qubits.

### 5.6 How good is the calibration Pauli model? (fake-backend rehearsals)

**On the full chip, light cone ball(b, k), fake_fez Aer noise.** Values are ⟨Z_b⟩ ± SE at 2 000 shots, compared with the
model and the exact value:

| θ_h | k = 2: Aer / model / exact | k = 5: Aer / model / exact |
|---|---|---|
| 0.4 | 0.782 ± 0.014 / 0.768 / 0.848 | 0.787 ± 0.014 / 0.791 / 0.927 |
| 0.8 | 0.405 ± 0.020 / 0.447 / 0.485 | 0.462 ± 0.020 / 0.472 / 0.563 |

**Ablation on the 10-qubit sub-graph around b, density matrices, 4 000 shots.** The effective noise scale is
λ = ln(M_Aer/M_exact)/ln(M_model/M_exact):

| θ_h | k | M exact | Pauli model | Aer + T1 (fake backend as shipped) | λ | Aer, depolarising only | λ |
|---|---|---|---|---|---|---|---|
| 0.4 | 5 | 0.915 | 0.836 | 0.848 ± 0.003 | 0.84 | 0.826 ± 0.003 | 1.13 |
| 0.4 | 20 | 0.924 | 0.667 | 0.750 ± 0.005 | 0.64 | 0.674 ± 0.005 | 0.97 |
| 0.8 | 5 | 0.541 | 0.487 | 0.499 ± 0.006 | 0.78 | 0.479 ± 0.006 | 1.16 |
| 0.8 | 20 | 0.423 | 0.270 | 0.315 ± 0.007 | 0.66 | 0.267 ± 0.007 | 1.03 |

- **On the full-chip light cones the model and the fake device agree within 1–2 SE at k ≤ 5.**
- **On deeper circuits the fake device keeps more magnetisation than the model, and the ablation says why.** Remove thermal
  relaxation from the fake noise model and the Pauli model is right (λ = 0.97–1.16). Keep it and λ falls to 0.64–0.84.
  Amplitude damping pushes every qubit toward |0⟩, the +1 eigenstate of every Z the circuit starts in. A Pauli twirl
  cannot represent that.
- **Idle-qubit noise is not the cause.** Removing the model's idle channels moves λ by only 0.04.
- **The harness rehearsal (`--sublattice 10 --submit`) gives the same picture.** Its median λ = 0.74 over 9 exact points:
  0.85 on the Clifford plaquettes, which are less sensitive to the bias, and 0.5–0.65 on M.
- **How to read the device.** A real device's λ mixes this upward bias with coherent errors and crosstalk, which push the
  other way. Experiment 38's patch was at λ ≈ 1–4 on ⟨Z_b⟩. So compare the device's λ on M with the plaquette λ before
  calling the model wrong.

### 5.7 The baseline it extends: experiment 38's 21-qubit patch

**Exact values: patch (heavyhex21) against chip (151 qubits).**

| θ_h, k | ⟨Z_b⟩ patch | ⟨Z_b⟩ chip | M patch | M chip |
|---|---|---|---|---|
| 0.4, 5 | 0.918 | 0.927 | 0.909 | 0.904 |
| 0.8, 5 | 0.469 | 0.563 | 0.459 | 0.459 |
| 0.4, 10 / 20 | 0.908 / 0.901 | bounded 0.899 / 0.927 | 0.865 / 0.830 | 0.875 / unref. |
| 0.8, 10 / 20 | 0.390 / 0.248 | unref. (SPD 0.314 / 0.220) | 0.318 / 0.240 | unref. (SPD 0.370 / 0.197) |

**Experiment 38's hardware on that patch** (ibm_fez raw, 2026-10-04):
- At θ_h = 0.8, ⟨Z_b⟩ errors were 0.049 / 0.100 / 0.037 at k = 5 / 10 / 20, and M retained 0.84 / 0.67 / 0.37.
- At θ_h = 0.4, the M retention was 0.88 / 0.76 / 0.51.
- ZNE at k = 20, θ_h = 0.8 landed within 0.016 of exact.

**What the full-chip job adds.** The same circuits now run on 7× more qubits with 7.5× more CZ per layer (164 against
22). Every qubit now has a bulk-like environment: the patch's k = 5 ⟨Z_b⟩ is 0.09 below the chip's because its cone hits
the boundary. If the per-CZ error is the same, the retention per qubit should match the patch. A lower full-chip M
retention at equal k would be a crosstalk or spectator signal that the 21-qubit patch could not see. That comparison is
the M rows of `metrics.per_circuit` against `exp38_patch21_hardware`. The real job (§5.9) found the opposite: the full
chip retained more per qubit than the patch, on the same physical qubits.

### 5.8 Checklist (`docs/04` §5)

1. **Strongest classical method.**
   - Exact: Stim at any n for θ_h = π/2; light-cone statevector (k ≤ 5–6); light-cone MPS (χ = 256, converged cones up
     to 64 qubits).
   - Approximate: SPD at 151 qubits (δ ≥ 3·10⁻⁴, ≤ 2 × 10⁶ terms) and MPS χ ≤ 128. Both are in Kim-era families.
   - Not implemented: belief-propagation tensor networks on the heavy-hex graph (Tindall et al.), PEPO (Liao et al.) and
     LOWESA. These are the methods that actually reproduced the 127-qubit numbers, so "unreferenced" here means
     "unreferenced by this laptop's methods".
2. **Proxy vs real objective.** ⟨Z_b⟩ is a proxy for the dynamics. M, the plaquettes and the MPS fidelity are reported
   next to it. At the Clifford point the named observables are identically zero (§5.2).
3. **Feasibility.** Not applicable.
4. **Inherited inputs.** These are the outlier rule (it decides the graph), the RCM order (it decides the MPS bandwidth,
   10) and the calibration snapshot of fake_fez (dated 2025-02-26), which drives every model prediction. A real device
   recomputes all three at build time.
5. **Lossy pre-processing.** Dropping 11 couplers and 5 qubits changes the model being simulated. It is recorded and
   applied identically to the referees.
6. **Simulability.** Stated per point in §5.5 and §6: every θ_h = π/2 point is classically exact at any n, every k ≤ 5
   ⟨Z_b⟩ and M point is exact, and the deep non-Clifford points are not.
7. **Seeds, CIs, structure-removing controls.**
   - Shot SEs on every device and rehearsal number.
   - Controls: θ_h = π/2 at k = 5 (uniform output) and θ_h = 0 in `--full` (CZ layers on |0…0⟩, every Z exactly +1;
     model M = 0.746 after 20 steps).
   - The folded circuits are the same unitary.
8. **Equal budget.** The referees' costs are stated: SPD in seconds, MPS χ = 128 at 16 min per θ_h, light-cone MPS at
   1–7 min per cone. The device costs ≈ 1.4 QPU s per circuit.
9. **Structural claims.** The plaquette reading of the Clifford Z-stabilisers was checked against a minimum cycle basis of
   the graph: 14 cycles, 14 generators of weight ≤ 12, each supported inside one cycle.
10. **Classical exact-size limit.** Statevector ≤ 22 qubits per cone here (29 on this laptop). Converged light-cone MPS
    up to 64 qubits at θ_h ≤ 0.4. Stim unlimited.

### 5.9 Hardware run (`ibm_fez`, job `db3l144vf2bc73ctclkg`, 2026-10-08, 15 QPU s)

The repository owner ran the default job on `ibm_fez`: 12 circuits × 4 000 shots, optimisation level 1, the raw device
(no DD, twirling or readout mitigation). It was submitted at 08:13 UTC and analysed with `--job` at 08:40 UTC. It cost
15 QPU s against the 17.2 s estimate. `scripts/HARDWARE.md` (Outcome) lists the qubits, the calibration and the usage.

**Where the numbers come from.** Everything below is read from the record
`results/hardware/exp39-kicked-ising-156_ibm_fez_db3l144vf2bc73ctclkg.json`:

- device values: `items[*].counts` (qubit-ordered bitstrings) through `metrics.per_circuit[label].per_obs`;
- referee value, class and uncertainty: `items[*].exact.observables`, attached at build time, before the job ran;
- calibration-model predictions: `items[*].exact.prediction_calibration_model`;
- plaquettes and the uniform control: `metrics.per_circuit[label].clifford_checks` and `.uniform_control`;
- ZNE: `metrics.zne`; λ: `metrics.effective_noise_scale`; layout: `metrics.layout`;
- cost: `quantum_seconds` and `usage_after`.

`scripts/analyse_ibm_record.py` re-runs `analysis.analyse_records` offline on the stored counts and reproduces `metrics`
exactly (largest difference 0). It adds a 95 % CI to every number: percentile bootstrap over the 4 000 shots of each
circuit, 2 000 resamples, seed 0. Its output is `results/hardware/analysis_db3l144vf2bc73ctclkg.json`. Shot SEs are the
record's: √((1 − v²)/S), and for M the per-shot standard deviation over √S.

**The device graph is not the fake_fez graph, so §5.5's predictions do not apply point by point.**

- The build read the live calibration and produced graph `83d500`: 154 qubits and 166 couplers, against fake_fez's
  `c70821` with 151 and 164. The bulk qubit is physical 69 instead of 65.
- The Clifford check set is 12 plaquettes of weight ≤ 12 (9 × 6, 2 × 10, 1 × 12) instead of 14. The graph has 13
  independent cycles; the 13th cycle's generator has weight 14, above the cut.
- Every referee and model value in the tables below is the one computed at build time for this graph
  (`results/hardware/referees_83d500.json`). That is the hardware script's fast set: MPS χ = 32 only and SPD δ ≥ 10⁻³.
  §5.5's fake_fez values are quoted for orientation only.
- On this graph the exact k = 5 ⟨Z_b⟩ values (0.918 and 0.469) equal experiment 38's 21-qubit patch values to 10⁻¹³,
  where fake_fez's were 0.927 and 0.563.
- The class counts happen to be unchanged: 22 exact, 3 bounded, 23 unreferenced.

**Integrity.** `metrics.layout` has `n_moved` = 0 and `same_in_every_circuit` = true. The 154 physical qubits are 0–155
except 32 and 72. The graph and the labels are identical to the pending record's. Every circuit has 0 SWAPs, CZ count
= k × fold × 166 and CZ depth 3 per step.

#### ⟨Z_b⟩ and M against the referees

z = (device − referee)/√(SE² + unc²), given where the class allows a score. "unref." lists the record's two approximate
values. The last column is §5.5's pre-registration on the other graph: its referee, its model and its rehearsal.

⟨Z_b⟩ (bulk qubit, physical 69):

| circuit | CZ | device ± SE [95 % CI] | class: referee | z | model (live calibration) | §5.5 fake_fez: referee / model / rehearsal |
|---|---|---|---|---|---|---|
| θ_h 0.4, k 5 | 830 | +0.908 ± 0.007 [+0.895, +0.921] | exact 0.918 | −1.6 | 0.817 | 0.927 / 0.791 / Aer 0.787 |
| θ_h 0.4, k 10 | 1660 | +0.901 ± 0.007 [+0.888, +0.914] | bounded 0.910 ± 0.012 | −0.7 | 0.748 | 0.899 / 0.697 |
| θ_h 0.4, k 20 | 3320 | +0.878 ± 0.008 [+0.864, +0.893] | bounded 0.905 ± 0.024 | −1.1 | 0.634 | 0.927 / 0.570 |
| θ_h 0.8, k 5 | 830 | +0.488 ± 0.014 [+0.460, +0.514] | exact 0.469 | +1.4 | 0.409 | 0.563 / 0.472 / Aer 0.462 |
| θ_h 0.8, k 10 | 1660 | +0.425 ± 0.014 [+0.398, +0.454] | unref. (SPD 0.363, MPS₃₂ 0.666) | – | 0.288 | 0.314 / 0.259 |
| θ_h 0.8, k 20 | 3320 | +0.316 ± 0.015 [+0.285, +0.346] | unref. (SPD 0.179, MPS₃₂ 0.704) | – | 0.125 | 0.220 / 0.094 |
| θ_h 0.8, k 5, fold 3 | 2490 | +0.501 ± 0.014 [+0.476, +0.529] | exact 0.469 | +2.4 | 0.334 | 0.563 / 0.368 |
| θ_h 0.8, k 10, fold 3 | 4980 | +0.394 ± 0.015 [+0.365, +0.421] | unref. (SPD 0.363, MPS₃₂ 0.666) | – | 0.164 | 0.314 / 0.147 |
| θ_h 0.8, k 20, fold 3 | 9960 | +0.238 ± 0.015 [+0.210, +0.268] | unref. (SPD 0.179, MPS₃₂ 0.704) | – | 0.022 | 0.220 / – |
| θ_h π/2, k 5 | 830 | +0.005 ± 0.016 [−0.026, +0.036] | exact 0.000 | +0.3 | 0.002 | 0.000 / 0.018 / Stim −0.006 |
| θ_h π/2, k 10 | 1660 | +0.001 ± 0.016 [−0.032, +0.032] | exact 0.000 | +0.0 | 0.002 | 0.000 / 0.018 / Stim −0.025 |
| θ_h π/2, k 20 | 3320 | −0.003 ± 0.016 [−0.031, +0.030] | exact 0.000 | −0.2 | 0.002 | 0.000 / 0.018 / Stim +0.018 |

M (mean over the 154 qubits):

| circuit | CZ | device ± SE [95 % CI] | class: referee | z | model (live calibration) | §5.5 fake_fez: referee / model / rehearsal |
|---|---|---|---|---|---|---|
| θ_h 0.4, k 5 | 830 | +0.861 ± 0.001 [+0.859, +0.863] | exact 0.904 | −48.1 | 0.810 | 0.904 / 0.799 |
| θ_h 0.4, k 10 | 1660 | +0.835 ± 0.001 [+0.833, +0.838] | bounded 0.875 ± 0.024 | −1.7 | 0.696 | 0.875 / 0.666 |
| θ_h 0.4, k 20 | 3320 | +0.819 ± 0.001 [+0.817, +0.822] | unref. (SPD 0.846, MPS₃₂ 0.914) | – | 0.526 | 0.855 / 0.484 |
| θ_h 0.8, k 5 | 830 | +0.452 ± 0.002 [+0.449, +0.456] | exact 0.462 | −5.4 | 0.397 | 0.459 / 0.388 |
| θ_h 0.8, k 10 | 1660 | +0.364 ± 0.002 [+0.360, +0.367] | unref. (SPD 0.375, MPS₃₂ 0.657) | – | 0.286 | 0.370 / 0.270 |
| θ_h 0.8, k 20 | 3320 | +0.245 ± 0.002 [+0.242, +0.248] | unref. (SPD 0.194, MPS₃₂ 0.725) | – | 0.113 | 0.197 / 0.106 |
| θ_h 0.8, k 5, fold 3 | 2490 | +0.444 ± 0.002 [+0.441, +0.447] | exact 0.462 | −10.8 | 0.314 | 0.459 / 0.289 |
| θ_h 0.8, k 10, fold 3 | 4980 | +0.261 ± 0.002 [+0.258, +0.264] | unref. (SPD 0.375, MPS₃₂ 0.657) | – | 0.098 | 0.370 / 0.086 |
| θ_h 0.8, k 20, fold 3 | 9960 | +0.101 ± 0.001 [+0.098, +0.103] | unref. (SPD 0.194, MPS₃₂ 0.725) | – | 0.016 | 0.197 / 0.016 |
| θ_h π/2, k 5 | 830 | +0.007 ± 0.001 [+0.005, +0.010] | exact 0.000 | +5.7 | 0.009 | 0.000 / 0.008 / Stim −0.001 |
| θ_h π/2, k 10 | 1660 | +0.002 ± 0.001 [−0.000, +0.005] | exact 0.000 | +1.7 | 0.009 | 0.000 / 0.008 / Stim +0.002 |
| θ_h π/2, k 20 | 3320 | −0.002 ± 0.001 [−0.004, +0.001] | exact 0.000 | −1.4 | 0.009 | 0.000 / 0.008 / Stim −0.001 |

The weight-10 and weight-17 Z strings (no model prediction is attached at non-Clifford points, as in §5.5):

| circuit | weight 10: device ± SE [95 % CI] | class: referee | z | weight 17: device ± SE [95 % CI] | class: referee | z |
|---|---|---|---|---|---|---|
| θ_h 0.4, k 5 | +0.470 ± 0.014 [+0.443, +0.497] | exact 0.608 | −9.9 | +0.213 ± 0.015 [+0.183, +0.244] | exact 0.363 ± 0.002 | −9.7 |
| θ_h 0.4, k 10 | +0.449 ± 0.014 [+0.421, +0.476] | unref. (SPD 0.556, MPS₃₂ 0.609) | – | +0.302 ± 0.015 [+0.273, +0.331] | unref. (MPS₃₂ only: 0.532) | – |
| θ_h 0.4, k 20 | +0.457 ± 0.014 [+0.429, +0.483] | unref. (SPD 0.431, MPS₃₂ 0.650) | – | +0.201 ± 0.015 [+0.171, +0.232] | unref. (MPS₃₂ only: 0.376) | – |
| θ_h 0.8, k 5 | +0.026 ± 0.016 [−0.004, +0.057] | exact 0.054 ± 0.003 | −1.7 | +0.018 ± 0.016 [−0.013, +0.048] | unref. (MPS₃₂ only: 0.021) | – |
| θ_h 0.8, k 10 | +0.039 ± 0.016 [+0.007, +0.070] | unref. (SPD 0.000, MPS₃₂ 0.080) | – | −0.003 ± 0.016 [−0.033, +0.029] | unref. (MPS₃₂ only: 0.002) | – |
| θ_h 0.8, k 20 | +0.051 ± 0.016 [+0.021, +0.083] | unref. (MPS₃₂ only: 0.204) | – | −0.013 ± 0.016 [−0.044, +0.018] | unref. (MPS₃₂ only: 0.041) | – |
| θ_h 0.8, k 5, fold 3 | +0.049 ± 0.016 [+0.018, +0.081] | exact 0.054 ± 0.003 | −0.3 | +0.005 ± 0.016 [−0.025, +0.035] | unref. (MPS₃₂ only: 0.021) | – |
| θ_h 0.8, k 10, fold 3 | +0.046 ± 0.016 [+0.015, +0.077] | unref. (SPD 0.000, MPS₃₂ 0.080) | – | −0.032 ± 0.016 [−0.062, −0.002] | unref. (MPS₃₂ only: 0.002) | – |
| θ_h 0.8, k 20, fold 3 | +0.011 ± 0.016 [−0.019, +0.042] | unref. (MPS₃₂ only: 0.204) | – | +0.013 ± 0.016 [−0.018, +0.044] | unref. (MPS₃₂ only: 0.041) | – |
| θ_h π/2, k 5 | +0.006 ± 0.016 [−0.025, +0.038] | exact 0.000 | +0.4 | −0.007 ± 0.016 [−0.038, +0.023] | exact 0.000 | −0.5 |
| θ_h π/2, k 10 | −0.006 ± 0.016 [−0.036, +0.025] | exact 0.000 | −0.4 | −0.025 ± 0.016 [−0.056, +0.006] | exact 0.000 | −1.5 |
| θ_h π/2, k 20 | +0.015 ± 0.016 [−0.017, +0.047] | exact 0.000 | +1.0 | −0.010 ± 0.016 [−0.039, +0.022] | exact 0.000 | −0.6 |

![ibm_fez zb](results/ibm_fez_zbulk_vs_k.png)

![ibm_fez m](results/ibm_fez_magnetisation_vs_k.png)

The figures overlay the device on this graph's own referees: the light-cone exact points, SPD (post-hoc smallest δ
solid), MPS χ = 32 and the post-hoc χ = 128, the live calibration model, and experiment 38's patch. In the M panel at
θ_h = 0.8 the solid SPD line stops at k = 5, after which δ = 10⁻³ ran out of terms.

**What the certified points say (class exact).**

- **⟨Z_b⟩ at k = 5 is within 1.6 SE of exact at both angles.** It reads 0.908 ± 0.007 against 0.918, and 0.488 ± 0.014
  against 0.469. The scale-3 fold reads 0.501 ± 0.014, 2.4 SE above exact.
- **M at k = 5 keeps 95.2 % (θ_h = 0.4) and 98.0 % (θ_h = 0.8) of the exact value.** The live calibration model
  predicted 89.6 % and 86.0 %. The z-scores of M (−48 and −5.4) are large because its SE is only 0.001–0.002; the
  errors themselves are 0.043 and 0.009.
- **Readout accounts for half of that loss at θ_h = 0.4 and nearly all of it at θ_h = 0.8.** The post-hoc light cones
  give the exact ⟨Z_q⟩ of every qubit at k = 5. Applying each qubit's readout calibration alone (damping
  1 − P(1|0) − P(0|1) plus the offset P(0|1) − P(1|0)) gives retention 0.974 and 0.982. The 830-CZ circuit therefore
  costs M only 2.2 % at θ_h = 0.4 and 0.3 % at θ_h = 0.8.
- **The strings lose more.** At θ_h = 0.4 the weight-10 and weight-17 strings keep 77 % and 59 % of their exact values
  (0.470 against 0.608, 0.213 against 0.363). At θ_h = 0.8 the weight-10 string reads 0.026 ± 0.016 against
  0.054 ± 0.003 (1.7 SE).
- **At θ_h = π/2 the 12 named observables are 0 within 1.6 SE.** The one exception is M at k = 5, +0.0073 ± 0.0013,
  which is the uniform control below.

#### The Clifford checks and the uniform control

| k (θ_h = π/2) | checks (weights) | device mean ± SE [95 % CI] | live model | λ [95 % CI] | §5.5 fake_fez (14 checks): model / Stim sample | exact |
|---|---|---|---|---|---|---|
| 10 | 12 (9 × 6, 2 × 10, 1 × 12) | 0.383 ± 0.005 [0.374, 0.392] | 0.428 | 1.13 [1.11, 1.16] | 0.298 / 0.296 ± 0.004 | 1 |
| 20 | 12 (same) | 0.189 ± 0.005 [0.180, 0.198] | 0.224 | 1.11 [1.08, 1.15] | 0.109 / 0.106 ± 0.004 | 1 |

![ibm_fez clifford](results/ibm_fez_clifford_checks.png)

- **The witness works.** The mean plaquette is 84 and 41 SE above zero, so the device is far from dead, and well below
  the exact 1.
- **By weight**, the weight-6 checks read 0.435 / 0.231 (k = 10 / 20), the weight-10 ones 0.219 / 0.068 and the
  weight-12 one 0.239 / 0.053.
- **The device is 11–16 % below the live model**, so the model is slightly optimistic here (λ = 1.11–1.13).
- **It is above the §5.5 pre-registration (0.30 / 0.11).** That prediction was for the other graph and fake_fez's
  2025 calibration, whose median CZ error was 3.8 × 10⁻³ against 2.7 × 10⁻³ today.
- **Uniform control (k = 5).** The mean ⟨Z_q⟩ is +0.0073 ± 0.0013 [0.0047, 0.0098]; the readout asymmetry of the
  calibration predicts +0.0093.
  - The largest |⟨Z_q⟩| is 0.099 (physical 53).
  - 7 of 154 qubits sit beyond 3 SE, where 0.4 are expected by chance. Three of them (physical 101, 102 and 126, readout
    error 5.6–10.6 %) match their own readout offset in sign and size.
  - Across all qubits the correlation with the predicted offset is 0.24.

#### Effective noise scale λ

λ = ln(retention_device)/ln(retention_model) on exactly refereed points. The first four rows are the record's
`metrics.effective_noise_scale`; the rest apply the same formula to the other exact points.

| observable | θ_h, k | retention: device / model | λ [95 % CI] |
|---|---|---|---|
| plaquettes | π/2, 10 | 0.383 / 0.428 | **1.13** [1.11, 1.16] |
| plaquettes | π/2, 20 | 0.189 / 0.224 | **1.11** [1.08, 1.15] |
| M | 0.4, 5 | 0.952 / 0.896 | **0.44** [0.42, 0.46] |
| M | 0.8, 5 | 0.980 / 0.860 | **0.14** [0.09, 0.19] |
| M, fold 3 | 0.8, 5 | 0.962 / 0.679 | 0.10 [0.08, 0.12] |
| ⟨Z_b⟩ | 0.4, 5 | 0.989 / 0.890 | 0.10 [0.01, 0.22] |
| weight-10 string | 0.4, 5 | 0.773 / 0.449 | 0.32 [0.25, 0.40] |
| ⟨Z_b⟩, raw / fold 3 | 0.8, 5 | 1.04 / 0.87, 1.07 / 0.71 | undefined (device above exact) |

CIs are bootstrap percentiles over the resamples where the device retention is below 1: 94 % of them for ⟨Z_b⟩ at
θ_h = 0.4 and all of them elsewhere.

The record's single summary, `effective_noise_scale_median` = 0.78, is the median of two different populations and
means nothing on its own.

- **On the plaquettes the calibration model is about right.** λ ≈ 1.1 is at the low end of the 1–4 that experiment 38's
  patch suggested (§3).
- **On every non-Clifford ⟨Z⟩ the device keeps far more signal than the model.** λ = 0.1–0.44.
- This is the comparison §5.6 told us to make before calling the model wrong, and the split is stronger than on the fake
  backend (λ 0.5–0.65 on M, 0.85 on the plaquettes). The model's error *magnitude* holds where the Clifford layers
  scramble every error. Its isotropic depolarising *form* is wrong for Z-basis observables at θ_h ≤ 0.8.
- Two candidates fit and this job cannot separate them:
  - T1 relaxation toward |0⟩, which is non-unital; §5.6's ablation shows it lifts ⟨Z⟩.
  - Z-biased (dephasing-type) gate errors. They barely touch a Heisenberg image made mostly of Z strings, which is what
    small RX rotations leave.

#### Two-point ZNE at θ_h = 0.8

| k | observable | raw → fold 3 → ZNE ± SE [95 % CI] | referee (class) | \|ZNE − ref\| / \|raw − ref\| | live model: ZNE |
|---|---|---|---|---|---|
| 5 | ⟨Z_b⟩ | 0.488 → 0.501 → 0.481 ± 0.022 [0.436, 0.522] | 0.469 (exact) | 0.013 / 0.019 | 0.447 |
| 5 | M | 0.452 → 0.444 → 0.457 ± 0.003 [0.451, 0.462] | 0.462 (exact) | 0.005 / 0.009 | 0.439 |
| 5 | weight 10 | 0.026 → 0.049 → 0.014 ± 0.025 [−0.033, 0.064] | 0.054 (exact) | 0.039 / 0.028 | – |
| 10 | ⟨Z_b⟩ | 0.425 → 0.394 → 0.441 ± 0.023 [0.397, 0.486] | unref. (SPD 0.363, MPS₃₂ 0.666) | – | 0.350 |
| 10 | M | 0.364 → 0.261 → 0.415 ± 0.003 [0.409, 0.420] | unref. (SPD 0.375, MPS₃₂ 0.657) | – | 0.380 |
| 20 | ⟨Z_b⟩ | 0.316 → 0.238 → 0.354 ± 0.024 [0.307, 0.402] | unref. (SPD 0.179, MPS₃₂ 0.704) | – | 0.176 |
| 20 | M | 0.245 → 0.101 → 0.317 ± 0.003 [0.312, 0.322] | unref. (SPD 0.194, MPS₃₂ 0.725) | – | 0.161 |

- **The one exactly checkable ZNE point (k = 5) shows almost nothing.** The fold costs the device little there (M
  0.452 → 0.444; the model predicted 0.397 → 0.314), so the extrapolation moves ⟨Z_b⟩ and M by less than 0.01.
  - On ⟨Z_b⟩ raw and ZNE are both within 1.4 SE of exact.
  - On M the error halves, from 0.009 to 0.005, which is still 1.9 SE.
- **At k = 10 and 20 the fold does cost signal** (M 0.364 → 0.261 and 0.245 → 0.101). The extrapolation then raises
  ⟨Z_b⟩ and M by 0.016–0.072, away from SPD. Those cells are unreferenced, and nothing certifies the direction.

#### The deep cells: θ_h = 0.4 (bounded) and the utility cell θ_h = 0.8, k = 20 (unreferenced)

**θ_h = 0.4.** The device is within 1.7 combined standard deviations of the bounded referees. Their bands (0.012–0.024)
are wider than the shot SE, so the check is loose:

- ⟨Z_b⟩ reads 0.901 ± 0.007 and 0.878 ± 0.008 at k = 10 and 20, against bounded 0.910 ± 0.012 and 0.905 ± 0.024
  (z = −0.7 and −1.1).
- M at k = 10 reads 0.835 ± 0.001 against bounded 0.875 ± 0.024 (z = −1.7).
- The post-hoc referees agree with the record's, at k = 10 / 20:
  - ⟨Z_b⟩: SPD at δ = 10⁻⁴ gives 0.910 / 0.906, MPS χ = 128 gives 0.911 / 0.913 (F = 0.97 / 0.91).
  - M: SPD at δ = 10⁻³ gives 0.883 / 0.879, MPS χ = 128 gives 0.886 / 0.894.
- With the post-hoc pair, M at k = 20 would meet the bounded rule: SPD 0.879 (next δ 0.846) against MPS χ = 128 0.894,
  a band of 0.033. The device's 0.819 ± 0.001 sits 0.060 below it. The record's class (unreferenced) stands.

**The utility cell, θ_h = 0.8, k = 20.**

| source | ⟨Z_b⟩ | M |
|---|---|---|
| device, raw | **0.316 ± 0.015** [0.285, 0.346] | **0.245 ± 0.002** [0.242, 0.248] |
| device, two-point ZNE | 0.354 ± 0.024 [0.307, 0.402] | 0.317 ± 0.003 [0.312, 0.322] |
| live calibration model | 0.125 | 0.113 |
| SPD, record (δ = 10⁻³ for ⟨Z_b⟩, 3·10⁻³ for M; next δ in brackets) | 0.179 (0.176) | 0.194 (0.135) |
| SPD, post-hoc δ = 3·10⁻⁴ / 10⁻⁴ | 0.200 / 0.212 | δ = 10⁻³ ran out of terms (2 × 10⁶) after k = 5 |
| MPS χ = 32, record | 0.704 (F = 1.7 × 10⁻⁷) | 0.725 |
| MPS χ = 128, post-hoc | 0.640 (F = 1.5 × 10⁻⁵) | 0.632 |
| §5.4 on the fake_fez graph (other graph): SPD / MPS χ = 128 | 0.220 / 0.643 | 0.197 / 0.663 |

- **The device sits between the two approximations, much closer to SPD.**
  - Raw ⟨Z_b⟩ is 0.104 above SPD's smallest-δ value (6.9 SE) and 0.324 below MPS χ = 128.
  - Raw M is 0.051 above SPD and 0.387 below MPS χ = 128.
  - ZNE moves both further from SPD.
- **SPD drifts upward as δ shrinks**: 0.179 → 0.200 → 0.212 for δ = 10⁻³ → 3·10⁻⁴ → 10⁻⁴. That is toward the device,
  but by 0.033, not 0.10. Its exact track record (§5.3, other graph) stops at k = 6.
- **MPS stays far off.** χ = 128 keeps fidelity 1.5 × 10⁻⁵ at k = 20 and reads 0.640. On this graph it is already 0.089
  off the exact ⟨Z_b⟩ at k = 5 (0.558 against 0.469).

#### Against experiment 38's 21-qubit patch (§5.8 there, read-only)

⟨Z_b⟩ error / M retention. Each experiment uses its own referee: the patch's exact values there, this graph's classes
here ("vs SPD" where the cell is unreferenced).

| θ_h, k | exp 38 `ibm_fez` raw (04 Oct) | `ibm_fez` + XY4 DD | `ibm_marrakesh` raw | this job, full chip |
|---|---|---|---|---|
| 0.4, 5 | 0.150 / 0.88 | 0.209 / 0.82 | 0.091 / 0.87 | 0.010 / 0.952 (exact) |
| 0.4, 10 | 0.155 / 0.76 | 0.225 / 0.67 | 0.123 / 0.75 | 0.009 / 0.955 (bounded) |
| 0.4, 20 | 0.218 / 0.51 | 0.302 / 0.46 | 0.210 / 0.51 | 0.027 (bounded) / 0.97 vs SPD (unref.) |
| 0.8, 5 | 0.049 / 0.84 | 0.083 / 0.67 | 0.067 / 0.81 | 0.019 / 0.980 (exact) |
| 0.8, 10 | 0.100 / 0.67 | 0.133 / 0.48 | 0.105 / 0.62 | unref.: 0.062 / 0.97 vs SPD |
| 0.8, 20 | 0.037 / 0.37 | 0.086 / 0.39 | 0.055 / 0.43 | unref.: 0.137 / 1.26 vs SPD |
| CZ per circuit | 110 / 220 / 440 | same | same | 830 / 1 660 / 3 320 |

- **The full chip lost less signal per qubit than the 21-qubit patch, not more.** §5.7 asked whether a lower full-chip
  retention would reveal crosstalk or spectator errors. The certified cells say the opposite: M keeps 0.952 / 0.980 at
  k = 5 with 830 CZ, against 0.81–0.88 / 0.67–0.84 with 110 CZ on the patch.
- **It is not the choice of qubits.** All 21 physical qubits of experiment 38's first `ibm_fez` job (145, 146, …, 107)
  ran in this job. On them M at k = 5 keeps 0.974 (θ_h = 0.4) and 1.008 (θ_h = 0.8) of its chip-exact value, against
  0.877 and 0.836 there. On the DD job's 21 qubits the numbers are 0.965 and 1.053, against 0.815 and 0.673.
- **The circuits are compiled differently.** At k = 5, experiment 38's circuits (optimisation level 3) carry 80 X gates,
  have CZ depth 24 and last 3.84 µs on 21 qubits. These carry no X gate, have CZ depth 15 and last 3.02 µs on 154 qubits
  (RZZ(−π/2) written in exact CZ form, level 1). The runs are also three to four days apart.
- Which of these explains a 3–9× smaller log-loss of M cannot be decided from this job. A same-day A/B of the two
  compilations on the patch (≈ 22 QPU s) would decide it.

#### Does the device win?

§6's criteria, applied to the utility cell:

1. **"Wins" against the 2023 framing means its k = 20 error is below the MPS χ = 128 error.** That cannot be measured,
   because no exact value exists. If SPD is within its drift of the truth (≈ 0.2), MPS χ = 128 is off by ≈ 0.43 and
   the raw device by ≈ 0.1. The device then beats the tensor network: the 2023 outcome, and nothing more.
2. **"Interesting" means its error is below SPD's.** That cannot be measured either.
   - Device and SPD disagree by 0.10 raw (6.9 SE) and 0.14 after ZNE (6.0 SE).
   - That gap is larger than SPD's δ drift (0.033). It is also larger than the device's certified accuracy on the same
     qubit at k = 5 (0.019 raw, 0.033 folded).
   - So one of them is off by more than its own track record suggests, and these referees cannot say which.

**Verdict: no win can be claimed.** The utility cell stays unreferenced; the device is placed (near SPD, far from MPS),
not scored. What did change against §6's expectation:

- λ ≥ 1 held on the plaquettes (1.1) but not on ⟨Z⟩ (0.1–0.44).
- "A real device at λ ≥ 1 will do worse" than the model's ZNE (0.132 on fake_fez, 0.176 on this graph) was wrong. The
  raw device reads 0.316 in the utility cell, far above the live model's raw 0.125. That is more retained signal, not a
  certified better answer.

## 6. Discussion & limitations

**Only classes exact certify anything.** A device number is checked only where the referee is exact: Stim at
θ_h = π/2, the light-cone statevector, or a converged light-cone MPS. In the default job that means:

- ⟨Z_b⟩ and M at k = 5;
- the weight-10 and weight-17 strings at k = 5 for θ_h = 0.4;
- the weight-10 string at k = 5 for θ_h = 0.8 (± 0.005);
- the 14 plaquettes and the uniform control at θ_h = π/2.

A "bounded" point (θ_h = 0.4, k = 10–20, ⟨Z_b⟩ and M at k = 10) is checked only to the stated band (0.008–0.020), and
only on the assumption that SPD and MPS agreeing means both are right. An "unreferenced" point certifies nothing
(`docs/04` §2, artefact 12). Those are all θ_h = 0.8 points beyond k = 5 and every string beyond k = 5. Their numbers are
reported so the device can be placed between the two approximations, not so it can be scored.

**When the device "wins".** In the utility cell (θ_h = 0.8, k = 20) the approximations disagree by 0.42 on ⟨Z_b⟩ and 0.47
on M:

- SPD gives 0.220. It moves by 0.036 between δ = 10⁻³ and 3·10⁻⁴, and has a ≤ 0.002 track record up to k = 6.
- MPS χ = 128 gives 0.643, at F = 3.8 × 10⁻⁶. It is 0.14–0.18 wrong already at k = 5–6.

The device "wins" against the 2023 framing only if its error at k = 20 is below the MPS χ = 128 error. Even that cannot be
measured here, because there is no exact value. If SPD is right, the MPS error is ≈ 0.42, a bar the calibration model's
raw device (0.094, error ≈ 0.13) already clears. The device is **interesting** only if its error is below the SPD error.
That requires landing within SPD's own δ-spread (≈ 0.04) of the truth, and the truth is exactly what nobody has at
151 qubits. The model predicts ZNE reaches 0.132, i.e. 0.09 from SPD. A real device at λ ≥ 1 will do worse. So the
expected outcome is the 2023 outcome: the device beats a weak tensor network, and an efficient Pauli-propagation method
beats the device.

**What the real job showed (§5.9).** On the live graph the device landed between the two approximations, near SPD: raw
⟨Z_b⟩ = 0.316 ± 0.015 against SPD 0.179–0.212 (δ = 10⁻³ → 10⁻⁴) and MPS χ = 128 0.640. Device and SPD disagree by
0.10 (6.9 SE). That is more than SPD's δ drift (0.033) and more than the device's certified error at k = 5 (≤ 0.033),
so neither criterion above can be decided and no win is claimed. The expectation of λ ≥ 1 held on the plaquettes
(1.1) and failed on ⟨Z⟩ (0.1–0.44): the device kept more signal than the model, which is not the same as being right.

**Simulability, point by point.**

- **Clifford points.** Every θ_h = π/2 point is classically exact at any n (Stim, 0.3 s).
- **Shallow points.** Every k ≤ 5 point is exact for ⟨Z_b⟩ and M (cones ≤ 19 qubits), and so are most k = 5 strings.
- **Weak-field points.** θ_h = 0.2 and 0.4 stay near-product. MPS χ = 128 keeps F = 0.89 at θ_h = 0.4, k = 20, and SPD
  and MPS agree within 0.02 on ⟨Z_b⟩. The device is not needed there.
- **Scrambled points.** For θ_h ≥ 1.0, SPD says ⟨Z_b⟩ and M relax to ≈ 0.01 by k = 20, the infinite-temperature value.
  A noisy device also relaxes to 0, so these points cannot separate a good device from a bad one. This is the scrambled
  regime of experiment 38 §5.3.
- **The window where hardware could matter** on this graph is θ_h ≈ 0.6–0.8 at k ≥ 10. Only there do our two methods fail
  to agree. Belief-propagation tensor networks on the heavy-hex graph (Tindall et al.) are the referee that closed this
  window for the 127-qubit Eagle; we have not implemented them.

**Limitations.**

- **One real job.** One device, one calibration, 4 000 shots per circuit, and folding as the only mitigation. Every
  comparison in §5.9 rests on it.
- **The calibration model is Pauli-only.** It misses amplitude damping, which the ablation shows biases ⟨Z⟩ upward
  (λ_fake = 0.64–0.84). It also misses coherent errors, crosstalk and leakage, which bias the other way. On the real
  device the net effect is large: λ = 0.1–0.44 on ⟨Z⟩ against 1.1 on the plaquettes (§5.9).
- **§5.1–5.8 use fake_fez's 2025-02 snapshot.** The real job ran on a different graph (154 qubits, 166 couplers,
  signature `83d500`), so §5.5's predictions do not apply point by point. §5.9 uses the referees and the model computed
  for the live graph at build time.
- **The live referee set is the fast one.** At build time the hardware script computes MPS χ = 32 and SPD δ ≥ 10⁻³
  only. The χ = 128 and δ = 10⁻⁴ values in §5.9 were computed after the job and change no class.
- **Kim et al. measured mixed Paulis.** Their weight-10 and weight-17 observables were mixed X/Y/Z stabilisers of the
  Clifford point; ours are Z strings. Measuring theirs needs basis rotations, which would add circuits.
- **Our approximate referees are weaker than the strongest published ones.** SPD stops at δ = 3·10⁻⁴ and 2 × 10⁶ terms
  in numpy, and MPS at χ = 128 in RCM order. Begušić & Chan went further with more memory, and the published BP-TN and
  PEPO methods were not implemented.
- **The outlier rule is a choice.** Other thresholds give a different graph and different exact values (the signature
  changes, and the labels with it).
- **The QPU-second estimate is a rule of thumb.** It is 1.4 s per circuit, measured on ≤ 21-qubit circuits; the 129-qubit
  job of experiment 16 cost 1.25 s per circuit.
- **The laptop was shared and heavily loaded during the run.** Wall-clock numbers are indicative.

**Next.**

1. Explain the gap with experiment 38 (§5.9): run both compilations of the 21-qubit patch in one job on the same day
   (≈ 22 QPU s).
2. Add a belief-propagation tensor-network referee on the heavy-hex graph, to test whether the θ_h = 0.6–0.8, k ≥ 10
   window closes.
3. Add a non-unital (amplitude-damping) channel to the Heisenberg model. It is a branching rule like RX: Z → (1 − γ) Z + γ I.
   It must reproduce §5.9's split: λ = 0.1–0.44 on ⟨Z⟩ and 1.1 on the plaquettes.
4. Run the `--full` job (95 QPU s). The default job gave a usable plaquette λ (1.1), with the caveat on ⟨Z⟩ above.

## 7. Reproduce

```
cd experiments/39-kicked-ising-heavy-hex-156
uv sync
uv run pytest -q                  # 29 tests, 15–45 s: edge colouring, device graph, fold = identity, physical = logical
                                  # circuit, Stim = statevector at θ_h = π/2, experiment 38's 0.46855, SPD = statevector
                                  # (5 angles), multi-word SPD (n = 135) = Stim, noisy SPD = density matrix (n = 6) and =
                                  # noisy Stim, light cone = statevector, MPS exact at large χ, Z-stabiliser checks,
                                  # --quick smoke run, hardware dry run on fake:fez (SWAP-free, 1 CZ per RZZ, CZ depth 3 per
                                  # step, calibrated qubits kept), --job rebuilds the submitted graph, the offline
                                  # re-analysis reproduces the real job's metrics exactly
uv run python run.py --quick      # ≈ 21 s: θ_h ∈ {0.8, π/2}, k ∈ {5, 10}, cheap referee settings
uv run python run.py              # full: 7 414 s on a shared laptop; checkpointed per θ_h in results/checkpoint_<sig>.json
                                  # (an interrupted run resumes; delete it to recompute), Aer rehearsals cached in
                                  # results/rehearsal_cache_<sig>.json
```

Hardware commands, the dry-run table, the reading guide and the real job's outcome are in `scripts/HARDWARE.md`; the
results are in §5.9. The real job's analysis runs offline from its record:

```
uv run python scripts/analyse_ibm_record.py --job db3l144vf2bc73ctclkg --posthoc 0.8   # post-hoc referees on the job's
uv run python scripts/analyse_ibm_record.py --job db3l144vf2bc73ctclkg --posthoc 0.4   # graph, ≈ 12–15 min per θ_h
uv run python scripts/analyse_ibm_record.py --job db3l144vf2bc73ctclkg                 # re-analysis, bootstrap CIs,
                                                                                         # results/ibm_fez_*.png (≈ 2 s)
```

Outputs:

- `results/results.json`: config; metrics `headline`, `graph`, `cone_sizes`, `predictions` (per circuit and observable:
  class, referee, SPD, MPS, model, fake values), `zne_model`, `ladder`, `referees`, `mps`, `rehearsal`, `exp38_baseline`
  and `timing_s`.
- `results/predictions.csv`.
- `results/referees_c70821.json`: the referee bundle the hardware script reads.
- `results/run.log`.
- Figures: `zbulk_vs_k.png`, `magnetisation_vs_k.png`, `z10_vs_k.png`, `z17_vs_k.png`, `referee_ladder.png`,
  `clifford_checks.png`, `chip_graph.png`.
- `results/hardware/`: the default and `--full` dry runs and the fake rehearsal record, and for the real job:
  - `exp39-kicked-ising-156_pending_db3l144vf2bc73ctclkg.json` (the submitted graph) and
    `exp39-kicked-ising-156_ibm_fez_db3l144vf2bc73ctclkg.json` (counts, referees, metrics, calibration, usage);
  - `referees_83d500.json` (the build-time referees of the live graph) and `posthoc_referees_83d500_th*.json`;
  - `analysis_db3l144vf2bc73ctclkg.json` (the offline re-analysis with bootstrap CIs).
- Real-job figures: `ibm_fez_zbulk_vs_k.png`, `ibm_fez_magnetisation_vs_k.png`, `ibm_fez_clifford_checks.png`.

**Code reused from experiment 38** (copied, not imported; experiments stay independent):

- the kicked-Ising convention (`circuits.py`);
- the RCM-numbered heavy-hex patch (`device.heavy_hex_patch`);
- the sparse-Pauli-dynamics algebra (`spd.py`, extended to multi-word masks, colour-class Clifford layers and Pauli
  noise);
- the quimb MPS wrapper (`mps.py`, extended with an environment sweep);
- global folding with barriers and two-point ZNE (`circuits.circuit_layers`, `circuits.physical_circuit`,
  `observables.zne_linear`);
- the results helper (`common.py`).

**Simulators used directly**, because qcore has no such backend: quimb `CircuitMPS`, Stim's tableau and sampler with
noise, and Aer with the fake backend's noise model.

## References

- Y. Kim et al., "Evidence for the utility of quantum computing before fault tolerance", Nature 618, 500–505 (2023).
- J. Tindall, M. Fishman, E. M. Stoudenmire, D. Sels, "Efficient tensor network simulation of IBM's Eagle kicked Ising experiment", PRX Quantum 5, 010308 (2024), arXiv:2306.14887.
- T. Begušić, G. K.-L. Chan, "Fast classical simulation of evidence for the utility of quantum computing before fault tolerance", arXiv:2306.16372 (2023).
- T. Begušić, J. Gray, G. K.-L. Chan, "Fast and converged classical simulations of evidence for the utility of quantum computation", Sci. Adv. 10, eadk4321 (2024), arXiv:2308.05077.
- H.-J. Liao et al., "Simulation of IBM's kicked Ising experiment with projected entangled pair operator", arXiv:2308.03082 (2023).
- M. S. Rudolph et al., "Classical surrogate simulation of quantum systems with LOWESA", arXiv:2308.09109 (2023).
- K. Kechedzhi et al., "Effective quantum volume, fidelity and computational cost of noisy quantum processing experiments", Future Gener. Comput. Syst. 153, 431 (2024), arXiv:2306.15970.
- S. Anand, K. Temme, A. Kandala, M. Zaletel, "Classical benchmarking of zero noise extrapolation beyond the exactly-verifiable regime", arXiv:2306.17839 (2023).
- S. Patra et al., "Efficient tensor network simulation of IBM's largest quantum processors", Phys. Rev. Research 6, 013326 (2024), arXiv:2309.15642.
- Y. Zhou, E. M. Stoudenmire, X. Waintal, "What limits the simulation of quantum computers?", PRX 10, 041038 (2020).
- C. Gidney, "Stim: a fast stabilizer circuit simulator", Quantum 5, 497 (2021); D. Gottesman, arXiv:quant-ph/9807006 (1998).
- E. H. Lieb, D. W. Robinson, "The finite group velocity of quantum spin systems", Commun. Math. Phys. 28, 251 (1972).
- D. Kőnig, "Gráfok és mátrixok", Mat. Fiz. Lapok 38, 116 (1931) (a bipartite graph of maximum degree Δ is Δ-edge-colourable).
- E. Cuthill, J. McKee, "Reducing the bandwidth of sparse symmetric matrices", Proc. 24th ACM National Conference (1969).
- K. Temme, S. Bravyi, J. M. Gambetta, PRL 119, 180509 (2017); T. Giurgica-Tiron et al., arXiv:2005.10921 (2020) (ZNE, global folding).
- J. Gray, "quimb: a python library for quantum information and many-body calculations", J. Open Source Softw. 3, 819 (2018).
- Experiment 38 of this repository (`experiments/38-ising-dynamics-trotter-utility`, README §5.3–5.8) and `docs/05-hardware-runs.md` §5 row 39.
