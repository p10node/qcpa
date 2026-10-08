# Measurement-induced dynamics on a Clifford chain as a device test: mid-circuit Z measurements without reset, every shot replayed in Stim

**Abstract.** Each layer of the circuits applies random single-qubit Cliffords and a CZ brickwork on a SWAP-free chain
of n = 20 or 40 qubits. After the layer, each qubit is measured in Z with probability p ∈ {0, 0.1, 0.3}, without reset,
for T ∈ {4, 8, 16} layers; then every qubit is read out. These are the circuits of the measurement-induced phase
transition (MIPT). Stim places this gate set's transition at p_c ≈ 0.11–0.13 (I3 crossings, n = 16–128), below the
0.16 of two-qubit-Clifford bricks. The device circuits, however, are short: their half-chain entropy stays ≤ 3.9 bits
at T = 16, so a device cannot "see" the transition at this depth, and we do not claim it does. We ask what a device
*can* be asked exactly. Every mid-circuit outcome is a real measurement with back-action. Given the outcomes the
device recorded, Stim knows exactly which later outcomes and final bits are determined and what they must be. One
compiled affine replay scores all 4 000 shots of a circuit in 7 ms. It gives the deterministic-bit accuracy, the rate
of mid-circuit outcomes the ideal circuit forbids, and a detector-error-model fit of three noise scales (gate, idle
during measurement, readout).

On the calibration of `fake:fez` the model predicts:

- deterministic-bit accuracy 0.907–0.984 per circuit (pooled error 6.3 % at p = 0.1 and 6.4 % at p = 0.3, of which
  idling during measurement layers is about half);
- 5.1 % / 8.5 % forbidden mid-circuit outcomes;
- a measurement layer that costs 5.4× a CZ layer per qubit (0.028 vs 0.0052): T1/T2 decay of the unmeasured
  qubits during 3 µs of measurement, ≈ 63 % of it pure dephasing.

A rehearsal through the hardware harness (Stim sampler, 5 seeds) recovers the model within shot noise. The
fit recovers injected noise scales without bias. The competing hypotheses (no measurement-layer cost, measurement
layers ×2) sit a median of 24 and 10 shot SEs from the full model per circuit on one 4 000-shot job.

Everything here is Clifford and Stim simulates it in milliseconds. The device run measures the cost of mid-circuit
measurement on a stabilizer state; it is not an advantage experiment. It ran on `ibm_fez` (job `db3llrsvf2bc73ctdgdg`,
22 QPU s; §5.7):

- Per p > 0 circuit, 0.876–0.972 of the deterministic bits were right.
- They lost 3.0–3.2 % per layer of age, against 2.2–2.4 % in the calibration model.
- The three-scale fit returns λ_gate = 4.8, or 4.0 with the submission-time readout calibration. It describes the
  detectors badly (χ²/dof 22–31).
- Circuits without mid-circuit measurements give λ_gate = 1.7. So the excess is not a 5× CZ error. It is a
  dephasing-like error that comes with the measurement layers, and the model files it under "gate".
- Charged to the measurement layers, that excess makes a measurement layer cost 5.4 [5.1, 5.6] gate layers, the
  twin's 5.4. The record's own parametrisation gives 1.5, so the split is model-dependent.

Nothing about the entanglement transition is claimed.

## 1. Background & gap

A random circuit in which each qubit is also measured with probability p per layer has two phases. Below a critical
rate p_c the entanglement of the monitored state grows to a volume law; above it the measurements win and the state
keeps an area law. This is the measurement-induced phase transition (MIPT). It was found in Clifford and Haar circuits
by Skinner, Ruhman & Nahum (PRX 9, 031009 (2019), arXiv:1808.05953) and Li, Chen & Fisher (PRB 98, 205136 (2018),
arXiv:1808.06134; PRB 100, 134306 (2019), arXiv:1901.08092; p_c ≈ 0.16 for brickworks of random two-qubit
Cliffords). Gullans & Huse recast it as a purification transition (PRX 10, 041020 (2020), arXiv:1905.05195). Zabalo
et al. showed that the tripartite mutual information I3 crosses at p_c for different sizes (PRB 101, 060301(R)
(2020), arXiv:1911.00008). Fisher, Khemani, Nahum & Vijay review the field (Annu. Rev. CMP 14, 335 (2023),
arXiv:2207.14280).

Hardware runs exist but they all fight the same problem. A measured trajectory occurs once, so any nonlinear quantity
of the state (an entropy) needs post-selection on the measurement record, which costs exponentially many shots, or a
classical decoder. Noel et al. ran a purification probe on trapped ions (Nat. Phys. 18, 760 (2022),
arXiv:2106.05881). Koh et al. used mid-circuit readout on IBM hardware (Nat. Phys. 19, 1314 (2023),
arXiv:2203.04338). Google Quantum AI measured measurement-induced entanglement and teleportation with a
classical-shadow decoder on a noisy processor (Nature 622, 481 (2023), arXiv:2303.04792). Li, Vijay & Fisher proposed
the way around post-selection for Clifford circuits: let a classical simulation, fed the device's own measurement
record, predict what the quantum state must do, and score the device against that prediction (PRL 130, 220404 (2023),
arXiv:2209.00609). The mid-circuit measurement itself has been characterised one qubit at a time, by gate-set
tomography (Rudinger et al., PRApplied 17, 014014 (2022), arXiv:2103.03008) and by randomized benchmarking suites
(Govia et al., NJP 25, 123016 (2023), arXiv:2207.04836).

**What this repository had.** Experiment 16 ran a unitary Clifford automaton on a 129-qubit path of `ibm_fez`
(README §5.8 there). Its deterministic cells were read correctly 94 % of the time at T = 1 and 67 % at T = 8, and Stim
checked all of it in 39 ms. Experiment 41 builds a multi-round repetition-code memory with mid-circuit measurement
and reset. Neither has measurements at random places inside a scrambling circuit, without reset, with the measured
qubit carried on into the next gates.

**The gap this folder closes.** We take the hardware question that a Clifford MIPT circuit can actually answer on a
device and make it exact and per-shot. Every mid-circuit outcome on the device is a real projective measurement with
back-action. Given the outcomes the device recorded, Stim knows exactly which later outcomes and which final bits
are deterministic and what their values must be (the Li–Vijay–Fisher idea, without the transition). So the device's
deterministic-bit accuracy, and the rate of mid-circuit outcomes the ideal circuit forbids, measure how measurement,
reset-free continuation and idling during measurement degrade a stabilizer state. A detector-error-model fit turns
those rates into an error per measurement layer next to the error per CZ layer. This is the same quantity experiment
16 measured for an automaton and experiment 41 for a code. Stim simulates every circuit in milliseconds, so there is
no advantage claim; the transition itself is computed in Stim as context only.

## 2. Problem formulation

**Circuits.** A chain of n qubits starts in |0…0⟩. Layer t = 1 … T consists of three steps:

1. a uniformly random single-qubit Clifford on every qubit (one of the 24, written as a shortest H/S word);
2. CZ on the bonds (i, i+1) with i ≡ t − 1 (mod 2) (open brickwork);
3. a Z measurement, without reset, of every qubit in a set M_t into classical register `m{t}`.

M_t is drawn once per circuit with probability p per qubit and fixed in the circuit, because the device cannot draw
at run time. So each circuit is one realisation. After layer T every qubit is read in Z into register `fin`. The
Clifford indices and the uniforms U[t, q] of one (n, seed, realisation) are drawn once on a 64 × n grid. A circuit
(p, T) takes the first T rows and measures where U < p. The measured sets are therefore nested in p, and circuits
with different T share their first layers (common random numbers). Default plan: n ∈ {20, 40} × p ∈ {0, 0.1, 0.3} ×
T ∈ {4, 8, 16}, one realisation, 18 circuits. `--full`: p ∈ {0, 0.05, 0.1, 0.2, 0.3, 0.5}, two realisations, 72
circuits.

**The joint record.** A shot returns a string of M = Σ_t |M_t| + n bits: the mid-circuit registers in layer order,
then `fin`, each qubit-ordered. This is `qcore.hwjob`'s `item.joint`.

**Why everything is affine.** For Clifford gates and Pauli measurements the unsigned stabilizer group evolves
independently of the outcomes; only the signs depend on them, and linearly over GF(2). Two facts follow. Which
measurements are random (⟨Z_q⟩ = 0 just before) is a property of the circuit, not of the shot. And every determined
outcome is an affine function of the earlier random ones:

  v_j = c_j ⊕ ⊕_{i random, i < j} A_{ji} m_i.

A *deterministic final bit* is a final qubit whose ⟨Z⟩ ≠ 0 given the mid-circuit outcomes. A *mid-circuit
inconsistency* is a recorded determined outcome m_j ≠ v_j, an event the ideal circuit forbids. Each such parity,
m_j ⊕ ⊕_{i∈supp(j)} m_i, is a *detector* in Stim's sense: deterministic without noise and flipped by errors. Entropies
and the deterministic set are also outcome-independent. One simulated trajectory per circuit gives the exact half-chain
entropy S(n/2) = rank_GF(2)(stabilizers restricted to A) − |A| (Fattal et al., quant-ph/0406168) and the
deterministic fraction.

**Noise model and the fit.** Three classes of Pauli noise act on the circuit that actually runs (the ISA circuit):

- gate: DEPOLARIZE1(1.5 e_sx) per sx/x pulse and DEPOLARIZE2(1.25 e_cz) per CZ. These are the RB average
  infidelities converted to Stim's total Pauli probability.
- idle: each chain qubit not measured in a mid-circuit layer idles for t_meas + 1.5 µs. It gets the Pauli twirl of
  T1/T2 decay: p_x = p_y = (1 − e^{−t/T1})/4 and p_z = (1 − e^{−t/T2})/2 − p_x.
- readout: assignment flips of every recorded bit.

Let D be a detector of circuit i, and let p_e be the probability of each error mechanism e of class c that flips it,
taken from the circuit's Stim detector error model at calibration strength. Every noise instruction carries a unique
tag, so Stim does not merge mechanisms and scaling stays exact. Then

  P_D(λ) = ½ (1 − Π_c Π_{e∈c, e flips D} (1 − 2 λ_c p_e)),

and λ = (λ_gate, λ_idle, λ_readout) maximises Σ_D [k_D log P_D + (S − k_D) log(1 − P_D)], with k_D the number of shots
where D fired. The implied per-qubit errors are λ_c times the calibrated per-qubit Pauli-error probability per gate
layer, per spectator per measurement layer, and per readout. The headline question, whether measurement layers cost
more than gate layers, is the ratio of the first two.

## 3. Method

- **Referee (`replay.py`).** `replay_tableau` walks one recorded string through a `stim.TableauSimulator`. It
  peeks ⟨Z_q⟩ before each mid-circuit measurement. A random outcome is forced to the recorded value with
  `postselect_z`. A determined one is compared with the record (a mismatch is an inconsistency) and kept at its only
  possible value. `compile_affine` reads (c, A) off R + 1 replays: every random outcome 0, then each one flipped
  alone. `evaluate` applies the compiled form to all shots with one matrix product. The tests check the compiled
  form shot by shot against the tableau replay on clean and corrupted records. They also check it against a numpy
  statevector replay with projectors at n ≤ 6, which gives the same random/determined classification, the same
  inconsistencies and the same deterministic final bits and values.
- **Context (`context.py`).** Half-chain entropy and deterministic fraction of the device circuits from one
  trajectory each, averaged over 40 fresh realisations per (n, p, T). The transition of this gate set is run on
  periodic chains of n = 16 … 128 for T = 2n layers. It reports S(n/2) and I3 of four quarters, with p_c from the I3
  crossings of consecutive sizes.
- **Device side (`device.py`, `hw.py`, `scripts/hardware_run_ibm.py`).** The chain choice is described in
  `scripts/HARDWARE.md`: outliers dropped with thresholds relaxed only as far as needed, longest path, best 40-window.
  n = 20 is the centred half. Full-width circuits are written on the physical qubits, so `qcore.hwjob` pins the
  layout and refuses SWAPs. Barriers frame every measurement layer, so the transpiler cannot drop the CZ layer in
  front of a measurement. `meta["cost_factor"] = 1 + 0.3 × (number of measurement layers)` was a deliberately
  conservative assumption; the device job used 22 QPU s against 71 estimated (§5.7), so `--cost-per-meas-layer 0`
  is the measured setting. `--job` re-reads the submitted chain from the pending record.
- **Noise model (`noise.py`).** `StimModel` converts any Clifford qiskit circuit to Stim, normally the ISA circuit
  after opt-level-3 transpilation (rz/sx/x/cz/measure). The transpiler commutes rz through CZs, so a single-qubit run
  between two CZs can contain non-Clifford angles. Runs are therefore merged into one unitary and split as
  rz(φ)·Clifford. The residual rz(φ) is carried into the qubit's next run, which is exact because it commutes with
  CZ, with depolarising channels and with the p_x = p_y idle channel. It is dropped in front of a Z measurement. The
  model then adds the three classes of §2. For the DEM, a bit whose ideal value is a known constant flips with its
  calibrated P(1|0) or P(0|1); any other bit is a fair coin and flips with their mean.
- **Rehearsal sampler.** `StimLocalSampler` is installed by the hardware script as `local_sampler` on fake backends.
  It samples the ISA circuit's Stim model (asymmetric classical readout flips applied to Stim's true outcomes) and
  returns one `BitArray` per register, so the harness reads it like a device result. It shares the prediction's noise
  model and therefore checks plumbing, not physics. An independent check runs Aer's stabilizer method with the same
  Pauli noise on a logical circuit (`tests/test_device_noise.py`); the detector flip rates agree within 4 SE.
- **Controls.** These are run on the same ISA circuits through the same analysis:
  - an ideal sampler (noiseless Stim): accuracy exactly 1 and no inconsistencies;
  - a uniform sampler (fair coins at the same shot count): accuracy ½ and P(consistent) = 2^-(#constraints);
  - four model hypotheses on every circuit: readout only, gates + readout, full, measurement layers ×2.
    Their distance in shot SEs says whether one 4 000-shot job can tell them apart;
  - fit recovery: the model is sampled with injected scales (idle ×2, gate ×2, idle ×0) and refitted.
- **qcore rule 3 exception.** qcore's IR has no multi-register dynamic circuits, tableau replay or detector error
  models, so Stim and qiskit are imported directly. Everything device-related goes through `qcore.hwjob`:
  `get_backend`, `transpile_items`, `item_counts_from_pub`, `pub_joint_counts`, `run_cli` and
  `estimate_qpu_seconds`.

## 4. Experimental setup

- **Plan.** The default plan is the hardware job: n ∈ {20, 40} × p ∈ {0, 0.1, 0.3} × T ∈ {4, 8, 16}, circuit seed 0,
  one realisation, 18 circuits. The `--full` plan has 72 circuits and is dry-run only here.
- **Device twin.** `fake:fez` (Heron r2, 156 qubits; calibration snapshot of 2025-02-26 shipped with
  qiskit-ibm-runtime 0.50.0). The chain and every calibration number are read from it at build time, exactly as the
  hardware script does against a live backend.
- **Shots.** Rehearsal: 4 000 per circuit (the device's), 5 sampler seeds. Shot bootstrap of the fit: 200 replicas
  (40 for the extra seeds, 50 for the recovery runs). Controls: 4 000 shots.
- **Context.** 40 realisations per (n, p, T) for the device family. Transition: 24 realisations for n = 16, 32, 64
  and 12 for n = 128, T = 2n, 12 values of p.
- **Software.** stim 1.16.0, qiskit 2.5.2, qiskit-aer 0.17.2, qiskit-ibm-runtime 0.50.0, Python 3.13.
- **Wall-clock** (Apple silicon laptop shared with five other agents, load 5–20): `run.py` 99 s (A layout +
  transpile 4 s, B context 15 s, C hypotheses 1.4 s, D rehearsal, controls and recovery 79 s); `run.py --quick` 2.5 s
  plus ≈ 3 s of imports; `pytest` 29 tests in ≈ 8 s; hardware dry run 5 s, fake rehearsal 11 s.

## 5. Results

All numbers below come from `results/results.json`, which `run.py` writes (CSV copies: `transition.csv`,
`device_context.csv`, `dry_run.csv`, `predictions.csv`). Records of the hardware script are in `results/hardware/`.
The device numbers of §5.7 come from the `ibm_fez` record and from its offline re-analysis
`results/hardware/reanalysis_db3llrsvf2bc73ctdgdg.json` (`scripts/reanalyse_hardware.py`).

### 5.1 Context: the transition of this gate set and where the device circuits sit (noiseless Stim)

![entropy vs p](results/context_entropy_vs_p.png)

Steady state on periodic chains, T = 2n layers. Each cell is S(n/2) / I3, mean over realisations (24 for n ≤ 64,
12 for n = 128; SE ≤ 0.8 bits):

| p | n = 16 | n = 32 | n = 64 | n = 128 |
|---|---|---|---|---|
| 0.00 | 7.2 / −5.6 | 15.2 / −13.4 | 31.1 / −29.0 | 63.0 / −61.5 |
| 0.04 | 5.3 / −2.9 | 9.4 / −5.2 | 16.8 / −10.3 | 30.6 / −22.5 |
| 0.08 | 3.5 / −0.6 | 5.3 / −1.2 | 8.2 / −2.4 | 13.3 / −5.2 |
| 0.10 | 3.0 / −0.4 | 4.1 / −0.5 | 5.1 / −0.5 | 7.6 / −0.9 |
| 0.12 | 2.5 / −0.2 | 2.6 / 0.0 | 2.8 / 0.0 | 4.1 / 0.0 |
| 0.16 | 2.0 / −0.1 | 1.5 / 0.0 | 1.8 / 0.0 | 2.2 / 0.0 |
| 0.30 | 0.7 / 0.0 | 0.4 / 0.0 | 0.5 / 0.0 | 0.8 / 0.0 |

The I3 curves cross at p_c = 0.107 (16/32), 0.13 (32/64) and 0.12 (64/128). For CZ + random single-qubit Clifford
bricks the transition is therefore at p_c ≈ 0.11–0.13, below the 0.16 of uniformly random two-qubit Clifford bricks
(Li, Chen & Fisher; Gullans & Huse). A plausible reason is that a CZ does not entangle a qubit that sits in a Z
eigenstate, so this brick entangles less per layer. Below p_c, S(n/2) grows with n (volume law). Above it, S(n/2) stays O(1).
The whole sweep (1 008 trajectories, up to 128 qubits × 256 layers) takes 14 s.

**The device circuits are far from that steady state.** These are mean values over 40 fresh realisations per point,
open chain from |0…0⟩ (SE ≤ 0.17 bits and ≤ 0.024 in fraction):

| p | S(n/2), n = 20, T = 4 / 8 / 16 | S(n/2), n = 40, T = 4 / 8 / 16 | deterministic final-bit fraction (n = 20 / 40, T = 16) |
|---|---|---|---|
| 0 | 1.2 / 2.1 / 3.8 | 1.1 / 2.2 / 3.9 | 0.003 / 0.002 |
| 0.05 | 0.9 / 1.4 / 2.4 | 0.9 / 1.5 / 2.3 | 0.10 / 0.09 |
| 0.1 | 0.8 / 0.9 / 1.7 | 0.8 / 1.2 / 1.1 | 0.20 / 0.19 |
| 0.2 | 0.5 / 0.5 / 0.7 | 0.5 / 0.7 / 0.5 | 0.35 / 0.35 |
| 0.3 | 0.3 / 0.4 / 0.5 | 0.3 / 0.3 / 0.3 | 0.46 / 0.46 |
| 0.5 | 0.2 / 0.1 / 0.2 | 0.1 / 0.2 / 0.1 | 0.63 / 0.65 |

At p = 0 the entropy grows by ≈ 0.2 bit per layer, so the volume-law plateau of n/2 = 10–20 bits needs T ≈ 2n =
40–80 layers (the depth of the transition sweep). That is 2.5–5× the deepest default circuit, with as many
measurement layers. So the 18 hardware circuits are in the early transient. Their entropy differs between p = 0 and p = 0.1 by 0.3–3 bits, which no
4 000-shot measurement of a 40-qubit state can resolve without post-selection anyway. What the measurements do
change, strongly and at every depth, is the fraction of final bits that are deterministic: it grows from ≈ 0 at
p = 0 to 0.2, 0.46 and 0.64 at p = 0.1, 0.3 and 0.5. Those bits are what the device is scored on.

Per hardware circuit (`dry_run.csv`): S(n/2) = 0–5 bits, deterministic final bits 0–21 and determined mid-circuit
outcomes 0–52 per circuit. 13 of the 18 circuits carry detectors. The p = 0 circuits carry none (except one constant
bit at n = 40, T = 4). They are the uniformity and support controls: their final strings must satisfy 0–4 parity
constraints and be fair coins otherwise.

**Dependence classes.** Most deterministic final bits are *copies*: their value equals one earlier recorded outcome.
At p = 0.3 that is 71 of 89 bits; the rest are 17 parities of ≥ 2 outcomes and 1 constant.

- *Last-layer copies* are back-to-back re-measurements of a qubit measured in layer T (a direct probe of readout and
  non-QND back-action).
- *Older copies* survive because every later single-qubit Clifford happened to map Z to ±Z (8 of 24 do).
- *Parities* carry the scrambled information: their value is a stabilizer of the monitored state reaching back up to
  16 layers.

### 5.2 The circuits on fake:fez (dry run)

The chain choice is described in `scripts/HARDWARE.md`: 40 qubits at outlier level 1, with 9 qubits and 10 couplers
dropped. CZ median 0.0040, readout 0.0073, T1/T2 157/112 µs. All 18 circuits embed perfectly (0 SWAPs). The ISA CZ
count equals the logical count: 38/76/152 at n = 20 and 78/156/312 at n = 40, with 2q depth = T. The circuits contain
0–182 mid-circuit measurements in 0–16 measurement layers. `qcore.hwjob` estimates
**71 QPU s at 4 000 shots** (Σ cost factor 50.4; the device used 22 s, §5.7). The `--full` plan (72 circuits) is **323 QPU s** by the same
factor, also SWAP-free.

### 5.3 Predictions: what each hypothesis says on the hardware circuits

Each cell is the deterministic final-bit accuracy, analytic from the per-class detector error models of the ISA
circuits on fake:fez's calibration of the chosen qubits:

| circuit | det. bits (final / mid) | readout only | gates + readout | **full model** | measurement idle ×2 | rehearsal (± shot SE) | forbidden mid outcomes: model / rehearsal |
|---|---|---|---|---|---|---|---|
| n20_p0.10_T4 | 2 / 1 | 0.9859 | 0.9830 | **0.9830** | 0.9830 | 0.9852 ± 0.0013 | 0.020 / 0.020 |
| n20_p0.10_T8 | 7 / 2 | 0.9816 | 0.9565 | **0.9113** | 0.8757 | 0.9119 ± 0.0018 | 0.019 / 0.018 |
| n20_p0.10_T16 | 4 / 2 | 0.9745 | 0.9745 | **0.9745** | 0.9745 | 0.9734 ± 0.0012 | 0.019 / 0.019 |
| n20_p0.30_T4 | 7 / 2 | 0.9784 | 0.9707 | **0.9552** | 0.9430 | 0.9547 ± 0.0013 | 0.039 / 0.039 |
| n20_p0.30_T8 | 12 / 7 | 0.9718 | 0.9573 | **0.9286** | 0.9053 | 0.9296 ± 0.0012 | 0.034 / 0.034 |
| n20_p0.30_T16 | 13 / 20 | 0.9723 | 0.9695 | **0.9459** | 0.9382 | 0.9465 ± 0.0009 | 0.055 / 0.055 |
| n40_p0.00_T4 | 1 / 0 | 0.9917 | 0.9840 | **0.9840** | 0.9840 | 0.9838 ± 0.0020 | – |
| n40_p0.10_T4 | 10 / 3 | 0.9734 | 0.9671 | **0.9358** | 0.9115 | 0.9355 ± 0.0012 | 0.013 / 0.014 |
| n40_p0.10_T8 | 10 / 3 | 0.9791 | 0.9763 | **0.9721** | 0.9680 | 0.9723 ± 0.0008 | 0.013 / 0.014 |
| n40_p0.10_T16 | 13 / 7 | 0.9738 | 0.9517 | **0.9066** | 0.9005 | 0.9083 ± 0.0011 | 0.106 / 0.107 |
| n40_p0.30_T4 | 21 / 17 | 0.9725 | 0.9678 | **0.9505** | 0.9362 | 0.9503 ± 0.0008 | 0.051 / 0.051 |
| n40_p0.30_T8 | 18 / 30 | 0.9763 | 0.9686 | **0.9319** | 0.9126 | 0.9330 ± 0.0009 | 0.083 / 0.082 |
| n40_p0.30_T16 | 18 / 52 | 0.9687 | 0.9537 | **0.9121** | 0.8900 | 0.9109 ± 0.0010 | 0.117 / 0.116 |

Pooled deterministic-bit error per p (all n, T; model):

| p | readout only | gates + readout | full | measurement idle ×2 |
|---|---|---|---|---|
| 0.1 | 0.023 | 0.036 | 0.063 | 0.076 |
| 0.3 | 0.027 | 0.036 | 0.064 | 0.081 |

Reading:

- Idling of the unmeasured qubits during measurement layers carries about half the predicted error, as much as all
  gates and readout together.
- At 4 000 shots the full model and "measurement layers free" differ by a median of 24 shot SEs per circuit (up to
  43). "Measurement idle ×2" sits a median of 10 SEs (up to 22) from the full model. One job separates these
  hypotheses on most circuits.
- Two circuits separate almost nothing: n20_p0.10_T16 (four last-layer copies, which only readout touches) and
  n20_p0.10_T4 (two short copies).
- Accuracy is not monotone in T, because each (n, p, T) is one realisation with its own set of deterministic bits:
  more copies (easy) or more old parities (hard). The age plot below is the clean dependence.

### 5.4 Rehearsal through the hardware harness (Stim local sampler, fake:fez)

![predictions vs rehearsal](results/predictions_rehearsal.png)

`run.py` rehearses through `qcore.hwjob`'s own pieces (`transpile_items`, `item_counts_from_pub`) with the local
sampler of §3. The hardware script's `--backend fake:fez --submit` gives the same numbers (same seeds;
`results/hardware/exp49-clifford-mipt_fake_fez_local.json`, 11 s).

- **Per circuit.** The rehearsal lands within |z| ≤ 1.7 of the model on all 13 circuits with deterministic bits. The
  spread over 5 sampler seeds is ≤ 0.0022 in accuracy, the same as the shot SE.
- **Pooled (Wilson 95 %).** Deterministic-bit error is 0.0623 [0.0612, 0.0634] at p = 0.1 (model 0.0629) and 0.0642
  [0.0634, 0.0650] at p = 0.3 (model 0.0643). By kind, at p = 0.1 / 0.3: copies 0.040 / 0.034, parities 0.29 / 0.19,
  constants 0.038 / 0.043. Forbidden mid-circuit outcomes: 0.0514 [0.0498, 0.0530] at p = 0.1 (model 0.0510) and
  0.0839 [0.0832, 0.0847] at p = 0.3 (model 0.0847).
- **Deterministic-bit error per layer** (age fit, 1 − 2ε = A(1 − 2e)^age): e = 0.0201 at p = 0.1 and 0.0230 at
  p = 0.3, with A ≈ 1.0. The model gives 0.0200 / 0.0231. The error of a bit is set by how far back its information
  reaches, not by T.
- **Noise-scale fit (closure test, truth 1).** Over 282 detectors in 13 circuits: λ_gate = 1.015 [0.953, 1.091],
  λ_idle = 0.987 [0.961, 1.008], λ_readout = 0.991 [0.972, 1.009]. Over 5 sampler seeds the means are 1.001 / 0.999 /
  1.000 with sd 0.037 / 0.014 / 0.008, matching the bootstrap widths. Implied per-qubit error: **5.2 × 10⁻³ per CZ
  layer, 0.028 per spectator per measurement layer, 0.011 per readout; measurement / gate = 5.4 [5.0, 5.8]**.
- **Exact-distribution checks.**
  - P(whole record consistent) runs from 0.95 (n20_p0.00_T4) down to 0.0047 (n40_p0.30_T16, 70 constraints), against
    2^-k = 10⁻²¹ for a uniform sampler.
  - P(final string in the ideal conditional support) is 0.12–0.96, against 5 × 10⁻⁷ – 0.5 for uniform.
  - P(all deterministic final bits right) is 0.17–0.98 per circuit.
- **Uniformity.** Random positions have mean P(1) = 0.494–0.498 against the readout-asymmetry prediction
  0.4956–0.4965. χ²/dof against ½ is 1.1–2.2, which is the readout asymmetry. Against the asymmetry model it is
  0.7–1.2, i.e. consistent.
- **Controls through the same analysis.** The ideal sampler (noiseless Stim) gives accuracy 1.000, zero forbidden
  outcomes and P(consistent) = 1 on every circuit. The uniform sampler gives accuracy 0.493–0.513 and P(consistent)
  = 2^-k.

This rehearsal shares its noise model with the predictions, so the agreement checks the plumbing, not the model:
layout, ISA → Stim conversion with transpiler-moved rz, registers, joint-string bookkeeping, replay and fit. The
independent check of the conversion is the Aer stabilizer test (§3).

### 5.5 Can one job answer the question? Fit recovery with injected noise

The model is sampled with injected scales at 4 000 shots × 18 circuits, 5 seeds each, and refitted (50 bootstrap
replicas per fit):

| injected (gate, idle, readout) | λ_gate | λ_idle | λ_readout | implied measurement / gate ratio |
|---|---|---|---|---|
| (1, 2, 1) | 1.003 ± 0.089 | 2.007 ± 0.023 | 0.993 ± 0.015 | 10.2–13.2 |
| (2, 1, 1) | 2.019 ± 0.030 | 0.997 ± 0.013 | 0.996 ± 0.012 | 2.69–2.83 |
| (1, 0, 1) | 0.994 ± 0.028 | 0.003 (lower bound e⁻⁶) | 0.994 ± 0.014 | 0.01–0.02 |

The point estimates are unbiased to within 2 %. The
gate scale is the least constrained: it is entangled with the much larger idle term, and its seed-to-seed sd grows
from 0.04 to 0.09 when idle is doubled.

The shot-bootstrap 95 % intervals covered the truth in 30 of 40 non-boundary cases. At the calibrated point their
width matches the seed spread. Away from it they are up to ≈ 2× too narrow for λ_idle and λ_readout. Read device
intervals as ≈ 1.5× optimistic.

### 5.6 Cost of the referee

On the largest circuit (n40_p0.30_T16, 222 recorded bits):

- the affine compile takes 0.09 s;
- the per-shot `TableauSimulator` replay takes 0.6 ms per shot (2.4 s for 4 000 shots);
- the vectorised replay of all 4 000 shots takes 7 ms;
- the per-class detector error models of the 18 circuits take ≈ 1.4 s.

`run.py` takes 99 s in total, most of it the bootstrap fits of the 5 rehearsal seeds and the 15 recovery runs.

### 5.7 Hardware run (`ibm_fez`, job `db3llrsvf2bc73ctdgdg`, 2026-10-08, 22 QPU s)

The default job ran as built: 18 dynamic circuits × 4 000 shots in one SamplerV2 job, submitted 08:57 UTC and collected
14:08 UTC. It used **22 QPU s**. The harness estimate was 71 s (cost factor 1 + 0.3 per measurement layer) and the
duration estimate ≈ 28 s, so mid-circuit measurement layers cost nothing measurable at this size (1.22 s per 4 000-shot
circuit). The chain, the calibration and the usage are in `scripts/HARDWARE.md`, "Outcome".

The record files:

- `results/hardware/exp49-clifford-mipt_pending_db3llrsvf2bc73ctdgdg.json` holds the calibration at submission.
- `results/hardware/exp49-clifford-mipt_ibm_fez_db3llrsvf2bc73ctdgdg.json` holds the joint counts and `metrics`, the
  `analyse()` output computed with the calibration read at collection.
- `scripts/reanalyse_hardware.py` works offline, with no IBM access, in ≈ 7–10 min. It rebuilds the 18 ISA circuits
  (op counts equal the record's for all 18), re-runs the analysis on the stored joint counts and reproduces the
  record's `metrics` exactly (max |Δ| = 0). It writes `results/hardware/reanalysis_db3llrsvf2bc73ctdgdg.json`.

Every number below is from the record (`metrics`) or from that file. Intervals are 95 %.

**Two calibrations; the submission one is the right reference.**

- Between submission (calibration cycle 08:06 UTC) and collection (13:47 UTC) the backend re-measured readout only.
  T1, T2, sx and CZ are identical in both snapshots.
- Qubit 23 (n = 40 chain, position 8) went from 0.010 to 0.244 readout error (P(1|0) 0.0002 → 0.352).
- The data show the job ran before that change:
  - qubit 23's fair final bits read P(1) = 0.491 over 32 000 trials, against 0.490 from the submission readout and
    0.609 from the collection readout;
  - its one deterministic copy bit (n40_p0.30_T4) flipped 1.35 % of the time, where the record's fit expects 27 %.
- The record's numbers are reported as recorded. The re-analysis with the submission-time calibration is reported next
  to them.

**Per circuit.** The deterministic final bits and the mid-circuit outcomes the ideal circuit forbids, against the
calibration model (λ = 1). z is in units of the shot SE, which is the honest per-circuit error bar because the bits of
one shot are correlated.

| circuit | det. bits final / mid | accuracy ± shot SE | model (collection cal., record) | z | model (submission cal.) | z | forbidden mid outcomes [95 %] | model (coll.) / (subm.) | P(record consistent) |
|---|---|---|---|---|---|---|---|---|---|
| n20_p0.00_T4 | 0 / 0 | – | – | – | – | – | – | – | 0.9575 |
| n20_p0.00_T8 | 0 / 0 | – | – | – | – | – | – | – | 0.6495 |
| n20_p0.00_T16 | 0 / 0 | – | – | – | – | – | – | – | 1.0000 |
| n20_p0.10_T4 | 2 / 1 | 0.9720 ± 0.0018 | 0.9751 | −1.7 | 0.9796 | −4.2 | 0.0010 [0.0004, 0.0026] | 0.0229 / 0.0229 | 0.8445 |
| n20_p0.10_T8 | 7 / 2 | 0.8759 ± 0.0021 | 0.8865 | −5.1 | 0.8862 | −4.9 | 0.0125 [0.0103, 0.0152] | 0.0234 / 0.0219 | 0.2343 |
| n20_p0.10_T16 | 4 / 2 | 0.9719 ± 0.0013 | 0.9729 | −0.8 | 0.9704 | 1.1 | 0.0118 [0.0096, 0.0144] | 0.0234 / 0.0219 | 0.3025 |
| n20_p0.30_T4 | 7 / 2 | 0.9452 ± 0.0013 | 0.9433 | 1.4 | 0.9433 | 1.4 | 0.0227 [0.0197, 0.0263] | 0.0406 / 0.0403 | 0.5455 |
| n20_p0.30_T8 | 12 / 7 | 0.9068 ± 0.0014 | 0.9188 | −8.6 | 0.9173 | −7.6 | 0.0374 [0.0352, 0.0397] | 0.0438 / 0.0445 | 0.1590 |
| n20_p0.30_T16 | 13 / 20 | 0.9538 ± 0.0009 | 0.9604 | −7.5 | 0.9571 | −3.7 | 0.0541 [0.0526, 0.0557] | 0.0553 / 0.0578 | 0.1880 |
| n40_p0.00_T4 | 1 / 0 | 0.9878 ± 0.0017 | 0.9844 | 1.9 | 0.9847 | 1.8 | – | – | 0.9327 |
| n40_p0.00_T8 | 0 / 0 | – | – | – | – | – | – | – | 0.5755 |
| n40_p0.00_T16 | 0 / 0 | – | – | – | – | – | – | – | 0.3982 |
| n40_p0.10_T4 | 10 / 3 | 0.9406 ± 0.0012 | 0.9466 | −5.1 | 0.9428 | −1.9 | 0.0136 [0.0117, 0.0158] | 0.0155 / 0.0136 | 0.3340 |
| n40_p0.10_T8 | 10 / 3 | 0.9664 ± 0.0009 | 0.9659 | 0.5 | 0.9696 | −3.6 | 0.0138 [0.0119, 0.0161] | 0.0155 / 0.0136 | 0.3277 |
| n40_p0.10_T16 | 13 / 7 | 0.9077 ± 0.0011 | 0.9057 | 1.9 | 0.9066 | 1.0 | 0.1226 [0.1188, 0.1265] | 0.1305 / 0.1310 | 0.0740 |
| n40_p0.30_T4 | 21 / 17 | 0.9415 ± 0.0008 | 0.9358 | 6.9 | 0.9488 | −9.0 | 0.0504 [0.0488, 0.0521] | 0.0451 / 0.0457 | 0.2392 |
| n40_p0.30_T8 | 18 / 30 | 0.9271 ± 0.0010 | 0.9334 | −6.7 | 0.9350 | −8.3 | 0.0810 [0.0795, 0.0826] | 0.0854 / 0.0759 | 0.0563 |
| n40_p0.30_T16 | 18 / 52 | 0.8995 ± 0.0010 | 0.9009 | −1.3 | 0.9007 | −1.2 | 0.1282 [0.1268, 0.1297] | 0.1314 / 0.1249 | 0.0018 |

- **Accuracy.** Deterministic-bit accuracy is 0.876–0.972 on the 12 circuits with p > 0. The single constant bit of
  n40_p0.00_T4 reads 0.988.
- **The model is close but not within shot noise.** The calibration model predicts every circuit to within 1.2 points
  of accuracy. In shot SEs that is |z| ≤ 8.6 with the collection calibration and |z| ≤ 9.0 with the submission one.
- **Qubit 23 alone moves n40_p0.30_T4** from z = +6.9 (collection calibration, which expects a 24 % readout on its
  copy bit) to −9.0 (submission calibration).
- **Forbidden mid-circuit outcomes** are below the collection model in 11 of 12 circuits. The extreme case is the
  constant mid-circuit outcome of qubit 50 at layer 2 (the n20 p > 0 circuits share it). It flips 0.10–0.22 % of the
  time, below that qubit's calibrated readout error of 0.35 %. The model expects 2.3 % at λ = 1 and 3.0 % at the
  fitted λ.
- **P(record consistent)** is 0.0018–0.96 (1 where there is no constraint). A uniform sampler would give
  2^-(#constraints), i.e. 10⁻²¹ at 70 constraints.

**Pooled per p** (all n and T). Wilson intervals over bits are too narrow, because bits of one shot are correlated.
The error per layer of age has a shot-bootstrap interval (200 replicas):

| p | det. final-bit error [95 %] | model coll. / subm. | copies | parities | constants | forbidden mid outcomes [95 %] | model coll. / subm. | **error per layer of age [95 %]** | model coll. / subm. |
|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 0.0688 [0.0677, 0.0700] | 0.0664 / 0.0662 | 0.0455 [0.0445, 0.0465] | 0.310 [0.303, 0.317] | 0.063 [0.056, 0.071] | 0.0550 [0.0533, 0.0567] | 0.0624 / 0.0616 | **0.0305 [0.0293, 0.0315]** (A = 1.02) | 0.0231 / 0.0235 |
| 0.3 | 0.0725 [0.0717, 0.0734] | 0.0699 / 0.0672 | 0.0408 [0.0401, 0.0415] | 0.205 [0.202, 0.208] | 0.071 [0.063, 0.079] | 0.0886 [0.0879, 0.0894] | 0.0911 / 0.0867 | **0.0319 [0.0312, 0.0326]** (A = 1.03) | 0.0217 / 0.0244 |

The `fake:fez` twin predicted 0.063 / 0.064 pooled error, 0.051 / 0.085 forbidden outcomes, and 0.020 / 0.023 per
layer (§5.4).

**Deterministic-bit error against the age of the bit** (pooled; Wilson 95 %; model at collection / at submission):

| age | p = 0.1: device | model | p = 0.3: device | model |
|---|---|---|---|---|
| 1 | 0.0209 [0.0200, 0.0219] | 0.025 / 0.024 | 0.0209 [0.0202, 0.0216] | 0.033 / 0.025 |
| 2 | 0.050 [0.048, 0.052] | 0.036 / 0.038 | 0.035 [0.033, 0.036] | 0.024 / 0.026 |
| 3 | 0.069 [0.066, 0.072] | 0.064 / 0.065 | 0.070 [0.068, 0.073] | 0.050 / 0.051 |
| 4 | 0.101 [0.097, 0.106] | 0.087 / 0.085 | 0.148 [0.145, 0.152] | 0.126 / 0.127 |
| 5 | – | – | 0.114 [0.105, 0.124] | 0.093 / 0.091 |
| 6 | – | – | 0.269 [0.256, 0.283] | 0.291 / 0.291 |
| 7 | 0.189 [0.177, 0.201] | 0.155 / 0.152 | 0.274 [0.260, 0.288] | 0.231 / 0.232 |
| 8 | 0.222 [0.209, 0.235] | 0.245 / 0.245 | 0.161 [0.153, 0.169] | 0.158 / 0.167 |
| 10 | – | – | 0.284 [0.276, 0.292] | 0.268 / 0.272 |
| 14 | – | – | 0.442 [0.427, 0.458] | 0.444 / 0.443 |
| 15 | 0.476 [0.461, 0.492] | 0.494 / 0.488 | 0.278 [0.265, 0.292] | 0.318 / 0.322 |
| 16 | 0.455 [0.439, 0.470] | 0.473 / 0.473 | – | – |

- **Model-free result: the deterministic bits lose 3.0–3.2 % per layer of age on the device**, against 2.2–2.4 % in
  the calibration model, i.e. 1.3–1.5× more.
- The age-1 bits are mostly back-to-back re-measurements (readout + non-QND). They err 2.09 %, less than the model's
  2.4–3.3 %. So the excess builds up per layer; it is not at the readout.

![predictions vs rehearsal and device](results/predictions_rehearsal.png)

Bottom row: the device against its calibration model (solid: collection calibration; dashed: submission calibration).

**The three-scale DEM fit** (282 detectors, 13 circuits). [ ] is the shot bootstrap (200 replicas), as in the record.
{ } is that interval widened by √(χ²/dof) on the log scale, a quasi-likelihood correction for a misspecified model.

| calibration | λ_gate | λ_idle | λ_readout | Pearson χ²/dof | gate layer (per qubit) | measurement layer (per spectator) | readout | ratio meas / gate |
|---|---|---|---|---|---|---|---|---|
| collection (**record**) | 4.76 [4.59, 4.95] {3.90, 5.94} | 0.715 [0.692, 0.737] {0.59, 0.84} | 0.666 [0.651, 0.682] {0.59, 0.76} | 31.2 | 0.0161 [0.0155, 0.0167] | 0.0239 [0.0231, 0.0246] | 0.0100 [0.0098, 0.0102] | 1.49 [1.39, 1.58] |
| submission | 4.02 [3.85, 4.22] {3.27, 5.04} | 0.747 [0.723, 0.770] {0.64, 0.86} | 0.865 [0.846, 0.885] {0.78, 0.96} | 22.2 | 0.0136 [0.0130, 0.0142] | 0.0249 [0.0241, 0.0257] | 0.0102 [0.0100, 0.0104] | 1.83 [1.70, 1.96] |
| *closure: data sampled from the model at the submission λ* | 4.08 | 0.738 | 0.878 | 0.89 | | | | |

The calibrated base rates are 0.00337 per qubit per gate layer, 0.0334 per spectator per measurement layer, and 0.0150
(collection) / 0.0118 (submission) per readout. The twin predicted a ratio of 5.4 [5.0, 5.8]. The live `ibm_fez`
calibration at λ = 1 predicts 0.0334 / 0.00337 = 9.9.

**What λ_gate ≈ 4–5 means, and what it does not.**

1. **The parametrisation is per gate.** Every sx/x pulse carries DEPOLARIZE1(1.5 e_sx) and every CZ carries
   DEPOLARIZE2(1.25 e_cz), each with its own calibrated error. One λ_gate multiplies all of them. "Gate layer" is that
   sum divided by n·T, i.e. per qubit per brickwork layer (≈ 92 ns on the device).
2. **The calibration has no bad couplers to blame.** The 39 chain bonds have a CZ median of 0.0026 and a maximum of
   0.0083; only 3 exceed twice the median (6–5, 48–49, 136–143). The sx median is 3.4 × 10⁻⁴.
3. **The excess is uniform along the chain, not a few bad qubits.** Giving each 10-qubit block of the chain its own
   λ_gate returns 3.79, 3.54, 4.55 and 3.86, with bootstrap intervals [3.3, 4.8].
4. **λ_gate and λ_idle trade off, but only partly.**
   - The bootstrap correlation of log λ_gate with log λ_idle is −0.66.
   - Pinning λ_gate = 1 moves λ_idle only to 1.04 (submission calibration) and costs ΔNLL = 751, i.e. 34 after
     dividing by χ²/dof. At λ_gate = 2 the cost is still 14.
   - So idle cannot absorb the excess. The data reject the calibrated gate error *in these circuits*.
5. **The model is misspecified, and the bootstrap intervals measure shot noise only.**
   - Pearson χ²/dof is 31 (record) and 22 (submission calibration). Data sampled from the model itself give 0.89–0.98.
   - The median detector sits 3.1 shot SEs from the fit.
   - So the shot-bootstrap intervals are not the uncertainty. §5.5 found them ≈ 1.5× too narrow under a correct
     model; here they are ≈ 5× too narrow, which is the { } column.
6. **Without mid-circuit measurements the gate scale is 1.7, not 4–5.**
   - The p = 0 circuits contain no mid-circuit measurement. Their 13 final-parity detectors (final bits fixed by
     other final bits) give λ_gate = 1.73 [1.60, 1.86] ({1.40, 2.13}, χ²/dof 7.8) with λ_readout 0.96.
   - Those detectors reject λ_gate = 4.02 by ΔNLL = 599, against 70 for λ_gate = 1.
   - A joint fit over all 18 circuits (294 detectors) with separate gate scales for circuits without and with
     measurement layers gives **1.79 [1.73, 1.86] vs 4.13 [4.01, 4.27]** (idle 0.736, readout 0.862, χ²/dof 21.4).
     The same fit on model-sampled data returns equal scales: 4.06 / 3.94 at truth 4.02, 1.83 / 1.80 at truth 1.8.
   - Experiment 46 ran on the same chip on the same day without mid-circuit measurement. Its error per CZ was 1.1–1.2×
     the same process-infidelity model, and 1.5–1.6× the reported-error model. Here the gate class also carries the 1q
     pulses, and the model has no idle inside gate layers. By the calibration's T1/T2 over the ≈ 92 ns layer, that
     idling would add ≈ 0.2 of the gate budget. So 1.7–1.8× is the same order as experiment 46's 1.1–1.2×, not 4–5×.
   - **The CZ layers are not 5× worse than calibrated. The 4–5× appears only in circuits that contain measurement
     layers.**
7. **The excess has a shape the model lacks: dephasing-like and tied to the measurements.** All fits below use the
   submission calibration. Each class gets its own λ. The closure column fits the same class set to data sampled from
   the model at the submission λ (true λ = 4.02 for every gate class).

   | class set | λ (bootstrap 95 %, 50 replicas) | χ²/dof | closure (truth 4.02) |
   |---|---|---|---|
   | gate Z-part / X-Y-part | 25.0 [23.4, 26.5] / 3.30 [3.15, 3.49]; idle 0.54 | 20.8 | 4.54 / 4.07 |
   | gate after a mid-circuit measurement of its qubit / other gates | 5.03 [4.88, 5.32] / 2.75 [2.56, 3.01]; idle 0.80 | 22.0 | 3.98 / 4.19 |
   | 1q pulses / CZ | 13.2 [12.2, 14.2] / 3.06 [2.89, 3.29]; idle 0.67 | 22.1 | 4.63 / 4.03 (weakly identified: 0.53 / 1.89 at truth 1.8) |
   | + chain-uniform spectator idle (median T1/T2), Z / X-Y part | gate 3.58, idle 0.58, uniform Z 0.88 [0.77, 0.95], uniform X-Y 0.00 [0.00, 0.08] | 21.7 | uniform 0.01 / 0.02 |
   | + X flip of each mid-measured qubit, (1 − e^{−t/T1})/2 | gate 3.80, decay 0.15 [0.12, 0.17] | 21.7 | – |
   | readout mid / final | 0.715 [0.695, 0.748] / 1.11 [1.08, 1.14]; gate 4.35 | 21.6 | – |
   | idle per 10-qubit block | 0.60, 0.71, 0.83, 0.92; gate 3.92 | 21.5 | – |

   - **Dephasing-like.** The data want Z-type error at ≈ 25× the gates' calibrated Z part (0.016 per qubit per layer
     against 0.00064), but X/Y-type error at only 3.3× (0.009 against 0.0027).
   - **Tied to the measurements.** Gates right after a measurement of their qubit are worse (5.0×) than the rest
     (2.75×).
   - **Spread over the chain.** A spectator dephasing that ignores the qubit's own T2 is wanted (0.88× the median-T2
     channel) on top of a smaller T2-weighted one (0.58×).
   - **Not a dominant mechanism.** T1 decay of the measured qubit during its own measurement is small (0.15× the
     T1-over-3.16 µs flip).
   - **No class set brings χ²/dof below 20.** The Pauli DEM cannot describe these data. The non-Pauli signatures below
     (T1 bias, per-qubit readout drift) are part of the reason.

**Measurement layer against gate layer.** The ratio is a statement about the parametrisation, not a measured
constant.

| parametrisation (submission calibration unless noted) | gate layer | measurement layer | ratio [95 %, bootstrap] |
|---|---|---|---|
| record: 3 scales, collection calibration | 0.0161 | 0.0239 | 1.49 [1.39, 1.58] |
| 3 scales | 0.0136 | 0.0249 | 1.83 [1.70, 1.96] |
| gate Z / X-Y split | 0.025 | 0.018 | 0.72 [0.66, 0.78] |
| T2-weighted + uniform spectator idle | 0.0121 | 0.0299 | 2.47 [2.30, 2.64] |
| **gate scale from the circuits without measurements; the p > 0 excess charged to the measurement layers** | **0.0061 [0.0059, 0.0063]** | **0.0326 [0.0321, 0.0332]** | **5.39 [5.11, 5.64]** |
| `fake:fez` twin (§5.4) / live calibration at λ = 1 | 0.0052 / 0.0034 | 0.028 / 0.033 | 5.4 / 9.9 |

- **The design cannot separate the two by timing.** 98 % of the qubit-layers of the p > 0 circuits sit in
  measurement layers (Σ n·L = 3 280 of Σ n·T = 3 360). A Z error on a qubit that has just been measured is invisible.
  So "per layer of a circuit with measurements" and "per measurement layer" are almost the same regressor. The fit
  separates them only by the spatial weighting (e_cz against T2), and that is how the record arrives at 1.49.
- **The p = 0 control is what identifies them.** The gate layers cost 1.8× their calibration when no measurement is
  present. Charging the rest to the measurement layers gives 0.033 per qubit per measurement layer, ≈ 5.4× a gate
  layer. That is the twin's 5.4 and ≈ the live calibration's T1/T2 prediction of 0.033 for the measurement layer
  itself.
- **Reading.** A mid-circuit measurement layer on this chain costs about what 3.2 µs of T1/T2 decay predicts, but not
  in the T2-weighted shape the model assumes. The fit then files it under "gate". The "measurement layers cost more"
  answer (`measurement_layers_cost_more: true`) holds in every parametrisation except the gate Z/X-Y split. Its size,
  1.5–5.4, is model-dependent. A design with measurement-free layers interleaved, or a DD arm, would measure it
  directly.

**Uniformity: the p = 0 anomalies and the non-Pauli signatures.** Fair positions against ½, against the readout
asymmetry at submission, and against the readout asymmetry at collection (the record's `mean_p1_model` /
`chi2_vs_model`):

| circuit | positions | mean P(1) ± SE | model subm. / coll. | χ²/dof vs ½ (p) | vs subm. model (p) | vs coll. model (p) | largest deviations (qubit: P(1), z vs subm.) |
|---|---|---|---|---|---|---|---|
| n20_p0.00_T4 | 19 | 0.5010 ± 0.0018 | 0.4960 / 0.4974 | 2.39 (6 × 10⁻⁴) | 2.91 (2 × 10⁻⁵) | 2.73 (7 × 10⁻⁵) | 45: 0.509, +3.4; 49: 0.519, +2.6; 46: 0.517, +2.4; 88: 0.517, +2.4 |
| n20_p0.00_T8 | 16 | 0.4941 ± 0.0020 | 0.4959 / 0.4976 | 2.07 (7 × 10⁻³) | 1.21 (0.25) | 1.88 (0.02) | 89: 0.471, −2.8; 49: 0.510, +1.5 |
| n20_p0.00_T16 | 20 | 0.4978 ± 0.0018 | 0.4961 / 0.4974 | 1.15 (0.29) | 0.97 (0.49) | 1.12 (0.32) | – |
| n40_p0.00_T4 | 38 | 0.4930 ± 0.0013 | 0.4961 / 0.4995 | 4.60 (2 × 10⁻¹⁹) | 3.85 (1 × 10⁻¹⁴) | 9.43 | 125: 0.552, +6.4; 107: 0.462, −4.1; 5: 0.467, −3.9 |
| n40_p0.00_T8 | 36 | 0.4967 ± 0.0013 | 0.4961 / 0.5003 | 1.90 (9 × 10⁻⁴) | 1.68 (7 × 10⁻³) | 9.24 | 46: 0.519, +2.6; 58: 0.477, −2.5 |
| n40_p0.00_T16 | 38 | 0.4933 ± 0.0013 | 0.4963 / 0.4995 | 6.93 (2 × 10⁻³⁵) | 6.66 (1 × 10⁻³³) | 13.48 | **125: 0.389, −14.1** (88 % of χ² in the top 4) |
| p > 0 circuits (12) | 20–152 | 0.4848–0.4958 | ≈ 0.496 / 0.497–0.502 | 3.6–10.1 | 3.3–8.5 | 3.4–21.8 | systematic deficit of 1s on the final bits |

- **n20_p0.00_T8 (p = 7 × 10⁻³ against ½) is readout asymmetry.** Against the submission readout model it is
  consistent (p = 0.25).
- **n20_p0.00_T4 (p = 6 × 10⁻⁴) is not.**
  - Four qubits (45, 49, 46, 88) read 1 too often, by 1.7–2.7 points. That is the wrong sign for T1 decay and for
    their readout asymmetry.
  - The mean, 0.5010 ± 0.0018, is 2.0 SE above the record's `mean_p1_model` (0.4974) and 2.8 SE above the
    submission model (0.4960).
  - The readout asymmetry of some chain qubits moved between the snapshots: qubit 45's P(0|1) went 0.050 → 0.026,
    which turns its model from 0.482 into 0.502. So part of this χ² is readout drift that neither snapshot captures.
    The rest is unexplained at 4 of 20 positions.
- **These biases are not Pauli noise.**
  - In every p = 0 circuit all biased qubits are entangled: no single-qubit Pauli stabilises them, so their ideal
    marginal is exactly ½ and Pauli noise cannot move it.
  - Only non-unital noise (T1, readout asymmetry or its drift, leakage) or coherent errors (to first order) can.
  - Qubit 125 reads 0.552 in n40_p0.00_T4 and 0.389 in n40_p0.00_T16 (z = +6.4 and −14.1). It is the most
    biased qubit pooled over all circuits (0.464, z = −13.2). Its calibrated readout is 0.019 / 0.022 and symmetric.
    A circuit-dependent sign points to a coherent error or a readout that changed during the job, the same kind of
    event as qubit 23's.
- **p > 0: the T1 signature the model omits.**
  - The fair final bits of qubits that idled through the last measurement layer read P(1) 1.02 ± 0.05 points below
    the readout model, over 213 positions.
  - Amplitude damping over the measurement window predicts −0.80 (over t_meas = 1.66 µs) to −1.52 points (t_meas
    + 1.5 µs). Pauli-twirled T1 in the model predicts 0.
  - Across all 40 chain qubits the pooled final-bit z has mean −2.4 (72 % negative).
- **Deterministic copies err more when the ideal value is 1:** 5.54 ± 0.05 % against 2.96 ± 0.04 % for 0
  (parities: 24.3 against 20.7 %). Readout alone accounts for 1.71 against 0.82 %. The extra ≈ 1.7-point asymmetry is
  decay of |1⟩ during the circuit. The Pauli DEM treats it as symmetric, which is part of its χ².

**What is not claimed.**

- Nothing about the measurement-induced transition. The device circuits are in the entropy transient (§5.1), and no
  quantity measured here is sensitive to p_c ≈ 0.11–0.13.
- Nothing classically hard. Every number above is checked against Stim in milliseconds.
- No precise "cost of a measurement layer". The device fixes the total error per layer of age (3.0–3.2 %) and the gate
  scale without measurements (1.7–1.8×). The split into gate and measurement layers is model-dependent (1.5–5.4).

**Cost.** 22 QPU s, 1.22 s per circuit, with 0–16 mid-circuit measurement layers. The 0.3-per-layer cost factor was
3.2× too conservative: use `--cost-per-meas-layer 0`. Re-analysis: `uv run python scripts/reanalyse_hardware.py`.
Figures: `uv run python run.py --replot`.

## 6. Discussion & limitations

**Everything is classically exact; the device result is a characterisation, not an advantage.** Every circuit is
Clifford (H, S, CZ, Z measurement). Under any Pauli noise model Stim simulates the 40-qubit, 16-layer circuits, the
transition sweep at 128 qubits and the per-shot replay in milliseconds (§5.6). Under docs/04 checklist item 6 the
answer is plain: all points of this experiment are classically exact at any size, by Gottesman–Knill. Nothing the
device returns can be "hard"; the experiment measures how a real device departs from a stabilizer circuit.

**What the device can certify, and what it cannot.**

- It certifies the error of deterministic bits and forbidden outcomes against an exact, record-conditioned referee.
  This is the docs/04 §2 artefact 12 requirement, a number somebody can check: the referee is exact for the recorded
  outcomes, not a model.
- It was meant to certify three noise scales relative to the calibration, and whether a measurement layer costs more
  per qubit than a CZ layer. On `ibm_fez` (§5.7) the scales came out as effective numbers of a misspecified model
  (Pearson χ²/dof 22–31, against 0.9–1.0 for data sampled from the model). Their shot-bootstrap intervals are ≈ 5×
  too narrow, not the ≈ 1.5× of §5.5. The device does fix two things robustly:
  - the error per layer of age of the deterministic bits, 3.0–3.2 % (1.3–1.5× the calibration model);
  - the gate scale in circuits without mid-circuit measurements, 1.7–1.8× the process-infidelity calibration.
  The split of the rest between gate and measurement layers is model-dependent: a measurement/gate ratio of 1.5–5.4.
  "Measurement layers cost more" holds in every parametrisation tried except one (the gate Z/X-Y split).
- It cannot certify anything about the MIPT. At T ≤ 16 the device circuits are in the entropy transient (§5.1), and
  entropies would need post-selection or the cross-entropy trick at much larger depth.
- The p_c ≈ 0.11–0.13 of this gate set is a Stim number and stays one.
- The fit interprets departures through a Pauli model. Non-Pauli physics (T1 decay during readout, leakage,
  measurement-induced state transitions, coherent ZZ crosstalk) appears only as a scaled class, as excess χ² in the
  uniformity check, or as a layer trend the model lacks. On the device all three appeared:
  - λ_gate absorbed a measurement-associated dephasing (4.0–4.8 with measurement layers, 1.7–1.8 without);
  - the fair final bits after a measurement layer read 1.0 point too few 1s (T1);
  - copies with ideal value 1 erred 2.6 points more than those with value 0, of which readout explains 0.9;
  - one qubit (125) was biased by +5 and −11 points in two p = 0 circuits.
- The three scales are not a unique decomposition. "Idle" means "whatever happens to unmeasured qubits while others
  are measured", and the gate scale is the weakest-constrained of the three (§5.5).

**Assumptions the device run tested (outcome after the arrow).**

1. 1.5 µs of extra idle per measurement layer (latency and ring-down) on top of the measurement (1.66 µs on
   `ibm_fez`). If the real dead time were longer, λ_idle > 1 would absorb it. → λ_idle = 0.72–0.75 for the
   T2-weighted channel. A chain-uniform spectator dephasing of 0.9× the median-T2 channel is wanted on top of it. The
   per-qubit "duration × own T2" shape is not what the device does, but the total measurement-layer cost (0.033 per
   qubit with the gate scale taken from the circuits without measurements) is about the calibration's 3.16 µs
   T1/T2 prediction.
2. Symmetric readout in the detector error model, except for bits with a known constant value. The asymmetric
   rehearsal sampler lands within |z| ≤ 1.7 of it on every circuit (§5.3). → On the device the error of
   deterministic bits depends on their ideal value beyond readout (T1 decay), and readout drifted between
   calibration snapshots: qubit 23 0.010 → 0.244, qubit 45 P(0|1) 0.050 → 0.026. The calibration that was in force
   at submission fits better (χ²/dof 22 against 31).
3. The cost factor 1 + 0.3 per measurement layer was a budget guess. → 22 QPU s against 71 estimated: mid-circuit
   measurement layers cost no measurable QPU time here.
4. The barriers around measurement layers keep the transpiler from deleting the CZ in front of a measurement, and on
   real hardware they also forbid some scheduling optimisations. That is intended, but it means the device circuit is
   not the shortest possible. → Not tested.

**Design limits.**

- One realisation per (n, p, T) in the default job, so accuracy versus T is not monotone (each point has its own
  deterministic set). The age decay and the fit pool over circuits and do not suffer from this; `--full` adds a
  second realisation.
- The p = 0 circuits carry almost no headline detectors. With random single-qubit Cliffords from |0…0⟩, the Z
  readout is scrambled after a few layers. They were planned as support and uniformity controls. On the device their
  13 final-parity detectors (final bits fixed by other final bits) became the control that identifies the gate scale
  without measurements (§5.7). A stronger p = 0 test would use the echo construction of experiment 16.
- Gate layers and measurement layers are nearly collinear in this design: 98 % of the qubit-layers of the p > 0
  circuits are in measurement layers, and a Z error on a just-measured qubit is invisible. Separating "per layer"
  from "per measurement layer" error therefore rests on the p = 0 control and on the spatial weighting of the
  classes. Measurement-free layers interleaved at fixed p (e.g. measuring every other layer), or a DD arm, would
  measure the split directly.
- Most deterministic bits are copies (80–89 %). The parity bits, the "nontrivial" ones that check a many-body
  stabilizer of the monitored state, number 0–5 per circuit. They dominate the error at high age (0.19–0.29) and are
  the bits most exposed to dephasing: a copy sits in a Z eigenstate, which pure Z dephasing cannot flip.
- The local rehearsal shares the model with the predictions. It proves the pipeline, not the physics. The Aer
  stabilizer test is the only independent simulator check, and it covers depolarising + readout noise only.
- Dynamical decoupling during measurement layers would directly attack the predicted dominant cost, but `--dd` and
  `--twirl` are not verified with these dynamic circuits (the repository's rule for dynamic circuits). The device
  run found the measurement-associated excess to be dephasing-like (§5.7), which is what DD targets, so a DD arm is
  the obvious second job.

**docs/04 checklist.**

1. Exact referee (Stim, record-conditioned) and uniform/ideal samplers.
2. No proxy objective: the detector parities are the quantity.
3. No feasibility issue.
4. The inherited inputs are the calibration (reported per qubit) and the 1.5 µs assumption.
5. Not applicable.
6. Simulability stated above.
7. Seeds everywhere. Wilson intervals and shot SEs on every rate, bootstrap CIs on the fit, 5 sampler seeds. The
   structure-removing control is the uniform sampler, plus the "measurement layers free" hypothesis.
8. Equal-budget sampler controls at 4 000 shots.
9. Legality: a deterministic bit is scored only where Stim proves it deterministic.
10. Referee cost: milliseconds per circuit, at any size.

## 7. Reproduce

```
cd experiments/49-clifford-measurement-dynamics
uv sync
uv run pytest -q                                    # 29 tests, ≈ 8 s
uv run python run.py --quick                        # ≈ 5 s (n = 20, T ≤ 8, 1 000 shots)
uv run python run.py                                # ≈ 100 s: results/results.json, *.png, *.csv
uv run python scripts/hardware_run_ibm.py --backend fake:fez            # dry run (no key), 5 s
uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit   # Stim rehearsal through the harness, 11 s
```

Hardware commands: `scripts/HARDWARE.md`. Offline re-analysis of the `ibm_fez` record (no IBM access, ≈ 7–10 min):
`uv run python scripts/reanalyse_hardware.py`, then `uv run python run.py --replot` for the figure with the device
row.

## References

- B. Skinner, J. Ruhman, A. Nahum, *Measurement-induced phase transitions in the dynamics of entanglement*, PRX 9, 031009 (2019), arXiv:1808.05953.
- Y. Li, X. Chen, M. P. A. Fisher, *Quantum Zeno effect and the many-body entanglement transition*, PRB 98, 205136 (2018), arXiv:1808.06134.
- Y. Li, X. Chen, M. P. A. Fisher, *Measurement-driven entanglement transition in hybrid quantum circuits*, PRB 100, 134306 (2019), arXiv:1901.08092.
- M. J. Gullans, D. A. Huse, *Dynamical purification phase transition induced by quantum measurements*, PRX 10, 041020 (2020), arXiv:1905.05195.
- A. Zabalo, M. J. Gullans, J. H. Wilson, S. Gopalakrishnan, D. A. Huse, J. H. Pixley, *Critical properties of the measurement-induced transition in random quantum circuits*, PRB 101, 060301(R) (2020), arXiv:1911.00008.
- M. P. A. Fisher, V. Khemani, A. Nahum, S. Vijay, *Random quantum circuits*, Annu. Rev. Condens. Matter Phys. 14, 335 (2023), arXiv:2207.14280.
- A. Nahum, J. Ruhman, S. Vijay, J. Haah, *Quantum entanglement growth under random unitary dynamics*, PRX 7, 031016 (2017), arXiv:1608.06950.
- C. Noel et al., *Measurement-induced quantum phases realized in a trapped-ion quantum computer*, Nat. Phys. 18, 760 (2022), arXiv:2106.05881.
- J. M. Koh, S.-N. Sun, M. Motta, A. J. Minnich, *Measurement-induced entanglement phase transition on a superconducting quantum processor with mid-circuit readout*, Nat. Phys. 19, 1314 (2023), arXiv:2203.04338.
- Google Quantum AI and collaborators, *Measurement-induced entanglement and teleportation on a noisy quantum processor*, Nature 622, 481 (2023), arXiv:2303.04792.
- Y. Li, S. Vijay, M. P. A. Fisher, *Cross entropy benchmark for measurement-induced phase transitions*, PRL 130, 220404 (2023), arXiv:2209.00609.
- K. Rudinger et al., *Characterizing midcircuit measurements on a superconducting qubit using gate set tomography*, PRApplied 17, 014014 (2022), arXiv:2103.03008.
- L. C. G. Govia et al., *A randomized benchmarking suite for mid-circuit measurements*, NJP 25, 123016 (2023), arXiv:2207.04836.
- D. Gottesman, *The Heisenberg representation of quantum computers*, quant-ph/9807006; S. Aaronson, D. Gottesman, *Improved simulation of stabilizer circuits*, PRA 70, 052328 (2004), quant-ph/0406196.
- D. Fattal, T. S. Cubitt, Y. Yamamoto, S. Bravyi, I. L. Chuang, *Entanglement in the stabilizer formalism*, quant-ph/0406168.
- C. Gidney, *Stim: a fast stabilizer circuit simulator*, Quantum 5, 497 (2021), arXiv:2103.02202.
- E. B. Wilson, *Probable inference, the law of succession, and statistical inference*, JASA 22, 209 (1927).
- This repository: experiment 16 (`experiments/16-clifford-qca-procgen`, README §5.8, longest-path search), experiment 41 (`experiments/41-multiround-qec-memory-dynamic`, outlier-relaxation levels), `qcore.hwjob`, `docs/05-hardware-runs.md` §5 row 49.
