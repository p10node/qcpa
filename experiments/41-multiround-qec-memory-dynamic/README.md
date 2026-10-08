# Multi-round repetition-code memory with dynamic circuits: mid-circuit syndromes, ancilla reset and real-time correction, decoded on the exact detector-error model of the circuit that runs

**Abstract.** Experiment 37 ran one round of the repetition code on `ibm_fez`, with final readout only. This
experiment builds the real memory for the same device: R ∈ {1, 2, 4, 8} rounds of mid-circuit syndrome measurement
with ancilla reset, at distances d = 3–13 on a 25-qubit line (d ≤ 25 and R ≤ 16 with `--full`). The line is chosen
from the live calibration with outlier qubits removed. A real-time variant applies a lookup-table correction with
`if_test` after every round. The circuit that runs is a gate-by-gate conversion of the Stim circuit whose
detector-error model PyMatching decodes. The measurement record the hardware returns is checked to be Stim's record
bit for bit (232 Aer runs with injected errors). Decoding uses MWPM with a uniform prior fitted to the detector counts
and with a per-qubit calibration prior, against majority vote of the final data. On fake:fez's calibration of the
chosen qubits, Stim predicts a logical error per round of 5.0 × 10⁻³ at d = 3 and Λ = 6.8 [6.0, 7.9] for |1…1⟩. For
|0…0⟩ it predicts 2.7 × 10⁻⁴ and Λ = 43 [24, 84], because a ground state does not decay. A local rehearsal through
the hardware harness (Aer MPS with the fake backend's thermal-relaxation noise) lands on those predictions within
|z| ≤ 1.5 at d = 3. The usual symmetric Pauli twirl of T1 misses the rehearsal by 2× (|1⟩) and 10× (|0⟩). The
per-round lookup that a real-time controller can afford has no threshold: its ε grows with d (Λ = 0.91), and at
d = 3, R = 4 it is 16× worse than matching. The active circuits therefore measure the cost of feed-forward, not a
better memory. Everything here is Clifford and exactly simulable. On `ibm_fez` (job `db3s0m2mb58s7388a9s0`,
2026-10-08, 34 QPU s, after a first submission was rejected for nested conditionals) |0…0⟩ failed twice in 96 000 shots
(ε < 3.2 × 10⁻⁵ per round beyond d = 3). For |1…1⟩, ε fell from 1.08 × 10⁻² to 6.3 × 10⁻⁵ between d = 3 and 13, so
Λ = 2.38 [2.06, 2.81], against 6.67 [4.81, 10.1] predicted from that day's calibration. Three things explain the gap:
data in |1⟩ flip 1.5–1.9× faster per round than the calibrated T1 gives, gate errors depend on the data state, and
leakage-like stuck ancillas add correlated errors. The mid-circuit reset adds no detectable error. The flat
feed-forward costs a 2–3 µs idle window per round, which makes real-time lookup correction no better than doing
nothing. This is a device characterisation, not an advantage.

## 1. Background & gap

A quantum memory experiment prepares a logical state, measures the code's stabilisers for R rounds with mid-circuit
measurements, and decodes the whole space-time record. Its two numbers are the logical error per round ε_d and the
suppression factor Λ = ε_d / ε_{d+2}. Λ > 1 means more qubits help (below threshold). The repetition code was the first
code run this way on superconducting qubits (Kelly et al., Nature 519, 66 (2015), arXiv:1411.7403). Google ran it to
d = 11 and 50 rounds (Nature 595, 383 (2021), arXiv:2102.06132), then surface codes (Nature 614, 676 (2023),
arXiv:2207.06431; Nature 638, 920 (2025), arXiv:2408.13687, which also runs a d = 29 repetition code and decodes in real
time). On IBM's heavy-hex lattice the native codes need flag qubits (Chamberland et al., PRX 10, 011022 (2020),
arXiv:1907.09528); multi-round heavy-hex subsystem codes were decoded with matching and maximum likelihood by Sundaresan
et al. (Nat. Commun. 14, 2852 (2023), arXiv:2203.07205). Real-time classical feedback on IBM hardware is described by
Carrera Vazquez et al. (Nature 636, 75 (2024), arXiv:2402.17833) and Bäumer et al. (PRX Quantum 5, 030339 (2024),
arXiv:2308.13065). Low-latency real-time decoding with a hardware decoder is shown by Caune et al. (arXiv:2410.05202).
The tools are Stim (Gidney, Quantum 5, 497 (2021), arXiv:2103.02202) and PyMatching 2 (Higgott & Gidney,
arXiv:2303.15933).

**What this repository had.** Experiment 37's hardware job (README §5.11 there; job `db1afrqvog1s73fhskag` on
`ibm_fez`) ran **one** round with final readout only. It gave Λ = 4.0 [3.1, 5.3] at p ≈ 0.028 with 10 µs of idling,
and it found one broken ancilla (physical 69). A single round cannot see what a memory is about. It cannot see whether
the reset ancilla is really |0⟩ in the next round, whether errors pile up between rounds, whether the detector rate
stays flat, or whether matching in time beats majority vote (in 37 they agreed on 23 of 24 circuits).

**The gap this folder closes.** The real multi-round memory, built so that the hardware circuit and the decoder's
model **cannot disagree**: the circuit that runs is a gate-by-gate conversion of the Stim circuit whose
detector-error model (DEM) PyMatching decodes. The DEM gets the device's per-qubit calibration as noise. On top of
that, a **real-time** variant applies the decoder's correction with `if_test` after every round and is compared with
its passive twin. What is new here is not the physics, which Google and IBM have shown at larger scale. It is the
tested pipeline (Stim circuit → dynamic qiskit circuit → `qcore.hwjob` → joint register record → Stim detectors →
PyMatching) with a classical referee for every number, ready for one Open Plan job.

## 2. Problem formulation

**Code and circuit.** Repetition code of distance d (odd) on a line of 2d − 1 qubits: data on even positions
q_0, q_2, …, ancillas on odd ones. One round is CX(data_i → anc_i), then CX(data_{i+1} → anc_i), then measure + reset
every ancilla (MR). Ancilla i records s_i = x_i ⊕ x_{i+1}. After R rounds the data are measured. The logical observable
is the last data bit. The data start in |0…0⟩ (Z-memory) or |1…1⟩ (X on every data qubit after initialisation). This
is Stim's `repetition_code:memory` generator, flattened, with two additions that change no detector: the |1⟩ preparation,
and a TICK before the final measurement so the data idle through the last MR as in every other round.

**Detectors.** Round 0: s_i^(0) (deterministic 0). Round r ≥ 1: s_i^(r) ⊕ s_i^(r−1). Final layer: s_i^(R−1) ⊕ x_i ⊕ x_{i+1}.
That gives (d − 1)(R + 1) detectors. Stim's measurement→detector converter evaluates them on the measured record
(relative to the noiseless reference, so |1…1⟩ needs no special case).

**Decoders.** (i) MWPM (PyMatching) on the DEM of the *same* circuit with noise channels inserted, under two priors:
(a) **uniform**, Stim's generator noise at one p (after-CX depolarising, measurement and reset flips, data
depolarising per round), with p chosen to maximise the likelihood of the observed per-detector firing counts (each
detector's exact firing probability from the DEM); (b) **calibration**, per-qubit readout error, 5/4 × CZ error (from
average gate infidelity to Pauli probability), 3/2 × sx error, and T1/T2 idle channels for the measured
measure + reset window. The idle model is **biased** (state-aware): a data qubit of a |1…1⟩ memory flips with
γ = 1 − e^{−t/T1} per idle window, one of a |0…0⟩ memory does not (§5.3 shows why the usual symmetric Pauli twirl
is the wrong referee). (ii) **Majority vote** of the final data only, ignoring every syndrome: the baseline any
decoder must beat. (iii) **Greedy lookup**: per round, the minimum-weight data correction for that round's raw
syndrome. This is what a real-time controller without temporal matching can do. Its software twin is exact for
Pauli noise.

**Metrics.** LER(d, R) with Wilson 95 % intervals. Logical error per round from 1 − 2 LER(R) = A (1 − 2ε_d)^R,
fitted by binomial maximum likelihood. Primary: A = 1, the pooled form of ε_R = (1 − (1 − 2 LER_R)^{1/R})/2.
Secondary: A free, which separates preparation and readout from the per-round slope. Λ: the global fit
log ε_d = a − (d − d₀) ln Λ / 2 and adjacent pairs, all with profile-likelihood 95 % intervals and a goodness-of-fit
deviance. Diagnostics: per-round detector rates with a weighted-slope flatness test (a slope means the ancilla reset
or leakage degrades from round to round), per-qubit flip maps, and a bad-qubit list. For the active variant: the
direct readout LER against its twin's greedy LER (Newcombe interval), and the feed-forward latency window t_ff that
explains the difference under the T1 model.

## 3. Method

```
Stim repetition_code:memory (d, R) ──flatten──► noiseless stim.Circuit C ──convert.stim_to_qiskit──► dynamic QuantumCircuit
        │                                             (one ClassicalRegister per MR, "final" for the data,
        │                                              measure+reset, barrier per TICK, delay on idling qubits,
        │                                              optional if_test tree after each MR)
        ├─ stimgen.add_noise(C, UniformNoise(p) | CalibrationNoise(target, qubits, state))  ── only inserts noise:
        │       add_noise(C, m).without_noise() == C   (tested)
        └─► DEM ──► PyMatching           device record = item.joint = Stim's measurement record, bit for bit (tested)
```

- **Converter** (`convert.py`). H, X, CX, M, R, MR, TICK. Each M/MR instruction becomes its own register, declared in
  record order. The harness's `item.joint` concatenates registers in declaration order (each register qubit-ordered),
  so the joint string is Stim's record. Resets of fresh qubits are dropped. Every TICK becomes a barrier. Qubits that
  idle in a measurement moment get an explicit `delay` of the target's measure + reset duration (786 dt = 3.14 µs on
  `fake:fez`). The scheduler, the fake backend's relaxation pass and the decoder's calibration model then all see the
  same idle window.
- **Active correction** (`feedforward.py`). After each round's MR, a binary decision tree of nested `if_test` on the
  syndrome bits applies the lookup table's X gates: depth d − 1, 3 blocks for d = 3, 15 for d = 5. A flat variant
  uses one `if_test(register == v)` per syndrome value (`--ff-style flat`). The lookup table equals PyMatching on the
  one-round graph and brute-force minimum weight (tested for d = 3, 5, 7). The software twin `emulate_active` maps
  passive records to the records the active circuit would produce under the same errors, and `undo_active` inverts
  it, so MWPM can also decode the active circuit.
- **Line** (`device.py`). The line is chosen at build time from `coupling_map` and `target`. Outlier qubits (readout
  above max(3 × median, 3 %), T1 below ⅓ median) and outlier couplers (error above max(3 × median, 2 %), or reported
  broken) are removed. The thresholds are relaxed level by level only as far as a path of 2 d_max − 1 qubits needs (heavy-hex
  breaks into pieces fast: on `fake:fez` the strict level leaves a 55-qubit component whose longest path is 32). The
  search is experiment 16's branch-and-bound longest path, then the window with the lowest use-weighted error score.
  All distances are nested, centred sub-paths of that line. Circuits are written on those physical qubits
  (full-width), and the script forces transpiler level 1. Levels 2 and 3 run VF2Layout, which re-places a full-width
  circuit by its own score: on `fake:fez` it moved d = 13 onto qubit 87, which has T1 = 27 µs. `build()` checks the
  layout before submission and `analyse()` checks it again after.
- **Referee** (`hw.predict`, stored as `Item.exact`). For every circuit, 20 000 Stim shots (100 000 in run.py) of the
  calibration model on exactly those qubits, decoded by the same three decoders. A model check with the symmetric
  twirled idle is also stored.
- **Harness** (`scripts/hardware_run_ibm.py` → `qcore.hwjob.run_cli`). One Sampler job: dry run, `--submit`,
  `--no-wait`, read-only `--job`. The line used at submission is read back from the pending record when re-analysing.
  `meta["cost_factor"] = max(1, R/4)`.
- **Local rehearsal** on `fake:fez`: the fake backend's calibration noise model (depolarising + thermal relaxation on
  gates, asymmetric readout error, T1/T2 relaxation on delays). It is pruned to the line's qubits, because Aer
  re-serialises the 156-qubit model for every circuit (≈ 20 s each), and T2 is capped at 2 T1 because some fake
  calibrations violate it and Aer refuses them. It runs with Aer **`matrix_product_state`**. The stabilizer method
  cannot take amplitude damping, which is non-Clifford noise and exactly the physics that separates |0⟩ from |1⟩
  memories. The circuits hold product states plus one CX's worth of entanglement, so MPS is exact here. The
  per-circuit Aer cost is set by the noise model, not the qubit count.
- **Offline re-analysis of a device record** (`scripts/reanalyse_hardware.py`; classical, no key, no network). It works
  from the stored joint counts and referee and writes `…_<JOB>_offline.json`. First, it re-derives the record's
  majority, greedy and uniform-prior failure counts. Second, it fits per-edge error probabilities of the circuit's
  detector graph from detection-event correlations (p_ij), with bootstrap over shots, and compares them with a
  median-calibration model. Third, it samples the device-fitted graph (independent errors at the measured rates) to
  get the LER and Λ those rates imply, plus counterfactuals. Fourth, it counts stuck-ancilla (leakage-like) events
  against that model. Fifth, it estimates the active circuit's extra data flips over its twin. Every method is also
  run on the fake:fez rehearsal, whose truth is known.
- qcore rule 3 exception: qcore's IR has no multi-register dynamic circuits, DETECTOR annotations or DEMs. Stim,
  PyMatching and Aer (`qiskit_aer.primitives.SamplerV2`, stabilizer method, for the converter checks) are imported
  directly, and `qcore.hwjob` (get_backend, transpile_items, pub_joint_counts, run_cli) is used for everything
  device-related.

## 4. Experimental setup

- **Plan (default = the hardware job, 29 circuits).** Passive |0…0⟩: d ∈ {3, 5, 7, 9, 11, 13} × R ∈ {1, 2, 4, 8}.
  Passive |1…1⟩: d ∈ {3, 7, 13}, R = 4. Active (tree feed-forward): d = 3, R = 4, |0…0⟩ and |1…1⟩, with their passive
  twins in the plan. `--full` (54 circuits): |0…0⟩ d ∈ {3, 5, 7, 9, 13, 17, 25} × R ∈ {1, 2, 4, 8, 16}, |1…1⟩
  d ∈ {3, 7, 13, 25} × R ∈ {4, 16}, active d ∈ {3, 5} × both states × R ∈ {4, 8}, plus twins.
- **Device twin.** `fake:fez` (Heron r2, 156 qubits; calibration snapshot of 2025-02-26 shipped with
  qiskit-ibm-runtime 0.50.0). The line and every calibration number are read from it at build time, exactly as the
  hardware script does against a live backend.
- **Shots.** Stim referee: 100 000 per circuit in run.py (`--stim-shots`), 20 000 in the hardware script, 50 000 for
  the full plan. Uniform-p sweep: 100 000 per (p, d, R). Rehearsal and hardware: 4 000 per circuit.
- **Seeds.** `--seed 0`. Stim seeds are derived per circuit by CRC32 of (seed, kind, d, R, state). Aer is seeded per
  call (see the harness note in §5.9).
- **Software.** stim 1.16.0, pymatching 2.4.0, qiskit 2.5.2, qiskit-aer 0.17.2, qiskit-ibm-runtime 0.50.0, Python
  3.13, Apple M-series laptop shared with other jobs.
- **Wall clock.** `run.py --quick` ≈ 20 s. `run.py` 155–191 s: build + Stim referee 14–20 s, converter check 2–4 s,
  full-plan referee 49–58 s, uniform sweep 24–26 s, rehearsal of 29 circuits × 4 000 shots in one Aer batch 69–71 s.
  `pytest` (38 tests) 26–35 s. Hardware-script dry run 10 s (`--full` 35 s); harness rehearsal 117 s. Offline
  re-analysis of the device record 46 s; `run.py --figures-only` ≈ 2 s.

## 5. Results

All numbers are from `results/results.json` (run.py, seed 0) and `results/hardware/*.json` (hardware script on
fake:fez). §5.9 uses the `ibm_fez` record and its offline re-analysis (`scripts/reanalyse_hardware.py`). Intervals: Wilson 95 % for rates; profile likelihood 95 % for ε and Λ. "< x" means zero failures, and x
is the Wilson upper bound.

### 5.1 The device circuit is the decoder's circuit

| check                                                                                                                        | result                                                                                  | where                                          |
|------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------|------------------------------------------------|
| DEM of `add_noise(C, UniformNoise(p, idle 0))` = DEM of Stim's own `repetition_code:memory` generator at p                   | equal (4 (d, R) cases)                                                                  | `test_uniform_noise_reproduces_stim_generator_dem` |
| `add_noise(C, model).without_noise() == C` (uniform, calibration, both states, with the feed-forward window)                 | equal                                                                                   | `test_add_noise_only_inserts_noise`            |
| converter record = Stim record, random X injections (≤ 3 per run), every circuit of the plan, Aer stabilizer via `SamplerV2` + `qcore.hwjob.pub_joint_counts` | 232 / 232 runs bit-identical (29 circuits × 8)                                          | `metrics.converter_check`                      |
| converter on random H/X/CX/M/R/MR circuits                                                                                   | same outcome set, total-variation distance within shot noise (6 circuits)              | `test_converter_matches_stim_on_random_circuits` |
| active `if_test` circuits (tree and flat, d = 3, 5) vs `emulate_active` on Stim's passive record                              | bit-identical on every injected-error pattern                                           | `test_active_circuit_equals_software_twin`     |
| lookup table = PyMatching on the one-round graph = brute-force minimum weight                                                | all 2^(d−1) syndromes, d = 3, 5, 7                                                     | `test_lut_is_min_weight_and_matches_pymatching` |
| rehearsal: active direct readout = greedy on the undone record, every shot; layout respected                                 | true, true                                                                              | `metrics.rehearsal.checks`                     |

### 5.2 The line and what it costs

On fake:fez the strict outlier level drops 15 qubits (readout 3.3–10.6 %; qubit 87 with T1 = 27 µs) and 11 couplers
(seven reported broken at 0.94, four at 2.8–5 %). The 25-qubit line is
71‑70‑69‑78‑89‑90‑91‑98‑111‑110‑109‑118‑129‑128‑127‑126‑125‑124‑123‑136‑143‑144‑145‑146‑147. On it: readout median
0.71 % (P(1|0) 0.29 %, P(0|1) 1.12 %), max 2.3 %; T1 median 120 µs (min 63); T2 86 µs; CZ error median 3.2 × 10⁻³
(max 6.4 × 10⁻³); measure 1.56 µs + reset 1.584 µs, giving an idle delay of 786 dt = 3.14 µs per round. The
`--full` 49-qubit line needs the second outlier level (9 qubits, 10 couplers dropped; longest clean path 53). Every
circuit of both plans embeds without SWAPs (`results/hardware/exp41-multiround-qec_dry_run.json`): 4–192 CZ (768 at
d = 25, R = 16), two-qubit depth 2R, 12 `if_else` blocks per active d = 3 circuit at R = 4. **Estimate: 49 QPU s
(default), 140 QPU s (`--full`)**, with cost factor max(1, R/4).

### 5.3 Predicted memory on fake:fez's line (Stim, calibration prior, 100 000 shots per circuit)

MWPM logical error rate (calibration prior), |0…0⟩:

| d  | R = 1     | R = 2     | R = 4     | R = 8     | majority, R = 8 | greedy lookup, R = 8 |
|----|-----------|-----------|-----------|-----------|-----------------|----------------------|
| 3  | 6.8e-04   | 8.5e-04   | 7.9e-04   | 1.7e-03   | 4.0e-03         | 2.4e-02              |
| 5  | 2.0e-05   | 3.0e-05   | 3.0e-05   | 2.0e-05   | 6.5e-04         | 2.4e-02              |
| 7  | < 3.8e-05 | 1.0e-05   | < 3.8e-05 | < 3.8e-05 | 9.0e-05         | 2.6e-02              |
| 9  | < 3.8e-05 | < 3.8e-05 | < 3.8e-05 | < 3.8e-05 | 2.0e-05         | 2.9e-02              |
| 11 | < 3.8e-05 | < 3.8e-05 | < 3.8e-05 | < 3.8e-05 | 1.0e-05         | 3.2e-02              |
| 13 | < 3.8e-05 | < 3.8e-05 | < 3.8e-05 | < 3.8e-05 | < 3.8e-05       | 3.9e-02              |

|1…1⟩, R = 4: MWPM 2.0e-02 / 4.1e-04 / 1.0e-05 at d = 3 / 7 / 13. Majority gives 4.5e-02 / 5.4e-03 / 2.0e-04 and the
greedy lookup 2.7e-02 / 1.8e-02 / 2.6e-02. Every row with its detector rates is in `results/predicted_ler.csv`.

| series (calibration prior)  | ε_d per round (A = 1)                                                                                | Λ (global fit, 95 %)                  | Λ, A free          |
|-----------------------------|------------------------------------------------------------------------------------------------------|---------------------------------------|--------------------|
| \|0…0⟩, MWPM                | d = 3: 2.7e-04 [2.4, 2.9]e-04; d = 5: 6.7e-06 [3.4e-06, 1.2e-05]; d ≥ 7: < 1.3e-06 (0 / 400 000)      | 43 [24, 84]                           | 18.7 [10.8, 37.2]  |
| \|0…0⟩, majority            | 5.2e-04, 5.3e-05, 8.7e-06, 1.3e-06, 6.6e-07, < 1.3e-06                                               | 8.5 [7.3, 10.2]                       | 8.5 [7.3, 10.2]    |
| \|0…0⟩, greedy lookup       | 3.2e-03 → 4.9e-03 (d = 3 → 13, rising)                                                               | 0.91 [0.91, 0.92], log-linear rejected | 0.90               |
| \|1…1⟩, MWPM (R = 4 only)   | 5.0e-03, 1.0e-04, 2.5e-06 (d = 3, 7, 13)                                                             | 6.8 [6.0, 7.9]                        | –                  |
| \|1…1⟩, majority            | 1.16e-02, 1.36e-03, 5.0e-05                                                                          | 2.94 [2.83, 3.06]                     | –                  |
| \|1…1⟩, greedy lookup       | 7.0e-03, 4.6e-03, 6.6e-03                                                                            | 1.00 [1.00, 1.01], rejected           | –                  |

- **The memory is below threshold by a wide margin, and |0⟩ and |1⟩ are different memories.** Per round, a data
  qubit idles 3.14 µs while the ancillas are measured and reset. In |1…1⟩ that is a 2.6 % T1 flip per round. In
  |0…0⟩ it is nothing, and only gate and readout errors remain (uniform-p equivalent 0.0023 vs 0.0077, §5.6). The
  |0…0⟩ Λ rests on d = 3 and 5 only: 10 failures at d = 5 and none above.
- **Matching beats majority vote** in every multi-round circuit, from 1.4× (d = 3, R = 2) to 30× (d = 5, R = 8).
  In experiment 37's single round the two agreed on 23 of 24 circuits. The gain is the whole reason to measure syndromes in time.
- **Model check: the state-aware calibration model is necessary.** With the usual symmetric twirl of T1
  (p_x = p_y = γ/4 for every idle qubit) Stim predicts 1.8e-02 instead of 1.7e-03 at |0…0⟩, d = 3, R = 8, and
  9.8e-03 instead of 2.0e-02 at |1…1⟩, d = 3, R = 4. The rehearsal (true amplitude damping) gives 7.5e-04–2.0e-03
  and 1.7–1.9e-02, so the twirl is off by 10× and 2× (`exact.twirled_idle_mwpm` on every item).

![ε_d vs d: calibration-model predictions and rehearsal; the ibm_fez device against that day's referee (§5.9); uniform-p sweep](results/eps_vs_d.png)

### 5.4 Where Λ comes from: uniform circuit noise (Stim's generator noise + idle depolarising, 100 000 shots)

| p     | ε_3 (MWPM) | Λ (95 %)                                        | fails at R = 8 (MWPM / majority / greedy), d = 3 → 13                                        |
|-------|------------|-------------------------------------------------|----------------------------------------------------------------------------------------------|
| 0.002 | 8.3e-05    | 44 [17, 173]                                    | 61 / 193 / 995 → 0 / 0 / 1 949                                                               |
| 0.005 | 6.2e-04    | 16.4 [13.2, 21.3]                               | 494 / 1 119 / 2 767 → 0 / 2 / 7 292                                                          |
| 0.01  | 2.4e-03    | 7.8 [7.3, 8.5]                                  | 1 763 / 3 664 / 6 309 → 0 / 66 / 18 457                                                      |
| 0.02  | 8.9e-03    | 3.75 [3.69, 3.84] (log-linear rejected: Λ falls with d) | 6 342 / 10 797 / 14 919 → 18 / 1 539 / 35 072                                                |

Λ · p ≈ 0.075–0.088 at every p: Λ ≈ p_th / p with p_th ≈ 8 % for this noise model. The calibrated line sits at an
effective p of 0.002–0.008, where Λ is 7–40. The greedy column is the result to remember: at every p, a per-round
decoder gets **worse** with distance.

### 5.5 Real-time correction: what the active circuit should give

The active circuit's direct readout equals the greedy lookup emulated on its passive twin; this is exact for Pauli
noise (§5.1). Stim predictions at d = 3, R = 4:

| state  | active, direct readout | twin MWPM | twin majority | the cost of acting in real time with a one-round decoder |
|--------|------------------------|-----------|---------------|-----------------------------------------------------------|
| \|0…0⟩ | 1.25e-02               | 7.9e-04   | 1.9e-03       | 16× MWPM, 6× doing nothing                                |
| \|1…1⟩ | 2.68e-02               | 2.0e-02   | 4.5e-02       | 1.3× MWPM, still better than majority                     |

Feed-forward latency is modelled as an extra idle window t_ff on the data after every round. Under the T1 model the
|1…1⟩ active LER grows 2.71e-02 → 2.78, 2.98, 3.38, 3.98, 5.80e-02, 1.03e-01, 2.08e-01 for t_ff = 0 → 0.25, 0.5, 1,
2, 4, 8, 16 µs. The |0…0⟩ curve is flat, so latency there is invisible to a Z-memory. With `--full`, d = 5 (15
`if_else` blocks per round, depth 4) predicts 2.1e-02 (active) vs 1.2e-04 (MWPM) for |0…0⟩, and 4.0e-02 vs 3.1e-03
for |1…1⟩.

### 5.6 Rehearsal on fake:fez through the harness

Two rehearsals were run on the same 29 circuits with different Aer seeds: run.py's single batch (`metrics.rehearsal`)
and the hardware script's per-circuit job (`results/hardware/exp41-multiround-qec_fake_fez_local.json`, 117 s). Both
are 4 000 shots per circuit.

| quantity                                               | Stim referee                       | run.py rehearsal                                    | harness rehearsal                                  |
|--------------------------------------------------------|------------------------------------|-----------------------------------------------------|----------------------------------------------------|
| \|0…0⟩ d = 3 MWPM, R = 1 / 2 / 4 / 8                   | 6.8e-04 / 8.5e-04 / 7.9e-04 / 1.7e-03 | 1.0e-03 / 5.0e-04 / 7.5e-04 / 7.5e-04 (z ≤ 1.5)   | 1.0e-03 / 7.5e-04 / 7.5e-04 / 2.0e-03              |
| \|0…0⟩ d ≥ 5 MWPM failures                             | 10 / 400 000 at d = 5               | 2 / 16 000 at d = 5 (both R = 2), 0 above           | 0 at every d ≥ 5                                   |
| \|0…0⟩ Λ (MWPM, calibration prior)                     | 43 [24, 84]                        | 8.0 [3.0, 45]                                       | ≥ 9.9 (only d = 3 failed)                          |
| \|1…1⟩ MWPM d = 3 / 7 / 13                             | 2.0e-02 / 4.1e-04 / 1.0e-05         | 1.9e-02 / 2.5e-04 / < 9.6e-04                       | 1.7e-02 / 5.0e-04 / < 9.6e-04                      |
| \|1…1⟩ Λ: MWPM / majority                              | 6.8 / 2.94                         | 8.8 [4.2, 37] / 2.65 [2.26, 3.17]                   | 5.95 [3.4, 14.5] / 2.97 [2.49, 3.67]               |
| uniform p (joint fit), \|0…0⟩ / \|1…1⟩                 | –                                  | 0.00227 / 0.00767                                   | 0.00229 / 0.00770                                  |
| detector rate, \|0…0⟩ d = 3, R = 8: round 0 / interior / final | 0.022 / 0.018 / 0.021       | 0.008 / 0.013–0.018 / 0.021                         | 0.008 / 0.012–0.016 / 0.021                        |
| flatness of the interior rounds (all 17 circuits with R ≥ 4) | flat by construction         | flat, \|z\| ≤ 2.1                                   | flat, \|z\| ≤ 2.6 (threshold 3)                    |
| active \|0…0⟩: direct vs twin greedy                   | 1.25e-02 vs 1.19e-02               | 7.3e-03 vs 8.3e-03, Δ −1.0e-03 [−5.0, +2.9]e-03     | 8.3e-03 vs 9.5e-03, Δ −1.3e-03 [−5.5, +2.9]e-03    |
| active \|1…1⟩: direct vs twin greedy                   | 2.68e-02 vs 2.72e-02               | 2.6e-02 vs 2.5e-02, Δ +1.3e-03 [−5.7, +8.2]e-03     | 3.35e-02 vs 2.70e-02, Δ +6.5e-03 [−1.0, +14]e-03   |
| fitted latency window t_ff (\|1…1⟩)                    | 0 (no latency in Aer)              | 0.32 µs [0, 1.25]                                   | 0.60 µs [0, 1.96]                                  |
| bad qubits (rate > 2× role median and > median + 1 %)  | –                                  | 69 (data, 3.1 % vs 1.4 %), 78 (ancilla, 4.6 % vs 1.2 %) | same                                            |

- The referee and the rehearsal agree where both have failures (|z| ≤ 1.5 for MWPM at d = 3, |0⟩ and |1⟩). One
  outlier: 2 failures at d = 5, R = 2 in the run.py batch, against Stim's 3 × 10⁻⁵ (0.12 expected, z = 5.4). Those
  are two shots at the 10⁻⁴ level, where the two noise models differ: Aer splits each gate error into depolarising
  plus relaxation, and its readout error is a confusion matrix, not a bit flip.
- **The first-round detector rate separates initialisation and reset errors from measurement errors.** Stim's
  calibration model charges P(1|0) for initialisation, measurement and reset. The fake twin initialises and resets
  perfectly and only misreads, so its round-0 rate is 2.7× lower and its interior rate 1.2× lower. On the device this
  ratio is a direct reading of the reset error (§5.9: 0.78–0.88, and the edge-level estimate finds no reset error above
  the circuit-start preparation).
- The latency fit returns t_ff consistent with 0 (Aer has no latency). Its 95 % upper end, 1.3–2.0 µs, is the
  method's resolution at d = 3, R = 4, 4 000 shots: a feed-forward latency below ≈ 2 µs per round cannot be told from 0.
- Qubits 69 and 78 have P(1|0) = 1.6 % and 2.1 % (line median 0.29 %). They sit at line positions 2–3, which only
  d = 11 and 13 use, because the window score puts the weaker qubits where the fewest circuits run. The flip map
  finds them without being told. On real `ibm_fez`, experiment 37 found qubit 69 broken.

![per-round detector rates: rehearsal (left) and ibm_fez device with that day's referee (right, §5.9)](results/detector_rate_by_round.png)
![active vs passive twin: rehearsal (top) and ibm_fez device (bottom, §5.9)](results/active_vs_passive.png)

### 5.7 Against experiment 37's single round

Experiment 37 (`ibm_fez`, one round, final readout only) had no failure at any d for |0…0⟩, 4 failures in 4 000
shots (1.0 × 10⁻³) at d = 3 and none above for |1…1⟩ at τ = 0 (p_fit 0.005), and Λ = 4.0 [3.1, 5.3] only once 10 µs of idling was added
(p_fit 0.028). The multi-round circuits build in 3.14 µs of idle per round, so a one-round Λ is now a per-round Λ.
The predicted |1…1⟩ value is 6.8 at an effective p of 0.0077. A device Λ for |1…1⟩ well below the predicted 6.8 at
p ≈ 0.008 would point to errors that build up over rounds (reset, leakage) and that one round could not see. §5.9
measured Λ = 2.38 [2.06, 2.81], at a fitted p of 0.015.

### 5.8 The `--full` plan (Stim, 50 000 shots, 49-qubit line)

|0…0⟩ MWPM: ε_d = 2.2e-04, 2.8e-05, 2.6e-06 at d = 3, 5, 7, with no failure from d = 9 to 25; Λ = 8.7 [6.8, 11.4].
|1…1⟩ MWPM: 4.2e-03, 9.0e-04, 1.7e-04, 2.0e-06 at d = 3, 5, 7, 13; Λ = 4.85 [4.60, 5.12]. Majority: Λ = 2.69 (|0⟩)
and 1.25 (|1⟩). Greedy: Λ = 0.82–0.84, and at d = 25, R = 16 its LER is 0.41 (|0⟩) and 0.43 (|1⟩), close to a coin.
This line's |0⟩ Λ is lower than the 25-qubit line's 43 because its median P(1|0) is higher (0.49 % vs 0.29 %).

### 5.9 Hardware run (`ibm_fez`, job `db3s0m2mb58s7388a9s0`, 2026-10-08, 34 QPU s; first submission `db3l1esvf2bc73ctclvg` rejected, see below)

**First submission (2026-10-08, job `db3l1esvf2bc73ctclvg` on `ibm_fez`): status ERROR, 0 QPU s billed.** Error 1524,
"Some Dynamic Circuit features are not supported". The cause is the default feed-forward encoding of the two active
circuits: the decision *tree* nests `if_test` blocks, and IBM's "Execute dynamic circuits" guide states "Nested
conditionals are not allowed" (only `if`, no `for`/`while`/`switch`, no reset or measurement inside a conditional,
operands ≤ 32 bits). The fake backend accepts nested blocks, so the rehearsal could not catch it. The whole job was
rejected, including the 27 passive circuits that use nothing but mid-circuit measurement and reset. The default is now
`--ff-style flat` (one `if_test((register, value))` per non-zero syndrome value, 3 blocks at d = 3), and the pending
record of the rejected job is kept under `results/hardware/failed/`.

**The run.** The same 29-circuit plan was resubmitted with `--ff-style flat`: 4 000 shots per circuit, transpiler level
1, no dynamical decoupling, no twirling. Submitted at 16:09 UTC and fetched read-only (`--job`) at 16:15 UTC. It billed
34 QPU s (49 estimated), and the instance's 28-day usage went from 471 s to 505 s of 600 s (95 s left). The line was
chosen at submission from that day's calibration (outlier level 0: 23 qubits and 11 couplers dropped). At fetch it was
read back from the pending record (`relayout_vs_submission` is empty):
91‑98‑111‑110‑109‑118‑129‑128‑127‑137‑147‑146‑145‑144‑143‑136‑123‑124‑125‑117‑105‑106‑107‑97‑87, data on even
positions, d = 3 on 147–143. It avoids experiment 37's broken ancilla 69. Calibration on the line (snapshot of
2026-10-08 15:30 UTC, the same at submission and at fetch):

- readout median 0.85 % (P(1|0) 0.51 %, P(0|1) 1.29 %), max 3.1 %;
- T1 median 127 µs (min 53 µs), T2 median 94 µs;
- CZ error median 2.4 × 10⁻³ (max 9.1 × 10⁻³);
- measure 1.66 µs + reset 1.684 µs, so the data idle 836 dt = **3.344 µs per round** (3.14 µs on fake:fez).

The Stim referee in `items[*].exact` (20 000 shots per circuit, per-qubit calibration noise on exactly these qubits) is
identical in the pending and the final record, so it is the prediction for the submitted line. All checks pass: line
respected, record lengths equal to Stim's measurement count, and active direct readout = greedy lookup on the undone
record on every shot. The offline re-analysis (`scripts/reanalyse_hardware.py`, 46 s on the laptop, no network)
re-derives the majority, greedy and uniform-prior MWPM failure counts of all 29 circuits from the stored joint counts
and matches the record (`redecode_check`). The calibration-prior MWPM is not recomputed offline, because the record
keeps the line's calibration medians, not per-qubit values; its numbers are the record's.

Sources:

- `results/hardware/exp41-multiround-qec_ibm_fez_db3s0m2mb58s7388a9s0.json` (`metrics.*`, `items[*].exact`);
- `…_db3s0m2mb58s7388a9s0_offline.json` (section names in back-quotes below).

Intervals: Wilson 95 % for rates, profile likelihood for ε and Λ, and bootstrap over shots (200 replicates) for the
edge probabilities.

**|1…1⟩, R = 4: LER (failures of 4 000) against the referee of that day**

| d  | MWPM, calibration prior        | MWPM, uniform prior (fitted p)             | majority                         | greedy lookup                    | referee MWPM / majority / greedy | device / referee, MWPM |
|----|--------------------------------|--------------------------------------------|----------------------------------|----------------------------------|----------------------------------|------------------------|
| 3  | 4.20e-2 [3.6e-2, 4.9e-2] (168) | 5.20e-2 [4.6e-2, 5.9e-2] (208), p = 0.0123 | 8.40e-2 [7.6e-2, 9.3e-2] (336)   | 5.00e-2 [4.4e-2, 5.7e-2] (200)   | 1.52e-2 / 3.03e-2 / 1.92e-2      | 2.8× (z = 13.8)        |
| 7  | 8.50e-3 [6.1e-3, 1.2e-2] (34)  | 7.00e-3 [4.8e-3, 1.0e-2] (28), p = 0.0163  | 3.77e-2 [3.2e-2, 4.4e-2] (151)   | 5.35e-2 [4.7e-2, 6.1e-2] (214)   | 3.50e-4 / 5.50e-3 / 2.55e-2      | 24× (z = 27.6)         |
| 13 | 2.50e-4 [4.4e-5, 1.4e-3] (1)   | 2.50e-4 [4.4e-5, 1.4e-3] (1), p = 0.0152   | 4.75e-3 [3.0e-3, 7.4e-3] (19)    | 1.05e-1 [9.6e-2, 1.2e-1] (421)   | < 1.9e-4 (0 / 20 000) / 4.0e-4 / 4.78e-2 | z = 2.8 against ½ failure |

**|0…0⟩: failures of 4 000 at R = 1 / 2 / 4 / 8, greedy lookup LER, and the referee**

| d  | MWPM, calibration | MWPM, uniform | majority      | greedy lookup, R = 1 / 2 / 4 / 8          | greedy, R = 8 [95 %]          | referee MWPM, R = 1 / 2 / 4 / 8     | referee greedy, R = 8 |
|----|-------------------|---------------|---------------|-------------------------------------------|-------------------------------|-------------------------------------|-----------------------|
| 3  | 0 / 0 / 0 / 2     | 0 / 0 / 1 / 1 | 0 / 0 / 0 / 1 | 2.5e-4 / 2.5e-4 / 5.0e-4 / 1.8e-3         | 1.75e-3 [8.5e-4, 3.6e-3]      | 5.5e-4 / 4.0e-4 / 6.0e-4 / 9.0e-4   | 1.40e-2               |
| 5  | 0 / 0 / 0 / 0     | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 2.5e-4 / 7.5e-4 / 1.8e-3 / 5.7e-3         | 5.75e-3 [3.8e-3, 8.6e-3]      | 0 / 5.0e-5 / 1.0e-4 / 0             | 1.55e-2               |
| 7  | 0 / 0 / 0 / 0     | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.0e-4 / 2.0e-3 / 5.3e-3 / 1.1e-2         | 1.12e-2 [8.4e-3, 1.5e-2]      | 0 / 0 / 0 / 0                       | 2.77e-2               |
| 9  | 0 / 0 / 0 / 0     | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.0e-4 / 4.0e-3 / 1.1e-2 / 2.5e-2         | 2.53e-2 [2.1e-2, 3.1e-2]      | 0 / 0 / 0 / 0                       | 4.19e-2               |
| 11 | 0 / 0 / 0 / 0     | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1.5e-3 / 9.0e-3 / 1.9e-2 / 3.8e-2         | 3.77e-2 [3.2e-2, 4.4e-2]      | 0 / 0 / 0 / 0                       | 5.13e-2               |
| 13 | 0 / 0 / 0 / 0     | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.0e-4 / 1.3e-2 / 2.5e-2 / 5.1e-2         | 5.10e-2 [4.5e-2, 5.8e-2]      | 0 / 0 / 0 / 0                       | 6.81e-2               |

Zero failures in 4 000 shots means LER < 9.6e-4 (Wilson 95 %). Every device rate's interval is in
`metrics.circuits[*]`. Referee zeros are 0 of 20 000 (< 1.9e-4), and the referee's Wilson intervals are in
`items[*].exact`.

**Logical error per round and Λ** (A = 1; the |1…1⟩ points are R = 4 only, and the record's A-free fits need ≥ 2
round counts and more failures than |0…0⟩ has)

| series                  | device ε_d per round [95 %]                                                                                   | device Λ                               | referee Λ, 2026-10-08 calibration on this line | fake:fez prediction (§5.3) |
|-------------------------|---------------------------------------------------------------------------------------------------------------|----------------------------------------|------------------------------------------------|----------------------------|
| \|1…1⟩, MWPM calibration | 1.08e-2 [9.3e-3, 1.2e-2]; 2.15e-3 [1.5e-3, 2.9e-3]; 6.3e-5 [3.6e-6, 2.7e-4] (d = 3, 7, 13)                    | **2.38 [2.06, 2.81]** (pairs 3→7: 2.26 [1.89, 2.72], 7→13: 3.24 [1.96, 8.42]) | **6.67 [4.81, 10.1]** (ε 3.85e-3, 8.7e-5, < 2.4e-5) | 6.8 [6.0, 7.9]             |
| \|1…1⟩, MWPM uniform     | 1.36e-2 [1.2e-2, 1.5e-2]; 1.77e-3 [1.2e-3, 2.5e-3]; 6.3e-5 [3.6e-6, 2.7e-4]                                    | 2.81 [2.40, 3.37]                      | –                                              | –                          |
| \|1…1⟩, majority         | 2.24e-2 [2.0e-2, 2.5e-2]; 9.68e-3 [8.3e-3, 1.1e-2]; 1.19e-3 [7.4e-4, 1.8e-3]                                   | 1.68 [1.58, 1.78], log-linear rejected (p = 0.007) | 2.38 [2.21, 2.59]                     | 2.94 [2.83, 3.06]          |
| \|1…1⟩, greedy lookup    | 1.30e-2 [1.1e-2, 1.5e-2]; 1.39e-2 [1.2e-2, 1.6e-2]; 2.89e-2 [2.6e-2, 3.1e-2]                                   | 0.837 [0.812, 0.863]                   | 0.824 [0.806, 0.837]                           | 1.00 [1.00, 1.01]          |
| \|0…0⟩, MWPM calibration | d = 3: 3.3e-5 [5.6e-6, 1.0e-4]; d ≥ 5: < 3.2e-5 (0 failures in 16 000 shots each)                              | ≥ 1.56 (unbounded above)               | 18.4 [7.41, 71.9] (ε 1.64e-4, 1.0e-5, then 0)  | 43 [24, 84]                |
| \|0…0⟩, majority         | d = 3: 1.7e-5 [9.6e-7, 7.3e-5]; d ≥ 5: < 3.2e-5                                                                | ≥ 0.95 (inconclusive)                  | 6.18 [4.43, 9.17]                              | 8.5 [7.3, 10.2]            |
| \|0…0⟩, greedy lookup    | 1.83e-4 [9.6e-5, 3.1e-4]; 5.66e-4 [4.0e-4, 7.8e-4]; 1.28e-3 [1.0e-3, 1.6e-3]; 2.74e-3 [2.3e-3, 3.2e-3]; 4.56e-3 [4.1e-3, 5.1e-3]; 6.10e-3 [5.5e-3, 6.7e-3] (d = 3 … 13) | 0.569 [0.539, 0.595]                   | 0.736 [0.730, 0.747]                           | 0.91 [0.91, 0.92]          |

Fields: device rows from `metrics.series` (greedy from `device_greedy_series`), referee from
`prediction_submitted_line.series`.

- **The prediction did not move.** The day's calibration on the submitted line predicts Λ = 6.67 [4.81, 10.1] for
  |1…1⟩ (MWPM, calibration prior), and fake:fez's predicted 6.8 [6.0, 7.9]. Line choice and calibration drift explain
  nothing. The device gives 2.38 [2.06, 2.81]: ε is 2.8× the referee at d = 3 and 24× at d = 7.
- **|0…0⟩ is better than its referee, |1…1⟩ worse.** |0…0⟩ failed 2 times in 96 000 shots (MWPM, both at d = 3,
  R = 8). The referee's rates add up to 9.8 expected failures at d = 3 alone. Every |0…0⟩ circuit sits at or below
  the referee: MWPM z = −1.5 to −0.3, greedy z = −0.9 to −6.6, and at d = 3, R = 8 the interior detector rate is
  0.015–0.018 against 0.026. The calibration charges a memory whose qubits stay in |0⟩ for CZ and reset errors it
  does not suffer (next paragraph).
  Device Λ for |0…0⟩ is only bounded, ≥ 1.56, because nothing fails beyond d = 3.
- **Decoders.** Matching beats majority vote 2.0× (d = 3), 4.4× (d = 7) and 19× (d = 13) for |1…1⟩. The calibration
  prior is better than the uniform prior at d = 3 (168 vs 208 failures) and comparable above (34 vs 28 at d = 7,
  1 vs 1 at d = 13). The uniform prior's
  larger Λ (2.81) comes from its worse d = 3 point, not from better large-d decoding. A prior fitted to the device's
  own detector correlations (in sample) gives 177 / 34 / 3 failures: no better (`fitted_model.ler.fitted[*].device_mwpm_fitted_prior`).
  The per-round greedy lookup has no threshold on the device either: Λ = 0.57 (|0⟩) and 0.84 (|1⟩).
- **Flatness.** No detector rate grows with the round index: the weighted slope test is flat on all 17 circuits with
  R ≥ 4, |z| ≤ 2.65 (`metrics.circuits[*].flatness`). The |0…0⟩ round-0 rate is 0.78–0.88 of the interior rate
  (d = 3 and 13, R = 8). The referee has 1.17 and 1.12 there, because it charges the circuit-start preparation; the
  rehearsal had 0.57.

**Why Λ is 2.4 and not 6.8.** The p_ij method (Google Quantum AI, Nature 595, 383 (2021), supplement) fits a
probability to every edge of the circuit's detector graph from the correlations of detection events. It is checked on
the fake:fez rehearsal, whose truth is known. There it returns the amplitude-damping flip per window as 2.63 / 2.39 /
2.15 % against 2.53 / 2.41 / 2.20 % from the fake backend's own T1, and the idle window as 3.0–3.3 µs against the
scheduled 3.144 µs (`rehearsal_control`). The device's per-round error budget, in % per data qubit or ancilla per
round (`edges[*].edges.by_kind`; "model" is the median-calibration model on the same graph, `median_cal_model`):

| edge (what flips)                                         | \|0⟩ d = 3, R = 8  | \|0⟩ d = 13, R = 8 | \|1⟩ d = 3         | \|1⟩ d = 7         | \|1⟩ d = 13        | model \|0⟩ / \|1⟩ |
|-----------------------------------------------------------|-------------------|-------------------|-------------------|-------------------|-------------------|-------------------|
| data, preparation (t = 0)                                 | 0.26 [0.18, 0.34] | 0.51 [0.44, 0.57] | 1.19 [0.99, 1.41] | 0.82 [0.69, 0.97] | 0.95 [0.87, 1.04] | 0.59 / 0.59       |
| data, per inter-round window (measure + reset, 3.344 µs)  | 0.05 [0.03, 0.08] | 0.15 [0.14, 0.18] | **3.93 [3.64, 4.20]** | **4.21 [3.96, 4.50]** | **4.10 [3.97, 4.23]** | 0.16 / 2.75 |
| data, between the two CX layers (mid-round)               | 0.00 [0.00, 0.03] | 0.14 [0.12, 0.17] | 0.37 [0.20, 0.55] | **1.12 [0.98, 1.27]** | **0.89 [0.80, 1.00]** | 0.16 / 0.16 |
| data, last window + readout                               | 0.31 [0.23, 0.42] | 0.55 [0.48, 0.62] | 7.18 [6.67, 7.70] | 6.24 [5.90, 6.64] | 5.24 [4.99, 5.49] | 0.59 / 3.90       |
| ancilla, measurement + circuit-start preparation (0 → 1)  | 0.72 [0.57, 0.93] | 1.55 [1.42, 1.65] | 0.76 [0.54, 1.01] | 1.57 [1.39, 1.74] | 1.64 [1.52, 1.78] | 1.18 / 1.18       |
| ancilla, measurement + mid-circuit reset (t → t + 1)      | 0.82 [0.75, 0.90] | 1.48 [1.43, 1.53] | 0.95 [0.73, 1.17] | 1.73 [1.54, 1.90] | 1.72 [1.60, 1.83] | 1.18 / 1.18       |
| mid-circuit reset − circuit-start preparation             | +0.10 [−0.10, +0.26] | −0.07 [−0.19, +0.08] | +0.18 [−0.12, +0.49] | +0.16 [−0.08, +0.39] | +0.07 [−0.10, +0.24] | –        |

State-dependent data flip per window, |1…1⟩ − |0…0⟩ on the same qubits (`state_dependent_data_flip`):

| d  | from the window edges (p_ij) | from interior detector rates (all mechanisms) | referee: per-qubit calibrated T1 (same formula) | idle time at the referee's T1 giving the measured flip |
|----|------------------------------|-----------------------------------------------|-------------------------------------------------|---------------------------------------------------------|
| 3  | 3.88 % [3.59, 4.14]          | 3.80 % [3.58, 4.05]                           | 2.05 %                                          | 6.4 µs [5.9, 6.8] (scheduled 3.344 µs)                  |
| 7  | 4.14 % [3.88, 4.41]          | 5.55 % [5.37, 5.73]                           | 2.33 %                                          | 6.0 µs [5.6, 6.4]                                       |
| 13 | 3.97 % [3.85, 4.10]          | 5.04 % [4.91, 5.20]                           | 2.69 %                                          | 5.0 µs [4.8, 5.1]                                       |

Λ under independent errors (`mechanism_ladder_one`, `fitted_model.lambda_one`, `leakage_vs_model`). Each model row
uses the same detector graph, is sampled with 400 000 Stim shots per d and is decoded with its own MWPM. The rows build
up from the median-calibration edge probabilities to the device-fitted ones, class by class.

| \|1…1⟩, R = 4                                                       | ε_3     | ε_7     | ε_13    | Λ                                   |
|---------------------------------------------------------------------|---------|---------|---------|-------------------------------------|
| referee (per-qubit calibration, 20 000 shots)                       | 3.85e-3 | 8.7e-5  | < 2.4e-5 | 6.67 [4.81, 10.1]                  |
| median-calibration model                                            | 4.9e-3  | 1.6e-4  | 1.3e-6  | 5.60 [5.23, 5.91]                   |
| + device data flips per window                                      | 7.8e-3  | 3.4e-4  | 1.9e-6  | 4.78 [4.60, 4.96]                   |
| + device preparation and final-layer edges                          | 1.0e-2  | 4.6e-4  | 1.3e-6  | 4.81 [4.67, 4.96]                   |
| + device mid-round errors                                           | 1.1e-2  | 6.3e-4  | 8.1e-6  | 4.14 [4.01, 4.23]                   |
| + device ancilla errors = every edge at the device value            | 1.0e-2  | 6.8e-4  | 1.1e-5  | 3.87 [3.78, 3.98]; second seed 3.78, bootstrap over shots [3.34, 5.38] |
| device data, MWPM uniform prior, shots with a stuck ancilla removed | 1.36e-2 | 1.23e-3 | < 1.3e-4 | 3.42 [2.79, 4.36]                  |
| device data, MWPM uniform prior, all shots                          | 1.36e-2 | 1.77e-3 | 6.3e-5  | 2.81 [2.40, 3.37]                   |
| device data, MWPM calibration prior, all shots                      | 1.08e-2 | 2.15e-3 | 6.3e-5  | 2.38 [2.06, 2.81]                   |

Reverting one class to the calibration value, with every other class kept at the device value, gives Λ = 4.11 for the
window flips, 4.43 for the mid-round errors, 3.98 for the ancillas and 3.78 for preparation and readout.

1. **The data decay faster than the calibration says.** A data qubit holding |1⟩ flips 3.9–4.2 % per inter-round
   window. The referee's per-qubit T1 gives 2.0–2.7 % over the scheduled 3.344 µs, and the median T1 gives 2.6 %. The
   measured flip is what 5.0–6.4 µs of idling at the calibrated T1 would give. Per data qubit it ranges from 2.3 % to
   6.4 % (`by_qubit`). 145, 109 and 91 sit near the median-T1 value; 127 (6.4 %), 123, 143, 105 and 111 (5.1–5.6 %)
   are at twice it. The line's lowest calibrated T1, 53 µs, would give 6.1 %. The record keeps only the line's median
   and minimum, so it cannot tell a window longer than the target's measure + reset durations from a T1 that was lower
   during the job. In the |0⟩ memory the same window costs 0.05–0.15 %.
2. **Gate errors depend on the state.** With the data in |1⟩ the error between the two CX layers is 0.37–1.12 % per
   data qubit and round. The depolarising model of the calibrated CZ gives 0.16 %, and with the data in |0⟩ the device
   shows 0.00–0.14 %. In the Z-memory the CZ acts on the ancilla's superposition only when the data qubit is in |1⟩.
   So the calibration's averaged CZ error overcharges |0…0⟩ (it is better than its referee) and undercharges |1…1⟩.
   Ancilla errors are also higher in |1…1⟩ (anc-mr 1.73 vs 1.28 % at d = 7, where the ancilla passes through |1⟩ inside
   the round) than in its |0…0⟩ twin.
3. **Together, at the measured rates, independent errors give Λ ≈ 3.8, not 2.4.** The model built from every device
   edge reproduces d = 3 (ε 1.0e-2 vs 1.08e-2). At d = 7 the device's LER is 3.0× the model's: 8.5e-3 [6.1e-3, 1.2e-2]
   against 2.86e-3. The window flips (5.6 → 4.8) and the mid-round errors (→ 4.1) cost the most Λ. Spatial unevenness
   costs little: the same rates made homogeneous give 4.14 instead of 3.78 (`fitted_model.lambda_one.homogeneous`). At
   the calibrated decay rate with everything else measured, Λ would be 4.53.
4. **The rest is correlated: leakage-like ancilla events.** In some shots an interior ancilla reads 1 for ≥ 3
   consecutive rounds while both neighbours read 0. A data flip would set two neighbours, and a measurement or reset
   error lasts one round. A leaked ancilla, which IBM's measure-and-flip reset does not return to |0⟩, reads 1 round
   after round. Device against the device-fitted independent-error model (10× the shots; `leakage_vs_model`):

| circuit            | shots with a stuck ancilla: device / independent model | stuck 3-round windows: device / model | main ancillas: device windows (model)              | uniform-prior failures: with / without a stuck ancilla |
|--------------------|--------------------------------------------------------|----------------------------------------|----------------------------------------------------|--------------------------------------------------------|
| \|0⟩ d = 5, R = 8  | 12 / 0.2                                               | 25 / 0.4                               | 146: 20 (0.0), 144: 5 (0.4)                        | 0 / 12 vs 0 / 3 988                                    |
| \|0⟩ d = 7, R = 8  | 35 / 2.8                                               | 63 / 6.2                               | 137: 18 (1.5), 136: 18 (3.9), 144: 14 (0.7)        | 0 / 35 vs 0 / 3 965                                    |
| \|0⟩ d = 9, R = 8  | 82 / 8.5                                               | 125 / 19.4                             | 124: 68 (2.3), 136: 20 (1.3), 137: 13 (14.3)       | 0 / 82 vs 0 / 3 918                                    |
| \|0⟩ d = 11, R = 8 | 110 / 13.2                                             | 192 / 39.2                             | 124: 75 (3.3), 117: 35 (1.1), 136: 25 (0.8)        | 0 / 110 vs 0 / 3 890                                   |
| \|0⟩ d = 13, R = 8 | 196 / 22.1                                             | 374 / 74.2                             | 124: 104 (1.9), 110: 98 (16.8), 106: 54 (1.5), 117: 50 (3.8) | 0 / 196 vs 0 / 3 804                         |
| \|1⟩ d = 7, R = 4  | 122 / 50.2                                             | 155 / 58.8                             | 146: 49 (15.6), 137: 47 (9.5), 144: 34 (17.1)      | **9 / 122 (7.4 % [3.9, 13.4]) vs 19 / 3 878 (0.49 %)** |
| \|1⟩ d = 13, R = 4 | 241 / 118.3                                            | 331 / 173.3                            | 137: 43 (15.0), 146: 43 (17.1), 124: 41 (18.7)     | 1 / 241 vs 0 / 3 759                                   |

The stuck shots are 2.0–2.4× (|1…1⟩) and 8–60× (|0…0⟩) more frequent than independent errors produce. In |0…0⟩ the
stuck ancillas cost nothing, because nothing else fails there. In |1…1⟩ at d = 7 they hold 9 of the 28 failures, at
15× the failure rate of the other shots. Removing them (3 % of the shots) raises the uniform-prior Λ from 2.81 to 3.42 [2.79, 4.36], close to the
independent-error 3.8. The ancilla error rate per round also rises slightly with the round index where the statistics
resolve it: +0.044 %/round [0.020, 0.070] at |0⟩ d = 13, R = 8, and +0.24 [0.05, 0.45] and +0.18 [0.03, 0.31] %/round at
|1⟩ d = 7 and 13 (`edges[*].edge_trend_vs_round`). It is too small to fail the detector-rate flatness test. The |1⟩
window-flip rate falls by 0.16 [0.01, 0.31] %/round at d = 13. That fall is the expected depletion of |1⟩ under
amplitude damping (γ² ≈ 0.16 %), not a defect. The reading of the "stuck" signature as leakage is an inference: the
record cannot tell a leaked ancilla from one whose reset fails several times in a row.

So the 6.7 → 2.4 gap splits as follows:

- 6.7 → 5.6: the median-calibration proxy, inside the referee's interval;
- 5.6 → 3.8: independent errors at the measured rates (data decay at 1.5–1.9× the calibrated rate, |1⟩-dependent
  mid-round and ancilla errors);
- 3.8 → 3.4: the leakage-like stuck-ancilla shots;
- 3.4 → 2.8 (uniform prior) and 2.4 (calibration prior): correlated errors that the graph cannot hold, and the prior's
  mismatch at d = 3.

The bad-qubit list in the record names data 87 (final flip 2.75 % in |0…0⟩ against a median of 0.74 %: a readout
outlier) and ancillas 118 and 128 (detector rate 6.8 and 5.2 % against 2.3 %). Their time-like rates are 4.3 and 3.3 %
per round, and their stuck counts match the independent model (16 vs 17.4 and 12 vs 15.5 windows). So 118 and 128 are
noisy every round, not leaking. The leakage-like ancillas are different qubits: 124, 110, 106 and 117 at d = 13, and
146 and 136 at d = 5–9. The window edge between 118 and 128 (data 129) reads 1.1–1.3 % in |0…0⟩ when both ancillas
are in the code. When 129 is a boundary qubit at d = 7 it reads 0.0 %, so these are joint errors of the two noisy
ancillas, not data flips.

**Real-time correction (d = 3, R = 4, flat `if_test`) against its passive twin** (`metrics.active`, `active_latency`,
`active_latency_consistency`):

| quantity                                                     | \|0…0⟩                                 | \|1…1⟩                                  |
|--------------------------------------------------------------|----------------------------------------|-----------------------------------------|
| active circuit, logical read straight off the data           | 1.75e-3 [8.5e-4, 3.6e-3] (7)           | **8.60e-2 [7.77e-2, 9.51e-2]** (344)    |
| Stim referee for that readout                                | 6.9e-3                                 | 1.93e-2                                 |
| passive twin, the same lookup in software                    | 5.0e-4 [1.4e-4, 1.8e-3] (2)            | 5.00e-2 [4.37e-2, 5.72e-2] (200)        |
| passive twin, MWPM (calibration prior)                       | < 9.6e-4 (0)                           | 4.20e-2 [3.62e-2, 4.87e-2]              |
| passive twin, majority (doing nothing)                       | < 9.6e-4 (0)                           | 8.40e-2 [7.58e-2, 9.30e-2]              |
| active circuit, MWPM on the undone record                    | 2.5e-4 (1)                             | 8.05e-2 [7.25e-2, 8.93e-2]              |
| rounds with a correction applied                             | 3.3 %                                  | 17.2 %                                  |
| feed-forward cost: direct − twin lookup (Newcombe)           | +1.25e-3 [−3.5e-4, +3.1e-3], not significant | **+3.60e-2 [+2.50e-2, +4.71e-2]** |
| direct − twin MWPM                                           | +1.75e-3 [+4.3e-4, +3.6e-3]            | +4.40e-2 [+3.34e-2, +5.48e-2]           |
| extra data flip per window, active − twin (p_ij)             | −0.005 % [−0.042, +0.051]              | **2.29 % [1.78, 2.87]**                 |
| same on the rehearsal (Aer, no latency): the method's zero   | +0.07 % [−0.01, +0.12]                 | +0.006 % [−0.34, +0.34]                 |
| latency window per round: at the calibrated median T1        | –                                      | **2.9 µs [2.3, 3.7]**                   |
| … in units of the twin's own measured decay                  | –                                      | 2.0 µs [1.5, 2.6]                       |
| the record's LER-matched t_ff (referee model)                | not identifiable                       | 5.8 µs [4.3, 7.2]                       |

- **Feed-forward costs a measurable idle window, and the lookup gains nothing.** The flat encoding runs three
  conditionals per round. The data of the |1…1⟩ active circuit flip 2.29 % more per window than in the passive twin
  (6.01 vs 3.93 %). On the rehearsal, which has true amplitude damping and no latency, the same estimate is
  0.006 ± 0.34 %, so the excess is latency, not the non-Pauli re-excitation of corrected qubits. Converted, this is a
  2–3 µs idle window per round (95 % ranges 1.5–3.7 µs over the two conversions). The record's LER-based fit says
  5.8 µs because it matches Δ = 3.6 % against the referee. The referee's lookup LER at zero latency is 1.8–1.9 %,
  against the device twin's 5.0 %, and the LER cost of a given extra flip grows with the baseline. With the twin's
  measured data-flip rate as baseline, an extra 2.29 % per window raises the lookup's LER by 2.7 %, and at the
  calibrated rate by 2.4 % (device 3.6 % [2.5, 4.7]). The detector-level number is the one to quote.
- **Real-time correction with a per-round lookup equals doing nothing (|1…1⟩) or worse (|0…0⟩).** In |1…1⟩ the active
  readout (8.6 %) equals the passive twin's majority vote (8.4 %) and is 2.0× the twin's matching. In |0…0⟩ it fails
  7 times where the twin's majority and matching fail never. Decoding the active record with MWPM after undoing the
  corrections recovers little (8.05 %), because the extra errors are physical. The |0…0⟩ circuit shows no latency
  cost (−0.005 %), as it must, since a ground state does not decay.

**Against experiment 37's single round** (`metrics.exp37_one_round`, experiments/37 README §5.11; same device, 3 days
earlier, a different 25-qubit line):

| quantity                       | exp 37: one round, final readout only                                   | exp 41: R rounds with mid-circuit measure + reset                                                        |
|--------------------------------|-------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| \|0…0⟩                         | 0 failures in 24 000 shots                                              | 2 failures in 96 000 shots (d = 3, R = 8); ε ≤ 3.2e-5 per round for d ≥ 5                                |
| \|1…1⟩ data decay              | 1.3 % (τ = 0), 3.3 % (2 µs), 9–11 % (10 µs): 0.8–1.0 % per µs of delay  | 3.9–4.2 % per round, i.e. per 3.344 µs window: 1.2 % per µs                                              |
| fitted uniform p               | 0.0050 [0.0030, 0.0083] (\|1⟩, τ = 0); 0.028 [0.026, 0.031] (10 µs)    | 0.0152 [0.0151, 0.0154] (\|1⟩), 0.0038 [0.0038, 0.0038] (\|0⟩), pseudo-likelihood intervals; referee 0.0099 / 0.0047 |
| Λ                              | 4.0 [3.1, 5.3] at p = 0.028 (one round + 10 µs idle)                    | 2.38 [2.06, 2.81] at p ≈ 0.015 (R = 4)                                                                   |
| matching vs majority           | equal on 23 of 24 circuits                                              | MWPM 2–19× better than majority (\|1…1⟩)                                                                 |
| bad qubits                     | ancilla 69 (10 % flips)                                                 | 69 not on the line; 118, 128 noisy every round; 124, 110, 106, 117 (146, 136) leakage-like               |

The multi-round Λ is lower than 37's, at about half the fitted p of 37's 10 µs series, and the data lose more per round
than the window's length predicts from 37's delay slope. Both point at what one round cannot see: the measure-and-reset
window itself (or T1 during it), state-dependent gate errors, and multi-round ancilla events. This is the outcome §5.7
anticipated: a device Λ well below 6.8 points to errors that build up over rounds.

**What the device certified** (and what it did not):

- **Reset.** The mid-circuit reset adds no detectable error over the circuit-start preparation. The time-like edge with
  the reset minus the edge with the initial preparation is −0.28 % to +0.18 % on all 23 circuits with R ≥ 2, never
  significantly positive and 7 times significantly negative. Measurement + reset errors per ancilla and round in
  |0…0⟩ are 0.8–1.7 % (median calibrated P(1|0) 0.51 %), and two ancillas (118, 128) reach 3.3–4.3 %.
- **Idle error between rounds.** 3.9–4.2 % per window for a data qubit in |1⟩, 1.5–1.9× the per-qubit calibrated T1
  over the scheduled 3.344 µs (≈ 5–6.4 µs equivalent). In |0⟩ it is 0.05–0.15 %.
- **Leakage.** No growth of the detector rate over 8 rounds, a ≤ 0.24 %/round rise of the ancilla error, and
  leakage-like stuck ancillas 2–60× above independent errors. They cost the |1…1⟩ memory about 0.6 in Λ.
- **Latency.** The flat `if_test` feed-forward costs a 2–3 µs idle window per round (1.5–3.7 µs at 95 %). With that
  cost the real-time lookup is no better than doing nothing (8.6 % vs the twin's majority 8.4 %). The same lookup in
  software on the passive twin gives 5.0 %.
- **Correlated errors.** The d = 7 |1…1⟩ LER is 3.0× what independent errors at the measured rates give.
- **No advantage.** Nothing here is an advantage, and no claim of one is made. Every circuit is Clifford, the referee
  and the re-analysis are classical (Stim + PyMatching in under a minute on a laptop), the memory stores one classical
  bit against bit flips only, and the best decoder is software after the fact. The device result is a statement about
  how far the device is from its own calibration model.

**Commands** (in this folder; the submission is done):

```
QISKIT_IBM_TOKEN=… uv run python scripts/hardware_run_ibm.py --backend ibm_fez --job db3s0m2mb58s7388a9s0   # read-only re-fetch
uv run python scripts/reanalyse_hardware.py --job db3s0m2mb58s7388a9s0                                     # offline, no key, ≈ 50 s
uv run python run.py --figures-only                                                                         # figures with the device points
```

`--job` must get the same plan options as the submission (the harness compares labels). It reads the submitted line
from the pending record; without that record, pass `--line` with the qubits above.

Figures: the middle panel of `results/eps_vs_d.png` (§5.3), the right panel of `results/detector_rate_by_round.png`
and the bottom row of `results/active_vs_passive.png` (§5.6) show the device points.

**Harness note (seeds of local rehearsals).** `qcore.hwjob.make_sampler` does not set the runtime sampler's
`simulator.seed_simulator`. qiskit's `BackendSamplerV2`, which the runtime's local mode runs, then passes
`seed_simulator=None` to `backend.run`, and that overrides a seed set on the fake backend, so fake-backend
rehearsals are not reproducible. Experiment 37's `set_options(seed_simulator=…)` has no effect for the same reason.
This script works around it by wrapping the fake backend's `run` to inject a per-circuit seed
(`hw.configure_fake_rehearsal`). run.py sets the sampler option directly.

## 6. Discussion & limitations

**Stim checks everything; the device result is a device characterisation, not an advantage.** Every circuit here is
Clifford: H, X, CX, measure, reset and Pauli feed-forward. Under any Pauli noise model Stim simulates it exactly at any
size, d = 25 × 16 rounds in milliseconds. The decoder runs on a laptop in microseconds per shot. Nothing about the
hardware run is beyond classical reach. The memory stores one classical bit, and the repetition code corrects bit
flips only. A Z-basis memory is blind to dephasing (T2, which on these qubits is shorter than T1), so the |0…0⟩
and |1…1⟩ memories say nothing about phase errors. What only the device can supply are the numbers no
simulator in this repository models. The 2026-10-08 run measured them (§5.9):

- the **reset error** and its round-to-round stability. The mid-circuit reset is not distinguishable from the
  circuit-start preparation (−0.28 to +0.18 % on 23 circuits). The detector rate is flat over 8 rounds, and the
  ancilla error rises by at most 0.24 %/round;
- the **idle error between rounds**. A data qubit in |1⟩ flips 3.9–4.2 % per 3.344 µs window, 1.5–1.9× the
  per-qubit calibrated T1, while in |0⟩ the rate is 0.05–0.15 %;
- **leakage and outlier ancillas**. Ancillas 118 and 128 are noisy every round (3.3–4.3 %). Ancillas 124, 110, 106
  and 117 get stuck for several rounds, 2–60× more often than independent errors would make them;
- the **feed-forward latency**: 2–3 µs of extra idling per round for the flat `if_test` (1.5–3.7 µs at 95 %);
- **correlated errors** that a per-qubit calibration prior cannot know. At d = 7 the |1…1⟩ LER is 3.0× the value that
  independent errors at the measured rates would give. The calibration-prior Λ is 2.38 and the uniform-prior Λ 2.81.

A number the device produces is checkable here in the sense that matters. Every Λ, ε_d and detector rate has a Stim
referee computed from the same calibration (`Item.exact`). A device result is a statement about how far the device
is from its own calibration model.

**Simulability.** Classically exact: everything. The Stim referee is exact sampling of the stated noise model, and
its only error is shot noise (100 000 shots per point in run.py). The fake:fez rehearsal is an exact MPS
noisy-trajectory simulation of qiskit-aer's calibration-derived noise model. What is not exact is any *model of the
device*. §5.9 measures that gap: the device-fitted independent-error model of the |1…1⟩ memory gives Λ = 3.8
against the referee's 6.7 and the device's 2.4.

**The real-time correction is the wrong decoder, and the experiment says so in advance.** A per-round lookup table
with no temporal matching reacts to every measurement error with a wrong correction of up to (d − 1)/2 data qubits.
Its ε grows with d (Λ ≈ 0.8–1.0 in every model, §5.3–5.4, and in the rehearsal). Real-time correction with it is worse than
doing nothing and taking a majority vote at the end. The active circuits are therefore not a bid for a better memory.
They measure what feed-forward costs relative to a perfect software twin of the same decision. On the device the
greedy Λ is 0.57 (|0⟩) and 0.84 (|1⟩). The active |1…1⟩ readout, 8.6 %, equals the twin's majority vote, 8.4 %. Real-time *matching*
over a sliding window (Google 2025, Riverlane 2024) needs a decoder in the control loop, and IBM's `if_test` on
register values cannot express one. A cheap fix that would restore a threshold, acting only on syndromes confirmed in
two consecutive rounds, needs conditions on two registers and doubles the decision tree. It is not built here.

**Model limitations, stated.** (1) No reset error is calibrated. The model uses P(read 1 | prep 0) as its proxy. The
device says the mid-circuit reset adds nothing measurable over the circuit-start preparation, and its |0…0⟩
time-like errors (0.8–1.7 %) sit near the proxy's 1.18 %. (2) The biased idle model is exact for
amplitude damping of a classical data state, and it ignores heating, measurement-induced transitions on neighbours
of a measured ancilla, and crosstalk. On the device the |1⟩ data decay 1.5–1.9× faster per round than the calibrated
T1 gives over the scheduled window. (3) Gate errors are depolarising at 5/4 × (average gate infidelity). The fake:fez
Aer model splits each gate's error into depolarising + relaxation, which cannot flip |0⟩. The two models agree at
d = 3 (|z| ≤ 1.5) and can differ at the 10⁻⁴ level (§5.6). The device shows the gate error is state-dependent: between
the CX layers it is 0.00–0.14 % with the data in |0⟩ and 0.37–1.12 % with the data in |1⟩, against 0.16 % modelled. (4) The uniform-p fit treats detectors as independent. Its
point estimate is fine, but its interval is a pseudo-likelihood interval and too narrow. (5) ε_d with A = 1 charges
preparation and final readout to the rounds. The A-free fit separates them but needs more failures than 4 000 shots
give at d ≥ 7. (6) At low p the large-d points have zero failures. Λ is then set by the small-d points and the
interval is one-sided (reported as such). (7) `--job` re-analyses with the calibration of the day: the line is read
back from the pending record, but the calibration prior and the referee are recomputed. On 2026-10-08 the
calibration snapshot was the same at submission and at fetch, and the referee is identical in both records. The
record keeps calibration medians, not per-qubit values, so the offline re-analysis compares edges with a
median-calibration model. That model gives Λ = 5.6 where the per-qubit referee gives 6.67 [4.81, 10.1]. (8) The p_ij
edge estimates assume graph-like independent mechanisms. Leakage and other multi-round correlations are measured
beside them (stuck-ancilla counts), not inside them. Their bootstrap intervals cover shot noise only. The method
recovers the rehearsal's known T1 flip within 4 % and its 3.144 µs window within 6 %.

**Things this design rules out.** A converter bug that silently reorders the record: the record equality is
checked bit for bit with injected errors (232 circuit runs in run.py, 38 tests). A transpiler that moves the code
onto outlier qubits: the level-1 override plus checks before and after. A decoder that fits the data with a free p
and then "explains" it: the calibration prior is fixed before the job, and the uniform p is reported next to it, not
instead of it.

**Heavy-hex surface code d = 3: not built.** It needs flag qubits and the Chamberland et al. schedule, about 23–30
qubits with a non-trivial gate order and mixed X/Z stabilisers, and it would also need H gates and a converter subset
with CZ/flags. Without it the experiment cannot claim anything about protecting a *quantum* state. The repetition
code protects a classical bit against bit flips, and that is the honest scope here. The catalogue line in
`docs/05` §5 (row 41) stays partly open on this point.

**The 10-point checklist (`docs/04` §5).** (1) Strongest classical baseline: majority vote of the final data, plus
MWPM on the exact DEM, which is the standard decoder and near-optimal for the repetition code. (2) Proxy vs real
objective: the logical failure is the real objective, and the uniform-p fit is a proxy reported beside it. (3)
Feasibility: not applicable. (4) Inherited classical inputs: the decoder prior comes from the calibration, and both
priors are reported. (5) Lossy preprocessing: none; every shot and every bit is used. (6) Simulable: yes, entirely
(above). (7) Seeds + CIs: every number carries a Wilson or profile-likelihood interval. The "structure-removing
control" is majority vote, which drops the syndromes, and |0…0⟩, which drops the T1 channel. (8) Equal budgets: all
decoders see the same shots. (9) Legality: the converter and the twin are tested bit for bit. (10) Classical solver
cost: Stim + PyMatching for the full plan in ≈ 40 s on a laptop (`timings_s.build_full_s`).

## 7. Reproduce

```
cd experiments/41-multiround-qec-memory-dynamic
uv sync
uv run pytest -q                                    # 38 tests, ≈ 30 s
uv run python run.py --quick                        # ≈ 20 s
uv run python run.py                                # ≈ 2.5 min: results/results.json, *.png, predicted_ler.csv
uv run python scripts/hardware_run_ibm.py --backend fake:fez            # dry run (no key)
uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit   # local noisy rehearsal, ≈ 6 min
uv run python scripts/reanalyse_hardware.py --job db3s0m2mb58s7388a9s0   # offline re-analysis of the ibm_fez record, ≈ 50 s
uv run python run.py --figures-only                                      # redraw the figures with the device points
```

Hardware commands: §5.9 and `scripts/HARDWARE.md`.

## References

- J. Kelly et al., *State preservation by repetitive error detection in a superconducting quantum circuit*, Nature 519, 66 (2015), arXiv:1411.7403.
- Google Quantum AI, *Exponential suppression of bit or phase errors with cyclic error correction*, Nature 595, 383 (2021), arXiv:2102.06132.
- Google Quantum AI, *Suppressing quantum errors by scaling a surface code logical qubit*, Nature 614, 676 (2023), arXiv:2207.06431.
- Google Quantum AI and collaborators, *Quantum error correction below the surface code threshold*, Nature 638, 920 (2025), arXiv:2408.13687.
- C. Chamberland, G. Zhu, T. J. Yoder, J. B. Hertzberg, A. W. Cross, *Topological and subsystem codes on low-degree graphs with flag qubits*, PRX 10, 011022 (2020), arXiv:1907.09528.
- N. Sundaresan et al., *Demonstrating multi-round subsystem quantum error correction using matching and maximum likelihood decoders*, Nat. Commun. 14, 2852 (2023), arXiv:2203.07205.
- A. Carrera Vazquez et al., *Combining quantum processors with real-time classical communication*, Nature 636, 75 (2024), arXiv:2402.17833.
- E. Bäumer et al., *Efficient long-range entanglement using dynamic circuits*, PRX Quantum 5, 030339 (2024), arXiv:2308.13065.
- L. Caune et al., *Demonstrating real-time and low-latency quantum error correction with superconducting qubits*, arXiv:2410.05202.
- C. Gidney, *Stim: a fast stabilizer circuit simulator*, Quantum 5, 497 (2021), arXiv:2103.02202.
- O. Higgott, C. Gidney, *Sparse Blossom: correcting a million errors per core second with minimum-weight matching*, arXiv:2303.15933.
- R. G. Newcombe, *Interval estimation for the difference between independent proportions*, Stat. Med. 17, 873 (1998).
- This repository: experiment 37 (`experiments/37-qec-decoder-benchmark`, README §5.11), experiment 16 (longest-path search), `qcore.hwjob`.
