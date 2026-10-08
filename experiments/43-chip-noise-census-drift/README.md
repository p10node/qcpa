# A daily whole-chip noise census of an IBM Heron device: how wrong is the calibration-derived digital twin, where are the correlated errors, and how much does it drift?

**Abstract.** Every hardware run in this repository was rehearsed on `fake:fez`, a digital twin built from one frozen calibration snapshot. The twin assumes noise that is independent, Markovian and calibration-accurate. We build one daily job that measures the whole 156-qubit Heron chip at once: 32 circuits × 1 000 shots ≈ 11.2 QPU s, 52 % of an Open Plan window over 28 days. It contains:

- simultaneous single-qubit RB;
- CZ-layer mirror circuits on the three heavy-hex edge colours, with Stim-exact targets;
- a readout census tested against an independence null;
- T1 and Ramsey;
- experiment 38's 21-qubit kicked-Ising circuit as a witness.

An aggregation tracks every qubit and coupler against IBM's calibration of the same day. We rehearsed the job on four fake twins (fez, marrakesh, kingston, torino), treated as pseudo-days. Every estimator recovers the twin's own calibration (median ratios 0.92–1.11, all 95 % CIs covering 1). The one exception is kingston's idle fits, where the twin itself is defective. Every independence test sits at its null. This fixes the numbers a real device must be compared with, including a method floor of 5·10⁻⁵ per layer for idle/crosstalk error.

Data already in the repo show that the frozen twins are stale. On the qubits that experiments 34/36/37/38 actually used, the twins' CZ error is 1.21–2.25× (median 1.46×) the device's own calibration at run time. The fez twin marks one of experiment 38's couplers as broken. On experiment 38's three real patches the twins predict a lower witness ⟨Z_b⟩ than the device measured: twin − device = −0.043 ± 0.024 (1.8σ). Two stock twins are also defective: kingston has no idle relaxation at all, and fez crashes on a delay on qubit 87.

**The first real census day** ran on `ibm_fez` on 2026-10-08 (job `db3la6slf4us73c1ha70`, 11 QPU s; §5.6).

- **Readout:** it matched its calibration on the chip median (P(1|0) 1.02 [0.96, 1.14], P(0|1) 1.00 [0.93, 1.05]) and showed no correlated flips (far pairs at 1.002 [0.990, 1.013] of independence).
- **Gates:** they did not match.
  - Simultaneous-RB error per Clifford was 1.67 [1.51, 1.82]× the calibration, and CZ-layer error 1.29 [1.21, 1.40]×.
  - Failures of disjoint CZ blocks clustered in 7 of 9 mirror circuits (D up to 1.30 [1.21, 1.43]).
  - Spectators lost 8.6 [7.3, 9.8]·10⁻⁴ per CZ layer beyond their RB error, 16× the twin's floor.
- **Coherence:** T1 matched on the median (1.00 [0.94, 1.09]) but not per qubit (ρ = 0.31 [0.17, 0.46]). Ramsey T2* was 0.27 [0.24, 0.32]× the echo T2.
- **The frozen twin:** it got the CZ layer right only by cancellation (device / twin 0.98 [0.93, 1.10]), and the single-qubit error 2.1× too low.
- **The witness:** ⟨Z_b⟩ read 0.268 ± 0.030 against the exact 0.248, but the magnetisation overshoots.

The daily routine continues. The remaining 129 s of QPU budget, not the method, now limits the 28-day series.

## 1. Background & gap

Every hardware run in this repository was rehearsed on the same twin: experiments 16, 34, 36, 37 and 38 (docs/05 §4) all used `fake:fez`. The twin is an Aer noise model that qiskit-ibm-runtime builds from one frozen calibration snapshot of ibm_fez. It assumes that:

- every gate fails independently, with depolarising + thermal-relaxation channels tuned to the calibrated gate error and duration;
- readout fails independently per qubit, with the calibrated P(1|0) and P(0|1);
- idle qubits relax with the calibrated T1 and T2;
- nothing else happens.

Three of those assumptions can be tested on the device and nowhere else:

- **A1, independence:** no crosstalk, no correlated readout, no bursts;
- **A2, Markovian and stationary:** no low-frequency noise, so Ramsey T2* equals echo T2, and nothing changes during the day;
- **A3, calibration accuracy:** the per-qubit and per-edge numbers are the device's numbers today.

The tools to test them are standard; what is new here is running them all together as one daily job:

- **RB and simultaneous RB.** Randomized benchmarking (Knill et al. 2008, arXiv:0707.0963; Magesan, Gambetta & Emerson 2011, arXiv:1009.3639). Simultaneous RB exposes addressability errors that isolated RB hides (Gambetta et al. 2012, arXiv:1204.6308).
- **Mirror circuits.** Mirror circuits scale benchmarking to the full width of a chip, because Stim knows the ideal outcome of a Clifford circuit at any size (Proctor et al. 2022, arXiv:2112.09853 and arXiv:2008.11294).
- **Layer fidelity.** IBM's layer-fidelity benchmark measures the CZ layers of a heavy-hex chip as disjoint two-qubit blocks (McKay et al. 2023, arXiv:2311.05933).
- **Correlated errors.** Readout errors are correlated (Bravyi et al. 2021, arXiv:2006.14044). Crosstalk can be detected as a violation of independence (Sarovar et al. 2020, arXiv:1908.09855). Cosmic rays make chip-wide error bursts (McEwen et al. 2022, arXiv:2104.05219).
- **Drift.** T1 fluctuates by tens of percent over hours to days through two-level systems (Klimov et al. 2018, arXiv:1809.01043; Carroll et al. 2022, arXiv:2105.15201). Drift is a detectable, trackable signal (Proctor et al. 2020, arXiv:1907.13608).

**Gap.** The repo's earlier hardware runs compared the device against `fake:fez` one experiment at a time, on 20–129 qubits, once. Nobody here has measured the twin's assumptions directly. That needs four things: every qubit and coupler at once, every day for the 28-day Open Plan window, an explicit null model for each assumption, and enough budget left for real experiments (≤ 10–11 QPU s per day of the 600 s window). The device is the only source of these numbers. The referees are:

- IBM's own calibration snapshot of the same day, stored per qubit and per edge;
- the independence null, for correlated errors;
- Stim's exact targets;
- experiment 38's exact witness value.

## 2. Problem formulation

**Device graph.** The usable qubits Q are those with `measure` and `sx` in the target (156 on fez, marrakesh and kingston; 133 on torino). The CZ edges E are the couplers with calibrated error < 0.5; IBM marks a broken coupler with 1.0. Heavy-hex is bipartite with maximum degree 3, so E splits into exactly 3 matchings E₀, E₁, E₂ (König's theorem), found by alternating-path flips.

**The twin as a hypothesis.** The twin T predicts, per qubit q and edge e:

- an average Clifford error EPC_q = n̄·e_sx,q, with n̄ the pulses per compiled Clifford;
- a CZ-layer process infidelity e_layer,e = 1 − (1 − 5/4 e_cz,e)(1 − 3/2 n̄ e_sx,u)(1 − 3/2 n̄ e_sx,v), converting average gate error to process error with (d+1)/d;
- readout P(1|0)_q and P(0|1)_q;
- T1_q, with Ramsey T2*_q = T2_q (echo);
- zero idle error on a qubit whose neighbours run a CZ;
- error indicators that are independent across qubits, pairs and shots.

**What the census measures, and the null for each quantity.**

| quantity | estimator | twin / calibration prediction | null for "assumption holds" |
|---|---|---|---|
| per-qubit 1q error | simultaneous RB: P0(m) − B = A p^m, B = ½(1 − e01) + ½ e10, EPC = (1 − p)/2 | n̄·e_sx | measured/calibration = 1 (A3) |
| per-edge CZ-layer error | single-colour mirror: polarisation (4S_e − 1)/3 = A λ^(2d), e = 15/16 (1 − λ) | formula above | ratio = 1 (A3) |
| idle/crosstalk error per layer | spectators of colour c: 2S_q − 1 = A λ^(2d), e = (1 − λ)/2, minus the same qubit's RB EPC | 0 | excess = 0 (A1) |
| readout | e01, e10 from 6 prepared strings | calibration P(1\|0), P(0\|1) | ratio = 1 (A3) |
| readout correlation | joint flips N11 vs Σ_c n_c p_u,c p_v,c, by graph distance | independence | ratio = 1, Poisson CI (A1) |
| error clustering | dispersion D = Var(K)/Σ p(1 − p) of failures per shot (RB qubits, readout qubits, mirror blocks) | 1 | D = 1 (A1) |
| state-dependent readout | e_u(neighbour prepared 1) − e_u(neighbour prepared 0) | 0 | Δ = 0 (A1) |
| relaxation | T1 from (P1 − e01)/(1 − e01 − e10) = A e^(−τ/T1) | calibration T1 | ratio = 1 (A3) |
| dephasing | apparent T2* from Ramsey | calibration T2 (echo) | T2*/T2 = 1 (A2) |
| a real algorithm | ⟨Z_b⟩ of experiment 38's 21-qubit kicked Ising, θ_h = 0.8, 20 steps | exact 0.2481 (statevector) | device − exact |
| drift | all the above, day by day | — | coefficient of variation, class changes, rank stability, Δ device vs Δ calibration |

## 3. Method

**Circuits** (`src/noise_census/circuits.py`). Every circuit is a `backend.num_qubits`-wide qiskit circuit written on physical qubits, with one classical register. Classical bit k measures census qubit Q[k], or lattice qubit k for the witness. Barriers separate every layer, so the compiler can neither merge Cliffords nor cancel a mirror half. The random choices come from numpy generators seeded by (circuit seed 2026, family, parameters), so the same set runs every day. Drift is then the device's, not the circuits'.

- **RB, 8 circuits.** m ∈ {1, 4, 16, 64} independent uniform Cliffords per qubit plus the inverting Clifford, 2 sequences. The 24 Cliffords are enumerated as shortest {h, s} words with a group table (`clifford1q.py`). Every sequence's inverse is checked with Stim tableaux, and the whole RB circuit with qiskit's `Clifford`. A compiled Clifford costs 0.833 pulses (sx or x) on average.
- **Mirror, 9 + 2 circuits.** For colour c and d ∈ {2, 8, 32}: d × (random 1q Clifford layer, CZ on E_c), then a random Pauli layer, then the exact inverse. Under one colour the circuit splits into disjoint 2-qubit blocks (the edges of E_c) and spectator qubits, so per-edge success is local. That is the layer-fidelity construction with a known random target bitstring. The all-colour version runs d ∈ {4, 16} cycles of E₀E₁E₂ and entangles the whole chip. Stim's tableau simulator gives the exact target (0.5 s for all 19 Clifford circuits at 156 qubits). The targets are cross-checked against an Aer statevector on a 21-qubit heavy-hex patch and against Stim on the transpiled ISA circuit.
- **Readout, 6 circuits.** |0…0⟩, |1…1⟩ and 4 random strings prepared with X.
- **Idle, 6 circuits.** X–τ–M and SX–τ–SX–M at τ ∈ {5, 20, 80} µs, on all qubits at once. The delays are in `dt` and rounded to the target's granularity. `--ramsey-quad` adds SX–τ–RZ(π/2)–SX, so |coherence| comes out free of the detuning.
- **Witness, 1 circuit.** Experiment 38's lattice and Floquet step are copied with attribution (`witness.py`). Each rzz(−π/2) is written as CZ·rz(−π/2)⊗rz(−π/2), which is equal up to a global phase and keeps 440 CZ, like experiment 38's level-3 compile. The patch is the union of two adjacent 12-cycles of the device graph, mapped onto experiment 38's numbering by graph isomorphism. The best-calibrated of the candidates wins (48 on fake_fez).

**Hardware script** (`scripts/hardware_run_ibm.py` on `qcore.hwjob`, `src/noise_census/hw.py`). The script runs one SamplerV2 job at 1 000 shots per circuit and opt-level 1. At levels 2–3, VF2 places full-width circuits on a *different* automorphism of the heavy-hex graph (found on fake_fez), which would make a later `--job` rebuild ambiguous. Since 2026-10-08 qcore.hwjob also pins the trivial layout of full-width circuits at every level, and the analysis reads both forms of the recorded `physical_qubits`. It stores the full per-qubit / per-edge calibration snapshot of the submission day in the record; the harness's `calibration` keeps medians only. `--job` re-uses the plan and tag of the pending record. The analysis maps every bit through the recorded `physical_qubits`.

**Analysis** (`src/noise_census/analysis.py`).

- **Fits.** Weighted log-linear least squares, with parametric binomial bootstrap CIs (200 replicas) for RB, mirror and T1/T2.
- **Intervals.** Wilson intervals for rates, exact Poisson (Garwood) intervals for joint-flip ratios, shot-bootstrap intervals for the dispersion D, and bootstrap over units for the Spearman ρ and median ratios.
- **Readout independence.** Joint flips are grouped by coupling-graph distance: neighbours, distance 2, a random far sample of the same size as the neighbour group, and all far pairs.
- **Dispersion.** D is pooled over circuits without mixing their means. That matters: pooling the 6 readout circuits naively gives D = 1.11 on the independent twin, because the circuits' mean flip counts differ.

**Local twin rehearsal** (`src/noise_census/twin.py`). The harness's `--submit` on a fake backend runs the fake device's own noise model. That model is exactly what `FakeBackendV2.run` uses (`_get_noise_model_from_backend_v2`), but plain noisy Aer cannot run 156-qubit circuits, and the witness costs ≈ 5 s per shot. A drop-in sampler therefore picks a method per circuit:

- **No 2q gate** (RB, readout, T1/T2): every qubit is independent under the twin. Its 2×2 density matrix is propagated through the twin's Kraus channels, including the delay relaxation exactly as the twin's `RelaxationNoisePass` applies it. This is exact for the twin and agrees with Aer's density-matrix method within 5σ (test).
- **Clifford with CZ** (mirror): Stim with the Pauli-twirled approximation of every twin channel (Geller & Zhou 2013, arXiv:1305.2021), with readout flips applied classically.
- **The witness:** Pauli trajectories on a noiseless 21-qubit Aer statevector.

The twin's prediction for the witness on a given patch comes separately from exact expectation values per trajectory, so it carries no shot noise (`twin_witness.py`).

**Aggregation** (`src/noise_census/aggregate.py`, `scripts/aggregate.py`). Records are grouped into series: one per real backend, plus "rehearsal" for the fake twins. Days are ordered by `--tag`. Per series the aggregation reports:

- per-day medians;
- per-qubit and per-edge coefficient of variation across days, for both the measurement and the calibration;
- "class changers": units that are > 2× the day's median on some days and not on others;
- consecutive-day Spearman ρ of each per-qubit metric (rank stability), and of Δmeasured vs Δcalibration (does the calibration track the device?);
- device/twin ratios whenever a real record and the matching fake record exist.

**Overlay on other jobs** (`scripts/wave2_overlay.py`). For every hardware job of experiments 39–49 submitted on a census day, the census's per-qubit and per-edge numbers are read on exactly the physical qubits the job used (and the census couplers with both ends among them): median RB and CZ-layer ratios to the calibration and to the twin, T2*/T2, bad readout qubits. `scripts/twin_witness_day.py` runs the twin's witness on the patch a real day used.

**Twin staleness from data already in the repo** (`staleness.py`). The calibration medians stored by the five earlier hardware runs are compared with the frozen twin's medians on exactly the same physical qubits.

## 4. Experimental setup

| item | value |
|---|---|
| device graphs | fake_fez 156 q / 169 CZ edges in colours of 64, 59, 46 (7 broken couplers left out); fake_marrakesh 156 / 163 (13 out); fake_kingston 156 / 164 (12 out); fake_torino 133 / 139 (11 out). Real devices: read at build time; ibm_fez on 2026-10-08: 156 / 172 in colours of 64, 60, 48 (4 out: 27–28, 32–33, 71–72, 72–73). |
| daily set (default) | 8 RB + 9 mirror + 2 all-colour mirror + 6 readout + 6 idle + 1 witness = 32 circuits, 1 000 shots, `--opt-level 1`, circuit seed 2026 (same circuits every day) |
| `--full` | 59 circuits: RB to m = 256 × 3, mirror to d = 64, all-colour d ∈ {2, 4, 8, 16}, 10 random readout strings, τ ∈ {5, 20, 40, 80, 160} µs, two-quadrature Ramsey; ≈ 20.7 QPU s |
| QPU estimate | 1.4 s per 4 000-shot circuit (ibm_fez, 2026-10-04): 11.2 s/day, ≈ 314 s per 28-day window; `--shots 500` → 5.6 s/day |
| rehearsal | `run.py`: harness `--submit` on fake:fez, fake:marrakesh, fake:kingston, fake:torino as pseudo-days 1–4, 200 shots, TwinSampler (8 witness trajectories × 25 shots); twin witness: 10 exact-expectation trajectories per patch |
| statistics | 200 bootstrap replicas for fits, 300–500 for medians and ρ; Wilson and exact Poisson CIs; seeds: transpiler 0, sampler 0 (+ CRC32 of the label), bootstrap 0–8 |
| software | Qiskit 2.5.2, Qiskit Aer 0.17.2, qiskit-ibm-runtime 0.50.0, Stim 1.16.0, networkx 3.7, numpy/scipy; qcore.hwjob as of 2026-10-08 (trivial layout pinned for full-width circuits, seeded fake rehearsals) |
| hardware | Apple M-series laptop, 10 cores, shared with other agents' jobs (1-min load average 40–87 during the full run) |
| wall-clock | full `run.py` 873 s (14.5 min): circuit set 4 s, dry run 7 s, pseudo-days 117 / 81 / 105 / 117 s, twin witness 430 s, aggregation 9 s. `--quick` 59–84 s. `pytest` 25 tests 43–57 s (1-min load average 20–70; 55 s on 2026-10-08). Day-1 offline steps: re-analysis of the record 2 s, aggregation 6 s, wave-2 overlay 2 s, twin witness on the day's patch 40 s. Stim targets for the 19 Clifford circuits at 156 qubits: 0.49 s. |

## 5. Results

All numbers come from `results/results.json` (`metrics.pseudo_days`, `metrics.twin_witness`, `metrics.twin_staleness`, `metrics.aggregate`) and from the records in `results/hardware/`. §5.6 also uses `results/aggregate.json`, `results/wave2_overlay.json` and `results/twin_witness_<JOB>.json`. Brackets are 95 % CIs.

### 5.1 The daily circuit set and its cost

The dry run on fake:fez (`results/hardware/exp43-noise-census_dry_run.json`; full table in `scripts/HARDWARE.md`) finds a perfect embedding for every circuit:

- the CZ counts are 184–4 096 per single-colour mirror circuit and 1 352 / 5 408 for the all-colour cycles;
- the witness has 440 CZ and two-qubit depth 69;
- the longest circuit, t1_tau80, lasts 81.6 µs.

A compiled single-qubit Clifford costs n̄ = 0.833 pulses (4 of the 24 Cliffords are diagonal and free, the other 20 need exactly one sx or x). Stim gives the exact target bitstring of every Clifford circuit at 156 qubits in 0.49 s in total. About half of each mirror target is 1s (0.42–0.58), so a stuck-at-0 device cannot pass. The witness patch is the best of 48 embeddings of experiment 38's lattice in fake_fez: qubits 101–147, bulk qubit 123.

**Estimate: 11.2 QPU s per day** (32 circuits × 1 000 shots), ≈ 314 s, or 52 %, of a 600 s Open Plan window if run every day. Plain noisy Aer cannot run 156-qubit circuits, and the twin path of `TwinSampler` takes 81–118 s per pseudo-day on this laptop. Of that, the 8 witness trajectories cost 60–100 s; everything else takes < 10 s.

### 5.2 Four pseudo-days on the fake twins: every estimator against the twin's own calibration

Each fake twin *is* its calibration snapshot plus independent Markovian noise. If the estimators are right, every ratio below is 1 and every independence statistic sits at its null. Shots are 200 per circuit (the device job uses 1 000).

| quantity | fake_fez | fake_marrakesh | fake_kingston | fake_torino |
|---|---|---|---|---|
| RB error per Clifford, median | 2.12 [1.79, 2.41]·10⁻⁴ | 2.53 [2.05, 3.04]·10⁻⁴ | 1.96 [1.67, 2.41]·10⁻⁴ | 2.48 [1.99, 3.07]·10⁻⁴ |
| RB / calibration n̄·e_sx (median ratio) | 1.02 [0.89, 1.16] | 1.11 [0.98, 1.23] | 1.01 [0.85, 1.17] | 0.96 [0.81, 1.08] |
| RB Spearman ρ vs calibration | 0.48 [0.35, 0.62] | 0.61 [0.49, 0.71] | 0.50 [0.35, 0.61] | 0.53 [0.40, 0.66] |
| mirror CZ-layer infidelity, median | 5.58 [5.22, 6.14]·10⁻³ | 4.83 [4.48, 5.17]·10⁻³ | 3.03 [2.76, 3.13]·10⁻³ | 6.00 [5.63, 6.93]·10⁻³ |
| calibration prediction, median | 5.43·10⁻³ | 4.80·10⁻³ | 2.85·10⁻³ | 5.81·10⁻³ |
| mirror / calibration (median ratio) | 1.02 [1.00, 1.06] | 1.03 [0.99, 1.06] | 1.00 [0.96, 1.07] | 0.97 [0.94, 1.01] |
| mirror Spearman ρ vs calibration | 0.84 [0.77, 0.89] | 0.84 [0.77, 0.89] | 0.72 [0.62, 0.80] | 0.88 [0.81, 0.93] |
| spectator excess per layer | 5.4 [0.6, 13.3]·10⁻⁵ | 5.4 [−6.6, 11.1]·10⁻⁵ | 5.7 [−0.4, 11.0]·10⁻⁵ | 5.3 [−3.9, 14.9]·10⁻⁵ |
| readout e01 / e10, medians | 0.0050 / 0.0125 | 0.0050 / 0.0150 | 0.0088 / 0.0125 | 0.0200 / 0.0233 |
| e01 / calibration P(1\|0) | 0.95 [0.85, 1.02] | 0.92 [0.83, 1.00] | 0.99 [0.92, 1.03] | 0.98 [0.95, 1.02] |
| e10 / calibration P(0\|1) | 1.01 [0.93, 1.05] | 1.01 [0.93, 1.06] | 0.99 [0.93, 1.08] | 0.96 [0.92, 1.01] |
| joint flips / independence: neighbours | 1.25 [0.92, 1.65] | 1.04 [0.92, 1.18] | 1.02 [0.95, 1.09] | 0.97 [0.87, 1.08] |
| … distance 2 | 0.85 [0.63, 1.12] | 0.97 [0.86, 1.10] | 1.00 [0.89, 1.11] | 0.98 [0.89, 1.06] |
| … all far pairs (8 422–11 670 pairs) | 1.01 [0.97, 1.05] | 1.00 [0.98, 1.02] | 1.00 [0.98, 1.01] | 1.00 [0.99, 1.01] |
| pairs significant at Bonferroni 1 % | 0 | 0 | 0 | 0 |
| readout dispersion D | 1.03 [0.97, 1.12] | 0.99 [0.91, 1.06] | 0.98 [0.91, 1.07] | 0.99 [0.92, 1.06] |
| RB dispersion D | 0.96 [0.89, 1.03] | 1.02 [0.95, 1.10] | 1.05 [0.98, 1.13] | 1.04 [0.97, 1.11] |
| mirror block D, 9 circuits (range; CIs covering 1) | 0.85–1.14; 9/9 | 0.89–1.08; 9/9 | 0.90–1.10; 9/9 | 0.82–1.16; 8/9 |
| T1 / calibration | 1.01 [0.99, 1.03] | 1.02 [1.00, 1.05] | no decay (see below) | 0.99 [0.98, 1.03] |
| T1 Spearman ρ | 0.92 [0.88, 0.95] | 0.95 [0.92, 0.96] | −0.06 [−0.28, 0.15] | 0.91 [0.85, 0.94] |
| apparent T2* / calibration T2 | 1.02 [0.98, 1.06] | 1.01 [0.98, 1.05] | no decay | 1.04 [0.97, 1.08] |
| all-colour mirror: mean qubit success, d = 4 / 16 | 0.779 / 0.512 | 0.768 / 0.506 | 0.818 / 0.512 | 0.729 / 0.513 |
| readout "bad" qubits (> 2× median) | 28 | 39 | 45 | 33 |
| witness ⟨Z_b⟩ (harness sampler) ± trajectory-cluster SE | +0.230 ± 0.048 | +0.120 ± 0.073 | +0.190 ± 0.068 | +0.090 ± 0.085 |

Figures:

- `results/rb_vs_calibration.png`, `mirror_vs_calibration.png`, `readout_vs_calibration.png` and `t1t2_vs_calibration.png`: one panel per pseudo-day, measured vs calibration, y = x;
- `readout_correlation.png`: φ matrix, plus the signed −log₁₀ p of the independence test (Bonferroni line at 5.9);
- `witness_days.png`;
- `drift.png`.

What this rehearsal establishes:

- **The estimators are unbiased where the twin's assumptions hold.**
  - The per-edge mirror CZ-layer infidelity matches the calibration formula 1 − (1 − 5/4 e_cz)(1 − 3/2 n̄ e_sx)² to 0–3 %, with ρ = 0.72–0.88 per edge at 200 shots.
  - RB matches to ≤ 11 %, and every CI covers 1.
  - Readout, T1 and T2* match to ≤ 8 %.
  - Per qubit, RB is the noisiest number: ρ = 0.48–0.61 at 200 shots × 2 sequences, because the 64-Clifford decay is only ≈ 3 % at EPC 2·10⁻⁴. The device job has 5× the shots.
- **The independence nulls hold on the twin.** Pooled over 8 422–11 670 far pairs, the joint-flip ratio is 1.00 ± 0.02–0.04. No pair passes Bonferroni. D covers 1 for readout, RB and 35 of 36 mirror circuits; one out of 36 at 95 % is what chance gives.
  - The far *random sample* (176 pairs) on fake_fez gave 1.35 [1.00, 1.78]. The group has too few events (≈ 37 expected) to mean anything; the all-pairs group is the one to read.
  - Pooling the six readout circuits naively, mixing their different mean flip counts, would have given D = 1.11 on this independent twin. The per-circuit pooling in `analysis.dispersion` removes that artefact.
- **Method floor for the crosstalk test: spectator excess ≈ 5·10⁻⁵ per layer.** It is the same on all four twins, although the twin has no idle error during a neighbour's CZ. It comes from the twin rehearsal itself. RB runs through the exact Kraus channels, where amplitude damping drifts towards the all-0 target and makes RB slightly optimistic, while the mirror circuits run through the Pauli twirl of the same channels. A device spectator excess has to clear this floor (and its CI) before it means idle or crosstalk error.
- **The all-colour cycles carry per-qubit information only.** At 156 qubits and ≥ 24 CZ layers the whole-chip polarisation is ≈ 10⁻⁵ (calibration product 2·10⁻⁵ at d = 4 on fake_fez). The adjusted success Σ(−½)^k h_k is then ≈ 0 on every twin (|S| < 10⁻⁴, with CIs spanning 0 at d = 4). What remains is the mean per-qubit success: 0.73–0.82 at d = 4, and 0.51 at d = 16, i.e. fully scrambled. A d = 1–2 all-colour cycle would be needed for a chip-level number; `--mirror-all-depths` accepts it.
- **Two stock twins are defective, and the census caught both.**
  - *fake_kingston has no idle relaxation at all.* One qubit (146) lacks a T1 entry, and qiskit-ibm-runtime then silently drops the relaxation pass for the whole chip. On that twin the T1/T2* fits find no decay: 48 % of the qubits are unresolved, and the rest come out at "≈ 39×" calibration, a number with no meaning. `TwinSampler` reproduces the stock twin faithfully, and the table keeps the defect visible. Any rehearsal of delay-sensitive circuits on fake:kingston inherits it.
  - *fake_fez raises `NoiseError` on any delay on qubit 87*, whose T2 > 2·T1. `TwinSampler` truncates T2 to 2·T1, as Aer's gate-error path does.
  - The harness's median `calibration` snapshot fails as a whole on fake_kingston (missing T1) and on the real ibm_fez record of experiment 16 (missing T2 on qubit 72). The census's per-qubit snapshot tolerates missing entries.
- **The rehearsal witness is a pipeline check, not a prediction.** The harness-path witness (8 trajectories × 25 shots) has cluster SEs of 0.05–0.09. The twin's prediction comes from §5.3.

### 5.3 How wrong is the frozen twin? Evidence already in the repo

**Calibration medians.** The five earlier hardware runs stored the device's calibration medians on the physical qubits they used. `staleness.py` compares them with the frozen twin on exactly those qubits; the ratio is twin / device:

| record (experiment, device, calibration of) | qubits | CZ error | readout error | T1 | T2 |
|---|---|---|---|---|---|
| 34 WS-QAOA, ibm_fez, 2026-10-05 02:01 (+07) | 21 | 1.44 | 0.85 | 1.08 | 0.87 |
| 36 XEB chain, ibm_fez, 2026-10-05 02:01 | 20 | 1.57 | 0.99 | 1.08 | 0.88 |
| 37 repetition code, ibm_fez, 2026-10-05 02:01 | 25 | 1.49 | 1.05 | 1.13 | 0.90 |
| 38 kicked Ising, ibm_fez, 2026-10-04 18:48 | 21 | 1.43 | 0.86 | 1.12 | 1.03 |
| 38 kicked Ising (DD), ibm_fez, 2026-10-05 02:01 | 21 | 2.25 | 1.41 | 0.93 | 0.70 |
| 38 kicked Ising, ibm_marrakesh, 2026-10-05 02:20 | 21 | 1.21 | 0.56 | 1.42 | 1.26 |
| **median (min–max)** | | **1.46 (1.21–2.25)** | 0.93 (0.56–1.41) | 1.10 (0.93–1.42) | 0.89 (0.70–1.26) |

Experiment 16's record has no usable calibration (the harness snapshot failed, see above). The frozen twins date from 2025-02-26, and their CZ errors are 1.2–2.3× the device's at the time of the runs, on every record. Coherence and readout scatter around 1 with ±40 % excursions. So the earlier rehearsals were *pessimistic* about two-qubit gates. Only medians over 20–25 qubits are available here; the census measures this per qubit and per edge, every day.

**The witness on experiment 38's own patches.** `twin_witness.py` gives the twin's ⟨Z_b⟩ for the witness from exact expectation values per Pauli trajectory: 10 trajectories per patch, the bulk qubit's readout folded in, run on each patch experiment 38 measured.

| patch | twin ⟨Z_b⟩ | device ⟨Z_b⟩ (raw, experiment 38) | twin − device | note |
|---|---|---|---|---|
| census patch, fake_fez (bulk 123) | 0.094 ± 0.061 | — (the device's day-1 patch differs: §5.6) | — | 3.9 Pauli errors per trajectory |
| experiment 38 on ibm_fez, 2026-10-04 (bulk 127) | 0.159 ± 0.042 | 0.211 ± 0.015 | −0.052 ± 0.045 | the twin calls one of the 22 couplers broken (error 1.0): 22.9 errors per trajectory |
| experiment 38 on ibm_fez with XY4 DD (bulk 113) | 0.130 ± 0.029 | 0.162 ± 0.016 | −0.032 ± 0.033 | twin readout of qubit 113: P(1\|0) = 0.104, P(0\|1) = 0.108 |
| experiment 38 on ibm_marrakesh (bulk 11) | 0.133 ± 0.055 | 0.193 ± 0.016 | −0.060 ± 0.057 | 2.3 errors per trajectory |
| **inverse-variance pooled** | | | **−0.043 ± 0.024 (z = −1.8)** | |

The exact value is 0.248; the pooled row is `metrics.twin_witness_pooled`. On all three patches the frozen twin damps the witness *more* than the device did. The direction matches the stale CZ errors, but the pooled gap is 1.8σ, so it is a hint, not a result. 10 trajectories per patch cost 70–160 s each under load, and the per-trajectory spread is large: a single X error on the bulk qubit at step 10 moves ⟨Z_b⟩ from 0.248 to −0.12.

Two things differ between the twin and experiment 38's runs. Experiment 38 compiled the rzz with extra X gates, while the census uses CZ + rz (same unitary, same 440 CZ). And the DD run had XY4 on the device but not in the twin.

### 5.4 The drift machinery on the pseudo-series

`aggregate.py` treats the four twins as one series. This is device-to-device variation between four different chips, not drift, and is shown only to exercise the code that will read the real days:

- The per-qubit coefficient of variation across the series is 0.88 [0.78, 0.96] for assignment error, 0.73 [0.61, 0.85] for RB EPC and 0.50 [0.46, 0.54] for the per-edge mirror error. The calibration's own CVs are 0.82, 0.42 and 0.45.
- 106, 77 and 67 qubits or edges "change class" (> 2× the day's median on some days, not on others).
- The useful statistic for real days is whether Δmeasured tracks Δcalibration between consecutive days (Spearman ρ over qubits or edges). On the twin it is 0.98 / 0.98 / 0.97 for readout, 0.92 / 0.81 / 0.90 for mirror edges and 0.72 / 0.62 / 0.52 for RB at 200 shots. For T1 it is 0.98 / −0.08 / −0.00, broken by kingston's missing relaxation.

These are the ceilings a perfectly calibration-tracking device would reach at these shot counts. Lower values on `ibm_*` days are device changes that the calibration misses.

### 5.5 Checklist (`docs/04` §5)

1. *Strongest baseline.* The referees are IBM's own per-qubit and per-edge calibration of the same day, and the twin built from it. There is no quantum-vs-classical claim to make.
2. *Proxy audit.* Every estimator is validated on the twin, where the truth is its calibration (§5.2). The calibration formula for the CZ layer is checked edge by edge (ρ 0.72–0.88).
3. Not applicable: there is no feasibility issue.
4. *Inherited inputs.* The layer-error formula inherits the average→process conversion and n̄. Both are stated, and both are verified on the twin.
5. *Lossy pre-processing.* Three choices lose information: the 3-point T1/T2 fits, the 4 RB lengths up to 64, and leaving out couplers with error ≥ 0.5. All three are stated, and `--full` has more points.
6. *Simulability.* Every census circuit is either product (RB, readout, idle: exact at any n) or Clifford (mirror: Stim, ms). The witness is 21 qubits (statevector). The device is the only source of the *noise* numbers, never of the ideal outcomes.
7. *Seeds and CIs.* Seeds are fixed. Every reported number has a CI. The structure-removing control is the twin itself: independent noise, the same estimators.
8. Not applicable: there is no optimiser.
9. *Legality.* Each independence claim is tested against an explicit null with a Bonferroni count.
10. *Classical cost.* Stim takes 0.49 s for all targets. The twin rehearsal takes 81–118 s per day, and the twin's witness expectation 70–160 s per patch.

### 5.6 Hardware run (`ibm_fez`, job `db3la6slf4us73c1ha70`, census day 1 = 2026-10-08, 11 QPU s)

The repository owner ran `scripts/qpu_daily.sh --submit` and later `--collect` on `ibm_fez` (Heron r2, 156 qubits). The job was submitted at 08:32 UTC with tag 2026-10-08 and collected at 14:11 UTC. It ran 32 circuits × 1 000 shots at opt-level 1 on the raw device: no dynamical decoupling, twirling or mitigation. It cost **11 QPU s** (estimate 11.2 s). The instance's usage was 252 s of 600 s at submission and 471 s at collection, which leaves **129 s**. The 219 s in between are this job plus the wave-2 jobs of experiments 39–49, submitted between 08:13 and 08:57 UTC.

**Where the numbers come from.**

- The record is `results/hardware/exp43-noise-census_ibm_fez_db3la6slf4us73c1ha70.json`. It holds `metrics.headline`, the per-qubit and per-edge blocks `metrics.{rb, mirror, readout, idle, witness}`, and the calibration snapshot of the submission: `metrics.calibration`, from `backend.properties()`, last updated 2026-10-08 15:06:49 +07 (08:06 UTC, 26 min before submission).
- Device / twin ratios come from `results/aggregate.json → twin_vs_device`.
- The wave-2 subsets come from `results/wave2_overlay.json` (`scripts/wave2_overlay.py`).
- The twin's witness on the day's patch comes from `results/twin_witness_db3la6slf4us73c1ha70.json` (`scripts/twin_witness_day.py`).
- Brackets are 95 % CIs: bootstrap over qubits or edges for medians, median ratios and Spearman ρ (200–500 replicas, fixed seeds); exact Poisson for joint-flip ratios; shot bootstrap for D (200 replicas pooled, 50 per circuit). A witness "±" is one shot SE.

**The device the job saw.**

- The build read 156 qubits and 172 CZ couplers in colours of 64, 60 and 48 edges. Four couplers were left out (error ≥ 0.5): 27–28, 32–33, 71–72 and 72–73.
- Qubit 72 is dead in the calibration: sx and x error 1.0, readout error 30.5 %, T1 18.5 µs, no T2.
- Every circuit was a perfect embedding: 0 SWAPs, trivial layout (`metrics.layout_trivial`).
- The mirror circuits have 192–4 096 CZ; the all-colour cycles 1 376 / 5 504.
- The witness has 440 CZ, two-qubit depth 69 and lasts 7.3 µs. It sits on physical qubits 89 88 90 87 91 97 98 107 111 106 108 110 105 109 117 118 125 129 126 128 127, with bulk qubit 107; this patch is the best of 104 candidates on the day's calibration.

**Two warnings during the collect, both from qubit 72, now fixed.**

- *"invalid value encountered in log1p"* (`analysis.py`, all-colour calibration product). The product contains 1 − 3/2 e_sx, which is −0.5 for e_sx = 1.0. `nansum` had already dropped that NaN.
- *"All-NaN slice encountered"*. Qubit 72's RB never leaves the floor, so every bootstrap replica of its fit is NaN.

The analysis now treats a qubit with missing sx error or sx error ≥ 2/3 as outside the formula's domain. It leaves that qubit out explicitly and lists what it skipped: `metrics.calibration_broken_qubits` = [72], `rb.unresolved_qubits` = [72], `mirror.unresolved_edges` = [[149, 150]], and `mirror_all.calibration_product_excluded_qubits` = [72]. The aggregation's drift statistics no longer warn on units with fewer than two days either. The record's `metrics` were recomputed offline with the same seed and replicas. They differ from the collected ones only by added keys: those four lists and three witness uncertainties (`se_m`, `se_zz_bulk`, `m_readout_corrected`). `metrics_reanalysed` in the record lists them. The re-run aggregation gives byte-identical CSVs and the same numbers in `aggregate.json`; only the experiment-38 point labels changed (`scripts/HARDWARE.md`, Outcome). `tests/test_estimators.py::test_dead_qubit_is_flagged_without_runtime_warnings` fails on the old code and passes on the new.

#### A3: every estimator against the day's calibration and against the frozen twin

The pseudo-day column repeats §5.2. There every twin *is* its calibration, so the ratios are ≈ 1 by construction (CIs in §5.2, all covering 1 except kingston's idle fits). The last column is device / `fake_fez` pseudo-day: the twin every earlier rehearsal used, with its calibration of 2025-02-26.

| quantity | `ibm_fez` median [CI] | calibration median | **device / calibration** (median over units) | ρ vs calibration | pseudo-days fez / marrakesh / kingston / torino (ρ) | device / `fake_fez` twin |
|---|---|---|---|---|---|---|
| RB error per Clifford | 4.40 [4.22, 4.77]·10⁻⁴ (155 q) | n̄·e_sx 2.47·10⁻⁴ | **1.67 [1.51, 1.82]**; 84 qubits' CIs above, 8 below | 0.39 [0.25, 0.53] | 1.02 / 1.11 / 1.01 / 0.96 (0.48–0.61) | 2.11 [1.78, 2.51] (148 q) |
| CZ-layer process infidelity (mirror) | 5.65 [5.37, 6.30]·10⁻³ (171 edges) | 4.19·10⁻³ | **1.29 [1.21, 1.40]**; 99 edges' CIs above, 22 below | 0.46 [0.30, 0.59] | 1.02 / 1.03 / 1.00 / 0.97 (0.72–0.88) | 0.98 [0.93, 1.10] (166 edges) |
| readout P(1\|0) | 0.0063 | 0.0057 | 1.02 [0.96, 1.14] | 0.83 [0.77, 0.88] | 0.95 / 0.92 / 0.99 / 0.98 (0.90–0.96) | 1.40 [1.03, 1.65] |
| readout P(0\|1) | 0.0140 | 0.0139 | 1.00 [0.93, 1.05] | 0.73 [0.63, 0.82] | 1.01 / 1.01 / 0.99 / 0.96 (0.78–0.95) | 1.26 [1.08, 1.37] |
| T1 | 122.6 [115.2, 131.2] µs (156 q) | 121.7 µs | 1.00 [0.94, 1.09]; 122 of 156 CIs exclude the qubit's own value | **0.31 [0.17, 0.46]** | 1.01 / 1.02 / no decay / 0.99 (0.91–0.95) | 0.85 [0.77, 0.95] |
| apparent Ramsey T2* | 23.4 [20.4, 28.1] µs (89 q; 67 unresolved) | echo T2 86.6 µs | **0.27 [0.24, 0.32]**; 4 of 89 above 1 | 0.19 [−0.02, 0.38] | 1.02 / 1.01 / no decay / 1.04 (0.91–0.95) | 0.29 [0.22, 0.34] (89 q) |
| spectator error per CZ layer | 1.32 [1.21, 1.51]·10⁻³ (112 q) | — (twin: own RB only) | excess over the qubit's RB: **8.6 [7.3, 9.8]·10⁻⁴** | — | excess 5.4 / 5.4 / 5.7 / 5.3·10⁻⁵ | 4.9 [3.9, 6.2] |

- **Readout is calibration-accurate on the chip median, not per qubit.** Both directions are at 1.00–1.02 with CIs covering 1, as on the twins. The per-qubit ρ (0.73–0.83 at 1 000 shots) is below the twins' 0.78–0.96 at 200 shots, because individual qubits moved after the calibration (bad-qubit map below).
- **One-qubit gates are 1.67× their calibration.** 84 of 155 qubits' CIs lie above n̄·e_sx, against 8 below. Before the run we expected a ratio above 1 here: simultaneous RB on all 156 qubits includes addressability error that IBM's per-qubit sx error need not contain. Per qubit, ρ = 0.39 is the census's noisiest number (CI half-width ≈ 32 %).
- **CZ layers are 1.29× their calibration.** The ratio is above 1 on 99 edges and below on 22. Per edge the calibration ranks the layers only loosely (ρ 0.46, against 0.72–0.88 on the twins at 200 shots).
- **T1 is right on the median and reshuffled per qubit.** The median ratio is 1.00 [0.94, 1.09]. The per-qubit fits are tight (median CI half-width ±10 %), yet 122 of 156 qubits' CIs exclude their own calibrated T1. The middle 80 % of the ratios span 0.51–1.66, and ρ is 0.31 against 0.91–0.95 on the twins. Between the 08:06 calibration and the run, individual T1s moved by tens of percent while the chip median did not. That is the two-level-system (TLS) signature of Klimov et al. and Carroll et al. (§1).
- **The frozen twin gets the CZ layer right by accident.** Before the run, §5.3's staleness numbers predicted that the mirror error would sit *below* the twin's (twin / device 1.2–2.3 on CZ). That prediction failed: device / twin = 0.98 [0.93, 1.10]. The twin's stale CZ errors and the device's excess over its own calibration cancel, and per edge the agreement is poor (ρ 0.31 [0.17, 0.45]). Everything else in the twin is optimistic:
  - one-qubit error 2.1× too low;
  - T1 1.17× too long;
  - T2* 3.5× too long;
  - readout 1.26–1.40× too good;
  - no spectator error at all.
- **The broken couplers moved.** The twin marks 7 couplers broken. On the day, the device ran 68–69, 80–81, 106–107 and 139–155 at 2.0–3.4·10⁻³ and 31–32 at 3.7·10⁻². It has lost qubit 72 (and 71–72, 72–73) since 2025-02-26. One coupler the calibration calls good failed outright: 149–150, with calibrated CZ error 8.7·10⁻³, has pair success 0.27, 0.10 and 0.28 at d = 2, 8, 32, where a random pair gives 0.25. Its fit is unresolved (`mirror.unresolved_edges`).

#### A1: independence

| readout pair group | pairs | observed / independence-expected joint flips | ratio [exact Poisson CI] | pairs past Bonferroni 1 % | twins (§5.2) |
|---|---|---|---|---|---|
| neighbours | 176 | 458 / 440.9 | 1.04 [0.95, 1.14] | 0 | 0.97–1.25 |
| distance 2 | 244 | 550 / 576.8 | 0.95 [0.88, 1.04] | 0 | 0.85–1.00 |
| far, random sample | 176 | 653 / 690.5 | 0.95 [0.87, 1.02] | 0 | — |
| far, all | 11 670 | 29 196 / 29 149 | **1.002 [0.990, 1.013]** | 0 | 1.00–1.01 |

The strongest single pair is 41–110 at distance ≥ 3: 13 joint flips against 3.8 expected, p = 1.5·10⁻⁴. That is far above the Bonferroni line of 8.3·10⁻⁷ (12 090 pairs). State-dependent readout, Δ = e_u(neighbour prepared 1) − e_u(neighbour prepared 0) over 250 directed neighbour pairs, is −3.1 ± 3.1·10⁻⁴ for u prepared in 0 and −7.8 ± 3.6·10⁻⁴ for u prepared in 1 (± 1 SE). No pair has z > 4. That is a 2σ hint at most, and below 10⁻³ in size.

| failure-count dispersion D (1 = independent) | `ibm_fez` [95 % CI] | twins (§5.2) |
|---|---|---|
| readout, 6 circuits pooled per circuit | 1.005 [0.969, 1.039]; per circuit 0.96–1.04, 6/6 CIs cover 1 | 0.98–1.03 |
| RB, 8 circuits | 1.04 [1.00, 1.08]; per circuit 0.95–1.09, 1/8 CIs above 1 (m = 16, s1: 1.07 [1.01, 1.16]) | 0.96–1.05 |
| mirror blocks, d = 2, colours 0 / 1 / 2 | 1.02 [0.95, 1.10] / 1.13 [1.04, 1.20] / 1.07 [0.96, 1.16] | 0.82–1.16 over 36 circuits; 35/36 CIs cover 1 |
| mirror blocks, d = 8 | 1.15 [1.08, 1.22] / 1.11 [1.01, 1.21] / 1.13 [1.04, 1.23] | |
| mirror blocks, d = 32 | 1.22 [1.13, 1.33] / 1.24 [1.16, 1.34] / 1.30 [1.21, 1.43] | |

The readout census is independent at this resolution. Pooled over 11 670 far pairs, joint flips are 1.002 [0.990, 1.013] of the independence value. P(no flip) / Π(1 − p) is 1.03 [0.90, 1.15]. Neighbours are not enriched, and there is no burst signature.

Gate errors are not independent. In a single-colour mirror circuit no CZ connects one block to another, yet block failures cluster in the same shots in 7 of 9 circuits. The clustering grows with depth: the median D is 1.07 at d = 2, 1.13 at d = 8 and 1.24 at d = 32. The twins sit at 1 on the same circuits. RB is at the edge (1.04 [1.00, 1.08], rising to 1.07–1.09 at m = 64). A common cause across blocks needs crosstalk between neighbouring blocks, leakage, or noise correlated in time. This job cannot tell them apart; a block-pair version of the joint-flip test, by distance, would.

#### Spectators: idle and crosstalk error during a neighbour's CZ

A qubit with no CZ in a single-colour layer loses 1.32 [1.21, 1.51]·10⁻³ per layer. That is **8.6 [7.3, 9.8]·10⁻⁴ beyond its own RB error per Clifford** (111 qubits), 16× the twin's method floor of 5.4·10⁻⁵, and 4.9 [3.9, 6.2]× the twin's spectator error.

Part of the excess is plain idling that the twin's gate-only noise model leaves out. A layer lasts 0.09–0.11 µs on the device (transpiled durations): a CZ of 68 ns (88 ns on a few couplers) plus a 24 ns single-qubit slot. Unechoed relaxation over t = 68–86 ns under a random Clifford frame costs e ≈ t/(6 T1) + t/(3 T2). With the day's T1 = 122.6 µs and echo T2 = 86.6 µs, that is 3.5–4.5·10⁻⁴. The other ≈ 4–5·10⁻⁴ per layer is beyond any calibrated number: crosstalk from the neighbours' CZ (residual ZZ during the coupler pulse, drive crosstalk) or leakage. The quasi-static noise that shortens Ramsey T2* cannot supply it, because random Clifford layers average a static detuning to second order.

#### T1 and T2* against the calibration

The census's T1 matches the calibration's median exactly. Its per-qubit pattern does not (see A3 above).

The census's T2* is a Ramsey number: SX, τ, SX at τ = 5, 20, 80 µs, with no deliberate detuning, fitted on all 156 qubits at once. IBM's calibration T2 is a **Hahn-echo** T2. IBM's calibration data describe T2 as measured with a Hahn echo, and README §2 assumes echo.

The ratio T2*/T2 = 0.27 [0.24, 0.32] is expected in sign. The echo's π pulse refocuses every frequency offset that stays constant during one shot; Ramsey integrates it. Sources of such offsets include:

- TLS defects and charge-parity switching;
- detuning between the drive frame and the qubit frequency at the time of the job;
- static ZZ to neighbours, which in a whole-chip Ramsey are themselves in superposition.

Part of the size is the method's:

- 54 of 156 qubits have a non-monotone Ramsey signal (detuning aliasing), and 44 of them are among the 67 qubits whose T2* is unresolved;
- with three delays, a kHz-scale detuning makes decay out of an oscillation.

So 0.27 is a lower bound on T2*/T2 for the 89 resolved qubits, and a median over a selected subset. The twins return T2* = T2 (1.01–1.04) because their idle model *is* echo T2. Two consequences follow:

- every rehearsal on a twin, and every calibration-built model, dephases unechoed idles at the echo rate;
- the census's ≥ 5 µs delays do not resolve the decay shape at the 1–2 µs waits of mid-circuit measurement and feed-forward.

`--ramsey-quad` (3 more circuits, ≈ 1 QPU s) separates detuning from decay on a later day.

#### The witness: experiment 38's circuit on the day's best patch

| run | patch (bulk) | ⟨Z_b⟩ | − exact 0.2481 |
|---|---|---|---|
| **census day 1**, `ibm_fez` 2026-10-08, 1 000 shots, raw | 89 … 127 (107) | **0.268 ± 0.030** | **+0.020 ± 0.030** |
| same, readout-corrected with the day's e01 / e10 of qubit 107 | | 0.264 ± 0.031 | +0.016 ± 0.031 |
| frozen twin (`fake_fez`) on the same patch, 10 exact-expectation trajectories | 89 … 127 (107) | 0.009 ± 0.005 | −0.239 ± 0.005 |
| experiment 38, `ibm_fez` 2026-10-04, raw, 4 000 shots (38 §5.8) | 145 … 107 (127) | 0.211 ± 0.015 | −0.037 ± 0.015 |
| experiment 38, `ibm_fez` + XY4 DD, submitted 2026-10-04 19:05 UTC (10-05 +07) | (113) | 0.162 ± 0.016 | −0.086 ± 0.016 |
| experiment 38, `ibm_marrakesh`, submitted 2026-10-04 19:25 UTC (10-05 +07) | (11) | 0.193 ± 0.016 | −0.055 ± 0.016 |
| experiment 39, `ibm_fez` 2026-10-08, θ_h = 0.8, k = 20 on its 154-qubit graph (39 §5.9) | a different lattice (bulk 69) | 0.316 ± 0.015 | no exact value (note only) |

- **On ⟨Z_b⟩ the day's device is within 0.7 SE of exact.** It differs from experiment 38's raw `ibm_fez` run by +0.057 ± 0.034 (1.7σ). Patch, day, shots and compilation all differ: the census uses CZ + rz, experiment 38 rzz with extra X gates.
- **That closeness is not low noise.** The magnetisation *overshoots*: M = 0.290 ± 0.013 against the exact 0.240, which is +0.050, or 3.9 SE. Readout correction with the day's e01 / e10 leaves it at 0.288 (`witness.m_readout_corrected`). The bulk–edge correlator decays as usual: 0.322 ± 0.030 against 0.391.
- **A shift of every ⟨Z⟩ toward +1 is what T1 relaxation toward |0⟩ adds.** Over the 7.3 µs circuit it moves 1 − e^(−7.3/122.6) ≈ 6 % of the population; depolarisation pulls toward 0, and on ⟨Z_b⟩ the two nearly cancel. Experiment 38's runs retained only 37–43 % of M, so this patch, compiled this way, sits in a different balance. This is §5.8 of 38 again: one site is the most flattering observable.
- **Experiment 39 sees the same direction on the full chip.** Its magnetisation keeps 95–98 % of the exact value where its depolarising model predicted 86–90 %, and its Aer ablation attributes such extra retained signal to T1 relaxation toward |0…0⟩.
- **The twin's witness on this patch is not a noise prediction.** The 2025-02-26 snapshot marks coupler 106–107, which touches the bulk, as broken (error 1.0); the device ran it at 2.0·10⁻³. The bulk is then fully depolarised 20 times (23.4 Pauli errors per trajectory), and the twin reads 0.009 ± 0.005.
- **Twin − device, pooled.** Over this patch and experiment 38's three, twin − device is −0.124 ± 0.019 (z = −6.5). Without the day-1 patch it is −0.043 ± 0.024. The direction holds on 4 of 4 patches: the twin damps more than the device. The size is driven by the twin's stale broken-coupler markers, one on experiment 38's 2026-10-04 patch and one at the bulk here.

#### Bad qubits, and the per-role flip map

The readout list holds 41 qubits whose assignment error is above 2× the chip median of 0.0101 (`metrics.readout.bad_qubits_2x_median`). The calibration's own 2× list also has 41 qubits, and the two lists share 34. Grouped by the dominant flip direction, with each qubit's role in the census:

- W: on the witness patch;
- R: RB error per Clifford > 2× the median (15 qubits: 0 11 21 27 32 33 34 39 49 69 100 102 149 150 152);
- E: on a mirror edge > 2× the median (25 edges).

| dominant flip | qubits (role) |
|---|---|
| 1 → 0, e10 ≥ 2·e01 (decay during readout): 10 | 0 (R, E 0–1), 11 (R, E 10–11 11–12 11–18), 34 (R, E 33–34), 51, 53, 60, 72 (dead: e10 0.50), 90 (W), 102 (R, E 101–102 102–103), 126 (W, E 126–127) |
| 0 → 1, e01 ≥ 2·e10: 1 | 100 (R) |
| both within 2×: 30 | 1 (E), 3, 5, 15, 19, 31, 32 (R), 33 (R, E), 35, 41, 43, 45, 52, 55, 61, 63 (E), 65, 67 (E), 76, 81 (E), 83 (E), 87 (W), 99, 101 (E), 103 (E), 113, 131, 135, 149 (R, E), 153 |

- **Flagged by the census, not by the calibration:** 5, 15, 31, 34, 52, 90, 103. Among the 41, the census CI lies above 2× the calibrated value on 5, 11, 31, 34, 35, 41, 90 and 103. The worst cases:
  - qubit 5: e01 0.068 against 0.004;
  - qubit 41: e01 0.130 against 0.037;
  - qubit 90: e10 0.066 against 0.016.
- **Flagged by the calibration, fine on the day:** 13, 47, 93, 128, 140, 147, 155. Qubit 147's calibrated P(0|1) is 0.222; the census measures 0.008.
- **The witness patch carries three bad readout qubits** (87, 90, 126) and the bad edge 126–127, but not the bulk qubit.
- **Dead or failed:** qubit 72 (RB unresolved) and coupler 149–150 (unresolved).

#### What this means for every wave-2 rehearsal

The other hardware jobs of the day were submitted to the same device between 08:13 and 08:57 UTC, within 25 minutes of the census. Two calibration snapshots were involved: 39–42, 46 and 47 were built on the snapshot of 07:22 UTC, while 44, 45, 48, 49 and the census used the one of 08:06 UTC. `scripts/wave2_overlay.py` reads the census on exactly the physical qubits each job used, and on the census couplers with both ends in that set. Ratios are medians over those qubits or edges, against the 08:06 calibration and against the `fake_fez` pseudo-day.

| experiment (job) | qubits / edges | RB / calibration | CZ layer / calibration | RB / twin | CZ layer / twin | T2* / echo T2 | bad readout in set |
|---|---|---|---|---|---|---|---|
| 39 kicked Ising, 154 q (`db3l144vf2bc73ctclkg`) | 154 / 171 | 1.65 [1.51, 1.82] | 1.29 [1.21, 1.41] | 2.11 [1.77, 2.50] | 0.98 [0.93, 1.09] | 0.27 [0.24, 0.32] | 39 |
| 40 dynamic GHZ (`db3l194vf2bc73ctclpg`) | 101 / 100 | 1.64 [1.46, 1.82] | 1.32 [1.19, 1.42] | 2.33 [1.78, 2.85] | 0.99 [0.93, 1.12] | 0.27 [0.25, 0.33] | 25 |
| 41 QEC memory (`db3l1esvf2bc73ctclvg`, rejected, 0 s) | 25 / 24 | 1.53 [1.25, 2.12] | 1.41 [1.15, 1.54] | 1.43 [1.09, 2.34] | 1.03 [0.87, 1.25] | 0.25 [0.21, 0.33] | 1 |
| 42 holographic MPS (`db3l1jsvf2bc73ctcm60`) | 104 / 102 | 1.56 [1.45, 1.82] | 1.35 [1.25, 1.43] | 2.23 [1.77, 2.77] | 0.97 [0.92, 1.11] | 0.30 [0.25, 0.40] | 27 |
| 46 verifiable RCS (`db3l1qslf4us73c1h0sg`) | 99 / 102 | 1.58 [1.46, 1.81] | 1.36 [1.26, 1.44] | 2.19 [1.74, 2.78] | 0.97 [0.92, 1.09] | 0.30 [0.25, 0.35] | 21 |
| 47 QAOA, fractional and CZ jobs (same qubits) | 112 / 118 | 1.65 [1.51, 1.81] | 1.38 [1.26, 1.45] | 2.22 [1.81, 2.85] | 1.01 [0.93, 1.15] | 0.28 [0.23, 0.33] | 24 |
| 44 SQD LUCJ (`db3ll2svf2bc73ctdesg`) | 48 / 52 | 1.55 [1.41, 1.83] | 1.40 [1.17, 1.50] | 2.03 [1.43, 2.37] | 1.00 [0.90, 1.17] | 0.24 [0.19, 0.28] | 6 |
| 45 Krylov QD (`db3ll7imb58s73880ej0`) | 52 / 52 | 1.58 [1.36, 1.76] | 1.45 [1.31, 1.64] | 1.92 [1.36, 2.37] | 1.03 [0.95, 1.25] | 0.24 [0.19, 0.28] | 3 |
| 48 mitigation, raw / TREX / ZNE (same qubits) | 100 / 109 | 1.65 [1.49, 1.83] | 1.32 [1.26, 1.48] | 1.92 [1.61, 2.33] | 1.01 [0.94, 1.17] | 0.25 [0.21, 0.31] | 19 |
| 49 Clifford MIPT (`db3llrsvf2bc73ctdgdg`) | 40 / 39 | 1.61 [1.19, 2.11] | 1.33 [1.15, 1.43] | 1.95 [1.39, 2.50] | 1.03 [0.90, 1.22] | 0.25 [0.21, 0.35] | 5 |

- **Every prediction built from the live calibration under-predicts gate error.** On every job's qubits the single-qubit error was 1.5–1.7× and the CZ-layer error 1.3–1.45× the calibration; no lower CI bound is below 1.15. That covers 39's live calibration model, 40's Stim model, 42's calibration model, 46's digital error model and 47's `ibm_fez` model. Two experiments have since measured that direction on their own observables:
  - 39's plaquettes decay with λ = 1.11–1.13 against its live model;
  - 40's fidelities fall 10–21 SE below its calibration model at n ≤ 32.

  Those sections' "device vs calibration model" gaps should be read against these factors.
- **Every `fake:fez` rehearsal had the CZ-layer error right by cancellation and everything else optimistic.** The CZ-layer ratio is 0.97–1.03, every CI covering 1. Against that:
  - the single-qubit error was 1.4–2.3× the twin's;
  - spectators had no excess error in the twin (its 5·10⁻⁵ method floor), against 8.6·10⁻⁴ per layer on the device;
  - idle dephasing in the twin runs at echo T2, while the Ramsey T2* on every job's qubits is 0.24–0.30× of it. This matters for the jobs whose circuits wait unechoed (mid-circuit measurement, reset and feed-forward in 40, 41, 42 and 49).
- **Readout calibration is fine on average, but the bad-readout qubits sit in every large job.** That is 19–39 per job for 39, 40, 42, 46, 47 and 48, and 7 of the 41 were not flagged by the calibration. Readout mitigation built from the calibration matrices inherits those 7.

#### How day 1 feeds the 28-day plan

Day 1 fixes the baselines a drift series is read against: the chip-median ratios (1.67, 1.29, 1.00, 1.00 / 1.02, 0.27) and the per-unit agreement with the calibration (ρ 0.39, 0.46, 0.83 / 0.73, 0.31, 0.19). `aggregate.json → drift.ibm_fez` reports "fewer than 2 days" today. From day 2 on it adds the following:

- **Per-day medians.** Is 1.67× / 1.29× a fixed offset of simultaneous whole-chip operation, or does it move with the calibration?
- **Rank stability between consecutive days, and Δcensus vs Δcalibration.** A T1 ρ of 0.31 means one of two things:
  - the calibration lags the device: the census's day-to-day ρ is then high while Δcensus does not track Δcalibration;
  - the per-qubit T1 fluctuates within hours: both correlations are then low.

  The twin ceilings in §5.4 (0.98 / 0.92 / 0.72 for readout / mirror / RB at 200 shots) say what perfect tracking looks like.
- **Per-qubit and per-edge CV against the calibration's own CV, and the class changers.** Qubits like 5, 41, 90 and 147, whose readout moved after the calibration, and TLS-induced T1 drops show up there.
- **The witness and the mirror-block D, day by day.** The question is whether D > 1 at d ≥ 8 is permanent.

The daily command stays `scripts/qpu_daily.sh --submit` (cron entry in `scripts/HARDWARE.md`).

The budget is now the constraint. 129 s are left, and nothing ages out of the rolling 28-day usage window before 2026-11-01, because every second used so far was spent from 2026-10-04 on.

- At 11 s per day with `QPU_RESERVE_S` = 60, the script submits on 6 more days and then stops itself.
- `QPU_SHOTS=500` every other day (≈ 5.6 s per run, about 62 s up to 2026-10-30) keeps a series going until the experiment-38 and earlier jobs of 2026-10-04/05 free their seconds. The cron entry would become `15 6 */2 * *`.
- The 180-minute opt-in removes the constraint.

## 6. Discussion & limitations

**What this is.** A characterisation of a device, and a test of the twin's three assumptions: independent (A1), Markovian (A2) and calibration-accurate (A3) noise. It runs no algorithm, and nothing in it is an advantage claim. Every ideal outcome in the census is classically exact:

- RB, readout and idle circuits are product circuits, exact at any width;
- the mirror circuits are Clifford, and Stim does all 19 in 0.49 s at 156 qubits;
- the witness has 21 qubits, and experiment 38 holds its statevector value.

The device is the only source of the *noise* numbers. Each of those has a referee that someone else measured or that follows from a stated null: IBM's calibration of the same day, the independence null with its exact Poisson / bootstrap distribution, Stim's targets, and experiment 38's exact value. Before the first device day, every estimator had been checked on four twins where its truth is known (§5.2). So a device number that leaves the twin's CI band is a statement about the device, not about the estimator. That is the guard against docs/04 artefact 12 (a number nobody can check certifies nothing).

**What day 1 says about the three assumptions (§5.6).** One day is one calibration and one job, so nothing here is a statement about drift.

- **A3, calibration accuracy.**
  - It holds for readout and T1 on the chip median (1.00–1.02).
  - It fails per qubit: T1 has ρ 0.31 [0.17, 0.46] against 0.91–0.95 on the twins, and 7 readout outliers were not flagged by the calibration.
  - It fails for gates even on the median: single-qubit error is 1.67 [1.51, 1.82]× and the CZ layer 1.29 [1.21, 1.40]× the calibration.
- **A1, independence.**
  - It holds for readout: far-pair joint flips are 1.002 [0.990, 1.013] of independence, and D = 1.005 [0.969, 1.039].
  - It fails for CZ layers: mirror-block D is 1.02–1.30, with 7 of 9 CIs above 1, and the spectator excess is 8.6 [7.3, 9.8]·10⁻⁴ per layer.
- **A2, Markovian noise.** Ramsey T2* is 0.27 [0.24, 0.32]× the echo T2, as low-frequency noise predicts. Part of that is the method's (detuning aliasing), and `--ramsey-quad` can separate the two.

The frozen twin compounds this. It is right on CZ layers by cancellation, 2× optimistic on single-qubit gates, 3.5× optimistic on dephasing, and has no spectator error. A rehearsal on it therefore under-predicts every error except the CZ layer's. A model built from the day's calibration under-predicts the CZ layer too (§5.6, wave-2 table).

**What the census cannot see, or sees badly.**

- *Coherent errors.* A forward half followed by its exact inverse echoes much of a coherent error away. One random Pauli layer in the middle randomises only part of it, unlike Proctor et al.'s per-layer Pauli frames. So mirror infidelities are lower bounds on coherent error.
- *Leakage* counts as error without being identified.
- *RB precision.* The lengths m ≤ 64 resolve an EPC of 2·10⁻⁴ only through a ≈ 3 % decay. Per qubit that is ±15–30 % at 1 000 shots; chip medians are sharp. `--full` adds m = 256.
- *T1 and T2.* With three delays of at most 80 µs, T1 ≳ 400 µs is poorly constrained (wide CI, sometimes unresolved). Ramsey without a deliberate detuning gives an *apparent* T2*, a lower bound, because detuning aliases into the decay. `--ramsey-quad` removes that for 3 extra circuits. On day 1, 67 of 156 qubits' T2* were unresolved and 54 had a non-monotone signal.
- *Statistical power.* At 1 000 shots and readout error ≈ 1 %, one pair gets < 1 expected joint flip per day, so single-pair correlation tests have little power. The grouped ratios (176 neighbour pairs, ≈ 12 000 far pairs) and multi-day pooling are what carry the test. Likewise, P(all blocks right) is testable only at d = 2, where 20–40 all-correct shots are expected at 1 000 shots. At 200 shots, in the rehearsal, it is noise.
- *Where correlated failures come from.* The block dispersion D shows that failures cluster, but not which blocks share them. A block-pair joint-failure test by graph distance, the analogue of the readout test, would localise crosstalk. It is not in the analysis yet.
- *The all-colour cycles* give per-qubit numbers only (§5.2). They are the ≈ 0.7 QPU s of the job (2 circuits) that one could cut first.

**What the twin rehearsal approximates.**

- The product circuits are exact for the twin.
- The mirror circuits use the Pauli twirl of the twin's channels. It drops the non-unital part of amplitude damping, which is the source of the 5·10⁻⁵ spectator floor.
- The witness uses Pauli trajectories (10 per patch for the prediction), whose spread limits the twin's witness value to ±0.03–0.06.
- None of this touches the device job; it only sets the twin's numbers.

**Budget and storage.** Day 1 cost 11 QPU s, as estimated. 11.2 QPU s per day is 52 % of the 600 s Open Plan window, so a daily census crowds out the other hardware-only experiments (39–49).

- On 2026-10-08 the wave-2 jobs left 129 s of the window (§5.6).
- At 1 000 shots the daily script submits on 6 more days, then stops at its 60 s reserve.
- No usage ages out of the rolling window before 2026-11-01.
- `QPU_SHOTS=500` every other day (≈ 62 s up to 2026-10-30) keeps a series alive in this window. The 180-minute yearly opt-in covers the full plan.

Day 1's record is 5.4 MB, because most 156-bit outcomes are unique. `aggregate.py` reads gzipped records.

**What "drift" will and will not mean.** The pseudo-days are four different devices, so §5.4 is a code path, not a result. On real days the census separates three kinds of change:

- device changes that the calibration tracks: Δmeasured correlates with Δcalibration, as on the twin (ρ 0.5–0.98 at 200 shots);
- device changes that it does not track, such as TLS-induced T1 drops between calibrations, with T1 fluctuations of tens of percent expected from Klimov et al. and Carroll et al.;
- changes of setup: the couplers IBM marks as broken (left out of the CZ layers), and the witness patch, which the census re-picks from each day's calibration. The record stores both.

**The finding that does not need the device.** The frozen twins that every earlier hardware run in the repo was rehearsed on report CZ errors 1.21–2.25× above the device's own calibration at run time. On one of experiment 38's patches the fez twin has a broken coupler that worked on the device. The twins' witness predictions sit 0.043 ± 0.024 *below* what the device measured. So the repo's earlier "device vs fake:fez" comparisons were made against a pessimistic snapshot that was 19 months old (fake_fez and fake_marrakesh carry the calibration of 2025-02-26; the runs were on 2026-10-04/05). The census turns that from a 6-record observation into a per-qubit, per-day measurement. Two of the four stock twins also have defects (kingston: no idle relaxation; fez: a crash on a delay on qubit 87), which any experiment rehearsing delays on them would inherit.

Day 1 (§5.6) refines the CZ part. The device itself runs CZ layers 1.29× above its own calibration, so on that day the stale twin's CZ-layer error matches the device: 0.98 [0.93, 1.10]. The twin's pessimism on CZ and the calibration's optimism cancel. The twin's single-qubit, dephasing and spectator errors stay optimistic. The witness gap now points the same way on 4 of 4 patches; on the day-1 patch it is inflated by a coupler the twin calls broken next to the bulk qubit.

## 7. Reproduce

```bash
cd experiments/43-chip-noise-census-drift
uv sync
uv run pytest -q                       # 25 tests, 43–57 s on a loaded laptop
uv run python run.py --quick           # 1 pseudo-day (fake:fez), 100 shots → results/quick/, 1–1.5 min
uv run python run.py                   # 4 pseudo-days × 200 shots + twin witness → results/, 873 s on a loaded laptop
uv run python scripts/hardware_run_ibm.py --backend fake:fez   # dry run only
uv run python scripts/aggregate.py     # re-aggregate whatever records are in results/hardware/ (≈ 6 s)
uv run python scripts/wave2_overlay.py # census of the day on the qubits of experiments 39–49 → results/wave2_overlay.json (≈ 2 s)
uv run python scripts/twin_witness_day.py results/hardware/exp43-noise-census_ibm_fez_<JOB>.json   # twin's witness on the day's patch, ≈ 40–160 s
scripts/qpu_daily.sh [--submit]        # the owner's daily routine (scripts/HARDWARE.md)
```

## References

- Knill, E. et al. Randomized benchmarking of quantum gates. PRA 77, 012307 (2008). arXiv:0707.0963.
- Magesan, E., Gambetta, J. M. & Emerson, J. Scalable and robust randomized benchmarking of quantum processes. PRL 106, 180504 (2011). arXiv:1009.3639.
- Gambetta, J. M. et al. Characterization of addressability by simultaneous randomized benchmarking. PRL 109, 240504 (2012). arXiv:1204.6308.
- Proctor, T. et al. Measuring the capabilities of quantum computers. Nature Physics 18, 75 (2022). arXiv:2008.11294.
- Proctor, T. et al. Scalable randomized benchmarking of quantum computers using mirror circuits. PRL 129, 150502 (2022). arXiv:2112.09853.
- McKay, D. C. et al. Benchmarking quantum processor performance at scale. arXiv:2311.05933 (2023).
- Bravyi, S. et al. Mitigating measurement errors in multiqubit experiments. PRA 103, 042605 (2021). arXiv:2006.14044.
- Sarovar, M. et al. Detecting crosstalk errors in quantum information processors. Quantum 4, 321 (2020). arXiv:1908.09855.
- McEwen, M. et al. Resolving catastrophic error bursts from cosmic rays in large arrays of superconducting qubits. Nature Physics 18, 107 (2022). arXiv:2104.05219.
- Klimov, P. V. et al. Fluctuations of energy-relaxation times in superconducting qubits. PRL 121, 090502 (2018). arXiv:1809.01043.
- Carroll, M. et al. Dynamics of superconducting qubit relaxation times. npj Quantum Information 8, 132 (2022). arXiv:2105.15201.
- Proctor, T. et al. Detecting and tracking drift in quantum information processors. Nature Communications 11, 5396 (2020). arXiv:1907.13608.
- Geller, M. R. & Zhou, Z. Efficient error models for fault-tolerant architectures and the Pauli twirling approximation. PRA 88, 012314 (2013). arXiv:1305.2021.
- Gidney, C. Stim: a fast stabilizer circuit simulator. Quantum 5, 497 (2021). arXiv:2103.02202.
- Kim, Y. et al. Evidence for the utility of quantum computing before fault tolerance. Nature 618, 500 (2023).
- This repository: experiment 38 (kicked-Ising witness, exact values, hardware runs), experiments 16/34/36/37 (earlier hardware runs), `qcore.hwjob` (harness), docs/05 §5 (catalogue row 43).
