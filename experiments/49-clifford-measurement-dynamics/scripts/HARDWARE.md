# Experiment 49 on IBM hardware: Clifford measurement-induced dynamics on a SWAP-free chain

`scripts/hardware_run_ibm.py` (harness `qcore.hwjob`; plan and analysis in `src/clifford_mipt/hw.py`, shared with
`run.py`) runs random single-qubit-Clifford + CZ brickworks on a chain of n physical qubits. After each layer, each
qubit is measured in Z with probability p, without reset; the measured set is drawn once per circuit and fixed in it.
Outcomes go into one classical register per layer (`m1` … `mT`, empty layers have none). The final Z readout of all
qubits goes into register `fin` (= `meta["final_register"]`).

**Default job.** n ∈ {20, 40} × p ∈ {0, 0.1, 0.3} × T ∈ {4, 8, 16}, one realisation each: 18 dynamic circuits ×
4 000 shots in one SamplerV2 job.

**Estimate.** 71 QPU s with `meta["cost_factor"] = 1 + 0.3 × (number of mid-circuit measurement layers)`, i.e.
Σ cost factor = 50.4 × 1.4 s. That factor is an assumption, not a measurement. No QPU-time figure for mid-circuit
measurement layers exists in this repository yet. A layer adds ≈ 3 µs to a shot that costs ≈ 350 µs (1.4 s / 4 000),
so the real cost is probably closer to 18 × 1.4 s × 1.1 ≈ 28 s. Read the `quantum_seconds` of the record after the
run and correct the factor.

**--full.** p ∈ {0, 0.05, 0.1, 0.2, 0.3, 0.5}, two realisations: 72 circuits ≈ 323 QPU s by the same conservative
factor (≈ 72 × 1.4 s × 1.1 ≈ 110 s if a measurement layer costs what its duration says). Do not run it in the free tier until the default job has measured the real cost.

## The chain

The chain is built at build time from `backend.coupling_map` and `backend.target` (`clifford_mipt.device.choose_chain`):

1. Drop outlier qubits (readout > max(3 × median, 3 %), T1 < ⅓ median) and outlier couplers (CZ error
   > max(3 × median, 2 %), or reported broken). Relax the thresholds level by level only until a 40-qubit path survives.
2. Find the longest path of what is left (branch-and-bound DFS of experiment 16).
3. Keep the 40-qubit window with the lowest summed error score: readout + 2 e_sx + idle error of one measurement
   layer per qubit, plus CZ error per bond.

The n = 20 circuits sit on the centred 20 qubits of that window. The circuits are written directly on those physical
qubits as full-width `QuantumCircuit`s, so the harness pins the trivial layout and refuses SWAPs.

On `fake:fez` the strict level leaves a 32-qubit path. Level 1 is used: 9 qubits dropped (8 readout outliers
5–11 %, qubit 87 with T1 = 27 µs) and 10 couplers (7 reported broken, 3 with 3.3–5 % error). The longest clean path
is 53 qubits (search exhausted, 5 918 DFS expansions, 0.07 s). The chain is
`75 59 55 54 53 39 33 34 35 19 15 14 13 12 11 18 31 30 29 38 49 48 47 46 45 37 25 26 27 17 7 6 5 4 3 16 23 22 21 36`.
Its calibration medians are:

| n | readout | P(1\|0) / P(0\|1) | CZ | CZ max | sx | T1 / T2 (µs) | idle error per measurement layer (3.06 µs) |
|---|---|---|---|---|---|---|---|
| 40 | 0.0073 | 0.0039 / 0.0093 | 0.0040 | 0.0149 | 2.4e-4 | 157 / 112 | 0.018 |
| 20 | 0.0084 | 0.0056 / 0.0105 | 0.0040 | 0.0144 | 2.3e-4 | 155 / 88 | 0.023 |

## Dry run (`fake:fez`, opt-level 3)

| labels (n, p, T) | 2q (CZ) | 2q depth* | swaps | qubits | mid-circuit measurements | measurement layers | cost factor |
|---|---|---|---|---|---|---|---|
| n20_p0.00_T4 / T8 / T16 | 38 / 76 / 152 | 4 / 8 / 16 | 0 | 20 | 0 | 0 | 1.0 |
| n20_p0.10_T4 / T8 / T16 | 38 / 76 / 152 | 4 / 8 / 16 | 0 | 20 | 4 / 16 / 33 | 3 / 7 / 14 | 1.9 / 3.1 / 5.2 |
| n20_p0.30_T4 / T8 / T16 | 38 / 76 / 152 | 4 / 8 / 16 | 0 | 20 | 13 / 37 / 96 | 4 / 8 / 16 | 2.2 / 3.4 / 5.8 |
| n40_p0.00_T4 / T8 / T16 | 78 / 156 / 312 | 4 / 8 / 16 | 0 | 40 | 0 | 0 | 1.0 |
| n40_p0.10_T4 / T8 / T16 | 78 / 156 / 312 | 4 / 8 / 16 | 0 | 40 | 15 / 34 / 68 | 4 / 8 / 16 | 2.2 / 3.4 / 5.8 |
| n40_p0.30_T4 / T8 / T16 | 78 / 156 / 312 | 4 / 8 / 16 | 0 | 40 | 50 / 96 / 182 | 4 / 8 / 16 | 2.2 / 3.4 / 5.8 |

\* The harness's `depth_2q` ignores control-flow boxes; these circuits have none.

The ISA two-qubit count equals the logical count (no routing). The target's duration estimate is 2–3 µs for p = 0
and 7–29 µs with mid-circuit layers. Record: `results/hardware/exp49-clifford-mipt_dry_run.json`.

## Metrics (`metrics` in the record) and how to read them

Every distinct joint string (`item.joint`: registers in declaration order, each qubit-ordered) is replayed through the
ideal circuit in Stim. Each random mid-circuit outcome is forced to the recorded value. The replay runs in compiled
affine form, which the tests check shot by shot against `stim.TableauSimulator.postselect_z` and a numpy statevector.

- `per_circuit[*].det_final`: deterministic final bits, i.e. final qubits whose Z the recorded mid-circuit outcomes
  fix.
  - `accuracy` (Wilson interval over bits, plus `shot_se`, the honest error bar because bits of one shot are
    correlated) and `p_all_right`.
  - `by_kind`: const / copy of one earlier outcome / parity of ≥ 2 outcomes. Most bits are copies. Copies of the
    last layer are back-to-back re-measurements, a direct non-QND + readout probe.
  - `model.det_final_accuracy` and `model.z_det_final` give the calibration model's prediction and the device's
    distance from it in shot SEs.
- `per_circuit[*].mid_inconsistent`: recorded mid-circuit outcomes that the ideal circuit forbids given the earlier
  record (`by_layer`, with the model's expectation `model_k`). Pooled over circuits in `by_p_layer`.
- `per_circuit[*].p_record_consistent` / `p_final_in_support`: the probability that the whole record, or the final
  string, lies in the ideal support. Compare with the uniform-sampler value `*_uniform` = 2^-(#constraints).
- `per_circuit[*].uniformity`: χ² of the random positions' marginals against ½ and against the readout-asymmetry
  model (`chi2_vs_model`, `mean_p1_model`). Pauli noise cannot bias a fair outcome. A χ²/dof well above 1 *after* the
  asymmetry correction points to T1 decay during the circuit or to leakage.
- `age_decay[p]`: deterministic-bit error against the age of the bit (layers back to the oldest outcome it depends
  on). `fit.err_per_layer` is e in 1 − 2ε = A(1 − 2e)^age (the **deterministic-bit error per layer vs p**).
- `fit`: three noise scales λ = (gate, idle, readout) fitted to all detectors (determined mid-circuit outcomes +
  deterministic final bits) through the per-class Stim detector error models of the ISA circuits. 95 % intervals
  come from a shot bootstrap. `implied` = λ × calibrated per-qubit error per CZ layer (`gate_layer`), per spectator
  per measurement layer (`meas_layer_idle`, model: t_meas + 1.5 µs of T1/T2 decay) and per readout.
  **`implied.ratio_meas_over_gate` with `implied_ci95` and `measurement_layers_cost_more` answer the headline
  question.**
- `headline[p]`: pooled deterministic-bit error with the model's expectation, by kind, mid-circuit inconsistency
  rate, and the age-fit error per layer.

## Rehearsal on fake:fez

The rehearsal is local, free and seeded, and takes 11 s. `--submit` on a fake backend installs
`clifford_mipt.noise.StimLocalSampler` as `local_sampler`. It converts the ISA circuit to Stim with the calibration
noise model. Single-qubit runs are merged and split as Clifford · rz(φ), because the transpiler moves rz through CZs
and leaves non-Clifford angles inside runs. Readout flips are the calibrated asymmetric assignment flips. Each
register is returned as a BitArray. Aer's automatic method cannot run 40 noisy qubits, and its stabilizer method
cannot take the fake backend's thermal relaxation. Because the sampler shares the noise model with the predictions,
the rehearsal checks the plumbing (layout, transpilation, registers, joint bookkeeping, replay, fit), not the model.
An independent check of the conversion against Aer's stabilizer method is in `tests/test_device_noise.py`.

Results (record `results/hardware/exp49-clifford-mipt_fake_fez_local.json`):

- **Per circuit.** Deterministic-bit accuracy is 0.908–0.985, within |z| ≤ 1.7 of the model on all 13 circuits that
  have deterministic bits.
- **Pooled deterministic-bit error** (prediction in brackets): 0.0623 [0.0629] at p = 0.1 and 0.0642 [0.0643] at
  p = 0.3. Copies 0.040 / 0.034, parities 0.29 / 0.19.
- **Mid-circuit inconsistencies:** 0.051 [0.051] at p = 0.1, 0.084 [0.085] at p = 0.3.
- **Error per layer from the age fit:** 0.0201 at p = 0.1 and 0.0230 at p = 0.3.
- **Fit:** λ_gate = 1.015 [0.953, 1.091], λ_idle = 0.987 [0.961, 1.008], λ_readout = 0.991 [0.972, 1.009]. This
  is the closure test: the truth is 1, 1, 1. The implied per-qubit error is 5.2 × 10⁻³ per CZ layer and 0.028 per
  measurement layer, a ratio of 5.4 [5.0, 5.8]. So the model's answer is that measurement layers cost about 5× a CZ
  layer: T1/T2 decay of the spectators during 3 µs, ≈ 63 % of it pure dephasing.
- **Uniformity:** χ²/dof against ½ is 1.1–2.2, because of the asymmetric readout. Against the readout model it is
  0.7–1.2.

## Commands (in `experiments/49-clifford-measurement-dynamics`)

`--job` needs the same `--n/--p/--T/--reals/--circuit-seed` as `--submit`. It reads the submitted chain from the
pending record; without that record, pass `--chain` with the 40 qubits printed at submission.

```bash
uv run python scripts/hardware_run_ibm.py --backend fake:fez                       # dry run -> results/hardware/exp49-clifford-mipt_dry_run.json
uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit              # Stim rehearsal (11 s) -> *_fake_fez_local.json
export QISKIT_IBM_TOKEN=...            # IBM Cloud API key; optional QISKIT_IBM_INSTANCE=<CRN>
uv run python scripts/hardware_run_ibm.py --backend ibm_fez                        # real-device dry run (chain from today's calibration)
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait     # -> results/hardware/exp49-clifford-mipt_pending_<JOB>.json
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --job <JOB>            # read-only fetch + analysis -> exp49-clifford-mipt_ibm_fez_<JOB>.json
```

Do not combine with `--dd` or `--twirl`. Neither was verified with these mid-circuit measurements, and the Stim
rehearsal refuses them.

## Outcome (`ibm_fez`, job `db3llrsvf2bc73ctdgdg`, 2026-10-08)

- **Job.** The default plan (18 dynamic circuits × 4 000 shots, one SamplerV2 job, opt-level 3, seed 0, no DD, no
  twirling). Submitted 08:57 UTC with `--submit --no-wait` (pending record
  `results/hardware/exp49-clifford-mipt_pending_db3llrsvf2bc73ctdgdg.json`). Collected 14:08 UTC with `--job`
  (record `results/hardware/exp49-clifford-mipt_ibm_fez_db3llrsvf2bc73ctdgdg.json`). All 18 circuits ran SWAP-free on
  the chain built at submission; the ISA op counts are in the record.
- **QPU time.** `quantum_seconds` = **22 s**, i.e. 1.22 s per 4 000-shot circuit. The harness estimate was 70.6 s
  (Σ cost factor 50.4 × 1.4 s); the duration estimate was ≈ 28 s. So 0–16 mid-circuit measurement layers cost nothing
  measurable at this size, and `--cost-per-meas-layer 0` is the right setting for later estimates (the `--full` plan
  then estimates 72 × 1.4 s ≈ 101 s, or ≈ 88 s at this job's 1.22 s per circuit).
- **Usage.** 325 s of the 600 s monthly allowance were consumed at submission. At collection 471 s were consumed and
  129 s remained; the difference includes other jobs submitted in between.
- **Chain** (outlier level 1; level 0 left a 25-qubit longest path; 13 qubits dropped for readout 5.2–30.5 %, 8
  couplers dropped, 4 of them reported broken; longest clean path ≥ 71, search budget 20 006 expansions, not
  exhausted): `9 8 7 6 5 4 3 16 23 24 25 37 45 46 47 48 49 50 51 58 71 70 69 78 89 88 87 97 107 106 105 117 125 124
  123 136 143 142 141 140`. The n = 20 circuits used its centre, `25 37 45 46 47 48 49 50 51 58 71 70 69 78 89 88 87
  97 107 106`.
- **Calibration at submission** (backend `last_update` 2026-10-08 15:06:49 +07:00 = 08:06 UTC, the cycle experiment 40
  also ran under):

  | n | readout median (max) | P(1\|0) / P(0\|1) | CZ median (max) | sx | T1 / T2 (µs) | t_meas | idle error per measurement layer (3.16 µs) |
  |---|---|---|---|---|---|---|---|
  | 40 | 0.0079 (0.032) | 0.0045 / 0.0115 | 0.0026 (0.0083) | 3.4e-4 | 124 / 84 | 1.66 µs | 0.027 |
  | 20 | 0.0085 (0.032) | 0.0051 / 0.0127 | 0.0026 (0.0066) | 3.7e-4 | 118 / 79 | 1.66 µs | 0.029 |

  Shortest T2 on the chain: qubit 46 (15 µs), 8 (25 µs), 49 and 107 (29 µs).
- **Calibration at collection** (`last_update` 20:47:10 +07:00 = 13:47 UTC). Only readout had been re-measured;
  T1, T2, sx, CZ and t_meas are identical to the submission snapshot. Qubit 23 (chain position 8, n = 40 only) read
  0.244 (P(1|0) 0.352) against 0.010 at submission. The device data show that this spike is not what the job saw:
  qubit 23's fair final bits have P(1) = 0.491 (submission model 0.490, collection model 0.609), and its one
  deterministic copy bit (n40_p0.30_T4) flipped 1.35 % of the time, where the record's fit predicts 27 %. The record's
  `metrics` were computed with the collection-time calibration (`--job` reads the live backend).
  `scripts/reanalyse_hardware.py` repeats the analysis offline with the submission-time calibration stored in the
  pending record; README §5.7 reports both.
- **Offline re-analysis** (no IBM access): `uv run python scripts/reanalyse_hardware.py` rebuilds the 18 ISA circuits
  on `fake:fez` with the target's sx / x / cz / measure errors set to the record's calibration (op counts equal the
  record's for all 18), reproduces the record's `metrics` exactly (max |Δ| = 0), and writes
  `results/hardware/reanalysis_db3llrsvf2bc73ctdgdg.json`. `uv run python run.py --replot` redraws
  `results/predictions_rehearsal.png` with the device row.
