# Experiment 44 on IBM hardware: SQD samples of LUCJ circuits for N₂ at 32 and 20 qubits

`scripts/hardware_run_ibm.py` uses the harness `qcore.hwjob` and submits the circuits `run.py` builds (`sqd_chemistry.circuits.build_device_circuit`). Each circuit prepares |HF⟩, applies a LUCJ layer from that system's CCSD t1/t2 amplitudes in the heavy-hex zig-zag pattern, and measures the 2N spin-orbital qubits (register `orb`) and the bridge ancillas (register `anc`).

The α–β terms sit on orbitals p = 0, 4, 8 (and 12 if the live coupling map holds it). Each one is compiled through its bridge ancilla with an exact parity construction (4 CZ, ancilla back in |0⟩) instead of SWAPs. The physical qubits are chosen at build time from `backend.target`: a depth-first ladder embedding weighted by the CZ count and calibration error of every coupler it uses. The circuit is handed in full-width, the harness pins that layout and refuses any SWAP. The circuit label carries the α–β pairs, e.g. `N2_16o_eq_r1_ab0-4-8`.

**Default job** = `16o_eq` (N₂ at 1.0977 Å, (10e,16o), 32 data qubits), `16o_str` (1.5 Å) and `10o_eq` ((10e,10o), 20 data qubits), 75 000 shots each. The harness uses one shot count per job, and 75 000 × 3 matches the ≈ 80 QPU-s budget. **Estimate: 3 × 1.4 s × 75 000/4 000 ≈ 79 QPU s.**

`--full` uses 2 LUCJ repetitions, adds `10o_str`, and takes 100 000 shots each (the backends' `max_shots`). **Estimate ≈ 140 QPU s.**

## Dry run (`fake:fez`, opt-level 3)

| label | data + ancilla qubits | 2q gates (CZ) | logical 2q | 2q depth | swaps | est. duration |
|---|---|---|---|---|---|---|
| N2_16o_eq_r1_ab0-4-8 | 32 + 3 | 700 | 372 | 64 | 0 | 9.4 µs |
| N2_16o_str_r1_ab0-4-8 | 32 + 3 | 700 | 372 | 64 | 0 | 9.3 µs |
| N2_10o_eq_r1_ab0-4-8 | 20 + 3 | 260 | 146 | 40 | 0 | 6.6 µs |
| `--full`: N2_16o_eq_r2_ab0-4-8, _str_ | 32 + 3 | 1 220 | 654 | 104 | 0 | 13.9 µs |
| `--full`: N2_10o_eq_r2_ab0-4-8 / _str_ | 20 + 3 | 472 / 506 | 266 | 68 / 73 | 0 | 9.8 / 10.4 µs |

"Logical 2q" counts the Givens rotations (`xx_plus_yy`, 2 CZ each after synthesis), the neighbour CPhases (2 CZ), and the 4 CX of each ancilla-mediated α–β term. Opt-level 3 merges some of them.

Layout on fake_fez (live calibration snapshot of 2025-02-26 in the fake):

- 32-qubit circuits: α on 53 52 51 58 71 70 69 78 89 88 87 86 85 84 83 96, β on 55 59 75 74 73 79 93 92 91 98 111 110 109 108 107 97, ancillas 54 (p = 0), 72 (p = 4), 90 (p = 8). That is 35 qubits with median readout error 7.6·10⁻³.
- 20-qubit circuit: α on 107 97 87 88 89 78 69 70 71 58, β on 109 110 111 98 91 92 93 79 73 74, ancillas 108, 90, 72.

The spin lines zig-zag through bridge qubits rather than along rows. The fourth α–β pair (12, 12) does not embed on fake_fez, because of the couplers fake_fez marks broken (error 1). A straight 16-qubit ladder needs a pair of rows bridged at columns 3/7/11/15: rows 0/1, 2/3, 4/5 or 6/7. Every one of those pairs contains a broken coupler: 27–28, 31–32 and 32–33 in rows 0/1; 68–69 in rows 2/3; 80–81 and 106–107 in rows 4/5; 153–154 in rows 6/7. The exhaustive search found no zig-zag ladder that holds four pairs either. The search enumerated all 100 (32 q) and 18 (20 q) embeddings.

The calibration-weighted success estimate of the chosen embedding (CZ + readout only) is 0.037 (32 q) and 0.23 (20 q). Including sx/x, F_gates is 0.035 and 0.279. For comparison, ffsim's own `generate_lucj_pass_manager` (placeholder ancilla layout + Qiskit routing) needs 708 / 1 236 / 268 / 290 CZ for the same operators (16o r1 / 16o r2 / 10o_eq r1 / 10o_str r1). The parity construction saves 8–24 CZ across all circuits (README §5.2), and above all it is SWAP-free by construction.

Caveat from the record's calibration block: `two_qubit_error_max = 1.0` comes from the fake's placeholder `rzz` gate entries (error 1 on most couplers) that the harness snapshot mixes into the 2q statistics. The CZ errors on the chosen couplers are ≤ 0.040 (72–73: 0.028, 71–72: 0.040, both bridge-ancilla edges with 2 CZ each per repetition).

## Metrics (`metrics.per_circuit[label]` in the record) and how to read them

- `device.sector.right_sector_fraction` ± SE: the fraction of shots with exactly (5, 5) electrons, a direct device-quality number.

  | | `10o_eq` | `16o_eq` | uniform random strings |
  |---|---|---|---|
  | `device_model` prediction | 0.26 | 0.026 | — |
  | Aer trajectory prediction | 0.27 (24 traj.; 6 traj.: 0.25 ± 0.12) | 0.16 (4 traj.; 6 traj.: 0.062 ± 0.023) | — |
  | (5, 5) fraction | — | — | 0.059 (20 q), 0.0044 (32 q) |

  A real device at or below the uniform value has lost all particle-number information.
- `device.ancilla_flag_rate`: the fraction of shots with any ancilla = 1. Ideal 0. Aer trajectories are bimodal: either ≈ 1.3 % (readout only) or 50–100 % (an error on an ancilla). The per-shot rehearsal measured 9.4 ± 3.6 % at 20 q. `device.sector_given_anc_clean` gives the (5, 5) fraction after discarding flagged shots, and `ancilla_clean` gives SQD on those shots only.
- `device.per_K[K]`: SQD energy, its error vs exact FCI (`error_mha`) and the subspace dimension used. K is the cap on single-spin strings: 30/60/120 at 20 q, 100/200/400 at 32 q. `device.bootstrap` is the half-subset bootstrap at the headline K (60 / 400), with mean and 95 % interval.
- `uniform_same_shots`: **the control the device must beat.** It is the identical SQD call on uniformly random bitstrings at the device's shot count. `device_minus_uniform_mha` < 0 with `device_better_than_uniform = true` (non-overlapping bootstrap intervals) is the only result that says the device samples carried information that configuration recovery could not invent from noise.
- `device_minus_ccsd_t_mha`: SQD minus CCSD(T). CCSD(T) is 1.8 mHa above FCI at 32 q / equilibrium and 5.2 mHa at 1.5 Å. Item `exact` holds HF/CCSD/CCSD(T)/CISD/FCI and run.py's predictions for the same label (`run_py_predictions`: every arm's SQD error and right-sector fraction, F_gates, pyscf selected CI).
- `calibration_model`: F_gates and readout of the circuit on the qubits actually used at submission.

## Rehearsal on `fake:fez` (local Aer, free)

`--backend fake:fez --submit --shots 64 --systems 10o_eq` ran the 23-qubit circuit through the harness's local SamplerV2. That is Aer statevector with the fake's full calibration noise model, one noisy trajectory per shot, seeded. It took 688 s of wall time on the shared laptop (≈ 11 s per shot). Record: `results/hardware/exp44-sqd-lucj_fake_fez_local.json`. Registers `orb`/`anc`, joint counts and the analysis all came back. Numbers, all at 64 shots, so they test the pipeline and the order of magnitude, not precision:

- (5, 5) fraction **0.36 ± 0.06**. run.py's predictions at 75 000 samples are 0.26 (device model) and 0.27 (24 Aer trajectories; between-trajectory SE ≈ 0.1). Uniform strings give 0.059.
- ancilla flag rate **0.094 ± 0.036** (6 of 64 shots). The (5, 5) fraction among the 58 clean shots is 0.34.
- SQD on the 64 rehearsal shots: 22.0 / 17.0 / 14.8 mHa above FCI at K = 30 / 60 / 120 (dimensions 900 / 1 369 / 1 600). The same call on 64 uniform strings gives 817 / 688 / 9.5 mHa. At this tiny budget the uniform set has about 4 strings in the right sector. Its K ≤ 60 subspaces sit 578–707 mHa above E_HF, so they cannot contain the HF determinant.
- Half-subset bootstrap at K = 60, 32 shots per subset: device 28.0 [27.0, 29.0] mHa, uniform 66.2 [63.4, 69.0] mHa, so `device_better_than_uniform = true` at 64 shots. Ancilla-clean shots only: 21.1 mHa at K = 60.
- CCSD(T) is 1.04 mHa above FCI for this system, and SQD on the rehearsal is 27 mHa above CCSD(T).

At 64 shots the noisy device beats uniform noise. run.py's shot sweep (README §5.5) shows how fast that edge closes as the shot count grows. At the 75 000-shot default, the device model and uniform noise give SQD energies whose half-subset ranges overlap at every geometry: 32 q eq 20.3–22.9 vs 18.9–25.0 mHa, 20 q eq 12.1–14.1 vs 12.8–16.4 mHa.

## Commands (in `experiments/44-sqd-chemistry-lucj`)

```bash
uv run python scripts/hardware_run_ibm.py --backend fake:fez                         # dry run -> results/hardware/exp44-sqd-lucj_dry_run.json
uv run python scripts/hardware_run_ibm.py --backend fake:fez --full --out results/hardware/full   # dry run of --full (~140 QPU s)
uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit --shots 64 --systems 10o_eq   # local noisy rehearsal, ~5-10 min
export QISKIT_IBM_TOKEN=...            # IBM Cloud API key; optional QISKIT_IBM_INSTANCE=<CRN>
uv run python scripts/hardware_run_ibm.py [--backend ibm_fez]                        # real-device dry run (layout from live calibration)
uv run python scripts/hardware_run_ibm.py [--backend ibm_fez] --submit --no-wait     # -> results/hardware/exp44-sqd-lucj_pending_<JOB>.json
uv run python scripts/hardware_run_ibm.py [--backend ibm_fez] --job <JOB>            # read-only fetch + SQD analysis (~10 min CPU)
uv run python scripts/hardware_analysis.py --job <JOB>                               # offline: fair controls + replicates on the record (~1 h, 5 workers)
```

`--job` must get the same `--systems/--full/--reps` as the submission. It rebuilds the circuits on the layouts stored in the pending record (`results/hardware/exp44-sqd-lucj_pending_<JOB>.json`), so the record's qubits and calibration are the submitted ones. Without a pending record the layout is searched again on the current calibration; if that changes which α–β pairs embed, the label check fails, and you pass `--pairs-ab 0 4 8` (the submitted pairs, visible in the labels). The analysis needs `results/fci_reference.json` (committed) for the 32-qubit FCI energies.

Notes:

- Do not combine with `--dd`/`--twirl` unless rehearsed.
- A 35-qubit fake rehearsal is possible with `--aer-method matrix_product_state --aer-chi 64`, but costs ≈ 4 min per shot on the shared laptop. χ = 32 is *not* faithful: the noiseless 35-qubit circuit's (5, 5) fraction falls from 0.65 to 0.23 through truncation alone. run.py's `fake_fez_aer` arm samples 4 χ = 64 trajectories instead.

## Outcome: `ibm_fez`, job `db3ll2svf2bc73ctdesg` (2026-10-08)

The owner ran the default job: 3 circuits × 75 000 shots, optimisation level 3, no DD, no twirling. It was submitted with `--submit --no-wait` at 08:55 UTC and collected with `--job` at 13:50 UTC.

- Record: `results/hardware/exp44-sqd-lucj_ibm_fez_db3ll2svf2bc73ctdesg.json`.
- Submitted circuits: `results/hardware/exp44-sqd-lucj_pending_db3ll2svf2bc73ctdesg.json`.
- Offline re-analysis with fair controls and independent replicates: `scripts/hardware_analysis.py` → `results/hardware/analysis_db3ll2svf2bc73ctdesg.json` (+ `.log`), no network.

Results and their reading are in README §5.8.

- **Cost.** `quantum_seconds` = **62 QPU s**, against the estimate of 78.75 (`estimated_qpu_s`).
- **Usage.** At submission (the pending record's `usage_before`), 263 s were consumed and 337 s remained of 600 in the period ending 2026-10-08. At collection (`usage_after`, 14:01 UTC), **471 s were consumed and 129 s remained**. The 208 s between the two readings include other jobs; only `quantum_seconds` belongs to this one. The final record's `usage_before` equals its `usage_after`, because `--job` reads both at collection time.
- **Qubits used, as submitted (pending record).** The live calibration let all four α–β pairs (0, 4, 8, 12) embed at 32 q, which fake_fez did not (labels `…_ab0-4-8-12`).
  - 32-qubit circuits (both geometries, on the same qubits), 36 qubits:
    - α on 153 152 151 138 131 130 129 118 109 108 107 97 87 86 85 84;
    - β on 155 139 135 134 133 119 113 112 111 98 91 90 89 78 69 68;
    - bridge ancillas 154 (p = 0), 132 (4), 110 (8), 88 (12).
  - 20-qubit circuit, 23 qubits:
    - α on 95 → 86 and β on 115 → 106 (two straight rows);
    - bridge ancillas 99 (p = 0), 98 (4), 97 (8).
  - 44 distinct qubits in all.
  - Dropped before the search: qubits 72, 83, 102, 147 (readout ≥ 10 %) and couplers 27–28, 32–33, 63–64 (CZ error ≥ 5 %).
  - Estimated success of the chosen embeddings (CZ + readout only): 0.074 at 32 q and 0.349 at 20 q, against 0.037 / 0.23 on fake_fez.
- **Circuits as run.** 0 SWAPs in all three.
  - 32 q: 704 CZ, CZ depth 66, 8.6 µs.
  - 20 q: 260 CZ, CZ depth 40, 6.0 µs.
  - Noiseless state of the submitted 32-qubit circuits: 215.3 / 324.4 mHa above FCI, |c_HF|² = 0.995 / 0.983. That is the same as the three-pair laptop circuit.
- **Calibration at submission** (the pending record's `calibration`: 44 qubits, properties of 08:06 UTC):
  - median readout error 0.90 % (max 10.0 %);
  - T1 133 µs, T2 82 µs;
  - median CZ error 2.58 × 10⁻³ (max 3.98 × 10⁻³).
- **Caveat: the final record's layout fields are not the submitted ones.**
  - `--job` rebuilt the circuits on the 13:21 UTC calibration, and the layout search picked other qubits:
    - 32 q: α from 143, ancillas 144 / 126 / 108 / 90;
    - 20 q: on qubits 91–138.
  - The labels carry only the system and the α–β pairs, so they still matched and the harness accepted the rebuild.
  - So these fields describe qubits the job did not run on:
    - `physical_qubits` and `meta.embedding`;
    - `calibration` (48 qubits: readout 1.03 %, CZ 2.48 × 10⁻³, T1 126 µs, T2 95 µs);
    - `metrics.per_circuit[*].calibration_model` (F_gates 0.068 / 0.444).
  - The counts are unaffected: bits are read by classical register, in logical-orbital order.
  - `hardware_run_ibm.py --job` now rebuilds on the pending record's layouts (`Embedding.from_public`, test `test_rebuild_on_a_given_embedding`). This record was not re-collected, because no API key was available in the analysis session.
- **Particle-number sector and flags** (± binomial SE):

  | | `16o_eq` | `16o_str` | `10o_eq` |
  |---|---|---|---|
  | (5, 5) fraction, device | **0.0631 ± 0.0009** | **0.0650 ± 0.0009** | **0.2247 ± 0.0015** |
  | prediction: device model / Aer trajectories | 0.026 / 0.06–0.16 | 0.027 / — | 0.26 / 0.25–0.27 (rehearsal 0.36 ± 0.06) |
  | uniform strings, same shots | 0.0047 | 0.0049 | 0.060 |
  | ancilla flag rate | **0.208 ± 0.001** | **0.201 ± 0.001** | **0.123 ± 0.001** |
  | flag rate per bridge, p = 0 / 4 / 8 (/ 12) | 0.042 / 0.100 / 0.004 / 0.079 | 0.042 / 0.096 / 0.004 / 0.073 | 0.077 / 0.004 / 0.046 |
  | (5, 5) fraction, clean / flagged shots | 0.067 / 0.049 | 0.069 / 0.050 | 0.230 / 0.188 |

  The 0.4 % bridges carry an α–β phase of exactly 0 in the CCSD-derived operator, so transpilation removes their gates and only readout error is left. At 20 q the flag rate is close to the 20-qubit rehearsal's 9 ± 4 %. There was no 32-qubit rehearsal.
- **SQD headline** (README §5.8; mean [95 % CI], all shots, K = 400 / 400 / 60):
  - Device: 14.2 [13.2, 15.3], 18.2 [17.4, 18.9] and 4.4 [4.0, 4.8] mHa above FCI.
  - Uniform strings: 23.1 [16.2, 29.9], 28.3 [21.1, 35.5] and 13.0 [9.9, 16.0]. The device is better in all three systems, also in disjoint 15 000-shot blocks (−6.9 [−9.8, −4.1] and −13.7 [−22.2, −5.2] mHa at 32 q).
  - A classical sampler, HF + CCSD-shaped bit flips with 3 numbers fitted to the device, gives 13.9 / 18.6 / 4.0.
  - pyscf selected CI at the same dimension gives 2.75 / ≈ 5.6 / ≈ 1.4 mHa; CCSD(T) is 1.83 / 5.19 / 1.04.
