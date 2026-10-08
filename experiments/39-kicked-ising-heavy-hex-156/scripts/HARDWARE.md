# Experiment 39 on IBM hardware: kicked Ising on every usable qubit of a 156-qubit Heron

## What runs

`hardware_run_ibm.py` (harness `qcore.hwjob`, NAME `exp39-kicked-ising-156`) builds the circuits on the device graph it
reads from the backend at build time:

- Couplers with CZ error > max(0.025, 6 × median) and qubits with readout error > max(0.25, 10 × median) are dropped. The
  largest connected component is kept and numbered in reverse Cuthill–McKee order. On `fake_fez` this leaves
  **151 qubits and 164 couplers**: 7 broken couplers (error 1.0) and 4 at 2.8–5.0 % are dropped, and 5 qubits fall
  off the component.
- One Floquet step is RZZ(−π/2) on every coupler, written in three colour classes (63 / 61 / 40 couplers, so three CZ
  layers), then RX(θ_h) on every qubit. Each RZZ(−π/2) is written in its exact CZ form, so it costs exactly one CZ.
- The circuits are as wide as the device and sit on explicit physical qubits, with one register `c` (bit i = logical
  qubit i). The harness pins the trivial layout, so the graph stays on the calibrated qubits. It refuses SWAPs.
  `analyse` checks that the layout was kept.
- The default optimisation level is **1**, because level 3 deletes the diagonal-only θ_h = 0 control circuit.

**Default job: 12 circuits × 4 000 shots ≈ 17 QPU s.** It runs θ_h ∈ {0.4, 0.8, π/2} × k ∈ {5, 10, 20}, plus a globally
folded copy C(C†C) of the θ_h = 0.8 circuits (scale 3, barriers between the folds) for two-point ZNE.

**`--full`: 66 circuits ≈ 95 QPU s.** It runs θ_h ∈ {0.2, 0.4, 0.6, 0.8, 1.0, 1.2, π/2} × k ∈ {2, 5, 10, 15, 20}, the
scale-3 folds of every non-Clifford θ_h, and one θ_h = 0 control (20 steps of CZ layers on |0…0⟩, where every Z string is
exactly +1).

**What travels with the job.** The labels carry the graph signature (`gc70821_…` on fake_fez), and the whole graph is
stored in `items[0].meta.graph`. So `--job ID` rebuilds the circuits from the pending record's graph rather than from that
day's calibration (tested in `tests/test_smoke.py`).

**Referees.** Every Item carries `exact` = per observable `{class, value, uncertainty, source, spd, mps}` and the
calibration Pauli model's `prediction_calibration_model` for exactly that circuit. On fake_fez these are read from
run.py's `results/referees_c70821.json`. A real device gives a different graph, so build() computes a fast set (Stim,
light cone, light-cone MPS χ = 128, SPD, MPS χ = 32: a few minutes) and caches it in
`results/hardware/referees_<sig>.json`. `--job` re-reads that cache. `--referee none` skips the computation at submission
time; analysis at `--job` time then computes it.

## Dry run (`fake:fez`, optimisation level 1, 4 000 shots) — `results/hardware/exp39-kicked-ising-156_dry_run.json`

| circuit | θ_h | k | fold | CZ | CZ depth | SWAPs | qubits | duration (µs) | cost factor | referee class ⟨Z_b⟩ / M / w10 / w17 |
|---|---|---|---|---|---|---|---|---|---|---|
| `gc70821_th0.400_k05_x1` | 0.4 | 5 | 1 | 820 | 15 | 0 | 151 | 3.2 | 1.012 | exact / exact / exact / exact |
| `gc70821_th0.400_k10_x1` | 0.4 | 10 | 1 | 1 640 | 30 | 0 | 151 | 4.8 | 1.018 | bounded / bounded / unref. / unref. |
| `gc70821_th0.400_k20_x1` | 0.4 | 20 | 1 | 3 280 | 60 | 0 | 151 | 8.0 | 1.030 | bounded / unref. / unref. / unref. |
| `gc70821_th0.800_k05_x1` | 0.8 | 5 | 1 | 820 | 15 | 0 | 151 | 3.2 | 1.012 | exact / exact / exact / unref. |
| `gc70821_th0.800_k10_x1` | 0.8 | 10 | 1 | 1 640 | 30 | 0 | 151 | 4.8 | 1.018 | unref. × 4 |
| `gc70821_th0.800_k20_x1` | 0.8 | 20 | 1 | 3 280 | 60 | 0 | 151 | 8.0 | 1.030 | unref. × 4 |
| `gc70821_th0.800_k05_x3` | 0.8 | 5 | 3 | 2 460 | 45 | 0 | 151 | 6.4 | 1.024 | as k05_x1 |
| `gc70821_th0.800_k10_x3` | 0.8 | 10 | 3 | 4 920 | 90 | 0 | 151 | 11.2 | 1.042 | as k10_x1 |
| `gc70821_th0.800_k20_x3` | 0.8 | 20 | 3 | 9 840 | 180 | 0 | 151 | 20.8 | 1.078 | as k20_x1 |
| `gc70821_th1.571_k05_x1` | π/2 | 5 | 1 | 820 | 15 | 0 | 151 | 3.0 | 1.012 | exact (Stim) |
| `gc70821_th1.571_k10_x1` | π/2 | 10 | 1 | 1 640 | 30 | 0 | 151 | 4.5 | 1.017 | exact (Stim) |
| `gc70821_th1.571_k20_x1` | π/2 | 20 | 1 | 3 280 | 60 | 0 | 151 | 7.5 | 1.028 | exact (Stim) |

**Circuit counts.** The ISA two-qubit count equals the logical RZZ count (k × 164 × fold), and the CZ depth is exactly 3
per step: no SWAPs and no decomposition overhead.

**Calibration snapshot of the 151 qubits.** Median CZ error 3.8 × 10⁻³ (max 1.9 × 10⁻²), median readout error 0.76 %
(max 10.6 %), T1 145 µs, T2 86 µs.

**Cost factor.** It is 1 + duration / 250 µs (the repetition delay). With 12 circuits at 1.4 s each that gives
**17.3 QPU s**. The measured cost per 4 000-shot circuit was 1.25–2.75 s in the 2026-10-05 batch, so plan on 15–33 s.
The `--full` dry run (`results/hardware/full/`) gives 66 circuits and **95 QPU s** (60–130 s on the same range).

## Metrics (`metrics` in the analysis record) and how to read them

**`per_circuit[label].per_obs[obs]`.** For each observable this holds the device value ± shot SE and the referee `class`,
`referee`, `referee_uncertainty` and `referee_source`. It also holds `abs_err`, the z-score `z_vs_referee`
(SE and uncertainty in quadrature), the calibration-model `prediction` and `z_vs_prediction`.

- Read `abs_err` as the device's error **only** where `class == "exact"`.
- Where the class is `bounded`, the error is known to ± the band.
- Where the class is `unreferenced`, `abs_diff_spd`, `abs_diff_mps` and `abs_mps_minus_spd` say which approximate method
  the device is closer to. That is not an error.

**`per_circuit[label].clifford_checks`** (θ_h = π/2, k = 10 and 20). These are the 14 Z-type stabilisers of weight 6 and
10, one per independent cycle of the graph, each with exact value +1. The fields give the device's mean sign-corrected
value ± SE and the model prediction (0.298 at k = 10, 0.109 at k = 20). **This is the cleanest fidelity witness in the
job.** The four named observables are exactly 0 at the Clifford point, and a dead device also gives 0.

**`per_circuit[label].uniform_control`** (θ_h = π/2, k = 5). The exact output is uniform over 2¹⁵¹, and every ⟨Z_q⟩
must be 0. The mean and max |⟨Z_q⟩| measure readout and T1 bias.

**`zne`.** This is the two-point linear extrapolation 1.5 E₁ − 0.5 E₃ for each folded pair. Its referee class is that of
the unfolded circuit.

**`effective_noise_scale`.** λ = ln(retention_device) / ln(retention_model) over the exactly refereed points (M and the
Clifford checks). λ = 1 means the calibration model is right.
- The fake rehearsal gives λ ≈ 0.6–0.85, because T1 relaxation toward |0⟩ inflates ⟨Z⟩. The README §5.6 ablation shows
  this.
- Experiment 38's patch suggests the real device is at λ ≈ 1–4 on ⟨Z_b⟩.

**`layout`.** Intended versus actual physical qubits, which must be identical.

**`exp38_patch21_hardware`.** Experiment 38's three 21-qubit jobs, for side-by-side retention.

## Local rehearsal on `fake:fez` (`--sublattice 10 --submit`)

Aer cannot run a noisy 151-qubit circuit, so the harness rehearsal runs the same plan on the 10 qubits nearest the bulk
qubit. These are physical 86, 84, 85, 77, 64, 65, 66, 57, 67, 68, a tree with 9 couplers, simulated as density matrices.
On this sub-graph every point has an exact referee. Wall time was 2 min 50 s, with 0 qubits moved.

Record: `results/hardware/exp39-kicked-ising-156_fake_fez_local.json`. Selected numbers (device ± SE / exact / model):

| circuit | ⟨Z_b⟩ | M | Clifford checks |
|---|---|---|---|
| θ_h = 0.4, k = 5 | 0.836 ± 0.009 / 0.927 / 0.791 | 0.858 ± 0.003 / 0.915 / 0.834 | – |
| θ_h = 0.4, k = 20 | 0.677 ± 0.012 / 0.904 / 0.563 | 0.765 ± 0.005 / 0.924 / 0.651 | – |
| θ_h = 0.8, k = 5 | 0.466 ± 0.014 / 0.541 / 0.463 | 0.491 ± 0.006 / 0.541 / 0.482 | – |
| θ_h = 0.8, k = 20 | 0.197 ± 0.016 / 0.282 / – | 0.307 ± 0.007 / 0.423 / – | – |
| θ_h = π/2, k = 5 / 10 / 20 | – | – | 0.684 / 0.589 / 0.388 (± 0.009); model 0.652 / 0.522 / 0.331 |

**ZNE at θ_h = 0.8.** At k = 5 / 10 / 20 the two-point extrapolation gives ⟨Z_b⟩ 0.492 / 0.359 / 0.245 (± 0.024). The
exact values are 0.541 / 0.404 / 0.282, and the raw values 0.466 / 0.322 / 0.197.

**Effective noise scale.** The median λ = 0.74 over 9 exact points.

The rehearsal shows that the pipeline works end to end: counts, referees, Clifford checks, ZNE and layout check. It also
shows that the Pauli model is pessimistic against the fake backend's Aer noise. That is the expected direction (README
§5.6).

## Outcome: `ibm_fez`, job `db3l144vf2bc73ctclkg` (2026-10-08)

The owner ran the default job (12 circuits × 4 000 shots, optimisation level 1, no DD, no twirling). It was submitted at
08:13 UTC and analysed with `--job` at 08:40 UTC. The record is
`results/hardware/exp39-kicked-ising-156_ibm_fez_db3l144vf2bc73ctclkg.json`. Results and their reading are in README §5.9;
the offline re-analysis with bootstrap CIs is `results/hardware/analysis_db3l144vf2bc73ctclkg.json`
(`scripts/analyse_ibm_record.py`, no network).

- **Cost.** `quantum_seconds` = **15 QPU s**, against the estimate of 17.2 (`estimated_qpu_s`).
- **Usage.** The pending record's `usage_before` shows 117 s consumed at submission. The analysis record's `usage_after`
  shows 263 s consumed and 337 s remaining of 600 at 08:40 UTC. The 146 s between the two include other jobs submitted in
  the same window, so only `quantum_seconds` belongs to this job.
- **Graph actually used (signature `83d500`, not fake_fez's `c70821`).** 154 qubits, 166 couplers, colour classes
  64 / 62 / 40, RCM bandwidth 9, diameter 35. The bulk qubit is physical 69 (logical 80).
  - The outlier rule dropped 10 couplers. 4 were broken (error 1.0): 27–28, 32–33, 71–72, 72–73. 6 were at 2.6–6.0 %:
    26–27, 31–32, 57–67, 63–64, 102–103, 148–149.
  - Qubit 72 was dropped for readout (30.5 %). Qubit 32 fell off the component.
- **Physical qubits.** All of 0–155 except 32 and 72. `metrics.layout`: `n_moved` = 0, `same_in_every_circuit` = true.
  The graph and the labels are identical to the pending record's.
- **Circuits as run.** 0 SWAPs. CZ count = k × fold × 166 (830 to 9 960) and CZ depth = 3 per step in all 12 circuits.
  Durations 2.9–18.0 µs.
- **Calibration snapshot** (`calibration`, kept graph). Median CZ error 2.67 × 10⁻³ (max 2.48 × 10⁻²), median readout
  error 0.96 % (max 12.7 %), T1 122 µs, T2 86 µs. The build-time snapshot is dated 2026-10-08 14:22 (+07:00, pending
  record). The analysis record carries the same medians with a 15:06 timestamp.
- **Referees.** The fast set was computed at build time for graph `83d500` (`results/hardware/referees_83d500.json`:
  Stim, light cone, light-cone MPS χ = 128, SPD δ ≥ 10⁻³, MPS χ = 32). It gives 22 exact, 3 bounded and 23 unreferenced
  (circuit, observable) pairs, the same counts as on fake_fez.
- **Post-hoc referees.** After the job, `analyse_ibm_record.py --posthoc θ` added SPD at δ = 3·10⁻⁴ and 10⁻⁴, MPS
  χ = 128 and the per-site exact ⟨Z_q⟩ at k = 5 for θ_h ∈ {0.4, 0.8}
  (`results/hardware/posthoc_referees_83d500_th*.json`). They are reported next to the build-time classes and never
  change them.

**Headline numbers.** Device ± shot SE against the referee:

| point | device | referee | calibration model |
|---|---|---|---|
| ⟨Z_b⟩, θ_h 0.4 / 0.8, k 5 | 0.908 ± 0.007 / 0.488 ± 0.014 | exact 0.918 / 0.469 | 0.817 / 0.409 |
| M, θ_h 0.4 / 0.8, k 5 | 0.861 ± 0.001 / 0.452 ± 0.002 | exact 0.904 / 0.462 | 0.810 / 0.397 |
| plaquettes, θ_h π/2, k 10 / 20 | 0.383 ± 0.005 / 0.189 ± 0.005 | exact 1 | 0.428 / 0.224 |
| ⟨Z_b⟩, θ_h 0.8, k 20, raw / ZNE | 0.316 ± 0.015 / 0.354 ± 0.024 | unreferenced (SPD 0.18–0.21; MPS 0.70 at χ = 32, 0.64 at χ = 128) | 0.125 |

Effective noise scale λ: **1.13 / 1.11 on the plaquettes** (k = 10 / 20) and **0.44 / 0.14 on M** (θ_h = 0.4 / 0.8,
k = 5). The record's median, 0.78, averages these two populations and means nothing on its own. The utility cell stays
unreferenced, and no win is claimed (README §5.9).

## Commands

Run from `experiments/39-kicked-ising-heavy-hex-156`. `--job` rebuilds the circuits from the pending record's graph; pass
the same `--full` / `--thetas` / `--steps` options as at submission.

```bash
uv run python scripts/hardware_run_ibm.py --backend fake:fez                                  # dry run -> results/hardware/exp39-kicked-ising-156_dry_run.json
uv run python scripts/hardware_run_ibm.py --backend fake:fez --full --out results/hardware/full   # --full dry run (66 circuits, 95 QPU s)
uv run python scripts/hardware_run_ibm.py --backend fake:fez --sublattice 10 --submit          # local noisy rehearsal, ≈ 3 min
export QISKIT_IBM_TOKEN=...          # IBM Cloud API key (owner only); optional QISKIT_IBM_INSTANCE=<CRN>
uv run python scripts/hardware_run_ibm.py --backend ibm_fez                                    # real dry run: live graph, referees (minutes), layout
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait                 # -> results/hardware/exp39-kicked-ising-156_pending_<JOB>.json
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --job <JOB>                        # read-only fetch + analysis -> exp39-kicked-ising-156_ibm_fez_<JOB>.json
uv run python scripts/analyse_ibm_record.py --job <JOB> --posthoc 0.8                          # offline: post-hoc referees on the record's graph (≈ 12–15 min per θ_h)
uv run python scripts/analyse_ibm_record.py --job <JOB>                                        # offline: re-analysis, bootstrap CIs, results/ibm_fez_*.png
```

**Options.**
- `--twirl` turns on gate and measurement twirling. It was not rehearsed with folding; the default is the raw device,
  like experiment 38.
- `--fractional` makes RX(θ) a single pulse. The RZZ stays in CZ form.
- `--exclude-qubits Q …` drops qubits by hand.
- `--graph-json FILE` reuses a recorded graph.
