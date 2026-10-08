# Experiment 43 on IBM hardware: the daily whole-chip noise census

`scripts/hardware_run_ibm.py` (harness `qcore.hwjob`) measures every qubit and every working CZ coupler of an IBM Heron device in **one SamplerV2 job of 32 circuits × 1 000 shots ≈ 11.2 QPU s**. It is meant to run once a day for the 28-day Open Plan window. `scripts/qpu_daily.sh` is the one command for that (cron / launchd). Each day's record is `results/hardware/exp43-noise-census_<backend>_<job>.json`, with the day in `args.tag` (YYYY-MM-DD, UTC). `scripts/aggregate.py` turns all days into tables, figures and a drift summary.

Layouts are read from `backend.coupling_map` / `target` when the job is built, never hard-coded:

- census qubits: every qubit with `measure` and `sx` in the target;
- CZ edges: every coupler with calibrated CZ error < 0.5 (IBM marks a broken coupler with 1.0);
- three edge colours: heavy-hex is bipartite with degree ≤ 3, so König's theorem gives three matchings;
- witness patch: two adjacent 12-cycles = experiment 38's 21-qubit lattice, the one with the lowest summed CZ + readout error.

The job runs at `--opt-level 1`. At levels 2–3, VF2 moves a full-chip circuit onto another automorphism of the coupling graph (checked on fake_fez), and a later `--job` rebuild would then be ambiguous. Level 1 keeps the trivial layout, and since 2026-10-08 qcore.hwjob also pins it for full-width circuits at every level. Every circuit is a perfect embedding (no SWAPs), and the harness refuses to submit otherwise.

## What runs

| family | circuits | content | ideal outcome / referee |
|---|---|---|---|
| simultaneous 1q RB | 8 | m ∈ {1, 4, 16, 64} uniform Cliffords + inverse on every qubit at once, 2 sequences; barriers between Cliffords | all-0 (Stim-checked); calibration sx error × n̄ pulses/Clifford |
| CZ-layer mirror | 9 | colour c ∈ {0, 1, 2} × d ∈ {2, 8, 32}: d × (random 1q Clifford layer + CZ layer c), random Pauli layer, exact inverse | Stim target bitstring; calibration CZ + sx errors per edge |
| all-colour mirror | 2 | d ∈ {4, 16} cycles of the three colours in sequence | Stim target; calibration process-fidelity product |
| readout census | 6 | \|0…0⟩, \|1…1⟩, 4 random bitstrings | prepared string; calibration P(1\|0), P(0\|1); independence null |
| idle | 6 | T1: X, delay τ, M; Ramsey: SX, delay τ, SX, M; τ ∈ {5, 20, 80} µs | calibration T1, T2 (echo) |
| witness | 1 | experiment 38's kicked Ising, θ_h = 0.8, 20 steps, 440 CZ | exact ⟨Z_b⟩ = 0.2481 (experiment 38, statevector) |

## Dry run (`fake:fez`, opt-level 1, `results/hardware/exp43-noise-census_dry_run.json`)

| label | 2q (CZ) | 2q depth | swaps | qubits measured | sx + x | duration (µs) |
|---|---|---|---|---|---|---|
| rb_m001_s0 / s1 | 0 | 0 | 0 | 156 | 252 / 260 | 1.6 |
| rb_m004_s0 / s1 | 0 | 0 | 0 | 156 | 649 / 667 | 1.7 |
| rb_m016_s0 / s1 | 0 | 0 | 0 | 156 | 2 203 / 2 225 | 2.0 |
| rb_m064_s0 / s1 | 0 | 0 | 0 | 156 | 8 438 / 8 459 | 3.1 |
| mir_c0_d02 / d08 / d32 | 256 / 1 024 / 4 096 | 4 / 16 / 64 | 0 | 156 | 603 / 2 157 / 8 380 | 2.0 / 3.3 / 8.5 |
| mir_c1_d02 / d08 / d32 | 236 / 944 / 3 776 | 4 / 16 / 64 | 0 | 156 | 590 / 2 142 / 8 377 | 2.0 / 3.3 / 8.5 |
| mir_c2_d02 / d08 / d32 | 184 / 736 / 2 944 | 4 / 16 / 64 | 0 | 156 | 611 / 2 180 / 8 460 | 2.1 / 3.6 / 9.8 |
| mirall_d04 / d16 | 1 352 / 5 408 | 24 / 96 | 0 | 156 | 3 241 / 12 582 | 4.3 / 12.6 |
| ro_zeros, ro_ones, ro_rand0–3 | 0 | 0 | 0 | 156 | 0 / 156 / 74–80 | 1.6 |
| t1_tau5 / 20 / 80 | 0 | 0 | 0 | 156 | 156 | 6.6 / 21.6 / 81.6 |
| t2_tau5 / 20 / 80 | 0 | 0 | 0 | 156 | 312 | 6.6 / 21.6 / 81.6 |
| witness | 440 | 69 | 0 | 21 | 840 | 8.3 |

On fake_fez the census covers 156 qubits and 169 CZ edges, split into colours of 64 / 59 / 46 edges. Seven broken couplers (error 1.0) are left out. The witness sits on qubits 101 116 102 121 103 122 104 123 105 136 124 117 143 125 144 126 145 127 146 137 147, with bulk qubit 123. One Clifford compiles to 0.833 sx-or-x pulses on average (4 of the 24 are diagonal, all others need exactly one pulse).

**Estimate: 32 × 1 000 shots × 1.4 s / 4 000 = 11.2 QPU s per day.** Over a 28-day window that is ≈ 314 QPU s, 52 % of the Open Plan's 600 s. `--shots 500` halves it (5.6 s/day, ≈ 157 s/window). The SEs then grow by √2, which is still enough for the chip medians but not for single-qubit T1. `--full` is the bigger census: RB to m = 256 × 3 sequences, mirror to d = 64, all-colour d ∈ {2, 4, 8, 16}, 10 random readout strings, 5 delays, two-quadrature Ramsey. That is 59 circuits ≈ 20.7 QPU s at 1 000 shots, for an occasional deep day rather than a daily run.

## Metrics (`metrics` in the record; per-qubit lists follow `metrics.qubits`, per-edge lists follow `metrics.edges`)

- **`headline`** gives one number per question, compared with the referee. A ratio of 1 means "as the calibration says".
  - `rb_epc_over_calibration_median`, `mirror_edge_over_calibration_median`, `t1_over_calibration_median` and `t2star_over_calibration_t2_median` are medians over qubits or edges of measured / calibration.
  - `readout_neighbour_joint_flip_ratio` and `readout_dispersion_D`, `rb_dispersion_D`, `mirror_block_dispersion_median` test independence: they are 1 when errors are independent, and > 1 when errors land in the same shots.
  - `mirror_median_spectator_excess` is the idle + crosstalk error per CZ layer on qubits without a CZ in that layer, beyond their own RB error. It is ≈ 0 in the twin by construction.
  - `witness_z_bulk`, `witness_err_z_bulk` and `witness_se` are the one number to track day by day.
- **`readout`** holds:
  - `e01` = P(1|0) and `e10` = P(0|1) per qubit, with Wilson CIs;
  - `bad_qubits_2x_median`;
  - `joint_flips`: observed vs independence-expected joint flips (Σ n·p_u·p_v) for neighbours, distance-2 pairs, a random far sample and all far pairs, with exact Poisson CIs, Bonferroni counts and the top-10 pairs;
  - `state_dependent`: e_u with neighbour prepared 1 minus with neighbour prepared 0;
  - `dispersion_pooled`;
  - `vs_calibration`: Spearman and median ratio against P(1|0), P(0|1) and readout_error.
- **`rb`** holds `epc` and its bootstrap CI, `error_per_pulse`, `pulses_per_clifford`, `epc_calibration`, Spearman and median ratio, and the per-circuit dispersion.
- **`mirror`** holds:
  - per edge: `edge_error_per_layer` = 15/16 (1 − λ), from the polarisation (4 S_e − 1)/3 = A λ^(2d), with bootstrap CI;
  - the calibration prediction `edge_error_per_layer_calibration` = 1 − (1 − 5/4 e_cz)(1 − 3/2 n̄ e_sx,u)(1 − 3/2 n̄ e_sx,v), and `edge_cz_error_calibration`;
  - spectator errors and their excess;
  - per circuit: block dispersion D and P(all blocks right) / Π(1 − p_block).
- **`mirror_all`** holds the adjusted success Σ(−½)^k h_k (Proctor et al.) and mean qubit success per depth. At 156 qubits and ≥ 24 layers the chip-level polarisation is ≈ 10⁻⁵, so only the per-qubit numbers carry information.
- **`idle`** holds `T1_us` and `T2star_apparent_us` per qubit with CIs. The fit is ln of the readout-corrected signal at the 3 delays. The day's own readout census supplies e01/e10. `non_monotone` lists qubits whose Ramsey signal rises with τ (detuning). Without a deliberate detuning, the plain Ramsey fit gives a *lower bound* on T2*. `--ramsey-quad` adds the second quadrature, which gives |coherence| directly.
- **`witness`** holds raw and readout-corrected ⟨Z_b⟩, the error vs exact, M and ⟨Z_b Z_c⟩.
- **`calibration`** is the full per-qubit / per-edge snapshot of the submission day: T1, T2, readout error, P(1|0), P(0|1), sx / x error, CZ error and duration. It complements the harness's median-only `calibration` field.

## Rehearsal on the fake twins (`--submit` on a fake backend; free, local)

Plain noisy Aer cannot run 156-qubit circuits, and the 21-qubit witness costs ≈ 5 s per shot under Aer's Kraus noise. So the script swaps the harness's sampler for `noise_census.twin.TwinSampler`, which uses the same noise model as `FakeBackendV2.run` and picks a method per circuit:

- **exact product-state propagation** for RB, readout, T1 and T2*;
- **Stim with the Pauli-twirled twin** for the mirror circuits;
- **8 Pauli trajectories on a noiseless 21-qubit Aer statevector** for the witness.

`--dd` / `--twirl` are refused on fake backends.

The four pseudo-days (`run.py`, 200 shots each, `results/hardware/exp43-noise-census_fake_<device>_local.json`) took 81–118 s per device on a laptop shared with other jobs.

On the twin every census estimator recovers the twin's own calibration:

| quantity | fake_fez | fake_marrakesh | fake_kingston | fake_torino |
|---|---|---|---|---|
| RB error per Clifford / calibration | 1.02 [0.89, 1.16] | 1.11 [0.98, 1.23] | 1.01 [0.85, 1.17] | 0.96 [0.81, 1.08] |
| mirror CZ-layer infidelity / calibration | 1.02 [1.00, 1.06] | 1.03 [0.99, 1.06] | 1.00 [0.96, 1.07] | 0.97 [0.94, 1.01] |
| readout P(0\|1) / calibration | 1.01 [0.93, 1.05] | 1.01 [0.93, 1.06] | 0.99 [0.93, 1.08] | 0.96 [0.92, 1.01] |
| T1 / calibration | 1.01 [0.99, 1.03] | 1.02 [1.00, 1.05] | no decay: the twin has no delay relaxation | 0.99 [0.98, 1.03] |

The independence tests sit at their null:

- neighbour joint-flip ratio: 0.97–1.25, every CI covers 1;
- all far pairs: 1.00–1.01;
- 0 Bonferroni-significant pairs;
- readout and RB dispersion D: 0.96–1.05, CIs cover 1;
- mirror block D: 35 of 36 CIs cover 1;
- spectator excess: (5.3–5.7)·10⁻⁵ per layer, the method's floor (README §5.3).

These are the numbers the device must be compared with: a deviation from them on `ibm_*` is the device, not the estimator.

**Two quirks of the stock twins,** found while building the census:

- FakeKingston's own noise model has *no* idle relaxation at all. One qubit (146) lacks a T1 entry, and qiskit-ibm-runtime then drops the relaxation pass for the whole chip.
- FakeFez's delay pass raises `NoiseError` on qubit 87, whose T2 is above 2·T1. The census twin truncates T2 to 2·T1, as Aer's gate-error path does.

The harness's median-only `calibration` snapshot fails as a whole when one qubit lacks T1 or T2 (fake_kingston here; the real ibm_fez in experiment 16's record). The census stores its own per-qubit snapshot, which tolerates missing entries.

## Commands (in `experiments/43-chip-noise-census-drift`)

```bash
uv run python scripts/hardware_run_ibm.py --backend fake:fez                                   # dry run -> results/hardware/exp43-noise-census_dry_run.json
uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit --shots 200 --tag pseudo-day-1   # local twin rehearsal, ~2 min
export QISKIT_IBM_TOKEN=...            # IBM Cloud API key; optional QISKIT_IBM_INSTANCE=<CRN>
uv run python scripts/hardware_run_ibm.py --backend ibm_fez                                    # real-device dry run (layout, calibration, estimate)
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait                 # -> results/hardware/exp43-noise-census_pending_<JOB>.json
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --job <JOB>                        # read-only fetch + analysis -> exp43-noise-census_ibm_fez_<JOB>.json
uv run python scripts/aggregate.py                                                             # all days -> results/aggregate.json, census_*.csv, figures
```

`--job` takes the plan, the census options and the tag from the pending record of that job. Those are the qubits, the colouring, the witness patch and the calibration snapshot of the submission day. Nothing has to be retyped, and the analysis compares with the calibration the device had when the job was built. Without the pending record, pass the same census options as at submission. The harness checks the labels.

## The daily routine (`scripts/qpu_daily.sh`)

```bash
scripts/qpu_daily.sh             # dry run against $QPU_BACKEND (fake:fez without a key) — free
scripts/qpu_daily.sh --submit    # collect finished jobs (read-only --job), submit today's census (--no-wait), aggregate
scripts/qpu_daily.sh --collect   # collect + aggregate only
```

With `--submit`, the script:

1. lists every pending record without a final record, asks the service for its job status (`scripts/daily_jobs.py ready`) and collects only the jobs that are `DONE`, so a queued job never blocks the script;
2. submits at most one census per UTC day and backend, and only if the instance still has more than the day's estimate plus `QPU_RESERVE_S` (default 60 s) of QPU time;
3. re-aggregates.

Environment: `QISKIT_IBM_TOKEN` (never written to disk; the harness also refuses to write a record that contains it), optional `QISKIT_IBM_INSTANCE`, `QPU_BACKEND` (default `ibm_fez`), `QPU_SHOTS` (default 1000) and `QPU_RESERVE_S`.

Cron entry (daily 06:15 UTC; the key comes from the macOS keychain, not from the crontab):

```cron
15 6 * * * cd /path/to/qcpa/experiments/43-chip-noise-census-drift && QISKIT_IBM_TOKEN="$(security find-generic-password -s qiskit-ibm-token -w)" PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH" scripts/qpu_daily.sh --submit >> results/hardware/daily.log 2>&1
```

To store the key once, run `security add-generic-password -s qiskit-ibm-token -a "$USER" -w`. The login keychain must be unlocked (user logged in) when the job fires. launchd works the same way: a `~/Library/LaunchAgents/…plist` with `ProgramArguments = [/bin/zsh, -lc, "<the same command>"]` and `StartCalendarInterval` Hour 6, Minute 15.

**Record size:** at 1 000 shots most 156-bit outcomes are unique, so a day's record is ≈ 5–6 MB of counts, or ≈ 150 MB for 28 days. `aggregate.py` also reads `*.json.gz`, so finished days can be gzipped (`gzip results/hardware/exp43-noise-census_ibm_*_*.json`) without losing anything. Pending records must stay uncompressed until collected.

## Outcome: census day 1 (`ibm_fez`, 2026-10-08)

| item | value |
|---|---|
| job | `db3la6slf4us73c1ha70` on `ibm_fez`, tag 2026-10-08 |
| submitted | 08:32:24 UTC, by `scripts/qpu_daily.sh --submit` (`--no-wait`), with the pending record `results/hardware/exp43-noise-census_pending_db3la6slf4us73c1ha70.json` |
| collected | 14:10:56 UTC, by `scripts/qpu_daily.sh --collect` (read-only `--job`). Record: `results/hardware/exp43-noise-census_ibm_fez_db3la6slf4us73c1ha70.json` (5.4 MB) |
| circuits | 32 × 1 000 shots, opt-level 1, raw (no DD, twirling or mitigation); 0 SWAPs, trivial layout |
| cost | **11 QPU s** (estimate 11.2 s) |
| usage | at submission 252 s used / 348 s left; at collection **471 s used / 129 s left** of 600 s. The window is the rolling 28 days before the query (`usage_period`); the 219 s in between are this job plus the wave-2 jobs of experiments 39–49 submitted 08:13–08:57 UTC |
| device graph | 156 qubits, 172 CZ couplers in colours of 64 / 60 / 48. Left out (error ≥ 0.5): 27–28, 32–33, 71–72, 72–73 |
| CZ per circuit | mirror 256 / 1 024 / 4 096 (colour 0), 240 / 960 / 3 840 (colour 1), 192 / 768 / 3 072 (colour 2); all-colour 1 376 / 5 504 |
| durations | readout 1.7 µs, RB 1.7–3.2 µs, mirror 2.1–8.9 µs, T1/Ramsey up to 81.7 µs |
| witness | physical qubits 89 88 90 87 91 97 98 107 111 106 108 110 105 109 117 118 125 129 126 128 127, bulk 107. Best of 104 candidates (summed CZ error 0.070, readout 0.285); 440 CZ, two-qubit depth 69, 7.3 µs |

**The day's calibration** is the census's per-qubit snapshot (`metrics.calibration`, `backend.properties()`, last update 2026-10-08 15:06:49 +07 = 08:06 UTC):

| quantity | median | range |
|---|---|---|
| T1 | 121.7 µs | 18.5–270.5 µs |
| T2 (Hahn echo) | 86.6 µs | 4.6–264.3 µs; missing on qubit 72 |
| readout error | 0.96 % | 0.31–30.5 % |
| P(1\|0) / P(0\|1) | 0.57 % / 1.39 % | |
| sx error | 2.96·10⁻⁴ | 1.0·10⁻⁴ to 1.0 (qubit 72) |
| CZ error | 2.72·10⁻³ over 172 couplers | 1.5·10⁻³ to 6.0·10⁻² (102–103) |
| durations | CZ 68 ns (68–88), sx 24 ns | |

- **Qubit 72 is dead:** sx / x error 1.0, readout error 30.5 %, T1 18.5 µs.
- **The calibration moved during the day.** The harness's median snapshot at collection (13:47 UTC update) has a readout-error median of 1.12 %, against 0.96 % at submission. The census always compares with the submission snapshot.

**Headline** (README §5.6; 95 % CIs; device / calibration unless stated):

- RB error per Clifford: 4.40·10⁻⁴, ratio **1.67 [1.51, 1.82]**, ρ 0.39 [0.25, 0.53].
- CZ-layer infidelity: 5.65·10⁻³, ratio **1.29 [1.21, 1.40]**, ρ 0.46 [0.30, 0.59].
- Readout: P(1|0) 1.02 [0.96, 1.14] and P(0|1) 1.00 [0.93, 1.05] of the calibration.
- Readout independence: neighbour joint flips 1.04 [0.95, 1.14]; all far pairs 1.002 [0.990, 1.013]; D = 1.005 [0.969, 1.039].
- RB dispersion: D = 1.04 [1.00, 1.08].
- Mirror-block D: 1.02–1.30, with 7 of 9 CIs above 1.
- Spectator excess over RB: **8.6 [7.3, 9.8]·10⁻⁴** per layer.
- T1: 122.6 µs, ratio 1.00 [0.94, 1.09], but ρ 0.31 [0.17, 0.46].
- Ramsey T2*: 23.4 µs, **0.27 [0.24, 0.32]** of the echo T2.
- Witness: ⟨Z_b⟩ 0.268 ± 0.030 against the exact 0.2481.
- Against the `fake_fez` twin: RB 2.11×, CZ layer 0.98 [0.93, 1.10]×, T2* 0.29×.
- 41 readout qubits above 2× the median; 1 coupler unresolved (149–150).

**Warning fix.** The collect printed two numpy RuntimeWarnings, both caused by qubit 72:

- "invalid value encountered in log1p": 1 − 3/2 e_sx < 0 in the all-colour calibration product;
- "All-NaN slice encountered": its RB fit never resolves.

What changed:

- `noise_census.analysis` now leaves out qubits whose sx error is missing or ≥ 2/3, and lists everything it skips: `metrics.calibration_broken_qubits`, `rb.unresolved_qubits`, `mirror.unresolved_edges` and `mirror_all.calibration_product_excluded_qubits`.
- `stats.boot_quantiles` and the drift statistics no longer warn on all-NaN units.
- The witness block also gained `se_m`, `se_zz_bulk` and `m_readout_corrected`.
- The record's `metrics` were recomputed offline with the same seed and 200 replicas, and every pre-existing value is unchanged. The record's `metrics_reanalysed` lists the added keys.
- `scripts/aggregate.py` was re-run: `census_*.csv` are byte-identical, and `aggregate.json` differs only in the experiment-38 point labels. These now carry the submission date from 38's pending records; a later re-collection had rewritten their `timestamp` to 2026-10-08.
- A regression test (`test_dead_qubit_is_flagged_without_runtime_warnings`) fails on the old code and passes on the new.

**New offline steps** (free, no key):

- `uv run python scripts/wave2_overlay.py` → `results/wave2_overlay.json`: the day's census on the physical qubits of every wave-2 job.
- `uv run python scripts/twin_witness_day.py results/hardware/exp43-noise-census_ibm_fez_<JOB>.json` → `results/twin_witness_<JOB>.json`: the frozen twin's witness on the day's patch. On day 1 it gave 0.009 ± 0.005, because the twin marks the bulk's coupler 106–107 as broken.

**Next days.** The daily command is unchanged: `scripts/qpu_daily.sh --submit` (cron above). With 129 s left and `QPU_RESERVE_S` = 60, it submits on 6 more days at 1 000 shots and then stops itself. Nothing ages out of the window before 2026-11-01. `QPU_SHOTS=500` with an every-other-day cron (`15 6 */2 * *`) stretches the series to the end of the window.
