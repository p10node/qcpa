# Experiment 48 on IBM hardware: one job per mitigation arm, same circuits, same observables

`scripts/hardware_run_ibm.py` (harness `qcore.hwjob`) builds the kicked-Ising showdown circuits on explicit physical
qubits of the backend and submits **one job per mitigation arm**. `--arm` sets the harness options, the label suffix
(`…-raw`, `…-zne`, …) and the output folder `results/hardware/<arm>/`, so every arm leaves its own record.

- **Lattices.** Experiment 38's 21-qubit patch, embedded SWAP-free around the device centre. BFS balls of 50 and 100
  qubits on `backend.coupling_map`. Outliers are dropped before the lattices are built: couplers with error >
  max(0.025, 6 × median), qubits with readout > max(0.25, 10 × median) or sx > max(0.01, 10 × median). All three
  lattices put ⟨Z_b⟩ on the same physical qubit.
- **Circuits.** θ_h ∈ {0.8, π/2} × k ∈ {5, 10} Floquet steps (`--full`: 5, 10, 20), so 12 circuits by default. Each
  step is RZZ(−π/2), i.e. one CZ per coupler, in three edge colours, followed by RX(θ_h).
- **Observables.** All Z-type, so each circuit needs one measurement basis: every single Z (⟨Z_b⟩ and M), the
  weight-10 path string, and a Z-type Clifford stabilizer where one exists.
- **Referees.** Read from `results/results.json` when the lattice signature matches, otherwise recomputed (exact,
  Clifford and light-cone are cheap; SPD/MPS only with `--mps`). `--job` rebuilds the circuits on the lattices stored
  in the pending record, not on today's calibration.

## The jobs, their cost, and the order to run them

| # | arm | harness options set by `--arm` | circuits | est. QPU s | what it tests |
|---|---|---|---|---|---|
| 1 | `raw` | `--resilience 0` | 12 | **17** | the unmitigated bias, the baseline every other arm is scored against |
| 2 | `trex` | `--resilience 1` | 12 | **17** | readout twirling only |
| 3 | `zne` | `--resilience 2 --zne-factors 1 3 5` | 12 × 3 | **50** | gate-folding ZNE + TREX + gate twirling; exponential → linear extrapolator |
| 4 | `pea` *(opt-in)* | `--resilience 2 --zne-factors 1 1.5 2 --pea` | 12 × 3 | **50 + learning** | IBM's 2023 utility method |
| 5 | `fold` *(optional)* | Sampler | 24 + 6 readout-cal | **42** | experiment 38's manual global folding (1, 3) + readout inversion |

The four Estimator jobs without PEA cost ≈ **84 QPU s**. `--small` (21 + 50 qubits) costs ≈ 56 s and `--full` (k up to
20) ≈ 126 s. All estimates use the harness rule of thumb: 1.4 s per 4 000-shot circuit, times the number of noise
factors. The twirled jobs (resilience 1–2) also run measurement-calibration circuits and many randomizations, which
the rule does not count. The job's `quantum_seconds` in the record is the real figure.

**PEA caveat: the learning phase cannot be estimated here.** Before the job runs, PEA learns a Pauli-Lindblad noise
model for every unique layer of CZs. The harness cannot see that phase, and IBM publishes no Open Plan figure for it.
An order-of-magnitude count from the runtime's documented defaults:

- per layer: 32 randomizations × 6 depths × 128 shots, times 9 measurement bases (the bases are our assumption);
- that is ≈ 2.2 × 10⁵ shots per layer.
- With the 1.4 s / 4 000-shot rule this is ≈ 230 QPU s for one lattice (3 layers) and ≈ 700 s for all three
  (9 layers). The rule was measured on circuits of a few hundred µs, not on learning circuits.

**So PEA on all three lattices would likely exceed the whole 600 s monthly allowance.** Run it on **one** lattice:
`--arm pea --lattices 50` is 4 circuits × 3 factors ≈ 17 s plus ≈ 230 s of learning. The runtime's default
`max_layers_to_learn = 4` would leave layers unlearned when the job has more than one lattice. The script therefore
lifts that limit for PEA by wrapping `qcore.hwjob.make_estimator`; the harness itself offers no option for it.

## Dry run (`fake:fez`, opt-level 3, `results/hardware/<arm>/exp48-mitigation_dry_run.json`)

| labels (`-raw`, `-trex`, `-zne`, `-pea`) | 2q gates (CZ) | 2q depth | swaps | qubits | sx |
|---|---|---|---|---|---|
| heavyhex21_th0.80_k05 / _k10 | 110 / 220 | 15 / 30 | 0 | 21 | 210 / 420 |
| heavyhex21_th1.57_k05 / _k10 | 110 / 220 | 15 / 30 | 0 | 21 | 105 / 210 |
| ball50_th0.80_k05 / _k10 | 265 / 530 | 15 / 30 | 0 | 50 | 500 / 1 000 |
| ball50_th1.57_k05 / _k10 | 265 / 530 | 15 / 30 | 0 | 50 | 250 / 500 |
| ball100_th0.80_k05 / _k10 | 535 / 1 070 | 15 / 30 | 0 | 100 | 1 000 / 2 000 |
| ball100_th1.57_k05 / _k10 | 535 / 1 070 | 15 / 30 | 0 | 100 | 500 / 1 000 |

The `fold` arm runs the same circuits at scale 1 and at scale 3. Scale 3 is C(C†C) with barriers: 330 / 660, 795 /
1 590 and 1 605 / 3 210 CZ, 2q depth 45 / 90. It also runs two readout-calibration circuits per lattice (all |0⟩, all
|1⟩), 30 circuits in all.

One CZ per RZZ(−π/2) and 2q depth 3 per step: the ISA two-qubit count equals the logical one. The three nested
lattices touch 100 distinct qubits of `fake_fez`; all three bulk qubits are physical qubit 111. Calibration on them:

| CZ error median | CZ error max | readout error median | readout error max | T1 | T2 |
|---|---|---|---|---|---|
| 3.8 × 10⁻³ | 1.9 × 10⁻² | 0.74 % | 10.6 % | 136 µs | 82 µs |

The 10.6 % readout belongs to qubit 113, inside every lattice and on the W10 path. The outlier rule keeps it (TREX
corrects readout), but the bulk-qubit rule keeps it off ⟨Z_b⟩.

Outliers dropped on `fake_fez`, recorded in `metrics.outlier_rule_and_dropped`:

- couplers 27–28, 31–32, 32–33, 68–69, 80–81, 106–107 and 139–155 (all at error 1.0);
- couplers 63–64, 71–72, 72–73 and 153–154 (above 0.025);
- qubits 32, 72, 80, 154 and 155, left outside the main component.

A real device picks its own outliers; the record stores the chosen `physical_qubits` and the full lattice dicts.

## Metrics (`metrics` in each record) and how to read them

- `rows[]`: one entry per lattice, θ_h, k and observable (`zb`, `m`, `w10`, `stab`). Each entry carries the arm's
  `value ± se`, the `referee` with its `referee_class` (`exact` / `clifford` / `lightcone` certify;
  `lightcone-mps` and `spd/mps` do not), `bias = value − referee`, and `z = bias / se`.
  - **Only rows with `certified: true` say anything about mitigation.**
  - On `spd/mps` rows `referee_bracket_spread` is the spread between SPD and MPS, often 0.1–0.2, which is larger than
    any bias here.
- Extra fields per row:
  - `noise_factor_values`: the device's own E(λ) curve, for the `zne` / `pea` / `fold` arms;
  - `extrapolated_at_0`: the exponential and linear extrapolations separately (Estimator ZNE);
  - `se_upper_correlated`: the correlated upper bound for M's SE (the Estimator returns no covariances; `se` assumes
    independent single-Z estimates).
- `prediction_laptop_model`: the Pauli-model prediction from run.py for the same arm and point. It uses the fake:fez
  calibration of the fake:fez lattice, so it is present only when the lattice signature matches.
- `certified_summary["n{n}_k{k}"]`: mean and max |bias|, the fraction within 0.02, and the fraction within 2 SE over
  the certified rows. **This is the headline per arm.**
- `pea_learning_estimate` (PEA only) is the shot-count arithmetic above. The record's `quantum_seconds` is the measured
  cost.

## Local rehearsal on `fake:fez` (12-qubit hexagon, `results/hardware/<arm>/exp48-mitigation_fake_fez_local.json`)

**The local primitives ignore every mitigation option.** On a fake backend, qiskit-ibm-runtime's local mode runs
qiskit's `BackendEstimatorV2` and only warns that `resilience_level`, ZNE, PEA and twirling "have no effect"
(`tests/test_encoding.py::test_local_mode_ignores_mitigation_options`). The `trex`, `zne` and `pea` rehearsals (1 000
shots, k = 5) returned bit-identical numbers: ⟨Z_b⟩ = +0.4486, M = +0.4334, W10 = +0.0949 at θ_h = 0.8. So
every Estimator arm rehearses as the raw noisy estimate, and the mitigation itself only ever happens on IBM's servers.

The rehearsal runs on the 12-qubit hexagon rather than the 21-qubit patch for speed. Aer statevector trajectories
with the full fake:fez noise model cost ≈ 16 ms per shot on 12 qubits and ≈ 1.7 s per shot on 21, i.e. hours per
21-qubit circuit on this shared laptop.

**`raw` (2 000 shots, k = 5, 10, 48 s wall).** At θ_h = 0.8, k = 5: ⟨Z_b⟩ +0.434 ± 0.020 and M +0.428 ± 0.006
against an exact +0.485. At k = 10: +0.204 / +0.213 against +0.343. On the Clifford stabilizer (+1, k = 10):
+0.354 ± 0.021. run.py's Pauli model predicts each of these 14 points within median |z| 1.07 (max 2.54).

At the θ_h = π/2 points whose exact value is 0, the rehearsal shows small positive offsets (M +0.013 ± 0.0065). They
come from T1 decay and asymmetric readout in Aer's noise model, which the Pauli model leaves out.

**`fold` (2 000 shots, k = 5, 10, 121 s wall).** This arm is genuinely mitigated locally, because folding and readout
inversion are done in the circuits and in `analyse`:

| θ_h | k | obs | fold (rehearsal) | raw (rehearsal) | exact | Pauli model for fold |
|---|---|---|---|---|---|---|
| 0.8 | 5 | ⟨Z_b⟩ | +0.464 ± 0.033 | +0.434 ± 0.020 | +0.485 | +0.477 |
| 0.8 | 5 | M | +0.482 ± 0.018 | +0.428 ± 0.006 | +0.485 | +0.476 |
| 0.8 | 10 | M | +0.283 ± 0.023 | +0.213 ± 0.006 | +0.343 | +0.287 |
| 0.8 | 10 | W10 | +0.135 ± 0.061 | +0.171 ± 0.022 | +0.458 | +0.337 |
| π/2 | 10 | stabilizer | +0.684 ± 0.053 | +0.354 ± 0.021 | +1.000 | +0.714 |

Over the 14 points the model and the rehearsal agree within median |z| 0.34; the W10 point at k = 10 is the outlier
(z = −3.3).

## Commands (in `experiments/48-error-mitigation-showdown`)

```bash
# 0. no key: dry runs (transpile, SWAP check, QPU estimate) and the local rehearsal
for a in raw trex zne pea fold; do uv run python scripts/hardware_run_ibm.py --backend fake:fez --arm $a; done
uv run python scripts/hardware_run_ibm.py --backend fake:fez --arm raw  --lattices 12 --steps 5 10 --submit --shots 2000
uv run python scripts/hardware_run_ibm.py --backend fake:fez --arm fold --lattices 12 --steps 5 10 --submit --shots 2000

export QISKIT_IBM_TOKEN=...      # IBM Cloud API key; optional QISKIT_IBM_INSTANCE=<CRN>
B=ibm_fez                         # or ibm_marrakesh / ibm_kingston — use ONE backend for every arm
# 1. real-device dry run: today's layout + calibration, free
uv run python scripts/hardware_run_ibm.py --backend $B --arm raw
# 2. the three default Estimator jobs, back to back (same calibration window) — ≈ 84 QPU s
uv run python scripts/hardware_run_ibm.py --backend $B --arm raw  --submit --no-wait     # ≈ 17 s
uv run python scripts/hardware_run_ibm.py --backend $B --arm trex --submit --no-wait     # ≈ 17 s
uv run python scripts/hardware_run_ibm.py --backend $B --arm zne  --submit --no-wait     # ≈ 50 s
# 3. OPT-IN, one lattice only: PEA (≈ 17 s + a learning phase of very roughly 230 s, not estimable here)
uv run python scripts/hardware_run_ibm.py --backend $B --arm pea --lattices 50 --submit --no-wait
# 4. optional fifth arm, experiment 38's Sampler-side method (≈ 42 s)
uv run python scripts/hardware_run_ibm.py --backend $B --arm fold --submit --no-wait
# 5. read-only analysis of each finished job: same --backend/--arm/--lattices/--steps as at submission
uv run python scripts/hardware_run_ibm.py --backend $B --arm zne --job <JOB_ID>
uv run python scripts/hardware_run_ibm.py --backend $B --arm pea --lattices 50 --job <JOB_ID>
```

`--small` (21 + 50 qubits) and `--full` (k = 5, 10, 20) apply to every arm. Do not pass `--resilience`,
`--zne-factors` or `--pea` yourself: `--arm` sets them, and the script refuses explicit ones. Use `--out` only if you
want the records somewhere other than `results/hardware/<arm>/`.

## Outcome: `ibm_fez`, jobs raw `db3lld84qg6s73c0vog0`, TREX `db3llhsvf2bc73ctdfng`, ZNE `db3llmslf4us73c1hq20` (2026-10-08)

The owner ran the three default Estimator arms with `--submit --no-wait`: 12 circuits × 4 000 shots each, optimisation
level 3, no DD. The PEA and fold arms were not run.

- **Timing.** Submitted at 08:56:15, 08:56:35 and 08:56:56 UTC; analysed with `--job` at 14:03, 14:04 and 14:06 UTC.
- **Records.** `results/hardware/{raw,trex,zne}/exp48-mitigation_ibm_fez_<job>.json`, next to their pending records.
- **Analysis.** Results and their reading are in README §5.9. The offline re-analysis (no network) is
  `scripts/analyse_hardware_offline.py`. It writes `results/hardware/analysis_ibm_fez.json`,
  `results/hardware/table_ibm_fez.csv` and `results/ibm_fez_zne_curves.png`, and redraws
  `results/pareto_bias_vs_cost.png` with the device points.

| arm | job | harness options | `quantum_seconds` | estimate | QPU s per circuit |
|---|---|---|---|---|---|
| raw | `db3lld84qg6s73c0vog0` | resilience 0 | **15** | 16.8 | 1.25 |
| TREX | `db3llhsvf2bc73ctdfng` | resilience 1 | **24** | 16.8 | 2.0 |
| ZNE | `db3llmslf4us73c1hq20` | resilience 2, factors 1, 3, 5, exponential → linear | **52** | 50.4 | 4.33 |

Together that is 91 QPU s against an estimate of 84. TREX costs 1.6× raw for the same circuits, for its
readout-calibration circuits and randomizations.

- **Usage.**
  - The pending records' `usage_before` shows 263 s consumed (337 s remaining) at the raw and TREX submissions, and
    325 s at the ZNE submission 20 s later; other jobs finished in between.
  - At collection (`usage_after`, 14:04–14:08 UTC), 471 s were consumed and **129 s remained** of the 600 s allowance
    for 2026-09-10 → 2026-10-08.
  - The 208 s between the two include the other wave-2 jobs. Only `quantum_seconds` belongs to these three jobs.
- **Qubits used.** The same 100 physical qubits in all three jobs: 29, 38–39, 47–55, 58–59, 64–71, 73–99, 103–139 and
  142–155, with 108 couplers. The lattices were built from the day's calibration at submission, stored in the pending
  records and rebuilt from them by `--job`:
  - `heavyhex21`: signature `fc94e3f9`, the same as fake:fez's logical graph, on qubits 87–95, 97–99 and 107–115.
    22 couplers; bulk on physical 111; W10 path 107–115, 99.
  - `ball50`: signature `43e12a72` (fake:fez's is `119db64d`), centred on 113, 53 couplers, bulk 111. The Z-type
    stabilizer has weight 8 at k = 5 and 6 at k = 10.
  - `ball100`: signature `8a610d4f` (fake:fez's is `099ae4ef`), 108 couplers, bulk 111. The Z-type stabilizer has
    weight 2 at both k, so the θ_h = 0.8 stabilizer is light-cone certified at k = 5 and 10.
  - Outliers dropped: couplers 26–27, 27–28 (error 1.0), 31–32, 32–33 (1.0), 57–67, 63–64, 102–103 and 148–149; qubit
    72 (readout 30.5 %, sx error 1.0). Qubit 32 fell off the component.
- **Circuits as run.** 0 SWAPs. The CZ count is k × couplers: 110 / 220, 265 / 530 and 540 / 1 080. CZ depth is 15 / 30;
  durations are 1.4–3.2 µs.
- **Calibration.** The submission-time snapshot (pending records; `backend.properties()` last_update 2026-10-08
  15:06:49 +07:00), over the 100 qubits and 108 couplers:

  | CZ error median (max) | readout median (max) | sx error median | T1 median | T2 median (min) |
  |---|---|---|---|---|
  | 2.70 × 10⁻³ (9.1 × 10⁻³, 127–128) | 0.96 % (12.7 %, qubit 83) | 2.8 × 10⁻⁴ | 123 µs | 93 µs (4.6 µs, qubit 149) |

  - The bulk qubit 111 reads out at 0.79 % error; qubit 113 on the W10 path at 7.1 %. The outlier rule does not look at
    T2, so qubit 149 stayed in.
  - The collection-time snapshot (20:47 +07:00) differs only in readout: median 1.07 %, max 12.3 %.
  - The per-qubit values are in `results/hardware/ibm_fez_calibration_2026-10-08.json`. They are copied from
    experiment 43's record of the same snapshot; the script checks that medians and maxima are identical.
  - fake:fez, which the §5.3 model uses, has CZ 3.8 × 10⁻³, readout 0.74 %, T1 136 µs and T2 82 µs. The real chip was
    better on paper, yet its raw and TREX biases were 1.2–3.7× those of the model built from its own calibration.
- **The ZNE anomaly: "+0.0000 ± 0.0000".**
  - 56 of the 708 single observables in the ZNE job came back as 10⁻¹⁸ to 7 × 10⁻⁷ with stds of 3 × 10⁻¹² to
    9 × 10⁻⁵.
    - Three are named rows: W10 on 100 qubits at θ_h = 0.8, k = 10 and at θ_h = π/2, k = 5, and the 50-qubit
      θ_h = 0.8, k = 5 stabilizer.
    - The other 53 are single-Z terms at θ_h = π/2.
  - It is not a parsing problem. The analysis reproduces every `metrics.rows` value from `items[*].evs/stds/extra`
    exactly, and `evs_extrapolated[…, 0, 0]` (the exponential at λ = 0) holds the same tiny numbers.
  - The cause is the runtime's exponential extrapolator.
    - It fitted a growing exponential (τ < 0, against its documented τ > 0) to noise-factor values that rise in
      magnitude with λ. The curve is ≈ 0 up to λ ≈ 4 and then hits the λ = 5 point.
    - Its success heuristic falls back to linear only when |A| > 1 or the std > 1; all 69 linear choices in the job
      are of that kind. So it reported A ≈ 0.
  - Separately, the ZNE `stds` are neither shot-noise nor ensemble SEs.
    - On every non-degenerate observable they equal 1.837 (the Student-t quantile for 1 dof at 68 %) × the fit's
      residual-scaled standard error.
    - With three points and two parameters this is noise on the noise: 0.003 on the 100-qubit θ_h = 0.8, k = 10
      stabilizer (χ² = 6 × 10⁻⁴), where the per-factor SEs imply 0.068.
  - The analysis therefore recomputes every ZNE SE from `stds_noise_factors` (absolute σ through the same fit), adds a
    parametric bootstrap, and replaces the three named degenerate rows by a linear re-fit.
    `tests/test_hardware_records.py` checks all of this.
- **Referees and model.**
  - The collection recomputed the referees of the two new balls without `--mps`. Exact, Clifford and light cone are as
    before; the θ_h = 0.8, k = 10 brackets are SPD only.
  - The Pauli model was rerun offline on the lattices that ran, with the day's calibration: `--model`, 534 s,
    `results/hardware/model_ibm_fez_2026-10-08.json`.
- **Headline** (README §5.9).
  - Raw and TREX are biased by 0.07–0.78 on all 20 certified points, 1.2–3.7× the model.
  - ZNE reaches 0.02 only at 21 qubits: ⟨Z_b⟩ for 123–198 s per point and M for 16 s. It reaches it nowhere at 50 or
    100 qubits.
  - After ZNE the Clifford stabilizers keep 0.15–0.41, 6–17× the single-qubit floor.
- **Next.** PEA on one lattice (`--arm pea --lattices 50`, ≈ 17 s plus ≈ 230 s of learning) does not fit in the 129 s
  left this period. Run it after the allowance resets, with the fold arm (≈ 42 s), and add the job ids to
  `JOBS` in `scripts/analyse_hardware_offline.py`.
