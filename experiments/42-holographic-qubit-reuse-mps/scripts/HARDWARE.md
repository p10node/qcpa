# Experiment 42 on IBM hardware: holographic (qubit-reuse) MPS sampling on 2–3 qubits

`scripts/hardware_run_ibm.py` (harness `qcore.hwjob`) samples L-site matrix-product states on a star of 2–3 physical
qubits of an IBM Heron device. One physical qubit `p` is reused L times: per site it runs the step gates with the bond
qubit(s), is measured into `sites[i]` and reset. The bond register is never measured. The circuits are the ones
`run.py` builds and rehearses, and the analysis is the same code (`holographic_mps.hw.analyse`).

**Default plan: 19 circuits × 2 000 shots, one SamplerV2 job, harness estimate 29 QPU s** (Σ cost factor = 42 × 1.4 s
× 2000/4000). `--full`: 41 circuits ≈ 89 QPU s.

| circuits | what | qubits | 2q / site | cost factor |
|---|---|---|---|---|
| `holo_ghz_z_L{025,050,100,200}` | GHZ, bond idles in the Z basis during p's measure + reset | b0, p | 1 | max(1, L/40) |
| `holo_ghz_x_L…` | GHZ, bond idles in the X basis (same ideal distribution) | b0, p | 1 | max(1, L/40) |
| `holo_xi5_z_L…` | χ = 2 Markov state, ξ = 5 (θ = 0.6116) | b0, p | 1 | max(1, L/40) |
| `holo_tfim4_L…` | χ = 4 holoVQE state of the TFIM at g = 1.2 (e within 3·10⁻⁶ of exact) | b0, p, b1 | 4 | max(1, L/40) |
| `unit_xi5_z_L{025,050,100}` | the same ξ = 5 state with no reuse, on a SWAP-free path of L + 1 qubits | L + 1 | 2 | 1 |

`--full` adds L = 300, the families `xi5_x`, `xi15_z` (ξ = 15) and `prod_z` (θ = π/2, product state), and
`unit_ghz_z_L{025,050,100}`.

The star is chosen at build time from `backend.coupling_map` / `backend.target`. Outlier qubits and couplers are
dropped first (readout > max(3 × median, 3 %), T1 < ⅓ median, 2q error > max(3 × median, 2 %), broken couplers). The
star with the lowest expected error per reuse is then used (`device.choose_star`). The path of the unitary baseline is
the lowest-error window of the longest clean path. Outlier thresholds are relaxed level by level only as far as
needed for 101 qubits. Both choices are recorded in every item's `meta` (`star`, `phys`, `path`) and in
`args.exp42`. While p is measured and reset, the bond qubits carry an explicit `delay` of t_meas + t_reset (rounded
down to the target granularity). That delay is what lets the local Aer rehearsal apply T1/T2 to the idle bond. It also
keeps the transpiler from merging the H … H pair of the X-memory circuits across the measurement (tested in
`tests/test_aer.py`).

## Dry run (`fake:fez`, opt-level 3, `results/hardware/exp42-holographic-mps_dry_run.json`)

| labels | 2q (CZ) | 2q depth | swaps | qubits | duration | measure / reset |
|---|---|---|---|---|---|---|
| holo_ghz_z / ghz_x / xi5_z, L = 25 | 25 | 25 | 0 | 2 (1, 2) | 80 µs | 25 / 24 |
| … L = 50 | 50 | 50 | 0 | 2 | 162 µs | 50 / 49 |
| … L = 100 | 100 | 100 | 0 | 2 | 326 µs | 100 / 99 |
| … L = 200 | 200 | 200 | 0 | 2 | 654 µs | 200 / 199 |
| holo_tfim4, L = 25 / 50 / 100 / 200 | 100 / 200 / 400 / 800 | = 2q | 0 | 3 (1, 2, 3) | 91 / 184 / 370 / 742 µs | L / L − 1 |
| unit_xi5_z, L = 25 / 50 / 100 | 50 / 100 / 200 | = 2q | 0 | 26 / 51 / 101 | 12 / 22 / 42 µs | L / 0 |

On fake_fez the star is p = 2 with bonds b0 = 1, b1 = 3. Those qubits have readout error 0.49 % (P(1|0) = 0.15 %,
P(0|1) = 0.83 %), bond T1 256 / 220 µs, T2 303 / 216 µs and CZ error 0.38 % / 0.30 %. One reuse takes 3.27 µs, of
which 3.14 µs is measure + reset of p. During that time the bond loses 1.22 % (T1) of its population and 1.03 % (T2)
of its coherence, per reuse. The 101-qubit path needed outlier level 2 (only 2 qubits and 8 couplers dropped; the
strict level leaves a 32-qubit longest path). It contains qubits with readout error up to 7.7 %.

The holographic cost factor max(1, L/40) is conservative. A site costs 3.27 µs, so L = 200 is 654 µs per shot, about
2.6× a short circuit including the repetition delay, against the 5× charged. The real QPU time should be below the
estimate.

## Metrics (`metrics` in the record) and how to read them

Every number comes with its referee. The exact MPS of the circuit is contracted in numpy (`mps.Chain`). The calibration
noise model is contracted the same way (`noise.instrument`), from that day's calibration of the chosen qubits: gate
errors with Aer's relax/depolarising split, bond T1/T2 over the idle, asymmetric readout of p. A variant adds a reset
error equal to p's mean readout error, because IBM's reset is a measurement plus a conditional X.

- `headline.families.<kind_family>`: per L, the following.
  - `decay_ratio` ± SE is λ_device / λ_exact. λ is the decay per site of the anchor-averaged connected correlation
    C̄(r), and the exact and model curves are fitted on the same r points with the same weights. **1 − ratio is the
    error per reuse.** GHZ has λ_exact = 1, so its ratio is the per-reuse survival of the memory itself.
  - `decay_ratio_model` and `decay_ratio_model_reset` are the calibration model's prediction of the same quantity,
    without and with the reset error.
  - `tvd3_mean` and `fid3_mean` are the TVD and the Bhattacharyya fidelity of every 3-site window marginal against the
    exact one. They are compared with the model (`tvd3_model`, exact; `tvd3_model_sampled`, at the device's shots;
    `tvd3_model_reset`) and with the controls `tvd3_ideal_sampler` (the shot-noise floor), `tvd3_uniform_sampler` and
    `tvd3_product_marginals`.
  - `late_bias` is the mean |⟨Z_i⟩ − exact| over the second half of the chain. `late_bias_model` is its prediction.
  - `z_chi2_vs_model` and `z_chi2_vs_exact` are the χ² per site of ⟨Z_i⟩. A device that follows the per-reuse model
    gives ≈ 1 against the model.
  - `late_slope_z` is the slope of ⟨Z_i⟩ − model over the second half of the chain in batch-mean SE units. A stationary
    per-reuse channel predicts 0. |z| ≳ 3 on several L means accumulation that the model lacks: leakage, heating, or
    drift during the shot.
  - `bias_rate_per_reuse` is the rate of the ⟨Z_i⟩ bias build-up (GHZ-Z only; it is the same per-reuse error,
    measured from a different statistic).
- `headline.error_per_reuse`: the per-reuse noise model fitted jointly to the χ = 2 circuits, with SEs from refits on
  5 disjoint shot batches. `fit_eps_z` is the bond's population error per reuse and `fit_eps_x` its coherence error.
  Compare them with `calibration_eps_z_T1` = 1 − e^(−t/T1) and `calibration_eps_x_T2` = 1 − e^(−t/T2) of the bond
  qubit, and the fitted readout with the calibration's. `noise_fit.chi2_joint_with_reset.params.reset_err` (with
  `--fit-reset`) is the fitted reset error. It is 0 on the fake backend, whose reset is ideal.
- `noise_fit.chi4_own` fits the bond channel on the χ = 4 circuits, with readout fixed from the χ = 2 fit. Its
  `gamma` should match the mean T1 damping of the two bond qubits. `noise_fit.chi4_transfer` predicts the χ = 4
  circuits from the χ = 2 fit with no free parameter: χ² per site and λ, predicted against the device.
- `headline.holographic_vs_unitary`: TVD3 and decay ratio of the same ξ = 5 state, reused on 2 qubits against laid
  out on L + 1 qubits, at equal L.
- `per_circuit.<label>.windowed_decay`: the decay ratio in four consecutive windows of anchors. A ratio that falls
  along the chain is error that grows with the number of reuses.

## Fake:fez rehearsal (`results/hardware/exp42-holographic-mps_fake_fez_local.json`, seed 0, 2 000 shots)

The harness rehearsal (`--backend fake:fez --submit --fit-reset`, 729 s wall on a loaded laptop) runs Aer with the
fake backend's calibration noise model, pruned to the 104 used qubits, with one thread. It reproduces `run.py`'s
rehearsal bit for bit (same seeds).

| circuit (L = 200; unitary L = 100) | decay ratio ± SE | calibration model | TVD3 | model sampled | exact-sampler floor | χ²/site ⟨Z⟩ vs model |
|---|---|---|---|---|---|---|
| holo_ghz_z | 0.9834 ± 0.0007 | 0.9833 | 0.272 | 0.277 | 0.011 | 0.94 |
| holo_ghz_x | 0.9844 ± 0.0003 | 0.9844 | 0.042 | 0.040 | 0.011 | 1.03 |
| holo_xi5_z | 0.9836 ± 0.0025 | 0.9825 | 0.043 | 0.045 | 0.019 | 1.02 |
| holo_tfim4 | 0.991 ± 0.013 | 0.984 | 0.030 | 0.031 | 0.022 | 0.98 |
| unit_xi5_z (101 qubits) | 0.976 ± 0.004 | 0.989 | 0.179 | 0.175 | 0.021 | 1.15 |

- Error per reuse, model-free: the GHZ memory loses 1.66 ± 0.03 % per reuse in the Z basis and 1.57 ± 0.03 % in the X
  basis, gates included. The calibration model gives 1.67 % and 1.56 %.
- Per-reuse noise fit on the 12 χ = 2 circuits (χ²_red 0.63, SEs from 5 shot batches):

  | fit quantity | fit | calibration |
  |---|---|---|
  | ε_Z | 1.17 ± 0.04 % | T1 of bond qubit 1, 3.14 µs idle: 1.22 % |
  | ε_X | 1.04 ± 0.03 % | T2: 1.03 % |
  | readout P(0\|1) | 1.14 ± 0.23 % | 0.83 % |
  | readout P(1\|0) | 0.08 ± 0.20 % | 0.15 % |
  | reset error | 0.0000 ± 0.0001 | Aer's reset is ideal |

  The χ = 4 own fit gives γ = 1.34 ± 0.06 %, against the two bond qubits' T1 damping of 1.22 % and 1.42 %.
- ξ = 5: TVD3 is 0.042–0.046 at every L ≤ 200, and the bias saturates at δ_∞ = 0.056 ± 0.006, so the error is
  bounded by ξ. GHZ-Z: the bias builds up at 1.53 ± 0.14 % per reuse to |⟨Z⟩| = 0.67, and TVD3 grows 0.08 → 0.27
  with L, because errors accumulate when ξ = ∞.
- No growth along the chain: the windowed decay is flat, and the late-chain slope against the model is |z| ≤ 1.2 for
  all L = 200 circuits.
- Holographic (2 qubits) against unitary (L + 1 qubits) at L = 25 / 50 / 100: TVD3 is 0.042 / 0.042 / 0.046 against
  0.097 / 0.131 / 0.179. The unitary chain pays the readout of 101 different qubits and up to 42 µs of idle T1 before
  the final measurement. The unitary L = 100 decay ratio is 3σ below its (simplest) model; its ⟨Z_i⟩ and TVD3 agree.

The rehearsal closes by construction: the fake noise model is the calibration model's own inputs. It validates the
analysis chain. The device's departures from it are the result: dephasing beyond T2 in GHZ-X, a non-zero `reset_err`,
and a late-chain slope (what the device did: "Outcome" below).

## Commands (in `experiments/42-holographic-qubit-reuse-mps`)

```bash
uv run python scripts/hardware_run_ibm.py --backend fake:fez                         # dry run -> results/hardware/exp42-holographic-mps_dry_run.json
uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit --fit-reset    # local noisy rehearsal (≈ 10 min, one Aer thread)
export QISKIT_IBM_TOKEN=...            # IBM Cloud API key; optional QISKIT_IBM_INSTANCE=<CRN>
uv run python scripts/hardware_run_ibm.py --backend ibm_fez                          # real-device dry run (star/path from today's calibration)
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait --fit-reset   # -> results/hardware/exp42-holographic-mps_pending_<JOB>.json
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --job <JOB> --fit-reset  # read-only fetch + analysis -> exp42-holographic-mps_ibm_fez_<JOB>.json
uv run python scripts/reanalyse_hardware.py --job <JOB>                              # offline: CIs, HMM, χ = 4 tests, figures (no key)
```

`--job` must be given the same plan options as `--submit` (`--full`, `--L`, `--families`, `--unitary-L`, `--g`); the
harness checks the labels. The star and path are read back from the pending record. Without that record, pass
`--star P B0 B1 --path …` with the qubits printed at submission. Do not add `--dd` or `--twirl`: neither was verified
with these dynamic circuits. Twirling would also change what a "reuse" is.

## Outcome: `ibm_fez`, job `db3l1jsvf2bc73ctcm60` (2026-10-08)

- **Job.** `db3l1jsvf2bc73ctcm60` on `ibm_fez`: the default 19 circuits × 2 000 shots in one SamplerV2 job (opt-level 3,
  no DD, no twirling), submitted 2026-10-08 08:14:03 UTC with `--submit --no-wait`
  (`results/hardware/exp42-holographic-mps_pending_db3l1jsvf2bc73ctcm60.json`), fetched 14:18:35 UTC with `--job`
  (`results/hardware/exp42-holographic-mps_ibm_fez_db3l1jsvf2bc73ctcm60.json`). The fetch was run without
  `--fit-reset`, so the record has no `chi2_joint_with_reset`; `scripts/reanalyse_hardware.py` adds it offline.
- **QPU time: 23 s** (`quantum_seconds`) against the 29.4 s estimate (Σ cost factor 42 × 1.4 s × 2000/4000). The
  circuits themselves take 5.4 ms per shot summed over the 19 (ISA durations 85–690 µs for χ = 2, 95–770 µs for χ = 4,
  10–37 µs for the paths), so the L/40 cost factor was conservative, as expected.
- **Usage after.** 471 s consumed of the 600 s limit in the rolling window 2026-09-10 → 2026-10-08, **129 s remaining**
  (`usage_after`; equal to `usage_before` because the fetch is free). At submission the instance had consumed 132 s;
  the difference includes the other jobs submitted from this repo the same day.
- **Star and path actually used.** Star p = 143 (the reused, measured qubit), bonds b0 = 142 (every family) and
  b1 = 144 (χ = 4 only), chosen at submission at outlier level 0 (25 qubits and 11 couplers dropped). Unitary
  baseline on the 101-qubit path `76 61 62 63 56 43 42 41 36 21 22 23 16 3 4 5 6 7 17 27 26 25 37 45 46 47 57 67 66 65 77
  85 86 87 97 107 106 105 117 125 126 127 128 129 118 109 110 111 98 91 90 89 78 69 70 71 58 51 50 49 38 29 30 31 18 11 12
  13 14 15 19 35 34 33 39 53 54 55 59 75 74 73 79 93 94 95 99 115 114 113 119 133 134 135 139 155 154 153 152 151 150`
  (outlier level 2: 6 qubits and 6 couplers dropped; the longest clean path at level 0 is 23 qubits, at level 1 69).
  Bond idle per reuse 836 dt = 3.344 µs (measure 1.66 µs + reset 1.684 µs on ibm_fez; fake_fez has 1.56 + 1.584).
  All 19 circuits transpiled SWAP-free on exactly these qubits.
- **The `_pending` fix.** `--job` rebuilds the circuits on the submitted qubits, read back from the pending record by
  `hw._pending()`. That function kept the path of the *first* unitary item (`unit_xi5_z_L025`, 26 qubits) instead of
  the longest one, so the rebuild of the 101-qubit L = 100 baseline stopped in `device_context`
  (`--path must be a path of ≥ 101 coupled qubits`). `_pending()` now keeps the longest `meta["path"]` of the pending
  record (the shorter paths are its prefixes, so all three circuits are rebuilt on the qubits that ran); the 31 tests
  pass with the fix, and the record above is the fetch made after it.
- **Calibration.** The record's calibration (cycle 2026-10-08 20:47:10 +07:00, read at fetch) and the submission
  snapshot (14:22:11 +07:00) agree on T1, T2, sx and CZ errors of the star; only the readout of p changed. Star:
  T1 = 207.6 / 168.1 / 109.9 µs and T2 = 35.0 / 223.5 / 155.2 µs (p = 143 / b0 = 142 / b1 = 144), CZ error 0.238 %
  (142–143) and 0.268 % (143–144), sx error 2.5–3.7·10⁻⁴. Per reuse, b0 loses 1.97 % of its population (T1) and
  1.49 % of its coherence (T2); b1 3.00 % and 2.13 %. Readout of p: P(1|0) / P(0|1) = 0.07 % / 0.71 % at submission,
  1.15 % / 1.17 % at fetch; the record's calibration model uses the fetch values. Over the 104 used qubits
  (`calibration`): median readout 1.17 %, max 24 % (at submission 0.98 % and 7.1 %; the 24 % qubit is on the path,
  since p reads at 1.16 % and the bonds are never read), T1 120 µs, T2 73 µs, CZ 0.27 % (max 4.2 %). Durations solved from the record's noise
  parameters: sx 24 ns, CZ 68 ns.
- **Headline** (README §5.9). The Z memory follows T1: 2.34 ± 0.05 % per reuse against 2.18 % (model), and fit
  ε_Z = 2.10 ± 0.04 % against 1.97 %. The X memory loses 9.50 ± 0.15 % per reuse against 1.81 %, and fit
  ε_X = 9.35 ± 0.20 % is 6.3× the T2 value of 1.49 %. That is a 0.398 ± 0.004 rad Z rotation of bond 142 per
  measure + reset of 143, or 3.9 % phase flip per reuse if read as stochastic. The χ = 4 decay ratio of 1.07–1.08
  (model 0.98) says it is coherent: a bond phase reproduces it, stochastic dephasing cannot. ξ = 5 TVD3 is
  0.075–0.088, flat in L. GHZ-Z TVD3 grows 0.18 → 0.40. Reuse beats the path 1.6–2.9× in TVD3.
- **What `--job` printed against what holds.** The record's per-reuse fit attributes the one-site errors of the
  record to readout of p (P(0|1) = 4.99 %). The offline re-analysis (`scripts/reanalyse_hardware.py`) finds the first
  readout as calibrated (site 1: P(0|1) = 0.6 ± 0.9 %). It finds the rest to be a reset that leaves p in |1⟩ after a 1,
  ρ₁ = 2.95 ± 0.14 % (HMM model R; 4.05 ± 0.03 % in RP), growing along the chain (2.8 ± 0.3 % → 5.5 ± 0.4 % one-site glitches in GHZ-Z, L = 200).
- **Odd things.** (1) Qubit 143 (p) has T2 = 35 µs, a fifth of its neighbours'. It costs little, because p is measured every
  step (≈ 1.4 % over the ≈ 0.5 µs of χ = 4 gates, included in the calibration model), but the star score does not
  weigh p's T2 at all. (1b) The unitary baseline's calibration model is built from the fetch-time cycle, in which one
  path qubit reads at 24 % (7.1 % max at submission), so that model column is less certain than the star's. (2) The calibration's
  readout of p moved from 0.39 % to 1.16 % between submission and fetch while T1/T2/gate errors did not; the
  re-analysis's static readout (1.13 ± 0.14 % P(0|1)) agrees with the fetch-time value. (3) GHZ-Z loses 0.16 ± 0.05 %
  per reuse beyond the model, and its L = 200 windows decline 0.976 → 0.972; this is small and not explained.
- **Next run (not done).** After every reset, insert a virtual `rz` on each bond that undoes the fitted phase: on 142
  +0.37 rad, undoing the −0.370 of `chi4_anomaly.joint_ghzx_tfim4`, in the `states.rz` convention, which is qiskit's
  `rz`; on 144, its fitted phase. The prediction is GHZ-X back to ≈ 0.98 per reuse and the χ = 4 decay ratio back
  below 1. Two GHZ-X circuits (L = 50) with `rz(±0.40)` would first confirm the sign on the device directly, for
  < 2 QPU s.
