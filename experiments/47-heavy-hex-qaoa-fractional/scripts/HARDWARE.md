# Experiment 47 on IBM hardware: heavy-hex QAOA, fractional RZZ vs CZ

`scripts/hardware_run_ibm.py` (harness `qcore.hwjob`) runs the same logical QAOA circuits twice, as two Sampler jobs:

| job | flag | each RZZ(θ) becomes | record directory |
|---|---|---|---|
| CZ | (none) | 2 CZ + single-qubit gates | `results/hardware/cz/` |
| fractional | `--fractional` | one RZZ(\|θ\|) pulse, negative θ folded by X conjugation | `results/hardware/fractional/` |

The default job is the ±J spin glass (seed 0) on n ∈ {20, 50, 100} qubits of the device's own graph:

- p ∈ {1, 2} at light-cone-optimal angles (6 circuits);
- a 3 × 3 (γ, β) grid around the p = 1 optimum at n = 50 (8 extra circuits; the centre is the p = 1 circuit);
- one circuit with experiment 01's transferred 3-regular angles at n = 50.

That is **15 circuits × 4 000 shots ≈ 21 QPU s per job, ≈ 42 QPU s for both** (measured on `ibm_fez`: 18 + 18 QPU s, see Outcome). `--full` runs 37 circuits per job (≈ 52 QPU s each, ≈ 104 QPU s for both):

- n ∈ {20, 50, 100, all usable} × p ∈ {1, 2} × three instances (±J seeds 0 and 1, weighted seed 0);
- p = 3 at n = 50;
- the grid;
- two transfer circuits.

Both jobs place logical qubit i on the same physical qubit `selection.phys[i]`. The layout is pinned through a wrapper of the harness's `_run_pm`, because at opt-level 2/3 VF2Layout would re-map the circuits differently per compilation. The selection is a BFS ball of the calibration-screened device graph. The script drops readout outliers, a minimum vertex cover of the bad CZ couplers, and calibrated RZZ couplers with error > 0.03, and records every dropped item. All circuits are sub-graphs of heavy-hex, so the harness refuses any SWAP.

## Dry run on `fake:fez` (opt-level 3; both records in `results/hardware/{cz,fractional}/exp47-heavyhex-qaoa_dry_run.json`)

| label (base) | n | \|E\| | 2q gates CZ / frac | 2q depth CZ / frac | 1q gates (rz+sx+x+rx) CZ / frac | X from angle folding | duration µs CZ / frac | swaps |
|---|---|---|---|---|---|---|---|---|
| pmJ0_n020_p1_opt | 20 | 20 | 40 / 20 | 6 / 3 | 216 / 96 | 16 | 2.33 / 1.98 | 0 / 0 |
| pmJ0_n020_p2_opt | 20 | 20 | 80 / 40 | 12 / 6 | 355 / 132 | 32 | 3.07 / 2.35 | 0 / 0 |
| pmJ0_n050_p1_opt | 50 | 52 | 104 / 52 | 6 / 3 | 533 / 238 | 38 | 2.34 / 1.98 | 0 / 0 |
| pmJ0_n050_p2_opt | 50 | 52 | 208 / 104 | 12 / 6 | 925 / 326 | 76 | 3.09 / 2.37 | 0 / 0 |
| pmJ0_n050_p1_g{05,10,15}b{05,10,15} (8) | 50 | 52 | 104 / 52 | 6 / 3 | 517–553 / 238 | 38 | 2.34 / 1.98 | 0 / 0 |
| pmJ0_n050_p1_x01 | 50 | 52 | 104 / 52 | 6 / 3 | 551 / 238 | 38 | 2.34 / 1.98 | 0 / 0 |
| pmJ0_n100_p1_opt | 100 | 105 | 210 / 105 | 6 / 3 | 1006 / 510 | 110 | 2.34 / 1.98 | 0 / 0 |
| pmJ0_n100_p2_opt | 100 | 105 | 420 / 210 | 12 / 6 | 1750 / 720 | 220 | 3.08 / 2.35 | 0 / 0 |

The fractional ISA has exactly |E| RZZ per layer, all with angles in [0, π/2], and 3 two-qubit layers per QAOA layer (3-colour edge colouring). The CZ ISA has exactly 2|E| CZ per layer and 6 layers. On fake:fez the selected qubits are:

- n = 20: centred on q43;
- n = 50: centred on q145;
- n = 100: centred on q91;
- 119 distinct qubits in total; median CZ error 3.3–3.7·10⁻³, readout 6.7–7.6·10⁻³.

Dropped: q113 (readout 0.106), the cover {27, 32, 63, 68, 71, 80, 106, 139, 153} of the 10 broken CZ couplers, and the then-isolated q154 and q155. The fake:fez snapshot reports 49 of 176 RZZ couplers as uncalibrated (error 1). On fake backends these get their coupler's CZ error, consistent with the harness's patched target; a real device's RZZ calibration is used as reported.

Durations come from `isa.estimate_duration` and include the ≈ 1.5 µs measurement. The patched fake target gives RZZ the CZ duration, so the real fractional duration may differ.

## Metrics (`metrics` in the record) and how to read them

**`per_circuit[*]`.** For each circuit:

- `exact_energy`: exact ⟨H⟩ of the circuit at any n, by light cones.
- `ground`: the ILP ground energy.
- `device.energy ± energy_se`: the device's ⟨H⟩.
- `device.retention` = ⟨H⟩_dev / ⟨H⟩_exact. **This is the fidelity-like headline**: 1 = perfect, 0 = fully depolarised.
- `device.ratio` = ⟨H⟩_dev / E_ground.
- `device.ratio_best`, `device.p_ground` (Wilson CI): the best of 4 000 shots and the ground-state frequency.
- `device.after_local_search`: every shot repaired by 1+2-flip descent.
- `device.uniform`, `device.uniform_after_local_search`: the same decode applied to 4 000 uniform bitstrings.
- `isa`: rzz/cz counts, 2q depth, duration.
- `prediction`: the noise-model ⟨H⟩ of the backend's calibration (`method` says which of these applies):
  - p = 1: exact, by light-cone density matrices;
  - p = 2: the n = 20 circuit is sampled from the noise model (`--p2-cal-shots`, default 2 000 noisy MPS shots, a few minutes) to fit that depth's per-gate λ, and the n = 50 / 100 circuits are extrapolated with it. The p = 1 λ would overstate the p = 2 error, see README §5.5.
- `prediction.z_device_minus_prediction`: the device's deviation from that prediction.
- `readout_corrected`: the retention with the per-edge readout factor divided out, the mean number N̄ of ISA two-qubit gates in an edge's noisy light cone, and the implied error per such gate, λ = 1 − R_rc^{1/N̄}.

**`lambda_fit` / `device_lambda_fit`.** The error per two-qubit gate of the noisy cone, from the model and from the device: a weighted fit of ln(zz_dev / (f_ro zz_exact)) = N_e ln(1 − λ) over all edges of all circuits, overall and split by p = 1 / p = 2.

**`fractional_vs_cz`.** Added automatically when the other job's record exists in the sibling directory. Per circuit it gives ΔE = E_exact − E_dev for both jobs and **η = ΔE_frac / ΔE_cz** with a delta-method SE: η = 0.5 means the fractional gates halve the energy error, η = 1 means no gain. It also gives the retention difference. `aggregate` holds the inverse-variance-weighted η.

**Reading the grid.** On the device, the 3 × 3 grid shows whether the argmin of the landscape stays at (γ*, β*) and whether the retention depends on γ. The RZZ angle is γ|J|. CZ error does not depend on the angle; a fractional RZZ's error may, and that would show up as a γ-dependent retention in the fractional job only.

**What is and is not informative.**

- The energy and the retention are checkable at every n, because every exact energy is a light-cone sum.
- P(ground) is informative only at n = 20: at n ≥ 50 it is 0 for the ideal circuit as well.
- Best-of-shots is reached by local search from uniform samples (see README §5.3).

## Rehearsal on `fake:fez` (local Aer, snapshot noise model, `--submit`)

The rehearsal goes through `qcore.hwjob` and the script's `MethodSampler`. The harness's own local Sampler picks Aer's automatic method: at n = 50 that is statevector, which needs 16 PB and fails ("Insufficient memory … statevector", surfaced as a BitArray `ValueError`). The script therefore runs exact matrix-product-state trajectories on the circuit relabelled to reverse-Cuthill–McKee order with a pruned noise model.

Per 1 000 noisy shots on the loaded laptop:

- n = 20, p = 1: ≈ 5 s;
- n = 20, p = 2: ≈ 60–90 s;
- n = 50, p = 1: ≈ 50 s;
- n = 50, p = 2: > 100 min (killed: the noisy p = 2 cone is 16–24 qubits wide).

The full 15-circuit job is therefore not rehearsable locally at 4 000 shots. The committed rehearsal records (`results/hardware/{cz,fractional}/exp47-heavyhex-qaoa_fake_fez_local.json`) use `--n 20 50 100 --p 1 --grid-n 0 --no-transfer --shots 1000`.

Rehearsal records (1 000 shots per circuit, loaded laptop):

- CZ: wall 30 min, of which n = 100 took 29 min;
- fractional: wall 26 min.

Each record's `metrics.fractional_vs_cz` holds the paired comparison.

| circuit | job | E_exact | E_rehearsal ± SE | retention ± SE | model retention (exact) | z (rehearsal − model) | readout-corrected retention | implied λ per 2q gate (N̄ in cone) | P(ground) [95 % CI] | best / E_g | 1+2-flip LS on the shots: P(gs) / best | same LS on 1 000 uniform: P(gs) / best |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pmJ0_n020_p1_opt | CZ | -9.320 | -8.462 ± 0.123 | 0.908 ± 0.013 | 0.918 | +0.78 | 0.959 | 0.0043 (9.9) | 0.003 [0.001, 0.009] | 1.000 | 0.599 / 1.000 | 0.598 / 1.000 |
| pmJ0_n050_p1_opt | CZ | -24.041 | -21.782 ± 0.194 | 0.906 ± 0.008 | 0.918 | +1.42 | 0.949 | 0.0051 (10.3) | 0.000 [0.000, 0.004] | 0.792 | 0.075 / 1.000 | 0.091 / 1.000 |
| pmJ0_n100_p1_opt | CZ | -48.833 | -44.400 ± 0.283 | 0.909 ± 0.006 | 0.904 | -0.92 | 0.966 | 0.0033 (10.5) | 0.000 [0.000, 0.004] | 0.683 | 0.000 / 0.980 | 0.000 / 0.960 |
| pmJ0_n020_p1_opt | fractional | -9.320 | -8.564 ± 0.125 | 0.919 ± 0.013 | 0.933 | +1.07 | 0.971 | 0.0060 (4.9) | 0.013 [0.008, 0.022] | 1.000 | 0.586 / 1.000 | 0.598 / 1.000 |
| pmJ0_n050_p1_opt | fractional | -24.041 | -22.240 ± 0.195 | 0.925 ± 0.008 | 0.936 | +1.31 | 0.969 | 0.0061 (5.1) | 0.000 [0.000, 0.004] | 0.875 | 0.066 / 1.000 | 0.091 / 1.000 |
| pmJ0_n100_p1_opt | fractional | -48.833 | -45.056 ± 0.265 | 0.923 ± 0.005 | 0.922 | -0.14 | 0.981 | 0.0037 (5.2) | 0.000 [0.000, 0.004] | 0.683 | 0.000 / 0.960 | 0.000 / 0.960 |

| circuit | η = ΔE_frac / ΔE_cz, rehearsal | η, noise model (exact) | retention frac − CZ |
|---|---|---|---|
| pmJ0_n020_p1_opt | 0.881 ± 0.193 | 0.816 | +0.0109 ± 0.0188 |
| pmJ0_n050_p1_opt | 0.797 ± 0.110 | 0.780 | +0.0191 ± 0.0114 |
| pmJ0_n100_p1_opt | 0.852 ± 0.081 | 0.813 | +0.0134 ± 0.0079 |
| inverse-variance mean | **0.838 ± 0.062** | 0.78–0.82 | |

Reading:

- The sampled rehearsal agrees with the exact light-cone noise model to within 1.4 SE everywhere, which validates both the MPS sampler and the light-cone density matrices.
- The fractional compilation keeps 1–2 % more of the energy. Its energy error is η = 0.84 ± 0.06 of the CZ error: smaller, but not halved. The noise model says why: readout error is the same for both jobs and makes up 55–65 % of the CZ energy error at p = 1. With readout divided out, the model's η is ≈ 0.5 (README §5.5, §6).
- Retention is flat in n (0.91 CZ, 0.92 fractional, from 20 to 100 qubits), as expected when the noisy light cone does not grow with n.
- Per two-qubit gate of the noisy cone, the model's fitted λ is 0.00358 (CZ) and 0.00351 (fractional). The per-circuit implied λ in the table also charges readout bias, single-qubit gates and folding X gates to the two-qubit gates, so it reads higher.
- **Optimisation metrics.** P(ground) is non-zero only at n = 20. The 1+2-flip local search lands at the same place from the rehearsal shots as from uniform bitstrings, so the samples carry no optimisation advantage to repair.

## Commands (in `experiments/47-heavy-hex-qaoa-fractional`)

```bash
uv run python scripts/hardware_run_ibm.py --backend fake:fez                       # dry run, CZ        -> results/hardware/cz/exp47-heavyhex-qaoa_dry_run.json
uv run python scripts/hardware_run_ibm.py --backend fake:fez --fractional          # dry run, fractional -> results/hardware/fractional/...
uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit --n 20 50 100 --p 1 --grid-n 0 --no-transfer --shots 1000              # rehearsal, CZ
uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit --n 20 50 100 --p 1 --grid-n 0 --no-transfer --shots 1000 --fractional # rehearsal, fractional
export QISKIT_IBM_TOKEN=...            # IBM Cloud API key; optional QISKIT_IBM_INSTANCE=<CRN>
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --fractional              # real-device dry run (selection, RZZ screening, estimate)
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --fractional --submit --no-wait
#   -> results/hardware/fractional/exp47-heavyhex-qaoa_pending_<JOB_F>.json   (≈ 21 QPU s)
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait \
    --qubits-from results/hardware/fractional/exp47-heavyhex-qaoa_pending_<JOB_F>.json
#   -> results/hardware/cz/exp47-heavyhex-qaoa_pending_<JOB_C>.json          (≈ 21 QPU s; same qubits, instance, angles)
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --fractional --job <JOB_F>   # read-only analysis
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --job <JOB_C>                # read-only analysis + fractional_vs_cz
```

Notes:

- Submit the fractional job first. Its backend reports the RZZ calibration, so its selection screens bad RZZ couplers. The CZ job then reuses that selection with `--qubits-from`. Without `--qubits-from`, the CZ job reads the fractional twin's calibration itself, but the calibration may change between the two submissions.
- `--job` automatically reuses the selection, instance and angles stored in the pending record of the same `--out` directory, so a later calibration cannot change the analysed graph. Pass the same `--n/--p/--full` options as at submission; the harness checks the labels.
- Do not combine `--fractional` with `--twirl`: twirling is not defined for non-Clifford RZZ. Run both jobs with the same `--dd` setting (default off).
- `--full` doubles the budget. One free month (600 QPU s) holds the default pair (42 s) about 14 times, or the full pair (≈ 104 s) about 5 times.

## Outcome (`ibm_fez`, 2026-10-08)

**Jobs.** Both ran in sampler mode with 15 circuits × 4 000 shots, opt-level 3, no DD and no twirling:

| compilation | job id | submitted (UTC) | QPU s (estimate) | finished record |
|---|---|---|---|---|
| fractional | `db3l204vf2bc73ctcmh0` | 08:14:52 | 18 (21) | `results/hardware/fractional/exp47-heavyhex-qaoa_ibm_fez_db3l204vf2bc73ctcmh0.json` |
| CZ (`--qubits-from` the fractional pending record) | `db3l254lf4us73c1h17g` | 08:15:14 | 18 (21) | `results/hardware/cz/exp47-heavyhex-qaoa_ibm_fez_db3l254lf4us73c1h17g.json` |

- **Analysis.** Both were analysed read-only with `--job` (08:42 and 08:45 UTC). Only the CZ record carries `metrics.fractional_vs_cz`, because the fractional analysis ran first.
- **Usage.** The account had used 191 of 600 s before the fractional submission, and 263 s (337 s left) in `usage_after` of both analyses. The counter also includes other jobs run in the same window; `quantum_seconds` attributes 18 + 18 s to these two jobs.

**Qubits.** Every one of the 15 circuits ran on the same physical qubits in both jobs (layout pins held, 0 SWAPs). In total 112 qubits and 118 couplers were used. The full per-circuit lists are in `items[*].physical_qubits` / `meta.edges_used`.

| n | centre | qubits |
|---|---|---|
| 20 | q128 | 128, 127, 129, 126, 137, 118, 130, 125, 109, 117, 124, 108, 110, 105, 123, 107, 111, 104, 106, 122 (logical order) |
| 50 | q107 | 64–71, 77, 78, 84–93, 96–98, 103–114, 117–119, 121–130, 136, 137 |
| 100 | q33 | 1–26, 28–31, 33–56, 58, 59, 64–71, 73–75, 77–79, 84–95, 97, 98, 103–114, 117–119, 125 |

**Calibration.** At submission the calibration was dated 2026-10-08 14:22:11 +07:00; the analysis used the one dated 15:06:49 +07:00 (08:06 UTC).

- **`calibration` of the records** (the 112 used qubits; two-qubit entries of the 118 used couplers, CZ and RZZ pooled, 236 values):
  - readout error median 8.9·10⁻³, max 0.071;
  - T1 median 121 µs, T2 median 84 µs;
  - two-qubit error median 2.80·10⁻³ (fractional backend) / 2.64·10⁻³ (CZ backend), max 1.37·10⁻² / 1.32·10⁻².
- **Whole device** (`metrics.plan.calibration`): CZ median 2.75·10⁻³, readout 9.6·10⁻³, SX 2.96·10⁻⁴.
- **RZZ calibration.** It is reported for every coupler: the source is the fractional target, the median is 2.97·10⁻³, and 0 couplers are uncalibrated or filled.
- **Per selected ball** (median CZ / RZZ / readout error):
  - n = 20: 2.56 / 2.99 / 8.5 ·10⁻³;
  - n = 50: 2.81 / 3.09 / 9.0 ·10⁻³;
  - n = 100: 2.61 / 2.72 / 8.9 ·10⁻³.

  The RZZ / CZ ratio of the medians is therefore 1.04–1.17.

**Screening.** The RZZ coupler screen (calibrated RZZ error > 0.03) removed nothing (`bad_rzz_edges = []`). The other screens dropped:

- readout > 0.08: q72, 83, 101, 102, 131, 147;
- the vertex cover {27, 32, 57, 63} of the 8 CZ couplers with error > 0.03;
- the then-disconnected q60, 61, 62, 76, 80, 81, 82.

That leaves 135 qubits and 141 couplers (the analysis-time recomputation; the selections themselves come from the pending record).

**Results** (README §5.8; the offline numbers come from `uv run python scripts/analyse_hardware_offline.py` → `results/hardware/ibm_fez_offline_analysis.json`, which needs no IBM access and reproduces the records' device metrics exactly from the stored counts):

- **Retention at the optimal angles, fractional / CZ.** At p = 1: 0.923 / 0.915 (n = 20), 0.906 / 0.898 (n = 50), 0.892 / 0.876 (n = 100). At p = 2: 0.909 / 0.890, 0.892 / 0.872, 0.869 / 0.844. Each value is ±0.002–0.007 (1 SE). The device is 0.01–0.04 below the light-cone prediction of its own calibration.
- **η = ΔE_frac / ΔE_cz over the six optimal-angle circuits: 0.858** (95 % CI 0.831–0.885 from shots, 0.819–0.910 also resampling circuits; χ² = 2.8 / 5).
  - By depth: p = 1 0.886, p = 2 0.841.
  - With readout divided out: 0.729 (0.683–0.777).
  - The device calibration predicted 0.734 raw and ≈ 0.43 readout-removed; fake:fez gave ≈ 0.80 and ≈ 0.5, and the rehearsal 0.84 ± 0.06.
- **Grid.** The off-optimum grid circuits show coherent, compilation-dependent errors (0.5β*/1.5β* asymmetries of opposite sign), so their η (0.40–5.7) are not used. The β* row shows no RZZ angle dependence.
- **Optimisation.** P(ground) at n = 20 is 1.75·10⁻³ / 1.25·10⁻³ (p = 1) and 1.05·10⁻² / 7.0·10⁻³ (p = 2), against SA 0.63 and local search from uniform bitstrings 0.27. At n ≥ 50 it is 0 in 4 000 shots.
