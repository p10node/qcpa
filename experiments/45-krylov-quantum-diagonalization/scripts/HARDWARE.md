# Experiment 45 on IBM hardware: sample-based Krylov diagonalisation of XXZ and TFIM chains

`scripts/hardware_run_ibm.py` (harness `qcore.hwjob`, record name `exp45-krylov-qd`) runs experiment 45's Trotter
circuits U(t_j)|ψ0⟩, j = 0 … D, measured in the computational basis. These are the circuits `run.py` builds
(`krylov_qd.circuits.trotter_circuit`, same families, n, dt and D). No ancilla, no controlled unitary: each circuit
is a second-order Trotter product on a chain, so it is SWAP-free on a path of the device.

For each n the script searches the heavy-hex coupling map for a simple path of n qubits. It works from
`backend.target`. Qubits whose readout error and edges whose CZ error are outliers (> Q3 + 3·IQR) are skipped. When
no path avoids all of them, the threshold is relaxed (k = 6, 12, then none); the level used is recorded. Among
60 randomised depth-first searches the path with the lowest Σ −log(1 − e) wins. The circuits are handed in as
device-wide `QuantumCircuit`s on those qubits, so the harness pins that layout. All 5 time points and both families of
one n share it (`meta["layout_group"] = "chain<n>"`). Classical bit k is chain site k (`meta["path"]` lists the
physical qubit of each site).

**Default job (one Open Plan job):** families `xxz_d1` (Heisenberg Δ = 1, Néel state) and `tfim_h1_z` (critical TFIM,
|0…0⟩) × n ∈ {12, 24, 48} × D + 1 = 5 time points = **30 circuits × 4 000 shots ≈ 42 QPU s**.

**`--full`:** four families (Δ = 1, 0.5; h = 1, 0.5) × 3 n × 5 = 60 circuits, plus a 40-qubit heavy-hex patch (two
families, three-colour Trotter, 10 circuits) = **70 circuits ≈ 98 QPU s**.

**`--estimator`:** the same states without measurement, with the Hamiltonian's Pauli terms as observables
(EstimatorV2), record `exp45-krylov-qd-est`. With `--zne-factors 1 3 5` this is **≈ 126 QPU s** (3× the Sampler job);
it is off by default.

dt per (family, n) comes from run.py's sweep (README §5.1). It is the lowest noiseless SKQD energy at equal shots
among the dt whose Trotter infidelity stays ≤ 0.1. The values are xxz_d1: 0.2 / 0.05 / 0.05 and tfim_h1_z:
0.2 / 0.15 / 0.1 for n = 12 / 24 / 48.

## Dry run (`fake:fez`, opt-level 3, `results/hardware/exp45-krylov-qd_dry_run.json`)

| labels (j = 0 … 4) | ISA CZ count | 2q depth | swaps | qubits |
|---|---|---|---|---|
| `xxz_d1_chain12_j*` | 0, 45, 78, 111, 144 | 0, 8, 14, 20, 26 | 0 | 12 |
| `tfim_h1_z_chain12_j*` | 0, 22, 44, 66, 88 | 0, 4, 8, 12, 16 | 0 | 12 |
| `xxz_d1_chain24_j*` | 0, 93, 162, 231, 300 | 0, 8, 14, 20, 26 | 0 | 24 |
| `tfim_h1_z_chain24_j*` | 0, 46, 92, 138, 184 | 0, 4, 8, 12, 16 | 0 | 24 |
| `xxz_d1_chain48_j*` | 0, 189, 330, 471, 612 | 0, 8, 14, 20, 26 | 0 | 48 |
| `tfim_h1_z_chain48_j*` | 0, 94, 188, 282, 376 | 0, 4, 8, 12, 16 | 0 | 48 |

How the gate counts arise:

- An XXZ bond (rxx·ryy·rzz) synthesises to 3 CZ. In the last layer before measurement the transpiler drops the
  diagonal ZZ part (`RemoveDiagonalGatesBeforeMeasure`), so those bonds cost 2 CZ. That is why ISA = logical − (n/2)
  for j ≥ 1.
- A TFIM rzz costs 2 CZ. With `--fractional` it is one RZZ gate (`n_cz_expected` in `meta`).
- Circuits j = 0 are product states: one bitstring each without noise, so they measure readout error directly.

On fake_fez the n = 48 path runs 140 141 142 143 136 123–129 118 109 110 111 98 91 92 93 79 73 74 75 59 55 54 53 39 33
34 35 19 15 14 13 12–7 17 27 26–23. The n = 24 and n = 12 paths are its prefix region. Calibration medians on the 58
qubits used: CZ error 3.6·10⁻³, readout error 7.0·10⁻³. A real device picks its own path from its live calibration.

The Estimator dry run (`exp45-krylov-qd-est_dry_run.json`) has the same layout. Its counts are higher: XXZ j = 4 has
636 CZ at n = 48, because without a measurement no layer is dropped. That job carries 3(n − 1) (XXZ) or 2n − 1 (TFIM)
observables per circuit.

## Metrics (`metrics` in the record) and how to read them

Each (family, n) is one group, `metrics.groups["<family>_chain<n>"]`. The arm called `device` (on a fake backend:
`fake_fez`) is the union of the 5 circuits' shots, 20 000 in total.

**Main fields:**

- `headline.rel_err[arm]` is (E_K − E0)/|E0| at the common subspace size `headline.K`. That size is 95 % of the
  smallest distinct in-sector count over the sampled arms, so every sampled arm reaches it, the device included.
  **This is the headline.** E_K is the lowest eigenvalue of H projected onto the first K distinct configurations of a
  random shot order. It is variational: E_K ≥ E0 for every arm, so lower is better and no referee is needed to rank
  arms. The referee E0 is `referee.method`: ED (n = 12), DMRG χ = 128 (n = 24, 48; checked against sector Lanczos at
  24 and free fermions for the TFIM), or DMRG χ = 256 on the heavy-hex patch (not exact, error estimate recorded).
- `headline.device_full_pool_rel_err` is the same quantity for all distinct device configurations, the
  equal-shot-budget number.
- `arms[arm].curve` gives the median and 2.5–97.5 % band over 8 replicates at every K of the grid. The device pool is
  re-ordered for each replicate (subsampling CI). Classical arms are re-drawn (sampling CI).

**The arms:**

- `gs_exact` samples the exact ground state: the ideal sampler.
- `trotter_noiseless` samples the noiseless versions of the same circuits (statevector at n ≤ 14, MPS χ = 64 beyond).
- `uniform_sector` is uniform in the right sector.
- `noise_model` is the noiseless samples passed through global depolarising (1 − e2)^#CZ plus readout flips, with this
  run's medians on the path.
- `cipsi` and `bfs` are classical subspaces built without any sampling.
- `+rec` marks the SQD configuration recovery for XXZ.

**Sample quality:**

- `arms.device.quality.in_sector` is the fraction of shots with the right Hamming weight (XXZ only), with
  `per_circuit_device[j].in_sector` per circuit.
- `gs_weight_captured` is the ground-state probability inside the device's subspace.
- `gs_xeb` = E[p0(x)]/Σp0². It is 1 for an ideal ground-state sampler and about 0 for uniform. Values above 1 mean the
  samples are piled on configurations that dominate the ground state, such as Néel-like strings.

**Predictions to compare with (run.py, README §5):**

- `noise_model` (the same model) and `trotter_noiseless` (the noise-free ceiling of these circuits).
- At n = 12 the fake:fez rehearsal below.
- The noiseless ⟨H⟩ of each circuit is in `items[*].exact.energy_noiseless`. It is only needed for the Estimator job.

**Estimator job:** `metrics.per_circuit[label]` holds E = Σ c_k ⟨P_k⟩ ± SE against `E_noiseless`. Local testing mode
ignores resilience options, so the fake rehearsal of this path is unmitigated.

## Commands (in `experiments/45-krylov-quantum-diagonalization`; `--job` needs the same `--n/--D/--families/--full/--heavy-hex` as `--submit`)

```bash
uv run python scripts/hardware_run_ibm.py --backend fake:fez                          # dry run -> results/hardware/exp45-krylov-qd_dry_run.json
uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit --n 12          # local noisy rehearsal, n = 12 only (~4 min)
uv run python scripts/hardware_run_ibm.py --backend fake:fez --estimator --zne-factors 1 3 5   # Estimator dry run
export QISKIT_IBM_TOKEN=...            # IBM Cloud API key; optional QISKIT_IBM_INSTANCE=<CRN>
uv run python scripts/hardware_run_ibm.py --backend ibm_fez                           # real-device dry run (path from live calibration)
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait        # 30 circuits ≈ 42 QPU s -> exp45-krylov-qd_pending_<JOB>.json
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --job <JOB>               # read-only fetch + analysis -> exp45-krylov-qd_ibm_fez_<JOB>.json
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --full --submit --no-wait # optional: 70 circuits ≈ 98 QPU s
uv run python run.py --hardware results/hardware/exp45-krylov-qd_ibm_fez_<JOB>.json   # offline: re-check, CIs, sector leakage, figures
```

The local rehearsal covers n = 12 only. With the fake backend's noise model, Aer runs one statevector trajectory per
shot, which is about 20 s per 4 000-shot circuit at 12 qubits. At 24 qubits that cost grows by 2¹², too slow for the
shared CPU. The harness picks Aer's method itself, so a matrix-product-state rehearsal at n = 24 or 48 is not
available through it. run.py's `noise_model` arm stands in at those sizes.

`--job` rebuilds the circuits, so it re-finds the paths from the calibration at fetch time. Counts are indexed by chain
site (classical bit k = site k), so the analysis does not depend on which qubits were used. The submitted paths stay in
the pending record (`items[*].meta.path`). Only the noise-model medians are re-read on the rebuilt path. In the final
record, `items[*].meta.path`, `items[*].physical_qubits` and the top-level `calibration` therefore describe the
fetch-time rebuild, not the qubits that ran: for job `db3ll7imb58s73880ej0` all three paths differ (Outcome below).
`run.py --hardware` takes the submitted paths and the submission-time calibration from the pending record.

## Rehearsal on `fake:fez` (n = 12)

Record `results/hardware/exp45-krylov-qd_fake_fez_local.json`: 10 circuits × 4 000 shots, Aer with the fake backend's
calibration noise, 221 s of simulation. Its samples are the `fake_fez` arm of `run.py` (README §5.5).

**`xxz_d1_chain12`:**

- In-sector fraction per circuit j = 0 … 4: 0.927, 0.824, 0.732, 0.682, 0.635 (Wilson half-width ≈ 0.01). run.py's
  depolarising + readout model predicts 0.933, 0.831, 0.782, 0.714, 0.680 (`results.json →
  metrics.hardware_predictions.xxz_d1["12"].noise_model_in_sector_per_circuit`).
- Pooled: 0.760 [0.754, 0.766], 716 distinct in-sector configurations, ground-state weight captured 0.996, XEB_gs
  0.95 ± 0.01.
- Full-pool relative error 3.0·10⁻³.
- At the common size K = 445: device 0.032, noiseless Trotter 0.029, noise model 0.038, exact-ground-state samples
  0.0030, CIPSI 0.0067, uniform 0.27.
- Configuration recovery (`fake_fez+rec`) gives 0.053 at the same K, worse than raw.

**`tfim_h1_z_chain12`:**

- 1 436 distinct configurations, full-pool relative error 0.0145.
- At K = 1 275: device 0.019, noiseless Trotter 0.018, noise model 0.026, exact-ground-state samples 0.015, CIPSI
  0.011.

The record's analysis runs the noise model with the medians on the n = 12 path (CZ 3.1·10⁻³, readout 5.5·10⁻³),
which are the values run.py uses, so its arm numbers equal README §5.5. The model is optimistic by up to 0.05 in sector
fraction from j = 2 on, since it has no 1q, idle or T1 error.

At n = 12 the noisy samples are about as good as the noiseless ones at equal K. The sector is tiny (924 states), and any
extra configuration helps there. The n = 24 / 48 predictions, where noise does cost energy, are in README §5.2–5.3.

**Reproducibility.** Two rehearsals with the same `--seed 0` gave different counts (pooled in-sector fraction 0.756
vs 0.760). `qcore.hwjob`'s local seeding does not make the fake-backend SamplerV2 deterministic. A 12-qubit X/measure
circuit run twice through `make_sampler(FakeFez, 2000, seed=0)` already returns different counts; this is reported to
the main session. The README numbers come from the record that is committed.

**Estimator rehearsal** (`exp45-krylov-qd-est_fake_fez_local.json`, n = 12). `--zne-factors 1 3 5` was requested, but
local testing mode ignores resilience options, so these energies are unmitigated:

| circuit | XXZ ⟨H⟩ | XXZ noiseless | TFIM ⟨H⟩ | TFIM noiseless |
|---|---|---|---|---|
| j = 0 | −10.77 ± 0.08 | −11.00 | −10.91 ± 0.06 | −11.00 |
| j = 4 | −8.73 ± 0.09 | −10.83 | −10.22 ± 0.07 | −11.23 |

## `--full` dry run (`results/hardware/full/exp45-krylov-qd_dry_run.json`)

70 circuits ≈ 98 QPU s on 71 distinct qubits, all SWAP-free. The 40-qubit heavy-hex patch on fake_fez is qubits 77 84
78 85 89 86 88 90 92 87 91 97 98 112 107 111 108 110 145 109 120 144 142 146 118 130 121 143 147 129 122 136 137 128
123 127 124 126 125 117, in RCM order: 41 edges, 2 hexagons. Gate counts on the patch:

- `xxz_d1_hh40_j1 … j4`: 186 / 342 / 498 / 654 CZ, 2q depth 14 / 26 / 38 / 50 (three edge colours).
- `tfim_h1_z_hh40_j1 … j4`: 82 / 164 / 246 / 328 CZ, 2q depth 6 / 12 / 18 / 24.

## Outcome (`ibm_fez`, 2026-10-08)

- **Job.** `db3ll7imb58s73880ej0` on `ibm_fez`: the default job, 30 circuits × 4 000 shots, opt level 3, with no DD,
  twirling or mitigation.
  - Submitted at 08:55 UTC: `results/hardware/exp45-krylov-qd_pending_db3ll7imb58s73880ej0.json`.
  - Fetched at 14:02 UTC: `results/hardware/exp45-krylov-qd_ibm_fez_db3ll7imb58s73880ej0.json`.
  - All circuits are SWAP-free, and the ISA CZ counts equal the dry-run table above.
- **QPU time.** 33 s billed, against an estimate of 42 s.
- **Usage** (instance, 600 s per 28-day window):
  - at submission: 263 s consumed, 337 s remaining;
  - after the fetch: 471 s consumed, 129 s remaining.

  The 208 s between the two include the other wave-2 jobs; this job's share is its 33 s.
- **Paths that ran.** From the pending record's `items[*].meta.path`; classical bit k = chain site k. 50 distinct
  qubits:
  - n = 12: 97 107 106 105 117 125 124 123 136 143 142 141.
  - n = 24: 141 142 143 136 123 124 125 117 105 106 107 108 109 110 111 98 91 90 89 78 69 70 71 58.
  - n = 48: 141 142 143 136 123 124 125 117 105 106 107 108 109 110 111 98 91 90 89 88 87 86 85 77 65 66 67 68 69 70
    71 58 51 50 49 48 47 46 45 37 25 24 23 16 3 4 5 6.
- **Paths in the final record.** Its `items[*].meta.path` and `physical_qubits` are the fetch-time rebuild, not the
  qubits that ran, and they differ for all three n (n = 12: 110 109 108 107 106 105 117 125 124 123 122 121). The
  counts are site-indexed, so only the analysis's noise-model medians are affected (README §5.9).
- **Calibration:**

  | snapshot | qubits | CZ error median (max) | readout median (max) | T1 / T2 medians |
  |---|---|---|---|---|
  | submission (pending record; last update 2026-10-08 15:06 +07:00) | the 50 that ran | 2.73 × 10⁻³ (8.3 × 10⁻³) | 0.83 % (5.9 %) | 126 / 81 µs |
  | fetch (final record's `calibration`; last update 20:47 +07:00) | 52 on the rebuilt paths | 2.60 × 10⁻³ (9.1 × 10⁻³) | 0.80 % (3.1 %) | 123 / 84 µs |
  | record's noise-model medians (rebuilt paths, fetch time) | n = 12 / 24 / 48 | 2.45 / 2.27 / 2.58 × 10⁻³ | 0.71 / 0.84 / 0.80 % | – |
  | `fake:fez` paths (run.py's predictions) | n = 12 / 24 / 48 | 3.11 / 3.12 / 3.48 × 10⁻³ | 0.55 / 0.50 / 0.71 % | – |

  The j = 0 product states measure readout on the qubits that ran (`results/hardware_analysis.json → readout_j0`):
  - P(1 → 0): median 0.94–1.11 %;
  - P(0 → 1): median 0.41–0.64 %;
  - the worst site is 5.0 %: site 24 of the n = 48 path, qubit 65.
- **Result** (README §5.9; every number is in `results/hardware_analysis.json`; figure `results/hardware_ibm_fez.png`):
  - **Equal K at n = 48.**

    | | XXZ (K = 2 219) | TFIM (K = 8 139) |
    |---|---|---|
    | device | 0.291 [0.290, 0.292] | 0.106 [0.105, 0.106] |
    | noiseless | 0.268 | 0.0988 |
    | noise model | 0.274 | 0.110 |
    | CIPSI | 0.207 | 0.0787 |

  - **XXZ sector fraction at j = 4.** 0.577 / 0.275 / 0.089 at n = 12 / 24 / 48, against 0.706 / 0.488 / 0.229 from
    the model. That is an effective 4.8–5.5 × 10⁻³ per CZ, with the excess excitation concentrated on qubits 49, 143,
    3, 5, 109 and 25.
  - **Against the n = 12 rehearsal above.**
    - In-sector fraction per circuit: device 0.907, 0.756, 0.699, 0.618, 0.577; `fake:fez` 0.927, 0.824, 0.732,
      0.682, 0.635.
    - At K = 445: device 0.0315 [0.0238, 0.0398], `fake:fez` 0.032.
- **Re-check.** `run.py --hardware` re-runs `analyse()` on the stored counts:
  - all 2 826 arm numbers of `metrics.groups` agree to ≤ 10⁻¹¹;
  - 320 of 322 classical references agree to ≤ 10⁻¹³;
  - the other two are off-headline and change from re-run to re-run: the oracle top-K at K = 64–128 (XXZ n = 12) and
    CIPSI at K = 11 527 (TFIM n = 48).
- **For the next `--job`** (for example after `--full`): take the paths from the pending record, as experiment 46's
  script does, so that the record's metadata and noise medians describe the qubits that ran. This is not changed here,
  because the `--job` path cannot be tested without a key.
