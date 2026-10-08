# Experiment 46 on IBM hardware: verifiable random circuits at 20 to 151 qubits

`scripts/hardware_run_ibm.py` (harness `qcore.hwjob`) submits one SamplerV2 job. The job holds random Haar-SU(2) + CZ brickwork circuits on the native heavy-hex graph, at three region sizes, in three forms whose ideal output is known exactly at any size. It also holds one copy of an experiment-36 circuit as a drift anchor. Circuits are written on explicit physical qubits, so every embedding is SWAP-free by construction. The harness pins the trivial layout of these full-width circuits and refuses to submit if a SWAP were needed. **Default job: 22 circuits × 4 000 shots ≈ 31 QPU s. `--full`: 59 circuits ≈ 83 QPU s.**

## What is built (read from the backend at build time, `verifiable_rcs.device`)

1. **Usable chip.** Couplers whose error is above min(5 × median, 0.05) are dropped. On `fake:fez` that removes 12 couplers, among them the 7 that report error 1.0. The largest connected remainder is the *chip*: 151 of 156 qubits on `fake:fez`, 163 couplers.
2. **Core.** Readout outliers (above 5 × median, so 3.8 % on `fake:fez`) are kept out of the *core*, which holds 66 qubits on `fake:fez`. The small regions are grown inside the core first.
3. **Colouring.** A 3-edge-colouring (heavy-hex is bipartite with maximum degree 3) gives the CZ layer of cycle k: all couplers of colour k mod 3.
4. **Patches and regions.** Nested connected *patches* of ≈ 20 qubits are grown from the core's centre: 20, 13, 11, 22, 2, 20, 20, 23, 20 qubits on `fake:fez`. The regions n20 ⊂ n40 ⊂ n80 ⊂ chip are prefixes of that list, with 20 / 44 / 88 / 151 qubits. A patch carries the same gates in every region that contains it, because the angles are drawn per device qubit.

The partition, the colouring and the calibration used are stored in the record (`args.chip_info`). `--job` reloads them from the pending record, so the rebuilt circuits are the submitted ones even after the device has recalibrated.

| family | circuit | exact referee | default | `--full` adds |
|---|---|---|---|---|
| A mirror | U (d cycles) · barrier · random Pauli layer · barrier · Ũ, where Ũ is the Pauli-frame quasi-inverse (each inverse 1q gate conjugated by the propagated frame; Proctor et al. 2022) | one target bitstring, any n, O(n d) | n20/40/80 × d ∈ {4, 8, 16} | chip; d = 2; seed 1 at d = 8 |
| B patch XEB | U with every CZ between patches removed | exact 2^m probabilities per patch (qcore `aer` statevector, m ≤ 24) | n20/40/80 × d ∈ {4, 8} | chip; d = 12 |
| C Clifford + T | random-Clifford mirror core with k T gates at random slots | exact output distribution, ≤ 2^k strings, by Pauli propagation (Stim) | n20/40/80 × (d, k) ∈ {(8, 0), (8, 8)} | chip; (d, k) ∈ {4, 8} × {0, 4, 8} |
| X36 anchor | experiment 36's own `chain20_d08_s0`, laid out by VF2 as in 36 | exact 2^20 probabilities, plus 36's ibm_fez number on the same circuit | d = 8 | d = 4, 12 |

## Dry run (`fake:fez`, opt level 1, 4 000 shots)

| label | n | 2q (CZ) = logical | 2q depth | sx | x | swaps |
|---|---|---|---|---|---|---|
| A_n20_d04 / d08 / d16 | 20 | 54 / 106 / 206 | 8 / 16 / 32 | 296 / 504 / 904 | 8 / 12 / 12 | 0 |
| B_n20_d04 / d08 | 20 | 27 / 53 | 4 / 8 | 148 / 252 | 0 | 0 |
| C_n20_d08_k0 / k8 | 20 | 106 / 106 | 16 | 178 | 51 | 0 |
| A_n40_d04 / d08 / d16 | 44 | 126 / 248 / 478 | 8 / 16 / 32 | 680 / 1 168 / 2 088 | 18 / 21 / 25 | 0 |
| B_n40_d04 / d08 | 44 | 58 / 115 | 4 / 8 | 320 / 548 | 0 | 0 |
| C_n40_d08_k0 / k8 | 44 | 248 / 248 | 16 | 390 | 123 | 0 |
| A_n80_d04 / d08 / d16 | 88 | 258 / 508 / 994 | 8 / 16 / 32 | 1 384 / 2 384 / 4 328 | 39 / 49 / 48 | 0 |
| B_n80_d04 / d08 | 88 | 114 / 226 | 4 / 8 | 632 / 1 080 | 0 | 0 |
| C_n80_d08_k0 / k8 | 88 | 508 / 508 | 16 | 810 | 242 | 0 |
| X36_chain20_d08_s0 | 20 | 76 | 8 | 344 | 0 | 0 |

- **Qubits.** n20 = {4–15, 17–19, 25–27, 30, 31}. The 88 qubits used have a median readout error of 0.74 % (maximum 5.8 %) and a median 2q error of 3.9·10⁻³.
- **Snapshot maximum.** The harness snapshot reports `two_qubit_error_max = 1.0`. That value belongs to a broken coupler between two used qubits, which no circuit touches because the partition dropped it.
- **The T gates are free.** C_k0 and C_k8 compile to identical pulse counts. T is a virtual rz on Heron.
- **Chip scale (`--full`).** A_chip has 242 / 452 / 894 / 1 756 CZ at d = 2 / 4 / 8 / 16. B_chip has 194 / 387 / 568 CZ at d = 4 / 8 / 12. All are SWAP-free. Record: `results/hardware/full/exp46-verifiable-rcs_dry_run.json`.

## Metrics (`metrics` in the record) and how to read them

- **`A[label]`** (mirror circuits).
  - `p_success`: probability of the exact target string, with a Wilson CI.
  - `gamma`: Proctor's polarisation, Σ_w h_w (−1/2)^w with w the Hamming distance to the target, ± its shot SE.
  - `per_qubit_success`: the per-qubit error map, as P(bit = target bit).
  - `hamming_hist`: the histogram of Hamming distances.
  - `F_pred_cal` / `F_pred_cal_proc`: the digital error model of the ISA circuit, Π(1 − e) with the reported errors (experiment 36's model) / with process infidelity (1.25 e per CZ, 1.5 e per 1q pulse).
- **`per_size[n].A_fit_p_success`** (headline) and `A_fit_gamma`. These fit P(d) = A·f^(2d), since a mirror of depth d runs 2d cycles. f is the fidelity per cycle (one SU(2) layer + one CZ colour layer), and A carries SPAM. `A_eps_lumped` = 1 − f^(1/c), with c the CZ per cycle of that region. It is the number to set against experiment 36's 4.0·10⁻³ per CZ.
- **`B[label]`** (patch XEB).
  - `patches[j].ratio`: the linear XEB of the device substrings against the exact patch distribution, divided by the ideal XEB 2^m Σp² − 1 (experiment 36's estimator), with its SE.
  - `product_ratio`: the product over patches of ≥ 8 qubits, with a shot-bootstrap SE.
  - `per_size[n].B_fit`: the fit F_B(d) = A f^d.
  - **Read it as an upper bound.** In the rehearsal the ratio exceeds the Pauli twin's no-error probability by 1.15× at d = 4, growing to 2.0× at d = 16 (README §5.4). Heavy-hex 20-qubit patches are far from Porter–Thomas, with ideal XEB 3–23, and local errors keep the heavy outputs.
- **`B_same_patch_across_n`** (crosstalk test). It compares the *same* patch circuit measured inside the 20-, 44- and 88-qubit regions. The value to watch is `z_smallest_minus_largest`. A positive z well above 2 on the device means the patch loses fidelity when its neighbours run, which is crosstalk / spectator error that no calibration number and no fake backend contains.
- **`C[label]`** (Clifford + T).
  - `metrics.F_xeb`: E_dev[p(x)] / Σp², the fidelity of a globally depolarised output, for the exact sparse distribution.
  - `lambda_det`: the mean polarisation of the qubits whose exact ⟨Z⟩ = ±1.
  - `lambda_T`: the least-squares scale of the T-affected qubits' ⟨Z⟩ against exact.
  - `marg_err` (and `_scaled`, after multiplying exact by λ_det) and `zz_err` on the region's couplers.
  - `floor`: the same numbers for ideal samples at the same shot count.
  - Expect λ_T ≈ λ_det, because the T gates are virtual.
- **`X36`.** The XEB ratio of experiment 36's chain circuit, with `exp36_same_circuit` = 36's ibm_fez value for the identical circuit and `z_vs_exp36`.
- **`headline`.**
  - `rows`: f per cycle and ε per CZ per size, for A and B, against the calibration model (both forms) and experiment 36's f scaled by CZ count.
  - `extrapolation.{A, B, A+B}.constant.F` (with `F_ci95`): the gate-level fidelity of the chip-scale depth-8 forward circuit, (1 − ε)^(c_chip·8), from the ε measured at n ≤ 88. `linear_in_n` is a sensitivity check that needs ≥ 3 sizes.
  - `calibration_direct_chip`: the digital error model of that chip-scale circuit itself.
  - `exp36_scaled`: 36's chain value applied to it.

## Rehearsal on `fake:fez` (`--submit` on a fake backend; `results/hardware/exp46-verifiable-rcs_fake_fez_local.json`)

**How the rehearsal runs.** `verifiable_rcs.rehearsal.LocalPauliSampler` replaces the runtime's local sampler on fake backends only. It simulates the calibration's Pauli twin exactly: depolarising noise with the reported average infidelities after sx / x / cz, and symmetric readout flips. It picks the method per connected component:

- Aer stabilizer for Clifford circuits;
- exact Clifford+T trajectories (Stim) for C;
- shared-trajectory MPS or statevector for Haar circuits.

A circuit whose estimate exceeds 120 s is skipped (zero shots, listed).

**Coverage.** 400 shots, 196 s wall. 14 of 22 circuits ran. Skipped:

- A n20 d16, all A at n ≥ 44 except n40 d4. The Haar mirrors past the MPS / statevector budget are predicted by the Clifford twin in `results/results.json` instead.
- C k8 at n ≥ 44.

**Results.**

| | n = 20 | n = 44 | n = 88 |
|---|---|---|---|
| A P(target), d = 4 / 8 | 0.527 [0.479, 0.576] / 0.345 [0.300, 0.393] (calibration, process infidelity: 0.507 / 0.325) | 0.237 [0.198, 0.282] at d = 4 (0.224) | Clifford twin (4 000 shots): 0.071 / 0.009 / 0.0003 |
| A f per cycle | 0.948 ± 0.010 → ε = 8.0·10⁻³ per CZ | twin 0.889 ± 0.008 → ε = 7.6·10⁻³ | twin 0.773 ± 0.017 → ε = 8.1·10⁻³ |
| B product ratio, d = 4 / 8 | 0.80 ± 0.11 / 0.72 ± 0.07 (calibration, process infidelity: 0.65 / 0.52) | 0.59 ± 0.11 / 0.44 ± 0.07 | 0.53 ± 0.11 / 0.21 ± 0.04 |
| C d = 8: F_xeb (k = 0) / λ_det | 0.372 ± 0.023 / 0.785 ± 0.013; k = 8: F 0.354, λ_det 0.779, λ_T 0.774 | 0.165 ± 0.019 / 0.798 | 0.005 ± 0.003 / 0.795 |

**What the rehearsal shows.**

- **Same patch, growing regions.** The same patch inside growing regions gives |z| ≤ 1.1 on all six patch × depth pairs, as it must: the twin has no crosstalk.
- **X36 anchor.** The ratio is 0.62 ± 0.08 against 0.679 ± 0.030 measured by experiment 36 on ibm_fez for the same circuit.
- **Extrapolation to the chip.** The chip-scale depth-8 gate-level fidelity extrapolates to F = 0.030 [0.008, 0.115] from A and 0.036 [0.013, 0.105] from A + B. The calibration model of that circuit itself gives 0.028 (process infidelity). Experiment 36's chain value would give 0.175.

**Same job, second seed.** run.py rehearses the same job with another seed and gets A f = 0.958 ± 0.009 at n = 20. README §5 has the Clifford twin at every n and the calibration model.

## Outcome (`ibm_fez`, 2026-10-08)

- **Job.** `db3l1qslf4us73c1h0sg` on `ibm_fez`: the default job, 22 circuits × 4 000 shots, opt level 1, with no DD, twirling or mitigation. It was submitted at 08:14 UTC (pending record) and fetched at 08:42 UTC (`results/hardware/exp46-verifiable-rcs_ibm_fez_db3l1qslf4us73c1h0sg.json`). No circuit was skipped and all are SWAP-free.
- **QPU time.** 25 s billed, against an estimate of 30.8 s.
- **Usage** (instance, 600 s per 28-day window):
  - at submission: 168 s consumed, 432 s remaining;
  - after the fetch: 263 s consumed, 337 s remaining.

  The 95 s between the two include the other wave-2 jobs submitted in the same session; this job's share is its 25 s.
- **Regions actually used**, from the live calibration and pinned in `args.chip_info`:
  - **Chip.** 152 qubits and 164 usable couplers, coloured 63 / 57 / 44. Twelve couplers were dropped, 4 of them reporting error 1.0 (27–28, 32–33, 71–72, 72–73). Qubits 27, 32, 57 and 72 are off the chip.
  - **Core.** 13 readout outliers above 4.8 % are kept out of the 114-qubit core.
  - **Patches.** 24, 20, 14, 20, 21, 15, 2, 14, 16, 1, 2 and 3 qubits.
  - **Nominal regions:** n20 = 24 qubits {38, 39, 49–53, 58, 66–71, 77, 78, 84–91}. n40 = 44 qubits, which adds {0–4, 16, 20–26, 36, 37, 44–48}. n80 = 99 qubits; the list is in `results/hardware_analysis.json` → `calibration.regions`. On `fake:fez` the same regions had 20 / 44 / 88 qubits.
  - **X36 anchor.** Laid out by VF2 on 3–5, 16, 23–25, 37, 45–51, 58 and 68–71. Experiment 36 used 89–146; no qubit is shared.
- **Calibration** (the submission snapshot the analysis uses, last update 2026-10-08 14:22 +07:00; the record's top-level `calibration`, taken at the fetch, has the same values):

  | qubits | CZ error median (max) | readout median (max) | other |
  |---|---|---|---|
  | the 99 qubits used (102 couplers) | 2.6 × 10⁻³ (1.3 × 10⁻²) | 0.88 % (4.8 %) | sx median 3.1 × 10⁻⁴; T1 / T2 medians 122 / 82 µs |
  | n20 region | 2.8 × 10⁻³ (7.8 × 10⁻³) | 1.1 % (4.2 %) | |
  | `fake:fez` twin, its 88 qubits | 3.9 × 10⁻³ | 0.74 % | |

- **Result** (README §5.9; numbers in `results/hardware_analysis.json`):
  - **A mirrors.**
    - Error per CZ: 6.6 [4.1, 9.1] × 10⁻³ at 24 qubits and 7.4 [5.0, 9.7] × 10⁻³ at 44, against the twin's 7.7 / 7.6 and experiment 36's 4.0.
    - At 99 qubits there was no signal past d = 4 (40 / 4 000 at d = 4, 0 at d = 8 and 16), so only the lower limit ε > 8.4 × 10⁻³ (d = 4 → 8) is available.
  - **B same-patch test.** |z| ≤ 2.1, with a combined factor of 1.03 [0.96, 1.11]: no crosstalk on decoupled patches.
  - **C.** λ_T matches the k = 0 polarisation of the same qubits within 0.021.
  - **X36 anchor.** 0.539 ± 0.024, against 0.679 ± 0.030 in experiment 36 on other qubits.
  - **Chip-scale extrapolation.** F(chip, 8) = 0.046 [0.022, 0.097].
- **Re-check.** `run.py --hardware` rebuilds the circuits from the pinned partition and re-runs the analysis on the stored counts. It reproduces all 2 413 numbers of the record's `metrics` exactly.

## Commands (in `experiments/46-verifiable-large-rcs`)

```bash
uv run python scripts/hardware_run_ibm.py --backend fake:fez                         # dry run -> results/hardware/exp46-verifiable-rcs_dry_run.json
uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit --shots 400    # local Pauli-twin rehearsal, ≈ 3-4 min
uv run python scripts/hardware_run_ibm.py --backend fake:fez --full --out results/hardware/full   # --full dry run (83 QPU s)
export QISKIT_IBM_TOKEN=...            # IBM Cloud API key; optional QISKIT_IBM_INSTANCE=<CRN>
uv run python scripts/hardware_run_ibm.py --backend ibm_fez                          # real dry run: regions from today's calibration
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait       # -> results/hardware/exp46-verifiable-rcs_pending_<JOB>.json
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --job <JOB>              # read-only fetch + analysis (partition reloaded from the pending record)
uv run python run.py --hardware results/hardware/exp46-verifiable-rcs_ibm_fez_<JOB>.json   # offline: derived tables + figures
```

`--sizes 20 40 80 chip`, `--a-depths`, `--b-depths`, `--c-variants 8:0 8:8`, `--circuit-seeds` and `--anchor-depths` select subsets. `--chip-json FILE` pins a partition from any record. `--dd` / `--twirl` are refused on fake backends, because the Pauli twin does not model them. On the device they are allowed but untested here.
