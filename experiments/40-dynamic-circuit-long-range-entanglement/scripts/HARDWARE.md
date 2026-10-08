# Experiment 40 on IBM hardware: unitary vs dynamic-circuit GHZ states on one Heron path

`scripts/hardware_run_ibm.py` (harness `qcore.hwjob`, NAME `exp40-dynamic-ghz`) prepares GHZ states on a SWAP-free
path of the device in three ways and measures each in the Z and the X basis:

- **A `unitary`**: H on the centre qubit, CX ladder outwards (CZ depth n/2, the depth-optimal unitary on a line);
- **B `dynamic`**: Bell pairs → fusion CX → mid-circuit measurement of n/2 − 1 qubits → `reset` → re-attach CX →
  one `if_test` per block whose condition is the XOR of up to ≈ n/4 mid-circuit bits (a classical expression) → X on the
  block (CZ depth 3 at every n);
- **C `deferred`**: B without the `if_test`s; the Pauli frame is XOR-ed into the Z readout in software.

Default job: n ∈ {8, 16, 32, 64, 100} (clipped to the path) × {A, B, C} × {Z, X} = **30 circuits × 4 000 shots in one
SamplerV2 job**, labels `<protocol>_n<NNN>_<Z|X>@<qubit tag>`. `--full` adds the parity oscillations at n = 8 for A and B
(2 × 9 phases; C cannot defer a frame through a non-Pauli basis), n = 128 if the path allows it (it does not on fake_fez),
and two readout-calibration circuits (|0…0⟩, |1…1⟩ on the whole path, used for readout mitigation): 50 circuits.

**Layout.** At build time the script drops calibration outliers (couplers with CZ error ≥ max(0.05, 10× median),
which includes the "broken" error-1.0 couplers; qubits with readout ≥ max(0.10, 10× median) or T1/T2 < 0.1× median),
finds the longest simple path (branch-and-bound + local search, ≈ 2–6 s) and, per n, the window minimising
Σ e_cz + Σ e_ro + Σ 1.5 µs/T2, oriented so that the mid-circuit-measured qubits have the lower readout error. Circuits
are written on explicit physical qubits (backend-wide registers); `qcore.hwjob` pins the trivial layout for such
circuits at every optimisation level, and this script defaults to `--opt-level 1` (enough for 1q-gate merging); the
harness still refuses any SWAP. The script prints the path as a `--path …` argument; keep it — a
`--job` re-analysis on a later calibration would otherwise search a different path, and the qubit tag in every label
makes the harness refuse the mismatch instead of analysing with the wrong qubits.

**QPU estimate: 49 QPU s** = 10 static circuits × 1.4 s + 20 dynamic circuits × 1.4 s × 1.25. The factor 1.25
(`--dyn-cost`) is a budgeting assumption: the mid-circuit readout + reset + feed-forward add ≈ 5 µs to a ≈ 350 µs shot
(+1.5 %), but IBM does not publish the per-circuit control-system overhead of dynamic circuits. `--full` adds
9 × 1.4 s (A phases) + 9 × 1.4 × 1.25 s (B phases) + 2 × 1.4 s (readout calibration) ≈ 31 s: **≈ 80 QPU s** in all.

## Dry run (`fake:fez`, opt-level 1)

| label (Z and X) | CZ | CZ depth | 2q depth (harness) | swaps | qubits | mid-circuit meas. | `if_else` | `reset` | duration (harness) |
|---|---|---|---|---|---|---|---|---|---|
| unitary_n008 | 7 | 4 | 4 | 0 | 8 | 0 | 0 | 0 | 2.02 µs |
| dynamic_n008 | 10 | 3 | 5 | 0 | 8 | 3 | 3 | 3 | — (model 6.1 µs) |
| deferred_n008 | 10 | 3 | 3 | 0 | 8 | 3 | 0 | 3 | 5.08 µs |
| unitary_n016 | 15 | 8 | 8 | 0 | 16 | 0 | 0 | 0 | 2.45 µs |
| dynamic_n016 | 22 | 3 | 7 | 0 | 16 | 7 | 7 | 7 | — (model 6.1 µs) |
| deferred_n016 | 22 | 3 | 3 | 0 | 16 | 7 | 0 | 7 | 5.08 µs |
| unitary_n032 | 31 | 16 | 16 | 0 | 32 | 0 | 0 | 0 | 3.31 µs |
| dynamic_n032 | 46 | 3 | 11 | 0 | 32 | 15 | 15 | 15 | — (model 6.1 µs) |
| deferred_n032 | 46 | 3 | 3 | 0 | 32 | 15 | 0 | 15 | 5.08 µs |
| unitary_n064 | 63 | 32 | 32 | 0 | 64 | 0 | 0 | 0 | 5.04 µs |
| dynamic_n064 | 94 | 3 | 19 | 0 | 64 | 31 | 31 | 31 | — (model 6.1 µs) |
| deferred_n064 | 94 | 3 | 3 | 0 | 64 | 31 | 0 | 31 | 5.08 µs |
| unitary_n100 | 99 | 50 | 50 | 0 | 100 | 0 | 0 | 0 | 7.02 µs |
| dynamic_n100 | 148 | 3 | 28 | 0 | 100 | 49 | 49 | 49 | — (model 6.1 µs) |
| deferred_n100 | 148 | 3 | 3 | 0 | 100 | 49 | 0 | 49 | 5.10 µs |

- On fake_fez the path has **107 qubits** (dropped qubits 94, 113, 149, 150; dropped couplers 27–28, 31–32, 32–33,
  68–69, 80–81, 106–107, 139–155 (error 1.0) and 153–154 (0.05)). Windows: n = 8, 16 start at qubit 36
  (36 21 22 23 16 3 4 5 …), n = 32 at 88, n = 64 at 56, n = 100 runs 130 … 141 (reversed). The longest path of the
  *unpruned* graph has 129 qubits but crosses six error-1.0 couplers.
- "2q depth (harness)" counts each `if_else` box as a two-qubit layer and serialises boxes that read the same classical
  bits (qiskit's DAG); the CZ depth of B is 3. Whether the controller runs the 49 `if_test`s of n = 100 in parallel or
  in sequence is exactly what B − C measures on the device.
- `physical_qubits` of each item are the qubits the circuit touches (= `meta.window`, in path order there); the
  metrics list them per (n, protocol) in position order. The record's top-level `calibration` snapshot is the
  harness's summary over *all* CZ entries among the used qubits (on fake_fez it reports a maximum of 1.0 from a
  coupler the circuits never use); the couplers actually used have a maximum CZ error of 0.016
  (`calibration_on_qubits` per row after a run).
- `duration (harness)` = `isa.estimate_duration` (None for circuits with control flow); the model duration of B
  assumes a 1 µs feed-forward latency.

## Metrics (`metrics` in the record) and how to read them

- `per_circuit_pair["<protocol>_n<N>"]`: `measured.raw` and `measured.mit` (readout-mitigated) each with every
  ⟨Z_i Z_i+1⟩ (`zz`, `zz_se`), `p_z` = P(0…0) + P(1…1), `x_all` = ⟨X^⊗n⟩, **`F_TG`** (Tóth–Gühne generator bound),
  **`F_pop`** = P_Z − (1 − ⟨X^⊗n⟩)/2 (two-setting bound, ≥ F_TG) with bootstrap SE and 95 % CI, `witness` = 1 − 2F_pop,
  `gme_certified_2se` (F_pop − 2 SE > 1/2). `exact` = 1 for every generator (Stim). `stim_model` = the calibration
  noise model on the same physical qubits (raw and mitigated; t_ff = `--t-ff-us`), `stim_model_tff0` (B only) the same
  with zero feed-forward latency; `z_vs_model_F_pop`. B and C also carry `ff_contrast` (⟨ZZ⟩ across each corrected
  block's inner boundary when its XOR condition was 0 vs 1: a misfiring conditional X lowers the c = 1 side by ≈ 2×
  its error rate; C has no conditional gates, so its contrast is the baseline set by asymmetric mid-circuit readout —
  read B's contrast against C's) and `mid_bits` (means of the mid-circuit bits, ideal 0.5). C carries
  `control_no_frame`: its own data with the mid-circuit outcomes ignored (populations collapse — the classical
  information is what makes the state long-range).
- `comparisons[n]`: **B − C** (cost of real feed-forward), **C − A** (cost of mid-circuit measurement + reset + their
  idle time), B − A, each for F_pop, ⟨X^⊗n⟩, P_Z with SE and z; and **`t_ff_estimate`** = ln(⟨X^⊗n⟩_C/⟨X^⊗n⟩_B) /
  Σ_q 1/T2_q, the effective feed-forward latency in µs (B idles every qubit t_ff longer than C; conditional-gate errors
  neglected) with a delta-method SE — ≈ ±0.3 µs at n = 8–16 with 4 000 shots, `None` once ⟨X^⊗n⟩ < 3 SE. This is the
  number the Stim model had to assume (1 µs); the local rehearsal has no latency and must give ≈ 0.
- `parity_oscillations` (`--full`): C = coherence, F_po = (P_Z + C)/2 (an estimate, must lie above F_pop).
- `readout_calibration` (`--full`): per-qubit a = P(1|0), b = P(0|1) used by the mitigation.
- How to read it: below n ≈ 16 every protocol should certify GME raw; from n = 32 on the raw bounds are negative in
  the model (readout alone costs ≈ 3 Σ e_ro) and only the per-generator numbers and their agreement with the model
  carry information; at n ≥ 64 ⟨X^⊗n⟩ is predicted below the 4 000-shot noise floor (SE 0.016), a null test.

## Local rehearsal (`--backend fake:fez --submit`)

The harness's automatic Aer method fails above ≈ 30 noisy qubits, so on fake backends this script swaps the sampler
for Aer `matrix_product_state` with the fake backend's noise model and schedules the ISA circuits with explicit delays
(qiskit-ibm-runtime's dynamic-circuit ALAP scheduler) so that Aer's relaxation noise acts on idle qubits
(`src/dynamic_entanglement/job.py: LocalMPSSampler`; `--rehearsal-no-idle` turns the delays off). Aer models no
feed-forward latency, so its B is compared with the Stim model at t_ff = 0. Cost on a shared laptop at 300 shots: 0.2–4 s per
circuit at n ≤ 16, 3–30 s at n = 32, 15–80 s at n = 64–100 (dynamic circuits cost most); `run.py` uses 300 shots.

**Rehearsal on `fake:fez`** (`--submit --shots 300`, 225 s for the 30 circuits on a heavily shared laptop; record
`results/hardware/exp40-dynamic-ghz_fake_fez_local.json`). F_pop (raw) ± bootstrap SE vs the Stim model on the same
qubits (B at t_ff = 0, since Aer has no latency):

| n | A rehearsal / model | B rehearsal / model | C rehearsal / model | ⟨X^⊗n⟩ A / B / C |
|---|---|---|---|---|
| 8 | 0.870 ± 0.020 / 0.835 | 0.720 ± 0.028 / 0.693 | 0.690 ± 0.029 / 0.699 | 0.840 / 0.760 / 0.753 |
| 16 | 0.573 ± 0.033 / 0.579 | 0.383 ± 0.038 / 0.364 | 0.417 ± 0.036 / 0.359 | 0.567 / 0.447 / 0.540 |
| 32 | 0.133 ± 0.043 / 0.153 | −0.033 ± 0.043 / −0.081 | 0.020 ± 0.041 / −0.064 | 0.187 / 0.187 / 0.093 |
| 64 | −0.273 ± 0.037 / −0.310 | −0.330 ± 0.034 / −0.374 | −0.353 ± 0.037 / −0.364 | 0.000 / 0.060 / −0.020 |
| 100 | −0.403 ± 0.034 / −0.450 | −0.470 ± 0.031 / −0.462 | −0.503 ± 0.031 / −0.456 | −0.013 / −0.073 / −0.067 |

All 15 within |z| ≤ 2.1. Latency estimate from the rehearsal (none in Aer): −0.15 ± 1.18 µs (n = 8), +1.40 ± 1.08 µs
(n = 16). Feed-forward contrast of B ≤ 1.7 SE everywhere. GME certified (raw): A, B, C at n = 8; A at n = 16. The no-frame
control on C collapses P_Z to 0 from n = 32 on. With `--full --sizes 8 --shots 1000`
(`results/hardware/full_n8/`, 26 circuits, 26 s): parity-oscillation coherence C = 0.828 ± 0.010 (A), 0.728 ± 0.012
(B); F_po = 0.878 / 0.775 vs F_pop 0.852 / 0.698; readout-calibration mitigation F_pop 0.961 (A), 0.794 (B), 0.812 (C).

Rehearsal mechanics worth knowing: Aer's MPS keeps qubits in index order, and a snake-shaped heavy-hex path interleaves
the physical indices, so the dynamic circuit's Bell pairs cross every MPS cut (a 64-qubit dynamic circuit took 15 min
for 300 shots); the sampler therefore re-labels each circuit onto qubits 0 … k−1 in chain order, with the noise model
(gate, readout and T1/T2-on-delay errors) re-labelled to match, which brings it to 10–80 s. The re-labelling was
checked against the backend-wide run at n = 16 (2 000 shots: F_pop 0.605 vs 0.624, 0.394 vs 0.396, 0.400 vs 0.411).

## Commands (in `experiments/40-dynamic-circuit-long-range-entanglement`)

```bash
uv run python scripts/hardware_run_ibm.py --backend fake:fez                              # dry run -> results/hardware/exp40-dynamic-ghz_dry_run.json
uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit --shots 300         # local rehearsal (~10-30 min) -> *_fake_fez_local.json
export QISKIT_IBM_TOKEN=...            # IBM Cloud API key; optional QISKIT_IBM_INSTANCE=<CRN>
uv run python scripts/hardware_run_ibm.py --backend ibm_fez                               # real-device dry run (path, windows, calibration); note the printed --path
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait            # 30 circuits, ≈ 49 QPU s -> exp40-dynamic-ghz_pending_<JOB>.json
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --job <JOB> --path <the printed path>   # read-only fetch + analysis
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait --full     # optional: + parity oscillations, readout calibration
```

Do not add `--dd` or `--twirl` to the dynamic job without first checking them on a fake backend (the local rehearsal
refuses them; IBM's dynamical-decoupling pass and measurement twirling interact with mid-circuit measurements). The
`--t-ff-us` option only changes the Stim prediction, not the circuits.

## Outcome: `ibm_fez`, job `db3l194vf2bc73ctclpg` (2026-10-08)

- **Job.** `db3l194vf2bc73ctclpg` on `ibm_fez`: the default 30 circuits × 4 000 shots in one SamplerV2 job (opt-level 1,
  no DD, no twirling), submitted 2026-10-08 08:13:21 UTC
  (`results/hardware/exp40-dynamic-ghz_pending_db3l194vf2bc73ctclpg.json`), fetched 08:40:48 UTC with `--job`
  (`results/hardware/exp40-dynamic-ghz_ibm_fez_db3l194vf2bc73ctclpg.json`).
- **QPU time: 34 s** (`quantum_seconds`) against the 49 s estimate — 1.13 s per circuit, below even the 42 s that the
  1.4 s-per-circuit rule gives without the 1.25 dynamic-circuit factor. The dynamic-circuit overhead is not visible at
  this resolution; `--dyn-cost 1.0` is the better budget for this job.
- **Usage after.** 263 s consumed of the 600 s limit in the rolling window 2026-09-10 → 2026-10-08 (337 s remaining);
  `usage_before` = `usage_after` because the fetch itself is free, and the 263 s include the instance's other jobs.
- **Path actually used.** The fetch was run without `--path` (against the advice above) and re-searched the graph;
  it found the same 109-qubit path as at submission (5 runs × 20 000 expansions, 1.7 s, not proven maximal; dropped
  qubits 72, 83, 102, 147, 149, 150 and couplers 27–28, 32–33, 63–64, 71–72, 72–73, 102–103), the same windows, and the
  qubit tags in the labels matched, so the analysis ran on the qubits that ran. Path (keep it for any re-analysis):
  `--path 80 81 76 61 62 63 56 43 42 41 36 21 22 23 16 3 4 5 6 7 17 27 26 25 37 45 46 47 57 67 66 65 77 85 86 87 97 107
  108 109 110 111 98 91 90 89 78 69 70 71 58 51 50 49 38 29 30 31 18 11 12 13 14 15 19 35 34 33 39 53 54 55 59 75 74 73
  79 93 94 95 99 115 114 113 119 133 134 135 139 155 154 153 152 151 138 131 130 129 128 127 126 125 124 123 122 121 116
  101 100`. Windows: n = 8 on 6 5 4 3 16 23 22 21 (path positions 11–18, reversed so that the measured qubits read out
  better); n = 16 on 36 … 45 (positions 10–25); n = 32 on 90 … 73 (44–75); n = 64 on 116 … 91 (43–106, reversed);
  n = 100 on 56 … 121 (6–105).
- **Calibration** (record `calibration`, cycle 2026-10-08 15:06:49 +07:00; the submission snapshot of 14:22:11 +07:00
  has identical values on these qubits): 101 qubits used; median readout 0.96 % (max 10.0 % on qubit 131 — P(0|1) 15 %
  — in the n = 64 and 100 windows, just under the 10 % outlier cut), T1 121 µs, T2 78 µs (min 11.5 µs on qubit 11, in
  the n = 32, 64 and 100 windows; the cut is 0.1 × median = 8.7 µs), CZ median 2.7·10⁻³; the worst used couplers are
  57–67 (0.042, n = 100), 26–27 (0.026) and 17–27 (0.025, both in the n = 16 and 100 windows). Durations: measure
  1.66 µs, reset 1.684 µs, CZ 68 ns (fake_fez: 1.56 µs, 1.584 µs, 84 ns). This time the record's
  `calibration.two_qubit_error_max` (0.042) is a coupler the circuits do use.
- **Headline** (README §5.8): GME certified from raw data only for the ladder at n = 8 (F_pop = 0.712 [0.697, 0.726]; B
  0.427, C 0.467 at n = 8); every protocol 10–21 SE below the Stim model on the same qubits at n ≤ 32; ordering
  A > C > B as predicted; feed-forward latency 0.97 ± 0.31 µs (n = 8, 16) against the 1 µs assumed.
- **Odd things.** (1) Qubits 11, 12 and 18 (couplers 11–12, 12–13, 11–18, 18–31) carry the worst generators of all nine
  circuits at n = 32, 64 and 100 (Δ⟨ZZ⟩ vs model down to −0.36); qubit 12 calibrates normally (T1 62 µs, T2 71 µs, readout
  1.9 %), qubit 11 has the 11.5 µs T2 above. A stricter T2 cut (≈ 0.25 × median) would have excluded qubit 11; qubits
  12 and 18 show up only in data like these (a blacklist for the next run). Couplers 4–5, 5–6 and 22–23 are the worst at
  n = 8–16. (2) The
  dynamic arms' shortfall is at the fusion boundaries (generators whose sign is a mid-circuit outcome: ≈ 3–7 % extra
  flips each), not at the reset. (3) At n = 100 the feed-forward contrast of B exceeds C's by 0.016 ± 0.005 (z = 3.4)
  and B − C in the populations corresponds to ≈ 1.5 µs of idle at n = 64–100 (≈ 0.85 µs at n ≤ 32). (4) The record keeps
  calibration medians only; the per-qubit snapshot needed offline
  (`results/hardware/ibm_fez_calibration_db3l194vf2bc73ctclpg.json`) was extracted from experiment 39's record of the same
  cycle and reproduces all 15 `stim_model` entries of this record exactly. `analyse()` now also writes
  `calibration_per_qubit` per row, so later runs are self-contained.
- **Offline re-analysis** (no key): `uv run python scripts/analyse_hardware_record.py` (≈ 40 s) re-derives `metrics`
  from the stored counts (bit-identical), adds bootstrap CIs on P_Z, ⟨X^⊗n⟩, ⟨ZZ⟩ and the witness, the exact-model loss
  decomposition, the latency estimates, a shot-bootstrap of the feed-forward contrast and the per-generator diagnosis,
  and re-draws `results/fidelity_vs_n.png` and `results/feedforward_latency.png` with the device points
  (`results/hardware_analysis.json`, `results/hardware_vs_model.csv`).
