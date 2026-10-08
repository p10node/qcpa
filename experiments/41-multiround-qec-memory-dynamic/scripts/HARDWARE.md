# Experiment 41 on IBM Heron: multi-round repetition-code memory with dynamic circuits (`hardware_run_ibm.py`)

## What runs

One SamplerV2 job through `qcore.hwjob` (NAME `exp41-multiround-qec`). The line is 2 d_max − 1 physical qubits,
chosen at build time from the backend's coupling map and calibration (`multiround_qec.device.choose_line`). Outlier
qubits and couplers are removed level by level only as far as a path of that length needs. On that path the window
with the lowest use-weighted error is taken. Codes of every distance are nested and centred on the line, data on
even positions. Each circuit is the qiskit conversion of the noiseless Stim `repetition_code:memory` circuit
(`multiround_qec.convert.stim_to_qiskit`) and has this shape:

- **per round:** CX data→ancilla (left neighbour, then right), then measure the ancillas into that round's register
  `roundNN` and `reset` them, while the data idle through an explicit `delay` equal to measure + reset (786 dt =
  3.14 µs on fake:fez);
- **final:** measure the data into register `final` (`meta["final_register"]`). `item.joint` is then Stim's
  measurement record, bit for bit;
- **active circuits:** after every round's MR, one `if_test(register == v)` per non-zero syndrome value applies the
  minimum-weight lookup correction (`--ff-style flat`, the default: d = 3: 3 blocks, 12 `if_else` ops at R = 4).
  `--ff-style tree` (a binary tree of nested `if_test` on single syndrome bits) runs on fake backends only: IBM QPUs
  reject nested conditionals (job `db3l1esvf2bc73ctclvg`, below).

The circuits are written on the chosen physical qubits (full-width), and the script sets **opt level 1**. Levels 2
and 3 run VF2Layout, which re-places full-width circuits by its own score; on fake:fez it put d = 13 on the
T1 = 27 µs qubit 87. `build()` checks that the largest circuit lands on its qubits, and `analyse()` checks every
circuit again (`checks.line_respected`). Routing is off, so a SWAP aborts the run.

Default plan (29 circuits): |0…0⟩ d ∈ {3, 5, 7, 9, 11, 13} × R ∈ {1, 2, 4, 8}; |1…1⟩ d ∈ {3, 7, 13}, R = 4; active d = 3,
R = 4, |0…0⟩ and |1…1⟩ (their passive twins are in the |0⟩ grid and the |1⟩ set). `--full` (54 circuits): d ≤ 25 on a
49-qubit line, R ≤ 16, active d ∈ {3, 5} × R ∈ {4, 8}. Cost factor max(1, R/4).

**Estimated QPU time: 29 circuits × 4 000 shots ≈ 49 s; `--full` ≈ 140 s.**

## Dry run on fake:fez (opt level 1; `results/hardware/exp41-multiround-qec_dry_run.json`)

Line: 71 70 69 78 89 90 91 98 111 110 109 118 129 128 127 126 125 124 123 136 143 144 145 146 147. This is outlier
level 0: 15 qubits and 11 couplers dropped; readout median 0.71 %, CZ median 3.2 × 10⁻³, T1 median 120 µs. Every
circuit is SWAP-free; the ISA two-qubit count equals the logical count.

| circuits                                    | CZ per circuit        | 2q depth | SWAPs | qubits | measure / reset / delay per circuit | cost factor |
|---------------------------------------------|-----------------------|----------|-------|--------|-------------------------------------|-------------|
| `pas_d03_r{01,02,04,08}_zero`               | 4, 8, 16, 32          | 2R       | 0     | 5      | (2R + 3) / 2R / (3R + 2)            | 1, 1, 1, 2  |
| `pas_d05_r{01,02,04,08}_zero`               | 8, 16, 32, 64         | 2R       | 0     | 9      | (4R + 5) / 4R / (5R + 4)            | 1, 1, 1, 2  |
| `pas_d07_r{01,02,04,08}_zero`               | 12, 24, 48, 96        | 2R       | 0     | 13     | (6R + 7) / 6R / (7R + 6)            | 1, 1, 1, 2  |
| `pas_d09_r{01,02,04,08}_zero`               | 16, 32, 64, 128       | 2R       | 0     | 17     | (8R + 9) / 8R / (9R + 8)            | 1, 1, 1, 2  |
| `pas_d11_r{01,02,04,08}_zero`               | 20, 40, 80, 160       | 2R       | 0     | 21     | (10R + 11) / 10R / (11R + 10)       | 1, 1, 1, 2  |
| `pas_d13_r{01,02,04,08}_zero`               | 24, 48, 96, 192       | 2R       | 0     | 25     | (12R + 13) / 12R / (13R + 12)       | 1, 1, 1, 2  |
| `pas_d{03,07,13}_r04_one`                   | 16, 48, 96            | 8        | 0     | 5, 13, 25 | as above                         | 1           |
| `act_d03_r04_{zero,one}` (+ 12 `if_else`)   | 16                    | 8        | 0     | 5      | 11 / 8 / 14                         | 1           |

`--full` dry run: 54 circuits, all SWAP-free, up to 768 CZ and 409 measurements (d = 25, R = 16), 49-qubit line at
outlier level 1. The d = 5 active circuits carry 60 `if_else` at R = 4 and 120 at R = 8.

## Metrics (`metrics` in the record) and how to read them

- `circuits[label]`: LER under four decoders, each with a Wilson 95 % interval. `mwpm_calib` is PyMatching on
  the circuit's DEM with per-qubit calibration noise: biased T1 idle, readout asymmetry from `properties()`,
  5/4 × CZ error. `mwpm_uniform` is the DEM at the uniform p fitted to this circuit's detector counts (`uniform_p`).
  `majority` is the final data alone (baseline). `greedy_lut` is the active controller's decoder, run in software.
  Active circuits add `active_direct` (the logical read straight off the final data) and decode the
  passive-equivalent record (`undo_active`) for the other decoders. `vs_stim` compares each LER with the Stim
  referee in `items[*].exact`, computed from the calibration at build time, as `ratio` and `z`.
- `circuits[label].detector_rate_by_round` (round 0 … R−1, then the final data layer) and `flatness`, a weighted
  slope of the interior rounds with z. **|z| ≥ 3 means the syndrome extraction degrades with rounds** (reset
  error accumulation, leakage). Round 0 vs interior vs the referee measures initialisation and reset error.
- `series[{zero,one}_{mwpm_calib,mwpm_uniform,majority}]`: `per_d[d].eps` is the logical error per round with
  A = 1 (primary, the pooled (1 − (1 − 2 LER_R)^{1/R})/2), with `eps_Afree` and `A` beside it. `lambda_global` is Λ
  from log ε_d linear in d, with a profile-likelihood interval, a goodness-of-fit p and `text`; "Λ ≥ x" means only
  the small distances failed. `lambda_pairs` gives Λ per adjacent distance pair, normalised to Δd = 2.
- `uniform_p_joint`: one uniform p per state from all detector counts (a pseudo-likelihood interval).
- `active[label]`: `feedforward_cost` = LER(active direct) − LER(twin, greedy in software), Newcombe 95 %. It
  should be 0 if feed-forward were free. `t_ff_fit` converts Δ into an extra idle window per round under the T1
  model; it is not identifiable for |0…0⟩. `stim_active_direct` is the referee. The fit matches Δ against the
  referee's baseline LER. On `ibm_fez` that baseline is 2.6–2.8× below the device's, and the fit read 5.8 µs, biased
  high. The offline detector-level estimate (`scripts/reanalyse_hardware.py`: extra data flips per window over the
  twin) gives 2–3 µs and is the one to quote (README §5.9).
- `flip_map` gives per physical qubit the data final-flip rate or ancilla detector rate, by family. `bad_qubits`
  lists rates > 2× the role median and > median + 1 % on the |0…0⟩ passive circuits.
- `exp37_one_round` holds experiment 37's single-round hardware numbers for comparison. `config.exp41` holds the
  line, the outlier levels tried, the line calibration and the idle delays.

## Fake:fez rehearsal (`--backend fake:fez --submit`, 4 000 shots, 117 s; `results/hardware/exp41-multiround-qec_fake_fez_local.json`)

Aer `matrix_product_state` runs the fake backend's own calibration noise: depolarising + thermal relaxation on
gates, asymmetric readout, and T1/T2 relaxation on the explicit delays. The model is pruned to the 25 line qubits
(the full 156-qubit model costs ≈ 20 s per circuit) and T2 is capped at 2 T1. The stabilizer method cannot be used,
because amplitude damping is not Pauli noise, and it is what makes |0⟩ and |1⟩ different. Results:

- |0…0⟩ MWPM (calibration prior): d = 3 LER 1.0e-03, 7.5e-04, 7.5e-04, 2.0e-03 at R = 1, 2, 4, 8 (referee 5.5e-04 …
  1.65e-03 at 20 000 shots, |z| ≤ 1.2). No failure at any d ≥ 5 in 4 000 shots. Λ ≥ 9.9 (95 %).
- |1…1⟩ MWPM: 1.73e-02, 5.0e-04, 0 at d = 3, 7, 13 (referee 1.96e-02, 7.5e-04, 0); Λ = 5.95 [3.4, 14.5]. Majority:
  4.80e-02, 5.5e-03, 2.5e-04, Λ = 2.97 [2.49, 3.67].
- Uniform p (joint): 0.0023 (|0…0⟩), 0.0077 (|1…1⟩). Detector rates: round 0 ≈ 0.008, interior 0.012–0.021 (|0⟩)
  and ≈ 0.062 (|1⟩), final layer 0.02–0.03 (|0⟩) and 0.085 (|1⟩). All 17 circuits with R ≥ 4 are flat (|z| ≤ 2.6).
- Active d = 3, R = 4: |0…0⟩ direct 8.25e-03 vs twin greedy 9.5e-03, Δ −1.3e-03 [−5.5e-03, +2.9e-03]. |1…1⟩
  3.35e-02 vs 2.70e-02, Δ +6.5e-03 [−1.0e-03, +1.4e-02]. Fitted t_ff = 0.6 µs [0, 2.0], consistent with zero, as it
  must be since Aer has no latency. That 2 µs upper end is the resolution of this test. On the twins' own shots the greedy
  decoder is 13× (|0⟩) and 1.6× (|1⟩) worse than MWPM.
- Bad qubits: 69 (data, 3.0 % vs median 1.5 %) and 78 (ancilla, 4.6 % vs 1.2 %). Their calibrated P(1|0) is 1.6 %
  and 2.1 % against a line median of 0.29 %. `checks`: active direct = greedy on the undone record on every shot;
  line respected.

## Commands (in `experiments/41-multiround-qec-memory-dynamic`)

```bash
uv run python scripts/hardware_run_ibm.py --backend fake:fez                      # dry run → results/hardware/exp41-multiround-qec_dry_run.json
uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit             # local noisy rehearsal (≈ 2 min) → *_fake_fez_local.json
uv run python scripts/hardware_run_ibm.py --backend fake:fez --full               # --full dry run (54 circuits, ≈ 140 QPU s)
export QISKIT_IBM_TOKEN=...                 # IBM Cloud API key; optional QISKIT_IBM_INSTANCE=<CRN>
uv run python scripts/hardware_run_ibm.py --backend ibm_fez                       # real-device dry run (line from live calibration)
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait    # → results/hardware/exp41-multiround-qec_pending_<JOB>.json
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --job <JOB>           # read-only fetch + analysis → exp41-multiround-qec_ibm_fez_<JOB>.json
uv run python scripts/reanalyse_hardware.py --job <JOB>                           # offline re-analysis (no key) → …_<JOB>_offline.json
uv run python run.py --figures-only                                               # redraw results/*.png with the device points
```

**Outcome (2026-10-08, `ibm_fez`, two submissions).**

1. **Job `db3l1esvf2bc73ctclvg`.** The tree feed-forward, the default then. Status ERROR, 0 QPU s billed, error 1524:
   "Some Dynamic Circuit features are not supported". The active circuits' `--ff-style tree` nests `if_test` blocks,
   and IBM's "Execute dynamic circuits" guide says "Nested conditionals are not allowed". It also allows no
   `for`/`while`/`switch`, no reset or measurement inside a conditional, and operands of at most 32 bits. Fake backends
   accept both styles, so only a real submission tests this. The default is now `flat`. The rejected job's pending
   record is in `results/hardware/failed/`.
2. **Job `db3s0m2mb58s7388a9s0`.** The same 29 circuits with `--ff-style flat`, 4 000 shots. Status DONE, **34 QPU s
   billed** (49 estimated). The instance's 28-day usage went from 471 s to **505 s of 600 s after the job** (95 s
   left). The line was chosen at submission (outlier level 0: 23 qubits and 11 couplers dropped) and read back from
   the pending record by `--job`: 91 98 111 110 109 118 129 128 127 137 147 146 145 144 143 136 123 124 125 117 105 106
   107 97 87, with d = 3 on 147–143.

Calibration on the line, a snapshot of 2026-10-08 15:30 UTC, identical at submission and fetch, so the referee in
`items[*].exact` is the same in both records:

- readout median 0.85 % (P(1|0) 0.51 %, P(0|1) 1.29 %), max 3.1 %;
- T1 median 127 µs (min 53 µs), T2 median 94 µs;
- CZ error median 2.4 × 10⁻³ (max 9.1 × 10⁻³);
- measure 1.66 µs + reset 1.684 µs, so the idle delay is 836 dt = 3.344 µs.

Results, in README §5.9:

- **|0…0⟩:** 2 MWPM failures in 96 000 shots, ε < 3.2 × 10⁻⁵ per round for d ≥ 5, Λ ≥ 1.56.
- **|1…1⟩:** ε = 1.08 × 10⁻², 2.15 × 10⁻³, 6.3 × 10⁻⁵ at d = 3, 7, 13, so Λ = 2.38 [2.06, 2.81] (uniform prior 2.81,
  majority 1.68). That day's referee predicts 6.67 [4.81, 10.1].
- **Uniform p:** 0.0038 (|0⟩) and 0.0152 (|1⟩); the referee's equivalent is 0.0047 and 0.0099.
- **Over rounds:** detector rates are flat (|z| ≤ 2.65).
- **Bad qubits:** data 87 and ancillas 118 and 128.
- **Active |1…1⟩:** it costs +3.6 × 10⁻² [2.5, 4.7] × 10⁻² over its software twin, which is 2–3 µs of extra idling per
  round.

Files:

- `results/hardware/exp41-multiround-qec_pending_db3s0m2mb58s7388a9s0.json`;
- `…_ibm_fez_db3s0m2mb58s7388a9s0.json`;
- the offline re-analysis `…_ibm_fez_db3s0m2mb58s7388a9s0_offline.json`, made by
  `uv run python scripts/reanalyse_hardware.py --job db3s0m2mb58s7388a9s0` (no key, ≈ 50 s).

`--job` must be given the same plan options as the submission (the harness compares labels). It reads the submitted
line from the pending record; without that record, pass `--line <qubits from the submission printout>`. Do not add
`--dd`: dynamical decoupling would fill the idle delays and remove the T1 window that |1…1⟩ measures. `--twirl` was
not verified with mid-circuit measurement + reset on fake:fez; leave it off. Rehearsal seeds: the script injects a
per-circuit `seed_simulator` into the fake backend, because the runtime's local sampler otherwise passes
`seed_simulator=None` and every rehearsal would draw a fresh random seed.
