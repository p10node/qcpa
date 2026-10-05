# Repetition-code memory on IBM Heron (`hardware_run_ibm.py`)

**What runs.** One Sampler job (`qcore.hwjob`), final measurements only, so one round. A line of 2d − 1 qubits (data on even positions, ancillas on odd) is prepared in |0…0⟩ or |1…1⟩ (X). The data qubits then idle τ (`delay`), one ZZ round runs (CX data → ancilla, left then right neighbour) and every qubit is measured into one register (clbits 0…d−1 = data, d…2d−2 = ancillas). All codes are nested sub-paths of one 25-qubit path (one layout group), so a physical qubit has the same role in every code. Routing is off: a SWAP aborts the run. Default plan, 24 circuits: |0…0⟩ at d ∈ {3, 5, 7, 9, 11, 13} × τ ∈ {0, 2, 10} µs, plus |1…1⟩ at d ∈ {3, 7, 13} × τ ∈ {0, 10} µs.

**Decoding.** Experiment 37's own model: Stim `repetition_code:memory`, rounds = 1 (`codes.make_circuit`), PyMatching (`decoders.MWPMDecoder`) on its DEM (2(d − 1) detectors, 4d − 3 mechanisms, no hyperedges) at a uniform prior p = 0.01. Hardware bits are XORed with the prepared value and passed through Stim's measurement→detector converter. Layer 1 is the ancilla bits, layer 2 is ancilla ⊕ data_i ⊕ data_{i+1}, and the observable is the last data bit. Every shot is also checked against these formulas.

**Dry run, fake:fez** (opt level 3; `qubits` = 2d − 1 active out of the 25-qubit path; duration ≈ 2 µs + τ):

| d | labels | 2q (CZ) | 2q depth | SWAPs | qubits |
|---|---|---|---|---|---|
| 3 | `d03_zero_tau{0,2,10}us`, `d03_one_tau{0,10}us` | 4 | 2 | 0 | 5 |
| 5 | `d05_zero_tau{0,2,10}us` | 8 | 2 | 0 | 9 |
| 7 | `d07_zero_tau{0,2,10}us`, `d07_one_tau{0,10}us` | 12 | 2 | 0 | 13 |
| 9 | `d09_zero_tau{0,2,10}us` | 16 | 2 | 0 | 17 |
| 11 | `d11_zero_tau{0,2,10}us` | 20 | 2 | 0 | 21 |
| 13 | `d13_zero_tau{0,2,10}us`, `d13_one_tau{0,10}us` | 24 | 2 | 0 | 25 |

Fake:fez path: data 108 97 88 90 98 110 118 128 126 124 136 142 140, ancillas 107 87 89 91 111 109 129 127 125 123 143 141 (d = 3 is data 110 118 128, ancillas 109 129). **Estimated QPU time: 24 × 4 000 shots ≈ 34 s.**

**Metrics** (`metrics` in the record):
- `circuits[label]`: MWPM and majority-vote LER with Wilson 95 % intervals, and their agreement (`agree_on_trivial_syndrome` must be true). Also per-qubit flip rates (`flip_rate_data`/`_anc`) and detector rates. `fitted_p.p_from_mwpm_ler` is the uniform p at which the rounds = 1 model, decoded by the same decoder, reproduces the LER (only an upper bound when there are 0 failures); `p_from_data_flip`/`p_from_anc_flip` come from the raw flips. Finally, `expected_mwpm_failures_at_p_from_data_flip` and `exp37_comparison` (nearest grid p in `results/results.json`).
- `series[state_tau]`: LER vs d. `mwpm_slope` is the binomial MLE of log LER = a + b·d with a profile-likelihood CI, and Λ = e^(−2b) is the suppression from d to d + 2. The verdict "below threshold" means the CI of b lies below 0. `p_joint_fit_mwpm` is one uniform p for all d.
- `flip_map` (physical qubit → role, flip rate per family) and `bad_qubits` (rate > 2× the role median and > median + 0.01). `readout_asymmetry_data` compares prep |0⟩ with prep |1⟩ at τ = 0. `headline[series].statement` is the one-line summary, with the comparison to exp37.

**Fake:fez rehearsal (seeded, reproducible).** |0…0⟩: 0 failures in 4 000 shots at every d and τ (p ≤ 0.0038; raw flips give p ≈ 0.001). |1…1⟩, τ = 0: 2.5e-4, 0, 0. |1…1⟩, τ = 10 µs (T1 decay, data flip ≈ 9 %): 1.77e-2, 2.0e-3, 0 at d = 3, 7, 13. The slope is −0.56/d with CI [−0.76, −0.42] and Λ = 3.1, so it is below threshold, with joint p = 0.027 (0.024–0.029). MWPM and majority vote agree on every trivial-syndrome shot. Data readout asymmetry: 0.35 % (prep 0) against 1.2 % (prep 1).

**Read with care.** |0⟩ is the ground state, so idling never flips it, and the |0…0⟩ τ sweep is a null control. Only |1…1⟩ + τ is a noise knob (T1). With a single round and the final data read out, MWPM can beat majority vote only on errors split around the round (equal at d = 3 in the model). The exp37 grid is rounds = d and p ≤ 0.01, so the comparison is "nearest p", not like for like. Delays are written in target `dt`, rounded to the granularity (fake:fez dt = 4 ns: 2 µs = 500 dt, 10 µs = 2 500 dt). `--dd` would fill the idle window with DD and hide the T1 knob.

**Commands** (in `experiments/37-qec-decoder-benchmark`; records go to `--out`, default `results/hardware/`):

```
uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --backend fake:fez               # dry run
uv run --with 'qiskit-ibm-runtime>=0.40' --with 'qiskit-aer>=0.17' python scripts/hardware_run_ibm.py --backend fake:fez --submit   # local noisy rehearsal (~2 min, Aer MPS)
QISKIT_IBM_TOKEN=… uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait
QISKIT_IBM_TOKEN=… uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --backend ibm_fez --job JOB_ID
```

**Recommended for a resolved Λ** (same 24 circuits; puts the τ knob where it bites): `--taus-us 0 --ones-ds 3 5 7 9 11 13 --ones-taus-us 0 2 10`. On fake:fez, |1…1⟩ at τ = 10 µs gives 1.87e-2, 5.3e-3, 2.8e-3, 5e-4, 2.5e-4, 0 for d = 3…13. That is a slope of −0.55/d with CI [−0.67, −0.46], Λ = 3.0 and p = 0.028. At τ = 2 µs, d = 3 gives 3.3e-3 (p = 0.0095) and every d ≥ 5 gives 0.
