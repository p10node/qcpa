# Running an experiment on real hardware (where to get QPU time, Oct 2026)

Nothing in `experiments/` has run on a QPU yet (`docs/02` §0.1). The `ibm` backend in qcore is the shortest path; the
other providers are listed for completeness. Prices and allowances below were checked on 2026-10-04 against the
providers' pages; they change often.

## 1. IBM Quantum Platform, Open Plan (free)

- **Allowance:** 10 minutes of QPU time per 28-day rolling window on the current Heron-class systems, no payment
  details, unlimited local Aer simulation. Active Open Plan users could opt in (from 16 March 2026) to an extra
  180 minutes spread over 12 months. Pay-as-you-go is 96 USD per QPU minute if you run out.
- **Sign-up:** create an IBM Cloud account at https://quantum.cloud.ibm.com, create a *Qiskit Runtime* service
  instance on the Open Plan, copy its **CRN** (instance id) and create an **IBM Cloud API key**.
- **Credentials once per machine** (`qiskit-ibm-runtime` ≥ 0.40; the old `ibm_quantum` channel was retired in
  July 2025, use `ibm_quantum_platform`):

  ```python
  from qiskit_ibm_runtime import QiskitRuntimeService
  QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token="<IBM_CLOUD_API_KEY>",
                                    instance="<CRN>", set_as_default=True, overwrite=True)
  ```

- **Run through qcore** (inside any experiment env):

  ```
  uv add qiskit-ibm-runtime
  uv run python -c "from qcore import get_backend; be = get_backend('ibm'); print(be.name)"   # least-busy real device
  uv run python run.py --backend ibm --quick                                                  # any experiment
  ```

  `qcore/src/qcore/providers/ibm_runtime.py` transpiles with a preset pass manager (optimisation level 1) and uses
  `SamplerV2`; `expval` falls back to shot-based estimation because there is no statevector. Pass
  `get_backend("ibm", backend_name="ibm_torino")` to pin a device.

- **Budgeting the 10 minutes.** Measured: 8 circuits × 4 000 shots (21 qubits, 110–1 320 CZ) in one job cost 11 QPU seconds
  on `ibm_fez`, ≈ 1.4 s per 4 000-shot circuit; the free window is therefore ≈ 400 such circuits per month. Queue time
  (≈ 12 min here with one job ahead) does not count.

## 2. Other routes

| Provider                                      | Devices                                                           | Access / cost (2026)                                                                                                                                                                        | Notes                                                                                                                                               |
|-----------------------------------------------|-------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------|
| Amazon Braket                                 | IonQ Aria/Forte, IQM Garnet/Emerald (54 q), Rigetti Ankaa/Cepheus | per task + per shot: IQM Garnet 0.00145 USD/shot, IQM Emerald 0.0016 USD/shot, Rigetti Cepheus 0.000425 USD/shot, plus ≈ 0.30 USD per task; new AWS accounts get 1 h of simulator time free | needs an AWS account with billing; `amazon-braket-sdk` is in the docs/02 survey; no qcore adapter yet (write one like `ibm_runtime.py`, ≈ 40 lines) |
| Azure Quantum                                 | IonQ Aria/Forte, Quantinuum H-series                              | IonQ Aria 12–98 USD per program minimum; Azure Quantum Credits programme gives research credits on application                                                                              | Quantinuum H2 is the device with the lowest 2-qubit error; the credits programme is the only free path                                              |
| IQM Resonance                                 | Garnet (20 q), Emerald/Crystal 54                                 | pay-as-you-go through resonance.meetiqm.com; occasional free academic credits                                                                                                               | same devices as on Braket                                                                                                                           |
| IonQ Quantum Cloud / Google Cloud Marketplace | Aria, Forte                                                       | pay-as-you-go                                                                                                                                                                               | direct API                                                                                                                                          |

## 3. What to run first (from `docs/04` §6)

1. **Experiment 34's question with a real noise channel:** warm-started QAOA at 16–20 qubits on MaxCut and the
   assignment QUBO; the simulated crossing is p1 ≈ 0.004–0.006 at p2 = 10 p1, which Heron devices
   (2-qubit error ≈ 2–5 × 10⁻³) sit right on. Needs ≈ 30 jobs × 4 000 shots: one Open Plan month.
2. **Experiment 38's kicked-Ising circuit** on the 21-qubit heavy-hex patch (it is a sub-graph of every IBM device,
   so no SWAPs): ⟨Z_bulk⟩ at 5, 10, 20 Floquet steps for θ_h ∈ {0.4, 0.8}, with a folded circuit for ZNE. The
   simulated numbers in `experiments/38/results/results.json["metrics"]["utility"]` are the prediction to beat;
   the device wins the laptop-scale utility comparison only if its error after 20 steps is below the
   χ = 64 MPS error reported there (0.16) — and it is only interesting if it is below the sparse-Pauli-dynamics
   error (0.03). The script is ready and was dry-run on `ibm_fez` on 2026-10-04 (perfect layout, 440 CZ for 20 steps,
   median two-qubit error 2.4 × 10⁻³ on the patch; `experiments/38/results/hardware/dry_run.json`):

   ```
   cd experiments/38-ising-dynamics-trotter-utility
   QISKIT_IBM_TOKEN=<IBM_CLOUD_API_KEY> uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py            # dry run
   QISKIT_IBM_TOKEN=<IBM_CLOUD_API_KEY> uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --submit   # one job, 8 circuits × 4 000 shots
   QISKIT_IBM_TOKEN=<IBM_CLOUD_API_KEY> uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --submit --dd   # same with XY4 dynamical decoupling
   ```

   **Done 2026-10-04:** job `db1408jid5ic73eqjq2g` on `ibm_fez`, 8 circuits × 4 000 shots = **11 QPU seconds** (600 → 589 remaining),
   714 s wall of which ≈ 700 s queue. Results and reading in experiment 38's README §5.8; the result file
   `results/hardware/ibm_ibm_fez_db1408jid5ic73eqjq2g.json` holds counts, observables, the exact values, the simulated-device
   values and the calibration snapshot, with no credentials. `--job <id>` re-analyses a finished job without spending anything.
3. **Experiment 01's angle transfer** (QAOA p = 1 on 3-regular graphs, n ≤ 20): the cheapest sanity check of the
   whole `Circuit → transpile → counts` path (≈ 10 jobs).

Everything else in the repo is either classically simulable at the sizes used (Clifford, ≤ 25 qubits) or needs
mid-circuit operations and qubit counts that the Open Plan does not cover.

## 4. The batch of 2026-10-05: six jobs, 117 QPU seconds, all done

Every script below is `experiments/<dir>/scripts/hardware_run_ibm.py`; four of them are built on `qcore.hwjob` (one
Sampler job per experiment, perfect-layout check via `routing_method="none"`, QPU-second estimate, local rehearsal on
`--backend fake:fez`, `--submit --no-wait`, read-only `--job ID`, secret-free JSON records in `results/hardware/`).
Submission is the owner's action (a Claude Code session is not allowed to spend the quota):

```
QISKIT_IBM_TOKEN=<key> scripts/qpu_submit_all.sh            # submits all jobs without waiting, writes results_hardware_jobs.tsv
QISKIT_IBM_TOKEN=<key> scripts/qpu_collect_all.sh           # later: fetches every finished job and writes the analysis records
```

| job | experiment | circuits × shots | what it measures | est. QPU s |
|---|---|---|---|---|
| 1 | 38 (`--dd`) | 8 × 4 000 | the §5.8 run again with XY4 dynamical decoupling: does DD buy back the magnetisation? | 11 |
| 2 | 34 | 24 × 4 000 | warm-started QAOA p = 1 vs its own warm-start product state vs standard QAOA on real noise: MaxCut 3-regular n ∈ {8, 12, 16} (2 instances each) + 2 assignment QUBOs (9 qubits); routed (60–151 CZ for 12–24 logical RZZ, 35 physical qubits), overhead recorded; headline = fraction of the noiseless P(opt) edge over the product state that survives (fake twin: 37–61 %) | 34 |
| 3 | 36 | 12 × 4 000 | linear XEB on a SWAP-free 20-qubit chain, depths 2–16 × 2 seeds (19–152 CZ), device/ideal XEB ratio per depth, fidelity per cycle f, vs the product-of-marginals and patch spoofers and MPS χ = 64 of experiment 36 (fake twin: f = 0.969 ± 0.009, device below MPS χ = 64 at every depth) | 17 |
| 4 | 37 | 24 × 4 000 | one-round repetition-code memory, d = 3…13 on a nested 25-qubit line, \|0…0⟩ and \|1…1⟩ with 0 / 2 / 10 µs idling, majority vote vs MWPM (PyMatching on experiment 37's model), Λ per d → d + 2, fitted physical p, per-qubit flip map (fake twin: Λ ≈ 3, p ≈ 0.03 with 10 µs idling) | 34 |
| 5 | 16 | 12 × 4 000 | Clifford QCA (experiment 16's `rand_clifford` rule, seed 7) on the longest SWAP-free path found by branch-and-bound — **129 qubits** on `ibm_fez`/`marrakesh`/`kingston` — for T = 1, 2, 4, 8 (128–1 024 CZ) plus an echo control (up to 2 048 CZ) and a 64-cell copy; Stim's exact quantised marginals are the reference (fake twin: loss 0.013 per step forward, 0.020 from the echo) | 17 |
| 6 | 38 on `ibm_marrakesh` | 8 × 4 000 | the §5.8 circuits on a second device | 11 |

Total ≈ 124 QPU seconds of the 589 remaining; the per-circuit cost was measured at ≈ 1.4 s (4 000 shots) on `ibm_fez`.
Jobs 2–5 were rehearsed on `fake:fez` (the calibration-derived digital twin) because the API key used earlier in the day stopped
resolving the Open instance (`Invalid instance`, HTTP 403 on the usage endpoint) before they could be dry-run on the live
target; this costs nothing, because every script transpiles against the real target again at submission time and refuses to
submit if the embedding is not perfect (or, for the routed QAOA job, records the overhead). If the key was rotated, export the
new one; if the instance has to be pinned, also export `QISKIT_IBM_INSTANCE=<CRN>`.
Each job's dry-run table (two-qubit counts, depths, physical qubits, calibration snapshot) is in
`experiments/<dir>/scripts/HARDWARE.md` and `results/hardware/*_dry_run.json`.

**Outcome (submitted by the owner 02:05–02:30 on 2026-10-05, usage 600 → 483 s in the new 28-day window; every job DONE within minutes on an empty queue):**

| job | id | QPU s | one-line result | where |
|---|---|---|---|---|
| 38 `--dd` | `db1a6o3id5ic73eqs89g` | ≈ 11 | XY4 dynamical decoupling makes every cell worse on a dense Floquet circuit (⟨Z_b⟩ error 0.08–0.30 vs 0.04–0.22 raw) | exp 38 §5.8 |
| 34 | `db1a6sqvog1s73fhs8mg` | 27 | WS-QAOA's P(opt) edge over its own warm start survives on 6/6 MaxCut instances but at 9–36 % of its noiseless size, falling with Λ_hw (0.27 → 0.74); product state loses nothing; standard QAOA ratio 0.71–0.78 | exp 34 §5.10 |
| 36 | `db1a71jid5ic73eqs8og` | 15 | f = 0.9626 ± 0.0027 per cycle on the 20-qubit chain (4.0 × 10⁻³ per CZ incl. 1q gates); device above the product spoofer everywhere, above the patch spoofer from d = 4, below MPS χ = 64 and post-selected patch at every depth | exp 36 §5.10 |
| 37 | `db1afrqvog1s73fhskag` | 27 | below threshold: with 10 µs idling LER 2.5 × 10⁻² → 2.5 × 10⁻⁴ from d = 3 to 13, Λ = 4.0 [3.1, 5.3] at p = 0.028; \|0…0⟩ never fails (readout-limited); one ancilla flips 10 % | exp 37 §5.11 |
| 16 | `db1ag43id5ic73eqskqg` | 15 | 129-qubit Clifford QCA: deterministic cells read correctly 94 % (T = 1) → 67 % (T = 8), polarisation f = 0.875 per step, echo 0.910; Stim checks all of it in 39 ms | exp 16 §5.8 |
| 38 @ `ibm_marrakesh` | `db1ag83id5ic73eqsku0` | ≈ 22 | second device reproduces `ibm_fez` within 1–2 σ; ZNE at step 20 lands 0.008 ± 0.025 from exact | exp 38 §5.8 |

The common number across 34, 36, 37 and 38 is 2–4 × 10⁻³ of signal lost per CZ (with its one-qubit gates and readout),
1–2× the calibrated median CZ error; the Clifford automaton (16) loses only ≈ 4 × 10⁻⁴ per CZ on a deterministic cell because
only anticommuting errors in the backward light cone flip it. One qubit (`ibm_fez` 69) was broken in every job that used it.
