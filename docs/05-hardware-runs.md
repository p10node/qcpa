# Running an experiment on real hardware (where to get QPU time, Oct 2026)

Seven jobs have run on IBM Heron devices so far (§3 item 2 and §4; experiments 16, 34, 36, 37, 38), all through the
`ibm` backend / `qcore.hwjob` path; §5 lists what to run next that only a QPU can answer. The other providers are listed for completeness. Prices and allowances below were checked on 2026-10-04 against the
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

| job | experiment            | circuits × shots | what it measures                                                                                                                                                                                                                                                                                                                                                                        | est. QPU s |
|-----|-----------------------|------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------|
| 1   | 38 (`--dd`)           | 8 × 4 000        | the §5.8 run again with XY4 dynamical decoupling: does DD buy back the magnetisation?                                                                                                                                                                                                                                                                                                   | 11         |
| 2   | 34                    | 24 × 4 000       | warm-started QAOA p = 1 vs its own warm-start product state vs standard QAOA on real noise: MaxCut 3-regular n ∈ {8, 12, 16} (2 instances each) + 2 assignment QUBOs (9 qubits); routed (60–151 CZ for 12–24 logical RZZ, 35 physical qubits), overhead recorded; headline = fraction of the noiseless P(opt) edge over the product state that survives (fake twin: 37–61 %)            | 34         |
| 3   | 36                    | 12 × 4 000       | linear XEB on a SWAP-free 20-qubit chain, depths 2–16 × 2 seeds (19–152 CZ), device/ideal XEB ratio per depth, fidelity per cycle f, vs the product-of-marginals and patch spoofers and MPS χ = 64 of experiment 36 (fake twin: f = 0.969 ± 0.009, device below MPS χ = 64 at every depth)                                                                                              | 17         |
| 4   | 37                    | 24 × 4 000       | one-round repetition-code memory, d = 3…13 on a nested 25-qubit line, \|0…0⟩ and \|1…1⟩ with 0 / 2 / 10 µs idling, majority vote vs MWPM (PyMatching on experiment 37's model), Λ per d → d + 2, fitted physical p, per-qubit flip map (fake twin: Λ ≈ 3, p ≈ 0.03 with 10 µs idling)                                                                                                   | 34         |
| 5   | 16                    | 12 × 4 000       | Clifford QCA (experiment 16's `rand_clifford` rule, seed 7) on the longest SWAP-free path found by branch-and-bound — **129 qubits** on `ibm_fez`/`marrakesh`/`kingston` — for T = 1, 2, 4, 8 (128–1 024 CZ) plus an echo control (up to 2 048 CZ) and a 64-cell copy; Stim's exact quantised marginals are the reference (fake twin: loss 0.013 per step forward, 0.020 from the echo) | 17         |
| 6   | 38 on `ibm_marrakesh` | 8 × 4 000        | the §5.8 circuits on a second device                                                                                                                                                                                                                                                                                                                                                    | 11         |

Total ≈ 124 QPU seconds of the 589 remaining; the per-circuit cost was measured at ≈ 1.4 s (4 000 shots) on `ibm_fez`.
Jobs 2–5 were rehearsed on `fake:fez` (the calibration-derived digital twin) because the API key used earlier in the day stopped
resolving the Open instance (`Invalid instance`, HTTP 403 on the usage endpoint) before they could be dry-run on the live
target; this costs nothing, because every script transpiles against the real target again at submission time and refuses to
submit if the embedding is not perfect (or, for the routed QAOA job, records the overhead). If the key was rotated, export the
new one; if the instance has to be pinned, also export `QISKIT_IBM_INSTANCE=<CRN>`.
Each job's dry-run table (two-qubit counts, depths, physical qubits, calibration snapshot) is in
`experiments/<dir>/scripts/HARDWARE.md` and `results/hardware/*_dry_run.json`.

**Outcome (submitted by the owner 02:05–02:30 on 2026-10-05, usage 600 → 483 s in the new 28-day window; every job DONE within minutes on an empty queue):**

| job                  | id                     | QPU s | one-line result                                                                                                                                                                                                                  | where        |
|----------------------|------------------------|-------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------|
| 38 `--dd`            | `db1a6o3id5ic73eqs89g` | ≈ 11  | XY4 dynamical decoupling makes every cell worse on a dense Floquet circuit (⟨Z_b⟩ error 0.08–0.30 vs 0.04–0.22 raw)                                                                                                              | exp 38 §5.8  |
| 34                   | `db1a6sqvog1s73fhs8mg` | 27    | WS-QAOA's P(opt) edge over its own warm start survives on 6/6 MaxCut instances but at 9–36 % of its noiseless size, falling with Λ_hw (0.27 → 0.74); product state loses nothing; standard QAOA ratio 0.71–0.78                  | exp 34 §5.10 |
| 36                   | `db1a71jid5ic73eqs8og` | 15    | f = 0.9626 ± 0.0027 per cycle on the 20-qubit chain (4.0 × 10⁻³ per CZ incl. 1q gates); device above the product spoofer everywhere, above the patch spoofer from d = 4, below MPS χ = 64 and post-selected patch at every depth | exp 36 §5.10 |
| 37                   | `db1afrqvog1s73fhskag` | 27    | below threshold: with 10 µs idling LER 2.5 × 10⁻² → 2.5 × 10⁻⁴ from d = 3 to 13, Λ = 4.0 [3.1, 5.3] at p = 0.028; \|0…0⟩ never fails (readout-limited); one ancilla flips 10 %                                                   | exp 37 §5.11 |
| 16                   | `db1ag43id5ic73eqskqg` | 15    | 129-qubit Clifford QCA: deterministic cells read correctly 94 % (T = 1) → 67 % (T = 8), polarisation f = 0.875 per step, echo 0.910; Stim checks all of it in 39 ms                                                              | exp 16 §5.8  |
| 38 @ `ibm_marrakesh` | `db1ag83id5ic73eqsku0` | ≈ 22  | second device reproduces `ibm_fez` within 1–2 σ; ZNE at step 20 lands 0.008 ± 0.025 from exact                                                                                                                                   | exp 38 §5.8  |

The common number across 34, 36, 37 and 38 is 2–4 × 10⁻³ of signal lost per CZ (with its one-qubit gates and readout),
1–2× the calibrated median CZ error; the Clifford automaton (16) loses only ≈ 4 × 10⁻⁴ per CZ on a deterministic cell because
only anticommuting errors in the backward light cone flip it. One qubit (`ibm_fez` 69) was broken in every job that used it.

## 5. Proposed next: experiments that only a QPU can run (catalogued 2026-10-07, none implemented)

Everything run so far (§3–§4) was *exactly checkable* on the laptop; the device only told us its error rate. The eleven
proposals below are the ones where the device is the only way to get the number at all, for one of four reasons:
(a) > 40 non-Clifford qubits with entanglement past MPS reach, (b) physical effects no simulator in qcore models
(crosstalk, calibration drift, reset error, correlated readout), (c) mid-circuit measurement + feed-forward at 100+
qubits (the `density` backend stops at 11), (d) real wall-clock (drift over a 28-day window). Each one still carries a
**classical referee** — Clifford points via Stim, light-cone-exact shallow depths, mirror/echo circuits, 1D DMRG, the
sparse-Pauli-dynamics and MPS bounds of experiment 38, or a conserved quantity — because a number nobody can check
certifies nothing (`docs/04` §2 artefact 12).

Platform facts the budget rests on (checked 2026-10-07): Open Plan = 600 QPU s per 28 days (+180 min per year on opt-in),
≈ 1.4 QPU s per 4 000-shot circuit measured on `ibm_fez`, so ≈ 400 circuits a month; Open Plan devices are Heron-class
156-qubit heavy-hex (`ibm_fez`, `ibm_marrakesh`, `ibm_kingston`, `ibm_torino`); dynamic circuits (mid-circuit measurement,
`if_test` feed-forward) are enabled on every backend; fractional gates RZZ(θ ≤ π/2) and RX(θ) are single pulses on Heron;
Nighthawk (120 qubits, square lattice, `ibm_miami`/`ibm_boston`) is Premium/Flex only.

| #  | proposal                                                                                                                                                                                     | why only hardware                                                                         | classical referee                                                                             | extends                   | ≈ QPU s                                   | harness needs                                      |
|----|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------|---------------------------|-------------------------------------------|----------------------------------------------------|
| 39 | **Kicked-Ising on the full 156-qubit heavy-hex**, 20 Floquet steps, θ_h sweep, observables of weight 1 / 10 / 17 (the 2023 utility experiment, Kim et al. Nature 618)                        | 156 non-Clifford qubits, S_half beyond MPS χ = 128 after ≈ 8 steps (38 §5.6 extrapolated) | θ_h ∈ {0, π/2} are Clifford → Stim exact; ≤ 5 steps light-cone exact; 38's SPD and MPS bounds | 38                        | 120–150 (84 circuits incl. ZNE folds)     | `--twirl` + folds exist; Estimator optional        |
| 40 | **Long-range entanglement with dynamic circuits**: GHZ / W / toric-code states on n = 8…156 qubits in constant depth (measure + feed-forward, Bäumer et al. 2024) vs the O(n) unitary ladder | real feed-forward latency and mid-circuit readout at 100+ qubits                          | GHZ stabilisers → Stim exact; fidelity by multiple-quantum-coherence / parity oscillation     | 16, 37                    | 150 (≈ 22 circuits × 5 sizes)             | multi-creg, `if_test`, `reset` in IR + hwjob       |
| 41 | **Multi-round QEC memory**: repetition code d ≤ 25 × 1…25 rounds; heavy-hex surface code d = 3 (≈ 30 qubits) with real-time syndromes, Pauli-frame vs active correction                      | thousands of mid-circuit measurements and resets; reset error is the unknown              | Stim + PyMatching on 37's model; Λ per round against the one-round Λ = 4.0 of §4              | 37                        | 200 (dynamic circuits cost more per shot) | as 40                                              |
| 42 | **Holographic / qubit-reuse MPS circuits**: TFIM with L = 200 sites on 10–20 physical qubits by measure-and-reset (Foss-Feig et al. 2021)                                                    | long reset chains — only the device knows how reset error accumulates                     | 1D DMRG exact                                                                                 | 13, 23                    | 50–80                                     | `reset`, mid-circuit measure                       |
| 43 | **Chip noise census + 28-day drift**: simultaneous RB / cycle benchmarking / layer fidelity on all 156 qubits, 156-qubit correlated-readout matrix, one job per day                          | device statistics; measures how wrong `fake:fez` is                                       | IBM's own calibration snapshot                                                                | 36, `docs/04` noise model | ≈ 10 per day → 280 per month              | `scripts/qpu_daily.sh` (owner submits)             |
| 44 | **Sample-based quantum diagonalisation (SQD) chemistry at 32–52 qubits**: LUCJ ansatz for N₂ / a small Fe–S cluster, samples → classical subspace diagonalisation                            | 52-qubit LUCJ is not exactly simulable                                                    | SHCI / DMRG / CCSD(T) energies                                                                | 06                        | 50–100 per molecule (10⁵ shots)           | pyscf + SQD post-processing (heavy classical side) |
| 45 | **Krylov quantum diagonalisation** of TFIM / Heisenberg ground energy at 50–100 qubits (Hadamard test + controlled Trotter, Yoshioka et al. 2025)                                            | 100 qubits, ancilla-controlled layers → routed                                            | DMRG (1D); MPS at small 2D sizes                                                              | 38, 06                    | 100–150                                   | `EstimatorV2`                                      |
| 46 | **Random-circuit sampling at 50–156 qubits** with verifiable sub-structure: mirror circuits (U U†), 20-qubit patch XEB, Clifford core + sparse T gates                                       | full XEB is uncomputable                                                                  | extrapolation from 36's f = 0.9626 per cycle; patch fidelities                                | 36                        | 50–80                                     | —                                                  |
| 47 | **QAOA on the native heavy-hex graph at 20–144 qubits**, p = 1…3 with angle transfer from 01, **fractional RZZ vs CZ-decomposed** on identical circuits | the energy error per gate of a single-pulse RZZ vs two CZ is a device property (energies are light-cone exact at p ≤ 3 — cones ≤ 15 qubits; only the full output distribution is hard; heavy-hex is bipartite, so the instance is a ±J spin glass) | light-cone exact p ≤ 3; HiGHS (`scipy.optimize.milp`) exact ground states in ≤ 0.12 s | 01, 34 | 2 × 21 (15 circuits per compilation) | `--fractional` |
| 48 | **Error-mitigation showdown at scale**: PEA (IBM's utility method) vs ZNE vs TREX vs raw on the observables of 39 at 50–100 qubits                                                           | the PEA sampling overhead γ² is only measurable on real noise                             | Clifford points + SPD                                                                         | 38, 39                    | 150–300                                   | `EstimatorV2` resilience options                   |
| 49 | **Measurement-induced dynamics (MIPT-style) on a Clifford chain** of 20–40 qubits, measurement rate p, thousands of mid-circuit measurements                                                 | measurement back-action and reset error are real                                          | Stim exact (Clifford) — this measures measurement noise, it claims no advantage               | 16                        | 60                                        | mid-circuit measure                                |

**Budget tiers.** One free month each: 39, 42, 46, 47, 49. Needs the 180-minute opt-in or two to three months: 40, 41, 43,
44, 45, 48. Premium/Flex only (Nighthawk square lattice): a degree-4 surface code, 2D square-lattice Ising, 7 500-gate
circuits — not planned.

**Harness work (done 2026-10-08 in `qcore.hwjob`, 47 qcore tests, exercised locally on `fake:fez`):**

- Dynamic circuits are handed in as qiskit `QuantumCircuit`s with any number of classical registers (mid-circuit `measure`, `reset`, `if_test`); `meta["final_register"]` names the register that becomes `item.counts`, `item.registers` holds every register's qubit-ordered counts and `item.joint` the joint counts over all registers in declaration order (what a multi-round decoder needs). The qcore IR was left alone: it already has `measure`/`reset`, and feed-forward lives in the hardware scripts.
- An `EstimatorV2` path: every `Item` carries `observables=[...]` (qcore order), with `--resilience {0,1,2}` (1 = TREX), `--zne-factors`, `--pea` (probabilistic error amplification as the ZNE amplifier) and `--twirl`; results in `item.evs/stds`. Fake backends honour only shots and seed: qiskit-ibm-runtime's local mode ignores the mitigation options (experiment 48), so a fake rehearsal of a mitigated job is a raw run.
- `--fractional`: real backends are opened with `use_fractional_gates=True`; fake targets are patched with `rzz`/`rx` (CZ / sx error as stand-ins) and every `rzz` angle is folded into [0, π/2] with `FoldRzzAngle`, so dry runs and rehearsals need no key.
- `meta["cost_factor"]` scales the QPU-second estimate for long dynamic circuits; `count_ops_recursive` counts gates inside control-flow blocks.
- `scripts/qpu_daily.sh` for 43 (the owner runs it; a Claude Code session may not submit).

**Suggested order:** 39 (cheapest, continues 38, strongest referee) → 40 (newest platform feature, exactly verifiable) → 41 → 43 running in the background from day one.

### Status 2026-10-08: all eleven built, dry-run on `fake:fez`, rehearsed where a laptop can; every QPU job is pending

Each folder has `scripts/hardware_run_ibm.py` (on `qcore.hwjob`), `scripts/HARDWARE.md` (dry-run table, estimate, commands, how to read the record), the fake-twin rehearsal record and a README §5.x "Hardware run (pending)" that names the record fields to compare with the referee numbers. The owner submits; `scripts/qpu_submit_wave2.sh [backend] [core|rest|all]` chains the default jobs and writes `results_hardware_jobs.tsv` for `scripts/qpu_collect_all.sh`.

| exp | default job | ≈ QPU s | laptop verdict the device has to beat or confirm |
|---|---|---|---|
| 39 | 12 circuits × 4 000 (`--full` 66, 95 s) | 17 | 22 of 48 points exact, the utility cell (θ_h = 0.8, k = 20) has no referee; plaquette stabilisers are the only check at the Clifford angle; **done 2026-10-08 (job `db3l144vf2bc73ctclkg`, 15 QPU s):** live graph 154 qubits; exact k = 5 points within 1.6 SE, plaquettes 0.38 / 0.19 (model 0.43 / 0.22), M retention 95–98 % above the model; utility cell 0.32 ± 0.02 sits between SPD 0.18–0.21 and MPS 0.64 — no referee, no win claimed |
| 40 | 30 circuits | 49 | the CX ladder beats the constant-depth dynamic GHZ wherever entanglement is certifiable (reset + readout idling); **done 2026-10-08 (job `db3l194vf2bc73ctclpg`, 34 QPU s):** ordering held, GME certified only for the ladder at n = 8 (0.712); all arms 10–21 SE below the model; feed-forward latency 0.97 ± 0.31 µs; loss at the mid-circuit fusion boundaries |
| 41 | 29 circuits (`--full` 54, 140 s) | 49 | Λ = 6.8 [6.0, 7.9] predicted for \|1…1⟩; the affordable real-time lookup correction has no threshold; **2026-10-08: job `db3l1esvf2bc73ctclvg` REJECTED (error 1524, 0 QPU s) — the active circuits' nested `if_test` tree is not allowed on IBM QPUs; default is now `--ff-style flat`, resubmit the same plan (≈ 49 QPU s)**; **done 2026-10-08 (job `db3s0m2mb58s7388a9s0`, 34 QPU s, flat feed-forward; first job rejected):** Λ = 2.38 [2.06, 2.81] vs 6.67 predicted; \|0…0⟩ 2 failures in 96 000; reset error undetectable; feed-forward = a 2–3 µs idle window per round |
| 42 | 19 circuits × 2 000 | 29 | error per reuse 1.6 % = the calibration's T1/T2; ξ-bounded states hold at L = 200, GHZ accumulates; **done 2026-10-08 (job `db3l1jsvf2bc73ctcm60`, 23 QPU s):** X-memory error 9.5 %/reuse = 6× T2 (coherent ≈ 0.4 rad bond phase per measure + reset), Z memory at calibration; reset fails after a 1 at 3 %; ξ-bounded states hold to L = 200; reuse beats the unitary chain 1.6–2.9× |
| 43 | 32 circuits × 1 000, daily | 11 / day | method recovers the twins' calibration within 4–11 %; frozen twins are 1.2–2.3× pessimistic on CZ error; **day 1 done 2026-10-08 (job `db3la6slf4us73c1ha70`, 11 QPU s):** RB 1.67× and CZ layers 1.29× the calibration, readout exact and independent, spectator loss 16× the twin's floor, T2* 0.27× echo T2; 6 more days fit the window |
| 44 | 3 circuits × 75 000 | 79 | heavy-hex-local LUCJ is 99.5 % HF: noisy-model, Aer and uniform-random samples give the same SQD energy (15–19 mHa); **done 2026-10-08 (job `db3ll2svf2bc73ctdesg`, 62 QPU s):** 6.3 % in-sector at 32 q; SQD beats uniform by 7–14 mHa, tied by a 3-parameter classical sampler, 3–5× behind selected CI |
| 45 | 30 circuits | 42 | CIPSI beats every sampled Krylov subspace at equal size from n = 24; noise mostly costs distinct configurations; **done 2026-10-08 (job `db3ll7imb58s73880ej0`, 33 QPU s):** TFIM samples within 0.008 of noiseless, XXZ 0.02–0.03 worse (sector leakage ≈ 5 × 10⁻³ per CZ on six qubits); CIPSI beats every sampled subspace 1.3–4.7× |
| 46 | 22 circuits (`--full` 59, 83 s) | 31 | error per CZ flat in n on the twin (7.7–8.1 × 10⁻³, 2× the real 36 value); patch XEB biased high 1.15–2×; **done 2026-10-08 (job `db3l1qslf4us73c1h0sg`, 25 QPU s):** ε per CZ 6.6 / 7.4 × 10⁻³ at 24 / 44 qubits (≥ 8.4 at 99), 1.6–1.8× 36's chain value; patch XEB confirmed as an upper bound; chip depth-8 F ≈ 0.046 [0.022, 0.097] |
| 47 | 15 circuits per compilation (fractional first, then CZ with `--qubits-from`) | 2 × 21 | fractional RZZ halves the 2q count and keeps η ≈ 0.8 of the CZ energy error (0.5 with readout removed); **done 2026-10-08 (jobs `db3l204vf2bc73ctcmh0` + `db3l254lf4us73c1h17g`, 18 + 18 QPU s):** η = 0.86 [0.82, 0.91] (0.73 without readout) — fractional RZZ cuts the energy error by 14 %, not half; retention 0.89–0.92 vs 0.88–0.92 at p = 1 |
| 48 | 12 circuits × 3 jobs (`--arm raw`, `trex`, `zne`; `pea` opt-in on one lattice) | 84 (+ PEA learning) | raw/TREX never reach a 0.02 bias; ZNE wins at k = 5; nothing reaches the target at k = 10 on 50–100 qubits; **done 2026-10-08 (raw `db3lld84qg6s73c0vog0` 15 s, TREX `db3llhsvf2bc73ctdfng` 24 s, ZNE `db3llmslf4us73c1hq20` 52 s):** raw/TREX never reach 0.02; ZNE does only at 21 qubits at 123–198 QPU s per point; stabilisers keep 0.15–0.41 at 50–100 qubits; 56 / 708 IBM ZNE fits degenerate; PEA not run |
| 49 | 18 circuits | 28 by duration (71 by the conservative cost formula) | a measurement layer costs ≈ 5× a CZ layer per qubit on the twin (0.028 vs 5.2 × 10⁻³); **done 2026-10-08 (job `db3llrsvf2bc73ctdgdg`, 22 QPU s — measurement layers cost nothing):** bit loss 3.0–3.2 %/layer (model 2.2–2.4 %); excess is measurement-associated dephasing, not CZ error (measurement-free circuits 1.7× calibration); meas/gate ratio 1.5–5.4 depending on the model |

Groups: `core` = 39 40 41 42 46 47 ≈ 230 QPU s (one Open Plan window together with the daily census, ≈ 11 s/day); `rest` = 44 45 48 49 ≈ 230–280 QPU s (the next window, or the 180-minute opt-in). Harness lessons from the build are in the `qcore.hwjob` docstring (local mode ignores mitigation options; the QPU rule of thumb omits twirling randomisations and PEA learning; `--job` re-checks labels only, so scripts store their layouts in the pending record).

### Outcome 2026-10-08: all eleven ran (386 QPU s); 41's first submission was rejected by the QPU

The owner submitted `core` and `rest` on `ibm_fez` the same day (usage 600 → 129 s), then 41 again with the flat
feed-forward (34 QPU s, usage → 95 s). Every record is in the experiment's `results/hardware/`, re-analysed offline from the
stored counts (each folder gained a `scripts/*hardware*.py` or `run.py --hardware` path that reproduces the record's
metrics exactly and adds bootstrap CIs), and written into README §5.x; the status table above carries the one-line
result. What the eleven runs say together:

- **Every calibration-derived prediction was optimistic, usually by 1.3–2×, sometimes by an order of magnitude.** RB
  1.67× and CZ layers 1.29× the calibration on the census day (43); mirror circuits 1.1–1.2× the calibration and 1.6–1.8×
  36's chain value (46); GHZ bounds 10–21 SE below the model (40); raw/TREX biases 1.2–3.7× the same-day model (48);
  deterministic-bit loss 1.3–1.5× (49); Néel-sector leakage ≈ 2× the calibrated CZ error, concentrated on six qubits
  (45); QAOA energy 0.01–0.04 below the model (47). The two exceptions run the other way: the full-chip magnetisation
  kept 95–98 % where a depolarising model said 86–90 % (39 — the model's form, not its size, is wrong for ⟨Z⟩), and the
  SQD samples beat the uniform-random control by 7–14 mHa (44).
- **Mid-circuit measurement is the dominant new error, and it is not in the calibration.** A neighbour's measure +
  reset puts a coherent ≈ 0.4 rad phase on the bond qubit (42: X-memory loss 9.5 % per reuse, 6× the T2 value, while Z
  memory matches T1); reset fails after a true 1 at 3 % and the glitch rate grows along a 200-reuse chain (42); the
  dynamic GHZ circuits lose 3–7 % extra per fusion boundary, not at the reset qubit (40); the excess in the Clifford
  chains is measurement-associated dephasing (49: measurement-free circuits sit at 1.7× calibration, circuits with
  measurement layers at 4–5×). Measurement layers cost no QPU time (49: 22 s billed against 71 s from the cost formula).
  The repetition-code memory (41) tells the same story from the other side: the reset itself adds no detectable error
  and detector rates stay flat over rounds, but |1⟩ data decay 1.5–1.9× faster per round than the calibrated T1, gate
  errors depend on the data state and leakage-like stuck ancillas add correlated failures, so Λ = 2.38 [2.06, 2.81]
  against 6.67 predicted; the flat real-time correction costs a 2–3 µs idle window per round and ends up no better
  than doing nothing.
- **The classical referee still wins wherever it exists.** Selected CI is 3–5× more accurate than SQD on the device
  samples at equal dimension and a three-parameter HF + CCSD-shaped bit-flip sampler ties them (44); CIPSI beats every
  sampled Krylov subspace 1.3–4.7× (45); SA and the MILP are exact in milliseconds where QAOA reaches r ≤ 0.57 (47); one
  amplitude of the 151-qubit depth-8 random circuit contracts at width 12 (46); and the one cell nobody can check — the
  utility cell of 39 — is where the device (0.32 ± 0.02) sits between SPD (0.18–0.21) and MPS χ = 128 (0.64).
- **Mitigation and compilation buy less than advertised.** ZNE reaches a 0.02 bias only at 21 qubits, at 123–198 QPU s
  per observable (2–9× the prediction), and nowhere at 50–100 qubits; IBM's ZNE error bars are rescaled three-point fit
  residuals and 56 of 708 fits were degenerate "0 ± 0" (48). Fractional RZZ halves the two-qubit count but cuts the
  energy error by 14 %, not half (47: η = 0.86 [0.82, 0.91]).
- **What the device certified:** its own error budget — per-CZ, per-measurement, per-reset, readout and their
  correlations (no readout correlations, clustered gate failures, spectator loss 16× the twin's floor: 43). No run
  supports an advantage claim; each README says so in its §6.
- **Harness lessons (fixed in `qcore.hwjob` the same day):** IBM QPUs reject nested `if_test` (41, error 1524, 0 QPU s;
  the flat form is now the default and the resubmission ran); a `--job` fetch rebuilt layouts on a newer
  calibration and recorded qubits that never ran (44, 45, 49; the harness now pins layouts from the pending record and
  prints a mismatch); the QPU-second rule of thumb over-counts dynamic circuits and ignores PEA's learning phase;
  local mode ignores mitigation options, so a fake rehearsal of a mitigated job is a raw run.
