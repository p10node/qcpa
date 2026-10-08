# Verifiable random-circuit sampling at 20–151 qubits on heavy-hex: mirror circuits, 20-qubit patch XEB and Clifford cores with sparse T gates

**Abstract.** Experiment 36 measured linear XEB on a 20-qubit chain of `ibm_fez`: f = 0.9626 ± 0.0027 per cycle, 4.0 × 10⁻³ per CZ with its single-qubit gates lumped in. Beyond ≈ 40 qubits the XEB of a random circuit cannot be computed on a laptop. A device's fidelity at chip scale therefore has to come from sub-structures whose ideal output is known.

We lay random Haar-SU(2) + CZ brickwork over the three edge colours of the native heavy-hex graph. The regions are nested, connected and chosen from the calibration: 20, 44 and 88 qubits in the default job, and the 151-qubit usable chip of `fake:fez` with `--full`. Each region carries three exactly checkable variants:

- **A, mirror circuits.** U, a random Pauli layer, then a Pauli-frame quasi-inverse of U. The ideal output is one known bitstring at any n.
- **B, patch XEB.** The same brickwork with every CZ between 20-qubit patches removed. The 2²⁰ ideal probabilities of each patch are exact.
- **C, Clifford mirror cores with k ≤ 8 T gates.** The output distribution has at most 2^k strings, and we compute it exactly by Pauli propagation at any n.

On the laptop we compute every referee and a digital error model. We also simulate a Clifford twin of every mirror under the calibration's Pauli noise. Finally we rehearse the 22-circuit job (31 QPU seconds) on `fake:fez`.

Under that noise model the error per CZ comes out at 7.6–8.1 × 10⁻³ at every n from 20 to 88. That is twice experiment 36's measured value and matches the calibration model with process infidelity. The chip-scale depth-8 circuit then has a gate-level fidelity of F = 0.034 [0.025, 0.045]. Experiment 36's chain value would give 0.175.

Patch XEB is not a fidelity estimator at the depths a heavy-hex 20-qubit patch reaches here: its ratio exceeds the twin's no-error probability by 1.15× at d = 4, growing to 2.0× at d = 16. A and C are exact at any size.

None of these circuits is beyond classical simulation. A 3-second greedy tensor-network search contracts one amplitude of the 151-qubit depth-8 circuit at width 12. The only quantity of interest is the device's per-cycle fidelity versus n. On `ibm_fez` (2026-10-08, 25 QPU s, regions of 24, 44 and 99 qubits) the mirrors give 6.6 [4.1, 9.1] and 7.4 [5.0, 9.7] × 10⁻³ per CZ at 24 and 44 qubits. That is the twin's value, not experiment 36's 4.0 × 10⁻³, and the same job's copy of experiment 36's own circuit, on other qubits, also lands 21 % below 36's result. Extrapolated to the 152-qubit depth-8 circuit, the mirrors give F = 0.046 [0.022, 0.097], with a decay-shape systematic of 0.014–0.10. Decoupled patches show no crosstalk, but coupled regions lose 1.7–4× more at their boundary than the Pauli twin predicts.

## 1. Background & gap

**Random-circuit sampling and XEB.** Random-circuit sampling (RCS) is scored by linear cross-entropy benchmarking (XEB). Arute et al. used it for the 53-qubit claim (Nature 574, 505 (2019), arXiv:1910.11333) after Boixo et al. (Nat. Phys. 14, 595 (2018), arXiv:1608.00263). Morvan et al. later found the noise-induced phase transition below which XEB tracks fidelity (Nature 634, 328 (2024), arXiv:2304.11119). Computing XEB needs the ideal output probabilities. So at 53 qubits Arute et al. certified the full circuits indirectly:

- **Patch circuits.** The cut gates are removed and each half is simulated exactly.
- **Elided circuits.**
- **Per-cycle fidelity.** A per-cycle fidelity fitted at verifiable sizes, then extrapolated.

Gao et al. showed that XEB is not fidelity at shallow depth (PRX Quantum 5, 010334 (2024), arXiv:2112.01657). Zhou, Stoudenmire and Waintal showed that a noisy device's fidelity is matched by an MPS of modest bond dimension (PRX 10, 041038 (2020), arXiv:2002.07730).

**Mirror circuits.** Proctor et al. introduced mirror circuits: U, a random Pauli layer, and U's quasi-inverse. They measure a circuit's success probability at any width without simulating it. See "Measuring the capabilities of quantum computers", Nat. Phys. 18, 75 (2022), arXiv:2008.11294, and "Scalable randomized benchmarking of quantum computers using mirror circuits", PRL 129, 150502 (2022), arXiv:2112.09853.

**Clifford + T.** Clifford circuits are simulable at any size (Aaronson & Gottesman, PRA 70, 052328 (2004); Stim, Gidney, Quantum 5, 497 (2021), arXiv:2103.02202). A few T gates cost a factor exponential in their number only (Bravyi & Gosset, PRL 116, 250501 (2016), arXiv:1601.07601). Aer's `extended_stabilizer` method follows Bravyi et al., Quantum 3, 181 (2019), arXiv:1808.00128.

**Heavy-hex at scale.** IBM measures layer fidelity on the heavy-hex graph (McKay et al., arXiv:2311.05933). Kim et al. ran 127-qubit kicked-Ising circuits (Nature 618, 500 (2023)), which tensor-network methods then reproduced (Tindall et al., PRX Quantum 5, 010308 (2024), arXiv:2306.14887).

**In this repository.** Experiment 36 measured XEB on a 20-qubit chain (§5.10 there), together with the classical side: tensor-network versus statevector cost, and MPS bond dimension versus depth. Experiments 16, 37 and 38 measured 2–4 × 10⁻³ of signal lost per CZ on `ibm_fez` (`docs/05` §4).

**Gap.** Nothing in the repository measures the per-cycle fidelity of a random circuit beyond 20 qubits, or tests whether 36's chain number holds on the 2-D heavy-hex graph at 40–156 qubits. The three verifiable sub-structures have not been put side by side on the same regions:

- with nested regions, so the same patch is measured with and without active neighbours;
- with an exact referee for every circuit;
- with an honest statement of what each one certifies.

## 2. Problem formulation

**Device graph.** G is the coupling graph of the backend.

- **Couplers.** Couplers with error above min(5 × median, 0.05) are removed. The largest connected remainder is the *chip* (151 qubits and 163 couplers on `fake:fez`; 7 of the 12 dropped couplers report error 1.0).
- **Core.** Readout outliers (above 5 × median) are excluded from the *core* (66 qubits on `fake:fez`).
- **Colouring.** Heavy-hex is bipartite with maximum degree 3, so König's theorem gives a 3-edge-colouring. Our Kempe-chain implementation finds it, with 63 / 58 / 42 couplers per colour.
- **Patches.** Connected *patches* of ≈ 20 qubits are grown from the centre of the core: 20, 13, 11, 22, 2, 20, 20, 23, 20. The growth looks ahead so that no heavy-hex dead ends are stranded, and small fragments merge into a neighbouring patch.
- **Regions.** Each region is a prefix of the patch list: n20 (20 qubits) ⊂ n40 (44) ⊂ n80 (88) ⊂ chip (151).

**Cycle.** A cycle is one Haar-random SU(2) gate u3(θ, φ, λ) on every region qubit, followed by CZ on every region coupler of colour (cycle mod 3). The u3 follows experiment 36's ZYZ Haar sampler, copied verbatim in `circuits.py`. A depth-d circuit is d cycles plus a final SU(2) layer.

**Angles.** Angles are drawn for every *device* qubit from `default_rng([seed, d, tag])` and then restricted to the region. A region's circuit is therefore the restriction of the chip-scale circuit, and a patch carries identical gates in every region that contains it.

**A: mirror circuit.** M = Ũ · P · U, with barriers around P. The frame starts at F = P. Each inverse single-qubit gate is replaced by G̃ = F G† F. F is pushed through each CZ layer of U in reverse order, using CZ (x_a, z_a, x_b, z_b) = (x_a, z_a ⊕ x_b, x_b, z_b ⊕ x_a). Then M = F_final, and the ideal output is t_q = [F_final(q) ∈ {X, Y}]. Ũ is not U†: each of its single-qubit gates differs from the literal inverse by a random Pauli conjugation, so the compiler cannot cancel the two halves.

- *Success probability:* P = Pr(s = t).
- *Polarisation* (Proctor): γ = (Σ_w h_w (−1/2)^w − 4⁻ⁿ)/(1 − 4⁻ⁿ), where h_w is the fraction of shots at Hamming distance w from t.
- *Fit:* P(d) = A f^(2d). The mirror has 2d cycles; A absorbs state preparation and readout.

**B: patch circuit.** U with every CZ whose ends lie in different patches removed. Its ideal distribution factorises as p(x) = Π_j p_j(x_j), and each p_j is computed exactly (2^m statevector, m ≤ 24).

- *Per patch:* XEB_j = 2^m E[p_j(x_j)] − 1, and the ratio r_j = XEB_j / (2^m Σ p_j² − 1). This is experiment 36's estimator; the ratio, not the raw XEB, because the patches are far from Porter–Thomas.
- *Patch-circuit fidelity:* F_B = Π_{j : m_j ≥ 8} r_j, with a shot-bootstrap SE.
- *Fit:* F_B(d) = A f^d.

**C: Clifford core + sparse T.** U_C is the same brickwork with uniformly random single-qubit Cliffords. M = U_C† · P · U_C is a Pauli, so its output is a deterministic bitstring that Stim computes. Inserting k T gates at random (layer, qubit) slots gives

U = C_total Π_j (cos π/8 − i sin π/8 Q_j), up to a phase, with Q_j = V_j† Z_{p_j} V_j,

where V_j is the Clifford prefix before the j-th T. Since C_total is a Pauli, the output distribution has at most 2^k strings. We compute it exactly by expanding the product with Stim's Pauli conjugation; the cost is k conjugations plus ≤ 2^k terms.

- *Global:* F_C = E_dev[p(x)] / Σ p².
- *Local:* λ_det = mean sign(z_q)⟨Z_q⟩_dev over the qubits with z_q = ±1. λ_T is the least-squares scale of the T-affected marginals.
- *Pairs:* ⟨Z_a Z_b⟩ on the region's couplers.

**Normalisation and extrapolation.** Let c be the CZ count per cycle of the circuit measured.

- Error per CZ with the single-qubit gates lumped in: ε = 1 − f^(1/c). Experiment 36's chain gives ε = 4.0 × 10⁻³ (c = 9.5).
- Chip-scale gate-level fidelity at depth 8: F(chip, 8) = (1 − ε̄)^(c_chip · 8), with c_chip = 54.3 on `fake:fez`. Here ε̄ is the weighted mean of ε over the measured sizes. As a sensitivity check, ε is also fitted linearly in n when there are ≥ 3 sizes. The 95 % interval comes from Monte Carlo over the fit uncertainty.

## 3. Method

**Referees, all exact at the size used.**

- A: the target bitstring (frame propagation, O(n d)).
- B: the 2^m patch distributions (qcore `aer` statevector, cached per (patch, depth, seed)).
- C: the sparse distribution (Stim Pauli propagation). It is the same distribution for k = 0, where Stim's tableau simulation is deterministic.
- X36: the 2²⁰ distribution, plus experiment 36's `ibm_fez` XEB on the identical circuit (read-only from 36's hardware record).

**Why Pauli propagation for C, not Aer's `extended_stabilizer`.** Propagation is exact; `extended_stabilizer` is a stabilizer-rank method with a controlled approximation error and sampling noise. It costs k Stim conjugations of a Pauli through the Clifford prefix plus at most 2^k = 256 branch terms: milliseconds at n = 20, and 5 s (d = 8, 13 500 gates) to 10 s (d = 16) at n = 151, dominated by assembling the Stim circuit gate by gate in Python. The cost is polynomial in n and d and exponential only in k. It also yields the whole distribution, not only marginals. The tests check it against a statevector at n = 10 for k ≤ 8.

**Why C is mirrored.** On a forward random-Clifford brickwork (depth 8) we computed the exact ⟨Z_q⟩ with Stim (`forward_only_control` in results.json). The fraction that is non-zero is 0.00, 0.07 and 0.02 at n = 20, 44 and 88, and ⟨Z_a Z_b⟩ ≠ 0 on 0–2 % of couplers. A device sampling noise would match those marginals.

**Predictions.**

1. *Digital error model* (experiment 36's `calibration_prediction`, per physical qubit). F = Π_CZ (1 − e_CZ) Π_q (1 − e_sx)^{#sx}(1 − e_x)^{#x} Π (1 − e_ro), counted on the ISA circuit. We use two forms:
   - with the reported errors, which are average gate infidelities (36's form);
   - with process infidelity, 1.25 e per CZ and 1.5 e per 1q pulse. This is the probability that the equivalent depolarising channel applies a non-identity Pauli, and it is the right form for a success probability.

   The model is also evaluated on the chip-scale forward circuit itself.
2. *Experiment 36's f scaled* by the CZ count per cycle of each circuit.
3. *Clifford twin of every A circuit.* Same region, CZ layers and Pauli layer. Each maximal run of single-qubit layers on a qubit becomes one random Clifford written as rz·sx·rz·sx·rz, with the two sx pulses of a compiled Haar u3. The inverse half is the literal inverse. The twin is simulated in Stim under the Pauli twin of the `fake:fez` calibration (4 000 shots) at every n. Single-qubit Cliffords form a 2-design, so its single-error statistics match the Haar mirror.
4. *Rehearsal of the job itself* on the Pauli twin (`verifiable_rcs.rehearsal`, the same sampler the hardware script installs on fake backends). The noise is depolarising after sx / x / cz with λ = 2e / 2e / 4e/3, no error on virtual rz, and symmetric readout flips. Methods, chosen per connected component of the two-qubit interaction graph:
   - Aer stabilizer for Clifford circuits;
   - exact Clifford+T trajectories for C;
   - shared-trajectory MPS or statevector for Haar circuits, where each distinct Pauli-error pattern is simulated once and its shots are drawn from that pure state.

   Patch circuits split into their patches. A circuit whose trajectory cost exceeds 120 s is skipped and listed.

**Classical cost of the same circuits.** For the full forward circuit U of each region at d ∈ {4, 8, 12} we report:

- statevector memory and time at experiment 36's measured Aer rate;
- the exact-MPS bond bound in breadth-first order;
- the contraction width and cost of one amplitude, from quimb + cotengra with the best of 3 three-second greedy searches and simplification ADCS, as in 36 §3. Time = 36's 7 ms overhead + cost / 36's 2.2 × 10⁸ multiply-adds/s.

**Checklist items** (`docs/04` §5) are addressed in §5.8.

## 4. Experimental setup

| item | value |
|---|---|
| device graph | `fake:fez` (Heron r2, 156 qubits). Chip: 151 qubits, 163 couplers (12 dropped, 5 qubits off-chip). Core: 66 qubits (11 readout outliers kept out) |
| default job | n ∈ {20, 44, 88}. A: d ∈ {4, 8, 16}. B: d ∈ {4, 8}. C: (d, k) ∈ {(8, 0), (8, 8)}. Plus the X36 anchor at d = 8. 22 circuits, seed 0, 4 000 shots: 30.8 QPU s |
| `--full` job | + chip (151 qubits). A: d ∈ {2, 4, 8, 16} + seed 1 at d = 8. B: d ∈ {4, 8, 12}. C: {4, 8} × {0, 4, 8}. X36: d ∈ {4, 8, 12}. 59 circuits, 82.6 QPU s |
| transpile | qcore.hwjob (opt level 1, routing "none", trivial layout of full-width circuits): every circuit SWAP-free, ISA 2q count = logical count |
| twin | Stim, 4 000 shots per A circuit |
| rehearsal | 400 shots per circuit, ≤ 120 s per circuit. B bias probe: n20 patch at d ∈ {12, 16}, 600 shots |
| classical | quimb 1.15 + cotengra 0.8.2 (greedy only), 3 × 3 s per cell; Qiskit 2.5.2, Aer 0.17.2, qiskit-ibm-runtime 0.50.0, Stim 1.16 |
| machine | Apple M1 Pro (10 cores), 16 GB, macOS 27, Python 3.13. Shared with other agents' jobs: load average 25–65 during the runs |
| device run | `ibm_fez`, 2026-10-08, job `db3l1qslf4us73c1h0sg`: the default job (22 circuits × 4 000 shots), 25 QPU s. Regions from the live calibration: 24 / 44 / 99 qubits (§5.9) |
| wall-clock | `run.py` 606 s (build 18 s, twins 15 s, rehearsal 141 s, B probe 260 s, TN searches 148 s); `run.py --full` 1 000 s; `run.py --quick` 69 s; `pytest` 23 tests in 20–32 s; hardware dry run 20 s (`--full` 67 s); fake rehearsal through the harness 196 s |

## 5. Results

All numbers are from `results/results.json` (default job), `results/results_full.json` (`--full`) and the hardware-script records in `results/hardware/`. The device run (§5.9) comes from its record and from `results/hardware_analysis.json`, which `run.py --hardware` derives from it offline.

### 5.1 The job

All 22 circuits embed without SWAPs, and the ISA two-qubit count equals the logical count. A uses 54–994 CZ, B 27–226 and C 106–508. On `fake:fez` the default job uses 88 physical qubits: median readout error 0.74 %, median CZ error 3.9 × 10⁻³. On `ibm_fez` the live partition gave 99 (§5.9). C with k = 8 compiles to exactly the pulses of k = 0, because T is a virtual rz on Heron. The per-circuit table is in `scripts/HARDWARE.md`.

### 5.2 Referees

| circuit | exact reference |
|---|---|
| A, n = 20 / 44 / 88 | one target string, Hamming weight 8–12 / 18–25 / 39–49, at all depths |
| B, n20 patch, d = 4 / 8 | ideal XEB 23.0 / 6.1 (Porter–Thomas would be ≈ 1) |
| B, n40 / n80 patches | ideal XEB 3.0–23.0 (d = 4) and 2.5–14.3 (d = 8); the 2-qubit fragment (0.43 / 0.18) is reported but not multiplied in |
| C, k = 0 | support 1 (deterministic string) at every n |
| C, k = 8, n = 20 / 44 / 88 | support 64; 8 / 13 / 8 qubits with \|⟨Z⟩\| < 1 (values 0, ½, 1/√2) |
| X36 chain20 d = 8 | ideal XEB 12.41, identical to experiment 36's record; 36 measured a ratio of 0.679 ± 0.030 on `ibm_fez` |

### 5.3 Predictions: per-cycle fidelity vs n (the headline table)

The f columns are per cycle. ε is the error per CZ with the single-qubit gates lumped in (36: 4.0 × 10⁻³).

| region | n | CZ / cycle (A circuit) | Clifford twin f (ε) | calibration f, reported e / process e (ε, process) | 36 scaled f | rehearsal f, Haar mirror (ε) |
|---|---|---|---|---|---|---|
| n20 | 20 | 6.6 | 0.9501 ± 0.0036 (7.7 × 10⁻³) | 0.959 / 0.947 (8.2 × 10⁻³) | 0.974 | 0.958 ± 0.009 (6.5 × 10⁻³) |
| n40 | 44 | 15.4 | 0.8890 ± 0.0077 (7.6 × 10⁻³) | 0.913 / 0.888 (7.7 × 10⁻³) | 0.940 | – (only d = 4 within budget) |
| n80 | 88 | 31.7 | 0.7725 ± 0.0169 (8.1 × 10⁻³) | 0.840 / 0.797 (7.2 × 10⁻³) | 0.881 | – |
| chip (calibration of U itself) | 151 | 54.3 | – | 0.722 / 0.655 | 0.804 | – |

**Reading the table.**

- **ε is flat across n.** Under the Pauli twin, ε is the same at every size, 7.6–8.1 × 10⁻³. That is the twin's assumption: local errors and no crosstalk.
- **ε is twice 36's device value.** The `fake:fez` calibration of these qubits is 1.7× worse than the 2.2 × 10⁻³ median CZ error on 36's chain qubits on the day 36 ran. On top of that, process infidelity is 1.25 × the reported average infidelity.
- **Why the device run matters.** The question for the device is whether its ε(n) stays flat and at 36's 4.0 × 10⁻³, or grows with n through crosstalk and spectator errors that no calibration number contains.
- **The answer (§5.9).** On `ibm_fez`, ε is flat between 24 and 44 qubits (difference 0.8 ± 1.8 × 10⁻³) at 1.6–1.8× 36's value. The 99-qubit region gives only a lower limit.

### 5.4 Rehearsal of the job on the `fake:fez` Pauli twin (400 shots)

- **A (mirror circuits).**
  - P(target), with calibration predictions in reported / process e:

    | n | d | P(target) | calibration |
    |---|---|---|---|
    | 20 | 4 | 0.537 [0.489, 0.586] | 0.569 / 0.507 |
    | 20 | 8 | 0.380 [0.334, 0.428] | 0.403 / 0.325 |
    | 44 | 4 | 0.230 [0.191, 0.274] | 0.292 / 0.224 |

  - The Clifford twin gives 0.552, 0.347 and 0.274 for the same three circuits.
  - The other Haar mirrors exceed the MPS / statevector budget and are skipped. Those are 6 circuits: n20 d16, n40 d8/d16 and all three at n88.
  - Polarisation γ lies below P (0.449, 0.317, 0.148). At 44 qubits readout near misses (w = 1–2) contribute −½ and +¼ weights, so we fit P. A_fit_gamma is in the record.
- **C (Clifford core + sparse T).**
  - Global: F_xeb = 0.370 ± 0.024 (n20, k = 0), 0.381 ± 0.038 (n20, k = 8), 0.163 ± 0.018 (n44), 0.005 ± 0.003 (n88). The calibration model with reported e gives 0.435 / 0.435 / 0.170 / 0.027.
  - Local: λ_det is 0.785, 0.780, 0.798 and 0.794. A deterministic qubit's polarisation depends only on its light cone, so it does not fall with n while the global F does.
  - T gates: at k = 8, λ_T = 0.774 ± 0.030 against λ_det = 0.780. The T-affected marginals lose exactly as much as the Clifford ones, as they must: T is virtual.
  - Scaling: after multiplying exact ⟨Z⟩ by λ_det, the mean marginal error drops from 0.19–0.22 to 0.06–0.07.
- **B (patch XEB).** The product ratios are 0.747 ± 0.100 / 0.740 ± 0.068 (n20, d = 4 / 8), 0.679 / 0.528 (n44) and 0.380 / 0.307 (n88). Per patch the ratio sits **above** the twin's no-error probability: 0.75 vs 0.65 at d = 4 and 0.74 vs 0.52 at d = 8 for the n20 patch. The B bias probe extends this to deeper n20 patches:

  | d | ideal XEB | XEB ratio | F (calibration, process e) | ratio / F |
  |---|---|---|---|---|
  | 4 | 22.97 | 0.747 ± 0.096 | 0.650 | 1.15 |
  | 8 | 6.13 | 0.740 ± 0.065 | 0.521 | 1.42 |
  | 12 (probe, 600 shots) | 10.18 | 0.699 ± 0.074 | 0.425 | 1.65 |
  | 16 (probe, 600 shots) | 3.51 | 0.680 ± 0.060 | 0.338 | 2.01 |

  These patches are far from Porter–Thomas, with ideal XEB 3–23. A local error late in the circuit leaves most of the heavy outputs heavy, so the ratio decays more slowly than the fidelity, as experiment 36 §5.6 found on the chain. The B-based per-cycle f (0.998 ± 0.041 at n20) is therefore an upper bound, not a fidelity. On heavy-hex patches the ideal XEB only approaches 1 at depths (d ≳ 20) where the device signal is already small.
- **Same patch inside growing regions.** The z between the 20-qubit and the 88-qubit region is −0.7 and −0.4 for patch 0 at d = 4 / 8, and |z| ≤ 1.1 for patches 1 and 2. The twin has no crosstalk, so this is the null distribution of the test the device will make.
- **X36 anchor.** The rehearsal ratio is 0.531 ± 0.068 (the harness rehearsal gives 0.621 ± 0.075), against 0.679 ± 0.030 measured by experiment 36 on `ibm_fez` for the identical circuit. The `fake:fez` calibration of the VF2-chosen chain is worse than `ibm_fez` was that day.

The figures of this rehearsal (`results/decay.png`, `eps_vs_n.png`, `qubit_map.png`, `c_marginals.png`) now carry the device points and are shown in §5.9.

### 5.5 Extrapolation to the chip-scale circuit (n = 151, 54.3 CZ per cycle, depth 8)

| source of ε | ε per CZ (lumped) | F(chip, d = 8), gate level [95 % CI] |
|---|---|---|
| Clifford twin, A at n = 20/44/88, constant ε | 7.78 × 10⁻³ ± 0.34 × 10⁻³ | **0.034 [0.025, 0.045]** |
| Clifford twin, ε linear in n | 8.42 × 10⁻³ at n = 151 | 0.025 [0.007, 0.086] |
| rehearsal, A (n20 only) | 6.5 × 10⁻³ ± 1.5 × 10⁻³ | 0.058 [0.016, 0.20] |
| rehearsal, B (biased, §5.4) | 2.6 × 10⁻³ ± 2.0 × 10⁻³ | 0.33 [0.06, 1.0] |
| calibration model of the chip-scale circuit itself | – | 0.065 (reported e) / 0.028 (process e) |
| experiment 36's chain ε = 4.0 × 10⁻³ | 4.0 × 10⁻³ | 0.175 |

**Reading the table.**

- **Twin vs calibration.** The twin's extrapolation (0.034) agrees with the calibration model of the chip-scale circuit (0.028), even though the chip also contains the 11 readout outliers and the worse couplers the small regions avoid. Readout does not enter the gate-level F. The worse couplers are a small fraction of 447 CZ.
- **If the device holds 36's value.** On the device, F(chip, 8) would be about 0.18 if ε stays at 36's 4 × 10⁻³ per CZ.
- **If the device follows the calibration.** It would be about 0.03 if ε follows the calibration, as the twin does.
- **The chip-scale run.** `--full` measures the chip-scale A and B circuits directly, so the extrapolation becomes a prediction that the same job tests (§5.6).
- **Measured (§5.9).** The default job on `ibm_fez` gives 0.046 [0.022, 0.097]. That is the calibration branch, not experiment 36's 0.175.

### 5.6 The `--full` job rehearsed: the chip-scale circuits measured directly (`results/results_full.json`)

The `--full` job has 59 circuits (82.6 QPU s). Every A circuit got a 4 000-shot Clifford twin. The job was rehearsed at 400 shots; 23 circuits exceeded the 120 s budget and were skipped (listed in the record). The run took 1 000 s.

- **A at chip scale.**
  - *Twin success probability:* 0.0265 / 0.0043 / 0.0005 / 0 at d = 2 / 4 / 8 / 16. Only d ≤ 4 is above 2 SE at 4 000 shots. On the device as well, the 151-qubit mirror carries signal only at d ≤ 4.
  - *Direct chip-scale fit:* f = 0.633 ± 0.041 per cycle (ε = 8.0 × 10⁻³), so the depth-8 gate-level fidelity **measured at chip scale is F = 0.030 [0.011, 0.075]**. The calibration model of the circuit (process infidelity) gives 0.028.
  - *Extrapolation from the n ≤ 88 regions of the same twin:* ε = 6.8 × 10⁻³, F = 0.052 [0.046, 0.058]. That is 1.7× too high, and its interval does not cover the direct value. The cause is the depth range, not shot noise: with the d = 2 points of `--full`, the small-n fits give ε = 6.5–7.1 × 10⁻³, against 7.6–8.1 × 10⁻³ from d ≥ 4 in the default job and 7.6–8.7 × 10⁻³ from the calibration. The statistical interval of an extrapolation understates its systematic error; on the device, `--full`'s direct chip-scale points are the check.
  - *Haar rehearsal:* P(target) = 0.007 [0.003, 0.022] for A_chip at d = 2, against a calibration prediction of 0.026 / 0.015.
- **B at chip scale.** The product ratio over the 8 patches of ≥ 8 qubits is 0.294 ± 0.090 (d = 4) and 0.091 ± 0.027 (d = 8). The calibration model gives 0.028 / 0.007. The per-patch bias of §5.4 compounds over 8 patches to ≈ 10×. B_chip at d = 12 was over budget.
- **C at chip scale.**
  - λ_det = 0.907 (d = 4) and 0.775 (d = 8), the same as at 20 qubits (0.930 / 0.783). The polarisation of a deterministic qubit is independent of n, so a device whose λ_det falls with n has non-local errors.
  - F_xeb = 0.010 ± 0.005 at d = 4 (calibration 0.011).
  - At n88, d = 4 the Clifford+T trajectories ran: the support is 16 (k = 4) and 256 (k = 8), with λ_T = 1.00 / 0.83 against λ_det = 0.92.
- **Same patch inside growing regions, including the chip.** |z| ≤ 1.7 for all 11 patch × depth pairs. This is the null distribution of the crosstalk test.
- **X36 anchors at d = 4 / 8 / 12.** The ratio is 0.826 ± 0.106 / 0.655 ± 0.075 / 0.591 ± 0.080, against experiment 36's `ibm_fez` 0.781 / 0.679 / 0.545 on the identical circuits (|z| ≤ 0.5).

![decay, full](results/decay_full.png)
![A error map at chip scale (twin)](results/qubit_map_full.png)

### 5.7 Classical cost of the same circuits (full forward U)

| region | d | statevector | exact-MPS bound | TN one amplitude: best W, 10^cost (other searches) | time per amplitude (36's rate) |
|---|---|---|---|---|---|
| n20 | 4 / 8 / 12 | 2²⁰, 0.05–0.14 s | χ ≤ 2⁴ / 2⁸ / 2⁹ | W = 2 / 4 / 6 | 7 ms |
| n40 (44) | 4 / 8 / 12 | 2⁴⁴ = 281 TB, ≈ 4 × 10⁶ s | 2⁸ / 2¹⁴ / 2¹⁶ | W = 2 / 5 (6, 6) / 8 (19, 28) | 7 ms |
| n80 (88) | 4 / 8 / 12 | 2⁸⁸ | 2⁹ / 2¹⁶ / 2²⁴ | W = 4 / 8 (27, 30) / 14 (40, 45) | 7 ms / 7 ms / 11 ms |
| chip (151) | 4 / 8 / 12 | 2¹⁵¹ | 2¹⁴ / 2²³ / 2³² | W = 4 / **12**, 10^5.4 (11, 40) / 20, 10^8.4 (47, 95) | 7 ms / **8 ms** / 1.0 s |

**Reading the table.**

- **Statevector.** Statevector simulation ends at n ≈ 29 on this laptop.
- **Tensor networks.** Heavy-hex is so sparse that one amplitude of the 151-qubit depth-8 circuit costs 10^5.4 multiply-adds along the best greedy path found. That is ≈ 8 ms, so the 4 000 amplitudes an XEB check needs cost ≈ 35 s.
- **Search noise.** Independent 3-second searches scatter by up to 10²² in cost (experiment 36 §5.2 found the same), so every TN cell is an upper bound.
- **Consequence.** Nothing in this job is a classically hard instance. At the device's fidelity (F ≈ 0.03–0.2 at chip scale and depth 8) a bond-dimension-limited MPS or a patch sampler would also match it (Zhou–Stoudenmire–Waintal; experiment 36 §5.7). The job measures error per cycle; it does not compete.

### 5.8 Checklist (`docs/04` §5)

1. *Strongest classical baseline / exact referee.*
   - A and C: exact referees at every n (frame propagation; Stim + Pauli propagation).
   - B: exact per patch. X36: exact 2²⁰.
   - The classical cost of the full circuits is reported, with TN contraction cheap (§5.7).
   - Predictions: the calibration model in two forms, a Clifford twin and a full rehearsal.
2. *Proxy vs real objective.*
   - The patch-XEB ratio is a proxy for fidelity, and it is biased high by 1.15–2.0× at d = 4–16, growing with depth (§5.4). It is reported as an upper bound, not used for the headline.
   - The mirror success probability is a proxy for the forward circuit's fidelity (§6).
3. *Feasibility.* Not an optimisation problem; every output string is valid.
4. *Inherited classical input.*
   - The calibration chooses the regions. The small regions avoid readout outliers and bad couplers, which biases the small-n ε low compared with the whole chip. The chip-scale calibration model and `--full` quantify this.
   - Experiment 36's f is an input to one prediction only.
5. *Lossy pre-processing.* Chip-edge fragments under 8 qubits (one 2-qubit patch in n80) are left out of B's product. They are listed, not hidden.
6. *Simulability.*
   - Everything at n = 20 is statevector-exact.
   - A and C are exact at any n by construction; B per patch.
   - The full forward circuits at n ≥ 44 are TN-cheap (§5.7).
   - So the claims are about the device's error per cycle, never about classical hardness.
7. *Seeds + CIs + a structure-removing control.*
   - Seeds are fixed everywhere. Wilson CIs on P; shot-SE or bootstrap on γ, XEB and marginals; Monte Carlo CIs on the extrapolation.
   - Controls: the forward-only Clifford brickwork (marginals ≈ 0, §3); the ideal-sample floor of every C metric; the same patch circuit inside regions of different size (crosstalk null test); the uniform-sampler baseline of XEB, which is 0 by construction.
8. *Equal budgets.* Not a sampler-vs-optimiser comparison.
9. *Legality behind structural claims.* "Same patch circuit in every region" is asserted in the tests (angles and couplers identical). "Clifford core is a Pauli" is asserted before every distribution.
10. *Classical exact-size limits and time.*
    - Statevector: n ≤ 29 on 16 GB (2²⁰: 0.05–0.14 s).
    - All referees (13 patch / chain statevectors of 2¹¹–2²², 6 Clifford+T distributions): built in 7–18 s.
    - Clifford twins: 15 s for 9 circuits × 4 000 shots.
    - Rehearsal: 141 s.

### 5.9 Hardware run (`ibm_fez`, job `db3l1qslf4us73c1h0sg`, 2026-10-08, 25 QPU s)

**The run.** The default job ran on `ibm_fez` on 2026-10-08: 22 circuits × 4 000 shots, 25 QPU s billed (estimate 30.8 s). No error mitigation, dynamical decoupling or twirling. Record: `results/hardware/exp46-verifiable-rcs_ibm_fez_db3l1qslf4us73c1h0sg.json`. Derived tables: `results/hardware_analysis.json`, written offline by `run.py --hardware` from the stored counts.

- **Regions.** The partition was built from that morning's calibration. The usable chip has 152 qubits and 164 couplers; 12 couplers were dropped and 13 readout outliers kept out of the 114-qubit core. The patches have 24, 20, 14, 20, 21, 15, 2, 14, 16, 1, 2 and 3 qubits, so the nominal regions n20 / n40 / n80 have **24 / 44 / 99 qubits** on the device (20 / 44 / 88 on `fake:fez`). All 22 circuits are SWAP-free, with ISA 2q count = logical count.
- **Calibration of the qubits used** (submission snapshot): CZ median 2.6 × 10⁻³ (max 1.3 × 10⁻²) on the 102 couplers of the 99-qubit region, readout median 0.88 % (max 4.8 %), T1 / T2 medians 122 / 82 µs. The `fake:fez` twin had 3.9 × 10⁻³ and 0.74 %.
- **Re-check.** The circuits were rebuilt offline from the pinned partition and `analyse_job` was re-run on the stored counts. It reproduces all 2 413 numbers of the record's `metrics` exactly (max |diff| = 0), and the rebuilt exact referees (targets, sparse distributions, patch ideal XEB) equal the stored ones.

**A: mirror circuits.** P(target) is an exact success probability at any n. Intervals are 95 % Wilson; γ is ± its shot SE.

| circuit | n | d (cycles) | CZ | P(target) [95 %] | γ ± SE | calibration model F / F_proc | P / F_proc |
|---|---|---|---|---|---|---|---|
| A_n20_d04 | 24 | 4 (8) | 66 | 0.357 [0.342, 0.371] | 0.276 ± 0.009 | 0.495 / 0.438 | 0.81 |
| A_n20_d08 | 24 | 8 (16) | 126 | 0.197 [0.185, 0.209] | 0.144 ± 0.008 | 0.373 / 0.300 | 0.66 |
| A_n20_d16 | 24 | 16 (32) | 250 | 0.106 [0.097, 0.116] | 0.081 ± 0.006 | 0.211 / 0.140 | 0.76 |
| A_n40_d04 | 44 | 4 (8) | 120 | 0.149 [0.138, 0.160] | 0.091 ± 0.007 | 0.297 / 0.238 | 0.63 |
| A_n40_d08 | 44 | 8 (16) | 234 | 0.050 [0.043, 0.057] | 0.028 ± 0.004 | 0.178 / 0.120 | 0.42 |
| A_n40_d16 | 44 | 16 (32) | 464 | 0.013 [0.010, 0.017] | 0.007 ± 0.002 | 0.061 / 0.029 | 0.46 |
| A_n80_d04 | 99 | 4 (8) | 282 | 0.010 [0.007, 0.014] (40 successes) | 0.003 ± 0.002 | 0.062 / 0.036 | 0.28 |
| A_n80_d08 | 99 | 8 (16) | 560 | 0 [0, 0.001] | 0.000 ± 0.000 | 0.016 / 0.006 | < 0.16 |
| A_n80_d16 | 99 | 16 (32) | 1 098 | 0 [0, 0.001] | 0.000 ± 0.000 | 0.0012 / 0.0002 | – |

**The headline: per-cycle fidelity and error per CZ.** The device columns fit P = A f^(2d). Following experiment 36, the fit SE is inflated by √χ²_red, and the intervals are ± 1.96 SE. ε is lumped as in §2, and every prediction column refers to the same circuits on the same qubits except the twin (`fake:fez` regions).

| region | n | CZ / cycle | device f per cycle [95 %] | device ε per CZ [95 %] | χ²_red | twin f (ε), `fake:fez` | `ibm_fez` calibration f, reported / process e (ε, process) | 36 scaled f |
|---|---|---|---|---|---|---|---|---|
| n20 | 24 | 7.98 | 0.949 [0.930, 0.968] | **6.6 [4.1, 9.1] × 10⁻³** | 25 | 0.950 (7.7 × 10⁻³), n = 20 | 0.965 / 0.954 (5.9 × 10⁻³) | 0.969 |
| n40 | 44 | 14.7 | 0.897 [0.865, 0.928] | **7.4 [5.0, 9.7] × 10⁻³** | 11 | 0.889 (7.6 × 10⁻³) | 0.936 / 0.916 (6.0 × 10⁻³) | 0.943 |
| n80 | 99 | 34.9 | no fit: 0 / 4 000 at d = 8 and 16; d = 4 → 8 gives f ≤ 0.747 | **≥ 8.4 × 10⁻³** (d = 4 → 8, 95 %) | – | 0.773 (8.1 × 10⁻³), n = 88 | 0.849 / 0.805 (6.2 × 10⁻³) | 0.870 |

The decay is not a single exponential, so the table below splits it into consecutive depth pairs. Each entry is ε = 1 − r^(1/ΔN_CZ), where r is the ratio of success probabilities and ΔN_CZ the extra CZs of the deeper mirror. The 95 % interval is Clopper–Pearson on k₂ / (k₁ + k₂), which stays finite when k₂ = 0.

| region | d = 4 → 8: device ε [95 %] | twin | calibration, process e | d = 8 → 16: device ε [95 %] | twin | calibration, process e |
|---|---|---|---|---|---|---|
| n20 (24) | 9.9 [8.4, 11.3] × 10⁻³ | 8.9 × 10⁻³ | 6.3 × 10⁻³ | 5.0 [4.0, 5.9] × 10⁻³ | 7.3 × 10⁻³ | 6.1 × 10⁻³ |
| n40 (44) | 9.5 [8.1, 11.0] × 10⁻³ | 8.4 × 10⁻³ | 6.0 × 10⁻³ | 5.7 [4.4, 7.1] × 10⁻³ | 7.2 × 10⁻³ | 6.2 × 10⁻³ |
| n80 (99) | ≥ 8.4 × 10⁻³ (40 → 0 successes) | 8.2 × 10⁻³ | 6.3 × 10⁻³ | – (0 → 0) | 7.3 × 10⁻³ | 6.4 × 10⁻³ |

**Reading the headline.**

- **The twin's number, not experiment 36's.**
  - The device ε agrees with the Clifford twin's 7.7 / 7.6 × 10⁻³ (z = −0.8 and −0.2) and with the live calibration model in process infidelity (1.11× and 1.24× it, z = 0.5 and 1.2).
  - The reported-error model, experiment 36's form, is 1.5–1.6× too optimistic.
  - Against experiment 36's 4.0 ± 0.3 × 10⁻³ the device is 1.6× and 1.8× higher (z = 2.0 and 2.7). The constant fit over both sizes gives 7.0 ± 0.9 × 10⁻³ (z = 3.3).
  - The twin was right partly by compensation. The `fake:fez` calibration is 1.5× worse than today's `ibm_fez` on these qubits (CZ median 3.9 vs 2.6 × 10⁻³), and the device is worse than its own calibration.
- **Flat in n within this job's resolution.**
  - ε(24) and ε(44) agree (difference 0.8 ± 1.8 × 10⁻³).
  - At 99 qubits only the d = 4 → 8 slope exists. Its 95 % lower limit, 8.4 × 10⁻³, is consistent with the same pair at 24 and 44 qubits (9.9 and 9.5 × 10⁻³) and lies above 36's 4.0 × 10⁻³.
  - What does change with n is the device / calibration ratio at fixed depth, which falls: 0.81, 0.63 and 0.28 at d = 4. That is a loss which the calibration does not contain, concentrated on particular qubits (the map below and "Spectators").
- **The decay is curved.** χ²_red is 25 and 11. The d = 4 → 8 slope is twice the d = 8 → 16 slope at both sizes, whereas the twin's curvature is 1.2× and the calibration model has none. With one circuit per depth, instance-to-instance scatter cannot be separated from a genuinely non-exponential decay, for example coherent errors that partly echo in deeper mirrors. The γ fit gives the same f (0.948 ± 0.012 and 0.891 ± 0.019).

**B: patch XEB, an upper bound on fidelity.** Ratio = XEB / ideal XEB per patch (± shot SE). The product is over patches of ≥ 8 qubits, ± bootstrap SE [95 %]. F_proc is the live calibration model of that patch's gates and readout.

| circuit | n | per-patch ratio (patch size, ideal XEB) | product [95 %] | calibration F_proc | ratio / F_proc per patch |
|---|---|---|---|---|---|
| B_n20_d04 | 24 | 0.708 ± 0.029 (24, 40.4) | 0.708 [0.653, 0.763] | 0.557 | 1.27 |
| B_n20_d08 | 24 | 0.565 ± 0.021 (24, 7.9) | 0.565 [0.520, 0.609] | 0.462 | 1.22 |
| B_n40_d04 | 44 | 0.730 ± 0.031 (24) · 0.819 ± 0.028 (20, 31.9) | 0.598 [0.532, 0.664] | 0.373 | 1.31, 1.22 |
| B_n40_d08 | 44 | 0.593 ± 0.020 · 0.628 ± 0.020 (20, 6.6) | 0.372 [0.337, 0.408] | 0.269 | 1.28, 1.08 |
| B_n80_d04 | 99 | 0.695 ± 0.028 · 0.774 ± 0.027 · 0.874 ± 0.019 (14, 2.9) · 0.756 ± 0.025 (20, 17.8) · 0.699 ± 0.026 (21, 18.6) | 0.248 [0.211, 0.285] | 0.109 | 1.08–1.25 |
| B_n80_d08 | 99 | 0.612 ± 0.023 · 0.689 ± 0.021 · 0.685 ± 0.024 (14, 4.4) · 0.734 ± 0.028 (20, 6.3) · 0.539 ± 0.019 (21, 7.9) | 0.114 [0.095, 0.134] | 0.049 | 1.04–1.32 |

- **B sits above the model, A below it.** Every patch's ratio exceeds the calibration model (1.04–1.32×; the products 1.2–2.4×), while every A circuit is *below* its own calibration model (0.28–0.81×, and < 0.16 at n = 99, d = 8).
- **So B overstates fidelity on the device, as the twin predicted** (§5.4: 1.15× at d = 4, 1.4× at d = 8). The patch fits, f = 0.945 ± 0.013, 0.888 ± 0.017 and 0.824 ± 0.024 (ε = 7.0 ± 1.7, 8.1 ± 1.3 and 5.9 ± 0.9 × 10⁻³), are two-point slopes of a biased estimator. They are not used for the headline.

**C: Clifford core + 8 T gates.** The exact output distribution comes from Pauli propagation, with support 1 / 256 / 128 / 16. λ_T is compared with the k = 0 polarisation of the *same qubits*: the Clifford core and Pauli layer are identical, and only the T gates differ. Every entry is ± its bootstrap SE.

| circuit | n | support | F_xeb | calibration F / F_proc | λ_det | λ_T | k = 0, same qubits: λ (λ_T − λ) | mean \|Δ⟨Z⟩\|, raw → scaled by λ_det |
|---|---|---|---|---|---|---|---|---|
| C_n20_k0 | 24 | 1 | 0.269 ± 0.007 | 0.426 / 0.366 | 0.782 ± 0.003 | – | – | 0.218 → 0.072 |
| C_n20_k8 | 24 | 256 | 0.281 ± 0.012 | 0.426 / 0.366 | 0.819 ± 0.004 | 0.749 ± 0.012 | 0.763 (−0.015 ± 0.012) | 0.163 → 0.045 |
| C_n40_k0 | 44 | 1 | 0.085 ± 0.005 | 0.226 / 0.172 | 0.770 ± 0.003 | – | – | 0.230 → 0.076 |
| C_n40_k8 | 44 | 128 | 0.084 ± 0.006 | 0.226 / 0.172 | 0.808 ± 0.003 | 0.730 ± 0.007 | 0.720 (+0.010 ± 0.008) | 0.195 → 0.081 |
| C_n80_k0 | 99 | 1 | 0.0015 ± 0.0006 | 0.030 / 0.015 | 0.705 ± 0.002 | – | – | 0.296 → 0.109 |
| C_n80_k8 | 99 | 16 | 0.0002 ± 0.0001 | 0.030 / 0.015 | 0.706 ± 0.002 | 0.664 ± 0.008 | 0.685 (−0.021 ± 0.009) | 0.286 → 0.107 |

- **The T gates are free on the device too.**
  - On the same qubits, λ_T(k = 8) − λ(k = 0) is −0.015 ± 0.012, +0.010 ± 0.008 and −0.021 ± 0.009.
  - The raw gap λ_det − λ_T of 0.04–0.08 is a selection effect. The T-affected qubits are a different, worse set: the same qubits score the same λ at k = 0.
  - The verifier scores non-Clifford output exactly at 99 qubits.
- **λ_det falls with n:** 0.782 → 0.770 → 0.705 at k = 0. The twin is flat (0.785 / 0.798 / 0.794), as it must be under local noise (§5.6: the same at 151 qubits).
- **Global vs local.** The global F_xeb falls faster than the model: 0.73, 0.49 and 0.10 of F_proc at 24, 44 and 99 qubits. Scaling the exact marginals by λ_det still cuts their error 2.4–3.6× at every n.

**Spectators and crosstalk.**

- **B, the same decoupled patch in growing regions** (the record's test). The z values are +0.34 and −1.52 for patch 0 at d = 4 / 8 (24 vs 99 qubits), and +1.16 and −2.13 for patch 1 (44 vs 99).
  - So |z| ≤ 2.1. The one |z| > 2 has the sign *opposite* to crosstalk: the patch scores higher inside the 99-qubit region.
  - Combined, the patch fidelity in the largest region divided by that in the smallest is 1.03 [0.96, 1.11] (χ²_red = 2.3 included). The twin's null was |z| ≤ 1.1.
  - Running 75 more qubits in parallel costs a decoupled patch nothing at the 5–10 % level.
- **The same qubits inside *coupled* regions** (A and C, added in this analysis). When the region grows to 99 qubits, the 24 n20 qubits lose polarisation 2 P(bit right) − 1:

  | circuit | device loss ± SE | twin loss |
  |---|---|---|
  | A d = 4 | 0.022 ± 0.003 | 0.013 |
  | A d = 8 | 0.051 ± 0.005 | 0.015 |
  | C d = 8 | 0.076 ± 0.005 | 0.019 |

  The twin's loss is the light-cone spread of Pauli errors from the added gates.
  - The loss is concentrated on the boundary qubits that gain new CZ neighbours (90, 91, 51, 53, 38, 39, 49). They lose up to 0.24 (A d = 8) and 0.34 (C); the median qubit loses 0.008 / 0.024 / 0.028.
  - Errors that enter through the couplers to the new neighbours cost the device 1.7–4× what the calibration-based Pauli twin predicts.
  - This is what pulls λ_det and the large-n success probabilities below the calibration model. B, which cuts those couplers, does not see it.
- **The per-qubit map.**
  - At d = 4 on 99 qubits, the median qubit is wrong with probability 0.065. The worst are 11 (0.21), 53 (0.15), 35, 12 and 91 (0.14), and 108 (0.135).
  - Qubit 69, broken in every 2026-10-05 job (`docs/05` §4), works today: 0.11 (24-qubit circuit 0.105, median 0.059).

**X36 anchor: experiment 36's own circuit, same job.**

- **The comparison.** The XEB ratio is 0.539 ± 0.024 (XEB 6.69 ± 0.30 of ideal 12.41), against 0.679 ± 0.030 in experiment 36 (z = −3.6). The ratio of the two is 0.79 [0.70, 0.89].
- **Not the same qubits.** VF2 laid the circuit out on qubits 3–5, 16, 23–25, 37, 45–51, 58 and 68–71, including 69. Experiment 36 used 89–146 on 2026-10-05. No qubit is shared, so the anchor measures day *and* layout drift.
- **What the calibration accounts for.** It predicts 0.550 (reported e) / 0.487 (process e) for today's layout and 0.627 for 36's layout under today's calibration (36's re-fetched record). That is a factor 0.88 of the 0.79; the remaining 0.91 is beyond the calibration.
- **Per CZ.** Read as a loss per CZ, the drop is 3.0 [1.5, 4.8] × 10⁻³ extra per CZ over the circuit's 76 CZ. That takes 36's 4.0 × 10⁻³ to ≈ 7 × 10⁻³, the value the mirrors measure on the 2-D regions.
- **Consequence.** Most of the gap between this job's ε and experiment 36's is today's device on today's qubits, not the 2-D geometry. That reading is crude, because an XEB ratio is not a fidelity, but it is consistent.

**Chip-scale extrapolation.** The target is the 152-qubit usable chip of the run: 54.7 CZ per cycle, depth 8, gate level.

| source of ε | ε per CZ (lumped) | F(chip, d = 8) [95 %] |
|---|---|---|
| device A, n = 24 / 44, constant ε (record headline) | 7.0 ± 0.9 × 10⁻³ | **0.046 [0.022, 0.097]** |
| device A, d = 4 → 8 slopes only | 9.7 ± 0.5 × 10⁻³ | 0.014 [0.009, 0.021] |
| device A, d = 8 → 16 slopes only | 5.2 ± 0.4 × 10⁻³ | 0.102 [0.074, 0.140] |
| device B (biased high), constant | 6.7 ± 0.7 × 10⁻³ | 0.054 [0.030, 0.096] |
| device A + B, constant / linear in n | 6.8 ± 0.5 × 10⁻³ / 5.1 ± 1.7 × 10⁻³ at n = 152 | 0.051 [0.032, 0.080] / 0.105 [0.025, 0.44] |
| twin prediction (§5.5, `fake:fez`, 151 qubits) | 7.8 ± 0.3 × 10⁻³ | 0.034 [0.025, 0.045] |
| `ibm_fez` calibration model of the chip-scale circuit itself | – | 0.104 (reported e) / 0.048 (process e) |
| experiment 36's chain ε | 4.0 × 10⁻³ | 0.173 |

**Reading the extrapolation.**

- **Experiment 36's value is excluded.** Every A-based row excludes 0.173; the highest upper end is 0.140.
- **It agrees with the predictions.** The headline 0.046 agrees with the twin's 0.034 [0.025, 0.045], whose interval overlaps it, and with the live calibration model of the chip circuit in process infidelity, 0.048. The reported-error model (0.104) is 2× too optimistic.
- **The decay shape dominates the uncertainty.** Choosing which depths set the slope moves F from 0.014 to 0.10, which is wider than the statistical interval. The measured statement is F ≈ 0.05 within a factor of ≈ 3.
- **The chip circuit itself was not run.** Its direct measurement is the `--full` job (59 circuits, ≈ 83 QPU s).

**What is exact, what is a bound, what is not claimed.**

- **Exact.** A's success probabilities at every n. C's distributions, marginals and their device estimates. B per patch. The X36 2²⁰ distribution. The re-analysis from the stored counts.
- **Upper bounds.** B's ratios, which sit above the calibration model while A sits below it. C's F_xeb, which counts errors inside the support as successes.
- **Model-dependent.** f and ε: a single-exponential fit with χ²_red = 11–25, plus the pairwise slopes. The 99-qubit limit, which is a depth pair. The chip extrapolation, which assumes constant ε and local errors, while the coupled-region spectator loss says errors are not fully local.
- **No advantage claim.** Every circuit here is tensor-network contractible at milliseconds per amplitude (§5.7). At the measured chip-scale fidelity (≈ 0.05 at d = 8) a bond-limited MPS or a patch sampler would match the device. The job measures the device's error per cycle; it does not compete.

![decay](results/decay.png)
![per-CZ error vs n](results/eps_vs_n.png)
![A error map on ibm_fez](results/qubit_map.png)
![C marginals](results/c_marginals.png)

`run.py --hardware` regenerates these four figures with the device points. `run.py --reheadline` and the default `run.py` keep them while `results/hardware_analysis.json` exists.

**Commands** (in `experiments/46-verifiable-large-rcs`):

```bash
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait   # what was run (key needed)
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --job db3l1qslf4us73c1h0sg   # fetch + analyse (key needed)
uv run python run.py --hardware results/hardware/exp46-verifiable-rcs_ibm_fez_db3l1qslf4us73c1h0sg.json   # offline, 15 s
# optional second job: --full (59 circuits ≈ 83 QPU s; the 152-qubit chip-scale circuits measured directly)
```

## 6. Discussion & limitations

**What each structure certifies, and what it does not.**

- **A (mirror circuits)** is exactly checkable at any n: the target string costs O(n d) to compute. It certifies the success probability of the 2d-cycle circuit Ũ P U, not the fidelity of the forward circuit U whose samples RCS is about.
  - Under stochastic Pauli noise the two are tied by the per-cycle error, which is what we fit.
  - Coherent errors can partly echo out between U and Ũ. The random Pauli frame breaks the literal inverse but does not twirl every coherent error, so a device with large coherent CZ errors would look better in A than in a forward circuit. B and X36 are the forward-circuit cross-checks for that.
  - On `ibm_fez` the A decay is curved (χ²_red 11–25): the d = 4 → 8 slope is twice the d = 8 → 16 one, which the twin does not reproduce. With one circuit per depth this stays open; it is the largest systematic of the device headline (§5.9).
- **C** is exactly checkable at any n, and its global and local numbers are both meaningful.
  - The T gates add no noise on Heron (virtual rz). C k > 0 tests that the verifier, not the device, handles non-Clifford output. It is not a harder noise channel. On `ibm_fez`, λ_T equals the k = 0 polarisation of the same qubits within 0.021 (§5.9).
  - The normalised XEB of a sparse distribution counts any output inside the support as a success. Errors that move the state within the support are invisible, so F_C is an upper bound on the fidelity under local noise. λ_det is the robust number.
- **B** certifies the fidelity of each 20-qubit patch, not of the whole circuit.
  - The patch circuit omits the cut CZs (1.2 / 3.6 per cycle at n44 / n88), so its product is the fidelity of a different, factorised circuit. Inferring the full circuit's fidelity needs the per-CZ normalisation and an assumption that errors are local.
  - On heavy-hex 20-qubit patches at d ≤ 16 the XEB ratio is biased high by 1.15–2.0× under the twin, more at larger depth. That is a property of non-anti-concentrated circuits (Gao et al.; experiment 36 §5.6), so B as run here is an upper bound.
  - On `ibm_fez` every patch ratio exceeds its calibration model (1.04–1.32×) while every mirror falls below its own (0.28–0.81×) (§5.9).
  - No one checks the full circuit's output: a number nobody can check certifies nothing (`docs/04` §2, artefact 12). The full-circuit fidelity is therefore stated as an extrapolation from A, with its assumptions.
- **The extrapolation** assumes ε per CZ is the same in a 151-qubit circuit as in 20–88-qubit regions.
  - Two things can break that. The small regions are chosen to avoid outliers, which biases them optimistic; the chip-scale calibration model quantifies this. Crosstalk can grow with the number of simultaneously active couplers; the same-patch test and `--full`'s direct chip-scale A and B measure it.
  - The CI is statistical only. On `ibm_fez` the choice of depth pair moves F(chip, 8) from 0.014 to 0.10, which is wider than the interval.
  - Decoupled patches showed no crosstalk (factor 1.03 [0.96, 1.11]). But qubits at the boundary of a coupled region lost 1.7–4× more than the Pauli twin predicts once the region grew, so errors are not fully local (§5.9).
- **The rehearsal is a Pauli digital twin of the `fake:fez` calibration.** It has no T1/T2 idling, crosstalk, leakage or readout asymmetry, and it uses one calibration snapshot from 2025-02-26. Experiment 36 found the real device's error per CZ 1.8× its calibrated median.
  - On `ibm_fez` the device's ε was 1.1–1.2× the live calibration's process-infidelity model and 1.5–1.6× its reported-error model. The twin matched the device only because the stale `fake:fez` calibration is 1.5× worse than that day's (§5.9).
  - Several Haar circuits at n ≥ 44 are beyond exact MPS / statevector rehearsal in minutes. The Clifford twin, exact in Stim at any n, stands in for them. The 2-design argument makes it the right average prediction, but it is not the same circuit.
- **Statistics.** One circuit seed per depth by default (seed 1 at d = 8 with `--full`). B has two depths, so its fit is a two-point slope. A at n88 d = 16 is at the noise floor (P ≈ 3 × 10⁻⁴), and the fit drops points within 2 SE of zero. On `ibm_fez` the 99-qubit mirrors had signal at d = 4 only (40 / 4 000), so there ε is a depth-pair lower limit.
- **No advantage claim.** §5.7 shows that every circuit here can be classically contracted at laptop cost per amplitude. The only quantity of interest is the per-cycle fidelity versus n and whether it stays at experiment 36's chain value.
  - On 2026-10-08 it did not.
  - Neither did experiment 36's own circuit on that day's layout. The X36 anchor accounts for most of the gap (§5.9).

## 7. Reproduce

```bash
cd experiments/46-verifiable-large-rcs
uv sync
uv run pytest -q                          # 25 tests, 13–32 s (loaded laptop): mirror target = statevector (n = 10, d ≤ 6), frame
                                          # propagation = Stim, patch circuit factorises + same gates in every region,
                                          # Clifford+T distribution = statevector (k ≤ 8), T bookkeeping, partition and
                                          # colouring, XEB / polarisation / C estimators on synthetic samples, Stim vs Aer
                                          # stabilizer twins, hardware script dry run + fake submit, pipeline smoke run,
                                          # the offline device analysis against the stored ibm_fez record
uv run python run.py --quick              # n ∈ {20, 44}, 100 shots, ≈ 70 s
uv run python run.py                      # default job: results/results.json, *.png, *.csv, run.log (≈ 10 min)
uv run python run.py --full               # --full job incl. the 151-qubit chip: results/results_full.json (≈ 17 min)
uv run python run.py --reheadline results/results_full.json   # re-derive headlines / CSV / figures, no simulation
uv run python run.py --hardware results/hardware/exp46-verifiable-rcs_ibm_fez_db3l1qslf4us73c1h0sg.json
                                          # device run, offline (≈ 15 s): re-analyse the stored counts, derived tables
                                          # -> results/hardware_analysis.json, figures with the device points
uv run python scripts/hardware_run_ibm.py --backend fake:fez                       # dry run (no key)
uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit --shots 400  # local Pauli-twin rehearsal through qcore.hwjob
```

**Outputs.**

- `results/results.json`: config incl. the chip partition; metrics `job`, `chip`, `referees`, `predictions` (calibration per circuit / per size / per region, experiment 36, Clifford twin), `rehearsal`, `b_bias_probe`, `classical`, `timing_s`.
- `results/circuits.csv`, `results/headline.csv`.
- `results/decay.png`, `eps_vs_n.png`, `qubit_map.png`, `c_marginals.png`.
- `results/run.log`.
- `results/hardware/`: dry runs (default and `full/`), the fake rehearsal record and its log, the `ibm_fez` pending and final records of job `db3l1qslf4us73c1h0sg`.
- `results/hardware_analysis.json`: the device run's derived tables (`verifiable_rcs.hardware`). It holds the A table and fits, the depth-pair slopes, the B and C tables with the λ_T same-qubit control, the spectator tests, the X36 anchor, the extrapolation variants, the calibration of the qubits used, the comparisons (z values) and the re-analysis check.

## References

- Arute, F. et al. Quantum supremacy using a programmable superconducting processor. *Nature* 574, 505–510 (2019). arXiv:1910.11333.
- Boixo, S. et al. Characterizing quantum supremacy in near-term devices. *Nat. Phys.* 14, 595–600 (2018). arXiv:1608.00263.
- Morvan, A. et al. Phase transitions in random circuit sampling. *Nature* 634, 328–333 (2024). arXiv:2304.11119.
- Gao, X. et al. Limitations of linear cross-entropy as a measure for quantum advantage. *PRX Quantum* 5, 010334 (2024). arXiv:2112.01657.
- Zhou, Y., Stoudenmire, E. M. & Waintal, X. What limits the simulation of quantum computers? *Phys. Rev. X* 10, 041038 (2020). arXiv:2002.07730.
- Proctor, T., Rudinger, K., Young, K., Nielsen, E. & Blume-Kohout, R. Measuring the capabilities of quantum computers. *Nat. Phys.* 18, 75–79 (2022). arXiv:2008.11294.
- Proctor, T. et al. Scalable randomized benchmarking of quantum computers using mirror circuits. *Phys. Rev. Lett.* 129, 150502 (2022). arXiv:2112.09853.
- Aaronson, S. & Gottesman, D. Improved simulation of stabilizer circuits. *Phys. Rev. A* 70, 052328 (2004). arXiv:quant-ph/0406196.
- Gidney, C. Stim: a fast stabilizer circuit simulator. *Quantum* 5, 497 (2021). arXiv:2103.02202.
- Bravyi, S. & Gosset, D. Improved classical simulation of quantum circuits dominated by Clifford gates. *Phys. Rev. Lett.* 116, 250501 (2016). arXiv:1601.07601.
- Bravyi, S. et al. Simulation of quantum circuits by low-rank stabilizer decompositions. *Quantum* 3, 181 (2019). arXiv:1808.00128.
- McKay, D. C. et al. Benchmarking quantum processor performance at scale. arXiv:2311.05933 (2023).
- Kim, Y. et al. Evidence for the utility of quantum computing before fault tolerance. *Nature* 618, 500–505 (2023).
- Tindall, J., Fishman, M., Stoudenmire, E. M. & Sels, D. Efficient tensor network simulation of IBM's Eagle kicked Ising experiment. *PRX Quantum* 5, 010308 (2024). arXiv:2306.14887.
- Experiment 36 of this repository (`experiments/36-random-circuit-sampling-xeb`): circuit generator (copied verbatim), XEB estimator and fit, ibm_fez job `db1a71jid5ic73eqs8og`.
