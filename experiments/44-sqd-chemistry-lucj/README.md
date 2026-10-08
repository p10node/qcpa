# Sample-based quantum diagonalisation of N₂ at 20 and 32 qubits: LUCJ circuits on a SWAP-free heavy-hex layout, and the controls a device run has to beat

**Abstract.** We build the 32-qubit sample-based quantum diagonalisation (SQD) job of IBM's tutorial system, N₂/6-31G with a (10e, 16o) active space at 1.0977 Å and 1.5 Å, plus a 20-qubit (10e, 10o) point. The circuits are LUCJ circuits from CCSD amplitudes, laid out SWAP-free on a heavy-hex device (700 CZ on 35 qubits), with the α–β terms passing through bridge ancillas via an exact parity construction. Before any device run we compute what SQD returns from six sample sets of equal size, at equal classical cost and against exact FCI. The noiseless circuit's state is 99.5 % Hartree–Fock (the exact ground state is 89.5 %), so perfect device samples leave SQD 115 mHa above FCI. A calibration-derived noisy device gives 18.9 mHa, Aer noise trajectories 15.1 mHa and uniformly random bitstrings 16.9 mHa at 1.6 × 10⁵ determinants (single runs; in the half-subset bootstrap the device model and uniform noise overlap, the Aer arm lies below both). At that dimension pyscf's classical selected CI reaches 2.75 mHa in 1.5 s and a sample-free orbital-energy truncation 14.8 mHa; CCSD(T) is 1.8 mHa off; exact FCI takes 39 s. On `ibm_fez` (job `db3ll2svf2bc73ctdesg`, 62 QPU s) the device kept 14× (32 q) and 3.7× (20 q) the uniform right-sector fraction. SQD on its samples beat uniform random bitstrings at equal shots, K and subspace dimension in all three systems, by 7–14 mHa at 32 q with 95 % intervals that exclude zero; the laptop had predicted a tie. The fair controls place the gain not in particle-number filtering but in an HF-centred bit-flip profile that follows the CCSD occupations. A classical sampler built from that profile with 2–3 numbers fitted to the device reproduces the device's SQD energy at the headline K; only at small subspaces (K ≈ 110, 32 q) does the device stay ahead of these surrogates, by 6–42 mHa (clearly so only at 1.5 Å). At equal dimension the CISD sampler, the exact-state sampler and selected CI are 1.3–5× more accurate than the device, so there is no chemistry advantage.

## 1. Background & gap

Sample-based quantum diagonalisation (SQD) is the quantum-chemistry workflow IBM now runs at scale. Quantum-selected CI (Kanno et al., arXiv:2302.11320) showed the basic idea: use the device only to sample computational-basis configurations, then diagonalise the Hamiltonian classically in the subspace those samples span. Robledo-Moreno et al. (Science Advances 11, eadu9991 (2025); arXiv:2405.05068) turned it into SQD and ran it at sizes no exact solver reaches: N₂/cc-pVDZ on 58 qubits and the [2Fe-2S] and [4Fe-4S] clusters on 45 and 77 qubits. They sampled a local unitary cluster Jastrow (LUCJ) circuit whose parameters come from CCSD amplitudes (Motta et al., Chem. Sci. 14, 11213 (2023); arXiv:2302.04593) on IBM processors, and diagonalised on the Fugaku supercomputer. Two ingredients make the noisy samples usable. *Configuration recovery* repairs samples with the wrong electron count by flipping bits, guided by the average orbital occupations from the previous diagonalisation. The subspace is the *product* of the sampled α strings and β strings, so K distinct single-spin strings give a K² determinant space. The open tooling is `ffsim` (LUCJ circuits, fermionic simulation in a fixed particle-number sector) and `qiskit-addon-sqd` (recovery and diagonalisation).

Critiques have followed. Reinholdt et al. (arXiv:2501.07231, "Critical limitations in quantum-selected configuration interaction methods") argue that selecting determinants by sampling a wavefunction is inefficient compared with classical selected CI, even when the samples come from the exact ground state. Hardware SQD papers report an energy and a subspace dimension. They rarely report what the *same* post-processing produces from samples that carry no quantum information, or what a classical selected-CI method reaches in a subspace of the same dimension.

**Gap.** This experiment builds the 32-qubit hardware job IBM's own SQD tutorial uses, N₂/6-31G with a frozen core and a (10e, 16o) active space, plus a 20-qubit (10e, 10o) point that can be checked exactly. Every number the device will be judged against is computed before the run, at a size where the exact answer is known. Those numbers are: the exact FCI of both active spaces, CCSD(T), and pyscf's selected CI. They also include SQD fed with each of the following sample sets:

- exact LUCJ samples;
- a calibration-derived device model;
- Aer noise trajectories of the exact transpiled circuit;
- a classical CISD sampler;
- uniformly random bitstrings;
- exact ground-state samples.

All arms run at the same shot count and the same classical settings. The hardware run on `ibm_fez` is in §5.8.

The baseline family is experiment 06 (VQE on H₂ and LiH at ≤ 6 qubits). Its §6 ends by arguing that SQD removes VQE's optimisation loop. This experiment checks what SQD's sampling step actually contributes.

## 2. Problem formulation

**Hamiltonian.** N₂ at the experimental equilibrium bond length r_e = 1.0977 Å (Huber & Herzberg 1979; NIST CCCBDB) and stretched to 1.5 Å, basis 6-31G (18 orbitals), canonical RHF orbitals (pyscf, D∞h → D2h symmetry), N 1s orbitals frozen. With E_core folding in the nuclear repulsion and the frozen-core mean field, the active-space Hamiltonian is

  H = E_core + Σ_pq h_pq Σ_σ a†_pσ a_qσ + ½ Σ_pqrs (pq|rs) Σ_στ a†_pσ a†_rτ a_sτ a_qσ.

Two active spaces are built from the same orbitals:

| key | active space | qubits | determinants (S_z = 0) | what it is |
|---|---|---|---|---|
| `16o_eq`, `16o_str` | (10e, 16o): every non-core orbital | 32 | 4 368² = 1.9 × 10⁷ | IBM's SQD-tutorial system; frozen-core CCSD on the full basis *is* active-space CCSD here |
| `10o_eq`, `10o_str` | (10e, 10o): MOs 2–10 + MO 13 | 20 | 252² = 63 504 | the ten lowest non-core MOs would split the degenerate 2π_u pair (MOs 11/12), so the next σ_g orbital replaces them |

The integrals are those of pyscf's CASCI (`get_h1eff`/`get_h2eff`). ⟨HF|H|HF⟩ equals the RHF energy to 10⁻⁹ Ha, and the 10o FCI equals pyscf's own CASCI energy (both tested).

**Qubits.** Jordan–Wigner. Qubit p is α spin-orbital p and qubit N + p is β spin-orbital p (ffsim's order). A sample is a 2N-bit row in that order. qiskit-addon-sqd's little-endian string is the row reversed (tested).

**SQD.** Take the sampled bitstrings. In iteration 1, keep those with (n_α, n_β) = (5, 5). Later iterations recover the others by occupation-guided bit flips. Subsample a batch, collect its distinct α and β strings (merged, since `symmetrize_spin`), keep at most K of them ordered by frequency, and diagonalise H in the product space S × S of dimension ≤ K². Strings with large CI weight carry over to the next iteration. The reported energy is E = ⟨ψ|H|ψ⟩ of the subspace ground state ψ, computed from its RDMs. ψ is a normalised wavefunction, so **E ≥ E_FCI always**: SQD is a variational upper bound. How good it is depends only on which strings get into S.

## 3. Method

**Circuit.** |HF⟩ → LUCJ. `ffsim.UCJOpSpinBalanced.from_t_amplitudes(t2, t1=t1, n_reps=1)` double-factorises the CCSD t2 amplitudes, keeps n_reps terms, and zeroes the Jastrow (number–number) entries outside the hardware pattern. t1 gives a final orbital rotation. The pattern is the heavy-hex "zig-zag" LUCJ: α–α and β–β terms only on neighbouring orbitals (p, p+1), so each spin is a line, and α–β terms only on (p, p) for p = 0, 4, 8, 12, the orbitals that sit next to a bridge qubit when the two spin lines run along two neighbouring heavy-hex rows. ffsim's `PRE_INIT` merges the HF preparation with the first orbital rotation into one Slater-determinant preparation. What remains is Givens rotations (`xx_plus_yy`, neighbouring orbitals of one spin), controlled phases on interaction pairs, and single-qubit phases. `--full` uses 2 repetitions.

**SWAP-free layout.** A heavy-hex lattice has no 4-cycles. So when both spin lines continue past orbital p, α_p and β_p are never adjacent, and the α–β term has to go through the bridge qubit c between them. ffsim's `generate_lucj_pass_manager` places that ancilla and lets Qiskit route through it with SWAPs. Here each α–β controlled phase is instead compiled exactly and without SWAPs:

  CPhase(λ)(a, b) = e^{iλ/4} RZ(λ/2)_a RZ(λ/2)_b · [CX(a,c) CX(b,c) RZ(−λ/2)_c CX(b,c) CX(a,c)]

The ancilla holds a ⊕ b, so it carries Z_aZ_b and ends in |0⟩. It costs 4 CZ instead of 2 for an adjacent CPhase, and the ancilla is measured as an error flag.

The ladder pattern is: two paths of N qubits, plus one ancilla adjacent to both α_p and β_p for every α–β pair. It is embedded by a depth-first search on the backend coupling graph built at build time from `backend.target` (`layout.enumerate_embeddings`). rustworkx VF2 hits its call limit on this long-path pattern and wrongly reports the four-pair ladder as impossible. Qubits with readout error ≥ 0.10 and couplers with CZ error ≥ 0.05 are dropped first. Among all embeddings found, the one kept minimises Σ_edges n_CZ(e)·(−ln(1 − e_CZ)) + Σ_measured (−ln(1 − e_ro)).

If the four-pair pattern does not embed, α–β pairs are dropped from the end, as ffsim does. On `fake_fez`, every pair of rows that could hold a straight four-pair ladder contains a coupler marked broken (error 1), and the exhaustive search finds no other four-pair ladder. So the 32-qubit circuits use (0,0), (4,4), (8,8). The live device decides at build time, and the pairs are part of the circuit label. The circuit is handed to `qcore.hwjob` full-width on explicit physical qubits. The harness pins that layout at optimisation level 3, routes with `routing_method="none"`, and refuses to submit if any gate is not on a coupler.

**Sample sets ("arms").** All arms have the same size: 75 000 samples, the hardware shot count.

| arm | how the samples are produced | what it tests |
|---|---|---|
| `lucj_ideal` | exact sampling of the LUCJ state in the (5, 5) sector (ffsim; 1.9 × 10⁷ amplitudes at 32 q) | what a noiseless device would return |
| `device_model` | `lucj_ideal`, then each shot is replaced by a uniform random string with probability 1 − F, then per-qubit readout flips. F = Π(1 − e_gate) over the ISA circuit's CZ/sx/x on its physical qubits, from the fake backend's calibration | an optimistic digital error model (no idle, T₁, crosstalk or leakage) |
| `fake_fez_aer` | Aer noise trajectories of the ISA circuit with the fake backend's full noise model (depolarising + thermal relaxation on every gate). Each trajectory is one Aer run whose final state is sampled many times; readout error is applied per sample. 20 q: statevector, 24 trajectories. 32 q (`16o_eq` only): matrix-product-state with χ ≤ 64, 4 trajectories | circuit-level noise of the exact transpiled circuit |
| `cisd` | determinants drawn from \|c_I\|² of the CISD wavefunction | a classical sampler: the cheapest classical guess of where the weight is |
| `uniform` | uniformly random 2N-bit strings | a fully depolarised device: no information at all |
| `fci_oracle` | determinants drawn from \|c_I\|² of the exact ground state | the best any sampler could do (Reinholdt et al.'s ideal case) |
| `*_r2` | the same with the 2-repetition LUCJ (the `--full` circuit) | whether depth buys support |

**SQD settings (equal classical cost).** Every arm goes through the same `qiskit_addon_sqd.fermion.diagonalize_fermionic_hamiltonian` call:

- spin-symmetrised, 1 batch per iteration, at most 5 recovery iterations, carry-over threshold 10⁻⁴;
- samples per batch: 1 000 at 20 q, 2 000 at 32 q;
- the same cap K on single-spin strings.

K ∈ {30, 60, 120} at 20 q (the full space is 252) and {100, 200, 400} at 32 q (the full space is 4 368). The headline K (60 and 400) gets a half-subset bootstrap: 4 subsets of 37 500 samples drawn without replacement, each with its own SQD seed. Resampling *with* replacement would drop about 37 % of the singleton bitstrings, which is where a concentrated sampler's rare strings live. The interval is therefore for an experiment with half the shots.

**Classical comparators at the same dimension.**

- *Aufbau subspace*: the K single-spin strings with the lowest sum of occupied orbital energies, diagonalised in K × K. No sampling at all.
- *pyscf selected CI* (`fci.SCI`): iterative selection by |H_ij c_j| above a cutoff, in the same α × β product-space format, at three cutoffs.
- CCSD and CCSD(T) in the same active space (frozen-orbital pyscf CC).
- CISD.
- The LUCJ state's own energy ⟨LUCJ|H|LUCJ⟩.

**Metrics.** E − E_FCI in mHa for every arm and comparator (chemical accuracy = 1.6 mHa), the subspace dimension actually used, the fraction of samples in the (5, 5) sector, and the ancilla flag rate.

## 4. Experimental setup

| item | value |
|---|---|
| systems | N₂ / 6-31G, R = 1.0977 Å and 1.5 Å, frozen 1s; (10e,16o) = 32 qubits and (10e,10o) = 20 qubits |
| referees | RHF, CCSD, CCSD(T), CISD (pyscf 2.14, frozen-orbital CC/CI in the active space); exact FCI of every active space: 20 q `fci.direct_spin1` in 0.1–0.3 s, 32 q `direct_spin1_symm` (A1g sector, 2.39 × 10⁶ of 1.9 × 10⁷ determinants non-zero) in 39 s (1.0977 Å) and 54 s (1.5 Å) with 4 OpenMP threads on the shared laptop (`scripts/fci_reference.py`, cached in `results/fci_reference.json`); pyscf selected CI at three cutoffs |
| circuit | LUCJ from CCSD t1/t2, 1 repetition (2 for `--full`), zig-zag pattern, α–β pairs (0,0),(4,4),(8,8) (the largest embeddable prefix on fake_fez); ISA via `qcore.hwjob.transpile_items` (opt level 3, trivial layout, `routing_method="none"`) |
| device stand-in | `fake:fez` (Heron r2, 156 q; calibration snapshot of 2025-02-26 inside qiskit-ibm-runtime 0.50) for layout, ISA, F_gates, readout errors and the Aer noise model |
| samples per arm | 75 000 (the default hardware shot count) |
| Aer trajectories | 20 q: 24 statevector trajectories × 3 125 samples; 32 q (`16o_eq` only): 4 MPS trajectories (χ ≤ 64) × 18 750 samples, ≈ 4 min per trajectory on the shared laptop |
| SQD | qiskit-addon-sqd 0.13.1, settings in §3; K ∈ {30, 60, 120} (20 q) / {100, 200, 400} (32 q); half-subset bootstrap with 4 replicates at K = 60 / 400 (with 4 replicates the "95 % interval" is in effect the min–max); shot sweep 100 / 1 000 / 10 000 / 30 000 samples × 3 subsets at the headline K |
| seeds | `--seed 0`; every sample set, SQD call, subset and trajectory derives its seed from it |
| hardware | Apple-silicon laptop (10 cores, 16 GB) shared with five other agents (load average 10–170 during the runs), Python 3.13, ffsim 0.0.84, qiskit 2.5.2, qiskit-aer 0.17.2 |
| wall clock | `run.py` full: 3 244 s (54 min) under load. Per system: 16o_eq 1 833 s, of which 1 074 s are the 4 MPS trajectories; 16o_str 771 s; 10o_eq 332 s; 10o_str 307 s. `--quick`: ≈ 40 s. `scripts/fci_reference.py`: 93 s. `scripts/trajectory_spread.py`: 50 s (20 q, 6 traj.) + 1 144 s (32 q, 6 traj.). `scripts/lucj_locality_check.py`: 13 s. Harness dry run: 4 s. 64-shot harness rehearsal: 688 s. `scripts/hardware_analysis.py` (§5.8): 1 112 SQD calls, 4.3 CPU-hours, ≈ 1 h wall with 5 workers (load average 15–70) |
| tests | 16 tests, ≈ 25 s (`uv run pytest -q`) |

## 5. Results

All numbers come from `results/results.json` (`run.py`, seed 0, 75 000 samples per arm) unless another file is named. Energies are E − E_FCI in mHa, where E_FCI is the exact energy of the same active space. SQD and every CI number are variational, so they are ≥ 0.

### 5.1 Referees

| system | qubits | E_FCI (Ha) | HF | CCSD | CCSD(T) | CISD | ⟨H⟩ of LUCJ, 1 rep / 2 reps | pyscf selected CI: dimension → error (time) | \|c_HF\|² LUCJ / FCI |
|---|---|---|---|---|---|---|---|---|---|
| 16o_eq | 32 | −109.102926 | 235.16 | 9.38 | **1.83** | 24.89 | 215.4 / 197.0 | 5 476 → 27.28; 21 609 → 10.72; 156 816 → **2.75** (1.5 s) | 0.995 / 0.895 |
| 16o_str | 32 | −108.979685 | 355.57 | 27.98 | **5.19** | 68.21 | 324.5 / 287.0 | 5 041 → 43.77; 37 636 → 14.73; 284 089 → **3.81** (3.4 s) | 0.983 / 0.753 |
| 10o_eq | 20 | −108.977527 | 109.76 | 2.54 | **1.04** | 7.00 | 92.5 / 78.5 | 81 → 22.85; 841 → 6.74; 2 401 → **2.12** | 0.997 / 0.930 |
| 10o_str | 20 | −108.890213 | 266.10 | 12.81 | **9.54** | 44.92 | 221.2 / 184.3 | 256 → 30.58; 1 024 → 14.46; 5 476 → **3.35** | 0.992 / 0.792 |

The exact FCI of the 32-qubit space took 39 s (1.0977 Å) and 54 s (1.5 Å) on the shared laptop (`results/fci_reference.json`). The 20-qubit space misses 125 mHa of the 32-qubit correlation energy at equilibrium (−108.9775 vs −109.1029 Ha), so it is an exactly checkable toy, not a better model.

**The device circuit's noiseless state is almost the HF determinant.** Its weight on HF is |c_HF|² = 0.995 at 32 q and equilibrium, against 0.895 in the exact ground state, and its energy is only 20 mHa below HF. `scripts/lucj_locality_check.py` (→ `results/lucj_locality.json`, 20 q) traces this to the hardware locality restriction, not to the CCSD amplitudes:

| ansatz from the same CCSD t1/t2 (10o_eq) | 1 rep | 2 reps | all 50 terms |
|---|---|---|---|
| UCJ, all Jastrow pairs | 43.1 (\|c_HF\|² 0.982) | 32.3 (0.932) | **3.5** (0.934) |
| LUCJ zig-zag, α–β on p = 0, 4, 8 (the device circuit) | 92.5 (0.997) | 78.5 (0.992) | 77.6 (0.994) |
| zig-zag, ffsim compressed factorisation (`optimize=True`) | 655 (0.281) | 719 (0.022) | — |

At 1.5 Å the same three rows read 90.7 / 85.2 / 26.0, then 221.2 / 184.3 / 211.0, then 625 / 2 109. Zeroing the Jastrow entries outside the heavy-hex pattern removes most of the correlation, and adding repetitions does not bring it back. The compressed factorisation fits t2 better as a tensor but gives a far worse unitary.

### 5.2 Circuits (fake_fez, opt level 3, harness transpilation)

| label | data + ancilla qubits | ISA CZ | 2q depth | F_gates (calibration) | readout fidelity product | ffsim routed pass manager CZ / depth |
|---|---|---|---|---|---|---|
| N2_16o_eq_r1_ab0-4-8 / _str_ | 32 + 3 | 700 | 64 | 0.035 | 0.63 | 708 / 64 |
| N2_10o_eq_r1_ab0-4-8 | 20 + 3 | 260 | 40 | 0.279 | 0.78 | 268 / 44 |
| N2_10o_str_r1_ab0-4-8 | 20 + 3 | 278 | 45 | 0.259 | 0.78 | 290 / 49 |
| N2_16o_eq_r2 / _str_r2 (`--full`) | 32 + 3 | 1 220 | 104 | 0.0040 | 0.58 | 1 236 / 108 |
| N2_10o_eq_r2 / _str_r2 (`--full`) | 20 + 3 | 472 / 506 | 68 / 73 | 0.100 / 0.087 | 0.78 | 488 / 530 |

None of the circuits needs a SWAP. The parity construction for the α–β terms is 8–24 CZ cheaper than ffsim's routed layout of the same operator. F_gates is an optimistic upper bound because it has no idle, T₁ or crosstalk term. With readout included, the 32-qubit circuit is expected to come out error-free in about 2 % of shots (0.035 × 0.63).

### 5.3 What the samples look like

| arm | 16o_eq | 16o_str | 10o_eq | 10o_str |
|---|---|---|---|---|
| `lucj_ideal`: distinct determinants in 75 000 shots | 52 | 63 | 31 | 48 |
| `device_model`: (5, 5) fraction | 0.0264 | 0.0269 | 0.262 | 0.246 |
| `device_model_r2` | 0.0068 | 0.0068 | 0.132 | 0.125 |
| `fake_fez_aer` (pooled over trajectories) | 0.157 (4 traj.) | — | 0.271 (24 traj.) | 0.380 (24 traj.) |
| `fake_fez_aer`, 6 independent trajectories (`results/trajectory_spread.json`) | 0.062 ± 0.023 | — | 0.25 ± 0.12 | — |
| harness rehearsal, per-shot noise, 64 shots (§5.7) | — | — | 0.36 ± 0.06 | — |
| **`ibm_fez` device**, 75 000 shots (§5.8; 32 q with four α–β pairs) | **0.0631 ± 0.0009** | **0.0650 ± 0.0009** | **0.2247 ± 0.0015** | — |
| `uniform` | 0.0044 | 0.0046 | 0.059 | 0.060 |

Samples within one Aer trajectory share their gate errors. The trajectory-level spread is therefore the honest uncertainty. At 20 q the 6 trajectories gave (5, 5) fractions from 0.03 to 0.79, depending on whether that error realisation was error-free. The 4-trajectory pooled 0.157 and the 6-trajectory 0.062 ± 0.023 at 32 q bracket the device prediction at 0.03–0.16, against 0.0044 for uniform noise. The ancilla flag is per trajectory either about 1.3 % (readout only) or 50–100 % (an error hit an ancilla). The per-shot rehearsal measured 9.4 ± 3.6 % at 20 q.

### 5.4 SQD energies at equal classical cost

The cells below give SQD error in mHa (subspace dimension) on all 75 000 samples, and the mean [min–max] of SQD on 4 half-subsets of 37 500 samples. K = 400 at 32 q, K = 60 at 20 q.

| arm | 16o_eq | 16o_str | 10o_eq | 10o_str |
|---|---|---|---|---|
| `lucj_ideal` (noiseless device) | 115.0 (1 024); 132.9 [124.9, 146.1] | 167.0 (1 156); 176.8 [169.9, 180.7] | 31.2 (144); 31.3 [31.2, 31.3] | 72.4 (400); 76.8 [72.7, 83.5] |
| `lucj_ideal_r2` | 103.3 (1 681); 116.8 [105.1, 138.8] | 121.6 (1 849); 139.2 [127.6, 160.7] | 29.5 (169); 31.0 [29.6, 32.1] | 66.6 (1 089); 73.1 [69.2, 79.9] |
| `device_model` | 18.9 (160 000); 21.4 [20.3, 22.9] | 35.8 (160 000); 33.5 [30.2, 37.6] | 11.5 (3 600); 12.9 [12.1, 14.1] | 45.6 (3 600); 62.8 [38.5, 107.9] |
| `device_model_r2` | 15.2 (160 000); 24.0 [19.2, 28.6] | 34.5 (160 000); 34.3 [28.1, 39.1] | 5.9 (3 600); 7.2 [5.6, 8.0] | 36.9 (3 600); 37.4 [27.7, 47.6] |
| `fake_fez_aer` | 15.1 (160 000); 15.2 [14.3, 15.9] | — | 11.5 (3 600); 7.9 [5.2, 9.2] | 33.5 (3 600); 47.9 [32.2, 60.9] |
| **`uniform`** (no information) | **16.9** (160 000); **21.8 [18.9, 25.0]** | **27.5** (160 000); **34.6 [30.9, 40.1]** | **12.0** (3 600); **14.0 [12.8, 16.4]** | **75.0** (3 600); **53.9 [34.8, 70.7]** |
| `cisd` (classical sampler) | 12.7 (13 924); 14.1 [13.7, 14.7] | 32.2 (11 236); 34.0 [32.6, 35.5] | 3.3 (1 521); 3.4 [3.3, 3.7] | 12.5 (1 681); 14.3 [12.6, 16.8] |
| `fci_oracle` (perfect sampler) | 5.7 (68 121); 7.6 [7.1, 8.1] | 6.5 (153 664); 8.9 [8.4, 9.4] | 1.2 (3 600); 1.2 [1.1, 1.4] | 4.6 (3 600); 4.9 [4.6, 5.3] |
| **`ibm_fez` device** (record's own analysis, §5.8) | **15.0** (160 000); **14.1 [13.1, 15.1]** | **18.1** (160 000); **20.1 [19.3, 21.2]** | **3.9** (3 600); **5.0 [4.0, 5.8]** | — |
| aufbau subspace, no samples (K² dims) | 14.8 (160 000) | 13.5 (160 000) | 6.7 (3 600) | 11.0 (3 600) |
| pyscf selected CI, nearest dimension | 2.75 (156 816) | 3.81 (284 089) | 2.12 (2 401) | 3.35 (5 476) |
| CCSD(T) | 1.83 | 5.19 | 1.04 | 9.54 |

The K grid is in `results/energies.csv` and in the figure. At K = 120 (14 400 determinants, 23 % of the 20-qubit FCI space) the 10o_eq errors are: `fake_fez_aer` 1.3, aufbau 1.2, `uniform` 3.1, `device_model` 10.4. Every sampler gets close to FCI once the subspace is a sizeable fraction of the whole space.

![SQD error vs subspace dimension](results/sqd_error_vs_dim.png)

Reading the table:

1. **Noiseless device samples are the worst input.** The concentrated LUCJ distribution yields 52–63 distinct determinants at 32 q, so the subspace stays below 2 000 dimensions and SQD ends 103–177 mHa above FCI, worse than CISD.
2. **The device model and the uniform-noise arm agree within their spreads at 32 q.** At equilibrium the half-subset ranges are 20.3–22.9 (device model), 14.3–15.9 (Aer, 4 trajectories) and 18.9–25.0 (uniform). At 1.5 Å they are 30.2–37.6 and 30.9–40.1. The Aer range lies below the uniform one. It rests on 4 trajectories (§5.3), and the device later sided with it (§5.8: 14.2 [13.2, 15.3] vs uniform 23.1 [16.2, 29.9] mHa). Configuration recovery plus carry-over turn noise into a usable subspace. §5.8 shows how much of the device's edge over uniform noise a classical HF-plus-noise sampler recovers.
3. **At the same dimension, classical selection beats every sampler.** At 32 q and equilibrium, pyscf's selected CI is 5–8× more accurate than SQD on noisy samples at the same 1.6 × 10⁵ determinants (2.75 vs 15–22 mHa), in 1.5 s. The orbital-energy (aufbau) truncation, which uses no samples at all, matches SQD-on-noise (14.8 mHa). Even exact ground-state samples are about 25 % worse than the selected CI at equal dimension. Interpolating the selected-CI curve on log-log axes gives ≈ 7.0 mHa at 4 × 10⁴ determinants against the oracle's 8.9, and ≈ 4.9 at 6.8 × 10⁴ against its 5.7. This is the inefficiency of sampling that Reinholdt et al. describe.
4. **At 20 q, depth and structured noise help a little.** The 2-repetition device model reaches 7.2 [5.6, 8.0] and the Aer arm 7.9 [5.2, 9.2], against 14.0 [12.8, 16.4] for uniform at equilibrium. The Aer advantage rests on 24 trajectories (see §5.3 for how much those vary), so it is a hypothesis for the device to test, not a result. At 1.5 Å all noisy arms span 28–108 mHa and none separates from uniform.

### 5.5 Shot budget (mean of 3 random subsets, headline K; `metrics.systems[*].shot_sweep`)

| system / arm | 100 shots | 1 000 | 10 000 | 30 000 | 75 000 (single run) |
|---|---|---|---|---|---|
| 16o_eq `device_model` | 109.4 | 25.0 | 20.5 | 24.0 | 18.9 |
| 16o_eq `fake_fez_aer` | 107.4 | 21.2 | 16.6 | 15.0 | 15.1 |
| 16o_eq `uniform` | 309.1 (59–741) | 25.8 | 19.0 | 27.2 | 16.9 |
| 16o_eq `cisd` / `fci_oracle` | 149.5 / 138.1 | 54.3 / 49.2 | 21.6 / 14.8 | 15.3 / 8.4 | 12.7 / 5.7 |
| 16o_str `device_model` / `uniform` | 148.9 / 123.1 (2 of 3 failed: no (5, 5) sample) | 49.8 / 40.5 | 32.5 / 44.4 | 34.9 / 29.9 | 35.8 / 27.5 |
| 10o_eq `device_model` / `fake_fez_aer` / `uniform` | 14.9 / 12.6 / 21.8 | 10.0 / 5.7 / 10.2 | 11.0 / 8.0 / 25.2 | 10.6 / 9.0 / 12.7 | 11.5 / 11.5 / 12.0 |
| 10o_str `device_model` / `fake_fez_aer` / `uniform` | 71.0 / 59.5 / 93.1 | 46.6 / 30.7 / 49.9 | 37.2 / 50.6 / 61.1 | 42.0 / 44.6 / 60.6 | 45.6 / 33.5 / 75.0 |

Noisy device-like samples beat uniform noise clearly only at about 100 shots, where uniform noise has almost no (5, 5) samples to start the recovery. At that budget they also beat the concentrated samplers (CISD, even the exact ground state), because noise means more distinct strings. From 1 000 shots on, the 32-qubit device model and uniform noise trade places from subset to subset. Concentrated samplers keep improving with shots, noisy ones plateau.

### 5.6 Classical cost

On the shared laptop:

- exact 32-qubit FCI: 39 s and 54 s;
- pyscf selected CI to 2.75 / 3.81 mHa: 1.5 s and 3.4 s;
- CCSD(T): < 0.1 s;
- exact LUCJ state (1.9 × 10⁷ amplitudes): 5 s, plus 18 s for its energy;
- one SQD call at K = 400 on noisy samples: ≈ 20 s (up to 5 recovery iterations, 1.6 × 10⁵ determinants).

The hardware analysis of one 32-qubit circuit makes 14 such calls (K grid, bootstrap, uniform control), about 5 min. That is more CPU than the exact FCI it is judged against.

### 5.7 fake:fez rehearsal through the harness

`--backend fake:fez --submit --shots 64 --systems 10o_eq` ran per-shot Aer statevector noise trajectories with the fake's calibration noise model. It took 688 s and wrote `results/hardware/exp44-sqd-lucj_fake_fez_local.json`. Results:

- (5, 5) fraction 0.36 ± 0.06.
- ancilla flag 0.094 ± 0.036.
- SQD on the 64 shots: 22.0 / 17.0 / 14.8 mHa at K = 30 / 60 / 120. Half-subset bootstrap at K = 60: 28.0 [27.0, 29.0] mHa, against 66.2 [63.4, 69.0] for 64 uniform strings, so `device_better_than_uniform = true` at 64 shots, consistent with §5.5.
- 27 mHa above CCSD(T).

The 32-qubit circuits were not rehearsed through the harness. A faithful Aer MPS needs χ = 64: with χ = 32 the *noiseless* 35-qubit circuit's (5, 5) fraction already drops from 0.65 to 0.23. At χ = 64 a noisy shot costs about 4 min. The dry runs of the default job and of `--full` are in `results/hardware/` (see `scripts/HARDWARE.md`).

### 5.8 Hardware run (`ibm_fez`, job `db3ll2svf2bc73ctdesg`, 2026-10-08, 62 QPU s)

The owner submitted the default job on 2026-10-08 at 08:55 UTC: `16o_eq`, `16o_str` and `10o_eq`, 75 000 shots each, optimisation level 3, no DD or twirling. It used **62 QPU s** (estimate 79). The live calibration let all four α–β pairs embed at 32 q, which fake_fez did not. The 32-qubit circuits therefore ran with four bridge ancillas (label `…_ab0-4-8-12`): 36 qubits, 704 CZ, CZ depth 66, no SWAP. The 20-qubit circuit ran on 23 qubits with 260 CZ at CZ depth 40. The noiseless state of the circuits that ran is as close to HF as the three-pair laptop circuit: 215.3 / 324.4 mHa above FCI with |c_HF|² = 0.995 / 0.983 at 32 q (three pairs: 215.4 / 324.5 and 0.995 / 0.983). Qubits, calibration and usage are in `scripts/HARDWARE.md` (Outcome).

The record `results/hardware/exp44-sqd-lucj_ibm_fez_db3ll2svf2bc73ctdesg.json` holds the counts and the script's own analysis: one SQD run per K, 4 half-subsets, one uniform draw. Everything below comes from `scripts/hardware_analysis.py`, which re-runs the identical SQD call offline on the stored counts with more controls and independent replicates. That is 1 112 SQD calls, 4.3 CPU-hours (`results/hardware/analysis_db3ll2svf2bc73ctdesg.json` and `.log`). With the record's seeds it reproduces the record's device energies at K = 400 / 60 exactly (|ΔE| = 0 Ha).

One caveat about the record itself. `--job` rebuilt the circuits five hours after submission; the layout search then picked other qubits on the newer calibration, and the labels still matched. The record's `physical_qubits`, `calibration` and `calibration_model` therefore describe qubits the job did not run on. The counts are read by register in logical-orbital order and are unaffected. The submitted layout is in the pending record, and `--job` now rebuilds on it (HARDWARE.md).

**What the device returned** (75 000 shots per circuit, ± binomial SE):

| | 16o_eq | 16o_str | 10o_eq |
|---|---|---|---|
| (5, 5)-sector fraction | **0.0631 ± 0.0009** | **0.0650 ± 0.0009** | **0.2247 ± 0.0015** |
| laptop prediction: device model / Aer trajectories | 0.026 / 0.06–0.16 | 0.027 / — | 0.26 / 0.25–0.27 (rehearsal 0.36 ± 0.06) |
| uniform strings, same shots | 0.0047 | 0.0049 | 0.060 |
| ancilla flag rate (any bridge reads 1) | 0.208 ± 0.001 | 0.201 ± 0.001 | 0.123 ± 0.001 |
| flag rate per bridge, p = 0 / 4 / 8 (/ 12) | 0.042 / 0.100 / 0.004 / 0.079 | 0.042 / 0.096 / 0.004 / 0.073 | 0.077 / 0.004 / 0.046 |
| (5, 5) fraction, clean minus flagged shots [95 % CI] | +0.018 [0.014, 0.022] | +0.019 [0.015, 0.023] | +0.042 [0.034, 0.051] |
| electrons per shot, mean (HF: 10; uniform: 16 / 10) | 12.41 | 12.31 | 9.64 |
| exactly-HF shots: of all / of the (5, 5) shots | 0.0099 / 0.156 | 0.0093 / 0.143 | 0.0996 / 0.443 |
| distinct (5, 5) determinants; of the 100 largest FCI determinants, how many among them | 3 045; 36 | 3 058; 27 | 1 970; 54 |
| mean flip rate per qubit relative to HF | 0.31 | 0.31 | 0.23 |

The device kept particle-number information: 14× the uniform (5, 5) fraction at 32 q and 3.7× at 20 q. At 32 q that is inside the laptop's range (0.026–0.16); at 20 q it is slightly below it. The bridges that flag at 0.4 % carry an α–β phase of exactly 0 in the CCSD-derived operator (p = 8 at 32 q, p = 4 at 20 q), so transpilation removes their gates (0 two-qubit gates on them when the submitted layout is re-transpiled) and only readout error is left. The other bridges flag 4–10 % each, against 9 ± 4 % (all bridges together) in the 20-qubit rehearsal.

The errors are local, not depolarising. Shots carry 12.4 electrons on average where uniform strings carry 16. One shot in a hundred at 32 q is exactly HF, and HF is 16 % of the (5, 5) shots. The device model of §3 assumed the opposite: every failed shot became a uniform string. That is why it predicted a tie with uniform noise.

**SQD at equal shots, equal K and equal dimension.** Every sample set goes through the identical SQD call at K = 400 (32 q) and K = 60 (20 q). Every set that needs recovery reaches the full K² dimension (160 000 / 3 600). The two concentrated samplers saturate below it; their dimension is in parentheses, and they get an equal-dimension comparison further down. There are two designs:

- *Disjoint blocks* ("15 000 × 5" at 32 q, "7 500 × 10" at 20 q): the device's shots split into disjoint blocks, which are independent replicates of a smaller experiment. Each control is drawn fresh for each replicate.
- *All shots* ("75 000"): all device shots with 5 (32 q) / 10 (20 q) SQD seeds. Each control is drawn fresh each time.

The controls beyond §5.4's arms are all classical. The last five are fitted to the device's own shots:

- *uniform, device's (n_α, n_β)*: each shot copies a device shot's electron count per spin and places the electrons on random orbitals. It has the device's (5, 5) fraction, so it is the fair control for "the gain is the right-sector filtering".
- *uniform in the (5, 5) sector*: every shot in the right sector, no other information.
- *holes/particles matched*: each shot copies a device shot's number of holes among the HF-occupied orbitals and of electrons among the virtuals, per spin, on random orbitals. It has the device's particle numbers, excitation ranks and HF fraction, but no orbital identity.
- *HF + independent flips*: the HF string with each bit flipped independently. Four versions of the flip rate: one flat rate (the device's mean); a + b·x_q with x_q the number of logical two-qubit gates on qubit q, known before any run; a + b·x_q with x_q = |⟨n_q⟩_CCSD − n_q^HF| from the classical CCSD 1-RDM; and the device's own 2N per-qubit rates. a and b are least-squares fits to the device's per-qubit flip rates.
- *HF mix*: exactly HF with probability f_HF (the device's exactly-HF fraction: 0.0099 / 0.0093 / 0.0996), otherwise HF + flips (CCSD-shaped, or at the device's rates).

SQD error in mHa above FCI, mean [95 % t-interval] over the replicates:

| sample set | 16o_eq, 15 000 × 5 | 16o_eq, 75 000 | 16o_str, 15 000 × 5 | 16o_str, 75 000 | 10o_eq, 7 500 × 10 | 10o_eq, 75 000 |
|---|---|---|---|---|---|---|
| **device** | **12.9 [11.3, 14.5]** | **14.2 [13.2, 15.3]** | **20.5 [17.7, 23.4]** | **18.2 [17.4, 18.9]** | **5.9 [4.9, 6.8]** | **4.4 [4.0, 4.8]** |
| uniform strings (the record's control) | 19.8 [17.0, 22.7] | 23.1 [16.2, 29.9] | 34.2 [25.6, 42.9] | 28.3 [21.1, 35.5] | 12.7 [5.6, 19.7] | 13.0 [9.9, 16.0] |
| uniform, device's (n_α, n_β) | 24.2 [19.9, 28.5] | 27.2 [23.4, 31.0] | 48.9 [39.3, 58.5] | 55.4 [44.3, 66.4] | 24.8 [10.8, 38.8] | 22.0 [12.3, 31.8] |
| uniform in the (5, 5) sector | 924 [837, 1 011] | 1 211 [481, 1 940] | 702 [347, 1 056] | 576 [327, 825] | 325 [62, 588] | 379 [135, 624] |
| holes/particles matched | 24.0 [22.1, 25.9] | 23.8 [19.8, 27.9] | 45.2 [34.3, 56.0] | 47.5 [36.2, 58.9] | 10.0 [7.4, 12.6] | 11.7 [9.7, 13.7] |
| HF + flips, flat rate (1 number) | 20.4 [16.2, 24.6] | 21.5 [16.9, 26.1] | 41.1 [30.7, 51.5] | 43.1 [29.9, 56.3] | 10.9 [8.6, 13.1] | 10.7 [8.0, 13.5] |
| HF + flips, gate-count-shaped (2 numbers) | 21.4 [16.3, 26.5] | 20.3 [17.1, 23.4] | 35.6 [23.9, 47.3] | 35.4 [25.2, 45.6] | 5.7 [5.0, 6.5] | 5.4 [4.8, 5.9] |
| HF + flips, CCSD-shaped (2 numbers) | 14.6 [13.2, 15.9] | 15.1 [12.1, 18.2] | 25.0 [17.7, 32.3] | 21.2 [16.8, 25.5] | 5.6 [4.6, 6.5] | 4.8 [4.1, 5.5] |
| HF + flips at the device's rates (2N numbers) | 13.4 [9.6, 17.2] | 14.7 [11.2, 18.2] | 21.3 [16.9, 25.7] | 20.4 [16.0, 24.9] | 4.8 [4.0, 5.5] | 4.5 [3.8, 5.1] |
| HF mix, CCSD-shaped (3 numbers) | 15.2 [12.9, 17.4] | 13.9 [12.1, 15.6] | 23.8 [21.5, 26.1] | 18.6 [16.0, 21.2] | 5.3 [4.5, 6.2] | 4.0 [3.5, 4.5] |
| HF mix, device's rates (2N + 1 numbers) | 14.8 [13.5, 16.2] | 14.4 [10.8, 18.0] | 23.1 [17.5, 28.7] | 17.6 [16.2, 19.1] | 4.9 [4.3, 5.5] | 4.3 [3.6, 5.0] |
| `cisd` sampler (dimension) | 18.2 [17.2, 19.2] (8 697) | 13.1 [12.6, 13.7] (13 601) | 37.0 [33.7, 40.3] (7 829) | 30.4 [28.8, 32.1] (11 798) | 5.1 [4.7, 5.6] (1 072) | 3.2 [3.2, 3.3] (1 560) |
| `fci_oracle` sampler (dimension) | 12.2 [11.7, 12.6] (22 112) | 5.1 [4.8, 5.4] (80 369) | 15.0 [13.9, 16.1] (44 941) | 6.4 [6.2, 6.7] (157 143) | 4.5 [4.0, 5.1] (1 541) | 1.3 [1.2, 1.4] |
| noiseless submitted LUCJ, 3 draws (dimension) | — | 119.7 [87.3, 152.2] (983) | — | 161.1 [125.2, 196.9] (865) | — | 30.2 [27.6, 32.7] (145) |

Device minus control, mean difference [Welch 95 % CI] in mHa. Negative means the device is better. Two-sided permutation p-values: 0.008 (the smallest possible with 5 vs 5) for every 32-qubit interval that excludes 0 unless stated; ≤ 0.005 at 20 q, except the `fci_oracle` blocks (0.015):

| device − … | 16o_eq, 15 000 × 5 | 16o_eq, 75 000 | 16o_str, 15 000 × 5 | 16o_str, 75 000 | 10o_eq, 7 500 × 10 | 10o_eq, 75 000 |
|---|---|---|---|---|---|---|
| uniform strings | **−6.9 [−9.8, −4.1]** | **−8.8 [−15.7, −2.0]** | **−13.7 [−22.2, −5.2]** | **−10.1 [−17.3, −3.0]** | −6.8 [−13.9, +0.2] (p = 0.003) | **−8.6 [−11.6, −5.5]** |
| uniform, device's (n_α, n_β) | −11.3 [−15.5, −7.0] | −13.0 [−16.8, −9.2] | −28.3 [−37.8, −18.9] | −37.2 [−48.2, −26.1] | −18.9 [−32.9, −5.0] | −17.6 [−27.4, −7.9] |
| holes/particles matched | −11.1 [−13.2, −9.0] | −9.6 [−13.6, −5.6] | −24.6 [−35.3, −14.0] | −29.4 [−40.7, −18.0] | −4.1 [−6.8, −1.5] | −7.3 [−9.4, −5.3] |
| HF + flips, flat rate | −7.5 [−11.7, −3.4] | −7.3 [−11.9, −2.7] | −20.6 [−30.9, −10.4] | −24.9 [−38.1, −11.7] | −5.0 [−7.4, −2.6] | −6.3 [−9.1, −3.6] |
| HF + flips, gate-count-shaped | −8.5 [−13.5, −3.5] | −6.1 [−9.2, −3.0] | −15.1 [−26.6, −3.5] | −17.2 [−27.4, −7.0] | +0.1 [−1.0, +1.2] | −1.0 [−1.6, −0.3] |
| HF + flips, CCSD-shaped | −1.6 [−3.4, +0.1] (p = 0.05) | −0.9 [−3.9, +2.0] | −4.5 [−11.7, +2.7] | −3.0 [−7.3, +1.3] | +0.3 [−1.0, +1.6] | −0.4 [−1.2, +0.4] |
| HF + flips at the device's rates | −0.5 [−4.2, +3.2] | −0.5 [−3.9, +2.9] | −0.8 [−5.2, +3.7] | −2.2 [−6.7, +2.2] | +1.1 [−0.1, +2.2] | −0.1 [−0.8, +0.6] |
| HF mix, CCSD-shaped | −2.2 [−4.6, +0.1] (p = 0.04) | +0.3 [−1.4, +2.1] | −3.3 [−6.3, −0.2] (p = 0.04) | −0.4 [−3.0, +2.1] | +0.5 [−0.6, +1.7] | +0.4 [−0.2, +0.9] |
| HF mix, device's rates | −1.9 [−3.7, −0.2] (p = 0.03) | −0.2 [−3.7, +3.3] | −2.6 [−8.1, +2.9] | +0.6 [−0.9, +2.0] | +1.0 [−0.1, +2.0] | +0.1 [−0.7, +0.9] |
| `cisd` sampler (at its own, smaller dimension) | −5.3 [−6.9, −3.6] | +1.1 [+0.0, +2.1] (p = 0.05) | −16.5 [−20.1, −12.9] | −12.2 [−13.9, −10.6] | +0.7 [−0.3, +1.7] | +1.1 [+0.8, +1.5] |
| `fci_oracle` sampler (at its own dimension) | +0.7 [−0.8, +2.3] | +9.1 [+8.1, +10.2] | +5.5 [+2.8, +8.3] | +11.7 [+11.0, +12.5] | +1.3 [+0.3, +2.4] | +3.1 [+2.7, +3.5] |

**Equal subspace dimension.** The `cisd` and `fci_oracle` samplers stop below K² because they produce few distinct strings. Here every other set is rerun with K set to their dimension (all shots, 5 / 10 replicates). The last column is pyscf's selected CI at the same dimension, interpolated log-log between its runs (§5.1 and three extra cutoffs in the analysis file):

| system, dimension | device | uniform | uniform, device's (n_α, n_β) | holes/particles matched | HF + flips, flat | HF + flips, CCSD-shaped | HF + flips, device's rates | HF mix, CCSD-shaped | the sampler | pyscf SCI |
|---|---|---|---|---|---|---|---|---|---|---|
| 16o_eq, 13 689 (K 117) vs `cisd` 13 601 | **30.9 [27.7, 34.1]** | 59.6 [15.9, 103.2] | 78.3 [49.1, 107.5] | 41.1 [37.7, 44.5] | 42.2 [40.7, 43.6] | 41.6 [33.4, 49.8] | 37.0 [28.6, 45.4] | 40.3 [25.1, 55.6] | **13.1 [12.6, 13.7]** | 14.6 |
| 16o_eq, 81 225 (K 285) vs `fci_oracle` 80 369 | **17.6 [16.2, 18.9]** | 27.9 [19.6, 36.1] | 33.3 [16.2, 50.4] | 30.2 [24.2, 36.2] | 32.2 [29.9, 34.6] | 19.2 [17.5, 21.0] | 19.6 [16.7, 22.5] | 20.0 [17.9, 22.1] | **5.1 [4.8, 5.4]** | 4.3 |
| 16o_str, 11 881 (K 109) vs `cisd` 11 798 | **40.9 [39.4, 42.5]** | 145 [87, 203] | 201 [42, 360] | 78.0 [75.1, 80.9] | 77.5 [75.7, 79.3] | 83.3 [73.8, 92.7] | 63.5 [54.5, 72.5] | 83.0 [63.4, 102.6] | **30.4 [28.8, 32.1]** | 27.5 |
| 16o_str, 156 816 (K 396) vs `fci_oracle` 157 143 | **18.8 [18.0, 19.5]** | 32.2 [27.7, 36.6] | 49.4 [40.0, 58.7] | 48.8 [38.0, 59.5] | 38.7 [29.2, 48.1] | 20.7 [18.1, 23.4] | 20.8 [18.8, 22.8] | 20.0 [18.5, 21.6] | **6.4 [6.2, 6.7]** | 5.7 |
| 10o_eq, 1 600 (K 40) vs `cisd` 1 560 | **8.6 [7.6, 9.7]** | 42.9 [27.0, 58.8] | 42.1 [22.8, 61.4] | 13.3 [11.2, 15.5] | 13.6 [11.1, 16.1] | 7.8 [7.6, 8.0] | 8.4 [7.3, 9.4] | 7.8 [7.2, 8.3] | **3.2 [3.2, 3.3]** | 3.3 |
| 10o_eq, 3 600 (K 60) vs `fci_oracle` 3 600 | **4.4 [4.0, 4.8]** | 13.0 [9.9, 16.0] | 22.0 [12.3, 31.8] | 11.7 [9.7, 13.7] | 10.7 [8.0, 13.5] | 4.8 [4.1, 5.5] | 4.5 [3.8, 5.1] | 4.0 [3.5, 4.5] | **1.3 [1.2, 1.4]** | 1.4 |

At the headline dimension, pyscf's selected CI gives 2.75 mHa at 156 816 determinants for 16o_eq (1.5 s) against the device's 14.2 at 160 000. For 16o_str it gives ≈ 5.6 at 160 000, interpolated, against 18.2.

**K dependence and recovery iterations** (all shots; 3 replicates at K = 100 / 200 and 5 at K = 30 / 120, otherwise as above). Iteration counts are min–max over replicates, at most 5:

| system | K (dimension) | device | uniform | HF + flips, device's rates | HF mix, CCSD-shaped | holes/particles matched | aufbau, no samples (§5.4) | iterations, device / uniform |
|---|---|---|---|---|---|---|---|---|
| 16o_eq | 100 (10 000) | **34.0 [31.0, 37.0]** | 76.6 [52.4, 100.9] | 43.5 [18.6, 68.4] | 52.8 [37.0, 68.7] | 42.5 [42.0, 43.1] | 58.1 | 3 / 5 |
| | 200 (40 000) | **23.7 [17.4, 29.9]** | 30.7 [19.5, 41.9] | 24.6 [22.3, 26.9] | 26.4 [17.2, 35.6] | 36.7 [32.9, 40.5] | 34.8 | 4–5 / 5 |
| | 400 (160 000) | **14.2 [13.2, 15.3]** | 23.1 [16.2, 29.9] | 14.7 [11.2, 18.2] | 13.9 [12.1, 15.6] | 23.8 [19.8, 27.9] | 14.8 | 5 / 5 |
| 16o_str | 100 (10 000) | **42.6 [35.8, 49.5]** | 95.1 [55.6, 134.6] | 79.3 [55.1, 103.4] | 91.2 [56.6, 125.7] | 79.5 [78.9, 80.1] | 56.4 | 3–4 / 5 |
| | 200 (40 000) | **27.7 [24.2, 31.1]** | 59.2 [38.8, 79.6] | 36.1 [31.4, 40.7] | 44.0 [34.1, 53.8] | 66.0 [45.7, 86.3] | 31.3 | 4–5 / 5 |
| | 400 (160 000) | **18.2 [17.4, 18.9]** | 28.3 [21.1, 35.5] | 20.4 [16.0, 24.9] | 18.6 [16.0, 21.2] | 47.5 [36.2, 58.9] | 13.5 | 5 / 5 |
| 10o_eq | 30 (900) | **11.5 [10.6, 12.4]** | 197 (min–max 25–797) | 11.2 [10.4, 12.0] | 11.2 [8.3, 14.0] | 15.5 [15.1, 15.8] | 13.1 | 2 / 3–5 |
| | 60 (3 600) | **4.4 [4.0, 4.8]** | 13.0 [9.9, 16.0] | 4.5 [3.8, 5.1] | 4.0 [3.5, 4.5] | 11.7 [9.7, 13.7] | 6.7 | 2–4 / 4–5 |
| | 120 (14 400) | **1.2 [0.7, 1.6]** | 2.9 [1.6, 4.2] | 1.0 [0.7, 1.3] | 1.0 [0.8, 1.2] | 5.0 [0.6, 9.5] | 1.2 | 3–5 / 4–5 |

The record's single runs (its seeds) are on the same curves. Device at K = 100 / 200 / 400: 33.7 / 23.3 / 15.0 mHa (16o_eq) and 46.5 / 28.3 / 18.1 (16o_str), in 3 / 5 / 5 iterations. At K = 30 / 60 / 120 for 10o_eq: 10.6 / 3.85 / 0.83, in 2 / 4 / 5 iterations. Uniform: 105.6 / 36.4 / 25.5, 138.6 / 54.1 / 31.5 and 61.0 / 45.0 / 2.37, always in 4–5 iterations.

With 10 recovery iterations allowed instead of 5 (3 / 5 replicates), device minus uniform stays −10.1 [−16.6, −3.6] (16o_eq), −16.7 [−24.7, −8.6] (16o_str) and −11.8 [−31.1, +7.4] (10o_eq). The uniform arm then stops after 7–8 iterations at 32 q, so the iteration cap is not what holds it back.

**Ancilla post-selection** (headline K):

| | 16o_eq | 16o_str | 10o_eq |
|---|---|---|---|
| all clean shots (59 379 / 59 904 / 65 777), 5 / 5 / 10 SQD seeds | 13.8 [12.9, 14.6] | 17.9 [16.8, 19.1] | 4.7 [3.9, 5.6] |
| random subsets of all shots, same size | 13.5 [12.0, 14.9] | 19.4 [18.8, 19.9] | 4.4 [3.7, 5.0] |
| clean − random [95 % CI] | +0.3 [−1.2, +1.8] | −1.4 [−2.6, −0.3] | +0.4 [−0.6, +1.4] |
| disjoint blocks, clean − all (3 / 3 / 8 clean blocks) | +0.1 [−2.6, +2.8] | +0.0 [−5.8, +5.9] | −0.2 [−1.6, +1.2] |
| one block of flagged shots only | 15.2 | 20.3 | 6.5 |

![ibm_fez device vs controls](results/hardware_vs_controls.png)

`results/sqd_error_vs_dim.png` (§5.4) now carries the device curve, the uniform control and the CCSD-shaped HF-mix surrogate (magenta; whiskers are min–max over replicates). `results/right_sector_fraction.png` carries the device's (5, 5) fraction.

**Reading.**

1. **The device beats the uniform control, against the laptop prediction.** At equal shots, K and dimension, SQD on the device's samples is better than SQD on uniform strings by:
   - 6.9 [4.1, 9.8] mHa at 16o_eq and 13.7 [5.2, 22.2] mHa at 16o_str in disjoint blocks; all five device blocks lie below all five uniform draws;
   - 6.8 [−0.2, 13.9] mHa at 10o_eq (permutation p = 0.003; one uniform draw stuck at 39 mHa);
   - 8.8 / 10.1 / 8.6 mHa with all shots.

   The record's own half-subset numbers said the same (−6.6, −11.8, −23.2 mHa). The 20-qubit figure there was inflated by uniform runs stuck at 40–45 mHa (its K = 60 run and two of its four half-subsets); the mean over 10 fresh uniform draws is 13.0. The laptop's tie came from its device model, which turned every failed shot into a uniform string. The Aer-trajectory arm has local noise, and it had predicted 15.2 mHa (half-subset range 14.3–15.9) at 32 q and equilibrium, against the device's 14.2 [13.2, 15.3].
2. **The gain is not the right-sector filtering.** The uniform sampler with the device's own electron counts per shot has the device's 6.3 % (5, 5) fraction, and it is *worse* than plain uniform: 24.2 vs 19.8 mHa at 16o_eq, 48.9 vs 34.2 at 16o_str. Uniform strings that are all in the sector are catastrophic (300–1 200 mHa). Configuration recovery only edits wrong-sector shots, so random right-sector strings give it nothing to repair, and the HF determinant never enters. Excitation rank is not enough either. The holes/particles-matched control has the device's particle numbers, excitation ranks and 16 % exactly-HF (5, 5) shots, and it is still 4–29 mHa worse than the device.
3. **The gain is where the device flips its bits, and CCSD already predicts that profile.**
   - HF with independent flips at the device's per-qubit rates ties the device at the headline K: −0.5 [−4.2, +3.2], −0.8 [−5.2, +3.7] and +1.1 [−0.1, +2.2] mHa. One flat rate loses by 5–25 mHa.
   - The device's per-orbital flip rate follows |⟨n_p⟩ − n_p^HF| of the exact ground state (Spearman ρ = 0.89 / 0.95 / 0.83) and of CCSD (0.90 / 0.94 / 0.82). It does not follow the circuit's gate count per qubit (ρ = −0.09 / 0.18 / 0.66).
   - A two-number classical surrogate, HF with flips at a + b·|Δn_CCSD|, explains 72 / 71 / 80 % of the variance of the device's flip rates. With all shots its SQD energy differs from the device's by −0.9 [−3.9, +2.0], −3.0 [−7.3, +1.3] and −0.4 [−1.2, +0.4] mHa.
   - Adding the device's exactly-HF fraction (three numbers) gives +0.3, −0.4 and +0.4 mHa with all shots. In disjoint blocks it gives −2.2 [−4.6, +0.1], −3.3 [−6.3, −0.2] and +0.5 [−0.6, +1.7]: the device keeps an edge of at most ≈ 3 mHa at 32 q.

   At the headline K, then, the device contributes noise around HF whose orbital profile follows the occupations of the CCSD amplitudes the circuit was built from. That is classical input passed through the circuit (checklist: inherited classical inputs). The pattern fits gate errors being spread by the circuit's CCSD-derived orbital rotations, which mix the orbitals near the Fermi level most; this analysis does not test that mechanism.
4. **At small K the 32-qubit device stays ahead of the surrogates.** At K ≈ 110 (1.2–1.4 × 10⁴ determinants):
   - at 16o_eq the device beats the HF-flip surrogates by 6–11 mHa (two of four intervals exclude 0);
   - at 16o_str it beats them by 22–42 mHa (all intervals exclude 0);
   - at K = 100 the device is 34.0 / 42.6 mHa and the surrogates 43–109;
   - at 20 q there is no such lead.

   With only K strings, the subspace is set by the most frequent strings. At 32 q, 15 % of the device's (5, 5) shots are single and 16 % double excitations of HF. The independent-flip surrogates have 0.3–0.7 % and 3 %. The holes/particles-matched control has the right excitation ranks but random orbitals, and it loses as well (42.5 vs 34.0 mHa at K = 100). Low excitations on the right orbitals, i.e. hole and particle created together, are the one structure in the device samples that no tested classical surrogate reproduces. Number-conserving gate errors would produce exactly that, but this analysis does not test the mechanism. It does not make the device competitive at that size: the CISD sampler (13.1 / 30.4 mHa) and selected CI (≈ 14.6 / 27.5) are better than the device (30.9 / 40.9) at the same dimension.
5. **There is no chemistry advantage.** At equal dimension every classical reference wins:
   - the CISD sampler, by 1.3–2.7×;
   - the exact-state sampler, by 2.9–3.5×;
   - pyscf's selected CI, by 3–5×, in ≤ 3 s: 2.75 vs 14.2 mHa (16o_eq), ≈ 5.6 vs 18.2 (16o_str), ≈ 1.4 vs 4.4 (10o_eq).

   CCSD(T) is 1.83 / 5.19 / 1.04 mHa off, so the device's SQD energy is 12–13 mHa above CCSD(T) at 32 q and 3.4 mHa above it at 20 q. The sample-free aufbau truncation ties the device at 16o_eq (14.8 vs 14.2) and beats it at 16o_str (13.5 vs 18.2).
6. **Noise is what makes the samples usable.** The noiseless submitted circuit's samples span < 1 000 determinants at 32 q, and SQD on them ends 120 / 161 / 30 mHa above FCI. The device's noisy samples reach 14.2 / 18.2 / 4.4.
7. **Ancilla post-selection buys nothing measurable.** Flagged shots are less often in the right sector (by 0.018–0.042). But SQD on the clean shots matches SQD on equally many random shots within ±1.5 mHa; the one interval that excludes 0 is 1.4 [0.3, 2.6] mHa at 16o_str. A block of flagged shots alone gives 15.2 / 20.3 / 6.5 mHa, inside the device's spread.

## 6. Discussion & limitations

**What is classically exact here: everything.**

- The 32-qubit (10e, 16o) ground state is solved exactly by pyscf in under a minute on a shared laptop.
- The noiseless device state is simulated exactly by ffsim in its particle-number sector (1.9 × 10⁷ amplitudes, 5 s).
- The noisy circuit is approximated by Aer trajectories.

So the hardware run cannot show a chemistry result beyond classical reach (docs/04 §2, artefact 12: a number nobody can check certifies nothing). It is designed the other way round: every number the device produces is checked against a known answer and against controls computed in advance.

The system of the Science Advances paper, N₂/cc-pVDZ (10e, 26o) on 58 qubits, has C(26,5)² = 4.3 × 10⁹ determinants. That is beyond FCI on a laptop, and beyond ffsim's exact LUCJ state (69 GB). Selected CI, DMRG and CCSD(T) still give referees there. This code builds that circuit unchanged: the embedding search takes any norb, and the ladder needs 52 data qubits plus up to 7 bridge ancillas. The controls this experiment introduces are exactly the ones that would decide a 58-qubit claim: the same SQD on uniform noise, and selected CI at the same dimension.

**What the quantum sampling contributes in this setting: noise around HF, shaped by the CCSD input.**

- The heavy-hex-local LUCJ built from CCSD amplitudes is 99.5 % Hartree–Fock. The locality pattern zeroes most Jastrow couplings. The unrestricted UCJ from the same amplitudes is 3.5 mHa from FCI at 20 q, the zig-zag LUCJ ≥ 77 mHa at any depth. So noiseless samples span 1–2 × 10³ determinants and SQD ends 100–180 mHa above FCI. The circuit that ran on `ibm_fez` (four α–β pairs) behaves the same: 120 / 161 mHa from its noiseless samples.
- What makes SQD on a noisy device look reasonable (14–18 mHa at 32 q on `ibm_fez`, all shots) is the noise itself, plus configuration recovery and carry-over, which form a classical iterative selected-CI loop.
- On the laptop, uniformly random bitstrings matched the global-depolarising device model. **On `ibm_fez` the device beat uniform bitstrings** at equal shots, K and dimension: by 6.9 [4.1, 9.8] and 13.7 [5.2, 22.2] mHa at 32 q in disjoint blocks, and by 8.6 [5.5, 11.6] mHa at 20 q with all shots. The real errors are local, so failed shots stay near HF; that is the prediction that changed.
- The fair controls show what that edge is made of:
  - Not the right-sector filtering: a uniform sampler with the device's electron counts per shot is worse than plain uniform.
  - Not the excitation rank either: the holes/particles-matched control is 4–29 mHa worse than the device.
  - It is the per-orbital flip profile around HF. That profile follows the CCSD (and exact) occupation shifts, ρ = 0.82–0.94.
  - At K = 400 / 60, HF with independent flips shaped by the classical CCSD 1-RDM (2 numbers fitted to the device), plus the device's exactly-HF fraction (a 3rd), gives the device's SQD energy within −0.4 to +0.4 mHa with all shots (95 % intervals within ±3 mHa). That is classical information, which the circuit inherited from its CCSD amplitudes.
- Only at small subspaces (K ≈ 110 at 32 q) do the device samples stay ahead of every surrogate tried: by 6–11 mHa at 1.0977 Å (two of four intervals exclude zero) and 22–42 mHa at 1.5 Å. At that dimension the CISD sampler and selected CI are still 1.3–2.4× better than the device.
- At the same subspace dimension, pyscf's selected CI is 3–5× more accurate than the device (2.75 vs 14.2 mHa at 1.6 × 10⁵ determinants, 16o_eq). The sample-free orbital-energy truncation ties the device at 16o_eq and beats it at 16o_str.

None of this says SQD is useless. Configuration recovery is a decent way to grow a subspace. But the subspace's quality here comes from the Hamiltonian, through the recovery loop, and from the HF reference and the CCSD amplitudes the circuit inherits. It does not come from information the quantum device adds about the ground state.

**What the device run certified** (§5.8):

1. The (5, 5)-sector fraction of a 704-CZ, 36-qubit circuit: 0.063 / 0.065 at 32 q, within the 0.026–0.16 predicted and 14× uniform noise. At 20 q it is 0.225, slightly below the 0.26–0.36 predicted.
2. The ancilla flag rate of the parity construction: 20 % at 32 q and 12 % at 20 q, with flagged shots less often in the right sector. Post-selecting on it does not improve SQD (±1.5 mHa).
3. SQD on the device samples is below SQD on uniform noise at the same shots with non-overlapping replicate ranges at 32 q. On its own that would mean the samples carried information recovery could not invent from noise. The fairer controls then show the information is classically reproducible at the headline K.

An SQD energy from the device is a variational upper bound on E_FCI. Its closeness to FCI or CCSD(T) says nothing about the device unless the controls are worse. §5.8 shows that a uniform control that is worse is not enough either: the fair control is noise of the same shape around the classical reference.

**Checklist (docs/04 §5).**

| item | how it is handled |
|---|---|
| strongest baseline | exact FCI, CCSD(T), pyscf selected CI, at every point |
| real objective | the variational energy itself (no proxy) |
| raw vs repaired | raw (5, 5) fraction reported separately from the recovered SQD energy |
| inherited classical inputs | the circuit inherits CCSD amplitudes; CCSD and CCSD(T) are reported, and the LUCJ inherits little (its own energy is 215 mHa off). On hardware, the device's flip profile follows the CCSD occupations (ρ = 0.82–0.94), and an HF + CCSD-shaped noise sampler matches the device at the headline K (§5.8) |
| lossy pre-processing | frozen core; the 10o space loses 125 mHa against 16o and is only a check |
| simulability | stated above |
| seeds, CIs and a structure-removing control | the uniform arm; half-subset bootstrap; shot sweep with 3 subsets. Hardware: disjoint-block replicates and fresh control draws with t-intervals and permutation tests, plus a ladder of controls that remove structure step by step (electron count, excitation rank, flip profile; §5.8) |
| equal budgets | same shots and same SQD settings for every arm |
| classical exact-size limit | FCI 39–54 s at 1.9 × 10⁷ determinants; 4.3 × 10⁹ at 58 q is out of reach |

**Limitations.**

- The device stand-in is `fake_fez`'s February-2025 calibration. F_gates has no idle, T₁ or crosstalk error.
- On fake_fez only three α–β pairs embed. `ibm_fez` embedded four at 32 q on 2026-10-08, so the laptop arms (three pairs) and the device circuit differ by one α–β term. Their noiseless states agree to 0.1 mHa.
- The Aer arms rest on 24 (20 q) and 4 (32 q) noise trajectories, and their uncertainty is the between-trajectory spread (§5.3), not the binomial SE over samples.
- The bootstrap has 4 half-subsets, so its "interval" is a min–max. The hardware analysis uses independent replicates instead: 5 / 10 disjoint blocks of device shots, 3–10 fresh draws per control.
- The hardware data are one job on one day and one set of qubits. Day-to-day and qubit-to-qubit variation is not sampled.
- The surrogates that match the device take their noise level from it: 2–3 numbers, or 2N. Only the shape (CCSD occupations) is classical. Whether a classical sampler could choose those numbers in advance is not tested.
- The record's layout and calibration fields describe a rebuild on other qubits, not the submitted circuit (§5.8). The submitted circuit's calibration model (F_gates) is therefore not available.
- SQD settings are fixed for all arms, not tuned per arm. These are 1 batch of 1 000 / 2 000 samples and ≤ 5 iterations. The paper used more batches and iterations, and more iterations would help every noisy arm alike, uniform included.
- There is one generation seed. The bootstrap and the shot sweep capture sampling variance, not seed-to-seed variance of the whole pipeline.
- The LUCJ parameters are CCSD-derived and not optimised. A variationally optimised LUCJ would have broader support, but at 32 q every energy costs about 20 s, so it was not tried. ffsim's compressed factorisation was tried at 20 q and is worse (§5.1).
- No orbital optimisation and no SQD-on-excited-states.
- The (10e, 10o) space drops the 2π_u pair to keep the degenerate orbitals together. It is a test bed, not chemistry.

## 7. Reproduce

```bash
cd experiments/44-sqd-chemistry-lucj
uv sync
uv run pytest -q                                   # 16 tests
uv run python scripts/fci_reference.py --save-vec  # exact (10e,16o) FCI at both geometries, ~1 min each; cached
uv run python run.py --quick                       # 20-qubit equilibrium point only -> results/quick/
uv run python run.py                               # everything in §5 (wall-clock in §4)
uv run python scripts/lucj_locality_check.py       # §5.1 UCJ vs zig-zag LUCJ table (13 s)
uv run python scripts/trajectory_spread.py --systems 10o_eq 16o_eq --traj 6 --shots-per-traj 2000   # §5.3 (~20 min)
uv run python scripts/hardware_run_ibm.py --backend fake:fez            # dry run (layout, 2q count, QPU estimate)
uv run python run.py --replot                      # redraw figures from results/results.json (+ device points if results/hardware/analysis_*.json exists)
uv run python scripts/hardware_analysis.py --job db3ll2svf2bc73ctdesg   # §5.8: offline re-analysis of the ibm_fez record (no network; ~1 h, 5 workers)
uv run python scripts/hardware_analysis.py --job db3ll2svf2bc73ctdesg --replot   # results/hardware_vs_controls.png only
```

`run.py` options: `--systems`, `--shots`, `--n-boot`, `--traj` (20-qubit Aer trajectories), `--traj32`, `--aer32-systems`, `--chi`, `--no-r2`, `--seed`, `--backend` (the fake IBM backend used for layout, ISA and noise; default `fake:fez`), `--out`. Hardware commands are in `scripts/HARDWARE.md`.

Simulators used directly, because qcore has no equivalent: `ffsim` (particle-number-sector LUCJ states, 1.9 × 10⁷ amplitudes at 32 q), `qiskit-aer` with a fake backend's noise model (trajectories; qcore's `aer` backend has no backend-derived noise), and `pyscf` (SCF, CC, CI, FCI, selected CI).

## References

- Robledo-Moreno, Motta, Haas, Javadi-Abhari, Jurcevic, Kirby, Martiel, Sharma, Sharma, Shirakawa, Sitdikov, Sun, Sung, Takita, Tran, Yunoki, Mezzacapo. Chemistry beyond the scale of exact diagonalization on a quantum-centric supercomputer. Science Advances 11, eadu9991 (2025). arXiv:2405.05068.
- Kanno, Kohda, Imai, Koh, Mitarai, Mizukami, Nakagawa. Quantum-selected configuration interaction: classical diagonalization of Hamiltonians in subspaces selected by quantum computers. arXiv:2302.11320.
- Motta, Sung, Whaley, Head-Gordon, Shee. Bridging physical intuition and hardware efficiency for correlated electronic states: the local unitary cluster Jastrow ansatz for electronic structure. Chem. Sci. 14, 11213 (2023). arXiv:2302.04593.
- Reinholdt, Kjellgren, Fuglsbjerg, Ziems, Coriani, Sauer, Kongsted, Olsen. Critical limitations in quantum-selected configuration interaction methods. arXiv:2501.07231.
- Holmes, Tubman, Umrigar. Heat-bath configuration interaction: an efficient selected configuration interaction algorithm inspired by heat-bath sampling. J. Chem. Theory Comput. 12, 3674 (2016). arXiv:1606.07453.
- Huron, Malrieu, Rancurel. Iterative perturbation calculations of ground and excited state energies from multiconfigurational zeroth-order wavefunctions. J. Chem. Phys. 58, 5745 (1973).
- Sun et al. Recent developments in the PySCF program package. J. Chem. Phys. 153, 024109 (2020). arXiv:2002.12531.
- ffsim: faster simulation of fermionic quantum circuits, https://github.com/qiskit-community/ffsim (v0.0.84). qiskit-addon-sqd, https://github.com/Qiskit/qiskit-addon-sqd (v0.13.1).
- Huber, Herzberg. Molecular Spectra and Molecular Structure IV: Constants of Diatomic Molecules (1979), N₂ r_e = 1.0977 Å.
- Experiment 06 of this repository (VQE on H₂/LiH), and `docs/04-cross-experiment-findings.md` §5 (checklist applied in §6).
