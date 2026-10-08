# Long-range GHZ states with dynamic circuits on a Heron path: constant depth is not constant time

**Abstract.** We prepare n-qubit GHZ states (n = 8 … 100) on one SWAP-free path of a 156-qubit IBM Heron r2 in three
ways and score them against exact stabilizer referees: (A) the strongest unitary baseline on a line, a centre-out CX
ladder of CZ depth n/2; (B) the constant-depth dynamic circuit of Bäumer et al. — Bell pairs, fusion by mid-circuit
measurement of n/2 − 1 neighbouring ZZ parities, XOR feed-forward through `if_test`, reset and reuse of the measured
qubits, CZ depth 3 at every n; (C) the same circuit with the Pauli frame applied in software instead of by feed-forward.
Every circuit is Clifford, so Stim certifies the ideal output at any size, and a calibration-derived circuit-level
noise model (evaluated exactly through Stim's detector error model) predicts every generator on the qubits actually
used. On the fake_fez calibration the model predicts that **B and C lose to the unitary ladder wherever anything is
measurable**: idling half the register through a 1.56 µs mid-circuit readout and a 1.58 µs reset costs more coherence
than the ladder's ≤ 50 CZ layers — constant CZ depth, but 5.1–6.1 µs of wall-clock against the ladder's 2.0–7.0 µs.
The two-setting fidelity bound certifies genuine multipartite entanglement only at n ≤ 16 from raw data; a
homogeneous-chain extrapolation puts the point where the dynamic arms overtake the ladder at n ≈ 64–192, where
⟨X^⊗n⟩ ≲ 10⁻² and no bound certifies anything. Dropping the reset (folding the outcome into the frame) is the largest
single improvement, and a depth-(n − 1) ladder baseline would have reversed the conclusion at n = 100. A local noisy
rehearsal through the hardware harness (Aer MPS, independent noise model, scheduled idle relaxation) agrees with the
Stim model within |z| ≤ 2.1 on all 15 (n, protocol) pairs. On `ibm_fez` (30 circuits × 4 000 shots, 34 QPU s, §5.8)
the predicted ordering held — ladder > deferred > dynamic in F_TG at every n and in every bound at n ≤ 16 — but all three
protocols fell 10–21 SE below the calibration model on the same qubits at n ≤ 32, so the two-setting bound certified
genuine multipartite entanglement only for the ladder at n = 8 (F_pop = 0.712, 95 % CI [0.697, 0.726]); the dynamic
arms' extra loss sits in the generators whose sign is a mid-circuit outcome (≈ 3–7 % extra flips per fusion boundary,
not in the reset), and the measured feed-forward latency is 0.97 ± 0.31 µs against the 1 µs the model assumed. GHZ
states are stabilizer states: the run certifies the device — feed-forward latency, mid-circuit readout, idle
decoherence — not a quantum advantage.

## 1. Background & gap

**Why measurement helps.** A GHZ state has ⟨Z_1 Z_n⟩ = 1 between the ends of the chain, so a unitary circuit of
nearest-neighbour gates needs the light cones of qubits 1 and n to meet: depth ≥ ⌈(n − 1)/2⌉ on a line, which the
centre-out CX ladder attains. With mid-circuit measurement and classical feed-forward (local operations and classical
communication) long-range-entangled states — GHZ, toric code, cluster states — can be prepared in depth independent of
n (Piroli, Styliaris & Cirac, PRL 127, 220503 (2021), arXiv:2103.13367; Tantivasadakarn, Thorngren, Vishwanath &
Verresen, arXiv:2112.01519; Lu, Lessa, Kim & Hsieh, PRX Quantum 3, 040337 (2022), arXiv:2206.13527). Bäumer et al.
(PRX Quantum 5, 030339 (2024), arXiv:2308.13065) implemented dynamic-circuit GHZ preparation and long-range gates on
IBM devices. What the measurement buys in depth it pays in time: a mid-circuit readout, a reset, and the classical
processing between measurement and correction (here: parities of up to ≈ n/4 outcomes) while the rest of the register
waits.

**How GHZ states are verified.** The fidelity with |GHZ_n⟩ is bounded from the stabilizer generators (Tóth & Gühne,
PRL 94, 060501 (2005)), and estimated from populations plus coherence measured by parity oscillations (Omran et al.,
Science 365, 570 (2019), arXiv:1905.05721) or multiple-quantum coherences (Wei et al., PRA 101, 032343 (2020),
arXiv:1905.05720; Mooney et al., J. Phys. Commun. 5, 095004 (2021), arXiv:2101.08946).

**Gap this experiment fills (for the repository and as a reusable recipe).** (i) The three protocols on the *same*
physical qubits in one job, so that C − A isolates the cost of mid-circuit measurement + reset and B − C the cost of
the real feed-forward (latency and conditional gates). (ii) A per-qubit calibrated prediction for every generator,
published before the run, from a model that can be evaluated exactly at any n (Stim, Gidney, Quantum 5, 497 (2021),
arXiv:2103.02202) and cross-checked by an independent simulator. (iii) An explicit statement of what such a run can
certify: the states are stabilizer states (Gottesman–Knill, arXiv:quant-ph/9807006), so the result is a device
benchmark, not an advantage claim.

## 2. Problem formulation

**Target and generators.** |GHZ_n⟩ = (|0…0⟩ + |1…1⟩)/√2 on the path positions 0 … n−1, stabilised by
g_i = Z_i Z_{i+1} (i = 0 … n−2) and g_n = X^⊗n. Two readout settings per (n, protocol): Z on every qubit (all n − 1
ZZ generators and the population P_Z = P(0…0) + P(1…1)) and X on every qubit (⟨X^⊗n⟩).

**Fidelity bounds.** F_TG = 1 − Σ_{k=1}^{n} (1 − ⟨g_k⟩)/2 ≤ F (Tóth–Gühne: the product of the commuting projectors
(1 + g_k)/2 dominates their sum minus n − 1). F_pop = P_Z − (1 − ⟨X^⊗n⟩)/2 ≤ F, because P_Z and (1 + X^⊗n)/2 commute
and their product is |GHZ⟩⟨GHZ|; F_pop ≥ F_TG. The two-setting GHZ witness W = 3 − 2[(1 + X^⊗n)/2 + P_Z] has
⟨W⟩ = 1 − 2F_pop, so F_pop > 1/2 certifies genuine n-partite entanglement (GME); we call it certified when
F_pop − 2 SE > 1/2. For n ≤ 10 (`--full`) parity oscillations give F_po = (P_Z + C)/2 with
C = 2|ρ_{0…0,1…1}| = (2/(n+1))|Σ_j ⟨M(φ_j)^⊗n⟩ e^{−inφ_j}|, φ_j = jπ/(n+1), M(φ) = cos φ X + sin φ Y — an estimate of
F (not a bound) that must exceed F_pop.

**Dynamic protocol (B, C).** Pairs (2k, 2k+1), k = 0 … K−1 (K = ⌊n/2⌋) are prepared as Bell pairs in one CX layer;
a fusion CX (2k−1) → 2k and a Z measurement of qubit 2k give m_k = a_{k−1} ⊕ a_k, the parity of the bit values of
neighbouring blocks. After the measurement qubit 2k is reset and re-attached by CX (2k+1) → 2k, so every path qubit
ends in the state. Block k then holds a_k = a_r ⊕ ⊕_{j between r and k} m_j relative to a reference block r (the
centre, so that conditions have at most ≈ K/2 bits): the state is X^f |GHZ⟩ with a known frame f_q = ⊕_{j∈F_q} m_j.
B applies X to block k inside `if_test(m_{j1} ⊕ m_{j2} ⊕ …)` (one `if_test` per block, a classical XOR expression);
C does nothing and XORs f into the Z-basis readout afterwards. A Pauli frame commutes with Pauli measurements, so
deferring is exact for the Z and X settings (an X frame does not even change X readout); for a non-Pauli basis it is
not (X M(φ) X = M(−φ)), so C has no parity-oscillation circuits. CZ depth: 3 for B and C at every n
(Bell, fusion, re-attach); n/2 for A. Mid-circuit measurements: K − 1 = n/2 − 1.

**Noise model (Stim, `src/dynamic_entanglement/noise.py`).** Per qubit of the chosen path, from the backend target:
DEPOLARIZE1(3e_sx/2) after every single-qubit gate (RB error → Pauli probability), DEPOLARIZE2(5e_cz/4) on each CZ edge
plus the two target Hadamards of a CX, readout flips M(e_ro) on every mid-circuit and final measurement, X_ERROR(e_ro)
after a reset, and on every qubit that has left |0⟩ and idles during a layer the Pauli twirl of amplitude damping +
dephasing, p_x = p_y = (1 − e^{−t/T1})/4, p_z = (1 − e^{−t/T2})/2 − p_x (eigenvalues e^{−t/T2}, e^{−t/T2}, e^{−t/T1}:
a semigroup, so idle stretches merge exactly). Layer durations: 24 ns (sx), 2·24 + 84 ns (CX), 1.56 µs (measure),
1.584 µs (reset), and t_ff = 1 µs for the feed-forward layer — the backend does not publish the classical latency, so
t_ff is an assumption the device's B − C will measure. Not modelled: crosstalk, leakage, measurement-induced dephasing
of neighbours, coherent errors, readout asymmetry.

**Readout mitigation.** Tensor-product readout model with a_q = P(1|0), b_q = P(0|1) (from the backend's errors, or
from the `--full` calibration circuits): Π_q (m_q − (b_q − a_q))/(1 − a_q − b_q) is an unbiased per-shot estimator of a
Z-string, Π_q A_q⁻¹[t_q, m_q] of a population. Mid-circuit readout errors act through the frame and are not mitigated.
Mitigated values are estimates under that model, not bounds.

## 3. Method

### 3.1 Path and layout

The coupling graph is pruned of calibration outliers (couplers with CZ error ≥ max(0.05, 10× median) — this catches
the "broken" couplers reported with error 1.0 — and qubits with readout error ≥ max(0.10, 10× median) or T1, T2 below
0.1× the median), then the longest simple path is searched by a depth-first branch-and-bound (bound: path length + free
nodes reachable from the tail; Warnsdorff ordering; deterministic budget of 20 000 expansions per run, 5 seeded runs)
followed by a local search (segment replacement and end rerouting) — `src/dynamic_entanglement/path.py`, exact against
brute force on small graphs (tests). For each n the window of n consecutive path qubits minimising
Σ e_cz + Σ e_ro + Σ 1.5 µs/T2 is chosen, and oriented so that the n/2 − 1 mid-circuit-measured qubits are the ones with
the lower total readout error. Circuits are written on explicit physical qubits (backend-wide registers); `qcore.hwjob`
pins the trivial layout for such circuits (VF2Layout at levels 2–3 would otherwise move the chain to other qubits —
also SWAP-free, but no longer the calibrated window), the script transpiles at level 1, and the analysis reads the
positions back through the ISA layout, so the model is always rebuilt on the qubits that ran.

On fake_fez the rule drops 4 qubits (94, 113, 149, 150: T2 = 6–23 µs or
readout 10.6 %) and 8 couplers (seven with reported error 1.0, one at 0.05), and the search finds a **107-qubit** path in
2–6 s (5 × 20 000 expansions, not proven maximal). The unpruned graph admits a 129-qubit path, but it crosses six
error-1.0 couplers (27–28, 31–32, 32–33, 68–69, 106–107, 139–155) — a "longest path" that ignores calibration would
entangle across dead links. Windows: n = 8 and 16 start at qubit 36 (median T2 142 / 126 µs), n = 32 at 88, n = 64 at
56, n = 100 runs from 130 to 141 and is reversed so that the 49 measured qubits are the better-reading half
(`results/results.json → metrics.path.windows`).

### 3.2 Referees and predictions (`run.py`)

1. **Exact.** A Stim tableau run of every plan with random mid-circuit outcomes, the frame applied, all n generators
   +1 (5 runs per plan; also n = 128, 1 024, 4 096 to show the referee's cost); noiseless sampling through the same
   estimators gives F_TG = F_pop = 1.
2. **Stim noise model** on each window: 20 000 shots per circuit through the device estimators (raw, readout-mitigated,
   bootstrap SE); the exact model expectations ⟨g_k⟩ = Π_e(1 − 2p_e) over the detector-error-model mechanisms that flip
   each generator (first-order exact; agrees with sampling within the shot error, tests); the true state fidelity before readout
   (noiseless MPP of all generators: under Pauli noise every shot is E|GHZ⟩, either GHZ or orthogonal to it).
3. **Loss decomposition** of 1 − F_TG (additive to first order): readout only, gate only (1q + 2q), idle only, and
   feed-forward only = C − B.
4. **Ablations**: t_ff ∈ {0, 0.25, 0.5, 1, 2, 4} µs; reuse without reset (outcome folded into the frame); the
   one-ended depth-(n − 1) ladder; a dynamical-decoupling ceiling (T2 → 2T1, pure dephasing removed); a 3× faster
   mid-circuit readout and reset.
5. **Extrapolation** on a homogeneous chain with the fake_fez medians to n = 512: where B and C overtake A.
6. **Local rehearsal through the harness** (`scripts/hardware_run_ibm.py --backend fake:fez --submit`): the harness's
   automatic Aer method cannot hold ≥ 32 noisy qubits ("requires more memory than max_memory_mb"), so the script routes
   the fake-backend sampler through Aer `matrix_product_state` (GHZ has bond dimension 2) and schedules the ISA circuits
   ALAP with explicit delays so that Aer's relaxation noise acts on idle qubits; without the delays Aer has no idle noise
   at all and predicts B ≈ A. Aer's model (depolarising + thermal-relaxation gate errors, readout errors from the
   backend, relaxation on delays) is independent of ours; it has no feed-forward latency, so its B is compared with the
   Stim model at t_ff = 0.

### 3.3 Controls

- **C (deferred frame)** removes the real feed-forward but keeps everything else; **no-frame control**: the same C
  data analysed with the mid-circuit outcomes ignored, which must destroy the populations across every fusion (the
  classical information is what makes the state long-range).
- **Baseline strength**: A is the depth-optimal centre-out ladder; the textbook one-ended ladder (depth n − 1) is
  reported as an ablation (it is much worse, §5.4).
- **Uniform sampler** at equal shots: ⟨ZZ⟩ = ⟨X^⊗n⟩ = 0, F_pop = 2^{1−n} − 1/2 — every number in §5 is far above it,
  so the comparison that matters is between A, B, C and the model.

## 4. Experimental setup

| item | value |
|---|---|
| calibration | `fake:fez` (qiskit-ibm-runtime 0.50.0 snapshot of ibm_fez, Heron r2, 156 q): median CZ error 3.8e-3, sx 2.3e-4, readout 0.76 %, T1 145 µs, T2 88 µs; durations sx 24 ns, CZ 84 ns, measure 1.56 µs, reset 1.584 µs |
| sizes | n ∈ {8, 16, 32, 64, 100} on the 107-qubit path (`--full` adds n = 128 only if the path allows: not on fake_fez) |
| circuits | 15 (n, protocol) pairs × {Z, X} readout = 30 (the hardware job); `--full` + 18 parity-oscillation circuits at n = 8 (A, B) + 2 readout-calibration circuits |
| shots | device 4 000 per circuit; Stim model 20 000 per circuit (quick: 3 000); rehearsal 300 per circuit (Aer MPS, shared CPU), 1 000 for the `--full` n = 8 extras |
| statistics | shot bootstrap (500 replicas by default in the hardware analysis, 300 in the rehearsals, 200 for the model), SE and 95 % percentile CI on every F; analytic shot SE on every ⟨g⟩ |
| feed-forward latency | t_ff = 1 µs assumed in the model (ablation 0–4 µs); measured on the device as ln(⟨X⟩_C/⟨X⟩_B)/Σ 1/T2 |
| device run | `ibm_fez` (Heron r2), 2026-10-08, job `db3l194vf2bc73ctclpg`: the default 30 circuits × 4 000 shots, opt-level 1, no DD / twirling, 34 QPU s; run-time calibration of the 101 used qubits: median CZ error 2.7e-3, readout 0.96 %, T1 121 µs, T2 78 µs; measure 1.66 µs, reset 1.684 µs, CZ 68 ns (§5.8) |
| seeds | `--seed 0` everywhere (Stim sampler seeds derived from it, Aer seed_simulator = seed·100003 + circuit index) |
| wall-clock | `run.py` full: **781 s** (13 min; of which rehearsal 246 s and the `--full` n = 8 rehearsal 26 s) on a laptop shared with five other experiments (load average 50–120); `run.py --quick`: 69 s (load ≈ 45); `pytest`: 123 tests in 11 s; offline analysis of the `ibm_fez` record (`scripts/analyse_hardware_record.py`): 40 s; the numbers in §5 were rewritten by `run.py --no-rehearsal` (588 s), which reuses the two rehearsal records (identical seeded predictions; it adds the latency estimate of the rehearsal to `results.json`) |
| software | Python 3.13, qiskit 2.5.2, qiskit-aer 0.17.2, qiskit-ibm-runtime 0.50.0, stim 1.16.0, qcore 0.1.0 (`qcore.hwjob`) |

## 5. Results

All numbers below are in `results/results.json` (`metrics.*`), `results/predictions.csv`, `results/extrapolation.csv`,
`results/rehearsal_vs_model.csv` and the two rehearsal records in `results/hardware/`; the device numbers of §5.8 in the
`ibm_fez` record `results/hardware/exp40-dynamic-ghz_ibm_fez_db3l194vf2bc73ctclpg.json` and its offline analysis
`results/hardware_analysis.json` / `results/hardware_vs_model.csv`; figures `results/fidelity_vs_n.png` and
`results/feedforward_latency.png` (both with the device points), `results/extrapolation.png`.

### 5.1 Exact referee

Every one of the 15 (n, protocol) plans passes the Stim tableau check (5 random mid-circuit outcome sets each: all n
generators +1 after the frame), and noiseless sampling through the device estimators returns F_TG = F_pop = 1. The same
check costs 0.04 / 0.39 / 5.2 s for the ladder and 0.02 / 1.5 / 63 s for the dynamic circuit at n = 128 / 1 024 / 4 096
(the latter dominated by 2 047-outcome frame XORs; shared CPU). The ideal value of every circuit of this experiment —
and of any size the hardware will ever reach — is known exactly (`metrics.exact`).

### 5.2 Predictions on the fake_fez windows (Stim noise model, 20 000 shots per circuit, t_ff = 1 µs)

F_state is the model's fidelity of the prepared state before the final readout (noiseless MPP of all generators);
F_TG ≤ F_pop are the bounds the device data will give; "GME" = F_pop − 2 SE > ½ (raw / readout-mitigated).

| n | protocol | duration µs | ⟨ZZ⟩ mean | P_Z | ⟨X^⊗n⟩ | F_TG | F_pop ± SE | F_pop mitigated | F_state | GME raw / mit |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | A unitary | 2.11 | 0.957 | 0.912 | 0.833 | 0.766 | 0.829 ± 0.003 | 0.941 | 0.957 | yes / yes |
| 8 | B dynamic | 6.12 | 0.906 | 0.804 | 0.707 | 0.524 | 0.657 ± 0.004 | 0.753 | 0.803 | yes / yes |
| 8 | C deferred | 5.12 | 0.918 | 0.827 | 0.740 | 0.581 | 0.696 ± 0.004 | 0.796 | 0.839 | yes / yes |
| 16 | A unitary | 2.64 | 0.947 | 0.780 | 0.609 | 0.407 | 0.584 ± 0.004 | 0.813 | 0.870 | yes / yes |
| 16 | B dynamic | 6.12 | 0.894 | 0.605 | 0.426 | −0.082 | 0.319 ± 0.005 | 0.487 | 0.603 | no / no |
| 16 | C deferred | 5.12 | 0.906 | 0.635 | 0.474 | 0.031 | 0.372 ± 0.005 | 0.554 | 0.659 | no / yes |
| 32 | A unitary | 3.70 | 0.928 | 0.527 | 0.242 | −0.490 | 0.148 ± 0.005 | 0.548 | 0.657 | no / yes |
| 32 | B dynamic | 6.12 | 0.881 | 0.320 | 0.076 | −1.302 | −0.142 ± 0.005 | 0.056 | 0.313 | no / no |
| 32 | C deferred | 5.12 | 0.894 | 0.365 | 0.138 | −1.076 | −0.066 ± 0.005 | 0.192 | 0.401 | no / no |
| 64 | A unitary | 5.81 | 0.906 | 0.191 | −0.003 | −2.454 | −0.310 ± 0.005 | −0.046 | 0.266 | no / no |
| 64 | B dynamic | 6.12 | 0.874 | 0.092 | −0.005 | −3.467 | −0.411 ± 0.004 | −0.293 | 0.123 | no / no |
| 64 | C deferred | 5.12 | 0.888 | 0.121 | 0.010 | −3.022 | −0.374 ± 0.004 | −0.175 | 0.179 | no / no |
| 100 | A unitary | 8.18 | 0.894 | 0.056 | −0.024 | −4.748 | −0.456 ± 0.004 | −0.468 | 0.095 | no / no |
| 100 | B dynamic | 6.12 | 0.875 | 0.026 | 0.002 | −5.676 | −0.473 ± 0.004 | −0.390 | 0.051 | no / no |
| 100 | C deferred | 5.12 | 0.891 | 0.040 | 0.011 | −4.914 | −0.455 ± 0.004 | −0.275 | 0.077 | no / no |

- **The unitary ladder wins wherever anything is measurable.** A > C > B in F_state and F_pop at every n ≤ 64 and in
  ⟨X^⊗n⟩ up to n = 32. The dynamic arms' coherence passes the ladder's only where it is far below the 4 000-shot noise
  floor (exact model: C 0.019 vs A 0.012 at n = 64; C 1.5·10⁻³, B 2.7·10⁻⁴ vs A 1.4·10⁻⁴ at n = 100). B with zero latency (`all_tff0`) is level with C (F_pop 0.697 at
  n = 8, 0.371 at 16), so B − C is the latency and nothing else in the model.
- **Constant depth is visible in the populations.** B's and C's mean ⟨ZZ⟩ stays at 0.87–0.92 for every n (window to
  window), A's falls from 0.957 to 0.894; the coherence ⟨X^⊗n⟩ decays for all three.
- **Constant depth, not constant time.** The dynamic circuits last 5.1 µs (C) and 6.1 µs (B) at every n — the 1.56 µs
  mid-circuit readout plus the 1.58 µs reset are longer than the whole ladder up to n ≈ 70 (A: 2.1 µs at n = 8,
  8.2 µs at n = 100 in the layer model; the harness's ISA estimate is 2.0–7.0 µs, `metrics.dry_run`).
- **GME is certifiable only at small n.** Raw two-setting bound: all three at n = 8, only A at n = 16. Readout
  mitigation adds C at 16 and A at 32 (0.548). Nothing at n ≥ 64, raw or mitigated.
- **The bounds are loose because of readout, not because the states are bad.** At n = 32 the ladder's state is 66 %
  GHZ (F_state 0.657) but the raw bound sees 0.148 and the mitigated one 0.548; at n = 100 F_state is still 0.095
  while every bound is negative.

### 5.3 Where the fidelity goes (1 − F_TG, exact model)

| n | protocol | total | readout only | gate only | idle only | feed-forward only (C − B) |
|---|---|---|---|---|---|---|
| 8 | A | 0.235 | 0.168 | 0.064 | 0.008 | |
| 8 | B | 0.479 | 0.192 | 0.088 | 0.179 | 0.063 (F_pop: 0.039 ± 0.006) |
| 8 | C | 0.416 | 0.192 | 0.082 | 0.114 | |
| 16 | A | 0.597 | 0.396 | 0.174 | 0.058 | |
| 16 | B | 1.095 | 0.448 | 0.260 | 0.400 | 0.122 (0.054 ± 0.007) |
| 16 | C | 0.974 | 0.448 | 0.250 | 0.260 | |
| 32 | A | 1.503 | 1.028 | 0.305 | 0.358 | |
| 32 | B | 2.313 | 1.137 | 0.465 | 0.905 | 0.235 (0.076 ± 0.007) |
| 32 | C | 2.079 | 1.137 | 0.440 | 0.616 | |
| 64 | A | 3.456 | 2.103 | 0.609 | 1.390 | |
| 64 | B | 4.465 | 2.310 | 0.920 | 1.632 | 0.442 (0.037 ± 0.006) |
| 64 | C | 4.023 | 2.310 | 0.876 | 1.115 | |
| 100 | A | 5.750 | 3.021 | 0.902 | 2.748 | |
| 100 | B | 6.641 | 3.338 | 1.371 | 2.367 | 0.703 (0.018 ± 0.005) |
| 100 | C | 5.938 | 3.338 | 1.308 | 1.622 | |

- **Readout is the largest term for every protocol**: each ZZ generator reads two qubits, so F_TG pays ≈ 3 Σ e_ro
  (0.17 at n = 8, 3.0 at n = 100). B and C pay more (+0.02 → +0.32) for their n/2 − 1 mid-circuit readouts: a misread
  parity puts a domain wall into the frame and breaks exactly one generator.
- **Idle is what separates the protocols**: at n = 8 B's idle loss is 22× A's (0.179 vs 0.008) — half the register
  waits through readout + reset + latency while the ladder lasts 0.4 µs. A's idle loss grows ∝ n² (Σ of the active
  times along the ladder) and passes B's and C's at n = 100 (2.75 vs 2.37 and 1.62).
- **Gates**: B and C use 1.5× A's CZs (148 vs 99 at n = 100) and pay 1.5× the gate loss.
- **Feed-forward only** (C − B) at the assumed 1 µs: 0.06 → 0.70 in F_TG; it is idle loss on every qubit.
- The three single-mechanism losses sum to within 16 % of the total (cross terms grow with n).

### 5.4 Ablations (exact model; ⟨X^⊗n⟩ and F_TG, `metrics.ablations`)

| variant | n = 16 ⟨X⟩ | n = 16 F_TG | n = 64 ⟨X⟩ | n = 100 F_TG |
|---|---|---|---|---|
| A centre ladder (job) | 0.616 | 0.403 | 0.012 | −4.75 |
| A end ladder, depth n − 1 | 0.575 | 0.336 | 0.002 | **−6.80** |
| A, DD ceiling (T2 → 2T1) | 0.637 | 0.413 | 0.061 | −4.75 |
| B reset (job), t_ff = 0 / 0.5 / 1 / 2 / 4 µs | 0.484 / 0.452 / 0.423 / 0.369 / 0.282 | 0.019 / −0.039 / −0.095 / −0.204 / −0.409 | 0.018 / 0.011 / 0.007 / 0.003 / 0.000 | −4.99 / −5.32 / −5.64 / −6.28 / −7.54 |
| B, DD ceiling | 0.533 | −0.040 | 0.042 | −5.64 |
| B, readout + reset 3× faster | 0.493 | 0.031 | 0.018 | −4.97 |
| B, reuse without reset (frame) | 0.475 | 0.095 | 0.014 | −4.55 |
| C reset (job) | 0.487 | 0.026 | 0.019 | −4.94 |
| C, DD ceiling | 0.564 | 0.065 | 0.056 | −4.93 |
| C, readout + reset 3× faster | 0.569 | 0.159 | 0.050 | −4.25 |
| C, reuse without reset (frame) | 0.548 | 0.223 | 0.039 | **−3.83** |

- **The baseline matters.** With the depth-(n − 1) one-ended ladder the unitary arm drops to F_TG −6.80 at n = 100 and
  *both* dynamic variants beat it (−5.64, −4.94): a weak baseline would have manufactured a dynamic-circuit win.
- **The reset is the most expensive part of the dynamic protocol.** Folding the measured outcome into the frame
  instead of resetting (`--reuse frame`, possible because the qubit is left in |m⟩) saves 1.58 µs: C-frame beats the
  ladder at n = 100 (−3.83 vs −4.75) and B-frame is level with it (−4.55). The job keeps the reset (the protocol as
  specified, and the variant whose reset error the device will reveal); `--reuse frame` is one flag away.
- **Latency curve.** ⟨X^⊗n⟩_B falls by e^{−t_ff Σ 1/T2}; `results/feedforward_latency.png` is the calibration curve
  that turns the device's B/C coherence ratio into a latency (§5.8).
- **DD can only close part of the gap** at device sizes (B at n = 16: 0.42 → 0.53, A: 0.62 → 0.64).

### 5.5 Homogeneous-chain extrapolation (fake_fez medians, exact model, `metrics.extrapolation`)

| n | A log10⟨X⟩ / ⟨ZZ⟩ / µs | B log10⟨X⟩ / ⟨ZZ⟩ / µs | C log10⟨X⟩ / ⟨ZZ⟩ / µs |
|---|---|---|---|
| 32 | −0.44 / 0.947 / 3.7 | −0.77 / 0.899 / 6.1 | −0.61 / 0.913 / 5.1 |
| 64 | −1.21 / 0.934 / 5.8 | −1.53 / 0.899 / 6.1 | −1.20 / 0.912 / 5.1 |
| 96 | −2.32 / 0.920 / 7.9 | −2.28 / 0.899 / 6.1 | −1.79 / 0.912 / 5.1 |
| 128 | −3.76 / 0.907 / 10.0 | −3.04 / 0.899 / 6.1 | −2.38 / 0.912 / 5.1 |
| 192 | −7.64 / 0.882 / 14.3 | −4.55 / 0.899 / 6.1 | −3.57 / 0.912 / 5.1 |
| 256 | −12.9 / 0.857 / 18.5 | −6.06 / 0.899 / 6.1 | −4.75 / 0.912 / 5.1 |
| 512 | < −300 / 0.768 / 35.4 | −12.1 / 0.899 / 6.1 | −9.49 / 0.912 / 5.1 |

Crossovers (first size from which the dynamic arm stays ahead): coherence B 96, C 64; populations ⟨ZZ⟩ and F_TG
B 192, C 128; with the DD ceiling the coherence crossovers move to 128 / 96. The ladder's log⟨X⟩ falls ∝ n² (every
qubit idles for a time ∝ n), the dynamic arms' ∝ n, so constant depth wins asymptotically — **but only where
⟨X^⊗n⟩ ≲ 10⁻²**: no two-setting bound is positive there and a 4 000-shot run cannot resolve the coherence (SE 0.016).
On Heron-class calibration the dynamic preparation needs a mid-circuit readout + reset well below a microsecond, or
much longer idle coherence, before its advantage becomes certifiable.

### 5.6 Local rehearsal through the harness vs the Stim model (fake:fez, 300 shots; `results/hardware/`)

| n | protocol | F_pop rehearsal ± SE | F_pop model | z | ⟨X^⊗n⟩ rehearsal / model | ⟨ZZ⟩ rehearsal / model | ff contrast |
|---|---|---|---|---|---|---|---|
| 8 | A | 0.870 ± 0.020 | 0.835 | +1.8 | 0.840 / 0.841 | 0.975 / 0.959 | |
| 8 | B | 0.720 ± 0.028 | 0.693 | +0.9 | 0.760 / 0.736 | 0.927 / 0.917 | +0.016 ± 0.028 |
| 8 | C | 0.690 ± 0.029 | 0.699 | −0.3 | 0.753 / 0.744 | 0.916 / 0.918 | −0.042 ± 0.030 |
| 16 | A | 0.573 ± 0.033 | 0.579 | −0.2 | 0.567 / 0.611 | 0.952 / 0.944 | |
| 16 | B | 0.383 ± 0.038 | 0.364 | +0.5 | 0.447 / 0.483 | 0.917 / 0.902 | +0.036 ± 0.021 |
| 16 | C | 0.417 ± 0.036 | 0.359 | +1.6 | 0.540 / 0.467 | 0.920 / 0.903 | +0.054 ± 0.020 |
| 32 | A | 0.133 ± 0.043 | 0.153 | −0.4 | 0.187 / 0.243 | 0.931 / 0.929 | |
| 32 | B | −0.033 ± 0.043 | −0.081 | +1.1 | 0.187 / 0.128 | 0.900 / 0.893 | −0.001 ± 0.015 |
| 32 | C | 0.020 ± 0.041 | −0.064 | +2.1 | 0.093 / 0.148 | 0.914 / 0.894 | +0.010 ± 0.015 |
| 64 | A | −0.273 ± 0.037 | −0.310 | +1.0 | 0.000 / 0.021 | 0.910 / 0.905 | |
| 64 | B | −0.330 ± 0.034 | −0.374 | +1.3 | 0.060 / 0.009 | 0.896 / 0.887 | −0.010 ± 0.011 |
| 64 | C | −0.353 ± 0.037 | −0.364 | +0.3 | −0.020 / 0.024 | 0.899 / 0.888 | +0.001 ± 0.011 |
| 100 | A | −0.403 ± 0.034 | −0.450 | +1.3 | −0.013 / −0.006 | 0.900 / 0.894 | |
| 100 | B | −0.470 ± 0.031 | −0.462 | −0.2 | −0.073 / −0.000 | 0.903 / 0.889 | +0.002 ± 0.008 |
| 100 | C | −0.503 ± 0.031 | −0.456 | −1.5 | −0.067 / 0.004 | 0.900 / 0.890 | +0.004 ± 0.008 |

(model = Stim on the same qubits with 10 000 shots; for B at t_ff = 0, because Aer has no feed-forward latency.)

- **Two independent noise models agree**: all 15 F_pop within |z| ≤ 2.1, every ⟨ZZ⟩ within 0.02 (Aer's are mostly higher, by up to 0.02:
  its relaxation-based gate errors flip Z-parities less often than our depolarising stand-in). Both are built
  from the same calibration, so this validates the Pauli-twirl and layer-timing approximations — not the device.
- **Latency read-out works on data without latency**: from the rehearsal, ln(⟨X⟩_C/⟨X⟩_B)/Σ 1/T2 = −0.15 ± 1.18 µs
  (n = 8) and +1.40 ± 1.08 µs (n = 16), consistent with 0 at 300 shots (≈ ±0.3 µs at 4 000).
- **No-frame control**: the same C data with the mid-circuit outcomes ignored lose every generator across a fusion —
  ⟨ZZ⟩ ≈ 0.5, P_Z = 0.00 from n = 32 on, F_pop −0.03, −0.23, −0.45, −0.51, −0.53 (n = 8 … 100; the model: −0.01 …
  −0.51). The classical record is what makes the state long-range.
- **`--full` extras at n = 8** (1 000 shots, `results/hardware/full_n8/`): parity oscillations give coherence
  C = 0.828 ± 0.010 (A) and 0.728 ± 0.012 (B), F_po = 0.878 ± 0.007 and 0.775 ± 0.008, above the two-setting bounds
  0.852 ± 0.012 and 0.698 ± 0.016 as they must be; readout mitigation from the two calibration circuits gives F_pop
  0.961 ± 0.013 (A), 0.794 ± 0.018 (B), 0.812 ± 0.017 (C).
- Mitigated values at n ≥ 64 are noise (the per-shot estimator multiplies ~100 factors ≈ 1.01–1.02; rehearsal B at
  n = 100: −0.78): report them only where the raw signal is several SE above zero.

### 5.7 Checklist (`docs/04` §5) before the discussion

1. *Strongest baseline*: the depth-optimal centre-out ladder (the one-ended depth-(n − 1) ladder is reported and is much
   weaker, §5.4); exact referee: Stim at any size.
2. *Proxy vs real objective*: F_TG and F_pop are lower bounds; the model's true state fidelity F_state is reported next
   to them (§5.2) and the parity-oscillation F_po cross-checks F_pop at n = 8 (§5.6).
3. *Raw vs repaired*: raw and readout-mitigated numbers are reported separately; mitigation is a model, not data.
4. *Inherited inputs*: the path, windows and model come from the backend's calibration at build time; t_ff is assumed
   (1 µs) and is measured by the device's B/C ratio (0.97 ± 0.31 µs on `ibm_fez`, §5.8).
5. *Lossy pre-processing*: outlier pruning shortens the path from 129 to 107 qubits (by removing dead couplers).
6. *Simulability*: every circuit is Clifford — classically exact at every size (§5.1).
7. *Seeds, CIs, structure-removing control*: seeded everywhere; bootstrap CIs; the no-frame control removes the
   classical communication and destroys the long-range order (§5.6).
8. *Equal-budget random control*: a uniform sampler at equal shots has ⟨ZZ⟩ = ⟨X^⊗n⟩ = 0 and F_pop = 2^{1−n} − ½;
   every protocol is far above it at n ≤ 32.
9. *Legality of structural claims*: "long-range" is backed by the no-frame control; "constant depth" by the CZ depth
   of the ISA circuits (3 at every n, `metrics.dry_run`).
10. *Classical solver limits*: Stim's exact referee is 63 s at n = 4 096; the noise model is evaluated exactly (DEM) up to n = 512 in a
    few minutes; the Aer rehearsal costs 0.2–80 s per circuit at 300 shots.

### 5.8 Hardware run (`ibm_fez`, job `db3l194vf2bc73ctclpg`, 2026-10-08, 34 QPU s)

The default job ran as built: 30 circuits × 4 000 shots in one SamplerV2 job (submitted 08:13 UTC, fetched 08:41 UTC),
**34 QPU s** against the 49 s budgeted. The fetch was run without `--path`; the re-search found the same 109-qubit path
and the same windows as at submission (the qubit tags in the labels matched): n = 8 on 6 5 4 3 16 23 22 21, n = 16 on
36 … 45, n = 32 on 90 … 73, n = 64 on 116 … 91, n = 100 on 56 … 121 (`metrics.config.windows`). Run-time calibration of
the 101 used qubits (cycle of 2026-10-08 08:06 UTC): median readout 0.96 %, T1 121 µs, T2 78 µs, CZ 2.7·10⁻³; measure
1.66 µs, reset 1.684 µs, CZ 68 ns (fake_fez: 1.56 µs, 1.584 µs, 84 ns). Record
`results/hardware/exp40-dynamic-ghz_ibm_fez_db3l194vf2bc73ctclpg.json`; offline analysis
`scripts/analyse_hardware_record.py` (no IBM access) → `results/hardware_analysis.json`, `results/hardware_vs_model.csv`,
and `results/fidelity_vs_n.png` / `results/feedforward_latency.png` re-drawn with the device points. Re-analysing the
stored counts reproduces the record's `metrics` exactly (max |Δ| = 0). The record keeps only calibration medians, so
the per-qubit snapshot the offline analysis needs (`results/hardware/ibm_fez_calibration_db3l194vf2bc73ctclpg.json`) was
taken from the experiment-39 record of the same calibration cycle (same `last_update`); it reproduces all 15
`stim_model` entries of this record exactly. **"Model" below = the Stim noise model on the same physical qubits with
that run-time calibration and t_ff = 1 µs** (20 000 shots); the fake_fez numbers of §5.2 and §5.6 were computed on other
windows with an older calibration and are the pre-registered reference.

**Device numbers** (raw counts; 95 % shot-bootstrap CIs, 500 replicas; W < 0 ⇔ GME):

| n | protocol | mean ⟨ZZ⟩ | P_Z [95 % CI] | ⟨X^⊗n⟩ [95 % CI] | F_TG [95 % CI] | F_pop [95 % CI] | W = 1 − 2F_pop [95 % CI] | GME raw / mit |
|---|---|---|---|---|---|---|---|---|
| 8 | A | 0.933 | 0.834 [0.821, 0.845] | 0.756 [0.738, 0.776] | 0.644 [0.624, 0.664] | **0.712** [0.697, 0.726] | −0.423 [−0.453, −0.394] | yes / yes |
| 8 | B | 0.857 | 0.691 [0.677, 0.705] | 0.472 [0.447, 0.501] | 0.236 [0.207, 0.265] | **0.427** [0.405, 0.447] | 0.147 [0.106, 0.190] | no / yes |
| 8 | C | 0.867 | 0.704 [0.690, 0.718] | 0.527 [0.501, 0.555] | 0.297 [0.272, 0.325] | **0.467** [0.449, 0.487] | 0.065 [0.027, 0.102] | no / yes |
| 16 | A | 0.918 | 0.637 [0.622, 0.652] | 0.488 [0.466, 0.514] | 0.129 [0.096, 0.165] | **0.381** [0.361, 0.402] | 0.237 [0.197, 0.278] | no / yes |
| 16 | B | 0.837 | 0.431 [0.414, 0.447] | 0.252 [0.221, 0.280] | −0.598 [−0.643, −0.556] | **0.057** [0.034, 0.078] | 0.886 [0.845, 0.932] | no / no |
| 16 | C | 0.852 | 0.464 [0.448, 0.479] | 0.284 [0.254, 0.312] | −0.465 [−0.504, −0.424] | **0.106** [0.084, 0.128] | 0.787 [0.743, 0.831] | no / no |
| 32 | A | 0.887 | 0.330 [0.316, 0.345] | −0.010 [−0.043, 0.023] | −1.261 [−1.321, −1.205] | **−0.175** [−0.198, −0.154] | 1.350 [1.309, 1.397] | no / no |
| 32 | B | 0.787 | 0.105 [0.095, 0.115] | 0.002 [−0.031, 0.036] | −2.808 [−2.875, −2.727] | **−0.394** [−0.413, −0.373] | 1.788 [1.746, 1.826] | no / no |
| 32 | C | 0.803 | 0.123 [0.114, 0.134] | −0.026 [−0.056, 0.005] | −2.567 [−2.629, −2.499] | **−0.390** [−0.407, −0.370] | 1.780 [1.740, 1.815] | no / no |
| 64 | A | 0.874 | 0.135 [0.124, 0.145] | −0.025 [−0.059, 0.008] | −3.469 [−3.558, −3.385] | **−0.378** [−0.396, −0.360] | 1.756 [1.719, 1.793] | no / no |
| 64 | B | 0.792 | 0.015 [0.011, 0.019] | 0.002 [−0.029, 0.034] | −6.053 [−6.143, −5.956] | **−0.484** [−0.500, −0.467] | 1.969 [1.934, 2.000] | no / no |
| 64 | C | 0.817 | 0.018 [0.014, 0.022] | −0.027 [−0.056, 0.006] | −5.276 [−5.363, −5.186] | **−0.496** [−0.509, −0.478] | 1.991 [1.956, 2.019] | no / no |
| 100 | A | 0.851 | 0.039 [0.033, 0.045] | 0.011 [−0.018, 0.046] | −6.853 [−6.991, −6.716] | **−0.455** [−0.470, −0.438] | 1.911 [1.876, 1.940] | no / no |
| 100 | B | 0.800 | 0.001 [0.000, 0.003] | 0.013 [−0.015, 0.045] | −9.407 [−9.529, −9.277] | **−0.493** [−0.507, −0.476] | 1.985 [1.953, 2.014] | no / no |
| 100 | C | 0.825 | 0.004 [0.002, 0.006] | 0.008 [−0.021, 0.040] | −8.142 [−8.243, −8.027] | **−0.492** [−0.507, −0.476] | 1.984 [1.952, 2.013] | no / no |

**Against the model, the pre-registration and the rehearsal** (z = difference / combined SE; the rehearsal is the
300-shot fake:fez run of §5.6 on the fake_fez windows):

| n | protocol | F_pop device ± SE | model | z | fake_fez pre-registered | z | fake:fez rehearsal | z | mean ⟨ZZ⟩ device / model | ⟨X^⊗n⟩ device / model | F_pop mitigated device / model |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | A | 0.712 ± 0.008 | 0.803 | −11.1 | 0.829 | −14.5 | 0.870 ± 0.020 | −7.6 | 0.933 / 0.951 | 0.756 / 0.806 | 0.846 ± 0.009 / 0.946 |
| 8 | B | 0.427 ± 0.010 | 0.605 | −16.8 | 0.657 | −21.3 | 0.720 ± 0.028 | −9.9 | 0.857 / 0.904 | 0.472 / 0.603 | 0.524 ± 0.011 / 0.723 |
| 8 | C | 0.467 ± 0.009 | 0.658 | −18.5 | 0.696 | −22.5 | 0.690 ± 0.029 | −7.2 | 0.867 / 0.917 | 0.527 / 0.663 | 0.571 ± 0.011 / 0.783 |
| 16 | A | 0.381 ± 0.010 | 0.514 | −12.1 | 0.584 | −18.4 | 0.573 ± 0.033 | −5.6 | 0.918 / 0.937 | 0.488 / 0.548 | 0.608 ± 0.013 / 0.772 |
| 16 | B | 0.057 ± 0.011 | 0.178 | −10.0 | 0.319 | −21.8 | 0.383 ± 0.038 | −8.2 | 0.837 / 0.868 | 0.252 / 0.297 | 0.193 ± 0.014 / 0.342 |
| 16 | C | 0.106 ± 0.011 | 0.253 | −12.2 | 0.372 | −22.1 | 0.417 ± 0.036 | −8.3 | 0.852 / 0.884 | 0.284 / 0.364 | 0.255 ± 0.015 / 0.439 |
| 32 | A | −0.175 ± 0.011 | 0.062 | −19.0 | 0.148 | −26.1 | 0.133 ± 0.043 | −6.9 | 0.887 / 0.914 | −0.010 / 0.176 | 0.032 ± 0.026 / 0.524 |
| 32 | B | −0.394 ± 0.010 | −0.232 | −14.9 | −0.142 | −22.8 | −0.033 ± 0.043 | −8.2 | 0.787 / 0.852 | 0.002 / 0.037 | −0.324 ± 0.025 / −0.040 |
| 32 | C | −0.390 ± 0.010 | −0.160 | −21.3 | −0.066 | −30.3 | 0.020 ± 0.041 | −9.8 | 0.803 / 0.872 | −0.026 / 0.077 | −0.332 ± 0.024 / 0.103 |
| 64 | A | −0.378 ± 0.010 | −0.332 | −4.3 | −0.310 | −6.3 | −0.273 ± 0.037 | −2.7 | 0.874 / 0.893 | −0.025 / 0.025 | −0.198 ± 0.085 / 0.114 |
| 64 | B | −0.484 ± 0.008 | −0.449 | −3.8 | −0.411 | −7.9 | −0.330 ± 0.034 | −4.4 | 0.792 / 0.847 | 0.002 / −0.002 | −0.444 ± 0.084 / −0.348 |
| 64 | C | −0.496 ± 0.008 | −0.422 | −8.1 | −0.374 | −13.3 | −0.353 ± 0.037 | −3.8 | 0.817 / 0.864 | −0.027 / 0.007 | −0.584 ± 0.082 / −0.230 |
| 100 | A | −0.455 ± 0.008 | −0.467 | +1.3 | −0.456 | +0.1 | −0.403 ± 0.034 | −1.5 | 0.851 / 0.876 | 0.011 / 0.003 | −0.102 ± 0.247 / −0.288 |
| 100 | B | −0.493 ± 0.008 | −0.491 | −0.1 | −0.473 | −2.3 | −0.470 ± 0.031 | −0.7 | 0.800 / 0.850 | 0.013 / −0.004 | −0.297 ± 0.246 / −0.504 |
| 100 | C | −0.492 ± 0.008 | −0.481 | −1.3 | −0.455 | −4.2 | −0.503 ± 0.031 | +0.4 | 0.825 / 0.867 | 0.008 / 0.004 | −0.352 ± 0.250 / −0.337 |

- **Certified genuine multipartite entanglement (raw two-setting bound, F_pop − 2 SE > ½): the ladder at n = 8 and
  nothing else.** A at n = 8 has F_pop = 0.712 [0.697, 0.726] and F_TG = 0.644 [0.624, 0.664] (the generator bound alone
  certifies it). The model on the same qubits expected A at n = 8 and 16 and B, C at n = 8 (so did the fake_fez
  pre-registration); B and C stay below ½ even at n = 8 (0.427 [0.405, 0.447], 0.467 [0.449, 0.487]), and A at n = 16
  reaches 0.381 [0.361, 0.402]. Largest certified size: **A 8, B none, C none**. Readout-mitigated values (a model, not a bound) pass ½ for A at
  n ≤ 16 (0.608 ± 0.013 at 16), C at 8 (0.571 ± 0.011) and B at 8 only by the 2-SE rule (0.524 ± 0.011, CI lower end
  0.500).
- **The device is below its own calibration model wherever the data carry information.** F_pop: z = −10.0 … −21.3 for
  all nine pairs at n ≤ 32 and −3.8 … −8.1 at n = 64; at n = 100 every F_pop sits at its floor P_Z − ½ (z −1.3 … +1.3, a
  null test). Mean ⟨ZZ⟩ is below the model in all 15 pairs (z −7 … −40), ⟨X^⊗n⟩ by 6–22 % at n ≤ 16. The shortfall is
  not the final readout: after readout mitigation with the backend's readout errors it is as large as before (next
  table, last column). The pre-registration and the rehearsal, built from the same (older) calibration source, were
  optimistic by 6.3–30 and 2.7–9.9 SE at n ≤ 64; the rehearsal-vs-model agreement of §5.6 had validated the
  approximations, not the device.
- **Coherence died earlier than predicted**: ⟨X^⊗n⟩ is consistent with 0 for every protocol from n = 32 on
  (|⟨X⟩| ≤ 0.027, SE 0.016), where the model still expected 0.176 for the ladder (z −10.8).

**Where the fidelity went** (1 − F_TG; model = exact detector-error-model expectations on the run-time calibration; the
device's readout share is the increase of F_TG under readout mitigation):

| n | protocol | device 1 − F_TG ± SE | of which final readout (mitigation) | model 1 − F_TG | model readout / gate / idle | device excess over model, raw / mitigated |
|---|---|---|---|---|---|---|
| 8 | A | 0.356 ± 0.010 | 0.200 | 0.271 | 0.211 / 0.057 / 0.008 | 0.084 / 0.094 |
| 8 | B | 0.764 ± 0.015 | 0.167 | 0.540 | 0.226 / 0.074 / 0.251 | 0.224 / 0.245 |
| 8 | C | 0.703 ± 0.014 | 0.172 | 0.462 | 0.226 / 0.070 / 0.167 | 0.241 / 0.259 |
| 16 | A | 0.871 ± 0.017 | 0.401 | 0.697 | 0.456 / 0.221 / 0.063 | 0.174 / 0.191 |
| 16 | B | 1.598 ± 0.023 | 0.325 | 1.324 | 0.503 / 0.326 / 0.588 | 0.274 / 0.276 |
| 16 | C | 1.465 ± 0.022 | 0.337 | 1.159 | 0.503 / 0.303 / 0.405 | 0.305 / 0.303 |
| 32 | A | 2.261 ± 0.030 | 0.887 | 1.741 | 1.275 / 0.268 / 0.434 | 0.520 / 0.714 |
| 32 | B | 3.808 ± 0.038 | 0.810 | 2.749 | 1.400 / 0.442 / 1.177 | 1.059 / 1.126 |
| 32 | C | 3.567 ± 0.033 | 0.798 | 2.447 | 1.400 / 0.409 / 0.822 | 1.121 / 1.273 |
| 64 | A | 4.469 ± 0.045 | 1.965 | 3.854 | 2.644 / 0.505 / 1.366 | 0.614 / 0.867 |
| 64 | B | 7.053 ± 0.050 | 1.898 | 5.322 | 2.952 / 0.786 / 1.887 | 1.731 / 1.804 |
| 64 | C | 6.276 ± 0.046 | 1.827 | 4.782 | 2.952 / 0.721 / 1.291 | 1.495 / 1.733 |
| 100 | A | 7.853 ± 0.072 | 3.210 | 6.650 | 3.761 / 0.907 / 2.967 | 1.202 / 1.117 |
| 100 | B | 10.407 ± 0.063 | 3.042 | 7.930 | 4.190 / 1.429 / 2.678 | 2.477 / 2.328 |
| 100 | C | 9.142 ± 0.059 | 3.064 | 7.094 | 4.190 / 1.333 / 1.800 | 2.048 / 2.085 |

- **Readout** is the largest modelled term (0.21–0.23 at n = 8, 3.8–4.2 at n = 100); the device's readout share is
  comparable (0.17–0.20 and 3.0–3.2; mitigation divides already-degraded generators, so the two are not strictly
  additive).
- **Feed-forward only** (C − B in F_TG, ± SE): device 0.061 ± 0.020, 0.133 ± 0.031, 0.241 ± 0.050, 0.777 ± 0.068,
  1.265 ± 0.086 at n = 8 … 100 against the model's 0.078, 0.164, 0.302, 0.540, 0.836: as modelled up to n = 32 (within
  1.2 SE), 1.4–1.5× the model at n = 64–100 (feed-forward table below).
- **The excess** — loss the model does not contain — is 0.08 (A) vs 0.22–0.24 (B, C) at n = 8 and 0.17 vs 0.27–0.31 at
  n = 16; from n = 32 on the dynamic arms' excess is 1.7–2.8× the ladder's.

**Where the dynamic arms lose: the fusion boundaries.** Mean device-minus-model ⟨ZZ⟩ per generator (exact model, ± shot
SE). For B and C the generators split into *within-pair* Z_{2k}Z_{2k+1} (one Bell pair; qubit 2k was measured, reset
and re-attached from 2k+1) and *across-fusion* Z_{2k−1}Z_{2k} (sign set by the mid-circuit outcome m_k):

| n | A: all generators | B: within pair / across fusion | C: within pair / across fusion | no-frame control on C: mean ⟨ZZ⟩ / P_Z / F_pop ± SE |
|---|---|---|---|---|
| 8 | −0.017 ± 0.002 | −0.019 ± 0.003 / **−0.080 ± 0.006** | −0.030 ± 0.003 / **−0.076 ± 0.005** | 0.528 / 0.110 / −0.126 ± 0.008 |
| 16 | −0.019 ± 0.002 | −0.006 ± 0.002 / **−0.064 ± 0.004** | −0.015 ± 0.002 / **−0.058 ± 0.004** | 0.494 / 0.006 / −0.351 ± 0.008 |
| 32 | −0.028 ± 0.001 | 0.003 ± 0.002 / **−0.142 ± 0.003** | −0.010 ± 0.002 / **−0.132 ± 0.003** | 0.478 / 0.000 / −0.513 ± 0.007 |
| 64 | −0.019 ± 0.001 | 0.006 ± 0.001 / **−0.118 ± 0.002** | 0.001 ± 0.001 / **−0.096 ± 0.002** | 0.474 / 0.000 / −0.513 ± 0.008 |
| 100 | −0.024 ± 0.001 | −0.000 ± 0.001 / **−0.101 ± 0.002** | −0.003 ± 0.001 / **−0.080 ± 0.001** | 0.470 / 0.000 / −0.496 ± 0.008 |

- **The reset is not the problem; the mid-circuit step is.** Within-pair generators — which contain the reset and
  re-attached qubit — agree with the model to ≤ 0.03 (≤ 0.015 from n = 16 on). Across-fusion generators are 0.06–0.14
  below it, on 63–87 % of all boundaries by more than 0.05: an extra ≈ 3–7 % flip probability per fusion boundary, on top
  of the ≈ 1 % mid-circuit readout error and the T1 decay of the waiting qubits that the model already charges. What
  those generators see and the within-pair ones do not is a misread outcome m_k and any flip of the waiting odd-site
  qubits during the 1.66 µs measurement + 1.68 µs reset before the re-attach — i.e. either the mid-circuit measurement is
  several times worse than the backend's (terminal) readout error, or it disturbs its idle neighbours. This job cannot
  separate the two (repeated mid-circuit measurements of known states could). The worst boundaries are at the measured
  qubits 18 (−0.30 … −0.36 in every window that contains it), 12, 138, 152, 70 and 34
  (`pairs[*].per_generator_residual.classes.across_fusion.worst`).
- **The ladder's shortfall is smaller and local**: −0.017 … −0.028 per generator on average. The worst generators of
  every circuit (z < −5 and Δ⟨ZZ⟩ < −0.05; three per circuit in `per_generator_outliers`) cluster around qubits 11, 12
  and 18 (couplers 11–12, 12–13, 11–18, 18–31) in all nine circuits at n = 32, 64 and 100, around 4–5–6 and 22–23 at
  n = 8–16, and on 107–108–109 for the ladder at n = 100. Qubit 11 has T2 = 11.5 µs in the calibration (the window rule
  keeps it: the cut is 0.1 × median = 8.7 µs); qubit 12 calibrates normally (T1 62 µs, T2 71 µs, readout 1.9 %) and is
  among the worst on the device.
- **No-frame control**: ignoring the mid-circuit outcomes collapses the deferred data exactly as in §5.6 — P_Z 0.110
  (n = 8), 0.006 (16), 0.000 (n ≥ 32), ⟨ZZ⟩ 0.47–0.53, F_pop −0.13 (n = 8) to −0.50 … −0.51 (n ≥ 32). The mid-circuit
  bits average 0.495–0.501 (single bits 0.458–0.520; ideal ½).

**Feed-forward: latency, contrast, cost** (B − C, ± SE; latency from ⟨X^⊗n⟩ is the pre-registered estimator
ln(⟨X⟩_C/⟨X⟩_B)/Σ 1/T2 with a 2 000-replica bootstrap CI; latency from ⟨ZZ⟩ reads B − C in the populations against
the model's slope d⟨ZZ⟩/dt_ff — post hoc):

| n | B − C F_pop: device / model 1 µs / model 0 | B − C mean ⟨ZZ⟩: device / model | t_ff from ⟨X^⊗n⟩, µs [95 % CI] | t_ff from ⟨ZZ⟩, µs ± SE | ff contrast B / C | B − C contrast (z) | C − A F_pop: device / model |
|---|---|---|---|---|---|---|---|
| 8 | −0.041 ± 0.014 / −0.053 / −0.005 | −0.0095 ± 0.0051 / −0.0142 | 1.28 [0.37, 2.17] | 0.65 ± 0.38 | 0.0302 ± 0.0111 / 0.0196 ± 0.0111 | 0.0106 ± 0.0157 (+0.7) | −0.244 ± 0.012 / −0.145 |
| 16 | −0.049 ± 0.016 / −0.075 / −0.006 | −0.0155 ± 0.0039 / −0.0174 | 0.67 [−0.16, 1.55] | 0.88 ± 0.26 | 0.0067 ± 0.0080 / 0.0150 ± 0.0075 | −0.0083 ± 0.0110 (−0.8) | −0.275 ± 0.015 / −0.261 |
| 32 | −0.004 ± 0.014 / −0.072 / −0.009 | −0.0164 ± 0.0031 / −0.0184 | — (⟨X⟩ < 3 SE) | 0.88 ± 0.18 | 0.0179 ± 0.0059 / 0.0254 ± 0.0059 | −0.0074 ± 0.0083 (−0.9) | −0.215 ± 0.015 / −0.222 |
| 64 | 0.011 ± 0.012 / −0.027 / −0.003 | −0.0251 ± 0.0021 / −0.0171 | — (⟨X⟩ < 3 SE) | 1.51 ± 0.14 | 0.0062 ± 0.0042 / 0.0062 ± 0.0042 | −0.0000 ± 0.0060 (−0.0) | −0.117 ± 0.013 / −0.090 |
| 100 | −0.001 ± 0.011 / −0.011 / 0.003 | −0.0256 ± 0.0017 / −0.0169 | — (⟨X⟩ < 3 SE) | 1.56 ± 0.11 | 0.0144 ± 0.0034 / −0.0019 ± 0.0033 | 0.0162 ± 0.0047 (+3.4) | −0.037 ± 0.012 / −0.013 |

- **Latency (pre-registered estimator).** 1.28 µs [0.37, 2.17] at n = 8 and 0.67 µs [−0.16, 1.55] at n = 16; combined
  (inverse-variance) **t_ff = 0.97 ± 0.31 µs** (95 % CI 0.35–1.58 µs; bootstrap 0.34–1.57), 3.1 SE above zero and
  −0.1 SE from the 1 µs the model assumed. The same estimator applied to the model returns 1.04–1.10 µs at t_ff = 1 µs
  and 0.04–0.10 µs at t_ff = 0 (the conditional gates), so subtracting that offset gives 0.90 µs. From n = 32 on
  ⟨X^⊗n⟩ < 3 SE and the estimator is undefined, as pre-registered.
- **Latency from the populations (post hoc).** 0.65 ± 0.38, 0.88 ± 0.26, 0.88 ± 0.18 µs at n = 8, 16, 32
  (combined 0.85 ± 0.14 µs, consistent with the coherence estimate) but 1.51 ± 0.14 and 1.56 ± 0.11 µs at n = 64 and 100
  (combined 1.54 ± 0.09 µs; difference 0.69 ± 0.16 µs, 4.2 SE). With 31 and 49 `if_test`s on XORs of up to 16 and 25
  outcomes, real feed-forward costs the populations about 1.5× what a 1 µs latency predicts. A longer controller
  latency and conditional-gate misfires both fit; this estimator absorbs both and was not pre-registered.
- **Feed-forward contrast.** B's equals C's within 1 SE at n ≤ 64 (no misfire visible); at n = 100 B's is
  0.016 ± 0.005 (z = 3.4) above C's, as a ≈ 0.8 % misfire rate per corrected block would produce — the one
  feed-forward-specific anomaly of the run, at the size where the population cost also exceeds the model.
- **Cost of real feed-forward in the bound**: F_pop −0.041 ± 0.014 (n = 8) and −0.049 ± 0.016 (n = 16) against the
  model's −0.053 and −0.075 (−0.005 and −0.006 at zero latency); at n ≥ 32 the bounds are at the floor and B − C there
  carries no information.
- **Cost of mid-circuit readout + reset (C − A)**: −0.244 ± 0.012 at n = 8, where the model says −0.145 (the fake_fez
  pre-registration −0.13); −0.275 ± 0.015 at n = 16 (model −0.261, pre-registration −0.21).

**Ordering.** The model's ordering A > C > B held on the device. It is resolved (every gap > 2 SE) in F_TG at every n;
in F_pop at n = 8 and 16 (from n = 32 on C ≈ B at the floor); in mean ⟨ZZ⟩ at n = 16 … 100 (n = 8: A > C ≈ B); in P_Z
at n = 16, 32, 100 (n = 8, 64: A > C ≈ B); in ⟨X^⊗n⟩ at n = 8 (n = 16: A > C ≈ B; from 32 on all ≈ 0). Nowhere does a
dynamic arm overtake the ladder. The dynamic arms' mean ⟨ZZ⟩ stays flat with n (B 0.79–0.86, C 0.80–0.87) while the
ladder's falls from 0.933 to 0.851, so the population gap C − A narrows from −0.07 … −0.08 (n ≤ 32) to −0.026 ± 0.002
at n = 100 — still 3× the model's −0.009 — and the device's population crossover lies further out than the
homogeneous-chain forecast of §5.5 (C 128, B 192). Durations from the harness's ISA estimate: A 2.05 → 6.28 µs
(n = 8 → 100), C 5.33 µs at every n; B is not estimable (control flow), the model puts it at 6.38 µs.

**Honest reading.** The run confirms the pre-registered verdict — constant CZ depth bought nothing on this device; the
centre-out ladder beat both dynamic arms at every size and in every bound — and it measures the number the model had
to assume: an effective feed-forward latency of 0.97 ± 0.31 µs at n ≤ 16. It also shows that the calibration model was
optimistic for all three protocols (10–21 SE at n ≤ 32), so certified entanglement reached only the ladder at n = 8
instead of the forecast A ≤ 16, B and C at 8. The dynamic arms' extra shortfall sits in the generators whose sign is
carried by a mid-circuit outcome (≈ 3–7 % extra flips per fusion boundary), not in the reset — the part of a dynamic
circuit that the backend's calibration does not report — and at n ≥ 64 real feed-forward costs ≈ 1.5× the modelled
latency. All of this is read off stabilizer generators of states Stim prepares exactly at any size: it characterises
one device on one calibration day, not a computational capability.

## 6. Discussion & limitations

**What the device run certified (`ibm_fez`, §5.8).** (i) The dynamic-circuit machinery runs at scale: 49 mid-circuit
measurements, 49 resets and 49 `if_test`s on XORs of up to 25 outcomes in one circuit ran; the generators that do not
carry a mid-circuit outcome match the noise model (within-pair generators within 0.015 from n = 16 on), and the
no-frame control collapses as it must. The effective feed-forward latency is
0.97 ± 0.31 µs (n = 8, 16; coherence), conditional-gate misfires are undetectable up to n = 64, and at n = 100 a
contrast excess of 0.016 ± 0.005 and a population cost of feed-forward ≈ 1.5× the 1 µs model (post hoc) appear.
(ii) The calibration-level noise model does not predict GHZ preparation on this device within the shot noise: every
protocol is 10–21 SE below it at n ≤ 32. The ladder's shortfall is small and local (around qubits 11, 12, 18); the
dynamic arms' sits at the fusion boundaries, in the mid-circuit measurement step that the backend calibration does not
describe. (iii) Genuine multipartite entanglement from raw data only for the ladder at n = 8 (F_pop = 0.712
[0.697, 0.726]); the forecast was A at n ≤ 16 and B, C at n = 8.

**What it cannot certify.** Any computational advantage: every circuit is Clifford, Stim reproduces the ideal outcome
at n = 4 096 in about a minute and the noisy model at n = 100 in seconds. Nor entanglement beyond n = 8 from raw data
on this device (n ≥ 32 in the forecast): the two-setting bound is negative from n = 32 on because readout alone costs
≈ 3 Σ e_ro, and readout mitigation turns it into a model-dependent estimate. ⟨X^⊗n⟩ at n ≥ 64 was predicted below the
4 000-shot noise floor (on the device it is consistent with 0 from n = 32 on), so those X circuits are a null test
rather than a measurement of coherence. "A number nobody can check certifies nothing" (`docs/04` §2, artefact 12) does
not bite here — every number is checkable — but the converse holds: a number everyone can compute is a device
benchmark, not a result about GHZ states.

**Constant depth is not constant time, and on Heron it is not yet an advantage.** The dynamic preparation has CZ depth
3 at every n, but its wall clock (5.1–6.1 µs) is dominated by a 1.56 µs mid-circuit readout and a 1.58 µs reset during
which half the register idles in an entangled state. In the model the ladder is better at every size the device holds;
the dynamic arms overtake it only at n ≈ 64–192 on a homogeneous chain, where ⟨X^⊗n⟩ ≲ 10⁻² and nothing is
certifiable. Dropping the reset (outcome folded into the frame) is the largest single improvement and moves the
crossover onto the chip (C-frame beats the ladder at n = 100 in F_TG); dynamical decoupling helps the dynamic arms more
than the ladder but does not close the gap below n ≈ 100. Comparing against the depth-(n − 1) one-ended ladder would
have reversed the conclusion at n = 100 — the baseline choice is the result. The device confirmed the verdict (§5.8):
the ladder beat both dynamic arms at every size and in every bound, the dynamic arms' populations stayed flat with n
while the ladder's fell, and the measured price of the mid-circuit step (C − A in F_pop −0.244 ± 0.012 at n = 8 against
−0.145 modelled; the population gap at n = 100 3× the model's) puts the device's crossover further out than the
model's, not closer.

**Where the model can be wrong.** The feed-forward latency is an assumption (1 µs) — the device measures it; if the
controller serialises the `if_test`s, B degrades with n far faster than predicted (qiskit's DAG already serialises
them: its 2q depth for B is 28 at n = 100). Reset error is modelled as the readout error, measurement as a classical
flip; measurement-induced dephasing of neighbours, leakage, crosstalk and coherent errors are absent; idle noise is the
Pauli twirl of T1/T2 with the target's T2 (an echo T2; free evolution without DD may be worse). Readout errors are
symmetric in the model and asymmetric on the device (the `--full` calibration circuits measure them). The Aer
rehearsal agrees with the Stim model (|z| ≤ 2.1) but shares its calibration source, so the agreement says the two
approximations are consistent, not that the device will follow. On `ibm_fez` the model was wrong in the direction it
warned about, not everywhere it warned: the latency assumption held (0.97 ± 0.31 µs) and the effective latency does
not grow with n up to n = 32 (0.85 ± 0.14 µs from the populations), but at n = 64–100 feed-forward costs the populations
as much as 1.54 ± 0.09 µs of idle; the reset behaves as modelled (within-pair generators); the mid-circuit measurement
step costs ≈ 3–7 % extra flips per fusion boundary (misread outcomes or disturbance of the waiting neighbours — this job
cannot separate them); and a few qubits (11, 12, 18) are far worse than their calibration says. The pre-registration
and the rehearsal were 2.7–30 SE optimistic at n ≤ 64.

**Design choices that changed the forecast.** Dropping outlier couplers (the unpruned 129-qubit path crosses six
dead ones), choosing windows by Σ e_cz + Σ e_ro + Σ t/T2 instead of gate and readout error alone, and orienting each
window so that the measured half reads out better raised the model's B fidelity bound at n = 8 from 0.57 to 0.66 in
development. A device run that ignores calibration at build time would mostly measure its worst qubits.

**Limitations and what was skipped.** One calibration snapshot (fake_fez) for the forecast, one model, one rehearsal
seed; 300-shot rehearsals (SE 0.02–0.04 on F_pop). One device run on one calibration cycle (4 000 shots per circuit);
the `--full` extras (parity oscillations, readout-calibration circuits) were not run on the device, so F_po and the
asymmetric-readout mitigation exist only for the rehearsal. The record keeps calibration medians only; the per-qubit
snapshot used offline comes from experiment 39's record of the same cycle (it reproduces this record's model numbers
exactly). The optional 1-D cluster-state and W-state variants were not built: a 1-D cluster
state already has unitary depth 2 (nothing to gain from measurement), and a W state is not a stabilizer state (no exact
Stim referee). The toric-code-like state on heavy-hex and long-range CNOT/Bell-pair teleportation (the other halves of
Bäumer et al.) are natural follow-ups with the same machinery (`circuits.py` frames already carry Z components). No
dynamical decoupling or twirling is used in the job (not verified with dynamic circuits on a fake backend).

**Simulability, plainly.** Every quantity in this experiment is classically exact at every size; the experiment is a
benchmark of the device's mid-circuit measurement, reset, feed-forward and idle coherence against a calibrated model.

## 7. Reproduce

```bash
cd experiments/40-dynamic-circuit-long-range-entanglement
uv sync
uv run pytest -q                       # 123 tests, ≈ 15 s
uv run python scripts/analyse_hardware_record.py   # ≈ 40 s, offline: §5.8 tables + device figures from the ibm_fez record
uv run python run.py --quick           # ≈ 70 s: n ≤ 32 predictions, n = 8 rehearsal (writes results/ — use --out to keep the full run)
uv run python run.py                   # ≈ 13 min on a shared laptop, incl. both fake:fez rehearsals
uv run python scripts/hardware_run_ibm.py --backend fake:fez                       # dry run (no key)
uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit --shots 300  # local noisy rehearsal
```

Simulators used directly (qcore lacks them): Stim (feed-forward via `CX rec[-k]`, detector error models, MPP) and Aer's
`matrix_product_state` sampler for the rehearsal; qiskit builds the dynamic circuits (`if_test` on classical
expressions, which the qcore IR does not express). The hardware path is `qcore.hwjob` unchanged; see
`scripts/HARDWARE.md`.

## References

- E. Bäumer et al., *Efficient long-range entanglement using dynamic circuits*, PRX Quantum 5, 030339 (2024),
  arXiv:2308.13065.
- L. Piroli, G. Styliaris, J. I. Cirac, *Quantum circuits assisted by local operations and classical communication:
  transformations and phases of matter*, PRL 127, 220503 (2021), arXiv:2103.13367.
- N. Tantivasadakarn, R. Thorngren, A. Vishwanath, R. Verresen, *Long-range entanglement from measuring
  symmetry-protected topological phases*, arXiv:2112.01519.
- T.-C. Lu, L. A. Lessa, I. H. Kim, T. H. Hsieh, *Measurement as a shortcut to long-range entangled quantum matter*,
  PRX Quantum 3, 040337 (2022), arXiv:2206.13527.
- G. Tóth, O. Gühne, *Detecting genuine multipartite entanglement with two local measurements*, PRL 94, 060501 (2005).
- A. Omran et al., *Generation and manipulation of Schrödinger cat states in Rydberg atom arrays*, Science 365, 570
  (2019), arXiv:1905.05721.
- K. X. Wei et al., *Verifying multipartite entangled GHZ states via multiple quantum coherences*, PRA 101, 032343
  (2020), arXiv:1905.05720.
- G. J. Mooney, G. A. L. White, C. D. Hill, L. C. L. Hollenberg, *Generation and verification of 27-qubit
  Greenberger–Horne–Zeilinger states in a superconducting quantum computer*, J. Phys. Commun. 5, 095004 (2021),
  arXiv:2101.08946.
- C. Gidney, *Stim: a fast stabilizer circuit simulator*, Quantum 5, 497 (2021), arXiv:2103.02202.
- D. Gottesman, *The Heisenberg representation of quantum computers*, arXiv:quant-ph/9807006.
