# Qubit mapping and routing as a QUBO: one-hot quadratic-assignment layouts vs SABRE vs exact, with every layout routed by the same pass

**Abstract.** The initial-layout step of qubit mapping is a quadratic assignment problem, and "quantum for quantum compilers" proposals encode it as a one-hot QUBO for annealers and QAOA. We place 20 logical circuits (QAOA p = 1 MaxCut on 3-regular graphs, the kicked-Ising brickwork of experiment 38, random layered CX circuits; n = 8–20) on a 21-qubit heavy-hex patch, a 5 × 5 grid and a 21-qubit line, solve the 168–500-variable layout QUBO with simulated annealing (QAOA on ≤ 16-qubit instances), and route *every* layout — QUBO, SABRE's, exact, random, hill-climbing — with the same seeded SabreSwap pass, verifying each routed circuit by statevector up to the final permutation. Against qiskit's SABRE (best of 20 trials, 2 ms median) the best of 100 routed QUBO-SA reads needs 4.95 [3.13, 7.10] more SWAPs (95 % bootstrap CI over 60 instances; 4 wins, 43 losses) at 0.8 s, the lowest-energy read 11.0 [8.1, 14.5] more; the layout cost is only loosely aligned with routed SWAPs (Spearman 0.48 over random layouts, 0.44 in the lowest-cost quartile), SABRE's own layouts score 1.19× worse on it yet route better, and the MILP-certified layout-cost optimum routes worse than SABRE on every non-trivial certified instance. On 18 tiny instances where breadth-first search gives the exact joint layout-and-routing optimum, SABRE is optimal on 16; the layout-cost optimum misses it on 8 even with exact routing, and the penalty weight that lets SA work (0.3 × the provably safe bound) makes the QUBO's exact minimum infeasible on 17 of 18. At laptop scale SABRE wins on every axis, and the QUBO's limitation is its objective, not its solver.

## 1. Background & gap

Every circuit that runs on a superconducting chip is first *mapped*: an initial layout π places the n logical qubits on n of the P physical qubits, and a router inserts SWAPs so that every two-qubit gate acts on a coupled pair. Finding the SWAP-minimal mapping is NP-hard (Siraichi et al., CGO 2018, "Qubit allocation"), so production compilers use heuristics: SABRE's forward–backward layout search with a look-ahead SWAP heuristic (Li, Ding & Xie, arXiv:1809.02573), its LightSABRE re-implementation that Qiskit ships today (Zou et al., arXiv:2409.08368; Javadi-Abhari et al., arXiv:2405.08810), noise-aware placement (Murali et al., arXiv:1901.11054), A*-based mapping (Zulehner, Paler & Wille, arXiv:1712.04722) and t|ket⟩'s routing (Cowtan et al., arXiv:1902.08091). Exact methods exist for small instances: SAT/SMT formulations with the minimal number of SWAPs (Wille, Burgholzer & Zulehner, arXiv:1907.02026) and integer programming over layouts and SWAP layers (Nannicini, Bishop, Günlük & Jurcevic, arXiv:2106.06446).

"Quantum for quantum compilers" proposals encode the *initial-layout* part as a QUBO — a one-hot quadratic assignment of logical to physical qubits whose cost is the interaction-weighted hop distance (Dury & Di Matteo, arXiv:2009.00140) — and hand it to an annealer or QAOA. Three things are usually not checked: (i) whether the distance-weighted layout cost (a static proxy) predicts the SWAP count that the router actually produces, (ii) whether the layout is then routed by the *same* router as the baseline's, so that layout quality is what is compared, and (iii) whether the QUBO's penalty weights leave its exact minimum feasible. This experiment does all three on the circuit families and topologies the repository's own hardware experiments (38–49, `ibm_fez` heavy-hex) use, with exact referees on both the proxy (HiGHS MILP, enumeration) and the real objective (breadth-first search over SWAP sequences).

## 2. Problem formulation

**Circuits** (`circuits.py`, seeded): QAOA p = 1 MaxCut on random 3-regular graphs (one RZZ per edge, seeded order); the kicked-Ising brickwork of experiment 38 (the circuit of Kim et al. 2023) on a 1-D chain (per step one RZZ(−π/2) layer per edge colour, then RX(0.8) on every qubit; 4 steps); random layered circuits (depth 5–10 drawn per instance, each layer random RY/RZ then CX on a uniformly random perfect matching). n ∈ {8, 12, 16, 20} logical qubits.

**Devices** (`couplings.py`): heavy-hex patch with 21 qubits (two hexagons, generator copied from experiment 38), 5 × 5 grid (25), line of 21; hop-distance matrix D. Tiny devices for the exact suite: line of 6, 2 × 3 ladder, the 7-qubit H-shaped Falcon (a heavy-hex fragment); for QAOA: line of 4, 2 × 2 ring, line of 5.

**Layout cost (the proxy).** With W_ij the number of two-qubit gates on {i, j} (or the time-weighted variant W^t_ij = Σ_g exp(−t_g / τ), t_g the gate's ASAP two-qubit layer, τ = half the number of layers),

  C(π) = Σ_{i<j} W_ij · D[π(i), π(j)],

a quadratic assignment problem (Koopmans & Beckmann 1957). C(π) − Σ W_ij is the SWAP count a router would need if every gate were routed from scratch and SWAPs were never shared.

**QUBO** (`qubo_layout.py`). x_{i,p} = 1 iff logical i sits on physical p (n·P binary variables: 168–500 here):

  E(x) = Σ_{i<j} W_ij Σ_{p≠q} D_pq x_ip x_jq + A Σ_i (1 − Σ_p x_ip)² + B Σ_p Σ_{i<j} x_ip x_jp.

"Each logical exactly once" is an equality (squared penalty, as in Lucas, arXiv:1302.5843); "each physical at most once" is the pairwise collision term, which is zero iff the column sum is ≤ 1 (no slack bits needed). **Penalty bound:** with A = B > max_i (Σ_j W_ij) · diam(D) every infeasible x has a strictly better feasible neighbour (drop a duplicate, move a colliding qubit to a free physical, place an unplaced one — each changes C by at most W_i · diam), so the global minimum is the QAP optimum. We call A = B = max_i W_i · diam + 1 the *safe* λ, and sweep λ = f · safe.

**Real objective.** The SWAP count after routing with a fixed router; secondary: two-qubit gates after routing (SWAP = 3 CX) and two-qubit depth (SWAP = 3 layers). No commutation rules are used anywhere (RZZs are kept in circuit order), so every method sees the same dependency DAG.

## 3. Method

- **Common router** (`routing.py:Router`): qiskit 2.6 `SabreSwap(heuristic="decay", seed=11, trials=4)` applied to the logical circuit placed by the layout. *Every* layout — QUBO, QAOA, SABRE's own, exact, random, greedy, hill-climbing — goes through this pass. Equivalence check (`equivalence_fidelity`, tested at ≤ 12 physical qubits): simulate a random product state through the logical circuit (n qubits) and through the routed circuit (P qubits, same prefix on the layout's qubits) with qcore's `numpy` backend and compare with the logical state placed at the final positions; final positions are taken from qiskit's `final_layout` *and* independently by following every SWAP. (This check caught a real bug: a reused `SabreSwap` instance composes its `final_layout` with the previous call's.)
- **SABRE baseline** (`sabre_full`): qiskit `SabreLayout` (4 forward–backward iterations, 20 layout trials × 20 swap trials = best of k = 20; and k = 1), its native routed circuit, wall-clock measured; its layout is also re-routed by the common router.
- **QUBO + SA**: dwave-neal, R = 100 reads × 1 000 sweeps, seeded per instance (the same sampler and BQM as qcore's `QUBO.solve_sa`, which returns only the best read; the audit needs all of them). Each read is decoded (raw feasibility), repaired by an objective-blind maximum-overlap Hungarian assignment (`linear_sum_assignment` on −x), and routed. Reported: the lowest-energy read (what a sampler returns, 1 routing) and the best routed of the R reads (R routings). Three QUBOs: count weights at the calibrated λ, time weights at the calibrated λ, count weights at the safe λ.
- **λ calibration**: on separate instances (seed + 1 000, n = 12, three families × three devices) SA at f ∈ {0.05, 0.1, 0.2, 0.3, 0.5, 1}; the f with the best mean best-repaired layout cost is used everywhere.
- **QAOA** (`qaoa.py`, ≤ 16 qubits: 4 logical × 4 physical, 3 × 5; a kicked chain on the line of 4, random layered circuits on the 2 × 2 ring, the line of 5 and the line of 4): p ∈ {1, 2}, COBYLA ≤ 80, 2 000 shots on qcore's `aer` statevector, from |+⟩ or warm-started (Egger et al., arXiv:2009.10095; c = 0.9 on the greedy layout's bits, 0.1 elsewhere), linear-ramp initial angles (Sack & Serbyn, arXiv:2101.05742), H normalised to max |coefficient| 1; at the safe and the calibrated λ.
- **Classical layout baselines**: SA over permutations directly on C(π) (`qap_anneal`; 8 restarts × 1 000·P swap moves, O(P) deltas — the "local search on the same objective" control for the penalty landscape), and a greedy placement (heaviest logical on the most central qubit, then max-attachment / min-added-cost).
- **Exact** (`exact.py`): the layout-cost optimum by HiGHS (`scipy.optimize.milp`) on an Adams–Johnson (RLT-1) linearisation restricted to interacting pairs, for every n = 8 instance and every kicked-Ising chain, stopping at 3 000 branch-and-bound nodes or 40 s (status, incumbent, dual bound and node count recorded; only certified optima are used as the "exact" arm); the exact minimum of the QUBO itself by a second MILP (y_ij ≥ x_i + x_j − 1, exact because all off-diagonal coefficients are ≥ 0) on the tiny suite; enumeration of all P!/(P − n)! layouts on tiny devices; and **SWAP-minimal routing** by breadth-first search over (positions of unfinished logical qubits, per-wire gate progress), executing every executable gate after each SWAP, from a fixed layout, from a set of layouts (minimum over the set in one multi-source search) or from all layouts at once (the jointly optimal mapping). BFS solutions are turned back into circuits (`realise_path`) and checked for equivalence in the tests.
- **Controls** (seeded per instance by a hash of seed, circuit and device): R uniformly random layouts through the common router (best of R = the equal-budget control for "best of R reads"), and first-improvement hill climbing on the *routed SWAP count* (swap two entries of the layout permutation, sideways moves accepted) with exactly R router evaluations, started from the first random layout. For QAOA: the warm-start product state sampled without any circuit, and 2 000 uniformly random bitstrings, both through the same decode / lowest-energy pick / repair / router.
- **Proxy-vs-real audit**: Spearman ρ between C(π) and the routed SWAP count over every layout an instance produced (100 SA reads, 100 random layouts, the 100-step hill-climbing trace), over the random layouts alone, the SA reads alone and the lowest-cost quartile; the SWAP count of the best-cost layout found (mean over all arms that attain it, so ties are not cherry-picked) against SABRE. On the tiny devices: ρ against the common router over *all* layouts and against the exact SWAP count on a 60-layout sample (up to 20 cost-optimal layouts plus random ones), and the exact SWAP count of the best of *all* cost-optimal layouts.
- **Router noise floor**: the SABRE layout, the best QUBO-SA layout and the best random layout re-routed under 8 router seeds.

## 4. Experimental setup

| item                 | value                                                                                                                                                                                                         |
|----------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| circuits             | per n ∈ {8, 12, 16, 20}: 2 QAOA graphs, 1 kicked-Ising chain (4 steps), 2 random layered circuits (depth drawn from 5–10; 5–8 realised) → 20 circuits; 12–30 / 28–76 / 24–70 two-qubit gates                  |
| devices              | heavy-hex 21, grid 5 × 5, line 21 → 60 instances                                                                                                                                                              |
| layout QUBO          | n·P = 168–500 binary variables; λ = 0.3 × safe (calibrated, §5.1); time-weighted τ = T/2; safe λ as a third QUBO                                                                                              |
| SA                   | dwave-neal, R = 100 reads × 1 000 sweeps, seed = hash(seed, circuit, device)                                                                                                                                  |
| common router        | SabreSwap, `decay` heuristic, 4 trials, seed 11; noise floor from 8 router seeds on 3 layouts per instance                                                                                                    |
| SABRE                | SabreLayout, 4 forward–backward iterations, 20 layout × 20 swap trials (k = 20) and k = 1                                                                                                                     |
| classical layout     | perm-SA 8 restarts × 1 000·P moves; greedy                                                                                                                                                                    |
| exact, main suite    | HiGHS MILP for all n = 8 instances and all chains; stops at 3 000 nodes or 40 s                                                                                                                               |
| controls             | 100 uniform random layouts; hill climbing with 100 router evaluations (≈ 510 router calls per instance in total)                                                                                              |
| tiny exact suite     | line 6, ladder 2 × 3, Falcon-7; n = 6: 2 QAOA, 1 kicked chain (3 steps), 3 random (depth 5–8) → 18 instances; all 720 / 5 040 layouts routed; BFS exact on 60 sampled layouts and on all cost-optimal layouts |
| QAOA suite           | 4 instances of 15–16 qubits, p ≤ 2, COBYLA ≤ 80, 2 000 shots, qcore `aer` statevector, safe and calibrated λ                                                                                                  |
| statistics           | 95 % bootstrap CIs (`qcore.stats.bootstrap_ci`, 2 000 resamples) over instances, paired against SABRE                                                                                                         |
| seeds / backend      | `--seed 0`; backend `aer` (QAOA and nothing else needs a simulator; routing checks use qcore `numpy`)                                                                                                         |
| software             | Python 3.13, qiskit 2.6.1 (SabreLayout / SabreSwap are used as passes: the routing baseline *is* qiskit), qiskit-aer 0.18.2, dwave-neal, scipy 1.18.1 (HiGHS)                                                 |
| hardware, wall-clock | Apple Silicon laptop, no GPU, other agents running (load average 15–56): full run 763 s (calibration 41 s, main 494 s, tiny 84 s, QAOA 59 s); `--quick` 15–36 s; `pytest` 21–40 s                             |

## 5. Results

All numbers below are printed from `results/results.json` by `scripts/readme_tables.py`. Δ is the per-instance SWAP difference to SABRE k = 20, mean and 95 % bootstrap CI over instances; W/T/L counts instances where the arm needs fewer / equal / more SWAPs than SABRE.

### 5.1 Penalty calibration: the λ that SA likes makes the encoding wrong

Calibration instances (separate seeds, n = 12, 3 families × 3 devices); "ratio" = best-known layout cost / cost of the repaired read; "infeasible read below best layout" = some infeasible read has lower QUBO energy than the best layout found by any method (evidence that the QUBO's global minimum is infeasible); "certified" = below the trivial lower bound Σ W, which proves it.

| λ / safe bound | raw reads feasible | lowest-energy read feasible | best repaired (ratio) | mean repaired (ratio) | infeasible read below best layout | infeasible optimum certified |
|----------------|--------------------|-----------------------------|-----------------------|-----------------------|-----------------------------------|------------------------------|
| 0.05           | 0.00               | 0.00                        | 0.607                 | 0.375                 | 0.89                              | 0.67                         |
| 0.1            | 0.01               | 0.11                        | 0.706                 | 0.406                 | 0.78                              | 0.33                         |
| 0.2            | 0.17               | 0.33                        | 0.943                 | 0.621                 | 0.67                              | 0.00                         |
| 0.3            | 0.79               | 0.89                        | 0.945                 | 0.772                 | 0.11                              | 0.00                         |
| 0.5            | 1.00               | 1.00                        | 0.790                 | 0.622                 | 0.00                              | 0.00                         |
| 1.0            | 1.00               | 1.00                        | 0.643                 | 0.449                 | 0.00                              | 0.00                         |

![lambda sweep](results/lambda_sweep.png)

λ = 0.3 × safe gives the best layouts and is used everywhere. At that λ the exact QUBO minimum (MILP on the QUBO itself, §3) is infeasible on 17 of the 18 tiny instances and the ground state of 3 of the 4 QAOA Hamiltonians is infeasible; at the safe λ it is feasible on all of them, as the bound guarantees. In the main suite the reads' feasibility collapses with size:

| n  | QUBO  | qubits | raw reads feasible | lowest-E read feasible | inst. with a feasible read | best raw-feasible − best repaired SWAPs | best repaired layout cost | infeasible read < best layout | infeasible optimum certified | SA time |
|----|-------|--------|--------------------|------------------------|----------------------------|-----------------------------------------|---------------------------|-------------------------------|------------------------------|---------|
| 8  | count | 179    | 0.96 [0.91, 1.00]  | 1.00                   | 15                         | +0.0 [+0.0, +0.0]                       | 34.9                      | 0.00                          | 0.00                         | 407 ms  |
| 8  | time  | 179    | 0.99 [0.98, 1.00]  | 1.00                   | 15                         | +0.0 [+0.0, +0.0]                       | 34.5                      | 0.00                          | 0.00                         | 379 ms  |
| 8  | safe  | 179    | 1.00 [1.00, 1.00]  | 1.00                   | 15                         | +0.0 [+0.0, +0.0]                       | 50.0                      | 0.00                          | 0.00                         | 363 ms  |
| 12 | count | 268    | 0.84 [0.72, 0.93]  | 0.93                   | 15                         | +0.0 [+0.0, +0.0]                       | 49.1                      | 0.07                          | 0.00                         | 638 ms  |
| 12 | time  | 268    | 0.93 [0.86, 0.98]  | 1.00                   | 15                         | +0.0 [+0.0, +0.0]                       | 50.3                      | 0.00                          | 0.00                         | 590 ms  |
| 12 | safe  | 268    | 1.00 [1.00, 1.00]  | 1.00                   | 15                         | +0.0 [+0.0, +0.0]                       | 72.9                      | 0.00                          | 0.00                         | 590 ms  |
| 16 | count | 357    | 0.43 [0.25, 0.61]  | 0.47                   | 13                         | +1.1 [+0.2, +2.2]                       | 93.8                      | 0.33                          | 0.00                         | 911 ms  |
| 16 | time  | 357    | 0.65 [0.47, 0.81]  | 0.73                   | 14                         | +0.6 [+0.0, +1.4]                       | 96.7                      | 0.13                          | 0.00                         | 870 ms  |
| 16 | safe  | 357    | 1.00 [1.00, 1.00]  | 1.00                   | 15                         | +0.0 [+0.0, +0.0]                       | 134.9                     | 0.00                          | 0.00                         | 845 ms  |
| 20 | count | 447    | 0.20 [0.08, 0.33]  | 0.40                   | 10                         | +1.0 [+0.2, +1.9]                       | 120.2                     | 0.27                          | 0.00                         | 1216 ms |
| 20 | time  | 447    | 0.41 [0.24, 0.58]  | 0.73                   | 14                         | +2.2 [+0.0, +4.5]                       | 123.0                     | 0.27                          | 0.00                         | 1172 ms |
| 20 | safe  | 447    | 1.00 [1.00, 1.00]  | 1.00                   | 15                         | +0.0 [+0.0, +0.0]                       | 166.4                     | 0.00                          | 0.00                         | 1126 ms |

At n ≥ 16 a quarter to a third of the instances have an infeasible read below the best layout anyone found, most reads need the max-overlap repair, and the best raw-feasible read routes 0.6–2.2 SWAPs worse than the best repaired one (where any read is feasible at all). The safe λ is always feasible and always worse: its best repaired layout costs 1.4–1.5× more.

### 5.2 Main comparison: every layout through the same router

| arm                                              | inst. | mean SWAPs | Δ SWAPs vs SABRE k = 20 [95 % CI] | W/T/L vs SABRE | Δ vs SABRE layout + common router | layout cost / best found | 2q gates | 2q depth | median time |
|--------------------------------------------------|-------|------------|-----------------------------------|----------------|-----------------------------------|--------------------------|----------|----------|-------------|
| SABRE k = 20 (native layout + routing)           | 60    | 24.3       | +0.00 [+0.00, +0.00]              | 0/60/0         | -1.1 [-1.8, -0.6]                 | 1.19 [1.16, 1.23]        | 110      | 34       | 2 ms        |
| SABRE k = 1                                      | 60    | 27.7       | +3.43 [+2.08, +5.00]              | 4/21/35        | +2.3 [+1.2, +3.6]                 | 1.23 [1.18, 1.27]        | 120      | 38       | 1 ms        |
| SABRE layout + common router                     | 60    | 25.4       | +1.13 [+0.60, +1.75]              | 1/38/21        | +0.0 [+0.0, +0.0]                 | 1.19 [1.16, 1.23]        | 113      | 34       | 3 ms        |
| QUBO-SA, best of R reads                         | 60    | 29.2       | +4.95 [+3.13, +7.10]              | 4/13/43        | +3.8 [+2.2, +5.8]                 | 1.16 [1.11, 1.22]        | 124      | 41       | 791 ms      |
| QUBO-SA, lowest-energy read                      | 60    | 35.3       | +11.00 [+8.08, +14.53]            | 0/5/55         | +9.9 [+7.2, +13.2]                | 1.11 [1.07, 1.15]        | 143      | 49       | 762 ms      |
| QUBO-SA time-weighted, best of R                 | 60    | 27.9       | +3.62 [+2.22, +5.22]              | 8/11/41        | +2.5 [+1.1, +4.1]                 | 1.24 [1.19, 1.30]        | 120      | 40       | 735 ms      |
| QUBO-SA time-weighted, lowest energy             | 60    | 32.0       | +7.70 [+5.62, +10.12]             | 4/4/52         | +6.6 [+4.6, +8.7]                 | 1.15 [1.12, 1.19]        | 133      | 46       | 706 ms      |
| QUBO-SA safe λ, best of R                        | 60    | 41.3       | +16.97 [+14.20, +19.88]           | 0/0/60         | +15.8 [+13.1, +18.7]              | 1.86 [1.69, 2.07]        | 160      | 53       | 723 ms      |
| perm-SA on layout cost, best cost                | 60    | 31.9       | +7.58 [+4.95, +11.05]             | 2/13/45        | +6.5 [+4.0, +9.7]                 | 1.00 [1.00, 1.00]        | 132      | 43       | 591 ms      |
| perm-SA, best of 8 restarts routed               | 60    | 29.1       | +4.83 [+2.68, +7.52]              | 6/15/39        | +3.7 [+1.7, +6.2]                 | 1.01 [1.00, 1.01]        | 124      | 39       | 594 ms      |
| exact layout-cost optimum (MILP, n = 8 + chains) | 22    | 5.2        | +1.68 [+0.86, +2.55]              | 0/12/10        | +1.6 [+0.8, +2.5]                 | 1.00 [1.00, 1.00]        | 52       | 17       | 2456 ms     |
| greedy layout                                    | 60    | 43.6       | +19.27 [+14.20, +24.80]           | 0/5/55         | +18.1 [+13.2, +23.5]              | 1.17 [1.13, 1.22]        | 167      | 57       | 1 ms        |
| random layouts, best of R                        | 60    | 50.2       | +25.95 [+21.83, +30.38]           | 0/0/60         | +24.8 [+20.7, +29.4]              | 2.49 [2.21, 2.80]        | 187      | 61       | 59 ms       |
| hill climb on routed SWAPs (R evals)             | 60    | 39.8       | +15.52 [+12.55, +18.78]           | 0/0/60         | +14.4 [+11.6, +17.5]              | 2.02 [1.80, 2.30]        | 156      | 50       | 57 ms       |

"Δ vs SABRE layout + common router" is the like-for-like comparison: SABRE's layout routed by the same SabreSwap pass as every other layout (that pass costs 1.1 [0.6, 1.8] SWAPs more than SABRE's own 20-trial routing). "layout cost / best found" is the arm's QUBO objective relative to the best layout cost any method found on that instance; perm-SA attains the best cost on every instance (and the MILP optimum wherever it is certified).

By device and family (mean SWAPs, Δ vs SABRE with 95 % CI):

| arm                                              | heavyhex21                  | grid5x5                     | line21                      |
|--------------------------------------------------|-----------------------------|-----------------------------|-----------------------------|
| SABRE k = 20 (native layout + routing)           | 23.4 (+0.0 [+0.0, +0.0])    | 12.3 (+0.0 [+0.0, +0.0])    | 37.2 (+0.0 [+0.0, +0.0])    |
| SABRE k = 1                                      | 26.9 (+3.5 [+1.4, +6.2])    | 15.1 (+2.8 [+1.4, +4.3])    | 41.2 (+4.0 [+1.2, +7.8])    |
| QUBO-SA, best of R reads                         | 26.8 (+3.4 [+1.4, +5.8])    | 13.3 (+1.1 [+0.3, +1.8])    | 47.6 (+10.4 [+6.3, +15.2])  |
| QUBO-SA, lowest-energy read                      | 34.4 (+10.9 [+6.4, +16.3])  | 16.6 (+4.3 [+3.0, +5.7])    | 55.0 (+17.8 [+11.4, +24.9]) |
| QUBO-SA time-weighted, best of R                 | 25.9 (+2.5 [+0.9, +4.8])    | 12.8 (+0.5 [-0.6, +1.5])    | 45.0 (+7.8 [+4.8, +11.6])   |
| perm-SA on layout cost, best cost                | 29.6 (+6.2 [+3.5, +9.5])    | 14.8 (+2.5 [+0.7, +4.8])    | 51.1 (+13.9 [+7.3, +22.4])  |
| exact layout-cost optimum (MILP, n = 8 + chains) | 6.0 (+2.0 [+0.6, +3.6])     | 3.2 (+1.0 [+0.2, +1.8])     | 6.7 (+2.1 [+0.7, +3.6])     |
| greedy layout                                    | 38.7 (+15.3 [+9.9, +21.4])  | 18.8 (+6.5 [+5.0, +8.1])    | 73.2 (+36.0 [+23.5, +48.5]) |
| random layouts, best of R                        | 46.1 (+22.8 [+17.9, +27.9]) | 26.2 (+13.9 [+11.3, +16.8]) | 78.3 (+41.1 [+32.8, +50.4]) |
| hill climb on routed SWAPs (R evals)             | 36.2 (+12.8 [+9.1, +16.8])  | 22.0 (+9.7 [+7.2, +12.2])   | 61.2 (+24.0 [+17.3, +31.1]) |

| arm                                              | kicked_ising                | qaoa                        | random                      |
|--------------------------------------------------|-----------------------------|-----------------------------|-----------------------------|
| SABRE k = 20 (native layout + routing)           | 0.0 (+0.0 [+0.0, +0.0])     | 15.8 (+0.0 [+0.0, +0.0])    | 45.0 (+0.0 [+0.0, +0.0])    |
| SABRE k = 1                                      | 0.3 (+0.3 [+0.0, +1.0])     | 18.0 (+2.2 [+1.4, +3.1])    | 51.2 (+6.2 [+3.1, +9.4])    |
| QUBO-SA, best of R reads                         | 4.1 (+4.1 [+1.9, +6.8])     | 19.0 (+3.2 [+1.6, +5.0])    | 52.1 (+7.1 [+3.4, +11.5])   |
| QUBO-SA, lowest-energy read                      | 8.0 (+8.0 [+3.9, +12.4])    | 24.9 (+9.2 [+5.7, +13.2])   | 59.3 (+14.3 [+8.5, +21.0])  |
| QUBO-SA time-weighted, best of R                 | 4.1 (+4.1 [+1.4, +7.3])     | 19.9 (+4.2 [+2.8, +5.7])    | 47.8 (+2.8 [+0.1, +6.1])    |
| perm-SA on layout cost, best cost                | 0.0 (+0.0 [+0.0, +0.0])     | 21.8 (+6.0 [+3.9, +8.6])    | 58.0 (+13.0 [+7.1, +19.5])  |
| exact layout-cost optimum (MILP, n = 8 + chains) | 0.0 (+0.0 [+0.0, +0.0])     | 9.8 (+3.7 [+2.3, +4.8])     | 14.0 (+3.8 [+2.5, +5.0])    |
| greedy layout                                    | 14.2 (+14.2 [+2.8, +28.2])  | 34.1 (+18.4 [+11.4, +26.5]) | 67.7 (+22.7 [+13.7, +32.4]) |
| random layouts, best of R                        | 39.5 (+39.5 [+25.7, +54.1]) | 36.9 (+21.2 [+16.3, +26.4]) | 69.0 (+24.0 [+18.6, +29.5]) |
| hill climb on routed SWAPs (R evals)             | 18.5 (+18.5 [+9.7, +28.9])  | 28.5 (+12.8 [+9.7, +15.7])  | 61.8 (+16.8 [+11.9, +22.3]) |

| n  | SABRE k = 20 (native layout + routing) | QUBO-SA, best of R reads | QUBO-SA, lowest-energy read | QUBO-SA time-weighted, best of R | perm-SA on layout cost, best cost | random layouts, best of R | hill climb on routed SWAPs (R evals) | SABRE time | QUBO-SA time |
|----|----------------------------------------|--------------------------|-----------------------------|----------------------------------|-----------------------------------|---------------------------|--------------------------------------|------------|--------------|
| 8  | 6.9                                    | 8.2                      | 11.5                        | 7.7                              | 9.2                               | 19.4                      | 11.3                                 | 2 ms       | 445 ms       |
| 12 | 13.8                                   | 15.3                     | 18.1                        | 15.9                             | 18.9                              | 36.7                      | 25.4                                 | 2 ms       | 670 ms       |
| 16 | 33.9                                   | 40.1                     | 47.1                        | 37.4                             | 43.7                              | 64.1                      | 53.1                                 | 2 ms       | 952 ms       |
| 20 | 42.6                                   | 53.4                     | 64.4                        | 50.6                             | 55.7                              | 80.8                      | 69.5                                 | 3 ms       | 1310 ms      |

![SWAPs vs n](results/swaps_vs_n.png)

![time vs n](results/time_vs_n.png)

No arm beats SABRE k = 20 on any device or family mean, and SABRE takes 2–3 ms median per instance (≤ 10 ms). The closest QUBO arm, time-weighted best of 100 reads, is level with SABRE only on the grid (+0.5 [−0.6, +1.5]) and beats it on 8 of 60 instances (7 of them random circuits, by 1–5 SWAPs) at 200–500× the time. The gap grows with n (best-of-100 count QUBO +1.3 SWAPs at n = 8, +10.8 at n = 20). The line is the hardest device for every layout method (the QUBO's +10.4 is a 28 % excess there) and the grid the easiest. On the kicked-Ising chains SABRE, perm-SA and the MILP find a zero-SWAP embedding on 12 of 12 instances; QUBO-SA does on 3 of 12 (penalty landscape, below).

### 5.3 Proxy-vs-real audit

Spearman ρ between the layout cost (count weights unless stated) and the routed SWAP count, mean over instances with 95 % CI; "best-cost layout" = SWAPs of the layout(s) with the lowest layout cost any arm found (mean over all arms that attain it).

| group        | ρ random layouts  | ρ all layouts     | ρ SA reads        | ρ lowest-cost quartile | ρ quartile (time-weighted) | best-cost layout − SABRE SWAPs | best-cost layout ≤ SABRE |
|--------------|-------------------|-------------------|-------------------|------------------------|----------------------------|--------------------------------|--------------------------|
| overall      | 0.48 [0.44, 0.51] | 0.83 [0.79, 0.86] | 0.55 [0.52, 0.58] | 0.44 [0.41, 0.47]      | 0.56 [0.53, 0.58]          | +6.9 [+4.4, +10.3]             | 0.25                     |
| heavyhex21   | 0.40 [0.35, 0.46] | 0.78 [0.72, 0.84] | 0.60 [0.54, 0.65] | 0.45 [0.38, 0.52]      | 0.56 [0.51, 0.61]          | +5.6 [+3.0, +8.7]              | 0.20                     |
| grid5x5      | 0.55 [0.48, 0.62] | 0.89 [0.87, 0.91] | 0.55 [0.50, 0.60] | 0.44 [0.38, 0.50]      | 0.56 [0.52, 0.60]          | +2.1 [+0.5, +3.9]              | 0.35                     |
| line21       | 0.48 [0.43, 0.53] | 0.80 [0.72, 0.87] | 0.51 [0.45, 0.56] | 0.43 [0.38, 0.47]      | 0.55 [0.51, 0.60]          | +13.1 [+6.8, +21.4]            | 0.20                     |
| kicked_ising | 0.33 [0.27, 0.40] | 0.79 [0.74, 0.84] | 0.63 [0.59, 0.67] | 0.53 [0.48, 0.59]      | 0.50 [0.46, 0.55]          | +0.0 [+0.0, +0.0]              | 1.00                     |
| qaoa         | 0.56 [0.51, 0.61] | 0.90 [0.88, 0.92] | 0.56 [0.50, 0.61] | 0.42 [0.37, 0.47]      | 0.61 [0.57, 0.65]          | +5.3 [+3.4, +7.6]              | 0.08                     |
| random       | 0.47 [0.42, 0.52] | 0.77 [0.69, 0.84] | 0.50 [0.46, 0.56] | 0.41 [0.36, 0.47]      | 0.53 [0.49, 0.57]          | +12.0 [+6.3, +18.3]            | 0.04                     |

![proxy vs swaps](results/proxy_vs_swaps.png)

Over all layouts the correlation looks strong (0.83) because it is dominated by the separation between random layouts and annealed ones (docs/04 artefact 3). Among random layouts it is 0.48, and where it matters — the lowest-cost quartile, where a solver's answers live — 0.44 (0.56 with time weights). SABRE's layouts have 1.19 [1.16, 1.23]× the best layout cost and still route best. The best-cost layout needs 6.9 [4.4, 10.3] more SWAPs than SABRE and is no worse than SABRE on 25 % of instances: the 12 chains, where cost = Σ W means an embedding, plus 2 of 24 QAOA and 1 of 24 random circuits.

### 5.4 Exact references

**Layout-cost optimum (HiGHS).** Non-trivial n = 8 instances (all 12 chains are certified in ≤ 3 s, cost = Σ W, 0 SWAPs):

| device     | circuit            | MILP vars | certified | MILP cost | dual bound | Σw | nodes | perm-SA cost | QUBO-SA cost | time   | routed SWAPs | SABRE SWAPs |
|------------|--------------------|-----------|-----------|-----------|------------|----|-------|--------------|--------------|--------|--------------|-------------|
| heavyhex21 | qaoa_n8_s3257      | 5208      | yes       | 23        | 23.0       | 12 | 667   | 23           | 23           | 13.8 s | 13           | 8           |
| heavyhex21 | qaoa_n8_s8600      | 5208      | yes       | 20        | 20.0       | 12 | 39    | 20           | 20           | 9.5 s  | 10           | 6           |
| heavyhex21 | random_n8_d8_s4501 | 8148      | no        | 58        | 47.5       | 32 | 1175  | 58           | 58           | 40.0 s | –            | 13          |
| heavyhex21 | random_n8_d6_s9490 | 6468      | yes       | 46        | 46.0       | 24 | 1792  | 46           | 46           | 35.9 s | 19           | 14          |
| grid5x5    | qaoa_n8_s3257      | 7400      | yes       | 16        | 16.0       | 12 | 47    | 16           | 16           | 8.6 s  | 6            | 4           |
| grid5x5    | qaoa_n8_s8600      | 7400      | yes       | 16        | 16.0       | 12 | 35    | 16           | 16           | 9.1 s  | 3            | 2           |
| grid5x5    | random_n8_d8_s4501 | 11600     | yes       | 44        | 44.0       | 32 | 621   | 44           | 46           | 37.7 s | 7            | 5           |
| grid5x5    | random_n8_d6_s9490 | 9200      | yes       | 34        | 34.0       | 24 | 1615  | 34           | 34           | 39.8 s | 10           | 7           |
| line21     | qaoa_n8_s3257      | 5208      | yes       | 26        | 26.0       | 12 | 1222  | 26           | 26           | 16.8 s | 14           | 9           |
| line21     | qaoa_n8_s8600      | 5208      | yes       | 22        | 22.0       | 12 | 273   | 22           | 22           | 11.0 s | 13           | 8           |
| line21     | random_n8_d8_s4501 | 8148      | no        | 60        | 55.3       | 32 | 1236  | 60           | 64           | 40.0 s | –            | 13          |
| line21     | random_n8_d6_s9490 | 6468      | yes       | 48        | 48.0       | 24 | 1262  | 48           | 52           | 22.8 s | 20           | 15          |

All 10 non-trivial certified optima route worse than SABRE — +3.7 [2.8, 4.6] SWAPs, +3.5 [2.4, 4.5] against SABRE's layout through the common router — although SABRE's layouts cost 1.14 [1.08, 1.22]× the optimum. Certified solves take 9–17 s on the QAOA circuits (35–1 222 nodes) and 23–40 s on the random ones (621–1 792 nodes); the two depth-8 random circuits on heavy-hex and line stop at the 40 s limit with an 8–18 % gap (incumbent = perm-SA's cost on both). Because the random-circuit solves sit at the time limit, which of them certify depends on machine speed. Beyond n = 8 only the chains are solved (embeddings, ≤ 3 s).

**Tiny devices: exact joint layout + routing optimum.** n = 6 logical qubits; "cost-optimal layouts" = all layouts minimising the layout cost (enumerated), routed by SabreSwap (range over them) and exactly (best over all of them, one multi-source BFS); "best layout + SabreSwap" = best over all 720 / 5 040 layouts.

| device  | circuit            | 2q | exact | SABRE | cost-optimal layouts | + SabreSwap | + exact routing (best) | best layout + SabreSwap | QUBO-SA | random | HC | ρ(cost, exact) | QUBO min feasible (tuned λ) |
|---------|--------------------|----|-------|-------|----------------------|-------------|------------------------|-------------------------|---------|--------|----|----------------|-----------------------------|
| line6   | qaoa_n6_s9005      | 9  | 6     | 6     | 72                   | 7–13        | 7                      | 6                       | 6       | 6      | 6  | 0.14           | no                          |
| line6   | qaoa_n6_s9957      | 9  | 5     | 5     | 72                   | 6–13        | 6                      | 5                       | 5       | 6      | 5  | 0.29           | no                          |
| line6   | kicked_n6_k3       | 15 | 0     | 0     | 2                    | 0–0         | 0                      | 0                       | 0       | 0      | 0  | 0.60           | yes                         |
| line6   | random_n6_d5_s353  | 15 | 6     | 6     | 16                   | 6–11        | 6                      | 6                       | 7       | 6      | 6  | 0.80           | no                          |
| line6   | random_n6_d6_s7036 | 18 | 10    | 11    | 32                   | 12–15       | 10                     | 11                      | 11      | 11     | 11 | 0.57           | no                          |
| line6   | random_n6_d7_s3312 | 21 | 10    | 10    | 8                    | 11–13       | 11                     | 10                      | 10      | 10     | 10 | 0.58           | no                          |
| grid2x3 | qaoa_n6_s9005      | 9  | 2     | 2     | 12                   | 2–3         | 2                      | 2                       | 2       | 2      | 2  | 0.71           | no                          |
| grid2x3 | qaoa_n6_s9957      | 9  | 2     | 2     | 12                   | 2–4         | 2                      | 2                       | 2       | 2      | 2  | 0.59           | no                          |
| grid2x3 | kicked_n6_k3       | 15 | 0     | 0     | 16                   | 0–0         | 0                      | 0                       | 0       | 0      | 0  | 0.83           | no                          |
| grid2x3 | random_n6_d5_s353  | 15 | 2     | 2     | 24                   | 2–6         | 2                      | 2                       | 2       | 2      | 2  | 0.73           | no                          |
| grid2x3 | random_n6_d6_s7036 | 18 | 3     | 4     | 16                   | 4–6         | 4                      | 4                       | 4       | 4      | 4  | 0.57           | no                          |
| grid2x3 | random_n6_d7_s3312 | 21 | 2     | 2     | 4                    | 6–6         | 5                      | 2                       | 3       | 3      | 2  | 0.34           | no                          |
| falcon7 | qaoa_n6_s9005      | 9  | 5     | 5     | 288                  | 6–10        | 6                      | 5                       | 6       | 6      | 5  | 0.46           | no                          |
| falcon7 | qaoa_n6_s9957      | 9  | 4     | 4     | 288                  | 5–10        | 5                      | 4                       | 5       | 5      | 5  | 0.46           | no                          |
| falcon7 | kicked_n6_k3       | 15 | 3     | 3     | 32                   | 3–4         | 3                      | 3                       | 3       | 4      | 3  | 0.87           | no                          |
| falcon7 | random_n6_d5_s353  | 15 | 6     | 6     | 48                   | 6–8         | 6                      | 6                       | 6       | 7      | 7  | 0.84           | no                          |
| falcon7 | random_n6_d6_s7036 | 18 | 8     | 8     | 96                   | 10–12       | 10                     | 8                       | 10      | 9      | 9  | 0.69           | no                          |
| falcon7 | random_n6_d7_s3312 | 21 | 9     | 9     | 96                   | 9–15        | 9                      | 9                       | 9       | 10     | 9  | 0.69           | no                          |

SABRE reaches the exact joint optimum on 16 of 18 instances (+0.11 [0.00, 0.28] SWAPs; one SWAP above it on two random circuits) in ≤ 17 ms; the BFS takes ≤ 0.9 s (≤ 8.7 × 10⁴ states) and the exact QUBO minimum ≤ 2 s. Routed by SabreSwap, cost-optimal layouts average +2.07 [1.45, 2.73] SWAPs over the optimum; routed *exactly*, the best of all cost-optimal layouts still misses the optimum on 8 of 18 instances (+0.61 [0.28, 1.00]; on the 2 × 3 ladder with the depth-7 random circuit, 5 SWAPs against 2). Over the sampled layouts ρ(layout cost, exact SWAPs) is 0.60 [0.50, 0.68] and ρ(SabreSwap SWAPs, exact SWAPs) 0.83 [0.79, 0.87]; only 6 of 18 SABRE layouts are cost-optimal (1.09× the optimum cost on average). With 100 tries everything is near-optimal at this size: QUBO-SA +0.44, random +0.56, hill climbing +0.28 SWAPs over the optimum.

![tiny exact](results/tiny_exact.png)

### 5.5 QAOA on the 15–16-qubit layout QUBOs

| instance                            | run             | P(feasible), safe λ | P(feasible), tuned λ | P(cost-optimal), safe λ | lowest-energy sample SWAPs (safe / tuned) | best of shots SWAPs | best layout SWAPs |
|-------------------------------------|-----------------|---------------------|----------------------|-------------------------|-------------------------------------------|---------------------|-------------------|
| kicked_n4_k3 / line4 (16 q)         | p1_uniform      | 0.017               | 0.004                | 0.003                   | 0 / 2                                     | 0                   | 0                 |
| kicked_n4_k3 / line4 (16 q)         | p2_uniform      | 0.018               | 0.004                | 0.002                   | 0 / 1                                     | 0                   | 0                 |
| kicked_n4_k3 / line4 (16 q)         | p1_warm         | 0.581               | 0.504                | 0.581                   | 0 / 1                                     | 0                   | 0                 |
| kicked_n4_k3 / line4 (16 q)         | p2_warm         | 0.686               | 0.551                | 0.685                   | 0 / 6                                     | 0                   | 0                 |
| kicked_n4_k3 / line4 (16 q)         | p0_warm_product | 0.183               | 0.183                | 0.183                   | 0 / 0                                     | 0                   | 0                 |
| kicked_n4_k3 / line4 (16 q)         | uniform_bits    | 0.000               | 0.000                | 0.000                   | 0 / 2                                     | 0                   | 0                 |
| random_n4_d5_s4046 / grid2x2 (16 q) | p1_uniform      | 0.013               | 0.002                | 0.004                   | 2 / 1                                     | 1                   | 1                 |
| random_n4_d5_s4046 / grid2x2 (16 q) | p2_uniform      | 0.011               | 0.001                | 0.005                   | 2 / 1                                     | 1                   | 1                 |
| random_n4_d5_s4046 / grid2x2 (16 q) | p1_warm         | 0.554               | 0.423                | 0.554                   | 2 / 1                                     | 1                   | 1                 |
| random_n4_d5_s4046 / grid2x2 (16 q) | p2_warm         | 0.625               | 0.407                | 0.625                   | 2 / 1                                     | 1                   | 1                 |
| random_n4_d5_s4046 / grid2x2 (16 q) | p0_warm_product | 0.178               | 0.178                | 0.178                   | 2 / 1                                     | 1                   | 1                 |
| random_n4_d5_s4046 / grid2x2 (16 q) | uniform_bits    | 0.000               | 0.000                | 0.000                   | 2 / 1                                     | 1                   | 1                 |
| random_n3_d6_s5793 / line5 (15 q)   | p1_uniform      | 0.112               | 0.049                | 0.012                   | 2 / 2                                     | 1                   | 1                 |
| random_n3_d6_s5793 / line5 (15 q)   | p2_uniform      | 0.126               | 0.050                | 0.017                   | 2 / 2                                     | 1                   | 1                 |
| random_n3_d6_s5793 / line5 (15 q)   | p1_warm         | 0.606               | 0.595                | 0.567                   | 2 / 2                                     | 1                   | 1                 |
| random_n3_d6_s5793 / line5 (15 q)   | p2_warm         | 0.728               | 0.641                | 0.700                   | 2 / 2                                     | 1                   | 1                 |
| random_n3_d6_s5793 / line5 (15 q)   | p0_warm_product | 0.228               | 0.228                | 0.208                   | 2 / 2                                     | 1                   | 1                 |
| random_n3_d6_s5793 / line5 (15 q)   | uniform_bits    | 0.003               | 0.003                | 0.000                   | 2 / 3                                     | 1                   | 1                 |
| random_n4_d6_s4046 / line4 (16 q)   | p1_uniform      | 0.013               | 0.003                | 0.013                   | 4 / 5                                     | 4                   | 4                 |
| random_n4_d6_s4046 / line4 (16 q)   | p2_uniform      | 0.011               | 0.001                | 0.011                   | 5 / 6                                     | 4                   | 4                 |
| random_n4_d6_s4046 / line4 (16 q)   | p1_warm         | 0.552               | 0.419                | 0.552                   | 4 / 5                                     | 4                   | 4                 |
| random_n4_d6_s4046 / line4 (16 q)   | p2_warm         | 0.628               | 0.407                | 0.628                   | 4 / 4                                     | 4                   | 4                 |
| random_n4_d6_s4046 / line4 (16 q)   | p0_warm_product | 0.199               | 0.199                | 0.199                   | 4 / 4                                     | 4                   | 4                 |
| random_n4_d6_s4046 / line4 (16 q)   | uniform_bits    | 0.001               | 0.001                | 0.001                   | 4 / 4                                     | 4                   | 4                 |

From |+⟩, QAOA puts 1.1–1.8 % of its shots on feasible layouts of the 16-qubit QUBOs at the safe λ (30–50× the 0.04 % of uniform bitstrings; 11–13 % against 0.2 % on the 15-qubit one), and 2–11× fewer at the tuned λ, whose ground state is infeasible on 3 of the 4 instances. Warm-started from the greedy layout — itself cost-optimal on all four — QAOA returns a feasible layout 55–73 % of the time, against 18–23 % for the warm-start product state sampled without any circuit. On three of the four instances the cost-optimal layouts are *not* the SWAP-optimal ones: on the 2 × 2 ring and the line of 5 they route with 2 SWAPs where 1 is possible, and on the line of 4 the depth-6 random circuit gives all 24 layouts the same cost while their SWAP counts range from 4 to 6. On the ring the tuned λ's lowest-energy samples (infeasible ground state, repaired) route with 1 SWAP and the safe λ's cost-optimal ones with 2 — the better QUBO solution is the worse mapping. The best of 2 000 shots reaches the best achievable SWAP count on every instance for every arm, including uniform random bitstrings, because 2 000 repaired samples cover all 24–60 layouts.

### 5.6 Router noise floor

Re-routing the same layout under 8 router seeds moves the SWAP count by 0.80 (SABRE's layout), 1.04 (best QUBO-SA layout) and 2.17 (best random layout) standard deviations on average — well below the gaps in §5.2, so the ordering of the arms is not a router-seed artefact (the CIs are over instances with one solver seed each).

## 6. Discussion & limitations

1. **The weak link is the objective, not the solver.** The layout cost Σ W_ij D[π(i), π(j)] scores the *initial* layout as if every gate were routed from scratch. It ignores that one SWAP serves several pairs, that the layout changes after the first SWAP (late gates' initial distances are meaningless), and the router's look-ahead. It separates bad layouts from good ones (ρ ≈ 0.8 over all layouts, driven by random vs annealed), but among good layouts it is a coin with a bias (ρ ≈ 0.44 in the lowest-cost quartile). The time-weighted variant, which discounts late gates, is better aligned (0.56) and routes better — the direction the static proxy is wrong in. SABRE's forward–backward passes optimise the layout against the router itself, i.e. on the real objective; its layouts are worse on the proxy and better on SWAPs.
2. **Exact on the proxy is not exact on the problem.** The MILP-certified layout-cost optimum routes worse than SABRE on every non-trivial certified instance (§5.4), and on the tiny devices the cost-optimal layouts miss the jointly optimal SWAP count on 8 of 18 instances *even with SWAP-optimal routing*. A perfect QUBO solver — annealer, QAOA or MILP — would therefore still lose to SABRE here. The one family where the proxy is exact is the kicked-Ising chain: a layout with C = Σ W is a subgraph embedding and routes with zero SWAPs; the MILP finds it on all three devices in ≤ 3 s, perm-SA always, QUBO-SA on 3 of 12 (penalty landscape) — and SABRE always, in milliseconds.
3. **The penalty dilemma (artefacts 2 and 8 of docs/04).** With the provably safe λ the QUBO's minimum is the layout optimum (tested by brute force and MILP), but SA on that landscape is the worst arm (+17 SWAPs vs SABRE). The λ that SA likes (0.3 × safe) makes the encoded optimum *infeasible* on 17 of 18 tiny instances and on 3 of the 4 QAOA Hamiltonians; at n ≤ 12 SA's reads are mostly feasible only because SA does not find the true minimum, and at n = 20 most reads are infeasible and the max-overlap repair supplies the layout. "QUBO + SA" at a tuned penalty is a heuristic whose answer depends on three tuned parts; none of them is the QUBO.
4. **Penalty landscape vs local search on the same objective (artefact 9).** SA over permutations on the identical cost reaches a lower layout cost than SA on the QUBO in less time, and its eight restart bests routed match the best of 100 routed QUBO-SA reads. The QUBO's only advantage is the diversity of its 100 near-optimal reads, which matters *because* the proxy is misaligned: picking the best of 100 by routed SWAPs recovers half of the lowest-energy read's gap. That selection uses the real objective, which SABRE uses directly.
5. **Equal budgets.** At 100 router evaluations uniformly random layouts (+26 SWAPs vs SABRE) and hill climbing on the real SWAP count from a random start (+15.5) are far behind the QUBO arms, so the proxy carries real information (it is not random-search-in-disguise); the hill climber is weak because 100 single-swap moves from a random layout (mean 73 SWAPs) do not reach the good region. SABRE's own internal budget (20 layout trials × 4 forward–backward routings + 20 swap trials) is comparable and runs in Rust in milliseconds.
6. **QAOA.** Only 4 logical × 4 physical (16 qubits) fit the statevector budget; such instances have 24 layouts and are solved by enumerating them. From |+⟩, P(feasible) is 1.1–1.8 % on the 16-qubit instances (30–50× uniform bitstrings) at the safe λ and drops 2–11× at the tuned λ, whose ground state is mostly infeasible; warm-started from the greedy layout (already cost-optimal) QAOA returns a feasible layout 55–73 % of the time, versus 18–23 % from the warm-start product state alone — the warm start, not the circuit, carries most of it. And on 3 of 4 instances the QUBO's optimum is not the SWAP optimum, so a perfect sampler would return the wrong layout. The best-of-2 000-shots layout routes to the best achievable SWAP count for *every* arm, including 2 000 uniform random bitstrings through the same repair. Scaling: n·P qubits means a 20-logical circuit on a 156-qubit Heron needs 3 120 qubits for the layout alone.
7. **Exact-size limits (item 10).** HiGHS certifies the layout-cost optimum of all six 8-qubit QAOA instances in 9–17 s (35–1 222 nodes) and of four of the six 8-qubit random circuits in 23–40 s (621–1 792 nodes); two stop at the 40 s limit with an 8–18 % gap, and at this size certification depends on machine speed. Beyond n = 8 only chains (embeddings) are certified. perm-SA reaches every certified optimum in < 1 s, so the proxy itself is easy; it is the wrong target. BFS over SWAP sequences is exact for n = 6 on 6–7 physical qubits in ≤ 0.9 s (≤ 8.7 × 10⁴ states) and grows as P!/(P − n)! × the number of gate-progress states.
8. **Limitations.** No commutation-aware routing (QAOA's RZZs commute; production compilers exploit that, and every method here would gain); SWAP count instead of noise-aware fidelity (Murali et al.); one solver seed per instance (CIs are over 60 instances; the router-seed noise floor is 0.8–1.0 SWAPs s.d. for good layouts, far below the gaps reported); one global λ calibration; the common router (4 SabreSwap trials) costs ≈ 1.1 SWAPs against SABRE's own 20-trial routing of the same layout, reported as a separate like-for-like column; random circuits only to depth 10; heavy-hex limited to a 21-qubit patch, so n = 20 nearly fills it.

## 7. Reproduce

```
cd experiments/52-qubit-mapping-routing-qubo
uv sync
uv run pytest -q                    # 15 tests: devices, weights, QUBO = layout cost, safe-λ minimum feasible (brute force),
                                    # MILP = enumeration, repair / SA reads, router + SABRE equivalence (statevector),
                                    # BFS optimality / realisation, smoke run of --quick
uv run python run.py --quick        # 9 instances at n = 8, 1 tiny device, 1 QAOA instance
uv run python run.py                # full run → results/
uv run python scripts/readme_tables.py   # prints the §5 tables from results/results.json
```

Outputs: `results/results.json` (config, per-instance rows, summaries), `results/run.log`, `results/swaps_vs_n.png`, `results/proxy_vs_swaps.png`, `results/lambda_sweep.png`, `results/tiny_exact.png`, `results/time_vs_n.png`.

## References

- Siraichi, Fernandes dos Santos, Collange, Quintão Pereira. Qubit allocation. CGO 2018.
- Li, Ding, Xie. Tackling the qubit mapping problem for NISQ-era quantum devices. ASPLOS 2019. arXiv:1809.02573.
- Zou, Treinish, Hartman, Ivrii, Lishman. LightSABRE: a lightweight and enhanced SABRE algorithm. arXiv:2409.08368 (2024).
- Javadi-Abhari et al. Quantum computing with Qiskit. arXiv:2405.08810 (2024).
- Murali, Baker, Javadi-Abhari, Chong, Martonosi. Noise-adaptive compiler mappings for NISQ computers. ASPLOS 2019. arXiv:1901.11054.
- Zulehner, Paler, Wille. An efficient methodology for mapping quantum circuits to the IBM QX architectures. IEEE TCAD 2019. arXiv:1712.04722.
- Cowtan, Dilkes, Duncan, Krajenbrink, Simmons, Sivarajah. On the qubit routing problem. TQC 2019. arXiv:1902.08091.
- Wille, Burgholzer, Zulehner. Mapping quantum circuits to IBM QX architectures using the minimal number of SWAP and H operations. DAC 2019. arXiv:1907.02026.
- Nannicini, Bishop, Günlük, Jurcevic. Optimal qubit assignment and routing via integer programming. ACM TQC 2023. arXiv:2106.06446.
- Dury, Di Matteo. A QUBO formulation for qubit allocation. arXiv:2009.00140 (2020).
- Koopmans, Beckmann. Assignment problems and the location of economic activities. Econometrica 25 (1957).
- Adams, Johnson. Improved linear programming-based lower bounds for the quadratic assignment problem. DIMACS Series 16 (1994).
- Lucas. Ising formulations of many NP problems. Front. Phys. 2, 5 (2014). arXiv:1302.5843.
- Egger, Mareček, Woerner. Warm-starting quantum optimization. Quantum 5, 479 (2021). arXiv:2009.10095.
- Sack, Serbyn. Quantum annealing initialization of the quantum approximate optimization algorithm. Quantum 5, 491 (2021). arXiv:2101.05742.
- Kim et al. Evidence for the utility of quantum computing before fault tolerance. Nature 618, 500 (2023) (the kicked-Ising circuit, via experiment 38).
