# QAOA on the native heavy-hex graph at 20–144 qubits: light-cone-exact referees, and fractional RZZ vs CZ on identical circuits

**Abstract.** We run QAOA for the ±J Ising spin glass and a weighted variant on the device's own heavy-hex graph: the 20-, 50-, 100- and 144-qubit breadth-first balls of fake:fez's calibration-screened coupling map, with no routing. The *identical* logical circuits are compiled two ways onto the *same* physical qubits: with IBM Heron's single-pulse fractional RZZ(θ), and with the standard two-CZ decomposition. Every circuit has an exact classical referee at any n. Light-cone statevectors give ⟨H⟩ exactly at p ≤ 3 (cones of ≤ 15 qubits; by gauge symmetry the ±J energy equals the unfrustrated MaxCut energy at these depths), and HiGHS proves the ground state of every instance in ≤ 0.12 s. Simulated annealing and 1+2-flip local search at the 4 000-shot budget reach r ≥ 0.97, while QAOA reaches r = 0.48–0.52 (p = 1), 0.63–0.71 (p = 2) and 0.72–0.76 (p = 3). The only hardware question left is therefore the energy error per gate. Light-cone density matrices give the exact fake:fez noise-model energy of every transpiled circuit. The fractional compilation halves the two-qubit count and depth and keeps 0.92–0.94 of the energy at p = 1, against 0.90–0.92 for CZ: an energy-error ratio η = ΔE_frac/ΔE_cz ≈ 0.80 (0.75 at p = 2), or ≈ 0.5 once the compilation-independent readout error is divided out. Noisy MPS rehearsals through the hardware harness agree with the model within 1.4 SE and give a paired η = 0.84 ± 0.06. On `ibm_fez` (two 15-circuit jobs of 18 QPU s on identical qubits, 2026-10-08) the device keeps 0.89–0.92 of the exact energy with fractional gates and 0.88–0.92 with CZ at p = 1 (0.87–0.91 and 0.84–0.89 at p = 2), 0.01–0.04 below its own calibration's prediction. Over the six optimal-angle circuits the paired ratio is η = 0.86 (95 % CI 0.82–0.91), and 0.73 (0.68–0.78) with readout divided out, where ≈ 0.4–0.5 was predicted. So the fractional gates remove 14 % of the energy error, not half: per two-qubit gate in the light cone, the fractional circuits lose ≈ 1.45× as much as the CZ circuits, while the calibration reports 1.04–1.17×.

## 1. Background & gap

- **QAOA on the hardware graph.** Harrigan et al. (Nature Physics 17, 332 (2021), arXiv:2004.04197) ran QAOA on Sycamore's own grid at up to 23 qubits and found that problems native to the chip keep their quality as n grows, while routed (non-native) problems collapse. On IBM heavy-hex hardware, Weidenfeller et al. (Quantum 6, 870 (2022), arXiv:2202.03459) measured the cost of SWAP routing for QAOA, and Pelofske, Bärtschi and Eidenbenz (arXiv:2301.00520; npj Quantum Inf. 2024, arXiv:2312.00997) ran short-depth QAOA on random Ising models defined on the 127-qubit heavy-hex graph itself, with no routing.
- **Single-pulse two-qubit rotations.** Earnest, Tornow and Egger (Phys. Rev. Research 3, 043088 (2021), arXiv:2105.01063) showed on cross-resonance devices that a scaled pulse for RZZ(θ) beats the two-CNOT decomposition in QAOA. IBM's Heron processors now offer this as the "fractional gates" RZZ(θ), 0 < θ ≤ π/2, and RX(θ) (IBM Quantum documentation, 2024–2025). Each RZZ is one pulse instead of two CZs plus single-qubit gates.
- **Locality, and what it lets a laptop compute.** The p = 1 energy of a triangle-free graph has a closed form (Wang, Hadfield, Jiang, Rieffel, Phys. Rev. A 97, 022304 (2018), arXiv:1706.02998). At any p, ⟨Z_i Z_j⟩ depends only on the radius-p neighbourhood of the edge (Farhi, Goldstone, Gutmann, arXiv:1411.4028). The same locality limits what QAOA can achieve (Farhi, Gamarnik, Gutmann, arXiv:2004.09002). The ground state of a planar ±J spin glass is computable in polynomial time (Barahona, J. Phys. A 15, 3241 (1982)), and heavy-hex is planar.
- **Gap.** We found no published paired comparison of fractional-RZZ and CZ-decomposed compilations of the *same* QAOA circuits on the *same* physical qubits at 20–150 qubits with an exact referee for every circuit. In this repository, experiment 01 transfers 3-regular angles, experiment 34 simulates noisy warm-started QAOA, and experiment 38 ran Trotter circuits on ibm_fez. None of them uses the device graph at scale or the fractional gates.

## 2. Problem formulation

**Instances.** G = (V, E) is the n-qubit sub-graph of the device's coupling graph defined in §3. The Hamiltonian is the Ising spin glass

  H(z) = Σ_{(i,j)∈E} J_ij z_i z_j,  z ∈ {±1}ⁿ (bit 0 ↔ z = +1),

with two families. `pmJ`: J_ij = ±1 with equal probability. `wJ`: J_ij = s_ij · w_ij with s_ij = ±1 and w_ij ~ U[0, 1]. Both are seeded by (family, seed, n). Heavy-hex is bipartite, so unweighted MaxCut (J ≡ +1) is solved by the 2-colouring with H = −|E|. A ±J instance is frustrated: every hexagon (a 12-cycle) whose product of signs is negative leaves at least one bond unsatisfied. E_ground is therefore above −Σ|J|, and finding it is a real, though planar and hence polynomial, problem.

**QAOA.** We use experiment 01's convention, so its angles transfer unchanged:

  |γ, β⟩ = Π_k U_B(β_k) U_C(γ_k) |+⟩ⁿ,  U_C(γ) = Π_e RZZ(−γ J_e) = e^{+iγH/2},  U_B(β) = Π_q RX(2β).

The circuit minimises ⟨H⟩. The figures of merit are

- the approximation ratio r = ⟨H⟩ / E_ground ∈ [0, 1] (both are negative);
- the **energy retention** R = ⟨H⟩_device / ⟨H⟩_exact: 1 for a perfect device, 0 for a fully depolarised one;
- the **energy error** ΔE = ⟨H⟩_exact − ⟨H⟩_device and its ratio between the two compilations, η = ΔE_frac / ΔE_CZ. If fractional gates halve the two-qubit error, η = 0.5.

**Exact referee at any n.** Each edge's ⟨Z_i Z_j⟩ depends only on the qubits within graph distance p of the edge. Heavy-hex's shortest cycle has length 12, so for p ≤ 4 every such cone is a tree: ≤ 6 qubits at p = 1, ≤ 9 at p = 2 and ≤ 15 at p = 3 (2 + 3 + 4 + 6 qubits around a bulk edge). At p = 1 the closed form is

  ⟨Z_u Z_v⟩ = −½ sin 4β · sin(γJ_uv) · [Π_{w∈N(u)∖v} cos(γJ_uw) + Π_{w∈N(v)∖u} cos(γJ_vw)].

**Gauge symmetry.** X_w commutes with U_B and leaves |+⟩ unchanged, and it flips the sign of every J at w. On a tree cone all signs can be gauged away. Every edge's J_e⟨Z Z⟩_e is therefore that of the unfrustrated all-|J| instance, and at p ≤ 4 the QAOA energy of a ±J instance on heavy-hex equals the MaxCut energy of the same graph. The circuit cannot see the frustrated hexagons that set E_ground. This is verified numerically in `tests/test_encoding.py::test_gauge_invariance_of_tree_cones`.

## 3. Method

**Device graph and qubit selection** (`graphs.py`). The good graph is the coupling graph minus the following, all recorded in the results:

- qubits with readout error > 0.08;
- a minimum vertex cover (König) of the CZ couplers with error > 0.03;
- couplers with a *calibrated* RZZ error > 0.03 (qubits kept).

We keep the largest connected component. On fake:fez this drops q113 (readout 0.106), the cover {27, 32, 63, 68, 71, 80, 106, 139, 153} of 10 broken CZ couplers (error 1.0 in the snapshot), and the disconnected q154 and q155. That leaves 144 qubits and 152 couplers.

The snapshot reports error 1 (uncalibrated) for 49 of its 176 RZZ couplers. On fake backends these get the coupler's CZ error instead. This is the stand-in the harness's patched target assumes, and the same fill goes into the noise model. Without it, a quarter of the fractional gates would be fully depolarising, and screening them out instead fragments the graph into a 36-qubit component.

The n-qubit sub-graph is a breadth-first ball. Its centre is chosen to give the most edges, then the lowest summed (2q + readout) calibration error. Qubits are relabelled 0…n−1 in BFS order. n ∈ {20, 50, 100, all = 144}.

**Circuits** (`circuits.py`, `hw.py`). There is one logical circuit per (instance, p, angles): H on every qubit, then p × [RZZ(−γ_k J_e) on every edge in 3-colour edge-colouring order (heavy-hex is bipartite with Δ = 3, so König gives 3 matchings), then RX(2β_k) on every qubit], then measurement. The two compilations transpile this identical circuit at opt-level 3 onto the identical physical qubits (layout pinned):

- **CZ**: each RZZ becomes 2 CZ plus single-qubit gates, so the two-qubit depth is 6 per layer.
- **fractional** (`--fractional`): each RZZ is one RZZ(|θ|) pulse, with negative angles folded by X conjugation (the harness's `FoldRzzAngle`), so the two-qubit depth is 3 per layer.

**Angles.** At p = 1 the closed form is maximised over a 41 × 41 grid and then polished with L-BFGS-B. At p = 2 and 3 the exact light-cone energy (numpy statevectors of the cones; distinct weighted cones are simulated once) is minimised by L-BFGS-B from INTERP of the depth-(p−1) optimum plus two perturbed starts (Zhou et al., PRX 10, 021067 (2020)). The tests check that this light-cone simulator equals full statevectors at n ≤ 12 and qcore's `aer` statevector. As a control, experiment 01's angles, optimised on its first 6-vertex 3-regular graph and frozen (read-only from `../01-qaoa-maxcut-scaling/results/results.json`, instance `reg3_n6_0`, `angles_opt`), are evaluated on every instance and run as one circuit.

**Ground states and classical baselines** (`classical.py`, docs/04 §5 checklist):

- **Exact ground state.** The standard MaxCut-type ILP (x_i ∈ {0,1}, y_ij = x_i ⊕ x_j linearised by the two constraints that bind for the sign of J_ij, x_0 = 0) is solved with `scipy.optimize.milp` (HiGHS) and timed. It is checked against exhaustive enumeration at n ≤ 16 in the tests and at n = 20 in the run.
- **Equal-budget samplers at the 4 000-shot budget**, all scored through the same energy function:
  - a uniform sampler (4 000 bitstrings);
  - 1-flip + adjacent-2-flip steepest descent from those same 4 000 bitstrings (a non-adjacent 2-flip is two 1-flips, so this reaches 2-flip local optimality);
  - Metropolis simulated annealing with 4 000 sweeps in total (100 reads × 40 sweeps, T 3 → 0.05, checkerboard updates, since the graph is bipartite).
- **Device samples.** The same 1+2-flip descent is applied to every device shot, which gives the raw and repaired sample quality.

**Noise-model prediction** (`noise.py`). The noise model is fake:fez's Aer model (gate error + thermal relaxation + asymmetric readout from the BackendProperties snapshot, uncalibrated RZZ filled with CZ). For every edge we take the reverse light cone of Z_a Z_b in the *transpiled* circuit and simulate it as a density matrix, with readout confusion applied analytically. Channels outside the cone act trivially, so this is the exact noise-model expectation at any n.

The noisy cone is larger than the logical one. A gate on (w, x) that logically commutes with the observable still deposits its error on w before the (u, w) gate carries it to u. All p = 1 cones have ≤ 11 qubits, so the density matrices are exact. At p = 2 the CZ cones reach 16–24 qubits, too many for a density matrix, and the prediction is made in three steps:

1. Fit the per-gate model zz_e ≈ f_ro,e · zz_exact,e · (1 − λ_p)^{N_e}, where N_e is the number of two-qubit gates in edge e's noisy cone and f_ro,e is the product of the two readout factors.
2. Sample the n = 20 circuit of that depth from the noise model (4 000 noisy MPS shots, exact up to shot noise) and fit λ_p on its edges.
3. Extrapolate to n = 50 / 100 / 144 with λ_p.

The p = 1 λ is not reused at p = 2: it overstates the p = 2 error (§5.5). The single p = 3 circuit family (n = 50, full plan only) has no n = 20 sibling and uses λ₂, as stated in its `method` field.

**Sampled rehearsal.** Every transpiled circuit can be run through Aer with the same noise model, using matrix_product_state trajectories without truncation (exact up to shot noise). Two things make this affordable:

- The circuit is compacted to its active qubits in reverse Cuthill–McKee order: at most 9 couplers cross any MPS cut, against 18 in physical or BFS order. At n = 50 this is 15× faster.
- The noise model is pruned to those qubits; otherwise Aer re-converts the whole 156-qubit model, ≈ 6 s per run.

At n = 20 this MPS is 40× faster than statevector trajectories. The harness's own local Sampler picks Aer's automatic method, which tries a 2⁵⁰ statevector at n = 50 and fails. The hardware script (`--backend fake:fez --submit`) therefore routes the harness's rehearsal through the same sampler.

## 4. Experimental setup

**Device graph.** The coupling map and calibration snapshot of `fake:fez` (Heron r2, 156 qubits; snapshot dated 2025-02-26). The good graph has 144 qubits and 152 couplers. Selections (BFS balls):

| n | \|E\| | centre | median CZ error | median RZZ error | median readout error |
|---|---|---|---|---|---|
| 20 | 20 | q43 | 3.33·10⁻³ | 3.33·10⁻³ | 7.4·10⁻³ |
| 50 | 52 | q145 | 3.50·10⁻³ | 3.63·10⁻³ | 6.7·10⁻³ |
| 100 | 105 | q91 | 3.74·10⁻³ | 3.71·10⁻³ | 7.6·10⁻³ |
| 144 (all) | 152 | q65 | 3.71·10⁻³ | 3.54·10⁻³ | 7.6·10⁻³ |

The selection is computed again from the live calibration on a real device (`scripts/HARDWARE.md`).

**Plans.** All plans use p ∈ {1, 2} at the light-cone-optimal angles.

- **Hardware default job, 15 circuits per compilation.** ±J seed 0 at n ∈ {20, 50, 100}; the 3 × 3 grid γ ∈ {0.5, 1, 1.5}·γ*, β ∈ {0.5, 1, 1.5}·β* at n = 50; experiment 01's p = 1 angles at n = 50.
- **`run.py` and the hardware `--full` plan, 37 circuits per compilation.** Instances ±J seeds 0 and 1 plus weighted seed 0, at n ∈ {20, 50, 100, 144}. It adds p = 3 at n = 50 for all instances and experiment 01's angles at n = 144 as well.
- **`--quick`.** n ∈ {20, 50}, p = 1, ±J seed 0, the grid and the transfer circuit: 11 circuits per compilation.

**Shots and seeds.** 4 000 shots per circuit on hardware. Classical baselines run at the same 4 000-sample budget. Rehearsal shots:

- n = 20: 4 000 (p = 1 and 2);
- n = 50: 1 000 (p = 1);
- n = 100: 200 (p = 1; the harness rehearsal used 1 000 at n ≤ 100).

Seeds: instances `[4747, family, seed, n]`, the uniform sampler `[seed, n, instance seed, 7]`, SA seed 0, Aer `seed_simulator` 0, transpiler seed 0.

**Software.** Qiskit 2.5.2, qiskit-aer 0.17.2, qiskit-ibm-runtime 0.50.0, scipy 1.18.1 (HiGHS `milp`), numpy light-cone statevectors, qcore 0.1.0 (`qcore.hwjob`). Opt-level 3, layout pinned.

**Wall-clock.** One Apple-silicon laptop with 10 cores, shared with other experiments (load average 10–60 during the runs):

- full `run.py` 27 min: plan 2.2 min (angles at p ≤ 3 for 3 instances × 4 sizes), noise-model predictions 11 min (including the two 4 000-shot n = 20, p = 2 calibration samples), sampled rehearsals 13.5 min;
- `--quick` 78 s;
- `pytest` 21 s (20 tests);
- each dry run ≈ 30 s;
- the harness rehearsals (1 000 shots at n = 20, 50, 100, p = 1): 30 min (CZ) and 26 min (fractional), almost all of it the noisy MPS at n = 100;
- the offline analysis of the two `ibm_fez` records (`scripts/analyse_hardware_offline.py`): 26 s.

## 5. Results

All numbers in §5.1–5.7 come from `results/results.json` (full run on fake:fez). §5.8 comes from the two `ibm_fez` records and `results/hardware/ibm_fez_offline_analysis.json`. Ratios are r = ⟨H⟩ / E_ground.

### 5.1 Instances and exact ground states

| instance | n | \|E\| | Σ\|J\| | E_ground (ILP, HiGHS) | ILP time | brute force (n = 20) | ground degeneracy | unsatisfied weight at the ground state |
|---|---|---|---|---|---|---|---|---|
| ±J seed 0 | 20 | 20 | 20 | −18 | 4 ms | −18 (43 ms) | 24 | 1 |
| ±J seed 0 | 50 | 52 | 52 | −48 | 7 ms | | | 2 |
| ±J seed 0 | 100 | 105 | 105 | −101 | 24 ms | | | 2 |
| ±J seed 0 | 144 | 152 | 152 | −148 | 28 ms | | | 2 |
| ±J seed 1 | 20 / 50 / 100 / 144 | | | −18 / −48 / −101 / −146 | 4 / 9 / 20 / 115 ms | −18 | 24 | 1 / 2 / 2 / 3 |
| weighted seed 0 | 20 / 50 / 100 / 144 | | 10.17 / 25.76 / 55.85 / 80.15 | −10.0806 / −25.5326 / −55.8543 / −79.8033 | 5 / 4 / 4 / 21 ms | −10.0806 | 2 | 0.045 / 0.112 / 0.000 / 0.172 |

The ILP equals brute force at n = 20 here and at n ≤ 16 in the tests (12 instances). Every instance up to 144 qubits is solved to proven optimality in ≤ 0.12 s. The frustration is light: each instance has 1–3 unsatisfied ±J bonds (one per frustrated hexagon that the sub-graph contains in full).

### 5.2 Exact QAOA energies (light cones) and experiment 01's angles

| instance | p | γ | β | ⟨H⟩ exact | r | largest cone | optimisation time | r with exp-01 angles |
|---|---|---|---|---|---|---|---|---|
| ±J0, n = 20 | 1 | 0.755 | 0.393 | −9.320 | 0.518 | ≤ 6 (closed form) | 0.0 s | 0.476 |
| ±J0, n = 20 | 2 | 0.624, 1.081 | 0.527, 0.284 | −12.691 | 0.705 | 9 | 0.5 s | 0.679 |
| ±J0, n = 50 | 1 | 0.744 | 0.393 | −24.041 | 0.501 | ≤ 6 | 0.1 s | 0.462 |
| ±J0, n = 50 | 2 | 0.596, 1.073 | 0.544, 0.288 | −32.120 | 0.669 | 9 | 1.5 s | 0.647 |
| ±J0, n = 50 | 3 | 0.515, 0.973, 1.106 | 0.605, 0.435, 0.219 | −36.329 | 0.757 | 15 | 32 s | 0.726 |
| ±J0, n = 100 | 1 | 0.746 | 0.393 | −48.833 | 0.484 | ≤ 6 | 0.2 s | 0.446 |
| ±J0, n = 100 | 2 | 0.588, 1.084 | 0.556, 0.293 | −64.616 | 0.640 | 9 | 3.5 s | 0.617 |
| ±J0, n = 144 | 1 | 0.742 | 0.393 | −70.312 | 0.475 | ≤ 6 | 0.3 s | 0.439 |
| ±J0, n = 144 | 2 | 0.588, 1.077 | 0.554, 0.293 | −93.320 | 0.631 | 9 | 4.4 s | 0.609 |
| weighted 0, n = 144 | 1 | 1.187 | 0.393 | −39.143 | 0.491 | ≤ 6 | 0.3 s | 0.338 |
| weighted 0, n = 144 | 2 | 0.947, 1.725 | 0.512, 0.270 | −51.693 | 0.648 | 9 | 5.1 s | 0.496 |

±J seed 1 has *identical* ⟨H⟩ and angles to seed 0 at every n and p (e.g. −93.320 at n = 144, p = 2), only a different E_ground. This is the gauge symmetry of §2 made visible: at p ≤ 3 the circuit's energy does not depend on the signs.

At p = 1, β* = π/8 exactly (sin 4β is maximal there). The optimal γ* ≈ 0.74–0.76 for ±J is larger than the 3-regular 0.616, because degree-2 vertices damp less.

Experiment 01's transferred 3-regular angles lose 0.021–0.042 in r on ±J. On the weighted family they lose 0.14–0.17, because there the |J| ≈ 0.5 scale doubles the optimal γ.

The p = 3 cones have up to 15 qubits, and the optimisation takes 26–42 s per instance. p = 3 is not "beyond simulation" for the energy at any n. It is beyond simulation only for the full output distribution at large n (§6).

### 5.3 Classical baselines vs the ideal QAOA sampler (4 000 samples each)

| instance | uniform: best r, P(gs) | 1+2-flip LS from the same 4 000: best r, P(gs) (time) | SA 100 × 40 sweeps: best r, P(gs) (time) | ILP | ideal QAOA p = 1: mean r, best r, P(gs) | ideal QAOA p = 2: mean r, best r, P(gs) |
|---|---|---|---|---|---|---|
| ±J0, n = 20 | 0.778, 0 (exact 2.3·10⁻⁵) | 1.000, 0.622 (7 ms) | 1.000, 0.84 (3 ms) | 1 (4 ms) | 0.517, 1.000, 1.18·10⁻² (exact) | 0.702, 1.000, 9.19·10⁻² (exact) |
| ±J0, n = 50 | 0.500, 0 | 1.000, 0.092 (33 ms) | 1.000, 0.34 (5 ms) | 1 (7 ms) | 0.500, 0.917, 0 | – |
| ±J0, n = 100 | 0.347, 0 | 0.980, 0 (109 ms) | 1.000, 0.01 (8 ms) | 1 (24 ms) | 0.486, 0.743, 0 | – |
| ±J0, n = 144 | 0.284, 0 | 0.973, 0 (245 ms) | 0.986, 0 (12 ms) | 1 (28 ms) | 0.476, 0.703, 0 | – |
| weighted 0, n = 20 | 0.841, 0 | 1.000, 0.284 (9 ms) | 1.000, 0.40 (3 ms) | 1 (5 ms) | 0.488, 1.000, 6.5·10⁻⁴ | 0.644, 1.000, 4.9·10⁻³ |
| weighted 0, n = 144 | 0.334, 0 | 0.984, 0 (317 ms) | 0.983, 0 (11 ms) | 1 (21 ms) | 0.492, 0.688, 0 | – |

Ideal QAOA samples come from the exact statevector at n = 20 and from noiseless MPS at p = 1 above that. The sampled means agree with the light-cone energies to within |z| ≤ 2.1 in all 26 sampled circuits. Noiseless MPS at p ≥ 2 and n ≥ 50 was skipped as too slow.

**At n = 20.** The ideal circuit's P(ground) is 500× (p = 1) and 4 000× (p = 2) the uniform value. But a 1+2-flip descent from uniform bitstrings has P(ground) = 0.62, and SA with a budget of 4 000 sweeps reaches 0.84.

**At n ≥ 50.** Neither the ideal circuit nor the uniform sampler ever hits the ground state, and the best-of-4 000 of the ideal QAOA (0.70–0.92) is beaten by every classical baseline except uniform sampling. The ILP is exact in ≤ 0.12 s.

![ratio vs n](results/ratio_vs_n.png)

### 5.4 The two compilations of the default job (fake:fez, opt-level 3, identical physical qubits)

| circuit | 2q gates CZ / fractional | 2q depth | 1q gates (rz+sx+x+rx) | X from angle folding | duration µs |
|---|---|---|---|---|---|
| n = 20, p = 1 | 40 / 20 | 6 / 3 | 216 / 96 | 16 | 2.33 / 1.98 |
| n = 20, p = 2 | 80 / 40 | 12 / 6 | 355 / 132 | 32 | 3.07 / 2.35 |
| n = 50, p = 1 (opt, grid ×8, exp-01) | 104 / 52 | 6 / 3 | 517–553 / 238 | 38 | 2.34 / 1.98 |
| n = 50, p = 2 | 208 / 104 | 12 / 6 | 925 / 326 | 76 | 3.09 / 2.37 |
| n = 100, p = 1 | 210 / 105 | 6 / 3 | 1006 / 510 | 110 | 2.34 / 1.98 |
| n = 100, p = 2 | 420 / 210 | 12 / 6 | 1750 / 720 | 220 | 3.08 / 2.35 |
| n = 144, p = 2 (full plan) | 608 / 304 | 12 / 6 | – | – | 3.08 / 2.39 |
| n = 50, p = 3 (full plan) | 312 / 156 | 18 / 9 | – | – | 3.83 / 2.76 |

The fractional compilation has exactly one RZZ per edge per layer, all angles in [0, π/2], and half the two-qubit gates and half the two-qubit depth. Its single-qubit gate count is 2.2–2.8× smaller. No SWAPs appear in any circuit. The duration includes the ≈ 1.5 µs measurement; the gate part shrinks by 0.35 µs per layer.

### 5.5 Noise-model prediction: how much energy each compilation keeps

Retention R = ⟨H⟩_noisy / ⟨H⟩_exact under the fake:fez snapshot noise model. p = 1 is exact (light-cone density matrices). The other rows are as stated:

| circuit | ⟨H⟩ exact | R, CZ | R, fractional | η = ΔE_frac/ΔE_cz | η, readout error divided out | method |
|---|---|---|---|---|---|---|
| ±J0, n = 20, p = 1 | −9.320 | 0.918 | 0.933 | 0.816 | 0.485 | exact |
| ±J0, n = 50, p = 1 | −24.041 | 0.918 | 0.936 | 0.780 | 0.512 | exact |
| ±J0, n = 100, p = 1 | −48.833 | 0.904 | 0.922 | 0.813 | 0.512 | exact |
| ±J0, n = 144, p = 1 | −70.312 | 0.910 | 0.928 | 0.801 | 0.499 | exact |
| ±J0, n = 20, p = 2 | −12.691 | 0.885 | 0.910 | 0.782 | 0.596 | sampled, 4 000 noisy shots (calibrates λ₂) |
| ±J0, n = 50, p = 2 | −32.120 | 0.882 | 0.914 | 0.724 | 0.552 | λ₂-extrapolated |
| ±J0, n = 100, p = 2 | −64.616 | 0.868 | 0.900 | 0.753 | 0.552 | λ₂-extrapolated |
| ±J0, n = 144, p = 2 | −93.320 | 0.872 | 0.905 | 0.743 | 0.552 | λ₂-extrapolated |
| ±J0, n = 50, p = 3 | −36.329 | 0.798 | 0.866 | 0.663 | 0.565 | λ₂-extrapolated (no n = 20, p = 3 circuit) |
| n = 50 grid, 8 points + exp-01 angles | −12.2 … −22.2 | 0.917–0.921 | 0.935–0.936 | 0.774–0.805 | 0.505–0.545 | exact |

The medians over all 37 circuits are η = 0.78 raw and 0.52 with readout removed:

| p | median η | median η, readout removed |
|---|---|---|
| 1 | 0.80 | 0.51 |
| 2 | 0.75 | 0.55 |
| 3 | 0.66 | 0.57 |

**Per-gate fit.** λ per two-qubit gate of the noisy light cone (zz ≈ f_ro · zz_exact · (1 − λ)^N):

| depth | CZ | fractional | residual rms (CZ / fractional) | edges |
|---|---|---|---|---|
| p = 1 | 0.00357 | 0.00347 | 0.023 / 0.011 | 1 596 |
| p = 2 | 0.00230 | 0.00249 | (fitted on the n = 20 sample) | 20 |

**Why λ₂ is calibrated separately.** Using λ₁ at p = 2 would predict R = 0.850 for the CZ n = 20, p = 2 circuit. The noise-model sample gives 0.885 ± 0.005, so λ₁ is 7 SE too pessimistic. The noisy p = 2 cone holds ≈ 30 CZ (≈ 10 at p = 1), and the errors of its outer gates reach Z_u Z_v only partially.

**Transfer from n = 20 to larger n.** Within one depth the model transfers across n. At p = 1, a λ fitted on the n = 20 circuit alone predicts the exact retention of every other p = 1 circuit (n = 50–144, grid, transfer) to within |ΔR| ≤ 0.0067 (CZ, 21 circuits) and 0.0043 (fractional) (`metrics.lambda_transfer_check`). The λ₂-extrapolated rows are therefore good to about ±0.01 in R.

**Retention is flat in n:** 0.90–0.92 at p = 1 from 20 to 144 qubits, because an edge's noisy light cone (≈ 10 two-qubit gates for CZ, 5 for fractional at p = 1) does not grow with n. The grid circuits show no angle dependence in the model (R varies by 0.004), as expected for a model whose RZZ error is angle-independent.

**The β grid is degenerate.** 0.5β* and 1.5β* have the same exact energy (sin 4β is symmetric about π/8) but different RX angles. On hardware this pair is a free consistency control.

![retention and η](results/retention_fractional_vs_cz.png)

![grid](results/grid_landscape.png)

### 5.6 Sampled rehearsal (noisy Aer, same circuits; `run.py` and the harness)

| circuit | job | shots | ⟨H⟩ sampled ± SE | model ⟨H⟩ | z | R | P(ground) [95 % CI] | best / E_g | 1+2-flip LS on the shots: best r / P(gs) | same LS on uniform: P(gs) |
|---|---|---|---|---|---|---|---|---|---|---|
| ±J0, n = 20, p = 1 | CZ | 4 000 | −8.591 ± 0.062 | −8.557 | −0.55 | 0.922 | 0.0080 [0.0057, 0.0113] | 1.000 | 1.000 / 0.591 | 0.611 |
| ±J0, n = 20, p = 1 | fractional | 4 000 | −8.652 ± 0.062 | −8.698 | +0.75 | 0.928 | 0.0103 [0.0076, 0.0139] | 1.000 | 1.000 / 0.591 | 0.611 |
| ±J0, n = 20, p = 2 | CZ | 4 000 | −11.234 ± 0.060 | (this sample) | – | 0.885 | 0.054 [0.048, 0.062] | 1.000 | 1.000 / 0.555 | 0.611 |
| ±J0, n = 20, p = 2 | fractional | 4 000 | −11.552 ± 0.059 | (this sample) | – | 0.910 | 0.064 [0.056, 0.072] | 1.000 | 1.000 / 0.560 | 0.611 |
| ±J0, n = 50, p = 1 | CZ | 1 000 | −21.782 ± 0.194 | −22.058 | +1.42 | 0.906 | 0 [0, 0.004] | 0.792 | 1.000 / 0.075 | 0.091 |
| ±J0, n = 50, p = 1 | fractional | 1 000 | −22.240 ± 0.195 | −22.495 | +1.31 | 0.925 | 0 [0, 0.004] | 0.875 | 1.000 / 0.066 | 0.091 |
| ±J0, n = 100, p = 1 | CZ | 200 | −44.920 ± 0.661 | −44.140 | −1.18 | 0.920 | 0 [0, 0.019] | 0.683 | 0.941 / 0 | 0 |
| ±J0, n = 100, p = 1 | fractional | 200 | −45.170 ± 0.650 | −45.018 | −0.23 | 0.925 | 0 [0, 0.019] | 0.683 | 0.941 / 0 | 0 |

**Agreement with the exact model.** Every sampled energy agrees with the exact light-cone model to within 1.42 SE. The 1 000-shot harness rehearsals (`scripts/HARDWARE.md`) agree within 1.42 SE as well, and give a paired η = 0.838 ± 0.062 against a model value of 0.78–0.82.

**Optimisation metrics.** The noisy samples keep the ideal circuit's P(ground) enhancement at n = 20 (0.008–0.064 vs 2.3·10⁻⁵ uniform). Local search, however, erases every difference: from the noisy QAOA samples it reaches P(ground) 0.56–0.59, and from uniform bitstrings 0.61. At n ≥ 50 neither reaches the ground state at this budget.

### 5.7 Checklist (docs/04 §5)

1. **Strongest baseline.**
   - Exact ILP at every n (≤ 0.12 s).
   - Brute force at n ≤ 20.
   - SA and 1+2-flip local search at the 4 000-sample budget.
   - Uniform sampler through the same energy decode.
2. **Proxy vs real objective.** QAOA minimises the real H; no penalty terms.
3. **Feasibility.** Every bitstring is feasible. Raw and local-search-repaired sample quality are both reported (§5.3, §5.6).
4. **Inherited classical input.**
   - The angles come from classical optimisation of exact energies.
   - The control circuit uses experiment 01's transferred angles; its loss in r is reported (§5.2).
   - No warm start.
5. **Pre-processing.** Outlier qubits and couplers are dropped (recorded). The classical solvers run on the same graphs.
6. **Simulability.** Everything is classically exact:
   - energies at p ≤ 3 by light cones;
   - ground states by ILP;
   - noisy energies at p = 1 by light-cone density matrices.

   The full output distribution at p ≥ 2 and n ≥ 50 is the only thing not simulated, and nothing depends on it.
7. **Seeds and CIs.** Three instances: ±J seeds 0 and 1, and a weighted family. Shot SEs, Wilson intervals and the delta-method SE of η are reported. A structure-removing control is missing: there is no quantum-specific claim to control for.
8. **Equal budgets.** Every sampler gets 4 000 samples; SA gets 4 000 sweeps.
9. **Structural claims.** None made.
10. **Exact-solver limit.** The ILP is exact up to the whole device (n = 144) in ≤ 0.12 s.

### 5.8 Hardware runs (`ibm_fez`, jobs `db3l204vf2bc73ctcmh0` fractional and `db3l254lf4us73c1h17g` CZ, 2026-10-08, 18 + 18 QPU s)

**What ran.** The default job (15 circuits × 4 000 shots) was run twice on `ibm_fez`:

- fractional RZZ: job `db3l204vf2bc73ctcmh0`, submitted 08:14:52 UTC, 18 QPU s;
- CZ: job `db3l254lf4us73c1h17g`, submitted 08:15:14 UTC with `--qubits-from` the fractional pending record, 18 QPU s.

Both were analysed read-only (`--job`, 08:42 and 08:45 UTC) against the calibration published at 08:06 UTC. All 15 pairs use identical physical qubits, couplings J and angles (checked circuit by circuit), the layout pins held (`pins_violated = []`) and no circuit has a SWAP. The selections are BFS balls of the live device graph, so the instances differ from the fake:fez ones of §5.1–5.7:

| n | centre | \|E\| | E_ground (ILP time) | unsatisfied bonds | median CZ / RZZ / readout error of the ball |
|---|---|---|---|---|---|
| 20 | q128 | 20 | −20 (12 ms) | 0 | 2.56 / 2.99 / 8.5 ·10⁻³ |
| 50 | q107 | 52 | −50 (11 ms) | 1 | 2.81 / 3.09 / 9.0 ·10⁻³ |
| 100 | q33 | 105 | −101 (13 ms) | 2 | 2.61 / 2.72 / 8.9 ·10⁻³ |

The n = 20 ball lies inside the n = 50 ball; the n = 100 ball shares 38 qubits with it; 112 qubits and 118 couplers are used in total. Optimal angles: γ* = 0.760 / 0.742 / 0.745 and β* = π/8 at p = 1. The exp-01 control runs at γ = 0.570, β = 0.348.

**RZZ coupler screening removed nothing.** `ibm_fez` reports a calibrated RZZ error for every coupler (0 filled with CZ errors), and no coupler that survives the readout and CZ screens exceeds 0.03 (`bad_rzz_edges = []`). The screens dropped:

- readout outliers {72, 83, 101, 102, 131, 147};
- the cover {27, 32, 57, 63} of 8 bad CZ couplers;
- the then-disconnected {60, 61, 62, 76, 80, 81, 82}.

That leaves 135 qubits and 141 couplers. The selections were made at submission time and reused; the screening lists above are the analysis-time recomputation stored in both records.

**Sources.** Every number below comes from the two records (`results/hardware/{fractional,cz}/exp47-heavyhex-qaoa_ibm_fez_<job>.json`) or from `results/hardware/ibm_fez_offline_analysis.json`. The latter is written by `scripts/analyse_hardware_offline.py`, which needs no IBM access. It recomputes every device metric from the stored counts with the script's own `hw.analyse_counts` (max |Δ| vs the records = 0). It then adds shot-bootstrap CIs (2 000 resamples), the pooled η, SA on the `ibm_fez` instances and the ideal sampler. The noise-model predictions ("model") are the records' own. They come from light-cone density matrices of the device's 08:06 calibration, exact at p = 1. At p = 2, n = 20 is sampled from the model (2 000 noisy MPS shots) and n ≥ 50 is λ₂-extrapolated, with an extra ≈ ±0.01 systematic in R (§5.5). ± is one SE (shots); 95 % CI = ±1.96 SE unless a bracket is given.

**Energy and retention per circuit** (R = ⟨H⟩_dev / ⟨H⟩_exact; r = ⟨H⟩ / E_ground; z = (device − model) / SE):

| circuit | E_exact | r_exact | fractional ⟨H⟩ ± SE | fractional R ± SE | fractional model R (z) | CZ ⟨H⟩ ± SE | CZ R ± SE | CZ model R (z) | r_dev fractional / CZ |
|---|---|---|---|---|---|---|---|---|---|
| n = 20, p = 1 | −9.430 | 0.472 | −8.703 ± 0.061 | 0.923 ± 0.006 | 0.941 (+2.8) | −8.630 ± 0.061 | 0.915 ± 0.007 | 0.928 (+2.0) | 0.435 / 0.432 |
| n = 50, p = 1 | −23.933 | 0.479 | −21.689 ± 0.099 | 0.906 ± 0.004 | 0.926 (+4.8) | −21.500 ± 0.101 | 0.898 ± 0.004 | 0.914 (+3.7) | 0.434 / 0.430 |
| n = 100, p = 1 | −48.725 | 0.482 | −43.468 ± 0.141 | 0.892 ± 0.003 | 0.921 (+10.1) | −42.670 ± 0.145 | 0.876 ± 0.003 | 0.911 (+11.9) | 0.430 / 0.422 |
| n = 20, p = 2 | −12.564 | 0.628 | −11.427 ± 0.057 | 0.909 ± 0.005 | 0.930 (+2.6) | −11.183 ± 0.058 | 0.890 ± 0.005 | 0.888 (−0.2) | 0.571 / 0.559 |
| n = 50, p = 2 | −31.948 | 0.639 | −28.492 ± 0.094 | 0.892 ± 0.003 | 0.908 (+5.6) | −27.845 ± 0.102 | 0.872 ± 0.003 | 0.862 (−3.1) | 0.570 / 0.557 |
| n = 100, p = 2 | −64.636 | 0.640 | −56.138 ± 0.135 | 0.869 ± 0.002 | 0.907 (+18.6) | −54.550 ± 0.143 | 0.844 ± 0.002 | 0.863 (+8.6) | 0.556 / 0.540 |
| n = 50, (0.5γ*, 0.5β*) | −12.154 | 0.243 | −10.561 ± 0.105 | 0.869 ± 0.009 | 0.926 (+6.6) | −10.941 ± 0.110 | 0.900 ± 0.009 | 0.913 (+1.5) | 0.211 / 0.219 |
| n = 50, (0.5γ*, 1β*) | −17.188 | 0.344 | −15.408 ± 0.100 | 0.896 ± 0.006 | 0.926 (+5.0) | −15.260 ± 0.107 | 0.888 ± 0.006 | 0.913 (+4.1) | 0.308 / 0.305 |
| n = 50, (0.5γ*, 1.5β*) | −12.154 | 0.243 | −11.555 ± 0.117 | 0.951 ± 0.010 | 0.926 (−2.6) | −10.667 ± 0.120 | 0.878 ± 0.010 | 0.913 (+3.6) | 0.231 / 0.213 |
| n = 50, (1γ*, 0.5β*) | −16.923 | 0.338 | −15.066 ± 0.104 | 0.890 ± 0.006 | 0.926 (+5.8) | −15.454 ± 0.103 | 0.913 ± 0.006 | 0.914 (+0.1) | 0.301 / 0.309 |
| n = 50, (1γ*, 1.5β*) | −16.923 | 0.338 | −15.515 ± 0.129 | 0.917 ± 0.008 | 0.926 (+1.2) | −14.851 ± 0.127 | 0.878 ± 0.007 | 0.914 (+4.9) | 0.310 / 0.297 |
| n = 50, (1.5γ*, 0.5β*) | −13.005 | 0.260 | −11.138 ± 0.112 | 0.856 ± 0.009 | 0.926 (+8.1) | −12.678 ± 0.113 | 0.975 ± 0.009 | 0.915 (−6.8) | 0.223 / 0.254 |
| n = 50, (1.5γ*, 1β*) | −18.392 | 0.368 | −16.934 ± 0.117 | 0.921 ± 0.006 | 0.926 (+0.9) | −16.765 ± 0.117 | 0.912 ± 0.006 | 0.915 (+0.5) | 0.339 / 0.335 |
| n = 50, (1.5γ*, 1.5β*) | −13.005 | 0.260 | −11.852 ± 0.127 | 0.911 ± 0.010 | 0.926 (+1.5) | −11.451 ± 0.127 | 0.881 ± 0.010 | 0.915 (+3.5) | 0.237 / 0.229 |
| n = 50, exp-01 angles | −22.128 | 0.443 | −19.941 ± 0.095 | 0.901 ± 0.004 | 0.926 (+5.8) | −19.895 ± 0.096 | 0.899 ± 0.004 | 0.913 (+3.3) | 0.399 / 0.398 |

**Fractional vs CZ on the identical circuits** (ΔE = E_exact − E_dev; η = ΔE_frac / ΔE_cz with its 95 % shot-bootstrap CI). The model's readout-removed η is approximate: the record keeps the per-edge readout factors only through the device's correction, so the device's effective factor R / R_rc is applied to the model too.

| circuit | 2q gates CZ / frac | 2q depth | 1q gates | duration µs | ΔE_cz ± SE | ΔE_frac ± SE | η [95 % CI] | model η | R_frac − R_cz ± SE | η, readout divided out ± SE | model, readout removed (approx.) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| n = 20, p = 1 | 40 / 20 | 6 / 3 | 203 / 110 | 2.33 / 1.98 | 0.800 ± 0.061 | 0.728 ± 0.061 | 0.91 [0.73, 1.14] | 0.82 | +0.008 ± 0.009 | 0.81 ± 0.21 | 0.51 |
| n = 50, p = 1 | 104 / 52 | 6 / 3 | 511 / 259 | 2.36 / 2.06 | 2.433 ± 0.101 | 2.244 ± 0.099 | 0.92 [0.81, 1.04] | 0.86 | +0.008 ± 0.006 | 0.80 ± 0.13 | 0.52 |
| n = 100, p = 1 | 210 / 105 | 6 / 3 | 1031 / 542 | 2.33 / 2.06 | 6.055 ± 0.145 | 5.257 ± 0.141 | 0.87 [0.81, 0.93] | 0.89 | +0.016 ± 0.004 | 0.73 ± 0.06 | 0.59 |
| n = 20, p = 2 | 80 / 40 | 12 / 6 | 382 / 133 | 2.98 / 2.21 | 1.381 ± 0.058 | 1.137 ± 0.057 | 0.82 [0.72, 0.94] | 0.62 ± 0.07 | +0.019 ± 0.006 | 0.70 ± 0.09 | 0.36 |
| n = 50, p = 2 | 208 / 104 | 12 / 6 | 932 / 338 | 3.00 / 2.38 | 4.103 ± 0.102 | 3.456 ± 0.094 | 0.84 [0.78, 0.91] | 0.66 | +0.020 ± 0.004 | 0.69 ± 0.05 | 0.39 |
| n = 100, p = 2 | 420 / 210 | 12 / 6 | 1882 / 771 | 2.98 / 2.40 | 10.086 ± 0.143 | 8.498 ± 0.135 | 0.84 [0.81, 0.88] | 0.68 | +0.025 ± 0.003 | 0.73 ± 0.03 | 0.40 |
| n = 50, (0.5γ*, 0.5β*) | 104 / 52 | 6 / 3 | 533 / 254 | 2.36 / 2.03 | 1.213 ± 0.110 | 1.593 ± 0.105 | 1.31 [1.06, 1.63] | 0.86 | −0.031 ± 0.012 | 1.85 ± 0.49 | 0.56 |
| n = 50, (0.5γ*, 1β*) | 104 / 52 | 6 / 3 | 544 / 258 | 2.36 / 2.06 | 1.928 ± 0.107 | 1.780 ± 0.100 | 0.92 [0.79, 1.07] | 0.85 | +0.009 ± 0.009 | 0.83 ± 0.15 | 0.51 |
| n = 50, (0.5γ*, 1.5β*) | 104 / 52 | 6 / 3 | 516 / 252 | 2.36 / 2.03 | 1.487 ± 0.120 | 0.599 ± 0.117 | 0.40 [0.25, 0.58] | 0.85 | +0.073 ± 0.014 | −0.18 ± 0.16 | 0.52 |
| n = 50, (1γ*, 0.5β*) | 104 / 52 | 6 / 3 | 548 / 266 | 2.36 / 2.03 | 1.469 ± 0.103 | 1.858 ± 0.104 | 1.26 [1.07, 1.51] | 0.86 | −0.023 ± 0.009 | 1.89 ± 0.51 | 0.51 |
| n = 50, (1γ*, 1.5β*) | 104 / 52 | 6 / 3 | 511 / 257 | 2.36 / 2.06 | 2.072 ± 0.127 | 1.408 ± 0.129 | 0.68 [0.54, 0.84] | 0.86 | +0.039 ± 0.011 | 0.36 ± 0.13 | 0.50 |
| n = 50, (1.5γ*, 0.5β*) | 104 / 52 | 6 / 3 | 534 / 253 | 2.36 / 2.03 | 0.328 ± 0.113 | 1.867 ± 0.112 | 5.70 [3.32, 16.57] | 0.87 | −0.118 ± 0.012 | −2.29 ± 0.60 | 0.56 |
| n = 50, (1.5γ*, 1β*) | 104 / 52 | 6 / 3 | 542 / 246 | 2.36 / 2.03 | 1.626 ± 0.117 | 1.457 ± 0.117 | 0.90 [0.72, 1.10] | 0.87 | +0.009 ± 0.009 | 0.63 ± 0.28 | 0.49 |
| n = 50, (1.5γ*, 1.5β*) | 104 / 52 | 6 / 3 | 535 / 251 | 2.36 / 2.03 | 1.554 ± 0.127 | 1.153 ± 0.127 | 0.74 [0.56, 0.95] | 0.87 | +0.031 ± 0.014 | 0.45 ± 0.18 | 0.48 |
| n = 50, exp-01 angles | 104 / 52 | 6 / 3 | 540 / 256 | 2.36 / 2.01 | 2.234 ± 0.096 | 2.188 ± 0.095 | 0.98 [0.86, 1.10] | 0.85 | +0.002 ± 0.006 | 0.95 ± 0.15 | 0.51 |

**Pooled η.** "Circuits + shots" also resamples the circuits, so its CI includes the scatter between circuits.

| circuits | η = ΣΔE_frac / ΣΔE_cz | 95 % CI, shots | 95 % CI, circuits + shots | inverse-variance mean ± SE | χ² / dof (p) | η, readout divided out [95 % CI] | ibm_fez calibration model: η raw / readout removed (approx.) |
|---|---|---|---|---|---|---|---|
| 6 optimal-angle circuits (n = 20, 50, 100 × p = 1, 2) | **0.858** | 0.831–0.885 | 0.819–0.910 | 0.851 ± 0.013 | 2.8 / 5 (0.73) | 0.729 [0.683, 0.777] | 0.734 / 0.43 |
| optimal angles, p = 1 (3) | **0.886** | 0.836–0.940 | 0.819–1.001 | 0.883 ± 0.026 | 0.8 / 2 (0.68) | 0.749 [0.652, 0.860] | 0.872 / 0.56 |
| optimal angles, p = 2 (3) | **0.841** | 0.812–0.871 | 0.791–0.885 | 0.841 ± 0.015 | 0.1 / 2 (0.94) | 0.719 [0.674, 0.768] | 0.668 / 0.39 |
| optimal + the two other β* grid points (8) | **0.864** | 0.838–0.893 | 0.827–0.925 | 0.854 ± 0.013 | 3.9 / 7 (0.79) | 0.732 [0.685, 0.783] | 0.750 / 0.43 |
| 8 off-optimum grid points | **1.003** | 0.927–1.077 | 0.712–1.505 | 0.815 ± 0.035 | 63.5 / 7 (3e-11) | 1.004 [0.812, 1.216] | 0.861 / 0.52 |
| all 15 circuits | **0.909** | 0.880–0.937 | 0.814–1.073 | 0.852 ± 0.012 | 72.0 / 14 (8.4e-10) | 0.805 [0.748, 0.860] | 0.779 / 0.45 |

**Error per two-qubit gate.** λ = 1 − R_rc^(1/N̄), from the readout-corrected retention R_rc and the mean number N̄ of ISA two-qubit gates in an edge's noisy light cone. Every other error (single-qubit gates, idling, the folding X gates) is charged to these gates.

| circuit | N̄ in cone CZ / frac | R, readout divided out: CZ / frac | λ per cone 2q gate, CZ | λ, fractional | λ_frac / λ_cz |
|---|---|---|---|---|---|
| n = 20, p = 1 | 9.7 / 4.8 | 0.959 ± 0.007 / 0.967 ± 0.007 | 4.33 ± 0.74 ·10⁻³ | 6.94 ± 1.44 ·10⁻³ | 1.60 ± 0.43 |
| n = 50, p = 1 | 10.7 / 5.4 | 0.956 ± 0.004 / 0.965 ± 0.004 | 4.14 ± 0.44 ·10⁻³ | 6.60 ± 0.84 ·10⁻³ | 1.59 ± 0.26 |
| n = 100, p = 1 | 10.3 / 5.2 | 0.934 ± 0.003 / 0.952 ± 0.003 | 6.54 ± 0.33 ·10⁻³ | 9.39 ± 0.62 ·10⁻³ | 1.43 ± 0.12 |
| n = 20, p = 2 | 30.4 / 15.2 | 0.933 ± 0.005 / 0.953 ± 0.005 | 2.28 ± 0.17 ·10⁻³ | 3.15 ± 0.33 ·10⁻³ | 1.38 ± 0.18 |
| n = 50, p = 2 | 36.1 / 18.1 | 0.928 ± 0.003 / 0.951 ± 0.003 | 2.05 ± 0.10 ·10⁻³ | 2.79 ± 0.18 ·10⁻³ | 1.36 ± 0.11 |
| n = 100, p = 2 | 34.4 / 17.2 | 0.901 ± 0.002 / 0.928 ± 0.002 | 3.01 ± 0.08 ·10⁻³ | 4.36 ± 0.14 ·10⁻³ | 1.45 ± 0.06 |
| n = 50, exp-01 angles | 10.8 / 5.4 | 0.957 ± 0.005 / 0.960 ± 0.005 | 4.02 ± 0.44 ·10⁻³ | 7.60 ± 0.87 ·10⁻³ | 1.89 ± 0.30 |

The weighted fits over all edges (`device_lambda_fit` vs `lambda_fit` in the records, no CI stored) show the same pattern:

| p | CZ λ, model / device | fractional λ, model / device |
|---|---|---|
| 1 (645 edges) | 2.54 / 4.54 ·10⁻³ | 2.70 / 8.06 ·10⁻³ |
| 2 (177 edges) | 2.38 / 2.49 ·10⁻³ | 1.85 / 3.65 ·10⁻³ |

The device fits have a per-edge residual rms of 0.06–0.10 in ln(zz), against 0.006–0.012 for the model at p = 1, so the edges differ well beyond shot noise.

**Optimisation metrics at the 4 000-sample budget** (`ibm_fez` instances; best r = best sample / E_ground; Wilson 95 % CIs):

| n | uniform: best r, P(gs) | 1+2-flip LS from the same uniform bitstrings: P(gs), best r | SA 100 × 40 sweeps: P(gs), best r (time) | ideal QAOA p = 1 / p = 2: P(gs), best r | device fractional p = 1 / p = 2: P(gs), best r | device CZ p = 1 / p = 2: P(gs), best r | LS from the device shots, p = 1, fractional / CZ: P(gs) |
|---|---|---|---|---|---|---|---|
| 20 | 0.80, 0 (exact 1.9·10⁻⁶) | 0.270 [0.257, 0.284], 1 | 0.63 [0.53, 0.72], 1 (3 ms) | 1.94·10⁻³ / 1.63·10⁻² (exact), 1 / 1 | 1.75·10⁻³ [0.85, 3.6]·10⁻³ / 1.05·10⁻² [0.78, 1.42]·10⁻², 1 / 1 | 1.25·10⁻³ [0.53, 2.9]·10⁻³ / 7.0·10⁻³ [4.9, 10.1]·10⁻³, 1 / 1 | 0.262 [0.248, 0.276] / 0.276 [0.263, 0.290] |
| 50 | 0.48, 0 | 0.042 [0.036, 0.049], 1 | 0.17 [0.11, 0.26], 1 (5 ms) | 0 [0, 9.6·10⁻⁴], 0.880 (noiseless MPS) / – | 0 [0, 9.6·10⁻⁴], 0.840 / 0.920 | 0 [0, 9.6·10⁻⁴], 0.800 / 0.960 | 0.046 [0.039, 0.052] / 0.042 [0.036, 0.048] |
| 100 | 0.366, 0 | 2.5·10⁻⁴ [0.4, 14]·10⁻⁴ (1 hit), 1 | 0.01 [0.002, 0.054], 1 (8 ms) | 0 [0, 9.6·10⁻⁴], 0.802 (noiseless MPS) / – | 0 [0, 9.6·10⁻⁴], 0.743 / 0.842 | 0 [0, 9.6·10⁻⁴], 0.703 / 0.802 | 2.5·10⁻⁴ / 0 (best r 1 / 0.980) |

The sampled ideal means agree with the light-cone energies (|z| ≤ 1.85).

![device retention and η](results/retention_fractional_vs_cz.png)

**Reading.**

1. **Retention.** The fractional compilation keeps more energy than CZ on all six optimal-angle circuits, by 0.008–0.025 (mean 0.016). The difference is significant at p = 2 (3.0, 4.7 and 8.1 SE at n = 20, 50, 100) and at n = 100, p = 1 (3.9 SE). At p = 1 and n ≤ 50 it is +0.008 ± 0.006–0.009. The device keeps 0.89–0.92 (fractional) and 0.88–0.92 (CZ) of the exact energy at p = 1, and 0.87–0.91 and 0.84–0.89 at p = 2. That is r = 0.42–0.44 (p = 1) and 0.54–0.57 (p = 2), against exact 0.47–0.48 and 0.63–0.64.
2. **η: fractional gates cut the energy error by 14 %, not by half.** Pooled over the six optimal-angle circuits η = 0.858 (95 % CI 0.831–0.885 from shots, 0.819–0.910 also resampling circuits). The six circuits are mutually consistent (χ² = 2.8 / 5).
   - **Against the predictions.** The fake:fez model gave ≈ 0.80, the harness rehearsal 0.84 ± 0.06, and the device's own calibration 0.73. At p = 1 the device matches its calibration (0.886 [0.836, 0.940] vs 0.872). At p = 2 it does not (0.841 [0.812, 0.871] vs 0.668). That model value rests on λ₂ fits to 2 000-shot noisy samples at n = 20 (0.62 ± 0.07 there, 2.3 SE from the device's 0.82 ± 0.05).
   - **With readout divided out**, η = 0.729 (0.683–0.777), against ≈ 0.5 in the fake:fez model and ≈ 0.43 (approx.) in the `ibm_fez` model. This excludes both "gate error halved" (0.5) and "no gain" (1).
   - **Against the pre-registered readings.** These were η ≈ 0.8 (gate error halved, plus a readout floor), ≈ 0.5 (whole error halved) and ≥ 1 (RZZ worse than two CZ). The raw 0.86 is closest to the first. With readout removed, however, the gate part of the error is cut by ≈ 27 %, not halved.
3. **Per two-qubit gate, the fractional ISA loses ≈ 1.45× what the CZ ISA loses.** The calibration says 1.04–1.17 (RZZ/CZ medians of the balls), and the model's fitted λ ratio is 1.06 (p = 1).
   - The per-circuit ratio λ_frac / λ_cz is 1.36–1.60 on the six optimal circuits, consistent with η_rc ≈ 0.5 · 1.45.
   - The unmodelled error sits mostly in the fractional ISA. The device's per-gate λ exceeds the model's by 1.8× (CZ) and 3.0× (fractional) at p = 1, and by 1.05× and 2.0× at p = 2.
   - η compares whole ISAs, not RZZ alone. The fractional circuits also use fractional RX(2β) pulses for the mixer and 14–158 X gates from angle folding, while the CZ circuits use RZ–SX–RZ. These cannot be separated here.
4. **The calibration misses 0.01–0.04 of retention at every depth.** At p = 1, where the model is exact, the device is 0.013–0.035 below it (CZ) and 0.018–0.029 below (fractional): z = 2–12 on shot noise alone. More is missed at n = 100 than at n = 20.
   - **p = 2 at n ≥ 50 vs the λ₂ extrapolation.** CZ matched at n = 50 (0.872 ± 0.003 vs 0.862, inside the ±0.01 extrapolation systematic) and was 0.019 low at n = 100. Fractional was 0.016 (n = 50) and 0.039 (n = 100) low.
   - These gaps have the same sign and size as the exact p = 1 gaps at the same n (CZ −0.016 / −0.035, fractional −0.020 / −0.029). The depth extrapolation is therefore not the weak link; the reported gate errors are.
5. **Retention is not flat in n on the device.** From n = 20 to n = 100 it falls by 0.031 ± 0.007 (fractional) and 0.039 ± 0.007 (CZ) at p = 1, and by 0.041 ± 0.005 and 0.046 ± 0.005 at p = 2. The calibrations of the two balls predict 0.017–0.025 of that. The per-edge ⟨ZZ⟩ ratios show why: the share of edges keeping < 0.8 of their exact correlation grows from 0–5 % (n = 20) to 8–21 % (n = 100), while the median drops by only 0.03. The bigger ball contains worse couplers than its calibration reports; nothing indicates a light cone that grows with n.
6. **The grid.** Along the β* row the energy is stationary in β. There, R_frac − R_cz = +0.009 ± 0.009, +0.008 ± 0.006 and +0.009 ± 0.009 at γ = 0.37, 0.74 and 1.11 (slope 0.001 ± 0.017 per rad). So no RZZ angle dependence is visible at this resolution. Both compilations gain 0.024 in R from 0.5γ* to 1.5γ*, alike.
   - **The β pairs.** The 0.5β*/1.5β* pairs have equal exact energies (to 10⁻⁶) but do not agree on the device, and the two ISAs lean opposite ways. The fractional circuits keep 0.027–0.082 more at 1.5β* (2.7–6.3 SE); the CZ circuits keep 0.023–0.094 more at 0.5β* (1.7–7.2 SE).
   - Depolarising noise cannot produce this. A coherent mixer error can, because ∂E/∂β has opposite signs at the two points, and the two ISAs build the mixer differently.
   - This is why the off-optimum η scatter from 0.40 to 5.7 (χ² = 63.5 / 7) and are left out of the headline. Summing each β pair cancels the first-order effect and gives η = 0.81 ± 0.08 (0.5γ*), 0.92 ± 0.06 (γ*) and 1.61 ± 0.17 (1.5γ*). The last value is driven by the CZ circuit at (1.5γ*, 0.5β*), whose R = 0.975 ± 0.009 lies 0.06 above its prediction.
   - **The exp-01 control.** It is also off-optimum: η = 0.98 [0.86, 1.10]. The device still resolves the exact 0.036 loss in r of the transferred angles: 0.035 ± 0.003 (fractional) and 0.032 ± 0.003 (CZ).
7. **No optimisation result, as expected (§5.3).**
   - **n = 20.** The device's P(ground) is 650–5 500 × uniform. At p = 1 it is consistent with the ideal circuit (1.94·10⁻³); at p = 2 it is below it (1.63·10⁻²). But SA reaches 0.63, and 1+2-flip descent reaches 0.27 from uniform bitstrings and 0.24–0.28 from the device's shots.
   - **n ≥ 50.** The device never sampled the ground state. Its best of 4 000 (r = 0.70–0.96) is beaten by SA and local search (r = 1 at every n, ≤ 13 ms).

![grid on both devices](results/grid_landscape.png)

## 6. Discussion & limitations

**What is classically exact.**

- **Energies.** Every energy in this experiment is classically exact at every n. At p ≤ 3 the cones of heavy-hex are trees of ≤ 15 qubits, and the full 144-qubit p = 2 energy costs a few milliseconds of numpy. The same holds up to p = 4, where a cone still cannot close a 12-cycle.
- **Gauge symmetry.** Because the cones are trees, the ±J and weighted instances have *exactly* the QAOA energy of their all-|J| (unfrustrated, bipartite MaxCut) versions. At these depths QAOA cannot see the frustration that defines the ground state.
- **Ground states.** HiGHS proves the ground state in ≤ 115 ms at n = 144, and heavy-hex is planar, so the ±J ground state is polynomial anyway. 1+2-flip local search from 4 000 uniform bitstrings reaches the optimum at n ≤ 50 (and at n = 100 for two of the three instances), and SA at the same budget does at n ≤ 100 on ±J.
- **Ratio.** QAOA's ratio (0.48–0.52 at p = 1, 0.63–0.71 at p = 2, 0.72–0.76 at p = 3) is far below 1.

So there is no optimisation question here, and no claim of advantage is made or possible. The only hardware question is the one the experiment is built for: **how much energy does each gate cost, and do single-pulse RZZ gates halve it?** On `ibm_fez` they do not. They cut the energy error by 14 % (η = 0.86, 95 % CI 0.82–0.91) and its gate part by 27 % (§5.8).

**What the device can certify, and what it cannot.**

- **Checkable at every n.** The device's ⟨H⟩ and its retention are checkable against an exact number at every n, including 144 qubits. This is unlike random-circuit sampling, where the referee runs out at ~40 qubits (docs/04 §2, artefact 12): here a number nobody can check never arises.
- **The fractional-vs-CZ ratio.** η is a ratio of two such checkable numbers on identical qubits and identical logical circuits. Its SE is the shot SE of both jobs plus calibration drift between the two submissions; submit them back-to-back. On `ibm_fez` they were submitted 22 s apart, and the six optimal-angle η agree within shot noise (χ² = 2.8 / 5).
- **P(ground).** It is informative only at n = 20, and even there 1+2-flip descent from uniform bitstrings has P(ground) ≈ 0.6 (0.27 on the `ibm_fez` instance, where the device reaches 1.25·10⁻³–1.05·10⁻²).
- **Best-of-4 000.** At n ≥ 50 it is beaten by local search from uniform samples. The device's raw samples cannot win any optimisation metric against the classical baselines of §5.3. After the same local search, the repaired device samples are only as good as the repaired uniform ones (rehearsal, n = 20: P(ground) 0.56–0.59 after local search from the noisy samples vs 0.61 from uniform; n = 100: best 0.941 from both). On `ibm_fez`, n = 20: 0.24–0.28 from the device's shots vs 0.27 from uniform.
- **Not certifiable.** The output distribution at n = 144 is not checkable classically in full (noisy MPS at p = 2 already takes > 100 min per 1 000 shots at n = 50). Nothing in the analysis depends on it.

**What the noise model predicts.** The raw energy-error ratio is η ≈ 0.80 at p = 1, 0.75 at p = 2 and 0.66 at p = 3. With readout divided out it is ≈ 0.51, 0.55 and 0.57. So in the model the fractional gates do halve the *gate* part of the energy error. What keeps the raw η near 0.8 is readout error. It is identical for both compilations (per-edge readout factor ≈ 0.95) and makes up 55–65 % of the CZ circuit's energy error at p = 1, and 38 % at p = 2.

Smaller effects pull both ways:

- The snapshot's calibrated RZZ couplers have a median error (4.7·10⁻³ over the 127 calibrated ones) 1.2× its CZ median (3.9·10⁻³). On the selected qubits, after the fill, the two medians are equal (3.3–3.7·10⁻³).
- The CZ compilation also carries 2.2–2.8× more single-qubit gates and a longer gate time.
- The fractional circuits carry 16–220 extra X gates from angle folding.

The per-gate fits agree: λ ≈ 0.0036 (CZ) and 0.0035 (fractional) per two-qubit gate of the noisy light cone at p = 1, and the fractional cone holds half as many gates (5 vs 10 at p = 1, 17 vs 35 at p = 2).

What the device adds is exactly what the model lacks:

- an angle-dependent RZZ error: real fractional gates are calibrated per angle range, and the 3 × 3 grid is the test;
- leakage and crosstalk, which affect a longer CZ sequence more;
- coherent errors.

A device η well above the model's 0.8 at fixed readout would mean the single-pulse RZZ is worse per gate than the snapshot says.

**What the device says (§5.8).** On `ibm_fez`, over the six optimal-angle circuits, η = 0.86 (0.82–0.91) raw and 0.73 (0.68–0.78) with readout divided out. The device's own calibration predicted ≈ 0.73 and ≈ 0.43 (fake:fez: ≈ 0.80 and ≈ 0.5).

- **By depth.** At p = 1 the raw η matches the calibration (0.89 vs 0.87). At p = 2 the predicted extra gain does not appear (0.84 vs 0.67).
- **Per gate.** Per two-qubit gate of the noisy light cone, the fractional circuits lose ≈ 1.45× what the CZ circuits lose (1.36–1.60 over the six circuits). The calibrated RZZ/CZ error ratio on these qubits is 1.04–1.17.
- **Unmodelled error.** At p = 1 the device's per-gate error is 3.0× the model's for the fractional ISA and 1.8× for CZ.
- **Verdict.** In situ the single-pulse RZZ is worse than its calibration says, measured together with the fractional RX mixer and the folding X gates, which this comparison cannot separate.
- **The grid.** The β* row shows no RZZ angle dependence (slope 0.001 ± 0.017 per rad of γ). Off β*, the 0.5β*/1.5β* pairs disagree in opposite directions in the two ISAs. That is a coherent error, consistent with a mixer-angle error, and it makes those circuits' η (0.40–5.7) unusable for the gate comparison.

**Limitations.**

- The noise model is gate-local depolarising + thermal relaxation + readout: no crosstalk, no leakage, no idle decoherence (the ISA circuits have no delays), no coherent over-rotation.
- The p = 2 predictions at n ≥ 50 rest on the per-gate model with λ₂ fitted on one sampled n = 20 circuit. Its transfer across n is checked only at p = 1 (§5.5). p = 3 reuses λ₂.
- The selection on fake:fez fills 49 uncalibrated RZZ couplers with CZ errors. On a real backend, uncalibrated couplers are dropped instead.
- The sampled rehearsal is limited to n ≤ 100 at p = 1 and n = 20 at p = 2 (MPS cost).
- One device snapshot, two instance families, three instances.
- **Hardware.** One `ibm_fez` run per compilation, one calibration, one ±J instance per n. The instances differ from the fake:fez ones, because the selection follows the live graph.
- **What η compares.** η compares whole ISAs. The fractional circuits also differ in single-qubit gates (fractional RX for the mixer, 14–158 X gates from angle folding).
- **Per-gate numbers.** The device λ fits leave per-edge residuals of 0.06–0.10 in ln(zz). The per-gate numbers summarise the data; they are not a validated per-gate error model.

Harness behaviours worked around inside this folder (`hw.pin_layouts`, `hw.install_rehearsal_sampler`), reported, not patched in qcore:

- `fold_rzz` drops the TranspileLayout whenever it folds an angle, so `physical_qubits` of a `--fractional` item read 0…155 and an Estimator job would map observables wrongly.
- Logical circuits are placed by VF2 at opt-level 2/3, differently per compilation. The harness pins hand-laid full-width circuits since 2026-10-08; this folder pins its logical circuits by label.
- The harness's local Sampler cannot run noisy circuits wider than ~30 qubits (Aer picks statevector).
- A fake `--fractional` rehearsal would use the snapshot's RZZ errors, 49 of which are uncalibrated placeholders (≥ 0.5).

**Scaling.**

- **QPU cost.** It grows with circuits, not qubits: a 144-qubit circuit costs the same ≈ 1.4 QPU s per 4 000 shots as a 20-qubit one.
- **Energy error.** It grows with the number of gates in an edge's noisy light cone. That number is independent of n: ≈ 10 CZ at p = 1 and ≈ 30–35 at p = 2.
- **Consequence.** The retention per circuit should be flat in n, the main reason native-graph QAOA "scales" on hardware (Harrigan et al.). On `ibm_fez` it was not quite flat. R fell by 0.03–0.05 from n = 20 to n = 100, about twice what the calibrations of those qubits predict. Per edge, this is a growing tail of bad couplers in the larger ball, not a growing light cone (§5.8).

## 7. Reproduce

```bash
cd experiments/47-heavy-hex-qaoa-fractional
uv sync
uv run pytest -q                       # 20 tests, 21 s
uv run python run.py --quick           # n ∈ {20, 50}, p = 1, both compilations: 78 s
uv run python run.py                   # the hardware script's --full plan (37 circuits per compilation): 27 min
uv run python run.py --replot          # redraw the figures from results/results.json
uv run python scripts/hardware_run_ibm.py --backend fake:fez [--fractional]          # dry runs
uv run python scripts/analyse_hardware_offline.py      # §5.8 from the two ibm_fez records, no IBM access: 26 s
uv run python run.py --replot          # the figures then include the ibm_fez device points
```

The hardware commands are in `scripts/HARDWARE.md`. Outputs:

- `results/results.json`: every number in §5.
- `results/circuits.csv`: one row per circuit, both compilations.
- `results/retention_fractional_vs_cz.png`, `results/ratio_vs_n.png`, `results/grid_landscape.png`.
- `results/run.log`.
- `results/hardware/{cz,fractional}/`: the dry-run, fake:fez rehearsal, and `ibm_fez` pending and finished records.
- `results/hardware/ibm_fez_offline_analysis.json`: every number in §5.8 not read directly from the records (bootstrap CIs, pooled η, SA and ideal sampler on the `ibm_fez` instances).

Code:

- `src/heavyhex_qaoa/graphs.py`: calibration, good graph, selection, instances, edge colouring.
- `lightcone.py`: exact energies and angle optimisation.
- `classical.py`: ILP, brute force, SA, local search, statistics.
- `circuits.py`: the logical circuit.
- `noise.py`: noise model, light-cone density matrices, rehearsal sampler.
- `hw.py`: the plan shared with the hardware script, layout pinning, analysis.

Simulators used outside qcore's backend registry, because qcore lacks these features:

- own numpy light-cone statevectors, checked against qcore's `aer` statevector in the tests;
- Aer density-matrix and MPS methods with a device noise model (qcore's `aer` backend has no noise model or method choice for wide circuits);
- `qcore.hwjob` for transpilation and the hardware path.

## References

- E. Farhi, J. Goldstone, S. Gutmann, *A Quantum Approximate Optimization Algorithm*, arXiv:1411.4028 (2014).
- Z. Wang, S. Hadfield, Z. Jiang, E. Rieffel, *Quantum approximate optimization algorithm for MaxCut: a fermionic view*, Phys. Rev. A 97, 022304 (2018), arXiv:1706.02998.
- E. Farhi, D. Gamarnik, S. Gutmann, *The Quantum Approximate Optimization Algorithm Needs to See the Whole Graph*, arXiv:2004.09002 (2020).
- M. P. Harrigan et al., *Quantum approximate optimization of non-planar graph problems on a planar superconducting processor*, Nature Physics 17, 332 (2021), arXiv:2004.04197.
- J. Weidenfeller et al., *Scaling of the quantum approximate optimization algorithm on superconducting qubit based hardware*, Quantum 6, 870 (2022), arXiv:2202.03459.
- E. Pelofske, A. Bärtschi, S. Eidenbenz, *Quantum Annealing vs. QAOA: 127 Qubit Higher-Order Ising Problems on NISQ Computers*, arXiv:2301.00520 (2023); *Short-depth QAOA circuits and quantum annealing on higher-order Ising models*, npj Quantum Inf. (2024), arXiv:2312.00997.
- N. Earnest, C. Tornow, D. J. Egger, *Pulse-efficient circuit transpilation for quantum applications on cross-resonance-based hardware*, Phys. Rev. Research 3, 043088 (2021), arXiv:2105.01063.
- L. Zhou, S.-T. Wang, S. Choi, H. Pichler, M. D. Lukin, *Quantum Approximate Optimization Algorithm: Performance, Mechanism, and Implementation on Near-Term Devices*, PRX 10, 021067 (2020), arXiv:1812.01041.
- F. Barahona, *On the computational complexity of Ising spin glass models*, J. Phys. A 15, 3241 (1982).
- IBM Quantum documentation, *Fractional gates* (RZZ(θ), RX(θ) on Heron), docs.quantum.ibm.com (2024–2025).
- This repository: experiment 01 (angle transfer, `../01-qaoa-maxcut-scaling`), 34 (noisy warm-start QAOA), 38 (first ibm_fez run), `docs/05-hardware-runs.md` §5 row 47, `docs/04-cross-experiment-findings.md` §5.

