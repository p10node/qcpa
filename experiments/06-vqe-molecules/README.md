# VQE on H2 and LiH at 4-6 qubits: separating ansatz expressivity from trainability, and pricing the shots

**Abstract.** We run VQE on H2 / STO-3G (4 qubits, 12 bond lengths from 0.30 to 2.50 A) and on LiH / STO-3G in a 6-qubit sigma active space (6 bond lengths from 1.00 to 3.00 A), by exact statevector simulation, comparing a hardware-efficient ansatz at depth L = 1 and 2 against a first-order-Trotter UCCSD assembled from Jordan-Wigner Pauli exponentials. Every geometry is attacked by eight runs: COBYLA from four initialisations, and Adam and L-BFGS on exact parameter-shift gradients (the four-term rule for the excitation parameters) from two each. UCCSD is exact at all 18 geometries with 3 and 8 parameters; no hardware-efficient circuit reaches chemical accuracy at any LiH geometry in 96 runs, and the HEA-L2 curve that does look reasonable on H2 is produced by 1 successful run in 8. A depth scan at the equilibria separates the two failure modes: HEA-L1 on LiH is an expressivity wall (every optimiser stops at the Hartree-Fock energy), whereas HEA-L2 and HEA-L4 are a trainability wall (COBYLA and Adam stop at 19.2 / 19.6 and 12.1 / 19.0 mHa while L-BFGS reaches 4.6 and 3.1 mHa from the same starts), and only the 108-parameter HEA-L8 becomes chemically accurate. A gradient-variance scan over n = 2-8 and L = 1-8 reproduces the barren plateau for a global observable at every depth (variance ~ 0.56^n already at L = 1) but not for the local Z_0 Z_1 observable at L <= 2, which the narrow light cone of a linear CX ladder explains. Finally, sampling the converged H2 energy with 50 000 shots costs 1.45 mHa of RMSE against a variational error of 1.7e-8 mHa: at this size the shot budget, not the ansatz, sets the accuracy. All reference energies come from exact diagonalisation, so no advantage is claimed - the experiment is a measurement of why VQE at 4-6 qubits is a benchmark instrument rather than a method, and of what sample-based diagonalisation removes.

## 1. Background & gap

The variational quantum eigensolver (Peruzzo et al., arXiv:1304.3061) prepares a parameterised state |psi(theta)> on a quantum device, measures <psi(theta)|H|psi(theta)> for a qubit-mapped electronic Hamiltonian, and hands the value to a classical optimiser. It became the canonical NISQ chemistry algorithm because the circuit depth is shallow and the optimisation absorbs some coherent error. The two-qubit H2 demonstration of O'Malley et al. (arXiv:1512.06860) and the hardware-efficient ansatz (HEA) of Kandala et al. (arXiv:1704.05018) set the template that most later work follows: pick a molecule, pick one ansatz, run one optimiser, plot a dissociation curve.

Three results have since undermined that template.

- **Barren plateaus.** McClean et al. (arXiv:1803.11173) showed that for a sufficiently deep hardware-efficient circuit with random initialisation, the gradient of any parameter concentrates exponentially in the qubit count, so the landscape is flat almost everywhere. Cerezo et al. (arXiv:2001.00550) refined this: the decay also depends on the *cost function*, with global observables producing plateaus even at depth one, while local observables on shallow circuits stay trainable. Larocca et al. (arXiv:2405.00781) review the current picture, and Cerezo et al. (arXiv:2312.09121) press the uncomfortable corollary that architectures provably free of barren plateaus tend to be the ones a classical computer can simulate anyway. The general VQA literature (arXiv:2604.07909) now treats trainability, not coherence time, as the binding constraint.
- **Ansatz structure beats ansatz size.** Chemically motivated ansaetze (UCCSD, arXiv:1701.02691; the adaptive ADAPT-VQE, arXiv:1812.11173) use orders of magnitude fewer parameters than a hardware-efficient circuit of comparable depth and retain the particle-number and spin symmetries of the problem.
- **VQE is being displaced.** Sample-based quantum diagonalisation / quantum-selected configuration interaction (arXiv:2405.05068; arXiv:2302.11320) uses the quantum device only to *sample* configurations and then diagonalises a classical subspace Hamiltonian. That removes the variational optimisation loop, the barren plateau, and most of the shot cost from the critical path, and it is what recent large-scale quantum chemistry demonstrations actually run.

**Gap.** Published VQE benchmarks rarely separate the two reasons a run can fail. If VQE misses the exact energy, is the target state outside the ansatz manifold (*expressivity*) or inside it but unreachable by the optimiser (*trainability*)? They also rarely price the measurement: the reported energy is an exact statevector expectation, and no shot budget is attached. This experiment does both, on a harness small enough to be exactly diagonalised, and it varies the observable in the barren-plateau scan rather than fixing one.

## 2. Problem formulation

**Electronic Hamiltonian.** In the STO-3G molecular-orbital basis produced by a restricted Hartree-Fock calculation (pyscf via openfermionpyscf),

  H = E_nuc + E_core + sum_{pq} h_pq a_p^dagger a_q + (1/2) sum_{pqrs} h_pqrs a_p^dagger a_q^dagger a_r a_s,

with the sums over the spin-orbitals kept in the active space. The Jordan-Wigner transform maps a_p to ((X_p + i Y_p)/2) Z_0...Z_{p-1}, producing a real Pauli sum H = sum_k c_k P_k which is converted to a `qcore.Hamiltonian` by `molecules.to_qcore` (openfermion's term key `((q, 'X'), ...)` is already indexed by qubit, which is exactly the qcore string convention `paulis[q]`). openfermion interleaves spins, so spin-orbital 2p is the alpha spin of spatial orbital p and the Hartree-Fock determinant is |1...1 0...0> with `n_electrons` ones. The constant is retained, so `<HF|H|HF>` equals the pyscf SCF energy exactly (tested) and `H.eigmin()` is the full-configuration-interaction (FCI) energy of the simulated space.

**Systems.**

| system | active space | qubits | electrons | Pauli terms |
|---|---|---|---|---|
| H2 / STO-3G | full (2 spatial orbitals) | 4 | 2 | 15 |
| LiH / STO-3G | freeze Li 1s, keep the sigma manifold {1, 2, 5} | 6 | 2 | 118 |

For LiH the two virtual orbitals 3 and 4 are the exactly degenerate pi pair; they carry almost none of the correlation of a sigma bond, so `molecules.sigma_active_space` detects the degeneracy and drops them, keeping orbital 5 (the highest sigma virtual). This is a deliberate deviation from "drop the highest virtuals": the [1, 2, 3] active space of the same size recovers 4-19 % of the full-space correlation energy, while [1, 2, 5] recovers 87-99 %.

**Targets and metrics.** For each geometry we report the RHF energy E_HF, the full-space FCI energy E_FCI(full) from pyscf, and E_FCI(as) = `H.eigmin()`, the exact ground state of the *simulated* qubit Hamiltonian. VQE is scored against E_FCI(as), since that is the best any circuit on those qubits can do; the active-space truncation error E_FCI(as) - E_FCI(full) is reported separately. Error is in milli-Hartree, chemical accuracy is 1 kcal/mol = 1.6 mHa, and correlation energy recovered is 100 (E_HF - E_VQE) / (E_HF - E_FCI(as)).

## 3. Method

**Hardware-efficient ansatz (HEA-L).** Prepare |HF>, then repeat L times: RY(theta) and RZ(theta) on every qubit, then a CX ladder CX(0,1), CX(1,2), ..., CX(n-2,n-1); finish with one more RY+RZ layer. 2n(L+1) parameters, L(n-1) CX gates. Every parameter is the angle of a single Pauli rotation, so the two-term parameter-shift rule is exact. Note that theta = 0 is *not* the Hartree-Fock state for this ansatz: the rotations become identities but the CX ladders still act, mapping |HF> to a different computational-basis state.

**UCCSD ansatz.** One first-order Trotter step of exp(T - T^dagger) applied to |HF>, with one parameter per spin-conserving single and double excitation. Under Jordan-Wigner,

  a_a^dagger a_i - a_i^dagger a_a = (i/2) [ Y_i Z...Z X_a - X_i Z...Z Y_a ],

  a_b^dagger a_a^dagger a_j a_i - h.c. = (i/8) sum_{k=1}^{8} s_k P_k,

the eight-term double-excitation decomposition with patterns XXXY, XXYX, XYYY, YXYY (sign +) and XYXX, YXXX, YYXY, YYYX (sign -) on (i, j, a, b), and Z strings on the qubits strictly between i and j and strictly between a and b. Both decompositions are checked term by term against `openfermion.transforms.jordan_wigner` in the test suite. Each Pauli exponential is compiled by `ansatz.pauli_exp` as: basis change (H for X, Sdg then H for Y), CX ladder over the support, RZ(2 theta) = exp(-i theta Z) on the last qubit, then uncompute. theta = 0 reproduces |HF> exactly.

**Optimisers.** Three, all from `qcore.optim`, each started from the zero (HF) point and three random points drawn uniformly from [-pi, pi]:

- `cobyla` - derivative-free trust region, all four initialisations.
- `adam` on an exact parameter-shift gradient.
- `lbfgs` on the same gradient - included as a *trainability probe*: if a quasi-Newton method with exact gradients reaches an energy that COBYLA and Adam miss, the state was inside the ansatz manifold and the gap was optimisation, not representability.

The parameter-shift rule is the general one of Wierichs et al. (arXiv:2107.12390): for a generator with R equidistant frequencies, f'(0) = sum_{mu=1}^{2R} (-1)^{mu-1} f(x_mu) / (4 R sin^2(x_mu/2)) with x_mu = (2 mu - 1) pi / (2R). HEA parameters are single Pauli rotations (R = 1, the familiar two-term rule). A UCCSD parameter drives a product of commuting Pauli exponentials whose combined generator has eigenvalues {0, +1, -1}, so its energy is a degree-2 trigonometric polynomial and needs the four-term rule (R = 2). Both are verified against central finite differences in the test suite. The reported energy of a run is the lowest energy at a point the optimiser actually visited, together with the parameters that produced it; gradient-shift evaluations are counted in `nfev` but are not eligible as solutions.

**Barren-plateau scan.** For the HEA with n in {2, 4, 6, 8} and L in {1, 2, 4, 8}, draw 100 parameter vectors uniformly from [-pi, pi]^P and compute dE/dtheta_1 by the exact two-term shift, for three observables: the local H = Z_0 Z_1 used by McClean et al., a random 2-local Ising operator normalised to unit coefficient norm, and the global H = Z_0 Z_1 ... Z_{n-1}. Reporting all three is necessary here because the linear CX ladder has a narrow light cone (see Results). Variances carry bootstrap 95 % confidence intervals.

**Shot-noise check.** At the H2 equilibrium, the converged parameters are re-evaluated with `backend.expval(..., shots=k)`, which partitions H into qubit-wise-commuting groups, rotates each into the Z basis and samples it with k shots per group, for k = 1000 and 10000, repeated 20 times.

**Classical baselines.** RHF (the reference the ansatz starts from) and FCI, both exact from pyscf; and `Hamiltonian.eigmin()`, exact diagonalisation of the simulated qubit Hamiltonian. At 4-6 qubits all three cost milliseconds, which is the honest framing for everything below.

## 4. Experimental setup

| item | value |
|---|---|
| molecules | H2 / STO-3G (4 qubits, 15 Pauli terms); LiH / STO-3G, Li 1s frozen, pi virtuals dropped (6 qubits, 118 terms) |
| geometries | H2: 12 points, 0.30-2.50 A (includes 0.7414); LiH: 6 points, 1.00-3.00 A (includes 1.5949) |
| ansaetze | HEA-L1, HEA-L2, UCCSD |
| initialisations | zero (HF) + 3 random, uniform on [-pi, pi] |
| optimisers | COBYLA, maxiter = max(200, 30 P), all 4 initialisations; Adam (lr 0.1, 80 steps) and L-BFGS (100 iterations) on exact parameter-shift gradients, from 2 initialisations each (8 runs per geometry per ansatz) |
| depth scan | at the equilibrium geometry: HEA with L in {1, 2, 4} (H2) and {1, 2, 4, 8} (LiH), plus UCCSD; L-BFGS raised to 120 iterations from all 4 initialisations |
| barren-plateau scan | n in {2, 4, 6, 8} x L in {1, 2, 4, 8} x 3 observables x 100 random parameter draws; bootstrap 95 % CI, 1000 resamples |
| shot-noise check | H2 equilibrium, 1000 and 10000 shots per qubit-wise-commuting group (5 groups), 20 repeats |
| backend | qcore `qulacs` (native `Observable` expectation), exact statevector, no noise model |
| seed | 0 (`--seed`) |
| hardware | Apple Silicon laptop, Python 3.13.5, qcore 0.1.0 |
| energy evaluations | 924 891 total (565 422 curves, 349 869 depth scan, 9 600 gradient scan) |
| wall clock, full run | 628.5 s |
| wall clock, `--quick` | 20-30 s |
| tests | 20 tests, ~22 s |

## 5. Results

### 5.1 Cost and accuracy of each ansatz

All errors are against E_FCI(as), in mHa, over every geometry of that molecule; "chem. acc." counts geometries within 1.6 mHa. `nfev` is the energy-evaluation count of the winning run and of all 8 runs together.

| system / ansatz | params | depth | CX | mean \|err\| | median \|err\| | max \|err\| | chem. acc. | mean corr. recovered | nfev (best) | nfev (all) |
|---|---|---|---|---|---|---|---|---|---|---|
| H2 / HEA-L1  | 16 |   8 |   3 | 8.96   | 1.1e-3  | 61.09   | 8/12 | 93.27 % | 715  | 7 979 |
| H2 / HEA-L2  | 24 |  12 |   6 | 1.32   | 9.7e-7  | 8.37    | 9/12 | 99.33 % | 2 608 | 13 258 |
| H2 / UCCSD   |  3 | 113 |  64 | 1.7e-9 | 4.8e-11 | 1.1e-8  | 12/12 | 100.00 % | 142 | 2 956 |
| LiH / HEA-L1 | 24 |  10 |   5 | 36.44  | 24.18   | 86.79   | 0/6 | 0.18 %  | 1 560 | 12 968 |
| LiH / HEA-L2 | 36 |  14 |  10 | 17.85  | 11.21   | 50.84   | 0/6 | 50.74 % | 6 130 | 23 241 |
| LiH / UCCSD  |  8 | 436 | 272 | 3.7e-6 | 1.3e-7  | 2.0e-5  | 6/6 | 100.00 % | 374 | 9 641 |

UCCSD is exact to 10^-8 mHa on H2 and 2x10^-5 mHa on LiH at every geometry, with 3 and 8 parameters. It pays for that in circuit structure, not in parameters: 272 CX gates and depth 436 for LiH, against 10 CX and depth 14 for HEA-L2. On a real device that trade is currently fatal for UCCSD and is exactly why hardware-efficient circuits were proposed; in a noiseless simulator it is free, so what remains visible here is the optimisation behaviour.

![dissociation curves](results/dissociation.png)

In the LiH panel the Hartree-Fock curve (grey dashed, drawn on top) and the HEA-L1 curve are indistinguishable: a single CX ladder on 6 qubits recovers 0.18 % of the correlation energy on average, i.e. nothing. HEA-L2 tracks FCI to a few mHa near equilibrium and then falls back onto HF at R = 2.5 A. On H2, both HEA depths follow FCI until the bond is stretched past ~1.6 A, where the ground state becomes strongly multi-reference and the runs start landing in local minima.

![error vs bond length](results/error_vs_bond.png)

### 5.2 How often does a single VQE run succeed?

Each point of each curve was attacked by 8 independent runs. Counting the individual runs rather than the best of them:

| system / ansatz | runs within chemical accuracy | COBYLA | Adam + shift | L-BFGS + shift |
|---|---|---|---|---|
| H2 / HEA-L1  | 16/96  (17 %) | 11/48 | 4/24 | 1/24 |
| H2 / HEA-L2  | 16/96  (17 %) | 5/48  | 3/24 | 8/24 |
| H2 / UCCSD   | 88/96  (92 %) | 44/48 | 20/24 | 24/24 |
| LiH / HEA-L1 | 0/48   (0 %)  | 0/24  | 0/12 | 0/12 |
| LiH / HEA-L2 | 0/48   (0 %)  | 0/24  | 0/12 | 0/12 |
| LiH / UCCSD  | 25/48  (52 %) | 6/24  | 7/12 | 12/12 |

The single most reliable configuration in the whole experiment is UCCSD started from the Hartree-Fock state and optimised by L-BFGS on exact gradients: 36/36 runs chemically accurate. The worst is any HEA on LiH: 0/96. Note also the HEA-L2 dissociation curve is "best of 8" and is therefore *better* than a practitioner running once would see: at the H2 equilibrium, 7 of its 8 runs finish between 9.5 and 2057 mHa and only one (L-BFGS from a random start) reaches 2x10^-4 mHa.

![convergence at the equilibrium geometries](results/convergence.png)

### 5.3 Expressivity or trainability? A depth scan at the equilibrium

Same geometry, same budget structure, but L-BFGS is given 120 iterations from all four initialisations, so the column "L-BFGS" is close to the best energy the manifold contains.

**H2 at R = 0.7414 A** (correlation energy to recover: 20.586 mHa)

| ansatz | params | depth | CX | COBYLA | Adam | L-BFGS | best | corr. recovered |
|---|---|---|---|---|---|---|---|---|
| HEA-L1 | 16 |   8 |  3 | 2.1e-3  | 5.3e-3 | 1.8e-8 | 1.8e-8 | 100.00 % |
| HEA-L2 | 24 |  12 |  6 | 9.489   | 11.045 | 6.9e-7 | 6.9e-7 | 100.00 % |
| HEA-L4 | 40 |  20 | 12 | 1.2e-3  | 4.3e-3 | 0.0    | 0.0    | 100.00 % |
| UCCSD  |  3 | 113 | 64 | 8.0e-11 | 1.5e-4 | 1.7e-11 | 1.7e-11 | 100.00 % |

**LiH at R = 1.5949 A** (correlation energy to recover: 19.120 mHa)

| ansatz | params | depth | CX | COBYLA | Adam | L-BFGS | best | corr. recovered |
|---|---|---|---|---|---|---|---|---|
| HEA-L1 |  24 | 10 |  5 | 19.125 | 19.333 | 18.872 | 18.872 | 1.29 % |
| HEA-L2 |  36 | 14 | 10 | 19.201 | 19.589 | 4.608  | 4.608  | 75.90 % |
| HEA-L4 |  60 | 22 | 20 | 12.092 | 18.956 | 3.101  | 3.101  | 83.78 % |
| HEA-L8 | 108 | 38 | 40 | 0.390  | 0.179  | 0.042  | 0.042  | 99.78 % |
| UCCSD  |   8 | 436 | 272 | 1.0e-6 | 8.4e-4 | 2.4e-8 | 2.4e-8 | 100.00 % |

This separates the two failure modes cleanly.

1. **HEA-L1 on LiH is an expressivity wall.** Every optimiser, including L-BFGS with exact gradients from four starts, stops at 18.87-19.33 mHa, i.e. the Hartree-Fock energy (19.120 mHa above FCI). One CX ladder on 6 qubits cannot build the required superposition, so no amount of optimisation helps.
2. **HEA-L2 and HEA-L4 on LiH are a trainability wall.** COBYLA and Adam stop at 19.2 and 19.6 mHa at L = 2 (again the HF energy) and at 12.1 and 19.0 mHa at L = 4, while L-BFGS reaches 4.61 and 3.10 mHa from the same initialisations. The state was in the manifold all along; two of the three optimisers could not find it. The same effect is visible on H2, where COBYLA and Adam miss the exact answer at L = 2 (9.5 and 11.0 mHa) but get within 5e-3 mHa of it at L = 1 and L = 4.
3. **Over-parameterisation helps, at a price.** HEA-L8 on LiH (108 parameters, 40 CX, depth 38) is the only HEA that reaches chemical accuracy on LiH (0.042 mHa, 99.8 % of the correlation energy), and at that width even COBYLA gets to 0.39 mHa - consistent with the over-parameterisation picture in which the landscape becomes benign once the parameter count exceeds the dimension of the reachable manifold. The cost is 134 048 energy evaluations at one geometry, versus 13 139 for UCCSD, which is exact.

### 5.4 Barren plateaus depend on the observable, not just the depth

Var over 100 random parameter vectors of dE/dtheta_1 for the hardware-efficient ansatz, and the fitted decay base b in Var ~ b^n over n = 2, 4, 6, 8:

| layers L | H = Z_0 Z_1 | random 2-local | H = Z_0 Z_1 ... Z_{n-1} |
|---|---|---|---|
| 1 | 0.856 | 0.687 | 0.563 |
| 2 | 0.834 | 0.639 | 0.500 |
| 4 | 0.724 | 0.543 | 0.470 |
| 8 | 0.527 | 0.497 | 0.494 |

![barren-plateau scan](results/barren_plateau.png)

- For the **global** observable the variance halves per qubit at *every* depth, including L = 1 (b = 0.56): 1.20e-1 at n = 2 down to 4.70e-3 at n = 8. This is the cost-function-induced plateau of Cerezo et al. (arXiv:2001.00550) and it appears in a circuit far too shallow to be a 2-design.
- For the **local** observable Z_0 Z_1 the variance is essentially flat in n at L = 1 and L = 2 (4.6e-2 at n = 4 versus 4.4e-2 at n = 8), and only starts to decay at L = 4 and L = 8 (3.2e-3 at n = 8, b = 0.53). The reason is structural: propagating Z_0 Z_1 back through one CX ladder gives Z_1, and the ladder only widens the backward light cone by about one qubit per layer, so at small L most of the register cannot influence the cost at all. With L = 1 and n >= 4 the gradient of a first-layer parameter on a qubit outside the cone is *exactly* zero, not merely small. A gradient-variance scan that fixes one local observable and one linear entangler can therefore miss the plateau entirely; reporting the observable is as important as reporting the depth.
- The random 2-local observable sits between the two, as expected (b = 0.69 down to 0.50).

With 100 draws the relative standard error on a variance is about 14 %; the bootstrap 95 % intervals are plotted and stored in `results.json`.

### 5.5 What the shots cost

Converged parameters at the H2 equilibrium, re-evaluated with a finite shot budget. H2's 15 Pauli terms partition into 5 qubit-wise-commuting groups, so "1000 shots" means 1000 per group, 5000 in total, for **one** energy evaluation. 20 repeats.

| ansatz | shots / group | total shots | bias (mHa) | std (mHa) | RMSE (mHa) |
|---|---|---|---|---|---|
| HEA-L1 | 1 000  | 5 000  | -1.17 | 6.39 | 6.34 |
| HEA-L1 | 10 000 | 50 000 | +0.60 | 1.87 | 1.92 |
| HEA-L2 | 1 000  | 5 000  | -0.42 | 6.51 | 6.36 |
| HEA-L2 | 10 000 | 50 000 | -0.35 | 1.85 | 1.84 |
| UCCSD  | 1 000  | 5 000  | -0.42 | 4.78 | 4.68 |
| UCCSD  | 10 000 | 50 000 | +0.06 | 1.48 | 1.45 |

UCCSD's *exact* error at this geometry is 1.7e-8 mHa. Sampling it with 50 000 shots turns that into 1.45 mHa - just inside chemical accuracy, and four to nine orders of magnitude worse than the variational error. Pushing the statistical error to 0.5 mHa needs (1.45/0.5)^2 ~ 8.4x more shots, i.e. ~4x10^5 shots per energy evaluation; multiplied by the 374 evaluations of the winning LiH UCCSD run that is ~1.6x10^8 measurements for a single point of a single curve, on a 4-6 qubit problem that exact diagonalisation solves in milliseconds. On this harness the shot budget, not the ansatz and not the optimiser, is what sets the achievable accuracy.

## 6. Discussion & limitations

**What the data supports.**

1. A chemically motivated ansatz beats a hardware-efficient one on every axis we can measure here except gate count. UCCSD is exact at all 18 geometries with 3-8 parameters and 92 % / 52 % of its individual runs chemically accurate; no HEA reaches chemical accuracy at any LiH geometry in 96 runs.
2. Reporting only "best of N restarts" hides the real behaviour. The HEA-L2 curve looks respectable near equilibrium but is produced by 1 successful run in 8.
3. Expressivity and trainability failures look identical in a dissociation plot and are easy to separate with a stronger optimiser: L-BFGS on exact parameter-shift gradients turns an apparent 19 mHa "HEA cannot do LiH" into a 4.6 mHa "COBYLA and Adam cannot find it".
4. The barren-plateau phenomenon is as much about the cost function as about the circuit. In our scan the global observable decays exponentially at depth one; the local observable with a linear CX ladder barely decays at all until L = 4.
5. Shot noise dominates everything else at this scale.

**What it does not support.** Nothing here is evidence for or against quantum advantage. Every reference number in this README was produced by exact diagonalisation of a 16- or 64-dimensional matrix. There is no baseline a quantum computer could beat, because the problems are trivial classically; coupled cluster, DMRG and selected CI solve molecules far beyond where any of this would run.

**Limitations, stated plainly.**

- *Noiseless simulation hides the actual obstacle.* We report the exact expectation value and a shot-noise estimate, but no gate error, no decoherence, no readout error and no mitigation. On hardware, UCCSD's 272 CX gates for a 6-qubit LiH active space would be the dominant error source, and the conclusion "UCCSD beats HEA" could invert. The honest statement is: in the absence of hardware noise, structure wins; hardware noise is what made people use unstructured circuits in the first place.
- *4-6 qubits is a pedagogy and benchmarking regime.* The LiH active space was chosen so the whole thing is exactly diagonalisable, which means every "success" here is a success at reproducing a number we already had. Results at this size extrapolate to nothing.
- *The barren-plateau scan uses one entangler topology.* A linear CX ladder has an unusually narrow light cone; a ring or all-to-all entangler would scramble faster and would show the local-observable plateau at smaller L. The scan also probes theta_1 only.
- *The optimiser budget is finite and the comparison is budget-dependent.* Every claim of the form "optimiser X fails" means "fails within the budget in section 4". L-BFGS is included precisely so that the budget-dependence is visible rather than hidden.
- *Single Trotter step.* Our UCCSD is one first-order Trotter step of exp(T - T^dagger), and the excitation ordering matters at higher accuracy. It happens to be exact for these two systems (H2 has a single double excitation; the LiH active space has 8); for a larger active space it would not be, and the Trotter error would have to be reported.
- *The LiH active space is not the one the task template suggested.* Dropping the highest virtuals gives a 6-qubit space that recovers 4-19 % of the correlation energy; dropping the degenerate pi pair instead recovers 87-99 % at the same qubit count (the residual active-space error against the full STO-3G FCI is 0.48-2.22 mHa, decreasing with bond length). We made that substitution deliberately so that the VQE target is a chemically meaningful number.

**Why SQD / QSCI is displacing this.** The three costs above - optimisation reliability, shot budget and circuit depth - all sit inside VQE's variational loop. Sample-based quantum diagonalisation (arXiv:2405.05068) and quantum-selected CI (arXiv:2302.11320) use the quantum circuit once, as a *sampler* of computational-basis configurations, and then diagonalise the Hamiltonian classically in the subspace those samples span. There is no parameter optimisation, hence no barren plateau and no restart lottery; the shot budget buys configurations rather than one noisy scalar per iteration; and errors in the sampled state degrade the subspace rather than biasing an energy. Our numbers are a small, self-contained illustration of why that trade looks attractive: the entire cost of the VQE runs in this experiment - 924 891 energy evaluations - bought answers that `numpy.linalg.eigvalsh` produces exactly, and the part of the pipeline that was genuinely hard was the classical optimisation, which SQD removes.

## 7. Reproduce

```
cd experiments/06-vqe-molecules
uv sync
uv run pytest -q                 # encoding, HF reference, excitation algebra, shift rules
uv run python run.py --quick     # H2 at 4 geometries, HEA-L1 + UCCSD, BP scan n <= 6; ~20 s
uv run python run.py             # everything in this README; 629 s
```

Options: `--backend {qulacs,aer,numpy,cirq,pennylane}` (default `qulacs`), `--seed N`, `--out DIR`,
`--bp-samples N`, `--shot-repeats N`.

Outputs in `results/`: `results.json` (every geometry, every optimiser run, the depth scan, the
barren-plateau scan with bootstrap CIs and the shot-noise measurements), `dissociation.png`,
`error_vs_bond.png`, `barren_plateau.png`, `convergence.png`.

## References

- Peruzzo, McClean, Shadbolt, Yung, Zhou, Love, Aspuru-Guzik, O'Brien. A variational eigenvalue solver on a photonic quantum processor. Nat. Commun. 5, 4213 (2014). arXiv:1304.3061.
- O'Malley et al. Scalable quantum simulation of molecular energies. Phys. Rev. X 6, 031007 (2016). arXiv:1512.06860.
- Kandala et al. Hardware-efficient variational quantum eigensolver for small molecules and quantum magnets. Nature 549, 242 (2017). arXiv:1704.05018.
- McClean, Boixo, Smelyanskiy, Babbush, Neven. Barren plateaus in quantum neural network training landscapes. Nat. Commun. 9, 4812 (2018). arXiv:1803.11173.
- Cerezo, Sone, Volkoff, Cincio, Coles. Cost function dependent barren plateaus in shallow parametrized quantum circuits. Nat. Commun. 12, 1791 (2021). arXiv:2001.00550.
- Larocca, Thanasilp, Wang, Sharma, Biamonte, Coles, Cincio, McClean, Holmes, Cerezo. Barren plateaus in variational quantum computing. arXiv:2405.00781.
- Cerezo, Larocca, Garcia-Martin, Diaz, Braccia, Fontana, Rudolph, Bermejo, Ijaz, Thanasilp, Anschuetz, Holmes. Does provable absence of barren plateaus imply classical simulability? arXiv:2312.09121.
- Robledo-Moreno et al. Chemistry beyond exact solutions on a quantum-centric supercomputer (sample-based quantum diagonalisation). arXiv:2405.05068.
- Kanno et al. Quantum-selected configuration interaction. arXiv:2302.11320.
- Romero, Babbush, McClean, Hempel, Love, Aspuru-Guzik. Strategies for quantum computing molecular energies using the unitary coupled cluster ansatz. Quantum Sci. Technol. 4, 014008 (2019). arXiv:1701.02691.
- Grimsley, Economou, Barnes, Mayhall. An adaptive variational algorithm for exact molecular simulations on a quantum computer (ADAPT-VQE). Nat. Commun. 10, 3007 (2019). arXiv:1812.11173.
- Wierichs, Izaac, Wang, Lin. General parameter-shift rules for quantum gradients. Quantum 6, 677 (2022). arXiv:2107.12390.
- Variational quantum algorithms: a critical review of the state of the art. arXiv:2604.07909.
- McClean et al. OpenFermion: the electronic structure package for quantum computers. Quantum Sci. Technol. 5, 034014 (2020). arXiv:1710.07629.
- Sun et al. Recent developments in the PySCF program package. J. Chem. Phys. 153, 024109 (2020). arXiv:2002.12531.
