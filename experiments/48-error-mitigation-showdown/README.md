# Error-mitigation showdown on kicked-Ising heavy-hex circuits at 21, 50 and 100 qubits: raw vs TREX vs ZNE vs PEA vs experiment 38's folding

**Abstract.**
We compare five error-mitigation arms on the same circuits and the same observables:

- raw (resilience 0);
- TREX readout twirling;
- zero-noise extrapolation by two-qubit gate folding (factors 1, 3, 5);
- probabilistic error amplification (PEA, factors 1, 1.5, 2, IBM's 2023 utility method);
- experiment 38's Sampler-side global folding with readout inversion.

The circuits are kicked-Ising runs on heavy-hex lattices of 21, 50 and 100 qubits, at θ_h ∈ {0.8, π/2} and k ∈ {5, 10}
Floquet steps. Every number is scored against a classical referee whose class is stated: exact, Clifford (Stim) and
light-cone referees certify; SPD/MPS ones only bound.

The hardware script submits one IBM job per arm (≈ 84 QPU s for raw + TREX + ZNE; PEA is an opt-in job whose
noise-learning phase the harness cannot estimate). On the laptop, a Pauli noise model built from the `fake:fez`
calibration is propagated exactly through the circuits by noisy sparse Pauli dynamics. It predicts each arm's bias,
standard error and the QPU seconds needed to reach |bias| + 1.96 SE ≤ 0.02. The model matches experiment 38's real raw
`ibm_fez` runs of the same 21-qubit circuits to within 20 % on ⟨Z_b⟩ (the real device is up to 1.7× noisier on the
other observables) and matches local Aer rehearsals within ≈ 1–2 SE.

**Main finding (prediction):**

- Raw and TREX never reach the 0.02 target. Their bias is 0.04–0.09 on the certified θ_h = 0.8 points and 0.25–0.71
  on the Clifford stabilizers.
- At k = 5, ZNE reaches it for 28–39 QPU s per point on ⟨Z_b⟩ (1–3 s on M); PEA takes up to 3× that.
- At k = 10 on 50 and 100 qubits, nothing is certified except the Clifford stabilizer, and no arm reaches 0.02 there.
  ZNE and PEA keep a 0.03–0.05 bias from the single-qubit noise they do not amplify. ZNE's error bar at 4 000 shots
  grows to 0.18–1.42, and PEA's narrower factors cut it 2–7×.

**Main finding (hardware: `ibm_fez`, 2026-10-08, raw + TREX + ZNE, 15 + 24 + 52 QPU s; §5.9):**

- Raw and TREX are biased by 0.07–0.78 on all 20 certified points, 1.2–3.7× what the Pauli model predicts from the same
  day's calibration. The model is a lower bound.
- ZNE reaches the 0.02 target only at 21 qubits: ⟨Z_b⟩ for 123–198 QPU s per point and M for 16 s, against a predicted
  2–61 s. At 50 and 100 qubits no arm does. There ZNE leaves 0.04–0.08 on ⟨Z_b⟩ and M and 0.15–0.36 on the Clifford
  stabilizers, where the predicted single-qubit floor is 0.008–0.048.
- The runtime's ZNE error bars are residual-scaled three-point fit errors (0.003 where shot noise implies 0.07), and 56
  of its 708 extrapolations are degenerate "0 ± 0" fits that its success check accepts.

## 1. Background & gap

**The utility experiment.** IBM's 2023 utility experiment (Kim et al., Nature 618, 500 (2023)) measured kicked-Ising
observables on 127 qubits. It recovered them with zero-noise extrapolation (ZNE; Temme, Bravyi & Gambetta, PRL 119,
180509 (2017), arXiv:1612.02058). The noise was amplified by *probabilistic error amplification* (PEA): learn a sparse
Pauli-Lindblad model of every layer of two-qubit gates (van den Berg, Minev, Kandala & Temme, Nat. Phys. 19, 1116
(2023), arXiv:2201.09866), then inject extra Paulis to scale it by λ.

**The cheaper rungs.** The same runtime offers TREX readout twirling (van den Berg, Minev & Temme, PRA 105, 032620
(2022), arXiv:2012.09738) and ZNE by gate folding (Giurgica-Tiron et al., arXiv:2005.10921).

**Classical answers and limits.** Within weeks the 127-qubit numbers were reproduced classically:

- belief-propagation tensor networks (Tindall et al., PRX Quantum 5, 010308 (2024), arXiv:2306.14887);
- sparse Pauli dynamics (Begušić & Chan, arXiv:2306.16372; Begušić, Gray & Chan, Sci. Adv. 10, eadk4321 (2024),
  arXiv:2308.05077);
- Clifford-perturbation benchmarks of ZNE itself (Anand, Temme, Kandala & Zaletel, arXiv:2306.17839).

General bounds say any mitigation needs a number of samples exponential in the circuit's noise volume (Takagi et al.,
npj QI 8, 114 (2022), arXiv:2109.04457; Quek et al., Nat. Phys. 20, 1648 (2024), arXiv:2210.11505).

**What experiment 38 found.** Experiment 38 ran the 21-qubit version on `ibm_fez` and `ibm_marrakesh` with its own
Sampler-side mitigation (global folding, 2-point ZNE). The extrapolation landed within 1 SE of the exact value at
θ_h = 0.8, k = 20 but recovered only 0.79 of 0.90 at θ_h = 0.4 (README §5.8 there).

**The gap.** What has not been done here, and as far as we know not on a free-tier budget, is a **same-circuit,
same-observable** comparison of the IBM mitigation ladder (raw, TREX, gate-folding ZNE, PEA) plus that manual
alternative. It should run at three sizes, score **every** number against a referee of stated class, and put cost on
an axis in QPU seconds. The catalogue row (`docs/05` §5, #48) asks for it at 50–100 qubits with Clifford and SPD
referees.

## 2. Problem formulation

**Circuit.** One Floquet step on a heavy-hex lattice (V, E) is

U(θ_h) = Π_q RX_q(θ_h) · Π_{(i,j)∈E} RZZ_ij(−π/2), with RZZ(θ) = exp(−iθ Z⊗Z/2).

The couplers are applied in three colour classes of a proper 3-edge-colouring, so one step is three CZ layers plus one
RX layer. The state is |ψ_k⟩ = U^k |0…0⟩. At θ_h = π/2, U is Clifford.

**Observables.** All are Z-type, so each circuit needs one measurement basis.

- ⟨Z_b⟩ on the bulk qubit.
- The magnetisation M = (1/n) Σ_q ⟨Z_q⟩, submitted as n single-Z observables.
- A weight-10 string W10 = Π_{q∈P} Z_q on a simple 10-qubit path P through the bulk.
- Where the Clifford state has one, a **Z-type stabilizer** S_k. It is an element of the stabilizer group of
  |ψ_k(π/2)⟩ with no X/Y component, found by Gaussian elimination of Stim's canonical stabilizers. Its value is
  exactly ±1 at θ_h = π/2. It is the only certified nonzero observable at 50–100 qubits and k = 10.

At θ_h = π/2 the other three observables are exactly 0. In a Pauli model no noise biases a 0, so those points only
test whether an arm invents signal; they are excluded from the verdict ("informative" means |referee| ≥ 0.05).

**Referee classes.**

| class | method | certifies? |
|---|---|---|
| exact | statevector, n ≤ 24 | yes |
| Clifford | Stim tableau, any n, θ_h = π/2 | yes |
| light-cone | induced sub-circuit on the backward light cone (below), statevector while ≤ 22 qubits | yes |
| light-cone MPS | the same cone, MPS χ = 256, fidelity estimate reported | no |
| SPD/MPS | sparse Pauli dynamics, truncation δ ∈ {10⁻², 10⁻³}, and MPS χ ∈ {64, 128} on the RCM ordering | no |

*Light-cone argument.* After k steps, ⟨O⟩ depends only on the gates inside B = ball(supp O, k − 1). Going backwards,
an RX layer keeps the support of a Heisenberg-evolved string and an RZZ layer widens it by one coupler. The first RZZ
layer acts on |0…0⟩, an eigenstate of every ZZ, so it adds only a phase. The tests check this against the full
statevector. SPD and MPS have uncontrolled error; their spread is reported.

**Bias and cost.** For arm a, with estimate X̂_a of an observable whose referee value is X*:

- bias_a = E[X̂_a] − X*;
- SE_a(S) = σ_a / √S at S shots per noise factor;
- to reach the target |bias_a| + 1.96 σ_a/√S ≤ ε = 0.02 takes S* = (1.96 σ_a / (ε − |bias_a|))² shots, i.e.
  1.4 s × (S*/4 000) × (number of noise factors) QPU seconds. That is infinite when |bias_a| ≥ ε: no shot count
  repairs a bias.

**Pauli noise model (the laptop's prediction of each arm).** It is built from the device calibration of the qubits
actually used:

- two-qubit depolarising noise after every RZZ (= one CZ), with damping f₂ = 1 − 4r_CZ/3;
- one-qubit depolarising noise after every RX (two sx pulses, one at θ_h = π/2), with f₁ = (1 − 2r_sx)^{#sx};
- symmetric readout error e_q.

In the Heisenberg picture, each channel multiplies every Pauli string acting on its gate's qubits by f. The noisy value
E(λ₂, λ₁), with 2q and 1q noise amplified by λ (f → f^λ), is therefore computed by noisy sparse Pauli dynamics:

- exactly (δ = 0) at θ_h = π/2;
- with truncation δ = 10⁻⁴ (falling back to 10⁻³ beyond the 2 × 10⁶-term budget) at θ_h = 0.8;
- with δ = 10⁻³ or 10⁻² for Σ_q Z_q when n > 24.

The noisy propagation equals the density-matrix evolution exactly (tested at 4 qubits). The arms in the model:

| arm | harness flags | model estimate | noise factors |
|---|---|---|---|
| raw | `--resilience 0` | R·E(1, 1), R = Π_{q∈supp}(1 − 2e_q) | 1 |
| TREX | `--resilience 1` | E(1, 1) (ideal readout correction) | 1 |
| ZNE | `--resilience 2 --zne-factors 1 3 5` | extrapolate E(λ, 1): exponential A·e^{−λ/τ} if it succeeds, else linear (the runtime's default order) | 1, 3, 5 |
| PEA | `--resilience 2 --zne-factors 1 1.5 2 --pea` | the same, with ideally learned layer noise | 1, 1.5, 2 |
| fold | Sampler, experiment 38 | linear through E(λ, λ) at λ = 1, 3 (global folding amplifies 1q and 2q noise), readout inverted | 1, 3 |

**Why ZNE and PEA differ only through their factors here.** Folding a two-qubit gate in a Clifford CZ layer amplifies
its depolarising noise exactly λ-fold, and ideal PEA does the same. On hardware they can also differ through:

- coherent errors that twirling has not removed;
- mis-learned layer noise;
- drift between learning and execution;
- non-Pauli T1 decay.

Those are exactly what the laptop cannot model. Neither ZNE nor PEA amplifies the noise of the RX gates, so both keep
a residual bias set by Π f₁; the model reports it.

**Shot noise in the model.** The per-shot variance is 1 − y² for a measured mean y. Readout correction divides it by
R². Extrapolation multiplies it by Σ w_i², where w_i = ∂(extrapolated value)/∂y_i. For M, the n single-Z estimates are
assumed independent, because the Estimator returns no covariances.

## 3. Method

1. **Lattices** (`lattices.py`).
   - The device graph is `backend.coupling_map` with calibration from `backend.target`. Outliers are dropped: couplers
     with error > max(0.025, 6 × median), and qubits with readout > max(0.25, 10 × median) or sx > max(0.01, 10 ×
     median). Only the largest component is kept.
   - The centre is the degree-3 qubit whose 50- and 100-qubit BFS balls close the most hexagons. Ties go to the lowest
     mean CZ error, then minimal eccentricity.
   - The balls are the first n qubits of a BFS from the centre, numbered in reverse Cuthill-McKee order (logical
     qubit i = MPS site i).
   - Experiment 38's 21-qubit patch (`heavy_hex(1, 2)`, the same numbering, so its exact values apply unchanged) is
     embedded SWAP-free near the centre. The embedding minimises Σ CZ error + Σ readout error + 10 × the bulk qubit's
     readout error.
   - A ball's bulk is a degree-3 qubit within eccentricity min + 1 that has the lowest readout error.
   - Edges are 3-coloured by alternating-path recolouring.
2. **Circuits** (`circuits.py`). The circuits use experiment 38's `kicked_ising_step`, with the commuting RZZ gates
   reordered by colour. They are built on the logical lattice for the referees and as device-width qiskit circuits
   on `lat.phys` for the harness, which pins the trivial layout. The observables are device-width Pauli strings in
   qcore order.
3. **Referees** (`referees.py`, `pipeline.py`).
   - exact: the qcore `aer` statevector;
   - Clifford: Stim, with RZZ(−π/2) = SQRT_ZZ_DAG and RX(π/2) = SQRT_X, both checked against the statevector;
   - light-cone: packed cones of ≤ 22 qubits;
   - light-cone MPS: χ = 256;
   - SPD: copied from experiment 38 and extended to multi-word masks for n > 64;
   - MPS: quimb `CircuitMPS`, χ = 64 / 128, with expectations from transfer matrices.
4. **Predictions** (`predict.py`). The Pauli model above, with seven noise settings per observable group: ideal, and
   λ = 1, 1.5, 2, 3, 5 on 2q noise, plus λ = 3 on all gates. The model counts as **reliable** at a point where its
   noiseless value is within 0.01 of a certified referee. The verdict uses only certified, informative, reliable
   points.
5. **Hardware script** (`scripts/hardware_run_ibm.py`, `scripts/HARDWARE.md`). One job per arm. `--arm` injects the
   harness flags and refuses explicit ones; the labels and output folders differ per arm. Two workarounds sit in the
   script:
   - PEA's `max_layers_to_learn` is lifted by wrapping `qcore.hwjob.make_estimator`;
   - `--job` rebuilds the circuits on the lattices stored in the pending record.

   `analyse` scores every row against its referee and prints the model's prediction next to it.
6. **Rehearsal.** The harness runs every arm on `fake:fez` on the 12-qubit hexagon (§5.6). Separately, experiment
   38's three real raw records of the same 21-qubit circuits are re-analysed read-only with this experiment's
   observables (§5.5).

## 4. Experimental setup

- **Lattices** on the `fake:fez` coupling map and calibration (snapshot 2025-02-26):
  - 151 of 156 qubits kept;
  - 11 couplers dropped (7 at error 1.0, 4 above 0.025) and 5 qubits left outside the main component;
  - device centre: physical qubit 133; the bulk qubit of all three lattices: physical qubit 111 (readout error 0.5 %).
- **Points:** sizes 21 / 50 / 100 (plus the 12-qubit hexagon for the rehearsal), θ_h ∈ {0.8, π/2}, k ∈ {5, 10}, and
  12 circuits per arm.
- **Shots:** 4 000 per circuit and noise factor (model and hardware default). Rehearsals used 2 000 (raw, fold) or
  1 000 (trex, zne, pea) shots.
- **Seeds:** 0 everywhere (transpiler, Aer rehearsal through `--seed`, run.py).
- **Machine:** one Apple-silicon laptop shared with five other agents (load average 15–100 during the runs), Python
  3.13, qiskit 2.5, qiskit-aer 0.17, qiskit-ibm-runtime 0.50, stim, quimb.
- **Wall-clock:**
  - full `run.py`: **13.8 min** (825 s; per lattice 109 / 100 / 207 / 385 s for 12 / 21 / 50 / 100 qubits, the
    100-qubit time dominated by light cones (≈ 1 min per θ_h), MPS χ = 128 to k = 10 (≈ 2.5 min) and the noisy SPD
    model (≈ 2.5 min));
  - `--quick`: ≈ 10 s idle, 13 s under load;
  - `--rehearse`: adds ≈ 5 min (the rehearsal records are in `results/hardware/`);
  - tests: 15 in ≈ 60 s (loaded laptop).

## 5. Results

All numbers come from `results/results.json` (`metrics.table`, `metrics.verdict`, `metrics.lattices.*`), from
`results/table.csv`, and from the records in `results/hardware/`.

### 5.1 The circuits (dry run on `fake:fez`, every arm)

| lattice | qubits | couplers | hexagons | bandwidth | CZ at k = 5 / 10 | 2q depth | Z-stabilizer at k = 5 / 10 |
|---|---|---|---|---|---|---|---|
| heavyhex21 (exp. 38) | 21 | 22 | 2 | 3 | 110 / 220 | 15 / 30 | weight 4 (+1) / weight 2 (−1) |
| ball50 | 50 | 53 | 4 | 6 | 265 / 530 | 15 / 30 | weight 6 (+1) / weight 6 (+1) |
| ball100 | 100 | 107 | 8 | 7 | 535 / 1 070 | 15 / 30 | none / weight 6 (+1) |

- Every circuit embeds perfectly: 0 SWAPs, one CZ per RZZ and 2q depth 3 per step.
- The calibration on the 100 qubits used: median CZ error 3.8 × 10⁻³ (max 1.9 × 10⁻²), median readout 0.74 % (max
  10.6 % on qubit 113, which lies on the W10 path), T1 136 µs, T2 82 µs.
- The `fold` arm's scale-3 circuits have up to 3 210 CZ (100 qubits, k = 10).
- The 100-qubit Clifford state at k = 5 has no Z-type stabilizer: its Z subgroup is trivial, so there is no certified
  nonzero observable at that point.

### 5.2 Referees

| lattice | θ_h | k | ⟨Z_b⟩ | M | W10 | stabilizer |
|---|---|---|---|---|---|---|
| 21 | 0.8 | 5 | +0.4686 (exact) | +0.4591 (exact) | +0.1104 (exact) | +0.1891 (exact) |
| 21 | 0.8 | 10 | +0.3899 (exact) | +0.3177 (exact) | +0.0877 (exact) | +0.4676 (exact) |
| 21 | π/2 | 5 / 10 | 0 (Clifford) | 0 (Clifford) | 0 (Clifford) | +1 / −1 (Clifford) |
| 50 | 0.8 | 5 | +0.4982 (light-cone) | +0.4676 (light-cone) | +0.0404 (LC-MPS) | +0.1456 (light-cone) |
| 50 | 0.8 | 10 | +0.453 (SPD; MPS 0.493) | +0.431 (SPD; MPS 0.550) | MPS −0.034, SPD collapsed | MPS +0.086, SPD collapsed |
| 50 | π/2 | 5 / 10 | 0 | 0 | 0 | +1 / +1 (Clifford) |
| 100 | 0.8 | 5 | +0.4982 (light-cone) | +0.4667 (light-cone) | +0.0431 (LC-MPS) | – |
| 100 | 0.8 | 10 | +0.450 (SPD; MPS 0.548) | MPS 0.536, SPD 10⁻² 0.358 | MPS −0.035, SPD collapsed | MPS +0.129, SPD collapsed |
| 100 | π/2 | 5 / 10 | 0 | 0 | 0 | – / +1 (Clifford) |

- Experiment 38's exact ⟨Z_b⟩ and M at 21 qubits are reproduced to 1.1 × 10⁻¹⁶.
- **The MPS referee is weak on heavy-hex.** On the 100-qubit ball at k = 5, MPS χ = 128 gives ⟨Z_b⟩ = 0.588 against
  the light-cone exact 0.498, with fidelity estimate 0.58. At k = 10 its fidelity estimate falls to 0.09 (100 qubits)
  and 0.37 (50 qubits).
- **SPD is better but not certified.** At δ = 10⁻³ it is within 0.013 of the light cone at k = 5. The SPD–MPS spread
  at k = 10 is 0.07–0.18, which is larger than every mitigated bias below.
- **So at k = 10 on 50 and 100 qubits, only the Clifford stabilizer certifies anything.**

### 5.3 The prediction table: bias ± SE (4 000 shots) → QPU s to reach |bias| + 1.96 SE ≤ 0.02

Model points with a certified, informative referee. Cells marked ⚠ have an unreliable model (its noiseless value is
off the referee by > 0.01) and are shown for completeness. ∞ means the bias alone exceeds 0.02.

| n | θ_h | k | obs (referee) | raw | TREX | ZNE (1, 3, 5) | PEA (1, 1.5, 2) | fold (exp. 38) |
|---|---|---|---|---|---|---|---|---|
| 21 | 0.8 | 5 | ⟨Z_b⟩ +0.469 | −0.055 ± 0.014 → ∞ | −0.051 ± 0.015 → ∞ | **−0.003 ± 0.022 → 28** | −0.003 ± 0.037 → 78 | −0.008 ± 0.023 → 41 |
| 21 | 0.8 | 5 | M +0.459 | −0.062 ± 0.003 → ∞ | −0.048 ± 0.003 → ∞ | −0.006 ± 0.005 → 2.0 | −0.005 ± 0.008 → 5.1 | **−0.008 ± 0.005 → 2.0** |
| 21 | 0.8 | 10 | ⟨Z_b⟩ +0.390 | −0.088 ± 0.015 → ∞ | −0.085 ± 0.015 → ∞ | **−0.009 ± 0.031 → 130** | −0.010 ± 0.046 → 326 | −0.028 ± 0.024 → ∞ |
| 21 | 0.8 | 10 | S₁₀ +0.468 | −0.076 ± 0.015 → ∞ | −0.069 ± 0.015 → ∞ | **−0.007 ± 0.024 → 60** | −0.007 ± 0.040 → 158 | −0.015 ± 0.024 → 232 |
| 21 | 0.8 | 10 | M +0.318 ⚠ | −0.089 → ∞ | −0.082 → ∞ | −0.013 ± 0.009 → 24 | −0.011 ± 0.012 → 29 | −0.033 → ∞ |
| 21 | π/2 | 5 | S₅ +1 | −0.300 ± 0.011 → ∞ | −0.246 ± 0.012 → ∞ | **−0.015 ± 0.033 → 830** | −0.015 ± 0.041 → 1 271 | −0.084 ± 0.020 → ∞ |
| 21 | π/2 | 10 | S₁₀ −1 | +0.549 → ∞ | +0.539 → ∞ | +0.047 ± 0.261 → ∞ | +0.047 ± 0.097 → ∞ | +0.358 → ∞ |
| 50 | 0.8 | 5 | ⟨Z_b⟩ +0.498 | −0.064 ± 0.014 → ∞ | −0.059 ± 0.014 → ∞ | **−0.006 ± 0.022 → 38** | −0.004 ± 0.037 → 89 | −0.010 ± 0.023 → 60 |
| 50 | 0.8 | 5 | M +0.468 | −0.072 ± 0.002 → ∞ | −0.059 ± 0.002 → ∞ | −0.013 ± 0.003 → 3.2 | −0.007 ± 0.005 → 2.9 | **−0.013 ± 0.003 → 2.6** |
| 50 | π/2 | 5 | S₅ +1 | −0.493 → ∞ | −0.447 → ∞ | −0.033 ± 0.124 → ∞ | −0.033 ± 0.077 → ∞ | −0.255 → ∞ |
| 50 | π/2 | 10 | S₁₀ +1 | −0.516 → ∞ | −0.488 → ∞ | −0.027 ± 0.180 → ∞ | −0.027 ± 0.086 → ∞ | −0.299 → ∞ |
| 100 | 0.8 | 5 | ⟨Z_b⟩ +0.498 | −0.064 ± 0.014 → ∞ | −0.059 ± 0.014 → ∞ | **−0.006 ± 0.022 → 39** | −0.004 ± 0.037 → 88 | −0.010 ± 0.023 → 58 |
| 100 | 0.8 | 5 | M +0.467 | −0.069 ± 0.001 → ∞ | −0.057 ± 0.001 → ∞ | −0.011 ± 0.002 → 1.0 | −0.006 ± 0.004 → 1.2 | **−0.012 ± 0.002 → 0.8** |
| 100 | π/2 | 10 | S₁₀ +1 | −0.714 → ∞ | −0.666 → ∞ | −0.054 ± 1.418 → ∞ | −0.054 ± 0.197 → ∞ | −0.518 → ∞ |

Uncertified points (shown in `table.csv`, not in the verdict):

- At θ_h = 0.8, k = 10 on 50 and 100 qubits the model's ⟨Z_b⟩ bias is −0.10 (raw), −0.005 / −0.002 (ZNE) and −0.03
  (fold), but the referee itself carries an SPD–MPS spread of 0.07–0.13.
- The stabilizer and W10 points there are meaningless in the model: SPD truncates them to 0.

The Pareto figure also carries the `ibm_fez` points (black edge), discussed in §5.9.

![pareto](results/pareto_bias_vs_cost.png)
![cost](results/cost_to_target.png)
![zne](results/zne_curves.png)

### 5.4 Verdict per lattice size and depth (model, certified points only)

This is the prediction. The device's verdict is §5.9.3: it agrees on raw and TREX and is far worse for ZNE at 50 and 100
qubits.

- **No mitigation, or readout-only mitigation, never reaches 0.02 on any informative certified point.**
  - TREX removes only the readout share: 0.003–0.014 of a 0.05–0.09 bias at θ_h = 0.8, and ≈ 0.05 on the
    stabilizers.
  - On these qubits the gate noise dominates. The bulk qubit's readout error is 0.5 %, so R(Z_b) = 0.99.
- **n = 21, 50, 100 at k = 5: ZNE wins on ⟨Z_b⟩, at 28–39 QPU s per point for 0.02 total error.**
  - On M, folding and ZNE tie (0.8–3.2 s): averaging n single-Z estimates makes the variance small and the factors
    cheap.
  - PEA reaches the target everywhere ZNE does, at up to 3× the QPU seconds (about equal on M). Where the signal is
    strong, its narrower lever (1–2 instead of 1–5) inflates the SE ≈ 1.7×.
- **n = 21 at k = 10: ZNE still reaches 0.02 on ⟨Z_b⟩ (130 s) and on the θ_h = 0.8 stabilizer (60 s).** The 2-point
  fold arm stops reaching it on ⟨Z_b⟩, where its linear extrapolation is biased by −0.028.
- **The Clifford stabilizer from k = 5 on (21-qubit k = 5 excepted): no arm reaches 0.02.**
  - ZNE and PEA keep a bias of 0.015 (21 qubits, k = 5) to 0.054 (100 qubits, k = 10). It is the product of the
    single-qubit damping along the Heisenberg-evolved string, which neither method amplifies.
  - Where the signal is weak, ZNE's factor-5 point has decayed to 0.005 (100 qubits, k = 10). Its exponential
    extrapolation then has SE 1.42 at 4 000 shots, against PEA's 0.20.
  - **This is the regime where PEA's design choice pays: 2–7× smaller error bars than folding to factor 5.**
- **n = 50 and 100 at k = 10: the only certified point is that stabilizer, and none of the five arms reaches the
  referee within 0.02.**
  - Every θ_h = 0.8 point there is uncertified: no light cone fits, the circuit is not Clifford, and MPS fidelity is
    ≤ 0.37.
  - A device number at those points would certify nothing (`docs/04` §2 artefact 12), however well mitigated.

### 5.5 Does the model describe a real device? Experiment 38's raw runs of the same circuits

Experiment 38 submitted these 21-qubit circuits on real devices (different physical qubits, calibration of
2026-10-04/05). Its counts (`../38-…/results/hardware/ibm_*.json`, read-only) re-analysed with this experiment's
observables (`metrics.exp38_hardware_raw`), as device bias against the model's raw-arm bias:

| device | k | ⟨Z_b⟩ bias (model) | M bias (model) | stabilizer bias (model) |
|---|---|---|---|---|
| ibm_fez | 5 | −0.049 ± 0.014 (−0.055) | −0.075 ± 0.005 (−0.062) | −0.066 ± 0.016 (−0.052 ⚠) |
| ibm_fez | 10 | −0.100 ± 0.015 (−0.088) | −0.104 ± 0.006 (−0.089 ⚠) | −0.131 ± 0.015 (−0.076) |
| ibm_marrakesh | 5 | −0.067 ± 0.014 (−0.055) | −0.087 ± 0.005 (−0.062) | −0.112 ± 0.016 (−0.052 ⚠) |
| ibm_marrakesh | 10 | −0.105 ± 0.015 (−0.088) | −0.121 ± 0.006 (−0.089 ⚠) | −0.117 ± 0.015 (−0.076) |
| ibm_fez + XY4 DD | 5 / 10 | −0.083 / −0.133 | −0.150 / −0.167 | −0.134 / −0.147 |

- The raw model, built from a different chip region's calibration, gets **⟨Z_b⟩ within ≈ 1 SE** (12–22 %).
- It **underestimates M by 20–40 % and the deeper stabilizer by 1.5–1.7×**. The real devices carry the idle,
  crosstalk and T1 errors the Pauli model omits; with XY4 dynamical decoupling, which experiment 38 found harmful
  here, they carry more.
- So the model's bias predictions are a **lower bound on hardware noise**: the raw and TREX rows of §5.3 understate
  the real bias.
- What this does to the mitigated rows is the question the hardware run answers. If the extra noise is Pauli-like
  and amplified by folding, ZNE and PEA absorb it at higher variance. If it is not amplified (idle and 1q noise is
  not, under 2q gate folding), their residual bias grows.
- §5.9 answers it for ZNE: the residual grows. The device's ZNE bias is 2–21× the model's wherever it is resolved, and
  0.15–0.41 on the Clifford stabilizers.

### 5.6 Local rehearsal on `fake:fez` (12-qubit hexagon) and what it can and cannot rehearse

The rehearsal ran through the harness (`results/hardware/<arm>/exp48-mitigation_fake_fez_local.json`; details in
`scripts/HARDWARE.md`).

- **The local primitives ignore the mitigation options.** qiskit-ibm-runtime's local mode runs `BackendEstimatorV2`
  and only warns. The `trex`, `zne` and `pea` rehearsals returned identical numbers (⟨Z_b⟩ = +0.4486,
  M = +0.4334, W10 = +0.0949 at θ_h = 0.8, k = 5, 1 000 shots). A unit test documents this. No Estimator arm's
  mitigation can be rehearsed without a key; the Pauli model is the stand-in.
- **Raw: the model predicts Aer's full noise model.** Aer includes thermal relaxation and asymmetric readout. Over 14
  points the median |z| is 1.07 (max 2.54). At the zero-valued Clifford points Aer shows +0.013 ± 0.0065 on M, from
  T1 and readout asymmetry the Pauli model omits.
- **Fold: the one arm that is genuinely mitigated locally.** Its folding is in the circuit and its readout inversion
  in `analyse`. It removes most of the bias at k = 5:
  - ⟨Z_b⟩ −0.020 ± 0.033 against raw −0.051;
  - M −0.003 ± 0.018 against −0.057.

  At k = 10 it removes half of it (M −0.060 ± 0.023 against −0.130), and on the Clifford stabilizer it moves +0.354
  to +0.684 ± 0.053 (exact +1). The model predicts these to median |z| 0.34; the outlier is W10 at k = 10 (z = −3.3).
- **Size.** The 21-qubit patch costs ≈ 1.7 s per shot in Aer trajectories (≈ 16 ms at 12 qubits), so the full-size
  rehearsal would take hours per circuit on this machine and was not run. 50 and 100 qubits are out of reach for
  noisy Aer.

### 5.7 Model checks

- **Truncation.** Between the main model (δ = 10⁻⁴) and a coarse one (10⁻³) on the 21-qubit patch, the per-arm bias
  changes by ≤ 0.006 at k = 5 and ≤ 0.009 at k = 10 (`metrics.model_delta_consistency`). The model biases at 50–100
  qubits and k = 10 use δ = 10⁻³ and carry that uncertainty.
- **Unit tests.**
  - noisy SPD = density matrix (4 qubits, λ = 1 and 3);
  - SPD = statevector (12 qubits);
  - SPD = Stim beyond 64 qubits (90-qubit chain);
  - light cone = statevector;
  - the stabilizer is ±1 and Z-only;
  - exponential extrapolation recovers A e^{−λ/τ} exactly;
  - readout inversion is unbiased.

### 5.8 Checklist (`docs/04` §5)

1. *Strongest classical baseline.*
   - Every certified referee is exact.
   - Where none exists, SPD and MPS are reported with their spread rather than chosen.
   - The device's mitigated numbers are compared with the referee, not with a weaker method.
2. *Proxy objective.* The bias is measured on the actual observables, including M as the Estimator computes it, from
   n single-Z expectation values. The model's M extrapolation is applied to the average: exact for linear,
   approximate for exponential (stated in `pipeline.py`).
3. *Feasibility.* Not applicable.
4. *Inherited classical inputs.*
   - The model uses the backend's own calibration, as PEA's learned model would.
   - ZNE's factors and extrapolators are the runtime defaults.
5. *Lossy pre-processing.*
   - Readout-outlier qubits are kept (TREX corrects them) but are kept off ⟨Z_b⟩.
   - Broken couplers are removed and recorded.
6. *Simulability.*
   - 21 qubits is exact.
   - 50 and 100 qubits at k = 5 are light-cone exact for single-Z observables.
   - Every θ_h = π/2 point is Clifford-exact.
   - Only the θ_h = 0.8, k = 10 points at 50 and 100 qubits are beyond the referees, and there the hardware run
     certifies nothing.
7. *Seeds and CIs.* Seed 0 throughout. Every rehearsal number carries its shot SE, and the model gives the SE at 4 000
   shots. The structure-removing control is the θ_h = π/2 zero-valued observables, where an arm must not invent
   signal.
8. *Equal budget.* The cost axis is QPU seconds per point to a fixed total error.
9. *Legality.* Every lattice is a SWAP-free sub-graph without broken couplers (asserted in the tests).
10. *Classical cost and exact limits.* Exact ≤ 24 qubits (1.5–8 s); light cone ≤ 22 qubits (≈ 1 min for 100 single-Z
    cones per θ_h); Stim at any size (< 1 s).

### 5.9 Hardware runs (`ibm_fez`, jobs raw `db3lld84qg6s73c0vog0`, TREX `db3llhsvf2bc73ctdfng`, ZNE `db3llmslf4us73c1hq20`, 2026-10-08, 15 + 24 + 52 QPU s)

The owner ran the three default Estimator arms back to back: the same 12 circuits (21 / 50 / 100 qubits, θ_h ∈ {0.8,
π/2}, k ∈ {5, 10}) at 4 000 shots, submitted at 08:56:15, 08:56:35 and 08:56:56 UTC and collected with `--job` at
14:03–14:08 UTC. The PEA and fold arms were not run. The records are
`results/hardware/<arm>/exp48-mitigation_ibm_fez_<job>.json`. Everything below is recomputed offline from them by
`scripts/analyse_hardware_offline.py` (no network), which writes `results/hardware/analysis_ibm_fez.json` and
`results/hardware/table_ibm_fez.csv`. Run details (qubits, calibration, usage) are in `scripts/HARDWARE.md`, section
"Outcome".

**What actually ran.** The lattices were built from the day's calibration and stored in the pending records.

- All three jobs used the same labels, lattices and 100 physical qubits (108 couplers); the analysis checks this.
- The 21-qubit patch has fake:fez's logical graph (signature `fc94e3f9`) on other physical qubits.
- The 50- and 100-qubit balls are centred on qubit 113 instead of 133, so they are different graphs (signatures
  `43e12a72` and `8a610d4f`, 53 and 108 couplers) with different stabilizers: weight 8 / 6 at k = 5 / 10 on 50 qubits,
  and weight 2 at both depths on 100 qubits.
- So the 100-qubit lattice now has a certified θ_h = 0.8 stabilizer (light cone: +0.474 at k = 5, +0.688 at k = 10).
- ⟨Z_b⟩ sits on physical qubit 111 (readout 0.79 %) in all three lattices. The W10 path crosses qubit 113 (readout
  7.1 %).
- Every circuit ran SWAP-free: 110 / 265 / 540 CZ per 5 steps, CZ depth 3 per step, 1.4–3.2 µs.

**Cost.** The billed `quantum_seconds` were 15 (raw), 24 (TREX) and 52 (ZNE) against estimates of 16.8, 16.8 and 50.4.
That is 1.25, 2.0 and 4.33 QPU s per circuit point. TREX costs 1.6× raw for the same 12 circuits, for its
readout-calibration circuits and randomizations. All QPU-second figures below scale these billed seconds per point
linearly with shots.

#### 5.9.1 Read this first: what the ZNE job's numbers and error bars mean

**The "+0.0000 ± 0.0000" rows are degenerate fits returned by the runtime, not a parsing error.**

- Every `metrics.rows` value is reproduced exactly (max |Δ| = 0) from the stored `items[*].evs/stds/extra`.
  `qcore.hwjob.item_evs_from_pub` copied what IBM returned.
- The values are not even zero: they are 10⁻¹⁸ to 7 × 10⁻⁷, with `stds` from 3 × 10⁻¹² to 9 × 10⁻⁵.
- They come from the runtime's `"exponential"` extrapolator, documented as A·e^{−λ/τ} with τ > 0. It was fitted with
  τ < 0 wherever |E(λ)| grows with the noise factor. That happens when the true value is ≈ 0 and shot noise makes the
  λ = 5 point the largest.
- The fitted curve is ≈ 0 up to λ ≈ 4 and jumps to the λ = 5 point, so A ≈ 0. Its residual-scaled standard error
  (below) is ≈ 0 too. The runtime's "success heuristic" accepts it: it falls back to the linear extrapolation only when
  |A| > 1 or the std > 1. That rule accounts for all 69 linear choices in the job.
- Affected: **56 of the 708 single observables** of the ZNE job.
  - 53 are single-Z terms at θ_h = π/2, where the exact value is 0. They leave M's value intact but shrink its
    runtime SE.
  - The other 3 are named rows: W10 on 100 qubits at θ_h = 0.8, k = 10 (SPD referee, collapsed to 0) and at θ_h = π/2,
    k = 5 (Clifford 0), and the 50-qubit θ_h = 0.8, k = 5 stabilizer (LC-MPS referee, uncertified).
- None is a certified informative point. The analysis replaces the three named rows by the offline re-fit (linear, since
  their noise-factor values change sign): −0.033 ± 0.025, −0.007 ± 0.029 and −0.020 ± 0.022.
- The right-hand panel of `results/ibm_fez_zne_curves.png` shows one of these fits.

**The ZNE `stds` are neither the shot-noise SE nor the ensemble SE.**

- They are the fit's covariance rescaled by the residual χ²/dof and multiplied by the 68 % Student-t quantile for one
  degree of freedom (1.837). The ratio is 1.837 on every non-degenerate observable: three points, two parameters.
- So the error bar measures how well three noisy points happen to sit on an exponential, not the shot noise.
- The per-factor errors are sound. `ensemble_stds_noise_factors` (shot noise only) are 0.012–0.026, as 4 000 shots
  imply. `stds_noise_factors` (spread over twirls) have the same size: median 0.016, 98 % of them within 0.011–0.026.
- **The quoted 0.003 on the 100-qubit θ_h = 0.8, k = 10 stabilizer is not credible.**
  - Its E(λ) = 0.297, 0.086, 0.025 (± 0.016, 0.021, 0.016) lies on an exponential by chance: χ² = 6 × 10⁻⁴.
  - The λ = 1 point alone has SE 0.016. The extrapolation multiplies it by e^{1/τ} ≈ 1.9 even with τ known.
  - Propagating the per-factor SEs through the same fit (absolute σ) gives **0.068**. A parametric bootstrap gives a
    95 % CI of 0.44–0.75, which contains the light-cone value 0.688.
  - The "z = −45" of the collect output is therefore z ≈ −2.
- The rescaling errs in both directions. On the 21-qubit θ_h = 0.8, k = 5 stabilizer the runtime quotes 0.216 against
  a propagated 0.059; on W10 at the same point, 0.007 against 0.041.
- **All ZNE SEs below are propagated** (absolute σ through the runtime's own fit). The bracketed 95 % CIs on single
  observables are parametric bootstraps (1 000 resamples of the three noise-factor values, seed 0, the runtime's
  selection rule). For M they are ± 1.96 SE from the per-qubit fits, which assumes independent qubits.
- Raw and TREX SEs are the runtime's; for raw they equal the shot-noise SE √((1 − y²)/4 000).

#### 5.9.2 Certified points: bias, error bar and QPU seconds to |bias| + 1.96 SE ≤ 0.02

These are the 20 informative points with an exact, Clifford or light-cone referee.

- **Raw and TREX reach the target on none of them, at any shot count.** On all 20 their bias exceeds 0.02 at 95 %, so
  their cost column would be ∞ throughout.
- **Bold** marks ZNE points whose measured bias is below 0.02 at a usable cost (the 21-qubit S₅ at θ_h = 0.8, bias
  0.019, would need 8.6 × 10⁴ s). The cost of a point is (QPU s per point) × (1.96 SE / (0.02 −
  |bias|))², from the measured variance and the billed 4.33 s per point.
- "Model" is the §2 Pauli model rerun on the lattices that actually ran, with the day's per-qubit calibration
  (`results/hardware/model_ibm_fez_2026-10-08.json`; the 1.4 s/circuit rule). ⚠ marks points where the model's noiseless
  value is off the referee by more than 0.01.

| n | θ_h | k | observable, referee (class) | raw bias ± SE | TREX bias ± SE | ZNE bias ± SE [95 % CI] | ZNE QPU s to 0.02: device / model | model raw bias |
|---|---|---|---|---|---|---|---|---|
| 21 | 0.8 | 5 | ⟨Z_b⟩ +0.469 (exact) | −0.106 ± 0.015 | −0.103 ± 0.017 | **+0.014 ± 0.021 [−0.028, +0.056]** | **198** / 22 | −0.038 |
| 21 | 0.8 | 5 | M +0.459 (exact) | −0.150 ± 0.003 | −0.137 ± 0.003 | **−0.015 ± 0.005 [−0.025, −0.005]** | **16** / 2.0 | −0.050 |
| 21 | 0.8 | 5 | W10 +0.110 (exact) | −0.066 ± 0.016 | −0.072 ± 0.022 | +0.023 ± 0.041 [−0.041, +0.154] | ∞ / 172 ⚠ | −0.006 ⚠ |
| 21 | 0.8 | 5 | S₅ +0.189 (exact) | −0.142 ± 0.016 | −0.105 ± 0.016 | +0.019 ± 0.059 [−0.097, +0.177] | 8.6 × 10⁴ / 97 ⚠ | −0.040 ⚠ |
| 21 | 0.8 | 10 | ⟨Z_b⟩ +0.390 (exact) | −0.154 ± 0.015 | −0.135 ± 0.018 | **+0.009 ± 0.030 [−0.050, +0.068]** | **123** / 61 | −0.060 |
| 21 | 0.8 | 10 | M +0.318 (exact) | −0.201 ± 0.003 | −0.191 ± 0.004 | −0.045 ± 0.010 [−0.064, −0.026] | ∞ / 23 ⚠ | −0.070 ⚠ |
| 21 | 0.8 | 10 | W10 +0.088 (exact) | −0.094 ± 0.016 | −0.068 ± 0.017 | −0.080 ± 0.016 [−0.126, −0.029] | ∞ / 29 ⚠ | +0.000 ⚠ |
| 21 | 0.8 | 10 | S₁₀ +0.468 (exact) | −0.192 ± 0.015 | −0.135 ± 0.021 | +0.042 ± 0.029 [−0.007, +0.103] | ∞ / 118 | −0.071 |
| 21 | π/2 | 5 | S₅ +1 (Clifford) | −0.487 ± 0.014 | −0.491 ± 0.014 | −0.232 ± 0.043 [−0.308, −0.142] | ∞ / ∞ | −0.255 |
| 21 | π/2 | 10 | S₁₀ −1 (Clifford) | +0.776 ± 0.015 | +0.746 ± 0.018 | +0.410 ± 0.306 [+0.221, +0.809] | ∞ / ∞ | +0.450 |
| 50 | 0.8 | 5 | ⟨Z_b⟩ +0.498 (light cone) | −0.073 ± 0.014 | −0.069 ± 0.015 | −0.072 ± 0.025 [−0.123, −0.020] | ∞ / 24 | −0.044 |
| 50 | 0.8 | 5 | M +0.465 (light cone) | −0.119 ± 0.002 | −0.110 ± 0.002 | −0.045 ± 0.004 [−0.053, −0.037] | ∞ / 0.8 | −0.052 |
| 50 | π/2 | 5 | S₅ +1 (Clifford) | −0.633 ± 0.015 | −0.602 ± 0.017 | −0.355 ± 0.237 [−0.782, −0.102] | ∞ / ∞ | −0.456 |
| 50 | π/2 | 10 | S₁₀ +1 (Clifford) | −0.528 ± 0.014 | −0.475 ± 0.015 | −0.290 ± 0.082 [−0.414, −0.098] | ∞ / ∞ | −0.440 |
| 100 | 0.8 | 5 | ⟨Z_b⟩ +0.498 (light cone) | −0.099 ± 0.014 | −0.085 ± 0.013 | −0.078 ± 0.024 [−0.126, −0.025] | ∞ / 24 | −0.044 |
| 100 | 0.8 | 5 | M +0.455 (light cone) | −0.128 ± 0.001 | −0.115 ± 0.002 | −0.040 ± 0.003 [−0.046, −0.035] | ∞ / 0.5 | −0.055 |
| 100 | 0.8 | 5 | S₅ +0.474 (light cone) | −0.119 ± 0.015 | −0.126 ± 0.015 | −0.064 ± 0.037 [−0.136, +0.016] | ∞ / 71 | −0.070 |
| 100 | 0.8 | 10 | S₁₀ +0.688 (light cone) | −0.301 ± 0.015 | −0.316 ± 0.016 | −0.135 ± 0.068 [−0.249, +0.060] | ∞ / ∞ | −0.190 |
| 100 | π/2 | 5 | S₅ +1 (Clifford) | −0.214 ± 0.010 | −0.168 ± 0.011 | −0.146 ± 0.019 [−0.181, −0.110] | ∞ / 22 | −0.129 |
| 100 | π/2 | 10 | S₁₀ +1 (Clifford) | −0.280 ± 0.011 | −0.258 ± 0.014 | −0.188 ± 0.031 [−0.244, −0.124] | ∞ / 655 | −0.207 |

![pareto with device points](results/pareto_bias_vs_cost.png)
![ibm_fez ZNE curves](results/ibm_fez_zne_curves.png)

The Pareto figure (§5.3) now carries the device: black-edged markers at the billed QPU seconds per point, giving the
median and interquartile range of |bias| + 1.96 SE over the certified points above. The second figure shows the device's
E(λ) at λ = 1, 3, 5 with the runtime's exponential and the linear fit, for five points.

#### 5.9.3 Which arm wins at each (n, k), and where none reaches the target

The winner is the arm with the fewest QPU seconds to the target on each certified informative point. Costs come from
the point-estimate bias, whose own 95 % CI is in the table.

| n | k | points | winner (QPU s per point) | no arm reaches 0.02 |
|---|---|---|---|---|
| 21 | 5 | 5 | ZNE on ⟨Z_b⟩ (198), M (16), S₅ at θ_h = 0.8 (8.6 × 10⁴, i.e. never in practice) | W10; S₅ at π/2 |
| 21 | 10 | 5 | ZNE on ⟨Z_b⟩ (123) | M, W10, S₁₀ at θ_h = 0.8; S₁₀ at π/2 |
| 50 | 5 | 3 | none | ⟨Z_b⟩, M, S₅ at π/2 |
| 50 | 10 | 1 | none | S₁₀ at π/2 (the only certified point) |
| 100 | 5 | 4 | none | ⟨Z_b⟩, M, S₅ at θ_h = 0.8, S₅ at π/2 |
| 100 | 10 | 2 | none | S₁₀ at θ_h = 0.8 and π/2 |

- No arm meets the target at the 4 000 shots that ran, on any of the 20 points: the best is ZNE's M at 21 qubits, k = 5,
  at 0.025.
- ZNE reaches it in principle on 4 points, all on 21 qubits.
  - It costs 2–9× the model's prediction: 198 s against 22 s for ⟨Z_b⟩ at k = 5, 16 against 2.0 for M, 123 against 61
    for ⟨Z_b⟩ at k = 10.
  - One ⟨Z_b⟩ point at k = 5 would take more than the 129 s left in this month's allowance.
- **At 50 and 100 qubits no arm reaches 0.02 anywhere.** ZNE's bias exceeds 0.02 at 95 % on 7 of those 10 points. On
  the other three (the 100-qubit θ_h = 0.8 stabilizers and the 50-qubit S₅) the point estimate is 0.06–0.36 and the CI
  is wide.
- The model predicted ZNE at 22–24 s for ⟨Z_b⟩ and ≤ 2 s for M at k = 5 on all three sizes. On the device, at 50 and
  100 qubits, ZNE moved ⟨Z_b⟩ by +0.001 and +0.021 (−0.072 against raw −0.073; −0.078 against −0.099).
  - The device E(λ) there is not one exponential. At 50 qubits it is 0.387, 0.260, 0.246: E(3) ≈ E(5) within 1 SE, so
    the fit extrapolates from a flattening curve.
  - At 21 qubits the bulk qubit is the same physical qubit 111, and E(λ) = 0.440, 0.344, 0.301 extrapolates to +0.482
    against the exact +0.469.

#### 5.9.4 The single-qubit-noise floor on the Clifford stabilizers

The model's ZNE bias on a Clifford stabilizer is the damping of the unamplified single-qubit gates along the
Heisenberg-evolved string. The fake:fez lattices predicted 0.015–0.054; with the day's calibration on the lattices that
ran, it is 0.008–0.064.

| n | k | S_k | raw | TREX | ZNE device [95 % CI] | ZNE bias | model ZNE bias (1q floor) | device / model | ZNE E(1) − TREX |
|---|---|---|---|---|---|---|---|---|---|
| 21 | 5 | +1 | +0.513 | +0.509 | +0.768 [+0.692, +0.858] | −0.232 ± 0.043 | −0.022 | 11× | −0.022 ± 0.022 |
| 21 | 10 | −1 | −0.224 | −0.254 | −0.590 [−0.779, −0.191] | +0.410 ± 0.306 | +0.064 | 6× | +0.061 ± 0.027 |
| 50 | 5 | +1 | +0.367 | +0.398 | +0.645 [+0.218, +0.898] | −0.355 ± 0.237 | −0.048 | 7× | −0.176 ± 0.024 |
| 50 | 10 | +1 | +0.471 | +0.525 | +0.710 [+0.586, +0.902] | −0.290 ± 0.082 | −0.035 | 8× | −0.189 ± 0.021 |
| 100 | 5 | +1 | +0.786 | +0.832 | +0.854 [+0.819, +0.890] | −0.146 ± 0.019 | −0.008 | 17× | −0.135 ± 0.015 |
| 100 | 10 | +1 | +0.720 | +0.742 | +0.812 [+0.756, +0.876] | −0.188 ± 0.031 | −0.017 | 11× | −0.183 ± 0.019 |

- **ZNE leaves 0.15–0.41 on every Clifford stabilizer, 6–17× the predicted single-qubit floor.** 15–41 % of a
  stabilizer that should read ±1 is lost to noise the extrapolation does not remove.
  - ZNE still improves on TREX everywhere: by +0.02 to +0.34 toward ±1.
  - The bootstrap CI of the bias excludes zero on all six. The 21-qubit k = 10 point is the least precise (± 0.31):
    its E(λ) changes sign.
- **The ZNE job's own λ = 1 point is not the circuit TREX measured.**
  - Its gate-twirled value is 0.13–0.19 below the TREX job's on the 50- and 100-qubit stabilizers (z = −7 to −10),
    and 0.06 ± 0.03 closer to 0 on the 21-qubit S₁₀ = −1 (last column).
  - It is 0.06–0.07 above it on the 21-qubit θ_h = 0.8 points (⟨Z_b⟩ +0.075 ± 0.022, S₁₀ +0.057 ± 0.026).
  - So the noise ZNE amplifies (twirled, folded) is not the noise of the unmitigated circuit, and part of the residual
    is set before any extrapolation.
  - Drift cannot be excluded either. The jobs were submitted 41 s apart, but the records do not say when each one ran.
- What the residual is made of (idle and T1 noise that 2q folding does not scale in proportion, coherent errors that
  twirling turned into stochastic ones, readout-correlated errors TREX does not model) cannot be separated with these
  three arms. PEA, which learns and amplifies the layer noise itself, is the arm that would test it, and it did not run.

#### 5.9.5 The laptop model is a lower bound on the device's bias

| comparison (certified, informative, model-reliable points) | points | device bias / model bias: median (range) | device beyond the model at 95 % |
|---|---|---|---|
| raw vs the model with the day's ibm_fez calibration | 16 | 1.8× (1.2–3.0) | 16 of 16 |
| TREX vs the same model | 16 | 2.3× (1.2–3.7) | 16 of 16 |
| raw vs the fake:fez model of §5.3 (21 qubits, same logical circuits) | 8 | 2.1× (1.4–2.8) | 8 of 8 |
| TREX vs the fake:fez model | 8 | 2.0× (1.4–2.9) | 8 of 8 |

- The direction is always the same: the device is noisier than a Pauli model built from its own calibration. That is
  what §5.5 found against experiment 38's runs (up to 1.7×), and here it reaches 3.7×.
- The day's calibration is *better* than fake:fez's (median CZ error 2.7 × 10⁻³ against 3.8 × 10⁻³), so the
  day-calibrated model predicts even smaller biases. The gap is idle, crosstalk, leakage and coherent error, which the
  model omits.
- Experiment 43's census of the same chip on the same day measured randomized-benchmarking errors 1.67× and
  mirror-circuit edge errors 1.29× their calibration values (`../43-chip-noise-census-drift`, `metrics.headline`).
- The 21-qubit raw ⟨Z_b⟩ bias at k = 5 (−0.106 ± 0.015) is twice experiment 38's on `ibm_fez` (−0.049 ± 0.014,
  2026-10-05, other qubits; §5.5).
- For the mitigated arm, the device's ZNE bias is 2–21× the model's (0.003–0.064) on the 11 model-reliable points where
  the device's bias CI excludes zero.
- **So §5.3's ZNE costs are optimistic.** At 21 qubits ⟨Z_b⟩ took 198 s at k = 5 (predicted 28 s; 22 s with the day's
  calibration) and 123 s at k = 10 (130 s; 61 s). At 50 and 100 qubits the predicted 38–39 s became ∞.

#### 5.9.6 Zero-valued controls and bracket rows

**Controls.** At θ_h = π/2, ⟨Z_b⟩, M and W10 are exactly 0 (Clifford): 18 points per arm. An arm must not invent signal
there.

- Raw: |z| > 2 on 3 of 18, χ² = 25.3. The largest is M = +0.0050 ± 0.0016 on 100 qubits at k = 5, the small
  T1/readout-asymmetry offset the §5.6 rehearsal predicted.
- TREX: |z| > 2 on 1 of 18, χ² = 17.9.
- ZNE: |z| > 2 on 0 of 18, χ² = 7.5, by propagated SE. But its exponential fit of sign-changing data returns
  ⟨Z_b⟩ = +0.078 (50 qubits, k = 5) and −0.078 (100 qubits, k = 5), whose bootstrap CIs exclude 0 ([+0.011, +0.154] and
  [−0.166, −0.026]). Extrapolating noise is a way to invent signal.

**Bracket rows** (not certified, not in any verdict). The referees were recomputed at collection without MPS, so the
θ_h = 0.8, k = 10 brackets are SPD-only here. On fake:fez's balls the SPD–MPS spread was 0.07–0.18 (§5.2).

| n | θ_h | k | observable | referee (class, spread) | raw | TREX | ZNE |
|---|---|---|---|---|---|---|---|
| 50 | 0.8 | 5 | W10 | +0.043 (LC-MPS, spread 0.003) | +0.017 ± 0.016 | +0.032 ± 0.019 | +0.118 ± 0.244 |
| 50 | 0.8 | 5 | S₅ | +0.024 (LC-MPS, spread 0.003) | −0.003 ± 0.016 | +0.027 ± 0.020 | −0.020 ± 0.022 (re-fit; runtime 0 ± 0) |
| 50 | 0.8 | 10 | ⟨Z_b⟩ | +0.447 (SPD, spread 0.001) | +0.304 ± 0.015 | +0.309 ± 0.020 | +0.344 ± 0.033 |
| 50 | 0.8 | 10 | M | +0.450 (SPD, spread 0.053) | +0.267 ± 0.002 | +0.278 ± 0.002 | +0.394 ± 0.017 |
| 50 | 0.8 | 10 | W10 | 0 (SPD collapsed) | −0.015 ± 0.016 | +0.052 ± 0.015 | −0.032 ± 0.025 |
| 50 | 0.8 | 10 | S₁₀ | 0 (SPD collapsed) | −0.018 ± 0.016 | −0.003 ± 0.020 | +0.022 ± 0.033 |
| 100 | 0.8 | 5 | W10 | +0.043 (LC-MPS, spread 0.003) | +0.009 ± 0.016 | +0.014 ± 0.017 | +0.023 ± 0.033 |
| 100 | 0.8 | 10 | ⟨Z_b⟩ | +0.447 (SPD, spread 0.001) | +0.282 ± 0.015 | +0.290 ± 0.015 | +0.376 ± 0.028 |
| 100 | 0.8 | 10 | M | +0.354 (SPD δ = 10⁻² only) | +0.226 ± 0.002 | +0.238 ± 0.002 | +0.343 ± 0.006 |
| 100 | 0.8 | 10 | W10 | 0 (SPD collapsed) | −0.005 ± 0.016 | +0.006 ± 0.025 | −0.033 ± 0.025 (re-fit; runtime 0 ± 0) |

These numbers certify nothing. A ZNE M of 0.343 ± 0.006 against an SPD value of 0.354 looks like agreement within
2 SE. But on fake:fez's 100-qubit ball the same quantity was 0.358 by SPD and 0.536 by MPS (§5.2).

#### 5.9.7 Honest reading

1. **Unmitigated, the chip is 1.2–3.7× noisier than its calibration says**, on every certified point. Raw bias is
   0.07–0.30 on the θ_h = 0.8 points and 0.21–0.78 on the Clifford stabilizers. TREX removes only the readout share:
   it changes the bias by −0.015 to +0.057.
2. **ZNE works at 21 qubits and stops working at 50–100.**
   - At 21 qubits it brings ⟨Z_b⟩ within 1 SE of the exact value at both depths (+0.014 ± 0.021, +0.009 ± 0.030) and M
     to −0.015 ± 0.005.
   - At 50 and 100 qubits ⟨Z_b⟩ stays as biased as raw (−0.072, −0.078), M keeps −0.045 and −0.040 (z = −11, −14), and
     the Clifford stabilizers keep 0.15–0.36. Nothing there reaches 0.02 at any shot count.
3. **The QPU seconds to a fixed accuracy are 2–9× the prediction where finite, and infinite at 50–100 qubits.** The
   model's bias and cost predictions are lower bounds; §5.3–5.4 should be read that way.
4. **The runtime's ZNE error bars cannot be used as reported.** They scale with the residual of a three-point fit
   (0.003 where shot noise implies 0.07), and 56 of 708 extrapolations are degenerate "0 ± 0" growing exponentials
   that pass the success check. Recompute them from `stds_noise_factors`, as the analysis script does.
5. **The question this experiment exists for, PEA against folding, is still open.** The PEA arm (and experiment 38's
   fold arm) did not run, and 129 s of the month's 600 remain, too little for PEA's learning phase.

**Not run.** PEA on one lattice (≈ 17 s plus a learning phase of very roughly 230 s) and the Sampler fold arm (≈ 42 s):

```bash
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --arm pea --lattices 50 --submit --no-wait
uv run python scripts/hardware_run_ibm.py --backend ibm_fez --arm fold --submit --no-wait
```

A run on another day builds new lattices from that day's calibration. `analyse_hardware_offline.py` would then need the
new job ids (`JOBS`) and a per-qubit calibration snapshot of that day for its `--model` rerun.

## 6. Discussion & limitations

- **What the device run says (§5.9).**
  - On `ibm_fez` the raw and TREX biases were 1.2–3.7× the model's.
  - The model expected ZNE to reach 0.02 on ⟨Z_b⟩ at every size for 22–39 s per point. It did so only at 21 qubits,
    for 123–198 s.
  - At 50 and 100 qubits the mitigated ⟨Z_b⟩ and M kept 0.04–0.08 and the Clifford stabilizers 0.15–0.36, 6–17× the
    single-qubit floor.
  - That extra error is either not amplified by gate folding or introduced by the twirled circuits themselves: the ZNE
    job's λ = 1 stabilizer values sit 0.13–0.19 below the TREX job's on the same qubits.
  - The cost of a fixed accuracy was 2–9× the prediction where finite. A lower-bound noise model gives lower-bound
    costs.
- **Mitigation trades bias for variance, and the variance grows exponentially with depth.** Raw → TREX → ZNE / PEA
  lowers the bias by an order of magnitude at k = 5. The error bar of the extrapolated estimate scales like the
  inverse of the remaining signal: in the model, the 4 000-shot SE on the Clifford stabilizer goes from 0.033 (21
  qubits, k = 5) to 0.18 (50 qubits, k = 10) and 1.42 (100 qubits, k = 10) for ZNE. The QPU seconds to a fixed target
  go from tens to "never". This is the exponential sampling cost the general bounds (Takagi et al.; Quek et al.)
  require, seen on one circuit family.
- **No arm creates information the circuit lost.** Every extrapolation assumes a functional form for E(λ) between
  the measured factors and λ = 0. Gate folding and PEA amplify only the noise they model (two-qubit layers here). The
  single-qubit and idle noise survives as a bias no shot count removes: 0.015–0.054 in the model, and 0.15–0.41 on
  `ibm_fez` (§5.9.4). The 2-point linear fold of experiment 38 is cheaper per point
  but systematically biased once the signal decays (k = 10).
- **Only the classes exact, Clifford and light-cone certify anything.**
  - At 50 and 100 qubits, k = 10, θ_h = 0.8, the referees disagree by 0.07–0.18; MPS fidelity is 0.09–0.37 and SPD
    collapses the multi-qubit strings to 0.
  - A device number there, mitigated or not, is a number nobody can check. It certifies nothing about the device or
    the mitigation (`docs/04` §2 artefact 12).
  - The Clifford stabilizers are the only certified nonzero observables at depth; they test bias where noise
    matters most. But they are Clifford: they say how well an arm undoes noise on a stabilizer state, not on the
    non-Clifford dynamics a utility claim is about.
- **What the laptop cannot tell.**
  - PEA's advantage over folding on hardware comes from coherent errors, mis-learned layers and drift, none of which
    a Pauli model contains. In the model ZNE and PEA have identical bias by construction; only their variance
    differs. The device run did not settle this: the PEA arm was not run.
  - The local `fake:fez` primitives silently ignore every mitigation option, so no Estimator arm was rehearsed. Only
    the Sampler fold arm, whose mitigation runs on the laptop, was.
  - The PEA learning cost is an assumption-laden estimate (§5.9).
- **Simulability, plainly.**
  - Everything at 21 qubits is exactly simulable (≈ 2 s per statevector).
  - At 50 and 100 qubits the k = 5 single-Z values are light-cone exact (≤ 22-qubit cones), and every θ_h = π/2 value
    is Clifford-exact at any size.
  - The θ_h = 0.8, k = 10 points are not certifiably simulated here. They are also not certified by the device:
    nobody can check them.
  - The utility question at these points is open in both directions. Better tensor-network referees (belief
    propagation on heavy-hex, Tindall et al.) are the missing classical arm.
- **Other limitations.**
  - One calibration snapshot (fake:fez, 2025-02-26) for the §5.3 predictions. §5.9 reruns the model with the day's
    per-qubit `ibm_fez` calibration, read from experiment 43's record of the same `backend.properties()` snapshot.
  - One device run per arm, in one calibration window. The three jobs' execution times are not recorded, so drift
    between them cannot be excluded.
  - The runtime's ZNE `stds` were replaced by propagated SEs and parametric bootstraps (§5.9.1). Both treat the three
    noise-factor values as independent Gaussians with the runtime's per-factor SEs.
  - On the device the 50- and 100-qubit θ_h = 0.8, k = 10 brackets are SPD-only: MPS was not run at collection.
  - The Pauli model has no idle, crosstalk, leakage or coherent error, and readout is symmetric.
  - M's SE assumes independent single-Z estimates.
  - The exponential extrapolator is a log-linear fit with a success heuristic, not IBM's implementation.
  - The QPU-second rule (1.4 s per 4 000-shot circuit) was measured on 21-qubit Sampler jobs. Twirled Estimator jobs
    run extra randomizations and calibration circuits that it does not count. On `ibm_fez` the billed seconds per
    circuit were 1.25 (raw), 2.0 (TREX) and 4.33 (ZNE, three factors), against 1.4, 1.4 and 4.2.
  - The rehearsal lattice is 12 qubits.
  - The model is unreliable (> 0.01 off a certified referee) for the multi-qubit strings at θ_h = 0.8 and for M at
    k = 10, n = 21; those cells are flagged and left out of the verdict.

## 7. Reproduce

```
cd experiments/48-error-mitigation-showdown
uv sync
uv run pytest -q                    # 15 tests, ≈ 60 s: observable order vs statevector + harness SparsePauliOp + device
                                    # embedding (3 q); light cone = statevector; light-cone MPS; --arm -> harness flags
                                    # and EstimatorV2 options (incl. the PEA layer patch); local mode ignores options;
                                    # SPD = exact (12 q); SPD = Stim beyond 64 q; noisy SPD = density matrix; Stim and
                                    # stabilizers = statevector; extrapolators; readout inversion; lattices on fake:fez;
                                    # --quick smoke run; hardware dry run; the ibm_fez records (rows reproduced from
                                    # the stored evs, the degenerate ZNE fits, runtime std = 1.837 × residual-scaled SE)
uv run python run.py --quick        # 21-qubit patch, k = 5, arms raw + zne: ≈ 10 s
uv run python run.py                # full: 12/21/50/100 qubits, k = 5, 10, all arms, MPS referees: ≈ 14 min (loaded laptop)
uv run python run.py --rehearse     # + the fake:fez rehearsals of every arm through the harness (≈ 5 min more)
uv run python run.py --replot       # redraw the figures from results/results.json
uv run python scripts/hardware_run_ibm.py --backend fake:fez --arm zne     # dry run of one arm (see scripts/HARDWARE.md)
uv run python scripts/analyse_hardware_offline.py           # §5.9 from the ibm_fez records, offline: ≈ 30 s
uv run python scripts/analyse_hardware_offline.py --model   # + the Pauli model on the lattices that ran: ≈ 9 min
```

Outputs:

- `results/results.json`: config; lattices with referees, predictions and SPD/MPS diagnostics; the table; the
  verdict; the budget; the rehearsal comparison; experiment 38's hardware re-analysis.
- `results/table.csv`.
- `results/pareto_bias_vs_cost.png`, `results/cost_to_target.png`, `results/zne_curves.png`.
- `results/run.log`.
- `results/hardware/<arm>/`: a dry run and a fake:fez rehearsal record per arm; for raw, TREX and ZNE also the
  `ibm_fez` pending and result records.
- `results/hardware/analysis_ibm_fez.json` and `table_ibm_fez.csv`: the §5.9 analysis (every row with value, SE,
  bias, CI, cost to target and the model's prediction; the ZNE diagnostics per observable).
- `results/hardware/model_ibm_fez_2026-10-08.json`: the Pauli model on the lattices that ran, with the day's
  calibration. `results/hardware/ibm_fez_calibration_2026-10-08.json`: that calibration for the 100 qubits used.
- `results/ibm_fez_zne_curves.png`: the device's E(λ) and its extrapolations.

`run.py` reads experiment 38's `results/results.json` and `results/hardware/ibm_*.json` read-only, and draws the
device points from `results/hardware/analysis_ibm_fez.json` if present. `analyse_hardware_offline.py` reads experiment
43's `ibm_fez` record read-only, once, to extract the day's per-qubit calibration.

## References

- Y. Kim et al., "Evidence for the utility of quantum computing before fault tolerance", Nature 618, 500–505 (2023).
- E. van den Berg, Z. K. Minev, A. Kandala, K. Temme, "Probabilistic error cancellation with sparse Pauli–Lindblad models on noisy quantum processors", Nat. Phys. 19, 1116 (2023), arXiv:2201.09866.
- E. van den Berg, Z. K. Minev, K. Temme, "Model-free readout-error mitigation for quantum expectation values", PRA 105, 032620 (2022), arXiv:2012.09738.
- K. Temme, S. Bravyi, J. M. Gambetta, "Error mitigation for short-depth quantum circuits", PRL 119, 180509 (2017), arXiv:1612.02058.
- T. Giurgica-Tiron, Y. Hindy, R. LaRose, A. Mari, W. J. Zeng, "Digital zero noise extrapolation for quantum error mitigation", arXiv:2005.10921 (2020).
- Z. Cai, "Multi-exponential error extrapolation and combining error mitigation techniques for NISQ applications", npj QI 7, 80 (2021).
- S. Anand, K. Temme, A. Kandala, M. Zaletel, "Classical benchmarking of zero noise extrapolation beyond the exactly-verifiable regime", arXiv:2306.17839 (2023).
- J. Tindall, M. Fishman, E. M. Stoudenmire, D. Sels, "Efficient tensor network simulation of IBM's Eagle kicked Ising experiment", PRX Quantum 5, 010308 (2024), arXiv:2306.14887.
- T. Begušić, G. K.-L. Chan, arXiv:2306.16372 (2023); T. Begušić, J. Gray, G. K.-L. Chan, Sci. Adv. 10, eadk4321 (2024), arXiv:2308.05077.
- R. Takagi, S. Endo, S. Minagawa, M. Gu, "Fundamental limits of quantum error mitigation", npj QI 8, 114 (2022), arXiv:2109.04457.
- Y. Quek, D. Stilck França, S. Khatri, J. J. Meyer, J. Eisert, "Exponentially tighter bounds on limitations of quantum error mitigation", Nat. Phys. 20, 1648 (2024), arXiv:2210.11505.
- C. Gidney, "Stim: a fast stabilizer circuit simulator", Quantum 5, 497 (2021).
- J. Gray, "quimb: a python library for quantum information and many-body calculations", J. Open Source Softw. 3, 819 (2018).
