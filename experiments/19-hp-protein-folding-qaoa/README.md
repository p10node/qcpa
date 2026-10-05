# Penalty vs. penalty-free QAOA for 2D HP lattice protein folding with a turn encoding: an exhaustive audit of the energy landscape at N = 6–10

**Abstract.** Lattice protein folding in the hydrophobic–polar (HP) model is a standard target for quantum optimisation papers, which encode a conformation as a bitstring of chain turns and add penalty terms for self-intersections. A 2026 proposal replaces the penalty with a "penalty-free" objective that only rewards contacts between beads on distinct sites, validated at N = 4, 6. We enumerate the complete energy landscape of both objectives for 30 sequences of length N = 6–10 (7–15 qubits, up to 32 768 bitstrings) against the true HP energy and its exhaustive optimum, and run QAOA (p ≤ 3, COBYLA, plus a 50×50 (γ, β) grid at p = 1), simulated annealing, a random-restart hill climb and an exact depth-first folding solver on each. Three findings. (1) Feasibility collapses with length: the fraction of bitstrings that decode to a self-avoiding walk falls from 38 % at N = 6 to 8 % at N = 10, so a uniform sampler finds a ground state with probability 0.16 % at N = 10. (2) The penalty objective with the literature's default weight λ = 2 has an *infeasible* minimiser on 30 % of the N = 10 bitstrings that attain its minimum and a minimum *below* the true optimum on 1 of 6 sequences (spurious contacts through overlapping beads); λ ≥ 3 is needed for a correct minimiser at N ≥ 7. The penalty-free objective's minimiser is feasible on 99 % and correct on 83 % of sequences at N = 9–10 without any weight tuning. (3) QAOA nevertheless reaches only P(optimal) = 1.1–1.5 % at N = 10 for either objective at p = 3 (7–9× the uniform baseline), with the penalty-free objective giving 1.6–2.7× higher feasibility of samples than the penalty objective at every N. Simulated annealing on the penalty-free landscape finds the optimum on 30/30 sequences in ≤ 52 ms; the depth-first solver takes 0.1–3.6 ms. The turn encoding's qubit count (2N − 5) and its feasible fraction (≈ 0.8^N) are the limiting facts, not the choice of objective.

## 1. Background & gap

The HP model (Lau & Dill 1989) folds a binary sequence on a lattice to maximise hydrophobic contacts; it is NP-hard on the square lattice (Crescenzi et al. 1998) and small enough to be exhaustively solvable up to N ≈ 25–30, which makes it a favourite quantum-optimisation demonstration: Perdomo-Ortiz et al. (Sci. Rep. 2012) and Babbush et al. (arXiv:1211.3422) on D-Wave with turn encodings; Robert et al. (npj QI 2021, arXiv:1908.02163) on a tetrahedral lattice with a VQE-style solver; Fingerhuth, Babej, Ing (arXiv:1810.13411) with QAOA; and arXiv:2311.14141, arXiv:2510.15316, arXiv:2604.26861 more recently. The 2026 paper arXiv:2606.02104 proposed a penalty-free objective that only counts contacts between beads on distinct sites, arguing that it removes the penalty-weight tuning problem; it was validated at N = 4 and 6.

What is missing is an audit against the full landscape at the sizes those demonstrations actually run (7–15 qubits): does the minimiser of each surrogate coincide with the true HP optimum, how much of the Hilbert space is feasible, and how much of QAOA's success probability is explained by the feasible fraction alone. The same audit discipline was applied in experiments 02 and 03 of this repo to QUBO encodings; here the objectives are not quadratic, so QAOA is run with exact diagonal phases.

## 2. Problem formulation

**HP model.** Sequence s ∈ {H, P}^N on Z². Conformation = self-avoiding walk p_0 … p_{N−1}. Energy E_true = −#{(i, j): j ≥ i + 2, s_i = s_j = H, |p_i − p_j|₁ = 1}, i.e. minus the number of non-bonded H–H lattice contacts; E_true = +∞ if any two beads share a site.

**Turn encoding** (`hp.py`). Bond b_1 fixed to +x (translation, rotation), b_2 ∈ {+x, +y} (1 bit; the reflection and the always-infeasible immediate backtrack are removed without losing any self-avoiding walk), b_3 … b_{N−1} free (2 bits each). n = 2N − 5 qubits: N = 6 → 7, 8 → 11, 10 → 15. Bit order follows qcore (qubit 0 = most significant).

**Objectives on a bitstring x.**
- penalty: E_pen = −contacts_all + λ·overlaps + μ·backtracks (λ = 2, μ = 1 by default; `contacts_all` counts contacts even between beads on overlapping sites, as the naive circuit-friendly form does);
- penalty-free (variant of arXiv:2606.02104): E_free = −contacts_clean + λ₁·(N − distinct_sites), where `contacts_clean` counts only contacts between beads that are alone on their sites and the second term is a bounded spreading reward (λ₁ = 1);
- both coincide with E_true on every feasible x.

**Audit quantities** (all bitstrings enumerated). Feasible fraction; number of optimal conformations; for each surrogate: is its argmin feasible, is it HP-optimal, is its minimum below the true optimum (spurious contacts), and the smallest λ (resp. λ₁) in {1, 2, 3, 5} (resp. {0, 1, 2}) for which the argmin is feasible and optimal.

## 3. Method

- **Enumeration** (`hp.py:build_landscape`): vectorised decoding of all 2^n bitstrings to positions; contacts, overlaps, backtracks, distinct sites, and all three energies as arrays. This is the ground truth for every metric below.
- **QAOA** (`qaoa_diag.py`): |+⟩^n, then p layers of the diagonal phase e^{−iγE(x)} applied element-wise on the statevector and the mixer RX(2β) on every qubit; exact probabilities (infinite-shot limit). COBYLA ≤ 100 evaluations from the linear-ramp initial angles; at p = 1 also a 50×50 grid over (γ, β) ∈ [0, π]² to remove optimiser luck. The mixer/initial-state implementation is cross-checked against the same circuit on qcore's `aer` backend (max |Δψ| = 1.2 × 10⁻¹⁶). This is the one deviation from the backend API: the objectives are not 2-local Pauli sums, so they are applied as diagonals rather than through the IR.
- **Metrics per run:** P(feasible) and P(optimal) of the QAOA output distribution; approximation ratio ⟨E_true⟩/E_min over the feasible part; P(optimal | feasible).
- **Classical:** exact depth-first folding solver with pruning (`classical.py:dfs_fold`); simulated annealing on the surrogate diagonal (200 reads); random-restart hill climb over conformations (50 restarts).
- **Sequences:** per N the prefix of the Unger–Moult 20-mer HPHPPHHPHPPHPHHPPHPH, all-H, a P-capped H core, and 3 seeded random sequences (6 per N, 30 total).

## 4. Experimental setup

| item | value |
|---|---|
| N | 6, 7, 8, 9, 10 → n = 7, 9, 11, 13, 15 qubits (2^n = 128 … 32 768) |
| sequences | 6 per N (bench prefix, all-H, capped core, 3 random; seed 0) |
| QAOA | p ∈ {1, 2, 3}, COBYLA ≤ 100, linear-ramp init; grid 50×50 at p = 1 |
| λ, μ, λ₁ | 2, 1, 1 (sweeps λ ∈ {1, 2, 3, 5}, λ₁ ∈ {0, 1, 2} in the audit) |
| SA | 200 reads on each surrogate diagonal |
| backend | numpy statevector; `aer` for the consistency check |
| hardware | Apple Silicon laptop, Python 3.13 |
| wall-clock, full run | 96 s |
| wall-clock, `--quick` (N = 6, 7; p ≤ 2; 15×15 grid) | ≈ 10 s |

## 5. Results

### 5.1 The landscape (mean over 6 sequences per N)

| N | qubits | feasible fraction | mean #optimal conformations | uniform P(optimal) | DFS solver | enumeration |
|---|---|---|---|---|---|---|
| 6 | 7 | 0.375 | 5.5 | 0.043 | 0.09 ms | 0.18 ms |
| 7 | 9 | 0.258 | 13.7 | 0.027 | 0.22 ms | 0.36 ms |
| 8 | 11 | 0.179 | 15.2 | 0.0074 | 0.52 ms | 1.0 ms |
| 9 | 13 | 0.122 | 46.3 | 0.0057 | 1.4 ms | 4.5 ms |
| 10 | 15 | 0.084 | 53.5 | 0.0016 | 3.6 ms | 20 ms |

The feasible fraction decays as ≈ 0.68 per bead added (two bits per bead, of which one of four directions is a backtrack and further ones collide).

![landscape histogram](results/landscape_hist.png)

### 5.2 Do the surrogates have the right minimiser?

| N | penalty (λ = 2): argmin feasible | argmin HP-optimal (all sequences) | surrogate min below true opt | λ needed | penalty-free (λ₁ = 1): argmin feasible | argmin HP-optimal | λ₁ needed |
|---|---|---|---|---|---|---|---|
| 6 | 1.00 | 6/6 | 0/6 | 2 | 1.00 | 6/6 | 1 |
| 7 | 0.95 | 5/6 | 0/6 | 3 | 1.00 | 6/6 | 1 |
| 8 | 0.92 | 5/6 | 0/6 | 3 | 1.00 | 6/6 | 1 |
| 9 | 0.79 | 3/6 | 0/6 | 3 | 0.99 | 5/6 | 2 |
| 10 | 0.70 | 2/6 | 1/6 | 3 | 0.99 | 5/6 | 2 |

"argmin feasible" is the fraction of bitstrings attaining the surrogate's minimum that are self-avoiding walks; "λ needed" is the largest, over the 6 sequences, of the smallest weight in the sweep for which the surrogate's minimiser is feasible and HP-optimal. With λ = 2 the penalty objective lets a walk gain two spurious contacts by paying one overlap; at N = 10 one sequence's penalty minimum is strictly below the true optimum. The penalty-free objective needs no tuning up to N = 8 and λ₁ = 2 at N = 9–10 (the two failures are ties between a true optimum and an overlapping walk with equal clean-contact count).

### 5.3 QAOA (mean over 6 sequences per N; exact probabilities)

| N | p | penalty: P(opt) | P(feas) | ratio (feasible part) | penalty-free: P(opt) | P(feas) | ratio | uniform P(opt) |
|---|---|---|---|---|---|---|---|---|
| 6 | 1 | 0.070 | 0.52 | 0.20 | 0.067 | 0.48 | 0.19 | 0.043 |
| 6 | 3 | 0.064 | 0.56 | 0.18 | **0.172** | **0.81** | 0.28 | 0.043 |
| 8 | 1 | 0.015 | 0.26 | 0.17 | 0.008 | 0.23 | 0.14 | 0.0074 |
| 8 | 3 | 0.029 | 0.43 | 0.19 | **0.046** | **0.63** | 0.20 | 0.0074 |
| 9 | 3 | 0.030 | 0.39 | 0.29 | 0.035 | 0.55 | 0.25 | 0.0057 |
| 10 | 1 | 0.0043 | 0.14 | 0.20 | 0.0019 | 0.15 | 0.16 | 0.0016 |
| 10 | 3 | 0.0110 | 0.32 | 0.25 | **0.0146** | **0.50** | 0.23 | 0.0016 |

p = 1 grid search (best expectation over 50×50 angles): P(optimal) 0.110 / 0.120 (N = 6), 0.029 / 0.029 (N = 8), 0.0095 / 0.0088 (N = 10) for penalty / penalty-free — the grid confirms that COBYLA at p = 1 was near the p = 1 optimum and that p = 1 cannot do better than ≈ 6× uniform at N = 10. COBYLA used 38–100 evaluations; a p = 3 run at N = 10 takes 0.6 s.

![P(optimal) vs depth](results/p_optimal_vs_depth.png)  ![p = 1 heat maps](results/grid_p1_heatmap.png)

### 5.4 Classical solvers

| N | SA on penalty: optimal / feasible | SA on penalty-free: optimal / feasible | SA time | hill climb finds optimum | hill-climb hit rate |
|---|---|---|---|---|---|
| 6 | 6/6 / 6/6 | 6/6 / 6/6 | 11 ms | 6/6 | 0.27 |
| 8 | 5/6 / 5/6 | 6/6 / 6/6 | 28 ms | 5/6 | 0.15 |
| 10 | 5/6 / 5/6 | 6/6 / 6/6 | 51 ms | 5/6 | 0.11 |

SA on the penalty landscape fails exactly where the penalty minimiser is infeasible (§5.2); on the penalty-free landscape it is 30/30.

## 6. Discussion & limitations

1. **The encoding, not the objective, bounds QAOA.** Even a perfect sampler over the feasible subspace would have P(optimal) = #optimal / #feasible ≈ 0.02 at N = 10; QAOA at p = 3 reaches 0.011–0.015, i.e. it has essentially learned to concentrate on feasible walks (P(feasible) 0.32–0.50 vs 0.08 uniform) but not to rank them. Depth p ≤ 3 buys a 7–9× improvement over uniform at N = 10 and would need to grow with N to hold that factor.
2. **Penalty-free is better on every axis we measured**, for the same reason the encoding audits in experiments 02/03 found: a surrogate whose minimiser is *the* answer beats one that needs a weight tuned per instance. At N = 9–10 the penalty objective with the literature default λ = 2 is wrong on half the sequences; λ = 3 fixes it, at the cost of a larger energy scale that flattens the QAOA landscape (penalty P(feasible) is 1.6–2.7× lower than penalty-free at every N and p). The 2026 proposal's claim therefore survives the audit up to N = 10, with the caveat that its argmin ties with an infeasible walk on 2/12 sequences at N = 9–10 unless λ₁ = 2.
3. **No quantum advantage is claimed or observable.** DFS solves every instance in ≤ 3.6 ms; SA on the penalty-free diagonal in ≤ 52 ms; QAOA's best run at N = 10 returns the optimum 1.5 % of the time after 100 exact-expectation evaluations of a 15-qubit circuit.
4. **Limitations.** 2D square lattice only; turn encoding (a coordinate/one-hot encoding would change the feasible fraction and the qubit count); N ≤ 10 (2^15 bitstrings) so that every objective can be enumerated; six sequences per N; COBYLA from one initial point at p ≥ 2 (the p = 1 grid guards against local optima only at p = 1); infinite-shot expectations; the penalty-free objective is our variant of arXiv:2606.02104's construction, not a reproduction of its exact form.

## 7. Reproduce

```
cd experiments/19-hp-protein-folding-qaoa
uv sync
uv run pytest -q                 # decoder, overlaps, contacts, exhaustive optimum, QAOA at zero angles, smoke
uv run python run.py --quick     # N = 6, 7; ~10 s
uv run python run.py             # N = 6–10, p ≤ 3, 50×50 grid; ~1.5 min
```

Outputs: `results/results.json` (per-sequence audits, QAOA metrics and angles, SA and hill-climb results), `results/p_optimal_vs_depth.png`, `results/landscape_hist.png`, `results/grid_p1_heatmap.png`.

## References

- Lau, Dill. A lattice statistical mechanics model of the conformational and sequence spaces of proteins. Macromolecules 22, 3986 (1989).
- Crescenzi et al. On the complexity of protein folding. J. Comput. Biol. 5, 423 (1998).
- Unger, Moult. Genetic algorithms for protein folding simulations. J. Mol. Biol. 231, 75 (1993).
- Perdomo-Ortiz et al. Finding low-energy conformations of lattice protein models by quantum annealing. Sci. Rep. 2, 571 (2012).
- Babbush et al. Construction of energy functions for lattice heteropolymer models: efficient encodings for constraint satisfaction programming and quantum annealing. arXiv:1211.3422.
- Robert et al. Resource-efficient quantum algorithm for protein folding. npj Quantum Inf. 7, 38 (2021). arXiv:1908.02163.
- Fingerhuth, Babej, Ing. A quantum alternating operator ansatz with hard and soft constraints for lattice protein folding. arXiv:1810.13411.
- Penalty-free lattice folding objective. arXiv:2606.02104. Related: arXiv:2604.26861, arXiv:2510.15316, arXiv:2311.14141.
- Farhi, Goldstone, Gutmann. A Quantum Approximate Optimization Algorithm. arXiv:1411.4028.
