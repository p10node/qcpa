# QAOA for MaxCut on 3-regular graphs: parameter transfer, warm starts, and honest classical baselines at n = 6–20

**Abstract.** We benchmark the Quantum Approximate Optimization Algorithm (QAOA) on unweighted MaxCut over random 3-regular graphs with n = 6 … 20 vertices (5 instances per size, exact statevector simulation), against three classical baselines that are routinely omitted from QAOA papers: Goemans–Williamson SDP rounding, greedy 1-flip local search and simulated annealing. Three QAOA variants are compared at depth p = 1, 2, 3: (i) angles optimised once on the smallest instance and *transferred* unchanged to every larger graph, (ii) per-instance COBYLA optimisation from the transferred angles, and (iii) warm-start QAOA (WS-QAOA) seeded with the GW solution. All three classical baselines find the optimum on every instance. Transferred angles lose at most 0.02 in approximation ratio relative to per-instance optimisation, confirming parameter concentration on this family. WS-QAOA reaches ratio 0.97 at p = 1 and 0.996 at p = 3, but this is inherited from the classical warm start, not created by the quantum circuit. An equal-budget control of 2 000 uniformly random bitstrings separates the two things a sampler can be asked for: optimised QAOA's P(optimal) is 4–10× the uniform value at n = 6 and 540–10 000× at n = 20, so the circuit does concentrate on the optimum, yet the expected best of 2 000 uniform draws already reaches ratio 1.000 up to n = 8 and 0.92 at n = 20, so the best-of-shots ratio that QAOA benchmarks usually report is uninformative at this size. We also document a negative result: the convex QP relaxation proposed as a warm start in the literature is degenerate for unweighted MaxCut and collapses WS-QAOA to standard QAOA.

## 1. Background & gap

QAOA (Farhi, Goldstone, Gutmann, arXiv:1411.4028) is the canonical NISQ combinatorial-optimisation algorithm. Three empirical facts drive current research:

- **Parameter concentration / transfer.** Optimal angles for 3-regular MaxCut concentrate and can be transferred across instances and sizes (Brandão et al. arXiv:1812.04170; Wurtz & Lykov "fixed-angle conjecture" arXiv:2107.00677; Lotshaw et al. arXiv:2107.06553). Linear-ramp schedules give a universal initial point (Sack & Serbyn arXiv:2101.05742; Montañez-Barrera et al. arXiv:2405.09169).
- **Warm starts.** Egger, Mareček, Woerner (Quantum 5, 479, 2021; arXiv:2009.10095) seed QAOA with a continuous relaxation or a rounded classical solution and modify the mixer so that the classical solution is the mixer's ground state; recent extensions in arXiv:2603.10191.
- **Scaling, not instances.** Fraunhofer IAF (Aug 2026) and the 2026 consensus in the field is that quantum advantage claims must be shown as scaling trends against the *strongest* classical heuristics, not as absolute ratios on a few instances.

Gap addressed here: most QAOA benchmarks compare against random guessing or a single greedy baseline and rarely report P(optimal) alongside the expectation ratio. We report all of expectation ratio, best-of-shots ratio, P(optimal), and three classical baselines, for three QAOA variants, in one reproducible harness.

## 2. Problem formulation

Graph G = (V, E), |V| = n, unit weights. Cut objective C(x) = Σ_(i,j)∈E [x_i ≠ x_j]. Ising form (qcore `Hamiltonian.maxcut`):

H = Σ_(i,j)∈E ½ Z_i Z_j − |E|/2,  so  C(x) = −⟨x|H|x⟩,  MaxCut = −E_min(H).

Approximation ratio r = ⟨C⟩ / MaxCut where ⟨C⟩ = −⟨ψ|H|ψ⟩. P(optimal) = probability that a computational-basis sample achieves MaxCut.

## 3. Method

**QAOA circuit.** |ψ(γ, β)⟩ = Π_{k=1}^{p} e^{−iβ_k B} e^{−iγ_k C} |+⟩^n with B = Σ X_i. Implemented on the qcore IR as RZZ(−γ) per edge and RX(2β) per qubit (`qaoa.py:cost_layer`, sign chosen so literature angles apply; verified: p = 1 angles (0.616, 0.393) give r = 0.786 on a 10-vertex instance, matching the known 3-regular value).

**Variant (i) transferred angles.** Optimise angles on the first (smallest, n = 6) instance from the linear-ramp init; freeze them; evaluate on every other instance without optimisation.

**Variant (ii) per-instance optimisation.** COBYLA (maxiter 150, rhobeg 0.3) on the exact expectation, initialised at the transferred angles.

**Variant (iii) WS-QAOA.** Warm-start vector c ∈ [0,1]^n from the GW rounded solution x: c_i = 1 − ε if x_i = 1 else ε (ε = 0.1). Initial state ⊗ RY(θ_i)|0⟩ with θ_i = 2 arcsin √c_i; mixer RY(θ_i)·RZ(2β)·RY(−θ_i) per qubit, whose ground state is the warm-start product state (Egger et al. §3). Angles optimised by COBYLA from the linear-ramp init.

**Negative control.** The convex QP relaxation of the MaxCut QUBO (shift diagonal until PSD, projected L-BFGS-B), the other warm start of Egger et al. We report its spread max c − min c and the cut of its rounding.

**Equal-budget control.** 2 000 bitstrings drawn uniformly at random, scored exactly from the full diagonal of H (`classical.py:uniform_sampling_baseline`): P_U = P(one draw is optimal) = (number of optimal bitstrings) / 2^n, ⟨r⟩_U = mean cut ratio of one draw, and the expected best cut ratio among S = 2 000 i.i.d. draws, E[max] = Σ_v v (F(v)^S − F(v⁻)^S) with F the cumulative cut distribution. This is the checklist's "equal budget vs random search" item: it costs no circuit and no optimiser.

**Classical baselines.** GW: SDP via cvxpy/SCS, 50 random hyperplane roundings. Greedy: 1-flip local search, 20 restarts. SA: 10 reads × 300 sweeps, geometric schedule. Exact optimum: full diagonal of H (2^20 entries at n = 20).

**Metrics.** r (expectation), best-of-2000-shots ratio, P(optimal) from 2000 shots, P(optimal) relative to uniform sampling (P*/P_U), function evaluations.

## 4. Experimental setup

| item | value |
|---|---|
| graph family | random 3-regular, networkx, seeds 0…4 per n |
| n | 6, 8, 10, 12, 14, 16, 18, 20 (5 instances each, 40 total) |
| p | 1, 2, 3 |
| backend | qcore `aer` (Qiskit Aer statevector), exact expectations |
| shots for sampling metrics | 2000 |
| optimiser | COBYLA, maxiter 150 |
| hardware | Apple Silicon laptop, Python 3.13.5 |
| wall-clock, full run | 705 s |
| wall-clock, `--quick` | ≈ 60 s |

## 5. Results

Mean over 5 instances per n. `tr` = transferred angles, `opt` = per-instance optimised, `ws` = WS-QAOA (GW warm start), `P*` = P(optimal) for the optimised standard QAOA.

| n | GW | SA | greedy | p=1 tr / opt / ws | P* p=1 | p=2 tr / opt / ws | P* p=2 | p=3 tr / opt / ws | P* p=3 |
|---|---|---|---|---|---|---|---|---|---|
| 6  | 1.000 | 1.000 | 1.000 | 0.848 / 0.848 / 0.965 | 0.403 | 0.943 / 0.943 / 0.982 | 0.718 | 0.983 / 0.983 / 0.997 | 0.913 |
| 8  | 1.000 | 1.000 | 1.000 | 0.800 / 0.803 / 0.968 | 0.180 | 0.870 / 0.881 / 0.986 | 0.325 | 0.917 / 0.932 / 0.996 | 0.625 |
| 10 | 1.000 | 1.000 | 1.000 | 0.780 / 0.783 / 0.970 | 0.082 | 0.856 / 0.863 / 0.988 | 0.217 | 0.898 / 0.912 / 0.996 | 0.409 |
| 12 | 1.000 | 1.000 | 1.000 | 0.773 / 0.776 / 0.970 | 0.043 | 0.845 / 0.853 / 0.989 | 0.141 | 0.884 / 0.903 / 0.996 | 0.296 |
| 14 | 1.000 | 1.000 | 1.000 | 0.769 / 0.771 / 0.970 | 0.016 | 0.841 / 0.848 / 0.989 | 0.066 | 0.879 / 0.897 / 0.996 | 0.150 |
| 16 | 1.000 | 1.000 | 1.000 | 0.779 / 0.782 / 0.971 | 0.019 | 0.852 / 0.859 / 0.989 | 0.079 | 0.889 / 0.904 / 0.996 | 0.200 |
| 18 | 1.000 | 1.000 | 1.000 | 0.764 / 0.768 / 0.972 | 0.010 | 0.835 / 0.842 / 0.991 | 0.057 | 0.871 / 0.890 / 0.996 | 0.136 |
| 20 | 1.000 | 1.000 | 1.000 | 0.786 / 0.788 / 0.970 | 0.007 | 0.857 / 0.862 / 0.988 | 0.037 | 0.895 / 0.905 / 0.996 | 0.112 |

Best-of-2000-shots ratio was 1.000 for every variant, every p and every n (the optimum appears at least once in 2000 samples even at P* = 0.007).

**Equal-budget control: uniform sampling at 2 000 shots.** P_U = probability that one uniform draw is optimal, ⟨r⟩_U = mean cut ratio of one uniform draw, best-of-2000_U = exact expected best cut ratio among 2 000 uniform draws (all means over the 5 instances per n); P*/P_U = P(optimal) of the per-instance optimised standard QAOA divided by P_U.

| n | P_U | ⟨r⟩_U | best-of-2000_U | P*/P_U p=1 | P*/P_U p=2 | P*/P_U p=3 |
|---|---|---|---|---|---|---|
| 6 | 9.4 × 10⁻² | 0.643 | 1.000 | 4.3 | 7.7 | 9.7 |
| 8 | 1.9 × 10⁻² | 0.600 | 1.000 | 8.8 | 18.7 | 43.1 |
| 10 | 3.9 × 10⁻³ | 0.577 | 0.999 | 20.3 | 60.0 | 120 |
| 12 | 9.8 × 10⁻⁴ | 0.570 | 0.985 | 44.5 | 157 | 351 |
| 14 | 2.0 × 10⁻⁴ | 0.571 | 0.959 | 67.8 | 352 | 845 |
| 16 | 1.6 × 10⁻⁴ | 0.572 | 0.947 | 170 | 823 | 1 966 |
| 18 | 3.4 × 10⁻⁵ | 0.558 | 0.916 | 425 | 2 557 | 6 647 |
| 20 | 1.3 × 10⁻⁵ | 0.577 | 0.917 | 538 | 3 415 | 10 235 |

Negative control: the QP relaxation returned c_i = 0.5 for all i on all 40 instances (spread 0.0000); its rounding gives cut 0 (ratio 0.000).

![ratio vs n](results/ratio_vs_n.png)

Observations:

1. **Classical baselines are exact here.** GW rounding, greedy local search and SA all reach the optimum on all 40 instances. Any "QAOA beats greedy" claim at this scale would be an artefact of a weak baseline.
2. **Parameter transfer works.** The gap opt − tr is ≤ 0.004 at p = 1, ≤ 0.011 at p = 2, ≤ 0.019 at p = 3 across n = 8…20. Angles optimised on a 6-vertex graph are essentially optimal for 20-vertex graphs.
3. **Standard QAOA ratio is flat in n but P(optimal) decays exponentially.** At p = 3 the expectation ratio stays ≈ 0.90 from n = 10 to 20 while P* drops from 0.41 to 0.11 (≈ 0.87^n). Expectation ratio is the wrong metric for a sampler whose job is to find the optimum.
4. **WS-QAOA inherits, does not create.** r = 0.97 at p = 1 is what one gets from the product state of the GW solution with ε = 0.1 (each qubit is 90 % aligned with the GW cut). The circuit adds ≈ 0.02–0.03 on top by p = 3.
5. **QAOA is not random guessing, but best-of-shots cannot show it.** Optimised QAOA's P(optimal) exceeds the uniform P_U by 4–10× at n = 6 and by 540–10 000× at n = 20: P* decays as ≈ 0.87^n while P_U decays as (number of optimal bitstrings, 2–28 here counting both sides of every optimal cut) × 2^{−n}, so the enhancement grows ≈ 1.7^n. The mean uniform ratio is ≈ 0.57 (a random bipartition cuts |E|/2 edges), below even p = 1 transferred QAOA (0.77). But the cut distribution of a 3-regular graph is narrow (standard deviation ≈ √(|E|/4) ≈ 2.7 edges around |E|/2 at n = 20), so the expected best of 2 000 uniform draws is 1.000 up to n = 8, 0.985 at n = 12 and still 0.917 at n = 20: the "best-of-2000-shots = 1.000" row above is reproduced by uniform sampling until n ≈ 10 and separates QAOA from guessing only by 0.08 at n = 20. P(optimal) at equal shots is the metric that does.
6. **QP warm start is degenerate for unweighted MaxCut.** The QUBO is invariant under global bit flip, so the convex relaxation's minimum is the symmetric point c = ½·1, and RY(2 arcsin √½) = RY(π/2) reproduces |+⟩ exactly: WS-QAOA reduces to standard QAOA. This is why some published WS-QAOA numbers on MaxCut coincide with standard QAOA.

## 6. Discussion & limitations

- No quantum advantage is claimed or observed. At n ≤ 20 every classical heuristic in the harness is exact and runs in milliseconds; p = 3 QAOA needs 10^2–10^3 statevector evaluations per instance.
- What the data supports: (a) angle transfer is a reliable way to skip per-instance optimisation on 3-regular graphs; (b) reporting P(optimal) exposes the exponential decay that the expectation ratio hides; (c) warm-start results must be reported against the warm start's own quality; (d) an equal-shot uniform control separates the concentration the circuit does provide (10⁴× in P(optimal) at n = 20) from the best-of-shots metric, which uniform sampling matches until n ≈ 10.
- Limitations: unit weights only (the QP degeneracy is specific to symmetric objectives; weighted instances would break the symmetry); noiseless simulation; n ≤ 20 so no scaling extrapolation beyond the exact-diagonalisation regime; COBYLA may stop in local optima at p = 3 (transfer ≈ opt suggests it does not matter here).
- Next steps from this harness: weighted MaxCut and MaxCut on non-regular graphs to test transfer; shot-noise (SPSA) optimisation; n = 22–26 with `quimb`/MPS to check whether the P(optimal) slope persists.

## 7. Reproduce

```
cd experiments/01-qaoa-maxcut-scaling
uv sync
uv run pytest -q                 # encoding, WS state, sign convention
uv run python run.py --quick     # n = 6, 8, 10; 2 instances; p ≤ 2; ≈ 1 min
uv run python run.py             # full tables above, ≈ 12 min
```

Outputs: `results/results.json` (per-instance and per-n aggregates, angles, uniform-sampling control), `results/ratio_vs_n.png`.

## References

- Farhi, Goldstone, Gutmann. A Quantum Approximate Optimization Algorithm. arXiv:1411.4028.
- Egger, Mareček, Woerner. Warm-starting quantum optimization. Quantum 5, 479 (2021). arXiv:2009.10095.
- Brandão et al. For fixed control parameters the QAOA's objective function value concentrates. arXiv:1812.04170.
- Wurtz, Lykov. The fixed angle conjecture for QAOA on regular MaxCut graphs. arXiv:2107.00677.
- Lotshaw et al. Empirical performance bounds for QAOA. arXiv:2107.06553.
- Sack, Serbyn. Quantum annealing initialization of QAOA. arXiv:2101.05742.
- Montañez-Barrera et al. Linear-ramp QAOA. arXiv:2405.09169.
- Goemans, Williamson. Improved approximation algorithms for maximum cut. JACM 42(6), 1995.
- Warm-start MaxCut extensions. arXiv:2603.10191.
- Fraunhofer IAF, realistic benchmarks for quantum algorithms (Aug 2026). phys.org/news/2026-08-quantum-advantage-reassessed-realistic-benchmarks.html
