# Random-circuit sampling and linear XEB on a laptop: statevector vs tensor-network cost, entanglement growth, and what classical spoofers score for free

**Abstract.** Random-circuit sampling (RCS) scored by linear cross-entropy benchmarking (XEB) is one of the few quantum advantages the 2026 survey counts as proven; we rebuild it at laptop scale — Haar-SU(2) + CZ brickwork circuits on 1-D chains and 2-D grids, n = 8–24 qubits, 2–24 cycles, 3 circuit seeds, 2 000 samples per sampler — and measure the classical side exactly. In contraction cost, 1 000 single-amplitude tensor-network contractions (quimb + cotengra, what one XEB check needs) undercut one full statevector at n = 24 by 10^2.3–10^4 up to depth 16 on the chain and by 10^0.5–10^4 up to depth 12 on the 4×6 grid; in wall-clock on this laptop they never do (at d ≤ 12 one Aer statevector at n = 24 costs as much as 49–140 amplitudes, because Aer runs 28× more multiply-adds per second and each quimb amplitude carries ≈ 7 ms of Python), and tensor networks win only past the 16 GB memory wall (15–72 ms per amplitude at n = 32–48 on the chain). The MPS bond dimension for fidelity 0.99 grows from 2 to 64 between depth 2 and 16 on the 24-qubit chain but exceeds 64 at depth 8 on the grid (F(χ = 64) = 0.67, then 0.10 at depth 12) — the entanglement growth behind the contraction cost. Linear XEB is spoofable wherever the output is not anti-concentrated: at depth ≤ 8 (chain) / ≤ 4 (grid) the noiseless XEB is 7–66 instead of ≈ 1 and a patch sampler with top-1-of-10 post-selection scores above the noiseless device (230 vs 66), while at grid depth 12 the best cheap spoofer scores 0.09–0.14 and an MPS with χ = 64 0.23–0.36, which a depolarising device (p2 = 10 p1) beats only for p1 < 1.2·10⁻³ (exact Pauli-trajectory XEB at n = 20). The global-depolarising model F = Π(1 − p) used for such thresholds underestimates the exact noisy XEB (density matrix n ≤ 10, Pauli trajectories n ≤ 20) by 1.0–2× at p1 = 10⁻³ and, at p1 = 10⁻², by 1.7× at n = 6 growing to ≈ 10⁴× at n = 20, so model-based thresholds are lower bounds.

## 1. Background & gap

Random-circuit sampling (RCS) scored by linear cross-entropy benchmarking (XEB) is the task behind the first "beyond-classical" claims (Boixo et al., Nat. Phys. 14, 595 (2018), arXiv:1608.00263; Arute et al., Nature 574, 505 (2019), arXiv:1910.11333) and, with OTOC echoes and certified randomness, one of the only *proven* quantum advantages listed in the 2026 survey of this repository (`docs/01-quantum-applications-survey.md` §4). Its history is a race between hardware and classical simulation:

- **Tensor-network contraction.** Single amplitudes ⟨x|C|0ⁿ⟩ can be contracted without ever storing 2ⁿ numbers; the cost is set by the contraction width of the best path (Markov & Shi 2008; Villalonga et al., Quantum Sci. Technol. 5, 034003 (2020), arXiv:1905.00444; Gray & Kourtis, "Hyper-optimized tensor network contraction", Quantum 5, 410 (2021), arXiv:2002.01935). Pan, Chen & Zhang (PRL 129, 090502 (2022), arXiv:2111.03011) sampled the 53-qubit, 20-cycle Sycamore circuits with XEB 0.739 by big-batch contraction.
- **Bounded entanglement.** Zhou, Stoudenmire & Waintal (PRX 10, 041038 (2020), arXiv:2002.07730) showed that an MPS with modest bond dimension reaches the *same* fidelity as a noisy device, because noise caps the useful entanglement.
- **Spoofing XEB.** Linear XEB is not fidelity. Barak, Chou & Gao (ITCS 2021, arXiv:2005.02421) spoof it on shallow circuits from light-cone patches; Gao et al. ("Limitations of linear cross-entropy as a measure for quantum advantage", PRX Quantum 5, 010334 (2024), arXiv:2112.01657) delete the gates across a cut, simulate the pieces and post-select, and show that noisy XEB overestimates fidelity; Aharonov, Gao, Landau, Liu & Vazirani (STOC 2023, arXiv:2211.03999) sample noisy RCS in polynomial time at constant noise rate. Morvan et al. (Nature 634, 328 (2024), arXiv:2304.11119) map the noise-induced phase transition below which XEB tracks fidelity.

**Gap.** None of the repository's other experiments touches this family (RCS/XEB, OTOC echoes, certified randomness), and the published numbers are for supercomputers and 50–70-qubit devices. This experiment measures, on one laptop and with every classical side exact or bounded, (1) where 1 000 tensor-network amplitudes (what an XEB verification needs per circuit) become dearer than one full statevector, versus qubit count n, depth d and topology; (2) how much XEB a depolarising device retains and how much cheap classical spoofers obtain at zero quantum cost; (3) the MPS bond dimension needed for fidelity 0.99 versus depth, the entanglement growth behind (1).

## 2. Problem formulation

**Circuits** (`src/rcs_xeb/circuits.py`). A cycle is a layer of Haar-random single-qubit gates on every qubit followed by a layer of CZ gates; a depth-d circuit has d cycles plus a final single-qubit layer (a CZ layer right before measurement is diagonal and would not change the distribution), then all qubits are measured. Single-qubit gates are u3(θ, φ, λ) = Rz(φ)Ry(θ)Rz(λ) with φ, λ ~ U[0, 2π) and θ = arccos(1 − 2u): the ZYZ-Euler form of the Haar measure on SU(2) (chosen over the Sycamore {√X, √Y, √W} set to avoid gate-set-specific structure; with CZ this is the Boixo et al. 2018 construction with a continuous single-qubit ensemble). 1-D chain (open boundary): brickwork, even bonds then odd bonds. 2-D grid rows × cols (2×4, 3×4, 4×4, 4×5, 4×6; qubit q = c·rows + r): four staggered patterns cycled A, B, C, D (horizontal bonds with r + c even / odd, vertical bonds with r + c even / odd), each a perfect matching of its bonds (checked in the tests).

**Ideal distribution and linear XEB.** p(x) = |⟨x|C|0ⁿ⟩|². For samples x₁…x_S, F_XEB = 2ⁿ·(1/S)Σᵢ p(xᵢ) − 1, with standard error std(2ⁿ p(xᵢ))/√S. A sampler with distribution q has *expected* XEB 2ⁿ⟨p, q⟩ − 1, which we compute exactly for every sampler whose q is known. Perfect samples give 2ⁿΣp² − 1, which is 1 − 2/(2ⁿ + 1) for a Porter–Thomas (anti-concentrated) p and larger for shallow circuits; uniform samples give 0.

**Noise.** After every single-qubit gate a depolarising channel of strength p1, after every CZ one of strength p2 = 10·p1 (ρ → (1 − p)ρ + p·I/2ᵏ on the gate's k qubits; qcore `NoiseModel.depolarizing_model`), p1 ∈ {0, 10⁻³, 3·10⁻³, 10⁻², 3·10⁻²}, no readout error. The *global-depolarising model* replaces the circuit's output by F·p + (1 − F)·uniform, so F_XEB(noisy) ≈ F·F_XEB(ideal), with either F = Π_g (1 − p_g) ("replace", the prescription of the task) or F = Π_g (1 − p_g(1 − 4^−k)) ("pauli": only the non-identity Pauli part of each channel counts as an error; the digital error model of Arute et al.). n₁ = n(d + 1) single-qubit gates, n₂ = number of CZs.

**Spoofers** (`src/rcs_xeb/spoofers.py`, `mps.py`), all at zero quantum cost and 2 000 samples: (i) *product of single-qubit marginals*, with marginals from the exact state (an upper bound for mean-field spoofers; each marginal is also computable exactly from its backward light cone) and from the depth-truncated (k = 1) state; (ii) *depth truncation T_k*: the same circuit with the last k ∈ {1, 2, 4} CZ layers deleted (single-qubit gates kept); (iii) *patch*: split the register into two halves (1-D: left/right half of the chain; 2-D: left/right column blocks), delete every CZ crossing the cut, simulate each half exactly, sample the product (Barak–Chou–Gao; Gao et al.); (iv) *patch + top-1-of-10 post-selection*: draw 10 patch candidates per output sample and keep the one with the largest patch probability (Gao et al.-style; costs 10 patch samples, no full-circuit amplitude); (v) *MPS with bond dimension χ* (Zhou–Stoudenmire–Waintal), sampled from |ψ_χ|²/‖ψ_χ‖². The *crossing noise* p1* of a spoofer is the p1 at which the noisy device's expected XEB falls to the spoofer's.

**Cost crossover.** For each (topology, n, d): R = 1 000 × (cost of one single-amplitude contraction) / (cost of one full statevector), in two currencies: contraction cost (complex multiply-adds; for the statevector the time-ordered contraction Σ_g 2^(n + k_g)) and wall-clock on this laptop. R > 1 means one statevector is cheaper than the 1 000 amplitudes an XEB check needs; the break-even amplitude count is 1 000/R.

## 3. Method

- **Statevector (exact reference).** qcore `aer` backend (Qiskit Aer statevector, double precision, default fusion and threading), timed per call (circuit conversion + simulation + big-endian reordering); t_SV = minimum over the 3 circuit seeds (same structure, different angles: the least load-contaminated repeat).
- **Tensor network, single amplitude** (`src/rcs_xeb/tn.py`). qcore's `QuimbBackend.amplitude()` contracts one amplitude but rebuilds the network on every call and exposes neither the path cost nor a time-limited optimiser, so we use qcore's converter `qcore.providers.quimb_tn.to_quimb` and call quimb 1.15 `Circuit.amplitude_rehearse` / `Circuit.amplitude` directly with a `cotengra.ReusableHyperOptimizer` (cotengra 0.8.2, minimise FLOPs; kahypar and optuna are not installed and could not be downloaded, so the hyper-optimiser samples cotengra's `greedy` and `labels` path finders with its dependency-free `sbplx` optimiser, sub-searches in a 4-process pool). Each search is time-limited (0.5 s at n ≤ 12, 1.5 s at n = 16, 3 s at n = 20–24 and 8 s for 2-D d ≥ 12), and the best of 2 independent searches is kept at n = 24 and at d ≥ 12. Simplification sequence `ADCS` (quimb's default `ADCRS` without rank simplification R): with R, shallow circuits collapse to a scalar *inside* the simplifier and the path reports ≈ 0 FLOPs; without it the tree carries the whole contraction cost. Width W = log₂ of the largest intermediate tensor. Amplitudes are contracted (3 random bitstrings, cached path, t_amp = fastest of 3, including simplification) when cost ≤ 2·10⁹ and W ≤ 25; otherwise t_amp is extrapolated as (median per-amplitude overhead) + cost / (median contraction rate of the contracted points with cost ≥ 10⁷) and marked *. Every contracted amplitude is checked against the statevector. Only the first circuit seed is contracted (the path depends on the circuit structure, not on the angles).
- **MPS** (`src/rcs_xeb/mps.py`). quimb `CircuitMPS` (qcore has no MPS backend), sites in qubit order (2-D: column by column, horizontal gates are `rows` sites apart and applied with swaps), max bond χ ∈ {2, 4, 8, 16, 32, 64} at n = 24 (χ ∈ {16, 64} at n = 20, used only as spoofers), SVD cutoff 10⁻¹². Fidelity F = |⟨ψ|ψ_χ⟩|²/⟨ψ_χ|ψ_χ⟩ against the exact state; quimb's product-of-truncation estimate is recorded too. Exact-MPS bound: max over bonds of min(2^(#CZ straddling the bond), 2^min(b, n − b)).
- **Noisy XEB, exact.** n ≤ 10: qcore `density` backend (the only mixed-state backend; n = 6 and 8, 3 seeds, all depths 4/8/12 and p1 values; n = 10 at d = 8, p1 = 10⁻², seed 0 — one n = 10 density run took 14–17 s here and up to 35 s under heavier load). n = 8–20: Pauli-trajectory Monte Carlo (`noisy.py:pauli_trajectory_xeb`), the exact unravelling of the same channel — after a k-qubit gate, with probability p(1 − 4^−k) insert a uniformly random non-identity Pauli; the estimator averages 2ⁿ⟨p, |ψ_traj|²⟩ − 1 over T trajectories (T = 100 at n ≤ 16, 48 at n = 20; error-free trajectories contribute the ideal value without simulation); cross-checked against the density matrix at n = 8.
- **Noisy XEB, model.** At every (topology, n, d, seed) the global-depolarising prediction is computed exactly and also sampled (2 000 samples from F·p + (1 − F)·uniform, F from the "pauli" form).
- **Controls.** 2 000 uniform samples (XEB ≈ 0) and 2 000 ideal samples (XEB ≈ 2ⁿΣp² − 1) at every point; half-cut entanglement entropy S_half of the exact state at n ≤ 20 vs the Page value n/2 − 1/(2 ln 2) bits.

## 4. Experimental setup

| item | value |
|---|---|
| circuits | 1-D chain n ∈ {8, 12, 16, 20, 24}; 2-D grid 2×4, 3×4, 4×4, 4×5, 4×6 (same n); depth d ∈ {2, 4, 8, 12, 16, 24} CZ cycles; circuit seeds 0, 1, 2 (180 circuits) |
| samples | 2 000 per sampler per circuit (ideal, uniform, noisy model, each spoofer) |
| noise | p1 ∈ {0, 10⁻³, 3·10⁻³, 10⁻², 3·10⁻²}, p2 = 10 p1, no readout error |
| exact noisy XEB | density matrix: n = 6 and 8 (2×3 / 2×4 grids), d ∈ {4, 8, 12}, all p1, 3 seeds; n = 10 at d = 8, p1 = 10⁻², seed 0 (14–17 s per run). Pauli trajectories (seed 0): n = 8, 12, 16 at d ∈ {4, 8, 12}, T = 100; n = 20 at d ∈ {4, 12}, T = 48 |
| tensor network | quimb 1.15.0, cotengra 0.8.2 (greedy + labels, sbplx; no kahypar/optuna), simplification ADCS, 0.5–8 s per path search, best of 2 searches at n = 24 and at d ≥ 12; 324 s of path search in total; amplitudes contracted when cost ≤ 2·10⁹ and W ≤ 25 |
| beyond statevector | TN only: 1-D n ∈ {32, 48}, 2-D 4×8 and 4×10, d ∈ {4, 8, 12}, one search each |
| MPS | quimb `CircuitMPS`, χ ∈ {2, 4, 8, 16, 32, 64} at n = 24; χ ∈ {16, 64} at n = 20 (spoofer only) |
| statevector backend | qcore `aer` (Qiskit 2.5.2, Qiskit Aer 0.17.2, double precision) |
| hardware | Apple M1 Pro (10 cores), 16 GB, macOS 27, Python 3.13.5; shared with three other agents' jobs: 1/5/15-min load averages 10.8/37.3/40.5 at start, 20.2/36.7/38.2 at end |
| wall-clock | full run 955 s (15.9 min); `--quick` 11–14 s; `pytest` 13–17 s |

## 5. Results

All numbers below are copied from `results/results.json` (means over the 3 circuit seeds ± standard error over seeds unless stated; "exact" = expectation 2ⁿ⟨p, q⟩ − 1 of the sampler's full distribution).

### 5.1 Statevector cost (the exact reference)

t_SV in seconds (Aer, minimum over the 3 seeds):

| topology | d | n = 8 | n = 12 | n = 16 | n = 20 | n = 24 |
|---|---|---|---|---|---|---|
| 1-D | 2 | 0.001 | 0.001 | 0.005 | 0.032 | 0.695 |
| 1-D | 8 | 0.001 | 0.003 | 0.011 | 0.102 | 1.764 |
| 1-D | 24 | 0.003 | 0.008 | 0.045 | 0.345 | 5.918 |
| 2-D | 2 | 0.001 | 0.001 | 0.004 | 0.036 | 0.600 |
| 2-D | 8 | 0.001 | 0.003 | 0.048 | 0.096 | 1.630 |
| 2-D | 24 | 0.003 | 0.007 | 0.047 | 0.271 | 3.853 |

(all six depths are in `metrics.per_point.*.t_sv_min`). The median throughput at n ≥ 16 is 6.3·10⁹ complex multiply-adds per second in the Σ_g 2^(n+k_g) accounting (Aer fuses gates, so it does less work than that count). **Exact-size limit:** a double-precision statevector needs 16·2ⁿ bytes, so n = 29 (8.6 GB) is the largest that fits in 16 GB; n = 30 needs 17.2 GB. Every circuit in this study is therefore exactly simulable in ≤ 7 s.

### 5.2 Tensor-network single amplitude and the crossover

Best path found: contraction width W / log₁₀ cost of one amplitude (log₁₀ of the statevector's cost):

| 1-D | n = 8 | n = 12 | n = 16 | n = 20 | n = 24 |
|---|---|---|---|---|---|
| d = 2 | 1 / 2.1 (4.3) | 2 / 2.5 (5.7) | 1 / 2.4 (7.0) | 1 / 2.5 (8.3) | 1 / 2.6 (9.6) |
| d = 4 | 2 / 2.6 (4.5) | 2 / 2.8 (5.9) | 2 / 3.0 (7.3) | 2 / 3.1 (8.6) | 2 / 3.2 (9.9) |
| d = 8 | 4 / 3.2 (4.8) | 4 / 3.4 (6.2) | 4 / 3.5 (7.5) | 4 / 3.6 (8.8) | 4 / 3.7 (10.1) |
| d = 12 | 6 / 3.7 (5.0) | 7 / 3.9 (6.4) | 7 / 4.1 (7.7) | 8 / 4.2 (9.0) | 6 / 4.2 (10.3) |
| d = 16 | 8 / 4.1 (5.1) | 14 / 6.2 (6.5) | 10 / 4.9 (7.8) | 9 / 4.9 (9.1) | 10 / 5.1 (10.4) |
| d = 24 | 9 / 4.7 (5.3) | 13 / 5.6 (6.7) | 15 / 6.5 (8.0) | 16 / 6.8 (9.3) | 26 / 9.7 (10.6) |

| 2-D | n = 8 | n = 12 | n = 16 | n = 20 | n = 24 |
|---|---|---|---|---|---|
| d = 2 | 1 / 2.1 (4.3) | 1 / 2.2 (5.6) | 2 / 2.6 (7.0) | 1 / 2.5 (8.3) | 1 / 2.6 (9.6) |
| d = 4 | 2 / 2.6 (4.5) | 3 / 2.8 (5.9) | 4 / 3.0 (7.2) | 4 / 3.2 (8.5) | 4 / 3.3 (9.8) |
| d = 8 | 5 / 3.1 (4.8) | 8 / 3.7 (6.2) | 10 / 4.4 (7.5) | 10 / 4.7 (8.8) | 10 / 4.6 (10.1) |
| d = 12 | 8 / 3.7 (4.9) | 12 / 5.1 (6.3) | 15 / 6.2 (7.7) | 15 / 6.1 (9.0) | 16 / 6.8 (10.3) |
| d = 16 | 16 / 6.0 (5.0) | 21 / 8.3 (6.4) | 25 / 9.6 (7.8) | 21 / 8.4 (9.1) | 21 / 8.4 (10.4) |
| d = 24 | 14 / 6.2 (5.2) | 14 / 5.9 (6.6) | 31 / 11.1 (8.0) | 22 / 8.4 (9.3) | 26 / 10.6 (10.5) |

Every contracted amplitude matched the statevector (max relative error 1.2·10⁻¹¹).

**Crossover.** log₁₀ R with R = 1 000 × (one amplitude) / (one statevector), contraction cost / wall-clock (* = amplitude time extrapolated from the cost at the measured 2.2·10⁸ multiply-adds/s + 7.0 ms overhead):

| 1-D | n = 8 | n = 12 | n = 16 | n = 20 | n = 24 |
|---|---|---|---|---|---|
| d = 2 | +0.8 / +3.6 | −0.1 / +3.5 | −1.6 / +2.9 | −2.8 / +2.1 | −4.0 / +0.9 |
| d = 4 | +1.1 / +3.6 | −0.1 / +3.4 | −1.3 / +2.8 | −2.5 / +2.3 | −3.7 / +1.0 |
| d = 8 | +1.4 / +3.7 | +0.2 / +3.5 | −1.0 / +3.1 | −2.2 / +2.2 | −3.4 / +1.0 |
| d = 12 | +1.7 / +3.7 | +0.5 / +3.5 | −0.6 / +3.0 | −1.8 / +2.3 | −3.1 / +1.0 |
| d = 16 | +2.0 / +3.7 | +2.7 / +3.8 | +0.1 / +2.9 | −1.2 / +2.3 | −2.3 / +1.1 |
| d = 24 | +2.5 / +3.8 | +1.9 / +3.6 | +1.5 / +2.9 | +0.5 / +2.4 | +2.1 / +3.6* |

| 2-D | n = 8 | n = 12 | n = 16 | n = 20 | n = 24 |
|---|---|---|---|---|---|
| d = 2 | +0.8 / +3.4 | −0.4 / +3.3 | −1.4 / +2.9 | −2.8 / +2.1 | −4.0 / +0.9 |
| d = 4 | +1.1 / +3.5 | −0.0 / +3.4 | −1.2 / +3.2 | −2.4 / +2.1 | −3.6 / +1.0 |
| d = 8 | +1.4 / +3.7 | +0.6 / +3.5 | −0.1 / +2.4 | −1.1 / +2.2 | −2.4 / +1.1 |
| d = 12 | +1.8 / +3.6 | +1.8 / +3.5 | +1.5 / +2.8 | +0.1 / +2.2 | −0.5 / +1.3 |
| d = 16 | +4.0 / +3.9 | +4.9 / +5.2 | +4.8 / +5.4* | +2.3 / +3.9 | +1.0 / +1.9 |
| d = 24 | +4.0 / +3.9 | +2.2 / +3.6 | +6.2 / +7.1* | +2.2 / +3.4 | +3.1 / +4.7* |

At n = 24 (t_SV and the fastest of 3 amplitudes, in s; break-even = number of amplitudes that cost as much as one statevector):

| topology | d | t_SV | t_amp | W | break-even (cost) | break-even (wall) |
|---|---|---|---|---|---|---|
| 1-D | 2 | 0.69 | 0.005 | 1 | 9.9·10⁶ | 140 |
| 1-D | 8 | 1.76 | 0.019 | 4 | 2.6·10⁶ | 95 |
| 1-D | 16 | 3.66 | 0.043 | 10 | 2.2·10⁵ | 86 |
| 1-D | 24 | 5.92 | 22* | 26 | 7.8 | 0.26 |
| 2-D | 2 | 0.60 | 0.0052 | 1 | 1.0·10⁷ | 110 |
| 2-D | 8 | 1.63 | 0.020 | 10 | 2.8·10⁵ | 83 |
| 2-D | 12 | 2.33 | 0.047 | 16 | 3 100 | 49 |
| 2-D | 16 | 2.80 | 0.20 | 21 | 94 | 14 |
| 2-D | 24 | 3.85 | 180* | 26 | 0.88 | 0.021 |

![crossover](results/crossover_heatmap.png)

Observations:

1. **In contraction cost the crossover is a depth line.** Shallow circuits contract at width W ≈ d/2 on the chain and W ≈ d to 1.3 d on the 4-row grids, independent of n, so the ratio falls by ≈ 1.2 decades per 4 qubits. 1 000 amplitudes are cheaper than one statevector for n ≥ 16 up to d = 12 (chain) and d = 8 (grid); at n = 24 up to d = 16 (chain) and d = 12 (grid). The first depth where the statevector is cheaper is d = 12 at n = 16–20 and d = 16 at n = 24 on the grid, d = 16–24 on the chain (`metrics.crossover.min_depth_where_sv_cheaper`).
2. **In wall-clock on this laptop the statevector always wins at n ≤ 24.** Even the cheapest amplitude (W = 1) costs 2–5 ms, almost all of it quimb's per-call simplification in Python, and cotengra/numpy contracts at 2.2·10⁸ multiply-adds/s against Aer's 6.3·10⁹. One 24-qubit statevector costs as much as 49–140 amplitudes at d ≤ 12, so a 1 000-amplitude XEB check is 7–20× cheaper by statevector. This is an implementation constant (GPU contraction, batched amplitudes, or a compiled simplifier would move it), but it is the number an honest laptop benchmark has to report.
3. **Path search is the noisy part.** Without kahypar/optuna and with 0.5–8 s per search, two independent searches at the same point differ by up to 10^6 in cost (2-D n = 16 d = 12: 10^6.2 vs 10^12.2; 2-D n = 24 d = 24: 10^10.6 vs 10^16.2; all pairs in `metrics.crossover.table.*.searches`), and several deep cells report W > n (1-D n = 24 d = 24: W = 26; 2-D n = 16 d = 24: W = 31), i.e. worse than contracting in time order, which has width n. Cells with d ≥ 16 are therefore upper bounds on the true tensor-network cost; the shallow-depth side of the crossover (W ≤ 16) is stable across searches.

### 5.3 Beyond the statevector memory wall

| topology | n | d | W | log₁₀ cost | t_amp (s) | statevector memory (GB) | statevector time, extrapolated (s) |
|---|---|---|---|---|---|---|---|
| 1-D | 32 | 4 / 8 / 12 | 2 / 4 / 7 | 3.3 / 3.8 / 4.4 | 0.015 / 0.028 / 0.046 | 69 | 390 / 730 / 1 100 |
| 1-D | 48 | 4 / 8 / 12 | 2 / 4 / 8 | 3.5 / 4.0 / 4.7 | 0.023 / 0.042 / 0.072 | 4.5·10⁶ | 3.8·10⁷ / 7.2·10⁷ / 1.1·10⁸ |
| 2-D 4×8 | 32 | 4 / 8 / 12 | 5 / 23 / 15 | 3.5 / 8.6 / 6.9 | 0.013 / 1.9 / 0.069 | 69 | 360 / 680 / 990 |
| 2-D 4×10 | 40 | 4 / 8 / 12 | 10 / 30 / 21 | 5.1 / 11.2 / 8.1 | 0.019 / 750* / 0.28 | 1.8·10⁴ | 1.2·10⁵ / 2.2·10⁵ / 3.2·10⁵ |

(Statevector times extrapolated from the measured rate. One path search per point; the two d = 8 grid points are search failures — the d = 12 grid circuits contract at lower width, 15 and 21, with the same budget.) Past n ≈ 29 the tensor network is the only exact method on this machine, and shallow circuits stay cheap: a 48-qubit chain amplitude at d = 12 costs 72 ms.

### 5.4 Entanglement growth and MPS bond dimension (n = 24)

| topology | d | F(χ=8) | F(χ=16) | F(χ=32) | F(χ=64) | F_est(64) | χ for F ≥ 0.99 | exact-MPS bound | XEB of χ = 64 samples | noiseless XEB |
|---|---|---|---|---|---|---|---|---|---|---|
| 1-D | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2 | 2 | 66.3 ± 5 | 66.3 |
| 1-D | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 4 | 4 | 23.5 ± 2 | 23.5 |
| 1-D | 8 | 0.928 | 1.000 | 1.000 | 1.000 | 1.000 | 16 | 16 | 6.9 ± 0.5 | 6.9 |
| 1-D | 12 | 0.445 | 0.874 | 0.994 | 1.000 | 1.000 | 32 | 64 | 3.15 ± 0.2 | 3.15 |
| 1-D | 16 | 0.117 | 0.480 | 0.863 | 0.991 | 0.991 | 64 | 256 | 2.13 ± 0.05 | 2.13 |
| 1-D | 24 | 0.010 | 0.085 | 0.319 | 0.662 | 0.665 | > 64 | 4 096 | 1.00 ± 0.08 | 1.32 |
| 2-D | 2 | 0.782 | 1.000 | 1.000 | 1.000 | 1.000 | 16 | 16 | 41.9 ± 10 | 41.9 |
| 2-D | 4 | 0.558 | 0.883 | 1.000 | 1.000 | 1.000 | 32 | 32 | 8.74 ± 2 | 8.74 |
| 2-D | 8 | 0.021 | 0.117 | 0.367 | 0.674 | 0.676 | > 64 | 1 024 | 1.57 ± 0.3 | 1.83 |
| 2-D | 12 | 0.000 | 0.004 | 0.024 | 0.102 | 0.106 | > 64 | 4 096 | 0.232 ± 0.01 | 1.10 |
| 2-D | 16 | 0.000 | 0.000 | 0.002 | 0.011 | 0.011 | > 64 | 4 096 | 0.042 ± 0.02 | 1.02 |
| 2-D | 24 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | > 64 | 4 096 | 7.0·10⁻⁴ ± 3·10⁻⁴ | 1.00 |

χ for F ≥ 0.99 is the same for all three seeds except 1-D d = 16 (one seed needs > 64). The half-cut entanglement entropy of the exact 20-qubit state (bits; Page value 9.28) grows to 0.70 / 1.31 / 2.57 / 3.02 / 4.31 / 6.15 on the chain and 2.88 / 3.48 / 6.21 / 8.22 / 9.01 / 9.27 on the grid for d = 2 / 4 / 8 / 12 / 16 / 24: the grid saturates the Page value by d ≈ 16, the chain is at two thirds of it at d = 24.

![MPS](results/mps_chi_vs_depth.png)

Observations: on the chain χ for F ≥ 0.99 doubles every ≈ 2–4 cycles and stays below the exact bound (the state is compressible: 32 suffices where 64 is exact at d = 12), in line with Zhou–Stoudenmire–Waintal; on the grid the bound is 1 024 already at d = 8 and χ = 64 reaches only F = 0.67, 0.10 at d = 12 and 0.011 at d = 16. quimb's product-of-truncation estimate tracks the true fidelity to ≤ 0.011 everywhere (≤ 0.004 at χ = 64). This is the same growth that makes the contraction width in §5.2 jump between d = 12 and 16 on the grid. The XEB of MPS samples overestimates their fidelity: at grid d = 12, F = 0.10 but XEB = 0.23 of a noiseless 1.10 (ratio 0.21, twice F).

### 5.5 Anti-concentration: the noiseless XEB is not 1 at shallow depth

Expected XEB of perfect samples, 2ⁿΣp² − 1 (Porter–Thomas value 1 − 2/(2ⁿ + 1) ≈ 1):

| topology | d | n = 8 | n = 12 | n = 16 | n = 20 | n = 24 |
|---|---|---|---|---|---|---|
| 1-D | 2 | 4.11 ± 1 | 4.96 ± 0.3 | 18.5 ± 6 | 25.9 ± 10 | 66.3 ± 5 |
| 1-D | 4 | 3.73 ± 0.9 | 3.78 ± 0.7 | 10.7 ± 3 | 12.9 ± 2 | 23.5 ± 2 |
| 1-D | 8 | 1.66 ± 0.08 | 2.41 ± 0.4 | 3.26 ± 0.4 | 7.15 ± 3 | 6.90 ± 0.5 |
| 1-D | 12 | 1.17 ± 0.1 | 1.85 ± 0.1 | 2.47 ± 0.2 | 3.04 ± 0.1 | 3.15 ± 0.2 |
| 1-D | 16 | 0.92 ± 0.08 | 1.31 ± 0.1 | 1.38 ± 0.02 | 1.66 ± 0.1 | 2.13 ± 0.05 |
| 1-D | 24 | 0.97 ± 0.02 | 1.07 ± 0.009 | 1.17 ± 0.04 | 1.21 ± 0.03 | 1.32 ± 0.02 |
| 2-D | 2 | 2.51 ± 0.3 | 6.48 ± 1 | 11.0 ± 2 | 45.3 ± 20 | 41.9 ± 10 |
| 2-D | 4 | 2.12 ± 0.6 | 5.37 ± 0.7 | 7.09 ± 3 | 10.5 ± 6 | 8.74 ± 2 |
| 2-D | 8 | 1.46 ± 0.3 | 1.87 ± 0.3 | 1.59 ± 0.06 | 1.97 ± 0.3 | 1.83 ± 0.2 |
| 2-D | 12 | 1.06 ± 0.03 | 1.13 ± 0.03 | 1.11 ± 0.02 | 1.10 ± 0.02 | 1.10 ± 0.01 |
| 2-D | 16 | 1.04 ± 0.03 | 1.02 ± 0.02 | 1.01 ± 0.003 | 1.02 ± 0.006 | 1.02 ± 0.008 |
| 2-D | 24 | 0.92 ± 0.04 | 0.99 ± 0.02 | 1.01 ± 0.007 | 1.00 ± 0.0004 | 1.00 ± 0.0004 |

Controls at all 180 circuits: 2 000 ideal samples reproduce the exact value (max |z| = 3.2, 5.6 % of circuits beyond 2 SE) and 2 000 uniform samples score 0 (max |z| = 2.6, 5.6 % beyond 2 SE), as expected from Gaussian sampling error. The grid reaches Porter–Thomas by d ≈ 12–16; the chain has not reached it at d = 24 for n ≥ 16. Wherever XEB ≫ 1 the output distribution is spiky, and any sampler that finds the heavy strings scores highly without being close to the circuit's state (§5.7).

### 5.6 Noisy XEB: exact vs the global-depolarising model

Exact noisy XEB divided by the "pauli" global-depolarising prediction F·XEB_ideal, mean [min–max] over topologies and depths (points with exact XEB > 0.05):

| n | method | p1 = 10⁻³ | p1 = 3·10⁻³ | p1 = 10⁻² | p1 = 3·10⁻² |
|---|---|---|---|---|---|
| 6 | density (3 seeds) | 1.0 [1.0–1.1] | 1.1 [1.1–1.2] | 1.7 [1.5–2.0] | 4.6 [4.1–5.0] |
| 8 | density (3 seeds) | 1.1 [1.1–1.1] | 1.3 [1.2–1.5] | 3.3 [1.9–7.7] | 15 [11–19] |
| 8 | trajectories | 1.1 [1.0–1.2] | 1.3 [1.2–1.5] | 4.2 [1.7–11] | 630 [6.9–1 900] |
| 10 | density (d = 8) | – | – | 5.9 [4.5–7.4] | – |
| 12 | trajectories | 1.2 [1.1–1.3] | 1.8 [1.5–2.6] | 26 [3.6–96] | 220 [130–300] |
| 16 | trajectories | 1.2 [1.1–1.4] | 2.3 [1.7–4.1] | 220 [6.3–990] | 2 900 [1 600–4 100] |
| 20 | trajectories | 1.4 [1.2–2.0] | 3.7 [2.1–7.8] | 8 600 [14–26 000] | 40 000 [13 000–67 000] |

The "replace" form Π(1 − p_g) is lower still (e.g. n = 6–8 density, mean relative error −41 % at d = 4 vs −36 % for "pauli"). The density backend with p1 = 0 reproduces the ideal distribution to 10⁻¹⁶, and the trajectory estimator agrees with the density matrix at n = 8 on all 24 points (|z| ≤ 1.9).

![validation](results/density_validation.png)

The model is adequate only while the expected number of Pauli errors per circuit is ≲ 1 (p1 = 10⁻³: within 40 % up to n = 16). Beyond that the exact XEB decays much more slowly than F: a local error in a circuit that has not scrambled it (shallow depth, or the last layers of a deep one) only erases its own light cone, so the ideal distribution's heavy outputs survive — the regime that Gao et al. and Morvan et al. describe, where XEB overestimates fidelity. The gap grows with n at fixed p1 because the number of gates does. Consequence: every model-based noise threshold at n = 24 below is a lower bound on the true one.

### 5.7 Classical spoofers at n = 24

Expected XEB (exact; "patch + PS10" = top-1-of-10 post-selection, sampled) at zero quantum cost:

| topology | d | noiseless device | product of exact marginals | patch | patch + PS10 | MPS χ = 16 | MPS χ = 64 |
|---|---|---|---|---|---|---|---|
| 1-D | 2 | 66.3 ± 5 | 7.6 ± 2 | 48 ± 7 | 230 ± 40 | 66 ± 5 (exact) | 66 ± 5 (exact) |
| 1-D | 4 | 23.5 ± 2 | 2.6 ± 0.5 | 14 ± 1 | 64 ± 8 | 23 ± 2 (exact) | 23 ± 2 (exact) |
| 1-D | 8 | 6.9 ± 0.5 | 0.41 ± 0.09 | 3.3 ± 0.4 | 11 ± 1 | 6.9 ± 0.5 (exact) | 6.9 ± 0.5 (exact) |
| 1-D | 12 | 3.15 ± 0.2 | 0.16 ± 0.04 | 1.1 ± 0.09 | 3.2 ± 0.4 | 3.1 ± 0.2 | 3.2 ± 0.2 (exact) |
| 1-D | 16 | 2.13 ± 0.05 | 0.052 ± 0.001 | 0.59 ± 0.05 | 1.7 ± 0.2 | 1.6 ± 0.04 | 2.1 ± 0.05 |
| 1-D | 24 | 1.32 ± 0.02 | 0.019 ± 0.002 | 0.13 ± 0.02 | 0.36 ± 0.05 | 0.40 ± 0.04 | 1.00 ± 0.08 |
| 2-D | 2 | 41.9 ± 10 | 9.9 ± 3 | 18 ± 9 | 59 ± 40 | 42 ± 10 (exact) | 42 ± 10 (exact) |
| 2-D | 4 | 8.74 ± 2 | 1.0 ± 0.4 | 3.2 ± 0.8 | 10 ± 3 | 9.1 ± 2 | 8.7 ± 2 (exact) |
| 2-D | 8 | 1.83 ± 0.2 | 0.11 ± 0.04 | 0.44 ± 0.06 | 1.3 ± 0.2 | 1.0 ± 0.2 | 1.6 ± 0.3 |
| 2-D | 12 | 1.10 ± 0.01 | 0.013 ± 0.005 | 0.034 ± 0.002 | 0.089 ± 0.01 | 0.14 ± 0.02 | 0.23 ± 0.01 |
| 2-D | 16 | 1.02 ± 0.008 | 0.0031 ± 0.002 | 0.0094 ± 0.006 | 0.016 ± 0.01 | 0.033 ± 0.02 | 0.042 ± 0.02 |
| 2-D | 24 | 1.00 ± 0.0004 | 3·10⁻⁵ ± 2·10⁻⁵ | −1·10⁻⁴ ± 2·10⁻⁴ | −0.01 ± 0.01 | 6·10⁻⁴ ± 3·10⁻⁴ | 7·10⁻⁴ ± 3·10⁻⁴ |

Noise p1 (p2 = 10 p1) at which the **model** device's expected XEB falls to each spoofer's (lower bounds, §5.6; "0" = the spoofer beats or equals the noiseless device) and at which it falls below 2 SE of 2 000 samples (0.045):

| topology | d | product | patch | patch + PS10 | MPS χ = 16 | MPS χ = 64 | < 2 SE |
|---|---|---|---|---|---|---|---|
| 1-D | 2 | 7.8·10⁻³ | 1.2·10⁻³ | 0 | 0 | 0 | 2.4·10⁻² |
| 1-D | 8 | 2.7·10⁻³ | 7.2·10⁻⁴ | 0 | 0 | 0 | 4.8·10⁻³ |
| 1-D | 12 | 2.0·10⁻³ | 7.1·10⁻⁴ | 7·10⁻⁷ | 1.9·10⁻⁵ | 0 | 2.8·10⁻³ |
| 1-D | 24 | 1.4·10⁻³ | 7.5·10⁻⁴ | 4.3·10⁻⁴ | 3.9·10⁻⁴ | 8.9·10⁻⁵ | 1.1·10⁻³ |
| 2-D | 4 | 4.7·10⁻³ | 2.3·10⁻³ | 0 | 0 | 0 | 1.1·10⁻² |
| 2-D | 8 | 3.2·10⁻³ | 1.6·10⁻³ | 3.9·10⁻⁴ | 6.8·10⁻⁴ | 1.8·10⁻⁴ | 4.2·10⁻³ |
| 2-D | 12 | 3.4·10⁻³ | 2.6·10⁻³ | 1.9·10⁻³ | 1.6·10⁻³ | 1.2·10⁻³ | 2.4·10⁻³ |
| 2-D | 16 | 3.3·10⁻³ | 2.7·10⁻³ | 2.4·10⁻³ | 2.0·10⁻³ | 1.8·10⁻³ | 1.8·10⁻³ |

![model](results/xeb_vs_noise_model_nmax.png)

### 5.8 Spoofers against the exact noisy device (n = 20, seed 0)

Exact expected XEB of the noisy circuit (Pauli trajectories, T = 48) at p1 = 0 / 10⁻³ / 3·10⁻³ / 10⁻² / 3·10⁻², and for each spoofer its XEB → the p1 where the exact curve drops below it (log-log interpolation), with the model's value in brackets:

| | 1-D, d = 4 | 1-D, d = 12 | 2-D, d = 4 | 2-D, d = 12 |
|---|---|---|---|---|
| exact device XEB | 10.9 / 8.39 / 6.72 / 2.71 / 0.267 | 3.15 / 1.75 / 0.531 / 0.152 / 0.0013 | 23.2 / 20.3 / 15.9 / 7.07 / 1.15 | 1.14 / 0.469 / 0.118 / 0.0155 / 0.0022 |
| product of exact marginals | 1.62 → 1.3·10⁻² (4.4·10⁻³) | 0.299 → 5.2·10⁻³ (1.8·10⁻³) | 2.33 → 2.0·10⁻² (6.1·10⁻³) | 0.052 → 4.9·10⁻³ (2.9·10⁻³) |
| product of T₁ marginals | 0.418 → 2.4·10⁻² (7.3·10⁻³) | 0.099 → 1.1·10⁻² (2.7·10⁻³) | 2.11 → 2.1·10⁻² (6.4·10⁻³) | 0.051 → 4.9·10⁻³ (2.9·10⁻³) |
| last CZ layer deleted (T₁) | 0.413 → 2.4·10⁻² (7.4·10⁻³) | 0.014 → 1.7·10⁻² (4.2·10⁻³) | 5.53 → 1.2·10⁻² (3.9·10⁻³) | 0.056 → 4.7·10⁻³ (2.8·10⁻³) |
| patch | 9.25 → 4.2·10⁻⁴ (3.8·10⁻⁴) | 0.976 → 1.7·10⁻³ (9.2·10⁻⁴) | 8.67 → 7.4·10⁻³ (2.7·10⁻³) | 0.017 → 9.6·10⁻³ (3.9·10⁻³) |
| patch + PS10 | 45.6 → 0 | 3.05 → 1.1·10⁻⁴ (2.7·10⁻⁵) | 28.5 → 0 | 0.136 → 2.7·10⁻³ (2.0·10⁻³) |
| MPS χ = 16 | exact → 0 | 3.09 → 1.1·10⁻⁴ (1.5·10⁻⁵) | exact → 0 | 0.228 → 1.8·10⁻³ (1.5·10⁻³) |
| MPS χ = 64 | exact → 0 | exact → 0 | exact → 0 | 0.362 → 1.2·10⁻³ (1.1·10⁻³) |
| XEB < 2 SE (0.045) | > 3·10⁻² (1.2·10⁻²) | 1.3·10⁻² (3.3·10⁻³) | > 3·10⁻² (1.6·10⁻²) | 5.3·10⁻³ (3.0·10⁻³) |

![exact](results/xeb_vs_noise.png)

Observations:

1. **Shallow circuits are spoofed outright.** Wherever the noiseless XEB is ≫ 1 (chain d ≤ 8, grid d ≤ 4), patch sampling with top-1-of-10 post-selection scores 1.2–3.5× the noiseless device at n = 24 (230 vs 66, 64 vs 23, 11 vs 6.9 on the chain; 59 vs 42, 10 vs 8.7 on the grid; at n = 20 the same except the d = 2 grid, 30 vs 45), and an MPS with χ ≤ 32 is an exact simulation. No noise level makes a device competitive there.
2. **Deep grid circuits are where XEB means something.** At grid d = 12 the cheap spoofers (product, truncation, patch, post-selected patch) score 0.017–0.14 on the n = 20 circuit above and 0.013–0.089 at n = 24 (seed means) against a noiseless 1.10–1.14, and the device beats all of them up to p1 ≈ 2.7·10⁻³ (exact, n = 20). An MPS with χ = 64 (0.36 at n = 20, 0.23 at n = 24; 1.5 s) is the strongest classical sampler and is beaten only for p1 < 1.2·10⁻³ (p2 < 1.2 %). Above p1 ≈ 5·10⁻³ the device's XEB is below 2 SE of 2 000 samples and no longer measurable.
3. **Exact thresholds are 1.1–4× the model's** (e.g. patch at grid d = 4: 7.4·10⁻³ vs 2.7·10⁻³; MPS χ = 64 at grid d = 12: 1.2·10⁻³ vs 1.1·10⁻³ — closest where the circuit is deepest and the XEB smallest; 7× for the near-exact χ = 16 MPS on the chain at d = 12, whose crossing lies below the first grid point and is interpolated).

### 5.9 Checklist (`docs/04` §5) before the discussion

1. *Strongest classical method.* The task is sampling, and the strongest classical sampler, exact simulation, is available at every size (§5.1, ≤ 6 s); the spoofers include the post-selected patch sampler and an MPS, not only the product sampler. No optimisation objective, so no local-search baseline applies.
2. *Proxy vs real objective.* Linear XEB is itself a proxy for fidelity; audited directly: samplers that do not simulate the circuit score up to 3.5× the noiseless device at shallow depth (§5.7), MPS samples score 2× their fidelity at grid d = 12 (§5.4), and the global-depolarising model is off by up to 10⁴ (§5.6).
3. *Feasibility.* Not applicable (every bitstring is a legal sample).
4. *Inherited inputs.* The product-of-marginals and patch spoofers use exact marginals / exact half-states — stated as upper bounds for mean-field / patch spoofers; the noisy "device" is a simulation with a known noise model, not hardware.
5. *Lossy pre-processing.* None imposed by a qubit budget; the one modelling choice that changes a number (TN simplification ADCS vs ADCRS) is stated in §3.
6. *Simulability.* Everything here is classically simulable by construction (n ≤ 24 exactly; n ≤ 48 amplitudes by TN). The claims are about classical cost curves and about XEB, not about a quantum advantage.
7. *Seeds, CIs, structure-removing control.* 3 circuit seeds with standard errors over seeds, standard errors over 2 000 samples; the uniform sampler (no structure) scores 0 (max |z| 2.6) and ideal samples match the exact value (max |z| 3.2) on all 180 circuits. The exact-noise curves (§5.8) and trajectories are single-seed.
8. *Equal budget.* Every sampler outputs 2 000 samples; the post-selected patch sampler draws 10× more *patch* samples (stated), no full-circuit amplitude.
9. *Structural claims.* The only structural claim (entanglement growth) is checked against the exact-MPS bound and the Page value.
10. *Classical exact-size limit.* Statevector: n = 29 on 16 GB (6 s at n = 24, extrapolated 390–1 100 s at n = 32 if it fit); tensor network: no memory wall for shallow circuits (72 ms per amplitude at n = 48, d = 12), path search 0.5–8 s per structure.

### 5.10 Hardware: linear XEB on `ibm_fez`, 2026-10-05 (job `db1a71jid5ic73eqs8og`)

The n = 20 chain circuits of §5.8 (Haar-SU(2) + CZ brickwork, seeds 0 and 1) on a real Heron: 12 circuits × 4 000 shots in one
Sampler job (15 QPU seconds), SWAP-free embedding on physical qubits 105–147 (19 CZ per two cycles),
raw counts (`scripts/hardware_run_ibm.py`; record `results/hardware/exp36-rcs-xeb_ibm_fez_db1a71jid5ic73eqs8og.json`). Calibration on
the 20 qubits: median CZ error 2.2e-03 (max 3.8e-03), median readout error 0.7 %. The exact output probabilities
come from the statevector, so every XEB below is against the true distribution; the headline is the ratio device / ideal,
because shallow chains are far from Porter–Thomas (§5.5) and the raw XEB is ≫ 1.

| cycles d | CZ | XEB ideal | XEB device | device / ideal | predicted from calibration | product spoofer | patch spoofer | patch + top-1-of-10 | MPS χ = 64 |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 19 | 32.92 | 26.25 ± 0.59 | **0.816 ± 0.018** | 0.778 | 10.26 | 27.65 | 112.39 | 32.92 |
| 4 | 38 | 11.29 | 8.98 ± 0.22 | **0.795 ± 0.020** | 0.729 | 1.32 | 8.17 | 38.18 | 11.29 |
| 6 | 57 | 6.08 | 4.36 ± 0.10 | **0.717 ± 0.016** | 0.683 | 0.79 | 2.29 | – | – |
| 8 | 76 | 8.00 | 5.40 ± 0.19 | **0.670 ± 0.020** | 0.640 | 0.63 | 3.77 | 15.69 | 8.00 |
| 12 | 114 | 2.95 | 1.67 ± 0.05 | **0.568 ± 0.016** | 0.561 | 0.24 | 1.01 | 3.11 | 2.95 |
| 16 | 152 | 1.76 | 0.84 ± 0.03 | **0.480 ± 0.015** | 0.492 | 0.06 | 0.40 | 1.16 | 1.76 |

- **Fidelity per cycle f = 0.9626 ± 0.0027** (fit of the ratio to A·fᵈ over all 12 circuits, A = 0.90 ± 0.02, χ²_red 1.5):
  3.7 % error per cycle of 9.5 CZ, i.e. 4.0 × 10⁻³ per CZ including its one-qubit gates — 1.8× the median calibrated CZ error,
  and the same number experiment 38 §5.8 extracted from the magnetisation decay (2–3 × 10⁻³ per CZ) and experiment 37 §5.11
  from the ancilla flips. The calibration-only model (Π(1 − e)) predicts the ratio within 0.01–0.07 at every depth, closest at
  d ≥ 12; at d = 2–4 the ratio sits above the model because local errors keep the heavy outputs (§5.6: the ratio overstates
  fidelity at shallow depth).
- **Spoofability, now with a real device in the row.** The device beats the product-of-marginals spoofer at every depth
  (z ≥ 27) and the patch spoofer from d = 4 (z = 3.6 → 17); it is level with the patch spoofer at d = 2 (z = −2.4) and it is
  **below the post-selected patch sampler and below an MPS at χ = 64 at every depth** (the MPS is exact on a 20-site chain at
  these depths; its XEB equals the ideal). That is exactly the ordering §5.7–5.8 predicted for p1 ≈ 1–3 × 10⁻³: a 20-qubit chain
  at d ≤ 16 is spoofed by anything that simulates it, and the device's job here is to measure f, not to win.
- **Consistency checks.** The ten circuits shared with §5.8 reproduce the ideal, product and patch XEB of `results.json`
  exactly; the uniform sampler scores 0.01–0.10 (expected 0); the ideal sampler at 4 000 shots reproduces 2ⁿΣp² − 1.
- **Limits.** One job, one calibration, two seeds per depth, no mitigation; the fit over d ≥ 8 alone gives f = 0.9597 ± 0.0050,
  consistent with the all-depth value.

## 6. Discussion & limitations

- **No quantum advantage is measured or claimed.** Everything is a simulation of ≤ 24 qubits on a laptop (48 for tensor-network amplitudes). What was measured is (a) where, on this laptop, the per-amplitude tensor-network cost overtakes the statevector, (b) how fast entanglement makes MPS truncation fail, and (c) how spoofable linear XEB is at these sizes — i.e. the classical side of the RCS argument, at a scale where it can be checked exactly.
- **The crossover depends on the currency.** In multiply-adds the tensor network wins by orders of magnitude for shallow circuits at every n ≥ 16; on this laptop's software stack the statevector wins every cell at n ≤ 24, by 7–20× for a 1 000-amplitude check at d ≤ 12. Hardware RCS lives on the other side of both walls (n ≥ 53, where no statevector fits and the amplitude cost is set by how the contraction width grows with depth); what transfers from here is the scaling of W with depth and topology, not the constants.
- **Depth is the whole story for XEB.** Below anti-concentration depth, XEB ≫ 1 and cheap spoofers match or beat even a noiseless device. At grid depth 12–16 the cheap spoofers collapse to ≤ 0.1 and only an entanglement-limited MPS remains (0.23 at χ = 64, dropping to 0.04 at d = 16), and a device needs p2 ≲ 1–2 % to beat it. This is the laptop-scale version of the Zhou–Stoudenmire–Waintal argument: the MPS bond dimension that matches a noisy device is small because noise, not the circuit, sets the effective entanglement.
- **Do not size thresholds with Π(1 − p).** The exact noisy XEB is 1.0–2× the global-depolarising prediction at p1 = 10⁻³ and, at p1 = 10⁻², 1.7× (n = 6) to ≈ 10⁴× (n = 20), growing with n; published "fidelity" numbers that are XEB values at high error counts overestimate fidelity (Gao et al.; Morvan et al.). Here this makes the model-based n = 24 thresholds in §5.7 conservative (exact n = 20 thresholds are 1.1–4× higher, one near-exact case 7×).
- **Limitations.** Single laptop under heavy shared load (timings are minima over repeats, cost counts are load-independent). cotengra without kahypar/optuna and with ≤ 8 s per search: deep-circuit tensor-network costs are upper bounds (§5.2 item 3). Haar-SU(2) + CZ with staggered ABCD patterns, not the Sycamore gate set or fSim couplers; the chain anti-concentrates slower than hardware layouts. Noise is depolarising only (no amplitude damping, crosstalk, or readout error). Exact noisy XEB beyond n = 10 comes from Pauli trajectories on one seed (T = 48–100, SE shown); n = 24 noisy numbers are model lower bounds. The depth-truncation spoofer is computed only at n ≤ 20 (it needs extra 24-qubit statevectors) and the MPS spoofer only at n = 20 and 24. Per-amplitude contraction is the verification model; batched/correlated amplitudes (Pan–Chen–Zhang) would lower the tensor-network cost of *spoofing*, and certified-randomness and OTOC protocols are not covered.
- **Next steps.** kahypar-quality paths (or slicing) to firm up the deep-circuit cost cells; GPU contraction to measure the wall-clock crossover on equal hardware; trajectories at n = 24 for the headline thresholds; a Sycamore-style gate set and the noise-induced phase transition of Morvan et al. (XEB per cycle vs error per cycle) at n = 20–24.

## 7. Reproduce

```
cd experiments/36-random-circuit-sampling-xeb
uv sync
uv run pytest -q                        # 10 tests, ≈ 15 s: TN = SV amplitudes, Porter–Thomas / uniform XEB,
                                        # product sampler, patch = exact without cut CZs, density(p1=0) = ideal,
                                        # trajectories = density, MPS exact at full chi, --quick smoke run
uv run python run.py --quick            # n = 8, 12; d = 2, 4, 8; 2 seeds; ≈ 12 s
uv run python run.py                    # full grid, ≈ 16 min on a loaded laptop
uv run python run.py --reaggregate      # recompute metrics + figures from results/results.json (no simulation)
QISKIT_IBM_TOKEN=<key> uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py                  # dry run (or --backend fake:fez)
QISKIT_IBM_TOKEN=<key> uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --submit --no-wait  # §5.10 job; --job ID analyses it
```

Outputs: `results/results.json` (config, per-(topology, n, d) aggregates, crossover table, MPS, density and trajectory validation, headline; raw per-seed records), `results/run.log`, `results/crossover_heatmap.png`, `results/mps_chi_vs_depth.png`, `results/xeb_vs_noise.png` (n = 20, exact trajectories), `results/xeb_vs_noise_model_nmax.png` (n = 24, model), `results/density_validation.png`.

## References

- Arute, F. et al. Quantum supremacy using a programmable superconducting processor. *Nature* 574, 505–510 (2019). arXiv:1910.11333.
- Boixo, S. et al. Characterizing quantum supremacy in near-term devices. *Nat. Phys.* 14, 595–600 (2018). arXiv:1608.00263.
- Morvan, A. et al. Phase transitions in random circuit sampling. *Nature* 634, 328–333 (2024). arXiv:2304.11119.
- Pan, F., Chen, K. & Zhang, P. Solving the sampling problem of the Sycamore quantum circuits. *PRL* 129, 090502 (2022). arXiv:2111.03011.
- Barak, B., Chou, C.-N. & Gao, X. Spoofing linear cross-entropy benchmarking in shallow quantum circuits. ITCS 2021. arXiv:2005.02421.
- Gao, X. et al. Limitations of linear cross-entropy as a measure for quantum advantage. *PRX Quantum* 5, 010334 (2024). arXiv:2112.01657.
- Aharonov, D., Gao, X., Landau, Z., Liu, Y. & Vazirani, U. A polynomial-time classical algorithm for noisy random circuit sampling. STOC 2023. arXiv:2211.03999.
- Gray, J. & Kourtis, S. Hyper-optimized tensor network contraction. *Quantum* 5, 410 (2021). arXiv:2002.01935.
- Zhou, Y., Stoudenmire, E. M. & Waintal, X. What limits the simulation of quantum computers? *PRX* 10, 041038 (2020). arXiv:2002.07730.
- Villalonga, B. et al. Establishing the quantum supremacy frontier with a 281 Pflop/s simulation. *Quantum Sci. Technol.* 5, 034003 (2020). arXiv:1905.00444.
- Markov, I. L. & Shi, Y. Simulating quantum computation by contracting tensor networks. *SIAM J. Comput.* 38, 963–981 (2008). arXiv:quant-ph/0511069.
- Page, D. N. Average entropy of a subsystem. *PRL* 71, 1291 (1993).
- Porter, C. E. & Thomas, R. G. Fluctuations of nuclear reaction widths. *Phys. Rev.* 104, 483 (1956).
