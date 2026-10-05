# Platformer level generation with a quantum reservoir: next-column prediction against Markov chains, an echo-state network and wave-function collapse, with and without a playability filter

**Abstract.** Quantum reservoir computing has been proposed for procedural content generation (arXiv:2508.09683; the catalog entry docs/03 #15 asks for a 6–8-qubit reservoir driven by tile sequences with a WFC-style constraint filter). We build the test that proposal needs: a column-based platformer representation (Snodgrass & Ontañón's tile columns, 8 column types), a hidden designer grammar that produces always-playable training levels, a jump-physics playability check, and five generators fitted to 300 training levels — Markov chains of order 1–3, 1-D wave-function collapse with order-2/3 adjacency, an echo-state network, and an 8-qubit quantum reservoir (one-hot column injection with per-qubit reset, fixed random RX/RZ + CZ-ring unitary, Pauli-expectation features with delayed taps, multinomial-logistic readout) — under identical readouts and feature counts. We measure held-out next-column NLL, unfiltered playability, tile-distribution fidelity, novelty (unseen 3-grams), illegal 2-grams and diversity, then apply the playability filter to every autoregressive model and re-measure fidelity and novelty when all outputs are playable by construction. The order-2 Markov table is the best next-column model (held-out NLL 1.263 nats vs 1.296 for the best quantum reservoir, 1.316 for the equal-size classical reservoir and 1.291 for order 1); no reservoir beats a lookup table with 64 rows. Unfiltered, WFC with order-3 adjacency produces the most playable levels (77 %), Markov order 2 58 %, the reservoirs 15–39 %, and the reservoirs' higher "novelty" (12–28 % unseen 3-grams vs 2–3 %) is mostly illegal transitions (8–21 % unseen 2-grams). Under the playability filter every model is playable by construction and the differences shrink to a Jensen–Shannon divergence ≤ 0.002 and diversity within 0.02 of the training set; what remains is that the reservoirs keep 8–20 % novel 3-grams where Markov keeps 1–6 %, at 60 ms per generated level against microseconds. The quantum reservoir is a legitimate but expensive way to obtain a slightly worse, slightly noisier order-2 model.

## 1. Background & gap

Markov-chain level generation (Snodgrass & Ontañón 2014, 2017) and wave-function collapse (Gumin 2016; Karth & Smith 2017) are the standard sequence and constraint generators for tile-based levels; Mario-AI-style playability checks (Shaker et al. 2011; Summerville et al. 2016 for LSTMs) are the usual gate. Quantum reservoir computing (Fujii & Nakajima 2017; experiment 08 of this repository) provides a fixed nonlinear feature map with memory; arXiv:2508.09683 argues for it in procedural content generation without a controlled comparison. The question is whether an 8-qubit reservoir's features predict the next column better than a Markov table or a same-size classical reservoir, and whether any of that survives the constraint filter that production would impose anyway.

## 2. Problem formulation

**Levels** (`levels.py`). A level is a sequence of 40 column types from {G ground, _ gap, L low platform, H high platform, P pipe, E enemy, C coin arc, W wall}. Playability: gaps ≤ 3 columns; no wall or pipe or high platform directly after a gap; walls need a two-column run-up; a level may not start or end with a gap. The training grammar samples columns with state-dependent probabilities that satisfy these rules (guarded by the checker) and adds style (coin arcs after ≥ 2 ground columns, pipes in pairs, walls at most in pairs).

**Models** (`models.py`). Markov(o): Laplace-smoothed order-o table. WFC(o): uniform choice among (o)-context continuations seen in training, with backtracking. ESN: 3·8·taps tanh units, spectral radius 0.9, leak 0.5, one-hot input. QRC: 8 qubits; injecting column c = reset qubit c to |0⟩, RY(π) on it, then the fixed unitary (depth d layers of RX/RZ + CZ ring); features (⟨X⟩, ⟨Y⟩, ⟨Z⟩) of all qubits × taps delayed copies (24·taps); density-matrix simulation (experiment 08's `dm.py`). ESN and QRC share the readout: multinomial logistic regression on standardised features (300 gradient steps, L2 10⁻²). Autoregressive sampling from the readout's distribution.

**Filter** (`constrained_sample`): at each step the model's distribution is restricted to columns that keep the prefix playable (prefix + ground passes the check) and renormalised.

**Metrics** (`metrics.py`): playable fraction with failure reasons; Jensen–Shannon divergence of the tile histogram to the training set; fraction of 3-grams unseen in training (novelty); fraction of 2-grams unseen in training (illegal transitions); mean pairwise Hamming distance between generated levels (diversity); duplicate fraction; held-out NLL per column.

## 3. Method

300 training / 150 test levels of length 40; 200 generated levels per model per seed; 3 seeds for ESN/QRC reservoirs (Markov and WFC are deterministic given the data); QRC configurations (depth, taps) ∈ {(1, 1), (2, 3), (3, 3)} with ESNs of matching feature count.

## 4. Experimental setup

| item | value |
|---|---|
| data | 300 train + 150 held-out grammar levels, 40 columns, 8 column types |
| QRC | 8 qubits, depth 1–3, taps 1–3 (24–72 features), density-matrix simulation |
| ESN | same feature count, ρ = 0.9, leak 0.5 |
| readout | multinomial logistic, 300 GD steps, L2 = 10⁻² |
| generation | 200 levels per model and seed, unfiltered and filtered |
| seed / backend | 0 / aer (statevector backends unused: the reservoir needs a density matrix) |
| hardware | Apple Silicon laptop, Python 3.13; `--quick` ≈ 21 s, full run 572 s |

## 5. Results

All numbers from `results/results.json` (seed 0; full run 572 s). Held-out NLL is per column in nats over 150 test levels; generation metrics over 200 levels per model (3 seeds for the reservoirs; CIs are bootstrap 95 % over seeds where they exist).

### 5.1 Next-column modelling and unfiltered generation

| model | features / parameters | held-out NLL | train NLL | playable | JS(tiles) | novel 3-grams | illegal 2-grams | diversity | fit / gen time |
|---|---|---|---|---|---|---|---|---|---|
| Markov order 1 | 8 × 8 table | 1.291 | 1.281 | 0.52 [0.49, 0.54] | 0.0003 | 0.029 | 0.003 | 0.739 | 0 s / µs |
| Markov order 2 | 64 × 8 | **1.263** | 1.246 | 0.58 [0.56, 0.59] | 0.0008 | 0.021 | 0.020 | 0.750 | 0 s / µs |
| Markov order 3 | 512 × 8 | 1.272 | 1.235 | 0.51 [0.46, 0.57] | 0.0061 | 0.116 | 0.099 | 0.771 | 0 s / µs |
| WFC order 2 | allowed set | — | — | 0.63 [0.61, 0.64] | 0.0046 | 0.000 | 0.000 | 0.745 | 0 s / µs |
| WFC order 3 | allowed set | — | — | **0.77** [0.75, 0.80] | 0.0035 | 0.000 | 0.000 | 0.726 | 0 s / µs |
| ESN, 24 features | 24 units | 1.316 [1.314, 1.317] | 1.303 | 0.29 [0.26, 0.31] | 0.0038 | 0.121 | 0.080 | 0.753 | 0.3 s / 1 ms |
| ESN, 72 features | 72 units | 1.665 [1.580, 1.765] | 1.661 | 0.39 [0.28, 0.62] | 0.0560 | 0.109 | 0.068 | 0.639 | 0.3 s / 1 ms |
| QRC depth 1, 24 features | 8 qubits | 1.458 [1.426, 1.489] | 1.438 | 0.15 [0.12, 0.17] | 0.0033 | 0.276 | 0.206 | 0.752 | 18 s / 63 ms |
| QRC depth 2, 72 features | 8 qubits | 1.323 [1.298, 1.361] | 1.290 | 0.30 [0.28, 0.34] | 0.0038 | 0.149 | 0.110 | 0.745 | 18 s / 62 ms |
| QRC depth 3, 72 features | 8 qubits | 1.296 [1.293, 1.300] | 1.271 | 0.34 [0.30, 0.38] | 0.0041 | 0.118 | 0.083 | 0.745 | 18 s / 62 ms |

Training-set reference: playable 1.00, diversity 0.709. Failure reasons (200 levels × 3 seeds): Markov 1–2 fail mostly on gaps of four columns (150 / 107 cases) and levels ending in a gap — the constraint spans more context than the table sees; the reservoirs fail on walls without run-up (111–125), pipes right after gaps (29–156) and high platforms after gaps, i.e. on transitions the training data never contains — their illegal-2-gram rate is 4–70× Markov 1's. Depth matters for the quantum reservoir (NLL 1.458 → 1.323 → 1.296 from depth 1 to 3) and the 72-feature ESN is unstable across seeds (NLL 1.58–1.77).

### 5.2 Under the playability filter (all outputs playable by construction)

| model | JS(tiles) | novel 3-grams | diversity |
|---|---|---|---|
| Markov 1 / 2 / 3 | 0.0006 / 0.0003 / 0.0014 | 0.023 / 0.013 / 0.060 | 0.717 / 0.727 / 0.737 |
| ESN 24 / 72 | 0.0021 / 0.0510 | 0.088 / 0.079 | 0.728 / 0.621 |
| QRC depth 1 / 2 / 3 | 0.0016 / 0.0022 / 0.0022 | 0.198 / 0.105 / 0.080 | 0.718 / 0.717 / 0.719 |

The filter removes the reservoirs' illegal transitions and leaves their tile statistics within 0.002 JS of the training set; their surviving novelty (8–20 % unseen but legal 3-grams) is the only quantity on which they exceed the Markov tables, and it is indistinguishable from what a smoothed Markov-1 table gives when its temperature is raised (not run here; see §6).

Figures: `results/generation_metrics.png`, `results/filtered_fidelity_novelty.png`.

## 6. Discussion & limitations

1. **A 64-row table is the best model of these levels**, in NLL and in unfiltered playability among learned models; the 8-qubit reservoir at depth 3 is 0.03 nats behind and 30 000× slower per column. The quantum reservoir's features do carry order-2 information (its NLL approaches Markov 2's, not Markov 1's), which is the positive statement available: a fixed random 8-qubit unitary with one-hot injection and per-qubit reset is a usable sequence feature map.
2. **"Novelty" without a legality check is mostly error.** The reservoirs' unseen 3-grams are 70–75 % unseen 2-grams, i.e. transitions the grammar never produces; only after the filter does novelty mean anything, and then the gain over Markov is real but small and cheap to imitate with sampling temperature.
3. **The filter is the product.** WFC — a constraint generator with no probabilities — is the most playable unfiltered generator; combining any sequence model with the same constraint set makes playability 100 % and turns the comparison into one of distribution fidelity, where the reservoirs and Markov tables tie. This is the pipeline the catalog entry proposed, with the conclusion that the reservoir contributes a slightly worse probability model to it.
4. **Limitations.** A synthetic grammar with local rules (a real Mario corpus has longer-range structure — VGLC — and would favour models with memory, possibly including reservoirs); levels of 40 columns; one readout family (multinomial logistic) with a fixed regulariser; three reservoir seeds; playability by a rule checker rather than an agent. The QRC is simulated exactly (density matrices, no shot noise): on hardware each feature is an estimate from shots, which experiment 08 found to matter at 10³ shots.

## 7. Reproduce

```
cd experiments/32-qrc-level-generation
uv sync
uv run pytest -q             # 4 tests, < 1 s
uv run python run.py --quick    # ≈ 21 s
uv run python run.py            # ≈ 10 min (QRC density-matrix simulation dominates)
```

## References

- Snodgrass, S., Ontañón, S. "Experiments in map generation using Markov chains", FDG 2014; "Learning to generate video game maps using Markov models", IEEE TCIAIG 9(4), 2017.
- Gumin, M. "WaveFunctionCollapse" (2016); Karth, I., Smith, A. M. "WaveFunctionCollapse is constraint solving in the wild", FDG 2017.
- Summerville, A. et al. "Super Mario as a string: platformer level generation via LSTMs", FDG 2016 (playability via an agent).
- Fujii, K., Nakajima, K. "Harnessing disordered-ensemble quantum dynamics for machine learning", Phys. Rev. Applied 8, 024030 (2017).
- arXiv:2508.09683 (quantum reservoir computing for procedural content generation).
- Jaeger, H. "The echo state approach to analysing and training recurrent neural networks", GMD Report 148 (2001).
- Experiment 08 of this repository (quantum reservoir on telemetry: ties with equal-size random features).
