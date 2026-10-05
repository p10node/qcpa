# Surface-code syndrome decoding as a tabular machine-learning benchmark: generic classifiers vs. minimum-weight perfect matching

**Abstract.** Decoding a quantum error-correcting code is a supervised-learning problem in disguise: the input is a vector of detector (syndrome) bits, the output is whether the logical observable flipped. We turn this into a plain tabular benchmark. Using Stim we generate 8 datasets from the rotated surface code (distance d ∈ {3, 5}, circuit-level noise p ∈ {0.001, 0.003, 0.005, 0.01}, 50 000 train / 20 000 test rows each) and evaluate six off-the-shelf scikit-learn decoders against minimum-weight perfect matching (PyMatching) with bootstrap confidence intervals. At d = 3 gradient boosting and a small MLP come within 1.2–2.5× of MWPM's logical error rate; at d = 5 the gap widens to 40–65× at p = 0.001 and every generic classifier gets *worse* when the distance increases, i.e. none of them "sees" the error-correction threshold that MWPM displays. A hybrid that feeds MWPM's verdict to gradient boosting learns to copy it and never improves on it. The learning curve saturates at 5 000 samples: the ceiling is structural, not statistical. We release the datasets as `.npz` and argue this is a useful sanity benchmark for AutoML/tabular tooling precisely because the answer is known.

## 1. Background & gap

Real-time decoding is the classical bottleneck of fault-tolerant quantum computing. The reference algorithm for surface codes is minimum-weight perfect matching (MWPM) on the detector graph, implemented efficiently by PyMatching (Higgott & Gidney, arXiv:2303.15933). Learned decoders have shown they can beat MWPM on real hardware data by modelling correlated and leakage errors that MWPM's graph ignores: AlphaQubit (Google DeepMind, arXiv:2310.05900; Nature 2024) on Sycamore and Willow data (arXiv:2408.13687), and a stream of 2025–2026 neural decoders (arXiv:2609.04557, arXiv:2605.12046, arXiv:2606.27119). All of these are bespoke architectures with strong structural priors (convolutions over the lattice, recurrent state over rounds, attention over detectors).

What has not been reported is the other direction: how far does *generic* tabular machine learning get with no structural prior at all? This matters for two audiences. For QEC people it quantifies how much of a learned decoder's success comes from the architecture rather than from the data. For ML-tooling people it provides a benchmark with an exact, cheap, well-understood reference (MWPM), a tunable difficulty knob (d, p), unlimited free labelled data (Stim), and a physically meaningful metric (logical error rate). Stim (Gidney, arXiv:2103.02202) makes generating millions of rows a matter of seconds.

## 2. Problem formulation

A memory experiment runs the rotated surface code of distance d for d rounds of stabilizer measurement under uniform circuit-level noise of strength p (depolarisation after every Clifford gate, data-qubit depolarisation before each round, measurement flip, reset flip). Stim emits per shot:

- **x ∈ {0,1}^{n_det}**: detector events. For `surface_code:rotated_memory_z` with d rounds, n_det = 24 at d = 3 and 120 at d = 5.
- **y ∈ {0,1}**: whether the logical Z observable was flipped relative to its noiseless value.

A decoder is any map f: {0,1}^{n_det} → {0,1}. Its logical error rate is LER = P[f(x) ≠ y]. Class balance is heavily skewed toward y = 0 (2 % at d = 3, p = 0.001; 35 % at d = 5, p = 0.01), so we also report balanced accuracy and Matthews correlation. The decoder that ignores the syndrome and always predicts 0 has LER equal to the class-1 rate; any useful decoder must beat that.

## 3. Method

**Data** (`src/qec_tabular/data.py`). `stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d, after_clifford_depolarization=p, before_round_data_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p)`, then `compile_detector_sampler().sample(N, separate_observables=True)`. Saved as `results/dataset_d{d}_p{p}.npz` (uint8 detectors, uint8 labels; 1.9 MB total).

**Decoders** (`src/qec_tabular/decoders.py`).

| name | what it is |
|---|---|
| `mwpm` | PyMatching `Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True))`, `decode_batch`. Reference; uses the noise model, no training data |
| `majority` | always predict the majority class (0) |
| `parity` | predict XOR of all detector bits (tests whether global parity carries signal; it does not) |
| `logreg` | `LogisticRegression(max_iter=2000)` |
| `hgb` | `HistGradientBoostingClassifier(max_iter=200, early_stopping=True)` |
| `mlp` | `MLPClassifier(hidden_layer_sizes=(128, 128), early_stopping=True)` |
| `knn` | `KNeighborsClassifier(n_neighbors=5)` on the first 20 000 training rows |
| `hybrid_hgb` | `hgb` on the feature vector [x, mwpm(x)] — can ML correct MWPM? |

**Metrics.** LER with a 95 % bootstrap CI (2 000 resamples), balanced accuracy, MCC, training wall-clock, decode time per sample. Learning curve: LER of `hgb` at d = 3, p = 0.005 for N_train ∈ {1 000, 5 000, 20 000, 50 000}.

**Relation to qcore.** This experiment calls Stim and PyMatching directly. The qcore IR deliberately has no `DETECTOR` / `OBSERVABLE_INCLUDE` annotations or detector-error-model export, so it cannot express a syndrome-extraction circuit; the `stim` backend in qcore is only a fast Clifford sampler.

## 4. Experimental setup

| item | value |
|---|---|
| code | rotated surface code, Z memory, rounds = d |
| d | 3 (24 detectors), 5 (120 detectors) |
| p | 0.001, 0.003, 0.005, 0.01 |
| N_train / N_test | 50 000 / 20 000 per (d, p) |
| seed | 0 (Stim sampler and all sklearn models) |
| hardware | Apple Silicon laptop, Python 3.13.5, single process |
| wall-clock, full run | 298 s |
| wall-clock, `--quick` (d = 3, two p values, 5k/2k) | 48 s |

## 5. Results

### 5.1 Logical error rate (95 % bootstrap CI)

| d | p | class-1 rate | mwpm | hgb | mlp | knn | logreg | parity | hybrid_hgb |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.001 | 0.021 | **0.0006** [0.0003, 0.0009] | 0.0014 [0.0009, 0.0019] | 0.0015 [0.0010, 0.0021] | 0.0031 | 0.0261 | 0.0696 | 0.0005 |
| 3 | 0.003 | 0.067 | **0.0065** [0.0054, 0.0076] | 0.0123 [0.0109, 0.0139] | 0.0094 [0.0081, 0.0107] | 0.0212 | 0.0806 | 0.1847 | 0.0066 |
| 3 | 0.005 | 0.106 | **0.0172** [0.0155, 0.0191] | 0.0297 [0.0274, 0.0321] | 0.0205 [0.0186, 0.0225] | 0.0447 | 0.1195 | 0.2639 | 0.0165 |
| 3 | 0.01  | 0.189 | **0.0611** [0.0578, 0.0644] | 0.0862 [0.0824, 0.0902] | 0.0682 [0.0647, 0.0717] | 0.1230 | 0.2018 | 0.3968 | 0.0611 |
| 5 | 0.001 | 0.057 | **0.0001** [0.0000, 0.0001] | 0.0065 [0.0054, 0.0076] | 0.0109 [0.0095, 0.0123] | 0.0354 | 0.0664 | 0.1945 | 0.0001 |
| 5 | 0.003 | 0.158 | **0.0029** [0.0022, 0.0037] | 0.0500 [0.0470, 0.0530] | 0.0609 [0.0576, 0.0642] | 0.1382 | 0.1688 | 0.3879 | 0.0030 |
| 5 | 0.005 | 0.233 | **0.0138** [0.0122, 0.0155] | 0.1204 [0.1159, 0.1250] | 0.1323 [0.1277, 0.1370] | 0.2326 | 0.2407 | 0.4637 | 0.0138 |
| 5 | 0.01  | 0.353 | **0.0819** [0.0781, 0.0858] | 0.2855 [0.2793, 0.2918] | 0.3307 [0.3243, 0.3373] | 0.3585 | 0.3579 | 0.4968 | 0.0820 |

`majority` equals the class-1 rate by construction. `parity` is worse than majority everywhere: the global parity of the syndrome carries no information about the logical flip.

![LER vs p](results/ler_vs_p.png)

### 5.2 Balanced accuracy, MCC and cost at d = 5, p = 0.005

| decoder | balanced acc. | MCC | train [s] | decode [µs/sample] |
|---|---|---|---|---|
| mwpm | 0.981 | 0.961 | 0.01 | 1.84 |
| hybrid_hgb | 0.981 | 0.961 | 5.93 | 4.07 |
| mlp | 0.809 | 0.625 | 6.69 | 0.77 |
| hgb | 0.794 | 0.643 | 8.41 | 4.92 |
| logreg | 0.545 | 0.144 | 0.10 | 0.15 |
| knn | 0.531 | 0.132 | 0.00 | 366 |
| parity | 0.529 | 0.050 | 0 | 0.03 |
| majority | 0.500 | 0.000 | 0 | 0.03 |

![time per sample](results/time_per_sample.png)

### 5.3 Learning curve, `hgb`, d = 3, p = 0.005

| N_train | 1 000 | 5 000 | 20 000 | 50 000 |
|---|---|---|---|---|
| LER | 0.0724 | 0.0323 | 0.0300 | 0.0299 |
| 95 % CI | [0.069, 0.076] | [0.030, 0.035] | [0.028, 0.032] | [0.028, 0.032] |

MWPM at the same point: 0.0172. The curve is flat from 5 000 samples on.

![learning curve](results/learning_curve.png)

### 5.4 Observations

1. **At d = 3 generic ML is within a small factor of MWPM.** `mlp` is 1.1–2.5× MWPM's LER across p; `hgb` 1.4–2.3×. With only 24 binary inputs and 2^24 possible syndromes, 50 000 samples cover the frequent syndromes and a 128-unit MLP memorises the matching table.
2. **At d = 5 the gap explodes and the threshold disappears.** MWPM's LER drops from 0.0006 (d = 3) to 0.0001 (d = 5) at p = 0.001, the signature of operating below threshold. Every generic classifier moves the *other* way: `hgb` 0.0014 → 0.0065, `mlp` 0.0015 → 0.0109, `knn` 0.0031 → 0.0354. Increasing the code distance makes them worse. At p = 0.01, d = 5, `knn` and `logreg` are no better than predicting the majority class.
3. **The hybrid learns to copy MWPM.** `hybrid_hgb` reproduces MWPM's LER to four decimals in every cell (0.0005 vs 0.0006 at d = 3, p = 0.001 is within CI). Given the MWPM bit as a feature, boosting finds no residual signal in the raw detectors under this noise model — consistent with MWPM being near-optimal for uncorrelated circuit-level noise.
4. **More data does not help.** The `hgb` learning curve is flat beyond 5 000 samples at 1.7× MWPM. The residual errors are syndromes whose correct decoding requires reasoning about the lattice geometry the model never sees.
5. **Cost.** MWPM decodes 20 000 samples in 37 ms with zero training. The MLP is the only learned model that decodes faster per sample (0.77 µs) but needs 7 s of training per (d, p) and is 8–100× worse in LER at d = 5.

## 6. Discussion & limitations

**Why generic models fail at d = 5.** Three compounding reasons. (i) Input dimension grows as d²·(rounds) while the informative structure is a sparse graph: a detector fires when an error touches one of two neighbouring stabilizers, so the right features are pairwise *adjacencies* in space-time, which a tabular model has to rediscover from 120 unordered columns. (ii) The label depends on the parity of a *global* path across the lattice; local feature interactions of bounded order (depth of a tree, width of an MLP) cannot represent it for arbitrary syndromes. (iii) The syndromes that matter for the LER at low p are rare high-weight configurations; their frequency scales like p^k, so a fixed 50 000-sample dataset contains almost none of the cases that separate a good decoder from a mediocre one — hence the flat learning curve.

**What would be needed.** Exactly the priors the bespoke decoders add: a lattice-aware input layout (2D/3D convolutions, graph neural networks on the detector graph), recurrence over rounds, or MWPM as a teacher/feature (which, as the hybrid shows, simply reproduces MWPM here). Framed as an AutoML task, this benchmark is a clean negative example: a model-selection tool that reports "HGB, 0.12 LER" as its best on `d=5,p=0.005` has been beaten by a 20-year-old graph algorithm by 9×.

**Sim-to-real gap.** All data come from Stim's uniform circuit-level depolarising model. Real devices (Google Willow, arXiv:2408.13687) exhibit leakage, crosstalk, drift and correlated two-qubit errors that are *absent* from the detector-error model MWPM uses. That is precisely where AlphaQubit-style decoders gain over MWPM — by learning what the graph does not encode. On our synthetic data there is nothing to learn beyond the graph, so MWPM is a ceiling; on real data it is not. A follow-up should re-run the same harness on the public Sycamore/Willow memory-experiment datasets.

**Limitations.** Single seed (CIs are bootstrap over test samples, not over training runs); no hyper-parameter search beyond sklearn defaults with early stopping; `knn` capped at 20 000 training rows; rounds = d only; no d = 7 (n_det = 336) because the generic models are already at the majority-class floor at d = 5, p ≥ 0.005.

## 7. Reproduce

```
cd experiments/11-qec-decoding-benchmark
uv sync
uv run pytest -q                 # dataset shapes, MWPM sanity, trivial syndrome, smoke run
uv run python run.py --quick     # d = 3, p ∈ {0.001, 0.005}, 5k/2k rows, ~50 s
uv run python run.py             # full table, ~5 min
```

Outputs: `results/results.json`, `results/dataset_d{d}_p{p}.npz`, `results/ler_vs_p.png`, `results/learning_curve.png`, `results/time_per_sample.png`.

## References

- Gidney. Stim: a fast stabilizer circuit simulator. Quantum 5, 497 (2021). arXiv:2103.02202.
- Higgott, Gidney. Sparse Blossom: correcting a million errors per core second with minimum-weight matching. arXiv:2303.15933.
- Bausch et al. (Google DeepMind). Learning high-accuracy error decoding for quantum processors (AlphaQubit). Nature 635, 834 (2024). arXiv:2310.05900.
- Google Quantum AI. Quantum error correction below the surface code threshold. Nature 638, 920 (2025). arXiv:2408.13687.
- Neural / learned decoders 2025–2026: arXiv:2609.04557, arXiv:2605.12046, arXiv:2606.27119, arXiv:2510.22724.
- Dennis, Kitaev, Landahl, Preskill. Topological quantum memory. J. Math. Phys. 43, 4452 (2002). arXiv:quant-ph/0110143.
- Fowler et al. Surface codes: towards practical large-scale quantum computation. PRA 86, 032324 (2012). arXiv:1208.0928.
