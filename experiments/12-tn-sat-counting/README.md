# Counting products of software feature models by tensor-network contraction: where the quantum-inspired toolchain helps, and where it does not

**Abstract.** Exactly counting the valid configurations of a software product line is a #P-complete problem (#SAT) that automated feature-model analysis uses for almost every quantitative question — number of products, feature commonality, dead features. We encode a feature model's CNF as a hypergraph tensor network (clause tensors wired by variable copy tensors), find a contraction order with `cotengra`'s hyper-optimizer and contract it in log-rescaled float64 with `quimb`, obtaining the exact model count and, by clamping one index, exact feature-inclusion probabilities. On 42 models (3 textbook feature models plus seeded random ones up to 120 features) the contraction agreed exactly with a DPLL model counter and with exhaustive enumeration on every instance where a baseline could run (33/33 in the main run, 30/30 in a supplementary run that lifts the DPLL variable cap). The finding is negative for the quantum-inspired route and positive for understanding why: feature-model CNFs have tiny treewidth, so contraction width stayed at 3–10 up to 120 features and the contraction itself took 0.8–4.6 ms — but the same instances are solved by a 200-line DPLL counter in 0.2–13 ms, and the cotengra path search costs a fixed 5 s budget per instance, three orders of magnitude more than the counting it enables. Pushing the cross-tree-constraint ratio from 0 to 3.2 raises the width from 4–6 to 27–32 (FLOPs 10^2.8 → 10^10.9) and forces the run to skip 3 instances at the memory guard, while DPLL still finishes them in ~1 ms. "Quantum-inspired" here means the tensor-network toolchain built for quantum-circuit simulation; there are no qubits, no shots and no quantum backend in this experiment.

## 1. Background & gap

Automated analysis of feature models is a 30-year-old field: Benavides, Segura and Ruiz-Cortés (Information Systems 35(6), 2010, *Automated analysis of feature models 20 years later: a literature review*) catalogue the standard operations — validity, number of products, commonality, dead features, variability factor — and Thüm et al. (ACM Computing Surveys 46(1), 2014, *A classification and survey of analysis strategies for software product lines*) place them in the wider product-line analysis landscape. Almost all quantitative operations reduce to **#SAT** on the model's CNF encoding, which is #P-complete. The practical state of the art is measured by Sundermann, Thüm and Schaefer (VaMoS 2020, *Evaluating #SAT solvers on industrial feature models*): on real industrial models, knowledge-compilation counters (d4, sharpSAT, and BDD/d-DNNF based tools) dominate, and the winner depends strongly on the model's structure.

Independently, the quantum-simulation community produced a general machinery for contracting large tensor networks. Kourtis, Chamon, Mucciolo and Ruckenstein (arXiv:1805.00475) showed #SAT is a tensor contraction; Dudek, Dueñas-Osorio and Vardi (arXiv:1908.04381) built a competitive weighted model counter (TensorOrder) on tree decompositions of the contraction hypergraph; Gray and Kourtis (arXiv:2002.01935) and Liu, Gao, Cain, Lukin and Wang (arXiv:2205.03718, *Computing solution space properties of combinatorial optimization problems via generic tensor networks*) generalised it to a whole family of counting and optimisation problems over arbitrary semirings; and the continuing work on contraction-order search and large-scale contraction (arXiv:2008.06888; arXiv:2405.09005) keeps improving the path-finding heuristics that make any of this possible.

**Gap.** These two lines have barely met. The #SAT-by-contraction literature benchmarks on random *k*-SAT and on industrial SAT competition instances; the feature-model literature benchmarks DPLL- and compilation-based counters. Nobody has reported, for feature models specifically, *what the contraction width actually is*, how it responds to the one structural knob practitioners care about (cross-tree constraints), and how the cost splits between contraction-order search and contraction. That is what this experiment measures, with every count cross-checked against exhaustive enumeration.

## 2. Problem formulation

**Feature model → CNF.** A feature model is a tree of features with a root, plus cross-tree constraints. With one boolean variable per feature, the standard encoding (Benavides et al. 2010) used in `src/tn_count/feature_models.py` is:

| relation | clauses |
|---|---|
| root `r` | `(r)` |
| mandatory `p → c` | `(¬p ∨ c)`, `(¬c ∨ p)` |
| optional `p → c` | `(¬c ∨ p)` |
| xor-group `p → {c₁…c_k}` | `(¬p ∨ c₁ ∨ … ∨ c_k)`, `(¬cᵢ ∨ p)` ∀i, `(¬cᵢ ∨ ¬c_j)` ∀i<j |
| or-group `p → {c₁…c_k}` | `(¬p ∨ c₁ ∨ … ∨ c_k)`, `(¬cᵢ ∨ p)` ∀i |
| `requires(a,b)` | `(¬a ∨ b)` |
| `excludes(a,b)` | `(¬a ∨ ¬b)` |

Worked example (mobile phone, 13 features, 24 clauses): `MobilePhone` is the root; `Calls` and `Screen` are mandatory; `Calls` has the xor-group {`Basic`, `Video`}; `Media` is optional with the or-group {`Camera`, `MP3`, `Radio`}; `Camera requires HighResolution` and `GPS excludes BasicScreen`. The number of valid products is the number of satisfying assignments: **56**.

**#SAT as a tensor contraction.** Give variable *v* an index `v` of dimension 2 and build

* one **clause tensor** per clause, of rank = number of distinct variables in the clause: all entries 1 except the single entry that falsifies every literal, which is 0. For `(¬a ∨ b)` that is `T[1,0] = 0`, rest 1;
* one **copy tensor** per variable: the generalized delta δ that forces all occurrences of *v* to agree. Because the same index name is reused by every clause that mentions *v*, einsum's repeated-index rule *is* the copy tensor — cotengra contracts such hyper-edges natively, so copy tensors never have to be materialised as dense rank-*d* arrays (Section 6 shows why materialising them is fatal);
* one rank-1 **field tensor** per variable, `[1,1]` when free and `[1,0]` / `[0,1]` when clamped.

Summing every index (empty output) gives

  N = Σ_{x ∈ {0,1}^n} Π_clauses 1[clause satisfied by x] = #SAT,

exactly, with no sampling and no truncation. Conditional counts come free: clamp a field tensor and re-contract, so the **feature-inclusion probability** of feature *f* is P(f) = N(f = 1) / N, and P(f) = 1 identifies a *core* feature, P(f) = 0 a *dead* feature.

## 3. Method

**Path finding.** The network is built with `quimb.tensor`, and the (index-tuple, array) lists are handed to `cotengra.array_contract_tree` with a `HyperOptimizer` (time budget `--opt-time`, default 5 s, `parallel=False`, greedy fallback). Reported per instance: **contraction width** = log₂(size of the largest intermediate tensor), total FLOPs, and the search wall-clock. Because clamping a variable changes tensor *data* and not the index structure, **one path serves the count and all n marginal queries** of the same formula.

**Log-scaled contraction.** Counts reach 10^12.7 here and can exceed float64 range in general, so contraction uses cotengra's `strip_exponent=True` (each intermediate is rescaled and its log10 accumulated) with `check_zero=True`, which short-circuits exactly-UNSAT branches that would otherwise divide by zero and produce NaN. Counts below 10^13 are recovered as exact integers by rounding (verified against DPLL up to 5 152 648 557 312).

**Marginals.** P(f) is computed by re-contracting with f clamped to 1 and dividing; 13 marginals for the mobile-phone model cost 13 extra contractions of ~1 ms each and reuse the single contraction path.

**Classical baselines.**
* *Brute force* (`baselines.brute_force_count`): all 2^n assignments evaluated at once with numpy bit tricks; used up to 22 variables. This is the ground truth for the tests.
* *DPLL #SAT* (`baselines.dpll_count`): unit propagation + connected-component decomposition + component caching — a compact from-scratch relative of Relsat/Cachet/sharpSAT's `#DPLL`. Used up to `--dpll-max-vars` (default 50).

**Metrics per model.** `n_features`, `n_vars`, `n_clauses`, `ctc_ratio`, `log10(count)` and the exact count as a string when it fits, TN width, TN log10 FLOPs, TN path-search time, TN contraction time, DPLL time (null above the cap), brute-force time (null above 22 variables), an `agreement` flag (exact match of log10 count against every baseline that ran), a `skipped` flag with the estimated width, and peak RSS from `resource.getrusage`.

**Width guard.** The width is known *before* contracting, so `run.py` refuses any instance above `--max-width` (default 26) and records it as skipped with its estimated width, instead of hanging or exhausting memory.

**No qcore backend is used.** #SAT-by-contraction has no qubit/circuit representation for qcore's `Circuit`/`Backend` IR to carry: there is no state, no unitary and no measurement here, only a hypergraph of small real tensors. The dependency on `qcore[quimb]` is a *helper* dependency — it pins the quimb/cotengra versions and supplies `qcore.__version__` for the provenance stamp in `results/results.json`. This is the deviation from contract rule 3, declared here as the rule requires.

## 4. Experimental setup

| item | value |
|---|---|
| models | 3 textbook (mobile phone 13 f., e-shop 21 f., Graph Product Line 21 f.) + 39 seeded random |
| random family | random recursive tree backbone, per-parent group typing (multi-child parents: 35 % xor, 30 % or, 35 % per-child mandatory/optional; single-child parents: 40 % mandatory, 60 % optional), `ctc_ratio · n_features` cross-tree constraints (70 % `requires`, 30 % `excludes`) |
| size scaling | 20, 30, 50, 80, 120 features × seeds 0,1,2, CTC ratio 0.075 |
| CTC sweep | 50 features, ratios 0, 0.05, 0.10, 0.20 × 3 seeds (figure b) |
| CTC extended | 50 features, ratios 0.4, 0.8, 1.6, 3.2 × 3 seeds (figure d) |
| path optimiser | `cotengra.HyperOptimizer`, 5 s budget per instance, `parallel=False`, kahypar absent (falls back to cotengra's `labels` partitioner) |
| width guard | 26 (≈1.6 GB peak for the ~3 live intermediates of a pairwise contraction) |
| DPLL cap | 50 variables; brute-force cap 22 variables |
| backend | quimb 1.15.0 + cotengra 0.8.2 + numpy 2.5.3, float64, single process |
| hardware | Apple Silicon laptop, macOS 27.0 arm64, Python 3.13.5 |
| seed | 0 (model generation and optimiser seed) |
| wall-clock, full run | **222.9 s**, peak RSS 262 MB |
| wall-clock, `--quick` | ≈ 13 s |
| tests | `uv run pytest -q` → 11 passed in 27 s |

Every number in Section 5 is copied from `results/results.json` produced by `uv run python run.py`.

## 5. Results

### 5.1 Correctness

**33 of 33** instances with an available baseline agreed exactly (log10 count matching to < 1e-9 relative, UNSAT matching UNSAT). The textbook models:

| model | features | vars | clauses | valid products | TN width | TN log10 FLOPs | TN contract | DPLL | brute force |
|---|---|---|---|---|---|---|---|---|---|
| mobile phone | 13 | 13 | 24 | **56** | 4 | 2.36 | 1.0 ms | 0.18 ms | 1.2 ms |
| e-shop | 21 | 21 | 37 | **1 540** | 4 | 2.49 | 1.0 ms | 0.18 ms | 121 ms |
| Graph Product Line | 21 | 21 | 37 | **1 416** | 5 | 2.79 | 1.0 ms | 0.23 ms | 111 ms |

The three counts are also hard-coded in `tests/test_encoding.py` and re-verified there against exhaustive enumeration on every test run.

### 5.2 Scaling with model size (figure a)

CTC ratio 0.075, 3 seeds per size; `—` = baseline above its cap.

| features | vars | clauses | log10 count | exact count (seed 0) | TN width | TN log10 FLOPs | TN path (s) | TN contract (ms) | DPLL (ms) | brute (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 20 | 32–38 | 1.72–2.93 | 847 | 4–5 | 2.44–2.68 | 5.0–5.1 | 0.8–1.0 | 0.24–0.30 | 44–52 |
| 30 | 30 | 44–47 | 2.27–4.71 | 187 | 3–6 | 2.53–3.20 | 5.0 | 1.0–1.2 | 0.41–0.49 | — |
| 50 | 50 | 78–104 | 3.57–5.40 | 3 728 | 5–10 | 2.84–3.60 | 5.0–5.5 | 1.6–2.2 | 0.85–1.39 | — |
| 80 | 80 | 119–135 | 7.17–10.74 | 55 274 338 103 | 4–6 | 3.05–3.20 | 5.1–5.6 | 2.5–2.7 | — | — |
| 120 | 120 | 195–225 | 2.90–12.71 | 5 152 648 557 312 | 6–7 | 3.54–3.79 | 5.0–5.3 | 4.3–4.6 | — | — |

![time vs features](results/time_vs_features.png)

Three things are visible:

1. **Contraction is essentially free and grows linearly**, from 1.0 ms at 13 features to 4.6 ms at 120 features, because the width stays between 3 and 10 — the network is wide, not deep.
2. **The path search dominates by 3 orders of magnitude** and is flat at the 5 s budget: it is *budget-bound, not problem-bound*. cotengra spends its whole allowance regardless of the (trivial) instance.
3. **DPLL is faster than the contraction alone** on every instance where both ran, 0.18–1.39 ms vs 0.8–2.2 ms, and brute force is viable only to 22 variables: 1.2 ms at 13 variables but already 44–121 ms at 20–21.

A supplementary run that lifts the DPLL cap (`--dpll-max-vars 200`, `results/dpll-crosscheck/results.json`, 154.7 s, **30/30 agreement**) verifies the largest sizes too: at 80 features DPLL takes 2.3–6.0 ms, at 120 features 6.2–13.2 ms, and reproduces the TN counts exactly, including 5 152 648 557 312 and 106 685 477 135.

### 5.3 Cross-tree-constraint sweep at 50 features (figure b)

Nominal ratio ρ, 3 seeds, one line per seed (the seeds differ in tree shape, which sets the base width):

| ρ | achieved #CTC/#features | width (seeds 0/1/2) | log10 FLOPs (seeds 0/1/2) | log10 count (seeds 0/1/2) |
|---|---|---|---|---|
| 0.00 | 0.000 | 6 / 6 / 4 | 3.11 / 3.05 / 2.80 | 7.04 / 2.76 / 4.04 |
| 0.05 | 0.040 | 6 / 6 / 4 | 3.12 / 3.05 / 2.85 | 6.86 / 2.73 / 3.91 |
| 0.10 | 0.100 | 5 / 6 / 4 | 3.13 / 3.07 / 2.89 | 6.46 / 2.71 / 3.59 |
| 0.20 | 0.200 | 6 / 6 / 4 | 3.30 / 3.25 / 2.99 | 4.86 / 1.71 / 3.13 |

![width and flops vs ctc](results/width_flops_vs_ctc.png)

In the range practitioners quote for real feature models, **the cross-tree-constraint ratio does not measurably change the contraction width** (4–6 throughout; the single width-5 point at ρ = 0.10 is path-search noise, see Section 6). FLOPs rise monotonically within every seed but only by a factor of ~1.5 from ρ = 0 to ρ = 0.20, entirely from the extra binary clauses. What *does* change is the answer: the count drops by 0.9–2.2 orders of magnitude across the three seeds.

### 5.4 Pushing the coupling until it breaks (figure d)

| ρ | clauses | width (3 seeds) | log10 FLOPs | contract time | counts | DPLL |
|---|---|---|---|---|---|---|
| 0.4 | 94–119 | 8 / 6 / 8 | 3.48–3.69 | 2.2–2.4 ms | 4 864 / 31 / 5 | 0.8–1.2 ms |
| 0.8 | 114–139 | 10 / 11 / 11 | 4.36–4.47 | 2.6–2.9 ms | 1 / 5 / 0 (UNSAT) | 0.6–0.7 ms |
| 1.6 | 154–179 | 18 / 19 / 19 | 6.60–6.79 | 7.7–15.6 ms | 1 / 0 / 0 (UNSAT) | 0.8–1.0 ms |
| 3.2 | 234–259 | **32 / 27 / 32** | 9.71–10.86 | **all 3 skipped by the width guard** | — | **0.9–1.2 ms** |

![width and flops over the full ctc range](results/width_flops_vs_ctc_extended.png)

The width is flat at 4–6 up to ρ ≈ 0.2, then grows roughly geometrically: ×1.6 per doubling of ρ, reaching 27–32 at ρ = 3.2, i.e. 1–34 GB for a single intermediate. The guard skipped all three ρ = 3.2 instances after the path search; the same three formulas are solved by the DPLL counter in **about 1 millisecond**, because unit propagation collapses them immediately (they are almost all UNSAT). This is the sharpest result in the experiment: the structural parameter that kills the tensor network is invisible to a search-based counter.

### 5.5 Feature-inclusion probabilities (figure c)

Exact marginals for the mobile-phone model, all 13 verified against exhaustive enumeration in `tests/test_encoding.py`:

| feature | P | feature | P | feature | P |
|---|---|---|---|---|---|
| MobilePhone | 1.000 | Screen | 1.000 | Camera | 0.286 |
| Calls | 1.000 | BasicScreen | 0.143 | MP3 | 0.500 |
| Basic | 0.500 | ColorScreen | 0.286 | Radio | 0.500 |
| Video | 0.500 | HighResolution | 0.571 | | |
| GPS | 0.429 | Media | 0.821 | | |

![feature probabilities](results/feature_probabilities.png)

`MobilePhone`, `Calls` and `Screen` are **core features** (P = 1); there are no dead features (no P = 0). The cross-tree constraints are visible: `HighResolution` is pulled up to 0.571 (above the 1/3 an unconstrained 3-way xor would give) because `Camera requires HighResolution`, and `BasicScreen` is pushed down to 0.143 because `GPS excludes BasicScreen`. All 13 marginals reuse the single contraction path and cost ~1 ms each.

## 6. Discussion & limitations

**Contraction cost is governed by treewidth, and feature models have almost none.** The contraction width of this encoding is (up to the quality of the heuristic) the treewidth of the CNF's incidence hypergraph. A feature model's backbone is a *tree*, so without cross-tree constraints the treewidth is bounded by the largest group size; our generator's random recursive tree gives widths of 3–6 at any size up to 120 features, and the textbook models sit at 4–5. That is why contraction time grew only 4.6× while the models grew 9×, and why the counts (up to 5·10^12 products) are obtained in milliseconds. It is also why this is *not* an advantage: the same structure is what makes component-caching DPLL trivial on these instances. Cross-tree constraints are the only thing that couples distant subtrees, and Section 5.4 quantifies the crossover: below ρ ≈ 0.2 (the realistic range) they are free; above ρ ≈ 0.8 the width doubles per doubling of ρ and the method walks into a memory wall at ρ = 3.2, where DPLL is still at 1 ms.

**Comparison with what real counters do.** sharpSAT/Cachet-style counters are #DPLL with component caching — exactly our baseline, plus clause learning and better decision heuristics. d4 and BDD/d-DNNF counters instead *compile* the formula once into a decomposable circuit and then answer all counting and marginal queries in time linear in the compiled size. That compiled representation is the honest competitor to our reusable contraction path: both pay a one-off structural cost and then answer many queries cheaply. Our numbers say the tensor network's one-off cost is badly allocated — 5 s of path search to enable 1 ms of contraction — whereas compilation pays off because the queries are many. On industrial models, Sundermann et al. (VaMoS 2020) found the ranking between #SAT solvers to be model-dependent; our experiment adds that for *tree-structured, weakly-coupled* models the contraction route is correct, elegant and uncompetitive.

**Where the tensor network could still win.** (i) Weighted/probabilistic counting over arbitrary semirings, where the same contraction computes expectations that DPLL would need a different algorithm for (arXiv:2205.03718). (ii) Amortisation: the path is reused by every marginal, so a full commonality analysis of an *n*-feature model costs one path search plus n contractions — at 120 features that is 5 s + 0.5 s, and the amortised cost would keep falling for models where contraction is the expensive part. (iii) Instances with genuinely high but *bounded* treewidth where DPLL's caching thrashes; we did not find such instances in the feature-model family, and constructing them is future work.

**Honest limitations.**
- *The path search is a time-budgeted stochastic heuristic.* Widths and FLOPs are therefore not bit-reproducible across runs or hardware: we observed ±1–3 in width on the same instance, and in one run at `--max-width 28` a ρ = 3.2 instance found width 27 and contracted in 21 s with 3.5 GB peak RSS instead of being skipped. Counts are exact and fully deterministic; only the *cost* metrics fluctuate.
- *No kahypar.* The recommended hypergraph partitioner is not installed, so cotengra falls back to its `labels` partitioner. Better paths (especially near the guard) are likely available.
- *The DPLL cap of 50 variables* leaves `agreement: null` for the 80- and 120-feature instances in the main run; the supplementary `--dpll-max-vars 200` run closes that gap (30/30) and is kept in `results/dpll-crosscheck/`.
- *Synthetic models.* The random generator produces a random recursive tree, which is shallower and lower-width than real feature models; and real industrial models have structured, clustered cross-tree constraints rather than uniformly random ones. Running this harness on SPLOT/FeatureIDE DIMACS exports (`read_dimacs` is implemented and round-trip-tested) is the obvious next step, and is where the comparison against d4/sharpSAT would become meaningful.
- *float64.* Counts above ~10^15 are accurate only to ~15 significant digits; `exact_count` is emitted only below 10^13, where rounding is provably safe and was verified against DPLL.
- *"Quantum-inspired" is a statement about the toolchain, not the computation.* quimb and cotengra were built to simulate quantum circuits, and the hyper-optimised contraction-order search is a genuine transfer from that community. But this experiment contains no qubits, no superposition, no shots and no quantum backend; it is dense linear algebra on a hypergraph. No quantum advantage is claimed, observed, or possible here.

**Bug found while building this.** The first implementation materialised each variable's copy tensor as a dense rank-*d* array (*d* = number of occurrences). For a 12-variable random 3-CNF that produced rank-23 tensors, contraction widths of 49–60 and an out-of-memory kill — for a formula brute force settles in under a millisecond. Representing the copy tensors as hyper-edges instead (Section 2) brought the same instances to width 5–10. The lesson generalises: in a CNF tensor network the copy tensors must never be built.

## 7. Reproduce

```
cd experiments/12-tn-sat-counting
uv sync
uv run pytest -q                 # 11 tests, ~27 s: exact counts vs brute force, marginals, DIMACS round-trip
uv run python run.py --quick     # 3 textbook + 2 random 30-feature + short CTC sweep, ~13 s
uv run python run.py             # full table above, 223 s
```

Useful flags: `--opt-time` (cotengra budget per instance, default 5 s), `--max-width` (contraction guard, default 26), `--dpll-max-vars` (baseline cap, default 50), `--ctc-extended` (extra CTC ratios), `--seed`, `--out`.

Outputs in `results/`: `results.json` (config, summary metrics, all 42 per-instance rows), `run.log`, `time_vs_features.png`, `width_flops_vs_ctc.png`, `width_flops_vs_ctc_extended.png`, `feature_probabilities.png`, and `dpll-crosscheck/results.json` for the supplementary run
(`uv run python run.py --dpll-max-vars 200 --ctc-extended "" --out results/dpll-crosscheck`).

## References

- Benavides, Segura, Ruiz-Cortés. Automated analysis of feature models 20 years later: a literature review. Information Systems 35(6), 615–636, 2010.
- Thüm, Apel, Kästner, Schaefer, Saake. A classification and survey of analysis strategies for software product lines. ACM Computing Surveys 46(1), 2014.
- Sundermann, Thüm, Schaefer. Evaluating #SAT solvers on industrial feature models. VaMoS 2020.
- Kourtis, Chamon, Mucciolo, Ruckenstein. Fast counting with tensor networks. arXiv:1805.00475.
- Dudek, Dueñas-Osorio, Vardi. Efficient contraction of large tensor networks for weighted model counting through graph decompositions. arXiv:1908.04381.
- Liu, Gao, Cain, Lukin, Wang. Computing solution space properties of combinatorial optimization problems via generic tensor networks. arXiv:2205.03718.
- Gray, Kourtis. Hyper-optimized tensor network contraction. arXiv:2002.01935.
- arXiv:2008.06888 — tensor-network contraction at scale (cited as a pointer; not re-verified offline).
- arXiv:2405.09005 — contraction-order search (cited as a pointer; not re-verified offline).
- Lopez-Herrejon, Batory. A standard problem for evaluating product-line methodologies (Graph Product Line). GCSE 2001.
- Kang, Cohen, Hess, Novak, Peterson. Feature-Oriented Domain Analysis (FODA) feasibility study. SEI CMU/SEI-90-TR-21, 1990.
- Apel, Batory, Kästner, Saake. Feature-Oriented Software Product Lines. Springer, 2013.
