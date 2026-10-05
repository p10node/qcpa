# Fuzzing seed-corpus minimisation as weighted set cover: afl-cmin against exact, greedy and QUBO solvers (simulated bifurcation, annealing, QAOA) on real edge coverage, and whether "fair sampling" of minimum corpora has anything to sample

**Abstract.** Before a fuzzing campaign the seed corpus is minimised: keep the fewest (or smallest) inputs that still exercise every coverage edge the full corpus exercises. This is weighted set cover; AFL's `afl-cmin` solves it with a per-edge smallest-file heuristic, OptiMin (ISSTA 2021) solves it exactly with MaxSAT, and the quantum literature encodes the related test-minimisation problem as a QUBO. We trace real edge coverage (`sys.settrace`, AFL-style edge tuples) of six pure-Python standard-library parsers (`tomllib`, `configparser`, `html.parser`, `re`, `email`, `urllib.parse`) over corpora of 300–100 000 AFL-style mutated seeds and compare afl-cmin, Chvátal greedy, an exact ILP, and two QUBO encodings (the literature's exactly-one penalty and Lucas's slack-bit at-least-one encoding) solved by discrete simulated bifurcation, simulated annealing and QAOA (≤ 20 qubits), after the standard set-cover reductions (essential seeds, dominated edges, dominated seeds). We enumerate every minimum corpus and test whether SB and SA sample them uniformly, and whether the minimum corpora differ enough in diversity for a "pick the most diverse minimum" step to matter. The standard reductions solve the problem almost by themselves: on 18 corpora the forced (essential) seeds are 74 % of the optimum, half of the cores are empty, and the exact ILP takes 0.12 s on average (0.5–1.2 s at N = 10 000 and 16–26 s at N = 100 000, after a reduction that first collapses identical coverage sets and takes 0.01–2 s and 0.2–65 s respectively). afl-cmin returns corpora 1.30× the minimum count on average (up to 3× on `html.parser`, 5× at N = 100 000), greedy 1.06×; on the bytes objective afl-cmin is within 4 % and greedy within 12 %. The slack encoding needs 4 679 qubits before reduction and 70 after; the exactly-one encoding's global minimiser is not a cover on 25 % of audited cores and can never reach the optimum when an edge must be covered twice. On the cores, simulated bifurcation and annealing reach 0.86–0.94 of the optimum after repair (optimal on 44–56 %), QAOA at ≤ 20 qubits returns the optimum only where the core has ≤ 11 seeds. Where 2–41 minimum corpora exist, SB and SA that reach them sample them uniformly (normalised entropy ≥ 0.99), but the optima differ in diversity by ≤ 0.01 Jaccard and ≤ 20 % bytes — there is nothing worth choosing between them — and at K = 41 neither sampler hits any optimum in 500 samples.

## 1. Background & gap

Corpus minimisation is the first step of every fuzzing campaign: AFL/AFL++ ship `afl-cmin` (for every edge tuple keep the smallest input that exercises it, then walk the tuples and add an input whenever its tuple is still uncovered), libFuzzer has `-merge`, and MoonLight/OptiMin (Herrera, Payer, Hosking, "Seed selection for successful fuzzing", ISSTA 2021) showed that the problem is exactly weighted set cover, that afl-cmin's corpora are far from minimum, and that MaxSAT solves the exact problem in seconds after standard reductions. On the quantum side, test-suite minimisation — the same set-cover structure over requirements — has been encoded as a QUBO for annealers and QAOA (arXiv:2308.05505; SelectQA arXiv:2411.15963; BootQA arXiv:2504.18955; experiment 02 in this repository), with two recurring features: the coverage constraint is written as a squared "exactly-one" penalty, and the instance is fed to the sampler without preprocessing. Simulated bifurcation (Goto et al., Sci. Adv. 2019, 2021) is the quantum-inspired sampler that scales to 10⁴ variables and is regularly proposed for such QUBOs (arXiv:2604.01050).

Nobody has put the two together on fuzzing data: real edge-coverage bitmaps, afl-cmin as the baseline the tool would replace, an exact optimum to score against, and the question the catalog entry (docs/03 #3) actually raised — whether "fair sampling" of the many equally small corpora yields something (a more diverse corpus) that greedy or exact minimisation cannot.

## 2. Problem formulation

**Instance.** Seeds i = 1…N with sizes w_i (bytes, ≥ 1) and edge sets S_i ⊆ U (U = every edge exercised by the corpus). Coverage matrix A ∈ {0,1}^{E×N}. Minimise |X| (afl-cmin's objective) or Σ_{i∈X} w_i subject to ⋃_{i∈X} S_i = U.

**Coverage** (`tracer.py`). `sys.settrace` line events inside the target modules' source files give AFL-style edge tuples (code object, previous line, line) — the exact edges rather than AFL's hashed bitmap. `lru_cache`s and `re`'s pattern cache are cleared before every run so coverage does not depend on execution order (it did: `tomllib._re.cached_tz`). Seeds are grown by an AFL-like loop from 3–5 valid inputs per target: havoc mutations (bit flips, interesting bytes, block delete/duplicate, dictionary-token insert/overwrite, splice, random insert, truncate), with the queue favouring coverage-increasing children; every mutant is kept, as a fuzzer's queue directory would.

**Reductions** (`instance.py:reduce_instance`; the same rules OptiMin applies): identical coverage sets are first collapsed to one representative (the lightest in the weighted case) — a fuzzing queue has far fewer distinct edge sets than inputs (292–4 263 of 10 000, 1 216–23 232 of 100 000), and this is what keeps the quadratic dominance passes affordable; then an edge with a single coverer forces that seed (and removes every edge the seed covers); an edge whose coverer set contains another edge's coverer set is implied and dropped; a seed whose edge set is contained in another's (and is not lighter, in the weighted case) is dominated and dropped; seeds covering no remaining edge are dropped; iterate to a fixpoint. The result is the *core*: the forced seeds plus a residual set-cover instance whose optimal covers, plus the forced seeds, are exactly the optimal covers of the original.

**QUBO encodings** (`qubo_model.py`), on the core, λ = max w + 1:

- exactly-one (literature): E = Σ_i w_i x_i + λ Σ_e (1 − Σ_{i∈cov(e)} x_i)²; N qubits; zero penalty only when every edge is covered by exactly one selected seed.
- slack (Lucas 2014 §5.1): E = Σ_i w_i x_i + λ Σ_e (Σ_{i∈cov(e)} x_i − 1 − Σ_b 2^b y_{e,b})², with ⌈log₂ m_e⌉ slack bits per edge (m_e = number of coverers); N + Σ_e ⌈log₂ m_e⌉ qubits; zero penalty for every cover.

**Solvers.** afl-cmin (`solvers.py:afl_cmin`, smallest file per tuple, tuples walked rarest-first); Chvátal greedy (best new-edges-per-weight seed until covered); exact ILP (HiGHS via `scipy.optimize.milp`, on the full instance and on the core); enumeration of all minimum corpora by repeated ILP with no-good cuts (≤ 100); discrete simulated bifurcation (`sb_minimize`: Goto 2021 dSB, 64 trajectories × 1 000 steps, local fields through an ancilla spin); simulated annealing (dwave-neal, 100 reads); QAOA (p ≤ 2, ≤ 20 qubits, uniform and greedy-warm-started, 2 000 shots). QUBO samples are decoded, checked for coverage, and repaired (greedy completion + removal of redundant seeds); both raw and repaired quality are reported. Audit (≤ 22 qubits): the full 2ⁿ diagonal — is the global minimiser a cover, is it optimal, and is the minimum energy over covers equal to the optimum (it cannot be for exactly-one when some edge must be covered twice).

**Fair sampling** (`run.py:fairness`). For cores with 2 ≤ K ≤ 100 minimum corpora: 500 SB trajectories and 500 SA reads on the slack QUBO; hit counts per optimum; normalised entropy H/ln K and total-variation distance from uniform over the optima that were hit; spread of diversity (mean pairwise Jaccard distance between the selected seeds' edge sets, total bytes, mean coverage multiplicity) across the K optima; whether greedy's and afl-cmin's corpora are among them.

## 3. Method

Six targets × corpus sizes N ∈ {300, 1 000, 3 000} (18 instances) for the count and the bytes objective; N = 10 000 (six targets) and N = 100 000 (`html.parser`, `re`, `urllib.parse`) for the classical solvers and the reductions only. Every quantity is OPT / method on the real objective (1 = optimal). All randomness is seeded; the full run and `--quick` (N = 300 only) are reproducible from `run.py`.

## 4. Experimental setup

| item | value |
|---|---|
| targets | `tomllib`, `configparser`, `html.parser`, `re` (parser + compiler), `email` (feedparser + header parser), `urllib.parse` (+ `ipaddress`) — CPython 3.13 pure-Python modules |
| corpora | 3–5 valid seeds per target grown by havoc mutation to N ∈ {300, 1 000, 3 000, 10 000, 100 000}; edge tuples = (code object, prev line, line) |
| objectives | count (afl-cmin's) and bytes |
| QUBO | exactly-one and slack encodings on the core, λ = max w + 1; SB dSB 64 × 1 000, SA 100 reads, QAOA p ≤ 2 (≤ 20 qubits, COBYLA ≤ 60, 2 000 shots); skipped above 1 500 qubits |
| exact | HiGHS ILP, 60 s limit; optima enumeration ≤ 100 |
| fairness | 500 SB trajectories / 500 SA reads on cores with 2–100 optima |
| seed / backend | 0 / aer |
| hardware | Apple Silicon laptop, Python 3.13; `--quick` ≈ 8 s, full run 466 s |

## 5. Results

All numbers from `results/results.json` (seed 0, full run 466 s). Ratios are OPT / method (1 = optimal) on the real objective; CIs are bootstrap 95 %.

### 5.1 What the classical solvers do (18 corpora: 6 targets × N ∈ {300, 1 000, 3 000})

| objective | afl-cmin | greedy | exact ILP |
|---|---|---|---|
| count | 0.767 [0.670, 0.858], optimal on 17 %, worst 0.33, 2.4 ms | 0.939 [0.906, 0.968], optimal on 44 %, worst 0.78, 12.4 ms | optimal, 0.13 s mean / 0.50 s max |
| bytes | 0.958 [0.935, 0.977], optimal on 17 %, worst 0.81 | 0.880 [0.850, 0.908], never optimal, worst 0.74 | optimal, 0.13 s mean |

afl-cmin optimises neither objective; its per-tuple smallest-file rule makes it a near-optimal *byte* minimiser and a poor *count* minimiser (`html.parser` N = 3 000: 24 seeds vs 8 optimal; N = 10 000: 26 vs 7). Greedy is the opposite. At N = 10 000 the exact ILP takes 0.5–1.2 s per target after a 0.01–2.2 s reduction (`re`: 1 136 edges, 3 882 distinct coverage sets); at N = 100 000 it takes 16–26 s after a 0.2–65 s reduction (§5.5).

### 5.2 The reductions are the algorithm

| statistic (count objective) | value |
|---|---|
| forced seeds / optimum | 0.74 |
| empty core (reductions solve the instance) | 9 / 18 corpora |
| core size, mean / max | 36.5 / 342 seeds, 8.9 edges |
| core optimum + forced = full optimum | 18 / 18 |
| slack-encoding qubits, unreduced → core | 4 679 → 70 (mean); N = 10 000: 13 000–19 800 → 0–898; N = 100 000: 104 000–114 000 → 0–3 141 |
| exactly-one qubits, core | 36 (mean) |
| minimum corpora per instance (K), mean / max | 19.9 / 100+ (degenerate on 39 %) |

Only `html.parser` (no forced seeds; `_markupbase`'s many small branches give every input alternatives) and `urllib.parse` keep large cores; `tomllib`, `configparser`, `re` and `email` are decided by essential seeds.

### 5.3 QUBO encodings on the cores (count objective; 9 non-empty cores)

| encoding | qubits mean / max | SB raw cover | SB ratio (repaired) | SB optimal | SA raw cover | SA ratio (repaired) | SA optimal | audit (≤ 22 qubits) |
|---|---|---|---|---|---|---|---|---|
| exactly-one | 73 / 342 | 33 % | 0.941 | 44 % | 33 % | 0.937 | 56 % | argmin is a cover 3/4; min energy over covers > OPT on 1/4 |
| slack | 141 / 563 | 100 % | 0.864 | 44 % | 100 % | 0.898 | 56 % | argmin cover and optimal 3/3; energy = objective |

Raw (pre-repair) quality: SB 0.33 / 0.65, SA 0.33 / 0.72 (exactly-one / slack); on the three `html.parser` cores (69–342 seeds) neither sampler finds a cover under exactly-one and both are 0.62–0.83 under slack after repair, while the ILP solves the same cores in ≤ 0.4 s. Under exactly-one only 29 % of SB trajectories end on a cover (85 % under slack, 23 % on an optimum). The audit shows the exactly-one artefact directly: on `urllib.parse` N = 300 (3-seed core) the global minimiser is not a cover and the minimum energy over covers exceeds the optimum — the encoding penalises the double coverage every cover must have.

QAOA (p ≤ 2, ≤ 20 qubits; 4 exactly-one and 3 slack cores of 3–11 seeds): repaired ratio 1.00 everywhere; P(sample feasible) 0.33–0.49 from |+⟩ and 0.64–0.67 warm-started (exactly-one), 0.76–0.84 and 0.88–0.89 (slack); P(sample optimal) up to 0.88 with the slack encoding and a greedy warm start on the 4-seed cores. Bytes objective (11–12 qubits): ratio 0.97–0.99, P(optimal) ≤ 0.21.

### 5.4 Fair sampling of minimum corpora

| instance (count) | K | SB: optimal hits / 500, optima seen, H/ln K | SA: same | Jaccard spread across optima | bytes spread | greedy optimal? |
|---|---|---|---|---|---|---|
| `urllib.parse` N = 300 | 3 | 435, 3, 0.998 | 455, 3, 0.999 | 0.630–0.636 | 508–522 | no |
| `re` N = 3 000 | 2 | 325, 2, 1.000 | 414, 2, 1.000 | 0.574–0.575 | 2 865–2 879 | yes |
| `email` N = 3 000 | 2 | 338, 2, 0.999 | 423, 2, 0.990 | 0.395–0.395 | 1 393–1 417 | yes |
| `urllib.parse` N = 3 000 | 41 | 0, 0, — | 0, 0, — | 0.646–0.655 | 504–603 | no |

Where the samplers reach the optima they are fair (entropy ≥ 0.99 of uniform, total variation ≤ 0.03), consistent with SB/SA being unbiased on degenerate ground states at this size; but the K minimum corpora are near-identical in diversity (Jaccard spread ≤ 0.01; the bytes spread of ≤ 20 % is captured by the bytes objective directly), and on the one instance with many optima (K = 41, 82 qubits) neither sampler produced a single optimal corpus in 500 samples. The bytes objective has ≤ 6 optima (28 % degenerate) and no sampler hit any of them. afl-cmin's corpus is never a minimum corpus.

### 5.5 Scaling (N = 10 000 and 100 000; classical solvers and reductions only)

N = 10 000, six targets:

| target | E | distinct coverage sets | OPT | afl-cmin | greedy | exact ILP | reduction | core seeds / edges | slack qubits unreduced → core |
|---|---|---|---|---|---|---|---|---|---|
| tomllib | 435 | 292 | 24 | 29 (12 ms) | 25 (79 ms) | 0.51 s | 0.01 s | 9 / 8 | 13 544 → 19 |
| configparser | 353 | 288 | 9 | 17 (9 ms) | 11 (26 ms) | 0.77 s | 0.02 s | 0 / 0 | 13 460 → 0 |
| html.parser | 288 | 4 263 | 7 | 26 (10 ms) | 9 (17 ms) | 1.21 s | 0.78 s | 625 / 39 | 13 233 → 898 |
| re | 1 136 | 3 882 | 56 | 81 (30 ms) | 61 (495 ms) | 0.88 s | 2.24 s | 221 / 70 | 19 756 → 438 |
| email | 465 | 288 | 9 | 12 (12 ms) | 9 (29 ms) | 1.15 s | 0.04 s | 0 / 0 | 14 504 → 0 |
| urllib.parse | 389 | 663 | 23 | 29 (11 ms) | 24 (73 ms) | 1.16 s | 0.03 s | 14 / 9 | 13 993 → 31 |

N = 100 000, the three targets whose cores at N = 10 000 held more than ten seeds (corpus generation 22–38 s each; `configparser` and `email` have empty cores and `tomllib` a 9-seed core already at 10 000):

| target | E | distinct coverage sets | OPT | afl-cmin | greedy | exact ILP | reduction | core seeds / edges | slack qubits unreduced → core |
|---|---|---|---|---|---|---|---|---|---|
| html.parser | 287 | 18 679 | 6 | 30 (100 ms) | 8 (155 ms) | 16.0 s | 11.3 s | 2 729 / 45 | 103 996 → 3 141 |
| re | 1 298 | 23 232 | 79 | 112 (372 ms) | 88 (11.5 s) | 17.5 s | 64.7 s | 0 / 0 | 113 999 → 0 |
| urllib.parse | 386 | 1 216 | 21 | 33 (112 ms) | 22 (585 ms) | 26.0 s | 0.19 s | 78 / 24 | 104 821 → 169 |

Every core optimum plus the forced seeds equals the full-instance optimum (9 / 9). Two things change between 10⁴ and 10⁵ inputs. The reduction is dominated by the number of *distinct* coverage sets, not by N: step (0) collapses 100 000 inputs to 1 216 (`urllib.parse`), 18 679 (`html.parser`) or 23 232 (`re`) columns, and the O(D²) seed-dominance pass on those is what costs 65 s on `re`, where it then forces all 79 seeds of the optimum and leaves nothing for a solver. And afl-cmin's count gap widens: 30 seeds against 6 optimal on `html.parser` (5×) and 112 against 79 on `re`, while greedy stays within 1.3× and the ILP on the full 100 000-column instance still finishes in 16–26 s. The slack QUBO would need 104 000–114 000 qubits unreduced and 0–3 141 after reduction, the latter on a core (`html.parser`, 2 729 seeds × 45 edges) whose exact solution takes 0.13 s.

Figures: `results/corpus_size.png` (afl-cmin / greedy / exact per corpus), `results/qubits_vs_N.png` (slack qubits before and after reduction), `results/fair_sampling.png` (hit distributions over the optima).

## 6. Discussion & limitations

1. **The set-cover reductions, not the solver, are the story.** Three-quarters of every minimum corpus is forced by edges that a single seed reaches; nine of eighteen corpora are solved outright, and the rest leave cores of ≤ 342 seeds and ≤ 37 edges that HiGHS solves in well under a second. This is the OptiMin observation reproduced on Python edge coverage, and it removes the premise of a QUBO formulation: 4 700–19 800 qubits before reduction at N ≤ 10 000 and 104 000–114 000 at N = 100 000, 0–900 and 0–3 141 after, on instances that are then trivial for an exact solver.
2. **afl-cmin's objective mismatch.** afl-cmin is a byte minimiser in disguise (within 4 % of the byte optimum) and a poor count minimiser (1.3× on average, 3× on `html.parser`, 5× at N = 100 000). Which objective a fuzzer wants is a real question (fewer files = fewer executions per cycle; fewer bytes = faster executions), and the answer changes the ranking of the classical tools before any quantum method enters.
3. **The exactly-one encoding fails for the reason found in experiment 02.** Whenever the minimum corpus must cover some edge twice — which is the generic case, since seeds overlap — the squared penalty prices the optimum above an infeasible assignment; the audit confirms it on real cores. The slack encoding is faithful (energy = objective on every cover, argmin optimal on every audited core) at 2–3× the qubits; SB and SA then find covers 100 % of the time but reach the optimum on fewer than half of the cores, and never on the `html.parser` cores.
4. **"Fair sampling for diversity" has no object.** Minimum corpora of the same size differ by ≤ 0.01 in pairwise-Jaccard diversity; the only measurable difference is bytes, which is a different objective, not a tie-break. Fairness of SB/SA where they reach the optima is real (entropy ≥ 0.99) but moot; and with K = 41 optima at 82 qubits they reached none.
5. **Limitations.** Pure-Python targets with line-transition edges (no hash collisions, no counts) and havoc-mutated corpora from a handful of seeds; real AFL queues have 10⁴–10⁶ inputs and 10⁴–10⁵ hashed edges, which changes the reduction cost (O(E² + D²) for D distinct coverage sets once identical columns are collapsed: 0.01–2 s at N = 10 000 and 0.2–65 s at N = 100 000, where `re` has D = 23 232) but, per OptiMin, not the qualitative picture. SB uses one parameter setting (dSB, 64 × 1 000, c₀ from the RMS coupling); SA 100 reads; a tuned sampler might close the gap on the cores, but it would be closing a gap to a 0.4 s ILP.

## 7. Reproduce

```
cd experiments/27-fuzz-corpus-minimization
uv sync
uv run pytest -q            # 6 tests, < 1 s
uv run python run.py --quick   # N = 300, ≈ 8 s
uv run python run.py           # full, ≈ 8 min
```

Outputs `results/results.json`, `results/corpus_size.png`, `results/qubits_vs_N.png`, `results/fair_sampling.png`, `results/run.log`. Coverage is traced from the installed CPython 3.13 standard library; other CPython versions give different edge sets and slightly different numbers.

## References

- Zalewski, M. AFL `afl-cmin` (2013–); AFL++ `afl-cmin.bash`.
- Herrera, A., Payer, M., Hosking, A. "Seed selection for successful fuzzing" (OptiMin / MoonLight), ISSTA 2021.
- Chvátal, V. "A greedy heuristic for the set-covering problem", Math. Oper. Res. 4 (1979).
- Lucas, A. "Ising formulations of many NP problems", Front. Phys. 2 (2014), arXiv:1302.5843 §5.1.
- arXiv:2308.05505 (test-suite minimisation as QUBO); arXiv:2411.15963 (SelectQA); arXiv:2504.18955 (BootQA).
- Goto, H., Tatsumura, K., Dixon, A. R. "Combinatorial optimization by simulating adiabatic bifurcations in nonlinear Hamiltonian systems", Sci. Adv. 5 (2019); Goto, H. et al. "High-performance combinatorial optimization based on classical mechanics", Sci. Adv. 7 (2021), arXiv:2010.11574.
- arXiv:2604.01050 (simulated bifurcation vs quantum annealing).
- Egger, D. J., Mareček, J., Woerner, S. "Warm-starting quantum optimization", Quantum 5, 479 (2021).
- Experiment 02 of this repository (the exactly-one coverage penalty is infeasible on 19/20 suites).
