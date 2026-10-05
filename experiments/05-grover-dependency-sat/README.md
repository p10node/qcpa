# Grover search for package-dependency resolution: an exact oracle, a 24-qubit ceiling, and an honest accounting against PubGrub-style SAT

**Abstract.** Package version resolution (npm, pip, Cargo, Dart's PubGrub) is NP-complete and is in practice compiled to CNF and handed to a CDCL SAT solver. We compile the same three constraint families — exactly-one-version, dependency implication, pairwise conflict — into a reversible CNF phase oracle and run textbook Grover search on it, exactly (statevector), on 21 instances with 6–12 version variables. The oracle is verified basis state by basis state: it flips the phase of *exactly* the satisfying assignments and returns every ancilla to |0⟩, and the measured success probability matches sin²((2k+1)θ) to 1.3 × 10⁻¹⁵ across all 16 simulated instances. The interesting numbers are the costs. The oracle needs one clause-flag ancilla per CNF clause, so the qubit budget is n_vars + n_clauses + O(1) ≈ 2·n_vars + 3; all five 12-variable instances need 28 qubits and are therefore skipped under a 24-qubit cap. Measured in the one currency both algorithms share — clause evaluations — Grover already *loses* to a 60-line DPLL at n = 10 (192 vs 123) and loses by 3.3× at n = 12, while `pysat`/Glucose4 solves every instance in 0.05–0.66 ms. Extrapolating the construction to a 200-variable lockfile gives 739 logical qubits, 2.3 × 10⁴ T gates per iteration and 1.4 × 10³⁰ iterations, i.e. ≈ 3 × 10³⁴ T gates: a quadratic speedup over brute force that is still astronomically worse than the solver that ships in your package manager.

## 1. Background & gap

Dependency resolution with version ranges is NP-complete (Mancinelli et al., EDOS, ASE 2006), and every serious modern resolver is either a SAT solver (libsolv/`zypper`, `conda`) or a specialised CDCL-flavoured algorithm (PubGrub, used by Dart `pub`, `uv` and Poetry). That makes it a tempting, genuinely industrial target for Grover search — and it is almost entirely unexamined in the quantum literature, which benchmarks SAT on random uniform 3-SAT rather than on the structured, heavily-unit-propagated instances that real lockfiles produce.

What exists:

- **Structure-aware SAT compilation for quantum optimisation.** SAQC (Schnittka, Raju, Kole, Drechsler, arXiv:2609.05737) keeps Boolean structure in a SAT intermediate representation through compilation instead of flattening to a QUBO, which is exactly the argument for a clause-level oracle rather than a penalty Hamiltonian.
- **Grover-QAOA hybrids for 3-SAT.** Zhang et al. (arXiv:2402.02585) show a quadratic speedup over random sampling, fair sampling, and parameter clustering for Grover-QAOA on 3-SAT — over random sampling, not over a SAT solver.
- **Hybrid classical/quantum K-SAT with reduced qubit counts.** Huang, Qiu, Luo, Mateus (arXiv:2604.14057) give a distributed quantum–classical hybrid for K-SAT that splits the formula classically (DPLL-style) and Grovers the pieces, explicitly to cut the qubit requirement; the same qubit-per-clause pressure we measure here is their motivation.
- **Problem-specific state preparation for Grover Adaptive Search** (Hess et al., arXiv:2602.08418) — restricting the search space before amplification, the obvious antidote to the k ∝ √(2^n/M) blow-up we observe.
- **PubGrub** (Weizenbaum, 2018) — the version-solving algorithm whose constraint shapes we encode; it is a CDCL variant specialised to the "exactly one version per package" structure.

Gap addressed here: nobody has taken the *actual* encoding a package manager uses, built the reversible oracle for it, and reported the full resource ledger — qubits, Toffolis, T-count, depth, iterations — side by side with the classical solvers the encoding was written for, on the same instances. This experiment does exactly that, and deliberately reports the cost in a unit that is meaningful for both sides (clause evaluations) rather than in "oracle calls", which flatters the quantum side by hiding the oracle's internals.

## 2. Problem formulation

**Variables.** One Boolean per (package, version): x_{p,v} = "version v of package p is installed". With package p offering V_p versions, n_vars = Σ_p V_p. Bitstrings are qcore-ordered: bit q is the value of variable q.

**Clauses** (`src/grover_deps/deps.py: DependencyProblem.to_cnf`):

| type | CNF | meaning |
|---|---|---|
| (i-a) at-least-one | ⋁_v x_{p,v} | package p must be installed |
| (i-b) at-most-one | ¬x_{p,v₁} ∨ ¬x_{p,v₂} for all v₁ < v₂ | one version at a time |
| (ii) dependency | ¬x_{p,v} ∨ ⋁_{w ∈ R} x_{q,w} | p@v requires q in range R (R = ∅ ⟹ unit clause ¬x_{p,v}) |
| (iii) conflict | ¬x_{p,v} ∨ ¬x_{q,w} | p@v is incompatible with q@w |

(i-a) + (i-b) is the standard exactly-one encoding; (ii) is the range-to-disjunction compilation every resolver performs; (iii) is an explicit incompatibility. A satisfying assignment is a valid lockfile. Real resolvers add clause types for "no version satisfies this range", yanked releases and pre-release gating; those are out of scope.

**The hand-written example** (`deps.realistic_example`, the classic diamond-with-a-conflict):

```
app     1.0            depends on  web  in {1.x, 2.x}
web     1.x, 2.x       web 2.x     depends on  json in {2.x}
json    1.x, 2.x
plugin  1.0            depends on  json in {1.x}
```

Variables x₁…x₆ = `app=1.0, web=1.x, web=2.x, json=1.x, json=2.x, plugin=1.0`; 9 clauses:

```
(x1)                    install >=1 version of app
(-x1 v x2 v x3)         app=1.0 -> web in {1.x, 2.x}
(x2 v x3)               install >=1 version of web
(-x2 v -x3)             not both web=1.x and web=2.x
(-x3 v x5)              web=2.x -> json in {2.x}
(x4 v x5)               install >=1 version of json
(-x4 v -x5)             not both json=1.x and json=2.x
(x6)                    install >=1 version of plugin
(-x6 v x4)              plugin=1.0 -> json in {1.x}
```

M = 1: the unique resolution is `app=1.0, web=1.x, json=1.x, plugin=1.0` (1,1,0,1,0,1). `web=2.x` would force `json=2.x`, contradicting `plugin`'s requirement of `json=1.x` — the backjump that PubGrub reports as "because plugin 1.0 depends on json <2, web >=2 is forbidden". `tests/test_oracle.py` asserts that `pysat`, DPLL, brute force and the Grover oracle all agree on this instance.

**Generated instances** (`deps.sized_instance`) hit a target n_vars exactly with the same four shapes a lockfile contains: a `root` package whose versions each pin a different `dep` version (type ii on every branch), a `confA`/`confB` pair joined by a conflict clause (type iii), `free` packages with two equally acceptable versions (the loose transitive dependencies that make M > 1), and single-version `pin` packages (unit clauses). M = root_versions × 2^(#free). The seed varies variable order, which root version pins which dep version, which `confA` version carries the conflict, and (for n ≤ 8) whether root has 2 or 3 versions.

## 3. Method

**Phase oracle** (`src/grover_deps/oracle.py`). Register layout: `n_vars` variable qubits, an accumulator of C−1 qubits, one reused clause-flag `temp` qubit, `max_clause_len − 2` ladder-scratch qubits, and one output qubit.

1. *Clause flag.* For clause c: `x` on every positively-occurring variable, then a multi-controlled X (V-chain ccx ladder, `mcx_ladder`) from all of c's variables onto the flag qubit, then `x` on the flag, then undo the variable `x`s. The flag is now 1 iff c is **satisfied** (the MCX fires precisely when every literal is false, i.e. the clause is violated; the trailing `x` inverts it). Variable qubits are untouched.
2. *AND ladder.* acc₀ = flag(c₀); acc_j = acc_{j−1} ∧ flag(c_j) for j = 1…C−2, where flag(c_j) is computed into `temp`, folded with one `ccx`, and immediately uncomputed — so one temp qubit serves every clause, at the price of recomputing each flag once more during the reverse pass.
3. *Phase kickback.* The output qubit is prepared in |−⟩ (`x` then `h`) once, before the iterations. The last fold `ccx(acc_{C−2}, flag(c_{C−1}), output)` therefore applies (−1)^f(x) instead of writing a bit.
4. *Uncompute.* Every gate used to build ancilla state (`x`, `cx`, `ccx`) is self-inverse, so uncomputation is implemented generically: record the `Gate` objects emitted by a forward block and replay them in reverse. All ancillas return to |0⟩ exactly.

Qubit budget: **N = n_vars + max(C − 1 + 1 + (L−2), n_vars − 3) + 1**, with C clauses of maximum length L. For these instances C ≈ n_vars, so N ≈ 2·n_vars + 3.

**Diffusion.** H^⊗n X^⊗n · (multi-controlled Z) · X^⊗n H^⊗n on the variable qubits; the MCZ is H–MCX–H with the same V-chain ladder, borrowing n_vars − 3 already-cleared pool qubits (hence the `max(..., n_vars − 3)` term above).

**Iteration counts.** θ = arcsin√(M/2ⁿ); k_opt = round(π/(4θ) − ½); theory curve P(k) = sin²((2k+1)θ). With M unknown, BBHT (Boyer–Brassard–Høyer–Tapp 1998) exponential search: m ← 1; pick j uniform in [0, m); run j iterations; measure; check classically; on failure m ← min(1.25·m, √2ⁿ).

**Classical baselines** (`src/grover_deps/classical.py`): exhaustive enumeration of all 2ⁿ assignments (gives M exactly), a recursive DPLL with unit propagation that counts every individual clause evaluation, and `pysat` Glucose4.

**Metrics.** Exact P(success) at k = 0…k_opt+2 from the statevector (no shot noise) plus a 1024-shot sampled check at k_opt; gates, two-qubit gates, Toffolis, depth and T-count per Grover iteration (T-count convention: one `ccx` = 7 T, Amy–Maslov–Mosca 2013; `h`, `x`, `cx` are Clifford); qubit budget broken into variables / clause flags / ladder ancillas / kickback output; BBHT expected oracle calls; DPLL clause evaluations; `pysat` and brute-force wall-clock. The common currency for the quantum/classical comparison is **clause evaluations**: one Grover oracle application evaluates every clause once forward and once on uncomputation, so k_opt iterations cost 2·k_opt·C clause evaluations.

## 4. Experimental setup

| item | value |
|---|---|
| instances | 1 hand-written (6 vars) + 5 seeds × n_vars ∈ {6, 8, 10, 12} = 21 |
| backend | qcore `aer` (Qiskit Aer statevector), exact probabilities |
| qubit cap | 24 total simulated qubits; instances above the cap are recorded but not simulated |
| shots (sampled check) | 1024 |
| seeds | 0…4 |
| hardware | Apple Silicon laptop, Python 3.13.5, qcore 0.1.0 |
| wall-clock, full run | **421 s (7 min 1 s)** |
| wall-clock, `--quick` | 15 s (2 instances ≤ 8 vars: the hand-written one and an 8-variable generated one) |
| tests | 20 tests, 17 s warm / 35 s cold |

Two cost-driven deviations, both recorded in `results.json["config"]`:

- **k-sweep budget.** qcore's `Backend` exposes no mid-circuit statevector snapshot, so measuring P(k) for k = 0…K costs K(K+1)/2 Grover-iteration simulations rather than K. Above 20 qubits that is minutes per instance, so the full sweep is run on the leading seeds only (5 seeds if N ≤ 20, 3 if N ≤ 22, else 2) and the remaining seeds report the single point P(k_opt). Every other metric is computed for every instance.
- **BBHT.** The circuit-level BBHT driver (`grover.bbht_unknown_m`, real circuits, real sampling, classical verification of each sample) is run for N ≤ 20. The *expected* oracle-call count reported for every instance is a 400-repetition Monte-Carlo of the same schedule driven by the analytic P(j) = sin²((2j+1)θ) — a single circuit-level run is one sample, not an expectation, and the analytic P(j) is validated against the simulated circuits to 10⁻¹⁵ for j ≤ k_opt+2.

## 5. Results

All numbers below are from `results/results.json`.

### 5.1 The oracle is exactly correct

Over all **16** simulated instances, max |P_measured − sin²((2k+1)θ)| = **1.3 × 10⁻¹⁵**. `tests/test_oracle.py` additionally checks, for three tiny CNFs (3 and 4 variables, including an unsatisfiable one) on both the `numpy` and `aer` backends, every basis state's amplitude after one oracle application: the phase is −1 on exactly the satisfying assignments, +1 elsewhere, and the probability leaking out of the "ancillas are |0⟩" subspace is 0 to 10⁻⁹. Brute force, DPLL and `pysat` agree on every instance (`all_solvers_agree: true`).

![success probability vs iteration](results/success_vs_iterations.png)

### 5.2 Per-size ledger

Means over 5 seeds. "gates / ccx / T / depth" are **per Grover iteration** (oracle + diffusion). "Grover clause evals" = 2·k_opt·C.

| n_vars | sim. | C | qubits | M | k_opt | gates | ccx | T | depth | P(k_opt) | Grover clause evals | DPLL clause evals | pysat | brute force |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6  | 5/5 | 8.4  | 15.6 | 2–3 | 3–4 | 162 | 46.8 | 328 | 90  | 0.9990 | 63  | 41  | 63 µs  | 71 µs   |
| 8  | 5/5 | 11.4 | 20.6 | 2–3 | 7–8 | 220 | 68.4 | 479 | 126 | 0.9959 | 177 | 67  | 316 µs | 524 µs  |
| 10 | 5/5 | 12.0 | 23.0 | 8   | 8   | 254 | 73.2 | 512 | 138 | 0.9956 | 192 | 123 | 248 µs | 1029 µs |
| 12 | 0/5 | 15.0 | 28.0 | 8   | 17  | 312 | 95.2 | 666 | 176 | over cap | 510 | 154 | 154 µs | 4709 µs |

![resources per iteration](results/resources_vs_nvars.png)

### 5.3 The hand-written instance

| quantity | value |
|---|---|
| n_vars / clauses / clause types | 6 / 9 / 4 at-least-one, 2 at-most-one, 3 dependency |
| M (satisfying lockfiles) | 1 |
| qubit budget | 6 variables + 9 clause flags + 1 ladder ancilla + 1 kickback output = **17** |
| per iteration | 192 gates, 56 ccx, 62 two-qubit, depth 112, T-count 392 |
| k_opt | 6 |
| P(success) at k_opt, exact | 0.99659 |
| P(success) at k_opt, 1024 shots | 0.9922 |
| BBHT, circuit-level | 6 oracle calls over 8 trials, found |
| BBHT, expected (analytic, 400 reps) | 5.12 oracle calls (median 4); √-bound π/4·√(2ⁿ/M) = 6.28 |
| DPLL | 46 clause evaluations |
| `pysat` Glucose4 / brute force | 104 µs / 76 µs |

The measured sweep is P(k) = 0.0156, 0.1348, 0.3439, 0.5914, 0.8164, 0.9635, **0.9966**, 0.9074, 0.7180 for k = 0…8 — the textbook over-rotation past k_opt is visible in the last two points, which is the entire practical problem with unknown M.

### 5.4 The qubit wall

The oracle allocates one clause-flag qubit per clause, and for this encoding C ≥ n_vars always (a V-version package contributes V variables and 1 + V(V−1)/2 clauses). Measured totals: **15.6** qubits at n_vars = 6, **20.6** at 8, **23.0** at 10, **28.0** at 12. All five 12-variable instances exceed the 24-qubit cap and are skipped (`n_skipped_over_qubit_cap: 5`); their resource numbers are still computed from the circuit, which is why row 12 of the table is full except for P(k_opt).

### 5.5 Extrapolation to a 200-variable lockfile

Formula-only projection (`resource.extrapolate_200_vars`; 3 versions per package, 2 dependency/conflict clauses per package, average clause length 4, M = 1 — a fully pinned resolution, the hardest realistic case):

| quantity | value |
|---|---|
| packages / variables / clauses | 67 / 201 / 536 |
| logical qubits | **739** |
| Toffolis per iteration | 3 216 |
| T gates per iteration | **22 512** |
| k_opt = π/4·√(2²⁰¹) | **1.4 × 10³⁰** |
| total T gates | **3.2 × 10³⁴** |

## 6. Discussion & limitations

**Grover is quadratic, and quadratic is not enough here.** k_opt ∝ √(2ⁿ/M) is a square-root of an exponential, so the 201-variable projection needs 10³⁰ iterations. At a generous 10⁶ error-corrected T gates per second, 3 × 10³⁴ T gates is ≈ 10²¹ years. No amount of hardware progress changes the exponent; only reducing the search space does (which is what arXiv:2604.14057 and arXiv:2602.08418 do, and what unit propagation does for free).

**The oracle, not the search, dominates.** Each iteration costs 46–95 Toffolis and depth 90–176 for instances a laptop solves in microseconds, and the circuit depth grows linearly in the clause count, which grows linearly in n_vars. The ancilla-folding trick (one reused flag qubit plus recomputation) buys gate count back at no qubit saving relative to the naive "one flag per clause" construction: the accumulator still needs C−1 qubits. Getting below n_vars + C would need a logarithmic-ancilla scheme (a violated-clause counter register) or dirty-ancilla MCX borrowing the variable qubits — both trade many more Toffolis for qubits, and at 24 simulable qubits that trade is what decides whether n_vars = 12 runs at all.

**The classical baseline is not close — it is not even in the same regime.** `pysat`/Glucose4 solves every instance in 0.05–0.66 ms, brute force over all 2ⁿ assignments in 0.05–5.2 ms. In the one unit both sides share, Grover at k_opt costs 63 / 177 / 192 / 510 clause evaluations against DPLL's 41 / 67 / 123 / 154 at n_vars = 6 / 8 / 10 / 12: Grover is 1.5–3.3× more expensive throughout, 3.3× at n_vars = 12. (The ratio dips to 1.6 at n_vars = 10 only because those instances carry two free packages, M = 8, which shrinks k_opt; at fixed M it grows like √(2ⁿ)/poly(n).) These instances are massively unit-propagated — exactly the structure real lockfiles have and random 3-SAT benchmarks do not.

**What the data does support.** (a) The compiled oracle is exactly the intended Boolean function: phase-correct on every basis state and ancilla-clean to machine precision, which is the part of a Grover paper that is most often asserted rather than tested. (b) The measured amplitude-amplification curve is the analytic one to 10⁻¹⁵ even through a 254-gate-per-iteration reversible oracle with 12 clause-flag ancillas, so at this scale the algorithm has no hidden error budget — all the cost is in the circuit, not in the algorithm. (c) The qubit cost of a clause-flag oracle is n_vars + n_clauses + O(1), which for version-selection CNF is ≈ 2·n_vars + 3; this, not the iteration count, is the first wall you hit in simulation.

**Limitations.** Noiseless statevector simulation, no error model, no transpilation to a real basis gate set (the T-count is the standard 7-T-per-Toffoli estimate, not a compiled count, and ignores that many of these Toffolis could use measurement-based or relative-phase variants). n_vars ≤ 12 with M ∈ {1, 2, 3, 8}, so the M-dependence of k_opt is sampled coarsely. The generated family is structurally rigid — at a fixed n_vars the seeds change variable ordering and which versions are pinned but not the clause count, so the per-size spread understates instance-to-instance variance in real ecosystems. `sized_instance` guarantees satisfiability by construction; UNSAT resolution (where a resolver must *prove* no lockfile exists and Grover can only fail to amplify) is only covered by a unit test, and is the case where Grover is structurally useless because it gives no proof. Above 20 qubits the P(k) sweep runs on 2–3 of 5 seeds (§4).

**Next steps from this harness.** Replace the accumulator with a ceil(log₂ C)-qubit violated-clause counter (projected N ≈ n_vars + log₂C + 4, which would put n_vars = 12–16 back in simulation range) and re-measure the Toffoli/qubit trade; pre-propagate units classically before building the oracle (hybrid DPLL+Grover, arXiv:2604.14057) and measure how many variables survive on real `package-lock.json` files; and run the same instances under a depolarising model to find the error rate at which the sin² curve stops being the theory curve.

## 7. Reproduce

```
cd experiments/05-grover-dependency-sat
uv sync
uv run pytest -q                  # 20 tests: oracle phase correctness, Grover, encoding vs pysat
uv run python run.py --quick      # 2 instances <= 8 vars, ~15 s
uv run python run.py              # full table above
```

Flags: `--backend {aer,numpy,...}` (default: best available, `aer`), `--seed N` (first of five consecutive seeds), `--shots N`, `--out DIR`.

Outputs: `results/results.json` (per-instance rows under `instances`, aggregates under `metrics`), `results/success_vs_iterations.png`, `results/resources_vs_nvars.png`, `results/run.log`.

## References

- Mancinelli, Boender, Di Cosmo, Vouillon, Durak, Leroy, Treinen. Managing the Complexity of Large Free and Open Source Package-Based Software Distributions. ASE 2006. (Dependency resolution is NP-complete.)
- Weizenbaum. PubGrub: Next-Generation Version Solving. 2018. https://github.com/dart-lang/pub/blob/master/doc/solver.md
- Grover. A fast quantum mechanical algorithm for database search. STOC 1996. arXiv:quant-ph/9605043.
- Boyer, Brassard, Høyer, Tapp. Tight bounds on quantum searching. Fortschritte der Physik 46, 493 (1998). arXiv:quant-ph/9605034.
- Schnittka, Raju, Kole, Drechsler. SAQC: A SAT-Aware Compilation Framework for QAOA-Based Quantum Optimization. arXiv:2609.05737.
- Zhang, Paredes, Sundar, Quiroga, Kyrillidis, Duenas-Osorio, Pagano, Hazzard. Grover-QAOA for 3-SAT: Quadratic Speedup, Fair-Sampling, and Parameter Clustering. arXiv:2402.02585.
- Huang, Qiu, Luo, Mateus. Distributed quantum-classical hybrid algorithm for solving the K-SAT problem. arXiv:2604.14057.
- Hess, Palackal, Awasthi, Eder, Schnaus, Demmler, Wintersperger, Doetsch. Grover Adaptive Search with Problem-Specific State Preparation. arXiv:2602.08418.
- Amy, Maslov, Mosca, Roetteler. A meet-in-the-middle algorithm for fast synthesis of depth-optimal quantum circuits. IEEE TCAD 32(6), 2013. (Toffoli = 7 T.)
- Ignatiev, Morgado, Marques-Silva. PySAT: A Python Toolkit for Prototyping with SAT Oracles. SAT 2018.
