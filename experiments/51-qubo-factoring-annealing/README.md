# Integer factoring as a QUBO: the annealing-factoring claims audited

**Abstract.** Annealing papers have reported factoring integers of up to 22 bits, described as "RSA integers", by writing p·q = N as a QUBO. We rebuilt that pipeline for seeded, balanced 4–32-bit semiprimes: the multiplication table with column-wise tight carries, rule-based preprocessing, block and direct forms and p ≤ q symmetry breaking, at up to 281 variables. We audited 82 encodings of ≤ 24 variables exhaustively and sampled the main one with simulated annealing, simulated bifurcation, path-integral SQA and local search, against a uniform guess of the same bits at equal evaluations and against trial division, Pollard's rho, Fermat's method and an exact MILP. The encoding is exact (every ground state is a factorisation) but carries no partial credit: QUBO energy is uncorrelated with distance to the factors (median Spearman −0.01). SA at its best anneal length finds the factors per read as often as a uniform guess (log₁₀ ratio +0.16 [−0.01, +0.33]), needs 10^2.76 [2.57, 2.95] times more evaluations, and its cost grows as 2^(1.12 n), against 2^(0.51 n) for trial division. "Factoring the 22-bit integer" 2 269 753 meant 2 successes in 131 072 SA reads, while trial division needs 735 divisions (39 µs) and Fermat one step, because, as for most record integers, its two factors are close.

## 1. Background & gap

**Shor and its cost.** Shor's algorithm factors N in polynomial time on a fault-tolerant gate-model computer (Shor 1995, arXiv:quant-ph/9508027). The cost of doing that for RSA-2048 has fallen from 20 million noisy qubits for 8 hours (Gidney & Ekerå 2021, arXiv:1905.09749) to under a million noisy qubits (Gidney 2025, arXiv:2505.15917). No gate-model device has run Shor non-trivially beyond toy sizes, and "compiled" demonstrations that use the answer to simplify the circuit are a known trap (Smolin, Smith & Vargo, Nature 499, 163 (2013), arXiv:1301.7007).

**Factoring as minimisation.** A second line of work never touches Shor. It writes p·q = N as an energy function whose zero is the factorisation and hands it to an annealer:

- Burges (Microsoft Research MSR-TR-2002-83, 2002) wrote the binary multiplication table as a cost function and simplified it by classical preprocessing.
- Schaller & Schützhold (Quantum Inf. Comput. 10, 109 (2010), arXiv:0708.1882) studied adiabatic factoring and the role of the problem's symmetries.
- Xu et al. (PRL 108, 130501 (2012)) "factored 143" on a 4-qubit NMR system after reducing the column equations by hand. Dattani & Bryans (arXiv:1411.6758, 2014) showed that the same 4-qubit Hamiltonian also factors 3 599, 11 663 and 56 153, because in each of those factor pairs p and q differ in exactly two bit positions: the preprocessing, not the device, carried the problem.
- Dridi & Alghassi (Sci. Rep. 7, 43048 (2017), arXiv:1604.05796) used Gröbner bases to reduce the equations and embedded all bi-primes up to about 200 000.
- Jiang, Britt, McCaskey, Humble & Kais (Sci. Rep. 8, 17667 (2018), arXiv:1804.02733) introduced a "modified multiplication table" and factored 376 289 with 94 logical qubits on a D-Wave 2000Q.
- Peng et al. (Sci. China Phys. Mech. Astron. 62, 060311 (2019)) factored 1 005 973 on a D-Wave 2000Q; Wang, Hu, Yao & Wang (Sci. Rep. 10, 7106 (2020)) shrank the coefficient ranges and reported 1 028 171 with 88 qubits via qbsolv.
- The same Shanghai group then reported factoring the "22-bit RSA integer" 2 269 753 on a D-Wave Advantage (Chinese Journal of Computers, 2024), which press coverage turned into an "RSA threat". A 2025 paper (Wang, Yu, Pei, Wang & Hong, Tsinghua Sci. Technol. 30(3), 1270) is titled as a factorisation of an "RSA-2048 integer"; its abstract says it treats "a class of special integers", and secondary accounts describe factors that differ in only a few bits.
- Willsch et al. (arXiv:2410.14397, 2024) reviewed the hardware record and measured annealing factoring: better than random guessing, still exponential. They cite 8 219 999 = 251 × 32 749 as the largest integer factored on an annealer.

**Gap.** None of these papers reports, on the same seeded RSA-like instances, (i) an exhaustive audit of the encoding (ground-state set, gap, spurious minima, whether energy tracks closeness to the factors), (ii) success probability per read against a uniform guess of the same bits at equal evaluations, (iii) the time-to-solution scaling with confidence intervals, and (iv) the cheapest classical referee for the exact integers they factor. We do all four on a laptop, with the annealer replaced by its classical models (SA, simulated bifurcation, path-integral SQA).

## 2. Problem formulation

**Instances** (`src/qubo_factoring/data.py`). For each bit length n, N = p·q with p < q odd primes, |bitlen(p) − bitlen(q)| ≤ 1 and bitlen(N) = n, as in RSA. Primes come from a numpy sieve. The draw for each n is seeded by a hash of (seed, n). The encoding table uses the first 5 draws per n (fewer where fewer exist: 1, 1, 2, 3 instances at n = 4, 5, 6, 7). The solver benchmark uses the first 5 draws per n that preprocessing does not solve outright. Like every paper in §1, the encoding is given the bit lengths b_p, b_q of the factors.

**Multiplication table with carries** (Burges 2002; Schaller & Schützhold 2010). Write p = Σ_i p_i 2^i and q = Σ_k q_k 2^k. Column j of the long multiplication gives

  E_j = Σ_{i+k=j} p_i q_k + Σ_{carries into j} c − N_j − Σ_{m=1..M_j} 2^m c_{j,j+m} = 0,  j = 0 … b_p + b_q − 1.

Here c_{j,j+m} is bit m−1 of the carry out of column j and lands in column j+m. M_j is the column-wise tight carry count, the bit length of the largest carry the column can produce given its term count and incoming carries. The carries telescope, Σ_j 2^j E_j = pq − N identically, so all E_j = 0 ⇔ pq = N.

**Preprocessing** (`encoding.simplify`). A rule engine in the spirit of Burges 2002, Xu et al. 2012 and Dattani & Bryans 2014 runs on the equations and never uses the answer:

- fixed bits: p_0 = q_0 = 1 (odd factors) and p_{b_p−1} = q_{b_q−1} = 1 (given lengths);
- bounds: a monomial whose value 0 (or 1) would put the equation outside the range of its other terms is fixed;
- parity: an equation mod 2 with one odd monomial fixes that monomial; with two odd single variables it gives y = x or y = 1 − x;
- truth tables: equations on ≤ 6 variables are enumerated, and constant variables or (anti-)equal pairs are substituted;
- monomials forced to 0 become derived constraints, used only for propagation.

Substitutions are affine in one variable, so degrees never grow. Carries and auxiliaries are always eliminated in favour of p, q bits.

**Blocks and the direct form.** Column equations are merged into blocks of b columns, E_B = Σ_{j∈B} 2^{j−j0} E_j, and every block equation is divided by the gcd of its coefficients. Carries inside a block cancel:

- b = 1 is the column form;
- b = 2 is in the spirit of Jiang et al.'s modified table;
- one block is the direct form, ((N − pq)/2)².

**Quadratisation.** Every degree-2 monomial uv in a block equation is replaced by an auxiliary bit w with the Rosenberg penalty λ_w (3w + uv − 2uw − 2vw), which is ≥ 0 and equals 0 iff w = uv. Here λ_w = λ · (largest |coefficient| of w in any block). The QUBO is

  H(x) = Σ_B E_B² + Σ_w λ_w R(u, v, w) ≥ 0,

and H = 0 exactly on valid factorisations for any λ > 0, which the audit and the unit tests check. **Symmetry breaking** p ≤ q for b_p = b_q adds (q − p − 2 Σ_b 2^b d_b)², with b_q − 2 slack bits d.

**Six encodings** are compared:

| name             | carries | preprocessing | blocks        | notes                                     |
|------------------|---------|---------------|---------------|-------------------------------------------|
| `direct`         | none    | LSB/MSB only  | one           | ((N − pq)/2)², aux for every free p_i q_k |
| `table`          | tight   | LSB/MSB only  | b = 1         | column form, no elimination               |
| `table+elim`     | tight   | rule engine   | b = 1         | **main encoding**                         |
| `block2+elim`    | tight   | rule engine   | b = 2         | boundary carries keep column bits         |
| `direct+elim`    | cancel  | rule engine   | one           | fewest variables                          |
| `table+elim+sym` | tight   | rule engine   | b = 1 + p ≤ q | only for b_p = b_q                        |

## 3. Method

**Samplers on the main QUBO** (`src/qubo_factoring/solvers.py`, `bench.py`). Success is decoded: a sample succeeds if the p and q it encodes multiply to N, whatever its carries and auxiliaries say. "Repaired" success is weaker: the decoded p or q equals a factor, which is what a gcd post-check would catch.

- **SA**: dwave-neal on exactly the BQM that qcore's `QUBO.solve_sa` builds (`solve_sa` returns only the best read; a test checks agreement), default β range, at three anneal lengths: 16, 128 and 1 024 sweeps.
- **RR-LS**: random-restart steepest-descent 1-flip local search on the QUBO, ties to the lowest index (the rule of the exhaustive basin audit, so its per-restart success equals the exact basin fraction; a test checks this).
- **dSB**: discrete simulated bifurcation (Goto et al. 2021), 512 steps, c₀ scaled by rms(J); copied from experiment 35, which copied it from 14/27.
- **SQA**: path-integral simulated quantum annealing (P = 16 slices, T = 0.005 in units of the largest coefficient, Γ 3 → 10⁻³ over 128 steps); copied from experiment 35.
- **Uniform control**: uniform random bitstrings over all QUBO variables, seeded per instance by a hash of N, through the same decoder. Because the decoder reads only the live p, q bits, its success probability is exactly n_sol / 2^F, with F the live p, q bits and n_sol ∈ {1, 2} (2 with the p ↔ q swap). We report that exact value and check it against 2¹⁶ draws per instance.

**Budgets and metrics.** Each arm draws samples in chunks until 30 successes or its budget, which is the same in sweeps for every SA length. The costs are counted per sample in elementary evaluations:

- SA: sweeps × variables single-variable proposals;
- RR-LS: variables × (steps + 1) energy differences;
- dSB: steps × (variables + 1) local fields;
- SQA: steps × slices × variables proposals;
- uniform: 1 per guess.

From p = k / samples we compute R99 = ln 0.01 / ln(1 − p), the samples needed for 99 % success, E99 = R99 × evaluations per sample, and TTS99 = R99 × wall-clock per sample on this laptop. With k = 0 we use the rule-of-three bound p < 3/samples, which makes R99 a lower bound (marked open in the figures). SA* is SA at the anneal length with the lowest median E99 at each n, picked after the fact, which favours SA. The tables give per-size medians over instances with bootstrap 95 % CIs (`qcore.stats.bootstrap_ci`, 2 000 resamples). Scaling exponents α in log₂(cost) ≈ a + α n are least-squares fits of the median over n ≥ 12 at sizes where fewer than half the instances are censored. Their CIs come from resampling instances within every size.

**Encoding audit** (`audit.py`, every instance with ≤ 24 variables):

- energies of all 2ⁿ states;
- the ground-state set, and whether every ground state decodes to the factors;
- the gap to the first excited energy;
- every 1-flip local minimum;
- the exact basin of the factors under steepest descent (pointer jumping over all states);
- a proxy audit: Spearman correlation between QUBO energy and the Hamming distance of the decoded (p, q) bits to the nearest factor assignment, over a 200 000-state subsample and over the lowest-energy 1 % of states.

The quartic (N − pq)² landscape over the free p, q bits alone (no auxiliaries, no carries) is enumerated the same way.

**Classical referees** (`classical.py`):

- trial division by odd d ≥ 3;
- Pollard's rho with Brent's cycle finding (f(x) = x² + c, batched gcds);
- Fermat's difference of squares, which needs about (q − p)²/(8√N) steps and so one step when the factors are close;
- an exact feasibility MILP: the column equations with McCormick-linearised products, no rule engine, HiGHS through `scipy.optimize.milp`, 10 s limit, 3 instances per n.

Times are medians of 3–7 repeats in pure Python.

**QAOA.** p ≤ 2 on the benchmark instance with the most variables between 6 and 12 (statevector size). The cost is the QUBO divided by its largest coefficient. We use a p = 1 grid of 24 × 24, then COBYLA with 4 starts (the INTERP extension from the previous depth plus random starts), and exact statevectors on `get_backend("aer")`. We report the decoded success probability at the energy-optimal angles. We also report it at the p = 1 grid point that maximises it, an oracle that uses the answer. There is no warm start: at this size SA and local search already return the factors.

**Literature integers.** 143, 56 153, 59 989, 376 289, 1 005 973, 1 028 171, 2 269 753 and 8 219 999 are run through the same encodings and arms. SA gets twice the benchmark budget (2²⁰ sweeps) at the anneal length that was best at that bit length. The "22-bit RSA integer" 2 269 753 also gets 2²¹ sweeps at each of the three anneal lengths.

## 4. Experimental setup

| item                | value                                                                                                                                                                        |
|---------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| encoding table      | n = 4 … 32 bits, 5 instances per n (1, 1, 2, 3 at n = 4–7), 132 semiprimes, six encodings each                                                                               |
| exhaustive audit    | every encoding of the n ≤ 16 instances with ≤ 24 variables: 82 QUBOs; quartic (N − pq)² landscape wherever its free p, q bits ≤ 22                                           |
| solver benchmark    | n = 8 … 26, the first 5 instances per n that preprocessing does not solve outright (2 at n = 8, 1 at n = 9, none at n ≤ 7)                                                   |
| SA (neal)           | 16 / 128 / 1 024 sweeps, 2¹⁹ sweeps per instance and length (32 768 / 4 096 / 512 reads), stop at 30 successes                                                               |
| other samplers      | RR-LS ≤ 32 768 restarts; dSB 1 024 trajectories × 512 steps (n ≤ 20); SQA 256 reads, P = 16, 128 steps (n ≤ 14); uniform 2¹⁶ draws + exact                                   |
| stopping            | an arm stops after two consecutive sizes without a single success (SA1024 after n = 24, RR-LS after 25; SA16, SA128 ran to n = 26)                                           |
| penalty λ           | chosen on 9 pilot instances (instance seed + 1000, n = 12, 14, 16) from {0.25, 0.5, 1, 2, 4}; geometric-mean P per read 0.0245, **0.0251**, 0.0244, 0.0208, 0.0167 → λ = 0.5 |
| encoding variants   | SA at 128 sweeps, 2¹⁷ sweeps per instance, n ≤ 22                                                                                                                            |
| classical referees  | trial division, Pollard–Brent rho, Fermat (median of 3–7 timed repeats), MILP (HiGHS, 10 s limit, 3 instances per n), n = 4 … 32                                             |
| literature integers | 8 integers; SA 2²⁰ sweeps at the best anneal length (16 sweeps); 2 269 753 also 2²¹ sweeps at each length                                                                    |
| QAOA                | `aer` statevector, 12 qubits (N = 697), p ≤ 2, 24 × 24 grid + 4 COBYLA starts per depth                                                                                      |
| seeds               | `--seed 0`; instance draws seeded by hash(seed, n); every arm by hash(arm, N, seed)                                                                                          |
| backend             | `aer` via `qcore.get_backend` (only QAOA uses it); everything else is classical numpy / neal / HiGHS                                                                         |
| hardware            | Apple Silicon laptop, Python 3.13, no GPU, load average ≈ 15–37 from concurrent experiments                                                                                  |
| wall-clock          | full run **815 s** (solvers 424 s, classical 136 s, variants 65 s, audit 59 s, named 49 s, QAOA 20 s, pilot 16 s); `--quick` 12 s; 21 tests 16 s                             |

The literature section was re-run once with `--rerun-named` (52 s) after the rule that picks the anneal length at censored sizes was fixed. That run used the same deterministic seeds, and the other seven integers reproduced their counts exactly. All summaries were then recomputed from the stored per-instance records with `--reaggregate`.

## 5. Results

All numbers are from `results/results.json`. Brackets are bootstrap 95 % CIs over instances; "(kc)" means k of the 5 instances had no success, so their value is a bound.

### 5.1 Qubits, coefficient range and what preprocessing removes

Median number of QUBO variables over the instances of each bit length:

| n   | b_p + b_q   | `direct` | `table` | `table+elim` | `block2+elim` | `direct+elim` | `+sym` | free p, q bits (LSB/MSB → rules) | solved outright |
|-----|-------------|----------|---------|--------------|---------------|---------------|--------|----------------------------------|-----------------|
| 8   | 4+4 / 4+5   | 11       | 21      | 1            | 1             | 1             | 3      | 5 → 1                            | 60 %            |
| 10  | 5+6         | 19       | 33      | 10           | 9             | 8             | —      | 7 → 4                            | 40 %            |
| 12  | 6+6 / 6+7   | 29       | 46      | 32           | 29            | 18            | 29     | 9 → 6                            | 0 %             |
| 16  | 8+8 / 8+9   | 55       | 86      | 63           | 57            | 37            | 69     | 13 → 9                           | 0 %             |
| 20  | 10+10/10+11 | 89       | 133     | 124          | 116           | 84            | 123    | 17 → 15                          | 0 %             |
| 22  | 11+11/11+12 | 109      | 159     | 129          | 120           | 88            | 138.5  | 19 → 15                          | 0 %             |
| 24  | 12+12/12+13 | 131      | 187     | 161          | 152           | 114           | 157    | 21 → 17                          | 0 %             |
| 28  | 14+14/14+15 | 168      | 236     | 219          | 207           | 157           | 231    | 24 → 21                          | 0 %             |
| 32  | 16+16/16+17 | 224      | 310     | 281          | 268           | 207           | 303.5  | 28 → 24                          | 0 %             |

Preprocessing solves every instance outright at n ≤ 7 (nothing is left, or one bit that only encodes the p ↔ q swap). It solves 60 % at n = 8, 80 % at n = 9, 40 % at n = 10, 20 % at n = 11 and 13, and none at n = 12 or from n = 14 on (`results/encoding_scaling.png`). From 14 bits on it fixes only 2–4 of the free p, q bits. The column form `table+elim` stays below ~300 variables up to 32 bits (281), so the encoding table ends there.

Largest / smallest |QUBO coefficient|, and what an energy difference of 1 becomes after D-Wave-style auto-scaling (h to [−2, 2], J to [−1, 1]):

| n   | range `table+elim` | range `block2+elim` | range `direct+elim` | range `direct` | unit after scaling: `table+elim` | `block2+elim` | `direct+elim` | `direct` |
|-----|--------------------|---------------------|---------------------|----------------|----------------------------------|---------------|---------------|----------|
| 12  | 54                 | 1.8e2               | 4.6e3               | 3.8e4          | 0.2                              | 0.059         | 3.7e-4        | 6.9e-6   |
| 16  | 1.3e2              | 5.2e2               | 2.7e5               | 8.5e6          | 0.062                            | 0.014         | 1.5e-6        | 2.2e-8   |
| 20  | 1.6e2              | 6.4e2               | 2.7e8               | 2.2e9          | 0.062                            | 0.015         | 1.8e-9        | 1.1e-10  |
| 24  | 1.7e2              | 7.1e2               | 5.9e9               | 5.5e11         | 0.062                            | 0.013         | 6.2e-11       | 3.7e-13  |
| 28  | 5.1e2              | 2.1e3               | 9.4e12              | 9.4e13         | 0.016                            | 0.0039        | 4.5e-13       | 7.1e-15  |
| 32  | 5.8e2              | 2.3e3               | 2.8e14              | 2.3e16         | 0.016                            | 0.0028        | 1.5e-15       | 2.8e-17  |

The column form trades variables for precision. Its range grows only through the carry weights 2^m, from 54 at 12 bits to 580 at 32 bits. The direct form with elimination has 26 % fewer variables at 32 bits (207 vs 281), but its coefficients scale like N². Without elimination (`direct`) they pass 2⁵³ at 31–32 bits, where float64 no longer evaluates the planted energy as exactly 0. After auto-scaling, one unit of energy is 1.8 × 10⁻⁹ of the coupler range at 20 bits.

### 5.2 Encoding audit (exhaustive, ≤ 24 variables)

All 82 audited QUBOs are exact: every ground state decodes to the factors, and the planted factorisation is a ground state. They split as `table` 16, `direct` 28, `table+elim` 11, `direct+elim` 24 and `+sym` 3, with up to 24 variables. There are 1 or 2 ground states (2 when b_p = b_q, the p ↔ q swap) and 1 with symmetry breaking. With λ = 0.5 the first excited energy is 0.5 (one violated Rosenberg term) or 1, so the gap is 0.025–0.054 of the largest coefficient for `table+elim`, and falls from 1.3 × 10⁻² at 8 bits to below 10⁻⁴ at 14–15 bits for `direct+elim`.

The landscape around those ground states is the problem. Three examples of the main encoding, each compared with the quartic (N − pq)² over the same N's free p, q bits alone (no auxiliaries, no carries):

| N     | `table+elim` vars | spurious 1-flip minima | steepest-descent basin of the ground state | basin of decoded factors | uniform P(factors) | quartic: free bits / spurious minima / basin / uniform |
|-------|-------------------|------------------------|--------------------------------------------|--------------------------|--------------------|--------------------------------------------------------|
| 851   | 17                | 156                    | 0.027                                      | 0.156                    | 0.0625             | 7 / 7 / 0.117 / 0.0078                                 |
| 1 159 | 23                | 1 468                  | 0.0119                                     | 0.081                    | 0.031              | 7 / 11 / 0.125 / 0.0078                                |
| 4 429 | 23                | 1 446                  | 0.0081                                     | 0.074                    | 0.031              | 9 / 23 / 0.064 / 0.0020                                |

Quadratisation multiplies the local minima. The quartic landscape over 7–9 p, q bits has 7–23 spurious minima, and one steepest descent lands on the factors 15–33× more often than a uniform guess. The same N as a 23-variable column QUBO has about 1 450 spurious minima, and one descent reaches the ground state *less* often (0.008–0.012) than a uniform bitstring decodes to the factors (0.031).

**Proxy audit** (instances with ≥ 10 variables):

| encoding      | instances | Spearman(energy, distance to factors): median [min, max] | lowest-energy 1 % of states | first-excited states: mean distance / uniform mean distance | first-excited states that decode to factors |
|---------------|-----------|----------------------------------------------------------|-----------------------------|-------------------------------------------------------------|---------------------------------------------|
| `table+elim`  | 7         | −0.01 [−0.11, +0.09]                                     | +0.07 [−0.02, +0.18]        | 3.60 / 3.25                                                 | 0 %                                         |
| `table`       | 12        | +0.01 [−0.09, +0.08]                                     | +0.01 [−0.18, +0.23]        | 2.44 / 2.13                                                 | 0 %                                         |
| `direct+elim` | 16        | +0.08 [−0.14, +0.49]                                     | +0.00 [−0.39, +0.40]        | 3.66 / 3.81                                                 | 8 %                                         |
| `direct`      | 20        | +0.18 [−0.07, +0.76]                                     | +0.03 [−0.18, +0.48]        | 2.58 / 2.98                                                 | 10 %                                        |

The distance is the Hamming distance of the decoded (p, q) bits to the nearest factor assignment. In the column QUBOs a first-excited state is as far from the factors as a random state. Low energy says nothing about how close a sample is to the answer. Only the direct form, whose energy is ((N − pq)/2)², shows a weak global correlation, and it disappears near the optimum. The samplers see the same thing (§5.3): failed SA reads are as far from the factors as uniform guesses (mean distance 7.2 vs 8.1 at n = 20, 5.9 vs 5.7 at n = 16).

### 5.3 Success probability per sample

Median over instances (95 % CI), main encoding `table+elim`, λ = 0.5. SA* is SA at its best anneal length per n (16 sweeps at every n, as it turned out). F is the median number of live p, q bits, and uniform per guess = n_sol / 2^F exactly.

| n   | F   | SA* per read            | RR-LS per restart       | dSB per trajectory      | SQA per read            | uniform per guess       |
|-----|-----|-------------------------|-------------------------|-------------------------|-------------------------|-------------------------|
| 10  | 4   | 2.0e-1 [9.0e-2, 4.0e-1] | 1.6e-1 [4.0e-2, 2.5e-1] | 2.7e-1 [1.3e-1, 5.0e-1] | 3.9e-1 [2.2e-1, 9.2e-1] | 6.2e-2 [3.1e-2, 1.2e-1] |
| 12  | 6   | 1.9e-2 [2.5e-3, 1.4e-1] | 2.5e-2 [2.1e-3, 1.1e-1] | 2.2e-2 [2.9e-3, 1.3e-1] | 3.1e-2 (1c)             | 1.6e-2 [7.8e-3, 6.2e-2] |
| 14  | 8   | 8.1e-3 [2.5e-3, 8.4e-2] | 6.3e-3 [1.1e-3, 5.3e-2] | 2.0e-3 [9.8e-4, 6.4e-2] | 3.9e-3 (1c)             | 3.9e-3 [2.0e-3, 3.1e-2] |
| 16  | 9   | 1.0e-3 [5.2e-4, 2.3e-3] | 5.8e-4 [4.3e-4, 2.4e-3] | 0 (3c)                  | —                       | 2.0e-3 [9.8e-4, 3.9e-3] |
| 18  | 13  | 2.7e-4 (1c)             | 2.7e-4 (2c)             | 0 (4c)                  | —                       | 1.2e-4 [1.2e-4, 9.8e-4] |
| 20  | 15  | 1.2e-4 (2c)             | 6.1e-5 (2c)             | 0 (5c)                  | —                       | 3.1e-5 [3.1e-5, 1.2e-4] |
| 22  | 15  | 1.2e-4 (2c)             | 9.2e-5 (2c)             | —                       | —                       | 6.1e-5 [1.5e-5, 6.1e-5] |
| 24  | 17  | 0 (5c)                  | 0 (5c)                  | —                       | —                       | 7.6e-6 [1.9e-6, 3.1e-5] |
| 26  | 19  | 0 (4c)                  | —                       | —                       | —                       | 3.8e-6 [1.9e-6, 3.8e-6] |

`results/p_success_vs_bits.png` shows every size. All samplers decay exponentially with bit length and stay within a small factor of the uniform guess. At every uncensored size, SA* per read is 0.5–3.2× the uniform P. Repaired success (the decoded p or q alone is a factor, which a gcd would catch) is far above raw success at large n, but no higher than uniform's repaired rate: 0.011 vs 0.0061 at n = 20, 0.018 vs 0.022 at n = 16.

### 5.4 Equal-evaluation comparison with the uniform guess

Paired per instance: log₁₀ of the arm's P per sample over the exact uniform P, and of the arm's evaluations to 99 % success over the uniform guess's. Pooled over all n ≥ 12 at which no instance was censored. Smoothing a zero count would credit the arm with successes it never had, so censored sizes are left out.

| arm                   | instances (sizes)       | log₁₀ P ratio per sample | log₁₀ E99 ratio (evaluations) |
|-----------------------|-------------------------|--------------------------|-------------------------------|
| SA, 16 sweeps (= SA*) | 35 (n = 12–17, 19)      | +0.16 [−0.01, +0.33]     | **+2.76 [+2.57, +2.95]**      |
| SA, 128 sweeps        | 25 (n = 12–16)          | +0.36 [+0.22, +0.49]     | +3.38 [+3.21, +3.55]          |
| SA, 1 024 sweeps      | 20 (n = 12, 13, 14, 16) | +0.56 [+0.44, +0.68]     | +4.06 [+3.90, +4.23]          |
| RR-LS                 | 30 (n = 12–17)          | +0.05 [−0.09, +0.20]     | +2.72 [+2.51, +2.92]          |
| dSB                   | 15 (n = 12–14)          | +0.10 [−0.09, +0.29]     | +4.18 [+3.94, +4.42]          |
| SQA                   | 5 (n = 13)              | +0.16 [−0.14, +0.47]     | +4.68 [+4.25, +5.07]          |

Longer anneals buy per-read success (3.6× uniform at 1 024 sweeps) at a cost in sweeps that grows faster. In evaluations, every sampler is 10^2.7–10^4.7 times more expensive than guessing the free p, q bits uniformly. At the censored sizes n = 18–26 the ratio, a lower bound for the censored instances, is +1.9 to +3.3.

### 5.5 Cost to solution and scaling exponents

Median log₁₀ E99 (evaluations to 99 % success), with "(≥)" where the median is a lower bound:

| n   | SA*               | RR-LS             | dSB               | SQA               | uniform           | trial division (divisions) | Pollard rho (f evaluations) |
|-----|-------------------|-------------------|-------------------|-------------------|-------------------|----------------------------|-----------------------------|
| 10  | 3.74 [3.23, 4.24] | 3.41 [2.93, 4.24] | 5.12 [4.58, 5.59] | 5.51 [4.57, 5.91] | 1.85 [1.54, 2.16] | 0.95                       | 1.15                        |
| 12  | 5.08 [4.07, 6.08] | 4.81 [3.86, 6.00] | 6.53 [5.65, 7.53] | 7.03 [6.14, 7.52] | 2.47 [1.85, 2.77] | 1.32                       | 1.15                        |
| 14  | 5.67 [4.41, 6.21] | 5.70 [4.35, 6.52] | 7.80 [6.05, 8.13] | 7.64 [6.69, 8.09] | 3.07 [2.16, 3.37] | 1.68                       | 1.15                        |
| 16  | 6.70 [6.30, 6.93] | 6.89 [6.29, 7.15] | 7.74 (≥)          | —                 | 3.37 [3.07, 3.67] | 1.87                       | 1.48                        |
| 18  | 7.43 [6.09, 7.90] | 7.58 [6.13, 8.08] | 7.90 (≥)          | —                 | 4.58 [3.67, 4.58] | 2.22                       | 1.48                        |
| 20  | 7.87 [7.33, 8.01] | 8.19 [7.90, 8.43] | 8.00 (≥)          | —                 | 5.18 [4.58, 5.18] | 2.54                       | 1.79                        |
| 22  | 7.89 [7.29, 8.06] | 8.24 [7.67, 8.36] | —                 | —                 | 4.88 [4.88, 5.48] | 2.90                       | 1.79                        |
| 24  | 8.11 (≥)          | 8.45 (≥)          | —                 | —                 | 5.78 [5.18, 6.38] | 3.11                       | 2.11                        |
| 26  | 8.14 (≥)          | —                 | —                 | —                 | 6.08 [6.08, 6.38] | 3.38                       | 1.79                        |

Fitted exponents α in log₂ cost ≈ a + α n (median per size, n ≥ 12, sizes with < half the instances censored; CI by resampling instances):

| cost                                  | α                     | sizes      |
|---------------------------------------|-----------------------|------------|
| SA*, evaluations E99                  | 1.12 [0.89, 1.35]     | 12–22 (10) |
| SA*, reads R99                        | 0.91 [0.70, 1.10]     | 12–22 (10) |
| SA 1 024 sweeps, reads R99            | 0.57 [0.33, 0.84]     | 12–19 (8)  |
| SA 1 024 sweeps, evaluations E99      | 0.80 [0.52, 1.13]     | 12–19 (8)  |
| RR-LS, evaluations E99                | 1.31 [1.06, 1.52]     | 12–22 (11) |
| dSB, evaluations E99                  | 0.80 [0.04, 1.38]     | 12–17 (5)  |
| uniform guess, evaluations            | 0.91 [0.80, 1.04]     | 12–26 (15) |
| trial division, divisions             | **0.51 [0.49, 0.52]** | 12–32 (21) |
| Pollard–Brent rho, f evaluations      | **0.23 [0.18, 0.28]** | 12–32 (21) |
| MILP (HiGHS) wall-clock, log₂ seconds | 0.52 [0.46, 0.60]     | 12–32 (21) |

Long anneals do scale better per read than a uniform guess (α = 0.57 vs 0.91), consistent with "better than random guessing, still exponential" (Willsch et al. 2024). But a read costs sweeps × variables. Per evaluation, every sampler's exponent CI contains or lies above the uniform guess's 0.91. The point estimates (0.80–1.31) are 1.6–2.6× the trial-division exponent and 3.4–5.6× Pollard's. At 12–22 bits SA* also needs 10^3.8–10^5 times more evaluations than trial division needs divisions. On this laptop SA*'s time to 99 % success is 2.1 s at n = 20 and 2.4 s at n = 22. Trial division in pure Python takes 17 µs and 40 µs there, and Pollard's rho 17–18 µs (`results/tts_scaling.png`).

### 5.6 Encoding variants under SA (equal sweeps, paired against `table+elim`)

| variant          | instances | log₁₀ P ratio per read | log₁₀ E99 ratio (sweeps × variables) | instances with higher / lower P |
|------------------|-----------|------------------------|--------------------------------------|---------------------------------|
| `block2+elim`    | 53        | −0.15 [−0.25, −0.06]   | +0.11 [+0.01, +0.21]                 | 17 / 33                         |
| `direct+elim`    | 54        | −0.20 [−0.31, −0.09]   | −0.01 [−0.14, +0.10]                 | 16 / 35                         |
| `table+elim+sym` | 14        | −0.51 [−0.65, −0.38]   | +0.57 [+0.44, +0.71]                 | 0 / 14                          |

Fewer variables do not make the problem easier, even for a sampler with no precision limit. The direct form saves 30–40 % of the variables and loses 37 % of the per-read success (−0.20 log₁₀); per evaluation it is level. Symmetry breaking costs a factor 3.2 in per-read success: 2 of that comes from removing the second ground state, and the rest from the b_q − 2 slack bits and their larger coefficients. On hardware, the 10⁻⁹–10⁻¹⁵ resolution of the direct forms (§5.1) would come on top (`results/encoding_variants_sa.png`).

### 5.7 Classical referees and the exact solver's limit

- **Trial division** (median over 5 instances) needs 350 divisions (17 µs) at 20 bits, 798 (40 µs) at 22 bits and 2 406 (128 µs) at 26 bits. At 32 bits it needs 18 228–24 410 divisions (1.4 ms).
- **Pollard–Brent rho** needs 62 f evaluations (17–25 µs) from 20 to 26 bits, and 14–538 at 32 bits.
- **MILP** (HiGHS, column equations, no rule engine) solves 3/3 instances per n up to 27 bits, with medians ≤ 2.4 s. It solves 2/3 at 28, 29 and 31 bits within its 10 s limit and 0/3 at 30 and 32 bits. Up to ~27 bits the exact answer of the encoded problem costs seconds. Beyond that the 10 s limit binds, while trial division still answers in about a millisecond.

### 5.8 The integers of the annealing-factoring literature

| N         | p × q         | bits | q − p  | `table+elim` vars (b2 / direct+elim) | F   | SA per read (16 sweeps) | benchmark median at same n | uniform per guess | Fermat steps | trial divisions | rho evals |
|-----------|---------------|------|--------|--------------------------------------|-----|-------------------------|----------------------------|-------------------|--------------|-----------------|-----------|
| 143       | 11 × 13       | 8    | 2      | 1 (1 / 1), swap bit only             | 1   | 1 (solved by rules)     | 0.46                       | 1                 | 1            | 5               | 17        |
| 56 153    | 233 × 241     | 16   | 8      | 71 (64 / 43)                         | 10  | 2.8e-3 (34 / 12 288)    | 1.0e-3                     | 2.0e-3            | 1            | 116             | 15        |
| 59 989    | 239 × 251     | 16   | 12     | 61 (55 / 37)                         | 9   | 4.5e-2 (185 / 4 096)    | 1.0e-3                     | 3.9e-3            | 1            | 119             | 14        |
| 376 289   | 571 × 659     | 19   | 88     | 91 (84 / 58)                         | 12  | 4.6e-4 (30 / 65 536)    | 2.1e-4                     | 4.9e-4            | 2            | 285             | 30        |
| 1 005 973 | 997 × 1 009   | 20   | 12     | 85 (79 / 52)                         | 11  | 7.0e-3 (57 / 8 192)     | 1.2e-4                     | 9.8e-4            | 1            | 498             | 62        |
| 1 028 171 | 1 009 × 1 019 | 20   | 10     | 103 (95 / 69)                        | 13  | 2.0e-2 (80 / 4 096)     | 1.2e-4                     | 2.4e-4            | 1            | 504             | 30        |
| 2 269 753 | 1 471 × 1 543 | 22   | 72     | 139 (129 / 94)                       | 16  | 3.1e-5 (2 / 65 536)     | 1.2e-4                     | 3.1e-5            | 1            | 735             | 62        |
| 8 219 999 | 251 × 32 749  | 23   | 32 498 | 137 (129 / 92)                       | 17  | 9.8e-4 (32 / 32 768)    | 0 (all 5 censored)         | 7.6e-6            | 13 633       | 125             | 62        |

**The 22-bit integer at three anneal lengths, 2²¹ sweeps each:**

- 16 sweeps: 2 successes in 131 072 reads, P = 1.5 × 10⁻⁵ per read (half the uniform guess's 3.1 × 10⁻⁵), R99 = 3.0 × 10⁵ reads, TTS99 = 14.1 s on this laptop;
- 128 sweeps: 0 / 16 384 reads (R99 > 2.5 × 10⁴);
- 1 024 sweeps: 0 / 2 048 reads (R99 > 3.1 × 10³);
- RR-LS: 1 in 32 768 restarts.

Seven of the eight integers are products of two primes that differ by 2–88. Fermat's method factors those in one or two steps. The last, 8 219 999, is unbalanced (an 8-bit factor), so trial division needs 125 divisions. The close pairs are also easier for the QUBO: 59 989, 1 005 973 and 1 028 171 are hit 43×, 57× and 160× more often per SA read than the random balanced semiprimes of the same length. For the two 20-bit ones, preprocessing leaves 11 and 13 live bits instead of 15. 2 269 753 is not easier (0.25× the benchmark median). The 4-qubit "factorisations" of 143 and 56 153 depend on the factors' bit structure: our generic rule engine solves 143 outright, but leaves 71 variables and 10 free bits for 56 153.

### 5.9 QAOA on 12 qubits

N = 697 = 17 × 41 gives 12 QUBO variables with 3 live p, q bits, so a uniform bitstring decodes to the factors with P = 0.125.

| method                                   | P(factors) per shot | P(ground state) | evaluations               |
|------------------------------------------|---------------------|-----------------|---------------------------|
| uniform                                  | 0.125               | —               | 1 per guess               |
| QAOA p = 1 (energy-optimal angles)       | 0.147               | 0.0014          | 1 200 circuit evaluations |
| QAOA p = 2 (energy-optimal angles)       | 0.167               | 0.0047          | 1 200 circuit evaluations |
| QAOA p = 1, best grid point for P itself | 0.128               | —               | 576 (uses the answer)     |
| SA, 16 sweeps                            | 0.377 per read      | —               | 192 per read              |
| RR-LS                                    | 0.246 per restart   | —               | 53 per restart            |

The energy-optimal p = 2 circuit beats uniform by a factor of 1.33. Almost none of its success comes from the ground state (0.0047): it comes from states whose p, q qubits are right while auxiliaries and carries are wrong. SA and local search do 1.5–2.3× better per sample at 53–192 evaluations.

## 6. Discussion & limitations

1. **What "factored a 22-bit number on an annealer" means.** On our classical models of the annealer, the 22-bit integer 2 269 753 was found by 2 of 131 072 SA reads of 16 sweeps. That is half the rate of guessing its 16 free p, q bits uniformly. Reaching 99 % confidence needs about 3 × 10⁵ reads, 14 s here. Even at a hypothetical 100 µs per hardware read it would be about 30 s of device time, with no evidence that hardware reads succeed more often than our SA reads. Trial division in Python needs 735 divisions (39 µs), Pollard's rho 62 steps, and Fermat's method one step, because 1 543 − 1 471 = 72. A success on such an instance shows that the device sometimes emits the answer, a property uniform random bits share. It is not evidence of a speed-up. Willsch et al. (2024) reached the same conclusion from hardware data: better than random guessing, still exponential.
2. **The record integers are the easy ones.** Seven of the eight integers in §5.8 have factors that differ by 2–88. That makes them one-step Fermat cases, and for the QUBO it also lowers the number of live bits and raises per-read success 43–160× over random semiprimes of the same length (59 989, 1 005 973, 1 028 171). The eighth (8 219 999) has an 8-bit factor that trial division finds in 125 steps. A benchmark built from such integers measures the integers, not the annealer. RSA keys are random balanced primes, which our benchmark draws; their factors differ by about √N.
3. **Preprocessing does the work at small sizes, then stops helping.** The rule engine solves every instance up to 7 bits and 40–80 % at 8–10 bits. "4-qubit factorisations of 143 and 56 153" are what is left after classical preprocessing that exploits the factors' bit pattern (Dattani & Bryans 2014). From 14 bits on, the generic rules fix only 2–4 of the 11–28 free p, q bits, and the remaining search space grows as 2^(0.91 n). Gröbner-basis preprocessing (Dridi & Alghassi 2017) is stronger than our rules, but it is still classical work on the same equations. A preprocessing step that removes much more than this is a factoring algorithm.
4. **The energy is a golf course.** The encoding is exact, but its energy carries no information about how close a state is to the factors (Spearman −0.01 for the column form; first-excited states are 3.6 bits from the factors against 3.25 for random states). Quadratisation adds about 1 450 spurious 1-flip minima at 23 variables, against 11–23 for the quartic (N − pq)² over the same p, q bits. The steepest-descent basin of the ground state then falls *below* the uniform guess. Every sampler here, SA, SQA, dSB, local search and QAOA, follows the energy, so none can do much better than guessing. SA beats uniform per read only by spending more sweeps, and loses per evaluation (§5.4). QAOA's energy-optimal angles raise P(factors) from 0.125 to 0.167. The gain comes from states with the right p, q bits and wrong auxiliaries, not from the ground state (0.0047).
5. **Qubit count is the wrong figure of merit.** The literature's qubit-saving reductions move cost into precision. The direct form needs 26 % fewer variables than the column form at 32 bits. But an energy difference of 1 becomes 1.8 × 10⁻⁹ of the coupler range at 20 bits and 1.5 × 10⁻¹⁵ at 32 bits, far below any analog control precision. Both Wang et al. (2020) and the 2024 paper report shrinking the h, J ranges as a key step. Even for SA, which has no precision limit, the direct and block-2 forms lose 29–37 % of per-read success at equal sweeps, and symmetry breaking loses a factor 3.2 (§5.6). On hardware, minor embedding would further multiply the physical qubits; we did not model it.
6. **Limitations.**
   - No quantum hardware was used. SA, SQA and dSB are classical models of an annealer. They do not capture noise, control error, freeze-out or embedding chains, which all make hardware worse rather than better on this landscape.
   - neal ran with its default β schedule. The anneal length was picked per size after the fact from three values (16 sweeps won everywhere), which favours SA. λ = 0.5 was tuned on separate pilot instances, and per-read success is flat for λ ∈ [0.25, 1].
   - The encodings are given the factors' bit lengths, as in every paper in §1. Without them, every split (b_p, b_q) would have to be tried.
   - Our rule engine is weaker than Gröbner bases. The block-2 form reuses the column carry bits, which leaves several carry patterns per factorisation; a fresh-carry block encoding (Jiang et al.) would be slightly smaller.
   - There are 5 instances per size from one instance seed, and the CIs are over instances. Samplers stop at 26 bits; SQA covers n ≤ 14 and dSB n ≤ 20. At n ≥ 18 several medians are censored and enter only as bounds; the exponent fits use only sizes with fewer than half the instances censored.
   - Timings are from a loaded laptop. Trial division and rho are pure Python and the samplers are compiled C (neal) or numpy, so the wall-clock comparison favours the samplers.
7. **docs/04 checklist.**
   - Items 1 and 10: the strongest cheap referees (trial division, Pollard rho, Fermat) plus an exact MILP with its size limit (≤ 27 bits in 10 s), and local search on the real objective.
   - Item 2: exhaustive proxy audit; energy does not track distance to the factors.
   - Item 3: every ground state is a factorisation; raw versus repaired (one factor right) success are reported separately.
   - Item 4: the inherited bit lengths, the preprocessing, λ and the anneal length are stated together with what they already achieve.
   - Item 5: the referees factor N itself, unreduced.
   - Item 6: everything is classically simulated by construction.
   - Items 7 and 8: bootstrap CIs over 5 instances per size; a uniform guess seeded per instance at equal evaluations through the same decoder, which also removes the "quantum" structure.
   - Item 9 has no object here.
   - Not done: a second instance seed and a GA at equal evaluations.

## 7. Reproduce

```
cd experiments/51-qubo-factoring-annealing
uv sync
uv run pytest -q                  # 21 tests, ≈ 16 s (incl. a --quick smoke run)
uv run python run.py --quick      # ≈ 12 s
uv run python run.py              # ≈ 14 min on a loaded laptop (815 s)
uv run python run.py --replot     # redraw the figures from results/results.json
uv run python run.py --reaggregate   # recompute every summary from the stored per-instance records
uv run python run.py --rerun-named   # re-run only the literature-integer section (deterministic seeds)
```

`results/results.json` holds every number above (`metrics`) and the per-instance records (`details`); `results/run.log` is the console log of the committed run.

## References

- Shor, P. W. "Polynomial-time algorithms for prime factorization and discrete logarithms on a quantum computer", SIAM J. Comput. 26, 1484 (1997), arXiv:quant-ph/9508027.
- Gidney, C., Ekerå, M. "How to factor 2048 bit RSA integers in 8 hours using 20 million noisy qubits", Quantum 5, 433 (2021), arXiv:1905.09749.
- Gidney, C. "How to factor 2048 bit RSA integers with less than a million noisy qubits", arXiv:2505.15917 (2025).
- Smolin, J. A., Smith, G., Vargo, A. "Oversimplifying quantum factoring", Nature 499, 163 (2013); preprint "Pretending to factor large numbers on a quantum computer", arXiv:1301.7007.
- Burges, C. J. C. "Factoring as optimization", Microsoft Research technical report MSR-TR-2002-83 (2002).
- Schaller, G., Schützhold, R. "The role of symmetries in adiabatic quantum algorithms", Quantum Inf. Comput. 10, 109 (2010), arXiv:0708.1882.
- Xu, N., Zhu, J., Lu, D., Zhou, X., Peng, X., Du, J. "Quantum factorization of 143 on a dipolar-coupling nuclear magnetic resonance system", PRL 108, 130501 (2012).
- Dattani, N. S., Bryans, N. "Quantum factorization of 56153 with only 4 qubits", arXiv:1411.6758 (2014).
- Dridi, R., Alghassi, H. "Prime factorization using quantum annealing and computational algebraic geometry", Sci. Rep. 7, 43048 (2017), arXiv:1604.05796.
- Jiang, S., Britt, K. A., McCaskey, A. J., Humble, T. S., Kais, S. "Quantum annealing for prime factorization", Sci. Rep. 8, 17667 (2018), arXiv:1804.02733.
- Peng, W. C., Wang, B. N., Hu, F., Wang, Y. J., Fang, X. J., Chen, X. Y., Wang, C. "Factoring larger integers with fewer qubits via quantum annealing with optimized parameters", Sci. China Phys. Mech. Astron. 62, 060311 (2019).
- Wang, B., Hu, F., Yao, H., Wang, C. "Prime factorization algorithm based on parameter optimization of Ising model", Sci. Rep. 10, 7106 (2020).
- Wang, C. et al. "Quantum annealing public key cryptographic attack algorithm based on D-Wave Advantage", Chinese Journal of Computers (2024) (2 269 753, "22-bit RSA integer").
- Wang, C., Yu, J., Pei, Z., Wang, Q., Hong, C. "A first successful factorization of RSA-2048 integer by D-Wave quantum computer", Tsinghua Sci. Technol. 30(3), 1270 (2025).
- Willsch, D., Hanussek, P., Hoever, G., Willsch, M., Jin, F., De Raedt, H., Michielsen, K. "The state of factoring on quantum computers", arXiv:2410.14397 (2024).
- Rosenberg, I. G. "Reduction of bivalent maximization to the quadratic case", Cahiers du Centre d'Études de Recherche Opérationnelle 17, 71 (1975).
- Pollard, J. M. "A Monte Carlo method for factorization", BIT 15, 331 (1975); Brent, R. P. "An improved Monte Carlo factorization algorithm", BIT 20, 176 (1980).
- Goto, H. et al. "High-performance combinatorial optimization based on classical mechanics", Sci. Adv. 7, eabe7953 (2021).
- Santoro, G. E., Martoňák, R., Tosatti, E., Car, R. "Theory of quantum annealing of an Ising spin glass", Science 295, 2427 (2002), arXiv:cond-mat/0205280.
- Rønnow, T. F. et al. "Defining and detecting quantum speedup", Science 345, 420 (2014), arXiv:1401.2910.
- Huangfu, Q., Hall, J. A. J. "Parallelizing the dual revised simplex method" (HiGHS), Math. Prog. Comp. 10, 119 (2018).
- Experiment 35 of this repository (SQA and dSB code, copied with attribution).
