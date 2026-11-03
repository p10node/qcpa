# Shor's algorithm end to end at N ≤ 35: a Toffoli-level modular exponentiation, period-finding success against theory, and the logical-resource gap to RSA-2048

**Abstract.** Shor's algorithm is the canonical exponential quantum speedup, yet its small demonstrations usually compile the answer into the circuit. We build the modular exponentiation for N ∈ {15, 21, 33, 35} as a generic Toffoli-level gate list in qcore — VBE-structure controlled multipliers from Cuccaro ripple-carry adders, 3n + 4 = 16–22 qubits with one control qubit — verify all 64 controlled-U_c blocks bit-exactly against the permutation matrix of x → c·x mod N (26 of them also as Aer statevectors, error ≤ 8 × 10⁻¹⁷), and run full-QFT order finding at the gate level on up to 23 qubits. Gate-level circuits, an exact simulation driven by the verified blocks for every base and every counting width m ≤ 2n + 2, the one-control-qubit semiclassical QPE with emulated feed-forward, and the closed-form QPE distribution agree to ≤ 7 × 10⁻¹³; at m = 2n one run recovers the order with probability 0.41–0.50 (mean over bases; every base between (4/π²)φ(r)/r and φ(r)/r) and the lcm of two runs 0.70–0.76, against 0.014–0.037 for uniformly random outcomes pushed through the same continued fractions (13–30×). But a *factor* of N — what hardware demonstrations report — comes out of one random-outcome attempt about as often as out of one Shor run (0.560 vs 0.561 at N = 33, 0.57 vs 0.60 at N = 21), because luck — gcd(a, N) and gcd(a^{d/2} ± 1, N) for random d — is large at these N and falls below 0.003 only from 24 bits on (0/4 000 at 32 bits); trial division and Pollard–Brent need 0.2–3 µs. The counted cost fits 51.8 n³ Toffolis (log-log slope 3.00): 4.5 × 10¹¹ Toffolis and 6 148 logical qubits at 2048 bits, 170× the Toffolis of Gidney–Ekerå 2019 at the same qubit count and 69× the Toffolis and 4.4× the qubits of Gidney 2025; of the 4.6-decade qubit gap between our 22-qubit circuit and Gidney's 897 864-qubit machine, 2.45 decades are problem size, 2.81 error correction and −0.64 the arithmetic construction — the textbook numbers hold exactly, and nothing measurable at N ≤ 35 moves a crossover that even our naive fault-tolerant model places beyond 416 bits.

## 1. Background & gap

Shor's algorithm (Shor, SIAM J. Comput. 26, 1484 (1997), arXiv:quant-ph/9508027) reduces factoring N to finding the
order r of a random base a modulo N: quantum phase estimation (QPE) on the modular-multiplication unitary
U_a|x⟩ = |a·x mod N⟩ returns y with y/2^m ≈ s/r, continued fractions recover r, and gcd(a^{r/2} ± 1, N) splits N
whenever r is even and a^{r/2} ≢ −1. Kitaev's phase estimation (arXiv:quant-ph/9511026) and the semiclassical Fourier
transform of Griffiths & Niu (PRL 76, 3228 (1996), arXiv:quant-ph/9511007) reduce the 2n-qubit counting register to a
single recycled control qubit with classical feed-forward. Everything else is reversible arithmetic: Vedral, Barenco &
Ekert (PRA 54, 147 (1996), arXiv:quant-ph/9511018) gave the first explicit modular exponentiation from plain adders;
Beauregard (QIC 3, 175 (2003), arXiv:quant-ph/0205095) reached 2n + 3 qubits with QFT adders; Häner, Roetteler &
Svore (arXiv:1611.07995) 2n + 2 qubits with Toffoli-based constant adders; Gidney & Ekerå (Quantum 5, 433 (2021),
arXiv:1905.09749) brought RSA-2048 to 3n + 0.002 n lg n logical qubits, 0.3 n³ + 0.0005 n³ lg n Toffolis and
"20 million noisy qubits, 8 hours"; Chevignard, Fouque & Schrottenloher (CRYPTO 2025, IACR ePrint 2024/222) cut the
logical qubits to n/2 + o(n) (1 730 at 2048 bits) at the price of ≈ 40 runs of 2³⁶ Toffolis; and Gidney
(arXiv:2505.15917, 2025) combined approximate residue arithmetic, yoked surface codes and magic-state cultivation into
"less than a million noisy qubits, less than a week" (1 399 logical qubits, 6.5 × 10⁹ Toffolis, 897 864 physical
qubits, ≈ 5 days, his Table 5 and §3.2). Regev's multidimensional variant (arXiv:2308.06572) changes the asymptotics,
not the arithmetic bottleneck.

The experimental record is small and mostly *compiled*: N = 15 in NMR (Vandersypen et al., Nature 2001), photonics
(Lanyon et al., PRL 2007) and trapped ions with a recycled control qubit (Monz et al., Science 2016); N = 21 with qubit
recycling in photonics (Martín-López et al., Nature Photonics 2012) and on IBM devices (Skosana & Tame, Sci. Rep.
2021). Smolin, Smith & Vargo ("Oversimplifying quantum factoring", Nature 499, 163 (2013), arXiv:1301.7007) showed
that a circuit compiled with knowledge of r can "factor" any N with a coin flip — the honest test of a demonstration
is whether U_a is a generic multiplier for an arbitrary constant, not a permutation chosen because the answer is known.
Classically the record moved from RSA-250 (829 bits, February 2020, ≈ 2 700 core-years of CADO-NFS; Boudot, Gaudry,
Guillevic, Heninger, Thomé & Zimmermann, CRYPTO 2020) to RSA-260 (862 bits, 3 September 2026, ≈ 4 900 GPU-days with
a GPU port of the number field sieve; E. Lu, Cognition blog, 9 September 2026) and RSA-896 (896 bits, 19 September
2026, ≈ 30 GPU-years; S. A. Weis, blog post) — both GNFS with engineering, no new mathematics.

What is missing at laptop scale is one place where (i) the modular exponentiation is a generic, Toffoli-level gate list
that a simulator executes, verified against the exact permutation x → a·x mod N for every constant it is ever
called with; (ii) the success probability of order finding is measured exactly, for every valid base and every
counting width, against the closed-form QPE distribution and the textbook bound, for both the full-QFT and the
one-control-qubit semiclassical versions; (iii) a null model — uniformly random measurement outcomes through the same
classical post-processing — says how much of the "success" is luck at these N; and (iv) the counted gates are fitted
in n and set next to the 2019–2025 RSA-2048 estimates, separating what better arithmetic buys from what error
correction costs. That is this folder. Experiment 10 is the Grover analogue (resource accounting of a gate-level
oracle); this one does the same for the other canonical cryptanalytic algorithm.

## 2. Problem formulation

**Order finding.** For odd composite N with n = ⌈log₂ N⌉ bits and a ∈ Z_N^* (2 ≤ a ≤ N − 1, gcd(a, N) = 1), the order
is r = min{k > 0 : a^k ≡ 1 (mod N)}. With an m-qubit counting register (Q = 2^m) the QPE state after the controlled
multiplications is Q^{−1/2} Σ_k |k⟩|a^k mod N⟩; after the inverse QFT the outcome y has the closed-form distribution

P(y) = Q⁻² Σ_{b=0}^{r−1} sin²(π M_b r y / Q) / sin²(π r y / Q),  M_b = #{k < Q : k ≡ b (mod r)},

which depends on (r, m) only, not on a or N.

**Post-processing.** d(y) = denominator of the closest fraction to y/Q with denominator < N (continued fractions,
`Fraction.limit_denominator(N − 1)`). For Q ≥ N² and |y/Q − s/r| ≤ 1/(2Q) this is r / gcd(s, r). Four classical
read-outs are scored: (a) *one run*: d(y) = r; (b) *lcm of two runs*: lcm(d(y₁), d(y₂)) = r; (c) *CF + small
multiples*: the smallest k ≤ n with a^{k·d} ≡ 1 gives k·d = r (a polynomial classical completion); (d) *a factor
from one run*: d even and gcd(a^{d/2} ± 1, N) ∉ {1, N} (true or not d = r).

**Bounds.** If y lies at the nearest integer to sQ/r its probability is ≥ 4/(π² r), so with Q ≥ N² one run recovers r
with probability ≥ (4/π²)·φ(r)/r (the coprime s), and at most ≈ φ(r)/r; two independent runs succeed in the ideal
limit with probability J₂(r)/r² = Π_{p|r}(1 − p⁻²) (gcd(s₁, s₂, r) = 1). A base is *good* if r is even and
a^{r/2} ≢ −1 (mod N); for N with k distinct odd prime factors the CRT argument gives P(good) ≥ 1 − 2^{1−k} (= ½ for
semiprimes).

**Null model.** The same post-processing applied to y drawn uniformly from [0, Q): how often does luck alone produce r,
a verified multiple of r, or a factor of N?

## 3. Method

**Construction** (`arithmetic.py`). Registers x (n qubits, starts at |1⟩), acc (n + 1, the top bit is the carry /
two's-complement sign), K (n, classical constants are XOR-loaded into it with X / CX / CCX), the Cuccaro carry-in
ancilla c₀ and a comparison flag: 3n + 3 work qubits, + 1 control qubit for the semiclassical version (16, 19, 22, 22
qubits for N = 15, 21, 33, 35) or + m counting qubits for the full-QFT version.

- *Adder*: the Cuccaro–Draper–Kutin–Moulton ripple-carry adder (arXiv:quant-ph/0410184; MAJ / 2-CNOT UMA),
  acc ← acc + K mod 2^{n+1} with the carry XOR-ed into acc's top bit: 2n CCX, 4n + 1 CX. Subtraction is the reversed
  gate list (every gate used here is self-inverse).
- *Modular adder* acc ← (acc + k) mod N controlled on (c, x_i): Beauregard's seven steps with ripple-carry adders —
  +k, −N, copy the sign to the flag, +N controlled by the flag, −k, uncompute the flag from the complemented sign, +k.
  Constants are loaded into K by CCX (two controls), CX (the flag) or X (uncontrolled N).
- *Controlled multiplier* (VBE structure): acc ← Σ_i x_i·(a·2^i mod N) mod N (n modular adders), controlled swap
  x ↔ acc, then the reversed multiplier by a⁻¹ mod N clears acc: |c⟩|x⟩|0⟩ → |c⟩|a^c x mod N⟩|0⟩ for x < N.
- *Exponentiation*: block j is the controlled multiplier for the constant a^{2^j} mod N, computed classically by
  repeated squaring (polynomial; this is the standard compilation and does not use r). The block for constant c is
  the same generic circuit for every c ∈ Z_N^*, including c = 1.
- *Closed-form count per block*: CCX = 20n² + 6 Σ_i [pop(a 2^i mod N) + pop(a⁻¹ 2^i mod N)], CSWAP = n,
  CX = 2n(20n + 7 + 2 pop(N)), X = 2n(2 pop(N) + 2) — asserted equal to the built gate list on every block used and
  every audited size. With constants of average popcount n/2 a block costs 26n² + n Toffolis and the 2n-block
  exponentiation 52n³ + 2n². No optimisation is applied (no windowing, no measurement-based uncomputation, no
  load/unload cancellation): this is the textbook construction, which is the point of the comparison in §5.8.

**Verification layers.**
1. *Bit-sliced simulation of the gate list* (`bitsim.py`). A circuit of X / CX / CCX / CSWAP gates maps basis states
   to basis states with amplitude 1, so executing the gate list on all inputs (control ∈ {0, 1}, x ∈ [0, 2^n),
   ancillas 0) *is* an exact simulation of the block. Every block for every c ∈ Z_N^* is compared with the N × N
   permutation matrix of x → c·x mod N built independently in numpy (qcore has no arbitrary-unitary gate, so the
   reference cannot be a qcore circuit); the ancillas must return to 0 and the control must be untouched.
2. *Statevector with phases on the qcore backend* (`aer`): H on the control and on x (all 2^{n+1} inputs at once,
   including x ≥ N), the block, and the statevector compared amplitude by amplitude with the bit-level permutation —
   at 16–22 qubits.
3. *Full-QFT circuits on the backend*: H on m counting qubits, the m blocks, the inverse QFT (H, CP, SWAP), exact
   probabilities from the `aer` statevector, marginal over the counting register — up to 23 qubits.

**Order-finding simulation.** Beyond 23 qubits the full circuit is not simulable as a statevector, but it does not need
to be: after the blocks the state is Q^{−1/2} Σ_k |k⟩|f(k)⟩|0⟩ with f(k) the gate-level permutation tables composed
along the bits of k, and the inverse QFT acts on the counting register only. The *table path*
(`qpe_distribution_from_tables`) computes P(y) exactly from the verified tables and an FFT per work value; it is
checked against the gate-level Aer runs and against the closed form for every (a, m). The *semiclassical* QPE
(Kitaev / Griffiths–Niu) cannot run on a qcore backend because the IR has no classically-controlled gates; we emulate
it with our own numpy statevector over (control) ⊗ (x register), using the same gate-level tables for the controlled
multiplications: round k applies U^{2^{m−1−k}}, the phase P(ω_k) with ω_k = −2π (y mod 2^k)/2^{k+1} from the bits
already measured, H, a projective measurement sampled with a seeded RNG, and collapse (`semiclassical_sample`).
Its exact outcome distribution is also computed by enumerating all 2^m branches (`semiclassical_exact`). Each round
is also emitted as a qcore circuit (H, block, P, H, measure, reset) for counting.

**Metrics.** For each N, base a and width m ∈ {1, …, 2n + 2}: the exact probabilities of events (a)–(d), the
textbook bound and ideal values; at m = 2n additionally `shots` semiclassical samples and `shots` uniform outcomes
per base (each seeded per (seed, N, a)), with Wilson 95 % intervals (the percentile bootstrap is also stored; it
collapses to [0, 0] when a rare event has no hits) and a coverage check of the exact value. Bootstrap CIs over bases
for the means. A factoring *pipeline* draws a uniformly from [2, N − 1]: gcd(a, N) > 1 is a classical win, otherwise
one quantum run (or one uniform draw) feeds (d).

**Classical referees.** Trial division, Pollard's rho with Brent's cycle detection (both timed, median of 2 000 calls)
and brute-force order finding at the experiment's N; Pollard–Brent on random balanced semiprimes up to 80 bits for the
scaling; the GNFS heuristic L_N[1/3, (64/9)^{1/3}] (o(1) dropped) anchored on RSA-250's 2 700 core-years, checked
against the RSA-260 authors' own CPU-equivalent estimate.

**Resource extrapolation.** One block for a random n-bit semiprime at n ∈ {4, …, 48}: built, counted (Toffoli, CX,
depth and Toffoli depth on the IR) and verified (all x < N for n ≤ 12, 256 random x above); the whole exponentiation
from the verified model; polynomial fits in n; evaluation at 512–3 072 bits. A deliberately naive surface-code model
turns logical counts into physical ones: sequential Toffolis at the 10 µs reaction time of the 2019–2025 estimates,
1 µs cycles, P_L(d) = 0.1 (p/0.01)^{(d+1)/2} per logical qubit per cycle at p = 10⁻³ (the usual heuristic, e.g.
Fowler et al., PRA 86, 032324 (2012), arXiv:1208.0928), the smallest odd d with total failure ≤ 0.1, and
2(d + 1)² physical qubits per logical qubit (data patches only — no routing, no factories). The model is calibrated by
feeding it the published logical counts and runtimes.

## 4. Experimental setup

- **Hardware / software.** One Apple Silicon laptop (macOS-27.0.1-arm64, Python 3.13.5), shared with several other
  experiment builds during the run (load average 15–50 on the machine); qcore `aer` statevector backend, seed 0; own
  numpy for the bit-sliced simulator, the permutation-matrix references, the table-path QPE and the semiclassical
  emulation. Two features are used outside the qcore IR and are written here in numpy for that reason: an
  arbitrary-unitary / permutation reference (qcore has no arbitrary-unitary gate) and classically controlled gates for
  the semiclassical feed-forward (qcore's IR has none).
- **Instances.** N ∈ {15, 21, 33, 35} (n = 4, 5, 6, 6 bits), every base a ∈ Z_N^* other than 1 (7, 11, 19, 23 bases), every
  constant c ∈ Z_N^* compiled as a block (8, 12, 20, 24 blocks). Counting widths m = 1 … 2n + 2.
- **Gate-level backend runs.** Blocks with phases: all blocks for N = 15 (16 qubits) and N = 21 (19 qubits), three
  per N for 33 and 35 (22 qubits; c = 1, 2 and N − 1). Full-QFT circuits: (N, a, m) = (15, 7, 8) — the textbook
  configuration, 23 qubits, 9 841 gates — (15, 11, 6), (21, 2, 3), (21, 4, 3) at 21 qubits and (35, 2, 1) at 22.
- **Sampled arms** (m = 2n): 2 000 semiclassical shots and 2 000 uniform outcomes per (N, a), RNGs seeded by
  (seed, N, a, arm); two-run lcm events use consecutive pairs (1 000 pairs). Wilson 95 % intervals per event, bootstrap
  (2 000 resamples) over bases for the means.
- **Luck scaling.** Random semiprimes of 6–64 bits (8 per size; ≤ 10 bits drawn uniformly from all odd semiprimes of
  that length, above that balanced p, q), 4 000 attempts per size, each with a uniform base and a uniform y on
  m = 2·bits.
- **Classical.** Medians of 2 000 calls for trial division / Pollard–Brent / brute-force order at the experiment's N;
  Pollard–Brent on 5 random balanced semiprimes per size, 16–80 bits.
- **Resources.** One audited block per n ∈ {4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 24, 32, 40, 48}; fits of the 2n-block
  exponentiation on these 15 sizes; extrapolation to 512, 1 024, 2 048 and 3 072 bits.
- **Wall-clock (measured, full run).** 501 s: block audits 158 s (of which Aer 157 s), gate-level full-QFT runs 319 s
  (the 23-qubit circuit 165 s), order finding for all bases and widths incl. 2 000-shot sampled arms 15 s, luck
  scaling 1 s, classical 2 s, resources 3 s. `--quick` (N ∈ {15, 21}, 200 shots, 18–20-qubit gate-level runs):
  10–16 s (two clean runs at different machine load). Tests: 22 in 7–15 s.

## 5. Results

### 5.1 The compiled blocks are exactly x → c·x mod N

| N  | n | qubits / block | blocks (c ∈ Z_N^*) | all = permutation matrix | Toffoli / block | depth / block | Aer-checked blocks (time) | max amp. error | dirty ancillas on x ≥ N inputs |
|----|---|----------------|--------------------|--------------------------|-----------------|---------------|---------------------------|----------------|--------------------------------|
| 15 | 4 | 16             | 8                  | yes                      | 372–468         | 901–940       | 8 (2 s)                   | 8 × 10⁻¹⁷      | 8/16                           |
| 21 | 5 | 19             | 12                 | yes                      | 565–649         | 1377–1421     | 12 (19 s)                 | 8 × 10⁻¹⁷      | 132/264                        |
| 33 | 6 | 22             | 20                 | yes                      | 798–930         | 1951–2018     | 3 (52 s)                  | 7 × 10⁻¹⁷      | 620/1240                       |
| 35 | 6 | 22             | 24                 | yes                      | 798–942         | 1951–2022     | 3 (84 s)                  | 7 × 10⁻¹⁷      | 696/1392                       |

Every block, for every constant it is ever called with (c = 1 included), maps (control, x < N, ancillas 0) to
(control, c^control·x mod N, ancillas 0) — checked on all 2N valid inputs against the independently built N × N
permutation matrix, and with phases on Aer for 26 blocks (all 2^{n+1} inputs in superposition). The closed-form count
model equals the built gate list for all 64 blocks. Inputs x ≥ N with the control on leave garbage in the ancillas
(exactly the control-on half of those inputs): the VBE uncomputation assumes x < N. Shor's register never leaves the
orbit of 1, so this is irrelevant here, but it means the block is a correct U_c only on the subspace x < N — the
usual and sufficient condition.

### 5.2 Gate-level full-QFT circuits agree with the verified tables and with theory

| N  | a  | m | qubits | gates | Toffoli | depth | Aer time | max dev. gate vs table | max dev. gate vs theory | TV(2 000 shots, exact) |
|----|----|---|--------|-------|---------|-------|----------|------------------------|-------------------------|------------------------|
| 15 | 7  | 8 | 23     | 9 841 | 3 072   | 7 274 | 165 s    | 8 × 10⁻¹⁷              | 8 × 10⁻¹⁷               | 0.011                  |
| 15 | 11 | 6 | 21     | 7 399 | 2 328   | 5 466 | 38 s     | 1 × 10⁻¹⁶              | 1 × 10⁻¹⁶               | 0.005                  |
| 21 | 2  | 3 | 21     | 5 408 | 1 767   | 4 172 | 32 s     | 3 × 10⁻¹⁷              | 2 × 10⁻¹⁶               | 0.029                  |
| 21 | 4  | 3 | 21     | 5 408 | 1 767   | 4 171 | 47 s     | 3 × 10⁻¹⁷              | 2 × 10⁻¹⁶               | 0.016                  |
| 35 | 2  | 1 | 22     | 2 517 | 822     | 1 955 | 36 s     | 0                      | 0                       | 0.013                  |

The (15, 7, 8) row is Shor's algorithm for 15 as the textbook draws it — eight counting qubits, eight controlled
multipliers (six of them by a^{2^j} ≡ 1, still the full generic circuit), the inverse QFT — at 23 qubits and
3 072 Toffolis. For N = 21 the order r = 6 does not divide 2^m, so the m = 3 runs test the non-trivial peak shape;
beyond 23 qubits the table path takes over (it agrees with these runs to 10⁻¹⁶ and with the closed form for every
(a, m) below).

![QPE outcome distribution](results/qpe_distribution.png)

### 5.3 Order-finding success at m = 2n against the textbook bound

The outcome distribution depends on (r, m) only, so bases are grouped by order. "Uniform" = the same post-processing
applied to uniformly random y.

| N  | r  | bases | modes                | P(r, one run) | (4/π²)φ(r)/r | φ(r)/r | P(r, lcm 2 runs) | J₂(r)/r² | P(r, CF + k ≤ n) | uniform: one run | uniform: lcm 2 |
|----|----|-------|----------------------|---------------|--------------|--------|------------------|----------|------------------|------------------|----------------|
| 15 | 2  | 3     | 2 good, 1 a^(r/2)=-1 | 0.500         | 0.203        | 0.500  | 0.750            | 0.750    | 1.000            | 0.0352           | 0.0065         |
| 15 | 4  | 4     | 4 good               | 0.500         | 0.203        | 0.500  | 0.750            | 0.750    | 1.000            | 0.0391           | 0.0101         |
| 21 | 2  | 3     | 2 good, 1 a^(r/2)=-1 | 0.500         | 0.203        | 0.500  | 0.750            | 0.750    | 1.000            | 0.0264           | 0.0033         |
| 21 | 3  | 2     | 2 odd_r              | 0.655         | 0.270        | 0.667  | 0.865            | 0.889    | 0.988            | 0.0332           | 0.0044         |
| 21 | 6  | 6     | 4 good, 2 a^(r/2)=-1 | 0.322         | 0.135        | 0.333  | 0.639            | 0.667    | 0.816            | 0.0176           | 0.0059         |
| 33 | 2  | 3     | 2 good, 1 a^(r/2)=-1 | 0.500         | 0.203        | 0.500  | 0.750            | 0.750    | 1.000            | 0.0164           | 0.0013         |
| 33 | 5  | 4     | 4 odd_r              | 0.793         | 0.324        | 0.800  | 0.946            | 0.960    | 0.993            | 0.0273           | 0.0025         |
| 33 | 10 | 12    | 4 a^(r/2)=-1, 8 good | 0.393         | 0.162        | 0.400  | 0.703            | 0.720    | 0.889            | 0.0146           | 0.0033         |
| 35 | 2  | 3     | 2 good, 1 a^(r/2)=-1 | 0.500         | 0.203        | 0.500  | 0.750            | 0.750    | 1.000            | 0.0154           | 0.0011         |
| 35 | 3  | 2     | 2 odd_r              | 0.662         | 0.270        | 0.667  | 0.879            | 0.889    | 0.995            | 0.0200           | 0.0016         |
| 35 | 4  | 4     | 4 good               | 0.500         | 0.203        | 0.500  | 0.750            | 0.750    | 1.000            | 0.0156           | 0.0016         |
| 35 | 6  | 6     | 4 good, 2 a^(r/2)=-1 | 0.329         | 0.135        | 0.333  | 0.655            | 0.667    | 0.993            | 0.0112           | 0.0022         |
| 35 | 12 | 8     | 8 good               | 0.326         | 0.135        | 0.333  | 0.648            | 0.667    | 0.905            | 0.0127           | 0.0035         |

Every exact single-run probability lies between the textbook lower bound (4/π²)φ(r)/r and the ideal φ(r)/r, within
0.012 of the ideal; the two-run lcm is within 0.03 of J₂(r)/r². The bound is loose by π²/4 ≈ 2.5× because at
m = 2n the peaks are sharp: what limits one run is gcd(s, r) > 1, not the QFT. For powers of two dividing Q (N = 15, r = 2, 4) the peaks are exact and the probabilities are exactly ½ and ¾.

| N  | max dev. table vs theory (all a, all m) | max TV(semiclassical, full QFT), m = 2n | exact inside Wilson 95 % CI: Shor / uniform | inside bootstrap CI: Shor / uniform |
|----|-----------------------------------------|-----------------------------------------|---------------------------------------------|-------------------------------------|
| 15 | 1 × 10⁻²⁷                               | 0                                       | 1.00 / 0.96                                 | 1.00 / 0.93                         |
| 21 | 7 × 10⁻¹⁴                               | 1 × 10⁻¹⁶                               | 1.00 / 0.98                                 | 1.00 / 0.95                         |
| 33 | 7 × 10⁻¹³                               | 2 × 10⁻¹⁶                               | 0.93 / 0.89                                 | 0.92 / 0.87                         |
| 35 | 3 × 10⁻¹³                               | 9 × 10⁻¹⁷                               | 1.00 / 0.98                                 | 1.00 / 0.93                         |

The semiclassical procedure (one control qubit, 2n sequential measurements, feed-forward phase corrections) has
exactly the full-QFT outcome distribution (Griffiths–Niu), here to 2 × 10⁻¹⁶ by branch enumeration for every base;
its 2 000-shot samples bracket the exact values as often as 95 % intervals should: 0 misses out of 28, 44 and 92
events for N = 15, 21, 35 and 5 of 76 (four bases) for N = 33 on the Shor side, 1–8 per N on the uniform side. The
four events of one base share their samples, so misses come in groups; the percentile bootstrap undercovers rare
uniform events (it collapses to [0, 0] without hits), which is why Wilson intervals are the reported ones. Examples:

| N  | a | r  | event           | exact (Shor) | semiclassical, 2 000 shots [95 % CI] | exact (uniform y) | uniform, 2 000 draws [95 % CI] |
|----|---|----|-----------------|--------------|--------------------------------------|-------------------|--------------------------------|
| 15 | 7 | 4  | r, one run      | 0.500        | 0.489 [0.468, 0.511]                 | 0.039             | 0.044 [0.036, 0.054]           |
| 15 | 7 | 4  | r, lcm 2 runs   | 0.750        | 0.749 [0.721, 0.775]                 | 0.010             | 0.006 [0.003, 0.013]           |
| 15 | 7 | 4  | factor, one run | 0.750        | 0.754 [0.735, 0.773]                 | 0.309             | 0.323 [0.302, 0.343]           |
| 21 | 2 | 6  | r, one run      | 0.322        | 0.304 [0.284, 0.325]                 | 0.018             | 0.017 [0.012, 0.024]           |
| 21 | 2 | 6  | r, lcm 2 runs   | 0.639        | 0.612 [0.581, 0.642]                 | 0.006             | 0.007 [0.003, 0.014]           |
| 21 | 2 | 6  | factor, one run | 0.493        | 0.479 [0.457, 0.501]                 | 0.343             | 0.325 [0.304, 0.345]           |
| 33 | 2 | 10 | r, one run      | 0.393        | 0.393 [0.371, 0.414]                 | 0.015             | 0.013 [0.008, 0.018]           |
| 33 | 2 | 10 | factor, one run | 0.103        | 0.100 [0.087, 0.113]                 | 0.301             | 0.325 [0.304, 0.345]           |
| 35 | 2 | 12 | r, one run      | 0.326        | 0.335 [0.315, 0.356]                 | 0.013             | 0.015 [0.011, 0.022]           |
| 35 | 2 | 12 | r, lcm 2 runs   | 0.648        | 0.668 [0.638, 0.696]                 | 0.003             | 0.004 [0.002, 0.010]           |
| 35 | 2 | 12 | factor, one run | 0.658        | 0.666 [0.646, 0.687]                 | 0.192             | 0.191 [0.174, 0.208]           |

N = 33, a = 2 is a bad base (r = 10, 2⁵ ≡ −1 mod 33): Shor finds the order 39 % of the time and a factor only 10 %
(from the partial periods d = 2), while random outcomes find a factor 30 % of the time.

### 5.4 Counting-register width: where the success comes from

Exact, mean over coprime bases, "Shor / uniform y" in each cell (all m in `results.json` and the figure).

| N  | event (mean over coprime bases) | m = 1         | m = n         | m = n + 2     | m = 2n        | m = 2n + 2    |
|----|---------------------------------|---------------|---------------|---------------|---------------|---------------|
| 15 | r, one run                      | 0.214 / 0.214 | 0.500 / 0.098 | 0.500 / 0.038 | 0.500 / 0.037 | 0.500 / 0.040 |
|    | r, lcm of 2 runs                | 0.321 / 0.321 | 0.750 / 0.032 | 0.750 / 0.009 | 0.750 / 0.009 | 0.750 / 0.009 |
|    | r, CF + k ≤ n                   | 1.000 / 1.000 | 1.000 / 0.196 | 1.000 / 0.143 | 1.000 / 0.132 | 1.000 / 0.133 |
|    | a factor, one run               | 0.429 / 0.429 | 0.571 / 0.232 | 0.571 / 0.210 | 0.571 / 0.240 | 0.571 / 0.252 |
| 21 | r, one run                      | 0.136 / 0.136 | 0.136 / 0.009 | 0.364 / 0.021 | 0.431 / 0.023 | 0.437 / 0.023 |
|    | r, lcm of 2 runs                | 0.205 / 0.205 | 0.205 / 0.001 | 0.567 / 0.004 | 0.710 / 0.005 | 0.725 / 0.005 |
|    | r, CF + k ≤ n                   | 0.636 / 0.636 | 0.425 / 0.040 | 0.808 / 0.075 | 0.898 / 0.078 | 0.906 / 0.079 |
|    | a factor, one run               | 0.455 / 0.455 | 0.516 / 0.472 | 0.291 / 0.234 | 0.302 / 0.256 | 0.303 / 0.256 |
| 33 | r, one run                      | 0.079 / 0.079 | 0.153 / 0.009 | 0.410 / 0.020 | 0.494 / 0.018 | 0.498 / 0.018 |
|    | r, lcm of 2 runs                | 0.118 / 0.118 | 0.196 / 0.002 | 0.581 / 0.004 | 0.761 / 0.003 | 0.772 / 0.003 |
|    | r, CF + k ≤ n                   | 0.579 / 0.579 | 0.449 / 0.056 | 0.816 / 0.065 | 0.929 / 0.057 | 0.935 / 0.056 |
|    | a factor, one run               | 0.474 / 0.474 | 0.368 / 0.410 | 0.274 / 0.323 | 0.284 / 0.282 | 0.284 / 0.282 |
| 35 | r, one run                      | 0.065 / 0.065 | 0.152 / 0.007 | 0.355 / 0.015 | 0.409 / 0.014 | 0.412 / 0.014 |
|    | r, lcm of 2 runs                | 0.098 / 0.098 | 0.228 / 0.001 | 0.577 / 0.002 | 0.701 / 0.002 | 0.709 / 0.002 |
|    | r, CF + k ≤ n                   | 0.783 / 0.783 | 0.508 / 0.041 | 0.884 / 0.062 | 0.965 / 0.067 | 0.969 / 0.066 |
|    | a factor, one run               | 0.304 / 0.304 | 0.492 / 0.417 | 0.478 / 0.281 | 0.504 / 0.242 | 0.506 / 0.243 |

![success vs counting width](results/success_vs_width.png)

Three things are visible. (i) Order recovery separates Shor from luck at every m ≥ n (5–22× at m = n, 13–30× at
m = 2n) and saturates early: at m = n + 2, 83–100 % of the m = 2n single-run success is reached, and m = 2n + 2 adds
≤ 0.006. (ii) The "CF + small multiples" completion is partly a classical solver at these N: at
m = 1 (no phase information at all) it recovers r for 0.58–1.00 of the bases, because many orders are ≤ n and
trying a^k for k ≤ n finds them — the same "repair is the solver" artefact as `docs/04` §2 item 8, so it is reported but never
used as the headline. (iii) "A factor from one run" separates them weakly or not at all — at m = 2n 0.571 vs 0.240
(N = 15), 0.302 vs 0.256 (N = 21), 0.284 vs 0.282 (N = 33), 0.504 vs 0.242 (N = 35): random d's split N through
gcd(a^{d/2} ± 1, N) almost as often as true periods do — and at small m (where d ∈ {1, 2, 4}) the uniform control
factors N = 33 with probability up to 0.82 (m = 5): with d = 2 the classical step computes gcd(a ± 1, 33), and one
of a − 1, a + 1 is always divisible by 3.

### 5.5 Failure modes and the factoring pipeline

| N  | coprime bases | odd r | a^{r/2} ≡ −1 | good (fraction) | bound 1 − 2^{1−k} | mean P(r, one run), Shor [bootstrap CI] | same, uniform y         | ratio |
|----|---------------|-------|--------------|-----------------|-------------------|-----------------------------------------|-------------------------|-------|
| 15 | 7             | 0     | 1            | 6 (0.86)        | 0.50              | 0.500 [0.500, 0.500]                    | 0.0374 [0.0357, 0.0385] | 13×   |
| 21 | 11            | 2     | 3            | 6 (0.55)        | 0.50              | 0.431 [0.354, 0.508]                    | 0.0228 [0.0192, 0.0265] | 19×   |
| 33 | 19            | 4     | 5            | 10 (0.53)       | 0.50              | 0.494 [0.431, 0.573]                    | 0.0176 [0.0155, 0.0202] | 28×   |
| 35 | 23            | 2     | 3            | 18 (0.78)       | 0.50              | 0.409 [0.365, 0.453]                    | 0.0138 [0.0129, 0.0149] | 30×   |

| N  | gcd(a, N) > 1 alone | factor: gcd or 1 Shor run | factor: gcd or 1 uniform draw | good bases: Shor / uniform | bad bases: Shor / uniform |
|----|---------------------|---------------------------|-------------------------------|----------------------------|---------------------------|
| 15 | 0.462               | 0.769                     | 0.591                         | 0.667 / 0.280              | 0.000 / 0.000             |
| 21 | 0.421               | 0.596                     | 0.569                         | 0.495 / 0.275              | 0.070 / 0.234             |
| 33 | 0.387               | 0.561                     | 0.560                         | 0.497 / 0.295              | 0.047 / 0.268             |
| 35 | 0.303               | 0.654                     | 0.472                         | 0.625 / 0.244              | 0.069 / 0.237             |

The good-base fraction respects the CRT bound (0.53–0.86 ≥ 0.50). The pipeline draws a uniformly from [2, N − 1]:
at these N a random base already shares a factor with N 30–46 % of the time, and the attempt that follows succeeds
with one uniform y almost as often as with one Shor run. Shor wins clearly only on good bases (0.50–0.67 vs
0.24–0.30); on bad bases — odd r or a^{r/2} ≡ −1 — the *correct* period is useless and random outcomes do better
(0.23–0.27 vs 0.05–0.07 at N ≥ 21; both 0 at N = 15, whose only bad base is 14 ≡ −1). A demonstration that reports "N was factored" at N ≤ 35 therefore carries almost no
evidence of period finding; the order-recovery probability (13–30× the null) does.

### 5.6 How fast does luck die?

| bits | draws | uniform y: a factor (incl. gcd luck) | uniform y gives a^d ≡ 1 | random a shares a factor |
|------|-------|--------------------------------------|-------------------------|--------------------------|
| 6    | 4000  | 0.4828 [0.4673, 0.4982]              | 0.0747 [0.0670, 0.0833] | 0.3093 [0.2951, 0.3238]  |
| 8    | 4000  | 0.3900 [0.3750, 0.4052]              | 0.0350 [0.0297, 0.0412] | 0.2177 [0.2052, 0.2308]  |
| 10   | 4000  | 0.3400 [0.3255, 0.3548]              | 0.0152 [0.0119, 0.0195] | 0.1878 [0.1759, 0.2001]  |
| 12   | 4000  | 0.1022 [0.0932, 0.1120]              | 0.0065 [0.0044, 0.0095] | 0.0400 [0.0344, 0.0465]  |
| 16   | 4000  | 0.0333 [0.0281, 0.0393]              | 0.0005 [0.0001, 0.0018] | 0.0115 [0.0086, 0.0153]  |
| 20   | 4000  | 0.0090 [0.0065, 0.0124]              | 0.0000 [0.0000, 0.0010] | 0.0030 [0.0017, 0.0052]  |
| 24   | 4000  | 0.0025 [0.0014, 0.0046]              | 0.0000 [0.0000, 0.0010] | 0.0008 [0.0003, 0.0022]  |
| 32   | 4000  | 0.0000 [0.0000, 0.0010]              | 0.0000 [0.0000, 0.0010] | 0.0000 [0.0000, 0.0010]  |
| 48   | 4000  | 0.0000 [0.0000, 0.0010]              | 0.0000 [0.0000, 0.0010] | 0.0000 [0.0000, 0.0010]  |
| 64   | 4000  | 0.0000 [0.0000, 0.0010]              | 0.0000 [0.0000, 0.0010] | 0.0000 [0.0000, 0.0010]  |

Wilson 95 % intervals. The null's factoring rate falls ≈ 12× per 8 bits between 8 and 24 bits and is below 0.003
from 24 bits on; a verified period by luck is gone by 20 bits (0/4 000). ≤ 10-bit rows include unbalanced
semiprimes (3·q, 5·q), which is why they are high. Any honest small-N claim must be made where this column is ≈ 0,
i.e. at ≥ 24–32 bits — 76–100 logical qubits with this construction's semiclassical layout, far beyond a statevector.

![luck vs size](results/luck_vs_bits.png)

### 5.7 Classical referees

| N  | trial division (µs) | Pollard–Brent (µs) | brute-force order (µs) | a → r  |
|----|---------------------|--------------------|------------------------|--------|
| 15 | 0.17                | 3.12               | 0.29                   | 2 → 4  |
| 21 | 0.17                | 3.10               | 0.38                   | 2 → 6  |
| 33 | 0.17                | 3.02               | 0.58                   | 2 → 10 |
| 35 | 0.25                | 3.12               | 0.67                   | 2 → 12 |

| bits                 | 16      | 24      | 32      | 40      | 48      | 56      | 64       | 72        | 80        |
|----------------------|---------|---------|---------|---------|---------|---------|----------|-----------|-----------|
| Pollard–Brent median | 0.01 ms | 0.01 ms | 0.09 ms | 0.30 ms | 0.64 ms | 3.07 ms | 19.63 ms | 137.64 ms | 191.52 ms |

Brute-force classical order finding — the exact subroutine Shor replaces — takes 0.3–0.7 µs at N ≤ 35; one 22-qubit
block on Aer takes 15–30 s, the 23-qubit full circuit 165 s. Pure-Python Pollard–Brent factors balanced 80-bit
semiprimes in 0.2 s. The GNFS heuristic anchored on RSA-250 (2 700 core-years at 829 bits) predicts 6 951
core-years for RSA-260; the authors of the 2026 GPU run estimate 7 010 CPU core-year equivalents (0.8 % apart), so
near the anchor the L[1/3] ratio is reliable. It gives 5.4 × 10⁵ core-years at 1 024 bits and 6.3 × 10¹⁴ at 2 048
(the o(1) term is dropped; far from the anchor these are order-of-magnitude numbers).

### 5.8 Counted resources, fits and the gap to RSA-2048

| N  | n | qubits (semiclassical) | qubits (full QFT, m = 2n) | Toffoli (mean over a) | range      | CX-equivalent (a = 2) | T (7 per Toffoli) | depth  | Toffoli depth | mid-circuit meas. |
|----|---|------------------------|---------------------------|-----------------------|------------|-----------------------|-------------------|--------|---------------|-------------------|
| 15 | 4 | 16                     | 23                        | 3 031                 | 2976–3072  | 24 068                | 20 832            | 7 236  | 2 675         | 8                 |
| 21 | 5 | 19                     | 28                        | 5 862                 | 5674–5950  | 46 845                | 41 230            | 13 917 | 5 357         | 10                |
| 33 | 6 | 22                     | 33                        | 10 516                | 9696–10728 | 82 554                | 73 962            | 23 944 | 9 501         | 12                |
| 35 | 6 | 22                     | 33                        | 10 419                | 9672–10776 | 83 094                | 74 256            | 23 760 | 9 447         | 12                |

Depth and Toffoli depth are of the full-QFT circuit for a = 2 on the IR (no routing); the semiclassical version has
the same gates plus 2n measurements, resets and feed-forward phase gates on one control qubit.

Audited blocks (one random n-bit semiprime per size; counted gate list = closed-form model and arithmetic verified on
every one — all x < N up to 12 bits, 256 random x above):

| n  | N               | Toffoli / block | CX / block | depth / block | Toffoli depth / block | inputs verified  |
|----|-----------------|-----------------|------------|---------------|-----------------------|------------------|
| 4  | 15              | 372             | 760        | 901           | 335                   | 15 (all x < N)   |
| 8  | 205             | 1 636           | 2 832      | 3 449         | 1 385                 | 205 (all x < N)  |
| 12 | 2773            | 3 774           | 6 264      | 7 723         | 3 207                 | 2773 (all x < N) |
| 16 | 49163           | 6 642           | 10 784     | 13 504        | 5 587                 | 256 random       |
| 24 | 13335233        | 14 976          | 24 624     | 30 243        | 12 629                | 256 random       |
| 32 | 2245728379      | 26 656          | 43 584     | 53 633        | 22 536                | 256 random       |
| 48 | 151813375448167 | 59 358          | 96 864     | 119 995       | 50 408                | 256 random       |

(all 15 sizes in `results.json`). Least-squares fits over the 15 sizes: exponentiation Toffolis
51.8 n³ − 4.5 n² (max relative residual 0.095 — popcount fluctuations of the constants at small n; log-log slope
3.00; closed form with mean popcount 52 n³ + 2 n²), block depth 51.7 n² + 18.2 n (slope 1.98), Toffoli depth per
block 21.9 n² + 0.8 n — the ripple-carry chain makes the circuit almost fully sequential (Toffoli depth
0.85–0.91 × Toffoli count).

| construction (RSA-2048)                    | logical qubits | Toffolis                      | Toffoli / meas. depth    | physical qubits              | runtime               | naive model on its logical counts |
|--------------------------------------------|----------------|-------------------------------|--------------------------|------------------------------|-----------------------|-----------------------------------|
| this work (counted model, fit, n = 2048)   | 6 148          | 4.45 × 10¹¹                   | 3.76 × 10¹¹              | 14.2 M (naive model, d = 33) | 44 days (naive model) | —                                 |
| Gidney & Ekerå 2019                        | 6 189          | 2.62 × 10⁹                    | 2.14 × 10⁹ (meas. depth) | 20 M                         | 8 h                   | 11.1 M                            |
| Chevignard–Fouque–Schrottenloher 2025      | 1 730          | 2³⁶ per run × 40 = 2.7 × 10¹² | —                        | —                            | —                     | —                                 |
| Gidney 2025                                | 1 399          | 6.5 × 10⁹                     | —                        | 897 864                      | ≈ 5 days              | 2.5 M                             |
| Beauregard 2003 / Häner et al. 2017        | 4 099 / 4 098  | O(n³ lg n) gates              | —                        | —                            | —                     | —                                 |

The literature rows are the papers' own numbers (Gidney–Ekerå from their formulas at n = 2048). The naive
surface-code model reproduces the published physical counts within 0.56× (GE2019, which also budgets routing and
factories) and 2.8× (Gidney 2025, whose yoked codes store idle qubits more densely) when fed their logical counts and
runtimes — good enough for orders of magnitude, not for engineering.

| factor (log₁₀)                                     | qubits (22 logical → 897 864 physical) | Toffolis (10 419 → 6.5 × 10⁹)            |
|----------------------------------------------------|----------------------------------------|------------------------------------------|
| problem size (ours at n = 6 → 2048)                | +2.45                                  | +7.63                                    |
| arithmetic construction (ours → Gidney 2025)       | −0.64                                  | −1.84                                    |
| arithmetic construction (ours → Gidney–Ekerå 2019) | 0.00                                   | −2.23                                    |
| error correction (Gidney 2025: physical / logical) | +2.81                                  | 0 in count; 66 µs wall-clock per Toffoli |
| error correction (Gidney–Ekerå 2019)               | +3.51                                  | 0 in count; 11 µs per Toffoli            |
| total, our N = 35 circuit → Gidney 2025 machine    | +4.61                                  | +5.80                                    |

In logical spacetime (qubits × Toffolis) our construction is 10^2.23 = 168× Gidney–Ekerå 2019 and
10^2.48 = 301× Gidney 2025; on the same naive surface-code model its physical spacetime is 93× and 139× theirs
(5.3 × 10¹³ vs 5.8 × 10¹¹ and 3.8 × 10¹¹ qubit-seconds).

| bits | logical qubits | Toffolis    | Toffoli depth | d  | physical (data patches) | runtime (days) | GNFS core-years (L[1/3] from RSA-250) |
|------|----------------|-------------|---------------|----|-------------------------|----------------|---------------------------------------|
| 512  | 1 540          | 6.95 × 10⁹  | 5.88 × 10⁹    | 27 | 2.4 M                   | 0.7            | 0.0721                                |
| 1024 | 3 076          | 5.56 × 10¹⁰ | 4.70 × 10¹⁰   | 31 | 6.3 M                   | 5.4            | 5.40 × 10⁵                            |
| 2048 | 6 148          | 4.45 × 10¹¹ | 3.76 × 10¹¹   | 33 | 14.2 M                  | 43.5           | 6.29 × 10¹⁴                           |
| 3072 | 9 220          | 1.50 × 10¹² | 1.27 × 10¹²   | 35 | 23.9 M                  | 146.9          | 2.38 × 10²¹                           |

Under the naive model (sequential Toffolis at the 10 µs reaction time) our construction would overtake one CPU core
running GNFS at 416 bits and 10⁶ cores at 896 bits — on a fault-tolerant machine with millions of physical qubits
(2.4 M at 512 bits, 6.3 M at 1 024) that does not exist. Near 416 bits the L-extrapolation is 400 bits from its
anchor, so that crossover is indicative only.

![resources vs bits](results/resources_vs_bits.png)

### 5.9 Checklist (`docs/04` §5) before the discussion

1. *Strongest classical method + exact answer.* Trial division and Pollard–Brent factor every N here exactly in
   0.2–3 µs; brute-force order finding 0.3–0.7 µs; GNFS (the record method) is represented by its complexity formula
   anchored on RSA-250 and checked against RSA-260.
2. *Proxy vs real objective.* The encoding is the arithmetic: every compiled block is audited against the exact
   permutation matrix (§5.1), the table path against gate-level runs and the closed form (§5.2–5.3). The headline
   metric is order recovery, because "a factor was found" is a proxy that random outcomes satisfy as often (§5.5).
3. *Feasibility / raw vs repaired.* Ancillas are clean on the valid subspace and dirty off it (reported). Raw
   one-run CF, two-run lcm and the CF + multiples completion are reported separately; the completion is shown to be
   partly a classical solver (0.58–1.00 at m = 1).
4. *Inherited classical input.* The constants a^{2^j} mod N and a⁻¹ mod N come from classical repeated squaring and
   the extended Euclid algorithm (polynomial); the order r is never used to build a circuit, and the same generic
   block is compiled for every constant including 1 (the Smolin–Smith–Vargo shortcut is not taken).
5. *Lossy pre-processing.* None.
6. *Simulability.* Everything is classically simulable: ≤ 23 qubits as statevectors, and at any size the
   exponentiation is a permutation circuit whose state is one basis state per counting value. Claims are about exact
   agreement with theory and counted resources, not about quantum hardware.
7. *Seeds, CIs, structure-removing control.* Exact distributions throughout; sampled arms with Wilson intervals
   (coverage checked), bootstrap over bases; the uniform-outcome control removes the quantum interference while
   keeping the post-processing.
8. *Equal budget.* The uniform control uses the same number of outcomes (2 000) per (N, a) through the same
   continued fractions, seeded per instance.
9. *Structural claims.* None beyond the counted circuit; "bad bases" and "luck" are defined by explicit number
   theory and checked by brute force in the tests.
10. *Classical exact-size limit.* Exact classical factoring is instantaneous at these N; Pollard–Brent stays
    sub-second to 80 bits in pure Python; GNFS reached 896 bits in 2026 (≈ 30 GPU-years).

## 6. Discussion & limitations

1. **The textbook holds exactly — which is the point of checking it.** A noiseless simulation of a correct circuit
   cannot disagree with theory; what the agreement to ≤ 7 × 10⁻¹³ establishes is that the *counted* circuit is the
   correct one: a generic multiplier for every constant, clean ancillas, the right QFT convention, the right
   feed-forward angles. The resource numbers of §5.8 rest on gate lists that compute x → a·x mod N, not on a formula.
2. **At N ≤ 35 "factored" is not evidence of period finding.** Random outcomes through the same continued fractions,
   together with the gcd(a, N) shortcut every Shor implementation performs first, factor N = 21 and 33 as often as a
   noiseless Shor run (0.57 vs 0.60, 0.560 vs 0.561 per attempt), and for small counting widths far more often. The
   statistic that separates them is the probability of recovering the *order* (13–30× the null at m = 2n). This is the
   quantitative version of Smolin, Smith & Vargo's warning, and it applies to every hardware report at these sizes:
   report P(order) against the uniform-outcome null on the same post-processing, or factor numbers of ≥ 24–32 bits
   where the null is ≈ 0 (§5.6).
3. **What a counting register of 2n qubits buys.** The 2n prescription is conservative at these N: n + 2 counting
   qubits reach 83–100 % of the single-run success and 2n + 2 adds nothing; the semiclassical version has exactly the
   same distribution with 3n + 4 instead of 5n + 3 qubits, at the price of 2n mid-circuit measurements with
   feed-forward — the operation the repository's hardware runs found to be the dominant uncalibrated error on
   `ibm_fez` (`docs/05` §5, experiments 39–49).
4. **The resource gap, split.** The textbook construction costs 52 n³ Toffolis because every modular addition is five
   full ripple-carry adders and every multiplication is done twice (compute, uncompute). Gidney–Ekerå's windowed
   arithmetic, coset representation and measurement-based uncomputation remove a factor 170 in Toffolis at the same
   qubit count; Gidney 2025 trades 2.5× more Toffolis than GE2019 for 4.4× fewer qubits than either. That arithmetic
   factor is real but it is the *removable* part: on the qubit axis it is −0.64 of 4.61 decades from our 22-qubit
   circuit to an RSA-2048 machine, while error correction is +2.81 (+3.51 in GE2019's layout) and problem size +2.45.
   On the operation axis, problem size alone is 7.6 decades of Toffolis; error correction adds no gates but sets
   their price (11–66 µs of wall-clock per logical Toffoli on 0.9–20 million physical qubits in the published
   designs). No amount of laptop-scale work changes either of those two dominant terms.
5. **Crossover.** Even granting a fault-tolerant machine, our textbook circuit would only beat one CPU core of GNFS
   above ≈ 416 bits and a 10⁶-core cluster above ≈ 896 bits (the size of the current classical record, factored in
   2026 with ≈ 30 GPU-years), with 2–6 million physical qubits; with the 2019–2025 constructions the same machine
   class factors RSA-2048 in hours to days. The crossover is a question of building ≈ 10⁶ physical qubits at 10⁻³
   error, not of algorithmic evidence at small N.
6. **Limitations.** (a) Noiseless: no device noise, no decoherence during the feed-forward latency. (b) Blocks are
   compiled per constant a^{2^j} mod N by classical repeated squaring (standard and polynomial, but it means the
   circuit for each (N, a) is different). (c) The arithmetic is deliberately unoptimised (no windowing, no
   load/unload cancellation, no measurement-based uncomputation, no approximate arithmetic); the 52 n³ is an upper
   reference, not a competitive estimate. (d) T-counts use 7 per Toffoli (4 with Gidney's measurement-based
   uncomputation, arXiv:1709.06648); depth is on the IR without routing. (e) The full-QFT circuits beyond 23 qubits
   are computed by the table path, which is exact for this circuit class and checked against the gate-level runs,
   but is not a gate-level statevector. (f) The semiclassical QPE is emulated in numpy because the qcore IR has no
   classically controlled gates; its rounds are emitted as qcore circuits for counting only. (g) The surface-code
   model is naive (data patches only, sequential Toffolis at a fixed reaction time, a heuristic P_L(d)); it lands
   within 0.56–2.8× of the published physical counts and is used for orders of magnitude only. (h) The GNFS numbers
   drop the o(1) term and are anchored on one record; they agree with the RSA-260 authors' own estimate to 0.8 % but
   become order-of-magnitude far from 829 bits. (i) Ancillas are not restored for x ≥ N (irrelevant for Shor's orbit
   of 1, but a general-purpose U_a would need a comparator).

## 7. Reproduce

```
cd experiments/50-shor-factoring-resources
uv sync
uv run pytest -q                 # 22 tests: adder / modular adder exhaustive, every block = permutation matrix,
                                 # count model = gate list, depth counter = qcore, phases on the numpy backend,
                                 # QFT convention, gate level = tables = theory, semiclassical = full QFT,
                                 # continued fractions, textbook bound, base classification, classical factorers, smoke run
uv run python run.py --quick     # N ∈ {15, 21}, 200 shots, 18–20-qubit gate-level checks: 10–16 s
uv run python run.py             # N ∈ {15, 21, 33, 35}, 2 000 shots, 23-qubit gate-level run: ≈ 8.5 min loaded
uv run python run.py --resume    # reuse finished Aer results from <out>/partial.json after an interruption
```

Options: `--backend {aer, numpy, …}` (gate-level arm), `--seed`, `--shots`, `--Ns`, `--out`.

Outputs: `results/results.json` (config, every block's audit, gate-level runs, per-base sweeps and sampled arms,
luck scaling, classical timings, counted / fitted / extrapolated resources, literature rows, gap decomposition,
crossover curve), `results/run.log`, `results/success_vs_width.png`, `results/qpe_distribution.png`,
`results/resources_vs_bits.png`, `results/luck_vs_bits.png`.

## References

- P. W. Shor. Polynomial-time algorithms for prime factorization and discrete logarithms on a quantum computer. SIAM J. Comput. 26, 1484 (1997). arXiv:quant-ph/9508027.
- A. Yu. Kitaev. Quantum measurements and the Abelian stabilizer problem. arXiv:quant-ph/9511026 (1995).
- R. B. Griffiths, C.-S. Niu. Semiclassical Fourier transform for quantum computation. PRL 76, 3228 (1996). arXiv:quant-ph/9511007.
- V. Vedral, A. Barenco, A. Ekert. Quantum networks for elementary arithmetic operations. PRA 54, 147 (1996). arXiv:quant-ph/9511018.
- S. Beauregard. Circuit for Shor's algorithm using 2n+3 qubits. QIC 3, 175 (2003). arXiv:quant-ph/0205095.
- S. A. Cuccaro, T. G. Draper, S. A. Kutin, D. P. Moulton. A new quantum ripple-carry addition circuit. arXiv:quant-ph/0410184 (2004).
- T. Häner, M. Roetteler, K. M. Svore. Factoring using 2n+2 qubits with Toffoli based modular multiplication. QIC 17, 673 (2017). arXiv:1611.07995.
- C. Gidney. Halving the cost of quantum addition. Quantum 2, 74 (2018). arXiv:1709.06648.
- C. Gidney, M. Ekerå. How to factor 2048 bit RSA integers in 8 hours using 20 million noisy qubits. Quantum 5, 433 (2021). arXiv:1905.09749.
- C. Chevignard, P.-A. Fouque, A. Schrottenloher. Reducing the number of qubits in quantum factoring. CRYPTO 2025 (IACR ePrint 2024/222).
- C. Gidney. How to factor 2048 bit RSA integers with less than a million noisy qubits. arXiv:2505.15917 (2025).
- O. Regev. An efficient quantum factoring algorithm. arXiv:2308.06572 (2023).
- A. G. Fowler, M. Mariantoni, J. M. Martinis, A. N. Cleland. Surface codes: towards practical large-scale quantum computation. PRA 86, 032324 (2012). arXiv:1208.0928.
- J. A. Smolin, G. Smith, A. Vargo. Oversimplifying quantum factoring. Nature 499, 163 (2013). arXiv:1301.7007.
- L. M. K. Vandersypen et al. Experimental realization of Shor's quantum factoring algorithm using nuclear magnetic resonance. Nature (2001).
- B. P. Lanyon et al. Experimental demonstration of a compiled version of Shor's algorithm with quantum entanglement. PRL (2007).
- E. Martín-López et al. Experimental realization of Shor's quantum factoring algorithm using qubit recycling. Nature Photonics (2012).
- T. Monz et al. Realization of a scalable Shor algorithm. Science (2016).
- U. Skosana, M. Tame. Demonstration of Shor's factoring algorithm for N = 21 on IBM quantum processors. Sci. Rep. (2021).
- F. Boudot, P. Gaudry, A. Guillevic, N. Heninger, E. Thomé, P. Zimmermann. Comparing the difficulty of factorization and discrete logarithm: a 240-digit experiment. CRYPTO 2020 (RSA-250: ≈ 2 700 core-years).
- E. Lu. Factoring RSA-260. Cognition blog, 2026-09-09 (factors published; ≈ 4 923 GPU-days; authors' CPU-equivalent estimate 7 010 core-years).
- S. A. Weis. RSA-896. Blog post, saweis.net, September 2026 (≈ 30 GPU-years, CADO-NFS ported to GPUs).
- J. M. Pollard. A Monte Carlo method for factorization. BIT 15, 331 (1975); R. P. Brent. An improved Monte Carlo factorization algorithm. BIT 20, 176 (1980).
- A. K. Lenstra, H. W. Lenstra Jr. (eds.). The development of the number field sieve. LNM 1554, Springer (1993).
