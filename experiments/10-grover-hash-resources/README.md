# Grover second-preimage search on a toy Toffoli-mixing hash: exact success probabilities at 14–26 qubits and circuit-level resource extrapolation to 256-bit outputs

**Abstract.** "Grover halves the security of a hash" is repeated in every post-quantum discussion, usually without a circuit. We build a toy sponge-style hash from self-inverse reversible gates only (CNOT shift diffusion, a Toffoli χ-like layer, X round constants) so that one gate list defines both a bit-exact classical function and an in-place quantum permutation P whose inverse is the reversed list; the second-preimage oracle is then O = P⁻¹ · Z_target · P with no output register and no data loading. On state widths w = 8–14 bits with t = w/2 output bits (14–26 qubits including the ancilla ladder for the multi-controlled Z) and 2 or 4 rounds, the exact success probability after k Grover iterations matches sin²((2k+1)θ) to 10⁻¹⁵ for every k, reaching 0.96–0.999 at k_opt = 3–8 with 1 000-shot estimates within ±0.02. The counted cost per iteration is 336–1 022 T gates (7 per Toffoli) and depth 87–261, growing linearly in w × rounds, and the closed-form count model reproduces every simulated circuit exactly. Extrapolated to a 256-bit-state, 24-round sponge truncated to 128 bits (a "quantum 64-bit security" target), one attack needs 2^63.7 iterations, 2^80 T gates and 510 logical qubits: 4 × 10¹⁰ years at 10⁶ logical T/s, 4 × 10⁷ years at 10⁹. Under NIST's MAXDEPTH = 2^64 constraint the attack needs 2^32 parallel instances and 2^96 total gates — the classical 2^128 brute force is only 2^32 harder. The oracle here is the *favourable* case for Grover (pure arithmetic, no QRAM), which is exactly why the numbers are the honest lower bound on what Grover costs against a hash.

## 1. Background & gap

Grover's algorithm (arXiv:quant-ph/9605043) finds a marked input among N with O(√N) oracle calls; Brassard–Høyer–Tapp's collision algorithm (arXiv:quant-ph/9705002) gives O(N^{1/3}) with QRAM. NIST's PQC evaluation defines security categories by the gate cost of Grover key search on AES under a maximum circuit depth (MAXDEPTH ∈ {2^40, 2^64, 2^96}) because Grover does not parallelise (Zalka, arXiv:quant-ph/9711070: p machines give only a √p speedup). Concrete circuits exist for AES (Grassl et al. arXiv:1512.04965; Jaques, Naehrig, Roetteler, Virdia, Eurocrypt 2020, arXiv:1910.01700), SHA-2/SHA-3 (Amy et al. SAC 2016, arXiv:1603.09383), and LowMC; the conclusions are that Grover's quadratic factor is largely eaten by oracle depth and the depth cap (Bernstein "Cost analysis of hash collisions: will quantum computers make SHARCS obsolete?" 2009; Aumasson "Too much crypto" 2019). Recent resource estimates: arXiv:2603.28728, arXiv:2508.17296.

What is rarely shown in one place, at simulable scale, is the whole chain: a hash defined by reversible gates, an in-place oracle without an output register, exact agreement of the simulated success probability with theory, a counted per-iteration cost that a closed-form model reproduces, and the extrapolation with the depth-cap correction. That is this experiment; it complements experiment 05 (Grover on SAT), where the oracle needs one flag qubit per clause.

## 2. Problem formulation

**Toy hash** (`hash.py`). State of w bits, bit i ↔ qubit i. One round: (1) diffusion x ^= x ≪ 1 then x ^= x ≪ 3, implemented as CNOT(i−a → i) for i descending (invertible, in place); (2) Toffoli mixing bit_i ^= bit_{i+1} ∧ bit_{i+2} for i = 0…w−1 sequentially (indices mod w); (3) round constant XOR (X gates). After r rounds, the hash is the t least-significant bits of the state (truncation = compression). Every gate is self-inverse, so P⁻¹ is the reversed gate list. The classical model applies the identical gate list to a bit array; `permutation_table` evaluates all 2^w inputs vectorised.

**Second-preimage problem.** Given x₀, find x ≠ x₀ with h(x) = h(x₀). With t = w/2 the expected number of preimages is M = 2^{w−t} = 2^t (measured: exactly 2^t for every instance here — the truncated toy permutation is perfectly balanced), and Grover needs k_opt = round(π/(4θ) − ½), θ = arcsin √(M/N).

**Oracle** (`grover.py`). Apply P in place on the input register; X on the output bits whose target bit is 0; multi-controlled Z on the t output bits (CCX ladder into t − 2 ancillas, uncomputed); undo the X; apply P⁻¹. Diffusion: H, X, multi-controlled Z on all w qubits (w − 2 ancillas), X, H. Total qubits w + max(w, t) − 2 = 2w − 2.

## 3. Method

- **Exact success probability**: statevector of the k-iteration circuit on qcore `aer`; P(success) = probability mass on the preimage set (ancillas are |0⟩ after uncomputation; asserted in tests). Compared with sin²((2k+1)θ) for k = 0 … k_opt + 3 (w ≤ 12) or 5 points (w = 14, 26 qubits).
- **Shot check**: 1 000 shots of the k_opt circuit, success = sampled x has h(x) = target.
- **Resource counts**: `count_ops`, two-qubit count and depth of one iteration from the qcore IR; T-count = 7 × CCX. `per_iteration_model` gives the closed form CX = 2r(w−1 + w−3), CCX = 2rw + 2(t−2) + 2(w−2), asserted equal to the counted circuit on every instance.
- **Extrapolation** (`resources.py`): iterations k = π/4 √(2^t/M), total T = k × T/iteration, wall time at 10⁶ and 10⁹ logical T gates/s, and the depth-cap correction: with sequential depth k·d_iter and cap D, (k·d_iter/D)² parallel instances (Zalka), reported as log₂ instances and log₂ total gate cost for D ∈ {2^40, 2^64, 2^96}.
- **Classical baselines**: brute-force preimage over 2^w (numpy), and the birthday statistics of the truncated hash (expected colliding pairs N(N−1)/2^{t+1}).

## 4. Experimental setup

| item | value |
|---|---|
| w / t / rounds | w ∈ {8, 10, 12, 14}, t = w/2, rounds ∈ {2, 4}; seeds 0 |
| qubits | 2w − 2 = 14, 18, 22, 26 |
| Grover k | 0 … k_opt + 3 (w ≤ 12); {0, 1, k_opt − 1, k_opt, k_opt + 1} (w = 14) |
| shots | 1 000 at k_opt |
| backend | `aer` statevector |
| analytic counts | w ∈ {16, 24, 32, 64, 128, 256} from the count model (w = 16 would need 30 qubits) |
| hardware | Apple Silicon laptop, Python 3.13 |
| wall-clock, full run | 511 s (w = 14: 127 s and 232 s for the two round counts) |
| wall-clock, `--quick` (w ∈ {8, 10}, 2 rounds) | ≈ 5 s |

## 5. Results

### 5.1 Simulated Grover runs

| rounds | w | t | qubits | M | k_opt | P(success) at k_opt | 1 000-shot estimate | max \|P − theory\| over k | hash gates | CX / iter | CCX / iter | T / iter | depth / iter | sim time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 8 | 4 | 14 | 16 | 3 | 0.9613 | 0.973 | 2 × 10⁻¹⁵ | 49 | 48 | 48 | 336 | 87 | 0.1 s |
| 2 | 10 | 5 | 18 | 32 | 4 | 0.9992 | 1.000 | 4 × 10⁻¹⁶ | 63 | 64 | 62 | 434 | 105 | 1.4 s |
| 2 | 12 | 6 | 22 | 64 | 6 | 0.9966 | 0.996 | 3 × 10⁻¹⁶ | 75 | 80 | 76 | 532 | 125 | 18 s |
| 2 | 14 | 7 | 26 | 128 | 8 | 0.9956 | 0.993 | 7 × 10⁻¹⁶ | 89 | 96 | 90 | 630 | 147 | 127 s |
| 4 | 8 | 4 | 14 | 16 | 3 | 0.9613 | 0.959 | 1 × 10⁻¹⁵ | 94 | 96 | 80 | 560 | 153 | 0.1 s |
| 4 | 10 | 5 | 18 | 32 | 4 | 0.9992 | 1.000 | 3 × 10⁻¹⁶ | 122 | 128 | 102 | 714 | 189 | 1.2 s |
| 4 | 12 | 6 | 22 | 64 | 6 | 0.9966 | 0.998 | 4 × 10⁻¹⁶ | 148 | 160 | 124 | 868 | 227 | 28 s |
| 4 | 14 | 7 | 26 | 128 | 8 | 0.9956 | 0.994 | 8 × 10⁻¹⁶ | 175 | 192 | 146 | 1 022 | 261 | 232 s |

The truncated hash is exactly balanced (every t-bit output has 2^{w−t} preimages, no empty outputs) for all instances, so M = 2^t and k_opt depends only on t. Classical brute force over 2^w takes 0.02–0.23 ms.

![success vs iterations](results/success_vs_iterations.png)

### 5.2 Per-iteration cost model (4 rounds), counted for w ≤ 14 and closed-form beyond

| w | 8 | 10 | 12 | 14 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| CX / iteration | 96 | 128 | 160 | 192 | 224 | 480 | 992 | 2 016 | 4 064 |
| CCX / iteration | 80 | 102 | 124 | 146 | 168 | 344 | 696 | 1 400 | 2 808 |
| T / iteration | 560 | 714 | 868 | 1 022 | 1 176 | 2 408 | 4 872 | 9 800 | 19 656 |
| qubits | 14 | 18 | 22 | 26 | 30 | 62 | 126 | 254 | 510 |

![resources vs w](results/resources_vs_w.png)

### 5.3 Extrapolation to cryptographic sizes (24 rounds, T per CCX = 7, M = 1)

| target | qubits | T / iteration | log₂ iterations | log₂ total T | years @ 10⁶ T/s | years @ 10⁹ T/s | MAXDEPTH 2^64: log₂ instances / log₂ gates | MAXDEPTH 2^40: log₂ instances / log₂ gates |
|---|---|---|---|---|---|---|---|---|
| w = 128, t = 64 | 254 | 45 640 | 31.7 | 47.1 | 4.9 | 0.005 | 0 / 47.1 | 14.3 / 54.3 |
| w = 256, t = 128 | 510 | 91 336 | 63.7 | 80.1 | 4.2 × 10¹⁰ | 4.2 × 10⁷ | 32.3 / 96.3 | 80.3 / 120 |
| w = 256, t = 256 | 510 | 93 128 | 128 | 144 | 7.9 × 10²⁹ | 7.9 × 10²⁶ | 160 / 224 | 208 / 248 |
| w = 512, t = 256 | 1 022 | 182 728 | 128 | 145 | 1.6 × 10³⁰ | 1.6 × 10²⁷ | 162 / 226 | 210 / 250 |
| w = 1600, t = 256 (SHA-3-like state) | 3 198 | 563 528 | 128 | 147 | 4.8 × 10³⁰ | 4.8 × 10²⁷ | 166 / 230 | 214 / 254 |

## 6. Discussion & limitations

1. **The algorithm works exactly as advertised** — the point of the simulated part is not that (it could not fail on a statevector) but that the whole construction is verified end to end: the classical hash equals the circuit bit for bit, the oracle marks exactly the preimages with all ancillas returned to |0⟩, and the counted costs equal the closed-form model, so the extrapolation rests on audited numbers.
2. **What the extrapolation says.** A 128-bit-truncated hash keeps 2^63.7 sequential Grover iterations ≈ 2^80 T gates; with a T-factory delivering 10⁹ T/s (well beyond any 2026 roadmap) that is 4 × 10⁷ years. Under NIST's 2^64 depth cap, the attack needs 2^32 parallel copies and 2^96 gates, i.e. only 2^32 cheaper than the classical 2^128 — matching the NIST/Jaques et al. conclusion for AES-128 that the Grover "halving" is a depth-unconstrained idealisation. A 256-bit output is untouchable at any assumption (2^144 T gates).
3. **Why this is the optimistic case.** The oracle is pure reversible arithmetic on the input register: no output register, no QRAM, no data loading, one multi-controlled Z. Real hashes add modular additions (SHA-2) or 1 600-bit states (SHA-3) — our χ-like layer is a Toffoli per bit per round, cheaper than either. Every simplification favours Grover; the cost still dwarfs classical brute force once depth is accounted for.
4. **Collision search** (two arbitrary colliding inputs) is not simulated: BHT needs a QRAM-held table of 2^{t/3} hashes, and the honest accounting (Bernstein 2009) shows classical parallel collision search beats it in cost per unit hardware. We report the birthday statistics of the toy hash instead.
5. **Limitations.** Toy hash with no cryptographic claim (2–4 rounds; 24 assumed for extrapolation); T-count uses 7 T per Toffoli (4 with measurement-based decompositions; a factor < 2); depth counted on the IR (no routing overhead); the depth-cap correction uses T-count as the sequential-depth proxy for one iteration (real T-depth is lower, real gate depth with routing higher); w = 16+ counted, not simulated (2w − 2 qubits); M = 1 assumed in the extrapolation (second preimage of a non-degenerate hash).

## 7. Reproduce

```
cd experiments/10-grover-hash-resources
uv sync
uv run pytest -q                 # permutation, circuit == classical bit-exactly, oracle phases, success == theory, count model
uv run python run.py --quick     # w ∈ {8, 10}, ~5 s
uv run python run.py             # w ∈ {8..14}, 2 and 4 rounds, ~9 min (26-qubit runs dominate)
```

Outputs: `results/results.json` (per-instance curves, counts, analytic model, extrapolations), `results/success_vs_iterations.png`, `results/resources_vs_w.png`.

## References

- Grover. A fast quantum mechanical algorithm for database search. STOC 1996. arXiv:quant-ph/9605043.
- Brassard, Høyer, Tapp. Quantum algorithm for the collision problem. arXiv:quant-ph/9705002.
- Zalka. Grover's quantum searching algorithm is optimal. PRA 60, 2746 (1999). arXiv:quant-ph/9711070.
- Grassl, Langenberg, Roetteler, Steinwandt. Applying Grover's algorithm to AES: quantum resource estimates. PQCrypto 2016. arXiv:1512.04965.
- Jaques, Naehrig, Roetteler, Virdia. Implementing Grover oracles for quantum key search on AES and LowMC. Eurocrypt 2020. arXiv:1910.01700.
- Amy, Di Matteo, Gheorghiu, Mosca, Parent, Schanck. Estimating the cost of generic quantum pre-image attacks on SHA-2 and SHA-3. SAC 2016. arXiv:1603.09383.
- Bernstein. Cost analysis of hash collisions: will quantum computers make SHARCS obsolete? SHARCS 2009.
- Aumasson. Too much crypto. 2019. NIST PQC call for proposals (security categories, MAXDEPTH).
- Amy, Maslov, Mosca, Roetteler. A meet-in-the-middle algorithm for fast synthesis of depth-optimal quantum circuits (T-count of Toffoli). IEEE TCAD 2013. arXiv:1206.0758.
- Resource estimates 2025–2026: arXiv:2603.28728, arXiv:2508.17296.
