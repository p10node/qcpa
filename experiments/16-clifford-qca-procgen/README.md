# Clifford quantum cellular automata as procedural texture and terrain generators: measurement statistics of 1D/2D stabilizer automata vs. elementary cellular automata and Perlin noise

**Abstract.** Quantum cellular automata (QCA) have been studied as models of physics; procedural content generation (PCG) has been studied with elementary cellular automata and Perlin noise. Nobody has put the two together with the one QCA family that actually scales: *stabilizer* (Clifford) automata, which Stim samples for thousands of cells in milliseconds. We define a partitioned (Margolus) Clifford QCA on rings of up to N = 4096 cells and on 64x64 tori, run four rule families (CZ+H, CX+S, SWAP, random two-cell Clifford) for up to T = 128 steps, measure every cell in the Z and X bases, and characterise the resulting binary textures with the same statistics a PCG practitioner would use: marginal entropy, autocorrelation, two-point mutual information, power-spectrum slope, run-length structure, and for 2D heightmaps gradient histograms and a walkability proxy. The central empirical finding is **quantisation**: per-cell marginals of a stabilizer automaton lie exactly in {0, 1/2, 1} and pairwise mutual information lies exactly in {0, 1} bits (measured deviation ~1e-16 on an exact statevector; adding a single layer of T gates raises it to 3.8e-2 / 1.3e-1). Consequently a Clifford QCA is not a continuous noise field: it is a generator of *binary masks with locally-constrained randomness* — each shot is a uniform sample from a coset of a local F_2 linear code — and its texture statistics are controlled almost entirely by one knob, the fraction h of cells started in superposition, which interpolates between a deterministic classical reversible CA (h = 0) and exactly uniform white noise (h = 1). This is a classical PCG primitive with quantum-mechanical statistics (Gottesman-Knill), not a quantum speedup.

## 1. Background & gap

Quantum cellular automata are a well-developed corner of quantum information: reversible QCA were axiomatised by Schumacher & Werner (quant-ph/0405174) and the field is surveyed by Farrelly (*A review of quantum cellular automata*, Quantum **4**, 368 (2020), arXiv:1904.13318) and Arrighi (arXiv:1904.12956). The literature is almost entirely about physics — universality, causality, index theory, simulation of lattice gauge theories — and almost never about using a QCA to *make something look interesting*.

Procedural content generation, meanwhile, has used classical cellular automata since Wolfram's classification (Rev. Mod. Phys. **55**, 601 (1983)): rule 30 as a random-number source, rule 110 for structured patterns, rule 90 as the linear Sierpinski generator, plus cave-carving majority CAs. The other workhorse is gradient noise (Perlin, SIGGRAPH 1985).

Quantum PCG exists but is small and does not use QCA. Wootton & Pfaffhauser's *Quantum Blur* (arXiv:2112.01646) maps a heightmap into a statevector, applies small rotations and reads it back. Heese's *Quantum Wave Function Collapse* (arXiv:2312.13853, IEEE CG&A 2024) makes a quantum circuit act as a constrained random generator for tile maps. Bultrini & Wootton (arXiv:2508.09683) survey what fault-tolerant machines might one day bring to games. All three need full statevector simulation or hardware, so they live at tens of qubits — far below the 10^3-10^6 cells a texture or terrain needs.

The gap is specific. *Stabilizer* QCA — every gate Clifford, the initial state a product state — are classically samplable by Gottesman-Knill (Gottesman, quant-ph/9807006; Aaronson & Gottesman, quant-ph/0406196) and Stim (Gidney, arXiv:2103.02202) samples them for 10^5 cells. Nobody has (i) used a Clifford QCA as a PCG primitive, or (ii) characterised what its measurement statistics actually look like as a texture, or (iii) compared those statistics head-to-head with rule 30/110/90, Perlin noise and uniform random bits. That is what this experiment does. (The task brief mentioned a "Wolf & Kolb, quantum-inspired PCG" reference; we could not find such a paper and cite Heese 2023 in its place.)

## 2. Problem formulation

### 2.1 The automaton

Cells are qubits on a ring Z_N (or a torus Z_L x Z_L, cell (r,c) -> qubit rL+c). The state is initialised as a product state fixed by two binary patterns:

* `bits` — cells that get an X (the "seed"),
* `h_bits` — cells that then get an H, i.e. that start in |+-> instead of |0/1>. We write **h** for the fraction of such cells; it is the *quantum content* of the initial condition.

One time step is a **Margolus (partitioned) update**: a layer of the same two-cell Clifford gate U on the even pairs (0,1)(2,3)... followed by a layer on the odd pairs (1,2)(3,4)...(N-1,0). In 2D a step is four layers: row-even, row-odd, column-even, column-odd. The update is translation invariant, strictly local and reversible — the standard definition of a partitioned QCA.

### 2.2 Rule families

| rule | two-cell gate U(a,b) | character |
|---|---|---|
| `cz_h` | `CZ(a,b)` then `H(a) H(b)` | cluster-state-like, maximally entangling |
| `cx_s` | `S(a) S(b)` then `CX(a,b)` | CNOT automaton with a phase kick; F_2-linear on computational states |
| `swap` | `SWAP(a,b)` | pure translation, no entanglement (control) |
| `rand_clifford` | `C_a (x) C_b`, then a random entangler from {CX(a,b), CX(b,a), CZ, SWAP}, then `C'_a (x) C'_b`, with each C drawn from {I,H,S,S†,X,√X} | one fixed random Clifford word per `--rule-seed` |

`swap` has a closed form (`qca.swap_translation`): the Margolus partition splits the ring into two sublattices moving in opposite directions, so a cell on an even site is carried +2 sites per step and one on an odd site -2 sites per step. This is the exactness check in the tests.

### 2.3 Measurement channels

After T steps every cell is measured, either in Z (`measure_all`) or in X (an H layer, then `measure_all`). S shots give per-cell marginals p_q = P(outcome_q = 1), pairwise joint distributions, and S independent single-shot binary textures.

### 2.4 What stabilizer statistics can be

For a stabilizer state with stabilizer group S (|S| = 2^N) these are not empirical observations but theorems:

* **Marginals are ternary.** P(z_q = 1) = 1/2 unless ±Z_q ∈ S, in which case it is exactly 0 or 1. So the per-cell "height" ⟨Z_q⟩ ∈ {-1, 0, +1}: a stabilizer heightmap has **at most three levels**.
* **Pairwise mutual information is binary.** The joint law of (z_q, z_q') is uniform on a coset of a subspace of F_2^2, so every entropy in I = H(z_q) + H(z_q') - H(z_q,z_q') is an integer number of bits and **I ∈ {0, 1} bits** exactly. Two cells are either independent or perfectly locked (up to a sign).
* **Pairwise correlation is trinary.** The Pearson correlation of two non-deterministic cells is 0 (independent) or ±1 (Z_q Z_q' ∈ ±S). Our C(r) averages over all pairs at distance r, so C(r) reads out the *fraction of locked pairs* at that distance, not a continuous decay.
* **A single shot is a random codeword.** The outcome string is uniform on an affine subspace of F_2^N (the dual of the Z-only part of S). With a local automaton the constraints are local, so single shots are random codewords of a local linear code — which is precisely what makes them look like a texture rather than white noise.
* **Sampling is classical.** Gottesman-Knill: Clifford + product state + computational measurement is classically simulable. Stim's frame simulator draws shots in O(N T) time. There is **no quantum speedup here**; the quantum mechanics supplies the *rule family and the statistics*, not the compute.

## 3. Method

`src/qca_procgen/` has three modules.

* **`qca.py`** — partitions, seeds, rule words, circuit construction (`qca_body_1d`, `qca_body_2d`), measurement channels (`with_measurement`), sampling (`sample_field` converts qcore's qubit-ordered `counts` into an (S, N) uint8 array), space-time diagrams (`spacetime_1d`), and exact statevector marginals for the small non-Clifford control.
* **`stats.py`** — the texture statistics: mean single-cell Shannon entropy H1; deterministic fraction (cells whose outcome is identical in every shot — an estimator of "±Z_q ∈ S" that errs with probability 2^{1-S}); quantisation deviation (mean distance of the marginals to {0,1/2,1}); autocorrelation C(r) on the ring pooled over shots with the *global* mean and variance (so a constant field has C ≡ 1 by convention) and the correlation length xi (first r with |C(r)| < 1/e, linearly interpolated); pairwise mutual information I(r) estimated per cell and averaged (plug-in estimator, positive bias ~1/(2 S ln 2)); power-spectrum slope (least-squares fit of log10 P(k) vs log10 k over k ≤ N/4 of the shot-averaged periodogram); run-length statistics (mean run length and "structure fraction" = 1 - fraction of cells in runs of length 1; i.i.d. fair bits give 2.0 and 0.75); and for 2D heightmaps the gradient magnitude with periodic central differences, its histogram, the number of distinct levels, the walkable fraction (|grad| < 0.1 on a [0,1]-normalised map) and the largest 4-connected walkable component.
* **`baselines.py`** — elementary CA (`eca_step`/`eca_spacetime`/`eca_field`, vectorised over shots), 1D and 2D Perlin gradient noise with fBm octaves in pure numpy (no extra dependency), and uniform random bits.

**Comparability.** A generator's "field" is (S, N) binary: for a QCA it is S measurement shots of one fixed circuit; for an ECA it is S runs from S independent random initial conditions read out at time T; for Perlin it is S independent fBm realisations thresholded at their median; for `uniform` it is S rows of fair coins. The QCA and the classical baselines therefore randomise over different things (measurement outcomes vs. initial conditions) — this is stated rather than papered over, and the spatial statistics (C(r), spectrum, run lengths) are meaningful for both.

**Backends.** Everything at N ≥ 64 uses `qcore.get_backend("stim")`. The non-Clifford control uses `qcore.get_backend("aer")` with exact statevector probabilities at N ≤ 16. The only direct import outside the backend API is `qcore.providers.stim_clifford.to_stim`, used in the timing block to separate the Python-side IR->Stim conversion from Stim itself; qcore's `Backend` API has no hook for that decomposition.

## 4. Experimental setup

| item | value |
|---|---|
| 1D grid | N ∈ {64, 256, 1024, 4096}, T ∈ {8, 32, 128}, restricted to N·T ≤ 32768 |
| reference point | N = 256, T = 32, h = 0.25, Z basis, 512 shots |
| regime sweep | N = 128, T = 32, h ∈ {0, 0.125, 0.25, 0.5, 1}, Z basis (+ X basis at h = 0.25) |
| 2D | L ∈ {16, 32, 64}, T = 8/8/3, h = 0, 256 shots, heightmap figure at L = 64 |
| gallery | N = 128, 20 time steps, single seeded centre cell, h ∈ {0, 0.25} |
| timing | N ∈ {64 ... 4096}, T = 4, 64 shots, rule `cz_h` |
| non-Clifford control | N ∈ {12, 16}, T = 3, exact statevector, `aer` |
| seed pattern | random, density 0.25 (`--seed` = 0); gallery uses a single centre cell |
| `--rule-seed` | 7 |

Hardware: Apple Silicon laptop (macOS 27, arm64), Python 3.13.5, single process, qcore 0.1.0, Stim 1.16, Qiskit Aer 0.17.

| run | wall-clock |
|---|---|
| `uv run python run.py` (full) | 16 s (819 s before the qcore `to_stim` rewrite) |
| `uv run python run.py --quick` | ~3 s |
| `uv run pytest -q` (24 tests) | ~53 s |

All numbers below are copied from `results/results.json` (seed 0, rule-seed 7).

## 5. Results

### 5.1 One knob: the quantum content h of the initial state

`results.json -> details.regimes`, N = 128, T = 32, 512 shots, Z basis. H1 is the mean single-cell entropy in bits, "det" the fraction of cells with a deterministic outcome, I_max the largest mean mutual information at distance r > 0 (the plug-in estimator's bias floor is 1/(2 S ln2) = 0.0014 bits), "struct" the structure fraction.

| h | cz_h |  | cx_s |  | swap |  | rand_clifford |  |
|---|---|---|---|---|---|---|---|---|
|  | H1 / det | I_max | H1 / det | I_max | H1 / det | I_max | H1 / det | I_max |
| 0.0 | 0.999 / 0.000 | 0.0017 | 0.000 / 1.000 | 0.0000 | 0.000 / 1.000 | 0.0000 | 0.000 / 1.000 | 0.0000 |
| 0.125 | 0.951 / 0.047 | 0.0091 | 0.788 / 0.211 | **0.0865** | 0.164 / 0.836 | 0.0001 | 0.780 / 0.219 | **0.0557** |
| 0.25 | 0.967 / 0.031 | 0.0090 | 0.944 / 0.055 | 0.0248 | 0.281 / 0.719 | 0.0002 | 0.921 / 0.078 | 0.0169 |
| 0.5 | 0.999 / 0.000 | 0.0019 | 0.991 / 0.008 | 0.0019 | 0.507 / 0.492 | 0.0005 | 0.999 / 0.000 | 0.0090 |
| 1.0 | 0.999 / 0.000 | 0.0019 | 0.999 / 0.000 | 0.0019 | 0.999 / 0.000 | 0.0020 | 0.999 / 0.000 | 0.0019 |

Three regimes, and h alone selects them:

* **h = 0 (computational seed) — deterministic classical reversible CA.** `cx_s`, `swap` and `rand_clifford` have det = 1.000: every shot is the same bit string, the automaton is an F_2-linear classical CA and the quantum mechanics has dropped out entirely. `cz_h` is the exception (det = 0.000 even at h = 0) because it applies an H to every cell at every layer, so it manufactures its own superposition.
* **h ≈ 0.125-0.25 — structured stochastic.** Shot-to-shot randomness appears together with genuine correlations: at h = 0.125 `cx_s` reaches I_max = 0.0865 bits and total MI 0.559 bits, 61x the estimator floor, while the marginals stay near-uniform. This is the only regime in which a Clifford QCA produces a texture that is neither frozen nor white.
* **h ≥ 0.5 — exactly uniform.** All four rules hit H1 = 0.999, det = 0.000 and I_max at the bias floor: the outcome distribution is uniform on {0,1}^N and the texture is statistically indistinguishable from fair coins.

`swap` is a clean control throughout: it never entangles, so its deterministic fraction is exactly 1 - h (1.000, 0.836, 0.719, 0.492, 0.000 against realised H densities 0.000, 0.164, 0.281, 0.508, 1.000) and its MI never leaves the floor.

**Measurement channel.** At h = 0.25 the X-basis readout of the entangling rules is *exactly uniform* (`cz_h` 0.999 / 0.000, `cx_s` 0.999 / 0.000, `rand_clifford` 0.998 / 0.000, all at the MI floor), while `swap` simply swaps roles: H1 = 0.718, det = 0.281, i.e. the cells that are deterministic in X are exactly those that are random in Z. The two channels are complementary, not two independent textures.

### 5.2 Texture statistics against the classical baselines

Reference point: N = 256, T = 32, h = 0.25, Z basis, 512 shots (`metrics.summary_at_reference`). xi is the correlation length in cells (a value of 0.63 means "no correlation past one cell"), slope the log-log power-spectrum slope, run the mean run length, struct the structure fraction (i.i.d. fair bits: 2.00 / 0.75).

| generator | H1 | det | q-dev | xi | C(1) | I_max | I_total | slope | run | struct |
|---|---|---|---|---|---|---|---|---|---|---|
| QCA `cz_h` | 0.975 | 0.023 | 0.018 | 0.63 | -0.002 | 0.0016 | 0.044 | +0.00 | 2.00 | 0.749 |
| QCA `cx_s` | 0.913 | 0.086 | 0.015 | 0.63 | +0.000 | 0.0207 | 0.108 | -0.01 | 2.01 | 0.749 |
| QCA `swap` | 0.285 | 0.715 | 0.005 | 0.66 | -0.039 | 0.0002 | 0.003 | -0.01 | 2.27 | 0.760 |
| QCA `rand_clifford` | 0.925 | 0.074 | 0.016 | 0.63 | -0.004 | 0.0131 | 0.140 | +0.01 | 2.00 | 0.752 |
| ECA rule 30 | 0.999 | 0.000 | 0.016 | 0.63 | -0.000 | 0.0017 | 0.045 | -0.01 | 2.01 | 0.749 |
| ECA rule 110 | 0.988 | 0.000 | 0.061 | **0.76** | **+0.166** | 0.0215 | 0.082 | +0.10 | 2.44 | **0.857** |
| ECA rule 90 | 0.999 | 0.000 | 0.017 | 0.63 | -0.004 | 0.0017 | 0.046 | -0.01 | 2.00 | 0.747 |
| Perlin (fBm, 4 octaves) | 0.990 | 0.000 | 0.030 | **5.01** | **+0.824** | **0.6540** | **4.388** | **-1.24** | **11.82** | **0.992** |
| uniform random bits | 0.999 | 0.000 | 0.018 | 0.63 | -0.001 | 0.0017 | 0.045 | -0.00 | 2.01 | 0.750 |

Reading this honestly: **on every spatial statistic the Clifford QCA sit with rule 30, rule 90 and fair coins, not with Perlin.** Correlation length is 0.63 cells, the spectrum is flat, the mean run length is 2.0 and the structure fraction is 0.75 — the signature of i.i.d. bits. Perlin is in a different universe (xi = 5.0 at N = 256 and 20.0 at N = 1024, slope -1.24, I_max 0.65 bits), which is the whole point of gradient noise. Rule 110 is the only *classical* CA that departs from white noise (C(1) = +0.166, struct = 0.857).

What distinguishes the QCA is not C(r) but the two columns no classical generator can move: **det** (0.023-0.715 vs. exactly 0 for every baseline) and **I_max** — `cx_s` (0.0207) and `rand_clifford` (0.0131) sit 9-15x above the 0.0014-bit floor where rule 30, rule 90 and uniform bits sit. A Clifford QCA's structure lives in *hard constraints between cells and in frozen cells*, not in a decaying correlation function.

### 5.3 Scaling in N and T

`details.grid_1d`, Z basis, h = 0.25, 512 shots.

| rule | statistic | N=64 | N=256 | N=1024 | N=4096 | (T = 8) |
|---|---|---|---|---|---|---|
| `cz_h` | det | 0.109 | 0.066 | 0.063 | 0.057 | |
| `cx_s` | det | 0.094 | 0.148 | 0.199 | **0.210** | |
| `swap` | det | 0.734 | 0.715 | 0.747 | 0.751 | |
| `cx_s` | I_max | 0.0791 | 0.0476 | 0.0458 | 0.0396 | |
| `rand_clifford` | I_max | 0.0946 | 0.0437 | 0.0409 | 0.0386 | |

| rule | statistic | T=8 | T=32 | T=128 | (N = 256) |
|---|---|---|---|---|---|
| `cx_s` | det | 0.148 | 0.086 | 0.055 | |
| `cx_s` | I_max | 0.0476 | 0.0207 | 0.0128 | |
| `rand_clifford` | I_max | 0.0437 | 0.0131 | 0.0092 | |
| `cz_h` | H1 | 0.932 | 0.975 | 0.975 | |

Depth destroys structure and width does not create it: mutual information decays monotonically with T (`cx_s`: 0.0476 -> 0.0207 -> 0.0128 bits) while the deterministic fraction settles to an N-independent constant. The statistics have converged by T = 32; at N = 64 they are *exactly* periodic in T (T = 32 and T = 128 give identical values to three decimals for all four rules), the same F_2-linearity that makes elementary rule 90 nilpotent on a ring of size 2^k — our run reproduces that too: rule 90 at N = 64, T = 32 and at N = 256, T = 128 has H1 = 0.000, det = 1.000, C(r) = 1, i.e. the lattice is dead.

### 5.4 2D heightmaps and playability

`details.heightmaps_2d`, L = 64, T = 3, h = 0, 256 shots; slope threshold 0.1 on a [0,1]-normalised map. "levels" is the number of distinct height values, "walk" the walkable fraction, "lcc" the largest connected walkable component.

| generator | per-cell ⟨Z⟩ map |  |  |  | box-smoothed single shot |  |  |
|---|---|---|---|---|---|---|---|
|  | levels | q-dev | walk | lcc | levels | walk | lcc |
| QCA `cz_h` | 53* | 0.025 | 0.365 | 0.013 | 17 | 0.671 | 0.637 |
| QCA `cx_s` | **2** | 0.0000 | 0.255 | 0.003 | 18 | 0.673 | 0.586 |
| QCA `swap` | **2** | 0.0000 | 0.385 | 0.015 | 14 | 0.583 | 0.262 |
| QCA `rand_clifford` | **2** | 0.0000 | 0.248 | 0.003 | 16 | 0.593 | 0.465 |
| Perlin fBm | **4066** | 0.115 | 0.904 | 0.903 | 4083 | 0.979 | 0.979 |
| uniform random bits | 2 | 0.0000 | 0.257 | 0.004 | 17 | 0.718 | 0.705 |

\* `cz_h`'s 53 "levels" are shot noise: its quantisation deviation 0.025 is within the 0.031 sampling standard deviation of a marginal that is exactly 1/2, so its ⟨Z⟩ map is a constant 1/2 to within statistics.

This is the sharpest practical result. A stabilizer ⟨Z⟩ map has **2 (or 3) levels against Perlin's 4066**; its walkable region is shattered (largest component 0.3-1.5 % of the grid, against Perlin's 90 %). Box-smoothing a single shot rescues playability (lcc 0.26-0.64) but only to the level of smoothed random bits (0.705), not Perlin (0.979). **A Clifford QCA is a binary mask generator, not a heightmap generator.**

### 5.5 Quantisation: Clifford vs non-Clifford (exact statevector)

`metrics.nonclifford_summary`, N = 16, T = 3, h = 0.25, exact probabilities from `aer`. "q-dev" is the mean distance of the per-cell marginals to {0, 1/2, 1}; "MI dev" the largest distance of a per-pair mutual information to {0, 1} bits, over all pairs with r ≤ 8.

| automaton | Clifford? | q-dev (mean) | q-dev (max) | MI dev (max) | max pair MI | frac pairs with MI > 0 |
|---|---|---|---|---|---|---|
| `cz_h` | yes | 1.1e-16 | 2.2e-16 | 0.000 | 0.000 | 0.000 |
| `cz_h` + T-gate layer | **no** | **3.8e-2** | **2.5e-1** | **0.130** | 0.130 | 0.023 |
| `cx_s` | yes | 4.9e-17 | 1.1e-16 | 0.000 | **1.000** | 0.062 |
| `cx_s` + T-gate layer | **no** | 2.5e-15 | 4.7e-15 | 0.000 | **1.000** | 0.062 |

The Clifford rows are quantised to machine precision: marginals exactly in {0, 1/2, 1}, pairwise MI exactly in {0, 1} bits (`cx_s` exhibits both values — 6.2 % of its pairs are perfectly locked at 1.000 bits). A single layer of T gates on `cz_h` moves the marginals to 0.32 and 0.75 (deviation 0.25) and the mutual information to 0.130 bits — a value a stabilizer state cannot produce.

The `cx_s` rows are the control on the control: **T gates do not always break quantisation**. A T gate is diagonal in Z and CX maps computational basis states to computational basis states, so the CNOT automaton's Z-readout statistics are untouched by the T layer (deviation 2.5e-15) even though the circuit is no longer Clifford. What breaks quantisation is non-Cliffordness *transverse to the readout basis*, which is exactly what the H layers in `cz_h` provide.

### 5.6 Cost vs N

`metrics.timing`: rule `cz_h`, T = 4, 64 shots, measured on one laptop core, **after** the batched `to_stim` converter landed in qcore (see note below).

| N | gates | IR build (s) | qcore -> Stim (s) | Stim run (s) | total (s) | us/gate |
|---|---|---|---|---|---|---|
| 64 | 866 | 0.0012 | 0.0004 | 0.0003 | 0.0024 | 2.8 |
| 128 | 1730 | 0.0027 | 0.0008 | 0.0005 | 0.0049 | 2.8 |
| 256 | 3459 | 0.0050 | 0.0014 | 0.0012 | 0.0091 | 2.6 |
| 512 | 6897 | 0.0103 | 0.0028 | 0.0026 | 0.0184 | 2.7 |
| 1024 | 13811 | 0.0203 | 0.0055 | 0.0059 | 0.0371 | 2.7 |
| 2048 | 27662 | 0.0406 | 0.0110 | 0.0163 | 0.0788 | 2.9 |
| 4096 | 55304 | 0.0940 | 0.0224 | 0.0505 | 0.1893 | 3.4 |

Scaling is linear: 64x more cells costs 79.2x more time, at a flat 3.4 us per gate end to end. At N = 4096 the split is IR construction 50 %, IR -> Stim conversion 12 %, Stim sampling 27 %: a 4096-cell, 4-step automaton with 64 shots costs 189 ms in total.

**History of this number.** The first full run of this experiment took 819 s and measured ~470 us per gate, of which essentially 100 % was qcore's original converter, which called `stim.Circuit.append` once per gate. That measurement is what motivated rewriting `qcore.providers.stim_clifford.to_stim` to emit the whole program as text with consecutive same-instruction targets merged and parse it once (`stim.Circuit(text)`); the conversion dropped from ~470 us to ~0.3 us per gate and the full run from 819 s to 16 s. All numbers in this README were regenerated with the new converter; the Clifford QCA is now compute-bound on the IR construction in Python, not on Stim and not on glue.

### 5.7 Figures

![1D space-time gallery](results/gallery_1d.png)

**`results/gallery_1d.png`** — N = 128, 20 steps, a single seeded centre cell, one shot per row. Row 1 (h = 0) is the cleanest statement of the paper: `cx_s` draws a one-sided Sierpinski-like light cone, `swap` draws a single diagonal worldline, `rand_clifford` draws a period-2 stripe background with a light cone punched through it, and `cz_h` — from the *same single seeded cell* — draws pure white noise, because its H layers turn the vacuum itself into a superposition and every shot is an independent random codeword. Row 2 (h = 0.25) shows the same rules once a quarter of the cells start in |+->: `swap` becomes two families of counter-propagating worldlines (the two Margolus sublattices moving in opposite directions), `cx_s` and `rand_clifford` become dense textures, `cz_h` stays white. Row 3 is rule 30 / rule 110 / rule 90 from the same single seed, plus fair coins.

![2D heightmaps](results/heightmaps_2d.png)

**`results/heightmaps_2d.png`** — L = 64. Top row ⟨Z⟩ from 256 shots, bottom row a box-smoothed single shot. Perlin is the only panel that looks like terrain.

![correlations](results/correlations.png)

**`results/correlations.png`** — |C(r)| and I(r) at N = 256, T = 32. Perlin is an order of magnitude above everything; all QCA and all ECA except rule 110 hug the estimator's bias floor, with `cx_s` and `rand_clifford` spiking above it at specific distances (the locked pairs).

![time vs N](results/time_vs_n.png)

**`results/time_vs_n.png`** — total, conversion and IR-build time vs N on log-log axes against a linear reference.

![Clifford vs non-Clifford](results/nonclifford.png)

**`results/nonclifford.png`** — left: per-cell marginals of `cz_h` with and without a T-gate layer. Right: every per-pair mutual information (all i, r ≤ 8) for four automata; the Clifford ones (blue) have points only at exactly 0 and exactly 1 bit, `cz_h` + T (orange) scatters in between, `cx_s` + T stays quantised for the reason given in 5.5.

### 5.8 Hardware: the automaton on 129 qubits of `ibm_fez`, 2026-10-05 (job `db1ag43id5ic73eqskqg`)

The largest circuit in this repository on a real device: the `rand_clifford` rule of §2.2 (rule seed 7, step
U = (SX ⊗ S†) · CZ · (SX ⊗ S†) on alternating bonds, one native CZ per bond) on the longest SWAP-free path a branch-and-bound
search finds in the 156-qubit heavy-hex coupling map — **129 qubits** (0.6 s, 50,011 expansions, not proven maximal) — and on
a 64-cell sub-path, for T = 1, 2, 4, 8 steps, from a seeded pattern of 3 X and 4 H pixels, plus an echo control (T steps, the
exact inverse, then the H pixels undone: ideal output = the X pattern on every cell). 12 circuits × 4 000 shots in one job
(15 QPU seconds), raw counts (`scripts/hardware_run_ibm.py`; record `results/hardware/exp16-clifford-qca_ibm_fez_db1ag43id5ic73eqskqg.json`).
Stim gives the exact reference — all 12 circuits in 39 ms, and the same automaton at L = 16 384, T = 8 (131 064 CZ) in
366 ms — which is the point of §5.6 made on hardware: a Clifford circuit of any size is checked exactly, so the device is
being measured, not the problem. Calibration on the 129-qubit line: median CZ error 2.7e-03 (mean 0.036: a few bonds are
broken, max 1.0), median readout error 0.9 % (mean 2.0 %, max 32 %). Per-cell marginals of this rule are quantised to
{0, ½, 1} (§5.5); "det" = cells whose exact P(1) is 0 or 1, "ok90" = fraction of them the device gets right ≥ 90 % of the time,
"locked" = pairs with exact ⟨ZZ⟩ = ±1.

| circuit | L | T | CZ | det fraction | P(det cell correct) | det ok90 | mean \|ΔP(1)\| | \|ΔP(1)\| random cells | locked-pair correlation |
|---|---|---|---|---|---|---|---|---|---|
| fwd_L129_T1 | 129 | 1 | 128 | 0.94 | 0.940 | 0.87 | 0.057 | 0.016 | 0.91 |
| fwd_L129_T2 | 129 | 2 | 256 | 0.91 | 0.887 | 0.66 | 0.104 | 0.013 | 0.84 |
| fwd_L129_T4 | 129 | 4 | 512 | 0.88 | 0.796 | 0.18 | 0.180 | 0.013 | 0.63 |
| fwd_L129_T8 | 129 | 8 | 1024 | 0.84 | 0.673 | 0.06 | 0.278 | 0.013 | 0.43 |
| echo_L129_T1 | 129 | 1 | 256 | 1.00 | 0.929 | 0.85 | 0.071 | – | – |
| echo_L129_T2 | 129 | 2 | 512 | 1.00 | 0.879 | 0.70 | 0.121 | – | – |
| echo_L129_T4 | 129 | 4 | 1024 | 1.00 | 0.763 | 0.05 | 0.237 | – | – |
| echo_L129_T8 | 129 | 8 | 2048 | 1.00 | 0.617 | 0.03 | 0.383 | – | – |
| fwd_L64_T1 | 64 | 1 | 63 | 0.84 | 0.926 | 0.83 | 0.064 | 0.009 | 0.91 |
| fwd_L64_T2 | 64 | 2 | 126 | 0.78 | 0.880 | 0.62 | 0.096 | 0.009 | 0.77 |
| fwd_L64_T4 | 64 | 4 | 252 | 0.72 | 0.816 | 0.28 | 0.137 | 0.016 | 0.50 |
| fwd_L64_T8 | 64 | 8 | 504 | 0.73 | 0.703 | 0.02 | 0.220 | 0.008 | 0.22 |

- **Loss per step.** The polarisation of the deterministic cells, 2·P(correct) − 1, decays as A·fᵀ with f = 0.875 ± 0.001 per step on
  the 129-cell line (12.5 % per step = 6.3 % per CZ layer) and f = 0.900 on the 64-cell line; the echo, which doubles the depth
  with an identity target, gives f = 0.910 per step (4.5 % per CZ layer). After one step 94% of deterministic cells are read
  correctly and 87% of them are right ≥ 90 % of the time; after eight steps 67% and 6% — the pattern is still
  visible in the mean but no longer cell by cell. Random cells (P = ½) stay within 0.016 of ½, as they must under any Pauli noise.
- **Per-layer error ≈ 4.5–6 % on a 128-CZ layer** means ≈ 4 × 10⁻⁴ per CZ of *detectable* change on a deterministic cell — much
  less than the 2–4 × 10⁻³ per CZ that experiments 36–38 see on 20-qubit circuits, because a Clifford cell's bit is flipped only
  by the errors in its backward light cone that anticommute with its stabiliser, and readout (mean 2 %, with three qubits
  above 10 %) sets the floor: the readout-only prediction is 0.980 correct, the measured T = 1 value is 0.940.
- **What this certifies.** A Z-basis readout of a Clifford circuit certifies neither entanglement nor coherence (§6); the echo
  is the coherence test and its decay (f = 0.91) is only slightly slower per step than the forward run's, so the
  forward loss is mostly incoherent error, not the pattern. As a procedural-content generator the 129-qubit device output
  after T ≤ 2 is the exact texture with 6–12 % of the cells wrong; after T = 8 it is the exact texture's mean with per-cell
  noise — the quantised mask of §5.1 is the first thing noise destroys.

## 6. Discussion & limitations

**What a Clifford QCA texture actually is.** Section 2.4 predicts and Section 5.5 confirms to machine precision that the measurement statistics of a stabilizer automaton are quantised: marginals in {0, 1/2, 1}, pairwise mutual information in {0, 1} bits, pairwise correlation in {0, ±1}. Operationally, a shot is a uniform sample from a coset of an F_2 linear code whose parity checks are local because the automaton is local. That is a genuinely different object from Perlin noise (a smooth band-limited field) and from a stochastic CA (a Markov process on configurations). It is closest in spirit to constraint-based PCG — Wave Function Collapse and its quantum variant (Heese, arXiv:2312.13853) — except that here the constraints are generated *for free* by a local reversible dynamics rather than solved for.

**Where the QCA differ from classical CAs.** Not in the spatial statistics: at the reference point every Clifford rule has correlation length 0.63 cells, spectrum slope 0.00 and structure fraction 0.75, exactly like rule 30, rule 90 and fair coins (Table 5.2). Only rule 110 among the classical baselines has real spatial structure (C(1) = +0.166, struct = 0.857) and only Perlin has scale-free structure (xi = 5.0 at N = 256, 20.0 at N = 1024). The QCA differ in two columns that no classical generator can reach: a tunable *deterministic fraction* (0 to 1 as h goes 1 to 0) and *quantised, above-floor pairwise information* (`cx_s` 0.0865 bits at h = 0.125, 61x the estimator floor). One dial, h, slides a single rule continuously from a frozen classical reversible CA to a perfect random-bit source without changing a single gate — classical CAs have no analogous knob.

**Where they are the same.** Both are F_2-linear, and they inherit the same pathologies. Elementary rule 90 dies on a ring of size 2^k (our run: N = 64 at T = 32 and N = 256 at T = 128 both give the all-zero lattice); the Clifford automata are exactly periodic in T at N = 64, so T = 32 and T = 128 produce identical statistics. Ring sizes that are powers of two — the natural choice for textures — are the worst case for both.

**No advantage, and we are precise about it.** Gottesman-Knill makes every configuration here classically samplable; Stim does it in O(NT) with the frame simulator. There is no quantum speedup, no hardware experiment, and nothing that a hand-written F_2 linear-algebra routine could not also do. The contribution is that the *rule family* and the *statistics* come from quantum mechanics: we did not design the parity constraints, the Clifford dynamics produced them, and the stabilizer formalism tells us exactly what they can and cannot look like. The cost measurement makes this concrete in the other direction too — 100 % of our wall-clock is Python glue, not simulation (Section 5.6).

**Is it useful for PCG?** Qualified yes, for masks and not for terrain:
* *Yes* for binary content with built-in local constraints — cave/corridor masks, decal placement, tile validity — where "these two cells must agree" is exactly a stabilizer and every shot satisfies all of them by construction, with no solver and no rejection sampling.
* *Yes* as a rule family: `--rule-seed` picks one of thousands of translation-invariant reversible two-cell rules, `h` sets how deterministic the output is, and the seed pattern is reproducible from a handful of bytes — an unusually compact parameterisation for an artist-facing tool.
* *No* as a Perlin replacement. The ⟨Z⟩ heightmap has two levels and a largest walkable component of 0.3-1.5 % against Perlin's 90 %; even after box-smoothing a shot, playability (0.26-0.64) only matches smoothed white noise (0.71), never Perlin (0.98). Use a Clifford QCA to decide *where* things are, then a noise field to decide *how high*.
* The most visually interesting outputs in this study are the h = 0 light cones of `cx_s` and `rand_clifford` (Figure `gallery_1d.png`), which are classical CA patterns reached by a quantum route — attractive, but honestly classical.

**Limitations.**
1. Only first- and second-order statistics. Three-point and higher correlations, and the entanglement structure itself, are untouched; a stabilizer state can have rich multipartite structure that pairwise MI cannot see.
2. `rand_clifford` samples a 5184-element *word family* (C ⊗ C, entangler, C ⊗ C), not the 11520 two-qubit Cliffords uniformly; conclusions about "random Clifford rules" are conclusions about this family.
3. QCA and classical baselines randomise over different things (measurement outcomes with a fixed seed vs. random initial conditions). Spatial statistics are comparable; the entropy/MI columns measure different sources of randomness and should be read as such.
4. Z and X readout only. A general Clifford-rotated basis would give further channels from the same state.
5. Space-time diagrams cost O(T^2) circuit constructions because measurement destroys the state and each row is a fresh circuit; this capped the gallery at 20 steps (cheap now that conversion is batched, kept for reproducibility of the figures).
6. T = 128 was not run at N ≥ 1024 (grid restricted to N·T ≤ 32768) for the wall-clock reasons in 5.6, not for any physical reason.
7. The playability proxy (|grad| < 0.1, 4-connected component) is a crude stand-in for real navigability, and the smoothing kernel (box, half-width 2) was not tuned.
8. Single seed and single rule-seed for the headline tables; the regime boundaries in h are robust across the grid but no confidence intervals are quoted on them.
## 7. Reproduce

```
cd experiments/16-clifford-qca-procgen
uv sync
uv run pytest -q                 # 24 tests
uv run python run.py --quick     # small sizes
uv run python run.py             # full run -> results/results.json + 5 PNGs
QISKIT_IBM_TOKEN=<key> uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py                  # dry run on the longest path (≈ 80 s layout search; or --backend fake:fez)
QISKIT_IBM_TOKEN=<key> uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --submit --no-wait  # §5.8 job; --job ID analyses it
```

Options: `--seed` (seed pattern and backend RNG), `--rule-seed` (the fixed random Clifford word), `--shots`, `--backend` (defaults to `stim`), `--out`.

## References

1. T. Farrelly, *A review of quantum cellular automata*, Quantum **4**, 368 (2020), [arXiv:1904.13318](https://arxiv.org/abs/1904.13318).
2. P. Arrighi, *An overview of quantum cellular automata*, [arXiv:1904.12956](https://arxiv.org/abs/1904.12956).
3. B. Schumacher and R. F. Werner, *Reversible quantum cellular automata*, [quant-ph/0405174](https://arxiv.org/abs/quant-ph/0405174).
4. D. Gottesman, *The Heisenberg representation of quantum computers*, [quant-ph/9807006](https://arxiv.org/abs/quant-ph/9807006).
5. S. Aaronson and D. Gottesman, *Improved simulation of stabilizer circuits*, Phys. Rev. A **70**, 052328 (2004), [quant-ph/0406196](https://arxiv.org/abs/quant-ph/0406196).
6. C. Gidney, *Stim: a fast stabilizer circuit simulator*, Quantum **5**, 497 (2021), [arXiv:2103.02202](https://arxiv.org/abs/2103.02202).
7. S. Wolfram, *Statistical mechanics of cellular automata*, Rev. Mod. Phys. **55**, 601 (1983).
8. K. Perlin, *An image synthesizer*, SIGGRAPH '85, Computer Graphics **19**(3), 287-296 (1985).
9. D. Bultrini and J. Wootton, *Procedural generation and games at the dawn of fault tolerant quantum computing*, [arXiv:2508.09683](https://arxiv.org/abs/2508.09683).
10. J. R. Wootton and M. Pfaffhauser, *Investigating the usefulness of Quantum Blur*, [arXiv:2112.01646](https://arxiv.org/abs/2112.01646).
11. R. Heese, *Quantum wave function collapse for procedural content generation*, IEEE Computer Graphics and Applications **44**(5) (2024), [arXiv:2312.13853](https://arxiv.org/abs/2312.13853). (Cited in place of the "Wolf & Kolb, quantum-inspired PCG" reference requested in the task brief, which we could not locate.)
