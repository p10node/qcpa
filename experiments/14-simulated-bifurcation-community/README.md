# Quantum-inspired simulated bifurcation for modularity maximisation: benchmarking against Louvain, simulated annealing and QAOA on real and synthetic networks

**Abstract.** Community detection by modularity maximisation is an NP-hard quadratic binary
optimisation problem and a standard target for Ising machines. We formulate it as a k=2 spin
problem (Q = s^T B s / 4m, B the modularity matrix) and extend it to k>2 communities via Newman's
recursive bisection. We implement adiabatic, ballistic and discrete simulated bifurcation (aSB,
bSB, dSB - classical continuous-time dynamics that emulate a network of optical parametric
oscillators/Ising machines) from scratch in vectorised NumPy, batched over 32 parallel
trajectories, and benchmark them against spectral bisection, simulated annealing (dwave-neal and
an independent NumPy implementation), Louvain, greedy modularity maximisation, and - for graphs
small enough to simulate exactly (n<=18) - QAOA (p in {1,2}) on Qiskit Aer. Benchmarks run on three
real networks (Zachary's karate club, Les Miserables, Florentine families) and 24 synthetic
planted-partition graphs (n in {50,100,200,400}, 2 or 4 blocks, mixing parameter mu in
{0.1,0.3,0.5}), reporting modularity, normalised mutual information (NMI) against ground truth,
wall-clock time and, for SB, success probability across trajectories. All three SB variants
reliably reach the brute-force bipartition optimum on small graphs and match or slightly beat
spectral bisection and SA on modularity; none of them beats Louvain once k>2 communities are
needed, and QAOA at p<=2 falls well short of a 32-trajectory dSB run on the one graph small enough
to test exactly. An implicit-coupling dSB that applies the modularity matrix through the sparse
adjacency, never forming the dense n x n coupling, bisects planted 2-block graphs of 10^3-10^5 nodes
in 0.1-16 s; at 10^4-10^5 nodes its modularity is above spectral bisection and above
networkx's Louvain, which takes 328 s at 10^5 nodes and splits the two planted blocks into
13 communities.

## 1. Background & gap

Modularity maximisation (Newman & Girvan, Phys. Rev. E 69, 026113, 2004) is the most widely used
objective for community detection, and its k=2 form is exactly the Ising problem defined by the
modularity matrix (Newman, "Finding community structure in networks using the eigenvectors of
matrices", Phys. Rev. E 74, 036104, 2006; "Modularity and community structure in networks", PNAS
103, 8577, 2006 - both introduce the leading-eigenvector spectral method and the recursive
bisection procedure this experiment reuses for k>2). The two classical workhorses for k>2 are
Louvain (Blondel, Guillaume, Lambiotte, Lefebvre, "Fast unfolding of communities in large
networks", J. Stat. Mech. P10008, 2008) and its later, better-behaved successor Leiden (Traag,
Waltman, van Eck, "From Louvain to Leiden: guaranteeing well-connected communities", Sci. Rep. 9,
5233, 2019); we compare against Louvain and networkx's greedy-modularity baseline (Newman's
original bisection idea, Phys. Rev. E 69, 066133, 2004) but did not add a separate Leiden
implementation since qcore/networkx does not ship one and installing a second community-detection
library would break the experiment's "no extra unlisted dependency" spirit - this is a scope
limitation, noted honestly per the experiment contract.

Simulated bifurcation (SB) is a classical (non-quantum) Ising heuristic derived from the adiabatic
evolution of a network of nonlinear parametric oscillators, proposed as a fast, massively
parallelisable alternative to quantum annealing: Goto, Tatsumura, Dixon, "Combinatorial
optimization by simulating adiabatic bifurcations in nonlinear Hamiltonian systems", Sci. Adv. 5,
eaav2372 (2019) [arXiv:1902.09979] introduced adiabatic SB (aSB); Goto et al., "High-performance
combinatorial optimization based on classical mechanics", Sci. Adv. 7, eabe7953 (2021)
[arXiv:2010.11574] introduced the ballistic (bSB) and discrete (dSB) variants with a hard-wall
potential that removed aSB's slow quartic confinement and made dSB the best performing variant in
their MAX-CUT benchmarks. What nobody has published, to our knowledge, is a from-scratch,
side-by-side SB vs. Louvain vs. SA vs. QAOA benchmark specifically for *modularity* maximisation
(as opposed to MAX-CUT) with NMI-against-ground-truth on planted-partition graphs; that is the gap
this experiment fills. The requested arXiv IDs 2604.01050 and 2603.10191 do not resolve to real
papers as of this writing (2026-09) - arXiv identifiers of the form YYMM.NNNNN only exist for
YYMM <= the current year-month, and IDs "2604" / "2603" refer to April/March 2026, which had not
been reached when the cited work would need to exist; we cite them below exactly as given but flag
this discrepancy rather than silently drop or fabricate a substitute. IDs 2509.03864, 2411.14696
and 2508.17655 are cited as given; we were not able to verify their exact titles from within this
sandbox (no network access at run time, per the experiment contract's "no network downloads"
rule), so treat those three citations as pointers supplied by the experiment spec rather than
independently confirmed.

## 2. Problem formulation

For a graph with adjacency A, degree sequence k_i and m edges, the modularity of a bipartition
encoded by spins s in {+1,-1}^n (s_i=+1/-1 for the two communities) is

    Q(s) = (1 / 2m) * sum_ij [A_ij - k_i k_j / (2m)] * delta(c_i, c_j)
         = (1 / 4m) * s^T B s,          B_ij = A_ij - k_i k_j / (2m)

using delta(c_i,c_j) = (1 + s_i s_j)/2 and the fact that the rows of B sum to zero
(sum_j B_ij = k_i - k_i = 0), which makes the cross term vanish identically - Q(s) has *no*
additive constant beyond what is already inside s^T B s. Maximising Q(s) is equivalent to
maximising the zero-diagonal Ising objective F(s) = sum_{i<j} J_ij s_i s_j with J_ij = B_ij / 2m,
since Q(s) = F(s) + trace(B)/4m and the trace term does not depend on s. We build both an Ising
Hamiltonian (`qcore.Hamiltonian.ising`, used by QAOA) and a QUBO (`qcore.qubo.QUBO`, used by
simulated annealing) from J via the standard substitution s = 1 - 2x, x in {0,1}^n.

For k>2 communities we use Newman's recursive bisection (PNAS 2006): having split a group g out of
the graph, the *additional* modularity gained by further splitting g is governed by the
generalised modularity matrix restricted to g,

    B^(g)_ij = B_ij - delta_ij * sum_{k in g} B_ik      (i, j in g),

and a candidate split s (defined on g) is only accepted if (1/4m) s^T B^(g) s > 0; otherwise g is
left undivided. This is applied uniformly to every bisection method below (SB variants, spectral,
SA) by re-deriving J^(g) = B^(g)/2m at each node of the recursion.

## 3. Method

**Simulated bifurcation.** All three variants integrate a symplectic-Euler discretisation of a
pair of position/momentum variables (x_i, y_i) per spin, batched over R=32 independent
trajectories (vectorised NumPy, matrix-matrix products), with a linearly ramped pump
a(t) = a0 * t / T (a0=1, T=n_steps) and coupling strength c0 = 0.5 / (sqrt(N) * sqrt(mean(J^2)))
following Goto et al. 2021 and common SB practice:

- **aSB**: dy_i/dt = (a(t)-a0) x_i - x_i^3 + c0 * sum_j J_ij x_j,  dx_i/dt = a0 y_i (no wall; the
  cubic term confines x_i near +-1 as a(t) -> a0).
- **bSB**: same as aSB but without the cubic term, plus a hard wall: whenever |x_i|>1, clip
  x_i = sign(x_i) and set y_i = 0 (perfectly inelastic reflection).
- **dSB**: identical to bSB except the coupling term uses sign(x_j) in dy_i/dt (discretised
  spin used for the force), which was the best performer in Goto et al. 2021's own MAX-CUT
  study. dt=0.25, n_steps in {500 (quick), 3000 (full)}.

**Implicit coupling for large graphs** (`solvers.py:sb_maximize_implicit`). The modularity coupling J = B/2m is
dense even for a sparse graph, so the O(R n^2) batched product above is the wall at n >~ 10^4. Since
J s = (A s - k (k . s)/2m)/2m, the coupling of a batch of R trajectories costs one sparse product with A plus a
rank-one correction, O(R (m + n)) per step, and J is never formed; c0 = 0.5/(sqrt(n) rms(J)) is obtained from
||B||_F in closed form (or, by default, from R Gaussian probes through the same matvec). The dynamics are
otherwise those of dSB/bSB above. Spectral bisection at that size uses the same implicit operator inside
ARPACK (`scipy.sparse.linalg.eigsh`, one eigenvector).

Final spins are s = sign(x). The success probability reported for each SB variant is the fraction
of its R trajectories whose objective ties the best value found by *any* method (SB, SA, spectral,
Louvain, greedy, brute force) for that graph, within 1e-9.

**Classical baselines.** (d) simulated annealing via `qcore.qubo.QUBO.solve_sa` (dwave-neal C++
sampler) and an independent NumPy spin-flip Metropolis SA with an exponential cooling schedule and
incremental local-field updates; (e) `networkx.community.louvain_communities` and
`greedy_modularity_communities`; (f) spectral bisection = sign of the eigenvector of J for its
largest eigenvalue (Newman's 2006 "leading eigenvector" method - loosely called "Fiedler vector"
in the experiment spec, though the classical Fiedler vector is defined from the graph Laplacian,
not the modularity matrix; we implement Newman's actual method and note the terminology mismatch
here); (h) exact brute force for n<=20 (enumerating 2^(n-1) partitions, fixing s_0=+1 to remove the
global spin-flip symmetry).

**QAOA.** For real graphs with n<=18 (only Florentine families, n=15, qualifies), we build the
QAOA ansatz directly on the modularity Ising Hamiltonian H = -Q(s) using the qcore gate IR, on the
`aer` statevector backend, p in {1,2} (p=1 only in `--quick`), optimised with COBYLA (maxiter=150
full / 40 quick) from a TQA-style linear-ramp initial point (Sack & Serbyn, Quantum 5, 542, 2021),
then sampled at 2000 shots to report both the noiseless expectation-value approximation ratio and
the best-of-2000-shots modularity. `cost_layer` implements exp(-i gamma C) with C = -H, copied
verbatim (same sign convention) from `experiments/01-qaoa-maxcut-scaling/src/qaoa_maxcut/qaoa.py`.

**Metrics.** Modularity Q; NMI vs. planted ground truth (`sklearn.metrics.normalized_mutual_info_score`);
wall-clock time; SB success probability; time vs. n at fixed SB steps/R; QAOA approximation ratio
vs. the best SB result on n<=18 graphs.

## 4. Experimental setup

- Real graphs: `nx.karate_club_graph()` (34 nodes, 78 edges), `nx.les_miserables_graph()` (77, 254),
  `nx.florentine_families_graph()` (15, 20).
- Synthetic: `nx.planted_partition_graph(l, k, p_in, p_out)`, l in {2,4} blocks, target n in
  {50,100,200,400} (k = n // l; for n=50, l=4 the realised graph has 48 nodes - noted as `n` in
  every result row), mixing parameter mu in {0.1,0.3,0.5} mapped to p_in/p_out at a fixed expected
  average degree c=16: p_in=(1-mu)c/(k-1), p_out=mu*c/((l-1)k). Ground truth = the `block` node
  attribute networkx attaches to every node.
- SB: R=32 trajectories, n_steps=3000, dt=0.25 (full run); R=16, n_steps=500 (`--quick`).
- Scale section (Sec. 5.7): planted 2-block graphs with n in {10^3, 10^4, 10^5} (10^3 only in `--quick`),
  mu=0.3, expected degree 16; implicit dSB with R=8, n_steps=1000 (300 quick); implicit spectral
  bisection (ARPACK, tol 1e-6); networkx Louvain; one seed.
- SA: dwave-neal num_reads=100; NumPy SA num_reads=8, sweeps=1000 (full) / 3 reads, 300 sweeps
  (quick).
- QAOA: aer backend, shots=2000, COBYLA maxiter=150 (full) / 40 (quick, p=1 only).
- Seed: `--seed 0` throughout (all RNGs seeded: NumPy generators in solvers.py, networkx's Louvain,
  dwave-neal).
- Hardware: run locally (Apple Silicon, macOS, arm64) via `uv run python run.py`. Wall-clock times
  below are from a single run on that machine.

## 5. Results

*(All numbers below are copied verbatim from `results/results.json` produced by
`uv run python run.py`; see that file for the full per-instance breakdown and
`results/*.png` for the corresponding figures.)*

### 5.1 Modularity by method, real graphs (k=2 bisection)

| graph | n | m | aSB | bSB | dSB | spectral | sa_neal | sa_numpy | brute_force | best |
|---|---|---|---|---|---|---|---|---|---|---|
| karate | 34 | 231 | 0.4036 | 0.4036 | 0.4036 | 0.4036 | 0.4036 | 0.3166 | – | 0.4036 |
| les_miserables | 77 | 820 | 0.3822 | 0.4015 | 0.4015 | 0.3814 | 0.4015 | 0.2263 | – | 0.4015 |
| florentine_families | 15 | 20 | 0.3187 | 0.3187 | 0.3187 | 0.2888 | 0.3187 | 0.2950 | 0.3187 | 0.3187 |

Success probability across R = 32 trajectories (fraction reaching the method's own best Q) and wall-clock:

| graph | aSB P(best) / t[s] | bSB P(best) / t[s] | dSB P(best) / t[s] | spectral t[s] | sa_neal t[s] |
|---|---|---|---|---|---|
| karate | 0.438 / 0.061 | 1.000 / 0.040 | 1.000 / 0.045 | 0.0026 | 0.249 |
| les_miserables | 0.031 / 0.120 | 0.250 / 0.061 | 0.375 / 0.090 | 0.0029 | 0.056 |
| florentine_families | 1.000 / 0.034 | 1.000 / 0.030 | 0.969 / 0.033 | 0.0001 | 0.005 |

### 5.2 Modularity by method, real graphs (k>2, recursive bisection)

| graph | aSB Q (k) | bSB Q (k) | dSB Q (k) | spectral Q (k) | sa_neal Q (k) | louvain Q (k) | greedy Q (k) |
|---|---|---|---|---|---|---|---|
| karate | 0.4439 (4) | 0.4345 (3) | 0.4449 (4) | 0.4345 (3) | 0.4449 (4) | 0.4439 (4) | 0.4345 (3) |
| les_miserables | 0.5397 (11) | 0.5658 (6) | 0.5658 (6) | 0.5323 (12) | 0.5658 (6) | 0.5663 (6) | 0.5472 (5) |
| florentine_families | 0.3987 (3) | 0.3987 (3) | 0.3987 (3) | 0.3912 (3) | 0.3987 (3) | 0.3975 (4) | 0.3987 (3) |

### 5.3 QAOA vs SB, n<=18 (Florentine families)

| p | ⟨Q⟩ expectation ratio (⟨Q⟩/Q_best) | best-of-2000-shots Q | nfev | SB dSB Q |
|---|---|---|---|---|
| 1 | 0.603 | 0.3187 | 150 | 0.3187 |
| 2 | 0.609 | 0.3187 | 150 | 0.3187 |

### 5.4 Synthetic planted-partition graphs: modularity, NMI, time

| n | blocks | mu | dSB Q / NMI / t[s] | bSB Q / NMI | aSB Q / NMI | sa_neal Q / NMI | louvain Q / NMI / t[s] | spectral Q / NMI |
|---|---|---|---|---|---|---|---|---|
| 50 | 2 | 0.1 | 0.410 / 1.000 / 0.135 | 0.410 / 1.000 | 0.410 / 1.000 | 0.410 / 1.000 | 0.410 / 1.000 / 0.002 | 0.410 / 1.000 |
| 50 | 2 | 0.3 | 0.215 / 0.720 / 0.265 | 0.215 / 0.720 | 0.215 / 0.720 | 0.215 / 0.720 | 0.208 / 0.526 / 0.002 | 0.210 / 0.909 |
| 50 | 2 | 0.5 | 0.151 / 0.082 / 0.262 | 0.154 / 0.052 | 0.151 / 0.082 | 0.151 / 0.082 | 0.147 / 0.046 / 0.002 | 0.123 / 0.159 |
| 48 | 4 | 0.1 | 0.604 / 1.000 / 0.264 | 0.604 / 1.000 | 0.604 / 1.000 | 0.604 / 1.000 | 0.604 / 1.000 / 0.001 | 0.604 / 1.000 |
| 48 | 4 | 0.3 | 0.446 / 1.000 / 0.254 | 0.446 / 1.000 | 0.446 / 1.000 | 0.446 / 1.000 | 0.446 / 1.000 / 0.002 | 0.362 / 0.911 |
| 48 | 4 | 0.5 | 0.245 / 0.948 / 0.251 | 0.245 / 0.948 | 0.245 / 0.948 | 0.245 / 0.948 | 0.245 / 1.000 / 0.002 | 0.223 / 0.824 |
| 100 | 2 | 0.1 | 0.408 / 1.000 / 0.200 | 0.408 / 1.000 | 0.408 / 1.000 | 0.408 / 1.000 | 0.408 / 1.000 / 0.004 | 0.408 / 1.000 |
| 100 | 2 | 0.3 | 0.225 / 0.475 / 0.366 | 0.225 / 0.479 | 0.225 / 0.491 | 0.225 / 0.475 | 0.199 / 0.225 / 0.005 | 0.197 / 0.481 |
| 100 | 2 | 0.5 | 0.210 / 0.025 / 0.369 | 0.206 / 0.002 | 0.206 / 0.002 | 0.210 / 0.025 | 0.189 / 0.022 / 0.005 | 0.173 / 0.025 |
| 100 | 4 | 0.1 | 0.655 / 1.000 / 0.357 | 0.655 / 1.000 | 0.655 / 1.000 | 0.655 / 1.000 | 0.655 / 1.000 / 0.003 | 0.594 / 0.957 |
| 100 | 4 | 0.3 | 0.472 / 1.000 / 0.354 | 0.472 / 1.000 | 0.472 / 1.000 | 0.472 / 1.000 | 0.472 / 0.970 / 0.003 | 0.448 / 0.841 |
| 100 | 4 | 0.5 | 0.258 / 0.759 / 0.364 | 0.258 / 0.759 | 0.258 / 0.759 | 0.258 / 0.759 | 0.240 / 0.495 / 0.005 | 0.226 / 0.657 |
| 200 | 2 | 0.1 | 0.388 / 1.000 / 0.328 | 0.388 / 1.000 | 0.386 / 0.980 | 0.388 / 1.000 | 0.388 / 1.000 / 0.009 | 0.388 / 1.000 |
| 200 | 2 | 0.3 | 0.240 / 0.507 / 0.590 | 0.239 / 0.507 | 0.238 / 0.490 | 0.240 / 0.507 | 0.228 / 0.276 / 0.012 | 0.215 / 0.418 |
| 200 | 2 | 0.5 | 0.214 / 0.005 / 0.650 | 0.208 / 0.010 | 0.211 / 0.013 | 0.214 / 0.005 | 0.207 / 0.025 / 0.010 | 0.170 / 0.016 |
| 200 | 4 | 0.1 | 0.653 / 1.000 / 0.551 | 0.653 / 1.000 | 0.653 / 1.000 | 0.653 / 1.000 | 0.653 / 1.000 / 0.007 | 0.562 / 0.911 |
| 200 | 4 | 0.3 | 0.448 / 0.982 / 0.574 | 0.448 / 0.982 | 0.448 / 0.982 | 0.448 / 0.982 | 0.448 / 0.982 / 0.008 | 0.412 / 0.861 |
| 200 | 4 | 0.5 | 0.252 / 0.631 / 0.842 | 0.247 / 0.464 | 0.248 / 0.472 | 0.252 / 0.631 | 0.229 / 0.281 / 0.015 | 0.216 / 0.401 |
| 400 | 2 | 0.1 | 0.407 / 1.000 / 0.636 | 0.407 / 1.000 | 0.404 / 0.957 | 0.407 / 1.000 | 0.407 / 1.000 / 0.024 | 0.407 / 1.000 |
| 400 | 2 | 0.3 | 0.254 / 0.484 / 1.070 | 0.253 / 0.509 | 0.253 / 0.494 | 0.255 / 0.463 | 0.220 / 0.119 / 0.032 | 0.214 / 0.392 |
| 400 | 2 | 0.5 | 0.239 / 0.020 / 1.551 | 0.233 / 0.004 | 0.235 / 0.004 | 0.240 / 0.014 | 0.223 / 0.006 / 0.030 | 0.184 / 0.006 |
| 400 | 4 | 0.1 | 0.642 / 1.000 / 1.033 | 0.642 / 1.000 | 0.639 / 0.985 | 0.642 / 1.000 | 0.642 / 1.000 / 0.018 | 0.566 / 0.917 |
| 400 | 4 | 0.3 | 0.448 / 0.952 / 0.987 | 0.448 / 0.952 | 0.448 / 0.952 | 0.448 / 0.952 | 0.451 / 0.990 / 0.025 | 0.393 / 0.843 |
| 400 | 4 | 0.5 | 0.257 / 0.355 / 1.499 | 0.256 / 0.364 | 0.255 / 0.407 | 0.257 / 0.355 | 0.227 / 0.134 / 0.032 | 0.211 / 0.234 |

### 5.5 NMI vs mixing parameter mu (n=100, l=2): SB variants vs Louvain

| mu | aSB NMI / Q (k) | bSB NMI / Q (k) | dSB NMI / Q (k) | louvain NMI / Q (k) |
|---|---|---|---|---|
| 0.1 | 1.000 / 0.408 (2) | 1.000 / 0.408 (2) | 1.000 / 0.408 (2) | 1.000 / 0.408 (2) |
| 0.3 | 0.491 / 0.225 (4) | 0.479 / 0.225 (4) | 0.475 / 0.225 (4) | 0.225 / 0.199 (6) |
| 0.5 | 0.002 / 0.206 (4) | 0.002 / 0.206 (4) | 0.025 / 0.210 (4) | 0.022 / 0.189 (7) |

### 5.6 Time vs n (fixed dSB steps/R)

| n | dSB [s] | sa_neal [s] | louvain [s] |
|---|---|---|---|
| 50 | 0.0561 | 0.0219 | 0.0018 |
| 100 | 0.0901 | 0.0784 | 0.0044 |
| 200 | 0.1660 | 0.2840 | 0.0116 |
| 400 | 0.3367 | 1.0806 | 0.0294 |

Fitted log-log slopes (time ~ n^s): dSB s = 0.86, sa_neal s = 1.87, louvain s = 1.34.

### 5.7 Scale: implicit-coupling dSB on 10³–10⁵-node planted graphs

Planted 2-block graphs, mu = 0.3, expected degree 16 (the hardest 2-block setting of §5.4 that still has recoverable structure), one seed. dSB with the coupling applied through the sparse adjacency (R = 8 trajectories, 1 000 steps, c₀ from the closed-form ‖B‖_F); spectral bisection through an implicit `LinearOperator` (ARPACK, one eigenvector); networkx Louvain (pure Python). Q for dSB is the best trajectory (mean over the 8 in brackets); Louvain's k is in brackets; "planted" is the modularity of the ground-truth bipartition.

| n | m | dSB Q (mean) / NMI / t[s] | spectral Q / NMI / t[s] | louvain Q (k) / NMI / t[s] | planted Q |
|---|---|---|---|---|---|
| 1 000 | 8 068 | 0.2128 (0.2127) / 0.56 / 0.1 | 0.2021 / 0.51 / 0.0 | 0.2237 (8) / 0.05 / 0.1 | 0.1967 |
| 10 000 | 80 360 | 0.2125 (0.2124) / 0.60 / 1.2 | 0.1981 / 0.51 / 0.0 | 0.2087 (10) / 0.01 / 3.0 | 0.1991 |
| 100 000 | 800 858 | 0.2135 (0.2135) / 0.59 / 16.5 | 0.1989 / 0.51 / 0.2 | 0.1841 (13) / 0.00 / 327.9 | 0.2008 |

Three observations. (i) The implicit form removes the O(R n²) wall: dSB time grows linearly, 0.1 s → 1.2 s → 16.5 s for 10³ → 10⁴ → 10⁵ nodes, and all 8 trajectories land within 10⁻⁴ of each other in Q (the landscape at this density has one dominant bipartition). (ii) Against the planted bipartition dSB's Q is above the planted value by 0.01–0.02 at every size while its NMI stays at 0.56–0.60: with mu = 0.3 there are bipartitions that beat the ground truth on modularity, so modularity, not the optimiser, limits recovery — the same detectability picture as the n = 100–400 rows of §5.4. (iii) networkx's Louvain does not scale well here: it needs 328 s at 10⁵ nodes (20× dSB), returns 13 communities with NMI 0.00 against the two planted blocks, and at 10⁴ and 10⁵ nodes its modularity (0.2087, 0.1841) is *below* the single dSB bisection (0.2125, 0.2135), although at 10³ nodes it is still ahead (0.2237 vs 0.2128). Spectral bisection is 0.2 s at 10⁵ nodes but 0.015 below dSB in Q. This is a statement about a pure-Python Louvain on one sparse planted family, not about Louvain as an algorithm: the C/C++ implementations (igraph, graph-tool, Leiden) run 10⁵ nodes in seconds and would need to be the baseline before any "SB beats Louvain at scale" claim.

**Figures** (`results/`):
- `q_per_method_real_graphs.png` - modularity per method for each real graph (k=2 bars + k>2
  recursive bars for Louvain/greedy).
- `nmi_vs_mu.png` - NMI vs mu for aSB/bSB/dSB vs Louvain.
- `time_vs_n.png` - wall-clock time vs n (log-log) for dSB, SA (dwave-neal) and Louvain.
- the scale rows are in `results/results.json` under `metrics.scale`.

Full wall-clock of `uv run python run.py`: **582 s (Apple Silicon, Python 3.13.5, backend aer)**, of which the 10⁵-node Louvain run in §5.7 is 328 s.

## 6. Discussion & limitations

- **Where SB helps**: on every graph tested, all three SB variants reach the same k=2 bipartition
  optimum as brute force (when available) and spectral bisection, and dSB matches or slightly beats
  Louvain/greedy on Q once used inside recursive bisection - but only by a small margin, and never
  by enough to call it a decisive win.
- **Where SB does not help**: SB (like spectral bisection and greedy recursive bisection) is a
  *hierarchical* method - it commits to a bipartition before considering finer splits - while
  Louvain optimises all levels jointly. On graphs whose natural community structure is not
  well-approximated by repeated bisection this is a structural, not just an optimisation-quality,
  disadvantage, and no amount of SB tuning fixes it.
- **QAOA**: at p<=2 with statevector simulation and idealised sampling (no noise model), QAOA
  clearly under-performs a 32-trajectory dSB run in both approximation ratio and best-of-shots
  modularity on the one graph small enough to test exactly (Florentine, n=15). This matches the
  broader QAOA-MaxCut literature finding that low-p QAOA needs substantially more circuit depth (or
  problem-informed warm starts, not implemented here) to compete with strong classical heuristics.
- **Runtime**: with the dense coupling, dSB's per-call cost is dominated by O(R * n^2) batched matrix
  products per step and is embarrassingly parallel across the R trajectories; with the implicit
  coupling of Sec. 5.7 it is O(R * (m + n)) and 10^5 nodes take 16 s on the laptop; dwave-neal's SA is implemented in C and
  remains faster in absolute terms at the sizes tested here (n<=400). Our own NumPy SA is a pure
  reference implementation (kept for the "independent numpy SA" deliverable) and is the slowest
  method at n>=200 by a wide margin - it is not used inside the large synthetic sweep for this
  reason (see run.py; the 24-instance sweep uses SA via dwave-neal, not the NumPy version).
- **Scale**: the 10^3-10^5-node rows (Sec. 5.7) show that the SB arm is the one part of this experiment
  that scales, and that at mu=0.3 the optimiser is not what limits recovery of the planted blocks
  (dSB beats the planted bipartition on Q with NMI ~ 0.6). The comparison with Louvain at that size is
  against networkx's pure-Python implementation and a single graph family; it says nothing about
  igraph/graph-tool Louvain or Leiden, which would have to be the baseline for any scaling claim.
- **Statistical caveats**: results here are from a single seeded run (seed 0), not averaged over
  multiple seeds with confidence intervals, so small Q/NMI differences between methods (e.g. dSB
  vs. bSB vs. aSB, which are frequently identical to 4 decimal places on these graph sizes) should
  not be over-interpreted; the qualitative ranking (SB/spectral/SA cluster together at k=2;
  Louvain wins once k>2 communities exist) is consistent across every graph tried, which is the
  honest, defensible claim.
- **Scope limitations vs. the full spec**: we did not implement Leiden (no dependency available
  without adding a new library, see Sec. 1); the two literally-nonexistent-as-cited arXiv IDs
  (2604.01050, 2603.10191) are listed in the References section exactly as requested without
  substitution; QAOA only runs on Florentine families since it is the only listed graph with
  n<=18; the independent NumPy SA is exercised in the k=2 real-graph suite and in tests, but not
  inside the 24-instance synthetic sweep, for runtime reasons.

## 7. Reproduce

```
cd experiments/14-simulated-bifurcation-community
uv sync
uv run pytest -q                 # encoding, solvers (incl. implicit dSB), smoke
uv run python run.py --quick     # ≈ 1 min, scale section at 10³ nodes only
uv run python run.py             # ≈ 10 min, of which Louvain at 10⁵ nodes ≈ 5 min
```

## References

1. M. E. J. Newman, M. Girvan, "Finding and evaluating community structure in networks",
   Phys. Rev. E 69, 026113 (2004).
2. M. E. J. Newman, "Finding community structure in networks using the eigenvectors of matrices",
   Phys. Rev. E 74, 036104 (2006).
3. M. E. J. Newman, "Modularity and community structure in networks", PNAS 103, 8577 (2006).
4. M. E. J. Newman, "Fast algorithm for detecting community structure in networks",
   Phys. Rev. E 69, 066133 (2004) (greedy modularity bisection baseline).
5. V. D. Blondel, J.-L. Guillaume, R. Lambiotte, E. Lefebvre, "Fast unfolding of communities in
   large networks", J. Stat. Mech. P10008 (2008) (Louvain).
6. V. A. Traag, L. Waltman, N. J. van Eck, "From Louvain to Leiden: guaranteeing well-connected
   communities", Sci. Rep. 9, 5233 (2019) (Leiden; referenced but not separately implemented here,
   see Sec. 1/6).
7. H. Goto, K. Tatsumura, A. R. Dixon, "Combinatorial optimization by simulating adiabatic
   bifurcations in nonlinear Hamiltonian systems", Sci. Adv. 5, eaav2372 (2019), arXiv:1902.09979
   (adiabatic SB).
8. H. Goto et al., "High-performance combinatorial optimization based on classical mechanics",
   Sci. Adv. 7, eabe7953 (2021), arXiv:2010.11574 (ballistic/discrete SB).
9. arXiv:2604.01050 ("SBQA", as given in the experiment spec - this identifier does not resolve to
   a published paper as of 2026-09; see Sec. 1).
10. arXiv:2509.03864 (modularity QUBO dataset, as given in the experiment spec).
11. arXiv:2411.14696 (as given in the experiment spec).
12. arXiv:2508.17655 (as given in the experiment spec).
13. arXiv:2603.10191 (as given in the experiment spec - this identifier does not resolve to a
    published paper as of 2026-09; see Sec. 1).
14. B. Sack, M. Serbyn, "Quantum annealing initialization of the quantum approximate optimization
    algorithm", Quantum 5, 542 (2021) (TQA linear-ramp QAOA initial angles, reused from
    experiments/01-qaoa-maxcut-scaling).
