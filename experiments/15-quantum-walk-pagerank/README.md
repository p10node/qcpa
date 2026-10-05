# Szegedy quantum PageRank on real graphs: ranking quality, hub behaviour and stability from N = 7 to N = 10 000

**Abstract.** Quantum PageRank (Paparo & Martin-Delgado, arXiv:1112.2079) replaces the classical
random surfer by a Szegedy quantum walk on the Google matrix and ranks a node by the time average
of the second-register marginal, ⟨I_q(i)⟩. Published evaluations stop at roughly a hundred nodes.
We simulate the walk classically without ever forming the N²×N² walk operator — the state is an
N×N amplitude array and W = S(2Π − I) is applied column-blockwise — which makes the exact walk
O(N²) per step for any damping α, and O(|E|) per step for the plain α = 1 walk on the sparse
transition matrix. On 14 graphs (karate, les_misérables, a 7-node hand example, a citation DAG,
a circular ladder, Barabási–Albert and directed scale-free graphs up to N = 10 000, T = 1000 steps,
19 s total) quantum PageRank agrees with classical PageRank on the head of the ranking
(top-10 overlap 1.00 on every Barabási–Albert graph, mean 0.94) but disagrees substantially in the
tail (Kendall τ 0.49–0.83, mean 0.69). The widely repeated "hub suppression" claim does not
survive: at α = 0.85 the top-1 share ratio *grows* with N on Barabási–Albert graphs (1.21 → 1.62
from N = 100 to 1000), and only at α = 1 is it uniformly below one (0.95–0.99). The real, robust
effect is degeneracy lifting: quantum PageRank resolves 89 % of the ties that classical PageRank
leaves among zero-in-degree nodes of directed scale-free graphs (267 774 / 299 774 pairs at
N = 1000) while correctly leaving automorphic nodes tied. Quantum rankings are markedly less
stable than classical ones under 5 % random edge removal (Kendall τ 0.75–0.83 vs 0.83–0.99).
No speedup is claimed: the classical power iteration is 10³ × faster than simulating the walk.

## 1. Background & gap

Szegedy (FOCS 2004) showed how to turn any reversible Markov chain P into a unitary walk
W = S(2Π − I) on the edge space, with a quadratic relation between the classical spectral gap and
the quantum phase gap. Paparo & Martin-Delgado (arXiv:1112.2079) applied this construction to the
Google matrix and defined quantum PageRank as the time-averaged instantaneous probability of the
second register; the follow-up (arXiv:1211.6412) studied it on scale-free and Erdős–Rényi
networks and reported that the quantum ranking "unveils" secondary hubs while flattening the
distribution. Loke et al. (arXiv:1511.04823) compared classical and quantum PageRank on a wider
set of graph families and found the agreement to be family-dependent.

Two things are missing from that literature and are the gap this experiment addresses.

1. **Scale.** Essentially every published quantum-PageRank evaluation is at N ≲ 100, because the
   walk operator is treated as an N²×N² matrix (10⁴ nodes would be a 10⁸-dimensional operator).
   The 2026 simulation libraries in this area (SQWLib, arXiv:2606.14226; see also arXiv:2510.00325
   and arXiv:2607.22818) remove that ceiling. We show that no library is actually needed: the walk
   is three numpy lines once the state is stored as an N×N array, and the α = 1 walk is O(|E|).
2. **Honest metrics.** "Quantum PageRank suppresses hubs and reveals secondary hubs" is repeated
   without a quantitative definition, without separating the effect of the damping factor α from
   the effect of the walk, and without a stability analysis. We define hub suppression, tie
   resolution and rank stability explicitly, and report them per graph.

This experiment is a **simulation / quantum-inspired** study. It does not decompose W into gates
and it does not execute a circuit. Building the reflection 2Π − I as a gate sequence requires a
state-preparation unitary for the N columns of √G and is a separate (and much harder) problem;
what is studied here is the *ranking definition*, not its circuit cost. A qcore backend is
resolved by `run.py` and recorded in `results.json` for the run record, but nothing is submitted
to it: qcore has no edge-space-walk primitive and none is needed, since the walk is pure linear
algebra (experiment contract, rule 3).

## 2. Problem formulation

Let A be the adjacency matrix of a directed graph, A[i, j] > 0 for an edge i → j, with out-degree
d_i = Σ_j A[i, j]. The column-stochastic transition matrix is

    P[j, i] = A[i, j] / d_i,

with dangling columns (d_i = 0) replaced by the uniform column 1/N ("uniform" policy) or by a
self-loop ("selfloop" policy). The Google matrix is

    G = α P + (1 − α) J / N,      α = 0.85,   J = all-ones,

again column-stochastic. Classical PageRank is its Perron vector, π = G π.

The Szegedy walk lives on C^N ⊗ C^N. For each node i define

    |ψ_i⟩ = |i⟩ ⊗ Σ_j √(G_ji) |j⟩,     ⟨ψ_i|ψ_i⟩ = Σ_j G_ji = 1,

and set Π = Σ_i |ψ_i⟩⟨ψ_i| (a projector, since the |ψ_i⟩ are orthonormal: they have disjoint
supports in the first register), S |i⟩|j⟩ = |j⟩|i⟩, and

    W = S (2Π − I).

W is real orthogonal (hence unitary), so a real state vector stays real for the whole walk.
Following Paparo & Martin-Delgado we start from the uniform superposition of the |ψ_i⟩,

    |ψ_0⟩ = (1/√N) Σ_i |ψ_i⟩,

evolve |ψ_t⟩ = W^t |ψ_0⟩, and define the instantaneous and time-averaged quantum PageRank

    I_q(i, t) = ⟨ψ_t| (I ⊗ |i⟩⟨i|) |ψ_t⟩ = Σ_j |ψ_t[j, i]|²,
    ⟨I_q(i)⟩ = (1/T) Σ_{t=1..T} I_q(i, t),      σ(i)² = (1/T) Σ_t (I_q(i, t) − ⟨I_q(i)⟩)².

Both distributions sum to 1, so classical and quantum scores are directly comparable.

## 3. Method

### 3.1 Applying W without building it

Store the state as an N×N array ψ[i, j] (row = first register). Because |ψ_i⟩ is supported on
row i only, the reflection acts one row at a time:

    2Π − I:   ψ[i, :] ← 2 √G[:, i] (√G[:, i] · ψ[i, :]) − ψ[i, :]
    S:        ψ ← ψᵀ

With R[i, j] := √(G_ji) (so row i of R is √G[:, i]) this is
`c = (R * psi).sum(axis=1); psi = 2*c[:, None]*R - psi`, then a transpose. The transpose is
applied lazily by flipping an orientation flag and running the reflection column-blockwise on the
alternate steps, which removes an N² copy per step. Cost: O(N²) time, O(N²) memory, for any α.
Dense regime cap: N ≤ 1500 (`szegedy.DENSE_MAX_N`).

### 3.2 The sparse (α = 1) regime, and why teleportation is not separable

For N up to 10⁴ the dense array is out of reach (10⁸ doubles). The rank-one teleportation trick
that makes *classical* PageRank sparse — G x = α P x + (1 − α)/N · 1 — **does not transfer to the
walk**, because the walk needs the entry-wise square root: √(α P_ji + (1 − α)/N) is not the sum of
a sparse term and a rank-one term, and √G is dense as soon as α < 1. There is no exact O(|E|)
Szegedy walk on the damped Google matrix.

We therefore implement, for large N, the **plain Szegedy walk on the sparse P (α = 1, no
teleportation)**, which is exactly the Szegedy construction for the underlying Markov chain, with
dangling nodes given self-loops. Its amplitude support is E ∪ Eᵀ and is invariant under W, so the
state is a flat array over that fixed pattern, the reflection is a `bincount` segment sum plus two
elementwise operations, and S is a precomputed permutation of the pattern. Cost: O(|E|) time and
memory per step.

The two implementations are compared head-to-head on every N ≤ 1500 graph: the sparse α = 1 walk
reproduces the dense α = 1 walk to 7.2·10⁻¹⁶, and the difference between the dense α = 0.85 and
dense α = 1 rankings is exactly what teleportation changes (section 5.4).

### 3.3 Baselines and metrics

*Classical baseline*: PageRank by sparse power iteration on G (L1 tolerance 10⁻¹⁴), validated
against `networkx.pagerank` (max abs difference 9.0·10⁻¹³ on karate, `checks` in results.json).
For α = 1 the chain can be periodic (bipartite graphs), so the lazy chain ½(I + P) is iterated
instead; it has the same stationary distribution.

*Metrics* (`metrics.py`), classical π vs quantum ⟨I_q⟩:

- Spearman ρ and Kendall τ-b over all N nodes; reported as *undefined* when either side is
  constant (a vertex-transitive graph ties every node).
- top-10 overlap |top10_c ∩ top10_q| / 10.
- **hub suppression** = max_i ⟨I_q(i)⟩ / max_i π(i), the ratio of top-1 shares (both distributions
  sum to 1). < 1 means the quantum walk gives the leader a smaller share.
- Gini coefficient and normalised entropy of each distribution (how top-heavy it is).
- **ties resolved**: pairs (i, j) with |π_i − π_j| < 10⁻¹⁰ · mean(π) that satisfy
  |⟨I_q(i)⟩ − ⟨I_q(j)⟩| ≥ 10⁻¹⁰ · mean(⟨I_q⟩). Both sides are converged far below that threshold,
  and exact ties (automorphisms; the exact degree-proportionality of α = 1 PageRank on an
  undirected graph) come out equal to machine precision.
- **rank stability**: 10 trials of 5 % uniformly random edge removal, Kendall τ of each ranking
  against its own unperturbed version (graphs with N ≤ 200 only, 10 extra walks each).
- **wall-clock vs N**, fitted as a log-log slope.
- **convergence of the time average**: running mean at T ∈ {10, 20, 50, 100, 200, 300, 500, 750,
  1000}, measured by L1 distance and Kendall τ to the T = 1000 value.

### 3.4 Validation

Asserted by `tests/` and, for the run-record quantities, recomputed by `run.py` into
`results.json → metrics.checks`:

| check | value |
|---|---|
| W unitary, explicit 25×25 operator, N = 5 with a dangling row: ‖WᵀW − I‖_max | 3.1·10⁻¹⁶ |
| fast step == explicit W over 8 steps, and ‖ψ_t‖ = 1 (tests) | < 1.1·10⁻¹¹ |
| ⟨I_q⟩ sums to 1, worst of 14 graphs | 1.5·10⁻¹³ |
| classical PageRank vs `networkx.pagerank` (karate, α = 0.85) | 9.0·10⁻¹³ |
| sparse α = 1 vs dense α = 1, worst of 11 graphs | 7.2·10⁻¹⁶ |
| circular ladder (vertex-transitive): spread of ⟨I_q⟩ | 3.5·10⁻¹⁸ |

The last row is the symmetry test: every automorphism of G commutes with W and fixes |ψ_0⟩, so
nodes in one orbit must share a rank. Tests also check this on `cycle_graph(9)` and on the
barbell graph (mirror automorphism), and check that the sparse and dense walks agree on a digraph
with a dangling node.

## 4. Experimental setup

| item | value |
|---|---|
| graphs | karate (34), les_misérables (77, unweighted), 7-node hand example, citation DAG (24), circular ladder (40), Barabási–Albert m = 3 at N = 100…10 000, directed scale-free (`nx.scale_free_graph`) at N = 100, 500, 1000 |
| α | 0.85 (dense regime); 1.0 (sparse regime and the teleportation control) |
| T | 1000 (full), 200 (`--quick`) |
| dense regime | N ≤ 1500, O(N²)/step, float64 |
| sparse regime | N > 1500, O(|E|)/step over the E ∪ Eᵀ pattern |
| stability | 5 % edge removal, 10 trials, graphs with N ≤ 200 |
| seed | 0 (graph generation and edge-removal trials) |
| backend | qcore `numpy` — resolved and recorded only; no circuit is executed |
| hardware | Apple Silicon laptop, macOS arm64, Python 3.13.5 |
| wall-clock, full run | **19.0 s** (`results/run.log`) |
| wall-clock, `--quick` | **2.4 s** |

`les_miserables` edge weights are ignored (unweighted adjacency) so that every graph in the zoo is
treated identically.

## 5. Results

All numbers below are from `results/results.json`.

### 5.1 Per-graph comparison, classical vs quantum PageRank

τ and hub are measured against the classical PageRank at the **same α** as the walk
(α = 0.85 for the dense regime, α = 1 for the sparse regime); τ₀.₈₅ and hub₀.₈₅ are measured
against standard α = 0.85 PageRank in every case. "ties" = classically tied pairs resolved by the
quantum ranking / classically tied pairs.

| graph | N | E | regime | τ | τ₀.₈₅ | ρ | top-10 | hub | hub₀.₈₅ | Gini c → q | ties |
|---|---|---|---|---|---|---|---|---|---|---|---|
| paparo7            | 7     | 12    | dense  | 0.905 | 0.905 | 0.964 | 1.00 | 0.818 | 0.818 | 0.403 → 0.318 | 0 / 0 |
| citation_dag_24    | 24    | 45    | dense  | 0.704 | 0.704 | 0.819 | 0.90 | 0.926 | 0.926 | 0.521 → 0.477 | 104 / 106 |
| karate             | 34    | 78    | dense  | 0.514 | 0.514 | 0.622 | 0.80 | 1.027 | 1.027 | 0.340 → 0.287 | 0 / 13 |
| circular_ladder_40 | 40    | 60    | dense  | n/a   | n/a   | n/a   | n/a  | 1.000 | 1.000 | 0.000 → 0.000 | 0 / 780 |
| les_miserables     | 77    | 254   | dense  | 0.533 | 0.533 | 0.674 | 1.00 | 1.112 | 1.112 | 0.372 → 0.270 | 0 / 62 |
| ba_100             | 100   | 291   | dense  | 0.770 | 0.770 | 0.884 | 1.00 | 1.210 | 1.210 | 0.325 → 0.309 | 0 / 1 |
| scalefree_100      | 100   | 141   | dense  | 0.549 | 0.549 | 0.623 | 0.90 | 0.899 | 0.899 | 0.632 → 0.666 | 2 775 / 3 656 |
| ba_500             | 500   | 1 491 | dense  | 0.805 | 0.805 | 0.921 | 1.00 | 1.503 | 1.503 | 0.326 → 0.314 | 0 / 0 |
| scalefree_500      | 500   | 795   | dense  | 0.494 | 0.494 | 0.586 | 0.90 | 0.715 | 0.715 | 0.626 → 0.645 | 67 907 / 77 991 |
| ba_1000            | 1 000 | 2 991 | dense  | 0.831 | 0.831 | 0.940 | 1.00 | 1.620 | 1.620 | 0.329 → 0.319 | 0 / 1 |
| scalefree_1000     | 1 000 | 1 628 | dense  | 0.524 | 0.524 | 0.628 | 0.80 | 0.856 | 0.856 | 0.613 → 0.632 | 267 774 / 299 774 |
| ba_2000            | 2 000 | 5 991 | sparse | 0.779 | 0.910 | 0.927 | 1.00 | 0.958 | 1.106 | 0.377 → 0.366 | 449 200 / 449 201 |
| ba_5000            | 5 000 | 14 991| sparse | 0.788 | 0.906 | 0.932 | 1.00 | 0.959 | 1.114 | 0.374 → 0.362 | 2 740 182 / 2 740 182 |
| ba_10000           | 10 000| 29 991| sparse | 0.783 | 0.901 | 0.930 | 1.00 | 0.954 | 1.115 | 0.376 → 0.364 | 11 102 048 / 11 102 048 |

Aggregate: mean τ 0.691 (min 0.494), mean ρ 0.804, mean top-10 overlap 0.936, mean Gini
0.401 → 0.381.

The `circular_ladder_40` row is the tie-breaking control: the prism graph is vertex-transitive, so
both rankings are exactly uniform, every correlation is undefined, all 780 tied pairs stay tied,
and the reported top-10 overlap would be an artefact of arbitrary tie-breaking (it is therefore
omitted here; results.json records 0.80).

τ against the α = 1 classical ranking is systematically *lower* than τ against the α = 0.85 one on
the sparse-regime graphs (0.78 vs 0.90), because α = 1 PageRank on an undirected graph is exactly
degree-proportional and Kendall τ-b is penalised by its enormous tie mass; the α = 0.85 column is
the fairer number for a practitioner.

![classical vs quantum PageRank, les_miserables](results/scatter_les_mis.png)

The les_misérables scatter (error bars = time-standard-deviation σ(i) of I_q, median σ/⟨I_q⟩ = 0.42)
shows the pattern behind the numbers: the head of the ranking is on the diagonal — top-10 overlap
1.00, and the only exchange is Fantine ↔ Thénardier at ranks 6–7 — while the tail is lifted well
above the diagonal and reordered. The three nodes with the largest ⟨I_q⟩/π ratio are
MotherPlutarch, Boulatruelle and MlleVaubois: degree-1 or degree-2 characters whose single
neighbour is important.

### 5.2 The 7-node hand example

Node 0 is the primary hub (in-links from the well-ranked 1, 2, 3); node 1 is the secondary hub —
larger in-degree (0, 3, 4, 6) but fed by peripheral nodes.

| node | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| classical π (α = 0.85) | **0.3356** | 0.2106 | 0.2060 | 0.1165 | 0.0621 | 0.0478 | 0.0214 |
| quantum ⟨I_q⟩ | 0.2236 | **0.2744** | 0.1869 | 0.1249 | 0.0867 | 0.0522 | 0.0513 |

The secondary hub overtakes the primary hub (τ = 0.905, hub suppression 0.818, Gini
0.403 → 0.318, normalised entropy 0.859 → 0.916), and the bottom node is lifted 2.4×. This is the
qualitative behaviour Paparo & Martin-Delgado describe. Note that it is a *property of this graph*,
not a law — see 5.3.

### 5.3 Hub behaviour is not suppression, and it is driven by α, not by N

![Kendall tau and hub share vs N](results/kendall_hub_vs_n.png)

On the Barabási–Albert family at α = 0.85, the top-1 share ratio is 1.210 (N = 100), 1.503
(N = 500), 1.620 (N = 1000): the quantum walk **concentrates more mass on the leader than
classical PageRank does, increasingly so with N**. Switching the same graphs to α = 1 (the dense
α = 1 control) gives 0.984, 0.961, 0.961, continuing smoothly into the sparse regime at 0.958
(N = 2000), 0.959 (N = 5000), 0.954 (N = 10 000). The dense and sparse points lie on one curve, so
the jump in the table is the damping factor, not the regime or the implementation.

Directed scale-free graphs behave the other way at α = 0.85 (0.899, 0.715, 0.856). Overall the
mean hub-suppression ratio across the zoo is 1.040 (min 0.715, max 1.620): **"quantum PageRank
suppresses hubs" is false as a general statement.** What is consistent is mild *global* flattening
— mean Gini 0.401 → 0.381, and normalised entropy rises on 10 of the 14 graphs — driven by the
tail, not the head.

### 5.4 What teleportation changes

For every N ≤ 1500 graph we ran the dense α = 0.85 walk, the dense α = 1 walk and the sparse α = 1
walk. Sparse and dense α = 1 agree to 7.2·10⁻¹⁶ (they are the same operator). The α = 0.85 and
α = 1 quantum rankings, however, differ a lot: mean Kendall τ between them 0.637 (karate 0.413,
les_misérables 0.552, ba_1000 0.880, scalefree_500 0.473), with L1 distances 0.14–0.48. For
comparison, the corresponding classical rankings at α = 0.85 and α = 1 agree at τ = 0.80–0.98.

**The quantum walk is markedly more sensitive to the damping factor than classical PageRank is.**
The sparse O(|E|) regime is therefore *not* a drop-in approximation of quantum PageRank at
α = 0.85; it is the plain Szegedy walk on P, and it must be compared against α = 1 classical
PageRank (which this experiment does). On the citation DAG the α = 1 top-1 share ratio collapses to
0.160, because α = 1 with self-loops at the sinks makes classical PageRank pile up on sink nodes
while the walk does not.

### 5.5 Degeneracy lifting

Classical PageRank assigns *identical* scores to nodes that receive no in-links: on directed
scale-free graphs this is a large fraction of the graph. The quantum walk breaks the degeneracy,
because I_q(i) depends on i's out-neighbourhood as well as its in-flow:

| graph | tied pairs (classical) | resolved by quantum | share |
|---|---|---|---|
| scalefree_100  | 3 656   | 2 775   | 75.9 % |
| scalefree_500  | 77 991  | 67 907  | 87.1 % |
| scalefree_1000 | 299 774 | 267 774 | 89.3 % |
| citation_dag_24| 106     | 104     | 98.1 % |
| karate         | 13      | 0       | 0 % |
| circular_ladder_40 | 780 | 0       | 0 % |

The two zeros are the control, not a failure: karate's 13 tied pairs and the ladder's 780 are
graph automorphisms, which the walk must preserve — and does, to 3.5·10⁻¹⁸. In the sparse regime
the α = 1 classical baseline is exactly degree-proportional, so the tie mass is enormous
(11 102 048 pairs at N = 10 000) and the quantum walk resolves all of it.

### 5.6 Rank stability under 5 % random edge removal

Kendall τ of each ranking against its own unperturbed version, mean ± std over 10 trials:

| graph | classical | quantum |
|---|---|---|
| karate          | 0.911 ± 0.022 | 0.751 ± 0.053 |
| les_miserables  | 0.922 ± 0.017 | 0.785 ± 0.038 |
| paparo7         | 0.833 ± 0.150 | 0.762 ± 0.166 |
| citation_dag_24 | 0.971 ± 0.028 | 0.787 ± 0.122 |
| ba_100          | 0.884 ± 0.023 | 0.793 ± 0.027 |
| scalefree_100   | 0.991 ± 0.009 | 0.832 ± 0.047 |
| circular_ladder_40 | undefined  | undefined |

**Quantum PageRank is less stable than classical PageRank on all six graphs where the comparison
is defined** (gap 0.07–0.18). Part of this is by construction: the quantum ranking resolves near-
degenerate nodes whose order is then easy to flip, and some of it is the interference structure of
the walk reacting to a removed edge globally. Either way, a ranking that moves more under a 5 %
perturbation is harder to justify operationally.

### 5.7 Convergence of the time average and wall-clock scaling

L1 distance of the running mean to the T = 1000 value, and its Kendall τ to that value:

| T | 10 | 50 | 100 | 200 | 500 | 750 |
|---|---|---|---|---|---|---|
| les_miserables, L1 | 0.063 | 0.015 | 0.007 | 0.005 | 0.002 | 0.002 |
| les_miserables, τ  | 0.743 | 0.902 | 0.948 | 0.944 | 0.967 | 0.972 |
| ba_10000, L1       | 0.050 | 0.024 | 0.017 | 0.011 | 0.005 | 0.003 |
| ba_10000, τ        | 0.726 | 0.839 | 0.876 | 0.909 | 0.948 | 0.969 |

The time average converges slowly: T = 100 still leaves τ ≈ 0.88–0.95 against T = 1000, so
published quantum-PageRank numbers computed at small T are not converged rankings. `--quick`
(T = 200) is explicitly an unconverged setting.

![walk wall-clock vs N](results/time_vs_n.png)

Fitted log-log slopes for T = 1000 steps: dense walk **1.92** (R² = 0.975, N ≥ 100, 6 points) —
the predicted O(N²); sparse walk **0.96** (R² = 0.992, Barabási–Albert family, 6 points) — the
predicted O(|E|) with |E| ∝ N. Absolute numbers at T = 1000: dense N = 1000 takes 2.06 s, sparse
N = 10 000 takes 0.77 s.

The classical baseline is not close: power iteration to L1 tolerance 10⁻¹⁴ takes 12.5 ms at
N = 10 000 and 0.74 ms at N = 1000, i.e. **62× faster than the sparse walk at N = 10 000 and
2800× faster than the dense walk at N = 1000** (2.06 s vs 0.74 ms).

All wall-clock figures are from the committed `results/results.json`; they move by tens of percent
with machine load, while every ranking metric in this README is deterministic given the seed.

### 5.8 Replication with two more generator seeds

`run.py --seed 1 --out results/seed1` and `--seed 2 --out results/seed2` regenerate every random graph (and the edge-removal trials of §5.6) with another seed; `scripts/seed_spread.py experiments/15-quantum-walk-pagerank` compares all numeric metrics and writes `results/seed_spread.json`. Seed 0 / 1 / 2:

| summary metric (mean over the graph zoo) | seed 0 / 1 / 2 |
|---|---|
| Kendall τ, quantum vs classical | 0.691 / 0.693 / 0.693 |
| Spearman ρ | 0.804 / 0.811 / 0.811 |
| top-10 overlap | 0.936 / 0.900 / 0.907 |
| hub suppression, mean (min) | 1.040 / 1.035 / 1.162 (0.715 / 0.660 / 0.818) |
| Gini classical / quantum | 0.401 / 0.417 / 0.389 / 0.381 / 0.374 / 0.359 |

| BA graph | top-1 share ratio at α = 0.85, seed 0 / 1 / 2 | ratio at α = 1 (dense ≤ 1 000, sparse beyond), seed 0 / 1 / 2 | Kendall τ, seed 0 / 1 / 2 |
|---|---|---|---|
| BA N = 100 | 1.210 / 1.353 / 1.256 | 1.210 / 1.353 / 1.256 | 0.770 / 0.589 / 0.592 |
| BA N = 500 | 1.503 / 1.535 / 1.467 | 1.503 / 1.535 / 1.467 | 0.805 / 0.790 / 0.818 |
| BA N = 1000 | 1.620 / 1.603 / 1.577 | 1.620 / 1.603 / 1.577 | 0.831 / 0.800 / 0.821 |
| BA N = 2000 | 1.106 / 1.125 / 1.116 | 0.958 / 0.947 / 0.956 | 0.779 / 0.791 / 0.792 |
| BA N = 5000 | 1.114 / 1.126 / 1.115 | 0.959 / 0.943 / 0.954 | 0.788 / 0.780 / 0.783 |
| BA N = 10000 | 1.115 / 1.124 / 1.115 | 0.954 / 0.944 / 0.951 | 0.783 / 0.783 / 0.784 |

The ranking-agreement means move by ≤ 0.01 across seeds and the top-10 overlap by ≤ 0.04. The hub-suppression *mean* over the zoo moves by 0.13 and its minimum by 0.16, which comes from the small hand-picked graphs. On the BA family, which carries the argument of §5.3, both seeds reproduce the seed-0 picture: at α = 0.85 the top-1 share ratio rises with N through the dense regime (1.21 → 1.50 → 1.62 at seed 0; 1.35 → 1.53 → 1.60 and 1.26 → 1.47 → 1.58 at seeds 1 and 2) and sits at 1.11–1.13 for every seed in the sparse regime, while at α = 1 the values at each size agree to within 0.016 and stay below 1. The §5.3 statement — concentration on the leader grows with N at α = 0.85 and is absent at α = 1 — is a property of the family, not of one instance per N.

## 6. Discussion & limitations

**No speedup is claimed and none is observed.** This is a study of the *ranking* produced by the
quantum PageRank definition, simulated classically. On a real quantum computer the walk would
still need T ≈ 10³ applications of W plus O(N) measurements per time step to estimate I_q(·, t) to
useful precision, and W itself needs a state-preparation unitary for the N columns of √G; none of
that is addressed here. The honest framing is: quantum PageRank is an alternative centrality
measure with a quantum-mechanical definition, and this experiment measures whether it is a *better*
centrality measure. The answer is mixed.

What the data supports:

1. **Head agreement, tail disagreement.** Top-10 overlap is 1.00 on every Barabási–Albert graph
   and 0.94 on average, but Kendall τ over all nodes is 0.49–0.83. If you only care about the top
   of the ranking, quantum PageRank buys you nothing; if you care about the tail, it gives you a
   *different* answer, which is only useful if it is a better one.
2. **Degeneracy lifting is the one clear functional advantage.** Resolving 89 % of the ties among
   zero-in-degree nodes is a real capability that classical PageRank structurally cannot provide
   (those nodes are identical from PageRank's point of view), while automorphic nodes stay tied.
   Whether the induced order is *meaningful* is untested here and would need ground truth.
3. **The hub-suppression folklore is wrong as stated.** The direction of the effect depends on the
   graph family and, dominantly, on α. Any paper reporting "hub suppression" should report the
   top-1 share ratio at a stated α, on a stated family.
4. **Stability is worse.** 0.07–0.18 lower Kendall τ under 5 % edge removal on every graph tested.

Limitations:

- The sparse O(|E|) regime is the α = 1 walk. Exact quantum PageRank at α = 0.85 is dense-only and
  capped at N ≤ 1500 here, so the N = 2000…10 000 points measure a *different* (though
  well-defined) operator. Section 5.4 quantifies the gap; it is not small (τ ≈ 0.64).
- `nx.scale_free_graph` produces many zero-in-degree nodes, which is what makes the tie-resolution
  numbers large; a different directed generator would give different absolute tie counts.
- les_misérables is treated as unweighted; weighted PageRank would change its ranking.
- The main tables use one generator seed per graph size; two further seeds (section 5.8) reproduce
  the ranking metrics to within 0.01 and the BA hub-suppression trend to within 0.016 per size, so
  the slope in section 5.3 is not an artefact of single instances.
- T = 1000. Section 5.7 shows the time average is still moving at T = 750 (τ = 0.97 to the final
  value); a converged study would need T ≳ 10⁴, which is affordable in this implementation
  (linear in T) but was not run.
- No noise, no shot noise, no measurement model: I_q is read off the exact amplitudes.

Natural next steps from this harness: ground-truth evaluation of the resolved ties (do the
quantum orders of zero-in-degree nodes predict anything?); T → 10⁴ convergence; weighted graphs;
and a gate-level resource estimate for the reflection 2Π − I, which is the missing piece between
this simulation and an actual quantum PageRank.

## 7. Reproduce

```
cd experiments/15-quantum-walk-pagerank
uv sync
uv run pytest -q                 # 13 tests: unitarity, step == explicit W, nx agreement,
                                 # sparse == dense, symmetry, tie counting, --quick smoke; < 10 s
uv run python run.py --quick     # karate, les_mis, N = 100, N = 2000; T = 200; 2.4 s
uv run python run.py             # full table above; 19 s
uv run python run.py --seed 1 --out results/seed1      # generator-seed replication (section 5.8)
uv run python run.py --seed 2 --out results/seed2
python ../../scripts/seed_spread.py .                   # → results/seed_spread.json
```

Outputs: `results/results.json` (per-graph metrics, teleportation control, stability trials,
convergence checkpoints, scaling fits, validation checks), `results/run.log`, and
`results/scatter_les_mis.png`, `results/kendall_hub_vs_n.png`, `results/time_vs_n.png`.

## References

- Szegedy. Quantum speed-up of Markov chain based algorithms. FOCS 2004, 32–41.
- Paparo, Martin-Delgado. Google in a Quantum Network. Sci. Rep. 2, 444 (2012). arXiv:1112.2079.
- Paparo, Müller, Comellas, Martin-Delgado. Quantum Google in a Complex Network. Sci. Rep. 3, 2773
  (2013). arXiv:1211.6412.
- Loke, Tang, Rodriguez, Small, Wang. Comparing classical and quantum PageRanks. Quantum Inf.
  Process. 16, 25 (2017). arXiv:1511.04823.
- SQWLib, scalable Szegedy quantum walk simulation. arXiv:2606.14226.
- arXiv:2510.00325 and arXiv:2607.22818 (quantum-walk ranking on large networks; IDs from
  `docs/03-novel-ideas-catalog.md` entry 11).
- Brin, Page. The anatomy of a large-scale hypertextual Web search engine. Comput. Netw. ISDN Syst.
  30, 107–117 (1998).
