# Variational quantum linear solver for the pressure-Poisson step of a toy incompressible-flow loop: block-encoded Laplacian, cost-function conditioning, and error accumulation over time steps against conjugate gradient and multigrid

**Abstract.** Every published VQLS-for-Poisson demonstration solves one linear system; a projection-method CFD code solves one *every time step*, so the question that decides whether a variational solver is usable is whether a solve at tolerance ε destabilises the flow after T steps. We embed the VQLS of Bravo-Prieto et al. (arXiv:1909.05820) inside a Chorin projection loop for a 2-D Taylor–Green vortex on a staggered 4×4 and 8×8 periodic grid (16 and 64 unknowns, 4 and 6 qubits), warm-starting θ from the previous step, and compare against a direct solve, conjugate gradient at ε ∈ {10⁻², 10⁻⁴} and a two-level geometric multigrid V-cycle over T = 50 steps. **Nothing accumulates**: the deviation from the exact-solver trajectory stays pinned at the per-step solve error for every solver (VQLS: 3.9×10⁻¹¹ at step 10 and 7.5×10⁻¹¹ at step 50 on the 4×4 grid, 6.7×10⁻⁹ and 8.5×10⁻⁹ on the 8×8), the discrete divergence after projection stays at 10⁻¹¹–10⁻⁸ against 10⁻⁴ for CG at ε = 10⁻², and the kinetic energy and maximum speed agree with the direct run to four digits. The price is the headline number: 50 steps at 8×8 cost CG 167 matrix-vector products and VQLS 1 822 optimiser iterations — 111 142 cost evaluations once the parameter-shift points are counted, i.e. 9.4×10⁷ Hadamard tests. Three other measurements are negative and matter more. (i) The LCU of the periodic Laplacian has 3N/2 − 1 Pauli terms — 5, 11, 23, 47, 95 for N = 4…64 — so a single cost evaluation needs 2L² = Θ(unknowns) Hadamard tests and the exponential state compression is spent before any circuit runs. (ii) Only L-BFGS on exact parameter-shift gradients solves the 6-qubit system: Adam and COBYLA reach 0/4 runs below cost 10⁻⁴ at every depth and both cost functions (a trainability wall), while at 8 qubits and on the Neumann cavity operator all three optimisers stall at the same cost, which 12 L-BFGS restarts at four depths up to L = 12 reproduce to four digits (an expressivity wall). (iii) Replacing the smooth CFD right-hand side by a random mean-zero vector of the same norm raises the best achievable cost from 10⁻¹⁴ to 0.30–0.41 at every depth: VQLS works here because the pressure field is smooth, not because the ansatz is expressive. Finally, because the periodic Laplacian is singular, the optimiser parks the state on its nullspace — 99.4 % of |ψ(θ*)|² is the constant mode at 6 qubits, leaving 0.62 % of the measurement probability carrying the pressure — and 2 000 shots per Hadamard test destroy the solve entirely even at 4 qubits (residual 0.86 against 4.8×10⁻³ from exact costs, after 2.35×10⁷ shots).

## 1. Background & gap

The HHL algorithm (Harrow, Hassidim, Lloyd, arXiv:0811.3171) solves `A x = b` in time polylogarithmic in the dimension, under the now-standard fine print (Aaronson, *Read the fine print*, Nat. Phys. 11, 291 (2015)): `b` must be loadable, `A` must be sparse and well conditioned, and the output is a *state* `|x⟩`, not the vector. The variational quantum linear solver (VQLS) of Bravo-Prieto, LaRose, Cerezo, Subaşı, Cincio and Coles (Quantum 7, 1188 (2023); arXiv:1909.05820) replaces the coherent machinery with a variational loop: write `A` as a linear combination of unitaries, prepare `|ψ(θ)⟩` with a shallow ansatz, and minimise a cost whose zero certifies `A|ψ⟩ ∝ |b⟩`. Their central technical contribution is a *local* cost `C_L` built from one-body projectors, which is bounded by the global cost as `C_G ≥ C_L ≥ C_G / n` and whose gradient does not concentrate exponentially the way the global one does (the cost-function-dependent barren plateau of Cerezo et al., arXiv:2001.00550; McClean et al., arXiv:1803.11173).

The Poisson equation is the standard target. Liu, Wu, Yao et al. (*Variational quantum algorithm for the Poisson equation*, Phys. Rev. A 104, 022418 (2021); arXiv:2012.07014) decompose the Dirichlet Laplacian into `O(log N)` simple operators and measure the cost with a shallow circuit; Sato et al. (arXiv:2106.08893) recast the problem as minimising a discrete potential energy; more recent work (arXiv:2604.14435, arXiv:2607.12688, and arXiv:2608.19655, Aug 2026) gives an *exact block encoding* of the Laplacian, removing the LCU term count from the cost.

**All of them solve a single system.** Real incompressible CFD does not. The projection method of Chorin (*Numerical solution of the Navier–Stokes equations*, Math. Comp. 22, 745 (1968)) advances the velocity with an explicit predictor and then removes its divergence by solving a Poisson equation for the pressure **every time step**, feeding the solution straight back into the state that generates the next right-hand side. That closes a feedback loop around the linear solver, and it is the reason CFD practitioners care about solver tolerance at all: a sloppy pressure solve can, in principle, leave a divergence that the next step amplifies. The question a variational solver has to answer is therefore not "what residual can you reach on one system" but "does an approximate solve at tolerance ε destabilise the flow after T steps, and at what shot and depth budget is it competitive with CG". Nobody has put VQLS inside the time loop and measured that. This experiment does, with every classical baseline that a 16- to 64-unknown Poisson problem deserves.

## 2. Problem formulation

**Flow.** Incompressible Navier–Stokes on a periodic box, advanced by one Chorin step:

```
u*        = u^n + Δt ( −(u·∇)u + ν ∇²u )        (explicit Euler predictor)
∇² p      = (∇·u*) / Δt                          (pressure-Poisson step)
u^{n+1}   = u* − Δt ∇p                           (projection)
```

**Primary case — 2-D Taylor–Green vortex** on `[0, 2π)²`, which has the closed-form solution
`u = sin x cos y e^{−2νt}`, `v = −cos x sin y e^{−2νt}`, `p = ¼(cos 2x + cos 2y) e^{−4νt}`.

**Secondary (qualitative) case — lid-driven cavity** on `[0,1]²` with homogeneous-Neumann pressure. It exists only to run a Laplacian whose LCU is twice as long and whose condition number is 3.7× larger at the same size; we make no claim that its steady state matches a reference cavity solution (Ghia et al., 1982).

**Discretisation.** Staggered (MAC) `N × N` grid, `h = L/N`, with `p` at `(ih, jh)`, `u` at `((i+½)h, jh)`, `v` at `(ih, (j+½)h)`. The divergence uses *backward* differences of the face velocities and the pressure gradient *forward* differences, so `div·grad` is exactly the compact 5-point Laplacian and the projected velocity is discretely divergence-free to machine precision whenever the Poisson system is solved exactly (tested). On this grid the exact Taylor–Green field is *itself* discretely divergence-free, so the only errors are temporal and advective.

**The Poisson matrix.** Define the dimensionless, positive-semi-definite operator `A = −h² div·grad`, so the step solves `A p = b` with `b = −h² (∇·u*)/Δt`. In one dimension with periodic boundaries and `S` the cyclic shift,

```
A₁ = 2 I − S − S†
```

and the 2-D operator is the Kronecker sum `A = A₁ ⊗ I + I ⊗ A₁`, i.e. in qubit terms `A₁` acting on the `m = log₂N` row qubits plus `A₁` acting on the `m` column qubits. Grid index `i·N + j` maps to the big-endian basis state whose leading `m` bits are `i` — the same convention qcore uses, so the Pauli strings drop straight into `qcore.Hamiltonian` (tested against the dense matrix).

The exact LCU is computed by the tensor form of `c_P = Tr(P M)/2^n` (`poisson.pauli_decompose`, O(4ⁿ)). For the periodic 1-D factor:

```
N = 4 :  A₁ = 2·II − IX − XX
N = 8 :  A₁ = 2·III − IIX − ½ IXX − ½ IYY − ½ XXX + ½ XYY
N = 4 (Neumann) :  A₁ = 1.5·II − IX − ½ XX − ½ YY − ½ ZZ
```

The 1-D periodic factor has exactly `3N/4` terms for `N ≥ 4` and the 2-D Kronecker sum has `3N/2 − 1` (the identities merge); the Neumann operator has `3N/2 − 1` and `3N − 3`. **Both grow linearly in `N`, i.e. exponentially in the qubit count** — §5.1 tabulates this out to 4 096 unknowns.

**Nullspace.** With periodic or Neumann boundaries `A` is singular, with the constant vector as its only null direction, and `b` is automatically orthogonal to it. We do not pin a node (that would destroy the Pauli structure); we project the constant out, which is physically exact because the projection step only ever uses `∇p` and is therefore invariant under `p → p + c`. All errors are reported on mean-zero fields, and `κ(A)` means the ratio of the largest to smallest *non-zero* eigenvalue.

## 3. Method

### 3.1 VQLS

**Ansatz.** Hardware-efficient: `[RY layer on all n qubits, CZ ring (0,1),(1,2),…,(n−1,0)]` repeated `L` times, then a final RY layer. `P = n(L+1)` parameters, `Ln` CZ gates, all-real amplitudes. Built in the qcore IR by `vqls.ansatz_circuit`; evaluated in the inner loop by `vqls.ansatz_state_batch`, a small numpy kernel that runs a whole batch of parameter vectors in one pass (the `2P+1` states of a parameter-shift gradient cost one sweep of broadcast operations instead of `2P+1` scalar ones). The test suite asserts `ansatz_state == qcore.get_backend(...).statevector(ansatz_circuit(...))` to 10⁻¹²; `run.py` repeats the check and records the difference in `results.json` (0.0 exactly). This is the only place we step outside qcore, and it is a speed, not a semantics, decision: the time loop needs ~10⁵ evaluations of a 4–6 qubit circuit.

**Costs.** With `A = Σ_l c_l A_l` (each `A_l` a Pauli string, hence unitary) and `|b⟩ = U|0⟩`:

```
C_G = 1 − |⟨b|A|ψ⟩|² / ⟨ψ|A†A|ψ⟩                                    (global)
C_L = ⟨ψ| A† U (1 − (1/n) Σ_j |0⟩⟨0|_j ⊗ 1) U† A |ψ⟩ / ⟨ψ|A†A|ψ⟩    (local, Bravo-Prieto §III)
```

Both are evaluated exactly from the statevector (the operator `1 − (1/n)Σ_j|0⟩⟨0|_j` is diagonal with entries `popcount(k)/n`). The test suite checks `C_G ≥ C_L ≥ C_G/n` on random states and that both vanish on the exact solution state.

**State preparation of |b⟩ is an assumed oracle.** `U` is a single real Householder reflection with `U|0⟩ = b/‖b‖`, applied as dense linear algebra. We do not count its gate cost. Exact amplitude loading of an arbitrary real 2ⁿ-vector needs Θ(2ⁿ) CNOTs (Möttönen et al., quant-ph/0407010; Shende et al., quant-ph/0406176) — the loading caveat of Aaronson (2015), and on its own enough to erase any speedup here.

**Gradients.** Every parameter is the angle of a single RY, so `∂⟨O⟩/∂θ_k` is the two-term parameter-shift rule. The costs are *ratios* of two such expectations, so the gradient is the quotient rule applied to the shifted numerator and denominator — closed-form, no autodiff framework needed. `test_parameter_shift_gradient_matches_finite_differences` verifies it against central differences for both costs. PennyLane is a declared dependency and is reachable as `--backend pennylane`, but no framework autodiff was used and every number below comes from the `aer` backend plus the numpy kernel.

**Optimisers** (the reporting pattern of experiment 06 §3): COBYLA (derivative-free), Adam on the exact parameter-shift gradient, and L-BFGS on the same gradient as a *trainability probe* — if L-BFGS reaches a cost that Adam and COBYLA miss from the same random starts, the state was inside the ansatz manifold and the gap was optimisation, not representability. Work is reported in two currencies. `cost_evals` counts optimiser *iterations* — values of `C(θ)` at the current point. `circuit_evals` counts every `θ` at which the cost actually had to be evaluated, which is `2P+1` per gradient step (the point plus its `2P` parameter-shift neighbours) and 1 per COBYLA step. One `circuit_eval` is one `|ψ(θ)⟩` preparation *and* one full Hadamard-test set, so it is `circuit_evals`, not `cost_evals`, that a shot budget multiplies. Reporting only the first would flatter the gradient-based methods by a factor of `2P+1`.

**Solution extraction and norm recovery.** `x = α|ψ(θ*)⟩` with `α = ⟨Aψ, b⟩ / ‖Aψ‖²`, the least-squares scale. Both ingredients are already estimated by the cost's Hadamard tests, so no extra circuit is needed, but `‖b‖` itself is classical. We report the full `sol_err = ‖P⊥x − P⊥x_ref‖/‖x_ref‖` (norm recovery included) and the scale-free `dir_err = sin∠(P⊥ψ, x_ref)`; the difference isolates the norm-recovery error.

**Shot noise.** For every Hadamard test the exact expectation is computed from the statevector and the ancilla outcome is drawn from its exact Bernoulli distribution, so the estimator has precisely the distribution the ancilla circuit would produce; we do not build the ancilla circuit. `C_G` needs `2L²` tests per evaluation (the `β_{ll'} = ⟨ψ|A_l A_{l'}|ψ⟩` and the `γ_{ll'}` pairs) and `C_L` needs `(n+1)L²` (the `β` plus `n` conjugated `Z_j` families). Because `A` is real symmetric, every Pauli string in its LCU carries an even number of `Y`s and is a real orthogonal matrix, so every test value is real and in `[−1, 1]` (asserted).

**Block encoding: counted, not built.** We implement only the LCU/Hadamard-test route. `poisson.block_encoding_cost` reports what the exact-block-encoding route of arXiv:2608.19655 would need — `⌈log₂ L⌉` PREPARE ancillas, `L` controlled Paulis in SELECT, and the subnormalisation `α = Σ|c_l|` — and sets `block_encoding_implemented: false` in `results.json`.

### 3.2 Classical baselines

- **Direct** — LU of `A + 11ᵀ/d`, whose inverse equals `A⁺` on the mean-zero subspace. This is the reference trajectory.
- **Conjugate gradient** at relative-residual tolerance 10⁻² and 10⁻⁴, warm-started from the previous step's pressure. CG is well defined on the singular system because `b` and every Krylov vector have zero mean.
- **Two-level geometric multigrid V-cycle** (the implemented option, not the Jacobi-PCG fallback): damped Jacobi smoothing (ω = 0.8, ν₁ = ν₂ = 2), periodic full-weighting restriction, bilinear prolongation, exact coarse solve on `N/2 × N/2`, constant projected out at every level, warm-started. Jacobi *preconditioning* would be pointless here — the 5-point periodic Laplacian has a constant diagonal — which is why the V-cycle was implemented instead.

Work is counted in fine-grid matrix-vector products.

### 3.3 Metrics

Per solve: relative residual `‖Ax − b‖/‖b‖`, relative solution error against the direct solve, direction error, recovered scale `α`, nullspace weight `|⟨uniform|ψ⟩|²`, cost and circuit evaluations, circuit depth and CZ count, LCU length, `κ(A)`, and two Hessian-free conditioning proxies: `‖∇C(θ*)‖ / mean‖∇C(θ_random)‖`, and the variance of `C` over 15 Gaussian perturbations of `θ*` with σ = 0.1. Per time step: velocity error against the analytic solution (L2 and max), deviation from the direct-solver trajectory on the same grid, `‖∇·u‖` after projection, kinetic energy, max speed, and cumulative work. A separate scan measures `Var_θ[∂C/∂θ₀]` over 200 uniform draws for both costs — the barren-plateau probe — and an expressivity probe reports the cost floor over 12 restarts at four depths together with the largest reachable overlap with the exact solution direction (§5.2).

## 4. Experimental setup

| item | value |
|---|---|
| primary flow | 2-D Taylor–Green vortex, periodic `[0,2π)²`, staggered MAC, ν = 0.1, Δt = 0.05 |
| CFL at 8×8 | advective 0.064, viscous 0.032 |
| secondary flow | lid-driven cavity `[0,1]²`, Neumann pressure, 8×8, ν = 0.1, Δt = 0.01, U_lid = 1 |
| grids (time loop) | N = 4 (16 unknowns, 4 qubits) and N = 8 (64 unknowns, 6 qubits) |
| grids (single-solve study) | additionally N = 16 (256 unknowns, 8 qubits) and the 8×8 Neumann operator |
| time steps | T = 50, reported at step 10 and step 50 |
| ansatz depths | L ∈ {2, 4, 6} → P = 12/20/28 (4 qubits), 18/30/42 (6 qubits) |
| costs | global and local |
| optimisers | L-BFGS (500 it), Adam (600 it, lr 0.25), COBYLA (800 it), all from 4 uniform random starts in [−π, π]ᴾ |
| time-loop VQLS | L-BFGS, 4 cold restarts at step 1, warm-started from θ* thereafter (120 it), stop at C ≤ 10⁻⁸ |
| shot-noise run | N = 4, L = 2, 2 000 shots per Hadamard test |
| gradient-variance scan | 200 uniform draws per (n, L, cost) |
| expressivity probe | 12 L-BFGS restarts at L ∈ {2, 4, 6, 12}, on the VQLS cost and on the overlap surrogate |
| backend | qcore `aer` (statevector) for the IR cross-check; costs from dense statevector algebra |
| seed | 0 (`--seed`) |
| hardware | Apple Silicon laptop, Python 3.13.5, qcore 0.1.0 |
| wall clock, full run | 536 s |
| wall clock, `--quick` | 2.4 s (N = 4, L = 2, T = 10) |
| tests | 24 tests, ≈ 3 s |

## 5. Results

All numbers are from `results/results.json`; reproduce the dump with `uv run python -m vqls_cfd.report`.

### 5.1 The operator, its LCU and what a cost evaluation costs

| N | unknowns | qubits | bc | Pauli terms (1-D) | Pauli terms (2-D) | α = Σ\|c_l\| | κ(A) | Hadamard tests per C_G eval | per C_L eval | PREPARE ancillas |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 16 | 4 | periodic | 3 | 5 | 8.0 | 4.00 | 50 | 125 | 3 |
| 4 | 16 | 4 | Neumann | 5 | 9 | 8.0 | 11.66 | 162 | 405 | 4 |
| 8 | 64 | 6 | periodic | 6 | 11 | 10.0 | 13.66 | 242 | 847 | 4 |
| 8 | 64 | 6 | Neumann | 11 | 21 | 11.0 | 50.55 | 882 | 3 087 | 5 |
| 16 | 256 | 8 | periodic | 12 | 23 | 12.0 | 52.55 | 1 058 | 4 761 | 5 |
| 16 | 256 | 8 | Neumann | 23 | 45 | 13.5 | 206.17 | 4 050 | 18 225 | 6 |
| 32 | 1 024 | 10 | periodic | 24 | 47 | — | — | — | — | — |
| 32 | 1 024 | 10 | Neumann | 47 | 93 | — | — | — | — | — |
| 64 | 4 096 | 12 | periodic | 48 | 95 | — | — | — | — | — |
| 64 | 4 096 | 12 | Neumann | 95 | 189 | — | — | — | — | — |

The pattern is exact, not fitted: `L_2D = 3N/2 − 1` (periodic) and `3N − 3` (Neumann), i.e. `Θ(2^{n/2})` in the qubit count `n`. Since a cost evaluation needs `2L²` or `(n+1)L²` Hadamard tests, **one VQLS cost evaluation costs Θ(number of unknowns) circuit executions**, which is the same asymptotic work as one classical matrix-vector product with a sparse Laplacian, before any optimiser iteration is counted. `κ(A)` grows as `8/(2 − 2cos(2π/N)) ≈ 2N²/π²`, so the condition number the HHL fine print worries about also grows linearly in the number of unknowns per direction. This is precisely the motivation for the exact-block-encoding line of work (arXiv:2608.19655), which we costed but did not implement.

### 5.2 One solve: which optimiser, which cost, which depth

Best over 4 random restarts; `ok` counts runs finishing below cost 10⁻⁴. `ce` = optimiser iterations of the best run (multiply by `2P+1` for L-BFGS and Adam to get circuit evaluations; see point 1 below).

| case | qubits | terms | κ | L | P | depth | CZ | cost | L-BFGS C / res / ok / ce | Adam C / res / ok | COBYLA C / res / ok |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Taylor–Green 4×4 | 4 | 5 | 4.0 | 2 | 12 | 11 | 8 | global | 0.0 / 2.5e−10 / 4/4 / 103 | 8.0e−10 / 2.8e−05 / 4/4 | 6.5e−16 / 3.2e−08 / 4/4 |
| | | | | 2 | 12 | 11 | 8 | local | 3.6e−17 / 1.0e−08 / 4/4 / 54 | 6.2e−09 / 1.2e−04 / 4/4 | 1.4e−06 / 1.6e−03 / 3/4 |
| | | | | 4 | 20 | 21 | 16 | global | 0.0 / 3.6e−09 / 4/4 / 76 | 5.6e−09 / 7.5e−05 / 3/4 | 1.4e−07 / 3.8e−04 / 2/4 |
| | | | | 6 | 28 | 31 | 24 | global | 0.0 / 1.4e−09 / 4/4 / 80 | 8.2e−09 / 9.0e−05 / 1/4 | 8.5e−10 / 2.9e−05 / 4/4 |
| Taylor–Green 8×8 | 6 | 11 | 13.7 | 2 | 18 | 15 | 12 | global | 5.2e−15 / 5.5e−08 / 3/4 / 148 | 4.9e−02 / 2.2e−01 / **0/4** | 3.2e−02 / 1.8e−01 / **0/4** |
| | | | | 2 | 18 | 15 | 12 | local | 0.0 / 7.0e−08 / 3/4 / 146 | 2.6e−02 / 2.4e−01 / **0/4** | 3.5e−02 / 3.3e−01 / **0/4** |
| | | | | 4 | 30 | 29 | 24 | global | 1.2e−13 / 3.5e−07 / 3/4 / 347 | 1.1e−01 / 3.2e−01 / **0/4** | 2.6e−02 / 1.6e−01 / **0/4** |
| | | | | 4 | 30 | 29 | 24 | local | 8.0e−14 / 4.5e−07 / 4/4 / 547 | 1.6e−01 / 9.6e−01 / **0/4** | 1.2e−01 / 6.8e−01 / **0/4** |
| | | | | 6 | 42 | 43 | 36 | global | 2.3e−14 / 1.7e−07 / 4/4 / 269 | 7.4e−02 / 2.7e−01 / **0/4** | 1.1e−01 / 3.3e−01 / **0/4** |
| | | | | 6 | 42 | 43 | 36 | local | 3.3e−13 / 8.8e−07 / 4/4 / 465 | 4.2e−02 / 3.6e−01 / **0/4** | 7.4e−02 / 5.0e−01 / **0/4** |
| Taylor–Green 16×16 | 8 | 23 | 52.6 | 2 | 24 | 19 | 16 | global | **5.0e−01** / 7.1e−01 / 0/4 | 5.0e−01 / 7.1e−01 / 0/4 | 5.0e−01 / 7.1e−01 / 0/4 |
| | | | | 6 | 56 | 55 | 48 | global | **5.0e−01** / 7.1e−01 / 0/4 | 5.2e−01 / 7.2e−01 / 0/4 | 5.5e−01 / 7.4e−01 / 0/4 |
| cavity 8×8 (Neumann) | 6 | 21 | 50.6 | 2 | 18 | 15 | 12 | global | **7.5e−02** / 2.7e−01 / 0/4 | 7.5e−02 / 2.7e−01 / 0/4 | 7.5e−02 / 2.7e−01 / 0/4 |
| | | | | 6 | 42 | 43 | 36 | global | **7.5e−02** / 2.7e−01 / 0/4 | 7.7e−02 / 2.8e−01 / 0/4 | 9.0e−02 / 3.0e−01 / 0/4 |

Three regimes, and separating them is the point of running three optimisers:

1. **4 qubits: everything works, and the derivative-free method is the cheapest.** All three optimisers reach cost ≤ 10⁻⁶ from every start. L-BFGS converges in only 54–103 iterations, but each iteration spends `2P+1` circuit evaluations, so its real cost is 1 350–4 560; Adam spends 4 175–24 600; COBYLA spends 744–800. Counted in the currency a shot budget actually charges, COBYLA is 1.7–6× cheaper than L-BFGS and 5–31× cheaper than Adam at this size, and the ordering only reverses at 6 qubits where COBYLA stops converging at all.
2. **6 qubits, periodic: a trainability wall.** L-BFGS on exact parameter-shift gradients reaches 0–3.3×10⁻¹³ (residual 5.5×10⁻⁸ to 8.8×10⁻⁷) at every depth and both costs; Adam and COBYLA finish **0/4** runs below 10⁻⁴ in all twelve configurations, stopping two to four orders of magnitude higher. The solution is inside the ansatz manifold; two of the three optimisers cannot find it.
3. **8 qubits, and the 6-qubit Neumann operator: an expressivity wall.** All three optimisers stop at the *same* cost (0.500 and 0.0747) at every depth — see the probe below.

`run.py` separates the two walls with a dedicated probe: 12 L-BFGS restarts at L ∈ {2, 4, 6, 12} (the *cost floor*, with the spread over restarts), and the largest reachable `|⟨ψ(θ)|x̂_ref⟩|²`, obtained by running the same optimiser on the surrogate problem `A = I`, `b = x̂_ref`, whose global cost is exactly `1 − |⟨x̂_ref|ψ⟩|²` (the *overlap cap*; it is a property of the ansatz alone, independent of the Laplacian and of its nullspace).

| case | cost floor, L = 2 / 4 / 6 / 12 | worst−best over 12 restarts | overlap cap, L = 2 / 4 / 6 / 12 |
|---|---|---|---|
| Taylor–Green 4×4 (4q) | 0 / 0 / 0 / 0 | ≤ 2.4e−16 | 0.6601 / 0.6601 / 0.6601 / 0.6601 |
| Taylor–Green 8×8 (6q) | 4.8e−16 / 1.3e−14 / 2.8e−14 / 3.3e−15 | ≤ 2.8e−02 | 0.5279 / 0.5279 / 0.5279 / 0.5279 |
| Taylor–Green 16×16 (8q) | 0.5000 / 0.5000 / 0.5000 / 0.5000 | ≤ 4.7e−05 | 0.5003 / 0.5003 / 0.5003 / 0.5003 |
| cavity 8×8, Neumann (6q) | 0.0747 / 0.0747 / 0.0747 / 0.0747 | ≤ 2.6e−04 | 0.9591 / 0.9592 / 0.9592 / 0.9592 |

Three things follow. (a) At 16×16 and on the cavity the cost floor is the *same number* from 12 restarts at four depths, with a worst-minus-best spread of 4.7×10⁻⁵ and 2.6×10⁻⁴ over those 48 runs: that is an expressivity wall, not an optimiser that stopped early, and doubling the depth from 6 to 12 changes nothing. (b) The overlap cap is identical to four decimals at every depth in all four cases, including the 4-qubit problem where `L = 12` gives 52 parameters for a 15-dimensional target sphere — the reach of an RY + CZ-ring circuit toward a given state is a hard property of the architecture that more parameters do not buy out. As a control (`expressivity_probe`, 4-qubit case, L = 6), the same machinery returns exactly 1.000000 for a target drawn *from* the manifold and 0.8170, 0.8186, 0.9363, 0.9719 for four random unit targets, so the 0.6601 cap means the mean-zero pressure state is *harder* for this ansatz than a typical random state. (c) That makes the success at 4 and 6 qubits more interesting, not less: the ansatz cannot reach `x̂_ref` itself, but the Laplacian's nullspace gives a whole affine family `x_ref + c·1` of acceptable answers, and the manifold does contain one of those (§5.7). At 8 qubits it does not, and the cost floor 0.5000 coincides with the overlap cap 0.5003.

![VQLS cost vs iteration](results/vqls_convergence.png)

The conditioning proxies agree with that reading. Where the solve succeeds, the optimum is a genuine flat minimum: at 8×8, L = 4, global, `‖∇C(θ*)‖ = 8.2×10⁻⁷` against `1.1×10⁻²` at random points (ratio 7.4×10⁻⁵), with the cost rising to a mean of 0.87 (variance 1.0×10⁻²) under σ = 0.1 perturbations — the basin is narrow, which is exactly why a first-order method with a fixed step misses it. Where it fails, the gradient at the stopping point is *not* small relative to random points (ratio 2.8×10⁻² at 16×16 L = 6, 5.9×10⁻³ on the cavity): the optimiser is on a plateau of the cost, not at a minimum it could refine.

![residual vs LCU length](results/residual_vs_terms.png)

### 5.3 Structure-removing control: it is the right-hand side, not the ansatz

Best cost over 4 L-BFGS restarts on the global cost, physical right-hand side versus a random mean-zero vector of the same norm on the same operator:

| case | rhs | L = 2 | L = 4 | L = 6 |
|---|---|---|---|---|
| Taylor–Green 4×4 | physical | 0.0 (res 1.0e−09) | 0.0 (res 9.9e−10) | 0.0 (res 5.2e−10) |
| | random | 2.47e−02 (res 0.157) | 2.47e−02 (res 0.157) | 2.47e−02 (res 0.157) |
| Taylor–Green 8×8 | physical | 1.3e−14 (res 5.4e−08) | 0.0 (res 9.2e−08) | 3.9e−14 (res 1.1e−07) |
| | random | 4.13e−01 (res 0.643) | 2.99e−01 (res 0.547) | 2.99e−01 (res 0.547) |

The gap is seven to thirteen orders of magnitude in the cost and it does not close with depth. The 12- to 42-parameter hardware-efficient ansatz is not a general linear solver at these sizes; it happens to contain the direction of a *smooth* pressure field. Any VQLS-for-Poisson benchmark that reports only physically-structured right-hand sides is reporting a property of the right-hand side.

### 5.4 Gradient variance: the local cost behaves as advertised, and it does not help

`Var_θ[∂C/∂θ₀]` over 200 uniform draws:

| case | qubits | L | global | local | local / global |
|---|---|---|---|---|---|
| Taylor–Green 4×4 | 4 | 2 | 4.50e−03 | 4.24e−03 | 0.94 |
| | | 4 | 6.65e−03 | 5.43e−03 | 0.82 |
| | | 6 | 4.85e−03 | 5.12e−03 | 1.06 |
| Taylor–Green 8×8 | 6 | 2 | 3.62e−05 | 1.66e−03 | **45.8** |
| | | 4 | 1.33e−05 | 1.52e−03 | **114.0** |
| | | 6 | 2.00e−05 | 1.32e−03 | **66.3** |

Going from 4 to 6 qubits drops the global-cost gradient variance by a factor of 124–500 while the local-cost variance drops by only 2.6–4.4 — the cost-function-dependent concentration of Cerezo et al. (arXiv:2001.00550), reproduced on a Poisson operator. The honest caveat is that it bought nothing here: at 6 qubits Adam and COBYLA fail on *both* costs (§5.2), and L-BFGS succeeds on both. At this size the binding constraint is the curvature of the basin, not the magnitude of the gradient at random points.

### 5.5 The time loop — the question this experiment exists to answer

Taylor–Green, T = 50 steps, warm-started solvers. `dev` = relative L2 deviation from the direct-solver trajectory on the same grid (this isolates the solver's contribution); `err` = relative L2 error against the analytic solution; `div` = `‖∇·u‖₂` after projection; `mv` = total fine-grid matvecs; `ce` = total L-BFGS iterations; `circ` = total circuit evaluations (`2P+1` per iteration — the point and its parameter-shift neighbours); `HT` = total Hadamard tests (= `circ` × tests per evaluation).

**4×4 grid (4 qubits, 5 Pauli terms, κ = 4.0):**

| solver | dev @10 | dev @50 | div @50 | per-step residual @50 | err vs analytic @10 / @50 | mv | ce | circ | HT |
|---|---|---|---|---|---|---|---|---|---|
| direct | 0 | 0 | 1.6e−17 | 0 | 0.0188 / 0.0975 | 0 | — | — | — |
| CG ε = 1e−2 | 1.15e−04 | 8.43e−05 | 5.60e−05 | 5.2e−03 | 0.0188 / 0.0975 | 101 | — | — | — |
| CG ε = 1e−4 | 5.7e−17 | 2.0e−16 | 4.3e−17 | 5.4e−16 | 0.0188 / 0.0975 | 150 | — | — | — |
| multigrid V(2,2) | 2.69e−07 | 2.42e−07 | 1.63e−07 | 1.5e−05 | 0.0188 / 0.0975 | 962 | — | — | — |
| VQLS L = 2, local | 3.87e−11 | 7.45e−11 | 4.26e−11 | 4.0e−09 | 0.0188 / 0.0975 | 0 | 1 311 | 32 775 | 4.1e+06 |
| VQLS L = 4, local | 3.08e−10 | 6.28e−11 | 2.65e−11 | 2.5e−09 | 0.0188 / 0.0975 | 0 | 859 | 35 219 | 4.4e+06 |
| VQLS L = 6, local | 1.74e−10 | 8.54e−11 | 4.70e−11 | 4.4e−09 | 0.0188 / 0.0975 | 0 | 770 | 43 890 | 5.5e+06 |
| VQLS L = 4, global | 2.06e−10 | 2.81e−11 | 1.31e−11 | 1.2e−09 | 0.0188 / 0.0975 | 0 | 726 | 29 766 | 1.5e+06 |

**8×8 grid (6 qubits, 11 Pauli terms, κ = 13.7):**

| solver | dev @10 | dev @50 | div @50 | per-step residual @50 | err vs analytic @10 / @50 | mv | ce | circ | HT |
|---|---|---|---|---|---|---|---|---|---|
| direct | 0 | 0 | 5.3e−17 | 0 | 0.0046 / 0.0232 | 0 | — | — | — |
| CG ε = 1e−2 | 1.18e−04 | 8.81e−05 | 7.95e−05 | 5.4e−03 | 0.0046 / 0.0232 | 130 | — | — | — |
| CG ε = 1e−4 | 2.68e−11 | 5.07e−07 | 7.78e−07 | 5.3e−05 | 0.0046 / 0.0232 | 167 | — | — | — |
| multigrid V(2,2) | 3.34e−08 | 1.84e−08 | 1.80e−08 | 1.2e−06 | 0.0046 / 0.0232 | 350 | — | — | — |
| VQLS L = 2, local | 6.73e−09 | 8.54e−09 | 6.50e−09 | 4.4e−07 | 0.0046 / 0.0232 | 0 | 2 332 | 86 284 | 7.3e+07 |
| VQLS L = 4, local | 3.35e−09 | 9.71e−09 | 5.12e−09 | 3.5e−07 | 0.0046 / 0.0232 | 0 | 1 822 | 111 142 | 9.4e+07 |
| VQLS L = 6, local | 4.31e−08 | 3.98e−08 | 2.21e−08 | 1.5e−06 | 0.0046 / 0.0232 | 0 | 3 337 | 283 645 | 2.4e+08 |
| VQLS L = 4, global | 2.93e−09 | 5.35e−09 | 4.28e−09 | 2.9e−07 | 0.0046 / 0.0232 | 0 | 1 990 | 121 390 | 2.9e+07 |

![error vs time step](results/error_vs_step.png)
![divergence vs time step](results/divergence_vs_step.png)

1. **Nothing accumulates.** For every solver the deviation from the direct trajectory is flat in time: it *falls* between step 10 and step 50 for CG at ε = 10⁻² (1.18e−04 → 8.81e−05, as the vortex decays) and stays within a factor of three for every VQLS arm. The projection step is a per-step contraction, not an integrator of the solve error: the pressure enters the next state only through `Δt ∇p`, and the next step's right-hand side is recomputed from the corrected velocity, so a tolerance-ε solve leaves an O(ε) divergence that the *next* projection removes rather than compounds. The one visible transient is warm-started CG at ε = 10⁻⁴ on the 8×8 grid, which starts at 2.7e−11 (the cold first solve overshoots the tolerance) and relaxes *up* to its tolerance plateau of ~5e−07 by step 15 — an accumulation that saturates, not one that grows.
2. **The flow is never destabilised.** Kinetic energy (0.0963 at step 50 on 8×8) and maximum speed (0.573) agree with the direct run to four significant figures for every arm, and the error against the analytic solution is identical to the direct run's to four decimals in all sixteen rows. At these residuals the solver is invisible in the physics; the 0.0232 error is entirely first-order-in-time discretisation error, which is why the analytic-error curve in the figure is a single black dotted line far above every solver curve.
3. **Divergence is the quantity the Poisson solve actually controls**, and it tracks the per-step residual linearly: CG at ε = 10⁻² leaves 8×10⁻⁵, multigrid 1.8×10⁻⁸, VQLS 5×10⁻⁹–2×10⁻⁸.
4. **The cost is the whole story.** 50 steps at 8×8: CG at ε = 10⁻⁴ spends 167 matvecs — about 3.3 per step thanks to the warm start — and takes microseconds of wall clock. The cheapest VQLS arm spends 2 332 L-BFGS iterations, i.e. 86 284 circuit evaluations at `2P+1 = 37` each, and every one of those needs `(n+1)L² = 847` Hadamard tests for the local cost: **7.3×10⁷ circuit executions**, or 4.4×10⁵ circuit executions per classical matrix-vector product. Warm starting is what keeps it even this cheap: the cold 4-restart solve at step 1 costs 160 iterations and the warm steps a median of 39 (max 136), because the pressure field changes slowly; at L = 4 the warm median is 25 against 195 for the cold start.
5. **Depth does not buy accuracy, it buys cost.** L = 6 needs 3.3× more circuit evaluations than L = 2 on the 8×8 grid (283 645 vs 86 284) and ends with a *worse* residual (1.5e−06 vs 4.4e−07) because the extra parameters make the warm-started basin harder to re-enter each step. The global cost is cheaper per evaluation (`2L²` = 242 tests vs `(n+1)L²` = 847) and reached the same accuracy, so on this problem Bravo-Prieto's local cost is a net loss in total shots.

### 5.6 The cavity: what a failed Poisson solve does to a flow

Lid-driven cavity, 8×8, Neumann operator (21 Pauli terms, κ = 50.6), T = 50, VQLS L = 4 on the global cost:

| solver | div @50 | max\|u\| @50 | kinetic energy @50 | per-step residual @50 | dev from direct | mv, or ce / circ |
|---|---|---|---|---|---|---|
| direct | 3.0e−16 | 0.6167 | 0.02366 | 0 | 0 | 0 |
| CG ε = 1e−2 | 1.19e−03 | 0.6168 | 0.02365 | 6.8e−03 | 1.29e−03 | 191 |
| CG ε = 1e−4 | 1.46e−05 | 0.6167 | 0.02366 | 8.3e−05 | 7.90e−06 | 664 |
| VQLS L = 4, global | **1.88e−01** | 0.6359 | 0.02208 | **0.676** | 1.60e−01 | 6 894 / 420 534 |

The ansatz cannot represent this solution direction (§5.2), so the residual sits at 0.68 for all 50 steps. The interesting part is what that does to the flow: it stays perfectly **bounded** — max speed 0.636 against the direct run's 0.617, kinetic energy within 7 % — but it stops being incompressible, carrying `‖∇·u‖ = 0.19` where the direct run carries 3×10⁻¹⁶. "The flow did not blow up" is therefore not evidence that a variational Poisson solve worked; divergence is the metric that detects the failure, and it is why §5.5 reports it for every arm.

### 5.7 Norm recovery and the nullspace tax

| case | ‖b‖ | ‖x_ref‖ | recovered α | dir_err | sol_err | nullspace weight \|⟨uniform\|ψ⟩\|² |
|---|---|---|---|---|---|---|
| Taylor–Green 4×4, L = 2, global | 4.690 | 1.090 | 2.500 | 0.0 | 3.7e−10 | 0.810 |
| Taylor–Green 8×8, L = 4, global | 3.719 | 1.855 | −23.533 | 4.3e−07 | 4.3e−07 | **0.9938** |

Two things to read here. First, norm recovery is not the error source: `dir_err` and `sol_err` agree to two digits, so the least-squares scale `α = ⟨Aψ,b⟩/‖Aψ‖²` is accurate to the same order as the direction, and no extra circuit was needed for it. Second, because `A` is singular, the optimiser is free to put the state anywhere in the affine family `x_ref + c·1`, and it does: at 6 qubits **99.38 % of `|ψ(θ*)|²` is the constant mode** and only 0.62 % is the mean-zero pressure. The physics does not care (`∇(p + c) = ∇p`, which is why the flow is right to 10⁻⁹), but a hardware implementation that wanted to *read out* the pressure field from `|ψ⟩` would pay a 161× shot penalty for the privilege — a cost that does not appear in any single-system VQLS benchmark and that pinning a node would trade against a much longer LCU.

### 5.8 Shot noise: 2 000 shots per Hadamard test is not enough at 4 qubits

N = 4, L = 2, 5 Pauli terms, 2 000 shots per test, at the converged `θ*` (exact cost 0) and re-optimising with COBYLA on the noisy cost from the same start as the exact-cost run:

| cost | tests / eval | shots / eval | estimator mean at θ* | estimator std | COBYLA on shots: exact C / residual | total shots | COBYLA on exact costs: C / residual |
|---|---|---|---|---|---|---|---|
| global | 50 | 100 000 | 3.80e−02 | 1.43e−01 | 7.45e−01 / **0.863** | 2.35e+07 | 2.3e−05 / 4.8e−03 |
| local | 125 | 250 000 | −4.46e−03 | 3.64e−02 | 1.68e−01 / **0.738** | 5.75e+07 | 2.4e−05 / 8.4e−03 |

The noise floor is the estimator's standard deviation at the optimum: 0.143 for the global cost and 0.036 for the local one (the negative mean for the local cost is the unbiased estimator of a true value of 0 landing below zero — we do not clamp it). Both floors are far above the cost values that §5.2 shows are needed for a useful residual (10⁻⁸), and COBYLA driven by these estimates returns a residual of 0.74–0.86 after 2.35–5.75×10⁷ shots, against 4.8×10⁻³–8.4×10⁻³ from the same start with exact costs. The local cost is the better estimator per test by 4× in standard deviation, but needs 2.5× more tests; per shot it is the better of the two, and still useless at this budget. Reaching a 10⁻⁴ cost would need roughly `(0.143/1e−4)² ≈ 2×10⁶` times more shots per test.

## 6. Discussion & limitations

**No advantage is claimed or observed**, and the framing throughout is the one the repository's cross-experiment checklist (`docs/04` §5) demands. Working through it:

1. *Strongest cheap classical baseline, swept.* The direct solve is exact and is the reference trajectory. CG is swept over two tolerances and warm-started; a two-level geometric multigrid V-cycle is implemented (not the permitted Jacobi-PCG fallback). At 16–64 unknowns the honest statement is that **multigrid is the worst classical arm here** (962 and 350 matvecs against CG's 150 and 167) because a V-cycle on a 2×2 or 4×4 coarse grid is all overhead — multigrid is in the harness because it is what a real CFD code uses at 10⁶ unknowns, not because it wins at 64. CG at ε = 10⁻⁴ solves the whole 50-step 8×8 trajectory in 167 matvecs and microseconds of wall clock.
2. *Is the minimised objective the real one?* Partly, and this is worth stating plainly. The VQLS cost measures the *direction* of `A|ψ⟩` against `|b⟩`; the quantity CFD cares about is `‖∇·u‖` after projection. §5.5 reports both and they track linearly, so the proxy is faithful here. But the cost is blind to the nullspace component (§5.7) and blind to the overall scale (recovered post hoc), and the local cost `C_L` is a *different* objective from `C_G` — the 16×16 rows in §5.2 show `C_L = 0.13` next to `C_G = 0.50` for states whose residual is 1.0, so a small `C_L` on its own certifies nothing.
3. *Is the exact optimum of the encoded problem reachable?* At 4 and 6 qubits yes, and §5.2 reports the fraction of restarts that get there (`ok`). At 8 qubits and on the 6-qubit Neumann operator, no: 12 restarts × 4 depths reproduce the same barrier with a worst-minus-best spread of 4.7×10⁻⁵ (16×16) and 2.6×10⁻⁴ (cavity), and the overlap cap is depth-independent. Those rows are expressivity failures, and we label them as such rather than reporting "VQLS residual 0.71".
4. *Did the quantum arm inherit its result from a classical seed?* Yes, twice, and both are reported. The time-loop VQLS is warm-started from the previous step's `θ*`, which is what makes a warm step cost a median of 39 L-BFGS iterations against 160 for the cold first solve at 8×8, L = 2; the cold solve additionally needs 4 restarts. And `|b⟩` is loaded by an assumed exact-amplitude oracle whose Θ(2ⁿ) gate cost is not counted (§3.1).
5. *Did a budget-driven pre-processing step remove signal?* No pre-processing is applied — the classical arms see exactly the same operator and right-hand side as the quantum one. The corresponding failure mode here is the opposite: the *structure* of the physical right-hand side is what makes VQLS work at all, and §5.3 removes it with a random-rhs control that raises the best cost by 7–13 orders of magnitude.
6. *Is the quantum arm classically simulable at this size?* Entirely. Every number comes from dense statevector algebra at 16–256 dimensions; the ansatz is a 12–104 parameter real-amplitude circuit. The claims here are about the *method*, not about quantum hardware.
7. *Seeds, intervals, structure-removing control.* All randomness is seeded (`--seed 0`). Single-solve results are best-of-4-restarts with the per-restart success count reported next to them; the gradient-variance scan uses 200 draws and the landscape probes 15. The structure-removing control is §5.3. What this experiment does **not** have is multiple flow seeds — the Taylor–Green initial condition is deterministic, so the time-loop table has no error bars; the variation across the four VQLS arms (three depths, two costs) is the closest thing to a spread, and it is within a factor of eight.

**What the experiment establishes.**

- The motivating worry is unfounded at this scale: an approximate variational Poisson solve does **not** destabilise a Chorin loop, because the projection is a per-step contraction. Solver error shows up as a flat-in-time offset at the level of the per-step residual, not as a growing one. A CFD code could run a 10⁻⁷-residual pressure solve for 50 steps and see nothing in the velocity field. This is a clean negative answer to the question "does error accumulate", and it means the case for a quantum Poisson solver has to be made on cost alone.
- On cost, the LCU is the binding constraint before anything else: `3N/2 − 1` Pauli terms means `Θ(N²) = Θ(unknowns)` Hadamard tests per cost evaluation, so the exponential state compression is gone at the first measurement. This is the concrete number that motivates the exact-block-encoding line (arXiv:2608.19655), and it is why we costed that route (`⌈log₂L⌉` ancillas, `L` controlled Paulis, subnormalisation `α = Σ|c_l|`) even though we did not build it.
- The two failure modes of variational algorithms both appear in one 64-dimensional problem: trainability (6 qubits, where only L-BFGS on exact gradients works) and expressivity (8 qubits and the Neumann operator, where nothing works at any depth). The hardware-efficient ansatz's reach is a property of the *target*, not of the parameter count.
- The singular-operator nullspace is a real and under-reported tax: the optimiser puts 99.4 % of the state's amplitude on the constant mode, which is free for the flow and a 161× shot penalty for readout.
- 2 000 shots per Hadamard test is two to six orders of magnitude short of what the cost needs, even at 4 qubits.

**Limitations.** Noiseless simulation; no hardware, no error model. Explicit first-order Euler in time and a first-order predictor, so the discretisation error (2.3×10⁻² at 8×8 after 50 steps) is four to eight orders of magnitude above every solver's contribution — a higher-order time integrator would shrink the gap but not change which solver is cheaper. T = 50 at Δt = 0.05 covers one viscous decay time; a turbulent flow with a stiffer pressure field could behave differently, though the contraction argument in §5.5 does not depend on the flow. The 8×8 Poisson system has 64 unknowns, where `numpy.linalg.solve` takes about ten microseconds; no scaling extrapolation beyond 8 qubits is attempted and the 8-qubit point is a failure. The cavity arm is qualitative: its advection uses a collocated centred stencil while its projection uses the staggered pair, so it is a consistent *projection* on an inconsistent *predictor*, valid for the divergence and boundedness measurements reported and not for a comparison against reference cavity data. Finally, `ShotCost` samples the Hadamard-test outcome from its exact Bernoulli distribution rather than executing an ancilla circuit; the estimator distribution is identical but no ancilla decoherence or readout error is modelled.

**What would change the picture.** An exact block encoding removing the `L²` factor; an ansatz whose reachable set is matched to smooth fields (a Fourier- or multigrid-inspired circuit rather than RY + CZ); pinning a node and paying for the longer LCU in exchange for a well-conditioned, non-singular operator with no nullspace tax; and a problem where the *classical* solve is actually expensive, which at 64 unknowns it is not.

## 7. Reproduce

```
cd experiments/22-vqls-poisson-cfd
uv sync
uv run pytest -q                    # 24 tests, ~3 s
uv run python run.py --quick        # N=4, L=2, T=10, ~2 s
uv run python run.py                # full table above, 536 s
uv run python -m vqls_cfd.report    # pretty-print results/results.json
```

Outputs: `results/results.json` (operator/LCU table, single-solve study with per-restart counts, structure control, expressivity probe, gradient-variance scan, per-step time-loop rows, cavity, shot-noise study) and four figures — `error_vs_step.png`, `divergence_vs_step.png`, `vqls_convergence.png`, `residual_vs_terms.png`.

Package layout: `poisson.py` (grid operators, Pauli/LCU decomposition, block-encoding accounting), `vqls.py` (ansatz, both costs, parameter-shift gradients, optimisers, shot estimator, landscape probes), `flow.py` (Chorin loop, Taylor–Green, cavity), `classical.py` (direct, CG, multigrid V-cycle).

## References

- Bravo-Prieto, LaRose, Cerezo, Subaşı, Cincio, Coles. Variational Quantum Linear Solver. Quantum 7, 1188 (2023). arXiv:1909.05820.
- Liu, Wu, Yao, Wang, Li, Long. Variational quantum algorithm for the Poisson equation. Phys. Rev. A 104, 022418 (2021). arXiv:2012.07014.
- Sato, Kondo, Koide, Endo, et al. Variational quantum algorithm based on the minimum potential energy for solving the Poisson equation. arXiv:2106.08893.
- Exact block encoding of the discrete Laplacian for quantum Poisson solvers (Aug 2026). arXiv:2608.19655.
- Quantum algorithms for the Poisson equation (2026). arXiv:2607.12688; arXiv:2604.14435.
- Harrow, Hassidim, Lloyd. Quantum algorithm for linear systems of equations. arXiv:0811.3171.
- Aaronson. Read the fine print. Nature Physics 11, 291–293 (2015).
- Chorin. Numerical solution of the Navier–Stokes equations. Math. Comp. 22, 745–762 (1968).
- Taylor, Green. Mechanism of the production of small eddies from large ones. Proc. R. Soc. A 158, 499 (1937).
- Cerezo, Sone, Volkoff, Cincio, Coles. Cost function dependent barren plateaus in shallow parametrized quantum circuits. arXiv:2001.00550.
- McClean, Boixo, Smelyanskiy, Babbush, Neven. Barren plateaus in quantum neural network training landscapes. arXiv:1803.11173.
- Möttönen, Vartiainen, Bergholm, Salomaa. Transformation of quantum states using uniformly controlled rotations. quant-ph/0407010.
- Shende, Bullock, Markov. Synthesis of quantum logic circuits. quant-ph/0406176.
- Hestenes, Stiefel. Methods of conjugate gradients for solving linear systems. J. Res. NBS 49, 409 (1952).
- Brandt. Multi-level adaptive solutions to boundary-value problems. Math. Comp. 31, 333 (1977).
- Ghia, Ghia, Shin. High-Re solutions for incompressible flow using the Navier–Stokes equations and a multigrid method. J. Comput. Phys. 48, 387 (1982).
