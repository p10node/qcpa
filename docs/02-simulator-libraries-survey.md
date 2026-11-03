# Quantum simulation libraries — state of the ecosystem (verified 2026-09-21)

Method: PyPI JSON API (versions, upload dates, wheel tags), GitHub API (stars, last push, archived flag), release notes. Stars rounded. Local verification: every "picked" library was installed with `uv` on Python 3.13 + 3.14, macOS arm64, and smoke-tested (see `qcore/`).

Legend: SV = statevector, DM = density matrix, MPS/TN = tensor network, STAB = stabilizer/Clifford, GPU = CUDA/cuQuantum. "Max qubits" = practical full-SV on 32–64 GB (2^30 complex128 = 16 GB).

## 0. TL;DR — what qcpa uses

| Role                       | Pick                                                             | Why                                                                                                                                                         |
|----------------------------|------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Default fast SV (arm64)    | **qiskit-aer 0.17.2**                                            | fastest in our bench at 22 q (0.83 s vs qsim 0.96, lightning 1.9, qulacs 2.9); MPS/stabilizer/noise; cp314 arm64 wheels. Caveat: "critical bug fixes only"  |
| Autodiff / variational     | **pennylane 0.45 + lightning 0.45**                              | backprop/adjoint/parameter-shift; JAX/Torch; richest plugin ecosystem. On macOS `lightning.qubit` single-threaded → use `lightning.kokkos` for big circuits |
| Google stack               | cirq 1.7 + qsimcirq 0.22.1                                       | fine; note qsim on arm64 = no-SIMD build                                                                                                                    |
| Native Observable expval   | qulacs 0.6.14                                                    | fast expval; caps at py3.13; successor `scaluq`                                                                                                             |
| QEC / Clifford             | **stim 1.16 + pymatching 2.4 + sinter**                          | 10^4–10^5 qubits                                                                                                                                            |
| Tensor network             | **quimb 1.15 + cotengra 0.8**                                    | 40–100+ q shallow; autoray → JAX grads                                                                                                                      |
| Annealing / QUBO classical | dwave-samplers 1.8 / dwave-neal                                  | SA/tabu baselines                                                                                                                                           |
| Chemistry                  | pyscf 2.14 + openfermion 1.8 + openfermionpyscf                  | Hamiltonians; FCI reference                                                                                                                                 |
| Hardware                   | qiskit-ibm-runtime (SamplerV2) via `qcore.providers.ibm_runtime` | swap-in, needs account                                                                                                                                      |
| Cross-framework conversion | qbraid 0.12 (if ever needed)                                     | hub transpiler                                                                                                                                              |

Provider swapping in this repo is done by **our own tiny IR** (`qcore.ir.Circuit`) + adapters, not by a third-party abstraction: fewer moving parts, testable endianness conventions, one `get_backend(name)` call or `QCPA_BACKEND` env var.


### 0.1 What each experiment actually used (verified from `pyproject.toml` and imports, 2026-09-24)

| Backend / library | Experiments | Role |
|---|---|---|
| qcore `aer` (qiskit-aer statevector) | 01–05, 07–10, 14, 16–19, 21, 22, 24–33, 38 (exact reference at 21–24 qubits, Pauli-trajectory noise), 50 (statevector checks of the modular-exponentiation blocks ≤ 23 qubits), 53 (1 000-shot training arm, fresh seed per call), 54 (cut fragments ≤ 13 qubits), 57 (QPE counting circuits verified to 22 qubits) | default expval / sampling backend for QAOA, Grover, kernels, VQC, QAOA-on-QUBO arms |
| qcore `numpy` (reference) | 17 (Born machine likelihoods), 33 (kernel validation), tests everywhere | exact statevector for validation and small circuits |
| qcore `density` / a local density-matrix kernel | 08, 32 (own `dm.py`: persistent state, per-qubit reset, Pauli features), 34 (depolarising + readout sweep, ZNE, readout inversion; a faster subclass `density_fast.py` cross-checked against the stock backend to 10⁻¹²), 38 (same subclass: Trotter-vs-noise budget at 8 qubits) | quantum reservoirs; noisy QAOA |
| pennylane (+ lightning) | 06 (VQE ansätze), 17, 22 (adjoint gradients for VQLS), 24 (VQC gradients) | autodiff / adjoint differentiation |
| qulacs | 06 | fast expval for chemistry Hamiltonians |
| stim + pymatching | 11 (decoding data + MWPM), 16 (Clifford QCA at 10⁴ cells), 37 (decoder benchmark: PyMatching plain + correlated, `ldpc` 2.4 BP / BP+OSD, HiGHS ILP; DEM → H/L/priors as in stimbposd) | Clifford simulation, QEC |
| quimb + cotengra | 12 (tensor-network #SAT), 23 (MPS density model), 36 (single-amplitude contraction cost/time via qcore's `to_quimb` + cotengra directly, `CircuitMPS` bond-dimension sweeps), 38 (`CircuitMPS` χ ≤ 128 on the heavy-hex kicked-Ising circuit), 54 (χ = 2^k MPS referee for the cut chains) | tensor networks |
| mqt.ddsim | 25 (79-qubit oracle validation via `Circuit.to_qasm2()`) | decision-diagram simulation |
| dwave-neal / dimod (via `qcore.qubo.solve_sa`) | 02, 03, 04, 14, 19, 26–31, 51, 52 | simulated-annealing QUBO baseline; 27 samples fairness directly through dimod |
| sparse Pauli dynamics (own vectorised numpy, Begušić–Gray–Chan 2024; uint64 (x, z) masks, truncation δ) + `scipy.sparse.linalg.expm_multiply` exact time evolution | 38 | Heisenberg-picture classical simulation of the utility circuit; exact exp(−iHt) reference to 16 qubits |
| simulated quantum annealing (own numpy PIMC, Santoro 2002 / Heim 2015; graph-coloured vectorised sweeps) | 35, 51 | quantum-inspired sampler with transverse-field dynamics; reduces to SA at P = 1 (tested) |
| simulated bifurcation (own numpy, Goto 2019/2021) | 14, 27, 31, 35, 51 | quantum-inspired sampler with local fields; 14 also has an implicit-coupling variant (sparse matvec, `scipy.sparse.linalg.eigsh` for the matching spectral baseline) at 10⁵ nodes |
| scipy HiGHS (`scipy.optimize.milp`) | 04, 27, 29 (enumeration), 30, 31, 51 (MILP factoring, exact to 27 bits), 52 (layout optimum), 55 (densest-k-subgraph to n = 48) | exact ILP references |
| pyscf + openfermion | 06 | molecular Hamiltonians, FCI |
| python-sat | 05 | DPLL / CDCL reference |
| networkx | 01, 04, 14, 15, 20, 21, 26, 29–33, 52, 55 | graph instances and exact graph algorithms |
| scikit-learn | 07, 08, 11, 13, 14, 17, 18, 20, 23, 24, 53, 56 | classical baselines, metrics |
| Homebrew LLVM 23 `opt` / `clang` (system tools, results cached) | 28 | real compiler pass pipelines |
| CPython `sys.settrace`, stdlib parsers | 27 | real edge coverage of `tomllib`, `configparser`, `html.parser`, `re`, `email`, `urllib.parse` |
| local git clone (public repository, offline) | 33 | 3 053 conventional-commit subjects |
| own numpy: permutation tables of x → a·x mod N and an emulated semiclassical QPE | 50 | exact reference for Shor's circuits (qcore has no arbitrary-unitary or classically controlled gates) |
| qiskit transpiler passes (`SabreLayout` / `SabreSwap`, installed by `qcore[aer]`) | 52 | the strongest practical mapping baseline; every layout is routed by the same pass so SWAP counts are comparable |
| own numpy statevector pipeline for the re-uploading QNN (parameter-shift gradients, FFT spectrum, Jacobian rank) | 53 | exact ⟨Z₀⟩ and gradients at ≤ 6 qubits, faster than a backend round trip |
| own quasi-probability gate / wire cutting (Mitarai–Fujii six-term RZZ decomposition, eight-term wire cut) and a signed-fragment numpy sampler | 54 | the decomposition under test; qcore cannot branch on a signed mid-circuit outcome, so the bulk sampler draws from cached exact fragment distributions that per-fragment Aer runs reproduce |
| own hafnian (subset DP and power-trace), pure-state GBS k-photon law and Torontonian threshold law | 55 | exact photonic output distributions at n ≤ 16 modes; no strawberryfields / thewalrus |
| own ℓ²-norm sample-and-query trees, ModFKV / Tang recommender, ARPACK (`scipy.sparse.linalg.svds`) and randomised SVD | 56 | dequantised algorithm under test and its exact / randomised referees |
| own HyperLogLog (Ertl estimator) and closed-form Grover-power distributions | 57 | streaming cardinality baseline; exact counting distributions beyond the 22-qubit simulation limit |

Gotcha found while building 53 (2026-11-03): `get_backend("aer", seed=s)` seeds the Aer simulator once, so identical circuits return identical counts on every `run` call and the ± parameter-shift circuits get correlated shot noise; draw a fresh seed per call when shots must be independent (53 and 57 do).

Nothing else in the survey below was needed: cirq/qsim, Braket, pyQuil, TKET, CUDA-Q, Qibo and the rest stayed installed-but-unused options behind `get_backend`. The `ibm` provider was written and tested against the runtime API shape; experiment 38 ran one real job on `ibm_fez` (2026-10-04, 8 circuits × 4 000 shots, 11 QPU seconds of the free Open Plan) through qiskit-ibm-runtime's `SamplerV2` directly, because one job should carry all circuits while qcore's adapter submits one job per circuit (`experiments/38/scripts/hardware_run_ibm.py`; `SamplerV2` is deprecated in qiskit-ibm-runtime 0.50 in favour of the client-side `Sampler`).

## 1. Library-by-library

### Qiskit (`qiskit`) + Qiskit Aer (`qiskit-aer`)

- Python + Rust core / Aer C++. Stars 7.8k / 0.7k. Pushed 2026-09-20 / 2026-09-16. Apache-2.0.
- `qiskit` 2.5.2 (2026-08-13). Minor every ~3 months, monthly patches. Python 3.10–3.14 (abi3 wheels incl. `macosx_11_0_arm64`).
- `qiskit-aer` 0.17.2 (2025-09-17; cp314 wheels 2026-02). **Zero new versions in 12 months.** README: "reduced maintenance... critical bug fixes". arm64 wheels cp39–cp314.
- Backends (Aer): SV, DM, unitary, superop, `matrix_product_state`, `stabilizer`, `extended_stabilizer`, `tensor_network` (GPU). GPU wheels Linux only, `qiskit-aer-gpu` stuck at 0.15.1.
- Max ~30–31 q SV; MPS 50–100+ low-entanglement; stabilizer thousands.
- Notable: best transpiler, primitives V2, C API, Clifford+T pass manager, OpenQASM 2/3, `quantum_info`.
- Weak: Aer maintenance; core has no fast sim without Aer.

### Cirq (`cirq`) + qsim (`qsimcirq`)

- Stars 5.1k / 0.7k. Pushed 2026-09-18 / 2026-09-04. Apache-2.0.
- `cirq` 1.7.0 (2026-06-29); ~one minor/yr. Python ≥3.11. `qsimcirq` 0.22.1 (2026-08-31), cp310–cp314 arm64 wheels.
- Backends: `Simulator` (NumPy SV), `DensityMatrixSimulator`, `CliffordSimulator`, contrib quimb MPS, `stimcirq`. qsim: float32 SV AVX/OpenMP, GPU.
- 1.7: CY/CCY gates, sparse PauliSum, QASM 3 import improvements, `to_qasm(version="3.0")`. `cirq-rigetti` removed in 1.6; `cirq-ft` → Qualtran.
- Weak: **qsim on Apple Silicon = `qsim_basic` no-SIMD** ("NEON not planned"); single precision only.

### PennyLane (`pennylane`) + Lightning + Catalyst

- Stars 3.5k / 146 / 234. Pushed 2026-09-20. Apache-2.0.
- `pennylane` 0.45.1 (2026-06-26); quarterly minors. Python 3.11–3.14.
- `pennylane-lightning` 0.45.0 (2026-05-12), cp311–cp314 arm64. `pennylane-lightning-kokkos` 0.45.0 arm64 wheels; `-gpu`/`-tensor` Linux only. `pennylane-catalyst` 0.15.0 (qjit, MLIR→QIR) arm64.
- Backends: `default.qubit` (NumPy/autograd/JAX/Torch/TF backprop), `default.mixed`, `default.clifford` (Stim), `default.tensor` (quimb), `lightning.qubit` (C++ SV, adjoint diff), `lightning.kokkos`, `lightning.gpu`, `lightning.tensor`.
- Notable: richest autodiff, largest plugin ecosystem, `from_qasm3`, `from_qiskit`. 0.45 requires numpy≥2; docs moving to `import pennylane as qp` alias.
- Weak: macOS `lightning.qubit` wheel has no OpenMP; frequent deprecations; tied release trains.

### Qulacs (`qulacs`) and successor scaluq

- 528 stars, pushed 2026-08-05. MIT. 0.6.14 (2026-07-29). Wheels cp39–cp313 arm64 (**no cp314**).
- SV, DM, CPTP noise, parametric circuits w/ backprop, OpenMP; GPU only from source.
- Successor `scaluq` 0.2.0 (2026-08-04, Kokkos CPU/GPU, arm64 wheels, py3.10+, MIT; up to 6.8× over Qulacs). Qulacs effectively maintenance mode.

### NVIDIA cuQuantum (`cuquantum-python-cu12/-cu13`)

- 26.9.0 (2026-09-11); quarterly. Python 3.11–3.14, **Linux only, no macOS**. cuStateVec, cuTensorNet, cuDensityMat, cuPauliProp, cuStabilizer. Library not framework; powers Aer GPU, qsim GPU, lightning.gpu/tensor, Qibo, CUDA-Q. 33–35+ q/GPU.

### Amazon Braket SDK (`amazon-braket-sdk`)

- 1.127.1 (2026-09-16); weekly patches. Python 3.11–3.13 (**no 3.14**). Local: `braket_sv`, `braket_dm`, `braket_ahs`; managed SV1 (34 q), DM1, TN1 (50 q); hardware IonQ, Rigetti, IQM, QuEra. IR = OpenQASM 3. Bridges: PennyLane plugin 1.35.2, `qiskit-braket-provider` 0.25.0, `pytket-braket` 0.48.0.

### pyQuil / QVM (`pyquil`)

- 4.19.0 (2026-09-18); 5.0.0-rc.3 not final. **`>=3.11,<3.13`**. QVM external Lisp server (last push 2025-10). Rigetti-only. Stale bridges.

### Quantinuum TKET (`pytket`)

- 2.18.3 (2026-09-16); 14 releases/yr. Python 3.10–3.14 abi3, arm64. No serious built-in sim; extensions `pytket-qiskit` 0.78, `-qulacs` 0.42, `-cutensornet` 0.12.1, `-quantinuum` 0.59.3, `-braket`, `-cirq`, `-pennylane`. Best-in-class optimizer/rebase; OpenQASM 2; `pytket-qir` 2.0.2 export.

### Stim (`stim`)

- 820 stars, pushed 2026-09-19. 1.16.0 (2026-05-22). cp310–cp314 arm64.
- STAB tableau + Pauli-frame sampler, detector error models. Companions `sinter` 1.16, `pymatching` 2.4.0, `stimcirq` 1.16. 1.16: `stimflow`, `CliffordString`, loop-folding. Tens of thousands of qubits. `to_qasm()` 2/3. Clifford-only.

### QuEST

- 489 stars, v4.2.0 (2025-10-14). SV + DM, OpenMP/MPI/CUDA/HIP. Python `pyQuEST` unmaintained. Selene embeds QuEST.

### ProjectQ — dormant (0.8.0 2022, last commit 2024-04, py ≤3.10).

### Yao.jl — Julia only, v0.9.3 (2026-03). SV/DM/TN/GPU/AD. No Python bridge.

### quimb (`quimb`)

- 668 stars, pushed 2026-09-20 (single maintainer, very active). 1.15.0 (2026-08-10). Python 3.11–3.14 pure Python.
- `qtn.Circuit` exact contraction, `CircuitMPS`, PEPS, DMRG/TEBD; `cotengra` 0.8.2 paths; autoray (JAX/Torch) autodiff. OpenQASM 2 import. 50–100+ q shallow.

### TensorCircuit-NG (`tensorcircuit-ng`)

- 1.9.1 (2026-08-11); monthly. numpy/JAX/TF/Torch; SV, DM, MPS, stabilizer, qudit; jit/AD/vmap. Legacy `tensorcircuit` abandoned. Small community; depends on unmaintained `tensornetwork`.

### Qibo (`qibo`)

- 0.3.5 (2026-09-16); monthly. **py <3.14**. `qibojit` (numba/cupy), Clifford, `qibotn` (stale PyPI), `qiboml`, `qibolab` hardware control.

### NVIDIA CUDA-Q (`cudaq`)

- 0.16.0 (2026-09-12); quarterly. Python 3.11–3.14. Linux GPU; **macOS arm64 CPU-only since 0.14** (install `cuda-quantum-cu13==0.16.0` directly; meta-package pins a post1 with no mac wheel). Targets: `qpp-cpu`, `nvidia`, `tensornet(-mps)`, `density-matrix-cpu`, `stim`, `dynamics`; hardware IonQ, Quantinuum, IQM, OQC, Pasqal, QuEra, Braket. QIR native. CUDA-Q Logical 0.1.1 (FT resource estimation). `cudaq-qec` is NVIDIA-proprietary.

### QuTiP (`qutip`) — 5.3.1 (2026-08-04); open-system dynamics, not gate sim; `qutip-qip` 0.4.2; `qutip-jax` lagging. ~20 q DM.

### MQT DDSIM (`mqt.ddsim`) — 2.6.0 (2026-09-12); decision-diagram SV, hybrid SF, noise; Qiskit 2 provider. 100+ q on structured circuits; blow-up on random. Companion MQT QCEC 3.5 (equivalence checking).

### Intel-QS — `v2.0.0-beta` only, no PyPI. Skip.

### Q# / QDK (`qdk`) — 1.32.3 (2026-09-11); `qsharp` is a shim. Sparse SV (Rust), noise, Resource Estimator, OpenQASM 3, Qiskit interop, QIR export, Azure targets. abi3 arm64.

### Classiq (`classiq`) — proprietary cloud SDK 1.29.1; py <3.14; synthesis/sim server-side.

### Photonic — `strawberryfields` **archived 2026-01-16** (py ≤3.10). `perceval-quandela` 1.3.0 (2026-09-18), py 3.10–3.14, SLOS/MPS/Clifford backends, Quandela QPUs.

### D-Wave Ocean (`dwave-ocean-sdk`) — 9.5.0 (2026-09-15); py 3.11–3.14. `dwave-samplers` 1.8.0 (SA/tabu; arm64), `dimod`, `dwave-system` 1.36. `dwave-neal` deprecated → `dwave-samplers`.

### OpenQAOA — 0.2.6 (2024-07), py <3.11. **Abandoned.**

### Qrisp (`qrisp`) — 0.9.9 (2026-09-17); py <3.14. Typed high-level (QuantumFloat), Jasp (JAX→Catalyst→QIR), CUDA-Q integration (Jun 2026). EPL/GPL dual.

### TorchQuantum — PyPI 0.1.8 (2024-02) stale; git only.

### Guppy / Selene — `guppylang` 1.1.1 (2026-09-14), py ≥3.12; `selene-sim` 0.3.2 arm64. Backends QuEST SV, Stim, error models; Quantinuum-only hardware.

### qBraid SDK (`qbraid`) — 0.12.2 (2026-07-11); py 3.10–3.14. Transpiler graph across qiskit/cirq/pennylane/pyquil/braket/pytket/openqasm2-3/pyqir/stim/cudaq/qibo/ionq; `pyqasm` QASM3 parser; runtime for qBraid/Braket/IBM/IonQ/OQC/Azure.

## 2. Interoperability

OpenQASM 3 (import / export):

| Lib                                                   | Import                                                                          | Export                   |
|-------------------------------------------------------|---------------------------------------------------------------------------------|--------------------------|
| Qiskit                                                | native Rust `qasm3.loads_experimental`; `qasm3.loads` via `qiskit-qasm3-import` | `qasm3.dumps` (full)     |
| Cirq 1.7                                              | experimental subset                                                             | `to_qasm(version="3.0")` |
| PennyLane                                             | `qml.from_qasm3`                                                                | `to_openqasm` 2.0 only   |
| Braket                                                | native IR                                                                       | native IR                |
| QDK                                                   | `qdk.openqasm`                                                                  | via Qiskit interop       |
| Stim                                                  | no                                                                              | `to_qasm()` (2/3)        |
| qBraid                                                | `pyqasm`                                                                        | transpile to QASM3       |
| pytket, Qulacs, Qibo, QuTiP-qip, Qrisp, TensorCircuit | OpenQASM 2 only                                                                 | 2 only                   |
| CUDA-Q                                                | no                                                                              | `openqasm2` only         |

QIR: `pyqir` 0.12.5; Catalyst 0.15; CUDA-Q native; QDK native; `pytket-qir` 2.0.2 export; `qbraid-qir` 0.6.1; Qrisp Jasp; Guppy `hugr-qir`. `qiskit-qir` 0.5.0 (2024) stale → go through qBraid or pytket.

Provider-agnostic layers (breadth ranked): 1. PennyLane devices; 2. Braket SDK; 3. Qiskit providers (`qiskit-ibm-runtime` 0.49, `qiskit-ionq` 1.1.1, `qiskit-aqt-provider` 1.15, `qiskit-braket-provider` 0.25, IQM via `iqm-client` 35); 4. TKET backends; 5. qBraid runtime; CUDA-Q targets; Qrisp; Classiq.

## 3. Recommendation (Apple Silicon, no CUDA) — adopted in qcpa

1. **Qiskit 2.5 + Aer 0.17.2** — fastest arm64 SV in our bench; MPS/stabilizer/noise; transpiler + OpenQASM 3 hub; IBM runtime for hardware.
2. **PennyLane 0.45 + lightning** — autodiff; `lightning.kokkos` on M-series for multithreading; Catalyst qjit arm64.
3. **Stim 1.16 + sinter + pymatching 2.4** — QEC at scale.
4. **quimb 1.15 + cotengra** — TN for 40–100+ q shallow; JAX/Torch grads through contractions.

Plus cirq/qsim and qulacs as cross-checks. Memory: 30 q complex128 = 16 GB → 24 q is the comfortable laptop ceiling for optimisation loops.

## 4. Python 3.12/3.13/3.14 + Apple Silicon wheels

| Package                                               | 3.12 | 3.13 | 3.14       | macOS arm64 wheel          |
|-------------------------------------------------------|------|------|------------|----------------------------|
| qiskit 2.5.2                                          | y    | y    | y          | abi3 arm64                 |
| qiskit-aer 0.17.2                                     | y    | y    | y          | cp39–cp314 arm64           |
| cirq 1.7.0                                            | y    | y    | y          | pure Python                |
| qsimcirq 0.22.1                                       | y    | y    | y          | arm64 (macOS 14+), no SIMD |
| pennylane 0.45.1                                      | y    | y    | y          | pure Python                |
| pennylane-lightning 0.45.0 / kokkos                   | y    | y    | y          | arm64                      |
| pennylane-catalyst 0.15.0                             | y    | y    | y          | arm64                      |
| qulacs 0.6.14                                         | y    | y    | no         | arm64                      |
| scaluq 0.2.0                                          | y    | y    | y          | arm64 (macOS 15)           |
| cuquantum-python 26.9.0                               | y    | y    | y          | none                       |
| amazon-braket-sdk 1.127.1                             | y    | y    | no         | pure Python                |
| pyquil 4.19.0                                         | y    | no   | no         | pure Python                |
| pytket 2.18.3                                         | y    | y    | y          | arm64                      |
| stim 1.16.0                                           | y    | y    | y          | arm64                      |
| pymatching 2.4.0                                      | y    | y    | y          | arm64                      |
| quimb 1.15.0                                          | y    | y    | y          | pure Python                |
| tensorcircuit-ng 1.9.1                                | y    | y    | y*         | pure Python                |
| qibo 0.3.5                                            | y    | y    | no         | pure Python                |
| cudaq 0.16.0                                          | y    | y    | y          | arm64 CPU-only             |
| qutip 5.3.1                                           | y    | y    | y          | arm64                      |
| mqt.ddsim 2.6.0                                       | y    | y    | y (+3.15t) | arm64                      |
| qdk 1.32.3                                            | y    | y    | abi3 works | arm64                      |
| classiq 1.29.1                                        | y    | y    | no         | pure Python                |
| perceval-quandela 1.3.0                               | y    | y    | y          | pure Python                |
| dwave-ocean-sdk 9.5.0                                 | y    | y    | y          | arm64                      |
| pyscf 2.14 / openfermion 1.8.1                        | y    | y    | y          | arm64 (verified here)      |
| qrisp 0.9.9                                           | y    | y    | no         | pure Python                |
| guppylang 1.1.1 / selene-sim 0.3.2                    | y    | y    | y          | arm64                      |
| qbraid 0.12.2                                         | y    | y    | y          | pure Python                |
| projectq / strawberryfields / openqaoa / torchquantum | no   | –    | –          | –                          |

## 5. Deprecated / abandoned / at-risk (2025–2026)

- Archived/dead: Strawberry Fields (2026-01-16), OpenQAOA, ProjectQ, Intel-QS, legacy `tensorcircuit`, `qiskit-qir`, `qiskit-rigetti`, `qiskit-ibm-provider`, `cirq-rigetti`, `cirq-ft`, `dwave-neal` (→ `dwave-samplers`), `qulacs-gpu`, `qiskit-qulacs`, `pyquest`.
- Reduced maintenance: Qiskit Aer; qsimcirq; Qulacs (→ scaluq); TorchQuantum; `qutip-jax`; `qibotn`; `pennylane-rigetti`; `qiskit-iqm`; `qiskit-algorithms` final 0.4.0 (end of support; qiskit-machine-learning vendored what it needs).
- Renames: `qsharp` → `qdk`; microsoft/qsharp → microsoft/qdk; rigetti/qvm → quil-lang/qvm; PennyLane `qml` → `qp` alias.
- Stalled: pyQuil 5 (rc since Feb 2026); IBM Qiskit Code Assistant discontinued 2026-05-29.
- Licensing: `cudaq-qec` proprietary; Classiq proprietary; Qrisp EPL/GPL dual.

Primary sources: pypi.org JSON API; api.github.com; Qiskit Aer README; Cirq 1.7 release notes; Stim releases; CUDA-Q docs (0.14 macOS note); cuQuantum 26.09 release notes; PennyLane 0.45 blog; Catalyst install docs; qsim arm64 note; Selene docs; pyQuil releases; scaluq repo; strawberryfields archive; qBraid transpiler docs; QDK docs; Braket simulator docs; TQI Qrisp/CUDA-Q (2026-06-24).
