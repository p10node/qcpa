# Quantum Computing: Practical Applications Survey (Sept 2026)

Scope: web research, Sept 2026. Maturity scale:

- **Proven** — peer-reviewed / verified beyond classical
- **Contested** — advantage claimed, credible classical rebuttals exist
- **Promising** — hardware demos, no advantage yet
- **Hype** — theory-only or dequantized

Sim-feasible = qubits runnable on classical simulators today (statevector ~30 exact on laptop; tensor-network 50–200+ at low depth; Clifford/Stim 1000s).

---

## 1. Core algorithm families: near-term applicability

| Family                                    | Maturity                                | Sim-feasible                | Hardware status 2026                                                                                                                                                                                                                          | Key refs                                                                                                                                      |
|-------------------------------------------|-----------------------------------------|-----------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|
| VQE / variational                         | Promising → fading                      | 20–40 q                     | Displaced by SQD/SKQD for chemistry; barren plateaus (BP) fundamental                                                                                                                                                                         | Larocca et al. Nat Rev Phys 2025 (2405.00781); Cerezo et al. 2312.09121; VQA review 2604.07909; UCC not BP-free 2312.08105                    |
| SQD / QSCI (sample-based diagonalization) | Promising (utility-scale)               | 50–80 q on HW               | 77-q [2Fe-2S], 303-atom protein, 12,635-atom complex, molten-salt fusion                                                                                                                                                                      | 2405.05068 (Sci Adv); QSCI 2302.11320; SqDRIFT (APS 2026); 2603.09346; 2605.27640                                                             |
| QAOA                                      | Promising / Contested                   | 20–40 q exact; 100+ q TN    | 100+ q on IBM Heron; scaling-advantage evidence on LABS only in simulation; Fraunhofer IAF Aug 2026: scaling extrapolation is the only valid test                                                                                             | LABS 2308.02342; coalition 2405.11917; linear-ramp 2405.09169; fixed-params 2512.21181; scaling adv. 2505.22514; warm-start MaxCut 2603.10191 |
| BF-DCQO / counterdiabatic (Kipu)          | Contested                               | 30 q                        | 156-q Heron HUBO "runtime advantage" (2505.08663) retreated: Kipu's Mar 2026 benchmark (2603.13607) concedes classical solvers reach/surpass                                                                                                  |                                                                                                                                               |
| DQI (Decoded Quantum Interferometry)      | Promising (theory)                      | n/a                         | Nature Oct 2025 (2408.08292); OPI = first candidate for *verifiable* exponential advantage w/ Õ(N) gates (2510.10967); weighted 2605.10666; quadratic 2510.08061; kernelized 2511.20016                                                       |                                                                                                                                               |
| Quantum kernels / QSVM                    | Hype on classical data                  | 10–25 q                     | 970-experiment benchmark: no consistent win vs RBF/XGBoost (2604.18837); review 2604.07896; "under scrutiny" 2409.04406                                                                                                                       |                                                                                                                                               |
| QNN / generative                          | Promising on quantum data only          | 10–30 q                     | Google "generative quantum advantage" 2509.09033; sample-based training 2511.11802; Pasqal/BASF PDE QNN 2404.08737                                                                                                                            |                                                                                                                                               |
| Quantum reservoir computing               | Promising                               | 20–50 q analog              | QuEra 108-atom analog reservoir 2407.02553; correlated-spin QRC 2508.12383                                                                                                                                                                    |                                                                                                                                               |
| Quantum walks                             | Promising (physics), Hype (algos)       | 20 q                        | Photonic leaking walks 2601.13269; silicon-photonic graph-isomorphism (Sci Adv)                                                                                                                                                               |                                                                                                                                               |
| HHL / QLSA                                | Hype near-term                          | <10 q                       | Needs FTQC; dequantized for low-rank (Tang 1807.04271); tutorial 2509.16640                                                                                                                                                                   |                                                                                                                                               |
| Grover                                    | Hype for DB search                      | 20–30 q                     | Quadratic only; Stoudenmire–Waintal 2303.11317; hybrid SAT 2604.14057; Grover-QAOA 3-SAT 2402.02585                                                                                                                                           |                                                                                                                                               |
| Shor / factoring                          | Proven algorithm, no HW                 | 4–8 q toy                   | RSA-2048: <1M noisy qubits, <1 week (Gidney 2505.15917); neutral-atom ~10k atoms (2603.28627); Regev 2510.08432                                                                                                                               |                                                                                                                                               |
| ECDLP (P-256)                             | see Shor                                | —                           | Google: <1,200 logical q, <90M Toffoli (2603.28846); 2508.14011; 2604.02311                                                                                                                                                                   |                                                                                                                                               |
| QPE                                       | Early-FT                                | 10–20 q                     | Needed for chemistry advantage; resource estimates 2408.02587                                                                                                                                                                                 |                                                                                                                                               |
| QAE / quantum Monte Carlo                 | Promising, FT-scale                     | 10–20 q                     | Quadratic; basket 2509.09432; Bayesian IQAE 2507.23074; Fourier QML pricing 2510.19494; QC-QMC 2106.16235                                                                                                                                     |                                                                                                                                               |
| Quantum annealing / QUBO                  | Proven *utility*, Contested *advantage* | 100s–1000s vars hybrid      | D-Wave Advantage2 4,400 q; Science Mar 2025 (2403.00910) rebutted by Flatiron TN (2503.05693) & t-VMC (2503.08247)                                                                                                                            |                                                                                                                                               |
| Certified randomness (RCS)                | Proven                                  | 56 q infeasible classically | Nature Mar 2025 (2503.20498): 71,313 certified bits on H2-1                                                                                                                                                                                   |                                                                                                                                               |
| OTOC / Quantum Echoes                     | Proven verifiable advantage (13,000×)   | ~40 q exact                 | Nature 646:825 (Oct 2025); NMR app 2510.19550; BP-TN cannot simulate 2604.15427                                                                                                                                                               |                                                                                                                                               |
| QEC (surface, color, qLDPC)               | Proven below-threshold                  | Stim: 1000s q               | Willow Λ=2.14, d=7 (2408.13687); QuEra magic-state distillation (Nature Jul 2025); Quantinuum 48 logical (Mar 2026); IBM 70 logical (Jul 2026); gross code 2308.07915; 2506.03094; 2508.10714; 2602.20546; LLM-discovered BB codes 2606.02418 |                                                                                                                                               |
| Tensor networks (classical)               | Proven classical tool                   | 100s–1000s q                | Primary red-team for advantage claims (2603.18825); dequantized GSE 2512.13548                                                                                                                                                                |                                                                                                                                               |

---

## 2. Industry applications

### 2.1 Finance

- **HSBC + IBM bond RFQ** (2509.17715): quantum-transformed features on Heron → up to 34% better fill-prob prediction; noise acted as regularizer, noiseless sim showed *no* gain. Aaronson: "qombie". **Contested / hype-leaning.**
- **Vanguard + IBM portfolio construction** (2508.13557): CVaR-VQA + local search, 109 qubits, 0.49% relative error. **Promising.**
- **JPMorgan certified randomness** (Nature, 2503.20498): first commercial-grade quantum application. **Proven.**
- **Option pricing / risk via QAE**: quadratic speedup only after FTQC. **Hype near-term.** Benchmarks: 2509.17876; QAOA-XY direct indexing 2602.14827.
- 15+ banks active (JPM, Goldman, Fidelity, BBVA…).

### 2.2 Chemistry / materials

- **Quantinuum Helios Fermi-Hubbard pairing** (2511.02125): 90 q, 6×6 lattice; claimed beyond classical. **Promising→Contested.**
- **IBM + Algorithmiq** (2607.25998, Jul 2026): 56-q circuit on 156-q Heron; 8 months unbeaten on Quantum Advantage Tracker. **Contested (preprint).**
- **IBM + Qedma 2D Floquet Ising** (2607.24937): 74 q, QESEM mitigation. **Contested.**
- Google 72-q Fermi-Hubbard 2510.26845; 2509.14196; 2605.04025; IQM 2604.01983.
- **Fusion molten salts** (ORNL/Cleveland Clinic/IBM, 2606.30402). **Promising.**

### 2.3 Pharma / drug discovery

- **Cleveland Clinic + IBM Trp-cage** (303 atoms, Mar 2026); **12,635-atom protein–ligand** (May 2026); 2026 Gordon Bell finalist. **Promising (no advantage claimed).**
- Infleqtion 12 logical qubits biomarker discovery (Q4Bio). Boehringer–Google; Moderna–IBM; Pasqal.
- QML potency prediction across 10 targets: classical ≥ quantum (PMC13488102). **Hype.**

### 2.4 Logistics / manufacturing / telecom (annealing in production)

- **Ford Otosan** (D-Wave hybrid): 1,000-vehicle sequencing 30 min → <5 min. **Proven utility.**
- **Pattison Food Group**: 80% reduction in driver-schedule effort. **NTT Docomo**, **AT&T** (629 routing areas). D-Wave usage +314% YoY.
- Caveat: hybrid solvers dominate; pure QPU contribution rarely isolated → **utility yes, advantage no**.
- Quantum-inspired hardware often wins: Fujitsu Digital Annealer, Toshiba SQBM+ (simulated bifurcation), VeloxQ 2501.19221.
- Multi-drone QAOA 2606.14252; supply chain 2602.05364.

### 2.5 Energy / grid

- Power-grid quantum simulation-based optimization 2505.16444 (theory). Coalition formation QAOA 2405.11917. Energy risk QAE 2305.09501. **Promising/Hype.**

### 2.6 ML

- Kernels: no advantage on classical data (2604.18837). Generative: advantage only for quantum-native data (2509.09033). Credit default projected-kernel 2510.01129. Reservoir: 2407.02553. **Promising only where data is quantum.**

### 2.7 Cryptography

- **PQC (Proven, deployed):** FIPS 203/204/205 final (Aug 2024); HQC selected Mar 2025; FN-DSA draft 2026–27. Cloudflare: ~2/3 of human HTTPS PQ by Apr 2026.
- **Q-Day estimates tightening:** RSA-2048 <1M physical q (2505.15917); P-256 <500k physical q (2603.28846); 10k-atom Shor (2603.28627).
- **QKD (Proven physics, contested policy):** EuroQCI operational 2026; NSA + UK NCSC will not certify QKD → PQC first.
- **QRNG:** Quantinuum Quantum Origin, IDQ chips; certified randomness 2503.20498; black-box certifiable 2603.00401.

### 2.8–2.12 Telecom / Aerospace / Weather / Database / Compiler tools

- Telecom: AT&T/NTT Docomo (D-Wave), SKT PIC-QKD. **Utility.**
- Aerospace: Airbus Quantum Challenge 3.0 (2026); laminate stacking QUBO 2411.10303. **Promising.**
- Weather: Pasqal + BASF barotropic vorticity QNN (2404.08737). **Hype near-term.**
- Database: Grover impractical (data loading ≫ speedup; 2303.11317). **Hype.**
- Compiler tools: IBM AI transpiler −42% 2Q gates; NVIDIA CUDA-Q Logical (2609.13388); Classiq+CUDA-Q 27× synthesis speedup. **Proven utility.**

---

## 3. Programming-specific applications

### 3.1 Quantum-inspired algorithms on classical HW (Proven utility)

- **Tensor networks:** Multiverse CompactifAI (2401.14109) compresses LLMs up to 95%. TN as red-team (2603.18825). Industrial TN 2404.11277.
- **Simulated bifurcation / digital annealing:** Toshiba SQBM+, Fujitsu DA; adaptive SB 2607.02540; SB-QA 2604.01050; VeloxQ 2501.19221.
- **Dequantization:** Tang-style for low-rank linear algebra/recommendation (1807.04271); TN dequantized GSE (2512.13548). *If your problem is low-rank, skip the QPU.*
- **Belief-propagation TNs** (Flatiron, 2503.05693) standard for 2D/3D dynamics.

### 3.2 Compilers / transpilers / circuit optimization

- Qiskit 2.x C-API, C++ transpiler; Cirq; PennyLane (Lightning, Catalyst JIT); CUDA-Q (~75% of public QPUs); pytket; Q# resource estimator; Classiq Qmod; OpenQASM 3.0; Bloqade; Stim; QURI SDK.
- OpenQASM3 → CUDA-Q 2604.11599. MQT Compiler Collection 2604.08674.
- **ZX-calculus:** review 2509.20663; 2507.14434; ZX-flow 2603.09580; 2608.22810; PyZX pass in Qiskit.
- **AI-assisted:** IBM RL passes; AlphaEvolve circuits (2510.19550); LLM-guided QEC discovery 2606.02418; AlphaQubit 2310.05900.
- **Resource estimation:** Qualtran, Azure RE, CUDA-Q Logical; 2408.02587.

### 3.3 SAT / graph problems

- Hybrid DPLL/Schöning + Grover (2604.14057); Grover-QAOA 3-SAT 2402.02585; 2308.03344. No practical advantage vs WalkSAT/CDCL. **Hype for production, useful for research.**
- MaxCut QAOA warm-start 2603.10191; graph isomorphism via photonic walks.

### 3.4 Random number generation

- Certified randomness (2503.20498) = first commercial app; QRNG chips ubiquitous. **Proven.**

### 3.5 Testing / verification

- **MQT QCEC 3.5.0** (Feb 2026): equivalence checking via DDs + ZX. VyZX (Coq). Quantum Advantage Tracker. IBM "Quantum Advantage Test" (2607.25998). AutoVerifier 2604.02617. Stim for QEC. **Proven tooling.**

### 3.6 Simulator feasibility

| Method                          | Qubits     | Notes                               |
|---------------------------------|------------|-------------------------------------|
| Statevector, laptop             | 25–30      | 2^30 complex64 = 8 GB               |
| Statevector, 1 GPU (80 GB)      | 33–34      | cuStateVec                          |
| DGX 8×A100                      | 36         | cuQuantum appliance                 |
| Multi-node H100                 | 50+        | Frontier/Fugaku-class               |
| Tensor network (low depth / 1D) | 100–1000+  | fails at high entanglement          |
| Clifford (Stim)                 | 10^3–10^5  | QEC only                            |
| SQD classical step              | 50–80 HW q | diagonalize sampled subspace on HPC |

---

## 4. Maturity summary

- **Proven advantage:** Quantum Echoes OTOC (13,000×); certified randomness; below-threshold QEC; PQC deployment; quantum-inspired TN/SB on classical HW; annealing *utility* in production.
- **Contested advantage:** IBM Jul 2026 trio; Helios Fermi-Hubbard; D-Wave Science 2025; Kipu BF-DCQO; HSBC bond ML.
- **Promising, no advantage yet:** SQD chemistry/protein; QAOA at 100+ q; DQI; generative QML on quantum data; QRC; Vanguard VQA.
- **Hype near-term:** HHL, Grover DB search, quantum kernels on tabular data, QAE option pricing, quantum weather, Shor (until ~2030+).

---

## 5. 2025–2026 milestones

### Hardware

- **Google:** Willow 105 q; below-threshold Nature Feb 2025; Quantum Echoes Nature Oct 2025 (2h vs 3.2 yr/point on Frontier); Willow early-access (May–Jul 2026); reported neutral-atom lane Mar 2026.
- **IBM:** Nighthawk 120 q + Loon qLDPC chip (Nov 2025); Heron r3 (156 q); Quantum Advantage Tracker; **Jul 30 2026 triple advantage claim** incl. **70 logical qubits, 2,415 logical 2Q ops, 468 logical T gates**; Kookaburra 2026 (not confirmed shipped); Starling 2029 (200 logical q).
- **Quantinuum:** Helios Nov 2025 (98 barium-ion q); 48 logical (concatenated 2:1) Mar 2026, ~1e-4 logical gate error; **Nasdaq IPO QNT Jun 4 2026**; QUOPS benchmark 2609.12146; FT by 2029–30.
- **IonQ:** Oxford Ionics acquired ($1.075B); 99.99% 2Q fidelity; Tempo 64 AQ; 256 physical q target 2026; roadmap 10k q 2027 / 2M q 2030.
- **QuEra:** Gemini 260 q at AIST + UK NQCC; logical magic-state distillation (Nature Jul 2025); **Libra 256+ logical q on Braket 2028**.
- **PsiQuantum:** $1B raise (~$7B val); Brisbane lab May 2026; utility-scale target 2027–28.
- **Microsoft:** Majorana 1 still contested; Atom Computing "Magne" 50 logical q.
- **D-Wave:** Advantage2 GA May 2025 (4,400 q); gate-model roadmap Jan 2026.
- **Others:** Rigetti Cepheus-1 108 q; Infleqtion 100 q + 12 logical; Fujitsu/RIKEN 256 q → 1,000 q 2026; Pasqal 10k atoms; Alice & Bob Elevator codes.

### Software

- Qiskit 2.x C-API/C++ transpiler; AI transpiler (−42% 2Q); CUDA-Q Logical (Sept 2026); Classiq×CUDA-Q 27×; PennyLane 1,000-GPU; MQT QCEC 3.5; Quantum Advantage Tracker.

### Advantage claims (chronological)

1. Mar 2025 — D-Wave spin-glass (Science) → rebutted (TN, t-VMC).
2. Mar 2025 — Certified randomness (Nature) → holds.
3. May 2025 — Kipu BF-DCQO → retracted in substance Mar 2026.
4. Sept 2025 — HSBC bond fill → disputed.
5. Oct 2025 — Google Quantum Echoes 13,000× → holds.
6. Oct 2025 — DQI (Nature) → theory.
7. Nov 2025 — Quantinuum Helios pairing → unverified.
8. Jul 2026 — IBM ×3 → preprints; model-system-only.
9. Aug 2026 — Fraunhofer IAF: advantage must be shown by scaling.

---

## 6. Practical guidance for programmers (2026)

- Chemistry/materials → SQD/SKQD pipelines (Qiskit addons), 50–80 HW q.
- Optimization → hybrid annealing (D-Wave Leap) or quantum-inspired (SBM/DA/VeloxQ) for production; QAOA only for research on scaling.
- ML → skip quantum kernels on tabular data; explore QRC/generative only with quantum-native data.
- Crypto → migrate to ML-KEM/ML-DSA now; QRNG/certified randomness for seeds.
- Tooling → Qiskit 2.x, CUDA-Q for GPU sim, MQT QCEC for verification, Stim for QEC, TN libs (quimb) for red-teaming.
- Simulation ceiling → 30 q laptop, 36 q DGX, 40–50 q cluster; beyond that, TN or real HW.


## 7. What this repository tested (2026-09-24, updated 2026-11-03)

Every row is a laptop-scale experiment with an honest classical baseline; the verdict column is the README abstract's one-liner. Full table in the root README; synthesis in `docs/04`.

| Survey family / industry | Experiments | Verdict at laptop scale |
|---|---|---|
| QAOA / warm-started QAOA on encoded problems | 01, 02, 03, 04, 19, 26, 27, 29, 30, 31 | never beats the classical method; samples a feasible solution only when warm-started, and then returns the warm start |
| Quantum annealing / QUBO (via SA and simulated bifurcation) | 02, 03, 04, 14, 26, 27, 29, 30, 31 | encodings are auditable and often exact (04, 29, 30); proxies fail near the optimum (03, 29, 31); samplers lose to local search on the same objective |
| VQE / variational chemistry | 06 | UCCSD exact on H₂/LiH; HEA fails on LiH; 925 k evaluations for what `eigvalsh` gives directly |
| Quantum kernels / QSVM | 07, 18, 20 | classical AUC 1.00 on raw features; projected kernels are a diagnostic, not a detector |
| Quantum reservoir computing | 08, 32 | ties with equal-size random features (08); Markov-2 table beats an 8-qubit reservoir at level generation (32) |
| Generative QML (Born machines) | 17 | wins on its own MMD² metric, single-seed NLL win vanished with 3 seeds |
| Quantum federated learning / privacy | 24 | "inherent privacy" = light-cone under-determination + non-convexity; exact inversion at full Jacobian rank |
| QNLP (DisCoCat) | 33 | best parser-free reader = a 3-d linear embedding with the same parameter budget; only the cups reader uses word order |
| Grover / oracles | 05, 10, 25 | 1.5–3.3× more clause evaluations than DPLL (05); exact resource counts for hash pre-images (10); decision diagrams validate 79-qubit oracles (25) |
| Amplitude estimation | 09 | quadratic query scaling confirmed; Monte Carlo 2–5× more accurate at equal budget |
| Quantum walks | 15, 20 | tie-breaking of PageRank ties (15); graph-kernel AUC 0.97 vs 1.00 classical (20) |
| Quantum linear algebra (VQLS / HHL-type) | 22 | Θ(N) Pauli terms per cost evaluation; works only because the RHS is smooth |
| Quantum TDA | 21 | QPE floor set by the spectral gap; a Chebyshev filter is better at 6× fewer operations |
| QEC as data | 11 | MWPM 9–65× better than generic ML at d = 5; ML never sees the threshold |
| Quantum-inspired classical (TN, MPO, MPS, SB) | 12, 13, 14, 23 | the only arms that scale past 30 "qubits"; exact #SAT on low-treewidth models, MPO beats SVD at tight budgets, SB = brute force at k = 2 |
| Clifford / procedural content | 16 | a different generator (quantised masks), not a better noise |
| Compilers, CI/CD, fuzzing, transactions, Wi-Fi (SE/systems targets from §3) | 04, 26, 27, 28, 29, 30 | in every case a classical heuristic within 1–3 % of the exact solver in µs–ms; the encodings are fine, the samplers are unnecessary |
| QEC decoders against each other (added 2026-09-25) | 37 | correlated MWPM ties BP+OSD on the surface code at 10³× lower cost; BP+OSD is the only usable decoder on bivariate-bicycle codes; an exact ILP helps only at low p |
| Random-circuit sampling / XEB, the "proven" quantum-native advantage (added 2026-09-25) | 36 | at n ≤ 24 the statevector beats tensor networks in wall-clock, shallow circuits are spoofed outright, and deep-grid XEB survives cheap spoofers only below p1 ≈ 10⁻³ |
| Quantum annealing dynamics, classically emulated (SQA; added 2026-09-25) | 35 | transverse-field annealing does not beat thermal annealing on penalty landscapes; local search on the objective still wins |
| Noise and error mitigation for the variational arms (added 2026-09-25) | 34 | warm-started QAOA's simulated edge over its own warm start survives only ≈ 1 depolarising event per circuit; ZNE and readout inversion improve estimates, not samples |
| Hamiltonian simulation / dynamics, the family with the live "utility" claim (added 2026-10-04) | 38 | at 21 qubits the exact statevector is the referee (2 s); a simulated device with p2 = 10⁻² beats an MPS at χ = 64 but loses 4× to sparse Pauli dynamics at 30 ms; first-order Trotter is second order in Z-basis observables; the optimal step count of a noisy device is ≈ 1 expected error event; one real `ibm_fez` job (11 QPU s) lands between the two simulated noise levels and is level with SPD on ⟨Z_b⟩ but with MPS χ = 64 on the magnetisation |
| Shor's algorithm / order finding, end to end (added 2026-11-03) | 50 | textbook success probabilities and gate counts hold exactly at 16–23 qubits, but random outcomes plus gcd luck factor N = 21 / 33 as often as Shor; the counted 52n³ Toffolis are 170× Gidney–Ekerå at 2 048 bits and error correction dominates the gap |
| Annealing cryptanalysis: factoring as a QUBO (added 2026-11-03) | 51 | the encoding is exact but its energy carries no partial credit; SA per read equals a uniform guess of the free bits at 10^2.8× the evaluations and scales as 2^1.12n against trial division's 2^0.51n; the "22-bit RSA" integer falls to Fermat in one step |
| Quantum compilers: qubit mapping / routing as a QUBO (added 2026-11-03) | 52 | SABRE in 2 ms beats every QUBO layout by ≈ 5 SWAPs; the distance-weighted proxy tracks real SWAP counts weakly near the optimum and its certified optimum routes worse than SABRE 10/10 |
| QML: data re-uploading models as Fourier series (added 2026-11-03) | 53 | the QNN never beats a ridge model on its own frequencies; 27–37× worse where its spectrum is unreachable; its one win (labels from a QNN teacher) ties a classical model given the QNN's power spectrum |
| Circuit knitting / gate cutting (added 2026-11-03) | 54 | the estimator is exact and its variance sits at the γ^{2k} bound, so 10⁶ shots buy 2 CZ cuts (5 at θ = π/8); every cut circuit here is cheaper to run whole or as an MPS |
| Photonic / Gaussian boson sampling for graph problems (added 2026-11-03) | 55 | GBS samples are denser than uniform ones (0.69 vs 0.47 of optimal) but first-moment-matched classical samplers explain 60–79 % of that and greedy + local search are never behind; 97 % of shots are unusable |
| Dequantised algorithms: Tang's recommendation system (added 2026-11-03) | 56 | randomised SVD matches the exact SVD and beats Tang's sampled top-10 by 0.04–0.44 in precision; the sampling trees make a single user's list faster only beyond 10⁴–10⁵ users and 570–2 300× costlier per served user; the sample-to-list step that loses most is also the quantum algorithm's output model |
| Quantum counting for database cardinality / selectivity (added 2026-11-03) | 57 | the 1/Q vs 1/√Q query slopes hold and MLAE needs 1.6–12.5× fewer queries than sampling at 10 % error, but only for black-box predicates below Q = N; counted in gates (10⁴–10⁶ CX per estimate), data loading and memory the scan, an index and HyperLogLog win |

Seven jobs on IBM Heron devices (2026-10-04/05, 128 QPU seconds of the free plan; `docs/05` §4) put real-device rows next to 16, 34, 36, 37 and 38: every one lands where the calibrated error rate says it should (2–4 × 10⁻³ of signal per CZ), none changes a verdict.

Consistent with §4: proven advantages are quantum-native (OTOC echoes, certified randomness, QEC) or quantum-inspired classical; none of the application-side gate-model arms here is competitive at the sizes where the classical optimum can be checked.

## Sources (primary)

arXiv: 2408.13687, 2510.19550, 2604.15427, 2503.20498, 2505.15917, 2603.28846, 2603.28627, 2607.25998, 2607.24937, 2506.20658, 2405.05068, 2606.30402, 2509.17715, 2508.13557, 2511.02125, 2409.06789, 2609.12146, 2403.00910, 2503.05693, 2503.08247, 2505.08663, 2603.13607, 2408.08292, 2510.10967, 2509.09033, 2604.18837, 2604.07896, 2405.00781, 2312.09121, 2604.07909, 2308.02342, 2505.22514, 2401.14109, 2501.19221, 2603.18825, 2609.13388, 2604.08674, 2509.20663, 2604.14057, 2303.11317, 2407.02553, 2404.08737, 2411.10303, 2505.16444, 2509.09432

News: Google Quantum Echoes blog; IBM newsroom (Algorithmiq, UChicago, Cleveland Clinic, fusion); IBM QA Tracker; Quantinuum Helios; Qedma; JPMorgan; D-Wave; Ford Otosan (TQI); QuEra/AWS; IEEE Spectrum Majorana; Kipu; NVIDIA CUDA-Q GTC 2026; Classiq; MQT QCEC; Cloudflare PQ; EuroQCI; Pasqal/BASF; Airbus; Fraunhofer benchmarks; scottaaronson.blog/?p=9170.

Caveats: several 2026 items appear only in secondary sources; IBM Jul 2026 papers are non-peer-reviewed preprints; Kookaburra delivery not confirmed as of Sept 21 2026.
