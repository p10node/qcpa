# Warm-started QAOA on IBM Heron (`hardware_run_ibm.py`)

**Question.** README §5.4 found, in depolarising simulation with all-to-all RZZ, that WS-QAOA p = 1's P(opt) edge over its own warm-start product state vanishes at p1 ≈ 0.0057–0.0062 (p2 = 10·p1), i.e. after Λ ≈ 0.65–1.13 expected error events. This script measures that edge, and the excess over uniform sampling, on a real device.

**What runs.** One Sampler job (`qcore.hwjob`): 24 circuits × 4 000 shots, every qubit measured in Z. There are 8 instances. Six are 3-regular MaxCut graphs `reg3_n{8,12,16}_{0,1}`, with graph seeds and GW warm start exactly as in `problems.py` (`reg3_n8_*` are README instances). Two are the 3×3 assignment QUBOs `assign3x3_{0,1}` (9 qubits, greedy warm start, README's first two). Each instance has three circuits: `qaoa_p1` (from |+⟩), `wsqaoa_p1` (warm start, ε = 0.1) and `ws_product` (the warm start's RY product state, no two-qubit gate). The p = 1 angles come from COBYLA (≤ 100 evaluations, from the linear ramp) on qcore's noiseless `aer` statevector and are stored in `meta.x`. For n = 8 and the assignment instances they match `results/results.json` exactly. Uniform sampling is computed analytically from the exact spectrum. The three circuits of an instance share one layout group. 3-regular graphs and the 3×3 rook graph are not heavy-hex subgraphs, so routing is on by default (`allow_swaps=True`).

**Dry run, fake:fez** (opt level 3, seed 0). "Overhead" is CZ − 2·RZZ, i.e. the CZs that routing adds; an unrouted RZZ costs 2 CZ. `ws_product` uses 0 CZ and embeds perfectly everywhere.

| instance        | qubits | logical RZZ | CZ qaoa / ws | 2q depth qaoa / ws | overhead CZ qaoa / ws | Λ_hw qaoa / ws (rehearsal) |
|-----------------|--------|-------------|--------------|--------------------|-----------------------|----------------------------|
| reg3_n8_0       | 8      | 12          | 60 / 60      | 37 / 37            | 36 / 36               | 0.29 / 0.30                |
| reg3_n8_1       | 8      | 12          | 71 / 73      | 47 / 47            | 47 / 49               | 0.33 / 0.35                |
| reg3_n12_0      | 12     | 18          | 92 / 92      | 43 / 43            | 56 / 56               | 0.46 / 0.47                |
| reg3_n12_1      | 12     | 18          | 127 / 127    | 53 / 53            | 91 / 91               | 0.63 / 0.64                |
| reg3_n16_0      | 16     | 24          | 147 / 151    | 53 / 54            | 99 / 103              | 0.77 / 0.81                |
| reg3_n16_1      | 16     | 24          | 136 / 136    | 69 / 69            | 88 / 88               | 0.72 / 0.73                |
| assign3x3_0, _1 | 9      | 18          | 90 / 90      | 55 / 55            | 54 / 54               | 0.45 / 0.45                |

The circuits use 35 distinct physical qubits; circuit durations are 1.6–9.3 µs. **Estimated QPU time: 24 × 1.4 s ≈ 34 s.**

**Metrics** (`metrics` in the record):
- `circuits[]`: for the device (counts), the noiseless statevector of the same circuit and uniform sampling, it gives the mean ratio (mean cut / MaxCut; (E_max − E)/(E_max − E_min) for assignment), P(opt), P(feas), shot s.e., best sample, P(opt)/P_U and `retained_excess_over_uniform` = (device − U)/(noiseless − U). `error_budget.lambda_hw` = Σ (4/3)·EPG₂q + 2·EPG₁q of the ISA circuit. This is the README's Λ expressed in depolarising probabilities; it is a lower bound because it leaves out idle errors and readout.
- `instances[]`: `ws_minus_product_p_opt` (and `_p_feas` for assignment) gives the device and noiseless difference, its s.e., z and ratio, and `retained_fraction` = device edge / noiseless edge (1 = fully survives, ≤ 0 = gone). `ws_minus_standard_*` is the same comparison against standard QAOA.
- `groups[]`: means per group. `instances_device_edge_gt_2se` counts instances whose WS edge over the product state is still resolved on the device.
- `readme_reference` (README §5 numbers to compare against) and `noiseless_vs_readme_results_json` (consistency check). There is no repair step, because experiment 34 has none (README §6, item 3), so P(feas) is raw.

**Fake:fez rehearsal** (seeded per circuit and reproducible; Aer MPS with the calibration noise model; 34 min wall on a loaded laptop, 16 200 CPU-s). The WS-QAOA P(opt) edge over its product state survives on 6/6 MaxCut instances. On the device it is +0.17 to +0.24 (z = 16–23), against +0.36 to +0.55 noiseless, so 37–61 % is retained, and less as n grows: group means are 0.209 / 0.362 at n = 8, 0.204 / 0.428 at n = 12 and 0.197 / 0.508 at n = 16, with Λ_hw(ws) = 0.30–0.81. For assignment, the P(feas) edge is +0.18 / +0.17 against +0.39 / +0.38 noiseless (44–47 %). Device ratios are 0.90–0.92 for WS, 0.83–0.85 for the product state and 0.73–0.80 for QAOA (noiseless 0.97, 0.84–0.86 and 0.75–0.83). The product state keeps 88–94 % of its P(opt) excess over uniform, which it loses mostly to readout. On the 12 README circuits the noiseless values equal `results/results.json` to 3·10⁻¹⁵. Every MaxCut circuit samples an optimum within 4 000 shots; uniform sampling does so with probability 0.12–0.22 at n = 16. GW alone is optimal on 6/6. On assignment, WS P(opt) ≈ 0, because greedy is sub-optimal on both instances, as in README §5.

**Read with care.** The rehearsal is a calibration-derived Aer model with no idle, crosstalk or drift errors, so hardware will be worse. Λ_hw uses the calibration at analysis time. With 2 instances per size these are instance means, not CIs.

**Commands** (in `experiments/34-noisy-warm-start-qaoa`; records go to `--out`, default `results/hardware/`):
```
uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --backend fake:fez            # dry run
uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --backend fake:fez --submit   # local noisy rehearsal
QISKIT_IBM_TOKEN=… uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait
QISKIT_IBM_TOKEN=… uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --backend ibm_fez --job JOB_ID --params results/hardware/exp34-wsqaoa_pending_JOB_ID.json
```
`--params` reuses the submitted warm starts and angles instead of re-running GW and COBYLA, so the analysed circuits are guaranteed to be the submitted ones.
