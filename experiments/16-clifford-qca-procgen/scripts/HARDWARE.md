# Experiment 16 on IBM hardware: a 129-cell Clifford QCA vs Stim

**What runs** (`hardware_run_ibm.py`, harness `qcore.hwjob`; full rationale in its docstring). A branch-and-bound DFS finds the longest simple path of the coupling map: **129 qubits** on `fake:fez` (also fake marrakesh/kingston; 112 on torino; budget-limited, not proven maximal). Cell i = path qubit i. The circuits are written on those physical qubits (156-wide, one 129- or 64-bit register), so the embedding is perfect (`routing_method="none"`; the transpiler kept the path itself). Rule = experiment 16's `rand_clifford`, rule-seed 7, U(a,b) = (SX⊗S†)·CZ·(SX⊗S†), with Margolus pairs on an open line: one native CZ per pair, (L-1)·T CZ. Seed: X on cells ¼, ½, ½+1 (relative position) and H on ⅛, ⅜, ⅝, ⅞. The H pixels give P = ½ cells and locked pairs. An X-only seed gives only deterministic cells (`--h-pixels 0`). Stim gives exact ⟨Z_i⟩ ∈ {-1,0,1}, NN ⟨Z_iZ_i+1⟩ and every locked pair (distance ≤ 4). Echo control = T steps, barrier, the exact inverse, then H on the H pixels. Its ideal output is the X-pixel pattern in every cell.

**Dry run** (`fake:fez`, opt 3, 4 000 shots). Every circuit is a perfect embedding (0 SWAPs) and spans 156 qubits, of which L are active. **12 circuits ≈ 17 QPU s** (hwjob's 1.4 s / circuit rule). Circuit length is ≤ 5 µs, so readout and rep delay dominate.

| label | CZ | 2q depth | active qubits | det. cells | locked pairs |
|---|---|---|---|---|---|
| fwd_L129_T1 / T2 / T4 / T8 | 128 / 256 / 512 / 1024 | 2 / 4 / 8 / 16 | 129 | 0.94 / 0.91 / 0.88 / 0.84 | 4 / 12 / 16 / 16 |
| echo_L129_T1 / T2 / T4 / T8 | 256 / 512 / 1024 / 2048 | 4 / 8 / 16 / 32 | 129 | 1.00 | 0 |
| fwd_L64_T1 / T2 / T4 / T8 (centre of the same line) | 63 / 126 / 252 / 504 | 2 / 4 / 8 / 16 | 64 | 0.84 / 0.78 / 0.72 / 0.73 | 8 / 18 / 22 / 12 |

**Metrics** (`metrics` in the record; ± = shot-bootstrap SE; every metric is repeated on 4 000 ideal Stim shots as `floor`, the score of a perfect device):

- `marg_err[_det|_rand]` = mean |P_dev(1) − P_exact(1)|. On random cells it only sees readout or T1 bias, because noise cannot move P = ½.
- `det_ok90` = fraction of deterministic cells reproduced with P ≥ 0.9. `det_p_correct` is their mean P(correct). Compare it with `calibration_path.readout_only_p_correct`.
- `zz_err` / `zz_err_locked` = NN ⟨ZZ⟩ error over all bonds or over the exactly locked random-random bonds. `locked_corr` = sign·⟨Z_iZ_j⟩ over locked pairs (exact value 1). `nn_mi_err` = error of the plug-in NN mutual information (exact value 0 or 1 bit).
- `decay_fits`: the polarisation 2P(correct)−1 is fitted to A·f^steps, steps = T forward and 2T echo, giving `loss_per_step` = 1 − f. The echo value does not depend on the pattern.
- `stim_cost`: ms to compute the exact reference for each circuit (≤ ~0.1 s), plus a scaling table. On a busy laptop the same automaton at T = 8 takes 3 ms for L = 1 024, 0.2–0.4 s for 4 096 and 1.2–1.7 s for 16 384.
- Pixel rows (`exact_row` / `device_row`: 0/1 = P ≤ 0.1 / ≥ 0.9, ? otherwise) give a visual check.

**Local rehearsal** (`fake:fez --submit`). Aer cannot run a noisy 129-qubit circuit, so the rehearsal uses `--max-path 10`, which runs on L = 10 and 5. Avoid `--max-path 12…22`: Aer then runs the L/2 circuits as density matrices and the L circuits as state vectors in the same batch, and the density-matrix ones come back as all-|0⟩. This is a qiskit-aer batching bug: those circuits are correct when run alone. The script warns when deterministic cells score P < 0.5. Rehearsal result (fake_fez noise model, 4 000 shots): `det_ok90` = 1.00 for every forward circuit, and `det_p_correct` falls from 0.988 at T = 1 to 0.943 at T = 8. Loss per step is 0.013 forward and 0.020 echo (echo polarisation 0.967 → 0.730 over 2 → 16 steps). Random cells stay at floor. `locked_corr` is 0.97 at T = 1.

**Commands** (from `experiments/16-clifford-qca-procgen`; prefix each with `uv run --with 'qiskit-ibm-runtime>=0.40' python`):

```
scripts/hardware_run_ibm.py --backend fake:fez                                # dry run (≈ 1.5 min, VF2 layout of a 156-wide circuit)
scripts/hardware_run_ibm.py --backend fake:fez --max-path 10 --submit          # local noisy rehearsal (≈ 1 min)
scripts/hardware_run_ibm.py [--backend ibm_fez]                                # real dry run (needs QISKIT_IBM_TOKEN)
scripts/hardware_run_ibm.py [--backend ibm_fez] --submit --no-wait             # one job, 12 PUBs → results/hardware/*_pending_<job>.json
scripts/hardware_run_ibm.py [--backend ibm_fez] --job <JOB_ID>                 # read-only fetch + analyse
```

**Re-analysing with `--job`.** `--job` rebuilds the circuits. If the device's coupling map changed after submission (a qubit flagged faulty), pass the line from the pending record with `--path <args.qca_info.path_used>`. The script refuses counts whose width does not match L.
