# Experiment 36 on IBM hardware: linear XEB on a 20-qubit chain

`scripts/hardware_run_ibm.py` (harness `qcore.hwjob`) runs experiment 36's own Haar-SU(2) + CZ brickwork circuits on the open chain (`make_spec("1d", 20, d, s)`, identical to the n = 20 circuits in `results/results.json`, checked at analysis time) on 20 physical qubits of an IBM Heron device. That is d ∈ {2, 4, 6, 8, 12, 16} cycles × circuit seeds {0, 1} = 12 circuits in one SamplerV2 job, 4 000 shots each, all in layout group `chain20` (same qubits). A path is a heavy-hex sub-graph, so the embedding needs no SWAPs; the harness refuses to submit if it would. **Estimate: 12 × 1.4 s ≈ 17 QPU s.**

## Dry run (`fake:fez`, opt-level 3)

| labels | 2q gates (CZ) | 2q depth | swaps |
|---|---|---|---|
| chain20_d02_s0, _s1 | 19 | 2 | 0 |
| chain20_d04_s0, _s1 | 38 | 4 | 0 |
| chain20_d06_s0, _s1 | 57 | 6 | 0 |
| chain20_d08_s0, _s1 | 76 | 8 | 0 |
| chain20_d12_s0, _s1 | 114 | 12 | 0 |
| chain20_d16_s0, _s1 | 152 | 16 | 0 |

The ISA 2q count equals the logical count (no routing). On fake_fez the chain sits on qubits 141 142 143 136 123–129 118 109 108 107 97 87–90 (median CZ error 3.2·10⁻³, readout 4.8·10⁻³). A real device picks its own qubits (VF2 on live calibration), shared by all 12 circuits.

## Metrics (`metrics` in the record) and how to read them

- `headline.ratio_device_over_ideal[d]`: mean over seeds of XEB_device / XEB_ideal ± SE. **This is the headline.** XEB_ideal = 2ⁿΣp² − 1 is 3–45 at d ≤ 8 because the chain is far from Porter–Thomas (README §5.5), so a raw XEB ≫ 1 is expected and is not a fidelity. Only the ratio estimates the fidelity, and it should fall with d.
- `fit.all`, `fit.d_ge_8`: fit of ratio(d) = A·f^d (weighted LSQ on ln ratio, points > 2 SE). f is the fidelity per cycle. `error_per_cycle` = 1 − f is the error per CZ layer plus SU(2) layer. `error_per_cz_implied` = 1 − f^(1/9.5) charges all error to the 9.5 CZ per layer. A < 1 is mostly readout error.
- `calibration_prediction`: Π(1 − e_CZ)·(1 − e_sx)^#sx·Π(1 − e_readout) on the chosen qubits, giving `f_pred_per_cycle` and `A_pred`. A measured f below f_pred points to idle, crosstalk or leakage error that the calibration does not show.
- `per_depth[d]`: device XEB ± SE and the sampled uniform control (≈ 0). Also the exact expected XEB of experiment 36's product-of-marginals spoofer (the cheapest) and patch spoofer, with z = (device − spoofer)/SE. `headline.device_below_spoofer` lists the depths where the device scores below each spoofer, and the depth from which it stays below.
- `exp36_reference`: the circuit identity check (`max_abs_diff_vs_exp36` = 0); exp36's stronger spoofers on the same circuits (patch + top-1-of-10, MPS χ = 16/64); the §5.7 3-seed table with model thresholds; and the §5.8 exact noisy XEB vs p1 at d = 4 and 12. In the last part, `device_p1_eff` is the p1 of exp36's depolarising model (p2 = 10 p1, readout folded in) that reproduces the device's XEB.
- Caveat: at shallow depth a local error leaves the heavy outputs in place, so the ratio overstates the fidelity (README §5.6). Prefer `fit.d_ge_8` for f once the 4 000-shot SEs are small.

## Commands (in `experiments/36-random-circuit-sampling-xeb`; `--job` needs the same `--n/--depths/--circuit-seeds` as `--submit`)

```bash
uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --backend fake:fez                 # dry run -> results/hardware/exp36-rcs-xeb_dry_run.json
uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --backend fake:fez --submit --shots 200   # local noisy rehearsal, ~15-20 min
export QISKIT_IBM_TOKEN=...            # IBM Cloud API key; optional QISKIT_IBM_INSTANCE=<CRN>
uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py [--backend ibm_fez]                # real-device dry run (layout, calibration)
uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py [--backend ibm_fez] --submit --no-wait   # -> results/hardware/exp36-rcs-xeb_pending_<JOB>.json
uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py [--backend ibm_fez] --job <JOB>    # read-only fetch + analysis -> exp36-rcs-xeb_<backend>_<JOB>.json
```

**Rehearsal on `fake:fez`** (local Aer with the fake backend's calibration noise, 200 shots, 15 min wall). The device/ideal ratio for d = 2, 4, 6, 8, 12, 16 was 0.86, 0.75, 0.75, 0.63, 0.60, 0.54 (± 0.06–0.08). The calibration model predicted 0.79 → 0.45. The fit gave f = 0.969 ± 0.009 (calibration model 0.961; two other rehearsals gave 0.958 and 0.961). The device scores above the product spoofer at every depth (z ≥ 6) and above the patch spoofer from d = 6 (z ≥ 2). It scores below exp36's patch + top-1-of-10 and MPS χ = 64 spoofers at every depth, because a 20-qubit chain at d ≤ 16 is MPS-exact (README §5.7). So XEB on this chain is a fidelity benchmark, not an advantage test.

Note: use `fit.all` as the headline fidelity per cycle; `fit.d_ge_8` rests on three depths and was unstable in the 200-shot rehearsal (A = 0.74 vs 1.35 between runs) — treat it as a cross-check at 4 000 shots only.
