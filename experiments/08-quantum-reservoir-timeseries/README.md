# Gate-based quantum reservoir computing on DevOps telemetry: does the quantum part earn its feature count?

**Abstract.** We build a gate-based quantum reservoir computer (QRC) on 4, 6 and 8 qubits and run it as an online feature map for synthetic DevOps telemetry (CPU, p95 latency, error rate, 6 labelled incident windows), plus Mackey-Glass and NARMA-10 as literature calibration. One time step is: reset qubit 0, encode the scalar input as RY(pi u_t) on qubit 0, apply a fixed seeded random reservoir unitary (RX/RZ + CZ ring, depth 2), read all 3n single-qubit Pauli expectations; 3 delay taps give 3n x 3 features into a ridge readout. The state is carried between steps as a density matrix, so the reset is a genuine measure-and-reinitialise channel rather than a circuit restart. The QRC improves monotonically with n on every task (latency 10-step NRMSE 0.795 -> 0.787 -> 0.772; NARMA-10 0.796 -> 0.631 -> 0.595; Mackey-Glass 0.0369 -> 0.0137 -> 0.0121), and at 10-step latency it beats a tuned ESN and a delay-embedding ridge with a paired-bootstrap CI excluding zero. Against the control that matters -- a **classical random-feature map with exactly the same feature count** -- it is a statistical tie at every n and both horizons (dMSE/var = -0.0002 [-0.0107, +0.0098] at h=1, -0.0065 [-0.0395, +0.0236] at h=10), and on NARMA-10 and Mackey-Glass the equal-count classical control is clearly better. The honest answer to the title question, on this benchmark, is **no**. A simulability audit explains why: with a scrambling depth-2 reservoir the reset channel drives the register to purity 0.0087 at n = 8, the "entanglement" entropy of 3.81 / 4 bits is classical mixedness, and the 72-column feature matrix has effective rank 2.89.

## 1. Background & gap

Quantum reservoir computing (Fujii & Nakajima, arXiv:1602.08159) trains only a linear readout on top of an untrained quantum dynamical system, which sidesteps barren plateaus and makes it one of the few quantum ML schemes that is plausible on noisy hardware. The recent literature splits into three strands:

- **Bigger and on hardware.** Kornjača et al. (arXiv:2407.02553, QuEra) run analog quantum reservoir learning on neutral atoms up to 108 qubits, the largest quantum ML experiment reported. Hamhoum et al. (arXiv:2510.13634) run *gate-based* QRC for multivariate time-series forecasting on NISQ hardware and report that device noise acts as an implicit regulariser. Kawanabe et al. (arXiv:2602.21544) shorten the circuit by encoding several past inputs at once (time-delayed quantum extreme learning machine) and beat conventional QRC on NARMA.
- **Is it actually quantum?** De Lorenzis et al. (arXiv:2509.06873) show that quantum extreme learning machines work best at *moderate* entanglement and that the useful regime stays "compatible with efficient classical simulation".
- **The survey position.** Tariq et al. (arXiv:2607.18552) review the field and conclude that no broad quantum advantage over *matched* classical reservoirs has been demonstrated.

The gap this experiment fills is narrow and deliberately unglamorous. QRC papers overwhelmingly report NARMA-10 / Mackey-Glass against an echo state network of a *different* size, on a task with no operational meaning, and rarely publish the classical-simulability audit next to the accuracy table. Nobody, as far as we can tell, has published (a) a QRC on an operations-telemetry forecasting *and anomaly detection* task, (b) scored against a classical random-feature map with an *identical* feature count -- the control that isolates "quantum" from "more features" -- with (c) confidence intervals on the difference and (d) the entanglement / effective-rank / wall-clock audit in the same `results.json`. This experiment does exactly that, and reports the negative result.

## 2. Problem formulation

**Reservoir state.** rho_t is a density matrix on n qubits (n <= 8, so at most 256 x 256). With the scalar input u_t in [0, 1]:

```
model B (main)    rho <- Tr_0(rho) (x) |0><0|_0          measure-and-reinitialise
both              rho <- RY(pi u_t)_0  rho  RY(pi u_t)_0^dagger
both              rho <- U_res rho U_res^dagger
readout           x_t  = ( <X_k>, <Y_k>, <Z_k> )_{k=0..n-1}          (3n reals)
multiplexing      z_t  = [ x_t , x_{t-1} , x_{t-2} ]                  (3n x taps)
```

Model A (ablation) drops the reset, so rho stays pure and the map is a single growing unitary.

U_res is fixed and seeded: per layer, RX(a_k) RZ(b_k) with a_k, b_k ~ U(0, 2pi) on every qubit, then a CZ ring; 2 layers. It is folded once into a dense 2^n x 2^n matrix, so one step is two BLAS products.

**Tasks.** Forecast y_{t+h} = latency(t+h) for h in {1, 10} from z_t; NARMA-10 y_t from z_t; Mackey-Glass (tau = 17) one step ahead. Anomaly detection: robust z-score of the h = 1 residual against the *training* residual distribution (median / 1.4826 MAD), flag |z| > 3.

**Metrics.** NRMSE = RMSE / sd(y) (1.0 = predicting the mean). Memory capacity MC = sum_{k=1..20} r^2(u_{t-k}, yhat_k(t)) with i.i.d. uniform drive (Jaeger 2001). Event-level precision (over predicted flag runs) / recall (over ground-truth windows) / F1, and the point-adjusted F1 of Xu et al. Simulability: mean half-chain von Neumann entropy, purity, effective rank exp(H(sigma_i / sum sigma)) of the training feature matrix, seconds per step.

## 3. Method

**Simulator.** `src/qrc_ops/dm.py` is a density-matrix simulator written for this experiment. qcore's `Backend` protocol evaluates a whole circuit from |0...0>; QRC needs a state that *persists* across steps, a mid-stream single-qubit reset that leaves the rest of the register mixed-but-correlated, and von Neumann entropies of reduced states -- none of which qcore exposes (contract rule 3). Every unitary still comes from `qcore.ir.gate_matrix`, and `run.py` cross-checks the simulator against `get_backend(...).statevector` on a pure encode+reservoir circuit at start-up: max |rho - |psi><psi|| = 8.8e-17 (recorded in `results.json`). `tests/test_dm.py` checks the same for n = 1..5 and checks the reset channel against its partial-trace definition.

**Baselines.** All consume the same scaled univariate input and the same splits.

| baseline | what it controls for |
|---|---|
| ESN, 50 and 200 leaky-integrator neurons (Jaeger 2001) | a real recurrent reservoir |
| ridge on a raw delay embedding [u_t ... u_{t-F+1}], F = 3n x taps | "is the reservoir doing anything at all?" |
| random features tanh(W [u_t..u_{t-L+1}] + b), exactly F columns | **"is the *quantum* part doing anything?"** |
| AR(10) least squares | the forecaster an SRE would actually deploy |

**Fairness protocol.** Hand-tuning the QRC against a default-parameter ESN would be a strawman -- our first pass did exactly that and made the ESN look 5x worse than it is. Every model, quantum and classical, now goes through the identical protocol: a small hyper-parameter grid, scored by NRMSE on a validation slice (the last 25 %) of the *training* window, then one ridge readout (`StandardScaler` + `RidgeCV`, LOO-GCV over 23 alphas) refit on the whole training window and scored once on the untouched test window. Grids: QRC 3 reservoir seeds; ESN 3 seeds x leak {0.3, 1.0} x spectral radius {0.5, 0.9, 1.2} = 18; random features 3 seeds x window {10, 20, 40} x scale {0.5, 1.5, 3.0} = 27; delay ridge and AR(10) have nothing to tune. The QRC therefore gets the *smallest* grid of all.

**Comparison.** Paired bootstrap (`qcore.stats.bootstrap_ci`, 2000 resamples) of the per-point squared-error difference QRC(n=8) - baseline, normalised by var(y); both readouts are scored on identical test indices. A CI straddling 0 is reported as a tie.

**Data** (`src/qrc_ops/data.py`, all seeded, no network). 5-minute scrapes, so 288 samples/day. CPU % = daily sinusoid (amplitude 18, weekly gain modulation) + weekly component + AR(2) noise (phi = 0.6, -0.25) + Poisson load spikes with exponential decay, clipped to [1, 99]. p95 latency = 120 ms + 25 rho/(1 - rho) with rho = CPU/100 clipped at 0.97 (M/M/1 waiting time) + Student-t(df = 3) jitter. Error rate = floor + logistic saturation ramp at CPU 85 + Gamma jitter. Six incident windows (20-60 steps, trapezoidal envelope) push CPU 70 % toward saturation, multiply latency up to 3x and add a 0.05 error step. A Prometheus range-query CSV loader (`load_prometheus_csv`) is provided as a hook and is never called by `run.py`.

## 4. Experimental setup

| item | value |
|---|---|
| series | 3000 steps, 3 channels, seed 0; 6 incidents at [300,337] [900,935] [1500,1520] [2100,2134] [2460,2480] [2790,2819] |
| splits | washout 100 / train 1900 / test 1000 (3 incidents in train, 3 in test) |
| qubits | 4, 6, 8; reservoir depth 2; 3 delay taps; F = 36 / 54 / 72 |
| encoding | RY(pi u_t) on qubit 0; input min-max scaled on train-window quantiles only |
| readout | StandardScaler + RidgeCV, alphas logspace(-8, 3, 23) |
| memory capacity | i.i.d. U(0,1) drive, 2000 steps, washout 100 / train 1400 / test 500, k = 1..20 |
| anomaly threshold | robust z of the h = 1 residual, \|z\| > 3 |
| backend | qcore `aer` (used for the statevector cross-check); reservoir evolution on `qrc_ops.dm` |
| hardware | Apple Silicon laptop, Python 3.13.5, macOS 27.0 arm64 |
| wall-clock, full run | **110 s** (86-112 s across runs) |
| wall-clock, `--quick` | 3.2 s (n = 4, length 800, no MG/NARMA) |
| tests | 39 tests, 3.4 s |

## 5. Results

All numbers copied from `results/results.json` (seed 0).

### 5.1 p95 latency forecasting (NRMSE, test window)

| model | F | h = 1 | h = 10 |
|---|---|---|---|
| QRC n = 4, model B (reset) | 36 | 0.2922 | 0.7946 |
| QRC n = 6, model B | 54 | 0.2865 | 0.7874 |
| **QRC n = 8, model B** | 72 | **0.2812** | **0.7724** |
| QRC n = 4, model A (no reset) | 36 | 1.0061 | 1.0147 |
| QRC n = 6, model A | 54 | 1.0269 | 1.0249 |
| QRC n = 8, model A | 72 | 1.0191 | 1.0186 |
| ESN 50 | 51 | 0.2688 | 0.7941 |
| ESN 200 | 201 | 0.2720 | 0.7960 |
| delay ridge (= F) | 36 / 54 / 72 | 0.2581 / 0.2607 / 0.2605 | 0.8135 / 0.8147 / 0.8152 |
| random features (= F) | 36 / 54 / 72 | 0.2804 / 0.2672 / 0.2815 | 0.7825 / 0.7812 / 0.7766 |
| AR(10) | 10 | **0.2039** | 0.8004 |

![NRMSE vs n_qubits](results/nrmse_vs_nqubits.png)

### 5.2 Is the difference real? Paired bootstrap, QRC(n = 8, B) vs each baseline

dMSE/var, 95 % CI over 2000 paired resamples of the 999 (h = 1) / 990 (h = 10) test points. Negative = QRC better.

| baseline | h = 1 | verdict | h = 10 | verdict |
|---|---|---|---|---|
| ESN 50 | +0.0068 [-0.0007, +0.0159] | tie | -0.0340 [-0.0626, -0.0077] | **QRC better** |
| ESN 200 | +0.0051 [-0.0040, +0.0149] | tie | -0.0370 [-0.0659, -0.0102] | **QRC better** |
| delay ridge F = 72 | +0.0112 [+0.0030, +0.0193] | baseline better | -0.0680 [-0.1081, -0.0295] | **QRC better** |
| **random features F = 72** | **-0.0002 [-0.0107, +0.0098]** | **tie** | **-0.0065 [-0.0395, +0.0236]** | **tie** |
| random features F = 54 | +0.0077 [+0.0006, +0.0150] | baseline better | -0.0137 [-0.0425, +0.0136] | tie |
| random features F = 36 | +0.0004 [-0.0108, +0.0118] | tie | -0.0157 [-0.0502, +0.0173] | tie |

### 5.3 Literature calibration (NRMSE, test window)

| model | NARMA-10 | Mackey-Glass tau = 17, h = 1 |
|---|---|---|
| QRC n = 4 / 6 / 8 (B) | 0.7959 / 0.6308 / **0.5951** | 0.0369 / 0.0137 / **0.0121** |
| ESN 50 / 200 | 0.5668 / 0.4519 | 0.0054 / **0.0012** |
| delay ridge F = 72 | 0.3716 | 0.0088 |
| random features F = 72 | **0.3570** | 0.0047 |

### 5.4 Memory capacity (Jaeger), i.i.d. uniform drive, k = 1..20

| model | F | MC |
|---|---|---|
| QRC n = 4 / 6 / 8, model B, 3 taps | 36 / 54 / 72 | 3.63 / 4.68 / **5.89** |
| QRC n = 4 / 6 / 8, model B, **no multiplexing** (raw 3n) | 12 / 18 / 24 | 0.74 / 1.79 / 2.99 |
| QRC n = 8, model A (no reset) | 72 | **0.04** |
| ESN 50 / 200 | 51 / 201 | 8.23 / 10.25 |
| random features | 72 | 8.86 |
| delay ridge | 72 | 20.00 (trivially: it stores the delays) |

![memory capacity](results/memory_capacity.png)

The QRC curves start at r^2 = 0.984 for k = 1, 2 -- that is the 3 delay taps, not the quantum dynamics. Comparing the "3 taps" and "no multiplexing" rows isolates the reservoir's own memory: 0.74 / 1.79 / 2.99 steps of it, against 8-10 for the classical reservoirs.

### 5.5 Anomaly detection from the 1-step residual (|z| > 3), test window

3 ground-truth incidents fall in the test window; all models detect all 3 (recall 1.000).

| model | event P | event R | event F1 | flag runs | false-alarm runs | flagged points | point-adj. F1 |
|---|---|---|---|---|---|---|---|
| QRC n = 8 (B) | 0.250 | 1.000 | 0.400 | 48 | 36 | 115 | 0.776 |
| ESN 50 | 0.271 | 1.000 | 0.426 | 48 | 35 | 109 | 0.790 |
| ESN 200 | 0.240 | 1.000 | 0.387 | 50 | 38 | 113 | 0.787 |
| delay ridge F = 72 | 0.262 | 1.000 | 0.415 | 42 | 31 | 105 | 0.787 |
| random features F = 72 | 0.180 | 1.000 | 0.305 | 50 | 41 | 126 | 0.751 |

![forecast and anomaly flags](results/forecast_anomaly.png)

Event F1 0.400 versus point-adjusted F1 0.776 for the same flags: the point-adjustment protocol roughly doubles the headline number here, which is the reason it is criticised.

### 5.6 Simulability audit

| model | dim rho | mean S_half (bits) | max | ceiling n/2 | mean purity | eff. rank / F | ms per step |
|---|---|---|---|---|---|---|---|
| QRC n = 4, B | 16 x 16 | 1.711 | 1.997 | 2 | 0.1266 | 2.87 / 36 | 0.074 |
| QRC n = 6, B | 64 x 64 | 2.779 | 2.932 | 3 | 0.0324 | 3.27 / 54 | 0.213 |
| QRC n = 8, B | 256 x 256 | 3.807 | 3.967 | 4 | 0.0087 | 2.89 / 72 | 2.547 |
| QRC n = 4, A | 16 x 16 | 1.343 | 1.792 | 2 | 1.0000 | 33.27 / 36 | 0.063 |
| QRC n = 6, A | 64 x 64 | 2.288 | 2.612 | 3 | 1.0000 | 51.26 / 54 | 0.171 |
| QRC n = 8, A | 256 x 256 | 3.278 | 3.437 | 4 | 1.0000 | 64.85 / 72 | 2.185 |

**n <= 8 is exactly classically simulable.** The full density matrix is at most a 256 x 256 complex array and one step is two dense matrix products; nothing here needs quantum hardware. The high half-chain entropy of model B (3.807 of a possible 4 bits at n = 8) is *not* entanglement: purity 0.0087 ~ 1/256 says the global state is near-maximally mixed, so the reduced-state entropy is classical mixedness produced by the reset channel. Model A keeps purity exactly 1.0 and there the entropy *is* entanglement -- and it is lower (3.278 bits).

## 6. Discussion & limitations

**Does the QRC beat an equal-feature-count classical random reservoir? No.** That is the result this experiment was built to answer, and it answers it in the unwanted direction. At n = 8 against random features with the same 72 columns, the paired bootstrap gives dMSE/var = -0.0002 [-0.0107, +0.0098] at h = 1 and -0.0065 [-0.0395, +0.0236] at h = 10: two ties. On the literature tasks the classical control is not merely tied but better (NARMA-10 0.357 vs 0.595; Mackey-Glass 0.0047 vs 0.0121). On the operational metric that an SRE would care about, AR(10) -- ten coefficients, a millisecond to fit -- is the best 1-step latency forecaster in the whole table (0.2039). This is consistent with the survey position of arXiv:2607.18552 and with arXiv:2509.06873's finding that the useful QELM regime is classically simulable.

**What the data does support.**

1. *The reset is not a detail, it is the algorithm.* Model A (no reset) has NRMSE ~ 1.0 on every task and MC = 0.04: a purely unitary drive has no fading memory, no echo-state property, and the readout cannot do better than the mean. Any gate-based QRC that "restarts the circuit each step" or omits the reinitialisation channel is reporting a different algorithm.
2. *More qubits monotonically help, on all four tasks.* h = 10 latency 0.7946 -> 0.7874 -> 0.7724, NARMA-10 0.796 -> 0.631 -> 0.595, Mackey-Glass 0.0369 -> 0.0137 -> 0.0121, MC 3.63 -> 4.68 -> 5.89. The trend is real; it is just not yet at parity with a 72-column `tanh` of a delay window.
3. *The QRC's advantage, where it exists, is at the longer horizon.* At h = 10 it beats both ESNs and all delay-ridge variants with CIs excluding zero, while at h = 1 the linear baselines win. A near-maximally-mixed reservoir is a strong low-pass/nonlinear filter and a weak memory, which is the right shape for h = 10 and the wrong one for h = 1.
4. *A mechanism for the ceiling.* Effective rank 2.89 out of 72 features at n = 8, purity 0.0087, reservoir-only MC 2.99. A depth-2 Haar-ish layer per step plus a reset on qubit 0 is a strongly contracting channel whose fixed point is the maximally mixed state; once rho_rest ~ I/2^(n-1), the observables depend on u_t alone and the multiplexing taps carry the entire memory. The design knob most likely to matter is therefore *less* scrambling per step (depth 1, weaker couplings, or partial reset), not more qubits.

**Limitations.**

- Univariate input. Only latency drives the reservoir; CPU and error rate are used to *build* the data, not as inputs. Multivariate encoding (arXiv:2510.13634) is the obvious next arm.
- Depth 2, 3 taps and the "reset qubit 0" protocol are fixed by design (they are the specification of the experiment), so we measured one QRC family, not the best QRC.
- The ESN grid is small (18 configurations, input scaling fixed). Our ESN 200 reaches NARMA-10 NRMSE 0.45 where a carefully tuned literature ESN reaches ~0.2, so the ESN rows are a *floor*, which only strengthens the negative conclusion.
- Noiseless simulation. arXiv:2510.13634 reports hardware noise acting as a regulariser; we cannot see that effect here.
- Synthetic data. The incident windows are injected by a known generator, so anomaly recall of 1.000 says more about the generator's signal-to-noise than about the detectors. Event precision ~0.25 across *all* models comes from the Student-t(3) jitter and the Poisson load spikes, which produce genuine |z| > 3 excursions outside the labelled windows -- exactly the false-page problem in production.
- One seed for the data. Model selection is repeated over 3 reservoir seeds, but the telemetry realisation is fixed; the CIs are over test points, not over datasets.

**If this were to be pushed further**: reduce reservoir depth to 1 and sweep the reset probability from 0 to 1 to find the contraction sweet spot; encode all three channels; and re-run the equal-feature-count control at n = 10-12 with an MPS simulator to see whether the h = 10 trend crosses the classical line before the state stops being simulable.

## 7. Reproduce

```
cd experiments/08-quantum-reservoir-timeseries
uv sync
uv run pytest -q                  # 39 tests, ~3 s
uv run python run.py --quick      # n = 4, 800 steps, no MG/NARMA, ~3 s
uv run python run.py              # full table above, ~110 s
```

Flags: `--seed N`, `--backend aer|numpy|...` (used for the statevector cross-check), `--taps`, `--depth`, `--mc-kmax`, `--out DIR`.

Outputs: `results/results.json` (config, every metric, selected hyper-parameters, bootstrap CIs, cross-check), `results/run.log`, `results/forecast_anomaly.png`, `results/nrmse_vs_nqubits.png`, `results/memory_capacity.png`.

## References

- Fujii, Nakajima. Harnessing disordered quantum dynamics for machine learning. arXiv:1602.08159 (Phys. Rev. Applied 8, 024030, 2017).
- Jaeger. The "echo state" approach to analysing and training recurrent neural networks. GMD Report 148/152, 2001 (memory capacity: "Short term memory in echo state networks", GMD Report 152).
- Kornjača et al. Large-scale quantum reservoir learning with an analog quantum computer. arXiv:2407.02553.
- Hamhoum, Cherkaoui, Laprade, Ahmad, Wang. Multivariate Time Series Forecasting with Gate-Based Quantum Reservoir Computing on NISQ Hardware. arXiv:2510.13634.
- Kawanabe, Cindrak, Lüdge, Shirakashi, Shibuya, Imai. Efficient time-series prediction on NISQ devices via time-delayed quantum extreme learning machine. arXiv:2602.21544.
- De Lorenzis, Casado, Lo Gullo, Lux, Plastina, Riera. Entanglement and Classical Simulability in Quantum Extreme Learning Machines. arXiv:2509.06873.
- Tariq, Talha, Ali, Diyan, Chatzinotas. Quantum Reservoir Computing: Recent Advances and Future Directions. arXiv:2607.18552.
- Atiya, Parlos. New results on recurrent network training. IEEE Trans. Neural Networks 11(3), 2000 (NARMA benchmark).
- Mackey, Glass. Oscillation and chaos in physiological control systems. Science 197, 1977.
- Roy, Vetterli. The effective rank: a measure of effective dimensionality. EUSIPCO 2007.
- Xu et al. Unsupervised anomaly detection via variational auto-encoder for seasonal KPIs in web applications. WWW 2018 (point-adjustment protocol).
