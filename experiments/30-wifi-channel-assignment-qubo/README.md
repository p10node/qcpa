# Wi-Fi channel and bandwidth assignment as a spectrum-assignment QUBO: bonded 5 GHz channels on AP interference graphs against DSATUR, local search and an exact ILP

**Abstract.** Assigning channels to Wi-Fi access points is graph colouring with a twist that makes it look like routing-and-spectrum assignment in optical networks: 5 GHz APs bond 1, 2 or 4 contiguous 20-MHz channels at aligned positions, so each AP chooses a contiguous block, and the cost is proximity-weighted spectral overlap between neighbours. The catalog entry (docs/03 #10) proposed porting the optical RSA QUBO (arXiv:2211.00317) to this problem. We generate office floors (60 × 40 m, 6–80 APs, indoor path loss, 30/40/30 % of APs at 20/40/80 MHz on 8 or 12 slots) and compare first-fit, a DSATUR-style greedy, simulated-annealing local search on the real objective, an exact ILP (HiGHS) and the one-hot QUBO solved by simulated annealing; on the 2.4 GHz three-channel case (6 APs, 18 qubits) also QAOA. The ILP is exact in ≤ 6 s up to 20 APs and times out at 40; DSATUR reaches 0.71–0.97 of optimal, local search 0.97–1.02 (it beats the time-limited ILP at 40 APs) in ≤ 0.2 s, while SA on the QUBO reaches 0.52–0.80 with 46–548 qubits — every sample is a valid assignment, the encoding is exact (audited), and the sampler is simply worse than a 100-line local search on the same objective. QAOA on 18 qubits returns the DSATUR warm start (P(valid) 0.11 from |+⟩, 0.61–0.81 warm).

## 1. Background & gap

Channel assignment for WLANs is a weighted graph-colouring problem studied since the 2000s (Mishra, Banerjee & Arbaugh 2005 for 2.4 GHz; DSATUR-style greedy is the usual heuristic; ILP/CP for small instances). 802.11ac/ax channel bonding turns the colour into a contiguous, aligned block of 20-MHz slots (40 MHz blocks start on even indices, 80 MHz on multiples of four), which is exactly the contiguity constraint of spectrum assignment in elastic optical networks — for which QUBO formulations for annealers exist (arXiv:2211.00317 and follow-ups). No one has run that QUBO on Wi-Fi instances against the classical heuristics a controller would use.

## 2. Problem formulation

APs i = 1…n with positions in a W × H floor, width w_i ∈ {1, 2, 4} slots, spectrum of S slots; option set O_i = {0, w_i, 2w_i, …} ∩ [0, S − w_i]; interference weight g_ij = min(1, (d_0/d_ij)³) for d_ij < R (d_0 = 10 m, R = 25 m, indoor exponent 3, ITU-R P.1238 order of magnitude), 0 otherwise. Objective I(a) = Σ_{i<j} g_ij · |block_i(a_i) ∩ block_j(a_j)| (overlapping slots weighted by proximity); minimise. 2.4 GHz variant: S = 3 (channels 1, 6, 11), w = 1 — weighted 3-colouring.

**QUBO** (`qubo_model.py`): x_{i,a} for a ∈ O_i; E = Σ_{edges} Σ_{a,b} g_ij·overlap(i,a,j,b) x_{i,a} x_{j,b} + A Σ_i (1 − Σ_a x_{i,a})², A = (Σ_edges g_ij min(w_i, w_j)) + 1. Σ_i |O_i| qubits (29–548 here). Decoding takes the one-hot option; missing/multiple bits are repaired by the least-interfering option given the rest.

**Baselines.** First-fit (every AP on its lowest block: an unmanaged deployment); DSATUR-style greedy (most-saturated AP first, ties by weighted degree, least-interfering block); local search (SA over single-AP moves on I, 3 000 iterations from the greedy assignment); exact ILP (linearised products y_{iajb} ≥ x_{ia} + x_{jb} − 1, HiGHS, 60 s limit); random; enumeration for n = 6.

## 3. Method

n ∈ {6, 10, 20, 40, 80} × 5 seeds; S = 8 up to n = 20, 12 above; ratio = OPT / I(method) with OPT from the ILP (n ≤ 40; at n = 40 the ILP hit its limit on 5/5 instances, so ratios there are relative to its incumbent and can exceed 1) or the best method (n = 80). SA on the QUBO: dwave-neal, 100 reads. Audit for n = 6 (≤ 22 qubits): full 2ⁿ diagonal — is the global minimiser one-hot and optimal? 2.4 GHz: 5 floors of 6 APs (floors with a zero-interference colouring are re-drawn on a 30 × 20 m floor), QAOA p ≤ 2, COBYLA ≤ 60, 2 000 shots, |+⟩ vs DSATUR warm start.

## 4. Experimental setup

| item | value |
|---|---|
| floors | 60 × 40 m, uniform AP positions, range 25 m, path-loss d_0 = 10 m, α = 3 |
| widths | 20 / 40 / 80 MHz with probability 0.3 / 0.4 / 0.3; slots S = 8 (n ≤ 20) or 12 |
| QUBO | 29–548 qubits (mean per n: 29, 46, 94, 284, 548); SA 100 reads |
| exact | HiGHS ILP, 60 s; enumeration at n = 6 |
| QAOA | 2.4 GHz, 6 APs × 3 channels = 18 qubits |
| seed / backend | 0 / aer |
| hardware | Apple Silicon laptop, Python 3.13; `--quick` ≈ 22 s, full run 401 s |

## 5. Results

### 5.1 5 GHz bonded-channel assignment (OPT / interference; mean [95 % CI] over 5 floors; "opt" = fraction of floors at the reference)

| n | edges | qubits | ILP | random | first-fit | DSATUR | local search | SA-QUBO |
|---|---|---|---|---|---|---|---|---|
| 6 | 7 | 29 | exact, 0.0 s, I = 0.1 | 0.04 | 0.02 | 0.828 [0.53, 1.00], opt 0.6 | 1.000, opt 1.0, 30 ms | 1.000, opt 1.0, 62 ms |
| 10 | 21 | 46 | exact, 0.0 s, I = 1.1 | 0.27 | 0.07 | 0.705 [0.34, 0.95], opt 0.2 | 1.000 [0.999, 1.000], opt 0.8, 37 ms | 0.521 [0.17, 0.88], opt 0 |
| 20 | 94 | 94 | exact, 3.0 s (max 6), I = 12.0 | 0.43 | 0.16 | 0.860 [0.80, 0.92] | 0.970 [0.95, 0.99], 58 ms | 0.671 [0.52, 0.82], 76 ms |
| 40 | 372 | 284 | 60 s limit on 5/5, incumbent I = 28.5 | 0.47 | 0.11 | 0.963 [0.92, 1.00] | 1.016 [1.00, 1.04], 102 ms | 0.605 [0.57, 0.65], 306 ms |
| 80 | 1 550 | 548 | — (reference = best method) | 0.72 | 0.18 | 0.967 [0.96, 0.98], 44 ms | 1.000, 212 ms | 0.801 [0.79, 0.81], 791 ms |

Every SA sample decoded to a valid one-hot assignment (raw-valid 100 %); the audit at n = 6 found the global QUBO minimiser one-hot and optimal on 5/5 floors. The QUBO is a faithful encoding; SA on it is 15–45 % worse than SA on the same objective over assignments (local search), because the one-hot penalty landscape has |O_i|-fold larger moves than a single-AP block change. First-fit — what an unmanaged deployment does — is 6–9× the optimal interference.

### 5.2 2.4 GHz three-channel case (6 APs, 18 qubits, 5 floors; OPT = 0.44 weighted overlaps on average)

| method | ratio | P(sample valid) | P(sample optimal) |
|---|---|---|---|
| DSATUR | 0.971 | | |
| SA-QUBO | 1.000 (5/5) | | |
| QAOA p = 1, |+⟩ | 1.000 (5/5) | 0.11 | 0.002 |
| QAOA p = 1, warm (DSATUR) | 0.971 (3/5) | 0.61 | 0.34 |
| QAOA p = 2, |+⟩ | 0.862 (4/5) | 0.16 | 0.005 |
| QAOA p = 2, warm | 0.974 (4/5) | 0.81 | 0.45 |

Figures: `results/ratio_vs_n.png`, `results/time_vs_n.png`, `results/floor_example.png`.

## 6. Discussion & limitations

1. **The spectrum-assignment QUBO ports cleanly and is exact**, and that is the end of its advantage: on the same objective a local search over assignments is better at every size and 3–4× faster than SA on the one-hot form; the exact ILP is practical to 20 APs (a floor) and provides incumbents at 40 in a minute.
2. **Where the structure matters.** Bonding makes DSATUR's greedy choices costlier (0.71–0.86 at 10–20 APs, where an 80-MHz AP blocks half the band) and local search worth its 60–100 ms; at 80 APs everything but first-fit is within 3 %, since interference is dominated by the densest cliques and any reasonable method spreads them.
3. **Limitations.** Synthetic floors and a proximity-only interference model (no client load, no DFS channels, no transmit-power control); a single QUBO penalty setting; SA with default neal parameters; the 2.4 GHz instances are tiny. Real controller traces (AP positions, RSSI matrices) would change the numbers, not the ordering of methods.

## 7. Reproduce

```
cd experiments/30-wifi-channel-assignment-qubo
uv sync
uv run pytest -q             # 4 tests, < 1 s
uv run python run.py --quick    # ≈ 22 s
uv run python run.py            # ≈ 7 min (ILP at n = 40 dominates)
```

## References

- Mishra, A., Banerjee, S., Arbaugh, W. "Weighted coloring based channel assignment for WLANs", ACM SIGMOBILE MC2R 9(3), 2005.
- Brélaz, D. "New methods to color the vertices of a graph", CACM 22(4), 1979 (DSATUR).
- IEEE 802.11ac-2013 §22 (channel bonding and primary-channel alignment); ITU-R P.1238 (indoor propagation).
- arXiv:2211.00317 (routing and spectrum assignment as QUBO for annealers).
- Huangfu, Q., Hall, J. A. J. HiGHS, Math. Prog. Comp. 10 (2018).
- Egger, D. J., Mareček, J., Woerner, S. "Warm-starting quantum optimization", Quantum 5, 479 (2021).
- Experiments 26 and 04 of this repository (one-hot colouring QUBOs; exact encodings vs samplers).
