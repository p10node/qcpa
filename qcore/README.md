# qcore

Provider-agnostic quantum circuit IR + backend registry. Tiny on purpose.

```python
from qcore import Circuit, Hamiltonian, get_backend
c = Circuit(3).h(0).cx(0, 1).rzz(0.4, 1, 2).measure_all()
be = get_backend()            # picks best installed: aer > cirq > pennylane > qulacs > numpy
be = get_backend("aer")       # or env QCPA_BACKEND=aer
be.run(c, shots=1000).counts  # {'000': 512, '110': 488}   (bitstring[q] = qubit q)
be.expval(c, Hamiltonian([(1.0, "ZZI"), (0.5, "IXX")]))
```

| backend   | package              | what for                            |
|-----------|----------------------|-------------------------------------|
| numpy     | -                    | reference, tests, ≤ 22 qubits       |
| density   | -                    | density matrix: noise, reset, mid-circuit measurement, ≤ 11 qubits |
| qulacs    | qulacs               | fast expval via native Observable   |
| aer       | qiskit-aer           | Qiskit ecosystem, noise models      |
| pennylane | pennylane-lightning  | autodiff (JAX/Torch) variational    |
| cirq      | cirq-core + qsimcirq | Google stack                        |
| stim      | stim                 | Clifford / QEC, 10^5 qubits; IR→Stim text-batched (~0.3 µs/gate) |
| quimb     | quimb                | tensor-network, shallow > 30 qubits |
| ibm       | qiskit-ibm-runtime   | real hardware (needs account); `qcore.hwjob` batches an experiment's circuits into one Sampler job |

Conventions: qubit-ordered bitstrings, big-endian statevectors (qubit 0 = MSB). See `backend.py`.

Hardware batches: `qcore.hwjob.run_cli(name, build, analyse)` turns a `build(args) -> [Item]` / `analyse(items, args)` pair
into a CLI that transpiles with perfect-layout checks (refuses SWAPs unless asked), estimates QPU seconds, rehearses on
`--backend fake:fez` (local noisy Aer), submits one job (`--submit [--no-wait]`), re-analyses finished jobs read-only
(`--job ID`) and writes secret-free JSON records. Credentials only from `QISKIT_IBM_TOKEN`. Used by the
`scripts/hardware_run_ibm.py` of experiments 16, 34, 36, 37 (38 predates it) and 39–49; `uv add 'qcore[ibm]'` or
`uv run --with 'qiskit-ibm-runtime>=0.40'`. Since 2026-10-08 it also takes dynamic circuits (qiskit circuits with several
classical registers: `item.registers`, `item.joint`, `meta["final_register"]`), an EstimatorV2 path (`Item(observables=[...])`,
`--resilience`, `--zne-factors`, `--pea`), `--fractional` (single-pulse RZZ/RX; fake targets patched, angles folded) and
`meta["cost_factor"]` for the QPU-second estimate of long circuits.

Noise, reset and mid-circuit measurement need the density backend:

```python
from qcore import Circuit, get_backend, NoiseModel
be = get_backend("density", noise=NoiseModel.depolarizing_model(p1=0.001, p2=0.01, readout=0.02))
be.purity(Circuit(2).h(0).cx(0, 1))          # < 1 under noise
be.density_matrix(c); be.reduced(c, [1])     # measure and reset are applied as channels
```

`NoiseModel` also has `thermal_model(t1, t2, gate_time_1q, gate_time_2q)`; the channels
`depolarizing`, `amplitude_damping`, `phase_damping`, `bit_flip`, `phase_flip` and
`thermal_relaxation` live in `qcore.noise`.

```
uv sync --extra all --group dev
uv run pytest -q
uv run python -m qcore.bench
```

## Benchmark (M-series Mac, arm64, random layered circuit depth 10, statevector, seconds)

| n  | numpy | qulacs | aer   | pennylane-lightning | cirq-qsim | quimb |
|----|-------|--------|-------|---------------------|-----------|-------|
| 18 | 0.244 | 0.150  | 0.083 | 0.097               | 0.054     | 0.532 |
| 20 | 2.198 | 0.610  | 0.231 | 0.418               | 0.234     | 0.882 |
| 22 | 10.33 | 2.936  | 0.832 | 1.912               | 0.959     | 1.882 |

`uv run python -m qcore.bench` reproduces.
