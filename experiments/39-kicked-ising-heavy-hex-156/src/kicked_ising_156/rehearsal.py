"""Local noisy rehearsals on the laptop.

* `stim_sampled`: Clifford circuits (θ_h ∈ {0, π/2}) at the full chip through Stim with the calibration Pauli model
  (noise.py), sampled at the hardware shot count: the "fake device" numbers with shot noise for the exact points.
* `aer_lightcone`: shallow non-Clifford circuits restricted to the light cone of the bulk qubit, ball(b, k) (one ring
  wider than the noiseless cone, so that the noise of the first-step CZs on the cone's boundary is included), written
  on the same physical qubits and run through the fake backend's own Aer noise model (thermal relaxation, asymmetric
  readout: not Pauli), transpiled exactly like the hardware circuits. This validates the Pauli model on ⟨Z_b⟩."""
from __future__ import annotations

import math
import time

import numpy as np

from .circuits import physical_circuit, stim_circuit
from .device import ChipGraph, ball, induced
from .observables import from_bits, from_counts


def stim_sampled(cg: ChipGraph, noise, theta: float, k: int, scale: int, shots: int, seed: int,
                 checks: list[dict] | None = None) -> dict:
    t0 = time.perf_counter()
    sc = stim_circuit(cg, theta, k, scale, noise=noise)
    B = sc.compile_sampler(seed=seed).sample(shots).astype(np.int8)
    o = from_bits(B, cg, checks)
    o.pop("all_z", None)
    o["time_s"] = time.perf_counter() - t0
    return o


def aer_lightcone(cg: ChipGraph, backend, theta: float, k: int, shots: int, seed: int, opt_level: int = 1) -> dict:
    """⟨Z_b⟩ of the k-step circuit restricted to ball(b, k) on the fake backend's full Aer noise model."""
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_aer import AerSimulator
    t0 = time.perf_counter()
    nodes = sorted(ball(cg.graph(), [cg.bulk], k))
    sub = induced(cg, nodes, f"{cg.name}_cone_b_k{k}", cg.bulk)
    b_new = sub.dropped["parent_logical"].index(cg.bulk)
    qc = physical_circuit(sub, theta, k, 1, n_device=backend.num_qubits)
    pm = generate_preset_pass_manager(optimization_level=opt_level, backend=backend, seed_transpiler=seed,
                                      routing_method="none")
    isa = pm.run(qc)
    sim = AerSimulator.from_backend(backend, seed_simulator=seed)
    res = sim.run(isa, shots=shots).result()
    from qcore.backend import counts_reverse_keys
    counts = counts_reverse_keys({k_.replace(" ", ""): v for k_, v in res.get_counts().items()})
    shots_ = sum(counts.values())
    zb = sum(c * (1 - 2 * int(s[b_new])) for s, c in counts.items()) / shots_
    ops = isa.count_ops()
    return {"z_bulk": zb, "se_z_bulk": math.sqrt(max(0.0, 1 - zb ** 2) / shots_), "shots": shots_, "cone_qubits": len(nodes),
            "n_cz": int(ops.get("cz", 0)), "time_s": time.perf_counter() - t0, "method": res.results[0].metadata.get("method")}


def aer_noise_ablation(cg: ChipGraph, backend, thetas, ks, shots: int, seed: int, delta: float = 1e-4) -> list[dict]:
    """Why does the fake backend's Aer noise retain more ⟨Z⟩ than the calibration Pauli model? On a small sub-graph
    (density matrices), run the same circuits through `NoiseModel.from_backend` with and without thermal relaxation and
    compare the magnetisation with the exact value and the Pauli model (noisy SPD, δ small): the effective noise scale
    λ = ln(M_aer / M_exact) / ln(M_model / M_exact) is ≈ 1 when the Aer model is depolarising only."""
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel
    from qcore.backend import counts_reverse_keys
    from .lightcone import exact_values
    from .noise import from_calibration
    from .spd import PauliSumW, evolve_series
    nz = from_calibration(cg)
    off = float(np.mean(nz.ro_p10 - nz.ro_p01))
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend, seed_transpiler=seed, routing_method="none",
                                      initial_layout=list(range(backend.num_qubits)))
    sims = {tr: AerSimulator(noise_model=NoiseModel.from_backend(backend, thermal_relaxation=tr), seed_simulator=seed,
                             method="density_matrix") for tr in (True, False)}
    rows = []
    for th in thetas:
        series = evolve_series(PauliSumW.z_strings(cg.n, [[q] for q in range(cg.n)]), cg.colours, th, max(ks), delta,
                               noise=nz, max_terms=3_000_000)
        for k in ks:
            ex = exact_values(cg, th, k, {}, True, max(cg.n, 12))["m"]
            mo = series["values"][k - 1] / cg.n + off
            isa = pm.run(physical_circuit(cg, th, k, 1, n_device=backend.num_qubits))
            row = {"theta": th, "k": k, "m_exact": ex, "m_pauli_model": mo}
            for tr, sim in sims.items():
                c = counts_reverse_keys({a.replace(" ", ""): b for a, b in sim.run(isa, shots=shots).result().get_counts().items()})
                B = np.array([[1 - 2 * int(b) for b in s] for s in c for _ in range(c[s])], dtype=float)
                ms = B.mean(axis=1)
                key = "aer_with_T1" if tr else "aer_depolarising_only"
                row[key] = float(ms.mean())
                row[key + "_se"] = float(ms.std(ddof=1) / math.sqrt(len(ms)))
                ok = 0 < row[key] / ex < 1 and 0 < mo / ex < 1
                row[key + "_lambda"] = float(math.log(row[key] / ex) / math.log(mo / ex)) if ok else None
            rows.append(row)
    return rows
