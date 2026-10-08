"""The twin's prediction for the witness, with exact expectation values per Pauli trajectory (no shot noise).

The harness rehearsal samples the witness through `TwinSampler` (a few trajectories, shots per trajectory) only to
exercise the pipeline. Here the Pauli-twirled twin of a fake backend is propagated on a noiseless Aer statevector of
the 21 patch qubits, one trajectory at a time, and ⟨Z_b⟩ is read exactly with save_expectation_value; the readout of
the bulk qubit is folded in analytically, ⟨Z⟩_meas = (1 − e01 − e10)⟨Z⟩ + (e10 − e01). The mean over trajectories is
an unbiased estimate of the twin's ⟨Z_b⟩, its standard error comes from the trajectory spread alone.

Used on (a) the census patch and (b) the physical patches experiment 38 actually ran on (read from its hardware
records), so the frozen twin can be compared with experiment 38's measured ⟨Z_b⟩ on the same qubits."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .witness import append_kicked_ising, patch_lattice

EXP38_HW = Path(__file__).resolve().parents[3] / "38-ising-dynamics-trotter-utility" / "results" / "hardware"


def twin_witness(backend, phys: list[int], n_traj: int = 12, seed: int = 0, theta: float = 0.8, steps: int = 20) -> dict:
    from qiskit import QuantumCircuit, QuantumRegister
    from qiskit.quantum_info import Pauli
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_aer import AerSimulator
    from .twin import PL, TwinSampler, draw_pauli
    lat = patch_lattice()
    qc = QuantumCircuit(QuantumRegister(backend.num_qubits, "q"), name="witness")
    append_kicked_ising(qc, phys, lat, theta, steps)
    isa = generate_preset_pass_manager(optimization_level=1, backend=backend, seed_transpiler=0,
                                       routing_method="none").run(qc)
    ts = TwinSampler(backend, 1, seed=seed)
    qi = {q: i for i, q in enumerate(isa.qubits)}
    L = list(isa.layout.final_index_layout())
    pb = L[phys[lat.bulk]]
    gates = [(inst.operation, tuple(qi[q] for q in inst.qubits)) for inst in isa.data
             if inst.operation.name not in ("barrier", "measure")]
    active = sorted({q for _, qs in gates for q in qs})
    cidx = {q: i for i, q in enumerate(active)}
    probs = [ts.pauli_probs(op.name, qs) if op.name != "rz" else None for op, qs in gates]
    zlabel = ["I"] * len(active)
    zlabel[cidx[pb]] = "Z"
    zop = Pauli("".join(reversed(zlabel)))
    sim = AerSimulator(method="statevector")
    rng = np.random.default_rng(seed)
    vals, n_err = [], []
    t0 = time.perf_counter()
    for t in range(n_traj):
        c = QuantumCircuit(len(active))
        k_err = 0
        for (op, qs), p in zip(gates, probs):
            cq = [cidx[q] for q in qs]
            c.append(op, cq)
            k = draw_pauli(p, rng)
            if k == 0:
                continue
            labs = [(PL[k], cq[0])] if len(qs) == 1 else [(PL[k // 4], cq[0]), (PL[k % 4], cq[1])]
            for lab, x in labs:
                if lab != "I":
                    getattr(c, lab.lower())(x)
            k_err += 1
        c.save_expectation_value(zop, list(range(len(active))), label="z")
        vals.append(float(np.real(sim.run(c, seed_simulator=int(rng.integers(2**31))).result().data(0)["z"])))
        n_err.append(k_err)
    P = ts.ro.get(pb, np.eye(2))
    e01, e10 = float(P[0, 1]), float(P[1, 0])
    z = np.array(vals)
    zm = (1 - e01 - e10) * z + (e10 - e01)
    return {"backend": backend.name, "patch": list(phys), "bulk_physical": int(pb), "n_traj": n_traj,
            "z_bulk_no_readout": float(z.mean()), "z_bulk": float(zm.mean()),
            "se": float(zm.std(ddof=1) / np.sqrt(n_traj)) if n_traj > 1 else None,
            "mean_pauli_errors_per_trajectory": float(np.mean(n_err)), "readout_e01_e10": [e01, e10],
            "seconds": time.perf_counter() - t0}


def exp38_patches() -> list[dict]:
    """(backend, physical patch in lattice order, measured raw ⟨Z_b⟩ ± SE) of experiment 38's real runs."""
    out = []
    for p in sorted(EXP38_HW.glob("ibm_ibm_*.json")) if EXP38_HW.exists() else []:
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        row = next((r for r in d.get("rows", []) if abs(r["theta"] - 0.8) < 1e-9 and r["steps"] == 20 and r["scale"] == 1), None)
        if row is None or not d.get("physical_qubits"):
            continue
        out.append({"record": p.name, "backend": d["backend"], "dd": bool(d.get("dynamical_decoupling")),
                    "patch": d["physical_qubits"], "device_z_bulk": row["device"]["z_bulk"],
                    "device_se": row["device"]["se_z_bulk"], "exact": row["exact"]["z_bulk"]})
    return out


def pool_twin_minus_device(rows: list[dict]) -> dict | None:
    """Inverse-variance weighted mean of (twin − device) ⟨Z_b⟩ over the patches that have a device value."""
    d = [(r["twin_minus_device"], (r["se"] ** 2 + r["device_se"] ** 2) ** 0.5) for r in rows
         if r.get("twin_minus_device") is not None and r.get("se")]
    if not d:
        return None
    w = np.array([1 / s ** 2 for _, s in d])
    x = np.array([v for v, _ in d])
    m = float(np.sum(w * x) / w.sum())
    se = float(w.sum() ** -0.5)
    return {"n_patches": len(d), "twin_minus_device": m, "se": se, "z": m / se,
            "per_patch": [{"diff": v, "se": s} for v, s in d]}
