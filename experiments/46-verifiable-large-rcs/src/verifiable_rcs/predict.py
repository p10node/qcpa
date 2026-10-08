"""Digital error model from the backend calibration (experiment 36's `calibration_prediction`, per physical qubit).

F = Π_{CZ in the ISA circuit} (1 − e_CZ(edge)) · Π_q (1 − e_sx(q))^{#sx on q} (1 − e_x(q))^{#x on q} · Π_{measured q} (1 − e_ro(q))

rz is virtual (no error); no idle / T1 / crosstalk / leakage term. For a mirror circuit F predicts the success
probability, for a patch circuit the product over a patch's gates predicts that patch's XEB ratio.

Two forms: `F` uses the reported errors e as they are (experiment 36's model; IBM reports average gate infidelity),
`F_proc` converts them to process infidelity e·(D+1)/D (D = 2^k: 1.5 e per 1q gate, 1.25 e per CZ), which is the
probability that a depolarising channel with that average infidelity applies a non-identity Pauli — the
no-error probability of the Pauli twin used by the rehearsal. Readout enters both as (1 − e_ro).
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np


def isa_gate_census(isa) -> dict:
    """Per physical qubit sx / x counts, CZ edge list and measured qubits of an ISA circuit (physical indices)."""
    sx, x = Counter(), Counter()
    cz, meas = [], []
    for inst in isa.data:
        name = inst.operation.name
        qs = [isa.find_bit(q).index for q in inst.qubits]
        if name == "sx":
            sx[qs[0]] += 1
        elif name == "x":
            x[qs[0]] += 1
        elif name == "cz" or (inst.operation.num_qubits == 2 and name not in ("barrier",)):
            cz.append(tuple(sorted(qs)))
        elif name == "measure":
            meas.append(qs[0])
    return {"sx": dict(sx), "x": dict(x), "cz": cz, "measured": meas}


def log_fidelity(census: dict, cal: dict, qubits=None) -> dict:
    """ln F split into CZ / 1q / readout parts, optionally restricted to gates acting only inside `qubits`."""
    S = None if qubits is None else set(qubits)
    out = {}
    for tag, k2, k1 in (("", 1.0, 1.0), ("_proc", 1.25, 1.5)):
        lcz = sum(math.log1p(-min(0.999, k2 * cal["cz"][e])) for e in census["cz"] if S is None or (e[0] in S and e[1] in S))
        l1 = 0.0
        for q, c in census["sx"].items():
            if S is None or q in S:
                l1 += c * math.log1p(-k1 * cal["sx"].get(q, 0.0))
        for q, c in census["x"].items():
            if S is None or q in S:
                l1 += c * math.log1p(-k1 * cal["x"].get(q, cal["sx"].get(q, 0.0)))
        lro = sum(math.log1p(-cal["readout"].get(q, 0.0)) for q in census["measured"] if S is None or q in S)
        out.update({f"ln_cz{tag}": lcz, f"ln_1q{tag}": l1, f"ln_ro": lro, f"F{tag}": math.exp(lcz + l1 + lro),
                    f"F_gates{tag}": math.exp(lcz + l1)})
    return out


def median_1q_error_per_u3(cal: dict, qubits) -> float:
    """A Haar u3 compiles to rz·sx·rz·sx·rz: two sx pulses."""
    e = [cal["sx"][q] for q in qubits if q in cal["sx"]]
    return 2 * float(np.median(e)) if e else 0.0


def direct_forward_predictions(chip, backend, regions: list[tuple[str, list[int]]], depths=(4, 8), seed: int = 0,
                               opt_level: int = 1) -> dict:
    """Calibration prediction of the full forward circuit U (Haar SU(2) + CZ, all region couplers) at each region,
    including the chip-scale region whose fidelity the job extrapolates to. Transpiled like the job (SWAP-free,
    trivial layout); gate-level F (no readout) in both forms, and per-cycle f from the depth slope."""
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from . import layered as L
    pm = generate_preset_pass_manager(optimization_level=opt_level, backend=backend, seed_transpiler=seed,
                                      routing_method="none")
    out = {}
    for tag, reg in regions:
        E = chip.edges_in(reg)
        row = {"n": len(reg), "cz_per_cycle": len(E) / 3.0}
        for d in depths:
            bw = L.haar_brickwork(reg, L.cz_layers_for(reg, E, chip.colour, d), d, seed, chip.n_device)
            isa = pm.run(L.to_qiskit_full(bw.forward_ops(), reg, chip.n_device, f"U_{tag}_d{d}"))
            lf = log_fidelity(isa_gate_census(isa), chip.cal)
            row[f"d{d}"] = {"F_gates": lf["F_gates"], "F_gates_proc": lf["F_gates_proc"], "F_readout": math.exp(lf["ln_ro"]),
                            "n_cz": bw.n_cz()}
        if len(depths) >= 2:
            d0, d1 = depths[0], depths[-1]
            for key in ("F_gates", "F_gates_proc"):
                row[f"f_{key}"] = (row[f"d{d1}"][key] / row[f"d{d0}"][key]) ** (1 / (d1 - d0))
        out[tag] = row
    return out
