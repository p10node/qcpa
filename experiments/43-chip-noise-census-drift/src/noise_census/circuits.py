"""The daily circuit set, written directly on physical qubits (a backend.num_qubits-wide circuit with ONE classical
register; classical bit k measures plan["qubits"][k], or lattice qubit k for the witness). Every random choice comes
from numpy generators seeded by (circuit_seed, family, parameters), so the same options rebuild the same circuits.

Families (default config, 32 circuits):
  rb_m{m}_s{k}       simultaneous single-qubit Clifford RB, m ∈ {1, 4, 16, 64}, 2 sequences; ideal outcome all-0
  mir_c{c}_d{d}      mirror circuit on CZ colour c ∈ {0, 1, 2}: d × (random 1q Clifford layer + CZ layer c), a random
                     Pauli layer, then the exact inverse layers; d ∈ {2, 8, 32}; ideal outcome = Stim target bitstring
  mirall_d{d}        the same with all three colours in sequence per cycle, d ∈ {4, 16} cycles
  ro_zeros, ro_ones, ro_rand{k}   readout census: |0…0⟩, |1…1⟩ and 4 random bitstrings prepared with X
  t1_tau{τ}          X, delay τ, measure;  τ ∈ {5, 20, 80} µs
  t2_tau{τ}          SX, delay τ, SX, measure (Ramsey, no deliberate detuning)
  t2q_tau{τ}         (--ramsey-quad) SX, delay τ, RZ(π/2), SX: the second quadrature, makes |coherence| detuning-free
  witness            experiment 38's 21-qubit kicked Ising, θ_h = 0.8, 20 steps, on the best two-hexagon patch
Barriers separate every layer, so the compiler cannot merge a Clifford with its neighbours or cancel a mirror half."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from . import clifford1q as C1
from .device import calibration_full, device_graph, find_patch
from .stimtools import exact_outcome
from .witness import append_kicked_ising, exp38_exact, patch_lattice

PAULI_GATES = ["id", "x", "y", "z"]


@dataclass
class CensusConfig:
    rb_lengths: list[int] = field(default_factory=lambda: [1, 4, 16, 64])
    rb_seqs: int = 2
    mirror_depths: list[int] = field(default_factory=lambda: [2, 8, 32])
    mirror_all_depths: list[int] = field(default_factory=lambda: [4, 16])
    readout_random: int = 4
    taus_us: list[float] = field(default_factory=lambda: [5.0, 20.0, 80.0])
    ramsey_quad: bool = False
    witness: bool = True
    witness_theta: float = 0.8
    witness_steps: int = 20
    circuit_seed: int = 2026
    max_cz_error: float = 0.5

    @classmethod
    def full(cls) -> "CensusConfig":
        return cls(rb_lengths=[1, 4, 16, 64, 256], rb_seqs=3, mirror_depths=[2, 8, 32, 64],
                   mirror_all_depths=[2, 4, 8, 16], readout_random=10, taus_us=[5.0, 20.0, 40.0, 80.0, 160.0],
                   ramsey_quad=True)

    def n_circuits(self) -> int:
        return (len(self.rb_lengths) * self.rb_seqs + 3 * len(self.mirror_depths) + len(self.mirror_all_depths)
                + 2 + self.readout_random + len(self.taus_us) * (3 if self.ramsey_quad else 2) + int(self.witness))


def make_plan(backend, cfg: CensusConfig) -> dict:
    """Everything the circuits and the analysis need from the backend, as plain JSON (stored in the record)."""
    dg = device_graph(backend, max_cz_error=cfg.max_cz_error)
    cal = calibration_full(backend, dg.qubits, dg.edges)
    plan = {"backend": backend.name, "num_qubits": backend.num_qubits, "qubits": dg.qubits,
            "edges": [list(e) for e in dg.edges], "excluded_edges": [list(e) for e in dg.excluded_edges],
            "colours": [[list(e) for e in c] for c in dg.colours], "dt": getattr(backend, "dt", None),
            "granularity": int(getattr(backend.target, "granularity", 1) or 1),
            "min_length": int(getattr(backend.target, "min_length", 1) or 1),
            "calibration": cal, "config": asdict(cfg)}
    if cfg.witness:
        lat = patch_lattice()
        patch = find_patch(dg, lat, cal)
        plan["witness"] = {"lattice": lat.name, "n": lat.n, "edges": [list(e) for e in lat.edges], "bulk": lat.bulk,
                           "bulk_edge": list(lat.bulk_edge), "theta": cfg.witness_theta, "steps": cfg.witness_steps,
                           "exact": exp38_exact(cfg.witness_theta, cfg.witness_steps), **patch}
    return plan


def _new(plan: dict, n_clbits: int, name: str) -> QuantumCircuit:
    return QuantumCircuit(QuantumRegister(plan["num_qubits"], "q"), ClassicalRegister(n_clbits, "c"), name=name)


def _measure(qc: QuantumCircuit, qubits: list[int]) -> None:
    for k, q in enumerate(qubits):
        qc.measure(q, k)


def _layer_1q(qc, qubits, idx, inverse=False) -> None:
    for q, c in zip(qubits, idx):
        (C1.apply_inverse_word if inverse else C1.apply_word)(qc, int(c), q)
    qc.barrier()


def _layer_cz(qc, edges) -> None:
    for u, v in edges:
        qc.cz(u, v)
    qc.barrier()


def rb_circuit(plan, m: int, k: int, seed: int) -> QuantumCircuit:
    qs = plan["qubits"]
    rng = np.random.default_rng([seed, 1, m, k])
    seqs = np.array([C1.rb_sequence(rng, m) for _ in qs])          # (n_qubits, m + 1)
    qc = _new(plan, len(qs), f"rb_m{m:03d}_s{k}")
    for step in range(m + 1):
        _layer_1q(qc, qs, seqs[:, step])
    _measure(qc, qs)
    return qc


def mirror_circuit(plan, colours: list[int], depth: int, seed: int, name: str) -> QuantumCircuit:
    """depth cycles; a cycle = for each colour in `colours`: random 1q Clifford layer + that colour's CZ layer.
    Then a random Pauli layer and the exact inverse of the cycles."""
    qs = plan["qubits"]
    rng = np.random.default_rng([seed, 2, depth, *colours])
    layers = []
    for _ in range(depth):
        for c in colours:
            layers.append((C1.random_cliffords(rng, len(qs)), [tuple(e) for e in plan["colours"][c]]))
    pauli = rng.integers(4, size=len(qs))
    qc = _new(plan, len(qs), name)
    for idx, edges in layers:
        _layer_1q(qc, qs, idx)
        _layer_cz(qc, edges)
    for q, p in zip(qs, pauli):
        if p:
            getattr(qc, PAULI_GATES[p])(q)
    qc.barrier()
    for idx, edges in reversed(layers):
        _layer_cz(qc, edges)
        _layer_1q(qc, qs, idx, inverse=True)
    _measure(qc, qs)
    return qc


def readout_circuit(plan, bits: str, name: str) -> QuantumCircuit:
    qs = plan["qubits"]
    qc = _new(plan, len(qs), name)
    for q, b in zip(qs, bits):
        if b == "1":
            qc.x(q)
    qc.barrier()
    _measure(qc, qs)
    return qc


def _delay(qc, plan, tau_us: float, qubits) -> None:
    dt = plan.get("dt")
    if dt:
        g = max(1, plan.get("granularity", 1))
        n = max(plan.get("min_length", 1), int(round(tau_us * 1e-6 / dt / g)) * g)
        for q in qubits:
            qc.delay(n, q, unit="dt")
    else:
        for q in qubits:
            qc.delay(tau_us, q, unit="us")


def delay_dt(plan, tau_us: float) -> float:
    """The delay actually programmed, in µs (after rounding to the timing granularity)."""
    dt = plan.get("dt")
    if not dt:
        return tau_us
    g = max(1, plan.get("granularity", 1))
    n = max(plan.get("min_length", 1), int(round(tau_us * 1e-6 / dt / g)) * g)
    return n * dt * 1e6


def idle_circuit(plan, kind: str, tau_us: float) -> QuantumCircuit:
    qs = plan["qubits"]
    qc = _new(plan, len(qs), f"{kind}_tau{tau_us:g}")
    for q in qs:
        qc.x(q) if kind == "t1" else qc.sx(q)
    qc.barrier()
    _delay(qc, plan, tau_us, qs)
    qc.barrier()
    if kind in ("t2", "t2q"):
        for q in qs:
            if kind == "t2q":
                qc.rz(np.pi / 2, q)
            qc.sx(q)
    _measure(qc, qs)
    return qc


def witness_circuit(plan) -> QuantumCircuit:
    w = plan["witness"]
    lat = patch_lattice()
    qc = _new(plan, w["n"], "witness")
    append_kicked_ising(qc, w["phys"], lat, w["theta"], w["steps"])
    _measure(qc, w["phys"])
    return qc


def build_census(plan: dict, cfg: CensusConfig, with_targets: bool = True) -> list[dict]:
    """[{label, circuit, meta, exact}] in a fixed order. Targets of the Clifford circuits come from Stim."""
    seed = cfg.circuit_seed
    qs = plan["qubits"]
    out: list[dict] = []

    def add(label, qc, meta, exact):
        meta = {"measured": qs if meta.get("family") != "witness" else plan["witness"]["phys"], **meta}
        out.append({"label": label, "circuit": qc, "meta": meta, "exact": exact})

    zeros = "0" * len(qs)
    for m in cfg.rb_lengths:
        for k in range(cfg.rb_seqs):
            qc = rb_circuit(plan, m, k, seed)
            t = exact_outcome(qc) if with_targets else zeros
            if t != zeros:
                raise AssertionError(f"RB m={m} s={k}: Stim outcome is not all-0")
            add(qc.name, qc, {"family": "rb", "m": m, "seq": k}, {"target": zeros})
    for c in range(3):
        for d in cfg.mirror_depths:
            qc = mirror_circuit(plan, [c], d, seed, f"mir_c{c}_d{d:02d}")
            add(qc.name, qc, {"family": "mirror", "colour": c, "depth": d, "layers": 2 * d,
                              "n_edges": len(plan["colours"][c])},
                {"target": exact_outcome(qc) if with_targets else None})
    for d in cfg.mirror_all_depths:
        qc = mirror_circuit(plan, [0, 1, 2], d, seed, f"mirall_d{d:02d}")
        add(qc.name, qc, {"family": "mirror_all", "colour": -1, "depth": d, "layers": 6 * d},
            {"target": exact_outcome(qc) if with_targets else None})
    rng = np.random.default_rng([seed, 3])
    preps = [("ro_zeros", zeros), ("ro_ones", "1" * len(qs))]
    preps += [(f"ro_rand{k}", "".join("1" if b else "0" for b in rng.integers(2, size=len(qs))))
              for k in range(cfg.readout_random)]
    for label, bits in preps:
        qc = readout_circuit(plan, bits, label)
        add(label, qc, {"family": "readout"}, {"target": bits})
    kinds = ["t1", "t2"] + (["t2q"] if cfg.ramsey_quad else [])
    for kind in kinds:
        for tau in cfg.taus_us:
            qc = idle_circuit(plan, kind, tau)
            add(qc.name, qc, {"family": kind, "tau_us": delay_dt(plan, tau), "tau_us_nominal": tau}, {})
    if cfg.witness:
        qc = witness_circuit(plan)
        w = plan["witness"]
        add("witness", qc, {"family": "witness", "theta": w["theta"], "steps": w["steps"], "bulk": w["bulk"],
                            "bulk_edge": w["bulk_edge"], "lattice": w["lattice"]}, {**(w["exact"] or {})})
    return out
