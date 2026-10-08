"""The device circuits, built identically by run.py and scripts/hardware_run_ibm.py.

One circuit per (geometry, active space): |HF> -> LUCJ(n_reps) from that system's CCSD amplitudes, zig-zag pattern,
alpha-beta pairs = the largest prefix of (0,0), (4,4), (8,8), (12,12) that embeds SWAP-free on the backend at build time,
laid out on explicit physical qubits (`layout.find_embedding`) as a full-width circuit (the harness then pins the trivial
layout and refuses any SWAP). The label carries everything the circuit depends on, so `--job` re-analysis with a
different live calibration that would change the pairs fails the harness's label check instead of mis-analysing.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import layout, lucj
from .chem import R_EQ, R_STRETCH, System, build_system

SYSTEMS = {                              # key -> (R, space)
    "16o_eq": (R_EQ, "16o"),
    "16o_str": (R_STRETCH, "16o"),
    "10o_eq": (R_EQ, "10o"),
    "10o_str": (R_STRETCH, "10o"),
}
DEFAULT_SYSTEMS = ["16o_eq", "16o_str", "10o_eq"]
FULL_SYSTEMS = ["16o_eq", "16o_str", "10o_eq", "10o_str"]


@dataclass
class DeviceCircuit:
    key: str
    label: str
    system: System
    n_reps: int
    pairs_ab: list
    op: object                      # ffsim.UCJOpSpinBalanced
    decomposed: object              # logical decomposed circuit (2 norb qubits)
    census: dict
    embedding: layout.Embedding
    circuit: object                 # full-width physical QuantumCircuit with "orb" (+ "anc") registers

    def meta(self) -> dict:
        s = self.system
        return {"system": self.key, "R": s.R, "space": s.space, "norb": s.norb, "nelec": list(s.nelec),
                "n_reps": self.n_reps, "pairs_ab": [list(p) for p in self.pairs_ab],
                "n_xx_plus_yy": sum(self.census["xx_plus_yy"].values()), "n_cp": sum(self.census["cp"].values()),
                "embedding": self.embedding.public(), "final_register": "orb", "trivial_layout": True}


def make_label(key: str, n_reps: int, pairs_ab) -> str:
    return f"N2_{key}_r{n_reps}_ab{'-'.join(str(p) for p, _ in pairs_ab)}"


def build_device_circuit(key: str, backend, n_reps: int = 1, system: System | None = None,
                         pairs_ab=None, max_mappings: int = 20000,
                         embedding: layout.Embedding | None = None) -> DeviceCircuit:
    """`embedding` pins a given physical layout (e.g. the submitted one, read back from the pending record by
    `hardware_run_ibm.py --job`) instead of searching the backend's current calibration for the best one."""
    R, space = SYSTEMS[key]
    s = system or build_system(R, space, cisd=False, fci=False)
    if embedding is not None:
        pairs_ab = [tuple(p) for p in embedding.pairs_ab]
    if pairs_ab is None:
        _, want = lucj.interaction_pairs(s.norb)
        pairs_ab = layout.embeddable_pairs(backend, s.norb, want)
    op = lucj.lucj_operator(s.t2, s.t1, s.norb, n_reps, pairs_ab)
    dec = lucj.decomposed_circuit(op, s.norb, s.nelec)
    cen = lucj.gate_census(dec)
    if cen["other_2q"]:
        raise RuntimeError(f"unexpected two-qubit gates {cen['other_2q']}")
    emb = embedding or layout.find_embedding(backend, s.norb, pairs_ab, cen, max_mappings=max_mappings)
    qc = layout.physical_circuit(dec, s.norb, emb, backend.num_qubits)
    bad = layout.check_adjacency(qc, backend)
    if bad:
        raise RuntimeError(f"two-qubit gates off the coupling map: {bad[:5]}")
    return DeviceCircuit(key, make_label(key, n_reps, pairs_ab), s, n_reps, list(pairs_ab), op, dec, cen, emb, qc)
