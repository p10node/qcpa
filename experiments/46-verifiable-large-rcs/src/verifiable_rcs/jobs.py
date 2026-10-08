"""The job: which circuits run (default one-job config and --full), built identically by run.py and the hardware script.

Labels: A_<size>_d<dd>_s<seed> (mirror), B_<size>_d<dd>_s<seed> (patch XEB), C_<size>_d<dd>_k<k>_s<seed> (Clifford
core + k T), X36_chain20_d<dd>_s0 (experiment 36's own 20-qubit chain circuit, a same-circuit anchor to its ibm_fez
job). <size> = n20 | n40 | n80 | chip (the nominal region; the actual qubit count is meta["n"]).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

import networkx as nx
import numpy as np

from . import layered as L
from .circuits import make_spec
from .device import Chip

NAME = "exp46-verifiable-rcs"


@dataclass
class JobConfig:
    sizes: list = field(default_factory=lambda: [20, 40, 80])               # ints and/or "chip"
    a_depths: list = field(default_factory=lambda: [4, 8, 16])
    b_depths: list = field(default_factory=lambda: [4, 8])
    c_variants: list = field(default_factory=lambda: [(8, 0), (8, 8)])      # (depth, T count)
    seeds: list = field(default_factory=lambda: [0])
    a_extra: list = field(default_factory=list)                              # (depth, seed) extra mirrors at every size
    anchor_depths: list = field(default_factory=lambda: [8])
    patch_size: int = 20
    min_patch_for_product: int = 8                                           # smaller chip-edge fragments are reported, not multiplied in

    def to_json(self) -> dict:
        return json.loads(json.dumps(asdict(self)))


def default_config() -> JobConfig:
    return JobConfig()


def full_config() -> JobConfig:
    return JobConfig(sizes=[20, 40, 80, "chip"], a_depths=[2, 4, 8, 16], b_depths=[4, 8, 12],
                     c_variants=[(4, 0), (4, 4), (4, 8), (8, 0), (8, 4), (8, 8)], seeds=[0], a_extra=[(8, 1)],
                     anchor_depths=[4, 8, 12])


def size_tag(s) -> str:
    return "chip" if s == "chip" else f"n{int(s)}"


@dataclass
class CircuitSpec:
    label: str
    family: str                       # A | B | C | X36
    size: str
    qubits: list[int]                 # physical qubits, region order = classical bit order
    depth: int
    seed: int
    ops: list | None = None
    k: int = 0
    target: str | None = None         # A
    patches: list[list[int]] | None = None   # B: positions (indices into qubits) of each patch
    patch_ids: list[int] | None = None
    dist: dict | None = None          # C: exact output distribution
    qcore_circuit: object = None      # X36
    meta: dict = field(default_factory=dict)
    exact: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- region + patch helpers
def region_of(chip: Chip, s) -> tuple[list[int], int]:
    if s == "chip":
        return chip.region(len(chip.patches)), len(chip.patches)
    return chip.region_for_size(int(s))


def cycles_cz_count(cz_layers) -> float:
    return float(np.mean([len(l) for l in cz_layers])) if cz_layers else 0.0


def colour_cycle_cz(chip: Chip, qubits, allowed=None) -> float:
    """Mean CZ per cycle over the three colours (what a long circuit averages to)."""
    S = set(qubits)
    E = [e for e in chip.colour if e[0] in S and e[1] in S and (allowed is None or e in allowed)]
    return len(E) / 3.0


# ----------------------------------------------------------------------------- build
def build_specs(chip: Chip, cfg: JobConfig, sv=None, verbose: bool = True) -> list[CircuitSpec]:
    """All circuits of the job with their exact references (targets, patch probabilities via `sv`, Clifford+T
    distributions). `sv` = qcore aer backend (statevector); patch probabilities are cached per (patch, depth, seed)."""
    nd = chip.n_device
    specs: list[CircuitSpec] = []
    pcache: dict = {}
    pid = chip.patch_of()
    for s in cfg.sizes:
        reg, npatch = region_of(chip, s)
        tag = size_tag(s)
        E = chip.edges_in(reg)
        n = len(reg)
        base_meta = {"size": tag, "n": n, "n_patches_region": npatch, "region_edges": len(E),
                     "cz_per_cycle_full": colour_cycle_cz(chip, reg)}
        # A: mirrors
        a_list = [(d, sd) for d in cfg.a_depths for sd in cfg.seeds] + [tuple(x) for x in cfg.a_extra]
        for d, sd in a_list:
            cz = L.cz_layers_for(reg, E, chip.colour, d)
            bw = L.haar_brickwork(reg, cz, d, sd, nd)
            P = L.random_pauli_layer(reg, sd, d, nd)
            ops, t = L.haar_mirror(bw, P)
            target = "".join(str(t[q]) for q in reg)
            sp = CircuitSpec(f"A_{tag}_d{d:02d}_s{sd}", "A", tag, reg, d, sd, ops, target=target,
                             meta={**base_meta, "family": "A", "depth": d, "seed": sd, "cycles": 2 * d,
                                   "n_cz_logical_ops": 2 * bw.n_cz(), "cz_per_cycle": bw.n_cz() / d,
                                   "pauli_layer": "".join(P[q] for q in reg)})
            sp.exact = {"target": target, "target_weight": target.count("1")}
            specs.append(sp)
        # B: patch circuits
        pos = {q: i for i, q in enumerate(reg)}
        patch_sets = [p for p in chip.patches[:npatch]]
        intra = {e for e in E if pid[e[0]] == pid[e[1]]}
        for d in cfg.b_depths:
            for sd in cfg.seeds:
                cz = L.cz_layers_for(reg, E, chip.colour, d, allowed=intra)
                bw = L.haar_brickwork(reg, cz, d, sd, nd, tag="patch")
                ops = bw.forward_ops()
                plist = []
                for j, pq in enumerate(patch_sets):
                    key = (tuple(pq), d, sd)
                    if sv is not None and key not in pcache:
                        pcz = L.cz_layers_for(pq, E, chip.colour, d, allowed=intra)
                        pbw = L.haar_brickwork(pq, pcz, d, sd, nd, tag="patch")
                        psi = sv.statevector(L.to_qcore(pbw.forward_ops(), pq, measure=False))
                        p = np.abs(psi) ** 2
                        p /= p.sum()
                        pcache[key] = p
                    plist.append(key)
                n_cut = sum(1 for l in L.cz_layers_for(reg, E, chip.colour, d) for _ in l) - bw.n_cz()
                sp = CircuitSpec(f"B_{tag}_d{d:02d}_s{sd}", "B", tag, reg, d, sd, ops,
                                 patches=[[pos[q] for q in pq] for pq in patch_sets],
                                 patch_ids=[pid[pq[0]] for pq in patch_sets],
                                 meta={**base_meta, "family": "B", "depth": d, "seed": sd, "cycles": d,
                                       "n_cz_logical_ops": bw.n_cz(), "cz_per_cycle": bw.n_cz() / d,
                                       "n_cz_cut": n_cut, "cz_cut_per_cycle": n_cut / d,
                                       "patch_sizes": [len(p) for p in patch_sets]})
                sp._pkeys = plist
                if sv is not None:
                    sp.exact = {"patch_xeb_ideal": [float(len(pcache[k]) * np.dot(pcache[k], pcache[k]) - 1) for k in plist],
                                "patch_sizes": [len(p) for p in patch_sets]}
                specs.append(sp)
        # C: Clifford core + sparse T
        for d, k in cfg.c_variants:
            for sd in cfg.seeds:
                cz = L.cz_layers_for(reg, E, chip.colour, d)
                cb = L.clifford_brickwork(reg, cz, d, sd, nd)
                P = L.random_pauli_layer(reg, sd, d, nd, tag="cliff_pauli")
                tp = L.t_slots(cb, sd, max(8, k))[:k]
                ops = L.clifford_t_mirror(cb, P, tp)
                dist = L.clifford_t_distribution(ops, reg)
                edges_pos = [(pos[a], pos[b]) for a, b in E]
                z, zz = L.distribution_marginals(dist, n, edges_pos)
                sp = CircuitSpec(f"C_{tag}_d{d:02d}_k{k}_s{sd}", "C", tag, reg, d, sd, ops, k=k, dist=dist,
                                 meta={**base_meta, "family": "C", "depth": d, "seed": sd, "k": k, "cycles": 2 * d,
                                       "n_cz_logical_ops": 2 * cb.n_cz(), "cz_per_cycle": cb.n_cz() / d,
                                       "t_slots": [[int(a), int(b)] for a, b in tp]})
                sp.exact = {"dist": dist, "support": len(dist), "sum_p2": float(sum(v * v for v in dist.values())),
                            "z": [float(v) for v in z], "edges_pos": edges_pos, "zz": [float(v) for v in zz],
                            "n_det": int(np.sum(np.abs(z) > 1 - 1e-9)), "n_nontrivial": int(np.sum(np.abs(z) < 1 - 1e-9))}
                if k == 0:
                    sp.exact["forward_only_control"] = L.forward_clifford_nonzero_fraction(cb, edges_pos)
                specs.append(sp)
    # experiment 36 anchor: its own chain circuits (same generator, same seed), laid out by the transpiler like 36
    for d in cfg.anchor_depths:
        rs = make_spec("1d", 20, d, 0)
        c = rs.circuit()
        sp = CircuitSpec(f"X36_chain20_d{d:02d}_s0", "X36", "chain20", list(range(20)), d, 0, None, qcore_circuit=c,
                         meta={"family": "X36", "size": "chain20", "n": 20, "depth": d, "seed": 0, "cycles": d,
                               "n_cz_logical_ops": rs.gate_counts()[1], "cz_per_cycle": rs.gate_counts()[1] / d,
                               "exp36_label": f"chain20_d{d:02d}_s0"})
        if sv is not None:
            psi = sv.statevector(c)
            p = np.abs(psi) ** 2
            p /= p.sum()
            pcache[("X36", d)] = p
            sp._pkeys = [("X36", d)]
            sp.exact = {"xeb_ideal": float(len(p) * np.dot(p, p) - 1)}
        specs.append(sp)
    for sp in specs:
        sp._pcache = pcache
    if verbose:
        fam = {}
        for sp in specs:
            fam[sp.family] = fam.get(sp.family, 0) + 1
        print(f"[{NAME}] built {len(specs)} circuits {fam}; {len(pcache)} exact patch / chain distributions")
    return specs


def to_items(specs: list[CircuitSpec], n_device: int):
    from qcore.hwjob import Item
    items = []
    for sp in specs:
        if sp.family == "X36":
            circ = sp.qcore_circuit
        else:
            circ = L.to_qiskit_full(sp.ops, sp.qubits, n_device, sp.label,
                                    {"exp46_family": sp.family, "exp46_mirror": sp.family in ("A", "C")})
        ex = {k: v for k, v in sp.exact.items() if k not in ("dist",)}
        if sp.family == "C":
            ex["dist"] = sp.exact["dist"]
        meta = dict(sp.meta)
        if sp.family != "X36":
            meta["qubits"] = list(sp.qubits)
        if sp.family == "B":
            meta["patch_positions"] = sp.patches
            meta["patch_ids"] = sp.patch_ids
        it = Item(sp.label, circ, meta=meta, exact=ex)
        it._spec = sp
        items.append(it)
    return items


def item_probs(it, j: int = 0) -> np.ndarray:
    sp = it._spec
    return sp._pcache[sp._pkeys[j]]
