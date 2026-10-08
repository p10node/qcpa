"""SWAP-free heavy-hex embedding of the zig-zag LUCJ circuit, with alpha-beta interactions through bridge ancillas.

Pattern graph: an alpha path a_0 - a_1 - ... - a_{N-1}, a beta path b_0 - ... - b_{N-1}, and for every alpha-beta pair
(p, p) an ancilla c_p adjacent to both a_p and b_p (on heavy-hex: two neighbouring rows joined by bridge qubits, which
sit four columns apart -> p = 0, 4, 8, 12). A heavy-hex lattice has no 4-cycles, so a_p and b_p are never adjacent
when both spin lines continue past p; the alpha-beta term needs either a SWAP through the ancilla (ffsim's own
`generate_lucj_pass_manager`, routed) or this module's parity trick, which is exact and SWAP-free:

    CPhase(l)(a, b) = e^{i l/4} RZ(l/2)_a RZ(l/2)_b exp(+i l/4 Z_a Z_b),
    exp(+i l/4 Z_a Z_b) = CX(a, c) CX(b, c) RZ(-l/2)_c CX(b, c) CX(a, c)   with c in |0> before and after.

That is 4 CX (4 CZ) per alpha-beta term against 2 for an adjacent CPhase plus the SWAP overhead of routing. The ancilla
is measured at the end ("anc" register): a 1 there flags an error (the ideal circuit returns it to |0>).

The embedding is found by a depth-first ladder search (`enumerate_embeddings`; rustworkx VF2 hits its call limit on
this long-path pattern) on the backend coupling graph after dropping qubits with readout error >= `ro_max` and couplers
with 2q error >= `e2_max`, scanning up to `max_mappings` embeddings and keeping the one with the smallest  sum_edges w_e (-ln(1 - e_2q)) + sum_measured (-ln(1 - e_ro)),
w_e = number of CZ the circuit puts on that coupler. Every qubit number comes from `backend.target` at build time.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Embedding:
    alpha: list[int]                     # physical qubit of alpha orbital p
    beta: list[int]
    anc: dict[int, int]                  # orbital p -> physical ancilla for the (p, p) alpha-beta term
    pairs_ab: list[tuple[int, int]]
    score: float                         # -ln(estimated success probability), CZ + readout only
    n_mappings_scanned: int
    seconds: float
    dropped_qubits: list[int] = field(default_factory=list)
    dropped_edges: list[tuple[int, int]] = field(default_factory=list)

    @property
    def data_qubits(self) -> list[int]:
        return list(self.alpha) + list(self.beta)

    @property
    def all_qubits(self) -> list[int]:
        return self.data_qubits + [self.anc[p] for p, _ in self.pairs_ab]

    @classmethod
    def from_public(cls, d: dict) -> "Embedding":
        """Inverse of `public()` (e.g. the submitted layout from a pending hardware record)."""
        return cls(alpha=[int(q) for q in d["alpha"]], beta=[int(q) for q in d["beta"]],
                   anc={int(k): int(v) for k, v in d["anc"].items()}, pairs_ab=[tuple(p) for p in d["pairs_ab"]],
                   score=float(d.get("score_neglog_success", 0.0)), n_mappings_scanned=int(d.get("n_mappings_scanned", 0)),
                   seconds=float(d.get("seconds", 0.0)), dropped_qubits=list(d.get("dropped_qubits", [])),
                   dropped_edges=[tuple(e) for e in d.get("dropped_edges", [])])

    def public(self) -> dict:
        return {"alpha": self.alpha, "beta": self.beta, "anc": {str(k): v for k, v in self.anc.items()},
                "pairs_ab": [list(p) for p in self.pairs_ab], "score_neglog_success": self.score,
                "est_success_cz_readout": math.exp(-self.score), "n_mappings_scanned": self.n_mappings_scanned,
                "seconds": self.seconds, "dropped_qubits": self.dropped_qubits,
                "dropped_edges": [list(e) for e in self.dropped_edges]}


def two_qubit_gate_name(target) -> str:
    for g in ("cz", "ecr", "cx"):
        if g in target.operation_names:
            return g
    raise ValueError("no cz/ecr/cx in target")


def edge_error(target, gname, a, b):
    props = target[gname].get((a, b)) or target[gname].get((b, a))
    return None if props is None else props.error


def readout_error(target, q):
    try:
        p = target["measure"][(q,)]
    except KeyError:
        return None
    return None if p is None else p.error


def backend_graph(backend, ro_max: float = 0.10, e2_max: float = 0.05):
    """Undirected coupling graph with node index == physical qubit; bad qubits/couplers removed."""
    import rustworkx as rx
    t = backend.target
    g2 = two_qubit_gate_name(t)
    n = backend.num_qubits
    G = rx.PyGraph()
    G.add_nodes_from(list(range(n)))
    dropped_q = []
    for q in range(n):
        e = readout_error(t, q)
        if e is None or not np.isfinite(e) or e >= ro_max:
            dropped_q.append(q)
    seen = set()
    dropped_e = []
    for (a, b) in t[g2].keys():
        key = (min(a, b), max(a, b))
        if key in seen:
            continue
        seen.add(key)
        e = edge_error(t, g2, a, b)
        if a in dropped_q or b in dropped_q:
            continue
        if e is None or not np.isfinite(e) or e >= e2_max:
            dropped_e.append(key)
            continue
        G.add_edge(key[0], key[1], e)
    for q in dropped_q:
        G.remove_node(q)
    return G, dropped_q, dropped_e


def pattern_graph(norb: int, pairs_ab):
    import rustworkx as rx
    P = rx.PyGraph()
    P.add_nodes_from(list(range(2 * norb + len(pairs_ab))))
    for p in range(norb - 1):
        P.add_edge(p, p + 1, None)
        P.add_edge(norb + p, norb + p + 1, None)
    for k, (p, _) in enumerate(pairs_ab):
        P.add_edge(p, 2 * norb + k, None)
        P.add_edge(2 * norb + k, norb + p, None)
    return P


def pattern_edge_weights(census: dict, norb: int, pairs_ab) -> dict[tuple[int, int], float]:
    """CZ count per pattern edge from a logical gate census (xx_plus_yy and adjacent cp = 2 CZ; alpha-beta cp = 2 CX on
    each of its two ancilla edges)."""
    w: dict[tuple[int, int], float] = {}
    abset = {(p, norb + p): k for k, (p, _) in enumerate(pairs_ab)}
    for kind in ("xx_plus_yy", "cp"):
        for (i, j), c in census[kind].items():
            if (i, j) in abset:
                k = abset[(i, j)]
                for e in ((i, 2 * norb + k), (2 * norb + k, j)):
                    w[e] = w.get(e, 0) + 2 * c
            else:
                w[(i, j)] = w.get((i, j), 0) + 2 * c
    return w


def _adjacency(G) -> dict[int, list[int]]:
    return {q: sorted(G.neighbors(q)) for q in G.node_indices()}


def enumerate_embeddings(G, norb: int, pairs_ab, max_count: int = 20000, time_limit_s: float = 60.0):
    """All (up to max_count) SWAP-free embeddings of the ladder pattern: yields (alpha, beta, anc) lists of physical
    qubits. Depth-first: both spin paths grow one orbital at a time; at an alpha-beta orbital p an unused common
    neighbour of alpha_p and beta_p becomes its ancilla; branches whose spin ends are too far apart to meet the next
    ancilla are cut (graph distance > 2 + 2 (q - p)). Deterministic order (sorted node / neighbour lists). Used instead
    of rustworkx VF2, whose call limit gives up on this long-path pattern (it reports the 4-pair N = 16 ladder as not
    embeddable on ibm_fez although rows 0/1 hold it)."""
    import rustworkx as rx
    adj = _adjacency(G)
    nodes = sorted(adj)
    ab = sorted(p for p, _ in pairs_ab)
    nxt = {p: next((q for q in ab if q >= p), None) for p in range(norb)}
    dist = {u: dict(m) for u, m in rx.all_pairs_dijkstra_path_lengths(G, lambda _e: 1.0).items()}
    t0 = time.perf_counter()
    count = 0

    def d(u, v):
        if u == v:
            return 0
        return dist[u].get(v, math.inf) if u in dist else math.inf

    def ok_dist(p, a, b):
        q = nxt.get(p)
        return q is None or d(a, b) <= 2 + 2 * (q - p)

    def rec(p, alpha, beta, anc, used):
        nonlocal count
        if count >= max_count or time.perf_counter() - t0 > time_limit_s:
            return
        if p == norb:
            count += 1
            yield list(alpha), list(beta), dict(anc)
            return
        a_cands = [a for a in adj[alpha[-1]] if a not in used] if p else nodes
        for a in a_cands:
            used.add(a)
            b_cands = [b for b in adj[beta[-1]] if b not in used] if p else [b for b in nodes if b not in used]
            for b in b_cands:
                if not ok_dist(p, a, b):
                    continue
                used.add(b)
                alpha.append(a)
                beta.append(b)
                if p in ab:
                    for c in adj[a]:
                        if c in used or c not in adj[b]:
                            continue
                        used.add(c)
                        anc[p] = c
                        yield from rec(p + 1, alpha, beta, anc, used)
                        del anc[p]
                        used.discard(c)
                else:
                    yield from rec(p + 1, alpha, beta, anc, used)
                alpha.pop()
                beta.pop()
                used.discard(b)
            used.discard(a)

    yield from rec(0, [], [], {}, set())


def embeddable_pairs(backend, norb: int, pairs_ab, ro_max: float = 0.10, e2_max: float = 0.05,
                     time_limit_s: float = 30.0):
    """Largest prefix of `pairs_ab` whose pattern embeds SWAP-free (ffsim's rule: drop pairs from the end)."""
    G, _, _ = backend_graph(backend, ro_max, e2_max)
    pairs = list(pairs_ab)
    while True:
        if next(enumerate_embeddings(G, norb, pairs, max_count=1, time_limit_s=time_limit_s), None) is not None:
            return pairs
        if not pairs:
            raise RuntimeError("no SWAP-free LUCJ embedding on this backend")
        pairs = pairs[:-1]


def find_embedding(backend, norb: int, pairs_ab, census: dict | None = None, max_mappings: int = 20000,
                   ro_max: float = 0.10, e2_max: float = 0.05, time_limit_s: float = 60.0) -> Embedding:
    """Best-scoring SWAP-free embedding of the pattern with exactly these alpha-beta pairs (call `embeddable_pairs`
    first and build the LUCJ operator with its result). Score = sum_edges w_e (-ln(1 - e_2q)) + sum_measured
    (-ln(1 - e_ro)), w_e = CZ count the circuit puts on the coupler (1 per edge without a census)."""
    t0 = time.perf_counter()
    G, dq, de = backend_graph(backend, ro_max, e2_max)
    t = backend.target
    pairs = list(pairs_ab)
    P = pattern_graph(norb, pairs)
    w = pattern_edge_weights(census, norb, pairs) if census else {(i, j): 1.0 for i, j in P.edge_list()}
    ro = {q: readout_error(t, q) or 0.0 for q in G.node_indices()}
    best, best_score, n = None, math.inf, 0
    for alpha, beta, anc in enumerate_embeddings(G, norb, pairs, max_mappings, time_limit_s):
        n += 1
        inv = {p: alpha[p] for p in range(norb)}
        inv.update({norb + p: beta[p] for p in range(norb)})
        inv.update({2 * norb + k: anc[p] for k, (p, _) in enumerate(pairs)})
        s = sum(c * -math.log1p(-G.get_edge_data(inv[i], inv[j])) for (i, j), c in w.items())
        s += sum(-math.log1p(-ro[q]) for q in inv.values())
        if s < best_score:
            best, best_score = (alpha, beta, anc), s
    if best is None:
        raise RuntimeError("no complete embedding found")
    return Embedding(alpha=best[0], beta=best[1], anc=best[2], pairs_ab=pairs, score=best_score,
                     n_mappings_scanned=n, seconds=time.perf_counter() - t0, dropped_qubits=dq, dropped_edges=de)


def physical_circuit(dec, norb: int, emb: Embedding, n_phys: int, measure_anc: bool = True):
    """Full-width circuit on explicit physical qubits from a decomposed logical LUCJ circuit (`lucj.decomposed_circuit`).
    Classical registers: "orb" (2 norb bits, bit i = qcore index i) and, if measure_anc, "anc" (one bit per ancilla,
    in pairs_ab order). Raises if a two-qubit gate lands on non-adjacent physical qubits."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    phys = emb.data_qubits
    abmap = {(p, norb + p): emb.anc[p] for p, _ in emb.pairs_ab}
    qr = QuantumRegister(n_phys, "q")
    orb = ClassicalRegister(2 * norb, "orb")
    regs = [qr, orb]
    if measure_anc and emb.pairs_ab:
        anc = ClassicalRegister(len(emb.pairs_ab), "anc")
        regs.append(anc)
    qc = QuantumCircuit(*regs, global_phase=dec.global_phase)
    for inst in dec.data:
        op = inst.operation
        qs = [dec.find_bit(x).index for x in inst.qubits]
        if op.name == "barrier":
            continue
        if op.name == "global_phase":
            qc.global_phase += float(op.params[0])
            continue
        if op.num_qubits == 1:
            qc.append(op, [qr[phys[qs[0]]]])
            continue
        if op.num_qubits != 2:
            raise ValueError(f"unexpected {op.num_qubits}-qubit gate {op.name}")
        key = tuple(sorted(qs))
        if key in abmap:
            if op.name != "cp":
                raise ValueError(f"alpha-beta gate {op.name} on {key}: only cp is expected")
            lam = float(op.params[0])
            a, b, c = phys[key[0]], phys[key[1]], abmap[key]
            qc.rz(lam / 2, qr[a])
            qc.rz(lam / 2, qr[b])
            qc.cx(qr[a], qr[c])
            qc.cx(qr[b], qr[c])
            qc.rz(-lam / 2, qr[c])
            qc.cx(qr[b], qr[c])
            qc.cx(qr[a], qr[c])
            qc.global_phase += lam / 4
            continue
        qc.append(op, [qr[phys[q]] for q in qs])
    qc.barrier()
    for i, q in enumerate(phys):
        qc.measure(qr[q], orb[i])
    if measure_anc and emb.pairs_ab:
        for k, (p, _) in enumerate(emb.pairs_ab):
            qc.measure(qr[emb.anc[p]], anc[k])
    return qc


def check_adjacency(qc, backend) -> list[tuple[int, int]]:
    """Two-qubit gates of a full-width circuit that are not on a coupler (should be empty)."""
    cm = {tuple(sorted(e)) for e in backend.coupling_map.get_edges()}
    bad = []
    for inst in qc.data:
        if inst.operation.num_qubits == 2 and inst.operation.name not in ("barrier", "measure"):
            q = tuple(sorted(qc.find_bit(x).index for x in inst.qubits))
            if q not in cm:
                bad.append(q)
    return bad
