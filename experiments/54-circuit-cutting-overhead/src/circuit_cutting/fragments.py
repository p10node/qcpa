"""Fragment simulation.

`Fragment` is our own numpy branch-tree simulator for one fragment program and *all* assignments of local ops to
its cut slots (qcore has no way to continue a simulation from an intermediate state or to branch on a mid-circuit
measurement outcome with a sign, which is what enumerating 5^k sub-experiments needs). The state after a prefix of
slot choices is a batch of unnormalised pure branches with signs; a Z measurement splits each branch into its P₀
and P₁ parts (sign ±). Prefixes are shared, so all 5^k patterns cost Σ_d 5^d segment applications. At every leaf
(a complete pattern) it records the exact signed moments ⟨s·f⟩ and unsigned moments ⟨f⟩ of the requested Z
monomials f, and — for sampling requests — draws Born samples (s, x) from the same distribution.

`aer_fragment_samples` is the device route: the pattern's fragment is built as a qcore circuit (each mid-circuit
Z measurement deferred onto a fresh ancilla through a CX, read at the end, because qcore's `run` contract is
terminal-measurement only) and sampled with `get_backend("aer").run`. Both routes draw from the same distribution;
tests and README §5.7 check that they agree."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from qcore import Circuit
from qcore.ir import Gate, gate_matrix

from .circuits import DIAG_GATES, CutProblem
from .qpd import LocalOp


def bits_table(m: int) -> np.ndarray:
    """B[q, x] = bit of qubit q in basis index x (big-endian: qubit 0 is the most significant)."""
    x = np.arange(2 ** m)
    return ((x[None, :] >> (m - 1 - np.arange(m))[:, None]) & 1).astype(np.int8)


def _diag_of(g: Gate, B: np.ndarray) -> np.ndarray:
    d = np.diag(gate_matrix(g))
    if len(g.qubits) == 1:
        return d[B[g.qubits[0]]]
    a, b = g.qubits
    return d[2 * B[a] + B[b]]


def _apply_1q(psi: np.ndarray, q: int, U: np.ndarray, m: int) -> np.ndarray:
    nb = psi.shape[0]
    v = psi.reshape(nb, 2 ** q, 2, 2 ** (m - q - 1))
    out = np.empty_like(v)
    a0, a1 = v[:, :, 0, :], v[:, :, 1, :]
    out[:, :, 0, :] = U[0, 0] * a0 + U[0, 1] * a1
    out[:, :, 1, :] = U[1, 0] * a0 + U[1, 1] * a1
    return out.reshape(nb, -1)


def _apply_2q(psi: np.ndarray, q1: int, q2: int, U: np.ndarray, m: int) -> np.ndarray:
    nb = psi.shape[0]
    t = psi.reshape([nb] + [2] * m)
    U4 = U.reshape(2, 2, 2, 2)
    t = np.tensordot(U4, t, axes=([2, 3], [1 + q1, 1 + q2]))      # -> (o1, o2, nb, rest...)
    t = np.moveaxis(t, [0, 1], [1 + q1, 1 + q2])
    return t.reshape(nb, -1)


def compile_segment(gates: list[Gate], m: int, B: np.ndarray) -> list[tuple]:
    """Merge consecutive diagonal gates into one phase vector; keep the rest as dense 1q/2q ops."""
    ops: list[tuple] = []
    for g in gates:
        if g.name in DIAG_GATES:
            d = _diag_of(g, B)
            if ops and ops[-1][0] == "diag":
                ops[-1] = ("diag", ops[-1][1] * d)
            else:
                ops.append(("diag", d.astype(complex)))
        elif len(g.qubits) == 1:
            ops.append(("u1", g.qubits[0], gate_matrix(g)))
        else:
            ops.append(("u2", g.qubits[0], g.qubits[1], gate_matrix(g)))
    return _merge_1q_runs(ops, m)


def _merge_1q_runs(ops: list[tuple], m: int) -> list[tuple]:
    """Replace each run of ≥ 2 dense one-qubit gates by one Kronecker layer A ⊗ B (A on the first m//2 qubits,
    B on the rest; gates on the same qubit are multiplied in order), applied as two small matmuls."""
    out, run = [], []

    def flush():
        if len(run) < 2 or m < 2:
            out.extend(run)
        else:
            U = [np.eye(2, dtype=complex) for _ in range(m)]
            for _, q, G in run:
                U[q] = G @ U[q]
            h1 = m // 2
            A = np.array([[1.0 + 0j]]); Bm = np.array([[1.0 + 0j]])
            for q in range(h1):
                A = np.kron(A, U[q])
            for q in range(h1, m):
                Bm = np.kron(Bm, U[q])
            out.append(("kron", A, Bm, h1))
        run.clear()

    for op in ops:
        if op[0] == "u1":
            run.append(op)
        else:
            flush(); out.append(op)
    flush()
    return out


def apply_ops(psi: np.ndarray, ops: list[tuple], m: int) -> np.ndarray:
    for op in ops:
        if op[0] == "diag":
            psi = psi * op[1][None, :]
        elif op[0] == "kron":
            nb = psi.shape[0]
            X = psi.reshape(nb, 2 ** op[3], 2 ** (m - op[3]))
            psi = np.matmul(np.matmul(op[1], X), op[2].T).reshape(nb, -1)
        elif op[0] == "u1":
            psi = _apply_1q(psi, op[1], op[2], m)
        else:
            psi = _apply_2q(psi, op[1], op[2], op[3], m)
    return psi


def apply_local_op(psi: np.ndarray, signs: np.ndarray, op: LocalOp, q: int, m: int, B: np.ndarray):
    U = op.unitary()
    if not np.allclose(U, np.eye(2)):
        if abs(U[0, 1]) < 1e-15 and abs(U[1, 0]) < 1e-15:
            psi = psi * np.diag(U)[B[q]][None, :]
        else:
            psi = _apply_1q(psi, q, U, m)
    if op.measure:
        keep0 = (B[q] == 0)[None, :]
        psi = np.concatenate([psi * keep0, psi * ~keep0], axis=0)
        signs = np.concatenate([signs, -signs])
    return psi, signs


@dataclass
class SampleRequest:
    """Shots to draw: groups[pattern] = draw indices that use this pattern; each draw gets S shots. Results:
    aS[d, f] = mean over the draw's shots of s·f(x), aU[d, f] = mean of f(x) (sign dropped)."""
    groups: dict[int, np.ndarray]
    n_draws: int
    S: int
    nF: int
    rng: np.random.Generator
    aS: np.ndarray = field(init=False)
    aU: np.ndarray = field(init=False)

    def __post_init__(self):
        self.aS = np.zeros((self.n_draws, self.nF))
        self.aU = np.zeros((self.n_draws, self.nF))


@dataclass
class ExhaustiveRequest:
    """Every pattern gets R × S shots (R independent repetitions of 'run every sub-experiment S times').
    Results: aS[p, r, f] = mean over the S shots of s·f(x)."""
    R: int
    S: int
    n_patterns: int
    nF: int
    rng: np.random.Generator
    aS: np.ndarray = field(init=False)

    def __post_init__(self):
        self.aS = np.zeros((self.n_patterns, self.R, self.nF))


class Fragment:
    def __init__(self, prob: CutProblem, side: str, monos: list[tuple[int, ...]]):
        """monos: Z monomials on *local* qubits to record (index 0 must be the identity ())."""
        assert monos and monos[0] == ()
        self.side = side
        self.m = m = prob.sizes[side]
        self.B = bits_table(m)
        Z = 1 - 2 * self.B.astype(np.float64)
        self.F = np.ones((len(monos), 2 ** m))
        for i, mono in enumerate(monos):
            for q in mono:
                self.F[i] *= Z[q]
        self.monos = monos
        self.nF = len(monos)
        obs_local = list(prob.observed[side].values())
        self.zsum = Z[obs_local].sum(0) if obs_local else np.zeros(2 ** m)
        segs, cur, slots = [], [], []
        for item in prob.progs[side]:
            if item[0] == "gate":
                cur.append(item[1])
            else:
                segs.append(cur); cur = []
                slots.append((item[1], item[2]))
        segs.append(cur)
        assert [j for j, _ in slots] == list(range(prob.k)), "cut slots must appear in cut order"
        self.slots = slots
        self.segments = [compile_segment(s, m, self.B) for s in segs]
        self.ops = [q.left_ops if side == "L" else q.right_ops for q in prob.qpds]
        self.radices = [len(o) for o in self.ops]
        self.n_patterns = int(np.prod(self.radices)) if self.radices else 1
        self.strides = [int(np.prod(self.radices[j + 1:])) for j in range(len(self.radices))]
        self.gate_lists = segs

    # ---------------------------------------------------------------------------------------------- traversal
    def run(self, requests: list | None = None, moments: bool = True) -> dict:
        """Visit every pattern; return exact moments (signed mS, unsigned mU per monomial; u1, u2 of the sum of
        observed z) and fill the requests' sample arrays. Visiting order is fixed, so seeded requests reproduce."""
        if requests is None:
            requests = []
        elif not isinstance(requests, (list, tuple)):
            requests = [requests]
        k = len(self.slots)
        P = self.n_patterns
        out = {"mS": np.zeros((P, self.nF)), "mU": np.zeros((P, self.nF)), "u1": np.zeros(P), "u2": np.zeros(P),
               "norm": np.zeros(P)}
        t0 = time.perf_counter()
        psi = np.zeros((1, 2 ** self.m), dtype=complex); psi[0, 0] = 1.0
        psi = apply_ops(psi, self.segments[0], self.m)
        signs = np.ones(1)
        zs2 = self.zsum ** 2
        dim = 2 ** self.m

        def leaf(flat, psi, signs):
            pr = (psi.real ** 2 + psi.imag ** 2)
            Pp = pr[signs > 0].sum(0)
            Pm = pr[signs < 0].sum(0) if (signs < 0).any() else np.zeros(dim)
            D, U = Pp - Pm, Pp + Pm
            if moments:
                out["mS"][flat] = self.F @ D
                out["mU"][flat] = self.F @ U
                out["u1"][flat] = self.zsum @ U
                out["u2"][flat] = zs2 @ U
                out["norm"][flat] = U.sum()
            cdf = None
            for rq in requests:
                if isinstance(rq, ExhaustiveRequest):
                    n_draw, S, rows = rq.R, rq.S, None
                else:
                    rows = rq.groups.get(flat)
                    if rows is None:
                        continue
                    n_draw, S = len(rows), rq.S
                if cdf is None:
                    cdf = np.cumsum(np.concatenate([Pp, Pm]))
                u = rq.rng.random(n_draw * S) * cdf[-1]
                idx = np.minimum(np.searchsorted(cdf, u, side="right"), 2 * dim - 1)
                s = np.where(idx < dim, 1.0, -1.0)
                vals = self.F[:, idx % dim]                                  # (nF, n·S)
                sv = (vals * s).reshape(self.nF, n_draw, S).mean(-1).T
                if rows is None:
                    rq.aS[flat] = sv
                else:
                    rq.aS[rows] = sv
                    rq.aU[rows] = vals.reshape(self.nF, n_draw, S).mean(-1).T

        def rec(level, psi, signs, flat):
            if level == k:
                leaf(flat, psi, signs)
                return
            j, q = self.slots[level]
            for o, op in enumerate(self.ops[j]):
                p2, s2 = apply_local_op(psi, signs, op, q, self.m, self.B)
                p2 = apply_ops(p2, self.segments[level + 1], self.m)
                rec(level + 1, p2, s2, flat + o * self.strides[level])

        rec(0, psi, signs, 0)
        out["time_s"] = time.perf_counter() - t0
        return out

    # ---------------------------------------------------------------------------------------------- device route
    def pattern_of(self, flat: int) -> list[int]:
        return [(flat // s) % r for s, r in zip(self.strides, self.radices)]

    def deferred_circuit(self, flat: int) -> tuple[Circuit, int]:
        """The fragment for one pattern as a qcore circuit; mid-circuit Z measurements deferred to ancillas
        m, m+1, … via CX (deferred-measurement principle). Returns (circuit, number of ancillas)."""
        pat = self.pattern_of(flat)
        n_anc = sum(1 for j, o in enumerate(pat) if self.ops[j][o].measure)
        c = Circuit(self.m + n_anc, name=f"frag{self.side}_{flat}")
        anc = self.m
        for lvl, gates in enumerate(self.gate_lists):
            for g in gates:
                c.add(g.name, *g.qubits, params=g.params)
            if lvl < len(self.slots):
                j, q = self.slots[lvl]
                op = self.ops[j][pat[lvl]]
                c.compose(op.circuit, [q])
                if op.measure:
                    c.cx(q, anc); anc += 1
        return c.measure_all(), n_anc

    def aer_samples(self, backend_for, req: SampleRequest) -> dict:
        """Fill `req` by running each requested pattern's deferred circuit with len(draws)·S shots on
        `backend_for(pattern)` (a qcore backend; one seed per sub-experiment so that different circuits do not share
        a random stream). Aggregated counts are expanded to a per-shot list and shuffled with the request's RNG
        before being assigned to draws (shots of one circuit are exchangeable). Returns wall-clock and sizes."""
        t0 = time.perf_counter()
        max_q = 0
        for flat in sorted(req.groups):
            rows = req.groups[flat]
            c, n_anc = self.deferred_circuit(flat)
            max_q = max(max_q, c.n_qubits)
            nshot = len(rows) * req.S
            res = backend_for(flat).run(c, shots=nshot)
            keys = list(res.counts)
            reps = np.array([res.counts[k] for k in keys])
            xs = np.array([int(k[:self.m], 2) for k in keys])
            par = np.array([k[self.m:].count("1") % 2 for k in keys])
            order = req.rng.permutation(nshot)
            x = np.repeat(xs, reps)[order]
            s = np.where(np.repeat(par, reps)[order] == 0, 1.0, -1.0)
            vals = self.F[:, x]
            req.aS[rows] = (vals * s).reshape(self.nF, len(rows), req.S).mean(-1).T
            req.aU[rows] = vals.reshape(self.nF, len(rows), req.S).mean(-1).T
        return {"time_s": time.perf_counter() - t0, "circuits": len(req.groups), "max_qubits_deferred": max_q}
