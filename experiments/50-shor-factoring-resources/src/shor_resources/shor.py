"""Shor order finding: gate-level circuits, the verified block tables, and exact / sampled QPE.

Three simulation paths, cross-checked against each other:
  * gate level on a qcore backend (aer / numpy): the whole circuit, H + controlled-U blocks + inverse QFT;
  * "table" path: each controlled-U block is run gate by gate on every basis input by the bit-level
    simulator (exact for permutation circuits); the resulting permutation on x < N (ancillas verified
    clean) drives an exact statevector over (counting register) x (x register) or (one control) x (x);
  * closed-form theory: a^k mod N from number theory and the QPE outcome distribution in closed form.
"""
from __future__ import annotations

import math

import numpy as np
from qcore import Circuit

from .arithmetic import (controlled_modmul, n_work_qubits, nbits, qft_gates, to_circuit, work_layout)
from .bitsim import big_endian_index, pack, run_bits, unpack


# --------------------------------------------------------------------------- block verification / tables
def block_table(a: int, N: int) -> dict:
    """Run the controlled-U_a block (ctrl = qubit 0, work offset 1) on all inputs ctrl in {0,1},
    x in [0, 2^n), ancillas 0. Returns the permutation on x < N and the audit flags."""
    n = nbits(N)
    L = work_layout(n, 1)
    gates = controlled_modmul(a, N, 0, L)
    nq = n_work_qubits(n) + 1
    X = np.tile(np.arange(2 ** n, dtype=np.int64), 2)
    C = np.repeat(np.array([0, 1], dtype=np.int64), 2 ** n)
    out = run_bits(gates, pack(nq, {0: C, L.x: X}))
    xo = unpack(out, L.x)
    anc = out[n + 1:].any(axis=0)                 # any ancilla / acc / K / c0 / flag bit left at 1
    ctrl_out = unpack(out, 0)
    valid = X < N
    expected = np.where(C == 1, (a * X) % N, X)
    ok_x = bool(np.all(xo[valid] == expected[valid]))
    ok_anc = bool(not anc[valid].any())
    ok_ctrl = bool(np.all(ctrl_out == C))
    # exact permutation-matrix check (own numpy): P[a x mod N, x] = 1 on the N-dim x space
    P = np.zeros((N, N), dtype=np.int8)
    P[(a * np.arange(N)) % N, np.arange(N)] = 1
    on = C == 1
    M = np.zeros((N, N), dtype=np.int8)
    M[xo[on & valid], X[on & valid]] = 1
    perm_matrix_equal = bool(np.array_equal(M, P)) and ok_anc and ok_x
    table = xo[on & valid].copy()            # table[x] = U_a x for x < N
    return {"a": a % N, "N": N, "table": table, "ok_x": ok_x, "ok_ancillas_clean": ok_anc, "ok_ctrl": ok_ctrl,
            "perm_matrix_equal": perm_matrix_equal,
            "dirty_outputs_x_ge_N": int(anc[~valid].sum()), "inputs_x_ge_N": int(np.sum(~valid)),
            "gates": gates}


def block_check_on_backend(backend, a: int, N: int, gates=None) -> dict:
    """Gate-level check with phases: H on ctrl and on the x register (uniform superposition over all
    2^{n+1} inputs, including x >= N), run the block on the backend, compare the statevector with the
    bit-level permutation of the same inputs (amplitudes 2^{-(n+1)/2}, zero phase)."""
    n = nbits(N)
    L = work_layout(n, 1)
    nq = n_work_qubits(n) + 1
    gates = gates if gates is not None else controlled_modmul(a, N, 0, L)
    c = Circuit(nq)
    c.h(0)
    for q in L.x:
        c.h(q)
    to_circuit(nq, gates, c)
    psi = backend.statevector(c)
    X = np.tile(np.arange(2 ** n, dtype=np.int64), 2)
    C = np.repeat(np.array([0, 1], dtype=np.int64), 2 ** n)
    idx = big_endian_index(run_bits(gates, pack(nq, {0: C, L.x: X})))
    ref = np.zeros(2 ** nq, dtype=complex)
    ref[idx] = 2 ** (-(n + 1) / 2)
    return {"a": a, "N": N, "qubits": nq, "gates": len(gates), "max_abs_amp_err": float(np.max(np.abs(psi - ref)))}


# --------------------------------------------------------------------------- gate-level full-QFT circuit
def exponent_constants(a: int, N: int, m: int) -> list[int]:
    return [pow(a, 2 ** j, N) for j in range(m)]


def shor_circuit(a: int, N: int, m: int, measure: bool = False) -> Circuit:
    """Full order-finding circuit: m counting qubits (qubit j = bit j, controls U_{a^{2^j}}), the 3n + 3
    work/ancilla qubits, x register initialised to |1>, inverse QFT on the counting register."""
    n = nbits(N)
    nq = m + n_work_qubits(n)
    L = work_layout(n, m)
    c = Circuit(nq, name=f"shor_N{N}_a{a}_m{m}")
    for j in range(m):
        c.h(j)
    c.x(L.x[0])
    for j, cj in enumerate(exponent_constants(a, N, m)):
        to_circuit(nq, controlled_modmul(cj, N, j, L), c)
    for g in qft_gates(tuple(range(m)), inverse=True):
        c.add(g[0], *g[2:], params=g[1])
    if measure:
        for j in range(m):
            c.measure(j)
    return c


def counting_marginal(p: np.ndarray, nq: int, m: int) -> np.ndarray:
    """Marginal distribution of y = sum_j bit_j 2^j over counting qubits 0..m-1 (big-endian full index)."""
    idx = np.arange(p.size, dtype=np.int64)
    y = np.zeros(p.size, dtype=np.int64)
    for j in range(m):
        y |= ((idx >> (nq - 1 - j)) & 1) << j
    return np.bincount(y, weights=p, minlength=2 ** m)


# --------------------------------------------------------------------------- table path (exact)
def work_values(a: int, N: int, m: int, tables: dict[int, np.ndarray]) -> np.ndarray:
    """f(k) = U_{c_{m-1}}^{k_{m-1}} ... U_{c_0}^{k_0} |1>, with every U taken from its verified table."""
    Q = 2 ** m
    k = np.arange(Q, dtype=np.int64)
    w = np.ones(Q, dtype=np.int64)
    for j, cj in enumerate(exponent_constants(a, N, m)):
        sel = ((k >> j) & 1) == 1
        w[sel] = tables[cj][w[sel]]
    return w


def qpe_distribution_from_tables(a: int, N: int, m: int, tables: dict[int, np.ndarray]) -> np.ndarray:
    """Exact P(y) of the full-QFT circuit: state Q^-1/2 sum_k |k>|f(k)>, inverse QFT, measure y."""
    Q = 2 ** m
    w = work_values(a, N, m, tables)
    P = np.zeros(Q)
    for val in np.unique(w):
        ind = (w == val).astype(float)
        P += np.abs(np.fft.fft(ind)) ** 2          # sum_k e^{-2 pi i k y / Q}
    return P / Q ** 2


def qpe_distribution_theory(r: int, m: int) -> np.ndarray:
    """Closed form: P(y) = Q^-2 sum_{b<r} |sum_{j<M_b} e^{-2 pi i (b + j r) y / Q}|^2,
    M_b = #{k < Q : k = b mod r}; the geometric sum is sin^2(pi M r y/Q) / sin^2(pi r y/Q)."""
    Q = 2 ** m
    y = np.arange(Q)
    th = np.pi * r * y / Q
    s = np.sin(th)
    out = np.zeros(Q)
    for b in range(min(r, Q)):
        M = (Q - b + r - 1) // r
        num = np.sin(M * th)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = np.where(np.abs(s) < 1e-12, float(M * M), (num / np.where(np.abs(s) < 1e-12, 1, s)) ** 2)
        out += val
    return out / Q ** 2


# --------------------------------------------------------------------------- semiclassical (one control qubit)
def semiclassical_round_circuit(c_t: int, N: int, omega: float) -> Circuit:
    """One round of the Kitaev / Griffiths-Niu iterative QPE as a qcore circuit (for counting):
    H, controlled-U_{c_t}, P(omega), H, measure, reset on the control qubit 0."""
    n = nbits(N)
    nq = n_work_qubits(n) + 1
    c = Circuit(nq)
    c.h(0)
    to_circuit(nq, controlled_modmul(c_t, N, 0, work_layout(n, 1)), c)
    c.p(omega, 0)
    c.h(0)
    c.measure(0)
    c.reset(0)
    return c


def _round_branches(psi: np.ndarray, perm: np.ndarray, omega: float):
    phi = np.zeros_like(psi)
    phi[perm] = psi                        # controlled-U on the |1> branch of the control
    e = np.exp(1j * omega) * phi
    return 0.5 * (psi + e), 0.5 * (psi - e)   # unnormalised work states for outcomes 0 / 1


def semiclassical_sample(a: int, N: int, m: int, tables: dict[int, np.ndarray], shots: int,
                         rng: np.random.Generator) -> np.ndarray:
    """Sequential measurement with classical feed-forward (own numpy statevector over the x register,
    each controlled-U from its verified gate-level table). Round k uses U^{2^{m-1-k}}, the phase
    correction omega_k = -2 pi (y mod 2^k) / 2^{k+1} from the bits already measured, and yields y_k."""
    consts = exponent_constants(a, N, m)
    out = np.zeros(shots, dtype=np.int64)
    for s in range(shots):
        psi = np.zeros(N, dtype=complex)
        psi[1] = 1.0
        y = 0
        for k in range(m):
            omega = -2 * np.pi * y / 2 ** (k + 1)
            b0, b1 = _round_branches(psi, tables[consts[m - 1 - k]], omega)
            p1 = float(np.vdot(b1, b1).real)
            bit = 1 if rng.random() < p1 else 0
            psi = (b1 / math.sqrt(p1)) if bit else (b0 / math.sqrt(1 - p1))
            y |= bit << k
        out[s] = y
    return out


def semiclassical_exact(a: int, N: int, m: int, tables: dict[int, np.ndarray]) -> np.ndarray:
    """Exact outcome distribution of the semiclassical procedure by enumerating all 2^m branches."""
    consts = exponent_constants(a, N, m)
    Q = 2 ** m
    P = np.zeros(Q)
    psi0 = np.zeros(N, dtype=complex)
    psi0[1] = 1.0
    stack = [(psi0, 0, 0)]                 # (unnormalised state, y so far, round)
    while stack:
        psi, y, k = stack.pop()
        if k == m:
            P[y] = float(np.vdot(psi, psi).real)
            continue
        b0, b1 = _round_branches(psi, tables[consts[m - 1 - k]], -2 * np.pi * y / 2 ** (k + 1))
        stack.append((b0, y, k + 1))
        stack.append((b1, y | (1 << k), k + 1))
    return P


# --------------------------------------------------------------------------- post-processing metrics
def success_metrics(P: np.ndarray, d: np.ndarray, a: int, N: int, r: int) -> dict:
    """Exact success probabilities of the classical post-processing under outcome distribution P."""
    from .numtheory import completed_order, factor_from_candidate
    n = nbits(N)
    uniq = np.unique(d)
    pd = {int(v): float(P[d == v].sum()) for v in uniq}
    p_r = pd.get(r, 0.0)
    verified = sum(p for v, p in pd.items() if pow(a, v, N) == 1)
    completed = sum(p for v, p in pd.items() if completed_order(a, N, v, n) == r)
    lcm2 = sum(p1 * p2 for v1, p1 in pd.items() for v2, p2 in pd.items() if math.lcm(v1, v2) == r)
    fac1 = sum(p for v, p in pd.items() if factor_from_candidate(a, N, v))
    return {"p_order_one_run": p_r, "p_verified_multiple": verified, "p_order_cf_plus_small_multiples": completed,
            "p_order_lcm_two_runs": lcm2, "p_factor_one_run": fac1}


def success_indicators(ys: np.ndarray, d: np.ndarray, a: int, N: int, r: int) -> dict[str, np.ndarray]:
    """Per-shot 0/1 indicators of the same events for sampled outcomes (two-run lcm on consecutive pairs)."""
    from .numtheory import completed_order, factor_from_candidate
    n = nbits(N)
    dd = d[ys]
    cache_c = {int(v): completed_order(a, N, int(v), n) == r for v in np.unique(dd)}
    cache_f = {int(v): factor_from_candidate(a, N, int(v)) for v in np.unique(dd)}
    pairs = dd[: (len(dd) // 2) * 2].reshape(-1, 2)
    return {"p_order_one_run": (dd == r).astype(float),
            "p_order_cf_plus_small_multiples": np.array([cache_c[int(v)] for v in dd], float),
            "p_order_lcm_two_runs": np.array([math.lcm(int(u), int(v)) == r for u, v in pairs], float),
            "p_factor_one_run": np.array([cache_f[int(v)] for v in dd], float)}
