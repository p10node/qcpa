"""Encoding tests: the reversible arithmetic against brute force, gate counts against the closed form."""
import itertools
import math

import numpy as np
import pytest
from qcore import Circuit, get_backend

from shor_resources.arithmetic import (block_count_model, controlled_modmul, cuccaro_add, modadd_const, n_work_qubits,
                                       qft_gates, to_circuit, work_layout)
from shor_resources.bitsim import count_gates, pack, run_bits, unpack
from shor_resources.numtheory import coprime_bases, random_semiprime
from shor_resources.shor import block_check_on_backend, block_table


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_cuccaro_adder_exhaustive(n):
    a, b = tuple(range(n)), tuple(range(n, 2 * n))
    c0, z = 2 * n, 2 * n + 1
    g = cuccaro_add(a, b, c0, z)
    A, B, Z = (v.ravel() for v in np.meshgrid(np.arange(2 ** n), np.arange(2 ** n), [0, 1], indexing="ij"))
    out = run_bits(g, pack(2 * n + 2, {a: A, b: B, z: Z}))
    assert np.all(unpack(out, b) == (A + B) % 2 ** n)
    assert np.all(unpack(out, a) == A) and not out[c0].any()
    assert np.all(unpack(out, z) == Z ^ ((A + B) >> n))
    cnt = count_gates(g, 2 * n + 2)
    assert cnt["ccx"] == 2 * n and cnt["cx"] == 4 * n + 1


@pytest.mark.parametrize("N", [15, 21])
def test_modular_adder_exhaustive(N):
    n = N.bit_length()
    L = work_layout(n, 2)              # qubits 0, 1 = the two controls
    nq = 2 + n_work_qubits(n)
    for k in range(1, N):
        g = modadd_const(k, N, (0, 1), L)
        acc, c1, c2 = (v.ravel() for v in np.meshgrid(np.arange(N), [0, 1], [0, 1], indexing="ij"))
        out = run_bits(g, pack(nq, {L.acc: acc, 0: c1, 1: c2}))
        expect = np.where((c1 & c2) == 1, (acc + k) % N, acc)
        assert np.all(unpack(out, L.acc) == expect)
        assert not out[[*L.K, L.c0, L.flag, *L.x]].any()


@pytest.mark.parametrize("N", [15, 21, 33, 35])
def test_every_block_equals_permutation_matrix(N):
    for c in [1] + coprime_bases(N):
        b = block_table(c, N)
        assert b["perm_matrix_equal"] and b["ok_ctrl"] and b["ok_ancillas_clean"], c
        assert np.array_equal(b["table"], (c * np.arange(N)) % N)


def test_count_model_matches_built_gate_lists():
    rng = np.random.default_rng(1)
    cases = [(c, N) for N in (15, 21, 35) for c in coprime_bases(N)]
    for n in (9, 12):
        N = random_semiprime(n, rng)
        cases.append((next(a for a in range(3, N) if math.gcd(a, N) == 1), N))
    for c, N in cases:
        n = N.bit_length()
        cnt = count_gates(controlled_modmul(c, N, 0, work_layout(n, 1)), n_work_qubits(n) + 1, with_depth=False)
        model = block_count_model(c, N)
        assert all(cnt[k] == model[k] for k in ("ccx", "cswap", "cx", "x")), (c, N)


def test_depth_counter_matches_qcore():
    n = 4
    g = controlled_modmul(7, 15, 0, work_layout(n, 1))
    c = to_circuit(n_work_qubits(n) + 1, g)
    cnt = count_gates(g, c.n_qubits)
    assert cnt["depth"] == c.depth and cnt["gates"] == len(c)
    assert cnt["toffoli"] == c.count_ops()["ccx"] + c.count_ops()["cswap"]


def test_block_phases_on_numpy_backend():
    """Statevector check (phases included) of one 16-qubit block on qcore's numpy backend."""
    r = block_check_on_backend(get_backend("numpy"), 7, 15)
    assert r["max_abs_amp_err"] < 1e-10


def test_qft_convention():
    m = 3
    Q = 2 ** m
    be = get_backend("numpy")
    F = np.exp(2j * np.pi * np.outer(np.arange(Q), np.arange(Q)) / Q) / math.sqrt(Q)
    for k in range(Q):
        c = Circuit(m)
        for j in range(m):
            if (k >> j) & 1:
                c.x(j)
        for g in qft_gates(tuple(range(m))):
            c.add(g[0], *g[2:], params=g[1])
        psi = be.statevector(c)
        # big-endian index -> register value y = sum_j bit_j 2^j
        amp = np.zeros(Q, complex)
        for i in range(Q):
            y = sum(((i >> (m - 1 - j)) & 1) << j for j in range(m))
            amp[y] = psi[i]
        assert np.allclose(amp, F[:, k])
