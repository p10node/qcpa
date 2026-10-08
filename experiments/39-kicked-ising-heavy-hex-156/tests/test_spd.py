import math

import networkx as nx
import numpy as np
import pytest
import stim

from qcore import get_backend
from kicked_ising_156.circuits import circuit_layers, ki_circuit, stim_circuit
from kicked_ising_156.device import from_graph, heavy_hex_patch, subgraph, uniform_calib
from kicked_ising_156.noise import from_calibration
from kicked_ising_156.spd import PauliSumW, _merge, conj_zz_colour, evolve_layers, evolve_series


def _z(p, n, sup):
    idx = np.arange(p.size)
    par = np.zeros(p.size, dtype=np.int64)
    for q in sup:
        par ^= (idx >> (n - 1 - q)) & 1
    return float(p @ (1 - 2 * par))


@pytest.mark.parametrize("theta", [0.3, 0.8, math.pi / 2, math.pi, 1.2])
def test_spd_exact_matches_statevector(theta):
    cg = subgraph(heavy_hex_patch(1, 2), 10)
    sv = get_backend("aer", seed=0)
    sups = [[cg.bulk], cg.path10[:4], [0, 3, 5]]
    for sup in sups:
        r = evolve_series(PauliSumW.z_strings(cg.n, [sup]), cg.colours, theta, 4, 0.0)
        for k in range(1, 5):
            p = np.abs(sv.statevector(ki_circuit(cg, theta, k))) ** 2
            assert abs(r["values"][k - 1] - _z(p, cg.n, sup)) < 1e-9


def test_spd_folded_layers_and_general_rzz():
    cg = subgraph(heavy_hex_patch(1, 2), 8)
    sv = get_backend("aer", seed=0)
    p = np.abs(sv.statevector(ki_circuit(cg, 0.9, 2))) ** 2
    r = evolve_layers(PauliSumW.z_strings(cg.n, [[cg.bulk]]), cg.colours, circuit_layers(0.9, 2, 3), 0.0)
    assert abs(r["value"] - _z(p, cg.n, [cg.bulk])) < 1e-9
    # non-Clifford RZZ branch against a dense conjugation
    ps = PauliSumW.from_label("XZYII")
    out = conj_zz_colour(ps, [(0, 1), (2, 3)], 0.37)
    X = np.array([[0, 1], [1, 0]]); Z = np.diag([1, -1]); I = np.eye(2); Y = np.array([[0, -1j], [1j, 0]])
    def kron(*m):
        o = np.array([[1.0 + 0j]])
        for a in m:
            o = np.kron(o, a)
        return o
    from scipy.linalg import expm
    G = expm(-1j * 0.37 / 2 * kron(Z, Z, I, I, I)) @ expm(-1j * 0.37 / 2 * kron(I, I, Z, Z, I))
    want = G.conj().T @ kron(X, Z, Y, I, I) @ G
    got = np.zeros_like(want)
    for x, z, c in zip(out.x[:, 0], out.z[:, 0], out.c):
        mats = []
        for q in range(5):
            m = I.astype(complex)
            if (int(x) >> q) & 1:
                m = m @ X
            if (int(z) >> q) & 1:
                m = m @ Z
            mats.append(m)
        got += c * kron(*mats)
    assert np.allclose(got, want, atol=1e-12)


def test_multiword_against_stim():
    """n > 128 (three uint64 words): a heavy-hex patch at the Clifford point, Z strings vs Stim."""
    cg = heavy_hex_patch(4, 5)
    assert cg.n > 128
    sim = stim.TableauSimulator()
    sim.do(stim_circuit(cg, math.pi / 2, 4, measure=False))
    rng = np.random.default_rng(0)
    g = cg.graph()
    for _ in range(6):
        c = int(rng.integers(cg.n))
        sup = sorted(nx.single_source_shortest_path_length(g, c, cutoff=1))
        r = evolve_series(PauliSumW.z_strings(cg.n, [sup]), cg.colours, math.pi / 2, 4, 0.0)
        ps = stim.PauliString("".join("Z" if q in sup else "_" for q in range(cg.n)))
        assert abs(r["values"][-1] - sim.peek_observable_expectation(ps)) < 1e-12


def test_merge_and_hash():
    x = np.array([[1, 0], [1, 0], [2, 5]], dtype=np.uint64)
    z = np.array([[3, 1], [3, 1], [2, 5]], dtype=np.uint64)
    c = np.array([0.5, 0.25, 1.0], dtype=complex)
    X, Z, C = _merge(x, z, c)
    assert len(C) == 2 and sorted(np.round(C.real, 6)) == [0.75, 1.0]


def _dense_noisy_z(cg, noise, theta, k, sup):
    """Exact density-matrix evolution of the calibration Pauli model (n ≤ 7): reference for the noisy SPD."""
    n = cg.n
    from scipy.linalg import expm
    I2 = np.eye(2); X = np.array([[0, 1], [1, 0]], dtype=complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1.0, -1.0]).astype(complex)
    P = [I2, X, Y, Z]

    def op(mats):
        o = np.array([[1.0 + 0j]])
        for q in range(n):
            o = np.kron(o, mats.get(q, I2))
        return o
    rho = np.zeros((2 ** n, 2 ** n), dtype=complex)
    rho[0, 0] = 1

    def channel(rho, qubits, probs):        # probs: dict pauli-tuple -> p
        out = (1 - sum(probs.values())) * rho
        for paulis, p in probs.items():
            U = op({q: P[a] for q, a in zip(qubits, paulis)})
            out += p * U @ rho @ U.conj().T
        return out
    for kind, ang in circuit_layers(theta, k):
        if kind == "zz":
            for ci, col in enumerate(cg.colours):
                for i, j in col:
                    U = expm(-1j * ang / 2 * op({i: Z, j: Z}))
                    rho = U @ rho @ U.conj().T
                    p2 = noise.p2[(i, j)]
                    rho = channel(rho, (i, j), {(a, b): p2 / 15 for a in range(4) for b in range(4) if (a, b) != (0, 0)})
                for q in noise.idle_qubits(ci):
                    px, py, pz = noise.idle_pxyz[q]
                    rho = channel(rho, (q,), {(1,): px, (2,): py, (3,): pz})
        else:
            for q in range(n):
                U = expm(-1j * ang / 2 * op({q: X}))
                rho = U @ rho @ U.conj().T
                p1 = noise.p1_rx(ang)[q]
                rho = channel(rho, (q,), {(1,): p1 / 3, (2,): p1 / 3, (3,): p1 / 3})
    for q in range(n):
        rho = channel(rho, (q,), {(1,): noise.ro_e[q]})
    return float(np.real(np.trace(rho @ op({q: Z for q in sup}))))


def test_noisy_spd_matches_density_matrix():
    g = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 4), (1, 5)])
    cal = uniform_calib(6, sorted(g.edges()), cz=0.02, sx=0.004, ro=0.03, t1=20e-6, t2=15e-6)
    cg = from_graph(g, "t6", calib=None)
    cg.calib = uniform_calib(cg.n, cg.edges, cz=0.02, sx=0.004, ro=0.03, t1=20e-6, t2=15e-6)
    noise = from_calibration(cg)
    for sup in ([cg.bulk], [0, 2]):
        want = _dense_noisy_z(cg, noise, 0.7, 2, sup)
        r = evolve_series(PauliSumW.z_strings(cg.n, [sup]), cg.colours, 0.7, 2, 0.0, noise=noise)
        assert abs(r["values"][-1] - want) < 1e-10


def test_noisy_spd_matches_noisy_stim_at_clifford_point():
    cg = heavy_hex_patch(1, 2)
    cg.calib = uniform_calib(cg.n, cg.edges, cz=0.01, sx=0.002, ro=0.02)
    noise = from_calibration(cg)
    sup = [cg.bulk, cg.path10[3]]
    r = evolve_series(PauliSumW.z_strings(cg.n, [sup]), cg.colours, math.pi / 2, 2, 0.0, noise=noise)
    B = stim_circuit(cg, math.pi / 2, 2, noise=noise).compile_sampler(seed=3).sample(200_000)
    v = float(np.mean(np.prod(1 - 2 * B[:, sup].astype(int), axis=1)))
    assert abs(v - r["values"][-1]) < 5 * math.sqrt(1 / 200_000) + 1e-9
