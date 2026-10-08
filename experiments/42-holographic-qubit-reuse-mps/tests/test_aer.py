"""Aer semantics the experiment relies on: reset after a mid-circuit measurement, noiseless holographic and unitary
circuits sample the exact MPS distribution, the instrument noise model reproduces Aer's delay relaxation + readout
error, and the transpiler keeps the X-memory structure (H … delay … H) on a fake Heron."""
import math

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit_aer import AerSimulator

from holographic_mps import analysis as A
from holographic_mps import mps as M
from holographic_mps import noise as N
from holographic_mps import states as S
from holographic_mps import tfim as T
from holographic_mps.circuits import holographic_circuit, unitary_circuit


def _bits(counts, L):
    return A.bits_from_counts({k[::-1]: v for k, v in counts.items()}, L)


def test_reset_after_midcircuit_measurement():
    """Bell pair (b, p); measure p → c0, reset p, measure p → c1 (always 0), CX b → p, measure → c2 = c0: the
    measurement collapsed the bond consistently and reset returned p to |0⟩ without touching the bond."""
    q, c = QuantumRegister(2), ClassicalRegister(3, "c")
    qc = QuantumCircuit(q, c)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(1, c[0])
    qc.reset(1)
    qc.measure(1, c[1])
    qc.cx(0, 1)
    qc.measure(1, c[2])
    cnt = AerSimulator(seed_simulator=1, max_parallel_threads=1).run(qc, shots=2000).result().get_counts()
    assert set(cnt) <= {"000", "101"} and min(cnt.values()) > 800


@pytest.mark.parametrize("fam", ["xi5_z", "ghz_x", "markov_x05", "tfim4", "unit_xi5"])
def test_noiseless_circuit_matches_exact_distribution(fam):
    L, shots = 6, 6000
    if fam == "tfim4":
        sp = T.chi4_spec()
    elif fam == "markov_x05":
        sp = S.markov(0.5, "x")
    elif fam == "ghz_x":
        sp = S.markov(0.0, "x")
    else:
        sp = S.markov(S.theta_for_xi(5), "z")
    qc = unitary_circuit(sp, L) if fam.startswith("unit") else holographic_circuit(sp, L, idle_dt=16)
    sim = AerSimulator(method="statevector", seed_simulator=7, max_parallel_threads=1)
    bits = _bits(sim.run(transpile(qc, sim), shots=shots).result().get_counts(), L)
    w = 1 << np.arange(L)[::-1]
    emp = np.bincount(bits.astype(np.int64) @ w, minlength=2 ** L) / shots
    ex = M.mps_distribution(sp, L)
    # G-test style bound: TVD of an exact sampler at this shot count is ≈ 0.5 Σ √(p/N) ≲ 0.05; allow 2× that
    ide = M.chain(sp, L).sample(shots, np.random.default_rng(1)).astype(np.int64) @ w
    tvd_ideal = M.tvd(np.bincount(ide, minlength=2 ** L) / shots, ex)
    assert M.tvd(emp, ex) < max(2 * tvd_ideal, 0.03)


def _relax_noise(nb, t1, t2, dt, ro):
    from qiskit.circuit import Delay
    from qiskit_aer.noise import NoiseModel, ReadoutError
    from qiskit_aer.noise.passes import RelaxationNoisePass
    nm = NoiseModel()
    nm._custom_noise_passes.append(RelaxationNoisePass(t1s=[t1] * nb, t2s=[t2] * nb, dt=dt, op_types=Delay))
    if ro is not None:
        nm.add_readout_error(ReadoutError([[1 - ro[0], ro[0]], [ro[1], 1 - ro[1]]]), [nb - 1])
    return nm


@pytest.mark.parametrize("which", ["ghz_z", "ghz_x", "tfim4"])
def test_instrument_model_reproduces_aer_relaxation_and_readout(which):
    t1, t2, dt, tid, L, shots = 50e-6, 30e-6, 1e-9, 3000, 20, 4000
    sp = {"ghz_z": S.markov(0, "z"), "ghz_x": S.markov(0, "x"), "tfim4": T.chi4_spec()}[which]
    nm = _relax_noise(sp.k + 1, t1, t2, dt, (0.02, 0.05))
    qc = holographic_circuit(sp, L, idle_dt=tid)
    sim = AerSimulator(method="statevector", noise_model=nm, seed_simulator=5, max_parallel_threads=1)
    bits = _bits(sim.run(transpile(qc, sim), shots=shots).result().get_counts(), L)
    nz = N.NoiseParams(t_idle=tid * dt, t1={q: t1 for q in range(sp.k)}, t2={q: t2 for q in range(sp.k)}, e01=0.02, e10=0.05)
    ch = M.Chain(N.instrument(sp, nz), N.init_rho(sp), L)
    z, zse = A.z_stats(bits)
    assert np.max(np.abs(z - ch.z()) / zse) < 4.0
    cb, cbse = A.cbar_stats(A.shuffle_rows(bits, 0))
    cbm = A.cbar_from_cov(ch.cov_matrix())
    assert np.max(np.abs(cb - cbm) / np.maximum(cbse, 1e-3)) < 4.0
    ideal = A.cbar_from_cov(M.chain(sp, L).cov_matrix())
    assert cbm[1] < ideal[1] - 0.03               # the noise is visible at this strength


def test_transpiled_x_memory_keeps_its_basis_on_fake_heron():
    """Transpile GHZ-X and GHZ-Z for fake:fez (opt 3, trivial layout, no routing, as qcore.hwjob does for device-
    width circuits) and simulate the ISA circuits with pure-dephasing delays (T1 = ∞-ish, T2 short): X-memory must
    decay, Z-memory must not — i.e. the H_b … delay … H_b pair survived the optimiser."""
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime.fake_provider import FakeFez
    be = FakeFez()
    L = 12
    phys = [1, 2]                                   # an edge of the heavy-hex graph
    assert (1, 2) in set(map(tuple, be.coupling_map.get_edges()))
    pm = generate_preset_pass_manager(optimization_level=3, backend=be, seed_transpiler=0,
                                      initial_layout=list(range(be.num_qubits)), routing_method="none")
    nm = _relax_noise(be.num_qubits, 1.0, 20e-6, be.target.dt, None)
    sim = AerSimulator(method="statevector", noise_model=nm, seed_simulator=3, max_parallel_threads=1)
    lam = {}
    for mem in ("z", "x"):
        sp = S.markov(0.0, mem)
        isa = pm.run(holographic_circuit(sp, L, phys, be.num_qubits, idle_dt=750))
        assert isa.count_ops().get("delay", 0) == L - 1
        bits = _bits(sim.run(isa, shots=3000).result().get_counts(), L)
        cb = A.cbar_from_cov(A.cov_from_bits(bits))
        lam[mem] = cb[3] / cb[0]
    t = 750 * be.target.dt
    assert lam["z"] > 0.97
    assert abs(lam["x"] - math.exp(-3 * t / 20e-6)) < 0.08
