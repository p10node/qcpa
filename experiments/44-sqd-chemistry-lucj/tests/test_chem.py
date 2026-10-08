"""Active-space Hamiltonian / integral consistency against pyscf, and ffsim <-> pyscf conventions."""
import numpy as np
import pytest

from sqd_chemistry.chem import (CHEM_ACC_MHA, R_EQ, active_orbitals, aufbau_strings, build_system, ci_strings,
                                run_rhf, sample_from_ci_vector, subspace_energy)


def test_hf_energy_from_active_integrals(n2_10o):
    # <HF|H_cas|HF> from (ecore, h1, h2) equals the RHF total energy -> integrals and core energy are consistent
    assert abs(n2_10o.e_hf_cas - n2_10o.e_hf) < 1e-9


def test_16o_integrals_hf_consistent():
    s = build_system(R_EQ, "16o", cc=False, cisd=False, fci=False)
    assert s.norb == 16 and s.n_qubits == 32
    assert abs(s.e_hf_cas - s.e_hf) < 1e-9


def test_fci_matches_pyscf_casci_and_ordering(n2_10o):
    from pyscf import mcscf
    s = n2_10o
    mf = run_rhf(s.R)
    mc = mcscf.CASCI(mf, s.norb, s.nelec)
    mo = mc.sort_mo([a + 1 for a in active_orbitals(mf, "10o")])
    e_casci = mc.kernel(mo)[0]
    assert abs(e_casci - s.e_fci) < 1e-7                 # our CAS integrals + FCI == pyscf's own CASCI
    assert s.e_fci < s.e_ccsd_t < s.e_hf
    assert s.e_fci < s.e_cisd < s.e_hf
    assert 0 < (s.e_ccsd_t - s.e_fci) * 1000 < 5         # CCSD(T) close to FCI at equilibrium


def test_ffsim_and_pyscf_string_order(n2_10o):
    import ffsim
    s = n2_10o
    lin = ffsim.linear_operator(ffsim.MolecularHamiltonian(s.h1, s.h2, constant=s.ecore), norb=s.norb, nelec=s.nelec)
    hf = ffsim.hartree_fock_state(s.norb, s.nelec)
    assert abs(np.vdot(hf, lin @ hf).real - s.e_hf) < 1e-9
    v = s.fci_vec.ravel()
    assert abs(np.vdot(v, lin @ v).real - s.e_fci) < 1e-8   # pyscf FCI vector is in ffsim's basis order
    sa = ci_strings(s.norb, 5)
    assert sa[0] == 0b11111                                   # index 0 = HF string


def test_ci_sampler_and_subspace(n2_10o):
    s = n2_10o
    bits = sample_from_ci_vector(s.fci_vec, s.norb, s.nelec, 2000, np.random.default_rng(0))
    assert bits.shape == (2000, 20) and (bits[:, :10].sum(1) == 5).all() and (bits[:, 10:].sum(1) == 5).all()
    full = ci_strings(s.norb, 5)
    assert abs(subspace_energy(s, full, full) - s.e_fci) < 1e-7      # full product space = FCI
    a = aufbau_strings(s, 1)
    assert list(a) == [0b11111] and abs(subspace_energy(s, a, a) - s.e_hf) < 1e-9
