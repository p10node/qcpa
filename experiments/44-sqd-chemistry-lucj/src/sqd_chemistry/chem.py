"""N2 / 6-31G active spaces and their classical referees (pyscf).

Geometry: N2 at the experimental equilibrium bond length r_e = 1.0977 A (Huber & Herzberg, "Constants of Diatomic
Molecules", 1979; NIST CCCBDB) and stretched to 1.5 A, basis 6-31G, the two N 1s orbitals frozen.

Two active spaces, both built from the same canonical RHF orbitals (D2h-adapted, pyscf `symmetry="Dooh"`):

* "16o": (10e, 16o) = every non-core orbital -> 32 spin-orbital qubits, IBM's SQD tutorial system. Frozen-core CCSD on
  the full basis IS active-space CCSD here, because no virtual is dropped.
* "10o": (10e, 10o) -> 20 qubits. The ten lowest non-core orbitals would split the degenerate 2pi_u pair (MOs 11/12),
  so the space is MOs 2-10 plus the next sigma_g orbital (MO 13); CCSD/CCSD(T)/CISD are run with every other orbital
  frozen (core and the dropped virtuals), which is exactly the CAS Hamiltonian's CC.

The Hamiltonian handed to SQD is the CASCI one: E = ecore + sum h1[p,q] E_pq + 1/2 sum h2[p,q,r,s] (E_pq E_rs - d_qr E_ps)
in chemists' notation, h2 = (pq|rs). `System.e_hf_cas` (the HF determinant's energy under that Hamiltonian) equals the
RHF energy exactly, which is the integral consistency check in the tests.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

R_EQ = 1.0977          # Angstrom, experimental r_e of N2 (Huber & Herzberg 1979)
R_STRETCH = 1.5
BASIS = "6-31g"
N_CORE = 2             # N 1s x 2
HARTREE_TO_MHA = 1000.0
CHEM_ACC_MHA = 1.5936  # 1 kcal/mol in mHa


@dataclass
class System:
    label: str                   # e.g. "N2_R1.0977_16o"
    R: float
    space: str                   # "16o" | "10o"
    active: list[int]            # MO indices of the active orbitals
    norb: int
    nelec: tuple[int, int]
    ecore: float
    h1: np.ndarray               # (norb, norb)
    h2: np.ndarray               # (norb,)*4, chemists' notation, 1-fold symmetric
    e_hf: float                  # RHF total energy
    e_hf_cas: float              # <HF|H_cas|HF> (== e_hf)
    mo_energy: np.ndarray | None = None   # canonical RHF orbital energies of the active orbitals
    e_ccsd: float | None = None
    e_ccsd_t: float | None = None
    ccsd_converged: bool | None = None
    t1: np.ndarray | None = None
    t2: np.ndarray | None = None
    e_cisd: float | None = None
    cisd_vec: np.ndarray | None = None    # FCI-shaped (na, nb) CISD wavefunction, pyscf string order
    e_fci: float | None = None
    fci_vec: np.ndarray | None = None
    timings: dict = field(default_factory=dict)

    @property
    def n_qubits(self) -> int:
        return 2 * self.norb

    def referees(self) -> dict:
        return {"E_HF": self.e_hf, "E_CCSD": self.e_ccsd, "E_CCSD(T)": self.e_ccsd_t, "E_CISD": self.e_cisd,
                "E_FCI": self.e_fci, "ccsd_converged": self.ccsd_converged}


def build_mol(R: float, basis: str = BASIS):
    from pyscf import gto
    return gto.M(atom=f"N 0 0 0; N 0 0 {R}", basis=basis, symmetry="Dooh", unit="Angstrom", verbose=0)


def run_rhf(R: float, basis: str = BASIS):
    from pyscf import scf
    mol = build_mol(R, basis)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"RHF did not converge at R = {R}")
    return mf


def active_orbitals(mf, space: str) -> list[int]:
    nmo = mf.mo_coeff.shape[1]
    if space == "16o":
        return list(range(N_CORE, nmo))
    if space == "10o":
        act = list(range(N_CORE, 11)) + [13]
        e = mf.mo_energy
        # sanity: the dropped 11/12 pair is degenerate and 13 is not part of a pair with 14
        if abs(e[11] - e[12]) > 1e-6 or abs(e[13] - e[14]) < 1e-6:
            raise RuntimeError("unexpected orbital degeneracy pattern for the (10e,10o) space")
        return act
    raise ValueError(space)


def cas_hamiltonian(mf, active: list[int], nelec: tuple[int, int]):
    """(ecore, h1, h2) of the CASCI Hamiltonian over `active` with the remaining occupied orbitals frozen."""
    from pyscf import ao2mo, mcscf
    norb = len(active)
    mc = mcscf.CASCI(mf, norb, nelec)
    mo = mc.sort_mo([a + 1 for a in active])         # sort_mo is 1-based by default
    h1, ecore = mc.get_h1eff(mo)
    h2 = ao2mo.restore(1, mc.get_h2eff(mo), norb)
    return float(ecore), np.asarray(h1), np.asarray(h2), mo


def hf_energy_cas(ecore, h1, h2, nocc: int) -> float:
    o = slice(0, nocc)
    e1 = 2 * np.trace(h1[o, o])
    J = np.einsum("iijj->", h2[o, o, o, o])
    K = np.einsum("ijji->", h2[o, o, o, o])
    return float(ecore + e1 + 2 * J - K)


def build_system(R: float, space: str, *, cc: bool = True, cisd: bool = True, fci: bool | None = None,
                 basis: str = BASIS) -> System:
    """Active-space Hamiltonian + referees. `fci=None` runs FCI only for the 10o space (instant); the 16o FCI is done
    once by scripts/fci_reference.py and cached (results/fci_reference.json)."""
    from pyscf import cc as pcc, ci as pci
    T = {}
    t0 = time.perf_counter()
    mf = run_rhf(R, basis)
    T["rhf_s"] = time.perf_counter() - t0
    act = active_orbitals(mf, space)
    norb = len(act)
    nelec = (5, 5)
    ecore, h1, h2, _ = cas_hamiltonian(mf, act, nelec)
    nmo = mf.mo_coeff.shape[1]
    frozen = [i for i in range(nmo) if i not in act]
    sysm = System(label=f"N2_R{R:g}_{space}", R=R, space=space, active=act, norb=norb, nelec=nelec, ecore=ecore,
                  h1=h1, h2=h2, e_hf=float(mf.e_tot), e_hf_cas=hf_energy_cas(ecore, h1, h2, nelec[0]),
                  mo_energy=np.asarray(mf.mo_energy)[act])
    if cc:
        t0 = time.perf_counter()
        mycc = pcc.CCSD(mf, frozen=frozen)
        mycc.conv_tol = 1e-9
        mycc.max_cycle = 200
        mycc.kernel()
        sysm.ccsd_converged = bool(mycc.converged)
        sysm.e_ccsd = float(mycc.e_tot)
        sysm.t1, sysm.t2 = np.asarray(mycc.t1), np.asarray(mycc.t2)
        T["ccsd_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        sysm.e_ccsd_t = float(mycc.e_tot + mycc.ccsd_t())
        T["ccsd_t_s"] = time.perf_counter() - t0
    if cisd:
        t0 = time.perf_counter()
        myci = pci.CISD(mf, frozen=frozen)
        myci.conv_tol = 1e-9
        myci.kernel()
        sysm.e_cisd = float(myci.e_tot)
        sysm.cisd_vec = np.asarray(pci.cisd.to_fcivec(myci.ci, norb, sum(nelec)))
        T["cisd_s"] = time.perf_counter() - t0
    if fci is None:
        fci = space == "10o"
    if fci:
        t0 = time.perf_counter()
        sysm.e_fci, sysm.fci_vec = run_fci(sysm)
        T["fci_s"] = time.perf_counter() - t0
    sysm.timings = T
    return sysm


def run_fci(sysm: System, conv_tol: float = 1e-10):
    """Plain (no point-group) FCI of the active-space Hamiltonian. Used for the 10o space (63 504 determinants)."""
    from pyscf import fci
    solver = fci.direct_spin1.FCI()
    solver.conv_tol = conv_tol
    e, vec = solver.kernel(sysm.h1, sysm.h2, sysm.norb, sysm.nelec, ecore=sysm.ecore)
    return float(e), np.asarray(vec)


def run_fci_symm(R: float, space: str = "16o", basis: str = BASIS, max_memory_mb: int = 6000):
    """CASCI/FCI of the active space with D2h symmetry (Ag sector only; N2's ground state is 1Sigma_g+), via
    pyscf.mcscf.CASCI(...).fcisolver = direct_spin1_symm. Returns (energy, ci vector (na, nb), seconds)."""
    from pyscf import mcscf
    t0 = time.perf_counter()
    mf = run_rhf(R, basis)
    mf.max_memory = max_memory_mb
    act = active_orbitals(mf, space)
    mc = mcscf.CASCI(mf, len(act), (5, 5))
    mc.max_memory = max_memory_mb
    mc.fcisolver.wfnsym = "A1g"
    mc.fcisolver.conv_tol = 1e-9
    mc.fcisolver.max_memory = max_memory_mb
    mo = mc.sort_mo([a + 1 for a in act])
    mc.kernel(mo)
    return float(mc.e_tot), np.asarray(mc.ci), time.perf_counter() - t0


def selected_ci_curve(sysm: System, cutoffs=(1e-2, 3e-3, 1e-3)) -> list[dict]:
    """pyscf's classical selected CI (iterative, Hamiltonian-connection based selection, product alpha x beta string
    space like SQD's) at several selection cutoffs: the classical method an SQD subspace of the same dimension competes
    with."""
    from pyscf import fci
    out = []
    for cut in cutoffs:
        t0 = time.perf_counter()
        sci = fci.SCI()
        sci.select_cutoff = cut
        sci.ci_coeff_cutoff = cut
        sci.conv_tol = 1e-9
        e, c = sci.kernel(sysm.h1, sysm.h2, sysm.norb, sysm.nelec, ecore=sysm.ecore)
        na, nb = len(c._strs[0]), len(c._strs[1])
        row = {"cutoff": cut, "energy": float(e), "dim": na * nb, "n_strings": [na, nb],
               "seconds": time.perf_counter() - t0}
        if sysm.e_fci is not None:
            row["error_mha"] = (float(e) - sysm.e_fci) * 1000
        out.append(row)
    return out


def aufbau_strings(sysm: System, K: int) -> np.ndarray:
    """The K single-spin strings with the lowest sum of occupied canonical orbital energies (a deterministic,
    sample-free classical truncation)."""
    sa = ci_strings(sysm.norb, sysm.nelec[0])
    occ = ((sa[:, None] >> np.arange(sysm.norb)[None, :]) & 1).astype(float)
    order = np.argsort(occ @ sysm.mo_energy, kind="stable")
    return np.sort(sa[order[:K]])


def subspace_energy(sysm: System, strs_a: np.ndarray, strs_b: np.ndarray) -> float:
    """Ground-state energy (total, Ha) in the product subspace strs_a x strs_b."""
    from pyscf import fci
    myci = fci.selected_ci.SelectedCI()
    myci.conv_tol = 1e-9
    e, _ = fci.selected_ci.kernel_fixed_space(myci, sysm.h1, sysm.h2, sysm.norb, sysm.nelec,
                                              ci_strs=(np.asarray(strs_a), np.asarray(strs_b)), ecore=sysm.ecore)
    return float(e)


def ci_strings(norb: int, nel: int) -> np.ndarray:
    """pyscf's string order for one spin (integers, bit p = orbital p occupied)."""
    from pyscf.fci import cistring
    return np.asarray(cistring.make_strings(range(norb), nel), dtype=np.int64)


def sample_from_ci_vector(vec: np.ndarray, norb: int, nelec: tuple[int, int], shots: int,
                          rng: np.random.Generator) -> np.ndarray:
    """Draw `shots` determinants with probability |c_I|^2 from an FCI-shaped vector; return a (shots, 2 norb) bool
    matrix in qcore order (columns 0..norb-1 = alpha orbitals, norb..2norb-1 = beta orbitals)."""
    sa, sb = ci_strings(norb, nelec[0]), ci_strings(norb, nelec[1])
    p = np.abs(np.asarray(vec).reshape(len(sa), len(sb))) ** 2
    flat = p.ravel()
    nz = np.flatnonzero(flat > 1e-16)
    w = flat[nz] / flat[nz].sum()
    idx = nz[rng.choice(len(nz), size=shots, p=w)]
    ia, ib = np.divmod(idx, len(sb))
    return strings_to_bits(sa[ia], sb[ib], norb)


def strings_to_bits(stra: np.ndarray, strb: np.ndarray, norb: int) -> np.ndarray:
    bits = np.zeros((len(stra), 2 * norb), dtype=bool)
    for p in range(norb):
        bits[:, p] = (stra >> p) & 1
        bits[:, norb + p] = (strb >> p) & 1
    return bits
