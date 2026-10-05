"""Molecular qubit Hamiltonians for H2 and LiH (STO-3G, Jordan-Wigner).

Electronic structure comes from pyscf through openfermionpyscf; the fermionic
Hamiltonian is mapped to qubits with openfermion's Jordan-Wigner transform and
converted to a `qcore.Hamiltonian`.

Conventions
-----------
* openfermion spin-orbital ordering is *interleaved*: spin-orbital 2p is the
  alpha spin of spatial orbital p, 2p+1 the beta spin.  Under Jordan-Wigner
  qubit q is occupied iff spin-orbital q is occupied, so the Hartree-Fock
  determinant is |1...1 0...0> with `n_electrons` ones.
* `qcore.PauliTerm` strings are indexed by qubit: `paulis[q]` acts on qubit q,
  which is exactly openfermion's `((q, 'X'), ...)` key order.
* Every Hamiltonian carries the nuclear-repulsion and frozen-core constant, so
  <HF|H|HF> equals the pyscf SCF energy and `H.eigmin()` the (active-space) FCI
  energy.  No network access: pyscf is run locally at import-of-data time.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

with warnings.catch_warnings():  # openfermionpyscf 0.5 has a docstring escape warning
    warnings.simplefilter("ignore", SyntaxWarning)
    from openfermion.chem import MolecularData
    from openfermion.ops import QubitOperator
    from openfermion.transforms import get_fermion_operator, jordan_wigner
    from openfermionpyscf import run_pyscf

from qcore import Hamiltonian

# Bond-length grids (Angstrom).  The H2 grid contains the experimental
# equilibrium 0.7414 A; the LiH grid contains the STO-3G minimum near 1.595 A.
H2_BONDS = (0.30, 0.50, 0.7414, 0.90, 1.10, 1.30, 1.50, 1.70, 1.90, 2.10, 2.30, 2.50)
H2_BONDS_QUICK = (0.50, 0.7414, 1.30, 2.10)
LIH_BONDS = (1.00, 1.40, 1.5949, 2.00, 2.50, 3.00)
LIH_BONDS_QUICK = (1.40, 1.5949, 2.50)
H2_EQUILIBRIUM = 0.7414
LIH_EQUILIBRIUM = 1.5949


def to_qcore(qubit_operator: "QubitOperator", n_qubits: int) -> Hamiltonian:
    """openfermion `QubitOperator` -> `qcore.Hamiltonian`.

    openfermion term keys are ``((qubit, 'X'), (qubit, 'Z'), ...)``; identity is
    the empty tuple.  Coefficients of a molecular Hamiltonian are real; a
    non-negligible imaginary part is an error, not something to silently drop.
    """
    terms: list[tuple[float, str]] = []
    for key, coef in qubit_operator.terms.items():
        coef = complex(coef)
        if abs(coef.imag) > 1e-10:
            raise ValueError(f"non-real coefficient {coef} for term {key}")
        if abs(coef.real) < 1e-12:
            continue
        paulis = ["I"] * n_qubits
        for qubit, pauli in key:
            if not 0 <= qubit < n_qubits:
                raise IndexError(f"qubit {qubit} outside {n_qubits}-qubit register")
            paulis[qubit] = pauli
        terms.append((coef.real, "".join(paulis)))
    if not terms:
        terms.append((0.0, "I" * n_qubits))
    return Hamiltonian(terms, n_qubits).simplify()


@dataclass(frozen=True)
class MoleculePoint:
    """One geometry: qubit Hamiltonian plus classical reference energies (Ha)."""

    name: str
    bond_length: float
    n_qubits: int
    n_electrons: int          # electrons inside the active space
    hamiltonian: Hamiltonian
    e_hf: float               # pyscf RHF (full space) == <HF|H|HF>
    e_fci_full: float         # pyscf FCI in the full STO-3G space
    e_exact: float            # exact ground state of `hamiltonian` (active-space FCI)
    occupied_indices: tuple[int, ...] = ()
    active_indices: tuple[int, ...] = ()
    orbital_energies: tuple[float, ...] = ()

    @property
    def n_terms(self) -> int:
        return len(self.hamiltonian.terms)

    @property
    def correlation_energy(self) -> float:
        """E_HF - E_exact inside the active space (positive, Ha)."""
        return self.e_hf - self.e_exact

    def correlation_recovered(self, energy: float) -> float:
        """Percentage of the active-space correlation energy captured by `energy`."""
        denom = self.correlation_energy
        return 100.0 * (self.e_hf - energy) / denom if abs(denom) > 1e-12 else float("nan")

    def summary(self) -> dict:
        return {
            "name": self.name, "bond_length": self.bond_length, "n_qubits": self.n_qubits,
            "n_electrons": self.n_electrons, "n_terms": self.n_terms,
            "e_hf": self.e_hf, "e_fci_full": self.e_fci_full, "e_exact": self.e_exact,
            "correlation_energy": self.correlation_energy,
            "occupied_indices": list(self.occupied_indices),
            "active_indices": list(self.active_indices),
        }


def _geometry(name: str, bond_length: float) -> list[tuple[str, tuple[float, float, float]]]:
    if name == "H2":
        return [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, float(bond_length)))]
    if name == "LiH":
        return [("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, float(bond_length)))]
    raise ValueError(f"unknown molecule {name!r}")


def sigma_active_space(molecule, n_frozen: int) -> tuple[list[int], list[int]]:
    """Freeze the `n_frozen` lowest spatial orbitals, drop the degenerate pi virtuals.

    For a linear closed-shell molecule the pi orbitals come in exactly degenerate
    pairs and carry almost none of the correlation energy of a sigma bond, so
    dropping them is a far better use of qubits than dropping the highest sigma
    virtual.  For LiH/STO-3G this returns occupied=[0] (Li 1s) and
    active=[1, 2, 5] (2 sigma, 3 sigma*, 4 sigma) -> 6 qubits.
    """
    eps = np.asarray(molecule.orbital_energies, dtype=float)
    n_occ = molecule.n_electrons // 2
    virtuals = list(range(n_occ, len(eps)))
    degenerate = {i for i in virtuals for j in virtuals if i != j and abs(eps[i] - eps[j]) < 1e-5}
    active = list(range(n_frozen, n_occ)) + [i for i in virtuals if i not in degenerate]
    return list(range(n_frozen)), active


@lru_cache(maxsize=256)
def build_molecule(name: str, bond_length: float, active_space: bool | None = None) -> MoleculePoint:
    """Run pyscf (SCF + FCI) and return the Jordan-Wigner qubit Hamiltonian."""
    molecule = MolecularData(_geometry(name, bond_length), "sto-3g", multiplicity=1, charge=0,
                             description=f"{name}_{bond_length:.4f}")
    molecule = run_pyscf(molecule, run_scf=True, run_fci=True)

    use_active = (name == "LiH") if active_space is None else active_space
    if use_active:
        occupied, active = sigma_active_space(molecule, n_frozen=1)
        n_qubits = 2 * len(active)
        n_electrons = molecule.n_electrons - 2 * len(occupied)
    else:
        occupied, active = [], list(range(molecule.n_orbitals))
        n_qubits, n_electrons = molecule.n_qubits, molecule.n_electrons

    fermionic = molecule.get_molecular_hamiltonian(
        occupied_indices=occupied or None, active_indices=active)
    qubit_op = jordan_wigner(get_fermion_operator(fermionic))
    qubit_op.compress(1e-12)
    H = to_qcore(qubit_op, n_qubits)

    return MoleculePoint(
        name=name, bond_length=float(bond_length), n_qubits=n_qubits, n_electrons=n_electrons,
        hamiltonian=H, e_hf=float(molecule.hf_energy), e_fci_full=float(molecule.fci_energy),
        e_exact=float(H.eigmin()), occupied_indices=tuple(occupied), active_indices=tuple(active),
        orbital_energies=tuple(float(e) for e in molecule.orbital_energies),
    )


def bond_lengths(name: str, quick: bool = False) -> tuple[float, ...]:
    if name == "H2":
        return H2_BONDS_QUICK if quick else H2_BONDS
    if name == "LiH":
        return LIH_BONDS_QUICK if quick else LIH_BONDS
    raise ValueError(f"unknown molecule {name!r}")


def dissociation_curve(name: str, quick: bool = False) -> list[MoleculePoint]:
    return [build_molecule(name, r) for r in bond_lengths(name, quick)]
