"""Circuits on the qcore IR; every circuit acts on |0…0⟩.
Conventions: rzz(θ) = exp(−iθ/2 Z⊗Z), rx(θ) = exp(−iθ/2 X).

TFIM quench   H = −J Σ_<ij> Z_i Z_j − h Σ_i X_i, so exp(−iH dt) ≈ exp(+i h dt ΣX) exp(+i J dt ΣZZ):
  first order   U_1(dt) = [Π_i rx(−2h dt)] · [Π_<ij> rzz(−2J dt)]      (the ZZ layer is applied first)
  second order  U_2(dt) = X(dt/2) · ZZ(dt) · X(dt/2)                      (Strang splitting; half layers are
                                                                            not merged across steps, so the
                                                                            two-qubit count per step is equal)
Kicked Ising (Kim et al., Nature 618, 500 (2023)): one Floquet step = [Π_i rx(θ_h)] · [Π_<ij> rzz(−π/2)].
θ_h = 0 leaves |0…0⟩ invariant, θ_h = π/2 makes the step Clifford."""
from __future__ import annotations

import math

from qcore import Circuit, Hamiltonian

from .lattices import Lattice


def tfim_step(lat: Lattice, J: float, h: float, dt: float, order: int = 2) -> Circuit:
    c = Circuit(lat.n, name=f"tfim_{lat.name}_o{order}")

    def zz(tau):
        for i, j in lat.edges:
            c.rzz(-2.0 * J * tau, i, j)

    def xx(tau):
        for q in range(lat.n):
            c.rx(-2.0 * h * tau, q)

    if order == 1:
        zz(dt); xx(dt)
    elif order == 2:
        xx(dt / 2); zz(dt); xx(dt / 2)
    else:
        raise ValueError("order must be 1 or 2")
    return c


def kicked_ising_step(lat: Lattice, theta_h: float, theta_zz: float = -math.pi / 2) -> Circuit:
    c = Circuit(lat.n, name=f"ki_{lat.name}")
    for i, j in lat.edges:
        c.rzz(theta_zz, i, j)
    for q in range(lat.n):
        c.rx(theta_h, q)
    return c


def repeat(step: Circuit, k: int) -> Circuit:
    c = Circuit(step.n_qubits, name=f"{step.name}_k{k}")
    for _ in range(k):
        c.gates.extend(step.gates)
    return c


# ---------------------------------------------------------------- observables
def _string(n: int, ops: dict[int, str]) -> str:
    return "".join(ops.get(q, "I") for q in range(n))


def z_site(n: int, i: int) -> Hamiltonian:
    return Hamiltonian([(1.0, _string(n, {i: "Z"}))])


def zz_pair(n: int, i: int, j: int) -> Hamiltonian:
    return Hamiltonian([(1.0, _string(n, {i: "Z", j: "Z"}))])


def magnetisation(n: int) -> Hamiltonian:
    return Hamiltonian([(1.0 / n, _string(n, {i: "Z"})) for i in range(n)])
