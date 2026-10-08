"""Classical referees: exact diagonalisation (sector Lanczos), the free-fermion TFIM energy, and DMRG (quimb DMRG2).

* XXZ: Lanczos (scipy eigsh) in the Hamming-weight sector; dim C(n, n/2) = 924 (n = 12), 2 704 156 (n = 24).
* TFIM: open-chain free fermions (Pfeuty 1970): E_0 = −Σ_k σ_k(B), the singular values of the n × n bidiagonal matrix
  B with B_kk = h, B_k,k+1 = J — exact at any n; ED in the flip-symmetric sector checks it at n ≤ 14.
* DMRG (two-site, quimb `DMRG2`) on the Pauli-normalised MPO for n ≥ 16: bond dimension schedule up to χ_max; the
  truncation error is estimated as |E(χ_max) − E(χ_max / 2)| and compared with the exact value where one exists.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .models import U64, SpinModel
from .states import DenseState, MPSState
from .subspace import lowest, projected_hamiltonian


def sector_basis(model: SpinModel) -> np.ndarray:
    if model.n > 26:
        raise ValueError("sector basis enumeration is limited to n <= 26")
    x = np.arange(2 ** model.n, dtype=U64)
    if model.kind == "xxz":
        return x[np.bitwise_count(x) == model.n_up]
    return x[: 2 ** (model.n - 1)]              # representatives min(x, x̄) have qubit 0 = 0


def ed_ground_state(model: SpinModel) -> tuple[float, DenseState, dict]:
    """Sector ED / Lanczos. Returns E_0 and the ground state as a DenseState over (unsymmetrised) configurations."""
    t0 = time.perf_counter()
    basis = sector_basis(model)
    H = projected_hamiltonian(model, basis)
    E, v = lowest(H, tol=1e-12)
    if model.z2:                                # (|r⟩ + |r̄⟩)/√2 on both members of each orbit
        cfg = np.concatenate([basis, basis ^ model.full])
        amp = np.concatenate([v, v]) / math.sqrt(2)
    else:
        cfg, amp = basis, v
    return E, DenseState(cfg, amp), {"method": "ED (sector Lanczos)", "dim": int(basis.size),
                                     "nnz": int(H.nnz), "time_s": time.perf_counter() - t0}


def tfim_free_fermion_e0(n: int, J: float = 1.0, h: float = 1.0) -> float:
    B = np.diag(np.full(n, float(h))) + np.diag(np.full(n - 1, float(J)), 1)
    return -float(np.sum(np.linalg.svd(B, compute_uv=False)))


def full_hamiltonian(model: SpinModel):
    """Sparse H on all 2^n configurations (no symmetry reduction); index = configuration."""
    return projected_hamiltonian(model, np.arange(2 ** model.n, dtype=U64), symmetric=False)


def graph_mpo(model: SpinModel, field_z: float = 0.0):
    """Exact MPO of a two-body Hamiltonian on any graph (finite-state automaton: bond b carries 'start', 'done' and
    one channel per term i < j spanning it, so its dimension is 2 + #terms crossing b). Real arithmetic (XX + YY =
    2(σ+σ− + σ−σ+))."""
    import quimb.tensor as qtn
    I = np.eye(2)
    X = np.array([[0.0, 1.0], [1.0, 0.0]])
    Z = np.diag([1.0, -1.0])
    Sp = np.array([[0.0, 1.0], [0.0, 0.0]])
    one, two = [], []                                     # (coef, site, op) / (coef, i, A, j, B), i < j
    for a, b in model.edges:
        i, j = min(a, b), max(a, b)
        if model.kind == "xxz":
            two += [(2 * model.J, i, Sp, j, Sp.T), (2 * model.J, i, Sp.T, j, Sp), (model.J * model.delta, i, Z, j, Z)]
        else:
            two.append((-model.J, i, Z, j, Z))
    if model.kind == "tfim":
        one += [(-model.h, q, X) for q in range(model.n)]
    if field_z:
        one += [(-field_z, q, Z) for q in range(model.n)]
    n = model.n
    chans = [[t for t, (_, i, _, j, _) in enumerate(two) if i <= b < j] for b in range(n - 1)]
    arrays = []
    for k in range(n):
        L = [("s",), ("d",)] + [("c", t) for t in chans[k - 1]] if k > 0 else [("s",)]
        R = [("s",), ("d",)] + [("c", t) for t in chans[k]] if k < n - 1 else [("d",)]
        li, ri = {s: a for a, s in enumerate(L)}, {s: a for a, s in enumerate(R)}
        W = np.zeros((len(L), len(R), 2, 2))
        if ("s",) in li and ("s",) in ri:
            W[li[("s",)], ri[("s",)]] = I
        if ("d",) in li and ("d",) in ri:
            W[li[("d",)], ri[("d",)]] = I
        for c, q, O in one:
            if q == k:
                W[li[("s",)], ri[("d",)]] += c * O
        for t, (c, i, A, j, B) in enumerate(two):
            if i == k:
                W[li[("s",)], ri[("c", t)]] += c * A
            elif i < k < j:
                W[li[("c", t)], ri[("c", t)]] = I
            elif j == k:
                W[li[("c", t)], ri[("d",)]] += B
        if k == 0:
            W = W[0]
        elif k == n - 1:
            W = W[:, 0]
        arrays.append(W)
    return qtn.MatrixProductOperator(arrays, shape="lrud" if n > 1 else "ud")


def _mpo(model: SpinModel, field_z: float = 0.0):
    import quimb.tensor as qtn
    if field_z or any(j != i + 1 for i, j in model.edges):
        return graph_mpo(model, field_z)
    X = np.array([[0, 1], [1, 0]], dtype=float)
    Z = np.diag([1.0, -1.0])
    Sp = np.array([[0, 1], [0, 0]], dtype=float)     # |0⟩⟨1|; XX + YY = 2(σ+σ− + σ−σ+) keeps the MPO real
    b = qtn.SpinHam1D(S=1 / 2)
    if model.kind == "xxz":
        b += 2 * model.J, Sp, Sp.T
        b += 2 * model.J, Sp.T, Sp
        b += model.J * model.delta, Z, Z
    else:
        b += -model.J, Z, Z
        b += -model.h, X
    return b.build_mpo(model.n)


def dmrg_ground_state(model: SpinModel, chi_max: int = 128, sweeps: int = 12, tol: float = 1e-9,
                      sample_chi: int | None = None) -> tuple[float, MPSState, dict]:
    """DMRG2 with bond dimensions ramped 16 → chi_max. Returns E (real), the MPS (as an MPSState, optionally
    compressed to sample_chi for sampling) and info with the energy per sweep and a truncation-error estimate."""
    import quimb.tensor as qtn
    t0 = time.perf_counter()
    # XXZ on an unbalanced bipartite graph: the ground multiplet (Lieb, S = |N_A − N_B|/2) spans several Hamming
    # weights and DMRG returns an arbitrary member. A small uniform field −B ΣZ (it commutes with H) makes the
    # member in the Néel sector (weight n_up) the unique ground state; E_H = E' + B (n − 2 n_up).
    B = 0.0
    if model.kind == "xxz" and 2 * model.n_up != model.n:
        B = 0.02 if 2 * model.n_up < model.n else -0.02
    H = _mpo(model, B)
    sched = [c for c in (16, 32, 64, 128, 256, 512) if c < chi_max] + [chi_max]
    bonds = [c for c in sched for _ in range(2)]
    d = qtn.DMRG2(H, bond_dims=bonds, cutoffs=1e-12)
    d.solve(tol=tol, max_sweeps=max(sweeps, len(bonds)), verbosity=0)
    shift = B * (model.n - 2 * model.n_up) if B else 0.0
    E = float(np.real(d.energy)) + shift
    en = [float(np.real(e)) + shift for e in d.energies]
    chis = [bonds[min(i, len(bonds) - 1)] for i in range(len(en))]
    half = [e for e, c in zip(en, chis) if c <= chi_max // 2]
    last = abs(en[-1] - en[-2]) if len(en) > 1 else None
    sat = int(d.state.max_bond()) >= chis[-1]          # final bond dimension saturated (else cutoff-limited)
    err = max(v for v in (last, abs(half[-1] - E) if (half and sat) else None) if v is not None) if len(en) > 1 else None
    st = MPSState.from_quimb(d.state, max_bond=sample_chi)
    info = {"method": f"DMRG2 (quimb, chi_max {chi_max})", "chi_max": chi_max, "energies_per_sweep": en,
            "chi_per_sweep": chis, "trunc_error_est": err, "max_bond_reached": int(d.state.max_bond()), "chi_saturated": sat,
            "sample_chi": st.max_bond, "time_s": time.perf_counter() - t0}
    if B:
        x = st.sample(4000, np.random.default_rng(0))
        info.update({"sector_field_B": B, "in_sector_fraction_of_samples": float(model.sector_ok(x).mean())})
    if sample_chi is not None and st.max_bond < int(d.state.max_bond()):
        info["sample_state_fidelity"] = _fidelity_compressed(d.state, sample_chi)
    return E, st, info


def _fidelity_compressed(mps, chi: int) -> float:
    a = mps.copy()
    a.normalize()
    b = a.copy()
    b.compress(max_bond=chi, cutoff=1e-12)
    b.normalize()
    return float(abs(a.H @ b) ** 2)


def reference_ground_state(model: SpinModel, ed_max_n: int = 14, chi_max: int = 128, sample_chi: int = 128):
    """E_0 + a samplable ground state: ED for n <= ed_max_n, DMRG beyond (TFIM checked against free fermions)."""
    if model.n <= ed_max_n:
        E, st, info = ed_ground_state(model)
    else:
        E, st, info = dmrg_ground_state(model, chi_max=chi_max, sample_chi=sample_chi)
    if model.kind == "tfim" and all(j == i + 1 for i, j in model.edges):
        ff = tfim_free_fermion_e0(model.n, model.J, model.h)
        info["E_free_fermion"] = ff
        info["abs_err_vs_free_fermion"] = abs(E - ff)
        info["E_" + ("ed" if model.n <= ed_max_n else "dmrg")] = E
        info["method"] += " + free-fermion E0"
        E = ff                                   # exact at any n; the ED / DMRG state is kept for sampling
    return E, st, info
