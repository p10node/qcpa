"""Per (family, n) analysis shared by run.py and scripts/hardware_run_ibm.py: referee, noiseless Trotter states, the
sampled arms, and the equal-subspace-size comparison."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .circuits import initial_config, logical_cz_count, trotter_circuit, trotter_states_mps
from .exact import full_hamiltonian, reference_ground_state
from .models import FAMILIES, U64, Family, SpinModel
from .skqd import compare_arms, gs_sum_p2, sizes_for
from .states import DenseState, MPSState, flip_noise, uniform_sector

ED_MAX_N = 14          # exact diagonalisation up to here, DMRG beyond
SV_MAX_N = 14          # statevector Trotter states up to here, MPS beyond
GS_CHI = 128           # DMRG bond dimension (chains, n >= 16)
GRAPH_CHI = 256        # DMRG bond dimension on a heavy-hex patch (quasi-1-D after RCM ordering; not exact, error given)
SAMPLE_CHI = 64        # ground-state MPS compressed to this for sampling / probabilities (fidelity reported)
TROTTER_CHI = 64       # MPS bond dimension of the noiseless Trotter states (n >= 16)


def sector_dim(model: SpinModel) -> float:
    return math.comb(model.n, model.n_up) if model.kind == "xxz" else 2.0 ** (model.n - 1)


# ---------------------------------------------------------------------- referee (cached for DMRG sizes)
def reference(model: SpinModel, cache_dir: Path | None, seed: int = 0, log=print):
    t0 = time.perf_counter()
    path = (cache_dir / f"gs_{model.label}.npz") if cache_dir else None
    if model.n > ED_MAX_N and path is not None and path.exists():
        st, extra = MPSState.load(path)
        info = json.loads(str(extra["info"]))
        E0, sp2 = float(extra["E0"]), float(extra["sum_p2"])
        info["cached"] = True
    else:
        chi = GS_CHI if model.graph == "chain" else GRAPH_CHI
        E0, st, info = reference_ground_state(model, ed_max_n=ED_MAX_N, chi_max=chi, sample_chi=SAMPLE_CHI)
        sp2 = gs_sum_p2(st, np.random.default_rng([seed, 4501]), model=model)
        if isinstance(st, MPSState) and path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            st.save(path, E0=E0, sum_p2=sp2, info=json.dumps(info))
    info["sum_p2"] = sp2
    info["E0"] = E0
    log(f"    referee {model.label}: E0 = {E0:.8f} ({info['method']}"
        + (f", trunc. err. est. {info['trunc_error_est']:.1e}" if info.get("trunc_error_est") is not None else "")
        + (f", |E − free fermion| {info['abs_err_vs_free_fermion']:.1e}" if "abs_err_vs_free_fermion" in info else "")
        + f") [{time.perf_counter() - t0:.1f} s]")
    return E0, st, info


# ---------------------------------------------------------------------- noiseless Trotter states
def trotter_states(fam: Family, model: SpinModel, D: int, backend=None, dt: float | None = None):
    dt = fam.dt_for(model.n) if dt is None else dt
    t0 = time.perf_counter()
    if model.n <= SV_MAX_N:
        if backend is None:
            from qcore import get_backend
            backend = get_backend("aer")
        H = full_hamiltonian(model)
        states, en = [], []
        for j in range(D + 1):
            psi = backend.statevector(trotter_circuit(model, fam.psi0, dt, j))
            states.append(DenseState.from_statevector(psi, tol=1e-16))
            en.append(float(np.real(np.vdot(psi, H @ psi))))
        info = {"method": "statevector (qcore aer)", "energy": en}
    else:
        states, info = trotter_states_mps(model, fam.psi0, dt, D, chi=TROTTER_CHI)
        info["method"] = f"MPS (quimb CircuitMPS, chi {TROTTER_CHI})"
        info["energy"] = [mps_energy(model, s) for s in states]
    info["time_s"] = time.perf_counter() - t0
    info["n_cz_logical"] = [logical_cz_count(trotter_circuit(model, fam.psi0, dt, j)) for j in range(D + 1)]
    return states, info


def mps_energy(model: SpinModel, st: MPSState) -> float:
    """⟨H⟩ of an MPS from local reduced expectation values computed by sampling-free contraction: Σ_terms ⟨P⟩ with
    ⟨Z_i Z_j⟩ and the off-diagonal terms evaluated as transfer-matrix contractions."""
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]])
    Z = np.diag([1.0, -1.0]).astype(complex)
    I = np.eye(2, dtype=complex)
    A = st.arrays

    def expect(ops: dict[int, np.ndarray]) -> float:
        E = np.ones((1, 1), dtype=complex)
        for k, a in enumerate(A):
            O = ops.get(k, I)
            E = np.einsum("ab,asc,st,btd->cd", E, a.conj(), O, a, optimize=True)
        return float(np.real(E[0, 0]))

    tot = 0.0
    if model.kind == "xxz":
        for i, j in model.edges:
            tot += model.J * (expect({i: X, j: X}) + expect({i: Y, j: Y})) + model.J * model.delta * expect({i: Z, j: Z})
    else:
        for i, j in model.edges:
            tot += -model.J * expect({i: Z, j: Z})
        for q in range(model.n):
            tot += -model.h * expect({q: X})
    return tot


def trotter_draw(states, shots: int) -> Callable:
    def draw(rng):
        return np.concatenate([s.sample(shots, rng) for s in states])
    return draw


def noise_model_draw(model: SpinModel, states, shots: int, n_cz: list[int], e2: float, e_ro: float) -> Callable:
    """Crude device model: shot from circuit j is the noiseless Trotter sample with probability F_j = (1 − e2)^{#CZ_j}
    and a uniformly random bitstring otherwise (global depolarising), then every bit flips with probability e_ro
    (readout). No 1q / idle / crosstalk error, so it flatters the device."""
    def draw(rng):
        out = []
        for st, c in zip(states, n_cz):
            F = (1 - e2) ** c
            k = rng.binomial(shots, F)
            good = st.sample(k, rng)
            bad = model.from_bits(rng.integers(0, 2, size=(shots - k, model.n), dtype=np.uint8))
            out.append(flip_noise(model, np.concatenate([good, bad]), e_ro, rng))
        return np.concatenate(out)
    return draw


def analyse_family(fam: Family, n: int, *, D: int, shots: int, B: int, seed: int, cache_dir: Path | None,
                   size_cap: int, noise: dict | None = None, extra_pools: dict[str, np.ndarray] | None = None,
                   backend=None, heuristics: bool = True, log=print, ref=None, model: SpinModel | None = None) -> dict:
    """Everything for one (family, n): referee, Trotter-state energies, arms at equal subspace size. `ref` =
    (E0, ground state or None, info) overrides the referee (heavy-hex: a CIPSI upper bound and no ground state)."""
    model = model or fam.model(n)
    E0, gs, ginfo = ref if ref is not None else reference(model, cache_dir, seed, log)
    states, tinfo = trotter_states(fam, model, D, backend)
    log(f"    Trotter states {fam.key} n={n} D={D}: {tinfo['method']}, ⟨H⟩_j = "
        + " ".join(f"{e:.4f}" for e in tinfo["energy"]) + f" [{tinfo['time_s']:.1f} s]")
    M = shots * (D + 1)
    arms: dict[str, dict] = {}
    if gs is not None:
        arms["gs_exact"] = {"draw": lambda rng: gs.sample(M, rng)}
    arms["trotter_noiseless"] = {"draw": trotter_draw(states, shots)}
    arms["uniform_sector"] = {"draw": lambda rng: uniform_sector(model, M, rng)}
    if noise:
        arms["noise_model"] = {"draw": noise_model_draw(model, states, shots, tinfo["n_cz_logical"], noise["e2"], noise["e_ro"])}
    for k, v in (extra_pools or {}).items():
        arms[k] = {"pool": np.asarray(v, dtype=U64)}
    extra_K = [int(np.unique(model.prepare(np.asarray(v, dtype=U64))).size) for v in (extra_pools or {}).values()]
    sizes = sizes_for(int(min(sector_dim(model), M)), extra_K, cap=size_cap)
    sd = sector_dim(model)
    if sd <= size_cap and sd not in sizes:
        sizes.append(int(sd))
    res = compare_arms(model, E0, arms, sorted(set(sizes)), B, seed, gs=gs, sum_p2=ginfo.get("sum_p2"),
                       heuristics=heuristics, log=log)
    res.update({"family": fam.key, "n": n, "D": D, "dt": fam.dt_for(n), "shots_per_circuit": shots, "pool_shots": M,
                "sector_dim": sd, "referee": ginfo, "trotter": tinfo, "extra_K": extra_K,
                "initial_config": initial_config(model, fam.psi0), "noise_model": noise})
    return res

