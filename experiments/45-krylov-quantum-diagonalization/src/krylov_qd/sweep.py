"""Krylov / Trotter time-step sweep: Trotter error of the noiseless states at n = 12 against exact evolution
(scipy expm_multiply on the full 2^12 space), and the noiseless SKQD energy for each dt — at equal shot budget (all
distinct configurations of shots × (D + 1) samples; this picks dt) and at a fixed subspace size K (when reached)."""
from __future__ import annotations

import dataclasses
import time

import numpy as np
from scipy.sparse.linalg import expm_multiply

from .circuits import prepare, trotter_circuit
from .exact import full_hamiltonian
from .models import Family
from .pipeline import trotter_draw, trotter_states
from .skqd import curve
from .subspace import subspace_energy
from .states import DenseState


def trotter_error(fam: Family, n: int, dt: float, D: int, backend) -> dict:
    model = fam.model(n)
    H = full_hamiltonian(model)
    psi0 = backend.statevector(prepare(model, fam.psi0))
    ex = expm_multiply(-1j * H, psi0, start=0.0, stop=D * dt, num=D + 1, endpoint=True)
    E_ex = float(np.real(np.vdot(psi0, H @ psi0)))
    infid, dE, states_ex = [], [], []
    for j in range(D + 1):
        tr = backend.statevector(trotter_circuit(model, fam.psi0, dt, j))
        infid.append(float(1 - abs(np.vdot(ex[j], tr)) ** 2))
        dE.append(float(np.real(np.vdot(tr, H @ tr))) - E_ex)
        states_ex.append(DenseState.from_statevector(ex[j], tol=1e-16))
    return {"infidelity": infid, "energy_drift": dE, "E_initial": E_ex,
            "max_infidelity": max(infid), "max_abs_energy_drift": max(abs(v) for v in dE)}, states_ex


def dt_sweep(fam: Family, n: int, dts: list[float], D: int, shots: int, K: int, B: int, seed: int, E0: float,
             backend=None, with_trotter_error: bool = False, log=print) -> dict:
    model = fam.model(n)
    out = {"n": n, "K": K, "dts": list(dts), "shots_per_circuit": shots, "D": D,
           "full_pool_err": [], "full_pool_err_ci": [], "full_pool_dim": [],
           "skqd_err_trotter": [], "skqd_err_trotter_ci": []}
    if with_trotter_error:
        out.update({"trotter_error": [], "skqd_err_exact_evolution": []})
    for dt in dts:
        t0 = time.perf_counter()
        f = dataclasses.replace(fam, dt=((n, dt),))
        states, _ = trotter_states(f, model, D, backend)
        rng = np.random.default_rng([seed, int(round(dt * 1000)), n])
        draw = trotter_draw(states, shots)
        pools = [draw(rng) for _ in range(B)]
        fe = [(subspace_energy(model, p, return_vec=True)) for p in pools]
        errs = [e[0] - E0 for e in fe]
        out["full_pool_err"].append(float(np.median(errs)))
        out["full_pool_err_ci"].append([float(np.min(errs)), float(np.max(errs))])
        out["full_pool_dim"].append(int(np.median([e[1].size for e in fe])))
        c = curve(model, [rng.permutation(p) for p in pools], [K], E0)
        out["skqd_err_trotter"].append(c["median"][0])
        out["skqd_err_trotter_ci"].append([c["lo"][0], c["hi"][0]])
        msg = (f"      dt sweep {fam.key} n={n} dt={dt:g}: full-pool ΔE {out['full_pool_err'][-1]:.4g} "
               f"(dim {out['full_pool_dim'][-1]}), ΔE(K={K}) {c['median'][0]}")
        if with_trotter_error:
            te, st_ex = trotter_error(fam, n, dt, D, backend)
            out["trotter_error"].append(te)
            dex = trotter_draw(st_ex, shots)
            ee = [subspace_energy(model, dex(rng)) - E0 for _ in range(B)]
            out["skqd_err_exact_evolution"].append(float(np.median(ee)))
            msg += (f", exact-evolution full-pool ΔE {np.median(ee):.4g}, Trotter max infidelity {te['max_infidelity']:.3g}, "
                    f"max |ΔE| {te['max_abs_energy_drift']:.3g}")
        log(msg + f" [{time.perf_counter() - t0:.1f} s]")
    out["dt_best_unconstrained"] = float(dts[int(np.argmin(out["full_pool_err"]))])   # equal shot budget
    return out


def choose_dt(sweep_n: dict, infid12: dict[float, float], n: int, max_infid: float = 0.1) -> float | None:
    """Lowest full-pool (equal-shot) noiseless SKQD error among the dt whose n = 12 Trotter infidelity at j = D,
    scaled by n / 12 (Trotter infidelity is extensive), stays ≤ max_infid."""
    ok = [(e, dt) for dt, e in zip(sweep_n["dts"], sweep_n["full_pool_err"])
          if dt in infid12 and infid12[dt] * n / 12 <= max_infid]
    return float(min(ok)[1]) if ok else None
