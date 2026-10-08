"""Transverse-field Ising referee for the χ = 4 state: H = −Σ Z_i Z_{i+1} − g Σ X_i (Z = ordering direction, the basis
the device measures).

* exact infinite-chain energy density e0(g) = −(1/π) ∫_0^π √(1 + g² − 2g cos k) dk (free fermions);
* exact diagonalisation of the open chain (L ≤ 20, scipy eigsh on a bit-operation LinearOperator): bulk ⟨Z Z⟩(r), and
  the Schmidt spectrum at every cut → the discarded weight of the best χ = 4 truncation of the exact state;
* the χ = 4 holographic ansatz (states.tfim_chi4) optimised for the infinite-chain energy density from its transfer
  matrix fixed point ("holoVQE"); the result is cached in chi4_params.json so that every run and the hardware script
  (incl. `--job` re-analysis) rebuild bit-identical circuits.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy import integrate, optimize
from scipy.sparse.linalg import LinearOperator, eigsh

from . import mps as M
from . import states as S

PARAMS_FILE = Path(__file__).with_name("chi4_params.json")
G_DEFAULT = 1.2


def e0_exact(g: float) -> float:
    val, _ = integrate.quad(lambda k: math.sqrt(1 + g * g - 2 * g * math.cos(k)), 0, math.pi, limit=200)
    return -val / math.pi


def xi_exact_tfim(g: float) -> float:
    """Asymptotic ZZ correlation length of the exact TFIM ground state (g > 1: ⟨Z_0 Z_r⟩ ~ r^{-1/2} g^{-r})."""
    return math.inf if g <= 1 else 1.0 / math.log(g)


# ----------------------------------------------------------------------------- holographic energy density
def x_instrument(K_ideal_A: np.ndarray) -> np.ndarray:
    """Instrument for measuring the physical qubit in the X basis: A'^r = Σ_s H[r, s] A^s."""
    Hm = S.H.real
    A = K_ideal_A
    Ap = np.stack([Hm[r, 0] * A[0] + Hm[r, 1] * A[1] for r in (0, 1)])
    return np.stack([np.kron(Ap[r], Ap[r].conj()) for r in (0, 1)])


def energy_density(spec: S.StateSpec, g: float) -> dict:
    A = S.tensors(spec)
    K = np.stack([np.kron(A[s], A[s].conj()) for s in (0, 1)])
    KX = x_instrument(A)
    rho = M.steady_state(K)
    tr = M.trace_vec(spec.chi)
    KZ = K[0] - K[1]
    zz1 = float(np.real(tr @ KZ @ KZ @ rho))
    x = float(np.real(tr @ (KX[0] - KX[1]) @ rho))
    z = float(np.real(tr @ KZ @ rho))
    return {"e": -zz1 - g * x, "zz1": zz1, "x": x, "z": z}


def _energy(p, g, cz_seq):
    try:
        return energy_density(S.tfim_chi4(p, cz_seq), g)["e"]
    except np.linalg.LinAlgError:
        return 10.0


def optimise_chi4(g: float = G_DEFAULT, restarts: int = 8, seed: int = 0, cz_seq=S.CHI4_CZ_SEQUENCE,
                  maxiter: int = 3000) -> dict:
    rng = np.random.default_rng(seed)
    n = S.chi4_n_params(cz_seq)
    best = None
    t0 = time.perf_counter()
    for r in range(restarts):
        x0 = rng.uniform(-math.pi, math.pi, n)
        res = optimize.minimize(_energy, x0, args=(g, cz_seq), method="L-BFGS-B",
                                options={"maxiter": maxiter, "maxfun": 200_000})
        if best is None or res.fun < best.fun:
            best = res
    e_ex = e0_exact(g)
    return {"g": g, "cz_seq": [list(e) for e in cz_seq], "params": [float(v) for v in best.x], "e": float(best.fun),
            "e0_exact": e_ex, "rel_error": float((best.fun - e_ex) / abs(e_ex)), "restarts": restarts, "seed": seed,
            "wall_s": time.perf_counter() - t0}


def load_or_optimise(g: float = G_DEFAULT, path: Path = PARAMS_FILE, force: bool = False, **kw) -> dict:
    if path.exists() and not force:
        d = json.loads(path.read_text())
        if abs(d["g"] - g) < 1e-12:
            return d
    d = optimise_chi4(g, **kw)
    path.write_text(json.dumps(d, indent=1))
    return d


def chi4_spec(g: float = G_DEFAULT, path: Path = PARAMS_FILE) -> S.StateSpec:
    d = load_or_optimise(g, path)
    cz = [tuple(e) for e in d["cz_seq"]]
    sp = S.tfim_chi4(d["params"], cz, name="tfim_chi4", meta={"g": g, "e_holo": d["e"], "e0_exact": d["e0_exact"]})
    K = M.ideal_instrument(sp)
    xi = M.xi_from_instrument(K)
    sp.meta.update({"xi_exact": xi["xi"], "lambda_exact": xi["lambda"], "lambda_arg": xi.get("lambda_arg", 0.0)})
    return sp


# ----------------------------------------------------------------------------- exact diagonalisation (open chain)
def ed_ground_state(L: int, g: float, periodic: bool = False) -> tuple[float, np.ndarray]:
    """Lowest eigenpair of H = −Σ Z_i Z_{i+1} − g Σ X_i on L qubits (big-endian basis, qubit 0 most significant)."""
    N = 2 ** L
    idx = np.arange(N, dtype=np.int64)
    bits = ((idx[:, None] >> (L - 1 - np.arange(L))) & 1).astype(np.int8)
    zs = 1 - 2 * bits
    pairs = [(i, i + 1) for i in range(L - 1)] + ([(L - 1, 0)] if periodic else [])
    diag = -sum(zs[:, a] * zs[:, b] for a, b in pairs).astype(float)
    flips = [1 << (L - 1 - i) for i in range(L)]

    def mv(v):
        v = np.asarray(v).reshape(-1)
        out = diag * v
        for f in flips:
            out -= g * v[idx ^ f]
        return out
    op = LinearOperator((N, N), matvec=mv, dtype=float)
    rng = np.random.default_rng(0)
    w, V = eigsh(op, k=1, which="SA", v0=rng.normal(size=N), tol=1e-10)
    return float(w[0]), V[:, 0]


def ed_zz(psi: np.ndarray, L: int, i: int, rmax: int) -> np.ndarray:
    N = 2 ** L
    idx = np.arange(N, dtype=np.int64)
    p = np.abs(psi) ** 2
    zi = 1 - 2 * ((idx >> (L - 1 - i)) & 1)
    return np.array([float(np.sum(p * zi * (1 - 2 * ((idx >> (L - 1 - j)) & 1)))) for j in range(i + 1, min(L, i + rmax + 1))])


def schmidt_truncation(psi: np.ndarray, L: int, chi: int = 4) -> dict:
    """Discarded weight Σ_{k > χ} s_k² at every cut of the exact state (the error of the best χ truncation, cut by cut)."""
    disc = []
    for c in range(1, L):
        s = np.linalg.svd(psi.reshape(2 ** c, 2 ** (L - c)), compute_uv=False)
        disc.append(float(np.sum(s[chi:] ** 2)))
    return {"chi": chi, "discarded_per_cut": disc, "max_discarded": max(disc),
            "sum_discarded": float(sum(disc)),
            "norm_dist2_bound": float(2 * sum(disc))}          # ‖ψ − ψ_χ‖² ≤ 2 Σ ε (successive SVD truncation)


def tfim_reference(L: int = 20, g: float = G_DEFAULT, rmax: int = 9) -> dict:
    t0 = time.perf_counter()
    E, psi = ed_ground_state(L, g)
    i0 = L // 2 - (rmax + 1) // 2
    zz = ed_zz(psi, L, i0, rmax)
    tr = schmidt_truncation(psi, L, 4)
    tr2 = schmidt_truncation(psi, L, 2)
    return {"L": L, "g": g, "E0": E, "e_per_site": E / L, "zz_center": zz.tolist(), "zz_from_site": i0,
            "chi4_truncation": {k: v for k, v in tr.items() if k != "discarded_per_cut"},
            "chi4_discarded_per_cut": tr["discarded_per_cut"],
            "chi2_truncation": {k: v for k, v in tr2.items() if k != "discarded_per_cut"},
            "wall_s": time.perf_counter() - t0}
