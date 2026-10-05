"""Matrix-product-state density model on the Stoudenmire-Schwab feature map.

Quantum-inspired, strictly classical.  Nothing here is simulated on qubits: an MPS with local
dimension 2 is just a tensor train, and the "entanglement entropy" is the Shannon entropy of
the squared singular values of a bond of that train.  No ``qcore`` backend is used.

Conventions
-----------
* A sample ``x`` has ``N`` features, each min-max scaled to ``[0, 1]``.
* Feature map (Stoudenmire & Schwab, arXiv:1605.05775):
  ``phi(x_j) = [cos(pi x_j / 2), sin(pi x_j / 2)]``, so ``||phi(x_j)|| = 1`` exactly.
* An MPS is a list of ``N`` cores ``A^k`` of shape ``(r_k, 2, r_{k+1})`` with ``r_0 = r_N = 1``.
* Overlap ``<Phi(x)|Psi> = sum_{s_1..s_N} prod_k A^k[.,s_k,.] phi(x_k)[s_k]``.
* Anomaly score ``score(x) = -log( |<Phi(x)|Psi>|^2 / <Psi|Psi> )``  (larger = more anomalous).

All per-sample contractions carry an explicit log-scale so that ``N`` of order 10^2 does not
underflow; the scale cancels exactly in every gradient, which is a ratio of contractions.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "feature_map", "MPS", "random_mps", "fit_mps", "mps_from_data", "ProductState",
    "kde_cosine_score", "LEBESGUE_M", "effective_rank",
]

_TINY = 1e-300
_EPS = 1e-12

#: ``M = int_0^1 phi(x) phi(x)^T dx`` -- the Lebesgue Gram of the feature map on [0, 1].
#: The properly normalised log-density of the Born model on [0, 1]^N is
#: ``log|<Phi(x)|Psi>|^2 - log <Psi| M^{(x)N} |Psi>``; using ``<Psi|Psi>`` instead (as the
#: literature does) only shifts every score by the same constant, so all rankings, ROC and
#: PR curves are identical.  ``MPS.log_lebesgue_norm2`` computes the exact constant.
LEBESGUE_M = np.array([[0.5, 1.0 / np.pi], [1.0 / np.pi, 0.5]])


def feature_map(X: np.ndarray) -> np.ndarray:
    """``(M, N)`` in [0, 1] -> ``(M, N, 2)`` unit-norm local feature vectors."""
    a = 0.5 * np.pi * np.asarray(X, dtype=float)
    return np.stack([np.cos(a), np.sin(a)], axis=-1)


def effective_rank(A: np.ndarray) -> float:
    """Participation ratio ``1 / sum_i p_i^2`` of the squared singular values of ``A - mean``."""
    s = np.linalg.svd(np.asarray(A, float) - np.asarray(A, float).mean(axis=0), compute_uv=False)
    p = s ** 2
    if p.sum() <= 0:
        return 0.0
    p = p / p.sum()
    return float(1.0 / np.sum(p ** 2))


# ---------------------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------------------
@dataclass
class MPS:
    cores: list[np.ndarray]
    history: list[dict] = field(default_factory=list)
    train_time_s: float = 0.0
    name: str = "mps"

    # -- basic shape -----------------------------------------------------------------
    @property
    def n_sites(self) -> int:
        return len(self.cores)

    def bond_dims(self) -> list[int]:
        """Interior bond dimensions ``r_1 .. r_{N-1}`` (length ``N - 1``)."""
        return [int(A.shape[2]) for A in self.cores[:-1]]

    def copy(self) -> "MPS":
        return MPS([A.copy() for A in self.cores], list(self.history), self.train_time_s, self.name)

    # -- contractions ----------------------------------------------------------------
    def log_abs_overlap(self, Phi: np.ndarray) -> np.ndarray:
        """``log |<Phi(x_i)|Psi>|`` for every row of ``Phi`` (shape ``(M, N, 2)``)."""
        M = Phi.shape[0]
        v = np.ones((M, 1))
        logs = np.zeros(M)
        for k, A in enumerate(self.cores):
            v = np.einsum("ia,asb,is->ib", v, A, Phi[:, k, :], optimize=True)
            nrm = np.linalg.norm(v, axis=1)
            safe = np.where(nrm < _TINY, 1.0, nrm)
            v = v / safe[:, None]
            logs += np.log(safe)
        return logs + np.log(np.maximum(np.abs(v[:, 0]), _TINY))

    def _transfer_log(self, G: np.ndarray | None = None) -> float:
        """``log <Psi| G^{(x)N} |Psi>`` with ``G`` the local Gram (identity if ``None``)."""
        T = np.ones((1, 1))
        acc = 0.0
        for A in self.cores:
            if G is None:
                T = np.einsum("ab,asc,bsd->cd", T, A, A, optimize=True)
            else:
                T = np.einsum("ab,asc,st,btd->cd", T, A, G, A, optimize=True)
            n = np.abs(T).max()
            if n < _TINY:
                return -np.inf
            T = T / n
            acc += np.log(n)
        return float(acc + np.log(max(T[0, 0], _TINY)))

    def log_norm2(self) -> float:
        """``log <Psi|Psi>``."""
        return self._transfer_log(None)

    def log_lebesgue_norm2(self) -> float:
        """``log int_{[0,1]^N} |<Phi(x)|Psi>|^2 dx`` -- the true density normaliser."""
        return self._transfer_log(LEBESGUE_M)

    def loglik(self, Phi: np.ndarray) -> np.ndarray:
        """``log( |<Phi|Psi>|^2 / <Psi|Psi> )`` per sample (the training objective's summand)."""
        return 2.0 * self.log_abs_overlap(Phi) - self.log_norm2()

    def score(self, Phi: np.ndarray) -> np.ndarray:
        """Anomaly score ``-log(|<Phi|Psi>|^2 / <Psi|Psi>)``; larger = more anomalous."""
        return -self.loglik(Phi)

    def to_dense(self) -> np.ndarray:
        """Full ``2^N`` amplitude vector.  Only for tests / N <= ~14."""
        if self.n_sites > 16:
            raise ValueError("refusing to densify more than 16 sites")
        v = self.cores[0][0]                                   # (2, r1)
        for A in self.cores[1:]:
            v = np.tensordot(v, A, axes=([-1], [0]))           # (..., 2, r)
        return v.reshape(-1)

    # -- canonical form and entanglement ---------------------------------------------
    def canonical_spectra(self) -> list[np.ndarray]:
        """Normalised squared singular values at each of the ``N - 1`` interior bonds."""
        c = [A.copy() for A in self.cores]
        n = len(c)
        for k in range(n - 1, 0, -1):                          # right-canonicalise
            r, d, rr = c[k].shape
            Q, R = np.linalg.qr(c[k].reshape(r, d * rr).T)   # M^T = Q R  =>  M = R^T Q^T
            c[k] = Q.T.reshape(-1, d, rr)                    # rows orthonormal
            c[k - 1] = np.einsum("asb,bc->asc", c[k - 1], R.T, optimize=True)
        out = []
        for k in range(n - 1):
            r, d, rr = c[k].shape
            U, S, Vt = np.linalg.svd(c[k].reshape(r * d, rr), full_matrices=False)
            p = S ** 2
            p = p / p.sum() if p.sum() > 0 else p
            out.append(p)
            c[k] = U.reshape(r, d, -1)
            c[k + 1] = np.einsum("ab,bsc->asc", np.diag(S) @ Vt, c[k + 1], optimize=True)
        return out

    def bond_entropies(self) -> np.ndarray:
        """Von-Neumann entanglement entropy (nats) of each interior bond."""
        out = []
        for p in self.canonical_spectra():
            q = p[p > 1e-15]
            out.append(float(-(q * np.log(q)).sum()))
        return np.array(out)

    def half_chain_entropy(self) -> float:
        e = self.bond_entropies()
        return float(e[len(e) // 2]) if len(e) else 0.0


# ---------------------------------------------------------------------------------------
# initialisation
# ---------------------------------------------------------------------------------------
def _bond_schedule(n: int, chi: int) -> list[int]:
    return [int(min(chi, 2 ** k, 2 ** (n - k))) for k in range(n + 1)]


def random_mps(n: int, chi: int, seed: int = 0, noise: float = 0.15) -> MPS:
    """Positive random initialisation.

    Because ``phi(x) >= 0`` componentwise on [0, 1], strictly positive cores guarantee
    ``<Phi(x)|Psi> > 0`` for every sample, which removes the ``1/<Phi|Psi>`` blow-up that a
    sign-random initialisation produces in the first sweeps.
    """
    rng = np.random.default_rng(seed)
    r = _bond_schedule(n, chi)
    cores = []
    for k in range(n):
        shape = (r[k], 2, r[k + 1])
        A = np.ones(shape) / np.sqrt(r[k]) * (1.0 + noise * rng.standard_normal(shape))
        cores.append(A)
    m = MPS(cores, name=f"mps_random_chi{chi}")
    _normalise_(m)
    return m


def _normalise_(m: MPS) -> None:
    """Rescale so that ``<Psi|Psi> = 1`` (the whole scale is absorbed into the first core)."""
    m.cores[0] = m.cores[0] * np.exp(-0.5 * m.log_norm2())


# ---------------------------------------------------------------------------------------
# environments
# ---------------------------------------------------------------------------------------
def _left_envs(cores, Phi):
    """``L[k]`` = per-sample contraction of sites ``0..k-1``, rescaled to unit norm."""
    M, n = Phi.shape[0], len(cores)
    L = [np.ones((M, 1))]
    logL = [np.zeros(M)]
    for k in range(n):
        v = np.einsum("ia,asb,is->ib", L[k], cores[k], Phi[:, k, :], optimize=True)
        nrm = np.linalg.norm(v, axis=1)
        safe = np.where(nrm < _TINY, 1.0, nrm)
        L.append(v / safe[:, None]); logL.append(logL[k] + np.log(safe))
    return L, logL


def _right_envs(cores, Phi):
    """``R[k]`` = per-sample contraction of sites ``k..N-1``, rescaled to unit norm."""
    M, n = Phi.shape[0], len(cores)
    R = [None] * (n + 1)
    logR = [None] * (n + 1)
    R[n] = np.ones((M, 1)); logR[n] = np.zeros(M)
    for k in range(n - 1, -1, -1):
        v = np.einsum("asb,is,ib->ia", cores[k], Phi[:, k, :], R[k + 1], optimize=True)
        nrm = np.linalg.norm(v, axis=1)
        safe = np.where(nrm < _TINY, 1.0, nrm)
        R[k] = v / safe[:, None]; logR[k] = logR[k + 1] + np.log(safe)
    return R, logR


def env_log_abs_overlap(cores, Phi, k: int) -> np.ndarray:
    """``log|<Phi|Psi>|`` assembled from the environments around the cut ``k`` (test helper)."""
    L, logL = _left_envs(cores, Phi)
    R, logR = _right_envs(cores, Phi)
    v = np.einsum("ia,ia->i", L[k], R[k])
    return logL[k] + logR[k] + np.log(np.maximum(np.abs(v), _TINY))


# ---------------------------------------------------------------------------------------
# DMRG-style two-site training
# ---------------------------------------------------------------------------------------
def _local_obj(E: np.ndarray, b: np.ndarray) -> float:
    psi = E @ b
    return float(2.0 * np.mean(np.log(np.maximum(np.abs(psi), _EPS))))


def _two_site_update(E: np.ndarray, b0: np.ndarray, n_inner: int, eta0: float, max_ls: int):
    """Maximise ``f(b) = (2/M) sum_i log|E_i . b| - log||b||^2`` on the unit sphere.

    ``f`` is scale invariant, so we keep ``||b|| = 1`` and do projected gradient ascent with a
    backtracking line search.  With the environments frozen this is the *exact* two-site
    objective, so the line search is exact too (no re-contraction of the rest of the chain).
    """
    b = b0 / max(np.linalg.norm(b0), _EPS)
    f = _local_obj(E, b)
    M = E.shape[0]
    for _ in range(n_inner):
        psi = E @ b
        inv = 1.0 / np.where(np.abs(psi) < _EPS, np.where(psi >= 0, _EPS, -_EPS), psi)
        g = (2.0 / M) * (E.T @ inv) - 2.0 * b
        g = g - (g @ b) * b                                   # project onto the tangent space
        gn = np.linalg.norm(g)
        if not np.isfinite(gn) or gn < 1e-14:
            break
        d = g / gn
        eta, improved = eta0, False
        for _ in range(max_ls):
            bn = b + eta * d
            bn = bn / np.linalg.norm(bn)
            fn = _local_obj(E, bn)
            if fn > f:
                b, f, improved = bn, fn, True
                break
            eta *= 0.5
        if not improved:
            break
    return b, f


def fit_mps(X: np.ndarray, chi: int, n_sweeps: int = 6, seed: int = 0, eta0: float = 0.2,
            n_inner: int = 2, max_ls: int = 12, X_val: np.ndarray | None = None,
            verbose: bool = False) -> MPS:
    """Train an MPS Born density model on benign data ``X`` (already scaled to [0, 1]).

    Objective (Han, Wang, Fan, Wang, Zhang, arXiv:1709.01662; the well-defined variant of the
    Wang-Roberts-Vidal-Leichenauer construction, arXiv:2006.02516):

        maximise  (1/M) sum_i log( |<Phi(x_i)|Psi>|^2 / <Psi|Psi> )

    by two-site DMRG sweeps.  The MPS is kept in mixed canonical form with the orthogonality
    centre on the two-site block, so ``<Psi|Psi> = ||B||^2`` and the local problem is exactly
    the scale-invariant ``f(B)`` above.  Each block is split back with an SVD truncated to
    ``chi``, which is where the bond dimension is enforced.  One sweep costs
    ``O(N * M * chi^2 * d)`` for the environments and gradients and ``O(N * chi^3 * d^3)`` for
    the SVDs.
    """
    t0 = time.perf_counter()
    Phi = feature_map(X)
    Phi_val = feature_map(X_val) if X_val is not None else None
    M, n, _ = Phi.shape
    m = random_mps(n, chi, seed=seed)
    cores = m.cores

    if n == 1:                                                # degenerate but well defined
        E = Phi[:, 0, :]
        b, _ = _two_site_update(E, cores[0].reshape(-1), n_inner * n_sweeps, eta0, max_ls)
        cores[0] = b.reshape(1, 2, 1)
        m.train_time_s = time.perf_counter() - t0
        return m

    L, logL = _left_envs(cores, Phi)
    R, logR = _right_envs(cores, Phi)

    def record(sweep):
        rec = {"sweep": sweep, "train_loglik": float(np.mean(m.loglik(Phi)))}
        if Phi_val is not None:
            rec["val_loglik"] = float(np.mean(m.loglik(Phi_val)))
        rec["bond_dims"] = m.bond_dims()
        m.history.append(rec)
        if verbose:
            print(f"  sweep {sweep}: {rec}")

    record(0)
    for sweep in range(1, n_sweeps + 1):
        for direction in ("right", "left"):
            ks = range(n - 1) if direction == "right" else range(n - 2, -1, -1)
            for k in ks:
                rl, rr = cores[k].shape[0], cores[k + 1].shape[2]
                B = np.einsum("asb,btc->astc", cores[k], cores[k + 1], optimize=True)
                E = np.einsum("ia,is,it,ic->iastc", L[k], Phi[:, k, :], Phi[:, k + 1, :],
                              R[k + 2], optimize=True).reshape(M, -1)
                b, _ = _two_site_update(E, B.reshape(-1), n_inner, eta0, max_ls)
                Bm = b.reshape(rl * 2, 2 * rr)
                U, S, Vt = np.linalg.svd(Bm, full_matrices=False)
                keep = int(min(chi, np.sum(S > S[0] * 1e-14) if S[0] > 0 else 1))
                keep = max(keep, 1)
                U, S, Vt = U[:, :keep], S[:keep], Vt[:keep]
                S = S / np.linalg.norm(S)                      # keep <Psi|Psi> = 1
                if direction == "right":
                    cores[k] = U.reshape(rl, 2, keep)
                    cores[k + 1] = (np.diag(S) @ Vt).reshape(keep, 2, rr)
                    v = np.einsum("ia,asb,is->ib", L[k], cores[k], Phi[:, k, :], optimize=True)
                    nrm = np.linalg.norm(v, axis=1); safe = np.where(nrm < _TINY, 1.0, nrm)
                    L[k + 1] = v / safe[:, None]; logL[k + 1] = logL[k] + np.log(safe)
                else:
                    cores[k] = (U @ np.diag(S)).reshape(rl, 2, keep)
                    cores[k + 1] = Vt.reshape(keep, 2, rr)
                    v = np.einsum("asb,is,ib->ia", cores[k + 1], Phi[:, k + 1, :], R[k + 2],
                                  optimize=True)
                    nrm = np.linalg.norm(v, axis=1); safe = np.where(nrm < _TINY, 1.0, nrm)
                    R[k + 1] = v / safe[:, None]; logR[k + 1] = logR[k + 2] + np.log(safe)
        L, logL = _left_envs(cores, Phi)                       # re-sync after the full sweep
        R, logR = _right_envs(cores, Phi)
        record(sweep)

    m.name = f"mps_chi{chi}"
    m.train_time_s = time.perf_counter() - t0
    return m


# ---------------------------------------------------------------------------------------
# cheap estimator: TT sketch of the kernel mean embedding
# ---------------------------------------------------------------------------------------
def mps_from_data(X: np.ndarray, chi: int) -> MPS:
    """One-pass "MPS from data" projection -- **not** a trained model and not TT rounding.

    Let ``|mu> = (1/M) sum_i |Phi(x_i)>`` be the mean embedded state.  Its exact score is

        -log |<Phi(x)|mu>|^2 + const  =  -2 log | (1/M) sum_i prod_j cos(pi (x_j - x_ij) / 2) |,

    i.e. a Parzen-window estimate with the product cosine kernel ``k(x, y) = prod_j cos(...)``
    (see ``kde_cosine_score``), because ``<phi(x_j)|phi(y_j)> = cos(pi (x_j - y_j) / 2)``.

    This routine builds a rank-``chi`` tensor train of ``|mu>`` by successive thin SVDs of the
    *left carrier* ``Z[(a, s), i] = G[a, i] phi(x_ij)[s]``, sweeping left to right and keeping
    ``chi`` singular values per bond.  Because it never forms the right-hand Gram it truncates
    the carrier rather than the unfolding of ``|mu>``: it is a **one-pass sketch**, exact when
    no truncation happens (``chi >= min(2^k, M)`` at every bond), quasi-optimal otherwise.
    Cost ``O(N M chi^2 d)``; no iteration, no learning rate.
    """
    t0 = time.perf_counter()
    Phi = feature_map(X)
    M, n, _ = Phi.shape
    G = np.full((1, M), 1.0 / M)
    cores = []
    for k in range(n):
        Z = np.einsum("ai,is->asi", G, Phi[:, k, :], optimize=True).reshape(-1, M)
        if k == n - 1:
            core = Z.sum(axis=1).reshape(G.shape[0], 2, 1)     # close the sample index
            cores.append(core)
            break
        U, S, Vt = np.linalg.svd(Z, full_matrices=False)
        keep = int(max(1, min(chi, np.sum(S > S[0] * 1e-14) if S[0] > 0 else 1)))
        U = U[:, :keep]
        cores.append(U.reshape(G.shape[0], 2, keep))
        G = U.T @ Z
    m = MPS(cores, name=f"mps_data_chi{chi}")
    m.train_time_s = time.perf_counter() - t0
    return m


def kde_cosine_score(X_train: np.ndarray, X: np.ndarray, block: int = 512) -> np.ndarray:
    """Exact ``chi = inf`` limit of :func:`mps_from_data`: ``-2 log mean_i k(x, x_i)``.

    ``k(x, y) = prod_j cos(pi (x_j - y_j) / 2) >= 0`` on ``[0, 1]^N``.
    """
    Xt = np.asarray(X_train, float); Xs = np.asarray(X, float)
    n = Xt.shape[1]
    out = np.empty(len(Xs))
    for s in range(0, len(Xs), block):
        Z = Xs[s:s + block]
        acc = np.ones((len(Z), len(Xt)))            # accumulate the product feature by feature
        for j in range(n):                          # (avoids an (block, M, N) temporary)
            acc *= np.cos(0.5 * np.pi * (Z[:, j, None] - Xt[None, :, j]))
        out[s:s + block] = -2.0 * np.log(np.maximum(acc.mean(axis=1), _TINY))
    return out


# ---------------------------------------------------------------------------------------
# product-state (chi = 1) reference, fitted per site independently
# ---------------------------------------------------------------------------------------
@dataclass
class ProductState:
    """Fully factorised model ``|Psi> = (x)_j v_j``; the ``chi = 1`` limit of the MPS.

    For ``chi = 1`` the objective separates over sites, so each ``v_j = [cos t, sin t]`` is
    fitted by a 1-D search over ``t`` -- the global optimum, independent of any sweep schedule.
    """
    thetas: np.ndarray
    train_time_s: float = 0.0
    name: str = "product_state"

    @staticmethod
    def fit(X: np.ndarray, grid: int = 721, refine: int = 3) -> "ProductState":
        t0 = time.perf_counter()
        Phi = feature_map(X)
        n = Phi.shape[1]
        th = np.empty(n)
        for j in range(n):
            lo, hi = 0.0, np.pi
            for _ in range(refine):
                ts = np.linspace(lo, hi, grid)
                v = np.stack([np.cos(ts), np.sin(ts)], axis=1)        # (grid, 2)
                p = Phi[:, j, :] @ v.T                                # (M, grid)
                f = 2.0 * np.mean(np.log(np.maximum(np.abs(p), _EPS)), axis=0)
                i = int(np.argmax(f))
                step = ts[1] - ts[0]
                lo, hi = ts[i] - step, ts[i] + step
                grid = 41
            th[j] = 0.5 * (lo + hi)
        ps = ProductState(th)
        ps.train_time_s = time.perf_counter() - t0
        return ps

    def to_mps(self) -> MPS:
        cores = [np.array([[[np.cos(t)], [np.sin(t)]]]) for t in self.thetas]
        return MPS(cores, name="product_state")

    def score(self, Phi: np.ndarray) -> np.ndarray:
        v = np.stack([np.cos(self.thetas), np.sin(self.thetas)], axis=1)   # (N, 2)
        p = np.einsum("ijs,js->ij", Phi, v)
        return -2.0 * np.sum(np.log(np.maximum(np.abs(p), _EPS)), axis=1)
