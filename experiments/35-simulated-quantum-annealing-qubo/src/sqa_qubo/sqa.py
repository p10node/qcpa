"""Path-integral Monte Carlo simulated quantum annealing (SQA) and a numpy simulated annealing that shares its kernel.

Transverse-field Ising model H(t) = sum_{i<j} J_ij s_i s_j + sum_i h_i s_i - Gamma(t) sum_i sigma^x_i. The Suzuki-Trotter
decomposition with P imaginary-time slices at temperature T gives the classical weight exp(-H_P / (P T)) with

    H_P = sum_k E(s^k) - J_perp sum_k sum_i s_i^k s_i^{k+1},   J_perp = -(P T / 2) ln tanh(Gamma / (P T))   (periodic in k)

(Santoro, Martonak, Tosatti, Car, Science 295, 2427 (2002); Martonak, Santoro, Tosatti, PRB 66, 094203 (2002);
Heim, Ronnow, Isakov, Troyer, Science 348, 215 (2015)). Gamma is annealed linearly from Gamma0 to Gamma1 at fixed T.
Moves: Metropolis single-spin flips of one spin in one slice (local) and optional flips of one spin in all slices
at once (global; the slice coupling is unchanged by a global flip). Local fields f_i^k = h_i + sum_j J_ij s_j^k are
kept incrementally: an accepted flip of spin i updates only the fields of i's neighbours.

Vectorisation: R independent reads x P slices are updated together. The interaction graph is greedily coloured; the
spins of one colour class are mutually uncoupled and are proposed together (equivalent to proposing them one after
the other). Classes are visited in a random order each sweep and adjacent slices work on *different* classes at the
same micro-step, so no two simultaneously updated spins are coupled (within a slice or along imaginary time) and
every micro-step is an exact sequential Metropolis update in some order.
With the slice coupling set to zero and the temperature annealed instead, the same kernel is a plain SA on R x P
independent chains (the 'decoupled-slices' control).

Units: the problem is divided by the QUBO's largest |coefficient| (linear a_i or pair b_ij of
sum_i a_i x_i + sum_{i<j} b_ij x_i x_j) before annealing, so T and Gamma are in units of that coefficient.
"""
from __future__ import annotations
import time
import numpy as np


# ----------------------------------------------------------------------------- QUBO <-> Ising
def qubo_to_ising(Q: np.ndarray, offset: float = 0.0):
    """x = (1 - s)/2, s in {+1, -1}.  x^T Q x + offset = sum_{i<j} J_ij s_i s_j + sum_i h_i s_i + c,
    with J symmetric, zero diagonal (the pair sum runs over i < j). (Copied from experiment 27.)"""
    Qs = (Q + Q.T) / 2.0
    d = np.diag(Qs).copy()
    off = Qs.copy(); np.fill_diagonal(off, 0.0)
    J = off / 2.0
    h = -d / 2.0 - off.sum(axis=1) / 2.0
    c = offset + d.sum() / 2.0 + np.triu(off, 1).sum() / 2.0
    return h, J, c


def ising_energy(h, J, c, s) -> np.ndarray:
    """E(s) for s of shape (..., N)."""
    s = np.asarray(s, float)
    return 0.5 * np.einsum("...i,ij,...j->...", s, J, s) + s @ h + c


def qubo_energies(Q: np.ndarray, offset: float, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, float)
    return np.einsum("...i,ij,...j->...", X, Q, X) + offset


# ----------------------------------------------------------------------------- SQA ingredients
def jperp(gamma, P: int, T: float):
    """Imaginary-time coupling J_perp = -(P T / 2) ln tanh(Gamma / (P T)) (> 0, ferromagnetic; -> inf as Gamma -> 0)."""
    x = np.asarray(gamma, float) / (P * T)
    with np.errstate(divide="ignore"):
        return -0.5 * P * T * np.log(np.tanh(x))


def delta_h(s, f, nb, jp):
    """Change of H_P when spin s (local field f, sum of its two imaginary-time neighbours nb) flips.
    Problem part: -2 s f (classical dE); slice part: +2 J_perp s nb.  With P = 1 the caller passes nb = 0."""
    return 2.0 * s * (jp * nb - f)


def metropolis_accept(dH, temp, u):
    """Metropolis rule min(1, exp(-dH / temp)) written as a threshold on u in (0, 1]: accept iff dH <= -temp ln u."""
    return dH <= -temp * np.log(u)


def colour_classes(J: np.ndarray, min_classes: int = 3):
    """Greedy colouring of the interaction graph (J_ij != 0): spins in one class are mutually uncoupled, so a class
    can be updated simultaneously -- equivalent to updating its spins one after another. Returns padded member
    indices (C, cmax) (padding = dummy index N) and a validity mask. Classes are split until there are >= min_classes
    (adjacent Trotter slices must be able to work on different classes)."""
    N = J.shape[0]
    colour = -np.ones(N, int)
    order = np.argsort(-(J != 0).sum(axis=1), kind="stable")          # largest degree first
    for i in order:
        used = set(colour[np.flatnonzero(J[i])].tolist())
        c = 0
        while c in used:
            c += 1
        colour[i] = c
    classes = [list(np.flatnonzero(colour == c)) for c in range(colour.max() + 1)]
    while len(classes) < min(min_classes, N):
        classes.sort(key=len); big = classes.pop()
        classes += [big[: len(big) // 2], big[len(big) // 2:]]
    cmax = max(len(c) for c in classes)
    members = np.full((len(classes), cmax), N, dtype=np.intp); valid = np.zeros((len(classes), cmax), bool)
    for k, c in enumerate(classes):
        members[k, :len(c)] = c; valid[k, :len(c)] = True
    return members, valid


def slice_offsets(P: int) -> np.ndarray:
    """Class offsets per slice so that adjacent slices (periodic) never work on the same class at the same micro-step."""
    if P == 1:
        return np.zeros(1, np.intp)
    off = (np.arange(P) % 2).astype(np.intp)
    if P % 2 == 1:
        off[-1] = 2
    return off


def neighbour_lists(J: np.ndarray):
    """Padded neighbour lists (N, dmax) of the interaction graph; padding points at the dummy spin N with weight 0."""
    N = J.shape[0]
    nz = [np.flatnonzero(J[i]) for i in range(N)]
    dmax = max(1, max((len(a) for a in nz), default=1))
    nbr = np.full((N + 1, dmax), N, dtype=np.intp); w = np.zeros((N + 1, dmax))
    for i, a in enumerate(nz):
        nbr[i, :len(a)] = a; w[i, :len(a)] = J[i, a]
    return nbr, w


def anneal_chains(h, J, R: int, P: int, temps, jps, rng: np.random.Generator, global_moves: bool = False,
                  init: np.ndarray | None = None, return_counts: bool = False, sparse: bool | None = None):
    """Core Metropolis kernel on spins S in {+1,-1}^{P x R x N} (layout: slice, read, spin) with slice coupling
    jps[step] and acceptance temperature temps[step] (SQA: temps = P*T, jps = J_perp(Gamma(step)); SA: jps = 0 and
    temps = the SA schedule, the P 'slices' then being independent chains). One Monte Carlo step = one sweep in which
    every spin of every slice gets one Metropolis proposal: colour classes are visited in a random order, slice k
    working on class (t + offset_k) mod C at micro-step t. Local fields F = h + J s are updated incrementally after
    each micro-step from the flipped spins' couplings only: sparse=True scatters O(degree) updates per *accepted* flip
    (np.add.at over padded neighbour lists); sparse=False adds the flipped spins' dense coupling rows in one batched
    matmul (faster when the interaction graph is dense). Both give the same trajectory; None picks sparse when the
    maximum degree is <= N/4.
    Returns the final spins with shape (R, P, N) (and optionally the numbers of proposals and accepted flips)."""
    h = np.asarray(h, float); J = np.asarray(J, float)
    N = h.shape[0]
    members, valid = colour_classes(J)
    C = members.shape[0]
    Jpad = np.zeros((N + 1, N + 1)); Jpad[:N, :N] = J                 # dummy spin N: no couplings, never flips
    nbr, w = neighbour_lists(J)
    if sparse is None:
        sparse = nbr.shape[1] <= max(1, N // 4)
    S = np.ones((P, R, N + 1))
    if init is None:
        S[:, :, :N] = rng.choice(np.array([-1.0, 1.0]), size=(P, R, N))
    else:
        S[:, :, :N] = np.transpose(np.asarray(init, float), (1, 0, 2))
    F = S @ Jpad; F[:, :, :N] += h
    kk = np.arange(P); km = (kk - 1) % P; kp = (kk + 1) % P
    K3, Km3, Kp3 = kk[:, None, None], km[:, None, None], kp[:, None, None]
    R3 = np.arange(R)[None, :, None]
    off = slice_offsets(P) if P > 1 else np.zeros(1, np.intp)
    n_prop = 0; n_acc = 0
    for temp, jp in zip(temps, jps):
        order = rng.permutation(C)
        thr = -temp * np.log1p(-rng.random((C, P, R, members.shape[1])))  # accept iff dH <= thr   (u = 1 - U in (0, 1])
        coupled = P > 1 and jp != 0.0
        for t in range(C):
            cls = order[(t + off) % C] if coupled else np.full(P, order[t])
            M = members[cls]                                              # (P, cmax)
            M3 = M[:, None, :]
            s = S[K3, R3, M3]
            f = F[K3, R3, M3]
            if coupled:
                dH = 2.0 * s * (jp * (S[Km3, R3, M3] + S[Kp3, R3, M3]) - f)
            else:
                dH = -2.0 * s * f
            acc = (dH <= thr[t]) & valid[cls][:, None, :]
            ds = np.where(acc, -2.0 * s, 0.0)
            S[K3, R3, M3] += ds
            if sparse:
                kz, rz, mz = np.nonzero(acc)
                if kz.size:
                    spin = M[kz, mz]
                    np.add.at(F, (kz[:, None], rz[:, None], nbr[spin]), ds[kz, rz, mz][:, None] * w[spin])
            else:
                F += np.matmul(ds, Jpad[M])                               # (P,R,cmax) @ (P,cmax,N+1)
            if return_counts:
                n_acc += int(np.count_nonzero(acc))
        n_prop += N * R * P
        if global_moves and P > 1:
            gthr = -temp * np.log1p(-rng.random((C, R, members.shape[1])))
            for t, c in enumerate(rng.permutation(C)):
                m = members[c]
                s = S[:, :, m]
                dH = (-2.0 * s * F[:, :, m]).sum(axis=0)                  # (R, cmax); slice coupling unchanged
                acc = (dH <= gthr[t]) & valid[c][None, :]
                ds = np.where(acc[None, :, :], -2.0 * s, 0.0)
                S[:, :, m] += ds
                if sparse:
                    rz, mz = np.nonzero(acc)
                    if rz.size:
                        spin = m[mz]
                        np.add.at(F, (slice(None), rz[:, None], nbr[spin]), ds[:, rz, mz][:, :, None] * w[spin][None])
                else:
                    F += ds @ Jpad[m]
                if return_counts:
                    n_acc += int(np.count_nonzero(acc)) * P
            n_prop += N * R * P                                           # a global move reads P local fields
    out = np.transpose(S[:, :, :N], (1, 0, 2)).copy()
    if return_counts:
        return out, n_prop, n_acc
    return out


def qubo_scale(Q: np.ndarray) -> float:
    """Largest |coefficient| of the QUBO written as sum_i a_i x_i + sum_{i<j} b_ij x_i x_j (b_ij = Q_ij + Q_ji)."""
    Q = np.asarray(Q, float)
    pair = np.triu(Q + Q.T, 1)
    return float(max(np.abs(np.diag(Q)).max(initial=0.0), np.abs(pair).max(initial=0.0))) or 1.0


def _normalised_ising(qubo):
    h, J, c = qubo_to_ising(np.asarray(qubo.Q, float), float(qubo.offset))
    scale = qubo_scale(qubo.Q)
    return h / scale, J / scale, c, scale


def _best_slice(qubo, S):
    """Decode every slice, return per read the lowest-QUBO-energy slice (R, N) and its energy."""
    X = ((1 - S) / 2).astype(np.int8)                                 # (R, P, N)
    E = qubo_energies(np.asarray(qubo.Q, float), float(qubo.offset), X)
    b = np.argmin(E, axis=1)
    r = np.arange(S.shape[0])
    return X[r, b].astype(int), E[r, b]


def sqa_sample(qubo, R: int = 32, P: int = 32, T: float = 0.05, steps: int = 128, gamma0: float = 3.0,
               gamma1: float = 1e-3, seed: int = 0, global_moves: bool = False) -> dict:
    """SQA on a qcore QUBO. `steps` Monte Carlo steps (each = one local sweep over all P slices, plus one global sweep
    if global_moves). Budget in single-spin proposals: R * steps * P * N (x2 with global moves)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    h, J, c, scale = _normalised_ising(qubo)
    gammas = np.linspace(gamma0, gamma1, steps)
    temps = np.full(steps, P * T)
    jps = jperp(gammas, P, T) if P > 1 else np.zeros(steps)
    S, n_prop, n_acc = anneal_chains(h, J, R, P, temps, jps, rng, global_moves=global_moves, return_counts=True)
    X, E = _best_slice(qubo, S)
    return {"samples": X, "energies": E, "time_s": time.perf_counter() - t0, "n_proposals": n_prop,
            "acceptance": n_acc / max(n_prop, 1), "scale": scale,
            "slice_agreement": float(np.mean(np.all(S == S[:, :1], axis=2)))}


def sa_default_temps(h, J):
    """neal-style default range: hot = 50 % acceptance of the largest possible dE, cold = 1 % of the smallest."""
    max_de = 2.0 * float(np.max(np.abs(h) + np.abs(J).sum(axis=1)))
    coeffs = np.concatenate([np.abs(h[h != 0]), np.abs(J[np.triu_indices_from(J, 1)])])
    coeffs = coeffs[coeffs > 0]
    min_de = 2.0 * float(coeffs.min()) if coeffs.size else 1.0
    return max_de / np.log(2.0), min_de / np.log(100.0)


def sa_numpy_sample(qubo, R: int = 32, chains: int = 1, sweeps: int = 1000, seed: int = 0,
                    T_hot: float | None = None, T_cold: float | None = None) -> dict:
    """Numpy Metropolis SA with a geometric schedule on R reads x `chains` independent chains (the SQA kernel with the
    slice coupling removed). Each read returns its best chain. Budget: R * chains * sweeps * N proposals."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    h, J, c, scale = _normalised_ising(qubo)
    th, tc = sa_default_temps(h, J)
    T_hot = th if T_hot is None else T_hot; T_cold = tc if T_cold is None else T_cold
    temps = T_hot * (T_cold / T_hot) ** (np.arange(sweeps) / max(1, sweeps - 1))
    S, n_prop, n_acc = anneal_chains(h, J, R, chains, temps, np.zeros(sweeps), rng, return_counts=True)
    X, E = _best_slice(qubo, S)
    return {"samples": X, "energies": E, "time_s": time.perf_counter() - t0, "n_proposals": n_prop,
            "acceptance": n_acc / max(n_prop, 1), "T_hot": T_hot, "T_cold": T_cold, "scale": scale}
