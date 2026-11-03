"""The cut estimator: exact term sum, Monte-Carlo QPD sampler, sign-removing controls, theory variances.

For k cut gates with QPDs {(c_t, L_t, R_t)} (γ_j = Σ|c_t| per cut, Γ = Π γ_j) and an observable that is a sum of
products f_L ⊗ f_R of Z monomials, one *draw* picks a term per cut with probability |c_t|/γ_j, runs the left and
the right fragment S times each, and returns

    X = const + Γ · σ · Σ_i w_i · ā_L,i · ā_R,i,      ā = (1/S) Σ_shots s·f(x),

with σ = Π sign(c_t) and s = Π (−1)^(outcomes of the drawn Z measurements) of that fragment. X is unbiased for
the observable of the un-cut circuit. For a single Z string with S = 1, X = ±Γ, so Var X = Γ² − ⟨O⟩² exactly."""
from __future__ import annotations

import math
import time
import zlib

import numpy as np
from qcore.stats import bootstrap_ci

from .circuits import CutProblem, Observable
from .fragments import ExhaustiveRequest, Fragment, SampleRequest


def stable_seed(*parts) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


def contract(XL: np.ndarray, XR: np.ndarray, Ws: list[np.ndarray], radL: list[int], radR: list[int]) -> np.ndarray:
    """Σ_{l, r} XL[l, a] Π_j W_j[l_j, r_j] XR[r, b] over all pattern pairs (mixed radix) -> (a, b)."""
    k = len(Ws)
    a, b = XL.shape[1], XR.shape[1]
    T = XL.reshape(radL + [a])
    for i, W in enumerate(Ws):
        T = np.moveaxis(np.tensordot(T, W, axes=([i], [0])), -1, i)
    return np.tensordot(T, XR.reshape(radR + [b]), axes=(list(range(k)), list(range(k))))


class CutEstimator:
    def __init__(self, prob: CutProblem, observables: list[Observable]):
        self.prob = prob
        self.obs = observables
        monos = {"L": [()], "R": [()]}
        self.obs_idx: list[list[tuple[float, int, int]]] = []
        for o in observables:
            lst = []
            for w, mono in o.terms:
                parts = {}
                for s in ("L", "R"):
                    loc = tuple(sorted(prob.observed[s][q] for q in mono if q in prob.observed[s]))
                    if loc not in monos[s]:
                        monos[s].append(loc)
                    parts[s] = monos[s].index(loc)
                assert sum(1 for q in mono if q in prob.observed["L"] or q in prob.observed["R"]) == len(mono)
                lst.append((w, parts["L"], parts["R"]))
            self.obs_idx.append(lst)
        self.monos = monos
        self.frag = {s: Fragment(prob, s, monos[s]) for s in ("L", "R")}
        self.Ws = [q.coupling() for q in prob.qpds]
        self.Wabs = [q.coupling(True) for q in prob.qpds]
        self.Pw = [q.coupling(True) / q.gamma for q in prob.qpds]
        self.Gamma = prob.gamma
        self.rad = {s: self.frag[s].radices for s in ("L", "R")}
        self.mom: dict | None = None

    # ------------------------------------------------------------------------------------------ exact
    def _c(self, XL, XR, Ws):
        if XL.ndim == 1:
            return float(contract(XL[:, None], XR[:, None], Ws, self.rad["L"], self.rad["R"])[0, 0])
        return contract(XL, XR, Ws, self.rad["L"], self.rad["R"])

    def enumerate(self, requests: dict | None = None) -> dict:
        """Run both fragment trees (all patterns), filling the sampling requests; store exact moments."""
        requests = requests or {"L": [], "R": []}
        t0 = time.perf_counter()
        self.mom = {s: self.frag[s].run(requests[s]) for s in ("L", "R")}
        self.t_tree = time.perf_counter() - t0
        return self.mom

    def exact(self) -> dict:
        """Exact term sum (decomposition error only), the exact expectation of each control, and the exact
        per-draw variance at S = 1 for observables whose square is computable from the stored moments."""
        mL, mR = self.mom["L"], self.mom["R"]
        t0 = time.perf_counter()
        E = self._c(mL["mS"], mR["mS"], self.Ws)
        E_nomeas = self._c(mL["mU"], mR["mU"], self.Ws)
        E_nosign = self._c(mL["mU"], mR["mU"], self.Wabs)
        out = {}
        for o, idx in zip(self.obs, self.obs_idx):
            v = o.const + sum(w * E[i, j] for w, i, j in idx)
            rec = {"cut_exact": float(v),
                   "control_no_meas_sign": float(o.const + sum(w * E_nomeas[i, j] for w, i, j in idx)),
                   "control_no_sign": float(o.const + sum(w * E_nosign[i, j] for w, i, j in idx)),
                   "control_random_sign": float(o.const)}
            if o.pauli_product:
                rec["var_theory_S1"] = float(self.Gamma ** 2 - v ** 2)
            elif o.name == "M":
                n = self.prob.n
                ones_L = np.ones(len(mL["u1"])); ones_R = np.ones(len(mR["u1"]))
                e2 = (self._c(mL["u2"], ones_R, self.Pw) + 2 * self._c(mL["u1"], mR["u1"], self.Pw)
                      + self._c(ones_L, mR["u2"], self.Pw)) / n ** 2
                rec["var_theory_S1"] = float(self.Gamma ** 2 * e2 - v ** 2)
            out[o.name] = rec
        self.t_contract = time.perf_counter() - t0
        return out

    def var_theory_product(self, o_index: int, S: int) -> float:
        """Exact per-draw variance of a single-product observable with S shots per fragment per draw:
        Γ² Σ_t p_t (μ_L² + (1 − μ_L²)/S)(μ_R² + (1 − μ_R²)/S) − ⟨O⟩² (Z monomials: E[f²] = 1)."""
        (w, i, j), = self.obs_idx[o_index]
        muL = self.mom["L"]["mS"][:, i]; muR = self.mom["R"]["mS"][:, j]
        aL = muL ** 2 * (1 - 1 / S) + 1 / S
        aR = muR ** 2 * (1 - 1 / S) + 1 / S
        v = self.obs[o_index].const + w * self._c(muL, muR, self.Ws)
        return float(w ** 2 * self.Gamma ** 2 * self._c(aL, aR, self.Pw) - v ** 2)

    def _apply_W_right(self, xR: np.ndarray, Ws: list[np.ndarray]) -> np.ndarray:
        """g[l] = Σ_r Π_j W_j[l_j, r_j] xR[r] (a vector over left patterns)."""
        T = xR.reshape(self.rad["R"])
        for i, W in enumerate(Ws):
            T = np.moveaxis(np.tensordot(T, W, axes=([i], [1])), -1, i)
        return T.reshape(-1)

    def var_theory_exhaustive(self, o_index: int, S: int) -> float:
        """Exact variance of the 'every sub-experiment S shots' estimate E = w Σ_{l,r} ā_L[l] W[l,r] ā_R[r] of a
        single-product observable (all ā independent, Var ā = (1 − μ²)/S for Z strings):
        Var E = w² [Σ_l v_L (W μ_R)_l² + Σ_r v_R (μ_L W)_r² + Σ_{l,r} v_L W² v_R]."""
        (w, i, j), = self.obs_idx[o_index]
        muL = self.mom["L"]["mS"][:, i]; muR = self.mom["R"]["mS"][:, j]
        vL = (1 - muL ** 2) / S; vR = (1 - muR ** 2) / S
        gL = self._apply_W_right(muR, self.Ws)
        # μ_L W as a vector over right patterns: contract μ_L with W along the left indices
        T = muL.reshape(self.rad["L"])
        for ax, W in enumerate(self.Ws):
            T = np.moveaxis(np.tensordot(T, W, axes=([ax], [0])), -1, ax)
        gR = T.reshape(-1)
        cross = self._c(vL, vR, [W ** 2 for W in self.Ws])
        return float(w ** 2 * (np.dot(vL, gL ** 2) + np.dot(vR, gR ** 2) + cross))

    # ------------------------------------------------------------------------------------------ sampling
    def draw(self, n_draws: int, rng: np.random.Generator) -> dict:
        k = self.prob.k
        T = np.empty((n_draws, k), dtype=np.int64)
        for j, q in enumerate(self.prob.qpds):
            T[:, j] = rng.choice(len(q.terms), size=n_draws, p=q.probs)
        flat = {"L": np.zeros(n_draws, np.int64), "R": np.zeros(n_draws, np.int64)}
        sigma = np.ones(n_draws)
        for j, q in enumerate(self.prob.qpds):
            flat["L"] += q.lidx[T[:, j]] * self.frag["L"].strides[j]
            flat["R"] += q.ridx[T[:, j]] * self.frag["R"].strides[j]
            sigma *= q.signs[T[:, j]]
        groups = {}
        for s in ("L", "R"):
            order = np.argsort(flat[s], kind="stable")
            u, start = np.unique(flat[s][order], return_index=True)
            groups[s] = {int(p): rows for p, rows in zip(u, np.split(order, start[1:]))}
        return {"T": T, "sigma": sigma, "groups": groups, "n": n_draws}

    def requests(self, d: dict, S: int, seed: int) -> dict:
        return {s: SampleRequest(d["groups"][s], d["n"], S, self.frag[s].nF,
                                 np.random.default_rng([seed, 0 if s == "L" else 1, S])) for s in ("L", "R")}

    def per_draw(self, d: dict, rq: dict, rng_sign: np.random.Generator | None = None) -> dict:
        """Per-draw estimates of every observable (the estimator and, if rng_sign is given, the three controls)."""
        aSL, aSR = rq["L"].aS, rq["R"].aS
        aUL, aUR = rq["L"].aU, rq["R"].aU
        xi = None if rng_sign is None else rng_sign.choice([-1.0, 1.0], size=d["n"])
        out = {}
        for o, idx in zip(self.obs, self.obs_idx):
            prod = sum(w * aSL[:, i] * aSR[:, j] for w, i, j in idx)
            rec = {"est": o.const + self.Gamma * d["sigma"] * prod}
            if xi is not None:
                prodU = sum(w * aUL[:, i] * aUR[:, j] for w, i, j in idx)
                rec["control_no_meas_sign"] = o.const + self.Gamma * d["sigma"] * prodU
                rec["control_no_sign"] = o.const + self.Gamma * prodU
                rec["control_random_sign"] = o.const + self.Gamma * xi * prodU
            out[o.name] = rec
        return out

    def exhaustive(self, R: int, S: int, seed: int) -> dict:
        """'Run every sub-experiment S times': R repetitions; per repetition the estimate is the full term sum
        with sampled fragment means. Returns per-observable arrays of R estimates (cost = n_patterns·S shots)."""
        reqs = {s: [ExhaustiveRequest(R, S, self.frag[s].n_patterns, self.frag[s].nF,
                                      np.random.default_rng([seed, 7 if s == "L" else 8, S]))] for s in ("L", "R")}
        for s in ("L", "R"):
            self.frag[s].run(reqs[s], moments=False)
        aL, aR = reqs["L"][0].aS, reqs["R"][0].aS                 # (P, R, nF)
        out = {o.name: np.zeros(R) for o in self.obs}
        for r in range(R):
            E = self._c(aL[:, r, :], aR[:, r, :], self.Ws)
            for o, idx in zip(self.obs, self.obs_idx):
                out[o.name][r] = o.const + sum(w * E[i, j] for w, i, j in idx)
        return out


# ---------------------------------------------------------------------------------------------- statistics
def block_stats(x: np.ndarray, R: int, exact: float, seed: int = 0) -> dict:
    """x: per-draw (or per-shot) values, R contiguous blocks = R independent repetitions of the estimate.
    Returns the per-draw variance (mean of block variances, bootstrap CI over blocks), per-repetition errors
    (bias = mean error with a bootstrap CI over repetitions, RMSE) and the shots needed for SE 0.02."""
    x = np.asarray(x, float)
    N = len(x) // R
    blocks = x[: N * R].reshape(R, N)
    est = blocks.mean(1)
    err = est - exact
    bv = blocks.var(1, ddof=1)
    v, vlo, vhi = bootstrap_ci(bv, seed=seed)
    b, blo, bhi = bootstrap_ci(err, seed=seed + 1)
    return {"var_per_draw": v, "var_ci": [vlo, vhi], "bias": b, "bias_ci": [blo, bhi],
            "rmse": float(np.sqrt(np.mean(err ** 2))), "se_mean_of_reps": float(est.std(ddof=1) / math.sqrt(R)),
            "draws_per_rep": N, "reps": R, "shots_for_se_0.02": v / 0.02 ** 2,
            "shots_for_se_0.02_ci": [vlo / 0.02 ** 2, vhi / 0.02 ** 2]}


def full_circuit_moments(p: np.ndarray, n: int, monos: list[tuple[int, ...]]) -> dict[tuple, float]:
    """Exact ⟨Π Z_q⟩ from the full probability vector (big-endian), one marginal per monomial."""
    out = {}
    for mono in monos:
        if not mono:
            out[mono] = 1.0; continue
        qs = sorted(mono)
        shape, axes, last = [], [], 0
        for q in qs:
            shape += [2 ** (q - last), 2]; axes.append(len(shape) - 1); last = q + 1
        shape.append(2 ** (n - last))
        t = p.reshape(shape)
        marg = t.sum(axis=tuple(i for i in range(len(shape)) if i not in axes))
        sign = np.ones([2] * len(qs))
        for d in range(len(qs)):
            sh = [1] * len(qs); sh[d] = 2
            sign = sign * np.array([1.0, -1.0]).reshape(sh)
        out[mono] = float((marg * sign).sum())
    return out


def observable_exact(o: Observable, mom: dict[tuple, float]) -> float:
    return float(o.const + sum(w * mom[tuple(sorted(m))] for w, m in o.terms))


def counts_to_bits(counts: dict[str, int], rng: np.random.Generator) -> np.ndarray:
    """Expand qubit-ordered counts into a shuffled (shots, n) 0/1 array."""
    keys = list(counts)
    reps = np.array([counts[k] for k in keys])
    B = np.array([[c == "1" for c in k] for k in keys], dtype=np.int8)
    rows = np.repeat(np.arange(len(keys)), reps)
    rng.shuffle(rows)
    return B[rows]


def observable_per_shot(o: Observable, bits: np.ndarray) -> np.ndarray:
    Z = 1.0 - 2.0 * bits
    v = np.full(bits.shape[0], o.const)
    for w, m in o.terms:
        v = v + w * np.prod(Z[:, list(m)], axis=1)
    return v
