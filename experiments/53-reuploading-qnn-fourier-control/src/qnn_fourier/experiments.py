"""Job functions for run.py. Each job is self-seeded (results do not depend on the worker count) and top-level
so that a ProcessPoolExecutor can run it."""
from __future__ import annotations

import time

import numpy as np
from qcore.optim import lbfgs

from . import baselines as B
from .data import TASKS, make, f_in_spectrum, f_product_2d, g_cls_4d, g_teacher_4d
from .fourier import (accessible_spectrum, fft_coeffs, frequency_set, fourier_features, grid, numerical_rank,
                      prior_feature_scales, projection_floor_1d, ridge_loo, omp_select)
from .qnn import QNN, random_theta
from .train import (evals_per_step, loss_and_grad, random_search, train_exact, train_shots, ShotEstimator)


def model_for(task: str, n: int, L: int) -> QNN:
    return QNN(n, L, "z0", one_d=TASKS[task].d == 1)


def init_rng(seed: int, n: int, L: int, stream: int):
    return np.random.default_rng([seed, stream, n, L])


_SPEC_CACHE: dict = {}


def spectrum_of(q: QNN, M: int = 256) -> dict:
    """Accessible spectrum (fixed sampling seed 0, so identical for every task seed)."""
    key = (q.n, q.L, q.readout, q.one_d, M)
    if key not in _SPEC_CACHE:
        _SPEC_CACHE[key] = accessible_spectrum(q, M=M, seed=0)
    return _SPEC_CACHE[key]


# ----------------------------------------------------------------------------------- main task job
def task_job(task: str, n: int, L: int, seed: int, steps: int, lr: float, n_train: int | None = None,
             n_test: int | None = None, arms: tuple | None = None) -> dict:
    D = make(task, seed, n_train=n_train, n_test=n_test); spec = TASKS[task]
    q = model_for(task, n, L); P = q.n_params; sp = spectrum_of(q); F = sp["freqs"]
    Xtr, ytr, Xte, yte = D["Xtr"], D["ytr"], D["Xte"], D["yte"]
    reg = spec.kind == "reg"
    score = (lambda pred, y: B.mse(pred, y)) if reg else (lambda pred, y: B.acc(pred, y))
    out = {"task": task, "n": n, "L": L, "seed": seed, "P": P, "degrees": sp["bound_degrees"], "n_fourier": 1 + 2 * len(F),
           "max_frequency": [int(v) for v in np.abs(F).max(axis=0)],
           "n_train": len(ytr), "n_test": len(yte), "metric": "mse" if reg else "accuracy", "arms": {}}
    want = (lambda a: True) if arms is None else (lambda a: a in arms)
    Ptr, Pte = fourier_features(Xtr, F), fourier_features(Xte, F)

    # --- QNN, Adam on exact parameter-shift gradients
    th0 = random_theta(q, init_rng(seed, n, L, 1))
    th, info = train_exact(q, Xtr, ytr, th0, steps, lr)
    ftr, fte = q.forward(th, Xtr), q.forward(th, Xte)
    out["arms"]["qnn"] = {"test": score(fte, yte), "train_mse": B.mse(ftr, ytr), "n_params": P, "train_s": info["train_s"],
                          "circuit_evals": info["circuit_evals"]}
    if not reg:
        out["arms"]["qnn"]["train_acc"] = B.acc(ftr, ytr)
    out["qnn_curve"] = [float(v) for v in info["train_curve"][::max(1, steps // 100)]]
    w_ols = np.linalg.lstsq(Ptr, ytr, rcond=None)[0]
    out["ols_train_mse"] = B.mse(Ptr @ w_ols, ytr)
    out["optimisation_gap"] = out["arms"]["qnn"]["train_mse"] - out["ols_train_mse"]
    if reg and spec.d == 1:
        out["truncation_floor"] = projection_floor_1d(spec.fn, int(F.max()))

    # --- random-search control: best of K uniform theta at the training run's evaluation budget
    if want("qnn_random_search"):
        K = steps * evals_per_step(q)
        thr, ri = random_search(q, Xtr, ytr, K, init_rng(seed, n, L, 2))
        out["arms"]["qnn_random_search"] = {"test": score(q.forward(thr, Xte), yte), "train_mse": ri["train_mse"], "n_params": P,
                                            "train_s": ri["train_s"], "draws": K, "circuit_evals": ri["circuit_evals"]}

    sc = prior_feature_scales(sp)
    if reg:
        r = B.fourier_ridge(Xtr, ytr, Xte, F)
        out["arms"]["fourier_ridge"] = {"test": B.mse(r["pred_te"], yte), "train_mse": B.mse(r["pred_tr"], ytr),
                                        "n_params": r["n_params"], "lambda": r["lambda"], "train_s": r["train_s"]}
        t0 = time.perf_counter(); w, lam, _ = ridge_loo(Ptr * sc, ytr)
        out["arms"]["fourier_ridge_qnn_prior"] = {"test": B.mse((Pte * sc) @ w, yte), "train_mse": B.mse((Ptr * sc) @ w, ytr),
                                                  "n_params": Ptr.shape[1], "lambda": lam, "train_s": time.perf_counter() - t0}
        if r["n_params"] > P:
            s = B.fourier_sparse(Xtr, ytr, Xte, F, P)
            out["arms"]["fourier_sparse_P"] = {"test": B.mse(s["pred_te"], yte), "train_mse": B.mse(s["pred_tr"], ytr),
                                               "n_params": s["n_params"], "lambda": s["lambda"], "train_s": s["train_s"]}
        f = B.rff_ridge(Xtr, ytr, Xte, P - 1, init_rng(seed, n, L, 4))
        out["arms"]["rff_ridge_P"] = {"test": B.mse(f["pred_te"], yte), "train_mse": B.mse(f["pred_tr"], ytr), "n_params": f["n_params"],
                                      "scale": f["scale"], "train_s": f["train_s"]}
        k = B.rbf_krr(Xtr, ytr, Xte)
        out["arms"]["rbf_krr"] = {"test": B.mse(k["pred_te"], yte), "train_mse": B.mse(k["pred_tr"], ytr), "n_params": k["n_params"],
                                  "gamma": k["gamma"], "alpha": k["alpha"], "train_s": k["train_s"]}
    else:
        r = B.logistic(Ptr, ytr, Pte)
        out["arms"]["logreg_fourier"] = {"test": B.acc(r["score_te"], yte), "train_acc": B.acc(r["score_tr"], ytr),
                                         "n_params": r["n_params"], "C": r["C"], "train_s": r["train_s"]}
        r = B.logistic(Ptr * sc, ytr, Pte * sc)
        out["arms"]["logreg_fourier_qnn_prior"] = {"test": B.acc(r["score_te"], yte), "train_acc": B.acc(r["score_tr"], ytr),
                                                   "n_params": r["n_params"], "C": r["C"], "train_s": r["train_s"]}
        t0 = time.perf_counter(); sel = omp_select(Ptr, ytr, P); ts = time.perf_counter() - t0
        r = B.logistic(Ptr[:, sel], ytr, Pte[:, sel])
        out["arms"]["logreg_fourier_sparse_P"] = {"test": B.acc(r["score_te"], yte), "train_acc": B.acc(r["score_tr"], ytr),
                                                  "n_params": r["n_params"], "C": r["C"], "train_s": r["train_s"] + ts}
        r = B.logistic_rff(Xtr, ytr, Xte, P - 1, init_rng(seed, n, L, 4))
        out["arms"]["logreg_rff_P"] = {"test": B.acc(r["score_te"], yte), "train_acc": B.acc(r["score_tr"], ytr),
                                       "n_params": r["n_params"], "scale": r["scale"], "train_s": r["train_s"]}
        k = B.rbf_krr(Xtr, ytr, Xte)
        out["arms"]["rbf_krr"] = {"test": B.acc(k["pred_te"], yte), "train_acc": B.acc(k["pred_tr"], ytr), "n_params": k["n_params"],
                                  "gamma": k["gamma"], "alpha": k["alpha"], "train_s": k["train_s"]}
        r = B.logistic_raw(Xtr, ytr, Xte)
        out["arms"]["logreg_raw"] = {"test": B.acc(r["score_te"], yte), "train_acc": B.acc(r["score_tr"], ytr),
                                     "n_params": r["n_params"], "C": r["C"], "train_s": r["train_s"]}
        out["majority_test"] = float(max(np.mean(yte > 0), np.mean(yte < 0)))
    return out


# ----------------------------------------------------------------------------------- (b) spectrum extraction
def spectrum_job(n: int, L: int, M: int, N: int, seed: int) -> dict:
    """1-D model (same x on every qubit): FFT of f on an N-point grid at M random theta."""
    q = QNN(n, L, "z0", one_d=True); rng = np.random.default_rng([seed, 10, n, L])
    Th = random_theta(q, rng, M)
    C = fft_coeffs(q.forward(Th, grid(N)))                    # (M, N/2+1)
    mx = np.abs(C).max(axis=0); pw = np.mean(np.abs(C) ** 2, axis=0)
    K_pred, K_bound = q.degree_1d(), q.degree_bound()
    acc_k = np.nonzero(mx > 1e-9)[0]; K_emp = int(acc_k.max())
    ranks = []
    for i in range(3):
        J = q.jacobian(Th[i], grid(max(16, 4 * K_bound + 4)))
        ranks.append(numerical_rank(J))
    return {"n": n, "L": L, "P": q.n_params, "K_bound_nL": K_bound, "K_lightcone": K_pred, "K_empirical": K_emp,
            "max_abs_coeff_above_K": float(mx[K_pred + 1:].max()) if K_pred + 1 < len(mx) else 0.0,
            "fourier_dim": 2 * K_emp + 1, "jacobian_rank": int(max(ranks)), "gaps_below_K": int(K_emp + 1 - len(acc_k)),
            "power_by_frequency": [float(v) for v in pw[:K_bound + 2]],
            "lightcone_degrees": [int(d) for d in q.lightcone_degrees()]}


def degree_job(n: int, L: int, seed: int) -> dict:
    """One feature per qubit: empirical degree of f in each x_q (others fixed at random values)."""
    q = QNN(n, L, "z0", one_d=False); rng = np.random.default_rng([seed, 11, n, L]); N = 4 * L + 4
    emp = []
    for qq in range(n):
        mxs = np.zeros(N // 2 + 1)
        for _ in range(8):
            th = random_theta(q, rng); base = rng.uniform(0, 2 * np.pi, n)
            X = np.tile(base, (N, 1)); X[:, qq] = grid(N)
            mxs = np.maximum(mxs, np.abs(fft_coeffs(q.forward(th, X))))
        nz = np.nonzero(mxs[1:] > 1e-9)[0]
        emp.append(int(nz.max() + 1) if len(nz) else 0)
    degs = [int(d) for d in q.lightcone_degrees()]; sp = spectrum_of(q)
    rng2 = np.random.default_rng([seed, 12, n, L])
    Xr = rng2.uniform(0, 2 * np.pi, (max(64, 3 * q.n_params), n))
    rank = max(numerical_rank(q.jacobian(random_theta(q, rng2), Xr)) for _ in range(3))
    return {"n": n, "L": L, "P": q.n_params, "degrees_predicted": degs, "degrees_empirical": emp,
            "product_set_dim": int(np.prod([2 * d + 1 for d in degs])), "fourier_dim": 1 + 2 * sp["n_accessible"],
            "jacobian_rank": int(rank), "features_ignored": int(sum(d == 0 for d in degs))}


# ----------------------------------------------------------------------------------- reachability probe
def _fit_best(q: QNN, X, y, restarts: int, maxiter: int, rng) -> tuple[float, float]:
    best = np.inf; t0 = time.perf_counter()
    for _ in range(restarts):
        res = lbfgs(lambda t: loss_and_grad(q, t, X, y)[0], random_theta(q, rng),
                    grad=lambda t: loss_and_grad(q, t, X, y)[1], maxiter=maxiter)
        best = min(best, float(res.fun))
    return best, time.perf_counter() - t0


def reach_job(n: int, L: int, one_d: bool, target: str, idx: int, restarts: int, maxiter: int, seed: int) -> dict:
    """Best relative MSE (MSE / Var target) of a QNN fit by multi-restart L-BFGS on exact gradients, to
    (a) a random bounded trigonometric polynomial inside the QNN's own spectrum (sup norm 0.9), or (b) a task target."""
    q = QNN(n, L, "z0", one_d=one_d); sp = spectrum_of(q); W = sp["freqs"]; degs = [int(v) for v in np.abs(W).max(axis=0)]
    rng = np.random.default_rng([seed, 20, n, L, idx, sum(map(ord, target))])
    if target == "random":
        if one_d:
            X = grid(4 * degs[0] + 4); Xf = grid(512)
        else:
            axes = [grid(4 * d + 2) for d in degs]
            X = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, n)
            Xf = np.stack(np.meshgrid(*[grid(4 * d + 8) for d in degs], indexing="ij"), -1).reshape(-1, n)
        c = rng.standard_normal(1 + 2 * len(W))
        scale = 0.9 / np.abs(fourier_features(Xf, W) @ c).max()
        y = fourier_features(X, W) @ (c * scale)
    else:
        fn = {"in_spectrum": f_in_spectrum, "product_2d": f_product_2d, "fourier_cls_4d": lambda X: g_cls_4d(X) / 2.4,
              "qnn_teacher_cls_4d": g_teacher_4d}[target]
        if one_d:
            X = grid(4 * degs[0] + 4)
        elif n == 2:
            X = np.stack(np.meshgrid(*[grid(4 * d + 2) for d in degs], indexing="ij"), -1).reshape(-1, n)
        else:
            X = rng.uniform(0, 2 * np.pi, (600, n))
        y = fn(X)
    best, dt = _fit_best(q, X, y, restarts, maxiter, rng)
    return {"n": n, "L": L, "one_d": one_d, "target": target, "idx": idx, "P": q.n_params, "fourier_dim": 1 + 2 * len(W),
            "best_rel_mse": best / float(np.var(y)), "fit_s": dt}


# ----------------------------------------------------------------------------------- (e) shot noise
def shot_job(seed: int, mode: str, shots: int, steps: int, lr: float, n: int = 1, L: int = 3, task: str = "in_spectrum") -> dict:
    D = make(task, seed); q = model_for(task, n, L)
    th0 = random_theta(q, init_rng(seed, n, L, 1))
    t0 = time.perf_counter()
    if mode == "exact":
        th, info = train_exact(q, D["Xtr"], D["ytr"], th0, steps, lr); info["shots_per_epoch"] = 0; info["sim_s"] = 0.0
    else:
        est = ShotEstimator(q, shots, mode, seed=int(np.random.default_rng([seed, 30, shots]).integers(2 ** 31 - 1)))
        th, info = train_shots(q, D["Xtr"], D["ytr"], th0, steps, lr, est)
    fte = q.forward(th, D["Xte"])
    return {"seed": seed, "mode": mode, "shots": shots, "steps": steps, "test_mse": B.mse(fte, D["yte"]),
            "inference_mse_penalty_1000_shots": float(np.mean(1 - fte ** 2) / 1000),
            "train_mse_final": float(info["train_curve"][-1]), "curve": [float(v) for v in info["train_curve"]],
            "shots_per_epoch": int(info["shots_per_epoch"]), "wall_s": time.perf_counter() - t0, "sim_s": float(info["sim_s"]),
            "circuits_per_epoch": (2 * q.n_params + 1) * len(D["ytr"]) if mode != "exact" else 0}


# ----------------------------------------------------------------------------------- (f) gradient variance
def gradvar_job(n: int, L: int, readout: str, n_theta: int, n_x: int, seed: int) -> dict:
    """Var over (theta ~ U[0, 2pi)^P, x ~ U[0, 2pi)) of d f / d theta_1 (RY on qubit 0 in the first block)."""
    q = QNN(n, L, readout, one_d=True); rng = np.random.default_rng([seed, 40, n, L, len(readout)])
    Th = random_theta(q, rng, n_theta); X = rng.uniform(0, 2 * np.pi, n_x)
    Sh = np.empty((2 * n_theta, q.n_params)); Sh[0::2] = Th; Sh[1::2] = Th
    Sh[0::2, 0] += np.pi / 2; Sh[1::2, 0] -= np.pi / 2
    F = q.forward(Sh, X)                                   # (2 n_theta, n_x)
    G = 0.5 * (F[0::2] - F[1::2])                          # (n_theta, n_x)
    f0 = q.forward(Th, X)
    boots = []
    br = np.random.default_rng([seed, 41, n, L])
    for _ in range(200):
        i = br.integers(0, n_theta, n_theta); boots.append(np.var(G[i]))
    return {"n": n, "L": L, "readout": readout, "P": q.n_params, "var_grad": float(np.var(G)),
            "var_grad_ci": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "mean_grad": float(np.mean(G)), "var_f": float(np.var(f0)), "samples": int(G.size)}
