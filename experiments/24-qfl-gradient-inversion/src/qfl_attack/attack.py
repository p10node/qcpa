"""Gradient-inversion attack (DLG / cosine) with all finite-difference probes packed into one batched
gradient evaluation, plus the Jacobian identifiability diagnostic."""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize, linear_sum_assignment
from .vqc import sigmoid

LO, HI = 0.0, np.pi     # feature range (angles)


def _objective_and_grad(client, theta, target, xh, nu, B, d, mode, eps=1e-4):
    """Objective on (xh (B,d), nu (B,)) and its FD gradient, from ONE batched call."""
    nvar = B * d + B
    base = np.concatenate([xh.ravel(), nu])
    P = np.repeat(base[None, :], nvar + 1, axis=0)
    P[1:, :] += eps * np.eye(nvar)                          # probe j perturbs variable j
    Xb = P[:, :B * d].reshape(-1, B, d).reshape(-1, d)      # (nvar+1)*B rows
    yb = sigmoid(P[:, B * d:]).reshape(-1)
    G = client.grads_batched(Xb, yb, theta).reshape(nvar + 1, B, -1).mean(axis=1)   # batch-mean gradient per probe
    if mode == "dlg":
        vals = ((G - target[None, :]) ** 2).sum(axis=1)
    else:  # cosine (Geiping et al.)
        num = G @ target
        vals = 1.0 - num / (np.linalg.norm(G, axis=1) * np.linalg.norm(target) + 1e-12)
    grad = (vals[1:] - vals[0]) / eps
    return float(vals[0]), grad


def invert(client, theta, target, B: int, d: int, mode: str = "dlg", restarts: int = 4, maxiter: int = 150,
           seed: int = 0, labels_known: np.ndarray | None = None):
    """Returns the best (x_hat (B,d), y_hat (B,), final objective, history) over restarts."""
    rng = np.random.default_rng(seed)
    best = None
    for r in range(restarts):
        x0 = rng.uniform(LO, HI, B * d)
        nu0 = rng.normal(0, 1, B) if labels_known is None else np.where(labels_known > 0.5, 6.0, -6.0)
        z0 = np.concatenate([x0, nu0])
        bounds = [(LO, HI)] * (B * d) + ([(-8, 8)] * B if labels_known is None else [(v, v) for v in nu0])

        def fg(z):
            return _objective_and_grad(client, theta, target, z[:B * d].reshape(B, d), z[B * d:], B, d, mode)
        res = minimize(fg, z0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter})
        if best is None or res.fun < best[2]:
            best = (res.x[:B * d].reshape(B, d), sigmoid(res.x[B * d:]), float(res.fun), int(res.nit))
    return best


def match_and_score(X_true, y_true, X_hat, y_hat):
    """Hungarian matching of reconstructed rows to true rows (batch order is not identifiable)."""
    B = X_true.shape[0]
    C = ((X_true[:, None, :] - X_hat[None, :, :]) ** 2).mean(axis=2)
    ri, ci = linear_sum_assignment(C)
    Xm, ym = X_hat[ci], y_hat[ci]
    mse = float(((X_true - Xm) ** 2).mean() / (HI - LO) ** 2)    # normalised to [0, 1] features
    corr = float(np.mean([np.corrcoef(X_true[i], Xm[i])[0, 1] if X_true.shape[1] > 1 and X_true[i].std() > 0 and Xm[i].std() > 0 else 0.0 for i in range(B)]))
    label_acc = float(np.mean((ym > 0.5) == (y_true > 0.5)))
    return {"mse": mse, "rmse": float(np.sqrt(mse)), "corr": corr, "label_acc": label_acc, "success": mse < 0.01}


def jacobian_identifiability(client, theta, X, y, eps=1e-5):
    """Rank / condition number of J = d(batch gradient)/d(x) at the true point, shape (n_theta, B*d)."""
    B, d = X.shape
    base = client.grads_batched(X, y, theta).mean(axis=0)
    J = np.zeros((base.size, B * d))
    Xp = np.repeat(X[None, :, :], B * d, axis=0).reshape(B * d, B, d)
    for j in range(B * d):
        Xp[j].flat[j] += eps
    G = client.grads_batched(Xp.reshape(-1, d), np.tile(y, B * d), theta).reshape(B * d, B, -1).mean(axis=1)
    J = ((G - base[None, :]) / eps).T
    s = np.linalg.svd(J, compute_uv=False)
    tol = max(J.shape) * s[0] * 1e-8 if s.size else 0
    rank = int((s > tol).sum())
    return {"rank": rank, "n_unknowns": B * d, "n_equations": base.size,
            "cond": float(s[0] / s[rank - 1]) if rank > 0 else float("inf"), "smallest_sv": float(s[min(rank, len(s)) - 1]) if rank > 0 else 0.0}
