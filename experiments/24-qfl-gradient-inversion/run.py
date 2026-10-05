"""Gradient-inversion attacks on VQC federated clients vs classical clients. See README."""
from __future__ import annotations
import time
import numpy as np
from qcore import get_backend, Hamiltonian
from qcore.stats import bootstrap_ci
from qfl_attack.common import parse_args, write_results
from qfl_attack.data import digits_pca, gaussian_2class
from qfl_attack.vqc import VQCClient
from qfl_attack.baselines import LogisticClient, MLPClient
from qfl_attack.attack import invert, match_and_score, jacobian_identifiability


def run_attack(client, theta, X, y, B, d, upload, mode, restarts, maxiter, seed):
    t0 = time.perf_counter()
    xh, yh, obj, nit = invert(client, theta, upload, B, d, mode=mode, restarts=restarts, maxiter=maxiter, seed=seed)
    sc = match_and_score(X, y, xh, yh)
    sc.update({"objective": obj, "nit": nit, "time_s": time.perf_counter() - t0})
    return sc, xh


def main():
    args = parse_args("QFL gradient inversion", lambda p: (p.add_argument("--restarts", type=int, default=4),
                                                         p.add_argument("--maxiter", type=int, default=150),
                                                         p.add_argument("--trials", type=int, default=2)))
    t0 = time.perf_counter()
    be = get_backend(args.backend, seed=args.seed)
    if args.quick:
        ds, Ls, rs, Bs, R, maxiter, trials = [4], [1], [1], [1, 4], 3, 60, 1
        shots_list, sigmas, Es = [None, 100], [0.0, 0.1], [1]
    else:
        ds, Ls, rs, Bs, R, maxiter, trials = [4, 6, 8], [1, 2, 4], [1], [1, 4, 16], args.restarts, args.maxiter, args.trials
        shots_list, sigmas, Es = [None, 1000, 100], [0.0, 0.01, 0.1], [1, 5]
    rng = np.random.default_rng(args.seed)
    data = {d: digits_pca(d, seed=args.seed) for d in ds}
    rows = []

    # consistency check: batched simulator == qcore backend on the canonical circuit
    cl = VQCClient(ds[0], 1, 1, seed=args.seed); x = data[ds[0]][0][0]
    check = {"backend": be.name, "sim_vs_qcore_expval_absdiff": float(abs(cl.f(x[None, :])[0] - be.expval(cl.qcore_circuit(x), Hamiltonian([(1.0, "Z" + "I" * (ds[0] - 1))]))))}
    print("consistency", check, flush=True)

    # ---------------------------------------------------------------- main grid: FedSGD, exact gradients
    for d in ds:
        X, y = data[d]
        for L in Ls:
            for r in rs:
                cl = VQCClient(d, L, r, seed=args.seed)
                for B in Bs:
                    for t in range(trials):
                        idx = rng.choice(len(X), B, replace=False); Xb, yb = X[idx], y[idx]
                        upload = cl.batch_grad(Xb, yb)
                        ident = jacobian_identifiability(cl, cl.theta, Xb, yb)
                        modes = ("dlg", "cos") if B < 16 else ("dlg",)
                        Rb, itb = (R, maxiter) if B < 16 else (min(R, 2), min(maxiter, 100))   # B = 16 attacks cost ~1 min each
                        for mode in modes:
                            sc, _ = run_attack(cl, cl.theta, Xb, yb, B, d, upload, mode, Rb, itb, args.seed + t)
                            rows.append({"client": "vqc", "d": d, "L": L, "r": r, "B": B, "trial": t, "mode": mode, "shots": None, "sigma": 0.0, "E": 1,
                                         "n_theta": cl.anz.n_theta, "n_cz": cl.anz.n_cz, **sc, "ident": ident})
                        print(f"vqc d={d} L={L} r={r} B={B} t={t} rank={ident['rank']}/{ident['n_unknowns']} cond={ident['cond']:.1e} "
                              + " ".join(f"{m} mse={row['mse']:.4f}" for m, row in zip(modes, rows[-len(modes):])), flush=True)
    # re-uploading ablation at d = 6, L = 2 (full only)
    if not args.quick:
        X, y = data[6]
        for r in (2,):
            cl = VQCClient(6, 2, r, seed=args.seed)
            for B in Bs:
                for t in range(trials):
                    idx = rng.choice(len(X), B, replace=False); Xb, yb = X[idx], y[idx]
                    upload = cl.batch_grad(Xb, yb); ident = jacobian_identifiability(cl, cl.theta, Xb, yb)
                    sc, _ = run_attack(cl, cl.theta, Xb, yb, B, 6, upload, "dlg", R, maxiter, args.seed + t)
                    rows.append({"client": "vqc", "d": 6, "L": 2, "r": r, "B": B, "trial": t, "mode": "dlg", "shots": None, "sigma": 0.0, "E": 1,
                                 "n_theta": cl.anz.n_theta, "n_cz": cl.anz.n_cz, **sc, "ident": ident})
                    print(f"vqc reupload r={r} B={B} t={t} rank={ident['rank']}/{ident['n_unknowns']} mse={sc['mse']:.4f}", flush=True)

    # ---------------------------------------------------------------- classical clients, same protocol
    for d in ds:
        X, y = data[d]
        for name, mk in (("logistic", lambda: LogisticClient(d, seed=args.seed)), ("mlp", lambda: MLPClient(d, 16, seed=args.seed))):
            cl = mk()
            for B in Bs:
                for t in range(trials):
                    idx = rng.choice(len(X), B, replace=False); Xb, yb = X[idx], y[idx]
                    upload = cl.batch_grad(Xb, yb); ident = jacobian_identifiability(cl, cl.theta, Xb, yb)
                    sc, _ = run_attack(cl, cl.theta, Xb, yb, B, d, upload, "dlg", R if B < 16 else min(R, 2), maxiter if B < 16 else min(maxiter, 100), args.seed + t)
                    row = {"client": name, "d": d, "L": 0, "r": 0, "B": B, "trial": t, "mode": "dlg", "shots": None, "sigma": 0.0, "E": 1,
                           "n_theta": cl.n_theta, **sc, "ident": ident}
                    if name == "logistic" and B == 1:
                        row["closed_form_mse"] = float(((cl.invert_single(upload) - Xb[0]) ** 2).mean() / np.pi ** 2)
                    rows.append(row)
                    print(f"{name} d={d} B={B} t={t} rank={ident['rank']}/{ident['n_unknowns']} mse={sc['mse']:.4f}", flush=True)

    # ---------------------------------------------------------------- noise: shots, DP, FedAvg (d = 6 or quick d, L = 2 or 1, B = 1 and 4)
    d_n, L_n = (6, 4) if not args.quick else (ds[0], 1)     # L = 4 is full-rank at d = 6, so noise is the only obstacle
    X, y = data[d_n]
    for name, cl in (("vqc", VQCClient(d_n, L_n, 1, seed=args.seed)), ("mlp", MLPClient(d_n, 16, seed=args.seed))):
        for B in [b for b in Bs if b <= 4]:
            for t in range(trials):
                idx = rng.choice(len(X), B, replace=False); Xb, yb = X[idx], y[idx]
                for shots in (shots_list if name == "vqc" else [None]):
                    for sigma in sigmas:
                        upload = cl.batch_grad(Xb, yb, shots=shots, rng=rng) + rng.normal(0, sigma, cl.n_theta if name != "vqc" else cl.anz.n_theta)
                        sc, _ = run_attack(cl, cl.theta, Xb, yb, B, d_n, upload, "dlg", R, maxiter, args.seed + t)
                        rows.append({"client": name, "d": d_n, "L": L_n if name == "vqc" else 0, "r": 1 if name == "vqc" else 0, "B": B, "trial": t, "mode": "dlg",
                                     "shots": shots, "sigma": sigma, "E": 1, "phase": "noise", **sc})
                        print(f"noise {name} B={B} shots={shots} sigma={sigma} t={t} mse={sc['mse']:.4f}", flush=True)
                for E in Es:
                    upload = cl.fedavg_delta(Xb, yb, E, lr=0.1)
                    # the attacker inverts a delta by matching the simulated delta (same E, lr known)
                    class _Wrap:
                        def __init__(s, c): s.c = c
                        def grads_batched(s, Xq, yq, theta):
                            # per-row "delta" of a single example after E steps, so that mean over the batch is not exact FedAvg;
                            # we use E=1 exactness and for E>1 treat the delta as -lr*E*mean grad (linearisation)
                            return -0.1 * E * s.c.grads_batched(Xq, yq, theta)
                    sc, _ = run_attack(_Wrap(cl), cl.theta, Xb, yb, B, d_n, upload, "dlg", R, maxiter, args.seed + t)
                    rows.append({"client": name, "d": d_n, "L": L_n if name == "vqc" else 0, "r": 1 if name == "vqc" else 0, "B": B, "trial": t, "mode": "dlg",
                                 "shots": None, "sigma": 0.0, "E": E, "phase": "fedavg", **sc})
                    print(f"fedavg {name} B={B} E={E} t={t} mse={sc['mse']:.4f}", flush=True)

    # ---------------------------------------------------------------- aggregate
    def agg(filt):
        rs = [r for r in rows if filt(r)]
        if not rs:
            return None
        m, lo, hi = bootstrap_ci([r["mse"] for r in rs], seed=args.seed)
        return {"n": len(rs), "mse_mean": m, "mse_ci": [lo, hi], "success_rate": float(np.mean([r["success"] for r in rs])),
                "label_acc": float(np.mean([r["label_acc"] for r in rs])), "corr_mean": float(np.mean([r["corr"] for r in rs])),
                "rank_mean": float(np.mean([r["ident"]["rank"] for r in rs if "ident" in r])) if any("ident" in r for r in rs) else None,
                "rank_frac_full": float(np.mean([r["ident"]["rank"] >= r["ident"]["n_unknowns"] for r in rs if "ident" in r])) if any("ident" in r for r in rs) else None,
                "time_mean_s": float(np.mean([r["time_s"] for r in rs]))}
    summary = {"consistency": check, "grid": {}, "classical": {}, "noise": {}, "fedavg": {}}
    for d in ds:
        for L in Ls:
            for B in Bs:
                for mode in ("dlg", "cos"):
                    a = agg(lambda r: r["client"] == "vqc" and r["d"] == d and r["L"] == L and r["r"] == 1 and r["B"] == B and r["mode"] == mode and r.get("phase") is None)
                    if a: summary["grid"][f"d{d}_L{L}_B{B}_{mode}"] = a
    if not args.quick:
        for B in Bs:
            a = agg(lambda r: r["client"] == "vqc" and r["d"] == 6 and r["L"] == 2 and r["r"] == 2 and r["B"] == B)
            if a: summary["grid"][f"d6_L2_r2_B{B}_dlg"] = a
    for name in ("logistic", "mlp"):
        for d in ds:
            for B in Bs:
                a = agg(lambda r: r["client"] == name and r["d"] == d and r["B"] == B and r.get("phase") is None)
                if a: summary["classical"][f"{name}_d{d}_B{B}"] = a
    for name in ("vqc", "mlp"):
        for B in [b for b in Bs if b <= 4]:
            for shots in shots_list:
                for sigma in sigmas:
                    a = agg(lambda r: r.get("phase") == "noise" and r["client"] == name and r["B"] == B and r["shots"] == shots and r["sigma"] == sigma)
                    if a: summary["noise"][f"{name}_B{B}_shots{shots}_sigma{sigma}"] = a
            for E in Es:
                a = agg(lambda r: r.get("phase") == "fedavg" and r["client"] == name and r["B"] == B and r["E"] == E)
                if a: summary["fedavg"][f"{name}_B{B}_E{E}"] = a

    # ---------------------------------------------------------------- figures
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from pathlib import Path
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    d_plot = 6 if 6 in ds else ds[0]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for L in Ls:
        ax.plot(Bs, [summary["grid"].get(f"d{d_plot}_L{L}_B{B}_dlg", {}).get("success_rate", np.nan) for B in Bs], marker="o", label=f"VQC L={L}")
    for name, st in (("logistic", "k--v"), ("mlp", "k:s")):
        ax.plot(Bs, [summary["classical"].get(f"{name}_d{d_plot}_B{B}", {}).get("success_rate", np.nan) for B in Bs], st, label=name)
    ax.set_xlabel("batch size B"); ax.set_ylabel("attack success rate (MSE < 0.01)"); ax.set_xscale("log", base=2); ax.set_ylim(-0.05, 1.05); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title(f"d = {d_plot}, exact gradients, DLG objective"); fig.tight_layout(); fig.savefig(out / "success_vs_batch.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, st in (("vqc", "C0"), ("mlp", "k")):
        for B, ls in ((1, "-"), (4, "--")):
            xs = [s if s is not None else 10 ** 6 for s in shots_list]
            ys = [summary["noise"].get(f"{name}_B{B}_shots{s}_sigma0.0", {}).get("mse_mean", np.nan) for s in shots_list]
            if name == "vqc":
                axes[0].plot(xs, ys, marker="o", ls=ls, color=st, label=f"{name} B={B}")
            ys2 = [summary["noise"].get(f"{name}_B{B}_shots{None}_sigma{sg}", {}).get("mse_mean", np.nan) for sg in sigmas]
            axes[1].plot(sigmas, ys2, marker="o", ls=ls, color=st, label=f"{name} B={B}")
    axes[0].set_xscale("log"); axes[0].set_xlabel("shots per expectation (10^6 = exact)"); axes[0].set_ylabel("reconstruction MSE"); axes[0].set_yscale("log"); axes[0].grid(alpha=.3); axes[0].legend(fontsize=8)
    axes[1].set_xlabel("DP Gaussian noise sigma on the uploaded gradient"); axes[1].set_ylabel("reconstruction MSE"); axes[1].set_yscale("log"); axes[1].grid(alpha=.3); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "mse_vs_noise.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for d in ds:
        ranks = [np.mean([r["ident"]["rank"] / r["ident"]["n_unknowns"] for r in rows if r["client"] == "vqc" and r["d"] == d and r["L"] == L and r["B"] == 1 and r["r"] == 1 and r["mode"] == "dlg" and r.get("phase") is None]) for L in Ls]
        ax.plot(Ls, ranks, marker="o", label=f"d = {d}, B = 1")
    ax.set_xlabel("variational depth L"); ax.set_ylabel("Jacobian rank / #unknowns"); ax.set_ylim(0, 1.05); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title("identifiability of x from the uploaded gradient"); fig.tight_layout(); fig.savefig(out / "jacobian_rank.png", dpi=150); plt.close(fig)

    # gallery: best and worst VQC B=1 reconstructions at d_plot, deepest L
    Lg = Ls[-1]; X, y = data[d_plot]; cl = VQCClient(d_plot, Lg, 1, seed=args.seed)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    for ax, i in zip(axes, range(4)):
        xb = X[i:i + 1]; yb = y[i:i + 1]
        _, xh = run_attack(cl, cl.theta, xb, yb, 1, d_plot, cl.batch_grad(xb, yb), "dlg", R, maxiter, args.seed)
        ax.plot(xb[0], "k-o", label="true"); ax.plot(xh[0], "r--s", label="reconstructed")
        ax.set_ylim(0, np.pi); ax.set_title(f"sample {i}, y={int(yb[0])}"); ax.set_xlabel("feature")
    axes[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "reconstruction_gallery.png", dpi=150); plt.close(fig)

    write_results(args.out, {"ds": ds, "Ls": Ls, "rs": rs + ([2] if not args.quick else []), "Bs": Bs, "restarts": R, "maxiter": maxiter, "trials": trials,
                             "shots": shots_list, "sigmas": sigmas, "Es": Es, "success_threshold_mse": 0.01, "feature_range": "[0, pi]",
                             "dataset": "sklearn digits, PCA-d, even-vs-odd"},
                  summary, be.name, args.seed, t0, extra={"rows": rows})


if __name__ == "__main__":
    main()
