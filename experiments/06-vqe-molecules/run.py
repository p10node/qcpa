"""VQE on H2 and LiH: dissociation curves, ansatz comparison, barren-plateau scan. See README."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from qcore import get_backend

from vqe_mol.ansatz import hardware_efficient, uccsd
from vqe_mol.common import parse_args, write_results
from vqe_mol.molecules import (H2_EQUILIBRIUM, LIH_EQUILIBRIUM, bond_lengths, build_molecule)
from vqe_mol.vqe import (barren_plateau_observables, barren_plateau_variance, run_adam,
                         run_cobyla, run_lbfgs, shot_noise_check)

CHEMICAL_ACCURACY_MHA = 1.6      # 1 kcal/mol = 1.594 mHa
ERROR_FLOOR_MHA = 1e-6           # below this an energy is exact to simulator precision
HISTORY_CAP = 300


def _thin(history: list[float], cap: int = HISTORY_CAP) -> list[float]:
    if len(history) <= cap:
        return [float(v) for v in history]
    idx = np.unique(np.linspace(0, len(history) - 1, cap).astype(int))
    return [float(history[i]) for i in idx]


def make_ansatze(point, kinds):
    out = []
    for kind in kinds:
        if kind == "UCCSD":
            out.append(uccsd(point.n_qubits, point.n_electrons))
        else:
            out.append(hardware_efficient(point.n_qubits, int(kind.split("-L")[1]), point.n_electrons))
    return out


def solve_point(backend, point, ansatz, cfg, seed, keep_history: bool,
                lbfgs_iters: int | None = None, lbfgs_inits: int | None = None):
    """Run every (optimiser, initialisation) pair on one geometry and one ansatz.

    COBYLA gets every initialisation; the gradient methods (whose cost per step
    is 2R x n_params energy evaluations) get the first `grad_inits` of them.
    """
    rng = np.random.default_rng(seed)
    inits = [("zero", ansatz.zero_init())] + [(f"random{k}", ansatz.random_init(rng))
                                              for k in range(cfg["n_random"])]
    lbfgs_iters = cfg["lbfgs_iters"] if lbfgs_iters is None else lbfgs_iters
    lbfgs_inits = cfg["grad_inits"] if lbfgs_inits is None else lbfgs_inits
    maxiter = max(200, cfg["cobyla_per_param"] * ansatz.n_params)
    runs = [run_cobyla(backend, point.hamiltonian, ansatz, x0, name, maxiter=maxiter)
            for name, x0 in inits]
    runs += [run_adam(backend, point.hamiltonian, ansatz, x0, name, maxiter=cfg["adam_steps"],
                      lr=cfg["adam_lr"])
             for name, x0 in inits[:cfg["grad_inits"]]]
    runs += [run_lbfgs(backend, point.hamiltonian, ansatz, x0, name, maxiter=lbfgs_iters)
             for name, x0 in inits[:lbfgs_inits]]
    best = min(runs, key=lambda r: r.energy)
    record = {
        "ansatz": ansatz.name, "energy": best.energy,
        "error_mHa": 1000.0 * (best.energy - point.e_exact),
        "error_vs_full_fci_mHa": 1000.0 * (best.energy - point.e_fci_full),
        "chemically_accurate": bool(1000.0 * abs(best.energy - point.e_exact) < CHEMICAL_ACCURACY_MHA),
        "correlation_recovered_pct": point.correlation_recovered(best.energy),
        "best_optimizer": best.optimizer, "best_init": best.init, "nfev": best.nfev,
        "total_nfev": int(sum(r.nfev for r in runs)),
        "n_params": ansatz.n_params, "theta": [float(v) for v in best.theta],
        "runs": [{"optimizer": r.optimizer, "init": r.init, "energy": r.energy, "nfev": r.nfev,
                  "error_mHa": 1000.0 * (r.energy - point.e_exact)} for r in runs],
    }
    if keep_history:
        record["histories"] = {f"{r.optimizer}/{r.init}": _thin(r.history) for r in runs}
    return record, best


def run_molecule(backend, name, bonds, kinds, args, cfg):
    points, rows = [], []
    equilibrium = H2_EQUILIBRIUM if name == "H2" else LIH_EQUILIBRIUM
    ansatz_stats = {}
    for r in bonds:
        point = build_molecule(name, r)
        points.append(point)
        row = {"bond_length": r, "n_qubits": point.n_qubits, "n_terms": point.n_terms,
               "e_hf": point.e_hf, "e_fci_full": point.e_fci_full, "e_exact": point.e_exact,
               "active_space_error_mHa": 1000.0 * (point.e_exact - point.e_fci_full),
               "methods": {}}
        for ansatz in make_ansatze(point, kinds):
            ansatz_stats.setdefault(ansatz.name, ansatz.stats())
            rec, best = solve_point(backend, point, ansatz, cfg, args.seed,
                                    keep_history=abs(r - equilibrium) < 1e-6)
            row["methods"][ansatz.name] = rec
            print(f"  {name} R={r:.4f} {ansatz.name:8s} E={rec['energy']:.8f} "
                  f"err={rec['error_mHa']:+8.3f} mHa  corr={rec['correlation_recovered_pct']:6.1f}% "
                  f"nfev={rec['nfev']} ({rec['best_optimizer']}/{rec['best_init']})", flush=True)
        rows.append(row)
    return points, rows, ansatz_stats


def figure_dissociation(out: Path, curves: dict, kinds_by_mol: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(curves)
    fig, axes = plt.subplots(1, len(names), figsize=(5.4 * len(names), 4.2), squeeze=False)
    styles = {"HEA-L1": ("o", "-"), "HEA-L2": ("s", "--"), "UCCSD": ("^", "-.")}
    for ax, name in zip(axes[0], names):
        rows = curves[name]
        R = [r["bond_length"] for r in rows]
        ax.plot(R, [r["e_exact"] for r in rows], "k-", lw=2, label="FCI (active space)")
        if name == "LiH":
            ax.plot(R, [r["e_fci_full"] for r in rows], "k--", lw=1, alpha=.6, label="FCI (full STO-3G)")
        for kind in kinds_by_mol[name]:
            m, ls = styles.get(kind, ("o", "-"))
            ax.plot(R, [r["methods"][kind]["energy"] for r in rows], marker=m, ls=ls, ms=4, label=f"VQE {kind}")
        # drawn last so it stays visible where an ansatz collapses onto it
        ax.plot(R, [r["e_hf"] for r in rows], color="dimgray", ls=(0, (2, 2)), lw=2.2,
                zorder=5, label="Hartree-Fock")
        ax.set_title(f"{name} / STO-3G ({rows[0]['n_qubits']} qubits)")
        ax.set_xlabel("bond length R (A)")
        ax.set_ylabel("energy (Ha)")
        ax.grid(alpha=.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "dissociation.png", dpi=150)
    plt.close(fig)


def figure_error(out: Path, curves: dict, kinds_by_mol: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(curves)
    fig, axes = plt.subplots(1, len(names), figsize=(5.4 * len(names), 4.2), squeeze=False)
    styles = {"HEA-L1": ("o", "-"), "HEA-L2": ("s", "--"), "UCCSD": ("^", "-.")}
    for ax, name in zip(axes[0], names):
        rows = curves[name]
        R = [r["bond_length"] for r in rows]
        for kind in kinds_by_mol[name]:
            m, ls = styles.get(kind, ("o", "-"))
            err = [max(abs(r["methods"][kind]["error_mHa"]), ERROR_FLOOR_MHA) for r in rows]
            ax.semilogy(R, err, marker=m, ls=ls, ms=4, label=f"VQE {kind}")
        ax.axhline(CHEMICAL_ACCURACY_MHA, color="crimson", ls=":", lw=1.6,
                   label=f"chemical accuracy ({CHEMICAL_ACCURACY_MHA} mHa)")
        ax.set_ylim(ERROR_FLOOR_MHA / 2, 300)
        ax.set_title(f"{name}: |E_VQE - E_FCI| (active space)\n"
                     f"points at {ERROR_FLOOR_MHA:g} mHa are exact to machine precision")
        ax.set_xlabel("bond length R (A)")
        ax.set_ylabel("error (mHa)")
        ax.grid(alpha=.3, which="both")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "error_vs_bond.png", dpi=150)
    plt.close(fig)


def run_depth_scan(backend, name, layers, args, cfg):
    """HEA of increasing depth (plus UCCSD) at the equilibrium geometry.

    Separates *expressivity* (does a deeper circuit contain a better state?) from
    *trainability* (do COBYLA / Adam find it?).
    """
    equilibrium = H2_EQUILIBRIUM if name == "H2" else LIH_EQUILIBRIUM
    point = build_molecule(name, equilibrium)
    rows = []
    for kind in [f"HEA-L{L}" for L in layers] + ["UCCSD"]:
        ansatz = make_ansatze(point, [kind])[0]
        rec, _ = solve_point(backend, point, ansatz, cfg, args.seed, keep_history=False,
                             lbfgs_iters=cfg["depth_lbfgs_iters"], lbfgs_inits=cfg["n_random"] + 1)
        rec.pop("theta", None)
        rec.update(ansatz.stats())
        # best energy reachable by each optimiser family, over all initialisations
        for family in ("cobyla", "adam+pshift", "lbfgs+pshift"):
            hits = [r["error_mHa"] for r in rec["runs"] if r["optimizer"] == family]
            if hits:
                rec[f"best_error_mHa_{family.split('+')[0]}"] = float(min(hits))
        rows.append(rec)
        print(f"  depth-scan {name} {kind:8s} params={rec['n_params']:4d} depth={rec['depth']:4d} "
              f"cx={rec['n_cx']:4d} err={rec['error_mHa']:+9.3f} mHa "
              f"corr={rec['correlation_recovered_pct']:6.1f}% ({rec['best_optimizer']})", flush=True)
    return {"molecule": name, "bond_length": equilibrium, "e_hf": point.e_hf,
            "e_exact": point.e_exact, "rows": rows}


def figure_barren(out: Path, scan: list[dict]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    titles = {"local_ZZ": r"local  $H = Z_0 Z_1$",
              "random_2local": r"random 2-local  $\sum h_i Z_i + \sum J_{ij} Z_i Z_j$",
              "global_Z": r"global  $H = Z_0 Z_1 \cdots Z_{n-1}$"}
    observables = [o for o in titles if any(s["observable"] == o for s in scan)]
    fig, axes = plt.subplots(1, len(observables), figsize=(4.6 * len(observables), 4.2), squeeze=False)
    layers = sorted({s["layers"] for s in scan})
    samples = scan[0]["n_samples"]
    for ax, obs in zip(axes[0], observables):
        for L in layers:
            pts = sorted([s for s in scan if s["layers"] == L and s["observable"] == obs],
                         key=lambda s: s["n_qubits"])
            n = [s["n_qubits"] for s in pts]
            v = np.array([max(s["var"], 1e-18) for s in pts])
            lo = np.maximum(v - np.array([s["var_ci_lo"] for s in pts]), 0)
            hi = np.maximum(np.array([s["var_ci_hi"] for s in pts]) - v, 0)
            ax.errorbar(n, v, yerr=np.vstack([lo, hi]), marker="o", capsize=2, lw=1.2,
                        label=f"L = {L}")
            ax.set_yscale("log")
            if len(n) >= 2:
                slope = np.polyfit(n, np.log(v), 1)[0]
                ax.annotate(f"{np.exp(slope):.2f}$^n$", (n[-1], v[-1]), fontsize=7,
                            textcoords="offset points", xytext=(4, 0))
        ax.set_xlabel("qubits n")
        ax.set_ylabel(r"Var$_\theta\,[\,\partial E/\partial\theta_1\,]$")
        ax.set_title(f"{titles[obs]}\nHEA, {samples} random draws")
        ax.grid(alpha=.3, which="both")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "barren_plateau.png", dpi=150)
    plt.close(fig)


def figure_convergence(out: Path, curves: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    panels = []
    for name, rows in curves.items():
        for row in rows:
            for kind, rec in row["methods"].items():
                if "histories" in rec:
                    panels.append((name, row, kind, rec))
    if not panels:
        return
    names = sorted({p[0] for p in panels})
    colours = {"HEA-L1": "tab:blue", "HEA-L2": "tab:orange", "UCCSD": "tab:green"}
    linestyles = {"cobyla": "-", "adam+pshift": "--", "lbfgs+pshift": ":"}
    fig, axes = plt.subplots(1, len(names), figsize=(5.4 * len(names), 4.2), squeeze=False)
    for ax, name in zip(axes[0], names):
        row = None
        for mol, r, kind, rec in panels:
            if mol != name:
                continue
            row = r
            for label, hist in rec["histories"].items():
                if not hist:
                    continue
                err = np.maximum(np.abs(np.asarray(hist) - r["e_exact"]) * 1000.0, ERROR_FLOOR_MHA)
                optimizer = label.split("/")[0]
                ax.semilogy(np.linspace(0, 1, len(err)), err, lw=1.1, alpha=.8,
                            color=colours.get(kind, "gray"), ls=linestyles.get(optimizer, "-"))
        ax.axhline(CHEMICAL_ACCURACY_MHA, color="crimson", ls=":", lw=1.4)
        ax.set_ylim(ERROR_FLOOR_MHA / 2, 1e4)
        ax.set_xlabel("optimisation progress (fraction of budget)")
        ax.set_ylabel("|E - E_FCI| (mHa)")
        ax.set_title(f"{name} at equilibrium R = {row['bond_length']:.4f} A\n"
                     "4 initialisations per optimiser")
        ax.grid(alpha=.3, which="both")
        handles = [Line2D([], [], color=c, lw=1.6, label=k) for k, c in colours.items()]
        handles += [Line2D([], [], color="0.35", ls=ls, lw=1.6, label=o) for o, ls in linestyles.items()]
        handles += [Line2D([], [], color="crimson", ls=":", lw=1.4, label="chemical accuracy")]
        ax.legend(handles=handles, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "convergence.png", dpi=150)
    plt.close(fig)


def main():
    args = parse_args("VQE on H2/LiH: ansatz expressivity vs trainability",
                      lambda p: (p.add_argument("--bp-samples", type=int, default=100),
                                 p.add_argument("--shot-repeats", type=int, default=20)))
    t0 = time.perf_counter()
    backend = get_backend(args.backend or "qulacs", seed=args.seed)

    if args.quick:
        cfg = {"molecules": ["H2"], "kinds": {"H2": ["HEA-L1", "UCCSD"]}, "n_random": 1,
               "cobyla_per_param": 40, "adam_steps": 60, "adam_lr": 0.1, "grad_inits": 2,
               "depth_scan": {"H2": [1, 2]}, "lbfgs_iters": 60, "depth_lbfgs_iters": 80,
               "bp_n": [2, 4, 6], "bp_layers": [1, 2, 4], "bp_samples": min(args.bp_samples, 40),
               "shot_repeats": min(args.shot_repeats, 5)}
    else:
        cfg = {"molecules": ["H2", "LiH"],
               "kinds": {"H2": ["HEA-L1", "HEA-L2", "UCCSD"], "LiH": ["HEA-L1", "HEA-L2", "UCCSD"]},
               "n_random": 3, "cobyla_per_param": 30, "adam_steps": 80, "adam_lr": 0.1,
               "grad_inits": 2, "depth_scan": {"H2": [1, 2, 4], "LiH": [1, 2, 4, 8]},
               "lbfgs_iters": 100, "depth_lbfgs_iters": 120,
               "bp_n": [2, 4, 6, 8], "bp_layers": [1, 2, 4, 8], "bp_samples": args.bp_samples,
               "shot_repeats": args.shot_repeats}

    curves, ansatz_stats, points_by_mol = {}, {}, {}
    for name in cfg["molecules"]:
        bonds = bond_lengths(name, quick=args.quick)
        print(f"[{name}] {len(bonds)} geometries: {bonds}", flush=True)
        points, rows, stats = run_molecule(backend, name, bonds, cfg["kinds"][name], args, cfg)
        curves[name] = rows
        points_by_mol[name] = points
        ansatz_stats[name] = stats

    # ---- depth scan at equilibrium: expressivity vs trainability
    depth_scan = []
    for name, layers in cfg["depth_scan"].items():
        print(f"[depth scan] {name}", flush=True)
        depth_scan.append(run_depth_scan(backend, name, layers, args, cfg))

    # ---- barren-plateau scan: Var[dE/dtheta] for HEA on H = Z_0 Z_1
    print("[barren plateau] scanning", flush=True)
    scan = []
    for n in cfg["bp_n"]:
        observables = barren_plateau_observables(n, seed=args.seed)
        for L in cfg["bp_layers"]:
            line = [f"  n={n} L={L}"]
            for obs_name, H in observables.items():
                s = barren_plateau_variance(n, L, backend, H, n_samples=cfg["bp_samples"],
                                            seed=args.seed + n * 100 + L, index=0)
                s["observable"] = obs_name
                scan.append(s)
                line.append(f"{obs_name}={s['var']:.3e}")
            print(" ".join(line), flush=True)
    decay = {}
    for obs_name in barren_plateau_observables(2).keys():
        for L in cfg["bp_layers"]:
            pts = sorted([s for s in scan if s["layers"] == L and s["observable"] == obs_name],
                         key=lambda s: s["n_qubits"])
            slope = float(np.polyfit([s["n_qubits"] for s in pts],
                                     np.log([max(s["var"], 1e-18) for s in pts]), 1)[0])
            decay[f"{obs_name}_L{L}_base_per_qubit"] = float(np.exp(slope))

    # ---- shot-noise check at the H2 equilibrium with the best ansatz found there
    eq_row = next(r for r in curves["H2"] if abs(r["bond_length"] - H2_EQUILIBRIUM) < 1e-6)
    eq_point = next(p for p in points_by_mol["H2"] if abs(p.bond_length - H2_EQUILIBRIUM) < 1e-6)
    shot_noise = {}
    for kind, rec in eq_row["methods"].items():
        ansatz = make_ansatze(eq_point, [kind])[0]
        sn = shot_noise_check(backend, eq_point.hamiltonian, ansatz, np.asarray(rec["theta"]),
                              shot_counts=(1000, 10000), repeats=cfg["shot_repeats"])
        sn["exact_error_mHa"] = rec["error_mHa"]
        shot_noise[kind] = sn
        print(f"[shots] {kind}: exact={sn['exact']:.6f} "
              + " ".join(f"{k}->rmse {v['rmse_mHa']:.2f} mHa" for k, v in sn["shots"].items()), flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    figure_dissociation(out, curves, cfg["kinds"])
    figure_error(out, curves, cfg["kinds"])
    figure_barren(out, scan)
    figure_convergence(out, curves)

    summary = {}
    for name, rows in curves.items():
        for kind in cfg["kinds"][name]:
            errs = np.array([abs(r["methods"][kind]["error_mHa"]) for r in rows])
            corr = np.array([r["methods"][kind]["correlation_recovered_pct"] for r in rows])
            summary[f"{name}/{kind}"] = {
                "mean_abs_error_mHa": float(errs.mean()), "max_abs_error_mHa": float(errs.max()),
                "median_abs_error_mHa": float(np.median(errs)),
                "points_chemically_accurate": int(sum(errs < CHEMICAL_ACCURACY_MHA)),
                "n_points": len(rows),
                "mean_correlation_recovered_pct": float(corr.mean()),
                "mean_nfev_best_run": float(np.mean([r["methods"][kind]["nfev"] for r in rows])),
                "mean_total_nfev": float(np.mean([r["methods"][kind]["total_nfev"] for r in rows])),
                **{k: v for k, v in ansatz_stats[name][kind].items() if k in ("n_params", "depth", "n_cx")},
            }

    metrics = {"summary": summary, "depth_scan": depth_scan, "barren_plateau": scan,
               "barren_plateau_decay": decay, "shot_noise_h2_equilibrium": shot_noise,
               "ansatz_stats": ansatz_stats}
    write_results(args.out, {"chemical_accuracy_mHa": CHEMICAL_ACCURACY_MHA, "basis": "sto-3g",
                             "mapping": "jordan-wigner", "quick": bool(args.quick), **cfg},
                  metrics, backend.name, args.seed, t0, extra={"curves": curves})


if __name__ == "__main__":
    main()
