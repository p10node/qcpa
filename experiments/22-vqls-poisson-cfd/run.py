"""VQLS for the pressure-Poisson step of a Chorin projection loop. See README.

Usage:  uv run python run.py [--quick] [--seed N] [--backend X] [--out results]
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from qcore import get_backend

from vqls_cfd.common import parse_args, write_results
from vqls_cfd.poisson import (PoissonOperator, block_encoding_cost, pauli_decompose,
                              laplacian_1d_periodic, laplacian_1d_neumann)
from vqls_cfd.flow import (TaylorGreen, LidDrivenCavity, run_loop, run_reference, step,
                           predictor, divergence_of)
from vqls_cfd.classical import solve_direct, solve_cg, solve_multigrid, Multigrid2Level
from vqls_cfd.vqls import (VQLSProblem, ansatz_stats, n_params, solve_adam, solve_cobyla,
                           solve_lbfgs, ansatz_state, landscape_stats, gradient_variance,
                           ShotCost)

OPTIMISERS = {"lbfgs": solve_lbfgs, "adam": solve_adam, "cobyla": solve_cobyla}


# --------------------------------------------------------------------------- helpers
def rhs_for(case, u, v):
    """The Poisson right-hand side of one Chorin step: A p = b with b = -h^2 div(u*)/dt."""
    us, vs = predictor(case, u, v)
    b = -(case.h ** 2) * divergence_of(case, us, vs) / case.dt
    return (b - b.mean()).reshape(-1)


def first_rhs(case):
    u, v = case.initial()
    return rhs_for(case, u, v)


def spun_up_rhs(case, op, n_spin=5):
    """A right-hand side from a developed state (the cavity starts from rest, where b = 0)."""
    u, v = case.initial()
    st: dict = {}
    for _ in range(n_spin):
        u, v, _, _ = step(case, op, u, v, lambda o, b, s: solve_direct(o, b), st)
    return rhs_for(case, u, v)


def hadamard_tests(op: PoissonOperator, kind: str) -> int:
    L = op.n_terms
    return 2 * L * L if kind == "global" else (op.n_qubits + 1) * L * L


# --------------------------------------------------------------------------- A. operator / LCU table
def operator_table(dense_upto: int = 16, upto_1d: int = 64) -> dict:
    rows = []
    N = 4
    while N <= upto_1d:
        for bc in ("periodic", "neumann"):
            a1 = laplacian_1d_periodic(N) if bc == "periodic" else laplacian_1d_neumann(N)
            t1 = pauli_decompose(a1)
            m = int(round(np.log2(N)))
            row = {"N": N, "bc": bc, "qubits_1d": m, "qubits_2d": 2 * m,
                   "pauli_terms_1d": len(t1), "pauli_terms_2d": 2 * len(t1) - 1,
                   "unknowns_2d": N * N}
            if N <= dense_upto:
                op = PoissonOperator(N, bc)
                assert op.n_terms == row["pauli_terms_2d"]
                row.update({"kappa": op.kappa, "alpha_sum_abs_c": float(np.abs(op.coefs).sum()),
                            "hadamard_tests_global": hadamard_tests(op, "global"),
                            "hadamard_tests_local": hadamard_tests(op, "local"),
                            **{k: v for k, v in block_encoding_cost(op).items()
                               if k.startswith("block_encoding")}})
            rows.append(row)
        N *= 2
    return {"rows": rows,
            "note": ("pauli_terms_2d = 2 * pauli_terms_1d - 1 (Kronecker sum, identities merge); "
                     "the periodic 1-D factor has 3 N / 4 terms for N >= 4, i.e. the LCU length "
                     "grows linearly in the number of unknowns per direction, exponentially in qubits")}


# --------------------------------------------------------------------------- B. single-solve study
def single_solve_study(cases, depths, kinds, optnames, restarts, rng, maxiter) -> dict:
    out = {}
    for name, op, b in cases:
        n = op.n_qubits
        x_ref, _ = solve_direct(op, b)
        pb = VQLSProblem(op.A, b, op.lcu, n)
        entry = {"qubits": n, "unknowns": op.dim, "pauli_terms": op.n_terms, "kappa": op.kappa,
                 "b_norm": float(np.linalg.norm(b)), "x_ref_norm": float(np.linalg.norm(x_ref)),
                 "depths": {}}
        for L in depths:
            P = n_params(n, L)
            st = ansatz_stats(n, L)
            d = {"ansatz": st, "cost": {}}
            for kind in kinds:
                per_opt = {}
                best_overall = None
                for oname in optnames:
                    fn = OPTIMISERS[oname]
                    runs = []
                    for _ in range(restarts):
                        th0 = rng.uniform(-np.pi, np.pi, P)
                        r = fn(pb, L, th0, x_ref, kind=kind, maxiter=maxiter[oname], tol=1e-8)
                        runs.append(r)
                        if best_overall is None or r.cost < best_overall.cost:
                            best_overall = r
                    bb = min(runs, key=lambda r: r.cost)
                    per_opt[oname] = {
                        "best_cost": float(bb.cost), "median_cost": float(np.median([r.cost for r in runs])),
                        "best_residual": float(bb.residual), "best_sol_err": float(bb.sol_err),
                        "best_dir_err": float(bb.dir_err), "alpha": float(bb.alpha),
                        "null_weight": float(bb.null_weight),
                        "circuit_evals_best": int(bb.circuit_evals),
                        "cost_evals_best": int(bb.cost_evals),
                        "circuit_evals_all": int(sum(r.circuit_evals for r in runs)),
                        "runs_below_1e-4": int(sum(r.cost < 1e-4 for r in runs)), "runs": len(runs),
                        # only the L-BFGS trace is kept (it is what figure 3 draws); storing all
                        # three optimisers' traces triples results.json for no added information
                        "history_best": ([round(float(v), 12) for v in bb.history[:300]]
                                         if oname == "lbfgs" else []),
                    }
                land = landscape_stats(pb, L, best_overall.theta, kind, rng, n_random=15)
                d["cost"][kind] = {"optimisers": per_opt, "landscape": land,
                                   "hadamard_tests_per_cost_eval": hadamard_tests(op, kind),
                                   "hadamard_tests_best_run": hadamard_tests(op, kind) * int(
                                       min(per_opt.values(), key=lambda v: v["best_cost"])["circuit_evals_best"])}
            entry["depths"][L] = d
            print(f"  [{name}] L={L} " + "  ".join(
                f"{k}:{min(v['optimisers'].values(), key=lambda z: z['best_cost'])['best_cost']:.2e}"
                for k, v in d["cost"].items()), flush=True)
        out[name] = entry
    return out


# --------------------------------------------------------------------------- C. structure control
def structure_control(cases, depths, rng, restarts, maxiter) -> dict:
    """Does VQLS succeed because the ansatz is expressive, or because the CFD right-hand side is
    smooth?  Replace b by a random mean-zero vector of the same norm and re-run."""
    out = {}
    for name, op, b in cases:
        n = op.n_qubits
        rows = {}
        for lab, bb in (("physical", b), ("random", None)):
            if bb is None:
                bb = rng.normal(size=op.dim)
                bb = bb - bb.mean()
                bb = bb / np.linalg.norm(bb) * np.linalg.norm(b)
            x_ref, _ = solve_direct(op, bb)
            pb = VQLSProblem(op.A, bb, op.lcu, n)
            per_L = {}
            for L in depths:
                P = n_params(n, L)
                best = None
                for _ in range(restarts):
                    r = solve_lbfgs(pb, L, rng.uniform(-np.pi, np.pi, P), x_ref,
                                    kind="global", maxiter=maxiter, tol=1e-8)
                    if best is None or r.cost < best.cost:
                        best = r
                per_L[L] = {"best_cost": float(best.cost), "residual": float(best.residual),
                            "sol_err": float(best.sol_err)}
            rows[lab] = per_L
        out[name] = rows
        print(f"  [{name}] control " + "  ".join(
            f"{lab} L{L}:{v['best_cost']:.1e}" for lab, d in rows.items() for L, v in d.items()), flush=True)
    return out


# --------------------------------------------------------------------------- C2. expressivity probe
def expressivity_probe(cases, depths, rng, restarts, maxiter) -> dict:
    """Separate 'the optimiser stopped' from 'the ansatz cannot get there'.

    Two measurements per case.  (a) `cost_floor`: many more L-BFGS restarts on the VQLS cost
    than the main study uses, including depths well beyond it -- if every restart at every depth
    returns the same value, the stopping point is a property of the ansatz.  (b) `overlap_cap`:
    the largest |<psi(theta)|x_hat_ref>|^2 the ansatz can reach, obtained by running the same
    machinery on the surrogate problem A = I, b = x_hat_ref, whose global cost is exactly
    1 - |<x_hat|psi>|^2.  This is independent of the Laplacian and of the nullspace.
    """
    out = {}
    for name, op, b in cases:
        n = op.n_qubits
        x_ref, _ = solve_direct(op, b)
        xh = x_ref / np.linalg.norm(x_ref)
        pb = VQLSProblem(op.A, b, op.lcu, n)
        surrogate = VQLSProblem(np.eye(op.dim), xh, [(1.0, "I" * n)], n)
        probe_depths = sorted(set(list(depths) + [2 * max(depths)]))
        floor, cap = {}, {}
        for L in probe_depths:
            P = n_params(n, L)
            fs, cs = [], []
            for _ in range(restarts):
                th0 = rng.uniform(-np.pi, np.pi, P)
                fs.append(solve_lbfgs(pb, L, th0, x_ref, kind="global", maxiter=maxiter, tol=1e-10).cost)
                cs.append(solve_lbfgs(surrogate, L, rng.uniform(-np.pi, np.pi, P), xh,
                                      kind="global", maxiter=maxiter, tol=1e-12).cost)
            floor[L] = {"best_cost": float(min(fs)), "worst_cost": float(max(fs)),
                        "spread": float(max(fs) - min(fs)), "restarts": restarts}
            cap[L] = {"max_overlap_sq": float(1.0 - min(cs)), "restarts": restarts}
        ctrl = None
        if name == cases[0][0]:      # control on the smallest case only (cost)
            Lc = max(depths)
            P = n_params(n, Lc)
            def _cap(t):
                sur = VQLSProblem(np.eye(op.dim), t, [(1.0, "I" * n)], n)
                return float(1.0 - min(solve_lbfgs(sur, Lc, rng.uniform(-np.pi, np.pi, P), t,
                                                   kind="global", maxiter=maxiter, tol=1e-12).cost
                                       for _ in range(6)))
            rand = []
            for _ in range(4):
                t = rng.normal(size=op.dim)
                rand.append(_cap(t / np.linalg.norm(t)))
            reach = _cap(ansatz_state(rng.uniform(-np.pi, np.pi, P), n, Lc))
            ctrl = {"depth": Lc, "random_targets_max_overlap_sq": rand,
                    "reachable_target_max_overlap_sq": reach,
                    "physical_target_max_overlap_sq": cap[Lc]["max_overlap_sq"]}
            print(f"  [{name}] control L={Lc}: reachable target {reach:.6f}, "
                  f"random targets {np.round(rand, 4).tolist()}, physical target "
                  f"{cap[Lc]['max_overlap_sq']:.4f}", flush=True)
        out[name] = {"qubits": n, "cost_floor": floor, "overlap_cap": cap, "control": ctrl}
        print(f"  [{name}] floor " + " ".join(f"L{L}:{v['best_cost']:.3e}" for L, v in floor.items())
              + " | max|<psi|xhat>|^2 " + " ".join(f"L{L}:{v['max_overlap_sq']:.4f}"
                                                   for L, v in cap.items()), flush=True)
    return out


# --------------------------------------------------------------------------- D. gradient variance
def barren_scan(cases, depths, rng, n_draw) -> dict:
    out = {}
    for name, op, b in cases:
        pb = VQLSProblem(op.A, b, op.lcu, op.n_qubits)
        out[name] = {"qubits": op.n_qubits,
                     "scan": {L: {k: gradient_variance(pb, L, k, rng, n_draw=n_draw)
                                  for k in ("global", "local")} for L in depths}}
    return out


# --------------------------------------------------------------------------- E. time loop
def make_vqls_solver(op, depth, kind, rng, cold_restarts, maxiter_cold, maxiter_warm, tol):
    """Chorin-step solver: cold multi-start at the first step, warm start from theta* afterwards."""
    def solver(o, b, state):
        pb = VQLSProblem(o.A, b, o.lcu, o.n_qubits)
        x_ref, _ = solve_direct(o, b)
        P = n_params(o.n_qubits, depth)
        if "theta" not in state:
            best = None
            for _ in range(cold_restarts):
                r = solve_lbfgs(pb, depth, rng.uniform(-np.pi, np.pi, P), x_ref,
                                kind=kind, maxiter=maxiter_cold, tol=tol)
                if best is None or r.cost < best.cost:
                    best = r
        else:
            best = solve_lbfgs(pb, depth, state["theta"], x_ref, kind=kind,
                               maxiter=maxiter_warm, tol=tol)
        state["theta"] = best.theta
        info = {"matvecs": 0, "nfev": best.circuit_evals, "cost_evals": best.cost_evals,
                "rel_res": best.residual, "cost": best.cost, "sol_err": best.sol_err,
                "null_weight": best.null_weight}
        return best.x, info
    return solver


def time_loop_study(case, op, n_steps, depths, rng, args_quick, kinds=("local",), extra_global=True) -> dict:
    ref = run_reference(case, op, n_steps)
    arms = {}

    def record(label, rows, meta=None):
        agg = {}
        for cut in (10, n_steps):
            if cut <= len(rows):
                r = rows[cut - 1]
                agg[f"step{cut}"] = {k: r[k] for k in r if k not in ("step",)}
        ce = [r.get("cost_evals", 0) for r in rows]
        arms[label] = {"rows": rows, "at": agg,
                       "total_matvecs": int(sum(r["matvecs"] for r in rows)),
                       # one circuit evaluation = one |psi(theta)> preparation = one full Hadamard-test set;
                       # one cost evaluation = one value of C(theta), i.e. 2P+1 circuits for a gradient step
                       "total_circuit_evals": int(sum(r["nfev"] for r in rows)),
                       "total_cost_evals": int(sum(ce)),
                       "cost_evals_cold_first_step": int(ce[0]),
                       "cost_evals_warm_median": float(np.median(ce[1:])) if len(ce) > 1 else 0.0,
                       "cost_evals_warm_max": int(max(ce[1:])) if len(ce) > 1 else 0,
                       **(meta or {})}
        m = rows[-1]
        print(f"    {label:22s} div={m['div_l2']:.2e} err={m.get('err_l2', float('nan')):.2e} "
              f"dev={m.get('dev_l2', float('nan')):.2e} mv={arms[label]['total_matvecs']} "
              f"ce={arms[label]['total_cost_evals']}", flush=True)

    rows, _, _ = run_loop(case, op, lambda o, b, s: solve_direct(o, b), n_steps, reference=ref)
    record("direct", rows)
    for tol in (1e-2, 1e-4):
        def mk(t):
            def s_(o, b, st):
                x, i = solve_cg(o, b, tol=t, x0=st.get("p"))
                st["p"] = x
                return x, i
            return s_
        rows, _, _ = run_loop(case, op, mk(tol), n_steps, reference=ref)
        record(f"cg_tol{tol:g}", rows)
    if op.bc == "periodic" and op.N >= 4:
        mg = Multigrid2Level(op)

        def mgs(o, b, st):
            x, i = solve_multigrid(o, b, tol=1e-4, x0=st.get("p"), mg=mg)
            st["p"] = x
            return x, i
        rows, _, _ = run_loop(case, op, mgs, n_steps, reference=ref)
        record("multigrid_V(2,2)", rows)
    for kind in kinds:
        for L in depths:
            solver = make_vqls_solver(op, L, kind, rng, cold_restarts=2 if args_quick else 4,
                                      maxiter_cold=400, maxiter_warm=120, tol=1e-8)
            rows, _, _ = run_loop(case, op, solver, n_steps, reference=ref)
            record(f"vqls_L{L}_{kind}", rows,
                   {"hadamard_tests_per_cost_eval": hadamard_tests(op, kind),
                    "total_hadamard_tests": hadamard_tests(op, kind) * int(sum(r["nfev"] for r in rows)),
                    "ansatz": ansatz_stats(op.n_qubits, L)})
    if extra_global:
        L = depths[len(depths) // 2]
        solver = make_vqls_solver(op, L, "global", rng, cold_restarts=2 if args_quick else 4,
                                  maxiter_cold=400, maxiter_warm=120, tol=1e-8)
        rows, _, _ = run_loop(case, op, solver, n_steps, reference=ref)
        record(f"vqls_L{L}_global", rows,
               {"hadamard_tests_per_cost_eval": hadamard_tests(op, "global"),
                "total_hadamard_tests": hadamard_tests(op, "global") * int(sum(r["nfev"] for r in rows))})
    return arms


# --------------------------------------------------------------------------- F. shot noise
def shot_study(op, b, depth, shots, rng, maxiter) -> dict:
    n = op.n_qubits
    x_ref, _ = solve_direct(op, b)
    pb = VQLSProblem(op.A, b, op.lcu, n)
    P = n_params(n, depth)
    out = {"shots_per_term": shots, "depth": depth, "qubits": n, "pauli_terms": op.n_terms}
    for kind in ("global", "local"):
        best = None
        for _ in range(3):
            r = solve_lbfgs(pb, depth, rng.uniform(-np.pi, np.pi, P), x_ref, kind=kind,
                            maxiter=400, tol=1e-10)
            if best is None or r.cost < best.cost:
                best = r
        sc = ShotCost(pb, depth, shots, rng)
        draws = [sc(best.theta, kind) for _ in range(30)]
        exact_at_opt = pb.cost(best.theta, depth, kind)
        sc2 = ShotCost(pb, depth, shots, rng)
        th0 = rng.uniform(-np.pi, np.pi, P)
        rs = solve_cobyla(pb, depth, th0, x_ref, kind=kind, maxiter=maxiter,
                          cost_fn=lambda th: sc2(th, kind))
        rn = solve_cobyla(pb, depth, th0, x_ref, kind=kind, maxiter=maxiter)
        out[kind] = {
            "exact_cost_at_opt": float(exact_at_opt),
            "shot_estimator_mean": float(np.mean(draws)), "shot_estimator_std": float(np.std(draws)),
            "noise_floor_cost": float(np.mean(draws)),
            "hadamard_tests_per_cost_eval": hadamard_tests(op, kind),
            "shots_per_cost_eval": hadamard_tests(op, kind) * shots,
            "cobyla_shot_cost_exact": float(rs.cost), "cobyla_shot_residual": float(rs.residual),
            "cobyla_shot_cost_evals": int(rs.cost_evals),
            "cobyla_shot_total_shots": int(rs.cost_evals * hadamard_tests(op, kind) * shots),
            "cobyla_exact_cost": float(rn.cost), "cobyla_exact_residual": float(rn.residual),
        }
        print(f"    shots {kind}: noise floor {np.mean(draws):.2e} +- {np.std(draws):.2e}; "
              f"COBYLA-on-shots res {rs.residual:.2e} vs exact-cost COBYLA res {rn.residual:.2e}", flush=True)
    return out


# --------------------------------------------------------------------------- figures
def make_figures(out_dir, timeloops, singles, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    styles = {"direct": ("k", "-"), "cg_tol0.01": ("tab:orange", "--"), "cg_tol0.0001": ("tab:red", "--"),
              "multigrid_V(2,2)": ("tab:green", "-.")}

    def sty(lab):
        if lab in styles:
            return styles[lab]
        c = {"2": "tab:blue", "4": "tab:purple", "6": "tab:brown"}.get(lab.split("_")[1][1:], "tab:gray")
        return (c, ":" if lab.endswith("global") else "-")

    # (1) error vs time step, (2) divergence vs time step
    for fname, key, ylab in (("error_vs_step.png", "dev_l2", "‖u − u_direct‖₂ / ‖u_direct‖₂"),
                             ("divergence_vs_step.png", "div_l2", "‖∇·u‖₂ after projection")):
        keys = list(timeloops)
        fig, axes = plt.subplots(1, len(keys), figsize=(5.6 * len(keys), 4.2), squeeze=False)
        for ax, gname in zip(axes[0], keys):
            for lab, arm in timeloops[gname].items():
                if key not in arm["rows"][0]:
                    continue
                y = np.array([max(r[key], 1e-18) for r in arm["rows"]])
                col, ls = sty(lab)
                ax.semilogy([r["step"] for r in arm["rows"]], y, ls, color=col, label=lab, lw=1.4)
            if key == "dev_l2":
                arm = timeloops[gname]["direct"]
                if "err_l2" in arm["rows"][0]:
                    ax.semilogy([r["step"] for r in arm["rows"]],
                                [r["err_l2"] for r in arm["rows"]], "k:", lw=2,
                                label="direct vs analytic (discretisation)")
            ax.set_xlabel("time step"); ax.set_ylabel(ylab); ax.set_title(gname)
            ax.grid(alpha=.3); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(f"{out_dir}/{fname}", dpi=150); plt.close(fig)

    # (3) VQLS cost vs iteration, global vs local, per depth
    names = list(singles)
    fig, axes = plt.subplots(1, len(names), figsize=(5.4 * len(names), 4.2), squeeze=False)
    for ax, nm in zip(axes[0], names):
        for L, d in singles[nm]["depths"].items():
            for kind, ls in (("global", "--"), ("local", "-")):
                if kind not in d["cost"]:
                    continue
                h = d["cost"][kind]["optimisers"].get("lbfgs", {}).get("history_best", [])
                if h:
                    ax.semilogy(np.maximum(h, 1e-14), ls,
                                color={2: "tab:blue", 4: "tab:purple", 6: "tab:brown"}.get(int(L), "gray"),
                                label=f"L={L} {kind}", lw=1.3)
        ax.set_xlabel("L-BFGS iteration (2P+1 circuits each)"); ax.set_ylabel("VQLS cost C")
        ax.set_title(nm); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{out_dir}/vqls_convergence.png", dpi=150); plt.close(fig)

    # (4) best residual vs number of Pauli terms in the LCU
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    mk = {2: "o", 4: "s", 6: "^"}
    cols = {}
    for nm, e in singles.items():
        cols.setdefault(nm, f"C{len(cols)}")
        for L, d in e["depths"].items():
            best = min((o["best_residual"] for k in d["cost"].values()
                        for o in k["optimisers"].values()), default=np.nan)
            ax.scatter(e["pauli_terms"], max(best, 1e-11), marker=mk.get(int(L), "x"), s=70,
                       color=cols[nm], alpha=.85,
                       label=f"{nm} ({e['qubits']}q)" if int(L) == 2 else None)
        ax.annotate(f"{e['qubits']} qubits", (e["pauli_terms"], 3.0),
                    ha="center", fontsize=7, color=cols[nm])
    ax.axhline(1e-4, color="k", ls=":", lw=1)
    ax.text(23.4, 1.6e-4, "1e-4", fontsize=7, ha="right")
    ax.set_yscale("log"); ax.set_ylim(1e-11, 30)
    ax.set_xlim(3.5, 24.5)
    ax.set_xlabel("Pauli terms in the LCU of A  (= 3N/2 − 1 periodic, 3N − 3 Neumann)")
    ax.set_ylabel("best relative residual ‖Ax−b‖/‖b‖\n(best of any depth and any optimiser)")
    ax.grid(alpha=.3)
    h = [plt.Line2D([], [], ls="", marker=mk[L], color="0.3", label=f"L = {L}") for L in (2, 4, 6)]
    ax.legend(handles=ax.get_legend_handles_labels()[0] + h, fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{out_dir}/residual_vs_terms.png", dpi=150); plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    args = parse_args("VQLS for the pressure-Poisson step of a Chorin projection loop",
                      lambda p: (p.add_argument("--steps", type=int, default=50),
                                 p.add_argument("--shots", type=int, default=2000)))
    t0 = time.perf_counter()
    be = get_backend(args.backend, seed=args.seed)     # used for the IR / ansatz cross-check
    rng = np.random.default_rng(args.seed)
    quick = args.quick

    if quick:
        grids, depths, restarts, n_steps = [4], [2], 2, 10
        optnames, kinds, n_draw = ["lbfgs", "adam"], ["global", "local"], 40
        maxiter = {"lbfgs": 300, "adam": 300, "cobyla": 300}
        big_cases, do_cavity, do_shots = False, False, True
    else:
        grids, depths, restarts, n_steps = [4, 8], [2, 4, 6], 4, args.steps
        optnames, kinds, n_draw = ["lbfgs", "adam", "cobyla"], ["global", "local"], 200
        maxiter = {"lbfgs": 500, "adam": 600, "cobyla": 800}
        big_cases, do_cavity, do_shots = True, True, True

    print("== A. operator / LCU table", flush=True)
    ops = operator_table(dense_upto=16, upto_1d=64)
    for r in ops["rows"][:8]:
        print(f"  N={r['N']:2d} {r['bc']:8s} qubits={r['qubits_2d']} terms2d={r['pauli_terms_2d']:2d}"
              + (f" kappa={r['kappa']:.2f}" if "kappa" in r else ""), flush=True)

    # cases for the single-solve study
    cases = []
    for N in ([4, 8] if not quick else [4]):
        c = TaylorGreen(N)
        op = PoissonOperator(N, "periodic")
        cases.append((f"taylor_green_N{N}", op, first_rhs(c)))
    if big_cases:
        c16 = TaylorGreen(16)
        cases.append(("taylor_green_N16", PoissonOperator(16, "periodic"), first_rhs(c16)))
        cav = LidDrivenCavity(8)
        opn = PoissonOperator(8, "neumann")
        cases.append(("cavity_N8_neumann", opn, spun_up_rhs(cav, opn)))

    print("== B. single-solve study", flush=True)
    singles = single_solve_study(cases, depths, kinds, optnames, restarts, rng, maxiter)

    print("== C. structure-removing control (physical vs random rhs)", flush=True)
    ctrl = structure_control(cases[:2], depths, rng, restarts, maxiter["lbfgs"])

    print("== C2. expressivity probe (many restarts, extra depth, reachable overlap)", flush=True)
    # dedicated stream so that adding this probe does not perturb the rest of the run
    expr = expressivity_probe(cases, depths, np.random.default_rng(args.seed + 1000),
                              restarts=4 if quick else 12, maxiter=maxiter["lbfgs"])

    print("== D. gradient-variance (barren-plateau) scan", flush=True)
    barren = barren_scan(cases[:2], depths, rng, n_draw)

    print("== E. time loop (Taylor-Green)", flush=True)
    timeloops = {}
    for N in grids:
        case = TaylorGreen(N)
        op = PoissonOperator(N, "periodic")
        print(f"  grid {N}x{N} ({op.n_qubits} qubits, {op.n_terms} Pauli terms, kappa={op.kappa:.2f})",
              flush=True)
        timeloops[f"N{N}"] = time_loop_study(case, op, n_steps, depths, rng, quick)

    cavity = None
    if do_cavity:
        print("== G. cavity (Neumann operator, qualitative)", flush=True)
        cav = LidDrivenCavity(8)
        opn = PoissonOperator(8, "neumann")
        cavity = time_loop_study(cav, opn, n_steps, [4], rng, quick,
                                 kinds=("global",), extra_global=False)

    shots = None
    if do_shots:
        print("== F. shot noise at N = 4", flush=True)
        c4 = TaylorGreen(4)
        op4 = PoissonOperator(4, "periodic")
        shots = shot_study(op4, first_rhs(c4), depth=2, shots=args.shots, rng=rng,
                           maxiter=150 if quick else 400)

    # cross-check the fast ansatz kernel against the qcore backend (rule 3)
    th = rng.uniform(-np.pi, np.pi, n_params(4, 2))
    from vqls_cfd.vqls import ansatz_circuit
    kernel_err = float(np.abs(ansatz_state(th, 4, 2) - be.statevector(ansatz_circuit(th, 4, 2)).real).max())

    make_figures(args.out, timeloops, singles, args.seed)

    case4 = TaylorGreen(4)
    metrics = {
        "operators": ops,
        "single_solve": singles,
        "structure_control": ctrl,
        "expressivity_probe": expr,
        "gradient_variance": barren,
        "time_loop": timeloops,
        "cavity": cavity,
        "shot_noise": shots,
        "ansatz_kernel_vs_qcore_max_abs_diff": kernel_err,
    }
    config = {
        "grids": grids, "depths": depths, "restarts": restarts, "n_steps": n_steps,
        "optimisers": optnames, "costs": kinds, "gradient_draws": n_draw, "maxiter": maxiter,
        "shots_per_hadamard_test": args.shots, "quick": quick,
        "flow": {"case": "2-D Taylor-Green vortex, periodic, staggered MAC",
                 "nu": case4.nu, "dt": case4.dt, "domain": "[0, 2pi)^2",
                 "cfl": TaylorGreen(max(grids)).stability()},
        "cavity": {"case": "lid-driven cavity, Neumann pressure, qualitative",
                   "N": 8, "nu": 0.1, "dt": 0.01, "u_lid": 1.0} if do_cavity else None,
        "ansatz": "hardware-efficient RY layer + CZ ring, P = n(L+1)",
        "state_prep": "exact amplitude loading of |b> (assumed oracle, gate cost not counted)",
        "nullspace": "constant mode projected out (the projection step is invariant under p -> p + c)",
    }
    write_results(args.out, config, metrics, be.name, args.seed, t0)


if __name__ == "__main__":
    main()
