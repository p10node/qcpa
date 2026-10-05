"""Grover shift-search for barcode demultiplexing: oracle A (classical lookup) vs oracle B (quantum-data
barrel shifter), statevector (aer) vs decision diagrams (DDSIM), and the classical baselines. See README."""
from __future__ import annotations
import time
import numpy as np
from qcore import get_backend
from qseqalign.common import parse_args, write_results
from qseqalign.dna import make_instance, matching_offsets, time_classical
from qseqalign.oracle import grover_circuit, iteration_counts, layout
from qseqalign.simulate import success_aer, ddsim_run, k_opt, theory

AER_MAX = 24


def main():
    args = parse_args("DD sequence alignment", lambda p: (p.add_argument("--shots", type=int, default=4096),
                                                        p.add_argument("--dd-budget", type=float, default=120.0)))
    t0 = time.perf_counter()
    be = get_backend(args.backend, seed=args.seed)
    if args.quick:
        configs = [(4, 2), (4, 3)]; seeds = [0]; mms = [0]; dd_max_qubits = 40
    else:
        configs = [(4, 2), (4, 3), (6, 2), (6, 3), (8, 2), (8, 3), (8, 4), (12, 3), (16, 3)]; seeds = [0, 1, 2]; mms = [0, 1]; dd_max_qubits = 80
    rows = []; dd_budget_left = args.dd_budget
    for (n_q, n_o) in configs:
        for seed in seeds:
            for mm in mms:
                inst = make_instance(n_q, n_o, seed=args.seed * 100 + seed, mismatches=mm)
                N = 1 << n_o
                for style in ("A", "B"):
                    M = matching_offsets(inst["read"], inst["barcode"], n_o, mm)
                    if not M:
                        continue
                    ko = k_opt(N, len(M))
                    cnt = iteration_counts(inst, style, mm, M)
                    row = {"n_q": n_q, "n_o": n_o, "n_r": inst["n_r"], "seed": seed, "max_mismatch": mm, "style": style, "planted_offset": inst["planted_offset"],
                           "M": len(M), "N": N, "k_opt": ko, "counts": cnt, "theory_k_opt": theory(N, len(M), ko), "aer": None, "ddsim": None}
                    ks = list(range(0, ko + 2))
                    if cnt["qubits"] <= AER_MAX:
                        ta = time.perf_counter(); P = []
                        for k in ks:
                            c, lay = grover_circuit(inst, style, k, mm, M); P.append(success_aer(be, c, lay, set(M)))
                        row["aer"] = {"k": ks, "P": P, "theory": [theory(N, len(M), k) for k in ks], "time_s": time.perf_counter() - ta,
                                      "max_abs_dev": float(np.max(np.abs(np.array(P) - np.array([theory(N, len(M), k) for k in ks]))))}
                    if cnt["qubits"] <= dd_max_qubits and dd_budget_left > 0:
                        c, lay = grover_circuit(inst, style, ko, mm, M)
                        r = ddsim_run(c, lay, set(M), shots=args.shots, seed=args.seed)
                        dd_budget_left -= r["time_s"]
                        r["k"] = ko; r["abs_dev_from_theory"] = abs(r["success"] - theory(N, len(M), ko)); row["ddsim"] = r
                    rows.append(row)
                    aer_txt = f"aer P(k_opt)={row['aer']['P'][ko]:.3f} dev={row['aer']['max_abs_dev']:.0e} ({row['aer']['time_s']:.1f}s)" if row["aer"] else "aer -"
                    dd_txt = f"dd P={row['ddsim']['success']:.3f} ({row['ddsim']['time_s']:.3f}s)" if row["ddsim"] else "dd -"
                    print(f"n_q={n_q} n_o={n_o} n_r={inst['n_r']} mm={mm} seed={seed} {style} q={cnt['qubits']} M={len(M)} k_opt={ko} theory={row['theory_k_opt']:.3f} "
                          f"T/iter={cnt['t_count']} cswap={cnt['cswap']} depth={cnt['depth']} | {aer_txt} | {dd_txt}", flush=True)
    classical = {f"n_r{inst_n_r}_n_q{n_q}": time_classical(inst_n_r, n_q, args.seed, n_reads=5000 if args.quick else 20000)
                 for (n_q, n_o) in configs[:: max(1, len(configs) // 4)] for inst_n_r in [n_q + (1 << n_o) - 1]}
    # quantum "per-read" cost model: k_opt iterations x T per iteration, at 1e6 logical T/s
    for r in rows:
        r["quantum_per_read_s_at_1e6_T"] = r["k_opt"] * r["counts"]["t_count"] / 1e6

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from pathlib import Path
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for r in [r for r in rows if r["aer"] and r["seed"] == 0 and r["max_mismatch"] == 0]:
        l, = ax.plot(r["aer"]["k"], r["aer"]["P"], marker="o", ms=4, label=f"{r['style']} n_q={r['n_q']} n_o={r['n_o']} ({r['counts']['qubits']} q)")
        ax.plot(r["aer"]["k"], r["aer"]["theory"], ls="--", color=l.get_color(), alpha=.6)
    ax.set_xlabel("Grover iterations k"); ax.set_ylabel("P(offset register = a match)"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    ax.set_title("statevector (aer); dashed = sin²((2k+1)θ)"); fig.tight_layout(); fig.savefig(out / "success_vs_k.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for style, st in (("A", "k--o"), ("B", "C0-s")):
        rs = sorted([r for r in rows if r["style"] == style and r["seed"] == 0 and r["max_mismatch"] == 0], key=lambda r: r["n_r"])
        axes[0].plot([r["n_r"] for r in rs], [r["counts"]["qubits"] for r in rs], st, label=f"oracle {style} qubits")
        axes[1].plot([r["n_r"] for r in rs], [r["counts"]["t_count"] for r in rs], st, label=f"oracle {style} T / iteration")
    axes[0].set_xlabel("read length n_r (bases)"); axes[0].set_ylabel("qubits"); axes[0].grid(alpha=.3); axes[0].legend(fontsize=8)
    axes[1].set_xlabel("read length n_r (bases)"); axes[1].set_ylabel("T count per Grover iteration"); axes[1].set_yscale("log"); axes[1].grid(alpha=.3); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "resources_vs_read_length.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    dd = [r for r in rows if r["ddsim"] and r["style"] == "B"]
    ax.scatter([r["counts"]["qubits"] for r in dd], [r["ddsim"]["time_s"] for r in dd], c=[r["k_opt"] for r in dd], cmap="viridis", label="DDSIM oracle B (colour = k_opt)")
    ae = [r for r in rows if r["aer"] and r["style"] == "B"]
    ax.scatter([r["counts"]["qubits"] for r in ae], [r["aer"]["time_s"] / len(r["aer"]["k"]) for r in ae], marker="x", color="r", label="aer statevector, per circuit")
    ax.axvline(AER_MAX, color="gray", ls=":", label="statevector limit used here")
    ax.set_xlabel("qubits"); ax.set_ylabel("time [s]"); ax.set_yscale("log"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "ddsim_time_vs_qubits.png", dpi=150); plt.close(fig)

    agg = {"n_rows": len(rows),
           "aer_max_abs_dev": float(max(r["aer"]["max_abs_dev"] for r in rows if r["aer"])),
           "ddsim_max_abs_dev": float(max(r["ddsim"]["abs_dev_from_theory"] for r in rows if r["ddsim"])) if any(r["ddsim"] for r in rows) else None,
           "ddsim_max_qubits": max((r["counts"]["qubits"] for r in rows if r["ddsim"]), default=0),
           "ddsim_max_time_s": max((r["ddsim"]["time_s"] for r in rows if r["ddsim"]), default=0),
           "dd_budget_left_s": dd_budget_left, "classical": classical}
    write_results(args.out, {"configs": configs, "seeds": seeds, "max_mismatch": mms, "shots": args.shots, "aer_max_qubits": AER_MAX, "dd_max_qubits": dd_max_qubits, "T_per_ccx_or_cswap": 7},
                  agg, be.name, args.seed, t0, extra={"rows": rows})


if __name__ == "__main__":
    main()
