"""Clifford quantum cellular automata as procedural texture / terrain generators.

Produces results/results.json and five PNG figures. See README.md.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from qcore import get_backend
from qcore.providers.stim_clifford import to_stim   # timing decomposition only (see README 6)

from qca_procgen.common import parse_args, write_results
from qca_procgen import baselines as B
from qca_procgen import stats as S
from qca_procgen.qca import (RULES, RULE_DOC, qca_body_1d, qca_body_2d, with_measurement,
                             sample_field, spacetime_1d, seed_bits, h_pattern, random_clifford_word)

MAX_R = 32


def make_config(quick: bool) -> dict:
    if quick:
        return dict(quick=True, shots=256, n_values=[64, 256], t_values=[8, 32], nt_cap=4096,
                    n_ref=256, t_ref=8, h_density=0.25,
                    regime_n=64, regime_t=8, h_density_values=[0.0, 0.25, 1.0],
                    gallery_n=64, gallery_rows=8, gallery_densities=[0.0, 0.25],
                    l_values=[16], steps_2d={16: 8}, h_density_2d=0.0,
                    height_L=16, height_shots=128,
                    timing_n=[64, 128, 256], timing_t=4,
                    nonclifford_n=[], nonclifford_steps=3, seed_kind="random", density=0.25)
    return dict(quick=False, shots=512, n_values=[64, 256, 1024, 4096], t_values=[8, 32, 128],
                nt_cap=32768, n_ref=256, t_ref=32, h_density=0.25,
                regime_n=128, regime_t=32, h_density_values=[0.0, 0.125, 0.25, 0.5, 1.0],
                gallery_n=128, gallery_rows=20, gallery_densities=[0.0, 0.25],
                l_values=[16, 32, 64], steps_2d={16: 8, 32: 8, 64: 3}, h_density_2d=0.0,
                height_L=64, height_shots=256,
                timing_n=[64, 128, 256, 512, 1024, 2048, 4096], timing_t=4,
                nonclifford_n=[12, 16], nonclifford_steps=3, seed_kind="random", density=0.25)


def _p(tag, st, **kw):
    extra = " ".join(f"{k}={v}" for k, v in kw.items())
    print(f"  {tag:<34s} H1={st['mean_marginal_entropy']:.3f} det={st['deterministic_fraction']:.3f} "
          f"xi={st['corr_length']:.2f} C1={st['C1']:+.3f} MImax={st['mi_max_r_gt0']:.4f} "
          f"MItot={st['mi_total']:.3f} slope={st['spectrum_slope']:+.2f} "
          f"struct={st['structure_fraction']:.3f} {extra}", flush=True)


# ------------------------------------------------------------------ blocks
def run_grid_1d(be, cfg, args) -> list[dict]:
    rows = []
    for n in cfg["n_values"]:
        bits = seed_bits(n, cfg["seed_kind"], args.seed, cfg["density"])
        hb = h_pattern(n, cfg["h_density"], args.seed)
        for t in cfg["t_values"]:
            if n * t > cfg["nt_cap"]:
                continue
            for rule in RULES:
                t0 = time.perf_counter()
                c = with_measurement(qca_body_1d(n, rule, t, bits, hb, args.rule_seed), "z")
                f = sample_field(be, c, cfg["shots"])
                st = S.field_stats(f, min(MAX_R, n // 2))
                st.update(rule=rule, n=n, steps=t, h_density=cfg["h_density"], basis="z",
                          gates=len(c), elapsed=time.perf_counter() - t0)
                rows.append(st)
                _p(f"1D {rule} N={n} T={t}", st, s=f"{st['elapsed']:.1f}s")
    return rows


def run_baselines_1d(cfg, args) -> list[dict]:
    rows = []
    for n in cfg["n_values"]:
        for t in cfg["t_values"]:
            if n * t > cfg["nt_cap"]:
                continue
            fields = {f"rule{r}": B.eca_field(r, n, t, cfg["shots"], seed=args.seed) for r in B.ECA_RULES}
            fields["perlin"] = B.perlin_field(n, cfg["shots"], res=8, octaves=4, seed=args.seed)
            fields["uniform"] = B.uniform_field(n, cfg["shots"], seed=args.seed)
            for name, f in fields.items():
                st = S.field_stats(f, min(MAX_R, n // 2))
                st.update(rule=name, n=n, steps=t)
                rows.append(st)
                _p(f"1D {name} N={n} T={t}", st)
    return rows


def run_regimes(be, cfg, args) -> list[dict]:
    """Sweep the 'quantum content' of the initial state and the measurement basis."""
    n, t = cfg["regime_n"], cfg["regime_t"]
    bits = seed_bits(n, cfg["seed_kind"], args.seed, cfg["density"])
    rows = []
    for hd in cfg["h_density_values"]:
        hb = h_pattern(n, hd, args.seed)
        for rule in RULES:
            body = qca_body_1d(n, rule, t, bits, hb, args.rule_seed)
            bases = ("z", "x") if abs(hd - cfg["h_density"]) < 1e-9 else ("z",)
            for basis in bases:
                f = sample_field(be, with_measurement(body, basis), cfg["shots"])
                st = S.field_stats(f, min(MAX_R, n // 2))
                st.update(rule=rule, n=n, steps=t, h_density=hd, basis=basis)
                rows.append(st)
                _p(f"rg {rule} h={hd} {basis}-basis", st)
    return rows


def run_2d(be, cfg, args) -> tuple[list[dict], dict]:
    rows, maps = [], {}
    for L in cfg["l_values"]:
        steps, shots = cfg["steps_2d"][L], cfg["height_shots"]
        bits = seed_bits(L * L, cfg["seed_kind"], args.seed, cfg["density"])
        hb = h_pattern(L * L, cfg["h_density_2d"], args.seed)
        for rule in RULES:
            c = with_measurement(qca_body_2d(L, rule, steps, bits, hb, args.rule_seed), "z")
            f = sample_field(be, c, shots)
            zmean = f.mean(axis=0).reshape(L, L)
            smooth = S.box_smooth(f[0].reshape(L, L).astype(float), 2)
            st = S.heightmap_stats(zmean); sm = S.heightmap_stats(smooth)
            st["quantization_deviation"] = S.quantization_deviation(zmean.reshape(-1))
            rows.append({"gen": rule, "L": L, "steps": steps, "kind": "zmean", **st})
            rows.append({"gen": rule, "L": L, "steps": steps, "kind": "smoothed_shot", **sm})
            if L == cfg["height_L"]:
                maps[rule] = (zmean, smooth)
            print(f"  2D {rule:>13s} L={L:3d} levels={st['n_distinct_levels']:5d} "
                  f"qdev={st['quantization_deviation']:.4f} grad={st['grad_mean']:.3f} "
                  f"walk={st['walkable_fraction']:.3f} | smoothed: grad={sm['grad_mean']:.3f} "
                  f"walk={sm['walkable_fraction']:.3f} lcc={sm['largest_walkable_component']:.3f}", flush=True)
        rng = np.random.default_rng(args.seed)
        for name, h in (("perlin", B.fbm_2d(L, res=4, octaves=3, seed=args.seed)),
                        ("uniform", (rng.random((L, L)) < 0.5).astype(float))):
            st = S.heightmap_stats(h); sm = S.heightmap_stats(S.box_smooth(h, 2))
            st["quantization_deviation"] = S.quantization_deviation(S.normalize01(h).reshape(-1))
            rows.append({"gen": name, "L": L, "steps": 0, "kind": "zmean", **st})
            rows.append({"gen": name, "L": L, "steps": 0, "kind": "smoothed_shot", **sm})
            if L == cfg["height_L"]:
                maps[name] = (h, S.box_smooth(h, 2))
            print(f"  2D {name:>13s} L={L:3d} levels={st['n_distinct_levels']:5d} "
                  f"qdev={st['quantization_deviation']:.4f} grad={st['grad_mean']:.3f} "
                  f"walk={st['walkable_fraction']:.3f} | smoothed: grad={sm['grad_mean']:.3f} "
                  f"walk={sm['walkable_fraction']:.3f} lcc={sm['largest_walkable_component']:.3f}", flush=True)
    return rows, maps


def run_timing(be, cfg, args) -> list[dict]:
    rows, t = [], cfg["timing_t"]
    for n in cfg["timing_n"]:
        bits = seed_bits(n, cfg["seed_kind"], args.seed, cfg["density"])
        hb = h_pattern(n, cfg["h_density"], args.seed)
        a = time.perf_counter()
        c = with_measurement(qca_body_1d(n, "cz_h", t, bits, hb, args.rule_seed), "z")
        b = time.perf_counter(); to_stim(c)
        d = time.perf_counter(); be.run(c, shots=64)
        e = time.perf_counter()
        rows.append({"n": n, "steps": t, "gates": len(c), "t_build": b - a, "t_to_stim": d - b,
                     "t_run": e - d, "t_run_minus_convert": e - d - (d - b), "t_total": e - a,
                     "us_per_gate": (e - a) / len(c) * 1e6})
        print(f"  timing N={n:5d} gates={len(c):8d} build={b-a:6.3f}s convert={d-b:6.3f}s "
              f"run={e-d:6.3f}s total={rows[-1]['t_total']:6.3f}s "
              f"({rows[-1]['us_per_gate']:.1f} us/gate)", flush=True)
    return rows


def run_nonclifford(cfg, args) -> dict:
    """Does Clifford-ness matter?  Same automaton with and without a layer of T gates,
    on an exact statevector.  Two rules, because the answer is not the same for both."""
    out = {"n_values": cfg["nonclifford_n"], "steps": cfg["nonclifford_steps"],
           "rules": ["cz_h", "cx_s"], "runs": []}
    if not cfg["nonclifford_n"]:
        return out
    be = get_backend("aer", seed=args.seed)
    lv = np.array([0.0, 0.5, 1.0])
    for n in cfg["nonclifford_n"]:
        bits = seed_bits(n, "random", args.seed, cfg["density"])
        hb = h_pattern(n, cfg["h_density"], args.seed)
        for rule in out["rules"]:
            for t_layer in (False, True):
                body = qca_body_1d(n, rule, cfg["nonclifford_steps"], bits, hb,
                                   args.rule_seed, t_layer)
                p = be.probabilities(body)
                marg = S.exact_marginal_from_probs(p, n)
                mi_pairs = S.exact_mi_pairs(p, n, min(8, n // 2))
                flat = mi_pairs.reshape(-1)
                dev = np.min(np.abs(marg[:, None] - lv[None, :]), axis=1)
                mdev = np.min(np.abs(flat[:, None] - np.array([0.0, 1.0])[None, :]), axis=1)
                rec = {"n": n, "rule": rule, "t_layer": t_layer, "clifford": body.is_clifford,
                       "marginals": [float(v) for v in marg],
                       "quantization_deviation": float(dev.mean()),
                       "max_quantization_deviation": float(dev.max()),
                       "n_distinct_marginals": int(len(np.unique(np.round(marg, 6)))),
                       "mi_curve": [float(v) for v in mi_pairs.mean(axis=1)],
                       "mi_pairs": [float(v) for v in flat],
                       "mi_pair_quantization_deviation": float(mdev.mean()),
                       "max_mi_pair_quantization_deviation": float(mdev.max()),
                       "frac_pairs_mi_gt0": float((flat > 1e-9).mean()),
                       "max_pair_mi": float(flat.max()),
                       "mean_marginal_entropy": float(S.binary_entropy(marg).mean())}
                out["runs"].append(rec)
                print(f"  nonclifford n={n} {rule:>5s} T-layer={t_layer!s:<5s} "
                      f"clifford={body.is_clifford!s:<5s} qdev={rec['quantization_deviation']:.2e} "
                      f"max={rec['max_quantization_deviation']:.2e} "
                      f"levels={rec['n_distinct_marginals']:3d} "
                      f"MIqdev_max={rec['max_mi_pair_quantization_deviation']:.3f} "
                      f"maxMI={rec['max_pair_mi']:.3f} "
                      f"frac(MI>0)={rec['frac_pairs_mi_gt0']:.3f}", flush=True)
    return out


# ------------------------------------------------------------------ figures
def fig_gallery(be, cfg, args, out: Path) -> None:
    import matplotlib.pyplot as plt
    n, rows = cfg["gallery_n"], cfg["gallery_rows"]
    bits = seed_bits(n, "center", args.seed)
    panels = []
    for hd in cfg["gallery_densities"]:
        hb = h_pattern(n, hd, args.seed)
        for rule in RULES:
            st = spacetime_1d(be, n, rule, rows, bits, hb, "z", args.rule_seed)
            panels.append((f"QCA {rule}, h={hd}", st))
    for r in B.ECA_RULES:
        panels.append((f"ECA rule {r}", B.eca_spacetime(r, n, rows, bits)))
    panels.append(("uniform random bits",
                   (np.random.default_rng(args.seed).random((rows + 1, n)) < 0.5).astype(np.uint8)))
    fig, axes = plt.subplots(3, 4, figsize=(14, 9))
    for ax, (title, img) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap="binary", interpolation="nearest", aspect="auto")
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("cell", fontsize=7); ax.set_ylabel("time step", fontsize=7)
        ax.tick_params(labelsize=6)
    fig.suptitle(f"1D space-time diagrams, N={n} cells, one seeded centre cell, one shot per row "
                 f"(h = fraction of cells started in |+-⟩)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "gallery_1d.png", dpi=150); plt.close(fig)


def fig_heightmaps(maps: dict, cfg, out: Path) -> None:
    import matplotlib.pyplot as plt
    order = [r for r in RULES if r in maps] + [k for k in ("perlin", "uniform") if k in maps]
    fig, axes = plt.subplots(2, len(order), figsize=(2.3 * len(order), 5.2), squeeze=False)
    for j, name in enumerate(order):
        for i, (img, lab) in enumerate(zip(maps[name], ("per-cell ⟨Z⟩ / field",
                                                        "box-smoothed single shot"))):
            ax = axes[i][j]
            ax.imshow(img, cmap="terrain", interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(name, fontsize=8)
            if j == 0:
                ax.set_ylabel(lab, fontsize=8)
    fig.suptitle(f"2D heightmaps, L={cfg['height_L']}, {cfg['height_shots']} shots, "
                 f"h={cfg['h_density_2d']}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "heightmaps_2d.png", dpi=150); plt.close(fig)


def fig_correlations(grid: list[dict], base: list[dict], cfg, out: Path) -> None:
    import matplotlib.pyplot as plt
    n, t = cfg["n_ref"], cfg["t_ref"]
    sel = [r for r in grid if r["n"] == n and r["steps"] == t] + \
          [r for r in base if r["n"] == n and r["steps"] == t]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for r in sel:
        C, MI = np.array(r["C"]), np.array(r["MI"])
        rr = np.arange(len(C))
        style = "-" if r["rule"] in RULES else "--"
        axes[0].plot(rr[1:], np.abs(C[1:]) + 1e-6, style, label=r["rule"], lw=1.3)
        axes[1].plot(rr[1:], MI[1:] + 1e-6, style, label=r["rule"], lw=1.3)
    axes[0].set_yscale("log"); axes[0].set_xlabel("distance r"); axes[0].set_ylabel("|C(r)|")
    axes[1].set_yscale("log"); axes[1].set_xlabel("distance r")
    axes[1].set_ylabel(r"$I(x_i ; x_{i+r})$ [bits]")
    axes[1].axhline(1.0 / (2 * cfg["shots"] * np.log(2)), color="k", ls=":", lw=1,
                    label="MI bias floor")
    for ax in axes:
        ax.grid(alpha=.3); ax.legend(fontsize=7, ncol=2)
    fig.suptitle(f"Spatial autocorrelation and 2-point mutual information, N={n}, T={t}, "
                 f"h={cfg['h_density']}, {cfg['shots']} shots", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "correlations.png", dpi=150); plt.close(fig)


def fig_timing(rows: list[dict], out: Path) -> None:
    import matplotlib.pyplot as plt
    ns = np.array([r["n"] for r in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for key, lab in (("t_total", "total (IR build + convert + Stim)"),
                     ("t_to_stim", "qcore IR → Stim conversion"),
                     ("t_build", "qcore IR construction")):
        ax.plot(ns, [r[key] for r in rows], marker="o", label=lab)
    ax.plot(ns, rows[0]["t_total"] * ns / ns[0], "k:", label="linear in N (reference)")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("N cells"); ax.set_ylabel("wall-clock [s]")
    ax.set_title(f"Cost vs N (rule cz_h, T={rows[0]['steps']}, 64 shots)", fontsize=10)
    ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "time_vs_n.png", dpi=150); plt.close(fig)


def fig_nonclifford(nc: dict, out: Path) -> None:
    import matplotlib.pyplot as plt
    if not nc["runs"]:
        return
    n = max(r["n"] for r in nc["runs"])
    runs = [r for r in nc["runs"] if r["n"] == n]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for r in runs:
        if r["rule"] != "cz_h":
            continue
        lab = "CZ+H + T-gate layer" if r["t_layer"] else "CZ+H (Clifford)"
        axes[0].plot(r["marginals"], marker="o", ms=4, label=lab)
    for y in (0.0, 0.5, 1.0):
        axes[0].axhline(y, color="k", ls=":", lw=.8)
    axes[0].set_xlabel("cell"); axes[0].set_ylabel("P(outcome = 1)"); axes[0].set_ylim(-0.05, 1.05)
    axes[0].set_title(f"per-cell marginals, CZ+H, N={n} (exact statevector, aer)", fontsize=9)

    rng = np.random.default_rng(0)
    labels = []
    for i, r in enumerate(runs):
        v = np.array(r["mi_pairs"])
        y = i + 0.16 * rng.standard_normal(v.size)
        axes[1].plot(v, y, ".", ms=4, alpha=.6,
                     color="tab:blue" if r["clifford"] else "tab:orange")
        labels.append(f"{r['rule']}{' + T' if r['t_layer'] else ''}")
    for x in (0.0, 1.0):
        axes[1].axvline(x, color="k", ls=":", lw=.8)
    axes[1].set_yticks(range(len(runs))); axes[1].set_yticklabels(labels, fontsize=8)
    axes[1].set_xlabel(r"per-pair $I(x_i ; x_{i+r})$ [bits], all $i$, $r \leq 8$")
    axes[1].set_xlim(-0.05, 1.05)
    axes[1].set_title("blue = Clifford (values only at 0 and 1), orange = non-Clifford", fontsize=9)
    for ax in axes:
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=7)
    fig.suptitle("Stabilizer quantisation: Clifford vs non-Clifford QCA", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "nonclifford.png", dpi=150); plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    args = parse_args("Clifford QCA as procedural texture/terrain generators",
                      lambda p: (p.add_argument("--shots", type=int, default=None),
                                 p.add_argument("--rule-seed", type=int, default=7)))
    t0 = time.perf_counter()
    cfg = make_config(args.quick)
    if args.shots:
        cfg["shots"] = args.shots
    cfg["rule_seed"] = args.rule_seed
    cfg["rand_clifford_word"] = random_clifford_word(args.rule_seed).describe()
    cfg["rule_doc"] = RULE_DOC
    be = get_backend(args.backend or "stim", seed=args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    import matplotlib; matplotlib.use("Agg")

    print("[1/7] 1D QCA grid", flush=True);              grid = run_grid_1d(be, cfg, args)
    print("[2/7] 1D classical baselines", flush=True);   base = run_baselines_1d(cfg, args)
    print("[3/7] initial-state / basis regimes", flush=True); reg = run_regimes(be, cfg, args)
    print("[4/7] 2D heightmaps", flush=True);            rows2d, maps = run_2d(be, cfg, args)
    print("[5/7] timing vs N", flush=True);              timing = run_timing(be, cfg, args)
    print("[6/7] non-Clifford control", flush=True);     nc = run_nonclifford(cfg, args)
    print("[7/7] figures", flush=True)
    fig_gallery(be, cfg, args, out)
    fig_heightmaps(maps, cfg, out)
    fig_correlations(grid, base, cfg, out)
    fig_timing(timing, out)
    fig_nonclifford(nc, out)

    keys = ("mean_marginal_entropy", "deterministic_fraction", "quantization_deviation",
            "corr_length", "C1", "mi_max_r_gt0", "mi_total", "spectrum_slope",
            "mean_run_length", "structure_fraction")
    ref = {r["rule"]: r for r in grid + base if r["n"] == cfg["n_ref"] and r["steps"] == cfg["t_ref"]}
    summary = {k: {m: v[m] for m in keys} for k, v in ref.items()}
    strip = lambda rs: [{k: v for k, v in r.items() if k not in ("C", "MI", "grad_hist")} for r in rs]
    metrics = {
        "reference_point": {"n": cfg["n_ref"], "steps": cfg["t_ref"], "shots": cfg["shots"],
                            "h_density": cfg["h_density"], "basis": "z"},
        "summary_at_reference": summary,
        "timing": timing,
        "nonclifford_summary": [{k: r[k] for k in ("n", "rule", "t_layer", "clifford",
                                                   "quantization_deviation", "max_quantization_deviation",
                                                   "n_distinct_marginals", "mi_pair_quantization_deviation",
                                                   "max_mi_pair_quantization_deviation", "max_pair_mi",
                                                   "frac_pairs_mi_gt0", "mean_marginal_entropy")}
                                for r in nc["runs"]],
        "heightmap_summary": [r for r in rows2d if r["L"] == cfg["height_L"]],
    }
    write_results(out, cfg, metrics, be.name, args.seed, t0,
                  extra={"details": {"grid_1d": strip(grid), "baselines_1d": strip(base),
                                     "regimes": strip(reg), "heightmaps_2d": rows2d,
                                     "nonclifford": nc,
                                     "curves": {r["rule"]: {"C": r["C"], "MI": r["MI"]}
                                                for r in grid + base
                                                if r["n"] == cfg["n_ref"] and r["steps"] == cfg["t_ref"]}}})


if __name__ == "__main__":
    main()
