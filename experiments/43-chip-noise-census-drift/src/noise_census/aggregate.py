"""Aggregate every census record in results/hardware/ (real days and fake-twin pseudo-days) into tables, figures and
a drift summary. Callable alone: `uv run python scripts/aggregate.py [--records DIR] [--out DIR]`.

Series: one per real backend (ibm_fez, ibm_marrakesh, …), and one "rehearsal" series holding the fake-twin records
(fake_fez, fake_marrakesh, fake_kingston, fake_torino stand in for four days — this exercises the drift code but is
device-to-device variation, not drift). Days are ordered by the record's --tag (YYYY-MM-DD for real days).

Outputs (in --out): aggregate.json, census_days.csv (one row per record), census_per_qubit.csv, census_per_edge.csv,
rb_vs_calibration.png, mirror_vs_calibration.png, readout_vs_calibration.png, readout_correlation.png,
t1t2_vs_calibration.png, witness_days.png, drift.png."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import warnings
from pathlib import Path

import numpy as np

from .analysis import SCHEMA, analyse_record, bits_matrix, measured_physical
from .stats import median_boot, nan_to_none, spearman_boot

NAME = "exp43-noise-census"
EXP38_HW = Path(__file__).resolve().parents[3] / "38-ising-dynamics-trotter-utility" / "results" / "hardware"

# reference palette (dataviz skill): categorical slots 1-3, diverging blue <-> gray <-> red, ink and surface
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
RED, MID = "#e34948", "#f0efec"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


# ----------------------------------------------------------------------------- loading
def load_records(rec_dir: Path) -> list[dict]:
    out = []
    for p in sorted(list(rec_dir.glob(f"{NAME}_*.json")) + list(rec_dir.glob(f"{NAME}_*.json.gz"))):
        if "_dry_run" in p.name or "_pending_" in p.name:
            continue
        txt = gzip.open(p, "rt").read() if p.suffix == ".gz" else p.read_text()
        rec = json.loads(txt)
        if not rec.get("metrics") or not rec.get("items"):
            continue
        rec["_path"] = p.name
        out.append(rec)
    return out


def day_label(rec: dict) -> str:
    if rec.get("_day"):
        return rec["_day"]
    m = rec.get("metrics") or {}
    return str(m.get("tag") or (rec.get("args") or {}).get("tag") or rec.get("timestamp", "")[:10])


def series_of(rec: dict) -> str:
    return "rehearsal" if rec.get("fake") else rec["backend"]


def metrics_of(rec: dict, reanalyse: bool = False) -> dict:
    m = rec["metrics"]
    if reanalyse or m.get("schema") != SCHEMA:
        m = analyse_record(rec)
        rec["metrics"] = m
    return m


def _arr(v) -> np.ndarray:
    return np.array([np.nan if x is None else x for x in (v or [])], dtype=float)


# ----------------------------------------------------------------------------- per-day tables
HEAD_KEYS = ["rb_median_epc", "rb_median_error_per_pulse", "rb_epc_over_calibration_median", "rb_spearman_vs_calibration",
             "rb_dispersion_D", "mirror_median_edge_error_per_layer", "mirror_edge_over_calibration_median",
             "mirror_spearman_vs_calibration", "mirror_median_spectator_excess", "mirror_block_dispersion_median",
             "readout_median_e01", "readout_median_e10", "readout_neighbour_joint_flip_ratio",
             "readout_far_joint_flip_ratio", "readout_dispersion_D", "t1_median_us", "t1_over_calibration_median",
             "t2star_median_us", "t2star_over_calibration_t2_median", "witness_z_bulk", "witness_err_z_bulk", "witness_se"]


def per_qubit_rows(series, day, m) -> list[dict]:
    cal = m["calibration"]
    ro, rb, idle, mir = m.get("readout", {}), m.get("rb", {}), m.get("idle", {}), m.get("mirror", {})
    cols = {"e01": ro.get("e01"), "e10": ro.get("e10"), "assignment_error": ro.get("assignment_error"),
            "cal_p1_given_0": cal.get("p1_given_0"), "cal_p0_given_1": cal.get("p0_given_1"),
            "cal_readout_error": cal.get("readout_error"), "rb_epc": rb.get("epc"),
            "rb_epc_calibration": rb.get("epc_calibration"), "cal_sx_error": cal.get("sx_error"),
            "t1_us": idle.get("t1", {}).get("T1_us"), "cal_t1_us": cal.get("t1_us"),
            "t2star_us": idle.get("t2", {}).get("T2star_apparent_us"), "cal_t2_us": cal.get("t2_us"),
            "spectator_error_per_layer": mir.get("spectator_error_per_layer"),
            "spectator_excess_over_rb": mir.get("spectator_excess_over_rb")}
    rows = []
    for j, q in enumerate(m["qubits"]):
        r = {"series": series, "day": day, "backend": m["backend"], "qubit": q}
        for k, v in cols.items():
            r[k] = None if v is None or v[j] is None or (isinstance(v[j], float) and not math.isfinite(v[j])) else v[j]
        rows.append(r)
    return rows


def per_edge_rows(series, day, m) -> list[dict]:
    mir = m.get("mirror", {})
    if not mir:
        return []
    rows = []
    for j, e in enumerate(m["edges"]):
        rows.append({"series": series, "day": day, "backend": m["backend"], "u": e[0], "v": e[1],
                     "colour": (mir.get("edge_colour") or [None] * (j + 1))[j],
                     "error_per_layer": mir["edge_error_per_layer"][j],
                     "error_per_layer_calibration": mir["edge_error_per_layer_calibration"][j],
                     "cz_error_calibration": mir["edge_cz_error_calibration"][j]})
    return rows


def readout_phi(rec: dict) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Pearson (phi) correlation of the readout-error indicators of every qubit pair (centred per circuit), and the
    signed −log10 p of the independence test on joint flips (+: more joint flips than Σ n p_u p_v, −: fewer)."""
    from scipy import stats as st
    m = rec["metrics"]
    Q = m["qubits"]
    n = len(Q)
    pos = {q: j for j, q in enumerate(Q)}
    S = np.zeros((n, n)); N11 = np.zeros((n, n)); E11 = np.zeros((n, n)); tot = 0
    nq = next(i["meta"]["plan"]["num_qubits"] for i in rec["items"] if "plan" in i.get("meta", {}))
    for it in rec["items"]:
        if it["meta"].get("family") != "readout":
            continue
        B = bits_matrix(it["counts"], len(it["meta"]["measured"]))
        phys, _ = measured_physical(it, nq)
        idx = np.array([pos[p] for p in phys])
        T = np.frombuffer(it["exact"]["target"].encode(), dtype=np.uint8) - 48
        E = np.zeros((B.shape[0], n))
        E[:, idx] = (B != T[None, :])
        p = E.mean(0)
        N11 += E.T @ E
        E11 += len(E) * np.outer(p, p)
        E -= p
        S += E.T @ E
        tot += len(E)
    S /= max(tot, 1)
    d = np.sqrt(np.clip(np.diag(S), 1e-300, None))
    with np.errstate(all="ignore"):
        phi = S / np.outer(d, d)
        lp_ex = -np.log10(np.clip(st.poisson.sf(N11 - 1, np.maximum(E11, 1e-300)), 1e-300, 1))
        lp_de = -np.log10(np.clip(st.poisson.cdf(N11, np.maximum(E11, 1e-300)), 1e-300, 1))
    sig = np.where(N11 >= E11, lp_ex, -lp_de)
    dead = np.diag(S) <= 0
    for M in (phi, sig):
        M[dead, :] = np.nan
        M[:, dead] = np.nan
        np.fill_diagonal(M, np.nan)
    return phi, sig, Q


# ----------------------------------------------------------------------------- drift
DRIFT_QUBIT = [("assignment_error", "cal_readout_error"), ("rb_epc", "rb_epc_calibration"), ("t1_us", "cal_t1_us"),
               ("t2star_us", "cal_t2_us")]


def drift(series_rows: list[dict], edge_rows: list[dict], days: list[str], n_boot: int = 300) -> dict:
    out = {"days": days, "n_days": len(days)}
    if len(days) < 2:
        out["note"] = "fewer than 2 days: no drift statistics"
        return out
    qubits = sorted({r["qubit"] for r in series_rows})
    qi = {q: i for i, q in enumerate(qubits)}
    di = {d: i for i, d in enumerate(days)}

    def matrix(rows, key, unit_key=("qubit",), units=None, idx=None):
        M = np.full((len(units), len(days)), np.nan)
        for r in rows:
            v = r.get(key)
            if v is not None:
                M[idx[tuple(r[k] for k in unit_key) if len(unit_key) > 1 else r[unit_key[0]]], di[r["day"]]] = v
        return M
    res = {}
    for key, calkey in DRIFT_QUBIT:
        M = matrix(series_rows, key, units=qubits, idx=qi)
        Mc = matrix(series_rows, calkey, units=qubits, idx=qi)
        res[key] = _drift_stats(M, Mc, qubits, n_boot)
    edges = sorted({(r["u"], r["v"]) for r in edge_rows})
    if edges:
        ei = {e: i for i, e in enumerate(edges)}
        M = matrix(edge_rows, "error_per_layer", ("u", "v"), edges, ei)
        Mc = matrix(edge_rows, "error_per_layer_calibration", ("u", "v"), edges, ei)
        res["mirror_edge_error_per_layer"] = _drift_stats(M, Mc, [list(e) for e in edges], n_boot)
    out["per_metric"] = res
    return out


def _drift_stats(M: np.ndarray, Mc: np.ndarray, units: list, n_boot: int) -> dict:
    with np.errstate(all="ignore"), warnings.catch_warnings():
        # units with < 2 finite days (or an all-NaN day) give NaN here and are masked below
        warnings.filterwarnings("ignore", "Degrees of freedom <= 0", RuntimeWarning)
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        ok = np.sum(np.isfinite(M), 1) >= 2
        cv = np.nanstd(M, 1, ddof=1) / np.abs(np.nanmean(M, 1))
        cvc = np.nanstd(Mc, 1, ddof=1) / np.abs(np.nanmean(Mc, 1))
        med_day = np.nanmedian(M, 0)
        bad = M > 2 * med_day[None, :]
    cv[~ok] = np.nan
    finite = np.isfinite(M)
    changers = [units[i] for i in range(len(units)) if finite[i].sum() >= 2
                and bad[i][finite[i]].any() and (~bad[i][finite[i]]).any()]
    always_bad = [units[i] for i in range(len(units)) if finite[i].sum() >= 2 and bad[i][finite[i]].all()]
    cons = []
    track = []
    for d in range(M.shape[1] - 1):
        cons.append(spearman_boot(M[:, d], M[:, d + 1], n_boot=n_boot))
        track.append(spearman_boot(M[:, d + 1] - M[:, d], Mc[:, d + 1] - Mc[:, d], n_boot=n_boot))
    return {"per_day_median": med_day, "per_day_calibration_median": np.nanmedian(Mc, 0),
            "median_cv": median_boot(cv, n_boot), "median_cv_calibration": median_boot(cvc, n_boot),
            "class_changers_2x_median": changers, "n_class_changers": len(changers),
            "always_bad": always_bad, "rank_stability_consecutive_days": cons,
            "delta_tracks_calibration_delta": track}


# ----------------------------------------------------------------------------- twin vs device
def twin_for(backend: str) -> str:
    return "fake_" + backend.replace("ibm_", "")


def twin_comparison(records: list[dict], n_boot: int = 300) -> list[dict]:
    fakes = {r["backend"]: r for r in records if r.get("fake")}
    out = []
    for r in records:
        if r.get("fake"):
            continue
        tw = fakes.get(twin_for(r["backend"]))
        if tw is None:
            continue
        md, mt = r["metrics"], tw["metrics"]
        if md["qubits"] != mt["qubits"]:
            common = sorted(set(md["qubits"]) & set(mt["qubits"]))
        else:
            common = md["qubits"]
        pd_, pt = {q: j for j, q in enumerate(md["qubits"])}, {q: j for j, q in enumerate(mt["qubits"])}

        def pick(m, path, pos):
            v = m
            for k in path:
                v = (v or {}).get(k)
            a = _arr(v)
            return np.array([a[pos[q]] if len(a) else np.nan for q in common])
        comp = {"day": day_label(r), "backend": r["backend"], "twin": tw["backend"], "qubits": len(common)}
        for name, path in [("rb_epc", ("rb", "epc")), ("e01", ("readout", "e01")), ("e10", ("readout", "e10")),
                           ("t1_us", ("idle", "t1", "T1_us")), ("t2star_us", ("idle", "t2", "T2star_apparent_us")),
                           ("spectator_error", ("mirror", "spectator_error_per_layer"))]:
            a, b = pick(md, path, pd_), pick(mt, path, pt)
            with np.errstate(all="ignore"):
                ratio = a / b
            if not (np.isfinite(a).any() and np.isfinite(b).any()):
                continue
            comp[name] = {"device_median": float(np.nanmedian(a)), "twin_median": float(np.nanmedian(b)),
                          "median_ratio_device_over_twin": median_boot(ratio[np.isfinite(ratio) & (b > 0)], n_boot),
                          "spearman": spearman_boot(a, b, n_boot=n_boot)}
        ed = {tuple(e): j for j, e in enumerate(md["edges"])}
        et = {tuple(e): j for j, e in enumerate(mt["edges"])}
        ce = sorted(set(ed) & set(et))
        if ce and md.get("mirror") and mt.get("mirror"):
            a = np.array([_arr(md["mirror"]["edge_error_per_layer"])[ed[e]] for e in ce])
            b = np.array([_arr(mt["mirror"]["edge_error_per_layer"])[et[e]] for e in ce])
            with np.errstate(all="ignore"):
                ratio = a / b
            comp["mirror_edge_error"] = {"device_median": float(np.nanmedian(a)), "twin_median": float(np.nanmedian(b)),
                                         "median_ratio_device_over_twin": median_boot(ratio[np.isfinite(ratio) & (b > 0)], n_boot),
                                         "spearman": spearman_boot(a, b, n_boot=n_boot)}
        for k in ("readout_neighbour_joint_flip_ratio", "readout_dispersion_D", "rb_dispersion_D",
                  "mirror_block_dispersion_median", "witness_z_bulk", "witness_err_z_bulk"):
            comp[k] = {"device": md["headline"].get(k), "twin": mt["headline"].get(k)}
        out.append(comp)
    return out


# ----------------------------------------------------------------------------- figures
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                         "axes.titlesize": 9.5, "legend.frameon": False})
    return plt


def _panels(n):
    cols = min(n, 4)
    rows = math.ceil(n / cols)
    return rows, cols


def scatter_vs_cal(plt, days, getter, xlabel, ylabel, title, path, log=True):
    """One panel per day: measured (y) vs calibration (x), y = x line, Spearman ρ in the title."""
    n = len(days)
    if n == 0:
        return False
    rows, cols = _panels(n)
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 2.9 * rows), squeeze=False)
    for ax, (lab, m) in zip(axes.ravel(), days):
        x, y = getter(m)
        ok = np.isfinite(x) & np.isfinite(y) & ((x > 0) & (y > 0) if log else True)
        ax.scatter(x[ok], y[ok], s=9, color=C1, alpha=0.75, linewidths=0)
        if ok.any():
            lo, hi = np.nanmin(np.r_[x[ok], y[ok]]), np.nanmax(np.r_[x[ok], y[ok]])
            ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
        if log:
            from matplotlib.ticker import NullFormatter
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
        sp = spearman_boot(x[ok], y[ok], n_boot=200)
        ax.set_title(f"{lab}\nSpearman ρ = {sp['rho']:.2f} [{sp['ci'][0]:.2f}, {sp['ci'][1]:.2f}]" if sp else lab)
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(title if n > 1 else title.replace(" (", "\n("), fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def make_figures(out: Path, records: list[dict], days_by_series: dict, exp38_points: list[dict]) -> list[str]:
    plt = _style()
    made = []
    all_days = [(f"{series_of(r)}: {day_label(r)} ({r['backend']})", r["metrics"], r) for r in records]
    dm = [(a, b) for a, b, _ in all_days]

    def rb_get(m):
        rb = m.get("rb") or {}
        return _arr(m["calibration"]["sx_error"]) * (rb.get("pulses_per_clifford") or np.nan), _arr(rb.get("epc"))
    if scatter_vs_cal(plt, [d for d in dm if d[1].get("rb")], rb_get, "calibration n̄·e_sx", "RB error per Clifford",
                   "Simultaneous 1q RB vs calibration (per qubit)", out / "rb_vs_calibration.png"):
        made.append("rb_vs_calibration.png")

    def mir_get(m):
        return _arr(m["mirror"]["edge_error_per_layer_calibration"]), _arr(m["mirror"]["edge_error_per_layer"])
    if scatter_vs_cal(plt, [d for d in dm if d[1].get("mirror")], mir_get, "calibration layer infidelity",
                   "mirror layer infidelity", "CZ-layer mirror circuits vs calibration (per edge)",
                   out / "mirror_vs_calibration.png"):
        made.append("mirror_vs_calibration.png")

    def ro_get(m):
        cal = m["calibration"]
        return (np.r_[_arr(cal["p1_given_0"]), _arr(cal["p0_given_1"])],
                np.r_[_arr(m["readout"]["e01"]), _arr(m["readout"]["e10"])])
    if scatter_vs_cal(plt, [d for d in dm if d[1].get("readout")], ro_get, "calibration P(1|0), P(0|1)", "measured e01, e10",
                   "Readout census vs calibration (per qubit, both directions)", out / "readout_vs_calibration.png"):
        made.append("readout_vs_calibration.png")

    def t_get(m):
        cal = m["calibration"]
        idle = m.get("idle") or {}
        t1 = _arr(idle.get("t1", {}).get("T1_us")) if idle.get("t1") else np.full(len(cal["t1_us"]), np.nan)
        t2 = _arr(idle.get("t2", {}).get("T2star_apparent_us")) if idle.get("t2") else np.full(len(cal["t2_us"]), np.nan)
        return np.r_[_arr(cal["t1_us"]), _arr(cal["t2_us"])], np.r_[t1, t2]
    if scatter_vs_cal(plt, [d for d in dm if d[1].get("idle")], t_get, "calibration T1, T2 (µs)", "fitted T1, apparent T2* (µs)",
                   "Idle decay vs calibration (T1 and Ramsey T2*; T2* vs echo T2)", out / "t1t2_vs_calibration.png"):
        made.append("t1t2_vs_calibration.png")

    # readout correlation heat maps: top row φ, bottom row signed significance of the joint-flip excess
    n = len(all_days)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", [C1, MID, RED])
    cmap = cmap.with_extremes(bad=SURF)
    fig, axes = plt.subplots(2, n, figsize=(3.0 * n + 1.2, 6.0), squeeze=False, layout="constrained")
    n_pairs = None
    for k, (lab, m, r) in enumerate(all_days):
        phi, sig, Q = readout_phi(r)
        n_pairs = len(Q) * (len(Q) - 1) // 2
        im0 = axes[0, k].imshow(phi, cmap=cmap, vmin=-0.1, vmax=0.1, interpolation="nearest")
        im1 = axes[1, k].imshow(sig, cmap=cmap, vmin=-8, vmax=8, interpolation="nearest")
        axes[0, k].set_title(lab, fontsize=8)
        for ax in axes[:, k]:
            ax.grid(False)
            ax.set_xlabel("qubit")
        axes[0, k].set_ylabel("qubit")
        axes[1, k].set_ylabel("qubit")
    fig.colorbar(im0, ax=axes[0, :].tolist(), shrink=0.9, label="φ (clipped ±0.1)")
    bonf = -math.log10(0.01 / n_pairs) if n_pairs else None
    fig.colorbar(im1, ax=axes[1, :].tolist(), shrink=0.9,
                 label=f"±log10 p, joint flips vs independence\n(Bonferroni 1 %: {bonf:.1f})" if bonf else "±log10 p")
    fig.suptitle("Readout-flip correlation φ (top) and\nsignificance vs the independence null (bottom)", fontsize=9)
    fig.savefig(out / "readout_correlation.png", dpi=130)
    plt.close(fig)
    made.append("readout_correlation.png")

    # witness over days
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    labs, ys, es = [], [], []
    for lab, m, r in all_days:
        w = m.get("witness") or {}
        if w.get("z_bulk") is None:
            continue
        labs.append(f"{r['backend']}\n{day_label(r)}")
        ys.append(w["z_bulk"])
        es.append(1.96 * (w.get("se_z_bulk_trajectory_cluster") or w["se_z_bulk"]))
    xs = np.arange(len(ys))
    ax.errorbar(xs, ys, yerr=es, fmt="o", color=C1, ms=6, capsize=3, lw=1.5, label="census witness (raw, 95 % CI)")
    for k, p in enumerate(exp38_points):
        ax.errorbar(len(ys) + k, p["z_bulk"], yerr=1.96 * p["se"], fmt="s", color=C2, ms=6, capsize=3, lw=1.5,
                    label="experiment 38 hardware runs" if k == 0 else None)
        labs.append(p["label"])
    ex = next((m.get("witness", {}).get("exact", {}).get("z_bulk") for _, m, _ in all_days
               if m.get("witness", {}).get("exact")), None)
    if ex is not None:
        ax.axhline(ex, color=INK2, ls="--", lw=1, label=f"exact (experiment 38) {ex:.3f}")
    ax.set_xticks(np.arange(len(labs)))
    ax.set_xticklabels(labs, fontsize=7)
    ax.set_ylabel("⟨Z_b⟩ after 20 kicked-Ising steps")
    ax.set_title("Witness circuit (21-qubit kicked Ising, θ_h = 0.8) day by day")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "witness_days.png", dpi=130)
    plt.close(fig)
    made.append("witness_days.png")

    # drift: per-day medians, one panel per metric, one line per series
    panels = [("rb_median_epc", "RB error per Clifford"), ("mirror_median_edge_error_per_layer", "mirror layer infidelity"),
              ("readout_median_e10", "readout P(0|1)"), ("t1_median_us", "T1 (µs)"),
              ("t2star_median_us", "apparent T2* (µs)"), ("witness_err_z_bulk", "witness ⟨Z_b⟩ − exact")]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2), squeeze=False)
    colours = [C1, C2, C3]
    for ax, (key, title) in zip(axes.ravel(), panels):
        for k, (s, recs) in enumerate(sorted(days_by_series.items())[:3]):
            xs_ = [day_label(r) for r in recs]
            ys_ = [r["metrics"]["headline"].get(key) for r in recs]
            ys_ = [np.nan if v is None else v for v in ys_]
            ax.plot(np.arange(len(xs_)), ys_, "-o", color=colours[k], lw=2, ms=5, label=s)
            ax.set_xticks(np.arange(len(xs_)))
            ax.set_xticklabels([x if len(x) <= 12 else x[-10:] for x in xs_], fontsize=6.5, rotation=30)
        if key in ("t1_median_us", "t2star_median_us"):
            ax.set_yscale("log")
        ax.set_title(title)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Chip medians per day (rehearsal series = four different fake devices, not drift)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "drift.png", dpi=130)
    plt.close(fig)
    made.append("drift.png")
    return made


def exp38_hardware_points() -> list[dict]:
    pts = []
    for p in sorted(EXP38_HW.glob("ibm_ibm_*.json")) if EXP38_HW.exists() else []:
        try:
            d = json.loads(p.read_text())
            # a later read-only re-collection rewrites `timestamp`; the pending record keeps the submission time (UTC)
            pend = EXP38_HW / f"ibm_pending_{d.get('job_id')}.json"
            sub = json.loads(pend.read_text()).get("timestamp") if pend.exists() else d["timestamp"]
            for r in d.get("rows", []):
                if abs(r["theta"] - 0.8) < 1e-9 and r["steps"] == 20 and r["scale"] == 1:
                    dd = " DD" if d.get("dynamical_decoupling") else ""
                    pts.append({"label": f"exp38\n{d['backend']}{dd}\n{sub[:10]}",
                                "z_bulk": r["device"]["z_bulk"], "se": r["device"]["se_z_bulk"],
                                "backend": d["backend"], "dd": bool(dd), "timestamp": d["timestamp"], "submitted": sub,
                                "job_id": d.get("job_id")})
        except (OSError, KeyError, ValueError):
            continue
    return pts


# ----------------------------------------------------------------------------- main
def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(rows[0])
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in keys})


def aggregate(rec_dir: Path, out: Path, figures: bool = True, reanalyse: bool = False, n_boot: int = 300) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    records = load_records(rec_dir)
    for r in records:
        metrics_of(r, reanalyse)
    records.sort(key=lambda r: (series_of(r), day_label(r), r["backend"], r.get("timestamp", "")))
    by_series: dict[str, list[dict]] = {}
    for r in records:
        by_series.setdefault(series_of(r), []).append(r)
    for recs in by_series.values():                      # unique day labels within a series (same tag twice)
        seen: dict[str, int] = {}
        for r in recs:
            d = day_label(r)
            seen[d] = seen.get(d, 0) + 1
            r["_day"] = d if seen[d] == 1 else f"{d}#{seen[d]}" 
    day_rows, q_rows, e_rows = [], [], []
    for r in records:
        m = r["metrics"]
        s, d = series_of(r), day_label(r)
        day_rows.append({"series": s, "day": d, "backend": r["backend"], "fake": r.get("fake"), "job_id": r.get("job_id"),
                         "shots": r.get("shots"), "timestamp": r.get("timestamp"),
                         "calibration_last_update": m["calibration"].get("last_update"), "file": r["_path"],
                         **{k: m["headline"].get(k) for k in HEAD_KEYS}})
        q_rows += per_qubit_rows(s, d, m)
        e_rows += per_edge_rows(s, d, m)
    drift_by_series = {}
    for s, recs in by_series.items():
        days = [day_label(r) for r in recs]
        drift_by_series[s] = drift([row for row in q_rows if row["series"] == s],
                                   [row for row in e_rows if row["series"] == s], days, n_boot)
    twin = twin_comparison(records, n_boot)
    exp38_pts = exp38_hardware_points()
    write_csv(out / "census_days.csv", day_rows)
    write_csv(out / "census_per_qubit.csv", q_rows)
    write_csv(out / "census_per_edge.csv", e_rows)
    figs = make_figures(out, records, by_series, exp38_pts) if figures and records else []
    summary = nan_to_none({"records": [r["_path"] for r in records], "n_records": len(records),
                           "series": {s: [day_label(r) for r in recs] for s, recs in by_series.items()},
                           "days": day_rows, "drift": drift_by_series, "twin_vs_device": twin,
                           "exp38_witness_runs": exp38_pts, "figures": figs})
    (out / "aggregate.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary


def main(argv=None) -> dict:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="Aggregate experiment 43 census records (real and fake) into tables, "
                                             "figures and a drift summary")
    ap.add_argument("--records", default=str(root / "results" / "hardware"))
    ap.add_argument("--out", default=str(root / "results"))
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--reanalyse", action="store_true", help="recompute every record's metrics from its counts")
    args = ap.parse_args(argv)
    s = aggregate(Path(args.records), Path(args.out), figures=not args.no_figures, reanalyse=args.reanalyse)
    print(f"[aggregate] {s['n_records']} records in {len(s['series'])} series {s['series']}; "
          f"wrote {args.out}/aggregate.json, census_*.csv, {len(s['figures'])} figures")
    return s
