"""Device side: calibration numbers from a qiskit Target, outlier removal and the line (path) the codes sit on.

Path. The repetition codes of every distance are nested, centred sub-paths of one line of L = 2 d_max − 1 physical
qubits (data on even positions), so a physical qubit has the same role in every code and the per-qubit maps are
comparable across d. The line is chosen at build time from `backend.coupling_map` and `backend.target`:
  1. drop outlier qubits (readout error > max(3 × median, 3 %), T1 < ⅓ median, missing calibration) and outlier
     couplers (two-qubit error > max(3 × median, 2 %), or ≥ 0.5 = reported broken);
  2. longest simple path of what is left by branch-and-bound DFS (experiment 16's search, deterministic budget);
  3. the window of L consecutive qubits of that path (both orientations) with the lowest weighted error score:
     Σ_i w_i (e_ro(q_i) + t_round / T1(q_i)) + Σ_i w_{i,i+1} e_2q(q_i, q_i+1), where w counts how many circuits of
     the plan use that position (the centre is used by every distance, the ends only by d_max).
"""
from __future__ import annotations

import math

import networkx as nx
import numpy as np

from .stimgen import Calibration


def two_qubit_gate(target) -> str:
    for g in ("cz", "ecr", "cx"):
        if g in target.operation_names:
            return g
    raise ValueError("no two-qubit gate in the target")


def readout_asymmetry(backend, n: int) -> tuple[dict | None, dict | None]:
    """prob_meas1_prep0 / prob_meas0_prep1 per qubit from backend.properties() (IBM and fake backends report them; the
    Target only carries their average). None when unavailable."""
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            props = backend.properties()
        r10, r01 = {}, {}
        for q in range(n):
            qp = props.qubit_property(q)
            r10[q] = float(qp["prob_meas1_prep0"][0])
            r01[q] = float(qp["prob_meas0_prep1"][0])
        return r10, r01
    except Exception:
        return None, None


def calibration_from_target(target, num_qubits: int | None = None, backend=None) -> Calibration:
    n = num_qubits or target.num_qubits
    g2 = two_qubit_gate(target)

    def prop(gate, q, attr):
        if gate not in target.operation_names:
            return None
        p = target[gate].get((q,))
        return None if p is None else getattr(p, attr)

    ro = {q: prop("measure", q, "error") for q in range(n)}
    sx = {q: prop("sx", q, "error") for q in range(n)}
    tm = {q: prop("measure", q, "duration") for q in range(n)}
    tr = {q: prop("reset", q, "duration") for q in range(n)}
    qp = target.qubit_properties or [None] * n
    t1 = {q: getattr(qp[q], "t1", None) if q < len(qp) else None for q in range(n)}
    t2 = {q: getattr(qp[q], "t2", None) if q < len(qp) else None for q in range(n)}
    med = lambda d: float(np.median([v for v in d.values() if v is not None and v > 0])) if any(  # noqa: E731
        v for v in d.values()) else None
    missing = {k: [q for q in range(n) if v[q] is None] for k, v in
               {"readout": ro, "sx": sx, "t1": t1, "t2": t2, "t_meas": tm}.items()}
    fill = {"readout": med(ro), "sx": med(sx), "t1": med(t1), "t2": med(t2), "t_meas": med(tm)}
    for k, d in (("readout", ro), ("sx", sx), ("t1", t1), ("t2", t2), ("t_meas", tm)):
        for q in range(n):
            if d[q] is None or (k in ("t1", "t2", "t_meas") and d[q] <= 0):
                d[q] = fill[k]
    for q in range(n):
        if tr[q] is None:
            tr[q] = tm[q]
    cz, durs = {}, []
    for qargs, p in target[g2].items():
        if p is None or qargs is None or len(qargs) != 2:
            continue
        e = p.error if p.error is not None else float("nan")
        a, b = int(qargs[0]), int(qargs[1])
        cz[(a, b)] = e if not math.isnan(e) else 1.0
        if p.duration:
            durs.append(p.duration)
    sxd = [p.duration for p in target["sx"].values() if p is not None and p.duration] if "sx" in target.operation_names else []
    r10, r01 = readout_asymmetry(backend, n) if backend is not None else (None, None)
    return Calibration(readout=ro, sx=sx, t1=t1, t2=t2, t_meas=tm, t_reset=tr, cz=cz,
                       t_cz=float(np.median(durs)) if durs else 1e-7, t_sx=float(np.median(sxd)) if sxd else 3e-8,
                       ro10=r10, ro01=r01,
                       source=f"target ({g2})" + (" + properties() readout asymmetry" if r10 else ""),
                       meta={"missing": {k: v for k, v in missing.items() if v}, "two_qubit_gate": g2,
                             "readout_asymmetry": r10 is not None})


def coupling_graph(backend) -> nx.Graph:
    G = nx.Graph()
    G.add_edges_from((int(a), int(b)) for a, b in backend.coupling_map.get_edges() if a != b)
    return G


def outliers(cal: Calibration, G: nx.Graph, ro_factor=3.0, ro_abs=0.03, t1_frac=1 / 3, e2_factor=3.0, e2_abs=0.02) -> dict:
    nodes = list(G.nodes)
    ro_med = float(np.median([cal.readout[q] for q in nodes]))
    t1_med = float(np.median([cal.t1[q] for q in nodes]))
    e2 = {tuple(sorted(e)): cal.edge_error(*e) if (e in cal.cz or e[::-1] in cal.cz) else 1.0 for e in G.edges}
    e2_med = float(np.median(list(e2.values())))
    bad_q = {q: f"readout {cal.readout[q]:.3f}" for q in nodes if cal.readout[q] > max(ro_factor * ro_med, ro_abs)}
    bad_q.update({q: f"T1 {cal.t1[q] * 1e6:.0f} us" for q in nodes if cal.t1[q] < t1_frac * t1_med and q not in bad_q})
    bad_e = {e: f"2q error {v:.3f}" for e, v in e2.items() if v >= 0.5 or v > max(e2_factor * e2_med, e2_abs)}
    return {"qubits": bad_q, "edges": bad_e, "medians": {"readout": ro_med, "t1_s": t1_med, "e2": e2_med}}


def longest_path(G: nx.Graph, max_expansions: int = 50_000) -> tuple[list[int], int, bool]:
    """Longest simple path by branch-and-bound DFS (copied from experiment 16's hardware script: bound = path length +
    size of the unvisited component reachable from the end; neighbours with fewest free onward edges first).
    Deterministic (expansion budget, not wall time). Returns (path, expansions, exhausted)."""
    best: list[int] = []
    n_exp = 0

    def reach(v, seen):
        st, vis = [v], {v}
        while st:
            for w in G.neighbors(st.pop()):
                if w not in seen and w not in vis:
                    vis.add(w)
                    st.append(w)
        return len(vis) - 1

    def dfs(path, seen):
        nonlocal best, n_exp
        n_exp += 1
        if len(path) > len(best):
            best = list(path)
        if n_exp >= max_expansions or len(path) + reach(path[-1], seen) <= len(best):
            return
        nb = sorted((w for w in G.neighbors(path[-1]) if w not in seen),
                    key=lambda w: (sum(1 for x in G.neighbors(w) if x not in seen), w))
        for w in nb:
            path.append(w)
            seen.add(w)
            dfs(path, seen)
            path.pop()
            seen.discard(w)

    for s in sorted(G.nodes, key=lambda v: (G.degree(v), v)):
        if n_exp >= max_expansions:
            break
        if 1 + reach(s, {s}) > len(best):
            dfs([s], {s})
    return best, n_exp, n_exp < max_expansions


def position_weights(L: int, ds_used: list[int]) -> np.ndarray:
    """How many circuits use path position i (code d sits on positions dmax − d … dmax + d − 2)."""
    dmax = (L + 1) // 2
    w = np.zeros(L)
    for d in ds_used:
        off = dmax - d
        w[off:off + 2 * d - 1] += 1
    return w


def window_score(path: list[int], cal: Calibration, w: np.ndarray, t_round: float) -> float:
    s = 0.0
    for i, q in enumerate(path):
        s += w[i] * (cal.readout[q] + (t_round / cal.t1[q] if i % 2 == 0 else 0.0))
    for i in range(len(path) - 1):
        s += min(w[i], w[i + 1]) * cal.edge_error(path[i], path[i + 1])
    return float(s)


OUTLIER_LEVELS = [   # strict → lenient; the first level that still leaves a path of L qubits is used
    dict(ro_factor=3.0, ro_abs=0.03, t1_frac=1 / 3, e2_factor=3.0, e2_abs=0.02),
    dict(ro_factor=3.0, ro_abs=0.05, t1_frac=1 / 3, e2_factor=3.0, e2_abs=0.03),
    dict(ro_factor=5.0, ro_abs=0.08, t1_frac=1 / 4, e2_factor=5.0, e2_abs=0.05),
    dict(ro_factor=1e9, ro_abs=1.0, t1_frac=0.0, e2_factor=1e9, e2_abs=0.49),      # reported-broken couplers only
]


def choose_line(backend, cal: Calibration, L: int, ds_used: list[int], t_round: float, max_expansions: int = 50_000,
                drop_outliers: bool = True) -> dict:
    """Outlier-free line of L qubits (module doc). Outlier thresholds are relaxed level by level (OUTLIER_LEVELS) only
    as far as needed for a path of L qubits to survive: heavy-hex falls apart quickly when qubits are removed (on
    fake:fez the strict level leaves a 55-qubit component whose longest path is 32 qubits)."""
    G = coupling_graph(backend)
    G = G.subgraph([q for q in G.nodes if q < len(cal.readout)]).copy()
    levels = OUTLIER_LEVELS if drop_outliers else OUTLIER_LEVELS[-1:]
    tried = []
    for lev, kw in enumerate(levels):
        out = outliers(cal, G, **kw)
        H = G.copy()
        H.remove_nodes_from(out["qubits"])
        H.remove_edges_from(out["edges"])
        comps = sorted(nx.connected_components(H), key=len, reverse=True)
        H = H.subgraph(comps[0]).copy()
        path, n_exp, exhausted = longest_path(H, max_expansions)
        tried.append({"level": lev, "thresholds": kw, "dropped_qubits": len(out["qubits"]), "dropped_edges": len(out["edges"]),
                      "largest_component": len(comps[0]), "longest_path": len(path), "exhausted": exhausted})
        if len(path) >= L:
            break
    else:
        raise SystemExit(f"no path of {L} qubits even with only broken couplers removed (longest {len(path)}); lower d_max")
    w = position_weights(L, ds_used)
    best = None
    for p in (path, path[::-1]):
        for s in range(len(p) - L + 1):
            win = p[s:s + L]
            sc = window_score(win, cal, w, t_round)
            if best is None or sc < best[0]:
                best = (sc, win)
    line = best[1]
    assert all(G.has_edge(line[i], line[i + 1]) for i in range(L - 1)) and len(set(line)) == L
    return {"line": [int(q) for q in line], "score": best[0], "outlier_level": lev, "levels_tried": tried,
            "longest_clean_path": len(path), "path_expansions": n_exp, "path_exhausted": exhausted,
            "dropped_qubits": {int(k): v for k, v in out["qubits"].items()},
            "dropped_edges": {f"{a}-{b}": v for (a, b), v in out["edges"].items()}, "medians": out["medians"]}


def delay_dt(target, seconds: float) -> int:
    """Seconds → target dt units, rounded to the target's granularity (IBM rejects off-grid delays)."""
    g = max(int(getattr(target, "granularity", 1) or 1), 1)
    n = int(round(seconds / target.dt / g)) * g
    return max(n, int(getattr(target, "min_length", 0) or 0)) if n else 0


def line_summary(cal: Calibration, line: list[int]) -> dict:
    data, anc = line[0::2], line[1::2]
    e2 = [cal.edge_error(line[i], line[i + 1]) for i in range(len(line) - 1)]
    asym = {}
    if cal.ro10:
        asym = {"readout_p10_median": float(np.median([cal.ro10[q] for q in line])),
                "readout_p01_median": float(np.median([cal.ro01[q] for q in line]))}
    return {**asym, "readout_median": float(np.median([cal.readout[q] for q in line])),
            "readout_max": float(max(cal.readout[q] for q in line)),
            "t1_median_us": float(np.median([cal.t1[q] for q in line]) * 1e6),
            "t1_min_us": float(min(cal.t1[q] for q in line) * 1e6),
            "t2_median_us": float(np.median([cal.t2[q] for q in line]) * 1e6),
            "e2q_median": float(np.median(e2)), "e2q_max": float(max(e2)),
            "t_meas_us": float(np.median([cal.t_meas[q] for q in line]) * 1e6),
            "t_reset_us": float(np.median([cal.t_reset[q] for q in line]) * 1e6),
            "data_qubits": data, "ancilla_qubits": anc}
