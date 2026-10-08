"""Device side: calibration numbers from a qiskit backend, outlier removal, the star the holographic circuits sit on
and the SWAP-free path of the unitary baseline. Everything is read from `backend.coupling_map` / `backend.target`
at build time (no hard-coded qubit numbers).

Star. The reused (physical) qubit p is a degree ≥ 2 vertex of the coupling graph, the bond qubits are its neighbours:
χ = 2 uses (b0, p), χ = 4 uses b0 – p – b1. Outliers are dropped first (readout error > max(3 × median, 3 %), T1 < ⅓
median, two-qubit error > max(3 × median, 2 %) or ≥ 0.5 = broken coupler), then the star with the lowest expected
error per reuse is taken:  score = e_ro(p) [read every site] + Σ_bond t_idle (1/T1 + 1/T2) [idle per reuse] +
n_2q · e_2q(edges) [gates per step], weighted by how many circuit families use each bond.

Path. Longest simple path of the outlier-free graph by branch-and-bound DFS (experiment 41's search), relaxing the
outlier thresholds level by level only as far as needed for L + 1 qubits; the lowest-error window is used.
"""
from __future__ import annotations

import math
import warnings

import networkx as nx
import numpy as np


def two_qubit_gate(target) -> str:
    for g in ("cz", "ecr", "cx"):
        if g in target.operation_names:
            return g
    raise ValueError("no two-qubit gate in the target")


def _readout_asymmetry(backend, n):
    try:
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


def _noise_model_readout(backend):
    """Readout confusion actually used by a fake backend's local Aer noise model ({q: (P(1|0), P(0|1))}), if built."""
    try:
        nm = backend.options.noise_model
        out = {}
        for qs, err in nm._local_readout_errors.items():
            P = np.asarray(err.probabilities)
            out[int(qs[0])] = (float(P[0, 1]), float(P[1, 0]))
        return out or None
    except Exception:
        return None


def calibration(backend) -> dict:
    """Per-qubit / per-edge numbers: readout (sym + asymmetric), sx error, T1, T2, measure/reset durations, 2q errors."""
    t = backend.target
    n = backend.num_qubits
    g2 = two_qubit_gate(t)

    def prop(gate, q, attr):
        if gate not in t.operation_names:
            return None
        p = t[gate].get((q,))
        return None if p is None else getattr(p, attr)

    qp = t.qubit_properties or [None] * n
    cal = {"n": n, "two_qubit_gate": g2, "dt": float(t.dt) if t.dt else None,
           "readout": {}, "sx": {}, "t1": {}, "t2": {}, "t_meas": {}, "t_reset": {}, "e2": {}, "t_2q": {}}
    for q in range(n):
        cal["readout"][q] = prop("measure", q, "error")
        cal["sx"][q] = prop("sx", q, "error")
        cal["t_meas"][q] = prop("measure", q, "duration")
        cal["t_reset"][q] = prop("reset", q, "duration")
        cal["t1"][q] = getattr(qp[q], "t1", None) if q < len(qp) and qp[q] is not None else None
        cal["t2"][q] = getattr(qp[q], "t2", None) if q < len(qp) and qp[q] is not None else None
    for key in ("readout", "sx", "t1", "t2", "t_meas"):
        vals = [v for v in cal[key].values() if v is not None and v > 0]
        med = float(np.median(vals)) if vals else None
        for q in range(n):
            if cal[key][q] is None or (key != "readout" and key != "sx" and cal[key][q] <= 0):
                cal[key][q] = med
    for q in range(n):
        if cal["t_reset"][q] is None:
            cal["t_reset"][q] = cal["t_meas"][q]
    for qargs, p in t[g2].items():
        if p is None or qargs is None or len(qargs) != 2:
            continue
        e = p.error if p.error is not None and not math.isnan(p.error) else 1.0
        key = tuple(sorted((int(qargs[0]), int(qargs[1]))))
        cal["e2"][key] = min(cal["e2"].get(key, 1.0), e)
        if p.duration:
            cal["t_2q"][key] = p.duration
    r10, r01 = _readout_asymmetry(backend, n)
    cal["ro01"], cal["ro10"] = r10, r01               # P(1|0), P(0|1) from backend.properties()
    cal["ro_noise_model"] = _noise_model_readout(backend)
    cal["t_sx"] = float(np.median([p.duration for p in t["sx"].values() if p is not None and p.duration])) \
        if "sx" in t.operation_names else 3.2e-8
    cal["t_2q_median"] = float(np.median(list(cal["t_2q"].values()))) if cal["t_2q"] else 8e-8
    return cal


def readout_pair(cal: dict, q: int, source: str = "auto") -> tuple[float, float]:
    """(P(1|0), P(0|1)) of qubit q. source: 'noise_model' (what a fake rehearsal uses), 'properties' (asymmetric,
    real devices), 'target' (symmetric), 'auto' = noise_model → properties → target."""
    if source in ("auto", "noise_model") and cal.get("ro_noise_model") and q in cal["ro_noise_model"]:
        return cal["ro_noise_model"][q]
    if source in ("auto", "properties") and cal.get("ro01") and q in cal["ro01"]:
        return cal["ro01"][q], cal["ro10"][q]
    e = cal["readout"][q] or 0.0
    return e, e


def edge_error(cal: dict, a: int, b: int) -> float:
    return cal["e2"].get(tuple(sorted((a, b))), 1.0)


def coupling_graph(backend) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(range(backend.num_qubits))
    G.add_edges_from((int(a), int(b)) for a, b in backend.coupling_map.get_edges() if a != b)
    return G


OUTLIER_LEVELS = [
    dict(ro_factor=3.0, ro_abs=0.03, t1_frac=1 / 3, e2_factor=3.0, e2_abs=0.02),
    dict(ro_factor=3.0, ro_abs=0.05, t1_frac=1 / 3, e2_factor=3.0, e2_abs=0.03),
    dict(ro_factor=5.0, ro_abs=0.08, t1_frac=1 / 4, e2_factor=5.0, e2_abs=0.05),
    dict(ro_factor=1e9, ro_abs=1.0, t1_frac=0.0, e2_factor=1e9, e2_abs=0.49),      # broken couplers only
]


def outliers(cal: dict, G: nx.Graph, ro_factor=3.0, ro_abs=0.03, t1_frac=1 / 3, e2_factor=3.0, e2_abs=0.02) -> dict:
    nodes = list(G.nodes)
    ro_med = float(np.median([cal["readout"][q] for q in nodes]))
    t1_med = float(np.median([cal["t1"][q] for q in nodes]))
    e2 = {tuple(sorted(e)): edge_error(cal, *e) for e in G.edges}
    e2_med = float(np.median(list(e2.values())))
    bad_q = {q: f"readout {cal['readout'][q]:.3f}" for q in nodes if cal["readout"][q] > max(ro_factor * ro_med, ro_abs)}
    bad_q.update({q: f"T1 {cal['t1'][q] * 1e6:.0f} us" for q in nodes if cal["t1"][q] < t1_frac * t1_med and q not in bad_q})
    bad_e = {e: f"2q error {v:.3f}" for e, v in e2.items() if v >= 0.5 or v > max(e2_factor * e2_med, e2_abs)}
    return {"qubits": bad_q, "edges": bad_e, "medians": {"readout": ro_med, "t1_s": t1_med, "e2": e2_med}}


def clean_graph(cal: dict, G: nx.Graph, level: int = 0) -> tuple[nx.Graph, dict]:
    out = outliers(cal, G, **OUTLIER_LEVELS[level])
    H = G.copy()
    H.remove_nodes_from(out["qubits"])
    H.remove_edges_from(out["edges"])
    return H, out


def t_idle(cal: dict, p: int) -> float:
    """Bond idle per reuse = measure + reset duration of the reused qubit."""
    return float(cal["t_meas"][p] + cal["t_reset"][p])


def star_score(cal: dict, p: int, bonds: list[int], n2q: list[int], weights: list[float]) -> float:
    ti = t_idle(cal, p)
    s = sum(weights) * cal["readout"][p]
    for b, n2, w in zip(bonds, n2q, weights):
        s += w * (ti / cal["t1"][b] + ti / min(cal["t2"][b], 2 * cal["t1"][b]) + n2 * edge_error(cal, b, p))
    return float(s)


def choose_star(backend, cal: dict, n_bonds: int = 2, n2q=(1, 2), weights=(3.0, 1.0)) -> dict:
    """Best star (p; b0, b1, …) after outlier removal. n2q[j] = two-qubit gates per step on edge (b_j, p) for the most
    demanding family; weights[j] = number of circuit families that use bond j (b0 is used by every family)."""
    G = coupling_graph(backend)
    tried = []
    for lev in range(len(OUTLIER_LEVELS)):
        H, out = clean_graph(cal, G, lev)
        best = None
        for p in H.nodes:
            nb = sorted(H.neighbors(p))
            if len(nb) < n_bonds:
                continue
            import itertools
            for bonds in itertools.permutations(nb, n_bonds):
                sc = star_score(cal, p, list(bonds), list(n2q[:n_bonds]), list(weights[:n_bonds]))
                if best is None or sc < best[0]:
                    best = (sc, p, list(bonds))
        tried.append({"level": lev, "dropped_qubits": len(out["qubits"]), "dropped_edges": len(out["edges"]),
                      "found": best is not None})
        if best is not None:
            sc, p, bonds = best
            return {"p": int(p), "bonds": [int(b) for b in bonds], "score": sc, "outlier_level": lev,
                    "levels_tried": tried, "medians": out["medians"],
                    "dropped_qubits": {int(k): v for k, v in out["qubits"].items()},
                    "dropped_edges": {f"{a}-{b}": v for (a, b), v in out["edges"].items()}}
    raise SystemExit("no star found on this backend")


def star_summary(cal: dict, star: dict) -> dict:
    p, bonds = star["p"], star["bonds"]
    ti = t_idle(cal, p)
    e01, e10 = readout_pair(cal, p)
    return {"p": p, "bonds": bonds, "t_idle_us": ti * 1e6, "t_meas_us": cal["t_meas"][p] * 1e6,
            "t_reset_us": cal["t_reset"][p] * 1e6, "readout_p": cal["readout"][p], "readout_p_e01": e01,
            "readout_p_e10": e10, "t1_us": {int(q): cal["t1"][q] * 1e6 for q in [p] + bonds},
            "t2_us": {int(q): cal["t2"][q] * 1e6 for q in [p] + bonds},
            "e2q": {f"{b}-{p}": edge_error(cal, b, p) for b in bonds},
            "sx": {int(q): cal["sx"][q] for q in [p] + bonds},
            "per_reuse_t1_damping": {int(b): 1 - math.exp(-ti / cal["t1"][b]) for b in bonds},
            "per_reuse_t2_coherence_loss": {int(b): 1 - math.exp(-ti / min(cal["t2"][b], 2 * cal["t1"][b])) for b in bonds}}


# ----------------------------------------------------------------------------- path (unitary baseline)
def longest_path(G: nx.Graph, max_expansions: int = 50_000) -> tuple[list[int], int, bool]:
    """Longest simple path by branch-and-bound DFS (experiments 16/41): bound = path length + size of the unvisited
    component reachable from the end; neighbours with the fewest free onward edges first. Deterministic budget."""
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


def path_score(cal: dict, path: list[int]) -> float:
    s = sum(cal["readout"][q] for q in path)
    s += sum(2 * edge_error(cal, path[i], path[i + 1]) for i in range(len(path) - 1))
    return float(s)


def choose_path(backend, cal: dict, n_qubits: int, max_expansions: int = 50_000, avoid: set | None = None) -> dict:
    G = coupling_graph(backend)
    tried = []
    for lev in range(len(OUTLIER_LEVELS)):
        H, out = clean_graph(cal, G, lev)
        if avoid:
            H.remove_nodes_from(avoid)
        comps = sorted(nx.connected_components(H), key=len, reverse=True)
        if not comps:
            continue
        H = H.subgraph(comps[0]).copy()
        path, n_exp, exhausted = longest_path(H, max_expansions)
        tried.append({"level": lev, "dropped_qubits": len(out["qubits"]), "dropped_edges": len(out["edges"]),
                      "largest_component": len(comps[0]), "longest_path": len(path), "exhausted": exhausted})
        if len(path) >= n_qubits:
            break
    else:
        return {"path": None, "longest": len(path), "levels_tried": tried}
    best = None
    for pth in (path, path[::-1]):
        for s0 in range(len(pth) - n_qubits + 1):
            win = pth[s0:s0 + n_qubits]
            sc = path_score(cal, win)
            if best is None or sc < best[0]:
                best = (sc, win)
    line = [int(q) for q in best[1]]
    assert all(G.has_edge(line[i], line[i + 1]) for i in range(len(line) - 1)) and len(set(line)) == len(line)
    return {"path": line, "score": best[0], "outlier_level": lev, "levels_tried": tried, "longest": len(path),
            "path_expansions": n_exp, "path_exhausted": exhausted}


def delay_dt(target, seconds: float, round_down: bool = True) -> int:
    """Seconds → target dt units on the target's granularity (IBM rejects off-grid delays); rounded down by default
    so an explicit idle never lengthens the step."""
    g = max(int(getattr(target, "granularity", 1) or 1), 1)
    x = seconds / target.dt / g
    n = int(math.floor(x) if round_down else round(x)) * g
    return max(n, int(getattr(target, "min_length", 0) or 0)) if n > 0 else 0
