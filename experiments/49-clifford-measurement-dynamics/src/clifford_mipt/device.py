"""Device side: calibration numbers from a backend, outlier removal, and the SWAP-free chain the circuits sit on.

The chain is chosen at build time from `backend.coupling_map` and `backend.target` (never hard-coded):
  1. drop outlier qubits (readout error > max(3 × median, 3 %), T1 < ⅓ median) and outlier couplers (CZ error
     > max(3 × median, 2 %), or ≥ 0.5 = reported broken), relaxing the thresholds level by level only as far as
     needed for a path of n_max qubits to survive (heavy-hex falls apart quickly when qubits are removed; on fake:fez
     the strict level leaves no 40-qubit path) — the scheme of experiment 41's device.py;
  2. longest simple path of what is left by branch-and-bound DFS (experiment 16's search, deterministic expansion
     budget);
  3. the window of n_max consecutive path qubits (both orientations) with the lowest error score
     Σ_q [e_ro(q) + 2·e_sx(q) + p_idle(q)] + Σ_bonds e_cz, where p_idle is the Pauli-twirled T1/T2 error of one
     measurement layer (t_meas + t_extra). Smaller chains are the centred sub-windows (nested: the n = 20 qubits are
     the middle of the n = 40 chain).
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

T_EXTRA = 1.5e-6          # idle time added to the measurement duration per mid-circuit layer (latency / ring-down; assumption)


@dataclass
class Calibration:
    readout: dict             # q -> average assignment error
    ro10: dict | None         # q -> P(read 1 | prepared 0)
    ro01: dict | None         # q -> P(read 0 | prepared 1)
    sx: dict                  # q -> sx error (EPG)
    t1: dict
    t2: dict                  # capped at 2 T1 (Pauli twirl needs it; some fake calibrations violate it)
    t_meas: dict
    cz: dict                  # (a, b) -> CZ error (both orientations stored)
    source: str = ""
    meta: dict = field(default_factory=dict)

    def edge_error(self, a: int, b: int) -> float:
        return float(self.cz.get((a, b), self.cz.get((b, a), 1.0)))

    def idle_pauli(self, q: int, t: float) -> tuple[float, float, float]:
        """Pauli twirl of amplitude + phase damping for an idle of t seconds: (p_x, p_y, p_z)."""
        a = 1 - math.exp(-t / self.t1[q])
        b = 1 - math.exp(-t / self.t2[q])
        px = py = a / 4
        pz = max(b / 2 - a / 4, 0.0)
        return px, py, pz

    def idle_error(self, q: int, t: float) -> float:
        return float(sum(self.idle_pauli(q, t)))


def readout_asymmetry(backend, n: int):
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


def calibration_from_backend(backend) -> Calibration:
    t = backend.target
    n = backend.num_qubits

    def prop(gate, q, attr):
        if gate not in t.operation_names:
            return None
        p = t[gate].get((q,))
        v = None if p is None else getattr(p, attr)
        return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else float(v)

    ro = {q: prop("measure", q, "error") for q in range(n)}
    sx = {q: prop("sx", q, "error") for q in range(n)}
    tm = {q: prop("measure", q, "duration") for q in range(n)}
    qp = t.qubit_properties or [None] * n
    t1 = {q: (getattr(qp[q], "t1", None) if q < len(qp) and qp[q] is not None else None) for q in range(n)}
    t2 = {q: (getattr(qp[q], "t2", None) if q < len(qp) and qp[q] is not None else None) for q in range(n)}
    missing = {}
    for name, d in (("readout", ro), ("sx", sx), ("t_meas", tm), ("t1", t1), ("t2", t2)):
        good = [v for v in d.values() if v is not None and v > 0]
        med = float(np.median(good)) if good else {"readout": 0.02, "sx": 3e-4, "t_meas": 1.5e-6, "t1": 1e-4, "t2": 1e-4}[name]
        miss = [q for q in range(n) if d[q] is None or d[q] <= 0]
        for q in miss:
            d[q] = med
        if miss:
            missing[name] = miss
    for q in range(n):
        t2[q] = min(t2[q], 2 * t1[q])
    g2 = next(g for g in ("cz", "ecr", "cx") if g in t.operation_names)
    cz = {}
    for qargs, p in t[g2].items():
        if qargs is None or len(qargs) != 2:
            continue
        e = None if p is None else p.error
        cz[(int(qargs[0]), int(qargs[1]))] = float(e) if e is not None and np.isfinite(e) else 1.0
    r10, r01 = readout_asymmetry(backend, n)
    return Calibration(readout=ro, ro10=r10, ro01=r01, sx=sx, t1=t1, t2=t2, t_meas=tm, cz=cz,
                       source=f"{backend.name} target ({g2})" + (" + properties() readout asymmetry" if r10 else ""),
                       meta={"missing": missing, "two_qubit_gate": g2})


def coupling_graph(backend) -> nx.Graph:
    G = nx.Graph()
    G.add_edges_from((int(a), int(b)) for a, b in backend.coupling_map.get_edges() if a != b)
    return G


def outliers(cal: Calibration, G: nx.Graph, ro_factor=3.0, ro_abs=0.03, t1_frac=1 / 3, e2_factor=3.0, e2_abs=0.02) -> dict:
    nodes = list(G.nodes)
    ro_med = float(np.median([cal.readout[q] for q in nodes]))
    t1_med = float(np.median([cal.t1[q] for q in nodes]))
    e2 = {tuple(sorted(e)): cal.edge_error(*e) for e in G.edges}
    e2_med = float(np.median(list(e2.values())))
    bad_q = {q: f"readout {cal.readout[q]:.3f}" for q in nodes if cal.readout[q] > max(ro_factor * ro_med, ro_abs)}
    bad_q.update({q: f"T1 {cal.t1[q] * 1e6:.0f} us" for q in nodes if cal.t1[q] < t1_frac * t1_med and q not in bad_q})
    bad_e = {e: f"2q error {v:.3f}" for e, v in e2.items() if v >= 0.5 or v > max(e2_factor * e2_med, e2_abs)}
    return {"qubits": bad_q, "edges": bad_e, "medians": {"readout": ro_med, "t1_s": t1_med, "e2": e2_med}}


def longest_path(G: nx.Graph, max_expansions: int = 20_000) -> tuple[list[int], int, bool]:
    """Longest simple path by branch-and-bound DFS (experiment 16's search: bound = path length + size of the
    unvisited component reachable from the end; neighbours with fewest free onward edges first). Deterministic."""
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


OUTLIER_LEVELS = [
    dict(ro_factor=3.0, ro_abs=0.03, t1_frac=1 / 3, e2_factor=3.0, e2_abs=0.02),
    dict(ro_factor=3.0, ro_abs=0.05, t1_frac=1 / 3, e2_factor=3.0, e2_abs=0.03),
    dict(ro_factor=5.0, ro_abs=0.08, t1_frac=1 / 4, e2_factor=5.0, e2_abs=0.05),
    dict(ro_factor=1e9, ro_abs=1.0, t1_frac=0.0, e2_factor=1e9, e2_abs=0.49),
]


def qubit_score(cal: Calibration, q: int, t_idle: float) -> float:
    return cal.readout[q] + 2 * cal.sx[q] + cal.idle_error(q, t_idle)


def choose_chain(backend, cal: Calibration, n_max: int, max_expansions: int = 20_000, t_extra: float = T_EXTRA) -> dict:
    G = coupling_graph(backend)
    G = G.subgraph([q for q in G.nodes if q < len(cal.readout)]).copy()
    tried = []
    for lev, kw in enumerate(OUTLIER_LEVELS):
        out = outliers(cal, G, **kw)
        H = G.copy()
        H.remove_nodes_from(out["qubits"])
        H.remove_edges_from(out["edges"])
        comps = sorted(nx.connected_components(H), key=len, reverse=True)
        H = H.subgraph(comps[0]).copy()
        path, n_exp, exhausted = longest_path(H, max_expansions)
        tried.append({"level": lev, "dropped_qubits": len(out["qubits"]), "dropped_edges": len(out["edges"]),
                      "largest_component": len(comps[0]), "longest_path": len(path), "exhausted": exhausted})
        if len(path) >= n_max:
            break
    else:
        raise SystemExit(f"no SWAP-free path of {n_max} qubits on {backend.name} (longest {len(path)})")
    best = None
    for pth in (path, path[::-1]):
        for s in range(len(pth) - n_max + 1):
            win = pth[s:s + n_max]
            t_idle = float(np.median([cal.t_meas[q] for q in win])) + t_extra
            sc = sum(qubit_score(cal, q, t_idle) for q in win) + sum(cal.edge_error(win[i], win[i + 1]) for i in range(n_max - 1))
            if best is None or sc < best[0] - 1e-15:
                best = (sc, win)
    chain = [int(q) for q in best[1]]
    assert all(G.has_edge(chain[i], chain[i + 1]) for i in range(n_max - 1)) and len(set(chain)) == n_max
    return {"chain": chain, "score": float(best[0]), "outlier_level": lev, "levels_tried": tried,
            "longest_clean_path": len(path), "path_expansions": n_exp, "path_exhausted": exhausted,
            "dropped_qubits": {int(k): v for k, v in out["qubits"].items()},
            "dropped_edges": {f"{a}-{b}": v for (a, b), v in out["edges"].items()}, "medians": out["medians"]}


def sub_chain(chain: list[int], n: int) -> list[int]:
    s = (len(chain) - n) // 2
    return list(chain[s:s + n])


def chain_summary(cal: Calibration, chain: list[int], t_extra: float = T_EXTRA) -> dict:
    e2 = [cal.edge_error(chain[i], chain[i + 1]) for i in range(len(chain) - 1)]
    t_idle = float(np.median([cal.t_meas[q] for q in chain])) + t_extra
    out = {"n": len(chain), "readout_median": float(np.median([cal.readout[q] for q in chain])),
           "readout_max": float(max(cal.readout[q] for q in chain)),
           "sx_median": float(np.median([cal.sx[q] for q in chain])),
           "cz_median": float(np.median(e2)), "cz_max": float(max(e2)),
           "t1_median_us": float(np.median([cal.t1[q] for q in chain]) * 1e6),
           "t2_median_us": float(np.median([cal.t2[q] for q in chain]) * 1e6),
           "t_meas_us": float(np.median([cal.t_meas[q] for q in chain]) * 1e6),
           "t_idle_per_meas_layer_us": t_idle * 1e6,
           "idle_error_per_meas_layer_median": float(np.median([cal.idle_error(q, t_idle) for q in chain]))}
    if cal.ro10:
        out["readout_p10_median"] = float(np.median([cal.ro10[q] for q in chain]))
        out["readout_p01_median"] = float(np.median([cal.ro01[q] for q in chain]))
    return out
