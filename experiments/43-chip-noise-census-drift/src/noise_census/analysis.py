"""Turn one day's census counts into per-qubit / per-edge / chip numbers and compare them with the calibration
snapshot (the referee stored in the plan), the independence null and experiment 38's exact witness value.

Input = the record's items in their public JSON form (label, meta, exact, counts, shots, ops, physical_qubits), so the
same code runs inside the hardware script (analyse) and offline on stored records (aggregate.py). All per-qubit
arrays are aligned with plan["qubits"] (physical qubit numbers), per-edge arrays with plan["edges"].

Conventions and estimators (README §3):
  readout   e01 = P(1|prep 0), e10 = P(0|prep 1) pooled over the 6 readout circuits, Wilson 95 % CIs;
            joint flips of a pair vs the independence null E11 = Σ_circuits n·p_u·p_v (exact Poisson CI on Σ N11/Σ E11);
            dispersion index D = Var(#flips per shot)/Σ p(1−p) (= 1 for independent errors), shot-bootstrap CI;
            neighbour-state-dependent readout Δ = e_u(neighbour prepared 1) − e_u(neighbour prepared 0).
  rb        P0(m) − B = A p^m with B = ½(1 − e01) + ½ e10 (the fully depolarised level seen through this qubit's own
            readout), WLS on ln; EPC = (1 − p)/2, error per pulse = EPC / n̄ (n̄ = sx+x pulses per Clifford counted in
            the compiled circuits); parametric (binomial) bootstrap CIs. Calibration: EPC_cal = n̄ · e_sx.
  mirror    per edge of colour c: polarisation (4 S_e − 1)/3 = A λ^(2d) over d (2d layers); layer process
            infidelity e = 15/16 (1 − λ); calibration: 1 − (1 − 5/4 e_cz)(1 − 3/2 n̄ e_sx,u)(1 − 3/2 n̄ e_sx,v)
            (average → process infidelity). Spectators of colour c (no CZ in that layer): 2 S_q − 1 = A λ^(2d),
            e_spec = (1 − λ)/2 per layer; the excess over the same qubit's RB EPC is idle + crosstalk error during a
            neighbour's CZ (zero in the twin by construction). Block independence: P(all blocks right) vs Π(1 − p_b)
            and the dispersion index of the number of failed blocks per shot.
  mirror_all  adjusted success S = Σ_k (−½)^k h_k over the Hamming distance k to the target (Proctor et al.),
            polarisation (4^n S − 1)/(4^n − 1), vs the calibration product of process fidelities.
  t1 / t2   x(τ) = (P1 − e01)/(1 − e01 − e10) (T1) or 2(P1 − e01)/(1 − e01 − e10) − 1 (Ramsey) = A e^(−τ/T), WLS on
            ln x; Ramsey without deliberate detuning gives an *apparent* T2* (detuning aliases into decay; qubits whose
            x(τ) is not decreasing are flagged); with --ramsey-quad the two quadratures give |coherence| directly.
  witness   ⟨Z_b⟩ of experiment 38's bulk qubit, raw and readout-corrected with the same day's e01/e10 of that
            physical qubit, minus experiment 38's exact value.
  broken    a qubit whose calibrated sx error is missing or ≥ 2/3 (IBM marks a dead qubit with 1.0) lies outside the
            process-fidelity formula 1 − 3/2 e_sx; it is left out of the calibration products (`calibration_broken_qubits`).
            Fits that never resolve (RB of a dead qubit, a mirror edge whose polarisation is below 2σ at every depth) are
            NaN and listed in `unresolved_qubits` / `unresolved_edges`; medians, ratios and ρ skip them."""
from __future__ import annotations

from collections import defaultdict

import networkx as nx
import numpy as np

from .stats import (boot_quantiles, median_boot, median_ratio_boot, nan_to_none, ratio_ci, spearman_boot, wilson,
                    wls_loglin)

SCHEMA = "exp43-census-v1"


# ----------------------------------------------------------------------------- data access
def bits_matrix(counts: dict, n: int | None = None) -> np.ndarray:
    """(shots, n) uint8 matrix from qubit-ordered counts (s[k] = classical bit k)."""
    keys = list(counts)
    if not keys:
        return np.zeros((0, n or 0), dtype=np.uint8)
    n = n or len(keys[0])
    arr = (np.frombuffer("".join(keys).encode(), dtype=np.uint8).reshape(len(keys), n) - 48).astype(np.uint8)
    return np.repeat(arr, [int(counts[k]) for k in keys], axis=0)


def measured_physical(it: dict, num_qubits: int) -> tuple[list[int], bool]:
    """Physical qubit of every classical bit, and whether the layout was trivial. Census circuits are written on
    physical qubits (virtual index = physical index). qcore.hwjob records `physical_qubits` either as the full
    virtual→physical layout (length = device width; older harness) or, since 2026-10-08, as the sorted list of qubits
    a full-width circuit touches with the trivial layout pinned; both are handled."""
    meas = list(it["meta"]["measured"])
    L = it.get("physical_qubits") or []
    if len(L) == num_qubits:
        phys = [L[v] for v in meas]
        return phys, phys == meas
    if L and not set(meas) <= set(L):
        raise ValueError(f"{it['label']}: measured qubits not among the recorded physical qubits")
    return meas, True


def find_plan(items: list[dict]) -> dict:
    for it in items:
        if "plan" in it.get("meta", {}):
            return it["meta"]["plan"]
    raise KeyError("no census plan in the items' meta")


class Day:
    """One record's items mapped onto canonical physical columns."""

    def __init__(self, items: list[dict], plan: dict):
        self.plan = plan
        self.Q = list(plan["qubits"])
        self.n = len(self.Q)
        self.qpos = {q: j for j, q in enumerate(self.Q)}
        self.items = items
        self.layout_trivial = True
        self.fam: dict[str, list[dict]] = defaultdict(list)
        for it in items:
            self.fam[it["meta"]["family"]].append(it)
        cal = plan["calibration"]
        assert list(cal["qubits"]) == self.Q
        self.cal = {k: np.array([np.nan if v is None else v for v in cal[k]], dtype=float)
                    for k in ("t1_us", "t2_us", "readout_error", "p1_given_0", "p0_given_1", "sx_error", "x_error")}
        self.edges = [tuple(e) for e in plan["edges"]]
        self.cz_cal = {tuple(e): (np.nan if v is None else v) for e, v in zip(map(tuple, cal["edges"]), cal["cz_error"])}
        sx = self.cal["sx_error"]
        self.sx_ok = np.isfinite(sx) & (1.5 * np.where(np.isfinite(sx), sx, 1.0) < 1)   # 1 − 3/2 e_sx > 0
        self.broken = [{"qubit": self.Q[j], **{k: (float(self.cal[k][j]) if np.isfinite(self.cal[k][j]) else None)
                                               for k in ("sx_error", "x_error", "readout_error", "t1_us", "t2_us")}}
                       for j in np.flatnonzero(~self.sx_ok)]

    def layout(self, it) -> list[int]:
        phys, trivial = measured_physical(it, self.plan["num_qubits"])
        if not trivial:
            self.layout_trivial = False
        return phys

    def columns(self, it) -> tuple[np.ndarray, np.ndarray | None]:
        """bits (shots, n) in canonical order and the target bits (n,) in canonical order (or None)."""
        B = bits_matrix(it["counts"], len(it["meta"]["measured"]))
        phys = self.layout(it)
        idx = np.array([self.qpos[p] for p in phys])
        out = np.zeros((B.shape[0], self.n), dtype=np.uint8)
        out[:, idx] = B
        t = (it.get("exact") or {}).get("target")
        if t is None:
            return out, None
        tv = np.zeros(self.n, dtype=np.uint8)
        tv[idx] = np.frombuffer(t.encode(), dtype=np.uint8) - 48
        return out, tv

    def phys_edge(self, it, e) -> tuple[int, int]:
        L = it.get("physical_qubits") or []
        u, v = e
        if len(L) == self.plan["num_qubits"]:
            u, v = L[u], L[v]
        return tuple(sorted((u, v)))


def pulses_per_clifford(day: Day) -> float | None:
    num = den = 0
    for it in day.fam.get("rb", []):
        num += it["ops"].get("sx", 0) + it["ops"].get("x", 0)
        den += day.n * (it["meta"]["m"] + 1)
    return num / den if den else None


def dispersion(F, n_boot: int, rng) -> dict:
    """F: (shots, units) 0/1 failure indicators, or a list of such matrices (circuits with different prepared states,
    pooled without mixing their means). D = Σ_c Var_c(K) / Σ_c Σ_u p_uc(1 − p_uc), K = failures per shot;
    R = P(K = 0) / Π_u(1 − p_u) (shot-weighted over circuits); shot-bootstrap 95 % intervals within circuits.
    Both are 1 for independent units; D > 1 means failures cluster in the same shots (correlated errors)."""
    Fs = F if isinstance(F, list) else [F]

    def stat(mats):
        num = den = 0.0
        ok_obs = ok_ind = 0.0
        tot = 0
        for Fm in mats:
            p = Fm.mean(0)
            K = Fm.sum(1)
            s = len(K)
            num += K.var(ddof=1) * (s - 1)
            den += float(np.sum(p * (1 - p))) * (s - 1)
            ok_obs += float(np.sum(K == 0))
            ok_ind += s * float(np.prod(1 - p))
            tot += s
        return (num / den if den > 0 else np.nan, ok_obs / ok_ind if ok_ind > 1e-12 else np.nan,
                ok_obs / tot, ok_ind / tot)
    D, R, p0, p0i = stat(Fs)
    reps = np.array([stat([Fm[rng.integers(len(Fm), size=len(Fm))] for Fm in Fs])[:2] for _ in range(n_boot)])
    lo, hi = boot_quantiles(reps)
    return {"D": D, "D_ci": [lo[0], hi[0]], "p_all_ok": p0, "p_all_ok_indep": p0i,
            "R_all_ok": R if p0i > 1e-3 else None, "R_ci": [lo[1], hi[1]] if p0i > 1e-3 else None,
            "mean_failures_per_shot": float(np.mean(np.concatenate([Fm.sum(1) for Fm in Fs]))),
            "units": int(Fs[0].shape[1]), "shots": int(sum(len(Fm) for Fm in Fs))}


# ----------------------------------------------------------------------------- readout census
def analyse_readout(day: Day, n_boot: int, rng, far_sample: int | None = None) -> dict:
    its = day.fam.get("readout", [])
    if not its:
        return {}
    n = day.n
    k01 = np.zeros(n); n0 = np.zeros(n); k10 = np.zeros(n); n1 = np.zeros(n)
    N11 = np.zeros((n, n)); E11 = np.zeros((n, n))
    per_circuit = []
    allE, allP = [], []
    # neighbour-state dependence accumulators: errors of u split by the prepared state of neighbour v
    G = nx.Graph()
    G.add_nodes_from(range(n))
    coupling = [tuple(e) for e in day.plan["edges"]] + [tuple(e) for e in day.plan.get("excluded_edges", [])]
    for u, v in coupling:
        if u in day.qpos and v in day.qpos:
            G.add_edge(day.qpos[u], day.qpos[v])
    nb = [(u, v) for u, v in G.edges] + [(v, u) for u, v in G.edges]
    sd = np.zeros((len(nb), 2, 2, 2))      # [pair, prep_u, prep_v, (errors, shots)]
    for it in its:
        B, T = day.columns(it)
        E = (B != T[None, :]).astype(np.float64)
        s = E.shape[0]
        p = E.mean(0)
        z = T == 0
        k01 += np.where(z, E.sum(0), 0); n0 += np.where(z, s, 0)
        k10 += np.where(~z, E.sum(0), 0); n1 += np.where(~z, s, 0)
        N11 += E.T @ E
        E11 += s * np.outer(p, p)
        allE.append(E)
        for j, (u, v) in enumerate(nb):
            sd[j, T[u], T[v], 0] += E[:, u].sum()
            sd[j, T[u], T[v], 1] += s
        per_circuit.append({"label": it["label"], "mean_error": float(E.mean()), "shots": int(s)})
    e01 = k01 / np.maximum(n0, 1)
    e10 = k10 / np.maximum(n1, 1)
    lo01, hi01 = wilson(k01, n0)
    lo10, hi10 = wilson(k10, n1)
    assign = 0.5 * (e01 + e10)
    med = float(np.median(assign))
    bad = [day.Q[j] for j in np.flatnonzero(assign > 2 * med)]
    # pair statistics
    dist = dict(nx.all_pairs_shortest_path_length(G, cutoff=3))
    iu = np.triu_indices(n, 1)
    dd = np.array([dist.get(i, {}).get(j, 99) for i, j in zip(*iu)])
    groups = {"neighbours": dd == 1, "distance_2": dd == 2}
    far = np.flatnonzero(dd >= 3)
    k_far = min(len(far), far_sample or int(groups["neighbours"].sum()))
    pick = np.zeros(len(dd), dtype=bool)
    pick[np.sort(rng.choice(far, size=k_far, replace=False))] = True
    groups["far_random_sample"] = pick
    groups["far_all"] = dd >= 3
    o, e = N11[iu], E11[iu]
    pairs = {}
    from scipy import stats as st
    pv = st.poisson.sf(o - 1, np.maximum(e, 1e-300))
    n_pairs = len(o)
    for g, mask in groups.items():
        r = ratio_ci(o[mask].sum(), e[mask].sum())
        r["pairs"] = int(mask.sum())
        r["significant_bonferroni_1pct"] = int(np.sum(pv[mask] < 0.01 / n_pairs))
        pairs[g] = r
    top = np.argsort(pv)[:10]
    pairs["top_pairs"] = [{"pair": [day.Q[iu[0][t]], day.Q[iu[1][t]]], "distance": int(dd[t]), "observed": float(o[t]),
                           "expected": float(e[t]), "p": float(pv[t])} for t in top]
    nbr = groups["neighbours"]
    pairs["neighbour_list"] = [[day.Q[i], day.Q[j], float(oo), float(ee)]
                               for i, j, oo, ee in zip(iu[0][nbr], iu[1][nbr], o[nbr], e[nbr])]
    # state-dependent readout (neighbour prepared 1 vs 0), per prepared state of u
    sdr = {}
    for pu in (0, 1):
        with np.errstate(invalid="ignore", divide="ignore"):
            r1 = sd[:, pu, 1, 0] / sd[:, pu, 1, 1]
            r0 = sd[:, pu, 0, 0] / sd[:, pu, 0, 1]
        delta = r1 - r0
        ok = np.isfinite(delta)
        var = (r1 * (1 - r1) / np.maximum(sd[:, pu, 1, 1], 1) + r0 * (1 - r0) / np.maximum(sd[:, pu, 0, 1], 1))
        zsc = np.where(ok & (var > 0), delta / np.sqrt(np.maximum(var, 1e-300)), np.nan)
        mb = median_boot(delta[ok], n_boot, 1)
        sdr[f"prep_u_{pu}"] = {"mean_delta": float(np.mean(delta[ok])) if ok.any() else None,
                               "se_mean": float(np.std(delta[ok], ddof=1) / np.sqrt(ok.sum())) if ok.sum() > 1 else None,
                               "median_delta": mb, "pairs": int(ok.sum()),
                               "n_z_above_4": int(np.nansum(zsc > 4))}
    D = dispersion(allE, n_boot, rng) if len(allE) else None
    per_D = [dispersion(Ei, max(50, n_boot // 4), rng) for Ei in allE]
    cal = day.cal
    return {
        "e01": e01, "e01_ci": [lo01, hi01], "e10": e10, "e10_ci": [lo10, hi10], "assignment_error": assign,
        "median_e01": float(np.median(e01)), "median_e10": float(np.median(e10)), "median_assignment": med,
        "bad_qubits_2x_median": bad,
        "vs_calibration": {
            "e01_vs_p1_given_0": {"spearman": spearman_boot(e01, cal["p1_given_0"]),
                                  "median_ratio": median_ratio_boot(e01, cal["p1_given_0"])},
            "e10_vs_p0_given_1": {"spearman": spearman_boot(e10, cal["p0_given_1"]),
                                  "median_ratio": median_ratio_boot(e10, cal["p0_given_1"])},
            "assignment_vs_readout_error": {"spearman": spearman_boot(assign, cal["readout_error"]),
                                            "median_ratio": median_ratio_boot(assign, cal["readout_error"])}},
        "joint_flips": pairs, "state_dependent": sdr,
        "dispersion_pooled": D, "dispersion_per_circuit": [{"label": c["label"], **d} for c, d in zip(per_circuit, per_D)],
        "per_circuit": per_circuit}


# ----------------------------------------------------------------------------- RB
def analyse_rb(day: Day, ro: dict, n_boot: int, rng) -> dict:
    its = day.fam.get("rb", [])
    if not its:
        return {}
    lengths = sorted({it["meta"]["m"] for it in its})
    n = day.n
    k0 = np.zeros((n, len(lengths)))
    N = np.zeros((n, len(lengths)))
    fails = []
    for it in its:
        B, T = day.columns(it)
        j = lengths.index(it["meta"]["m"])
        k0[:, j] += (B == T[None, :]).sum(0)
        N[:, j] += B.shape[0]
        fails.append((it["label"], (B != T[None, :]).astype(np.float64)))
    e01, e10 = ro.get("e01", np.zeros(n)), ro.get("e10", np.zeros(n))
    Bfloor = 0.5 * (1 - e01) + 0.5 * e10
    x = np.array(lengths, dtype=float)

    def fit(k):
        P0 = k / N
        y = P0 - Bfloor[:, None]
        sy = np.sqrt(np.maximum(P0 * (1 - P0), 1.0 / N) / N)
        a, b, se_b, nu = wls_loglin(x, y, sy)
        p = np.exp(b)
        return P0, p, np.exp(a), nu
    P0, p, A, nu = fit(k0)
    reps = np.array([fit(rng.binomial(N.astype(int), np.clip(k0 / N, 0, 1)))[1] for _ in range(n_boot)])
    lo, hi = boot_quantiles(reps)
    epc = (1 - p) / 2
    nbar = pulses_per_clifford(day)
    epg = epc / nbar if nbar else np.full(n, np.nan)
    epc_cal = (nbar or np.nan) * day.cal["sx_error"]
    disp = {lab: dispersion(F, max(50, n_boot // 4), rng) for lab, F in fails}
    disp_pooled = dispersion([F for _, F in fails], n_boot, rng)
    return {"lengths": lengths, "P0": P0, "A": A, "p": p, "epc": epc, "epc_ci": [(1 - hi) / 2, (1 - lo) / 2],
            "error_per_pulse": epg, "pulses_per_clifford": nbar, "points_used": nu,
            "epc_calibration": epc_cal, "median_epc": median_boot(epc, n_boot, 2),
            "median_error_per_pulse": median_boot(epg, n_boot, 3),
            "vs_calibration": {"spearman": spearman_boot(epc, epc_cal), "median_ratio": median_ratio_boot(epc, epc_cal)},
            "bad_qubits_2x_median": [day.Q[j] for j in np.flatnonzero(epc > 2 * np.nanmedian(epc))],
            "unresolved_qubits": [day.Q[j] for j in np.flatnonzero(~np.isfinite(epc))],
            "dispersion": disp, "dispersion_pooled": disp_pooled}


# ----------------------------------------------------------------------------- mirror circuits
def analyse_mirror(day: Day, rb: dict, n_boot: int, rng) -> dict:
    its = day.fam.get("mirror", [])
    if not its:
        return {}
    nbar = rb.get("pulses_per_clifford") or pulses_per_clifford(day) or 0.833
    edge_index = {e: i for i, e in enumerate(day.edges)}
    ne = len(day.edges)
    depths = sorted({it["meta"]["depth"] for it in its})
    x = 2.0 * np.array(depths)
    Se = np.full((ne, len(depths)), np.nan); Ne = np.zeros((ne, len(depths)))
    colour_of_edge = np.full(ne, -1)
    spec = defaultdict(dict)                         # (colour) -> {qubit col: (S per depth, N per depth)}
    blocks = []
    for it in its:
        B, T = day.columns(it)
        E = B != T[None, :]
        c, d = it["meta"]["colour"], it["meta"]["depth"]
        jd = depths.index(d)
        es = [day.phys_edge(it, e) for e in day.plan["colours"][c]]
        cols = np.array([[day.qpos[u], day.qpos[v]] for u, v in es])
        ok_e = ~(E[:, cols[:, 0]] | E[:, cols[:, 1]])
        for k, e in enumerate(es):
            i = edge_index[e]
            Se[i, jd] = ok_e[:, k].mean()
            Ne[i, jd] = E.shape[0]
            colour_of_edge[i] = c
        in_edge = np.zeros(day.n, dtype=bool)
        in_edge[cols.ravel()] = True
        sp = np.flatnonzero(~in_edge)
        for q in sp:
            spec[c].setdefault(q, [np.full(len(depths), np.nan), np.zeros(len(depths))])
            spec[c][q][0][jd] = 1 - E[:, q].mean()
            spec[c][q][1][jd] = E.shape[0]
        F = np.concatenate([(~ok_e).astype(np.float64), E[:, sp].astype(np.float64)], axis=1)
        blocks.append({"label": it["label"], "colour": c, "depth": d,
                       "mean_qubit_success": float(1 - E.mean()), "mean_edge_success": float(ok_e.mean()),
                       "chip_success": float(np.mean(~E.any(1))), **dispersion(F, max(50, n_boot // 4), rng)})

    def edge_fit(S):
        P = (4 * S - 1) / 3
        sP = 4 / 3 * np.sqrt(np.maximum(S * (1 - S), 1.0 / np.maximum(Ne, 1)) / np.maximum(Ne, 1))
        a, b, se_b, nu = wls_loglin(x, P, sP)
        return np.exp(b), np.exp(a), nu
    lam, A, nu = edge_fit(Se)
    reps = np.array([edge_fit(rng.binomial(Ne.astype(int), np.clip(np.nan_to_num(Se), 0, 1)) / np.maximum(Ne, 1))[0]
                     for _ in range(n_boot)])
    lo, hi = boot_quantiles(reps)
    e_layer = 15 / 16 * (1 - lam)
    sx = dict(zip(day.Q, np.where(day.sx_ok, day.cal["sx_error"], np.nan)))     # broken qubit → NaN prediction
    e_cal = np.array([1 - (1 - 1.25 * day.cz_cal.get(e, np.nan)) * (1 - 1.5 * nbar * sx[e[0]]) * (1 - 1.5 * nbar * sx[e[1]])
                      for e in day.edges])
    cz_cal = np.array([day.cz_cal.get(e, np.nan) for e in day.edges])
    # spectators
    e_spec = np.full(day.n, np.nan)
    spec_rows = []
    rb_epc = rb.get("epc", np.full(day.n, np.nan))
    per_q = defaultdict(list)
    for c, d_ in spec.items():
        qs = sorted(d_)
        S = np.array([d_[q][0] for q in qs]); Nq = np.array([d_[q][1] for q in qs])
        P = 2 * S - 1
        sP = 2 * np.sqrt(np.maximum(S * (1 - S), 1.0 / np.maximum(Nq, 1)) / np.maximum(Nq, 1))
        a, b, se_b, nu_s = wls_loglin(x, P, sP)
        es = (1 - np.exp(b)) / 2
        for q, v, s_ in zip(qs, es, se_b):
            per_q[q].append(v)
            spec_rows.append([day.Q[q], c, float(v), float(np.exp(b[qs.index(q)]) * s_ / 2) if np.isfinite(s_) else None])
    for q, vs in per_q.items():
        e_spec[q] = np.nanmean(vs) if np.isfinite(vs).any() else np.nan
    excess = e_spec - rb_epc
    return {"depths": depths, "layers": [2 * d for d in depths], "pulses_per_clifford": nbar,
            "edge_success": Se, "edge_lambda": lam, "edge_A": A, "edge_points_used": nu,
            "edge_error_per_layer": e_layer, "edge_error_per_layer_ci": [15 / 16 * (1 - hi), 15 / 16 * (1 - lo)],
            "edge_error_per_layer_calibration": e_cal, "edge_cz_error_calibration": cz_cal,
            "edge_colour": colour_of_edge,
            "median_edge_error_per_layer": median_boot(e_layer, n_boot, 4),
            "median_edge_error_per_layer_calibration": float(np.nanmedian(e_cal)),
            "vs_calibration": {"spearman": spearman_boot(e_layer, e_cal), "median_ratio": median_ratio_boot(e_layer, e_cal),
                               "spearman_vs_cz_error": spearman_boot(e_layer, cz_cal)},
            "bad_edges_2x_median": [list(day.edges[i]) for i in np.flatnonzero(e_layer > 2 * np.nanmedian(e_layer))],
            "unresolved_edges": [list(day.edges[i]) for i in np.flatnonzero(~np.isfinite(e_layer))],
            "spectator_error_per_layer": e_spec, "spectator_excess_over_rb": excess,
            "median_spectator_error": median_boot(e_spec, n_boot, 5),
            "median_spectator_excess": median_boot(excess, n_boot, 6), "spectator_rows": spec_rows,
            "circuits": blocks}


def analyse_mirror_all(day: Day, rb: dict, n_boot: int, rng) -> dict:
    its = day.fam.get("mirror_all", [])
    if not its:
        return {}
    nbar = rb.get("pulses_per_clifford") or pulses_per_clifford(day) or 0.833
    sx = day.cal["sx_error"]
    out = []
    for it in sorted(its, key=lambda t: t["meta"]["depth"]):
        B, T = day.columns(it)
        E = B != T[None, :]
        k = E.sum(1)
        n = day.n

        def adj(kk):
            h = np.bincount(kk, minlength=n + 1) / len(kk)
            return float(np.sum(h * (-0.5) ** np.arange(n + 1)))
        S = adj(k)
        reps = np.array([adj(k[rng.integers(len(k), size=len(k))]) for _ in range(n_boot)])
        lo, hi = np.percentile(reps, [2.5, 97.5])
        layers = it["meta"]["layers"]
        cz_counts = defaultdict(int)
        for c in range(3):
            for e in day.plan["colours"][c]:
                cz_counts[day.phys_edge(it, e)] += layers // 3
        logF = sum(cnt * np.log1p(-1.25 * day.cz_cal.get(e, 0.0)) for e, cnt in cz_counts.items())
        # broken qubits (sx error missing or ≥ 2/3) contribute 0, exactly as nansum dropped their NaN before
        logF += layers * nbar * np.sum(np.log1p(-1.5 * np.where(day.sx_ok, sx, 0.0)))
        out.append({"label": it["label"], "depth": it["meta"]["depth"], "layers": layers,
                    "mean_qubit_success": float(1 - E.mean()), "mean_qubit_polarisation": float(1 - 2 * E.mean()),
                    "chip_success": float(np.mean(k == 0)),
                    "mean_hamming": float(k.mean()), "adjusted_success": S, "adjusted_success_ci": [float(lo), float(hi)],
                    "calibration_process_fidelity": float(np.exp(logF)),
                    "per_qubit_success": (1 - E.mean(0))})
    res = {"circuits": out, "calibration_product_excluded_qubits": [b["qubit"] for b in day.broken]}
    if len(out) >= 2 and out[0]["mean_qubit_polarisation"] > 0 and out[-1]["mean_qubit_polarisation"] > 0:
        a, b = out[0], out[-1]
        res["local_polarisation_decay_per_layer"] = float(
            (b["mean_qubit_polarisation"] / a["mean_qubit_polarisation"]) ** (1 / (b["layers"] - a["layers"])))
    if len(out) >= 2 and out[0]["adjusted_success"] > 0 and out[-1]["adjusted_success"] > 0:
        a, b = out[0], out[-1]
        res["polarisation_per_layer"] = float((b["adjusted_success"] / a["adjusted_success"]) ** (1 / (b["layers"] - a["layers"])))
        res["calibration_per_layer"] = float((b["calibration_process_fidelity"] / a["calibration_process_fidelity"]) ** (1 / (b["layers"] - a["layers"])))
    return res


# ----------------------------------------------------------------------------- idle: T1 / T2*
def analyse_idle(day: Day, ro: dict, n_boot: int, rng) -> dict:
    n = day.n
    e01, e10 = ro.get("e01", np.zeros(n)), ro.get("e10", np.zeros(n))
    den = np.maximum(1 - e01 - e10, 0.05)
    res = {}
    quad = {}
    for kind in ("t1", "t2", "t2q"):
        its = sorted(day.fam.get(kind, []), key=lambda t: t["meta"]["tau_us"])
        if not its:
            continue
        taus = np.array([it["meta"]["tau_us"] for it in its])
        k1 = np.zeros((n, len(its))); N = np.zeros((n, len(its)))
        for j, it in enumerate(its):
            B, _ = day.columns(it)
            k1[:, j] = B.sum(0); N[:, j] = B.shape[0]
        if kind == "t2q":
            quad = {"taus_us": taus, "k1": k1, "N": N}
            continue

        def xform(k):
            P1 = k / N
            if kind == "t1":
                xx = (P1 - e01[:, None]) / den[:, None]
                sx_ = np.sqrt(np.maximum(P1 * (1 - P1), 1.0 / N) / N) / den[:, None]
            else:
                xx = 2 * (P1 - e01[:, None]) / den[:, None] - 1
                sx_ = 2 * np.sqrt(np.maximum(P1 * (1 - P1), 1.0 / N) / N) / den[:, None]
            return xx, sx_
        xx, sx_ = xform(k1)
        a, b, se_b, nu = wls_loglin(taus, xx, sx_)
        with np.errstate(divide="ignore", invalid="ignore"):
            T = -1 / b
        reps = []
        for _ in range(n_boot):
            xb, sb = xform(rng.binomial(N.astype(int), np.clip(k1 / N, 0, 1)))
            with np.errstate(divide="ignore", invalid="ignore"):
                reps.append(-1 / wls_loglin(taus, xb, sb)[1])
        reps = np.array(reps)
        reps[reps <= 0] = np.inf                     # a growing x(τ) means T beyond reach
        lo, hi = boot_quantiles(reps)
        T = np.where(T > 0, T, np.inf)
        calk = "t1_us" if kind == "t1" else "t2_us"
        nonmono = np.any(np.diff(xx, axis=1) > 2 * np.hypot(sx_[:, 1:], sx_[:, :-1]), axis=1)
        name = "T1" if kind == "t1" else "T2star_apparent"
        Tf = np.where(np.isfinite(T), T, np.nan)
        res[kind] = {"taus_us": taus, "x": xx, "A": np.exp(a), f"{name}_us": T, f"{name}_ci_us": [lo, hi],
                     "points_used": nu, "non_monotone": [day.Q[j] for j in np.flatnonzero(nonmono)],
                     "unresolved_fraction": float(np.mean(~np.isfinite(T))),
                     f"median_{name}_us": median_boot(Tf, n_boot, 7),
                     "vs_calibration": {"spearman": spearman_boot(Tf, day.cal[calk]),
                                        "median_ratio": median_ratio_boot(Tf, day.cal[calk])}}
    if quad and "t2" in res:
        P1q = quad["k1"] / quad["N"]
        y = 1 - 2 * (P1q - e01[:, None]) / den[:, None]
        xx = res["t2"]["x"]
        coh = np.hypot(xx, y)
        sc = 2 * np.sqrt(np.maximum(P1q * (1 - P1q), 1.0 / quad["N"]) / quad["N"]) / den[:, None]
        a, b, se_b, nu = wls_loglin(quad["taus_us"], coh, sc)
        with np.errstate(divide="ignore", invalid="ignore"):
            T = np.where(-1 / b > 0, -1 / b, np.nan)
        det = np.arctan2(y, xx) / (2 * np.pi * quad["taus_us"][None, :]) * 1e3          # kHz (µs → kHz)
        res["t2_quadrature"] = {"T2star_us": T, "median_T2star_us": median_boot(T, n_boot, 8),
                                "detuning_khz_at_shortest_tau": det[:, 0],
                                "vs_calibration": {"median_ratio": median_ratio_boot(T, day.cal["t2_us"])}}
    return res


# ----------------------------------------------------------------------------- witness
def analyse_witness(day: Day, ro: dict, twin_log: dict | None = None) -> dict:
    its = day.fam.get("witness", [])
    if not its:
        return {}
    it = its[0]
    B = bits_matrix(it["counts"], len(it["meta"]["measured"]))
    b = it["meta"]["bulk"]
    i, j = it["meta"]["bulk_edge"]
    s = B.shape[0]
    z = 1 - 2 * B.mean(0)
    zb = float(z[b])
    zz = float(np.mean(1 - 2 * (B[:, i].astype(int) ^ B[:, j].astype(int))))
    se = float(np.sqrt(max(0.0, 1 - zb ** 2) / s))
    ex = it.get("exact") or {}
    phys = day.layout(it)
    pb = phys[b]
    m_shot = 1 - 2 * B.mean(1)                                       # magnetisation of each shot
    out = {"bulk_physical_qubit": pb, "patch_physical_qubits": phys, "shots": s, "z_bulk": zb, "se_z_bulk": se,
           "m": float(z.mean()), "zz_bulk": zz, "exact": {k: ex.get(k) for k in ("z_bulk", "m", "zz_bulk")},
           "se_m": float(m_shot.std(ddof=1) / np.sqrt(s)) if s > 1 else None,
           "se_zz_bulk": float(np.sqrt(max(0.0, 1 - zz ** 2) / s))}
    if ex.get("z_bulk") is not None:
        out["err_z_bulk"] = zb - ex["z_bulk"]
        out["abs_err_z_bulk"] = abs(zb - ex["z_bulk"])
        out["err_m"] = out["m"] - ex["m"]
    if "e01" in ro and pb in day.qpos:
        q = day.qpos[pb]
        e01, e10 = float(ro["e01"][q]), float(ro["e10"][q])
        zc = (zb - (e10 - e01)) / max(1 - e01 - e10, 0.05)
        out["z_bulk_readout_corrected"] = zc
        out["se_z_bulk_readout_corrected"] = se / max(1 - e01 - e10, 0.05)
        if ex.get("z_bulk") is not None:
            out["err_z_bulk_readout_corrected"] = zc - ex["z_bulk"]
    if "e01" in ro and all(p in day.qpos for p in phys):
        idx = [day.qpos[p] for p in phys]
        e01v, e10v = np.asarray(ro["e01"], float)[idx], np.asarray(ro["e10"], float)[idx]
        out["m_readout_corrected"] = float(np.mean((z - (e10v - e01v)) / np.maximum(1 - e01v - e10v, 0.05)))
    if twin_log and twin_log.get("traj_p1"):
        P = np.array(twin_log["traj_p1"])[:, b]
        zt = 1 - 2 * P
        out["twin_trajectories"] = len(zt)
        out["se_z_bulk_trajectory_cluster"] = float(np.std(zt, ddof=1) / np.sqrt(len(zt))) if len(zt) > 1 else None
    return out


# ----------------------------------------------------------------------------- per-day entry point
def analyse_day(items: list[dict], plan: dict | None = None, n_boot: int = 200, seed: int = 0,
                twin_log: dict | None = None) -> dict:
    plan = plan or find_plan(items)
    day = Day(items, plan)
    rng = np.random.default_rng(seed)
    ro = analyse_readout(day, n_boot, rng)
    rb = analyse_rb(day, ro, n_boot, rng)
    mir = analyse_mirror(day, rb, n_boot, rng)
    mall = analyse_mirror_all(day, rb, n_boot, rng)
    idle = analyse_idle(day, ro, n_boot, rng)
    wit = analyse_witness(day, ro, (twin_log or {}).get("witness"))
    t1 = idle.get("t1", {}); t2 = idle.get("t2", {})
    jf = ro.get("joint_flips", {})
    headline = {
        "rb_median_epc": (rb.get("median_epc") or {}).get("median"),
        "rb_median_error_per_pulse": (rb.get("median_error_per_pulse") or {}).get("median"),
        "rb_epc_over_calibration_median": (rb.get("vs_calibration", {}).get("median_ratio") or {}).get("median"),
        "rb_spearman_vs_calibration": (rb.get("vs_calibration", {}).get("spearman") or {}).get("rho"),
        "mirror_median_edge_error_per_layer": (mir.get("median_edge_error_per_layer") or {}).get("median"),
        "mirror_edge_over_calibration_median": (mir.get("vs_calibration", {}).get("median_ratio") or {}).get("median"),
        "mirror_spearman_vs_calibration": (mir.get("vs_calibration", {}).get("spearman") or {}).get("rho"),
        "mirror_median_spectator_excess": (mir.get("median_spectator_excess") or {}).get("median"),
        "readout_median_e01": ro.get("median_e01"), "readout_median_e10": ro.get("median_e10"),
        "readout_neighbour_joint_flip_ratio": (jf.get("neighbours") or {}).get("ratio"),
        "readout_neighbour_joint_flip_ci": (jf.get("neighbours") or {}).get("ci"),
        "readout_far_joint_flip_ratio": (jf.get("far_random_sample") or {}).get("ratio"),
        "readout_dispersion_D": (ro.get("dispersion_pooled") or {}).get("D"),
        "readout_dispersion_D_ci": (ro.get("dispersion_pooled") or {}).get("D_ci"),
        "rb_dispersion_D": (rb.get("dispersion_pooled") or {}).get("D"),
        "rb_dispersion_D_ci": (rb.get("dispersion_pooled") or {}).get("D_ci"),
        "t1_median_us": (t1.get("median_T1_us") or {}).get("median"),
        "t1_over_calibration_median": (t1.get("vs_calibration", {}).get("median_ratio") or {}).get("median"),
        "t2star_median_us": (t2.get("median_T2star_apparent_us") or {}).get("median"),
        "t2star_over_calibration_t2_median": (t2.get("vs_calibration", {}).get("median_ratio") or {}).get("median"),
        "witness_z_bulk": wit.get("z_bulk"), "witness_err_z_bulk": wit.get("err_z_bulk"),
        "witness_se": wit.get("se_z_bulk"),
        "mirror_block_dispersion_median": float(np.median([c["D"] for c in mir.get("circuits", [])])) if mir else None,
        "n_qubits": day.n, "n_edges": len(day.edges), "bad_readout_qubits": ro.get("bad_qubits_2x_median"),
    }
    headline["mirror_all_mean_qubit_success"] = [c["mean_qubit_success"] for c in mall.get("circuits", [])]
    return nan_to_none({"schema": SCHEMA, "backend": plan["backend"], "headline": headline, "qubits": day.Q,
                        "edges": [list(e) for e in day.edges],
                        "layout_trivial": day.layout_trivial, "calibration_broken_qubits": day.broken,
                        "readout": ro, "rb": rb,
                        "mirror": mir, "mirror_all": mall, "idle": idle, "witness": wit,
                        "calibration": plan["calibration"]})


def analyse_record(record: dict, n_boot: int = 200, seed: int = 0) -> dict:
    """Re-run the analysis on a stored record (items with counts); keeps the tag and the rehearsal block."""
    items = record["items"]
    old = record.get("metrics") or {}
    reh = (old.get("rehearsal") or {}).get("per_circuit") or {}
    m = analyse_day(items, n_boot=n_boot, seed=seed, twin_log={"witness": reh.get("witness")})
    tag = old.get("tag") or (record.get("args") or {}).get("tag")
    out = {"tag": tag, **m}
    if "rehearsal" in old:
        out["rehearsal"] = old["rehearsal"]
    return out
