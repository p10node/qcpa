"""Point evaluation: every decoder sees the identical interleaved shot stream.

Shots of the 3 noise seeds are interleaved (shot i belongs to seed i mod 3), so any prefix of the
stream is seed-balanced and every decoder's result on a prefix is paired with every other
decoder's result on the same shots. Cheap decoders (none, random, MWPM) decode all N shots;
per-shot decoders (BP group, BP product-sum, ILP) decode a prefix and stop at >= `target`
failures of their best member, at a deterministic shot cap, or at a safety wall-time budget
(the stop reason is recorded; the time budget is not meant to bind).
"""
from __future__ import annotations

import time
import zlib
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix

from .codes import CSSCode, dem_to_matrices, make_circuit, sample_code_capacity, sample_detectors
from .decoders import (DEFAULT_MAX_ITER, DEFAULT_OSD_ORDER, BpOsdGroup, ILPDecoder, MWPMDecoder, SingleBp,
                       mwpm_applicability)
from .gf2 import SyndromeSolver
from .stats import wilson

N_SEEDS = 3


@dataclass
class Sector:
    """One independent decoding problem per shot: syndromes S = H e, true logical flips O = L e."""
    H: np.ndarray
    L: np.ndarray
    priors: np.ndarray
    S: np.ndarray
    O: np.ndarray
    Hs: csr_matrix = field(init=False)
    Ls: csr_matrix = field(init=False)
    w: np.ndarray = field(init=False)

    def __post_init__(self):
        self.Hs = csr_matrix(self.H.astype(np.int32))
        self.Ls = csr_matrix(self.L.astype(np.int32))
        self.w = np.log((1.0 - self.priors) / self.priors)


def instance_seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


def interleave(chunks: list[np.ndarray]) -> np.ndarray:
    N = sum(len(c) for c in chunks)
    out = np.empty((N,) + chunks[0].shape[1:], dtype=chunks[0].dtype)
    for k, c in enumerate(chunks):
        out[k::len(chunks)] = c
    return out


def seed_shot_counts(N: int, n_seeds: int = N_SEEDS) -> list[int]:
    return [len(range(k, N, n_seeds)) for k in range(n_seeds)]


def summarize(fail: np.ndarray, **extra) -> dict:
    fail = np.asarray(fail, bool)
    n = int(fail.size)
    k = int(fail.sum())
    ler, lo, hi = wilson(k, n)
    seeds = np.arange(n) % N_SEEDS
    per_seed = [float(fail[seeds == s].mean()) if np.any(seeds == s) else float("nan") for s in range(N_SEEDS)]
    out = {"shots": n, "failures": k, "ler": ler, "ci_lo": lo, "ci_hi": hi,
           "ler_seed_mean": float(np.nanmean(per_seed)),
           "ler_seed_std": float(np.nanstd(per_seed, ddof=1)) if n >= N_SEEDS else float("nan"),
           "ler_per_seed": per_seed}
    out.update(extra)
    return out


# ----------------------------------------------------------------------------------------------
# per-shot sequential decoding with a syndrome cache (decoders are deterministic)
# ----------------------------------------------------------------------------------------------

def _score(sec: Sector, s: np.ndarray, e: np.ndarray):
    """(predicted logical flips, weight or nan if e does not reproduce the syndrome)."""
    ei = e.astype(np.int32)
    valid = np.array_equal((sec.Hs @ ei) % 2, s)
    pred = ((sec.Ls @ ei) % 2).astype(np.uint8)
    return pred, (float(sec.w @ e) if valid else float("nan"))


def run_sequential(sectors: list[Sector], factory, members: tuple, cap: int, target: int, budget_s: float):
    """factory(sector) -> callable(s) returning ({member: correction}, flags dict)."""
    N = sectors[0].S.shape[0]
    n_cap = min(cap, N)
    decs = [factory(sec) for sec in sectors]
    caches = [dict() for _ in sectors]
    k_tot = sum(sec.O.shape[1] for sec in sectors)
    fail = {m: np.zeros(n_cap, bool) for m in members}
    weight = {m: np.zeros(n_cap) for m in members}
    pred = {m: np.zeros((n_cap, k_tot), np.uint8) for m in members}
    flag_counts: dict[str, int] = {}
    n_solves = 0
    fails_so_far = {m: 0 for m in members}
    t0 = time.perf_counter()
    stop, n_done = "cap", n_cap
    for i in range(n_cap):
        off = 0
        for si, sec in enumerate(sectors):
            s = sec.S[i]
            key = s.tobytes()
            r = caches[si].get(key)
            if r is None:
                outs, flags = decs[si](s)
                r = ({m: _score(sec, s, outs[m]) for m in members}, flags)
                caches[si][key] = r
                n_solves += 1
            scored, flags = r
            k = sec.O.shape[1]
            for m in members:
                pr, wt = scored[m]
                pred[m][i, off:off + k] = pr
                weight[m][i] = (0.0 if si == 0 else weight[m][i]) + wt
                if np.any(pr != sec.O[i]):
                    fail[m][i] = True
            for f, v in flags.items():
                if v:
                    flag_counts[f"{f}_sector{si}"] = flag_counts.get(f"{f}_sector{si}", 0) + 1
            off += k
        for m in members:
            fails_so_far[m] += int(fail[m][i])
        if min(fails_so_far.values()) >= target:
            stop, n_done = "failures", i + 1
            break
        if time.perf_counter() - t0 > budget_s:
            stop, n_done = "time_budget", i + 1
            break
    elapsed = time.perf_counter() - t0
    rec = {m: {"fail": fail[m][:n_done], "weight": weight[m][:n_done], "pred": pred[m][:n_done]} for m in members}
    info = {"stop": stop, "shots": n_done, "unique_decodes": n_solves, "wall_s": round(elapsed, 3),
            "flags": {f: c / n_done for f, c in flag_counts.items()}}
    return rec, info


def _bp_group_factory(max_iter, osd_order):
    def factory(sec: Sector):
        g = BpOsdGroup(sec.H, sec.priors, max_iter=max_iter, osd_order=osd_order)

        def dec(s):
            outs, conv = g.decode(s)
            return outs, {"bp_converged": conv}
        return dec
    return factory


def _bp_ps_factory(max_iter):
    def factory(sec: Sector):
        b = SingleBp(sec.H, sec.priors, "bp_ps", max_iter=max_iter)

        def dec(s):
            if not s.any():
                return {"bp_ps": np.zeros(sec.H.shape[1], np.uint8)}, {"bp_converged": True}
            e = b.decode(s)
            return {"bp_ps": e}, {"bp_converged": b.converged}
        return dec
    return factory


def _ilp_factory(time_limit):
    def factory(sec: Sector):
        ilp = ILPDecoder(sec.H, sec.w, time_limit=time_limit)

        def dec(s):
            e, _, status = ilp.decode(s)
            return {"ilp": e}, {"ilp_time_limit": status == "time_limit", "ilp_failed": status == "failed"}
        return dec
    return factory


# ----------------------------------------------------------------------------------------------
# gap to the exact minimum-weight (ILP) decoder, on the common prefix of shots
# ----------------------------------------------------------------------------------------------

def gap_vs_ilp(rec: dict, members: list[str]) -> dict:
    ilp = rec["ilp"]
    out = {}
    for m in members:
        if m not in rec:
            continue
        n = min(len(ilp["fail"]), len(rec[m]["fail"]))
        if n == 0:
            continue
        fm, fi = rec[m]["fail"][:n], ilp["fail"][:n]
        diff = fm.astype(float) - fi.astype(float)
        se = float(diff.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        g = {"shots": int(n), "ler": float(fm.mean()), "ler_ilp": float(fi.mean()),
             "ler_gap": float(diff.mean()), "ler_gap_ci": [float(diff.mean() - 1.96 * se), float(diff.mean() + 1.96 * se)],
             "n_fail_decoder_only": int((fm & ~fi).sum()), "n_fail_ilp_only": int((~fm & fi).sum()),
             "frac_prediction_differs": float(np.any(rec[m]["pred"][:n] != ilp["pred"][:n], axis=1).mean())}
        if "weight" in rec[m]:
            Wm, Wi = rec[m]["weight"][:n], ilp["weight"][:n]
            valid = ~np.isnan(Wm)
            tol = 1e-6 * np.maximum(1.0, np.abs(Wi))
            above = valid & (Wm > Wi + tol)
            below = valid & (Wm < Wi - tol)
            g.update({"frac_invalid_correction": float((~valid).mean()),
                      "frac_weight_above_optimum": float(above.mean()),
                      "frac_weight_below_optimum": float(below.mean()),
                      "mean_excess_weight_when_above": float((Wm - Wi)[above].mean()) if above.any() else 0.0})
        out[m] = g
    return out


PAIRS = [("bposd_cs", "mwpm_corr"), ("bposd_cs", "mwpm"), ("mwpm_corr", "mwpm"), ("bposd_cs", "bposd0"),
         ("bposd_cs", "bp_ps"), ("bp_ps", "bp_ms"), ("ilp", "mwpm"), ("ilp", "mwpm_corr"), ("ilp", "bposd_cs")]


def paired_comparisons(rec: dict, pairs=PAIRS) -> dict:
    """Paired comparison of two decoders on their common prefix of identical shots: discordant
    counts, LER difference with a normal-approximation 95 % CI, exact McNemar (binomial) p-value."""
    from scipy.stats import binomtest
    out = {}
    for a, b in pairs:
        if a not in rec or b not in rec:
            continue
        n = min(len(rec[a]["fail"]), len(rec[b]["fail"]))
        if n < 2:
            continue
        fa, fb = rec[a]["fail"][:n], rec[b]["fail"][:n]
        a_only, b_only = int((fa & ~fb).sum()), int((~fa & fb).sum())
        diff = fa.astype(float) - fb.astype(float)
        se = float(diff.std(ddof=1) / np.sqrt(n))
        pval = float(binomtest(a_only, a_only + b_only, 0.5).pvalue) if a_only + b_only else 1.0
        out[f"{a} vs {b}"] = {"shots": int(n), "fail_a": int(fa.sum()), "fail_b": int(fb.sum()), "a_only": a_only,
                              "b_only": b_only, "ler_diff": float(diff.mean()),
                              "ci": [float(diff.mean() - 1.96 * se), float(diff.mean() + 1.96 * se)], "mcnemar_p": pval}
    return out


# ----------------------------------------------------------------------------------------------
# timing pass: each decoder on its own, per shot, no cache, same first shots
# ----------------------------------------------------------------------------------------------

def time_decoders(sectors: list[Sector], n_max: int, t_max: float, mwpms: dict | None = None,
                  ilp_n_max: int = 0, ilp_time_limit: float = 10.0, max_iter: int = DEFAULT_MAX_ITER,
                  osd_order: int = DEFAULT_OSD_ORDER) -> dict:
    res = {}
    N = sectors[0].S.shape[0]
    for name, mwpm in (mwpms or {}).items():
        S = sectors[0].S
        t = time.perf_counter()
        mwpm.decode_batch(S)
        res[name] = {"us_per_shot": 1e6 * (time.perf_counter() - t) / N, "shots": N, "api": "decode_batch"}
        n1 = min(n_max, N)
        t = time.perf_counter()
        for i in range(n1):
            mwpm.decode_one(S[i])
        res[f"{name}_single_call"] = {"us_per_shot": 1e6 * (time.perf_counter() - t) / n1, "shots": n1, "api": "decode"}
    for kind in ("bp_ms", "bp_ps", "bposd0", "bposd_cs"):
        decs = [SingleBp(sec.H, sec.priors, kind, max_iter=max_iter, osd_order=osd_order) for sec in sectors]
        for i in range(min(20, N)):                     # warm-up (allocations, caches), not timed
            for d, sec in zip(decs, sectors):
                d.decode(sec.S[N - 1 - i])
        n = 0
        t = time.perf_counter()
        while n < min(n_max, N) and (time.perf_counter() - t) < t_max:
            for d, sec in zip(decs, sectors):
                d.decode(sec.S[n])
            n += 1
        res[kind] = {"us_per_shot": 1e6 * (time.perf_counter() - t) / max(n, 1), "shots": n, "api": "decode (per shot)"}
    # per-call overhead of the ldpc Python binding on an all-zero syndrome (returns immediately)
    d0 = SingleBp(sectors[0].H, sectors[0].priors, "bposd_cs", max_iter=max_iter, osd_order=osd_order)
    z = np.zeros(sectors[0].H.shape[0], np.uint8)
    t = time.perf_counter()
    for _ in range(200):
        d0.decode(z)
    res["ldpc_call_overhead_us"] = 1e6 * (time.perf_counter() - t) / 200
    if ilp_n_max:
        ilps = [ILPDecoder(sec.H, sec.w, time_limit=ilp_time_limit) for sec in sectors]
        n = 0
        t = time.perf_counter()
        while n < min(ilp_n_max, N) and (time.perf_counter() - t) < max(t_max, 5.0):
            for d, sec in zip(ilps, sectors):
                d.decode(sec.S[n])
            n += 1
        res["ilp"] = {"us_per_shot": 1e6 * (time.perf_counter() - t) / max(n, 1), "shots": n, "api": "scipy milp (HiGHS)"}
    return res


# ----------------------------------------------------------------------------------------------
# one grid point
# ----------------------------------------------------------------------------------------------

def evaluate_point(sectors: list[Sector], cfg: dict, key: str, mwpms: dict | None, run_ilp: bool) -> dict:
    N = sectors[0].S.shape[0]
    t_point = time.perf_counter()
    dec: dict[str, dict] = {}
    rec: dict[str, dict] = {}

    fail_none = np.zeros(N, bool)
    for sec in sectors:
        fail_none |= sec.O.any(axis=1)
    dec["none"] = summarize(fail_none)

    rng = np.random.default_rng(instance_seed(key, "random-correction"))
    n_rand = min(N, cfg.get("random_shots", 5000))
    fail_rand = np.zeros(n_rand, bool)
    for sec in sectors:
        solver = SyndromeSolver(sec.H)
        for a in range(0, n_rand, 1000):
            b = min(a + 1000, n_rand)
            E = solver.random_solutions(sec.S[a:b], rng)
            pr = ((E.astype(np.float32) @ sec.L.T.astype(np.float32)) % 2).astype(np.uint8)
            fail_rand[a:b] |= np.any(pr != sec.O[a:b], axis=1)
    dec["random"] = summarize(fail_rand)

    for name, mwpm in (mwpms or {}).items():
        pr = mwpm.decode_batch(sectors[0].S)
        f = np.any(pr != sectors[0].O, axis=1)
        dec[name] = summarize(f)
        rec[name] = {"fail": f, "pred": pr}

    target, budget = cfg["target_failures"], cfg["budget_s"]
    r, info = run_sequential(sectors, _bp_group_factory(cfg["max_iter"], cfg["osd_order"]), BpOsdGroup.members,
                             cfg["cap_bp"], target, budget)
    conv = np.mean([v for f, v in info["flags"].items() if f.startswith("bp_converged")]) if info["flags"] else 1.0
    for m in BpOsdGroup.members:
        dec[m] = summarize(r[m]["fail"], stop=info["stop"], group="bp_ms+osd (one BP run)")
        dec[m]["frac_invalid_correction"] = float(np.isnan(r[m]["weight"]).mean())
    dec["bp_ms"]["bp_converged_frac"] = float(conv)
    rec.update(r)
    groups = {"bp_osd": info}

    r, info = run_sequential(sectors, _bp_ps_factory(cfg["max_iter"]), ("bp_ps",), cfg["cap_ps"], target, budget)
    dec["bp_ps"] = summarize(r["bp_ps"]["fail"], stop=info["stop"],
                             frac_invalid_correction=float(np.isnan(r["bp_ps"]["weight"]).mean()))
    dec["bp_ps"]["bp_converged_frac"] = float(np.mean([v for f, v in info["flags"].items()])) if info["flags"] else 1.0
    rec.update(r)
    groups["bp_ps"] = info

    gap = None
    if run_ilp:
        r, info = run_sequential(sectors, _ilp_factory(cfg["ilp_time_limit"]), ("ilp",), cfg["cap_ilp"], target, budget)
        dec["ilp"] = summarize(r["ilp"]["fail"], stop=info["stop"])
        rec.update(r)
        groups["ilp"] = info
        gap = gap_vs_ilp(rec, ["mwpm", "mwpm_corr", "bp_ms", "bposd0", "bposd_cs", "bp_ps"])

    paired = paired_comparisons(rec)
    timing = time_decoders(sectors, cfg["time_n"], cfg["time_t"], mwpms=mwpms,
                           ilp_n_max=cfg["time_ilp_n"] if run_ilp else 0, ilp_time_limit=cfg["ilp_time_limit"],
                           max_iter=cfg["max_iter"], osd_order=cfg["osd_order"])
    return {"decoders": dec, "groups": groups, "gap_to_ilp": gap, "paired": paired, "timing": timing,
            "point_wall_s": round(time.perf_counter() - t_point, 2)}


def circuit_point(family: str, d: int, p: float, cfg: dict, base_seed: int) -> dict:
    circuit = make_circuit(d, p, family=family)
    dm = dem_to_matrices(circuit.detector_error_model(decompose_errors=False))
    N = cfg["shots"]
    dets, obss = [], []
    for k, nk in enumerate(seed_shot_counts(N)):
        det, obs = sample_detectors(circuit, nk, instance_seed(base_seed, family, d, p, k))
        dets.append(det)
        obss.append(obs)
    S, O = interleave(dets), interleave(obss)
    sec = Sector(dm.H, dm.L, dm.priors, S, O)
    mwpms = {"mwpm": MWPMDecoder(circuit), "mwpm_corr": MWPMDecoder(circuit, correlated=True)}
    mwpm = mwpms["mwpm"]
    out = evaluate_point([sec], cfg, f"{base_seed}|{family}|{d}|{p}", mwpms, run_ilp=d in cfg.get("ilp_ds", []))
    out["problem"] = {"n_detectors": int(dm.H.shape[0]), "n_mechanisms": int(dm.H.shape[1]),
                      "n_hyperedges": dm.n_hyperedges, "n_observables": int(dm.L.shape[0]),
                      "mwpm_graph_edges": int(mwpm.matching.num_edges)}
    return out


def code_capacity_point(code: CSSCode, p: float, cfg: dict, base_seed: int) -> dict:
    N = cfg["shots"]
    parts = [sample_code_capacity(code, p, nk, instance_seed(base_seed, code.name, p, k))
             for k, nk in enumerate(seed_shot_counts(N))]
    (sX, oX) = (interleave([q[0][0] for q in parts]), interleave([q[0][1] for q in parts]))
    (sZ, oZ) = (interleave([q[1][0] for q in parts]), interleave([q[1][1] for q in parts]))
    pri = np.full(code.n, p)
    sectors = [Sector(code.HZ, code.LZ, pri, sX, oX), Sector(code.HX, code.LX, pri, sZ, oZ)]
    out = evaluate_point(sectors, cfg, f"{base_seed}|{code.name}|{p}", None, run_ilp=code.name in cfg.get("ilp_codes", []))
    out["problem"] = {"n": code.n, "k": code.k, "d_claimed": code.d_claimed, "checks_per_type": int(code.HX.shape[0]),
                      "mwpm": mwpm_applicability(code.HZ)}
    return out


# ----------------------------------------------------------------------------------------------
# side studies
# ----------------------------------------------------------------------------------------------

def bp_iteration_ablation(sectors: list[Sector], iters: list[int], n_shots: int, osd_order: int) -> dict:
    """Same shots, BP+OSD group at several BP iteration budgets; LER per member and time per shot."""
    out = {}
    for it in iters:
        fac = _bp_group_factory(it, osd_order)
        decs = [fac(sec) for sec in sectors]
        fails = {m: 0 for m in BpOsdGroup.members}
        n = min(n_shots, sectors[0].S.shape[0])
        t = time.perf_counter()
        for i in range(n):
            f_i = {m: False for m in BpOsdGroup.members}
            for dd, sec in zip(decs, sectors):
                outs, _ = dd(sec.S[i])
                for m in BpOsdGroup.members:
                    pr = ((sec.Ls @ outs[m].astype(np.int32)) % 2)
                    f_i[m] |= bool(np.any(pr != sec.O[i]))
            for m in BpOsdGroup.members:
                fails[m] += f_i[m]
        el = time.perf_counter() - t
        out[str(it)] = {"shots": n, "us_per_shot_group": 1e6 * el / n,
                        **{m: {"failures": fails[m], "ler": fails[m] / n, "ci": list(wilson(fails[m], n)[1:])}
                           for m in BpOsdGroup.members}}
    return out


def circuit_sectors(family: str, d: int, p: float, shots: int, seed: int) -> tuple[list[Sector], dict]:
    circuit = make_circuit(d, p, family=family)
    dm = dem_to_matrices(circuit.detector_error_model(decompose_errors=False))
    S, O = sample_detectors(circuit, shots, seed)
    return [Sector(dm.H, dm.L, dm.priors, S, O)], {"mwpm": MWPMDecoder(circuit),
                                                   "mwpm_corr": MWPMDecoder(circuit, correlated=True)}


def ilp_size_probe(sectors: list[Sector], n_solves: int, time_limit: float) -> dict:
    """Time exact ILP decoding on the first `n_solves` non-trivial syndromes (per sector 0)."""
    sec = sectors[0]
    ilp = ILPDecoder(sec.H, sec.w, time_limit=time_limit)
    times, statuses = [], []
    for s in sec.S:
        if not s.any():
            continue
        t = time.perf_counter()
        _, _, st = ilp.decode(s)
        times.append(time.perf_counter() - t)
        statuses.append(st)
        if len(times) >= n_solves:
            break
    return {"n_vars": int(sec.H.shape[1] + sec.H.shape[0]), "n_constraints": int(sec.H.shape[0]),
            "solves": len(times), "mean_s": float(np.mean(times)) if times else None,
            "median_s": float(np.median(times)) if times else None, "max_s": float(np.max(times)) if times else None,
            "time_limit_s": time_limit, "n_time_limit_hits": int(sum(s == "time_limit" for s in statuses))}


def css_distance_ilp(code: CSSCode, logicals: list[int], time_limit: float) -> dict:
    """d_X = min |x| s.t. H_Z x = 0, L_Z[j] . x = 1 (some j): one ILP per Z logical."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import hstack, identity
    res = []
    t_all = time.perf_counter()
    for j in logicals:
        Hc = np.vstack([code.HZ, code.LZ[j][None, :]])
        rhs = np.zeros(Hc.shape[0])
        rhs[-1] = 1
        m = Hc.shape[0]
        A = hstack([csr_matrix(Hc.astype(float)), -2.0 * identity(m, format="csr")]).tocsr()
        ub = np.concatenate([np.ones(code.n), np.floor(Hc.sum(1) / 2.0)])
        t = time.perf_counter()
        r = milp(np.concatenate([np.ones(code.n), np.zeros(m)]), constraints=LinearConstraint(A, rhs, rhs),
                 integrality=np.ones(code.n + m), bounds=Bounds(np.zeros(code.n + m), ub),
                 options={"time_limit": time_limit, "disp": False})
        lb = getattr(r, "mip_dual_bound", None)
        res.append({"logical": j, "weight": None if r.x is None else int(round(r.fun)), "proven_optimal": r.status == 0,
                    "dual_bound": None if lb is None else float(lb), "seconds": round(time.perf_counter() - t, 2)})
    ws = [x["weight"] for x in res if x["weight"] is not None]
    return {"code": code.name, "d_claimed": code.d_claimed, "per_logical": res,
            "min_weight_found": min(ws) if ws else None,
            "all_proven": all(x["proven_optimal"] for x in res), "n_logicals_checked": len(res),
            "k": code.k, "seconds": round(time.perf_counter() - t_all, 2)}


BP_VARIANTS = {
    "min-sum 0.625, parallel (main arm)": dict(bp_method="minimum_sum", ms_scaling_factor=0.625, schedule="parallel"),
    "min-sum 1.0, parallel": dict(bp_method="minimum_sum", ms_scaling_factor=1.0, schedule="parallel"),
    "product-sum, parallel": dict(bp_method="product_sum", schedule="parallel"),
    "min-sum 0.625, serial": dict(bp_method="minimum_sum", ms_scaling_factor=0.625, schedule="serial"),
}


def bp_variant_study(sectors: list[Sector], n_shots: int, mwpms: dict | None = None, ilp_ref: bool = False,
                     max_iter: int = DEFAULT_MAX_ITER, osd_order: int = DEFAULT_OSD_ORDER) -> dict:
    """BP+OSD-CS with different BP flavours on the same shots (syndrome cache; deterministic decoders).

    With `ilp_ref`, also counts shots where BP *converged* (so OSD was skipped) to a syndrome-valid
    correction heavier than the ILP optimum -- the failure mode that makes BP+OSD lose to MWPM at
    low p with min-sum scaling 0.625."""
    from ldpc import BpOsdDecoder
    from scipy.sparse import csc_matrix
    n = min(n_shots, sectors[0].S.shape[0])
    out = {"shots": n}
    for name, mwpm in (mwpms or {}).items():
        f = np.any(mwpm.decode_batch(sectors[0].S[:n]) != sectors[0].O[:n], axis=1)
        out[name] = {"failures": int(f.sum()), "ler": float(f.mean()), "ci": list(wilson(int(f.sum()), n)[1:])}
    ilps = [ILPDecoder(sec.H, sec.w) for sec in sectors] if ilp_ref else None
    ilp_cache = [dict() for _ in sectors]
    for name, kw in BP_VARIANTS.items():
        decs = [BpOsdDecoder(csc_matrix(sec.H), error_channel=list(map(float, sec.priors)), max_iter=max_iter,
                             osd_method="osd_cs", osd_order=osd_order, **kw) for sec in sectors]
        caches = [dict() for _ in sectors]
        fails = conv_heavy = conv_heavy_fail = 0
        t = time.perf_counter()
        for i in range(n):
            f_i = False
            for si, (dd, sec) in enumerate(zip(decs, sectors)):
                s = sec.S[i]
                if not s.any():
                    f_i |= bool(np.any(sec.O[i]))
                    continue
                key = s.tobytes()
                if key not in caches[si]:
                    e = np.asarray(dd.decode(s), dtype=np.uint8)
                    pr = (sec.Ls @ e.astype(np.int32)) % 2
                    heavy = False
                    if ilp_ref and dd.converge:
                        if key not in ilp_cache[si]:
                            ilp_cache[si][key] = ilps[si].decode(s)[1]
                        heavy = float(sec.w @ e) > ilp_cache[si][key] + 1e-6 * max(1.0, ilp_cache[si][key])
                    caches[si][key] = (pr, heavy)
                pr, heavy = caches[si][key]
                fs = bool(np.any(pr != sec.O[i]))
                f_i |= fs
                conv_heavy += heavy
                conv_heavy_fail += heavy and fs
            fails += f_i
        out[name] = {"failures": int(fails), "ler": fails / n, "ci": list(wilson(int(fails), n)[1:]),
                     "wall_s_with_cache": round(time.perf_counter() - t, 2)}
        if ilp_ref:
            out[name].update({"frac_bp_converged_heavier_than_optimum": conv_heavy / n,
                              "n_failures_from_converged_heavy": int(conv_heavy_fail)})
    return out
