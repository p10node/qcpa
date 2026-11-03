"""Per-instance benchmark arms (adaptive sample counts, equal-evaluation bookkeeping)."""
from __future__ import annotations
import numpy as np

from . import solvers
from .audit import factor_distance
from .data import h32
from .metrics import summarise_arm

VARIANTS = {                      # name -> build kwargs
    "direct": dict(elim=False, block=None),
    "table": dict(elim=False, block=1),
    "table+elim": dict(elim=True, block=1),
    "block2+elim": dict(elim=True, block=2),
    "direct+elim": dict(elim=True, block=None),
    "table+elim+sym": dict(elim=True, block=1, sym_break=True),
}


def n_solutions(enc) -> int:
    """Number of (p, q) assignments of the live p / q bits that decode to a factorisation (1, or 2 with the swap)."""
    pairs = {(enc.sp.p, enc.sp.q)}
    if enc.sp.bp == enc.sp.bq:
        pairs.add((enc.sp.q, enc.sp.p))
    k = 0
    for p, q in pairs:
        x = enc.assignment_for(p, q)
        pd, qd = enc.decode(x)
        k += int(pd[0] == p and qd[0] == q)
    return k


def solved_outright(enc) -> bool:
    """Preprocessing leaves nothing to search: every assignment of the live p / q bits decodes to the factors
    (no variables at all, or a single bit that only encodes the p <-> q swap)."""
    n_pq = sum(k in "pq" for k in enc.kinds)
    return enc.n_vars == 0 or n_solutions(enc) == 2 ** n_pq


def uniform_arm(enc, draws: int, seed: int) -> dict:
    """Uniform bitstrings through the same decoder (empirical) + the exact per-guess probability."""
    n_pq = sum(k in "pq" for k in enc.kinds)
    p_exact = n_solutions(enc) / float(2 ** n_pq)
    X = solvers.uniform(enc.n_vars, draws, seed)
    pd, qd = enc.decode(X)
    raw = (pd * qd) == enc.sp.N
    rep = (pd == enc.sp.p) | (pd == enc.sp.q) | (qd == enc.sp.p) | (qd == enc.sp.q)
    out = summarise_arm(int(raw.sum()), draws, 1.0, 0.0)
    out.update({"p_exact": p_exact, "live_pq_bits": int(n_pq), "p_repaired": float(rep.mean()),
                "mean_distance": float(factor_distance(enc.sp, pd, qd).mean())})
    # exact (not sampled) cost to solution of uniform guessing, one evaluation per guess
    from .metrics import r99
    out["R99_exact"] = r99(p_exact); out["E99_exact"] = out["R99_exact"]
    return out


def _score(enc, X):
    pd, qd = enc.decode(X)
    raw = (pd * qd) == enc.sp.N
    rep = (pd == enc.sp.p) | (pd == enc.sp.q) | (qd == enc.sp.p) | (qd == enc.sp.q)
    dist = factor_distance(enc.sp, pd, qd)
    return raw, rep, dist


def adaptive(enc, sample_fn, chunk: int, max_samples: int, stop_k: int, seed: int) -> dict:
    """Draw chunks from sample_fn(chunk, seed_i) until stop_k successes or max_samples. An instance that
    preprocessing solved (no variables left) is a success with zero evaluations."""
    if enc.n_vars == 0:
        out = summarise_arm(1, 1, 0.0, 0.0)
        out.update({"p_repaired": 1.0, "time_s": 0.0, "fail_mean_distance": None, "fail_frac_distance_le1": None,
                    "trivial": True})
        return out
    k = rep = n = 0; t = 0.0; evals = None; dist_fail = []; extra = {}
    i = 0
    while n < max_samples and k < stop_k:
        m = min(chunk, max_samples - n)
        r = sample_fn(m, h32(seed, i)); i += 1
        raw, rp, dist = _score(enc, r["samples"])
        k += int(raw.sum()); rep += int(rp.sum()); n += len(raw); t += r["time_s"]
        evals = r["evals_per_sample"]
        if (~raw).any():
            dist_fail.append(dist[~raw][:2000])
        for key in ("steps",):
            if key in r:
                extra.setdefault(key, []).append(float(np.mean(r[key])))
    out = summarise_arm(k, n, evals if evals is not None else 0.0, t / max(n, 1))
    out["p_repaired"] = rep / max(n, 1)
    out["time_s"] = t
    df = np.concatenate(dist_fail) if dist_fail else np.array([])
    out["fail_mean_distance"] = float(df.mean()) if df.size else None
    out["fail_frac_distance_le1"] = float((df <= 1).mean()) if df.size else None
    if "steps" in extra:
        out["mean_steps"] = float(np.mean(extra["steps"]))
    return out


def sa_arm(enc, sweeps: int, budget_sweeps: int, stop_k: int, seed: int, chunk_reads: int | None = None) -> dict:
    max_reads = max(1, budget_sweeps // sweeps)
    chunk = chunk_reads or max(16, min(max_reads, max(64, 2 ** 16 // sweeps)))
    return adaptive(enc, lambda m, s: solvers.sa_neal(enc.qubo, m, sweeps, s), chunk, max_reads, stop_k, seed)


def ls_arm(enc, max_restarts: int, stop_k: int, seed: int, chunk: int = 4096) -> dict:
    return adaptive(enc, lambda m, s: solvers.rr_local_search(enc.qubo, m, s), chunk, max_restarts, stop_k, seed)


def dsb_arm(enc, trajectories: int, steps: int, rounds: int, stop_k: int, seed: int) -> dict:
    return adaptive(enc, lambda m, s: solvers.dsb(enc.qubo, m, steps, s), trajectories, trajectories * rounds, stop_k, seed)


def sqa_arm(enc, reads: int, P: int, T: float, steps: int, rounds: int, stop_k: int, seed: int) -> dict:
    return adaptive(enc, lambda m, s: solvers.sqa(enc.qubo, m, P, T, steps, s), reads, reads * rounds, stop_k, seed)
