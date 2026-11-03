"""Success probability per sample, time / evaluations to solution at 99 % confidence, bootstrap CIs and scaling fits."""
from __future__ import annotations
import numpy as np
from qcore.stats import bootstrap_ci

LN100 = np.log(100.0)


def r99(p: float) -> float:
    """Samples needed for 99 % probability of at least one success."""
    if p >= 0.99:
        return 1.0
    if p <= 0:
        return float("inf")
    return float(np.log(0.01) / np.log1p(-p))


def r99_lower_bound(n_samples: int) -> float:
    """With 0 successes in n samples, p < 3/n at 95 % (rule of three) -> R99 > r99(3/n)."""
    return r99(min(0.99, 3.0 / max(n_samples, 1)))


def summarise_arm(k: int, n: int, evals_per_sample: float, time_per_sample: float) -> dict:
    p = k / n if n else 0.0
    out = {"k": int(k), "n": int(n), "p": p, "censored": k == 0, "evals_per_sample": float(evals_per_sample),
           "time_per_sample_s": float(time_per_sample)}
    R = r99(p) if k > 0 else r99_lower_bound(n)
    out["R99"] = R
    out["E99"] = R * max(evals_per_sample, 1.0)
    out["TTS99_s"] = R * time_per_sample
    return out


def ci(values, stat=np.median, seed: int = 0) -> dict:
    v = [x for x in values if x is not None and np.isfinite(x)]
    if not v:
        return {"stat": None, "lo": None, "hi": None, "n": 0}
    if len(v) == 1:
        return {"stat": float(v[0]), "lo": float(v[0]), "hi": float(v[0]), "n": 1}
    m, lo, hi = bootstrap_ci(np.asarray(v, float), stat=stat, seed=seed)
    return {"stat": m, "lo": lo, "hi": hi, "n": len(v)}


def fit_exponent(ns, logs_by_n: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """Least-squares slope of median log2(cost) vs n; CI by resampling instances within every size."""
    ns = [n for n in ns if n in logs_by_n and len(logs_by_n[n]) > 0]
    if len(ns) < 3:
        return {"alpha": None, "lo": None, "hi": None, "sizes": ns}
    x = np.array(ns, float)
    y = np.array([np.median(logs_by_n[n]) for n in ns])
    a = float(np.polyfit(x, y, 1)[0])
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        yb = [np.median(rng.choice(logs_by_n[n], size=len(logs_by_n[n]), replace=True)) for n in ns]
        boots.append(np.polyfit(x, yb, 1)[0])
    return {"alpha": a, "lo": float(np.quantile(boots, 0.025)), "hi": float(np.quantile(boots, 0.975)),
            "sizes": [int(n) for n in ns], "intercept": float(np.polyfit(x, y, 1)[1])}
