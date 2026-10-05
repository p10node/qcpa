"""Synthetic HDFS-style log-session generator + a documented, non-invoked Loghub loader stub.

A *session* (an HDFS block id, a BGL job) is a sequence of log-template events drawn from a
vocabulary of 30 templates ``E1..E30``.  Benign sessions come from a hidden Markov process over
seven lifecycle phases (allocate, write, replicate, verify, read, delete, close) with three
workload profiles.  Anomalous sessions are benign sessions with one of five injected failure
patterns.  The tabular feature vector of a session is 30 event counts + 5 derived features.

No network access, no file I/O at import time.  The real-data path (`load_loghub_hdfs`) is a
documented stub that is never called by ``run.py``.

References
----------
He, Zhu, He, Lyu, *Loghub: A Large Collection of System Log Datasets*, arXiv:2008.06448.
Du, Li, Zheng, Srikumar, *DeepLog*, CCS 2017 (HDFS block sessions, template sequences).
Xu et al., *Detecting large-scale system problems by mining console logs*, SOSP 2009 (HDFS).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "N_TEMPLATES", "PHASES", "PROFILES", "ANOMALY_TYPES", "FEATURE_NAMES",
    "SessionConfig", "generate_dataset", "Dataset", "minmax_fit", "minmax_apply",
    "load_loghub_hdfs",
]

# ---------------------------------------------------------------------------------------
# vocabulary
# ---------------------------------------------------------------------------------------
N_TEMPLATES = 30                      # E1 .. E30 (1-indexed in names, 0-indexed internally)

PHASES = ("allocate", "write", "replicate", "verify", "read", "delete", "close")

#: templates each phase can emit (0-indexed).  E19..E24 are phase-independent background
#: templates (heartbeat / metrics / gc).  E25..E30 are failure templates that a benign
#: process never emits.
PHASE_TEMPLATES: dict[str, tuple[int, ...]] = {
    "allocate":  (0, 1, 2),
    "write":     (3, 4, 5),
    "replicate": (6, 7, 8),
    "verify":    (9, 10),
    "read":      (11, 12, 13),
    "delete":    (14, 15),
    "close":     (16, 17),
}
BACKGROUND_TEMPLATES = (18, 19, 20, 21, 22, 23)
FAILURE_TEMPLATES = {
    "exception": 24, "retry": 25, "missing_replica": 26,
    "timeout": 27, "checksum": 28, "abort": 29,
}
P_BACKGROUND = 0.12                   # probability that an event is a background template

#: mean event duration (log-normal mu, in log-seconds) per phase, sigma = 0.6
PHASE_LOG_DURATION = {
    "allocate": -1.2, "write": 0.2, "replicate": 0.6, "verify": -0.4,
    "read": -0.1, "delete": -0.9, "close": -1.5,
}

# ---------------------------------------------------------------------------------------
# workload profiles: transition matrices over PHASES, and session-length means
# ---------------------------------------------------------------------------------------
def _row(d: dict[str, float]) -> np.ndarray:
    v = np.zeros(len(PHASES))
    for k, p in d.items():
        v[PHASES.index(k)] = p
    return v / v.sum()


def _profile(rows: dict[str, dict[str, float]]) -> np.ndarray:
    return np.stack([_row(rows[p]) for p in PHASES])


#: three workload profiles.  ``ingest`` writes and replicates, ``serve`` reads, ``batch``
#: does a full lifecycle including deletion.  Weights are the population mixture.
PROFILES: dict[str, dict] = {
    "ingest": dict(weight=0.50, length_mean=34.0, trans=_profile({
        "allocate":  {"write": 0.80, "replicate": 0.15, "close": 0.05},
        "write":     {"write": 0.55, "replicate": 0.35, "verify": 0.07, "close": 0.03},
        "replicate": {"write": 0.30, "replicate": 0.40, "verify": 0.25, "close": 0.05},
        "verify":    {"write": 0.25, "replicate": 0.20, "verify": 0.30, "close": 0.25},
        "read":      {"read": 0.40, "write": 0.30, "close": 0.30},
        "delete":    {"close": 1.00},
        "close":     {"close": 0.70, "write": 0.20, "read": 0.10},
    })),
    "serve": dict(weight=0.30, length_mean=26.0, trans=_profile({
        "allocate":  {"read": 0.85, "verify": 0.10, "close": 0.05},
        "write":     {"read": 0.60, "write": 0.25, "close": 0.15},
        "replicate": {"read": 0.60, "verify": 0.30, "close": 0.10},
        "verify":    {"read": 0.65, "verify": 0.20, "close": 0.15},
        "read":      {"read": 0.72, "verify": 0.12, "write": 0.06, "close": 0.10},
        "delete":    {"close": 1.00},
        "close":     {"close": 0.60, "read": 0.40},
    })),
    "batch": dict(weight=0.20, length_mean=48.0, trans=_profile({
        "allocate":  {"write": 0.60, "read": 0.30, "replicate": 0.10},
        "write":     {"write": 0.35, "replicate": 0.25, "read": 0.25, "verify": 0.15},
        "replicate": {"verify": 0.45, "write": 0.25, "read": 0.20, "delete": 0.10},
        "verify":    {"read": 0.35, "delete": 0.25, "write": 0.20, "close": 0.20},
        "read":      {"read": 0.45, "verify": 0.20, "delete": 0.20, "close": 0.15},
        "delete":    {"delete": 0.35, "close": 0.55, "verify": 0.10},
        "close":     {"close": 0.65, "read": 0.20, "delete": 0.15},
    })),
}

#: five injected failure patterns.  ``profile_drift`` and ``truncated`` introduce **no**
#: failure template at all: they are purely distributional anomalies.
ANOMALY_TYPES = ("exception_burst", "retry_storm", "missing_replica", "profile_drift", "truncated")

DERIVED_NAMES = ("len", "uniq", "maxrep", "cnt_entropy", "timespan")
FEATURE_NAMES: tuple[str, ...] = tuple(f"E{i + 1}" for i in range(N_TEMPLATES)) + DERIVED_NAMES
N_FEATURES = len(FEATURE_NAMES)       # 35


# ---------------------------------------------------------------------------------------
# generator
# ---------------------------------------------------------------------------------------
@dataclass
class SessionConfig:
    """Documented generator parameters (everything that is not a hard-coded table above)."""
    length_dispersion: float = 0.35    # sd of the log-normal multiplier on the profile mean
    min_length: int = 8
    max_length: int = 140
    duration_sigma: float = 0.6
    p_background: float = P_BACKGROUND
    # anomaly-specific
    exception_events: tuple[int, int] = (2, 6)      # inclusive-exclusive count of E25 inserted
    retry_events: tuple[int, int] = (5, 14)         # count of E26 inserted
    retry_duplicate: tuple[int, int] = (4, 12)      # extra copies of the modal benign template
    missing_replica_warn_p: float = 0.30            # P(an E27 warning accompanies the deficit)
    drift_mix: float = 0.5                          # blend weight between two profiles
    truncate_frac: tuple[float, float] = (0.25, 0.45)


@dataclass
class Dataset:
    X_train: np.ndarray                 # (n_train, 35) benign
    X_test: np.ndarray                  # (n_test, 35)
    y_test: np.ndarray                  # (n_test,) 0 benign / 1 anomalous
    type_test: np.ndarray               # (n_test,) "benign" or an ANOMALY_TYPES entry
    feature_names: tuple[str, ...] = field(default=FEATURE_NAMES)


def _sample_length(rng, mean: float, cfg: SessionConfig) -> int:
    m = mean * float(np.exp(rng.normal(0.0, cfg.length_dispersion)))
    return int(np.clip(round(m), cfg.min_length, cfg.max_length))


def _emit(rng, phase: str, cfg: SessionConfig) -> int:
    if rng.random() < cfg.p_background:
        return int(rng.choice(BACKGROUND_TEMPLATES))
    return int(rng.choice(PHASE_TEMPLATES[phase]))


def _benign_session(rng, cfg: SessionConfig, trans: np.ndarray, length_mean: float):
    """Return (events, durations) for one benign session."""
    n = _sample_length(rng, length_mean, cfg)
    p = 0                                            # start in "allocate"
    events, durs = [], []
    for _ in range(n):
        ph = PHASES[p]
        events.append(_emit(rng, ph, cfg))
        durs.append(float(np.exp(rng.normal(PHASE_LOG_DURATION[ph], cfg.duration_sigma))))
        p = int(rng.choice(len(PHASES), p=trans[p]))
    return events, durs


def _inject(rng, events, durs, kind: str, cfg: SessionConfig):
    events, durs = list(events), list(durs)
    if kind == "exception_burst":
        k = int(rng.integers(*cfg.exception_events))
        for _ in range(k):
            j = int(rng.integers(0, len(events) + 1))
            events.insert(j, FAILURE_TEMPLATES["exception"]); durs.insert(j, float(np.exp(rng.normal(1.0, 0.6))))
        j = int(rng.integers(0, len(events) + 1))
        events.insert(j, FAILURE_TEMPLATES["abort"]); durs.insert(j, 0.05)
    elif kind == "retry_storm":
        modal = int(np.bincount(events, minlength=N_TEMPLATES).argmax())
        for _ in range(int(rng.integers(*cfg.retry_duplicate))):
            j = int(rng.integers(0, len(events) + 1))
            events.insert(j, modal); durs.insert(j, float(np.exp(rng.normal(0.4, 0.6))))
        for _ in range(int(rng.integers(*cfg.retry_events))):
            j = int(rng.integers(0, len(events) + 1))
            events.insert(j, FAILURE_TEMPLATES["retry"]); durs.insert(j, float(np.exp(rng.normal(0.8, 0.5))))
    elif kind == "missing_replica":
        rep = set(PHASE_TEMPLATES["replicate"])
        keep = [(e, d) for e, d in zip(events, durs) if e not in rep]
        if len(keep) < cfg.min_length:                # never produce a degenerate session
            keep = list(zip(events, durs))[: cfg.min_length]
        events = [e for e, _ in keep]; durs = [d for _, d in keep]
        if rng.random() < cfg.missing_replica_warn_p:
            j = int(rng.integers(0, len(events) + 1))
            events.insert(j, FAILURE_TEMPLATES["missing_replica"]); durs.insert(j, 0.2)
    elif kind == "truncated":
        f = float(rng.uniform(*cfg.truncate_frac))
        n = max(cfg.min_length // 2, int(len(events) * f))
        events, durs = events[:n], durs[:n]
        cl = set(PHASE_TEMPLATES["close"])
        keep = [(e, d) for e, d in zip(events, durs) if e not in cl]
        if keep:
            events = [e for e, _ in keep]; durs = [d for _, d in keep]
    else:
        raise ValueError(kind)
    return events, durs


def _drift_session(rng, cfg: SessionConfig):
    """`profile_drift`: a session generated from a 50/50 blend of two workload profiles.

    No failure template appears; only the phase statistics are off-manifold.
    """
    names = list(PROFILES)
    a, b = rng.choice(len(names), size=2, replace=False)
    ta, tb = PROFILES[names[a]]["trans"], PROFILES[names[b]]["trans"]
    trans = cfg.drift_mix * ta + (1 - cfg.drift_mix) * tb
    trans = trans / trans.sum(axis=1, keepdims=True)
    lm = cfg.drift_mix * PROFILES[names[a]]["length_mean"] + (1 - cfg.drift_mix) * PROFILES[names[b]]["length_mean"]
    return _benign_session(rng, cfg, trans, lm)


def _features(events, durs) -> np.ndarray:
    c = np.bincount(np.asarray(events, dtype=int), minlength=N_TEMPLATES).astype(float)
    tot = c.sum()
    p = c[c > 0] / tot
    ent = float(-(p * np.log(p)).sum())
    return np.concatenate([c, [tot, float((c > 0).sum()), float(c.max()), ent, float(np.sum(durs))]])


def _sample_profile(rng):
    names = list(PROFILES)
    w = np.array([PROFILES[n]["weight"] for n in names]); w = w / w.sum()
    n = names[int(rng.choice(len(names), p=w))]
    return PROFILES[n]["trans"], PROFILES[n]["length_mean"]


def generate_dataset(seed: int = 0, n_train: int = 5000, n_test_benign: int = 2000,
                     n_anom_per_type: int = 60, cfg: SessionConfig | None = None) -> Dataset:
    """Seeded generator.  Anomalies are never seen during fitting (one-class setting)."""
    cfg = cfg or SessionConfig()
    rng = np.random.default_rng(seed)

    def benign_batch(n):
        out = []
        for _ in range(n):
            tr, lm = _sample_profile(rng)
            out.append(_features(*_benign_session(rng, cfg, tr, lm)))
        return np.array(out)

    X_train = benign_batch(n_train)
    Xb = benign_batch(n_test_benign)

    Xa, ta = [], []
    for kind in ANOMALY_TYPES:
        for _ in range(n_anom_per_type):
            if kind == "profile_drift":
                ev, du = _drift_session(rng, cfg)
            else:
                tr, lm = _sample_profile(rng)
                ev, du = _inject(rng, *_benign_session(rng, cfg, tr, lm), kind=kind, cfg=cfg)
            Xa.append(_features(ev, du)); ta.append(kind)

    X_test = np.vstack([Xb, np.array(Xa)])
    y_test = np.concatenate([np.zeros(len(Xb), int), np.ones(len(Xa), int)])
    type_test = np.array(["benign"] * len(Xb) + ta)
    perm = rng.permutation(len(X_test))
    return Dataset(X_train, X_test[perm], y_test[perm], type_test[perm])


# ---------------------------------------------------------------------------------------
# scaling
# ---------------------------------------------------------------------------------------
def minmax_fit(X: np.ndarray, log_counts: bool = True) -> dict:
    """Fit the benign-only preprocessing: optional ``log1p`` on counts, then min-max to [0, 1].

    Event counts are heavy-tailed (a session can repeat one template 40 times), so a raw
    min-max squashes 95 % of the mass into the first 10 % of the interval and the MPS feature
    map ``[cos, sin]`` then sees almost no angular spread.  ``log1p`` is a monotone per-feature
    transform applied identically to every detector, so it does not favour the MPS.
    """
    Z = np.log1p(X) if log_counts else X.astype(float)
    lo, hi = Z.min(axis=0), Z.max(axis=0)
    rng_ = np.where(hi - lo < 1e-12, 1.0, hi - lo)
    return {"log_counts": bool(log_counts), "lo": lo, "rng": rng_}


def minmax_apply(X: np.ndarray, sc: dict) -> np.ndarray:
    Z = np.log1p(X) if sc["log_counts"] else X.astype(float)
    return np.clip((Z - sc["lo"]) / sc["rng"], 0.0, 1.0)


# ---------------------------------------------------------------------------------------
# real-data stub -- documented, never executed by run.py
# ---------------------------------------------------------------------------------------
def load_loghub_hdfs(trace_csv: str | None = None, label_csv: str | None = None):
    """Loader stub for the real Loghub HDFS_1 dataset (He et al., arXiv:2008.06448).

    Not executed by ``run.py`` and performs no network access.  To use it:

    1. Download ``HDFS_1.tar.gz`` from https://zenodo.org/record/3227177 (Loghub) and parse
       ``HDFS.log`` with `logparser` (Drain) to obtain ``HDFS.log_structured.csv``; the
       loglizer preprocessing then produces ``Event_traces.csv``.
    2. ``Event_traces.csv`` is expected to have the columns

           BlockId          str     e.g. "blk_-1608999687919862906"
           Label            str     "Success" | "Fail"   (per-block ground truth)
           Type             int     0/1 encoding of Label in some releases
           Features         str     a Python-literal list of per-template counts,
                                    e.g. "[0, 3, 12, 0, ...]", aligned with EventId order
           EventSequence    str     a Python-literal list of template ids,
                                    e.g. "['E5', 'E22', 'E5', ...]"

       and ``anomaly_label.csv`` the columns ``BlockId,Label`` with ``Label in {Normal, Anomaly}``.
    3. Map each block to this experiment's 35-dimensional vector: take the 30 most frequent
       ``EventId`` templates as the count block (or keep all 29 HDFS templates and pad), then
       recompute the five derived features from ``EventSequence``
       (``len``, ``uniq``, ``maxrep``, ``cnt_entropy``) and use the block's wall-clock span
       for ``timespan``; Loghub's ``Event_traces.csv`` does not carry per-event timestamps,
       so ``timespan`` must come from the structured CSV's ``Date``/``Time`` columns.
    4. Train on ``Label == "Success"`` blocks only and score the held-out mixture.

    The same recipe applies to BGL (``BGL.log_structured.csv``, alert-label column ``Label``
    with ``-`` for benign) with sliding-window sessions instead of block ids.
    """
    raise RuntimeError(
        "load_loghub_hdfs is a documented stub (no network access, not called by run.py). "
        "See this function's docstring for the exact columns and the mapping to the 35 features."
    )
