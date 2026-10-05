"""Texture statistics for binary (and real-valued) generated fields.

Every function takes a field of shape (S, N) -- S independent samples ("shots")
of an N-cell 1D texture -- or an (L, L) real heightmap, and returns plain floats
so that run.py can dump them straight into results.json.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- 1D, binary
def binary_entropy(p: np.ndarray | float) -> np.ndarray:
    """Shannon entropy in bits of a Bernoulli(p), elementwise, H(0)=H(1)=0."""
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    q = 1.0 - p
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(p > 0, p * np.log2(p), 0.0) - np.where(q > 0, q * np.log2(q), 0.0)
    return h


def marginals(field: np.ndarray) -> np.ndarray:
    """Per-cell P(value = 1) estimated over shots."""
    return np.asarray(field, dtype=float).mean(axis=0)


def mean_marginal_entropy(field: np.ndarray) -> float:
    """Mean over cells of the single-cell Shannon entropy (bits). Uniform bits -> 1."""
    return float(binary_entropy(marginals(field)).mean())


def deterministic_fraction(field: np.ndarray) -> float:
    """Fraction of cells whose outcome is identical in every shot.

    For a stabilizer state this is an (essentially) exact estimator of the fraction
    of cells q with +-Z_q in the stabilizer group: a genuinely unbiased cell looks
    deterministic with probability 2^{1-S}.
    """
    f = np.asarray(field)
    return float(((f == f[0]).all(axis=0)).mean())


def autocorrelation(field: np.ndarray, max_r: int | None = None) -> np.ndarray:
    """Spatial autocorrelation C(r), r = 0..max_r, on a ring, pooled over shots.

    C(r) = <(x_i - m)(x_{i+r} - m)> / var(x) with m, var the global mean/variance.
    A constant field has zero variance; by convention C(r) = 1 there.
    """
    x = np.asarray(field, dtype=float)
    S, N = x.shape
    max_r = N // 2 if max_r is None else min(max_r, N - 1)
    m = x.mean()
    v = x.var()
    if v <= 1e-15:
        return np.ones(max_r + 1)
    xc = x - m
    out = np.empty(max_r + 1)
    for r in range(max_r + 1):
        out[r] = (xc * np.roll(xc, -r, axis=1)).mean() / v
    return out


def correlation_length(C: np.ndarray) -> float:
    """First r > 0 with |C(r)| < 1/e, linearly interpolated; N/2 if never."""
    thr = 1.0 / np.e
    a = np.abs(C)
    for r in range(1, len(a)):
        if a[r] < thr:
            prev = a[r - 1]
            if prev <= thr:
                return float(r)
            return float(r - 1 + (prev - thr) / (prev - a[r]))
    return float(len(a) - 1)


def mutual_information(field: np.ndarray, max_r: int | None = None) -> np.ndarray:
    """I(x_i ; x_{i+r}) in bits, computed per cell i and averaged over i.

    Plug-in estimator; its positive bias for independent cells is ~1/(2 S ln 2) bits
    (0.0014 bits at S = 512), which is the noise floor of this curve.
    """
    x = np.asarray(field, dtype=float)
    S, N = x.shape
    max_r = N // 2 if max_r is None else min(max_r, N - 1)
    out = np.empty(max_r + 1)
    px = x.mean(axis=0)
    for r in range(max_r + 1):
        y = np.roll(x, -r, axis=1)
        py = y.mean(axis=0)
        p11 = (x * y).mean(axis=0)
        p10, p01 = px - p11, py - p11
        p00 = 1.0 - p11 - p10 - p01
        mi = np.zeros(N)
        for pj, pa, pb in ((p00, 1 - px, 1 - py), (p01, 1 - px, py), (p10, px, 1 - py), (p11, px, py)):
            d = pa * pb
            ok = (pj > 0) & (d > 0)
            mi[ok] += pj[ok] * np.log2(pj[ok] / d[ok])
        out[r] = np.maximum(mi, 0.0).mean()
    return out


def power_spectrum(field: np.ndarray) -> np.ndarray:
    """Periodogram |X(k)|^2 for k = 1..N//2, averaged over shots (mean removed per shot)."""
    x = np.asarray(field, dtype=float)
    x = x - x.mean(axis=1, keepdims=True)
    F = np.fft.rfft(x, axis=1)
    P = (np.abs(F) ** 2).mean(axis=0)
    return P[1:]


def spectrum_slope(field: np.ndarray, kmin: int = 1, kmax_frac: float = 0.5) -> float:
    """Least-squares slope of log10 P(k) vs log10 k (pink noise -> -1, white -> 0).

    Returns 0.0 for a degenerate (constant) field, whose periodogram is identically zero.
    """
    P = power_spectrum(field)
    kmax = max(kmin + 2, int(len(P) * kmax_frac))
    k = np.arange(1, len(P) + 1)[kmin - 1:kmax]
    p = P[kmin - 1:kmax]
    ok = p > 0
    if ok.sum() < 3:
        return 0.0
    return float(np.polyfit(np.log10(k[ok]), np.log10(p[ok]), 1)[0])


def run_lengths(row: np.ndarray) -> np.ndarray:
    """Lengths of maximal runs of equal values on a ring."""
    r = np.asarray(row)
    n = len(r)
    if (r == r[0]).all():
        return np.array([n])
    start = int(np.flatnonzero(r != np.roll(r, 1))[0])
    rr = np.roll(r, -start)
    edges = np.flatnonzero(rr != np.roll(rr, -1)) + 1
    return np.diff(np.concatenate(([0], edges)))


def run_length_stats(field: np.ndarray) -> dict[str, float]:
    """Mean run length and the 'structure fraction' = 1 - (cells in runs of length 1).

    i.i.d. fair bits give mean run length 2 and structure fraction 0.75.
    """
    x = np.asarray(field)
    means, structure = [], []
    for row in x:
        L = run_lengths(row)
        means.append(L.mean())
        structure.append(1.0 - L[L == 1].sum() / len(row))
    return {"mean_run_length": float(np.mean(means)), "structure_fraction": float(np.mean(structure))}


def quantization_deviation(p: np.ndarray) -> float:
    """Mean distance of per-cell marginals to the stabilizer-allowed set {0, 1/2, 1}."""
    p = np.asarray(p, dtype=float)
    return float(np.min(np.abs(p[:, None] - np.array([0.0, 0.5, 1.0])[None, :]), axis=1).mean())


def field_stats(field: np.ndarray, max_r: int = 32) -> dict:
    """All 1D texture statistics for one generator."""
    C = autocorrelation(field, max_r)
    MI = mutual_information(field, max_r)
    p = marginals(field)
    out = {
        "mean_marginal_entropy": mean_marginal_entropy(field),
        "marginal_mean": float(p.mean()),
        "marginal_std": float(p.std()),
        "deterministic_fraction": deterministic_fraction(field),
        "quantization_deviation": quantization_deviation(p),
        "corr_length": correlation_length(C),
        "C1": float(C[1]), "C2": float(C[2]),
        "mi_max_r_gt0": float(MI[1:].max()), "mi_1": float(MI[1]),
        "mi_total": float(MI[1:].sum()),
        "spectrum_slope": spectrum_slope(field),
        "C": [float(v) for v in C], "MI": [float(v) for v in MI],
    }
    out.update(run_length_stats(field))
    return out


# ---------------------------------------------------------------- 2D heightmaps
def normalize01(h: np.ndarray) -> np.ndarray:
    h = np.asarray(h, dtype=float)
    lo, hi = h.min(), h.max()
    return np.zeros_like(h) if hi - lo < 1e-15 else (h - lo) / (hi - lo)


def gradient_magnitude(h: np.ndarray) -> np.ndarray:
    """|grad h| with periodic boundaries (central differences)."""
    h = np.asarray(h, dtype=float)
    gy = 0.5 * (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0))
    gx = 0.5 * (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1))
    return np.hypot(gx, gy)


def largest_component(mask: np.ndarray) -> float:
    """Fraction of the grid occupied by the largest 4-connected True component."""
    from scipy import ndimage
    lab, k = ndimage.label(mask)
    if k == 0:
        return 0.0
    return float(np.bincount(lab.ravel())[1:].max() / mask.size)


def heightmap_stats(h: np.ndarray, slope_threshold: float = 0.1) -> dict:
    """Gradient statistics and a crude 'playability' proxy for a [0,1] heightmap."""
    h = normalize01(h)
    g = gradient_magnitude(h)
    walkable = g < slope_threshold
    hist, _ = np.histogram(g, bins=20, range=(0.0, 1.0))
    return {
        "grad_mean": float(g.mean()), "grad_std": float(g.std()), "grad_max": float(g.max()),
        "walkable_fraction": float(walkable.mean()),
        "largest_walkable_component": largest_component(walkable),
        "n_distinct_levels": int(len(np.unique(np.round(h, 6)))),
        "grad_hist": [int(v) for v in hist],
    }


def box_smooth(h: np.ndarray, w: int) -> np.ndarray:
    """Periodic box filter of half-width w (the cheapest PCG post-process)."""
    h = np.asarray(h, dtype=float)
    out = np.zeros_like(h)
    axes = range(h.ndim)
    for dy in range(-w, w + 1):
        s = np.roll(h, dy, axis=0)
        if h.ndim == 1:
            out += s
            continue
        for dx in range(-w, w + 1):
            out += np.roll(s, dx, axis=1)
    return out / ((2 * w + 1) ** h.ndim)


# ---------------------------------------------------------------- exact (statevector) versions
def exact_marginal_from_probs(p: np.ndarray, n: int) -> np.ndarray:
    """Per-qubit P(1) from a big-endian probability vector (qubit 0 = most significant)."""
    idx = np.arange(p.size)
    return np.array([p[((idx >> (n - 1 - q)) & 1) == 1].sum() for q in range(n)])


def exact_pair_mi(p: np.ndarray, n: int, i: int, j: int) -> float:
    """Exact I(q_i ; q_j) in bits from a big-endian probability vector."""
    idx = np.arange(p.size)
    bi = (idx >> (n - 1 - i)) & 1
    bj = (idx >> (n - 1 - j)) & 1
    joint = np.array([[p[(bi == a) & (bj == b)].sum() for b in (0, 1)] for a in (0, 1)])
    pa, pb = joint.sum(1), joint.sum(0)
    mi = 0.0
    for a in (0, 1):
        for b in (0, 1):
            if joint[a, b] > 0 and pa[a] > 0 and pb[b] > 0:
                mi += joint[a, b] * np.log2(joint[a, b] / (pa[a] * pb[b]))
    return float(max(mi, 0.0))


def exact_mi_pairs(p: np.ndarray, n: int, max_r: int) -> np.ndarray:
    """(max_r, n) array of exact pairwise MI: entry [r-1, i] = I(q_i ; q_{i+r})."""
    return np.array([[exact_pair_mi(p, n, i, (i + r) % n) for i in range(n)]
                     for r in range(1, max_r + 1)])


def exact_mi_curve(p: np.ndarray, n: int, max_r: int) -> list[float]:
    """Mean exact MI between cells at distance r on a ring, r = 1..max_r."""
    return [float(v) for v in exact_mi_pairs(p, n, max_r).mean(axis=1)]
