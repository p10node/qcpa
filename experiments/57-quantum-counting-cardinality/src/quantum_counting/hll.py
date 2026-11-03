"""HyperLogLog (Flajolet, Fusy, Gandouet & Meunier 2007) with 64-bit hashing, written from scratch.

Sketch: m = 2^p registers; for each item h = hash64(item); register index = top p bits of h,
value rho = 1 + number of leading zeros of the remaining q = 64 - p bits (capped at q + 1); each
register keeps the maximum rho it has seen. Memory: m registers of 6 bits (rho <= 61).

Estimators implemented (all on the same register array):
  * ``raw``   -- E = alpha_m m^2 / sum_j 2^{-M_j}          (FFGM07, Fig. 3)
  * ``ffgm``  -- raw + small-range correction: linear counting m ln(m / V) when E <= 5m/2 and V > 0
                 zero registers. The 32-bit large-range correction is not needed with a 64-bit hash
                 (Heule, Nunkesser & Hall 2013, "HyperLogLog in practice", HLL++).
  * ``ertl``  -- Ertl's (2017) improved raw estimator, which corrects the small- and large-range
                 bias analytically (sigma / tau series) instead of with HLL++'s empirical bias tables:
                 E = alpha_inf m^2 / ( m sigma(C_0/m) + sum_{k=1}^{q} C_k 2^{-k} + m tau(1 - C_{q+1}/m) 2^{-q} ),
                 alpha_inf = 1 / (2 ln 2), C_k = number of registers equal to k.
HLL++'s empirically fitted bias-correction tables are *not* reproduced (we do not have them); the Ertl
estimator is used as the bias-corrected arm, and its bias is measured in run.py.

Standard error theory: 1.04 / sqrt(m) (FFGM07: beta_m / sqrt(m), beta_inf = sqrt(3 ln 2 - 1) = 1.039).
"""
from __future__ import annotations

import math

import numpy as np

_POW2 = np.array([1 << i for i in range(64)], dtype=np.uint64)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_GOLD = np.uint64(0x9E3779B97F4A7C15)
BETA_INF = math.sqrt(3 * math.log(2) - 1)


def hash64(x: np.ndarray, salt: int) -> np.ndarray:
    """splitmix64 finaliser of (x + (salt + 1) * golden): a 64-bit mixer; different salts give
    independent-looking hash functions (one per repetition)."""
    offset = np.uint64(((salt + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
    z = np.asarray(x, dtype=np.uint64) + offset
    z = (z ^ (z >> np.uint64(30))) * _M1
    z = (z ^ (z >> np.uint64(27))) * _M2
    return z ^ (z >> np.uint64(31))


def alpha_m(m: int) -> float:
    if m == 16:
        return 0.673
    if m == 32:
        return 0.697
    if m == 64:
        return 0.709
    return 0.7213 / (1 + 1.079 / m)


def registers(h: np.ndarray, p: int) -> np.ndarray:
    """Register array (uint8, length 2^p) from 64-bit hashes."""
    q = 64 - p
    idx = (h >> np.uint64(q)).astype(np.int64)
    w = h << np.uint64(p)                                     # remaining q bits, left-aligned
    bitlen = np.searchsorted(_POW2, w, side="right")          # floor(log2 w) + 1, 0 for w = 0
    rho = np.minimum(64 - bitlen + 1, q + 1).astype(np.uint8)
    reg = np.zeros(1 << p, dtype=np.uint8)
    np.maximum.at(reg, idx, rho)
    return reg


def estimate_raw(reg: np.ndarray) -> float:
    m = len(reg)
    return alpha_m(m) * m * m / float(np.sum(np.ldexp(1.0, -reg.astype(np.int64))))


def estimate_ffgm(reg: np.ndarray) -> float:
    m = len(reg)
    E = estimate_raw(reg)
    V = int(np.sum(reg == 0))
    if E <= 2.5 * m and V > 0:
        return m * math.log(m / V)
    return E


def _sigma(x: float) -> float:
    """sigma(x) = x + sum_{k>=1} x^{2^k} 2^{k-1}."""
    if x == 1.0:
        return math.inf
    y, z, zp = 1.0, x, -1.0
    while z != zp:
        x = x * x
        zp = z
        z += x * y
        y += y
    return z


def _tau(x: float) -> float:
    """tau(x) = (1 - x - sum_{k>=1} (1 - x^{2^-k})^2 2^-k) / 3."""
    if x == 0.0 or x == 1.0:
        return 0.0
    y, z, zp = 1.0, 1.0 - x, -1.0
    while z != zp:
        x = math.sqrt(x)
        zp = z
        y *= 0.5
        z -= (1.0 - x) ** 2 * y
    return z / 3.0


def estimate_ertl(reg: np.ndarray) -> float:
    m = len(reg)
    p = int(round(math.log2(m)))
    q = 64 - p
    C = np.bincount(reg.astype(np.int64), minlength=q + 2)
    if C[0] == m:
        return 0.0
    z = m * _tau(1.0 - C[q + 1] / m)
    for k in range(q, 0, -1):
        z = 0.5 * (z + C[k])
    z += m * _sigma(C[0] / m)
    return (1.0 / (2.0 * math.log(2))) * m * m / z


ESTIMATORS = {"raw": estimate_raw, "ffgm": estimate_ffgm, "ertl": estimate_ertl}


def memory_bits(m: int) -> int:
    return 6 * m


def theory_rse(m: int) -> float:
    return 1.04 / math.sqrt(m)
