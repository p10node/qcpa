"""Number theory for Shor's post-processing and the classical baselines."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np


def mult_order(a: int, N: int) -> int:
    """Multiplicative order of a mod N by brute force (classical order finding)."""
    if math.gcd(a, N) != 1:
        raise ValueError("a must be coprime to N")
    k, v = 1, a % N
    while v != 1:
        v = v * a % N
        k += 1
    return k


def coprime_bases(N: int) -> list[int]:
    """Valid Shor bases: 2 <= a <= N - 1 with gcd(a, N) = 1."""
    return [a for a in range(2, N) if math.gcd(a, N) == 1]


def euler_phi(r: int) -> int:
    return sum(1 for s in range(1, r + 1) if math.gcd(s, r) == 1)


def jordan_j2_ratio(r: int) -> float:
    """J_2(r) / r^2 = prod_{p | r} (1 - 1/p^2): P(gcd(s1, s2, r) = 1) for uniform s1, s2 in Z_r."""
    out, m, p = 1.0, r, 2
    while p * p <= m:
        if m % p == 0:
            out *= 1 - 1 / p ** 2
            while m % p == 0:
                m //= p
        p += 1
    if m > 1:
        out *= 1 - 1 / m ** 2
    return out


def distinct_odd_prime_factors(N: int) -> int:
    k, m, p = 0, N, 3
    while m % 2 == 0:
        m //= 2
    while p * p <= m:
        if m % p == 0:
            k += 1
            while m % p == 0:
                m //= p
        p += 2
    return k + (1 if m > 1 else 0)


def classify_base(a: int, N: int) -> dict:
    """Shor's classical failure modes for base a: odd order, or a^{r/2} = -1 mod N."""
    r = mult_order(a, N)
    if r % 2:
        return {"a": a, "r": r, "mode": "odd_r", "good": False, "factors": None}
    h = pow(a, r // 2, N)
    if h == N - 1:
        return {"a": a, "r": r, "mode": "a^(r/2)=-1", "good": False, "factors": None}
    f = sorted({math.gcd(h - 1, N), math.gcd(h + 1, N)})
    return {"a": a, "r": r, "mode": "good", "good": True, "factors": f}


def factor_from_candidate(a: int, N: int, d: int) -> bool:
    """Does the candidate period d give a non-trivial factor via gcd(a^{d/2} +- 1, N)?"""
    if d <= 0 or d % 2:
        return False
    h = pow(a, d // 2, N)
    for g in (math.gcd(h - 1, N), math.gcd(h + 1, N)):
        if 1 < g < N:
            return True
    return False


def cf_denominators(Q: int, N: int) -> np.ndarray:
    """d(y) = denominator of the closest fraction to y/Q with denominator < N (continued fractions;
    Fraction.limit_denominator returns the best rational approximation). For Q >= N^2 and
    |y/Q - s/r| <= 1/(2Q) this is r / gcd(s, r)."""
    return np.array([Fraction(y, Q).limit_denominator(N - 1).denominator for y in range(Q)], dtype=np.int64)


def completed_order(a: int, N: int, d: int, kmax: int) -> int | None:
    """Smallest multiple k d (k <= kmax) with a^{k d} = 1 mod N; the cheap classical completion of a
    divisor of r. Returns None if none found."""
    for k in range(1, kmax + 1):
        if pow(a, k * d, N) == 1:
            return k * d
    return None


# --------------------------------------------------------------------------- classical factoring baselines
def trial_division(N: int) -> int:
    if N % 2 == 0:
        return 2
    p = 3
    while p * p <= N:
        if N % p == 0:
            return p
        p += 2
    return N


def pollard_brent(N: int, rng: np.random.Generator) -> int:
    """Pollard's rho with Brent's cycle detection and batched gcds; returns a non-trivial factor."""
    if N % 2 == 0:
        return 2
    while True:
        hi = min(N, 1 << 62)
        y, c, m = int(rng.integers(1, hi)), int(rng.integers(1, hi)), 64
        g, r, q = 1, 1, 1
        x = ys = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % N
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % N
                    q = q * abs(x - y) % N
                g = math.gcd(q, N)
                k += m
            r *= 2
        if g == N:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % N
                g = math.gcd(abs(x - ys), N)
        if 1 < g < N:
            return g


def is_probable_prime(n: int) -> bool:
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in small:                       # deterministic for n < 3.3e24
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def random_prime(bits: int, rng: np.random.Generator) -> int:
    while True:
        p = int(rng.integers(1 << (bits - 1), 1 << bits)) | 1
        if is_probable_prime(p):
            return p


def random_semiprime(bits: int, rng: np.random.Generator) -> int:
    """Odd n-bit N = p q, p != q odd primes, top bit set. For bits <= 10 drawn uniformly from all such N
    (unbalanced ones included, e.g. 15 = 3 * 5); above that p, q of about bits/2 bits each."""
    if bits <= 10:
        primes = [p for p in range(3, 1 << bits, 2) if is_probable_prime(p)]
        cands = sorted({p * q for i, p in enumerate(primes) for q in primes[i + 1:] if (p * q).bit_length() == bits})
        return int(cands[int(rng.integers(len(cands)))])
    while True:
        p = random_prime(bits // 2, rng)
        q = random_prime(bits - bits // 2, rng)
        N = p * q
        if p != q and N.bit_length() == bits:
            return N


# --------------------------------------------------------------------------- GNFS heuristic
def gnfs_L(bits: float) -> float:
    """ln of L_N[1/3, (64/9)^{1/3}] for N = 2^bits (the o(1) term dropped)."""
    lnN = bits * math.log(2)
    return (64 / 9) ** (1 / 3) * lnN ** (1 / 3) * math.log(lnN) ** (2 / 3)


def gnfs_core_years(bits: float, anchor_bits: float = 829, anchor_core_years: float = 2700.0) -> float:
    """GNFS cost extrapolated from an anchor record by the ratio of L-functions (standard heuristic)."""
    return anchor_core_years * math.exp(gnfs_L(bits) - gnfs_L(anchor_bits))
