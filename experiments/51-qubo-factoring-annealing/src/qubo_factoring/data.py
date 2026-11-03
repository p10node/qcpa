"""Seeded balanced semiprimes N = p * q (p < q odd primes, |bitlen(p) - bitlen(q)| <= 1, bitlen(N) = n), as in RSA.

No downloads: primes come from a numpy sieve. Instances of one bit length are drawn with an RNG seeded by a hash of
(seed, n), so adding or removing a bit length never changes the instances of another.
"""
from __future__ import annotations
from dataclasses import dataclass
import zlib
import numpy as np


def h32(*key) -> int:
    """Stable 31-bit hash used to seed per-instance / per-arm RNGs."""
    return zlib.crc32(repr(key).encode()) & 0x7FFFFFFF


def primes_below(m: int) -> np.ndarray:
    sieve = np.ones(m, bool); sieve[:2] = False
    for i in range(2, int(m ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = False
    return np.flatnonzero(sieve)


def bitlen(x: int) -> int:
    return int(x).bit_length()


@dataclass(frozen=True)
class Semiprime:
    N: int
    p: int          # p < q
    q: int

    @property
    def n(self) -> int:
        return bitlen(self.N)

    @property
    def bp(self) -> int:
        return bitlen(self.p)

    @property
    def bq(self) -> int:
        return bitlen(self.q)

    @property
    def name(self) -> str:
        return f"n{self.n}_{self.N}"


def splits(n: int) -> list[tuple[int, int]]:
    """Balanced bit-length splits (a <= b, b - a <= 1, a >= 2) whose products can have n bits (a + b in {n, n+1})."""
    out = []
    for a in range(2, n + 1):
        for b in (a, a + 1):
            if a + b in (n, n + 1):
                out.append((a, b))
    return out


_PRIMES = None


def _primes():
    global _PRIMES
    if _PRIMES is None:
        _PRIMES = primes_below(1 << 18)
    return _PRIMES


def primes_of_len(b: int) -> np.ndarray:
    P = _primes()
    if b > 18:
        raise ValueError("factor bit length > 18 not supported by the sieve")
    sel = P[(P >= (1 << (b - 1))) & (P < (1 << b))]
    return sel[sel % 2 == 1]


def candidates(n: int, limit: int = 200_000) -> list[Semiprime]:
    """All balanced semiprimes with n bits (enumerated while small)."""
    out = []
    for a, b in splits(n):
        Pa, Pb = primes_of_len(a), primes_of_len(b)
        if len(Pa) * len(Pb) > limit:
            return []
        for p in Pa:
            for q in Pb:
                if p < q and bitlen(int(p) * int(q)) == n:
                    out.append(Semiprime(int(p) * int(q), int(p), int(q)))
    return sorted(set(out), key=lambda s: s.N)


def semiprimes(n: int, k: int, seed: int = 0) -> list[Semiprime]:
    """k distinct balanced n-bit semiprimes (fewer if fewer exist), seeded by (seed, n), in draw order
    (so semiprimes(n, k) is a prefix of semiprimes(n, k') for k < k')."""
    rng = np.random.default_rng(h32("semiprimes", seed, n))
    cand = candidates(n)
    if cand:
        idx = rng.permutation(len(cand))[:k]
        return [cand[i] for i in idx]
    seen, out = set(), []
    sp = splits(n)
    tries = 0
    while len(out) < k and tries < 100_000:
        tries += 1
        a, b = sp[rng.integers(len(sp))]
        p = int(rng.choice(primes_of_len(a))); q = int(rng.choice(primes_of_len(b)))
        if p == q:
            continue
        p, q = min(p, q), max(p, q)
        N = p * q
        if bitlen(N) == n and N not in seen:
            seen.add(N); out.append(Semiprime(N, p, q))
    return out
