"""Classical procedural-generation baselines: elementary cellular automata,
Perlin / value noise (pure numpy, no extra dependency) and uniform random bits."""
from __future__ import annotations

import numpy as np

ECA_RULES = (30, 110, 90)


# ---------------------------------------------------------------- elementary CA
def rule_table(rule: int) -> np.ndarray:
    """Wolfram rule number -> lookup table indexed by (left<<2)|(centre<<1)|right."""
    return np.array([(rule >> i) & 1 for i in range(8)], dtype=np.uint8)


def eca_step(row: np.ndarray, rule: int) -> np.ndarray:
    """One synchronous update of a Wolfram elementary CA on a ring.

    Works on a single row or on a stack of rows (last axis = space).
    """
    left, right = np.roll(row, 1, axis=-1), np.roll(row, -1, axis=-1)
    return rule_table(rule)[(left << 2) | (row << 1) | right]


def eca_spacetime(rule: int, n: int, steps: int, init: np.ndarray) -> np.ndarray:
    """(steps+1, n) space-time diagram of elementary CA `rule`, periodic boundary."""
    rows = [np.asarray(init, dtype=np.uint8).copy()]
    for _ in range(steps):
        rows.append(eca_step(rows[-1], rule))
    return np.array(rows, dtype=np.uint8)


def eca_field(rule: int, n: int, steps: int, shots: int, seed: int = 0,
              init_kind: str = "random") -> np.ndarray:
    """(shots, n) field: `shots` independent runs, each read out at time `steps`.

    Matches how a QCA field is produced (one row per independent realisation).
    """
    rng = np.random.default_rng(seed)
    if init_kind == "random":
        state = (rng.random((shots, n)) < 0.5).astype(np.uint8)
    else:                                       # single seeded cell, random position
        state = np.zeros((shots, n), dtype=np.uint8)
        state[np.arange(shots), rng.integers(0, n, shots)] = 1
    for _ in range(steps):
        state = eca_step(state, rule)
    return state


# ---------------------------------------------------------------- Perlin noise
def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6 - 15) + 10)


def perlin_1d(n: int, res: int, rng: np.random.Generator) -> np.ndarray:
    """Periodic 1D Perlin (gradient) noise on n samples with `res` lattice cells."""
    d = n // res
    g = rng.choice(np.array([-1.0, 1.0]), size=res + 1)
    g[-1] = g[0]                                  # periodic
    t = (np.arange(n) % d) / d
    i = np.arange(n) // d
    n0 = g[i] * t
    n1 = g[i + 1] * (t - 1.0)
    f = _fade(t)
    return (1 - f) * n0 + f * n1


def fbm_1d(n: int, res: int = 8, octaves: int = 4, persistence: float = 0.5,
           seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out, amp, norm = np.zeros(n), 1.0, 0.0
    for o in range(octaves):
        r = res * 2 ** o
        if n % r or r > n:
            break
        out += amp * perlin_1d(n, r, rng)
        norm += amp
        amp *= persistence
    return out / max(norm, 1e-12)


def perlin_2d(L: int, res: int, rng: np.random.Generator) -> np.ndarray:
    """Periodic 2D Perlin (gradient) noise on an L x L grid with res x res cells."""
    d = L // res
    ang = 2 * np.pi * rng.random((res + 1, res + 1))
    gx, gy = np.cos(ang), np.sin(ang)
    gx[-1, :], gy[-1, :] = gx[0, :], gy[0, :]
    gx[:, -1], gy[:, -1] = gx[:, 0], gy[:, 0]
    lin = (np.arange(L) % d) / d
    ty, tx = np.meshgrid(lin, lin, indexing="ij")
    iy, ix = np.meshgrid(np.arange(L) // d, np.arange(L) // d, indexing="ij")
    dots = []
    for oy, ox in ((0, 0), (0, 1), (1, 0), (1, 1)):
        dots.append(gx[iy + oy, ix + ox] * (tx - ox) + gy[iy + oy, ix + ox] * (ty - oy))
    fx, fy = _fade(tx), _fade(ty)
    a = dots[0] + fx * (dots[1] - dots[0])
    b = dots[2] + fx * (dots[3] - dots[2])
    return np.sqrt(2.0) * (a + fy * (b - a))


def fbm_2d(L: int, res: int = 4, octaves: int = 4, persistence: float = 0.5,
           seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out, amp, norm = np.zeros((L, L)), 1.0, 0.0
    for o in range(octaves):
        r = res * 2 ** o
        if L % r or r > L:
            break
        out += amp * perlin_2d(L, r, rng)
        norm += amp
        amp *= persistence
    return out / max(norm, 1e-12)


def perlin_field(n: int, shots: int, res: int = 8, octaves: int = 4, seed: int = 0) -> np.ndarray:
    """(shots, n) binary field: independent 1D fBm realisations thresholded at their median."""
    out = np.empty((shots, n), dtype=np.uint8)
    for s in range(shots):
        v = fbm_1d(n, res, octaves, seed=seed * 100003 + s)
        out[s] = (v > np.median(v)).astype(np.uint8)
    return out


# ---------------------------------------------------------------- uniform bits
def uniform_field(n: int, shots: int, seed: int = 0) -> np.ndarray:
    return (np.random.default_rng(seed).random((shots, n)) < 0.5).astype(np.uint8)
