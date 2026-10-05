"""Quantum feature maps x -> |psi(x)> = U(x)|0>, n_qubits = len(x) (one feature per qubit),
plus the fixed elementwise scaling from raw real features to rotation angles.

Both maps below take *already-angle-scaled* input (see `scale_to_angles`); no bandwidth
parameter is folded into the circuit itself, unlike experiment 07's `feature_maps.py` (there
the "bandwidth" and the encoding are one function -- here we split scaling from encoding so the
same `gamma` (input scaling) sweep applies uniformly to every feature map).
"""
from __future__ import annotations

import math

import numpy as np

from qcore import Circuit


def scale_to_angles(X: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Fixed elementwise affine map: assumes entries of X are roughly in [-1, 1] (e.g. a
    globally MinMax-scaled dataset, or components of a unit vector, |u_i| <= 1). Maps to
    [0, pi] via theta = (gamma * x + 1) * pi/2, clipped to [0, pi].

    gamma (`input scaling`) controls how much of the Bloch sphere is used: gamma -> 0 collapses
    every angle to pi/2 (equator, maximally superposed, low signal); gamma = 1 spans the full
    [0, pi] exactly when x in [-1, 1]; gamma > 1 saturates (clips) the extremes.
    """
    X = np.asarray(X, dtype=float)
    theta = (gamma * X + 1.0) * (math.pi / 2.0)
    return np.clip(theta, 0.0, math.pi)


def ry_cz_feature_map(x: np.ndarray, reps: int = 1) -> Circuit:
    """RY(x_i) on every qubit, then a ring of CZ entanglers, repeated `reps` times
    (data re-uploading style, cf. experiment 07's `angle_ry_cz_feature_map`).

    reps <= 0 is a dedicated ablation: a single RY layer with *no* entangling gate at all, i.e.
    a literal product state |psi(x)> = ⊗_i RY(x_i)|0>. Used to test that weight-1 hashes are
    then simply a function of one coordinate (see tests/test_hashing.py and README §6).
    """
    n = len(x)
    c = Circuit(n)
    if reps <= 0:
        for q in range(n):
            c.ry(float(x[q]), q)
        return c
    for _ in range(reps):
        for q in range(n):
            c.ry(float(x[q]), q)
        if n >= 3:
            for q in range(n):
                c.cz(q, (q + 1) % n)
        elif n == 2:
            c.cz(0, 1)
    return c


def zz_feature_map(x: np.ndarray, reps: int = 2) -> Circuit:
    """Havlicek et al. (arXiv:1804.11326) ZZ feature map, angles already scaled upstream:
    H on all qubits; RZ(2 x_i); RZZ(2 (pi-x_i)(pi-x_j)) on every pair, repeated `reps` times."""
    xs = np.asarray(x, dtype=float)
    n = len(xs)
    c = Circuit(n)
    reps = max(reps, 1)
    for _ in range(reps):
        for q in range(n):
            c.h(q)
        for q in range(n):
            c.rz(2.0 * xs[q], q)
        for i in range(n):
            for j in range(i + 1, n):
                phi = (math.pi - xs[i]) * (math.pi - xs[j])
                c.rzz(2.0 * phi, i, j)
    return c


FEATURE_MAPS = {"ry_cz": ry_cz_feature_map, "zz": zz_feature_map}


def feature_map_configs() -> list[tuple[str, int]]:
    """(name, reps) configs swept in the locality-sensitivity study (Q1): the product-state
    ablation (ry_cz, reps=0), ry_cz with reps in {1,2}, and the ZZ map with reps in {1,2}."""
    return [("ry_cz", 0), ("ry_cz", 1), ("ry_cz", 2), ("zz", 1), ("zz", 2)]
