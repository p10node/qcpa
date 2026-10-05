"""Two data-encoding circuits (qcore `Circuit`), n = d qubits, one feature per qubit.

`bandwidth` multiplies the (already [0, pi]-scaled) features before encoding -- the "kernel
bandwidth" of Shaydulin & Wild (arXiv:2111.05451): shrinking it (bandwidth < 1) counteracts the
exponential concentration of fidelity kernels towards the identity as n grows, at the cost of a
less expressive feature map.
"""
from __future__ import annotations

import math

import numpy as np

from qcore import Circuit


def zz_feature_map(x: np.ndarray, reps: int = 2, bandwidth: float = 1.0) -> Circuit:
    """Havlicek et al. (arXiv:1804.11326) ZZ feature map: layers of H, single-qubit phase
    exp(-i x_i Z) via RZ(2 x_i), and pairwise ZZ phases exp(-i (pi-x_i)(pi-x_j) ZZ) via RZZ."""
    xs = bandwidth * np.asarray(x, dtype=float)
    n = len(xs)
    c = Circuit(n)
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


def angle_ry_cz_feature_map(x: np.ndarray, reps: int = 2, bandwidth: float = 1.0) -> Circuit:
    """Angle encoding: RY(x_i) per qubit, then a ring of CZ entanglers, repeated `reps` times
    (data re-uploading style)."""
    xs = bandwidth * np.asarray(x, dtype=float)
    n = len(xs)
    c = Circuit(n)
    for _ in range(reps):
        for q in range(n):
            c.ry(float(xs[q]), q)
        if n >= 3:
            for q in range(n):
                c.cz(q, (q + 1) % n)
        elif n == 2:
            c.cz(0, 1)
    return c


FEATURE_MAPS = {"zz": zz_feature_map, "ry_cz": angle_ry_cz_feature_map}
