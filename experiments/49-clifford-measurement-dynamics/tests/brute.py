"""Brute-force statevector replay (numpy, n ≤ 8) — an independent check of the Stim replay."""
from __future__ import annotations

import numpy as np

from clifford_mipt.model import CLIFFORD_WORDS, Spec

H = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)
S = np.diag([1, 1j])
G = {"H": H, "S": S}


def apply1(psi, U, q, n):
    psi = psi.reshape([2] * n)
    psi = np.moveaxis(np.tensordot(U, psi, axes=([1], [q])), 0, q)
    return psi.reshape(-1)


def apply_cz(psi, a, b, n):
    psi = psi.reshape([2] * n).copy()
    idx = [slice(None)] * n
    idx[a], idx[b] = 1, 1
    psi[tuple(idx)] *= -1
    return psi.reshape(-1)


def prob1(psi, q, n):
    p = np.abs(psi.reshape([2] * n)) ** 2
    return float(np.moveaxis(p, q, 0)[1].sum())


def project(psi, q, v, n):
    psi = psi.reshape([2] * n).copy()
    idx = [slice(None)] * n
    idx[q] = 1 - v
    psi[tuple(idx)] = 0
    psi = psi.reshape(-1)
    return psi / np.linalg.norm(psi)


def replay_statevector(spec: Spec, record) -> dict:
    n = spec.n
    psi = np.zeros(2 ** n, complex)
    psi[0] = 1
    j = 0
    rand, incons = [], []
    for t in range(1, spec.T + 1):
        for q in range(n):
            for g in CLIFFORD_WORDS[int(spec.cliff[t - 1, q])]:
                psi = apply1(psi, G[g], q, n)
        for a, b in spec.bonds(t):
            psi = apply_cz(psi, a, b, n)
        for q in spec.measured(t):
            p1 = prob1(psi, q, n)
            r = int(record[j])
            if 1e-9 < p1 < 1 - 1e-9:
                assert abs(p1 - 0.5) < 1e-9          # stabilizer states: random outcomes are fair
                rand.append(True)
                incons.append(False)
                psi = project(psi, q, r, n)
            else:
                v = int(p1 > 0.5)
                rand.append(False)
                incons.append(v != r)
                psi = project(psi, q, v, n)
            j += 1
    p1s = np.array([prob1(psi, q, n) for q in range(n)])
    det = (p1s < 1e-9) | (p1s > 1 - 1e-9)
    return {"random_mid": np.array(rand, bool), "inconsistent_mid": np.array(incons, bool), "det_final": det,
            "det_value": (p1s > 0.5).astype(np.uint8)}
