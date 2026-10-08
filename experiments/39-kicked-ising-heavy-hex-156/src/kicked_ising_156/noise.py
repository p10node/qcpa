"""Calibration Pauli noise model ("fake device" at any n) derived from a ChipGraph's calibration snapshot.

Compiled form assumed (what the IBM transpiler produces at optimisation level 3, checked in the dry run): one CZ per
RZZ(±π/2) (plus virtual RZ), two √X pulses per RX(θ) for generic θ, one for θ ∈ {±π/2, π}, none for θ = 0; three CZ
layers per Floquet step (the three colour classes), every qubit busy in the RX layer.

Channels (all Pauli, so Stim and the sparse Pauli dynamics can carry them):
* after every RZZ on coupler e:  DEPOLARIZE2(p₂ₑ), p₂ₑ = 5/4 · e_CZ(e)   (average gate infidelity r = 4/5 · p for d = 4);
* after every RX on qubit q:     DEPOLARIZE1(p₁), p₁ = 3/2 · n_√X · e_√X(q);
* idle qubits of each CZ layer:  the Pauli twirl of amplitude + phase damping over t = t_CZ:
                                 p_x = p_y = (1 − e^{−t/T1})/4,  p_z = (1 − e^{−t/T2})/2 − p_x;
* readout:                       X_ERROR(e_q) with e_q = (P(1|0) + P(0|1))/2 before every measurement; for single-qubit
                                 observables the asymmetric offset P(0|1) − P(1|0) is added afterwards (`readout_affine`).
Not modelled: coherent over-rotation, ZZ crosstalk / spectator errors, leakage, drift, non-Markovian noise — the
reasons the real device is expected to be worse than this model (experiment 38 §5.8: ≈ 1–4× the calibrated CZ error)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .device import ChipGraph


def n_sx(theta: float) -> int:
    t = math.remainder(theta, 2 * math.pi)
    if abs(t) < 1e-12:
        return 0
    if min(abs(abs(t) - math.pi / 2), abs(abs(t) - math.pi)) < 1e-12:
        return 1
    return 2


@dataclass
class PauliNoise:
    n: int
    colours: list
    p2: dict                       # (i, j) -> DEPOLARIZE2 p
    sx_p: np.ndarray               # per qubit DEPOLARIZE1 p per √X pulse
    idle_pxyz: np.ndarray          # (n, 3) per CZ layer of idling
    ro_e: np.ndarray               # symmetric readout flip
    ro_p01: np.ndarray             # P(1|0)
    ro_p10: np.ndarray             # P(0|1)
    scale: float = 1.0
    info: dict = field(default_factory=dict)
    _idle_sets: list = field(default_factory=list)

    def __post_init__(self):
        self._idle_sets = []
        for col in self.colours:
            busy = {q for e in col for q in e}
            self._idle_sets.append([q for q in range(self.n) if q not in busy])

    # ---------------------------------------------------------------- per layer
    def p1_rx(self, theta: float) -> np.ndarray:
        return np.minimum(0.75, self.sx_p * n_sx(theta))

    def x_layer_active(self, theta: float) -> bool:
        return n_sx(theta) > 0

    def zz_layer_active(self, phi: float) -> bool:
        k = round(phi / (math.pi / 2))
        return not (abs(phi - k * math.pi / 2) < 1e-12 and k % 2 == 0)     # RZZ(0), RZZ(π) need no CZ

    def idle_qubits(self, colour_index: int) -> list[int]:
        return self._idle_sets[colour_index]

    # ---------------------------------------------------------------- SPD hooks
    def damp_readout(self, ps) -> None:
        f = 1.0 - 2.0 * self.ro_e
        for q in range(self.n):
            if f[q] == 1.0:
                continue
            m = ps.bit(ps.z, q)
            ps.c[m] *= f[q]

    def readout_affine(self, z_ideal_damped: np.ndarray) -> np.ndarray:
        """Add the asymmetric readout offset P(0|1) − P(1|0) to single-qubit values already damped by 1 − 2e."""
        return z_ideal_damped + (self.ro_p10 - self.ro_p01)

    # ---------------------------------------------------------------- Stim hooks
    def stim_after_zz_layer(self, colour) -> list[str]:
        out = [f"DEPOLARIZE2({self.p2[(i, j)]:.8g}) {i} {j}" for i, j in colour if self.p2[(i, j)] > 0]
        ci = next(k for k, c in enumerate(self.colours) if c is colour or c == colour)
        for q in self._idle_sets[ci]:
            px, py, pz = self.idle_pxyz[q]
            if px + py + pz > 0:
                out.append(f"PAULI_CHANNEL_1({px:.8g},{py:.8g},{pz:.8g}) {q}")
        return out

    def stim_after_x_layer(self, theta: float) -> list[str]:
        if not self.x_layer_active(theta):
            return []
        p = self.p1_rx(theta)
        return [f"DEPOLARIZE1({p[q]:.8g}) {q}" for q in range(self.n) if p[q] > 0]

    def stim_before_measure(self) -> list[str]:
        return [f"X_ERROR({self.ro_e[q]:.8g}) {q}" for q in range(self.n) if self.ro_e[q] > 0]

    def summary(self) -> dict:
        p2 = np.array(list(self.p2.values()))
        return {"scale": self.scale, "p2_median": float(np.median(p2)), "p2_max": float(p2.max()),
                "p1_sx_median": float(np.median(self.sx_p)), "idle_pxyz_median": np.median(self.idle_pxyz, axis=0).tolist(),
                "readout_median": float(np.median(self.ro_e)),
                "readout_offset_median": float(np.median(self.ro_p10 - self.ro_p01)), **self.info}


def from_calibration(cg: ChipGraph, scale: float = 1.0, readout: bool = True) -> PauliNoise:
    """`scale` multiplies every gate and idle error probability (not readout): scale = 3 is the noise of a globally
    folded scale-3 circuit only in the depolarising picture, so the folded circuits are modelled by running their
    explicit layers instead; `scale` is for sensitivity checks."""
    cal = cg.calib
    n = cg.n
    p2 = {}
    for i, j in cg.edges:
        e = cal["cz"].get(f"{i}-{j}", cal["cz"].get(f"{j}-{i}"))
        p2[(i, j)] = min(15 / 16, 1.25 * float(e) * scale)
    sx_p = np.minimum(0.75, 1.5 * np.asarray(cal["sx"], dtype=float) * scale)
    t = float(cal.get("cz_duration") or 84e-9)
    t1 = np.asarray(cal["t1"], dtype=float)
    t2 = np.asarray(cal["t2"], dtype=float)
    t1 = np.where(np.isfinite(t1) & (t1 > 0), t1, np.nanmedian(t1))
    t2 = np.where(np.isfinite(t2) & (t2 > 0), t2, np.nanmedian(t2))
    t2 = np.minimum(t2, 2 * t1)
    px = (1 - np.exp(-t / t1)) / 4
    pz = np.maximum(0.0, (1 - np.exp(-t / t2)) / 2 - px)
    idle = np.stack([px, px, pz], axis=1) * scale
    if readout:
        a = np.asarray(cal.get("readout_p01_p10", [[e, e] for e in cal["readout"]]), dtype=float)
        p01, p10 = a[:, 0], a[:, 1]
    else:
        p01 = p10 = np.zeros(n)
    ro = (p01 + p10) / 2
    return PauliNoise(n, cg.colours, p2, sx_p, idle, ro, p01, p10, scale,
                      {"model": "DEPOLARIZE2(5/4 e_CZ) per RZZ, DEPOLARIZE1(3/2 n_sx e_sx) per RX, T1/T2 Pauli twirl on "
                                "idle qubits per CZ layer, symmetric readout flip + single-site asymmetric offset",
                       "t_cz_s": t})
