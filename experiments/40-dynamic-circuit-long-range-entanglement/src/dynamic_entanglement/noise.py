"""Circuit-level Pauli noise model for the Stim referee, built from a backend calibration on the chosen qubits.

Per position i (physical qubit phys[i]) and edge (i, i+1):
  1q gate (H, basis change, conditional X):  DEPOLARIZE1(3/2 · e_sx)          (RB average error r → Pauli prob 3r/2)
  CX = H·CZ·H on the target:                 DEPOLARIZE2(5/4 · e_cz(edge)) + DEPOLARIZE1(2 · 3/2 · e_sx(target))
  measurement (mid-circuit and final):        M(e_ro): the recorded bit flips with the qubit's readout error
  reset:                                      R then X_ERROR(e_ro)  (IBM reset = measure + conditional X)
  idle, per layer of duration t, on every qubit that has left |0⟩ and is not acted on in that layer:
      PAULI_CHANNEL_1(p_x, p_y, p_z),  p_x = p_y = (1 − e^{−t/T1})/4,  p_z = (1 − e^{−t/T2})/2 − p_x
      (the Pauli twirl of amplitude damping + dephasing; qubits still in |0⟩ do not decay, so they get none).
Layer durations: 1q = t_sx, CX layer = 2 t_sx + t_cz, mid-circuit measurement = t_measure, reset = t_reset, feed-forward
= t_ff (a free parameter: the backend target does not publish the classical latency; default 1 µs).
Switches (gate1, gate2, readout, reset, idle_noise, ff_latency) turn the mechanisms on and off for the loss decomposition.
No crosstalk, leakage, measurement-induced dephasing of spectators or non-Pauli coherent errors: a device result below
this model's prediction points at exactly those.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .path import edge_errors, qubit_calibration


@dataclass
class Calibration:
    """Calibration restricted to a line of physical qubits (position i = phys[i])."""
    phys: list[int]
    e_sx: np.ndarray
    e_ro: np.ndarray
    t1: np.ndarray
    t2: np.ndarray
    e_cz: np.ndarray                 # len n−1, edge (i, i+1)
    t_sx: float
    t_cz: float
    t_meas: float
    t_reset: float

    @classmethod
    def from_backend(cls, backend, phys: list[int]) -> "Calibration":
        cal = qubit_calibration(backend)
        ee = edge_errors(backend)
        ph = np.asarray(phys)
        e_cz = np.array([ee.get((min(a, b), max(a, b)), np.nan) for a, b in zip(phys[:-1], phys[1:])])

        def fill(v, default):
            v = np.array(v, dtype=float)
            v[~np.isfinite(v)] = default
            return v
        return cls(list(map(int, phys)), fill(cal["sx"][ph], np.nanmedian(cal["sx"])),
                   fill(cal["readout"][ph], np.nanmedian(cal["readout"])), fill(cal["t1"][ph], np.nanmedian(cal["t1"])),
                   fill(cal["t2"][ph], np.nanmedian(cal["t2"])), fill(e_cz, np.nanmedian(list(ee.values()))),
                   float(np.nanmedian(cal["dur_sx"])), float(cal["dur_2q"]), float(np.nanmedian(cal["dur_measure"])),
                   float(np.nanmedian(cal["dur_reset"])))

    @classmethod
    def uniform(cls, n: int, e_sx=2.3e-4, e_ro=7.6e-3, t1=145e-6, t2=88e-6, e_cz=3.9e-3, t_sx=24e-9, t_cz=84e-9,
                t_meas=1.56e-6, t_reset=1.584e-6) -> "Calibration":
        """A homogeneous chain (defaults: fake_fez medians) for size extrapolation beyond the device."""
        f = lambda v, m: np.full(m, float(v))
        return cls(list(range(n)), f(e_sx, n), f(e_ro, n), f(t1, n), f(t2, n), f(e_cz, max(n - 1, 0)),
                   t_sx, t_cz, t_meas, t_reset)

    def summary(self) -> dict:
        med = lambda v: float(np.median(v)) if len(v) else None
        return {"n": len(self.phys), "e_sx_median": med(self.e_sx), "e_ro_median": med(self.e_ro),
                "e_ro_max": float(np.max(self.e_ro)), "t1_median_us": med(self.t1) * 1e6, "t2_median_us": med(self.t2) * 1e6,
                "e_cz_median": med(self.e_cz), "e_cz_max": float(np.max(self.e_cz)) if len(self.e_cz) else None,
                "t_sx_ns": self.t_sx * 1e9, "t_cz_ns": self.t_cz * 1e9, "t_measure_us": self.t_meas * 1e6,
                "t_reset_us": self.t_reset * 1e6}


@dataclass
class NoiseModel:
    cal: Calibration
    t_ff: float = 1.0e-6
    gate1: bool = True
    gate2: bool = True
    readout: bool = True
    reset: bool = True
    idle_noise: bool = True
    ff_latency: bool = True
    log: dict = field(default_factory=dict)

    # --- durations
    def layer_time(self, kind: str) -> float:
        c = self.cal
        return {"1q": c.t_sx, "2q": 2 * c.t_sx + c.t_cz, "meas": c.t_meas, "reset": c.t_reset,
                "ff": self.t_ff if self.ff_latency else 0.0}[kind]

    # --- channels
    def after_1q(self, circ, qs):
        if self.gate1:
            for q in qs:
                p = 1.5 * self.cal.e_sx[q]
                if p > 0:
                    circ.append("DEPOLARIZE1", [q], min(p, 0.75))

    def after_cx(self, circ, a, b):
        if self.gate2:
            e = self.cal.e_cz[min(a, b)] if abs(a - b) == 1 else float(np.median(self.cal.e_cz))
            circ.append("DEPOLARIZE2", [a, b], min(1.25 * e, 15 / 16))
        if self.gate1:
            p = 3.0 * self.cal.e_sx[b]
            if p > 0:
                circ.append("DEPOLARIZE1", [b], min(p, 0.75))

    def after_conditional_x(self, circ, qs):
        self.after_1q(circ, qs)

    def measure(self, circ, qs):
        if self.readout:
            for q in qs:
                circ.append("M", [q], float(self.cal.e_ro[q]))
        else:
            circ.append("M", qs)

    def after_reset(self, circ, qs):
        if self.reset:
            for q in qs:
                circ.append("X_ERROR", [q], float(self.cal.e_ro[q]))

    def idle_channel(self, circ, q: int, t: float):
        """Twirled amplitude damping + dephasing for an idle stretch of t seconds on qubit q (Pauli eigenvalues
        λ_X = λ_Y = e^{−t/T2}, λ_Z = e^{−t/T1}: a semigroup, so consecutive idle layers merge exactly)."""
        if not self.idle_noise or t <= 0:
            return
        px = (1 - np.exp(-t / self.cal.t1[q])) / 4
        pz = max(0.0, (1 - np.exp(-t / self.cal.t2[q])) / 2 - px)
        circ.append("PAULI_CHANNEL_1", [q], [px, px, pz])


def plan_duration(plan, cal: Calibration, t_ff: float = 1.0e-6, final_measure: bool = True) -> float:
    """Wall-clock of one shot of the plan in the layer model (+ the final readout)."""
    nm = NoiseModel(cal, t_ff=t_ff)
    t = sum(nm.layer_time(k) for k, _ in plan.layers)
    return t + (cal.t_meas if final_measure else 0.0)


def idle_qubit_time(plan, cal: Calibration, t_ff: float = 1.0e-6) -> float:
    """Σ over layers of (duration × number of idle qubits that have left |0⟩): the decoherence exposure (qubit·s)."""
    nm = NoiseModel(cal, t_ff=t_ff)
    active = np.zeros(plan.n, dtype=bool)
    tot = 0.0
    for kind, ops in plan.layers:
        touched = set()
        for o in ops:
            if o.name in ("h", "cx"):
                active[list(o.qubits)] = True
                touched.update(o.qubits)
            elif o.name == "m":
                active[o.qubits[0]] = False
                touched.add(o.qubits[0])
            elif o.name == "r":
                touched.add(o.qubits[0])
        tot += nm.layer_time(kind) * sum(1 for q in range(plan.n) if active[q] and q not in touched)
    return tot
