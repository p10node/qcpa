"""Gate-based quantum reservoir computer (QRC) on a persistent density matrix.

One time step, input u_t in [0, 1]:

    (model B, main)  rho <- Tr_0(rho) (x) |0><0|_0        # measure-and-reinitialise
    (both)           rho <- RY(pi u_t)_0 rho RY(pi u_t)_0^dagger
    (both)           rho <- U_res rho U_res^dagger        # fixed random reservoir
    (both)           x_t  = (<X_k>, <Y_k>, <Z_k>)_{k<n}   # 3n observables

Model A (ablation) omits the reset, so the register keeps accumulating unitary history
and never re-randomises qubit 0.

The reservoir unitary U_res is a fixed, seeded random circuit: per layer, RX(a_k) RZ(b_k)
on every qubit with a_k, b_k ~ U(0, 2pi), then a CZ ring; ``depth`` layers (default 2).
It is folded once into a dense 2^n x 2^n matrix, so a step costs two BLAS matmuls.

Time multiplexing: the readout at time t is the concatenation of x_t, x_{t-1}, ...,
x_{t-taps+1}, i.e. ``3 * n_qubits * taps`` features. (Fujii & Nakajima arXiv:1602.08159
multiplex by sampling *within* one input interval; concatenating delayed taps is the
discrete-gate analogue and is what the delay-embedding baselines are matched against.)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from qcore.ir import Circuit, Gate, gate_matrix

from .dm import DensityMatrix, circuit_unitary


def reservoir_circuit(n_qubits: int, depth: int = 2, seed: int = 0) -> Circuit:
    """Fixed random reservoir: RX/RZ on every qubit + CZ ring, ``depth`` layers."""
    rng = np.random.default_rng(seed)
    c = Circuit(n_qubits, name=f"reservoir_n{n_qubits}_d{depth}_s{seed}")
    for _ in range(depth):
        for q in range(n_qubits):
            c.rx(float(rng.uniform(0.0, 2 * np.pi)), q)
            c.rz(float(rng.uniform(0.0, 2 * np.pi)), q)
        if n_qubits >= 2:
            ring = range(n_qubits) if n_qubits > 2 else range(1)
            for q in ring:
                c.cz(q, (q + 1) % n_qubits)
    return c


@dataclass(frozen=True)
class QRCConfig:
    n_qubits: int = 4
    depth: int = 2
    taps: int = 3                 # time-multiplexing delay taps
    reset: bool = True            # True = model B (measure-and-reinit), False = ablation A
    encode: str = "q0"            # "q0" or "all" (RY(pi * s_k * u) on every qubit)
    seed: int = 0
    track_entropy: bool = True
    entropy_every: int = 1

    @property
    def n_features(self) -> int:
        return 3 * self.n_qubits * self.taps

    def label(self) -> str:
        return (f"qrc_n{self.n_qubits}_d{self.depth}_taps{self.taps}"
                f"_{'reset' if self.reset else 'noreset'}_{self.encode}")


@dataclass
class QRCTrace:
    features: np.ndarray                    # (T, 3n*taps)
    raw: np.ndarray                         # (T, 3n) un-multiplexed observables
    entropy: np.ndarray                     # (T,) half-chain von Neumann entropy, bits
    purity: np.ndarray                      # (T,)
    seconds_per_step: float
    total_seconds: float
    config: QRCConfig
    meta: dict = field(default_factory=dict)


def time_multiplex(raw: np.ndarray, taps: int) -> np.ndarray:
    """Concatenate x_t, x_{t-1}, ..., x_{t-taps+1}; early steps are edge-padded."""
    if taps <= 1:
        return raw
    cols = [raw]
    for k in range(1, taps):
        shifted = np.empty_like(raw)
        shifted[:k] = raw[0]
        shifted[k:] = raw[:-k]
        cols.append(shifted)
    return np.concatenate(cols, axis=1)


class QuantumReservoir:
    """Stateful QRC. ``run(u)`` maps an input series to a feature matrix."""

    def __init__(self, cfg: QRCConfig):
        if cfg.encode not in ("q0", "all"):
            raise ValueError("encode must be 'q0' or 'all'")
        self.cfg = cfg
        self.circuit = reservoir_circuit(cfg.n_qubits, cfg.depth, cfg.seed)
        self.U = circuit_unitary(self.circuit)
        # per-qubit input scales for encode="all" (different scales => different filters)
        self.scales = (np.linspace(1.0, 0.4, cfg.n_qubits) if cfg.encode == "all"
                       else np.array([1.0]))
        self.encode_qubits = tuple(range(cfg.n_qubits)) if cfg.encode == "all" else (0,)

    # -------------------------------------------------------------- internals
    @staticmethod
    def _ry(theta: float) -> np.ndarray:
        return gate_matrix(Gate("ry", (0,), (float(theta),)))

    def step(self, state: DensityMatrix, u: float) -> np.ndarray:
        cfg = self.cfg
        if cfg.reset:
            for q in self.encode_qubits:
                state.reset(q)
        for i, q in enumerate(self.encode_qubits):
            s = self.scales[i] if cfg.encode == "all" else 1.0
            state.apply(self._ry(np.pi * s * float(u)), (q,))
        state.apply_full(self.U)
        return state.pauli_features()

    # -------------------------------------------------------------- driver
    def run(self, u: np.ndarray, state: DensityMatrix | None = None) -> QRCTrace:
        cfg = self.cfg
        u = np.asarray(u, dtype=float).reshape(-1)
        if np.nanmin(u) < -1e-9 or np.nanmax(u) > 1 + 1e-9:
            raise ValueError("inputs must be scaled to [0, 1] before encoding")
        st = state if state is not None else DensityMatrix.zero(cfg.n_qubits)
        T = len(u)
        raw = np.empty((T, 3 * cfg.n_qubits))
        ent = np.full(T, np.nan)
        pur = np.full(T, np.nan)
        t0 = time.perf_counter()
        for t in range(T):
            raw[t] = self.step(st, u[t])
            if cfg.track_entropy and (t % cfg.entropy_every == 0):
                ent[t] = st.half_chain_entropy()
                pur[t] = st.purity()
        total = time.perf_counter() - t0
        feats = time_multiplex(raw, cfg.taps)
        return QRCTrace(features=feats, raw=raw, entropy=ent, purity=pur,
                        seconds_per_step=total / max(T, 1), total_seconds=total,
                        config=cfg, meta={"n_features": feats.shape[1],
                                          "reservoir_ops": self.circuit.count_ops(),
                                          "reservoir_depth": self.circuit.depth})


def scale_to_unit(x: np.ndarray, lo: float | None = None, hi: float | None = None,
                  q: float = 0.005) -> tuple[np.ndarray, float, float]:
    """Robust min-max to [0,1] using quantiles (heavy tails would otherwise squash it)."""
    if lo is None:
        lo = float(np.quantile(x, q))
    if hi is None:
        hi = float(np.quantile(x, 1 - q))
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((np.asarray(x, float) - lo) / (hi - lo), 0.0, 1.0), lo, hi
