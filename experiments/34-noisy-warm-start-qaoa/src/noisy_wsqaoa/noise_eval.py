"""Evaluate a fixed circuit under the depolarising + readout noise sweep: exact outcome distributions from the density
backend, raw metrics, ZNE (global folding; linear and Richardson) and readout-error inversion (finite shots)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from qcore import Circuit, Hamiltonian, NoiseModel
from .density_fast import make_density_backend
from .mitigation import fold_global, zne, zne_weights, apply_readout, invert_readout, sample_distribution


@dataclass
class Problem:
    name: str
    group: str
    kind: str                      # "maxcut" | "assignment"
    n: int
    H: Hamiltonian                 # objective Hamiltonian (lower = better)
    H_circ: Hamiltonian            # Hamiltonian used in the cost layer (rescaled copy for the assignment QUBO)
    energies: np.ndarray           # diag(H), big-endian
    opt_mask: np.ndarray
    feas_mask: np.ndarray | None
    warm: np.ndarray
    info: dict

    @property
    def emin(self) -> float:
        return float(self.energies.min())

    @property
    def emax(self) -> float:
        return float(self.energies.max())

    def ratio_vector(self) -> np.ndarray:
        """Per-basis-state normalised quality r(x) = (E_max - E(x)) / (E_max - E_min); for MaxCut E_max = 0 so r = cut/MaxCut."""
        return (self.emax - self.energies) / (self.emax - self.emin)


def observables(prob: np.ndarray, pb: Problem) -> dict:
    r = pb.ratio_vector()
    out = {"ratio": float(prob @ r), "p_opt": float(prob[pb.opt_mask].sum())}
    if pb.feas_mask is not None:
        out["p_feas"] = float(prob[pb.feas_mask].sum())
    return out


def observable_variances(prob: np.ndarray, pb: Problem) -> dict:
    """Single-shot variances (for the shot-noise standard error of ZNE estimates)."""
    r = pb.ratio_vector(); m = prob @ r
    o = observables(prob, pb)
    out = {"ratio": float(prob @ (r - m) ** 2), "p_opt": o["p_opt"] * (1 - o["p_opt"])}
    if "p_feas" in o:
        out["p_feas"] = o["p_feas"] * (1 - o["p_feas"])
    return out


def noise_model(p1: float, p2_factor: float = 10.0) -> NoiseModel | None:
    """Depolarising after every gate: p1 on 1-qubit gates, p2 = p2_factor * p1 on 2-qubit gates (readout handled
    analytically on the exact distribution, see `evaluate_circuit`)."""
    return None if p1 == 0 else NoiseModel.depolarizing_model(p1, min(1.0, p2_factor * p1), 0.0)


def gate_probabilities(circ: Circuit, p1: float, scales, impl: str = "fast", p2_factor: float = 10.0):
    """Exact computational-basis distribution (before readout error) for every fold scale, and the purity at scale 1.
    At p1 = 0 every folded circuit is the same ideal unitary, so scale 1 is reused (checked in tests)."""
    be = make_density_backend(impl, noise_model(p1, p2_factor))
    probs, purity = {}, None
    for s in (scales if p1 > 0 else [1]):
        rho = be.density_matrix(fold_global(circ, s))
        probs[s] = np.clip(np.real(np.diag(rho)), 0, None)
        if s == 1:
            purity = float(np.vdot(rho, rho).real)
    for s in scales:
        probs.setdefault(s, probs[1])
    return probs, purity


def evaluate_circuit(circ: Circuit, pb: Problem, p1_list, readouts, scales, shots: int, rng_for, impl: str = "fast",
                     p2_factor: float = 10.0) -> list[dict]:
    """One record per (p1, readout). rng_for(i_p1, i_ro) -> np.random.Generator for the finite-shot estimates."""
    n = pb.n; recs = []
    w_lin, w_rich = zne_weights(scales, "linear"), zne_weights(scales, "richardson")
    for i1, p1 in enumerate(p1_list):
        probs, purity = gate_probabilities(circ, p1, scales, impl, p2_factor)
        for ir, ro in enumerate(readouts):
            pro = {s: (apply_readout(probs[s], ro, ro, n) if ro > 0 else probs[s]) for s in scales}
            pri = {s: (invert_readout(pro[s], ro, ro, n, clip=False) if ro > 0 else pro[s]) for s in scales}  # exact inversion
            obs_raw = {s: observables(pro[s], pb) for s in scales}
            obs_ri = {s: observables(pri[s], pb) for s in scales}
            var_ri = {s: observable_variances(pro[s], pb) for s in scales}
            rec = {"p1": p1, "p2": min(1.0, p2_factor * p1), "readout": ro, "purity": purity}
            for k in obs_raw[1]:
                rec[f"{k}_raw"] = obs_raw[1][k]
                vals_raw = [obs_raw[s][k] for s in scales]; vals_ri = [obs_ri[s][k] for s in scales]
                rec[f"{k}_scaled_raw"] = vals_raw
                rec[f"{k}_zne_lin_raw"] = zne(vals_raw, scales, "linear")
                rec[f"{k}_zne_rich_raw"] = zne(vals_raw, scales, "richardson")
                rec[f"{k}_zne_lin_ri"] = zne(vals_ri, scales, "linear")
                rec[f"{k}_zne_rich_ri"] = zne(vals_ri, scales, "richardson")
                # shot-noise standard error of the ZNE estimate with `shots` shots per scale factor (inversion noise ignored)
                v = np.array([var_ri[s][k] for s in scales])
                rec[f"{k}_zne_rich_se"] = float(np.sqrt(np.sum(w_rich ** 2 * v) / shots))
                rec[f"{k}_zne_lin_se"] = float(np.sqrt(np.sum(w_lin ** 2 * v) / shots))
            # finite shots at scale 1: raw empirical estimate and readout-inverted (clip + renormalise) estimate
            emp = sample_distribution(pro[1], shots, rng_for(i1, ir))
            o_emp = observables(emp, pb)
            o_inv = observables(invert_readout(emp, ro, ro, n, clip=True), pb) if ro > 0 else o_emp
            for k in o_emp:
                rec[f"{k}_shots_raw"] = o_emp[k]
                rec[f"{k}_shots_ri"] = o_inv[k]
            recs.append(rec)
    return recs
