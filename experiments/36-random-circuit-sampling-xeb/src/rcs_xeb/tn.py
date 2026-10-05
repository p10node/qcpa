"""Tensor-network single-amplitude cost <x|C|0^n> with quimb + cotengra, and the statevector reference cost.

qcore's `QuimbBackend.amplitude()` contracts one amplitude but rebuilds the network on every call and exposes
neither the contraction path (FLOPs, width) nor a time-limited hyper-optimiser. We therefore use qcore's IR
converter `qcore.providers.quimb_tn.to_quimb` and call quimb's `Circuit.amplitude_rehearse` / `amplitude`
directly with a `cotengra.ReusableHyperOptimizer` (path found once per circuit structure, reused per bitstring).

Cost units (cotengra `contraction_cost`): sum over pairwise contractions of the product of the dimensions of all
indices involved, i.e. complex multiply-adds. The statevector reference in the same units is the time-ordered
(Schrodinger) contraction: sum over gates of 2^(n + k_gate).
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
from qcore import Circuit
from qcore.providers.quimb_tn import to_quimb


def configure_cotengra(workers: int = 4) -> None:
    """cotengra's `labels` partitioner launches a process pool for its random-greedy sub-optimiser; cap it."""
    os.environ.setdefault("COTENGRA_NUM_WORKERS", str(workers))


def sv_cost(circuit: Circuit) -> float:
    n = circuit.n_qubits
    return float(sum(2.0 ** (n + len(g.qubits)) for g in circuit.gates if g.name not in ("measure", "id")))


def random_bitstrings(n: int, k: int, rng: np.random.Generator) -> list[str]:
    return ["".join(map(str, rng.integers(0, 2, n))) for _ in range(k)]


def tn_amplitude_cost(circuit: Circuit, *, max_time: float = 3.0, max_repeats: int = 128, n_searches: int = 1,
                      simplify_sequence: str = "ADCS", flop_cap: float = 2e9, width_cap: float = 25.0, n_amps: int = 3,
                      rng: np.random.Generator | None = None, psi: np.ndarray | None = None) -> dict:
    """Find a contraction path for one amplitude (time-limited hyper-optimisation, best of `n_searches` independent
    searches), then contract `n_amps` random amplitudes if the path is within the caps.

    simplify_sequence "ADCS" (quimb's default "ADCRS" minus rank simplification R): no pairwise contraction happens
    inside the simplifier, so the tree's cost is the *whole* contraction cost. With R, shallow circuits collapse to a
    scalar during simplification and the tree reports ~0 FLOPs.

    t_search: path search (+ simplification) wall-clock, summed over searches.
    t_amp:    median wall-clock of a full `amplitude()` call with the cached path (simplify + contract).
    t_contract: wall-clock of the bare contraction of the rehearsed network along the tree.
    rel_err:  max |a_TN - a_SV| / |a_SV| if the exact statevector psi is supplied.
    """
    import cotengra as ctg

    rng = rng or np.random.default_rng(0)
    n = circuit.n_qubits
    circ = to_quimb(circuit.without_measurements())
    bits = random_bitstrings(n, n_amps + 1, rng)
    best, t_search, costs = None, 0.0, []
    for _ in range(n_searches):
        opt = ctg.ReusableHyperOptimizer(max_repeats=max_repeats, max_time=max_time, minimize="flops",
                                         progbar=False, directory=None)
        t0 = time.perf_counter()
        reh = circ.amplitude_rehearse(b=bits[0], optimize=opt, simplify_sequence=simplify_sequence)
        t_search += time.perf_counter() - t0
        C = float(reh["tree"].contraction_cost())
        W = float(reh["tree"].contraction_width()) if reh["tn"].num_tensors > 1 else 0.0
        costs.append({"log10_cost": math.log10(max(C, 1.0)), "W": W})
        if best is None or C < best[0]:
            best = (C, W, reh, opt)
    C, W, reh, opt = best
    tree = reh["tree"]
    out = {"n": n, "W": W, "cost": C, "log10_cost": math.log10(max(C, 1.0)), "n_tensors_simplified": reh["tn"].num_tensors,
           "t_search": t_search, "searches": costs, "contracted": False, "t_amp": None, "t_contract": None,
           "rel_err": None, "max_time": max_time, "simplify_sequence": simplify_sequence}
    if C <= flop_cap and W <= width_cap:
        t0 = time.perf_counter()
        reh["tn"].contract(all, optimize=tree, output_inds=())
        out["t_contract"] = time.perf_counter() - t0
        times, errs = [], []
        for b in bits[1:]:
            t0 = time.perf_counter()
            a = complex(circ.amplitude(b, optimize=opt, simplify_sequence=simplify_sequence))
            times.append(time.perf_counter() - t0)
            if psi is not None:
                ref = psi[int(b, 2)]
                errs.append(abs(a - ref) / max(abs(ref), 1e-300))
        out.update(contracted=True, t_amp=float(np.median(times)), t_amp_all=times,
                   rel_err=float(max(errs)) if errs else None)
    return out
