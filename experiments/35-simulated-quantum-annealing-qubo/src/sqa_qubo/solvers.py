"""Other QUBO samplers: SA via dwave-neal (through qcore's QUBO -> BQM construction), discrete simulated bifurcation
(batched dSB copied from experiments 14/27, local fields via an ancilla spin) and the uniform random null sampler."""
from __future__ import annotations
import time
import numpy as np

from .sqa import qubo_to_ising, qubo_energies


def _bqm(qubo):
    """Exactly the BQM that qcore.qubo.QUBO.solve_sa builds."""
    import dimod
    Q = qubo.Q
    return dimod.BinaryQuadraticModel.from_qubo({(i, j): Q[i, j] + (Q[j, i] if i != j else 0)
                                                 for i in range(qubo.n) for j in range(i, qubo.n)
                                                 if Q[i, j] or Q[j, i]}, offset=qubo.offset)


def sa_neal_sample(qubo, R: int = 32, sweeps: int = 1000, seed: int = 0) -> dict:
    """dwave-neal SA (default geometric beta schedule and range) returning *all* reads. qcore's QUBO.solve_sa returns
    only the best read, so the sampler is called on the identical BQM here (tests check the best read agrees)."""
    import neal
    t0 = time.perf_counter()
    ss = neal.SimulatedAnnealingSampler().sample(_bqm(qubo), num_reads=R, num_sweeps=sweeps, seed=seed)
    X = np.array([[rec.get(i, 0) for i in range(qubo.n)] for rec in ss.samples()], int)
    E = qubo_energies(np.asarray(qubo.Q, float), float(qubo.offset), X)
    return {"samples": X, "energies": E, "time_s": time.perf_counter() - t0, "n_proposals": R * sweeps * qubo.n}


def dsb_sample(qubo, R: int = 64, n_steps: int = 1000, dt: float = 0.25, seed: int = 0, a0: float = 1.0) -> dict:
    """Discrete simulated bifurcation (Goto et al., Sci. Adv. 7, eabe7953 (2021)) minimising the QUBO via its Ising
    form; local fields are absorbed by an ancilla spin s_0 = +1 (J_0i = h_i) and samples are gauge-fixed so the ancilla
    is +1. Copied from experiment 27 (sb_minimize) / experiment 14 (batched sb_maximize). One step evaluates N+1 local
    fields per trajectory: budget R * n_steps * (N + 1)."""
    t0 = time.perf_counter()
    h, J, c = qubo_to_ising(np.asarray(qubo.Q, float), float(qubo.offset))
    n = qubo.n
    Jf = np.zeros((n + 1, n + 1)); Jf[1:, 1:] = J; Jf[0, 1:] = h; Jf[1:, 0] = h
    Jc = -Jf                                                    # SB maximises sum_{i<j} Jc_ij s_i s_j
    rng = np.random.default_rng(seed)
    N = n + 1
    c0 = 0.5 / (np.sqrt(N) * np.sqrt(np.mean(Jc ** 2))) if np.any(Jc) else 0.5 / np.sqrt(N)
    x = rng.uniform(-0.1, 0.1, size=(R, N)); y = rng.uniform(-0.1, 0.1, size=(R, N))
    for step in range(n_steps):
        at = a0 * step / n_steps
        coupling = np.sign(x) @ Jc
        y = y + dt * ((at - a0) * x + c0 * coupling)
        x = x + dt * a0 * y
        mask = np.abs(x) > 1.0
        x = np.clip(x, -1.0, 1.0); y = np.where(mask, 0.0, y)
    s = np.sign(x); s[s == 0] = 1.0
    s = s * s[:, :1]
    X = ((1 - s[:, 1:]) / 2).astype(int)
    E = qubo_energies(np.asarray(qubo.Q, float), float(qubo.offset), X)
    return {"samples": X, "energies": E, "time_s": time.perf_counter() - t0, "n_proposals": R * n_steps * N, "c0": c0}


def uniform_sample(qubo, R: int, rng: np.random.Generator) -> dict:
    t0 = time.perf_counter()
    X = rng.integers(0, 2, size=(R, qubo.n))
    E = qubo_energies(np.asarray(qubo.Q, float), float(qubo.offset), X)
    return {"samples": X, "energies": E, "time_s": time.perf_counter() - t0, "n_proposals": R * qubo.n}
