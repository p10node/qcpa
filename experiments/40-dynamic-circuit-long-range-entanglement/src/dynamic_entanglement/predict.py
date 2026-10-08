"""Stim predictions of the GHZ quantities under the calibration noise model (noise.py), loss decompositions and a
homogeneous-chain extrapolation beyond the device size."""
from __future__ import annotations

import time

import numpy as np

from .analysis import ReadoutModel, strip_private, summarise_circuit_pair
from .circuits import Plan, frame_bits, ghz_positions, make_plan, stim_records, to_stim
from .noise import Calibration, NoiseModel, idle_qubit_time, plan_duration

MECHANISMS = {                     # switches of NoiseModel for each loss component
    "all": {},
    "readout_only": dict(gate1=False, gate2=False, reset=False, idle_noise=False),
    "gate_only": dict(readout=False, reset=False, idle_noise=False),
    "idle_only": dict(gate1=False, gate2=False, readout=False, reset=False),
    "noiseless": dict(gate1=False, gate2=False, readout=False, reset=False, idle_noise=False),
}


def stim_predict(plan: Plan, cal: Calibration, shots: int = 20_000, seed: int = 0, t_ff: float = 1e-6,
                 mitigate: bool = True, n_boot: int = 200, analysis_plan: Plan | None = None, **switches) -> dict:
    """Sample the Z and X circuits of `plan` under the noise model and run the same estimators as for the device
    (with `analysis_plan`'s frames if given — e.g. circuits.without_frame(plan) for the no-frame control)."""
    nm = NoiseModel(cal, t_ff=t_ff, **switches)
    t0 = time.perf_counter()
    cz = to_stim(plan, "Z", nm)
    cx = to_stim(plan, "X", nm)
    z = stim_records(cz, shots, seed, plan.n_mid)
    x = stim_records(cx, shots, seed + 1, plan.n_mid)
    ro = ReadoutModel.symmetric(cal.e_ro, "model") if mitigate else None
    out = summarise_circuit_pair(analysis_plan or plan, z, x, ro, n_boot=n_boot, seed=seed, z_is_samples=True)
    out = strip_private(out)
    out["stim_s"] = time.perf_counter() - t0
    out["shots"] = shots
    return out


def predict_all(plans: dict[str, Plan], cal_for: dict[str, Calibration], shots: int, seed: int, t_ff: float,
                mechanisms=("all", "readout_only", "gate_only", "idle_only")) -> dict:
    """{label: {mechanism: prediction}} for labelled plans; cal_for[label] is the calibration on its qubits."""
    out = {}
    for i, (lab, p) in enumerate(plans.items()):
        out[lab] = {}
        for mech in mechanisms:
            out[lab][mech] = stim_predict(p, cal_for[lab], shots, seed + 101 * i, t_ff,
                                          mitigate=(mech == "all"), **MECHANISMS[mech])
        out[lab]["duration_us"] = plan_duration(p, cal_for[lab], t_ff) * 1e6
        out[lab]["idle_qubit_us"] = idle_qubit_time(p, cal_for[lab], t_ff) * 1e6
    return out


def extrapolate(sizes, protocols=("unitary", "dynamic", "deferred"), shots: int = 4000, seed: int = 0,
                t_ff: float = 1e-6, cal_kw: dict | None = None, reuse: str = "reset", ladder: str = "centre",
                **switches) -> dict:
    """F_TG / F_pop on a homogeneous chain (median calibration) for sizes beyond any device."""
    out = {}
    for n in sizes:
        cal = Calibration.uniform(n, **(cal_kw or {}))
        out[str(n)] = {}
        for proto in protocols:
            p = make_plan(n, proto, reuse=reuse, ladder=ladder)
            r = stim_predict(p, cal, shots, seed + n, t_ff, mitigate=True, n_boot=100, **switches)
            out[str(n)][proto] = {k: r[v][k] for v in ("raw",) for k in ("F_TG", "F_pop", "zz_mean", "p_z", "x_all")}
            out[str(n)][proto].update({f"mit_{k}": r["mit"][k] for k in ("F_TG", "F_pop", "p_z", "x_all")})
            out[str(n)][proto]["F_pop_se"] = r["raw"]["F_pop_se"]
            out[str(n)][proto]["duration_us"] = plan_duration(p, cal, t_ff) * 1e6
    return out


def crossover(ext: dict, a: str = "dynamic", b: str = "unitary", key: str = "x_all") -> int | None:
    """Smallest size at which protocol a's `key` exceeds protocol b's (None: never on the grid)."""
    for n in sorted(ext, key=int):
        if ext[n][a][key] > ext[n][b][key]:
            return int(n)
    return None


# ----------------------------------------------------------------------------- exact model expectations (DEM)
def model_expectations(plan: Plan, cal: Calibration, t_ff: float = 1e-6, **switches) -> dict:
    """Exact (no sampling noise) ⟨Z_i Z_i+1⟩ (frame applied) and ⟨X^⊗n⟩ under the Pauli noise model, from Stim's
    detector error model: each generator is declared as an observable, and ⟨g⟩ = Π_e (1 − 2 p_e) over the independent
    error mechanisms e that flip it. PAULI_CHANNEL_1 / DEPOLARIZE2 are split into independent mechanisms by Stim's
    `approximate_disjoint_errors` (exact to first order in p, error O(p²) per channel). F_TG follows exactly."""
    import stim

    from .circuits import ghz_positions
    nm = NoiseModel(cal, t_ff=t_ff, **switches)
    pos = ghz_positions(plan)
    out = {}
    for basis in ("Z", "X"):
        c = to_stim(plan, basis, nm)
        total = plan.n_mid + plan.n
        fin = lambda q: stim.target_rec(plan.n_mid + q - total)
        mid = lambda j: stim.target_rec(j - total)
        obs = []
        if basis == "Z":
            for a, b in zip(pos[:-1], pos[1:]):
                fr = set(plan.frame_x[a]) ^ set(plan.frame_x[b])
                obs.append([fin(a), fin(b)] + [mid(j) for j in sorted(fr)])
        else:
            fz = set()
            for q in pos:
                fz ^= set(plan.frame_z[q])
            obs.append([fin(q) for q in pos] + [mid(j) for j in sorted(fz)])
        for k, targets in enumerate(obs):
            c.append("OBSERVABLE_INCLUDE", targets, k)
        dem = c.detector_error_model(approximate_disjoint_errors=True)
        logs = np.zeros(len(obs))
        for inst in dem.flattened():
            if inst.type != "error":
                continue
            p = inst.args_copy()[0]
            ks = [t.val for t in inst.targets_copy() if t.is_logical_observable_id()]
            for kk in ks:
                logs[kk] += np.log(abs(1 - 2 * p)) if p != 0.5 else -np.inf
        vals = np.exp(logs)
        if basis == "Z":
            out["zz"] = vals.tolist()
        else:
            out["x_all"] = float(vals[0])
            out["log_x_all"] = float(logs[0])
    zz = np.array(out["zz"])
    out["zz_mean"] = float(zz.mean())
    out["F_TG"] = float(1 - np.sum((1 - zz) / 2) - (1 - out["x_all"]) / 2)
    return out


def true_state_fidelity(plan: Plan, cal: Calibration, shots: int = 20_000, seed: int = 0, t_ff: float = 1e-6,
                        **switches) -> dict:
    """Model fidelity of the prepared state with |GHZ⟩ before readout: under Pauli noise every shot is E|GHZ⟩ for a
    Pauli E (after the frame), which is either |GHZ⟩ (all generators +1) or orthogonal to it, so F = P(all noiseless
    generator measurements = +1). The final readout error is excluded; mid-circuit readout errors are included
    (they corrupt the frame). Compare with the bounds F_TG ≤ F_pop computed from the noisy Z / X readout."""
    nm = NoiseModel(cal, t_ff=t_ff, **switches)
    c = to_stim(plan, "Z", nm, final="mpp")
    s = c.compile_sampler(seed=seed).sample(shots).astype(np.uint8)
    mid, g = s[:, :plan.n_mid], s[:, plan.n_mid:]
    pos = ghz_positions(plan)
    if plan.n_mid:
        f = frame_bits(mid, plan.frame_x)[:, pos]
        fz = frame_bits(mid, plan.frame_z)[:, pos]
        g = g.copy()
        g[:, :-1] ^= f[:, :-1] ^ f[:, 1:]
        g[:, -1] ^= (fz.sum(1) % 2).astype(np.uint8)
    ok = ~g.any(axis=1)
    F = float(ok.mean())
    return {"F_state": F, "F_state_se": float(np.sqrt(F * (1 - F) / shots)), "shots": shots}
