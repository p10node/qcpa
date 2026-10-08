"""Diagnostics of the detector-error-model fit on a device record (used by scripts/reanalyse_hardware.py).

The fit of analysis.py has three noise classes (gate / idle / readout) with one scale each. On a device the classes
can be wrong in shape, not only in size, and a misplaced error then lands in whichever class can absorb it. These
helpers re-cut the same tagged Stim noise model of an ISA circuit (noise.StimModel) into finer classes and refit:

  * by instruction kind: 1q pulses vs CZ; by Pauli part (Z-type vs X/Y-type components of each channel);
  * by context: gates on a qubit measured mid-circuit since its last CZ ("after measurement") vs the rest;
    mid-circuit vs final readout; 10-qubit blocks of the chain;
  * extra classes: an X flip of each mid-circuit-measured qubit with the T1 decay probability over the measurement
    window ("meas_decay"), and a chain-uniform copy of the spectator idle channel (median T1/T2 instead of the
    qubit's own; split into Z and X/Y parts).

Every noise instruction keeps its unique tag, so the mechanisms of different instructions are never merged and each
class scales linearly, exactly as in analysis.DemTerms. A class is a predicate on the instruction record returned by
`noise_records`; it returns True (keep the instruction), False, or one of 'z' / 'xy' / 'uniform' / 'uz' / 'uxy' (keep
that part / the uniform copy). Pearson χ² of the detector flip counts at the fitted scales measures how well a class
set describes the data; the shot bootstrap measures shot noise only.
"""
from __future__ import annotations

import math

import numpy as np
import stim
from scipy import optimize, sparse

from .analysis import records_from_counts
from .noise import StimModel
from .replay import evaluate

ZONLY2 = (2, 11, 14)          # IZ, ZI, ZZ in Stim's PAULI_CHANNEL_2 argument order


def noise_records(model: StimModel, aff, decay_cal=None, t_extra: float = 1.5e-6) -> list[dict]:
    """The tagged all-class model as a list of instruction records {inst, kind, q (physical), fresh, mid}.
    kind: None (no noise), 'g1q', 'gcz', 'idle', 'readout' (an M with a flip probability), 'decay' (inserted when
    decay_cal is given: X_ERROR((1 − e^{−t/T1})/2) on the qubit right after each mid-circuit M, t = t_meas + t_extra).
    fresh: the gate acts on a qubit measured mid-circuit since that qubit's last CZ."""
    phys = model.qubits
    out, fresh, k_meas = [], set(), 0
    for inst in model.circuit:
        nm = inst.name
        ts = [t.value for t in inst.targets_copy()]
        rec = {"inst": inst, "kind": None, "q": [phys[t] for t in ts], "fresh": False, "mid": None}
        if nm == "M":
            assert len(ts) == 1
            j = int(model.rec_joint[k_meas])
            k_meas += 1
            mid = j < aff.n_mid
            rec["mid"] = mid
            rec["kind"] = "readout" if inst.gate_args_copy() else None
            out.append(rec)
            if mid:
                fresh.add(phys[ts[0]])
                if decay_cal is not None:
                    q = phys[ts[0]]
                    p = (1 - math.exp(-(decay_cal.t_meas[q] + t_extra) / decay_cal.t1[q])) / 2
                    out.append({"inst": stim.CircuitInstruction("X_ERROR", [stim.GateTarget(ts[0])], [p], tag=f"d{k_meas}"),
                                "kind": "decay", "q": [q], "fresh": True, "mid": True})
            continue
        if nm == "DEPOLARIZE1":
            rec["kind"] = "g1q"
            rec["fresh"] = rec["q"][0] in fresh
        elif nm == "DEPOLARIZE2":
            rec["kind"] = "gcz"
            rec["fresh"] = any(x in fresh for x in rec["q"])
            for x in rec["q"]:
                fresh.discard(x)
        elif nm == "PAULI_CHANNEL_1":
            rec["kind"] = "idle"
        out.append(rec)
    return out


def _uniform_idle(inst, uniform: dict) -> list[float]:
    t = uniform["t"]
    a = 1 - math.exp(-t / uniform["t1"])
    b = 1 - math.exp(-t / uniform["t2"])
    return [a / 4, a / 4, max(b / 2 - a / 4, 0.0)]


def channel_args(inst, part: str, uniform: dict | None = None) -> tuple[str, list[float]] | None:
    """(name, args) of the restricted channel: part 'z' / 'xy' of DEPOLARIZE1/2, PAULI_CHANNEL_1, X_ERROR; 'uniform',
    'uz', 'uxy' = the chain-uniform copy of an idle channel (whole / Z part / X-Y part)."""
    nm, a = inst.name, inst.gate_args_copy()
    if part in ("uniform", "uz", "uxy"):
        px, py, pz = _uniform_idle(inst, uniform)
        return "PAULI_CHANNEL_1", {"uniform": [px, py, pz], "uz": [0, 0, pz], "uxy": [px, py, 0]}[part]
    if nm == "DEPOLARIZE1":
        p = a[0] / 3
        return "PAULI_CHANNEL_1", ([0, 0, p] if part == "z" else [p, p, 0])
    if nm == "PAULI_CHANNEL_1":
        return "PAULI_CHANNEL_1", ([0, 0, a[2]] if part == "z" else [a[0], a[1], 0])
    if nm == "DEPOLARIZE2":
        p = a[0] / 15
        return "PAULI_CHANNEL_2", [(p if (i in ZONLY2) == (part == "z") else 0.0) for i in range(15)]
    if nm == "X_ERROR":
        return ("X_ERROR", a) if part == "xy" else None
    raise ValueError(nm)


def marginal(name: str, args: list[float]) -> float:
    """Σ over the targeted qubits of the per-qubit marginal Pauli-error probability of one channel."""
    if name == "DEPOLARIZE1":
        return args[0]
    if name == "DEPOLARIZE2":
        return 2 * 12 / 15 * args[0]
    if name == "PAULI_CHANNEL_1":
        return float(sum(args))
    if name == "PAULI_CHANNEL_2":                # IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ
        # argument i is the pair (a, b) with i = 4a + b − 1 (0 = I): first qubit hit iff a ≥ 1, second iff b ≠ 0
        return sum(args[3:]) + sum(args[i] for i in range(15) if (i + 1) % 4 != 0)
    if name == "X_ERROR":
        return args[0]
    return 0.0


def class_circuit(recs: list[dict], keep, uniform: dict | None = None) -> tuple[stim.Circuit, float]:
    """Stim circuit with only the noise selected by keep(rec) (other noise removed, M kept noiseless), and the sum of
    per-qubit marginal error probabilities of the kept channels (readout: flip probability per kept M)."""
    c = stim.Circuit()
    tot = 0.0
    for r in recs:
        inst = r["inst"]
        nm = inst.name
        if r["kind"] is None:
            c.append(inst)
            continue
        k = keep(r)
        if nm == "M":
            if k:
                c.append(inst)
                tot += inst.gate_args_copy()[0]
            else:
                c.append("M", inst.targets_copy())
            continue
        if not k:
            continue
        if k is True:
            c.append(inst)
            tot += marginal(nm, inst.gate_args_copy())
            continue
        na = channel_args(inst, k, uniform)
        if na is not None:
            c.append(stim.CircuitInstruction(na[0], inst.targets_copy(), na[1], tag=inst.tag + ("u" if k in ("uniform", "uz", "uxy") else "")))
            tot += marginal(*na)
    return c, tot


def mechanisms(c: stim.Circuit, model: StimModel, supports, D: int) -> tuple[np.ndarray, sparse.csr_matrix]:
    c = c.copy()
    K = len(model.rec_joint)
    for j, sup in supports:
        ks = [int(model.joint_rec[j])] + [int(model.joint_rec[i]) for i in sup]
        c.append("DETECTOR", [stim.target_rec(k - K) for k in ks])
    dem = c.detector_error_model(approximate_disjoint_errors=True, allow_gauge_detectors=False)
    ps, rows, cols = [], [], []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        d = [t.val for t in inst.targets_copy() if t.is_relative_detector_id()]
        if d:
            rows += d
            cols += [len(ps)] * len(d)
            ps.append(inst.args_copy()[0])
    return np.array(ps), sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(D, len(ps)))


class CircuitData:
    """One circuit of a device record: detectors ('headline' = analysis.py's, or 'all' = also final bits determined
    by earlier final bits, the only detectors of the p = 0 circuits), flip counts, and the noise-instruction records."""

    def __init__(self, c: dict, cal, t_extra: float = 1.5e-6, which: str = "headline", decay_cal=None):
        self.label, self.spec, self.aff, self.chain = c["label"], c["spec"], c["aff"], c["phys"]
        aff = self.aff
        B, w = records_from_counts(c["counts"], self.spec.M)
        self.supports = aff.detector_supports(which)
        self.D = len(self.supports)
        self.w = w.astype(float)
        self.S = float(w.sum())
        if self.D:
            wrong = evaluate(aff, B)["wrong"]
            self.Wd = wrong[:, np.array([j for j, _ in self.supports], dtype=int)].astype(float)
            self.k = self.w @ self.Wd
        dep = aff.A.any(axis=1)
        ro_const = {int(j): int(aff.const[j]) for j in np.flatnonzero((~aff.random) & (~dep))}
        self.isa, self.cal, self.t_extra, self.ro_const = c["isa"], cal, t_extra, ro_const
        self.model = StimModel(c["isa"], cal, t_extra=t_extra, tag=True, ro_const=ro_const)
        self.recs = noise_records(self.model, aff, decay_cal, t_extra)
        self.n_idle = sum(1 for r in self.recs if r["kind"] == "idle")

    def terms(self, classes: dict, uniform: dict | None = None) -> tuple[list, list[float]]:
        """Per class: (mechanism probabilities, detector incidence) and the class's summed marginal error."""
        T, base = [], []
        for keep in classes.values():
            c, tot = class_circuit(self.recs, keep, uniform)
            base.append(tot)
            T.append(mechanisms(c, self.model, self.supports, self.D) if self.D else (np.zeros(0), None))
        return T, base


def synthetic_counts(cd: "CircuitData", scales: dict, shots: int, seed: int) -> np.ndarray:
    """Detector flip counts of `shots` samples of the circuit's own noise model with the classes scaled by `scales`
    (the closure test: the data are then exactly of the fitted family when the class set contains the truth)."""
    m = StimModel(cd.isa, cd.cal, scales=scales, t_extra=cd.t_extra, ro_const=cd.ro_const)
    J = m.sample_joint(shots, seed)
    cols = np.array([j for j, _ in cd.supports], dtype=int)
    return evaluate(cd.aff, J)["wrong"][:, cols].sum(axis=0).astype(float)


def flip_prob(terms, lam) -> np.ndarray:
    D = next(inc.shape[0] for _, inc in terms if inc is not None)
    L = np.zeros(D)
    for (ps, inc), l in zip(terms, lam):
        if ps.size:
            L += inc @ np.log1p(-2 * np.clip(l * ps, 0.0, 0.4999))
    return 0.5 * (1 - np.exp(L))


def nll(theta, T, ks, Ss) -> float:
    lam = np.exp(theta)
    tot = 0.0
    for t, k, S in zip(T, ks, Ss):
        P = np.clip(flip_prob(t, lam), 1e-12, 1 - 1e-12)
        tot -= float((k * np.log(P) + (S - k) * np.log1p(-P)).sum())
    return tot


def fit(T, ks, Ss, ncls: int, fixed: dict | None = None, bound: float = 6.0) -> tuple[np.ndarray, float]:
    """Composite-likelihood fit of the class scales (log scale in [−6, bound]); fixed = {class index: value}."""
    fixed = fixed or {}
    free = [i for i in range(ncls) if i not in fixed]

    def theta(x):
        th = np.zeros(ncls)
        for i, v in fixed.items():
            th[i] = math.log(v)
        th[free] = x
        return th

    res = optimize.minimize(lambda x: nll(theta(x), T, ks, Ss), np.zeros(len(free)), method="L-BFGS-B",
                            bounds=[(-6.0, bound)] * len(free), options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 1000})
    return np.exp(theta(res.x)), float(res.fun)


def pearson(T, ks, Ss, lam) -> tuple[float, int, list[np.ndarray]]:
    chi, D, zs = 0.0, 0, []
    for t, k, S in zip(T, ks, Ss):
        P = flip_prob(t, lam)
        z = (k - S * P) / np.sqrt(S * P * (1 - P))
        zs.append(z)
        chi += float((z ** 2).sum())
        D += len(k)
    return chi, D, zs


def bootstrap(circs: list[CircuitData], T, ncls: int, n_boot: int, seed: int, fixed: dict | None = None) -> np.ndarray:
    """Shot bootstrap (shots resampled within each circuit, refit from a cold start), as analysis.analyse_circuits."""
    rng = np.random.default_rng([seed, 4901])
    Ss = [c.S for c in circs]
    out = []
    for _ in range(n_boot):
        kb = [rng.multinomial(int(c.S), c.w / c.S).astype(float) @ c.Wd for c in circs]
        out.append(fit(T, kb, Ss, ncls, fixed)[0])
    return np.array(out)
