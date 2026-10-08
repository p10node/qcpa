"""Finer noise classes of the DEM fit (clifford_mipt.diagnostics): the three base classes cut from the all-class
tagged model equal analysis.DemTerms; Pauli parts add up; a fit with split classes recovers an injected scale."""
import numpy as np

from clifford_mipt.analysis import DemTerms
from clifford_mipt.device import Calibration
from clifford_mipt.diagnostics import CircuitData, fit
from clifford_mipt.model import make_spec, to_qiskit
from clifford_mipt.noise import StimModel
from clifford_mipt.replay import compile_affine


def _cal(n):
    q = range(n)
    ro = {i: 0.01 + 0.002 * i for i in q}           # symmetric: the sampler below flips every bit with the same probability
    return Calibration(readout=ro, ro10=dict(ro), ro01=dict(ro),
                       sx={i: 3e-4 * (1 + i % 3) for i in q}, t1={i: 120e-6 for i in q}, t2={i: (60 + 10 * i) * 1e-6 for i in q},
                       t_meas={i: 1.6e-6 for i in q}, cz={(i, i + 1): 0.003 + 0.001 * (i % 2) for i in range(n - 1)})


def _circ(n=8, p=0.3, T=6, shots=20000, scales=None, seed=3):
    spec = make_spec(n, p, T, seed=5)
    aff = compile_affine(spec)
    qc = to_qiskit(spec)
    cal = _cal(n)
    J = StimModel(qc, cal, scales=scales, readout="stim").sample_joint(shots, seed)
    keys, cnt = np.unique(J, axis=0, return_counts=True)
    counts = {"".join(map(str, k)): int(c) for k, c in zip(keys, cnt)}
    return {"label": spec.label, "spec": spec, "aff": aff, "isa": qc, "counts": counts, "phys": list(range(n))}, cal


BASE = {"gate": lambda r: r["kind"] in ("g1q", "gcz"), "idle": lambda r: r["kind"] == "idle", "readout": lambda r: r["kind"] == "readout"}


def test_base_classes_equal_demterms():
    c, cal = _circ()
    cd = CircuitData(c, cal)
    assert cd.D > 5
    T, _ = cd.terms(BASE)
    ref = DemTerms(c["isa"], cal, c["aff"], 1.5e-6)
    for lam in ([1.0, 1.0, 1.0], [2.0, 0.5, 1.5]):
        L = np.zeros(cd.D)
        for (ps, inc), l in zip(T, lam):
            L += inc @ np.log1p(-2 * l * ps)
        assert np.allclose(0.5 * (1 - np.exp(L)), ref.flip_prob(np.array(lam)), rtol=1e-9, atol=1e-12)


def test_pauli_parts_add_up():
    c, cal = _circ()
    cd = CircuitData(c, cal)
    g = lambda r: r["kind"] in ("g1q", "gcz")  # noqa: E731
    _, b = cd.terms({"all": g, "z": lambda r: "z" if g(r) else False, "xy": lambda r: "xy" if g(r) else False,
                     "idle": lambda r: r["kind"] == "idle", "iz": lambda r: "z" if r["kind"] == "idle" else False,
                     "ixy": lambda r: "xy" if r["kind"] == "idle" else False})
    assert np.isclose(b[1] + b[2], b[0]) and np.isclose(b[4] + b[5], b[3]) and b[1] > 0 and b[4] > 0


def test_split_fit_recovers_injected_gate_scale():
    """Gate noise ×2 injected; the fit with the gate class cut into Z and X/Y parts returns ≈ 2 for both."""
    cds = []
    for n, p, T, s in [(8, 0.3, 6, 3), (10, 0.3, 8, 4), (8, 0.2, 8, 5)]:
        c, cal = _circ(n, p, T, shots=40000, scales={"gate": 2.0}, seed=s)
        cds.append(CircuitData(c, cal))
    g = lambda r: r["kind"] in ("g1q", "gcz")  # noqa: E731
    cl = {"gz": lambda r: "z" if g(r) else False, "gxy": lambda r: "xy" if g(r) else False,
          "idle": lambda r: r["kind"] == "idle", "readout": lambda r: r["kind"] == "readout"}
    T = [cd.terms(cl)[0] for cd in cds]
    lam, _ = fit(T, [cd.k for cd in cds], [cd.S for cd in cds], 4)
    assert abs(lam[1] - 2) < 0.4 and abs(lam[0] - 2) < 1.0 and abs(lam[2] - 1) < 0.25 and abs(lam[3] - 1) < 0.15, lam
