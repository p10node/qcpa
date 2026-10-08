"""The device circuit and the decoder model are the same object: generator equivalence, noise insertion only adds
noise, and the qiskit conversion reproduces Stim's measurement record bit for bit (via the harness's joint reader)."""
import numpy as np
import pytest
import stim

from conftest import aer_records, inject
from multiround_qec.convert import stim_to_qiskit
from multiround_qec.decode import MemoryModel, uniform_circuit
from multiround_qec.stimgen import (Calibration, CalibrationNoise, UniformNoise, add_noise, memory_circuit, moments,
                                    pauli_twirl_idle)


@pytest.mark.parametrize("d,R", [(3, 1), (3, 4), (5, 3), (7, 2)])
def test_uniform_noise_reproduces_stim_generator_dem(d, R):
    p = 0.013
    gen = stim.Circuit.generated("repetition_code:memory", distance=d, rounds=R, after_clifford_depolarization=p,
                                 before_measure_flip_probability=p, after_reset_flip_probability=p).flattened()
    mine = add_noise(memory_circuit(d, R, 0), UniformNoise(p, idle_p=0.0))
    a = gen.detector_error_model(decompose_errors=True).flattened()
    b = mine.detector_error_model(decompose_errors=True).flattened()
    assert a.approx_equals(b, atol=1e-12)
    # with the idle depolarisation: same number of data-depolarisation channels as Stim's before-round noise
    gen2 = stim.Circuit.generated("repetition_code:memory", distance=d, rounds=R, before_round_data_depolarization=p)
    mine2 = add_noise(memory_circuit(d, R, 0), UniformNoise(0.0, idle_p=p))
    count = lambda c: sum(len(i.targets_copy()) for i in c.flattened() if i.name == "DEPOLARIZE1")  # noqa: E731
    assert count(gen2) == count(mine2) - (d - 1)          # mine also depolarises the reset ancillas in the final moment


def _toy_cal(n=9):
    return Calibration(readout={q: 0.01 + 0.001 * q for q in range(n)}, sx={q: 3e-4 for q in range(n)},
                       t1={q: 1e-4 for q in range(n)}, t2={q: 8e-5 for q in range(n)},
                       t_meas={q: 1.5e-6 for q in range(n)}, t_reset={q: 1.5e-6 for q in range(n)},
                       cz={(q, q + 1): 0.004 for q in range(n - 1)}, t_cz=8e-8, t_sx=2.4e-8)


@pytest.mark.parametrize("state", [0, 1])
def test_add_noise_only_inserts_noise(state):
    c = memory_circuit(5, 3, state)
    for model in (UniformNoise(0.01), CalibrationNoise(_toy_cal(), {q: q for q in range(9)}, t_ff=1e-6)):
        for ff in (False, True):
            noisy = add_noise(c, model, active_ff=ff)
            assert noisy.without_noise() == c
            assert noisy.num_measurements == c.num_measurements and noisy.num_detectors == c.num_detectors
    # the |1…1⟩ circuit is the |0…0⟩ circuit plus X on the data right after the initial reset
    assert memory_circuit(5, 3, 1).without_noise().num_measurements == memory_circuit(5, 3, 0).num_measurements


def test_uniform_template_is_the_noise_pass():
    for p in (1e-3, 0.02, 0.1234):
        assert uniform_circuit(5, 3, 1, p) == add_noise(memory_circuit(5, 3, 1), UniformNoise(p))


def test_calibration_noise_idle_sits_in_measure_moments():
    c = memory_circuit(3, 2, 0)
    noisy = add_noise(c, CalibrationNoise(_toy_cal(), {q: q for q in range(5)}))
    px, py, pz = pauli_twirl_idle(3e-6, 1e-4, 8e-5)
    chans = [i for i in noisy.flattened() if i.name == "PAULI_CHANNEL_1"]
    assert chans and all(np.allclose(i.gate_args_copy(), [px, py, pz]) for i in chans
                         if [t.value for t in i.targets_copy()] == [0, 2, 4])


def test_converter_registers_follow_the_record():
    c = memory_circuit(5, 3, 1)
    qc = stim_to_qiskit(c, idle_delay_dt={"MR": 100, "M": 50})
    assert [r.name for r in qc.cregs] == ["round00", "round01", "round02", "final"]
    assert [r.size for r in qc.cregs] == [4, 4, 4, 5]
    ops = qc.count_ops()
    assert ops["measure"] == c.num_measurements and ops["reset"] == 12 and ops["x"] == 5 and ops["cx"] == 24
    assert ops["delay"] == 3 * 5 + 4                         # data idle in each MR moment, ancillas in the final one
    assert "reset" not in [i.operation.name for i in qc.data[:6]]   # the initial R on fresh qubits is dropped


def _random_clifford_stim(rng, n=4, layers=8) -> stim.Circuit:
    c = stim.Circuit()
    for _ in range(layers):
        kind = rng.choice(["H", "X", "CX", "M", "R", "MR"])
        qs = list(rng.permutation(n))
        if kind == "CX":
            c.append("CX", [int(q) for q in qs[:2]])
        else:
            c.append(kind, [int(q) for q in qs[:int(rng.integers(1, n + 1))]])
        c.append("TICK")
    c.append("M", list(range(n)))
    return c


@pytest.mark.parametrize("seed", range(6))
def test_converter_matches_stim_on_random_circuits(seed):
    """Random H/X/CX/M/R/MR circuits: Aer (stabilizer, via SamplerV2 and the harness's joint reader) and Stim give the
    same set of measurement records and the same distribution (total-variation distance within sampling noise)."""
    rng = np.random.default_rng(seed)
    c = _random_clifford_stim(rng)
    shots = 3000
    a = aer_records(stim_to_qiskit(c, initial_reset=True), shots=shots, seed=seed)
    s = c.compile_sampler(seed=seed).sample(shots).astype(np.uint8)
    ka = {r.tobytes(): 0 for r in a}
    for r in a:
        ka[r.tobytes()] += 1
    ks = {r.tobytes(): 0 for r in s}
    for r in s:
        ks[r.tobytes()] += 1
    assert set(ka) == set(ks)
    tv = 0.5 * sum(abs(ka.get(k, 0) - ks.get(k, 0)) for k in set(ka) | set(ks)) / shots
    assert tv < 0.06 + 0.5 * np.sqrt(len(ka) / shots)


@pytest.mark.parametrize("d,R,state", [(3, 2, 0), (3, 3, 1), (5, 2, 1)])
def test_converter_reproduces_memory_records_with_injected_errors(d, R, state):
    """Deterministic X 'errors' at random moments: the device circuit's record equals Stim's, so the detectors the
    decoder sees are the ones Stim defines."""
    m = MemoryModel(d, R, state)
    rng = np.random.default_rng(d * 10 + R + state)
    nmom = len(moments(m.circuit))
    for trial in range(4):
        errs = [(int(rng.integers(0, nmom - 1)), int(rng.integers(0, 2 * d - 1))) for _ in range(trial)]
        c = inject(m.circuit, errs)
        want = c.compile_sampler(seed=1).sample(1).astype(np.uint8)[0]
        got = aer_records(stim_to_qiskit(c, idle_delay_dt={"MR": 64, "M": 32}), shots=8)
        assert (got == want).all(), (errs, got[0], want)
        if not errs:
            det, obs = m.detectors(got)
            assert not det.any() and not obs.any()


def test_biased_calibration_uses_readout_asymmetry():
    cal = _toy_cal()
    cal.ro10 = {q: 0.002 for q in range(9)}
    cal.ro01 = {q: 0.02 for q in range(9)}
    c = memory_circuit(3, 2, 1)
    noisy = add_noise(c, CalibrationNoise(cal, {q: q for q in range(5)}, state=1))
    flips = {}
    for inst in noisy.flattened():
        if inst.name == "X_ERROR":
            for t in inst.targets_copy():
                flips.setdefault(t.value, set()).add(round(inst.gate_args_copy()[0], 6))
    assert flips[1] == {0.002} and flips[3] == {0.002}             # ancillas: P(1|0) for readout and reset
    assert 0.02 in flips[0] and 0.02 in flips[4]                    # |1…1⟩ data read with P(0|1)
    tw = add_noise(c, CalibrationNoise(cal, {q: q for q in range(5)}, state=1, idle_model="twirled"))
    assert all(i.gate_args_copy()[0] in (cal.readout[t.value] for t in i.targets_copy())
               for i in tw.flattened() if i.name == "X_ERROR")
