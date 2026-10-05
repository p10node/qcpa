import numpy as np
from qcore import Circuit, Hamiltonian, NoiseModel, get_backend
from qcore.ir import GATE_SPEC
from qcore.noise import amplitude_damping, depolarizing
from noisy_wsqaoa.density_fast import FastDensityBackend


def random_circuit(n, n_gates, rng):
    names = [g for g in GATE_SPEC if g not in ("measure", "reset") and GATE_SPEC[g][0] <= 2]
    c = Circuit(n)
    for _ in range(n_gates):
        name = names[rng.integers(len(names))]; nq, npar = GATE_SPEC[name]
        c.add(name, *[int(q) for q in rng.choice(n, nq, replace=False)], params=list(rng.uniform(-3, 3, npar)))
    return c


def test_fast_density_equals_qcore_density():
    rng = np.random.default_rng(0)
    models = [None, NoiseModel.depolarizing_model(0.02, 0.2), NoiseModel.depolarizing_model(0.1, 1.0),
              NoiseModel(one_qubit=amplitude_damping(0.05), two_qubit=depolarizing(0.1, 2))]   # non-depolarising -> fallback path
    for _ in range(3):
        c = random_circuit(4, 50, rng)
        for nm in models:
            a = get_backend("density", noise=nm).density_matrix(c)
            b = FastDensityBackend(noise=nm).density_matrix(c)
            np.testing.assert_allclose(a, b, atol=1e-12)


def test_fast_density_purity_and_expval():
    rng = np.random.default_rng(1)
    c = random_circuit(4, 40, rng); nm = NoiseModel.depolarizing_model(0.01)
    H = Hamiltonian.ising(4, {0: 0.3}, {(0, 1): 1.0, (2, 3): -0.5})
    ref, fast = get_backend("density", noise=nm), FastDensityBackend(noise=nm)
    assert abs(ref.purity(c) - fast.purity(c)) < 1e-12
    assert abs(ref.expval(c, H) - fast.expval(c, H)) < 1e-12
