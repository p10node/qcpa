import numpy as np

from qec_decoders.stats import crossing_bootstrap, crossing_point, wilson


def test_wilson_known_values():
    _, lo, hi = wilson(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3
    ph, lo, hi = wilson(0, 100)
    assert ph == 0 and lo == 0 and abs(hi - 0.0370) < 1e-3


def test_crossing_of_power_laws_is_exact_in_log_log():
    p = np.array([0.002, 0.005, 0.02, 0.05])
    small = 0.1 * (p / 0.01)          # slope 1
    large = 0.1 * (p / 0.01) ** 2     # slope 2: better below 0.01, worse above
    pc, br, _ = crossing_point(p, small, large)
    assert abs(pc - 0.01) < 1e-12 and br == (0.005, 0.02)
    assert crossing_point(p, small, small / 2)[0] is None


def test_crossing_bootstrap_brackets_truth():
    p = np.array([0.002, 0.005, 0.02, 0.05])
    n = np.full(4, 100_000)
    small = np.round(0.1 * (p / 0.01) * n).astype(int)
    large = np.round(0.1 * (p / 0.01) ** 2 * n).clip(max=n).astype(int)
    bs = crossing_bootstrap(p, small, n, large, n, reps=200)
    assert bs["frac_with_crossing"] > 0.95 and bs["ci_lo"] < 0.01 < bs["ci_hi"]
