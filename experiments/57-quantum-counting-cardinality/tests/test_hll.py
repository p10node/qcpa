"""HyperLogLog: bias and standard error against theory on a large random set."""
import numpy as np

from quantum_counting import hll as H
from quantum_counting.data import distinct_stream


def test_hll_bias_and_standard_error_match_theory():
    rng = np.random.default_rng(0)
    p, m = 10, 1024
    errs = {e: [] for e in H.ESTIMATORS}
    for r in range(60):
        stream = distinct_stream(50000, 2.0, rng)
        D = len(np.unique(stream))
        reg = H.registers(H.hash64(stream, salt=r), p)
        for e, f in H.ESTIMATORS.items():
            errs[e].append(f(reg) / D - 1)
    se = H.theory_rse(m)
    for e in ("ffgm", "ertl"):
        x = np.array(errs[e])
        assert abs(x.mean()) < 3 * se / np.sqrt(len(x))           # unbiased within 3 standard errors
        assert 0.75 * se < x.std(ddof=1) < 1.25 * se             # 1.04 / sqrt(m)


def test_hll_small_range_corrections_remove_raw_bias():
    p = 10
    raw, ffgm, ertl = [], [], []
    for r in range(40):
        reg = H.registers(H.hash64(np.arange(100, dtype=np.uint64), salt=1000 + r), p)
        raw.append(H.estimate_raw(reg) / 100 - 1)
        ffgm.append(H.estimate_ffgm(reg) / 100 - 1)
        ertl.append(H.estimate_ertl(reg) / 100 - 1)
    assert np.mean(raw) > 1.0                                 # the raw estimator is useless at D << m
    assert abs(np.mean(ffgm)) < 0.02 and abs(np.mean(ertl)) < 0.02


def test_hll_is_duplicate_insensitive_and_exact_rho():
    keys = np.arange(1000, dtype=np.uint64)
    h1 = H.hash64(keys, salt=5)
    h2 = H.hash64(np.concatenate([keys, keys[::-1], keys[:10]]), salt=5)
    assert np.array_equal(H.registers(h1, 8), H.registers(h2, 8))
    # rho = 1 + leading zeros of the q = 64 - p remaining bits, capped at q + 1
    p = 4
    u = np.uint64
    h = np.array([(u(3) << u(60)) | (u(1) << u(50)),       # register 3: 9 leading zeros in the field -> 10
                  u(5) << u(60),                           # register 5: empty field -> q + 1 = 61
                  (u(7) << u(60)) | (u(1) << u(59))],      # register 7: top field bit set -> 1
                 dtype=np.uint64)
    reg = H.registers(h, p)
    assert (reg[3], reg[5], reg[7]) == (10, 61, 1)
    assert reg.sum() == 72
