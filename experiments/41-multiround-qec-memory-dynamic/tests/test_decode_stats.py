import math

import numpy as np
import pytest

from conftest import inject
from multiround_qec import stats
from multiround_qec.decode import MemoryModel, fit_uniform_p
from multiround_qec.stimgen import UniformNoise, moments


def _decode_one(m, c):
    rec = c.compile_sampler(seed=0).sample(1).astype(np.uint8)
    det, obs = m.detectors(rec)
    pred = m.matcher(UniformNoise(0.01)).decode_batch(det)[:, 0]
    return det[0], obs[0], pred[0]


def test_mwpm_on_known_syndromes():
    d, R = 5, 4
    m = MemoryModel(d, R, 0)
    nm = len(moments(m.circuit))
    # moment 3 = round 1's MR: an X right after it is a clean data error between rounds 1 and 2
    # one data flip mid-memory: two detectors fire in one round, MWPM finds it, no logical error
    det, obs, pred = _decode_one(m, inject(m.circuit, [(3, 4)]))
    assert det.sum() == 2 and obs == pred
    # one ancilla flip (= measurement error) in round 2: a timelike pair, no logical error
    det, obs, pred = _decode_one(m, inject(m.circuit, [(nm // 2, 3)]))
    assert det.sum() == 2 and obs == pred
    # (d+1)/2 data flips at once (incl. the observable's qubit): MWPM picks the lighter complement → logical failure
    det, obs, pred = _decode_one(m, inject(m.circuit, [(3, 4), (3, 6), (3, 8)]))
    assert obs != pred
    # (d−1)/2 flips: corrected
    det, obs, pred = _decode_one(m, inject(m.circuit, [(3, 6), (3, 8)]))
    assert obs == pred
    # the final-data detectors use the data record: a flip right before the final M on the last data qubit flips the
    # observable and one detector, and MWPM corrects it
    det, obs, pred = _decode_one(m, inject(m.circuit, [(nm - 2, 2 * d - 2)]))
    assert obs == 1 and pred == 1


def test_uniform_p_fit_recovers_p():
    m = MemoryModel(5, 4, 1)
    for p in (0.004, 0.02):
        rec = m.sample(UniformNoise(p), 20000, 3)
        det, _ = m.detectors(rec)
        f = fit_uniform_p([m], [det.sum(0)], [det.shape[0]])
        assert abs(f["p"] / p - 1) < 0.08 and f["ci"][0] < f["p"] < f["ci"][1]


def test_decoders_rank_as_expected_at_low_p():
    m = MemoryModel(5, 8, 0)
    rec = m.sample(UniformNoise(0.01), 20000, 5)
    mw = m.mwpm_fail(rec, m.matcher(UniformNoise(0.01))).mean()
    mv = m.majority_fail(rec).mean()
    gr = m.greedy_fail(rec).mean()
    assert mw < mv < gr          # space-time matching < final-data majority < per-round greedy lookup


def test_wilson_and_eps():
    p, lo, hi = stats.wilson(0, 4000)
    assert p == 0 and lo == 0 and 7e-4 < hi < 1e-3
    for R in (1, 4, 16):
        e = 0.01
        assert abs(stats.eps_from_ler(stats.ler_from_eps(e, R), R) - e) < 1e-12


def test_fit_eps_and_lambda_recover_truth():
    rng = np.random.default_rng(1)
    Rs, n, A = [1, 2, 4, 8], 50000, 0.97
    eps = {3: 0.02, 5: 0.008, 7: 0.0032}            # Λ = 2.5
    profs, ds = [], sorted(eps)
    for d in ds:
        ks = [rng.binomial(n, stats.ler_from_eps(eps[d], R, A)) for R in Rs]
        f = stats.fit_eps(Rs, ks, [n] * 4)
        assert f["ci"][0] / 1.02 <= eps[d] <= f["ci"][1] * 1.02        # 95 % interval, grid step 1 %
        profs.append(stats.profile_eps(Rs, ks, [n] * 4))
    g = stats.lambda_global(ds, profs)
    assert g["ci"][0] < 2.5 < g["ci"][1] and abs(math.log(g["lambda"] / 2.5)) < 0.1 and g["verdict"].startswith("below")
    pr = stats.lambda_pair(profs[0], profs[1])
    assert pr["ci"][0] < 2.5 < pr["ci"][1]


def test_newcombe():
    r = stats.newcombe_diff(60, 1000, 30, 1000)
    assert r["significant"] and r["ci"][0] < 0.03 < r["ci"][1]
    assert not stats.newcombe_diff(30, 1000, 31, 1000)["significant"]
