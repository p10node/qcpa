import itertools

import numpy as np

from qec_decoders.codes import css_code, dem_to_matrices, make_circuit
from qec_decoders.decoders import BpOsdGroup, ILPDecoder, MWPMDecoder, matching_graph_ilp


def _surface3(p=1e-2):
    c = make_circuit(3, p)
    return c, dem_to_matrices(c.detector_error_model(decompose_errors=False))


def test_ilp_matches_brute_force_on_tiny_codes():
    rng = np.random.default_rng(0)
    for _ in range(10):
        H = rng.integers(0, 2, size=(5, 10)).astype(np.uint8)
        w = rng.uniform(0.5, 3.0, size=10)
        ilp = ILPDecoder(H, w)
        allE = np.array(list(itertools.product([0, 1], repeat=10)), dtype=np.uint8)
        synd = (allE.astype(int) @ H.T) % 2
        cost = allE @ w
        for s in np.unique(synd, axis=0)[:8]:
            best = cost[np.all(synd == s, axis=1)].min()
            e, W, st = ilp.decode(s.astype(np.uint8))
            assert np.array_equal((H.astype(int) @ e) % 2, s)
            assert abs(W - best) < 1e-6, (W, best, st)


def test_bposd_returns_syndrome_consistent_correction_on_random_syndromes():
    rng = np.random.default_rng(1)
    code = css_code("bb72")
    g = BpOsdGroup(code.HZ, np.full(code.n, 0.05))
    for _ in range(30):
        e = rng.integers(0, 2, size=code.n).astype(np.uint8)          # uniformly random syndrome in the image
        s = (code.HZ.astype(int) @ e % 2).astype(np.uint8)
        outs, _ = g.decode(s)
        for m in ("bposd0", "bposd_cs"):
            assert np.array_equal((code.HZ.astype(int) @ outs[m]) % 2, s)
    _, dm = _surface3()
    g = BpOsdGroup(dm.H, dm.priors)
    for _ in range(30):
        e = (rng.random(dm.H.shape[1]) < 0.05).astype(np.uint8)
        s = (dm.H.astype(int) @ e % 2).astype(np.uint8)
        outs, _ = g.decode(s)
        assert np.array_equal((dm.H.astype(int) @ outs["bposd_cs"]) % 2, s)


def test_zero_syndrome_decodes_to_nothing():
    c, dm = _surface3()
    z = np.zeros(dm.H.shape[0], dtype=np.uint8)
    outs, conv = BpOsdGroup(dm.H, dm.priors).decode(z)
    assert conv and all(not v.any() for v in outs.values())
    assert not MWPMDecoder(c).decode_batch(z[None, :]).any()
    assert not ILPDecoder(dm.H, dm.weights).decode(z)[0].any()


def test_mwpm_is_exact_on_its_own_matching_graph():
    """PyMatching's matching weight equals the ILP optimum over the same graph."""
    c, _ = _surface3(1e-2)
    mw = MWPMDecoder(c)
    ilp = matching_graph_ilp(mw.matching, c.num_detectors)
    det, _ = c.compile_detector_sampler(seed=5).sample(400, separate_observables=True)
    checked = 0
    for s in det.astype(np.uint8):
        if not s.any():
            continue
        _, w_mwpm = mw.decode_with_weight(s)
        _, w_ilp, st = ilp.decode(s)
        assert st == "optimal"
        assert abs(w_mwpm - w_ilp) <= 1e-3 * max(1.0, w_ilp), (w_mwpm, w_ilp)
        checked += 1
        if checked == 40:
            break
    assert checked == 40


def test_bposd_equals_ilp_when_osd_is_exhaustive():
    """Repetition code n = 7 (one non-pivot bit): OSD-CS enumerates the whole coset -> exact min weight."""
    n = 7
    H = np.zeros((n - 1, n), dtype=np.uint8)
    for i in range(n - 1):
        H[i, i] = H[i, i + 1] = 1
    g = BpOsdGroup(H, np.full(n, 0.1))
    ilp = ILPDecoder(H, np.full(n, np.log(0.9 / 0.1)))
    for bits in itertools.product([0, 1], repeat=n - 1):
        s = np.array(bits, dtype=np.uint8)
        outs, _ = g.decode(s)
        e_ilp, _, _ = ilp.decode(s)
        assert outs["bposd_cs"].sum() == e_ilp.sum()


def test_bposd_cs_close_to_ilp_on_bb72_low_p():
    """At p = 0.02 BP+OSD-CS finds a minimum-weight correction on almost every shot, never a lighter one."""
    code = css_code("bb72")
    rng = np.random.default_rng(7)
    g = BpOsdGroup(code.HZ, np.full(code.n, 0.02))
    ilp = ILPDecoder(code.HZ, np.ones(code.n))
    same, tot = 0, 0
    for _ in range(150):
        e = (rng.random(code.n) < 0.02).astype(np.uint8)
        s = (code.HZ.astype(int) @ e % 2).astype(np.uint8)
        if not s.any():
            continue
        outs, _ = g.decode(s)
        e_ilp, w_ilp, _ = ilp.decode(s)
        w = int(outs["bposd_cs"].sum())
        assert w >= round(w_ilp)
        same += w == round(w_ilp)
        tot += 1
    assert tot > 50 and same / tot >= 0.95
