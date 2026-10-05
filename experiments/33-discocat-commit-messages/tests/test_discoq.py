import numpy as np
from discoq.data import load, split, Vocab, LABELS, tokenize
from discoq.readers import Reader, loss_and_grad, sentence_bloch, train_adam, train_spsa, bloch, apply_1q
from discoq.baselines import TfidfLR, EmbeddingMLP, metrics
from qcore import get_backend, Circuit


def test_dataset_loads_and_labels_are_stripped():
    X, y = load(); assert len(X) > 2000 and set(y) == {0, 1, 2}
    Xm, ym = load(mask_leak=True); assert not any(t in ("fix", "feat", "refactor") for toks in Xm for t in toks)
    assert tokenize("Fix Leaderboard sort (#12)") == ["fix", "leaderboard", "sort", "12"]


def test_kernel_matches_qcore_statevector():
    rd = Reader("stairs", 5, L=4, seed=1); ids = [1, 2, 3, 4]
    c = Circuit(4)
    for t, w in enumerate(ids):
        a, b, cc = rd.theta[w]; c.rz(float(a), t); c.ry(float(b), t); c.rz(float(cc), t)
    for t in range(1, 4):
        c.cry(float(rd.phi[t]), t - 1, t); c.cx(t - 1, t)
    psi = get_backend("numpy").statevector(c)
    from qcore import Hamiltonian
    ref = [get_backend("numpy").expval(c, Hamiltonian([(1.0, "III" + P)])) for P in "XYZ"]
    assert np.allclose(rd.sentence_vector(ids), ref, atol=1e-9)


def test_spider_is_order_invariant_and_stairs_is_not():
    rd = Reader("spider", 6, L=5, seed=0); a = rd.circuit_probs([1, 2, 3, 4, 5]); b = rd.circuit_probs([5, 3, 1, 4, 2])
    assert np.allclose(a, b)
    rs = Reader("stairs", 6, L=5, seed=0); assert not np.allclose(rs.circuit_probs([1, 2, 3, 4, 5]), rs.circuit_probs([5, 3, 1, 4, 2]))


def test_parameter_shift_gradients_match_finite_differences():
    ids = [1, 3, 3, 5, 2]; y = 1
    for kind in ("stairs", "spider", "cups"):
        rd = Reader(kind, 6, L=5, seed=2); l, gt, gp, gb = loss_and_grad(rd, ids, y)
        def L():
            return -np.log(rd.circuit_probs(ids)[y] + 1e-12)
        o = rd.beta[0]; rd.beta[0] = o + 1e-5; lp = L(); rd.beta[0] = o - 1e-5; lm = L(); rd.beta[0] = o
        assert abs((lp - lm) / 2e-5 - gb) < 1e-5
        for w, g in gt.items():
            for j in range(3):
                o = rd.theta[w, j]; rd.theta[w, j] = o + 1e-5; lp = L(); rd.theta[w, j] = o - 1e-5; lm = L(); rd.theta[w, j] = o
                assert abs((lp - lm) / 2e-5 - g[j]) < 1e-5
        for t, g in gp.items():
            o = rd.phi[t]; rd.phi[t] = o + 1e-5; lp = L(); rd.phi[t] = o - 1e-5; lm = L(); rd.phi[t] = o
            assert abs((lp - lm) / 2e-5 - g) < 1e-5


def test_baselines_and_training_smoke():
    X, y = load(); rng = np.random.default_rng(0); Xtr, ytr, Xte, yte = split(X, y, rng)
    lr = TfidfLR().fit(Xtr[:400], ytr[:400]); m = metrics(lr.predict_proba(Xte[:200]), yte[:200]); assert 0 <= m["accuracy"] <= 1
    voc = Vocab(Xtr[:400]); mlp = EmbeddingMLP(voc, epochs=20).fit(Xtr[:400], ytr[:400]); assert mlp.predict_proba(Xte[:5]).shape == (5, 3)
    rd = Reader("spider", len(voc), L=4, seed=0); ids = [voc.ids(t) for t in Xtr[:40]]
    tr = train_adam(rd, ids, ytr[:40], rng, epochs=1, batch=20); assert len(tr) == 1
    tr2 = train_spsa(rd, ids, ytr[:40], rng, steps=3, batch=10); assert len(tr2) == 3
