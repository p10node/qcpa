"""Offline hardware analysis (krylov_qd.hwanalysis): closed-form sector fraction, effective-rate fit, helpers."""
import math

import numpy as np

from krylov_qd import hwanalysis as hw
from krylov_qd.models import FAMILIES, U64
from krylov_qd.pipeline import noise_model_draw
from krylov_qd.states import DenseState


def test_sector_fraction_closed_form_matches_noise_model_draw():
    model = FAMILIES["xxz_d1"].model(10)
    neel = int("0101010101", 2)
    states = [DenseState(np.array([neel], dtype=U64), np.array([1.0]))] * 3
    n_cz, e2, e_ro, shots = [0, 40, 120], 4e-3, 1.5e-2, 40000
    x = noise_model_draw(model, states, shots, n_cz, e2, e_ro)(np.random.default_rng(3))
    for j, c in enumerate(n_cz):
        p = hw.sector_fraction_model(10, 5, c, e2, e_ro)
        mc = model.sector_ok(x[j * shots:(j + 1) * shots]).mean()
        assert abs(mc - p) < 4 * math.sqrt(p * (1 - p) / shots)
    assert abs(hw.readout_survival(10, 5, 0.0) - 1.0) < 1e-15


def test_effective_rate_fit_recovers_rate():
    n, e = 24, 5e-3
    ncz = np.array([0, 93, 162, 231, 300])
    u = math.comb(n, 12) / 2 ** n
    R0 = 0.8
    F = (1 - e) ** ncz
    N = np.full(5, 10 ** 7)
    k = np.round(N * (R0 * F + (1 - F) * u))
    assert abs(hw._fit_eeff(k, N, ncz, u) - e) < 2e-5


def test_equivalent_size_and_diff_ci():
    Ks, es = [16, 64, 256], [0.4, 0.2, 0.1]
    assert hw.equivalent_size((Ks, es), 0.5) == 16.0
    assert abs(hw.equivalent_size((Ks, es), 0.2) - 64) < 1e-9
    assert abs(hw.equivalent_size((Ks, es), math.sqrt(0.2 * 0.1)) - 128) < 1e-6      # log-log midpoint
    assert hw.equivalent_size((Ks, es), 0.05) is None
    d = hw.diff_ci([1.0, 1.0], [0.25, 0.75])
    assert abs(d["median"] - 0.5) < 1e-12 and d["n_pairs"] == 4 and d["p_le_0"] == 0.0


def test_readout_from_j0_and_device_pools():
    R = {"items": [
        {"meta": {"family": "xxz_d1", "n": 4, "j": 0, "psi0": "neel", "graph": "chain"},
         "counts": {"0101": 90, "0001": 6, "0111": 4}},
        {"meta": {"family": "tfim_h1_z", "n": 4, "j": 0, "psi0": "zero", "graph": "chain"},
         "counts": {"0000": 98, "1000": 2}}]}
    r = hw.readout_from_j0(R)["4"]
    assert abs(r["xxz_d1"]["p10_mean"] - 0.03) < 1e-12          # site 1 flips 1→0 in 6 of 100 shots, site 3 never
    assert abs(r["xxz_d1"]["p01_mean"] - 0.02) < 1e-12          # site 2 flips 0→1 in 4 of 100 shots, site 0 never
    assert r["tfim_h1_z"]["argmax_site"] == 0
    pools = hw.device_pools(R)
    assert pools[("xxz_d1", 4)][0].size == 100
    assert np.sum(pools[("xxz_d1", 4)][0] == U64(0b0101)) == 90


def test_submitted_layouts_reads_pending_record(tmp_path):
    """--job must analyse the qubits that ran: the chain layouts come from the pending record, longest-first irrelevant."""
    import json, sys, types
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import hardware_run_ibm as H
    rec = {"items": [{"meta": {"graph": "chain", "n": 12, "path": [1, 2, 3], "j": 0}},
                     {"meta": {"graph": "chain", "n": 12, "path": [9, 9, 9], "j": 1}},
                     {"meta": {"graph": "chain", "n": 24, "path": list(range(24)), "j": 0}}]}
    (tmp_path / f"{H.NAME}_pending_abc.json").write_text(json.dumps(rec))
    args = types.SimpleNamespace(job="abc", out=str(tmp_path))
    got = H.submitted_layouts(args)
    assert got == {("chain", 12): [1, 2, 3], ("chain", 24): list(range(24))}
    assert H.submitted_layouts(types.SimpleNamespace(job=None, out=str(tmp_path))) == {}
