"""The offline device analysis (verifiable_rcs.hardware) on the stored ibm_fez record: derived numbers agree with the
record's own metrics, and the pairwise-decay interval stays finite when the deeper circuit has zero successes."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from verifiable_rcs.hardware import cp_interval, summarise

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "results" / "hardware" / "exp46-verifiable-rcs_ibm_fez_db3l1qslf4us73c1h0sg.json"


def test_clopper_pearson_edges():
    lo, hi = cp_interval(0, 40)
    assert lo == 0.0 and math.isclose(hi, 1 - 0.025 ** (1 / 40), rel_tol=1e-9)
    lo, hi = cp_interval(40, 40)
    assert hi == 1.0 and math.isclose(lo, 0.025 ** (1 / 40), rel_tol=1e-9)


@pytest.mark.skipif(not REC.exists(), reason="device record not present")
def test_summary_matches_record():
    s = summarise(REC, ROOT / "results" / "results.json", verify=False)
    import json
    M = json.loads(REC.read_text())["metrics"]
    for r in s["A"]:
        assert r["P"] == M["A"][r["label"]]["p_success"] and r["k"] == round(r["P"] * r["shots"])
    for sz, v in s["A_pairs"].items():
        for p in v["pairs"]:
            if p["k1"] and p["k2"]:
                assert p["eps_ci95"][0] < p["eps"] < p["eps_ci95"][1]
            elif p["k1"]:                                  # 0 successes at the deeper depth: a finite lower limit only
                assert p["eps"] is None and 0 < p["eps_ci95"][0] < 0.05 and p["eps_ci95"][1] == 1.0
    for lab, c in s["C"]["T_control"].items():
        assert math.isclose(c["lambda_T_k"], M["C"][lab]["metrics"]["lambda_T"], rel_tol=1e-9)
    x = s["anchor"]["X36_chain20_d08_s0"]
    assert math.isclose(x["ratio"], M["X36"]["X36_chain20_d08_s0"]["ratio"]) and x["shared_qubits"] is not None
    assert s["spectator"]["B"]["max_abs_z"] == max(abs(d["z_smallest_minus_largest"]) for d in M["B_same_patch_across_n"].values())
