"""Smoke tests: the hardware script end to end on fake:fez (dry run + local rehearsal through qcore.hwjob) on a tiny
config, and the run.py pipeline pieces (build -> transpile -> Pauli-twin rehearsal -> analysis -> headline)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_hardware_script_dry_run_and_fake_submit(tmp_path):
    base = [sys.executable, str(ROOT / "scripts" / "hardware_run_ibm.py"), "--backend", "fake:fez", "--out", str(tmp_path),
            "--sizes", "20", "--a-depths", "2", "4", "--b-depths", "2", "--c-variants", "4:0", "4:4", "--anchor-depths",
            "--shots", "60", "--n-boot", "20"]
    r = subprocess.run(base, cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    dry = json.loads((tmp_path / "exp46-verifiable-rcs_dry_run.json").read_text())
    assert [it["swaps"] for it in dry["items"]] == [0] * 5
    assert all(it["n_2q"] == it["meta"]["n_2q_logical"] for it in dry["items"])
    assert dry["args"]["chip_info"]["patches"] and dry["args"]["opt_level"] == 1
    r = subprocess.run(base + ["--submit"], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    rec = json.loads((tmp_path / "exp46-verifiable-rcs_fake_fez_local.json").read_text())
    m = rec["metrics"]
    assert set(m["A"]) == {"A_n20_d02_s0", "A_n20_d04_s0"} and set(m["C"]) == {"C_n20_d04_k0_s0", "C_n20_d04_k4_s0"}
    for a in m["A"].values():
        assert 0.1 < a["p_success"] <= 1 and a["shots"] == 60
    for c in m["C"].values():
        assert 0.3 < c["metrics"]["lambda_det"] <= 1.0
    assert m["headline"]["rows"][0]["size"] == "n20"
    assert rec["fake"] is True and rec["job_id"] == "local"


def test_pipeline_product_split_and_analysis():
    from qcore import get_backend
    from qcore.hwjob import get_backend as hw, item_counts_from_pub, transpile_items
    from verifiable_rcs import jobs as J
    from verifiable_rcs.analysis import analyse_job, headline
    from verifiable_rcs.device import build_chip
    from verifiable_rcs.rehearsal import LocalPauliSampler
    be = hw("fake:fez")
    chip = build_chip(be)
    cfg = J.JobConfig(sizes=[40], a_depths=[2], b_depths=[2], c_variants=[(2, 0)], anchor_depths=[])
    specs = J.build_specs(chip, cfg, sv=get_backend("aer", seed=0), verbose=False)
    items = J.to_items(specs, be.num_qubits)
    transpile_items(items, be, 1, 0, False)
    smp = LocalPauliSampler(be, 80, seed=3, verbose=False)
    for it in items:
        item_counts_from_pub(it, smp.run([it.isa]).result()[0])
    b = next(it for it in items if it.meta["family"] == "B")
    comps = [c["qubits"] for c in smp.components(b.isa) if c["measured"]]
    patches = [set(b.meta["qubits"][i] for i in pos) for pos in b.meta["patch_positions"]]
    assert all(any(c <= p for p in patches) for c in comps)                  # no component spans two patches
    assert sum(len(c) for c in comps) == b.meta["n"]
    job = analyse_job(items, chip.cal, n_boot=20)
    assert job["A"]["A_n40_d02_s0"]["shots"] == 80
    assert np.isfinite(job["B"]["B_n40_d02_s0"]["product_ratio"])
    h = headline(job, 50.0, chip.n_chip)
    assert h["rows"][0]["n"] == b.meta["n"]


def test_stim_and_aer_stabilizer_twins_agree():
    """The two stabilizer engines of the rehearsal implement the same Pauli channels."""
    from qcore.hwjob import Item, get_backend as hw, item_counts_from_pub
    from verifiable_rcs import layered as L
    from verifiable_rcs.analysis import analyse_A
    from verifiable_rcs.device import build_chip
    from verifiable_rcs.rehearsal import LocalPauliSampler
    be = hw("fake:fez")
    chip = build_chip(be)
    reg = chip.region_for_size(20)[0]
    d = 4
    bw = L.haar_brickwork(reg, L.cz_layers_for(reg, chip.edges_in(reg), chip.colour, d), d, 0, chip.n_device)
    ops, target = L.clifford_twin_ops(bw, L.random_pauli_layer(reg, 0, d, chip.n_device), 0)
    qc = L.to_qiskit_full(ops, reg, chip.n_device, "twin")
    ps = []
    for eng in ("aer", "stim"):
        it = Item("t", qc, meta={"n": len(reg), "depth": d, "seed": 0}, exact={"target": target})
        item_counts_from_pub(it, LocalPauliSampler(be, 3000, seed=11, verbose=False, stabilizer_engine=eng).run([qc]).result()[0])
        ps.append(analyse_A(it))
    se = np.hypot(ps[0]["p_success_se"], ps[1]["p_success_se"])
    assert abs(ps[0]["p_success"] - ps[1]["p_success"]) < 4 * se
    assert 0.3 < ps[0]["p_success"] < 0.8
