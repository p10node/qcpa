"""How stale is the frozen twin? Every earlier hardware run in this repo (experiments 16, 34, 36, 37, 38) stored the
device's calibration medians on the physical qubits it used. This compares them, read-only, with what the fake
backend (the twin those runs were rehearsed on) says about exactly the same qubits — no QPU time needed."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

EXPERIMENTS = Path(__file__).resolve().parents[3]
FIELDS = ["readout_error_median", "t1_median_us", "t2_median_us", "two_qubit_error_median"]


def _fake(backend_name: str):
    from qiskit_ibm_runtime import fake_provider
    key = backend_name.replace("ibm_", "")
    cls = {"fez": "FakeFez", "marrakesh": "FakeMarrakesh", "kingston": "FakeKingston", "torino": "FakeTorino"}.get(key)
    return getattr(fake_provider, cls)() if cls else None


def twin_medians(be, qubits: list[int]) -> dict:
    """Same definitions as qcore.hwjob.calibration_snapshot, on the fake backend's frozen properties."""
    props = be.properties()
    qs = sorted(set(qubits))
    e2 = []
    for g in props.gates:
        if len(g.qubits) == 2 and all(q in qs for q in g.qubits):
            e = next((p.value for p in g.parameters if p.name == "gate_error"), None)
            if e is not None:
                e2.append(e)
    return {"readout_error_median": float(np.median([props.readout_error(q) for q in qs])),
            "t1_median_us": float(np.median([props.t1(q) for q in qs]) * 1e6),
            "t2_median_us": float(np.median([props.t2(q) for q in qs]) * 1e6),
            "two_qubit_error_median": float(np.median(e2)) if e2 else None,
            "last_update": str(props.last_update_date)}


def earlier_runs(root: Path = EXPERIMENTS) -> list[dict]:
    rows = []
    for p in sorted(root.glob("*/results/hardware/*.json")):
        if p.parts[-4].startswith("43-") or any(s in p.name for s in ("dry_run", "pending", "fake")):
            continue
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        cal = d.get("calibration") or {}
        be_name = d.get("backend", "")
        if not be_name.startswith("ibm_") or "readout_error_median" not in cal:
            continue
        qs = set(d.get("physical_qubits") or [])
        for it in d.get("items") or d.get("circuits") or []:
            qs |= set(it.get("physical_qubits") or [])
        be = _fake(be_name)
        if be is None or not qs:
            continue
        tw = twin_medians(be, sorted(qs))
        row = {"experiment": p.parts[-4], "record": p.name, "backend": be_name, "n_qubits": len(qs),
               "device_calibration": {k: cal.get(k) for k in FIELDS} | {"last_update": cal.get("last_update")},
               "twin": tw, "twin_over_device": {}}
        for k in FIELDS:
            a, b = tw.get(k), cal.get(k)
            row["twin_over_device"][k] = (a / b) if a is not None and b else None
        rows.append(row)
    return rows


def summary(rows: list[dict]) -> dict:
    out = {"n_records": len(rows)}
    for k in FIELDS:
        v = [r["twin_over_device"][k] for r in rows if r["twin_over_device"].get(k) is not None]
        out[k] = {"median_twin_over_device": float(np.median(v)) if v else None,
                  "min": float(min(v)) if v else None, "max": float(max(v)) if v else None, "n": len(v)}
    return out
